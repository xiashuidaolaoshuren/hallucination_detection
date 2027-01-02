"""Unit tests for T7: observation assembly, strict NLI, retries, cache, and adapter."""

from __future__ import annotations

import dataclasses
from decimal import Decimal
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import spacy

from src.v2 import (
    FactResult,
    FeatureState,
    Measurement,
    MeasurementAttempt,
    MeasurementStatus,
    Mode,
    NliScores,
    NumericState,
    Passage,
    PassageObservation,
    PreparedClaim,
    ReasonCode,
    SourceLineage,
    Status,
    Verdict,
    dumps,
    load_v2_config,
    loads,
)
from src.v2.cache import CacheEntry, CacheKey, NliCache
from src.v2.fusion import decide
from src.v2.nli import (
    ColabNliScorer,
    NliCompatibility,
    NliCompatibilityError,
    NliDirection,
    NliFallbackError,
    NliInputError,
    NliOomError,
    NliOverlengthError,
    NliScorer,
    effective_max_length,
    validate_label_mapping,
    validate_nli_scores,
)
from src.v2.observe import build_observations, verify_claim


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


def make_compat(**overrides) -> NliCompatibility:
    values = dict(
        model_id="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        model_revision="rev-main-001",
        tokenizer_id="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        tokenizer_revision="tok-rev-001",
        label_mapping=(("contradiction", 0), ("entailment", 2), ("neutral", 1)),
        add_special_tokens=True,
        max_length=512,
        padding=True,
        truncation=False,
        precision="fp32",
        device="cpu",
        runtime="torch-2.9.0",
        batch_size=32,
        pair_retries=1,
        sum_tolerance=0.0001,
    )
    values.update(overrides)
    return NliCompatibility(**values)


def make_claim(
    text: str = "Vale employed 20 people in 2020.",
    *,
    claim_id: str = "c1",
    answer_id: str = "a1",
    effective_hypothesis: str | None = None,
    source_group_id: str = "sg1",
    task_type: str = "QA",
) -> PreparedClaim:
    return PreparedClaim(
        claim_id=claim_id,
        answer_id=answer_id,
        source_group_id=source_group_id,
        task_type=task_type,
        original_text=text,
        effective_hypothesis=text if effective_hypothesis is None else effective_hypothesis,
        char_span=(0, len(text)),
        source_mode="recorded",
    )


def make_passage(
    passage_id: str,
    text: str,
    *,
    source_id: str | None = None,
    start: int = 0,
    source_version: str | None = "kb-v1",
    origin: str = "supplied_source",
    field_path: str | None = "context[0]",
    retrieval_source: str | None = "supplied",
    retrieval_scores=(),
) -> Passage:
    return Passage(
        passage_id=passage_id,
        source_id=source_id or f"src-{passage_id}",
        start=start,
        end=start + len(text),
        field_path=field_path,
        text=text,
        retrieval_source=retrieval_source,
        retrieval_scores=retrieval_scores,
        lineage=SourceLineage(origin=origin, source_version=source_version),
    )


class FakeScorer:
    """Configurable fake NliScorer recording every submitted batch."""

    def __init__(
        self,
        handler=None,
        *,
        default: NliScores = NliScores(0.90, 0.05, 0.05),
        compatibility: NliCompatibility | None = None,
    ) -> None:
        self.handler = handler
        self.default = default
        self.calls: list[tuple[list[str], list[str]]] = []
        if compatibility is not None:
            self.compatibility = compatibility

    def score(self, premises: list[str], hypotheses: list[str]) -> list[NliScores]:
        p_copy = list(premises)
        h_copy = list(hypotheses)
        self.calls.append((p_copy, h_copy))
        if self.handler is not None:
            return self.handler(p_copy, h_copy, len(self.calls))
        return [self.default for _ in p_copy]


class NoCompatScorer:
    """Score-only fake satisfying NliScorer without cache metadata."""

    def __init__(self, scores: NliScores = NliScores(0.90, 0.05, 0.05)) -> None:
        self.scores = scores
        self.calls = 0

    def score(self, premises: list[str], hypotheses: list[str]) -> list[NliScores]:
        self.calls += 1
        return [self.scores for _ in premises]


# ---------------------------------------------------------------------------
# Import isolation (no torch / transformers / sentence_transformers / V1)
# ---------------------------------------------------------------------------


def test_t7_modules_import_without_model_dependencies() -> None:
    script = """
import json
import sys
import src.v2.nli
import src.v2.cache
import src.v2.observe
forbidden = {
    "torch",
    "transformers",
    "sentence_transformers",
    "src.verification",
    "src.verification.nli_detector",
}
print(json.dumps(sorted(forbidden & set(sys.modules))))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


def test_score_only_fake_satisfies_nli_scorer_protocol(v2_config, nlp) -> None:
    scorer = NoCompatScorer()
    assert isinstance(scorer, NliScorer)
    claim = make_claim()
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    obs = build_observations(claim, [passage], scorer, v2_config, nlp=nlp)
    assert len(obs) == 1
    assert obs[0].nli_forward.status is MeasurementStatus.SUCCESS
    assert scorer.calls == 2  # forward + reverse


# ---------------------------------------------------------------------------
# Slice Exit & Replay
# ---------------------------------------------------------------------------


def test_verify_claim_slice_exit_and_replay_identical(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p_support = make_passage("p1", "Vale employed 20 people in 2020.", start=10)
    p_contra = make_passage("p2", "Vale employed 35 people in 2020.", start=50)

    def handler(premises, hypotheses, _call_no):
        out = []
        for p, h in zip(premises, hypotheses):
            if p == p_support.text and h == claim.effective_hypothesis:
                out.append(NliScores(0.92, 0.03, 0.05))
            elif p == p_contra.text and h == claim.effective_hypothesis:
                out.append(NliScores(0.05, 0.90, 0.05))
            else:
                out.append(NliScores(0.20, 0.10, 0.70))
        return out

    scorer = FakeScorer(handler)
    observations, coherent, control = verify_claim(
        claim, [p_contra, p_support], scorer, v2_config, nlp=nlp
    )

    # Input order preserved in observations
    assert [o.passage_id for o in observations] == ["p2", "p1"]
    assert observations[0].passage.start == 50
    assert observations[1].passage.start == 10

    # Traceable bindings & spans
    assert observations[1].identity.value is not None
    assert observations[1].identity.value.all_resolved is True
    assert observations[1].identity.value.bindings[0].passage_span is not None
    assert observations[0].numeric.value is not None
    assert observations[0].numeric.value.state is NumericState.MISMATCH
    assert observations[0].incompatibility.value is not None
    assert observations[0].incompatibility.value.proven is True
    assert observations[0].incompatibility.value.passage_spans

    assert coherent.mode is Mode.COHERENT
    assert control.mode is Mode.INDEPENDENT_CONTROL
    assert coherent.status is Status.COMPLETE
    assert coherent.verdict is Verdict.CONFLICTING_EVIDENCE
    assert coherent.supporting_evidence == ("p1",)
    assert coherent.contradicting_evidence == ("p2",)
    assert control.verdict is Verdict.CONFLICTING_EVIDENCE

    # Replay from JSON alone (no scorer, no nlp, no model)
    replayed = [loads(dumps(o), PassageObservation) for o in observations]
    replayed_coherent = decide(claim, replayed, v2_config, Mode.COHERENT)
    replayed_control = decide(claim, replayed, v2_config, Mode.INDEPENDENT_CONTROL)
    assert replayed_coherent == coherent
    assert replayed_control == control


def test_verify_claim_preserves_split_control_difference_on_replay(v2_config, nlp) -> None:
    claim = make_claim("Vale signed the Oslo pact.")
    p_entail = make_passage("p1", "Vale signed the Oslo pact.")
    p_ground = make_passage("p2", "Vale signed the Oslo pact and more context follows here.")
    config = dataclasses.replace(v2_config, grounding_threshold=0.95)

    # p1: passes entailment (0.90), grounding=1.0? Wait: make p1 have lower lexical overlap
    p_entail = make_passage(
        "p1",
        "Vale signed the Oslo pact during an elaborate international summit meeting held "
        "in the historic northern capital city yesterday morning.",
    )
    p_ground = make_passage("p2", "Vale signed the Oslo pact.")
    config = dataclasses.replace(v2_config, grounding_threshold=0.90)

    def handler(premises, hypotheses, _call_no):
        out = []
        for p, h in zip(premises, hypotheses):
            if p == p_entail.text and h == claim.effective_hypothesis:
                out.append(NliScores(0.92, 0.03, 0.05))
            elif p == p_ground.text and h == claim.effective_hypothesis:
                out.append(NliScores(0.30, 0.10, 0.60))
            else:
                out.append(NliScores(0.10, 0.10, 0.80))
        return out

    observations, coherent, control = verify_claim(
        claim, [p_entail, p_ground], FakeScorer(handler), config, nlp=nlp
    )

    assert coherent.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert control.verdict is Verdict.SUPPORTED
    assert control.control_contributors is not None
    assert control.control_contributors.split_only is True
    assert control.control_contributors.entailment.passage_id == "p1"
    assert control.control_contributors.grounding.passage_id == "p2"

    replayed = [loads(dumps(o), PassageObservation) for o in observations]
    assert decide(claim, replayed, config, Mode.COHERENT) == coherent
    assert decide(claim, replayed, config, Mode.INDEPENDENT_CONTROL) == control


# ---------------------------------------------------------------------------
# Spec HD scenarios
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-012")
def test_hd012_exact_independent_source_text_is_supported(v2_config, nlp) -> None:
    text = "Ada Lin signed the Vale agreement."
    claim = make_claim(text)
    passage = make_passage("p1", text, origin="independent_supplied_document", start=42)
    scorer = FakeScorer(default=NliScores(0.95, 0.02, 0.03))

    observations, coherent, control = verify_claim(claim, [passage], scorer, v2_config, nlp=nlp)

    assert coherent.status is Status.COMPLETE
    assert coherent.verdict is Verdict.SUPPORTED
    assert control.verdict is Verdict.SUPPORTED
    assert coherent.supporting_evidence == ("p1",)
    assert observations[0].passage.start == 42
    assert observations[0].passage.end == 42 + len(text)
    assert observations[0].passage.lineage.derived_from_answer is False


@pytest.mark.hd("HD-023")
def test_hd023_multi_sentence_single_passage_is_supported(v2_config, nlp) -> None:
    claim = make_claim("Mira founded Vale in 1990.")
    passage = make_passage(
        "p1",
        "Mira founded Vale. Vale was established in 1990 in Oslo.",
    )
    scorer = FakeScorer(default=NliScores(0.90, 0.04, 0.06))

    observations, coherent, control = verify_claim(claim, [passage], scorer, v2_config, nlp=nlp)

    assert len(observations) == 1
    assert observations[0].nli_forward.status is MeasurementStatus.SUCCESS
    assert coherent.status is Status.COMPLETE
    assert control.status is Status.COMPLETE
    # Multi-sentence single passage stays eligible (never rejected for spanning sentences)
    assert observations[0].identity.value is not None
    assert observations[0].identity.value.all_resolved is True


@pytest.mark.hd("HD-051")
def test_hd051_batch_error_then_singleton_retry_recovers_with_history(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p1 = make_passage("p1", "Vale employed 20 people in 2020.")
    p2 = make_passage("p2", "Vale employed 20 people in 2020.", start=100)

    def handler(premises, hypotheses, _call_no):
        if len(premises) > 1:
            raise RuntimeError("transient CUDA kernel failure")
        return [NliScores(0.91, 0.04, 0.05)]

    scorer = FakeScorer(handler)
    config = dataclasses.replace(v2_config, nli_reverse=False)
    observations, coherent, control = verify_claim(
        claim, [p1, p2], scorer, config, nlp=nlp
    )

    assert coherent.status is Status.COMPLETE
    assert coherent.verdict is Verdict.SUPPORTED
    assert control.status is Status.COMPLETE
    for obs in observations:
        fwd = obs.nli_forward
        assert fwd.status is MeasurementStatus.RECOVERED
        assert fwd.fallback_used is False
        assert fwd.error is None
        assert len(fwd.attempts) == 2
        assert fwd.attempts[0].status is MeasurementStatus.FAILED
        assert "batch_size=2" in (fwd.attempts[0].error or "")
        assert "transient CUDA kernel failure" in (fwd.attempts[0].error or "")
        assert fwd.attempts[1].status is MeasurementStatus.SUCCESS
        assert all(a.status is not MeasurementStatus.RECOVERED for a in fwd.attempts)


@pytest.mark.hd("HD-052")
def test_hd052_genuine_uniform_like_accepted_synthetic_fallback_incomplete(
    v2_config, nlp
) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p1 = make_passage("p1", "Vale employed 20 people in 2020.")
    config = dataclasses.replace(v2_config, nli_reverse=False)

    # Genuine (0.33, 0.34, 0.33) must be accepted
    genuine_scorer = FakeScorer(default=NliScores(0.33, 0.34, 0.33))
    obs_g, coh_g, ctrl_g = verify_claim(claim, [p1], genuine_scorer, config, nlp=nlp)
    assert obs_g[0].nli_forward.status is MeasurementStatus.SUCCESS
    assert obs_g[0].nli_forward.value == NliScores(0.33, 0.34, 0.33)
    assert obs_g[0].nli_forward.fallback_used is False
    assert coh_g.status is Status.COMPLETE
    assert coh_g.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert ctrl_g.status is Status.COMPLETE

    # Known synthetic fallback raises NliFallbackError -> FAILED with fallback_used=True
    def fallback_handler(_p, _h, _n):
        raise NliFallbackError("detector substituted synthetic neutral triple")

    fb_scorer = FakeScorer(fallback_handler)
    obs_f, coh_f, ctrl_f = verify_claim(claim, [p1], fb_scorer, config, nlp=nlp)
    fwd = obs_f[0].nli_forward
    assert fwd.status is MeasurementStatus.FAILED
    assert fwd.value is None
    assert fwd.fallback_used is True
    assert fwd.error is not None
    assert len(fwd.attempts) == 2  # initial + 1 singleton retry
    assert all(a.fallback_used is True for a in fwd.attempts)
    assert coh_f.status is Status.INCOMPLETE
    assert coh_f.verdict is None
    assert ctrl_f.status is Status.INCOMPLETE
    assert ctrl_f.verdict is None

    # Fallback followed by genuine success recovers with fallback_used=False terminally
    seen = 0

    def recover_handler(_p, _h, _n):
        nonlocal seen
        seen += 1
        if seen == 1:
            raise NliFallbackError("transient fallback")
        return [NliScores(0.33, 0.34, 0.33)]

    obs_r, coh_r, _ = verify_claim(claim, [p1], FakeScorer(recover_handler), config, nlp=nlp)
    assert obs_r[0].nli_forward.status is MeasurementStatus.RECOVERED
    assert obs_r[0].nli_forward.fallback_used is False
    assert obs_r[0].nli_forward.attempts[0].fallback_used is True
    assert obs_r[0].nli_forward.attempts[1].status is MeasurementStatus.SUCCESS
    assert coh_r.status is Status.COMPLETE


@pytest.mark.hd("HD-053")
def test_hd053_parser_failure_incomplete_vs_reverse_only_failure_complete(
    v2_config, nlp
) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p_ok = make_passage("p1", "Vale employed 20 people in 2020.")
    p_bad = make_passage("p2", "TRIGGER_PARSE_FAIL in passage text.")
    scorer = FakeScorer(default=NliScores(0.92, 0.03, 0.05))

    def flaky_nlp(text: str):
        if "TRIGGER_PARSE_FAIL" in text:
            raise RuntimeError("spacy blew up")
        return nlp(text)

    obs, coh, ctrl = verify_claim(claim, [p_ok, p_bad], scorer, v2_config, nlp=flaky_nlp)
    assert obs[0].identity.status is MeasurementStatus.SUCCESS
    assert obs[1].identity.status is MeasurementStatus.FAILED
    assert obs[1].numeric.status is MeasurementStatus.UNAVAILABLE
    assert obs[1].grounding.status is MeasurementStatus.UNAVAILABLE
    assert obs[1].incompatibility.status is MeasurementStatus.UNAVAILABLE
    # NLI still ran independently for p_bad
    assert obs[1].nli_forward.status is MeasurementStatus.SUCCESS
    assert coh.status is Status.INCOMPLETE
    assert coh.verdict is None
    assert ctrl.status is Status.INCOMPLETE
    assert ctrl.verdict is None

    # Reverse-only failure leaves forward scores and both V2 decisions Complete
    def rev_fail_handler(premises, _hypotheses, call_no):
        if call_no >= 2:
            raise RuntimeError("reverse batch crashed")
        return [NliScores(0.92, 0.03, 0.05) for _ in premises]

    obs2, coh2, ctrl2 = verify_claim(
        claim, [p_ok], FakeScorer(rev_fail_handler), v2_config, nlp=nlp
    )
    assert obs2[0].nli_forward.status is MeasurementStatus.SUCCESS
    assert obs2[0].nli_reverse.status is MeasurementStatus.FAILED
    assert obs2[0].nli_reverse.value is None
    assert coh2.status is Status.COMPLETE
    assert coh2.verdict is Verdict.SUPPORTED
    assert ctrl2.status is Status.COMPLETE
    assert ctrl2.verdict is Verdict.SUPPORTED


@pytest.mark.hd("HD-056")
def test_hd056_cache_reuse_on_threshold_change_and_invalidation_on_change(
    v2_config, nlp
) -> None:
    compat = make_compat()
    claim = make_claim("Vale employed 20 people in 2020.")
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    cache = NliCache(scope_id="sample-1", compatibility=compat)
    scorer = FakeScorer(default=NliScores(0.70, 0.15, 0.15), compatibility=compat)

    obs1, coh1, _ = verify_claim(claim, [passage], scorer, v2_config, cache=cache, nlp=nlp)
    assert coh1.verdict is Verdict.SUPPORTED
    assert len(scorer.calls) == 2  # forward + reverse

    # Threshold change reuses cache with ZERO new scorer calls and yields new decision
    stricter = dataclasses.replace(v2_config, entailment_threshold=0.80)
    obs2, coh2, _ = verify_claim(claim, [passage], scorer, stricter, cache=cache, nlp=nlp)
    assert len(scorer.calls) == 2
    assert obs2[0].nli_forward == obs1[0].nli_forward
    assert coh2.verdict is Verdict.INSUFFICIENT_EVIDENCE

    # Changed passage text -> miss
    p_changed = make_passage("p1", "Vale employed 21 people in 2020.")
    verify_claim(claim, [p_changed], scorer, v2_config, cache=cache, nlp=nlp)
    assert len(scorer.calls) == 4

    # Changed effective_hypothesis -> miss
    c_changed = make_claim(
        "Vale employed 20 people in 2020.",
        effective_hypothesis="Vale hired 20 people in 2020.",
    )
    verify_claim(c_changed, [passage], scorer, v2_config, cache=cache, nlp=nlp)
    assert len(scorer.calls) == 6

    # Changed model revision -> miss and does NOT overwrite existing cache
    other_compat = make_compat(model_revision="rev-main-002")
    other_scorer = FakeScorer(
        default=NliScores(0.88, 0.06, 0.06), compatibility=other_compat
    )
    verify_claim(claim, [passage], other_scorer, v2_config, cache=cache, nlp=nlp)
    assert len(other_scorer.calls) == 2
    # Original entry still intact
    orig = cache.lookup_pair(claim, passage, NliDirection.FORWARD)
    assert orig is not None
    assert orig.value == NliScores(0.70, 0.15, 0.15)


# ---------------------------------------------------------------------------
# Preflight, empty list, ordering, original_text vs effective_hypothesis
# ---------------------------------------------------------------------------


def test_empty_passages_bypasses_nlp_and_scorer(v2_config) -> None:
    claim = make_claim()
    scorer = FakeScorer()

    def exploding_nlp(_text):
        raise AssertionError("nlp must not be called for empty passages")

    obs, coh, ctrl = verify_claim(claim, [], scorer, v2_config, nlp=exploding_nlp)
    assert obs == []
    assert scorer.calls == []
    assert coh.status is Status.COMPLETE
    assert coh.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert coh.reason_codes == (ReasonCode.NO_EVIDENCE,)
    assert ctrl.verdict is Verdict.INSUFFICIENT_EVIDENCE


def test_preflight_rejects_conflicting_ids_missing_or_mixed_versions(v2_config) -> None:
    claim = make_claim()
    scorer = FakeScorer()
    p1 = make_passage("p1", "Vale employed 20 people.")
    p1_conflict = make_passage("p1", "Vale employed 99 people.")
    p_unversioned = make_passage("p2", "Vale employed 20 people.", source_version=None)
    p_v2 = make_passage("p3", "Vale employed 20 people.", source_version="kb-v2")

    with pytest.raises(ValueError, match="conflicting"):
        build_observations(claim, [p1, p1_conflict], scorer, v2_config)
    with pytest.raises(ValueError, match="source_version"):
        build_observations(claim, [p_unversioned], scorer, v2_config)
    with pytest.raises(ValueError, match="source_version"):
        build_observations(claim, [p1, p_v2], scorer, v2_config)
    assert scorer.calls == []


def test_distinct_ids_with_identical_texts_keep_order_and_provenance(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    text = "Vale employed 20 people in 2020."
    p_b = make_passage("p-b", text, source_id="s-b", start=20)
    p_a = make_passage("p-a", text, source_id="s-a", start=5)
    scorer = FakeScorer(default=NliScores(0.90, 0.05, 0.05))

    obs = build_observations(claim, [p_b, p_a], scorer, v2_config, nlp=nlp)
    assert [(o.passage_id, o.passage.source_id, o.passage.start) for o in obs] == [
        ("p-b", "s-b", 20),
        ("p-a", "s-a", 5),
    ]


def test_original_text_for_binding_grounding_and_effective_hypothesis_for_nli(
    v2_config, nlp
) -> None:
    claim = make_claim(
        "It employed 20 people in 2020.",
        effective_hypothesis="Vale employed 20 people in 2020.",
    )
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    scorer = FakeScorer(default=NliScores(0.95, 0.02, 0.03))

    obs = build_observations(claim, [passage], scorer, v2_config, nlp=nlp)
    assert scorer.calls[0] == ([passage.text], [claim.effective_hypothesis])
    assert scorer.calls[1] == ([claim.effective_hypothesis], [passage.text])
    # Identity and numeric see original_text ("It ..."), NOT rewritten "Vale ..."
    assert obs[0].identity.value is not None
    assert obs[0].identity.value.all_resolved is False
    assert obs[0].numeric.value is not None
    assert obs[0].numeric.value.state is NumericState.UNRESOLVED


def test_reverse_disabled_records_unavailable_with_no_calls(v2_config, nlp) -> None:
    claim = make_claim()
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    config = dataclasses.replace(v2_config, nli_reverse=False)
    scorer = FakeScorer()

    obs = build_observations(claim, [passage], scorer, config, nlp=nlp)
    assert len(scorer.calls) == 1
    assert scorer.calls[0] == ([passage.text], [claim.effective_hypothesis])
    rev = obs[0].nli_reverse
    assert rev.status is MeasurementStatus.UNAVAILABLE
    assert rev.value is None
    assert rev.attempts == ()
    assert rev.fallback_used is False


# ---------------------------------------------------------------------------
# Alias projection for numeric comparison
# ---------------------------------------------------------------------------


def test_alias_projection_matches_and_competes_and_handles_local_correction(
    v2_config, nlp
) -> None:
    claim = make_claim("International Business Machines employed 20 people in 2020.")
    p_alias = make_passage(
        "p1",
        "International Business Machines (IBM) is a firm. IBM employed 20 people in 2020.",
    )
    scorer = FakeScorer(default=NliScores(0.92, 0.03, 0.05))
    obs = build_observations(claim, [p_alias], scorer, v2_config, nlp=nlp)
    assert obs[0].numeric.value is not None
    assert obs[0].numeric.value.state is NumericState.MATCH

    # Conflicting literal + alias values compete together under T3
    p_conflict = make_passage(
        "p2",
        "International Business Machines (IBM) employed 20 people in 2020. "
        "International Business Machines employed 35 people in 2020.",
    )
    obs_c = build_observations(claim, [p_conflict], scorer, v2_config, nlp=nlp)
    assert obs_c[0].numeric.value is not None
    assert obs_c[0].numeric.value.state is NumericState.UNRESOLVED
    assert ReasonCode.COMPETING_VALUES in obs_c[0].numeric.value.reason_codes
    assert len(obs_c[0].numeric.value.facts[0].competing_spans) == 2

    # Local correction projected via alias replaces withdrawn value
    p_corr = make_passage(
        "p3",
        "International Business Machines (IBM) is a firm. "
        "IBM employed 20 people in 2020. Correction: IBM employed 35 people in 2020.",
    )
    obs_corr = build_observations(claim, [p_corr], scorer, v2_config, nlp=nlp)
    assert obs_corr[0].numeric.value is not None
    assert obs_corr[0].numeric.value.state is NumericState.MISMATCH
    assert ReasonCode.LOCAL_REPLACEMENT in obs_corr[0].numeric.value.reason_codes


def test_alias_projection_does_not_leak_from_claim_rewrite_or_neighbor(
    v2_config, nlp
) -> None:
    claim = make_claim(
        "International Business Machines employed 20 people in 2020.",
        effective_hypothesis="IBM employed 20 people in 2020.",
    )
    p_with_alias = make_passage("p1", "International Business Machines (IBM) is a firm.")
    p_neighbor = make_passage("p2", "IBM employed 20 people in 2020.")
    scorer = FakeScorer(default=NliScores(0.90, 0.05, 0.05))

    obs = build_observations(claim, [p_with_alias, p_neighbor], scorer, v2_config, nlp=nlp)
    # p2 has NO local alias definition; p1's alias MUST NOT leak into p2
    assert obs[1].numeric.value is not None
    assert obs[1].numeric.value.state is NumericState.UNRESOLVED
    assert obs[1].numeric.value.facts[0].result is FactResult.UNRESOLVED

    # Alias stated only in the claim does not help passage
    claim_alias = make_claim(
        "International Business Machines (IBM) employed 20 people in 2020."
    )
    obs_ca = build_observations(claim_alias, [p_neighbor], scorer, v2_config, nlp=nlp)
    assert obs_ca[0].numeric.value is not None
    assert obs_ca[0].numeric.value.state is NumericState.UNRESOLVED


def test_alias_projection_feeds_t6_numeric_incompatibility(v2_config, nlp) -> None:
    claim = make_claim("International Business Machines employed 20 people in 2020.")
    passage = make_passage(
        "p1",
        "International Business Machines (IBM) is a firm. IBM employed 35 people in 2020.",
    )
    scorer = FakeScorer(default=NliScores(0.05, 0.90, 0.05))
    obs, coh, _ = verify_claim(claim, [passage], scorer, v2_config, nlp=nlp)
    assert obs[0].numeric.value is not None
    assert obs[0].numeric.value.state is NumericState.MISMATCH
    assert obs[0].incompatibility.value is not None
    assert obs[0].incompatibility.value.proven is True
    assert coh.verdict is Verdict.CONTRADICTED


# ---------------------------------------------------------------------------
# Direct failures & dependency blocking (no fake zeros)
# ---------------------------------------------------------------------------


def test_claim_parse_failure_and_independent_downstream_failures(
    v2_config, nlp, monkeypatch
) -> None:
    import src.v2.observe as obs_mod

    claim = make_claim("Vale employed 20 people in 2020.")
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    config = dataclasses.replace(v2_config, nli_reverse=False)
    scorer = FakeScorer(default=NliScores(0.90, 0.05, 0.05))

    def boom_nlp(_text):
        raise RuntimeError("claim parser down")

    obs = build_observations(claim, [passage], scorer, config, nlp=boom_nlp)
    assert obs[0].identity.status is MeasurementStatus.FAILED
    assert obs[0].numeric.status is MeasurementStatus.UNAVAILABLE
    assert obs[0].grounding.status is MeasurementStatus.UNAVAILABLE
    assert obs[0].incompatibility.status is MeasurementStatus.UNAVAILABLE
    assert obs[0].nli_forward.status is MeasurementStatus.SUCCESS

    # compute_grounding raises -> grounding FAILED, incompatibility STILL runs!
    def boom_grounding(*_a, **_k):
        raise RuntimeError("grounding exploded")

    monkeypatch.setattr(obs_mod, "compute_grounding", boom_grounding)
    obs2 = build_observations(claim, [passage], scorer, config, nlp=nlp)
    assert obs2[0].identity.status is MeasurementStatus.SUCCESS
    assert obs2[0].numeric.status is MeasurementStatus.SUCCESS
    assert obs2[0].grounding.status is MeasurementStatus.FAILED
    assert obs2[0].grounding.value is None
    assert obs2[0].incompatibility.status is MeasurementStatus.SUCCESS


def test_unresolvable_identity_na_numeric_and_undefined_grounding_stay_success(
    v2_config, nlp
) -> None:
    claim = make_claim("!!!")
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    config = dataclasses.replace(v2_config, nli_reverse=False)
    scorer = FakeScorer(default=NliScores(0.5, 0.2, 0.3))

    obs = build_observations(claim, [passage], scorer, config, nlp=nlp)
    assert obs[0].identity.status is MeasurementStatus.SUCCESS
    assert obs[0].numeric.status is MeasurementStatus.SUCCESS
    assert obs[0].numeric.value is not None
    assert obs[0].numeric.value.state is NumericState.NOT_APPLICABLE
    assert obs[0].grounding.status is MeasurementStatus.SUCCESS
    assert obs[0].grounding.value is not None
    assert obs[0].grounding.value.score is None


# ---------------------------------------------------------------------------
# Strict NLI distribution validation
# ---------------------------------------------------------------------------


def _tampered_scores(e, c, n) -> NliScores:
    s = NliScores(0.33, 0.34, 0.33)
    object.__setattr__(s, "entailment", e)
    object.__setattr__(s, "contradiction", c)
    object.__setattr__(s, "neutral", n)
    return s


@pytest.mark.parametrize(
    "bad_value",
    [
        None,
        (0.5, 0.3, 0.2),
        {"entailment": 0.5, "contradiction": 0.3, "neutral": 0.2},
        NliScores(0.5, 0.5, 0.5),
        NliScores(0.33, 0.34, 0.329),
        _tampered_scores(math.nan, 0.5, 0.5),
        _tampered_scores(math.inf, 0.0, 0.0),
        _tampered_scores(-0.01, 0.51, 0.5),
        _tampered_scores(1.01, 0.0, 0.0),
        _tampered_scores(True, 0.0, 0.0),
    ],
)
def test_validate_nli_scores_rejects_invalid_outputs(bad_value) -> None:
    with pytest.raises(ValueError):
        validate_nli_scores(bad_value, 0.0001)


def test_validate_nli_scores_accepts_within_tolerance_and_uniform_like() -> None:
    assert validate_nli_scores(NliScores(0.33, 0.34, 0.33), 0.0001) == NliScores(
        0.33, 0.34, 0.33
    )
    edge = NliScores(0.33, 0.34, 0.33005)
    assert validate_nli_scores(edge, 0.0001) == edge


def test_invalid_row_fails_only_that_pair_without_retry(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p1 = make_passage("p1", "Vale employed 20 people in 2020.")
    p2 = make_passage("p2", "Vale employed 25 people in 2020.")
    config = dataclasses.replace(v2_config, nli_reverse=False)

    def handler(premises, _hypotheses, _call_no):
        assert len(premises) == 2  # NO retry for invalid row
        return [NliScores(0.90, 0.05, 0.05), NliScores(0.60, 0.60, 0.60)]

    scorer = FakeScorer(handler)
    obs = build_observations(claim, [p1, p2], scorer, config, nlp=nlp)
    assert len(scorer.calls) == 1
    assert obs[0].nli_forward.status is MeasurementStatus.SUCCESS
    assert obs[1].nli_forward.status is MeasurementStatus.FAILED
    assert obs[1].nli_forward.value is None
    assert len(obs[1].nli_forward.attempts) == 1


def test_mismatched_batch_length_discards_whole_batch_and_retries_singletons(
    v2_config, nlp
) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p1 = make_passage("p1", "Vale employed 20 people in 2020.")
    p2 = make_passage("p2", "Vale employed 25 people in 2020.")
    config = dataclasses.replace(v2_config, nli_reverse=False)

    def handler(premises, _h, _n):
        if len(premises) == 2:
            return [NliScores(0.90, 0.05, 0.05)]  # wrong cardinality!
        return [NliScores(0.80, 0.10, 0.10)]

    scorer = FakeScorer(handler)
    obs = build_observations(claim, [p1, p2], scorer, config, nlp=nlp)
    assert len(scorer.calls) == 3  # batch(2) + singleton p1 + singleton p2
    for o in obs:
        assert o.nli_forward.status is MeasurementStatus.RECOVERED
        assert len(o.nli_forward.attempts) == 2


# ---------------------------------------------------------------------------
# OOM halving & retry budget
# ---------------------------------------------------------------------------


def test_oom_batch_halving_respects_stable_halves_and_singleton_budget(
    v2_config, nlp
) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    passages = [
        make_passage(f"p{i}", f"Vale employed {20 + i} people in 2020.")
        for i in range(4)
    ]
    config = dataclasses.replace(v2_config, nli_reverse=False, nli_batch_size=4, nli_pair_retries=1)

    def handler(premises, _h, _n):
        if len(premises) == 4:
            raise NliOomError("CUDA OOM size 4")
        if premises == [passages[0].text, passages[1].text]:
            return [NliScores(0.9, 0.05, 0.05), NliScores(0.9, 0.05, 0.05)]
        if premises == [passages[2].text, passages[3].text]:
            raise NliOomError("CUDA OOM size 2")
        if premises == [passages[2].text]:
            return [NliScores(0.8, 0.1, 0.1)]
        raise NliOomError("CUDA OOM size 1")

    scorer = FakeScorer(handler)
    obs = build_observations(claim, passages, scorer, config, nlp=nlp)

    # Call sequence: [0,1,2,3] -> [0,1] -> [2,3] -> [2] -> [3]
    assert [len(p) for p, _ in scorer.calls] == [4, 2, 2, 1, 1]
    assert obs[0].nli_forward.status is MeasurementStatus.RECOVERED
    assert len(obs[0].nli_forward.attempts) == 2
    assert obs[1].nli_forward.status is MeasurementStatus.RECOVERED
    assert len(obs[1].nli_forward.attempts) == 2
    assert obs[2].nli_forward.status is MeasurementStatus.RECOVERED
    assert len(obs[2].nli_forward.attempts) == 3
    assert obs[3].nli_forward.status is MeasurementStatus.FAILED
    assert len(obs[3].nli_forward.attempts) == 3
    assert obs[3].nli_forward.value is None


def test_oom_with_zero_pair_retries_allows_halving_above_one_not_singleton(
    v2_config, nlp
) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p4 = [
        make_passage(f"p{i}", f"Vale employed {20 + i} people in 2020.")
        for i in range(4)
    ]
    config = dataclasses.replace(v2_config, nli_reverse=False, nli_batch_size=4, nli_pair_retries=0)

    def handler(premises, _h, _n):
        if len(premises) == 4:
            raise NliOomError("CUDA OOM 4")
        if premises == [p4[0].text, p4[1].text]:
            return [NliScores(0.9, 0.05, 0.05), NliScores(0.9, 0.05, 0.05)]
        raise NliOomError("CUDA OOM 2")

    scorer = FakeScorer(handler)
    obs = build_observations(claim, p4, scorer, config, nlp=nlp)
    assert [len(p) for p, _ in scorer.calls] == [4, 2, 2]  # NO singleton calls with budget=0
    assert obs[0].nli_forward.status is MeasurementStatus.RECOVERED
    assert obs[2].nli_forward.status is MeasurementStatus.FAILED
    assert len(obs[2].nli_forward.attempts) == 2


def test_non_oom_batch_error_goes_directly_to_singletons(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    passages = [
        make_passage(f"p{i}", f"Vale employed {20 + i} people in 2020.")
        for i in range(4)
    ]
    config = dataclasses.replace(v2_config, nli_reverse=False, nli_batch_size=4, nli_pair_retries=1)

    def handler(premises, _h, _n):
        if len(premises) > 1:
            raise RuntimeError("non-oom error")
        return [NliScores(0.9, 0.05, 0.05)]

    scorer = FakeScorer(handler)
    obs = build_observations(claim, passages, scorer, config, nlp=nlp)
    assert [len(p) for p, _ in scorer.calls] == [4, 1, 1, 1, 1]
    assert all(o.nli_forward.status is MeasurementStatus.RECOVERED for o in obs)


def test_overlength_is_not_retried_and_isolates_valid_neighbors(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p_ok = make_passage("p1", "Vale employed 20 people in 2020.")
    p_long = make_passage("p2", "OVERLONG passage text.")
    config = dataclasses.replace(v2_config, nli_reverse=False, nli_pair_retries=2)

    def handler(premises, _h, _n):
        if any("OVERLONG" in p for p in premises):
            raise NliOverlengthError("width 600 > max_length 512", stage="tokenize")
        return [NliScores(0.9, 0.05, 0.05) for _ in premises]

    scorer = FakeScorer(handler)
    obs = build_observations(claim, [p_ok, p_long], scorer, config, nlp=nlp)
    # Batch(2) -> singleton(p1) succeeds, singleton(p2) raises overlength with NO extra retry
    assert [len(p) for p, _ in scorer.calls] == [2, 1, 1]
    assert obs[0].nli_forward.status is MeasurementStatus.RECOVERED
    assert obs[1].nli_forward.status is MeasurementStatus.FAILED
    assert len(obs[1].nli_forward.attempts) == 2

    # Singleton overlength directly -> 1 call only, NO retry
    scorer2 = FakeScorer(handler)
    obs2 = build_observations(claim, [p_long], scorer2, config, nlp=nlp)
    assert len(scorer2.calls) == 1
    assert obs2[0].nli_forward.status is MeasurementStatus.FAILED
    assert len(obs2[0].nli_forward.attempts) == 1


def test_input_error_is_not_retried(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    p1 = make_passage("p1", "Vale employed 20 people in 2020.")
    config = dataclasses.replace(v2_config, nli_reverse=False, nli_pair_retries=3)

    def handler(_p, _h, _n):
        raise NliInputError("bad input", stage="preflight")

    scorer = FakeScorer(handler)
    obs = build_observations(claim, [p1], scorer, config, nlp=nlp)
    assert len(scorer.calls) == 1
    assert obs[0].nli_forward.status is MeasurementStatus.FAILED


# ---------------------------------------------------------------------------
# Cache compatibility, provenance, dedup fan-out, and JSONL export/import
# ---------------------------------------------------------------------------


def test_cache_requires_scorer_compatibility(v2_config, nlp) -> None:
    claim = make_claim()
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    cache = NliCache(scope_id="s1", compatibility=make_compat())
    with pytest.raises(NliCompatibilityError):
        build_observations(claim, [passage], NoCompatScorer(), v2_config, cache=cache, nlp=nlp)


def test_cache_groups_identical_misses_and_fans_out_raw_measurements(
    v2_config, nlp
) -> None:
    compat = make_compat()
    claim = make_claim("Vale employed 20 people in 2020.")
    text = "Vale employed 20 people in 2020."
    p1 = make_passage("p1", text, source_id="s1", start=0)
    p2 = make_passage("p2", text, source_id="s2", start=50)
    cache = NliCache(scope_id="sample-1", compatibility=compat)
    config = dataclasses.replace(v2_config, nli_reverse=False)
    scorer = FakeScorer(default=NliScores(0.91, 0.04, 0.05), compatibility=compat)

    obs = build_observations(claim, [p1, p2], scorer, config, cache=cache, nlp=nlp)
    assert len(scorer.calls) == 1
    assert len(scorer.calls[0][0]) == 1
    assert [(o.passage_id, o.passage.start) for o in obs] == [("p1", 0), ("p2", 50)]
    assert obs[0].nli_forward == obs[1].nli_forward


def test_cache_key_misses_on_every_compatibility_dimension() -> None:
    base_compat = make_compat()
    cache = NliCache(scope_id="req-1", compatibility=base_compat)
    base_key = cache.make_key(
        answer_id="a1",
        kb_version="kb-v1",
        premise="Vale employed 20 people.",
        hypothesis="Vale employed 20 people.",
        direction=NliDirection.FORWARD,
    )
    ok = Measurement(
        MeasurementStatus.SUCCESS,
        NliScores(0.9, 0.05, 0.05),
        (MeasurementAttempt(MeasurementStatus.SUCCESS),),
        False,
        None,
    )
    assert cache.store(base_key, ok) is True
    assert cache.lookup(base_key) == ok

    variants = [
        dataclasses.replace(base_key, scope_id="req-2"),
        dataclasses.replace(base_key, answer_id="a2"),
        dataclasses.replace(base_key, kb_version="kb-v2"),
        dataclasses.replace(base_key, premise="Vale employed 20 people. "),
        dataclasses.replace(base_key, hypothesis="vale employed 20 people."),
        dataclasses.replace(base_key, direction=NliDirection.REVERSE),
        dataclasses.replace(base_key, compatibility=make_compat(model_id="other")),
        dataclasses.replace(base_key, compatibility=make_compat(model_revision="rev-2")),
        dataclasses.replace(base_key, compatibility=make_compat(tokenizer_id="other-tok")),
        dataclasses.replace(base_key, compatibility=make_compat(tokenizer_revision="tok-2")),
        dataclasses.replace(
            base_key,
            compatibility=make_compat(
                label_mapping=(("contradiction", 2), ("entailment", 0), ("neutral", 1))
            ),
        ),
        dataclasses.replace(base_key, compatibility=make_compat(add_special_tokens=False)),
        dataclasses.replace(base_key, compatibility=make_compat(max_length=256)),
        dataclasses.replace(base_key, compatibility=make_compat(padding=False)),
        dataclasses.replace(base_key, compatibility=make_compat(truncation=True)),
        dataclasses.replace(base_key, compatibility=make_compat(precision="fp16")),
        dataclasses.replace(base_key, compatibility=make_compat(device="cuda")),
        dataclasses.replace(base_key, compatibility=make_compat(runtime="torch-2.8.0")),
        dataclasses.replace(base_key, compatibility=make_compat(batch_size=16)),
        dataclasses.replace(base_key, compatibility=make_compat(pair_retries=2)),
        dataclasses.replace(base_key, compatibility=make_compat(sum_tolerance=0.001)),
    ]
    for variant in variants:
        assert cache.lookup(variant) is None, f"expected cache miss for {variant}"


def test_cache_ignores_entries_without_success_provenance_and_preserves_recovered() -> None:
    compat = make_compat()
    cache = NliCache(scope_id="req-1", compatibility=compat)
    key = cache.make_key(
        answer_id="a1",
        kb_version="kb-v1",
        premise="P",
        hypothesis="H",
        direction=NliDirection.FORWARD,
    )
    failed = Measurement(
        MeasurementStatus.FAILED,
        None,
        (MeasurementAttempt(MeasurementStatus.FAILED, error="boom"),),
        False,
        "boom",
    )
    unavail = Measurement(MeasurementStatus.UNAVAILABLE, None, (), False, "disabled")
    assert cache.store(key, failed) is False
    assert cache.store(key, unavail) is False
    assert cache.lookup(key) is None

    # Recovered history is preserved verbatim on hit
    recovered = Measurement(
        MeasurementStatus.RECOVERED,
        NliScores(0.8, 0.1, 0.1),
        (
            MeasurementAttempt(MeasurementStatus.FAILED, error="batch error"),
            MeasurementAttempt(MeasurementStatus.SUCCESS),
        ),
        False,
        None,
    )
    assert cache.store(key, recovered) is True
    hit = cache.lookup(key)
    assert hit == recovered
    assert len(hit.attempts) == 2

    # Unverified legacy value directly injected into backing dict is treated as miss
    cache._entries[key] = {"entailment": 0.9, "contradiction": 0.05, "neutral": 0.05}  # type: ignore[assignment]
    assert cache.lookup(key) is None


def test_cache_jsonl_export_deterministic_and_import_rejects_bad_entries(
    tmp_path: Path,
) -> None:
    compat = make_compat()
    c1 = NliCache(scope_id="req-1", compatibility=compat)
    c2 = NliCache(scope_id="req-1", compatibility=compat)
    k_a = c1.make_key(
        answer_id="a1", kb_version="kb-v1", premise="A", hypothesis="H", direction=NliDirection.FORWARD
    )
    k_b = c1.make_key(
        answer_id="a1", kb_version="kb-v1", premise="B", hypothesis="H", direction=NliDirection.FORWARD
    )
    m_a = Measurement(
        MeasurementStatus.SUCCESS,
        NliScores(0.9, 0.05, 0.05),
        (MeasurementAttempt(MeasurementStatus.SUCCESS),),
        False,
        None,
    )
    m_b = Measurement(
        MeasurementStatus.RECOVERED,
        NliScores(0.33, 0.34, 0.33),
        (
            MeasurementAttempt(MeasurementStatus.FAILED, error="oom"),
            MeasurementAttempt(MeasurementStatus.SUCCESS),
        ),
        False,
        None,
    )
    # Insert in opposite orders
    c1.store(k_b, m_b)
    c1.store(k_a, m_a)
    c2.store(k_a, m_a)
    c2.store(k_b, m_b)

    out1 = c1.export_jsonl()
    out2 = c2.export_jsonl()
    assert out1 == out2

    path = tmp_path / "cache.jsonl"
    c1.save_jsonl(path)
    c3 = NliCache(scope_id="req-1", compatibility=compat)
    assert c3.load_jsonl(path) == 2
    assert c3.lookup(k_a) == m_a
    assert c3.lookup(k_b) == m_b

    # Reject bad JSONL lines on import
    bad_failed = json.loads(out1.splitlines()[0])
    bad_failed["measurement"]["status"] = "failed"
    bad_failed["measurement"]["value"] = None
    bad_failed["measurement"]["error"] = "err"
    bad_failed["measurement"]["attempts"] = [
        {"status": "failed", "error": "err", "fallback_used": False}
    ]
    with pytest.raises(ValueError):
        c3.import_jsonl(json.dumps(bad_failed))

    bad_sum = json.loads(out1.splitlines()[0])
    bad_sum["measurement"]["value"] = {"entailment": 0.6, "contradiction": 0.6, "neutral": 0.6}
    with pytest.raises(ValueError):
        c3.import_jsonl(json.dumps(bad_sum))

    with pytest.raises(ValueError):
        c3.import_jsonl("{not-valid-json")

    # Atomic import: a valid line followed by a bad line leaves cache unchanged
    c4 = NliCache(scope_id="req-1", compatibility=compat)
    valid_line = out1.splitlines()[0]
    with pytest.raises(ValueError):
        c4.import_jsonl(valid_line + "\n{bad")
    assert len(c4) == 0


# ---------------------------------------------------------------------------
# ColabNliScorer fake adapter tests (CPU, fake torch/tokenizer/model)
# ---------------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, data: list[list[Any]]) -> None:
        self._data = data
        rows = len(data)
        cols = len(data[0]) if rows else 0
        self.shape = (rows, cols)
        self.device = "cpu"

    def to(self, target: Any = None, dtype: Any = None):
        t = _FakeTensor([list(r) for r in self._data])
        t.device = target if target is not None else self.device
        return t

    def float(self):
        return _FakeTensor([[float(x) for x in r] for r in self._data])

    def cpu(self):
        return self

    def tolist(self):
        return [list(r) for r in self._data]


class _FakeNoGrad:
    def __init__(self, tracker: list[bool]) -> None:
        self._tracker = tracker

    def __enter__(self):
        self._tracker.append(True)
        return self

    def __exit__(self, *_exc):
        self._tracker.append(False)


class _FakeOomError(RuntimeError):
    pass


class _FakeTorch:
    def __init__(self) -> None:
        self.float32 = "float32"
        self.no_grad_events: list[bool] = []
        self.empty_cache_calls = 0

        class _Cuda:
            OutOfMemoryError = _FakeOomError

            def __init__(self, outer):
                self._outer = outer

            def empty_cache(self):
                self._outer.empty_cache_calls += 1

        self.cuda = _Cuda(self)

        class _Functional:
            @staticmethod
            def softmax(tensor: _FakeTensor, dim: int = -1):
                assert dim == -1
                out = []
                for row in tensor._data:
                    m = max(row)
                    exps = [math.exp(x - m) for x in row]
                    s = math.fsum(exps)
                    out.append([e / s for e in exps])
                return _FakeTensor(out)

        class _Nn:
            functional = _Functional

        self.nn = _Nn

    def no_grad(self):
        return _FakeNoGrad(self.no_grad_events)


class _FakeTokenizer:
    def __init__(self, *, model_max_length: int = 512, token_width: int = 8) -> None:
        self.model_max_length = model_max_length
        self.token_width = token_width
        self.calls: list[dict[str, Any]] = []

    def __call__(self, premises, hypotheses, **kwargs):
        self.calls.append({"premises": list(premises), "hypotheses": list(hypotheses), **kwargs})
        n = len(premises)
        width = self.token_width
        return {
            "input_ids": _FakeTensor([[1] * width for _ in range(n)]),
            "attention_mask": _FakeTensor([[1] * width for _ in range(n)]),
        }


class _FakeModel:
    def __init__(self, *, id2label: dict[int, str], logits: list[list[float]], max_pos: int = 512) -> None:
        self.config = type("Cfg", (), {"id2label": id2label, "max_position_embeddings": max_pos})()
        self._logits = logits
        self.eval_called = 0
        self.calls = 0
        self.raise_exc: Exception | None = None

    def eval(self):
        self.eval_called += 1
        return self

    def __call__(self, **_inputs):
        self.calls += 1
        if self.raise_exc is not None:
            raise self.raise_exc
        return type("Out", (), {"logits": _FakeTensor(self._logits)})()


class _FakeDetector:
    def __init__(self, model, tokenizer, label_mapping, device="cpu") -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.label_mapping = label_mapping
        self.device = device

    def detect(self, *_a, **_k):
        raise AssertionError("ColabNliScorer must never call detector.detect()")

    def detect_batch(self, *_a, **_k):
        raise AssertionError("ColabNliScorer must never call detector.detect_batch()")

    def detect_bidirectional(self, *_a, **_k):
        raise AssertionError("ColabNliScorer must never call detector.detect_bidirectional()")

    def detect_batch_bidirectional(self, *_a, **_k):
        raise AssertionError("ColabNliScorer must never call detector.detect_batch_bidirectional()")


def test_validate_label_mapping_strict_bijection_and_id2label() -> None:
    canon = validate_label_mapping(
        {"entailment": 2, "neutral": 1, "contradiction": 0},
        {0: "contradiction", 1: "neutral", 2: "entailment"},
    )
    assert canon == (("contradiction", 0), ("entailment", 2), ("neutral", 1))

    with pytest.raises(NliCompatibilityError):
        validate_label_mapping({"entailment": 0, "neutral": 1})
    with pytest.raises(NliCompatibilityError):
        validate_label_mapping({"entailment": 0, "neutral": 0, "contradiction": 1})
    with pytest.raises(NliCompatibilityError):
        validate_label_mapping(
            {"entailment": 0, "neutral": 1, "contradiction": 2},
            {0: "contradiction", 1: "neutral", 2: "entailment"},
        )
    with pytest.raises(NliCompatibilityError):
        validate_label_mapping({"entailment": True, "neutral": 1, "contradiction": 2})


def test_effective_max_length_ignores_huge_hf_sentinel() -> None:
    tok = _FakeTokenizer(model_max_length=10**30)
    model = _FakeModel(id2label={0: "contradiction", 1: "neutral", 2: "entailment"}, logits=[], max_pos=512)
    assert effective_max_length(512, tok, model) == 512
    assert effective_max_length(256, tok, model) == 256
    model2 = _FakeModel(id2label={0: "contradiction", 1: "neutral", 2: "entailment"}, logits=[], max_pos=384)
    assert effective_max_length(512, tok, model2) == 384


def test_colab_adapter_label_mapping_no_truncation_counters_and_oom(v2_config) -> None:
    fake_torch = _FakeTorch()
    # Non-default ordering: 0=entailment, 1=neutral, 2=contradiction
    mapping = {"entailment": 0, "neutral": 1, "contradiction": 2}
    id2label = {0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}
    model = _FakeModel(id2label=id2label, logits=[[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    tok = _FakeTokenizer(model_max_length=512, token_width=12)
    det = _FakeDetector(model, tok, mapping, device="cpu")
    compat = make_compat(label_mapping=(("contradiction", 2), ("entailment", 0), ("neutral", 1)))

    scorer = ColabNliScorer(det, config=v2_config, compatibility=compat, torch_module=fake_torch)
    scores = scorer.score(["p1", "p2"], ["h1", "h2"])

    assert model.eval_called == 1
    assert tok.calls[0]["truncation"] is False
    assert tok.calls[0]["padding"] is True
    assert tok.calls[0]["add_special_tokens"] is True
    assert tok.calls[0]["return_tensors"] == "pt"
    assert scores[0].entailment > 0.98
    assert scores[1].contradiction > 0.98
    assert scorer.model_calls == 1
    assert scorer.scored_rows == 2
    assert scorer.pair_calls == 1

    # Overlength rejected BEFORE calling model
    tok.token_width = 513
    with pytest.raises(NliOverlengthError):
        scorer.score(["p1"], ["h1"])
    assert model.calls == 1

    # CUDA OOM translated to NliOomError and empty_cache called
    tok.token_width = 12
    model.raise_exc = _FakeOomError("CUDA out of memory")
    with pytest.raises(NliOomError):
        scorer.score(["p1"], ["h1"])
    assert fake_torch.empty_cache_calls == 1
    assert scorer.model_calls == 1  # forward raised before producing outputs
    assert scorer.pair_calls == 3


def test_colab_adapter_lazy_factory_and_compat_mismatch(v2_config) -> None:
    fake_torch = _FakeTorch()
    created = 0
    mapping = {"contradiction": 0, "neutral": 1, "entailment": 2}
    id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}

    def factory():
        nonlocal created
        created += 1
        return _FakeDetector(
            _FakeModel(id2label=id2label, logits=[[0.0, 0.0, 4.0]]),
            _FakeTokenizer(),
            mapping,
        )

    scorer = ColabNliScorer(
        detector_factory=factory,
        config=v2_config,
        compatibility=make_compat(),
        torch_module=fake_torch,
    )
    assert created == 0
    out = scorer.score(["p"], ["h"])
    assert created == 1
    assert out[0].entailment > 0.95

    # Mismatched compatibility label mapping rejected
    bad_compat = make_compat(label_mapping=(("contradiction", 2), ("entailment", 0), ("neutral", 1)))
    with pytest.raises(NliCompatibilityError):
        ColabNliScorer(
            factory(),
            config=v2_config,
            compatibility=bad_compat,
            torch_module=fake_torch,
        )

    # truncation=True rejected
    with pytest.raises(NliCompatibilityError):
        ColabNliScorer(
            factory(),
            config=v2_config,
            compatibility=make_compat(truncation=True),
            torch_module=fake_torch,
        )


def test_error_sanitization_collapses_whitespace_and_truncates(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    config = dataclasses.replace(v2_config, nli_reverse=False, nli_pair_retries=0)
    huge = "line1\nline2\t" + ("x" * 400)

    def handler(_p, _h, _n):
        raise RuntimeError(huge)

    obs = build_observations(claim, [passage], FakeScorer(handler), config, nlp=nlp)
    err = obs[0].nli_forward.error or ""
    assert "\n" not in err
    assert "\t" not in err
    assert err.endswith("...")
    assert len(err) < 300


# ---------------------------------------------------------------------------
# Review round 1 regressions
# ---------------------------------------------------------------------------


def test_cache_hit_requires_active_config_compatibility(v2_config, nlp) -> None:
    compat = make_compat()
    claim = make_claim("Vale employed 20 people in 2020.")
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    cache = NliCache(scope_id="s1", compatibility=compat)
    scorer = FakeScorer(default=NliScores(0.90, 0.05, 0.05005), compatibility=compat)

    _, first, _ = verify_claim(claim, [passage], scorer, v2_config, cache=cache, nlp=nlp)
    assert first.verdict is Verdict.SUPPORTED
    assert len(scorer.calls) == 2

    threshold_only = dataclasses.replace(v2_config, entailment_threshold=0.95)
    verify_claim(claim, [passage], scorer, threshold_only, cache=cache, nlp=nlp)
    assert len(scorer.calls) == 2

    strict = dataclasses.replace(v2_config, nli_sum_tolerance=1e-6)
    _, cached, _ = verify_claim(claim, [passage], scorer, strict, cache=cache, nlp=nlp)
    _, uncached, _ = verify_claim(claim, [passage], scorer, strict, nlp=nlp)
    assert cached.status is Status.INCOMPLETE
    assert cached == uncached

    for change in ({"nli_batch_size": 7}, {"nli_pair_retries": 3}, {"nli_max_length": 256}):
        before = len(scorer.calls)
        verify_claim(
            claim, [passage], scorer, dataclasses.replace(v2_config, **change), cache=cache, nlp=nlp
        )
        assert len(scorer.calls) == before + 2, change


@pytest.mark.parametrize("entry_point", ["build", "verify"])
def test_default_parser_load_failure_is_recorded_not_raised(
    v2_config, monkeypatch, entry_point
) -> None:
    def broken_load():
        raise OSError("model en_core_web_sm is missing")

    monkeypatch.setattr("src.v2.observe._load_spacy_nlp", broken_load)
    claim = make_claim("Vale employed 20 people in 2020.")
    passage = make_passage("p1", "Vale employed 20 people in 2020.")

    if entry_point == "build":
        obs = build_observations(claim, [passage], FakeScorer(), v2_config)
        decisions = ()
    else:
        obs, coherent, control = verify_claim(claim, [passage], FakeScorer(), v2_config)
        decisions = (coherent, control)

    assert obs[0].identity.status is MeasurementStatus.FAILED
    assert "en_core_web_sm is missing" in obs[0].identity.error
    for measurement in (obs[0].numeric, obs[0].grounding, obs[0].incompatibility):
        assert measurement.status is MeasurementStatus.UNAVAILABLE
    assert obs[0].nli_forward.status is MeasurementStatus.SUCCESS
    for decision in decisions:
        assert decision.status is Status.INCOMPLETE
        assert ReasonCode.PROCESSING_FAILURE in decision.reason_codes


def test_cache_jsonl_round_trips_unicode_line_separators(v2_config, nlp, tmp_path) -> None:
    compat = make_compat()
    claim = make_claim("Vale employed 20 people in 2020.")
    passages = [
        make_passage(f"p{i}", f"Vale employed{separator}20 people in 2020.", start=i * 100)
        for i, separator in enumerate(("\u2028", "\u2029", "\u0085"))
    ]
    cache = NliCache(scope_id="s1", compatibility=compat)
    build_observations(
        claim, passages, FakeScorer(compatibility=compat), v2_config, cache=cache, nlp=nlp
    )

    imported = NliCache(scope_id="s1", compatibility=compat)
    assert imported.import_jsonl(cache.export_jsonl()) == len(cache)
    loaded = NliCache(scope_id="s1", compatibility=compat)
    assert loaded.load_jsonl(cache.save_jsonl(tmp_path / "cache.jsonl")) == len(cache)
    for restored in (imported, loaded):
        assert restored.export_jsonl() == cache.export_jsonl()


def _rejects_blank_premise(premises, _hypotheses, _call):
    if any(not premise.strip() for premise in premises):
        raise NliInputError("premise must be a non-empty string", stage="preflight")
    return [NliScores(0.90, 0.05, 0.05) for _ in premises]


@pytest.mark.parametrize("handler", [None, _rejects_blank_premise])
def test_whitespace_passage_with_cache_matches_uncached(v2_config, nlp, handler) -> None:
    compat = make_compat()
    claim = make_claim("Vale employed 20 people in 2020.")
    passage = make_passage("p1", "   ")
    cache = NliCache(scope_id="s1", compatibility=compat)

    cached = verify_claim(
        claim, [passage], FakeScorer(handler, compatibility=compat), v2_config, cache=cache, nlp=nlp
    )
    uncached = verify_claim(
        claim, [passage], FakeScorer(handler, compatibility=compat), v2_config, nlp=nlp
    )

    assert cached == uncached


def test_duplicate_passages_share_one_attempt_history(v2_config, nlp) -> None:
    claim = make_claim("Vale employed 20 people in 2020.")
    passage = make_passage("p1", "Vale employed 20 people in 2020.")
    twin = make_passage("p2", "Vale employed 20 people in 2020.", start=100)
    config = dataclasses.replace(v2_config, nli_reverse=False, nli_batch_size=1)

    def handler(premises, _hypotheses, call):
        if call == 1:
            raise NliOomError("CUDA out of memory")
        return [NliScores(0.90, 0.05, 0.05) for _ in premises]

    observations, coherent, control = verify_claim(
        claim, [passage, passage], FakeScorer(handler), config, nlp=nlp
    )
    assert [o.passage_id for o in observations] == ["p1", "p1"]
    assert observations[0] == observations[1]
    assert observations[0].nli_forward.status is MeasurementStatus.RECOVERED
    assert coherent.status is Status.COMPLETE and control.status is Status.COMPLETE

    distinct, _, _ = verify_claim(claim, [passage, twin], FakeScorer(handler), config, nlp=nlp)
    assert [o.nli_forward.status for o in distinct] == [
        MeasurementStatus.RECOVERED,
        MeasurementStatus.SUCCESS,
    ]


def test_competing_referents_unbind_passage_numeric_subjects(v2_config, nlp) -> None:
    claim = make_claim("IBM employed 20 people.")
    passage = make_passage(
        "p1",
        "International Business Machines (IBM) met. Innovative Bio Mechanics (IBM) met. "
        "IBM employed 35 people.",
    )

    (obs,), coherent, _ = verify_claim(claim, [passage], FakeScorer(), v2_config, nlp=nlp)

    assert obs.numeric.value.state is NumericState.UNRESOLVED
    assert "unbound subject" in obs.numeric.value.facts[0].rationale
    assert obs.incompatibility.value.proven is False
    assert coherent.verdict is not Verdict.CONTRADICTED


@pytest.mark.parametrize(
    ("claim_text", "passage_text"),
    [
        # 3: competing referents
        (
            "IBM signed the Vale agreement.",
            "International Business Machines (IBM) met. Innovative Bio Mechanics (IBM) met. "
            "IBM signed the Vale agreement.",
        ),
        # 5: fronted temporal
        ("In 2020, Vale employed 20 people.", "Vale employed 20 people in 2019."),
        # 6: unattached temporal
        ("Vale won in 2020.", "Vale won in 2019."),
        # 7: directional year
        ("Vale was founded in 1990.", "Vale was founded by 1995."),
        # 8: different predicate
        ("Vale fired 35 people.", "Vale employed 20 people."),
    ],
)
def test_review_findings_are_never_supported_end_to_end(
    v2_config, nlp, claim_text, passage_text
) -> None:
    _, coherent, _ = verify_claim(
        make_claim(claim_text),
        [make_passage("p1", passage_text)],
        FakeScorer(),
        v2_config,
        nlp=nlp,
    )

    assert coherent.verdict is not Verdict.SUPPORTED


@pytest.mark.parametrize(
    ("claim_text", "passage_text"),
    [
        # 13: clause disjunction
        (
            "Ada Lin signed the Vale agreement.",
            "Ada Lin did not sign the Vale agreement or Ben Lin lied.",
        ),
        # 14: unexpanded initialism
        (
            "International Business Machines signed the Vale agreement.",
            "IBM was the only signer of the Vale agreement.",
        ),
    ],
)
def test_review_findings_never_prove_contradiction_end_to_end(
    v2_config, nlp, claim_text, passage_text
) -> None:
    (obs,), coherent, _ = verify_claim(
        make_claim(claim_text),
        [make_passage("p1", passage_text)],
        FakeScorer(default=NliScores(0.05, 0.90, 0.05)),
        v2_config,
        nlp=nlp,
    )

    assert obs.incompatibility.value.proven is False
    assert coherent.verdict is not Verdict.CONTRADICTED


def test_elided_range_scale_mismatch_reaches_the_observation(v2_config, nlp) -> None:
    # 9: the range is $5m-$10m, so $1m is a numeric mismatch
    (obs,), coherent, _ = verify_claim(
        make_claim("Vale earned between $5 and $10 million."),
        [make_passage("p1", "Vale earned $1 million.")],
        FakeScorer(),
        v2_config,
        nlp=nlp,
    )

    assert obs.numeric.value.state is NumericState.MISMATCH
    assert coherent.verdict is not Verdict.SUPPORTED


def test_bounded_relation_equivalent_is_supported_end_to_end(v2_config, nlp) -> None:
    # 4: identity folds the same relation equivalents as numeric binding
    _, coherent, _ = verify_claim(
        make_claim("Vale was founded in 1990."),
        [make_passage("p1", "Vale was established in 1990.")],
        FakeScorer(),
        v2_config,
        nlp=nlp,
    )

    assert coherent.verdict is Verdict.SUPPORTED


# ---------------------------------------------------------------------------
# Review round 2 regressions
# ---------------------------------------------------------------------------


_FAKE_MAPPING = {"contradiction": 0, "neutral": 1, "entailment": 2}


def _fake_detector(*, max_pos: int = 512, tok_max: int = 512, token_width: int = 8):
    id2label = {index: label for label, index in _FAKE_MAPPING.items()}
    model = _FakeModel(id2label=id2label, logits=[[0.0, 0.0, 6.0]], max_pos=max_pos)
    tokenizer = _FakeTokenizer(model_max_length=tok_max, token_width=token_width)
    return _FakeDetector(model, tokenizer, _FAKE_MAPPING)


@pytest.mark.parametrize(
    "mismatch",
    [
        {"max_length": 256},
        {"batch_size": 7},
        {"pair_retries": 3},
        {"sum_tolerance": 0.001},
    ],
)
def test_adapter_rejects_metadata_that_differs_from_config(v2_config, mismatch) -> None:
    with pytest.raises(NliCompatibilityError):
        ColabNliScorer(
            _fake_detector(), config=v2_config, compatibility=make_compat(**mismatch)
        )


@pytest.mark.parametrize("window", [{"max_pos": 384}, {"tok_max": 384}])
def test_adapter_rejects_a_narrower_detector_window_at_bind_time(
    v2_config, nlp, window
) -> None:
    with pytest.raises(NliCompatibilityError):
        ColabNliScorer(_fake_detector(**window), config=v2_config, compatibility=make_compat())

    lazy = ColabNliScorer(
        detector_factory=lambda: _fake_detector(**window),
        config=v2_config,
        compatibility=make_compat(),
        torch_module=_FakeTorch(),
    )
    text = "Vale employed 20 people."
    with pytest.raises(NliCompatibilityError):
        verify_claim(make_claim(text), [make_passage("p1", text)], lazy, v2_config, nlp=nlp)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("scorer_max_length", [512, 256])
def test_active_max_length_is_enforced_on_the_adapter(
    v2_config, nlp, cached, scorer_max_length
) -> None:
    active = dataclasses.replace(v2_config, nli_max_length=256)
    bound = dataclasses.replace(v2_config, nli_max_length=scorer_max_length)
    compat = make_compat(max_length=scorer_max_length)
    detector = _fake_detector(token_width=300)
    scorer = ColabNliScorer(
        detector, config=bound, compatibility=compat, torch_module=_FakeTorch()
    )
    cache = NliCache(scope_id="s1", compatibility=compat) if cached else None
    text = "Vale employed 20 people."

    (obs,), decision, _ = verify_claim(
        make_claim(text), [make_passage("p1", text)], scorer, active, cache=cache, nlp=nlp
    )

    assert detector.model.calls == 0
    assert decision.status is Status.INCOMPLETE
    assert "NliOverlengthError" in obs.nli_forward.error


@pytest.mark.parametrize(
    ("claim_text", "passage_text"),
    [
        # 2: a later clause's fronted date
        (
            "Vale employed 20 people in 2020.",
            "Vale employed 20 people, but in 2020 Vale employed 35 people.",
        ),
        # 3: directional quarter
        ("Vale employed 20 people in Q1 2021.", "Vale employed 20 people by Q1 2021."),
        # 4: different metric
        ("Vale's revenue rose 10%.", "Vale's profit rose 10%."),
        # 5: different named participant
        ("Vale paid Ada $5 million.", "Vale paid Ben $7 million."),
        # 6: comma/or chain
        ("Vale employed 20 people.", "Vale employed 35 people, 25 people or 20 people."),
        # 7: trailing bound
        ("Vale employed 20 people.", "Vale employed 35 people or fewer."),
        # 8: glued dash range
        ("Vale weighs 6kg.", "Vale weighs 5-7kg."),
        # 9: spaced letter after a currency amount
        ("Vale raised $5 M.", "Vale raised €5 M."),
        # 10: level versus change
        ("Vale's revenue declined 10%.", "Vale's revenue declined to 30%."),
    ],
)
def test_round2_counterexamples_are_insufficient_end_to_end(
    v2_config, nlp, claim_text, passage_text
) -> None:
    _, decision, _ = verify_claim(
        make_claim(claim_text),
        [make_passage("p1", passage_text)],
        FakeScorer(),
        v2_config,
        nlp=nlp,
    )

    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE


def test_identity_and_quantity_cannot_come_from_different_participants(v2_config, nlp) -> None:
    (obs,), coherent, _ = verify_claim(
        make_claim("Vale paid Ada $5 million in 2020."),
        [
            make_passage(
                "p1",
                "Vale paid Ada $7 million in 2019. Vale paid Ben $5 million in 2020.",
            )
        ],
        FakeScorer(),
        v2_config,
        nlp=nlp,
    )

    assert obs.numeric.value.state is NumericState.UNRESOLVED
    assert coherent.verdict is not Verdict.SUPPORTED


@pytest.mark.parametrize(
    ("claim_text", "passage_text"),
    [
        (
            "Vale paid Ada $5 million.",
            "Ada Lin, also known as Ada, is a vendor. Vale paid Ada Lin $5 million.",
        ),
        (
            "Vale paid Ada Lin $5 million.",
            "Ada Lin, also known as Ada, is a vendor. Vale paid Ada $5 million.",
        ),
        (
            "Ada Lin, also known as Ada, is a vendor. Vale paid Ada $5 million.",
            "Vale paid Ada $5 million.",
        ),
    ],
)
def test_alias_linked_recipient_still_matches(v2_config, nlp, claim_text, passage_text) -> None:
    (obs,), _, _ = verify_claim(
        make_claim(claim_text),
        [make_passage("p1", passage_text)],
        FakeScorer(),
        v2_config,
        nlp=nlp,
    )

    assert obs.numeric.value.state is NumericState.MATCH


def test_competing_referent_recipient_is_unbound(v2_config, nlp) -> None:
    passage = (
        "Ada Lin, also known as Ada, is a vendor. Ada Ray, also known as Ada, is a buyer. "
        "Vale paid Ada $5 million."
    )
    (obs,), _, _ = verify_claim(
        make_claim("Vale paid Ada $5 million."),
        [make_passage("p1", passage)],
        FakeScorer(),
        v2_config,
        nlp=nlp,
    )

    assert obs.numeric.value.state is NumericState.UNRESOLVED
