"""Tests for V2 Coherent passage rules and claim fusion (T2a)."""

from __future__ import annotations

import dataclasses
import math
import random

import pytest

from src.v2 import (
    DiagnosticSignal,
    Mode,
    NumericState,
    ReasonCode,
    Status,
    Verdict,
    dumps,
)
from src.v2.fusion import decide


@pytest.mark.hd("HD-001")
def test_direct_support(v2_config, make_observation):
    decision = decide(make_observation().claim, [make_observation("p1")], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.SUPPORTED
    assert decision.supporting_evidence == ("p1",)
    assert decision.primary_supporting_evidence == "p1"
    assert decision.contradicting_evidence == ()
    assert ReasonCode.DIRECT_SUPPORT in decision.reason_codes
    assert decision.configuration_version == v2_config.version
    assert decision.rationale


@pytest.mark.hd("HD-002")
def test_direct_contradiction(v2_config, make_observation):
    obs = make_observation(
        "p1", entailment=0.05, contradiction=0.90, neutral=0.05, incompatible=True
    )
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.CONTRADICTED
    assert decision.contradicting_evidence == ("p1",)
    assert decision.primary_contradicting_evidence == "p1"
    assert decision.supporting_evidence == ()
    assert ReasonCode.DIRECT_CONTRADICTION in decision.reason_codes


@pytest.mark.hd("HD-003")
def test_related_entities_only_are_insufficient(v2_config, make_observation):
    obs = make_observation(
        "p1",
        entailment=0.55,
        contradiction=0.05,
        neutral=0.40,
        grounding=0.70,
        identity_resolved=True,
    )
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.supporting_evidence == ()
    assert ReasonCode.INSUFFICIENT_ENTAILMENT in decision.reason_codes


@pytest.mark.hd("HD-004")
def test_separate_support_and_contradiction_give_conflict(v2_config, make_observation):
    support = make_observation("p_sup", entailment=0.90, grounding=0.80)
    contra = make_observation(
        "p_con", entailment=0.05, contradiction=0.88, neutral=0.07, incompatible=True
    )
    decision = decide(support.claim, [support, contra], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.CONFLICTING_EVIDENCE
    assert decision.supporting_evidence == ("p_sup",)
    assert decision.contradicting_evidence == ("p_con",)
    assert decision.primary_supporting_evidence == "p_sup"
    assert decision.primary_contradicting_evidence == "p_con"
    assert {
        ReasonCode.DIRECT_SUPPORT,
        ReasonCode.DIRECT_CONTRADICTION,
        ReasonCode.CONFLICTING_SOURCES,
    } <= set(decision.reason_codes)
    assert "p_sup" in decision.rationale and "p_con" in decision.rationale


@pytest.mark.hd("HD-005")
def test_entailment_and_grounding_in_different_passages_insufficient(v2_config, make_observation):
    a = make_observation("p_a", entailment=0.91, grounding=0.35)
    b = make_observation("p_b", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.79)
    decision = decide(a.claim, [a, b], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.supporting_evidence == ()
    assert ReasonCode.DIRECT_SUPPORT not in decision.reason_codes


@pytest.mark.hd("HD-008")
def test_numeric_mismatch_prevents_support(v2_config, make_observation):
    obs = make_observation(
        "p1", entailment=0.92, grounding=0.90, numeric_state=NumericState.MISMATCH
    )
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert ReasonCode.NUMERIC_MISMATCH in decision.reason_codes


@pytest.mark.parametrize(
    "state",
    [
        NumericState.PARTIAL_MATCH,
        NumericState.UNRESOLVED,
    ],
)
def test_non_qualifying_numeric_states_prevent_support(v2_config, make_observation, state):
    obs = make_observation("p1", numeric_state=state)
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert ReasonCode.NUMERIC_UNRESOLVED in decision.reason_codes


@pytest.mark.hd("HD-010")
def test_neutral_dominant_nli_gives_no_decisive_vote(v2_config, make_observation):
    obs = make_observation("p1", entailment=0.20, contradiction=0.10, neutral=0.70)
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.supporting_evidence == ()
    assert decision.contradicting_evidence == ()
    assert ReasonCode.NEUTRAL_EVIDENCE in decision.reason_codes


@pytest.mark.hd("HD-011")
def test_contradiction_from_bm25_only_evidence_without_scores(v2_config, make_observation):
    obs = make_observation(
        "p_bm25",
        entailment=0.05,
        contradiction=0.85,
        neutral=0.10,
        incompatible=True,
        retrieval_source="bm25",
        retrieval_scores={},
    )
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.verdict is Verdict.CONTRADICTED
    assert decision.contradicting_evidence == ("p_bm25",)


@pytest.mark.hd("HD-013")
def test_adding_unrelated_neutral_passage_keeps_supported(v2_config, make_observation):
    support = make_observation("p1")
    neutral = make_observation("p2", entailment=0.10, contradiction=0.10, neutral=0.80)
    decision = decide(support.claim, [support, neutral], v2_config, Mode.COHERENT)

    assert decision.verdict is Verdict.SUPPORTED
    assert decision.supporting_evidence == ("p1",)


@pytest.mark.hd("HD-016")
def test_empty_evidence_gives_insufficient_with_no_evidence(v2_config, make_observation):
    claim = make_observation("p1").claim
    decision = decide(claim, [], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.reason_codes == (ReasonCode.NO_EVIDENCE,)
    assert decision.supporting_evidence == ()
    assert decision.contradicting_evidence == ()


@pytest.mark.hd("HD-017")
def test_required_forward_nli_failure_on_one_candidate_is_incomplete(v2_config, make_observation):
    support = make_observation("p1")
    broken = make_observation("p2", forward_status="failed", forward_error="NLI timeout")
    decision = decide(support.claim, [support, broken], v2_config, Mode.COHERENT)

    assert decision.status is Status.INCOMPLETE
    assert decision.verdict is None
    assert decision.supporting_evidence == ()
    assert decision.contradicting_evidence == ()
    assert decision.primary_supporting_evidence is None
    assert decision.primary_contradicting_evidence is None
    assert decision.reason_codes == (ReasonCode.PROCESSING_FAILURE,)
    assert any(reason.passage_id == "p2" for reason in decision.passage_reasons)


def test_grounding_missing_feature_and_undefined_score_prevent_support(v2_config, make_observation):
    undefined = make_observation("p_undef", grounding=None, entailment=0.95)
    real_zero = make_observation("p_zero", grounding=0.0, entailment=0.95)
    decision = decide(undefined.claim, [undefined, real_zero], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert {r.code for r in decision.passage_reasons if r.passage_id == "p_undef"} == {
        ReasonCode.NO_APPLICABLE_GROUNDING
    }


def test_insufficient_grounding_code_when_entailment_passes(v2_config, make_observation):
    obs = make_observation("p1", entailment=0.90, grounding=0.40)
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert ReasonCode.INSUFFICIENT_GROUNDING in decision.reason_codes


@pytest.mark.hd("HD-048")
def test_thresholds_compare_unrounded_scores(v2_config, make_observation):
    # Entailment strictly above 0.65, grounding strictly above 0.60.
    e_pass = math.nextafter(v2_config.entailment_threshold, 1.0)
    g_pass = math.nextafter(v2_config.grounding_threshold, 1.0)
    passing = make_observation("p_pass", entailment=e_pass, grounding=g_pass)
    at_e = make_observation("p_e", entailment=v2_config.entailment_threshold, grounding=0.90)
    at_g = make_observation("p_g", entailment=0.90, grounding=v2_config.grounding_threshold)
    just_below_e = make_observation(
        "p_low", entailment=math.nextafter(v2_config.entailment_threshold, 0.0), grounding=0.90
    )
    claim = passing.claim

    assert decide(claim, [passing], v2_config, Mode.COHERENT).verdict is Verdict.SUPPORTED
    assert decide(claim, [at_e], v2_config, Mode.COHERENT).verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decide(claim, [at_g], v2_config, Mode.COHERENT).verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decide(claim, [just_below_e], v2_config, Mode.COHERENT).verdict is Verdict.INSUFFICIENT_EVIDENCE

    c_pass = math.nextafter(v2_config.contradiction_threshold, 1.0)
    contra_pass = make_observation(
        "c_pass", entailment=0.05, contradiction=c_pass, neutral=0.10, incompatible=True
    )
    contra_at = make_observation(
        "c_at",
        entailment=0.05,
        contradiction=v2_config.contradiction_threshold,
        neutral=0.10,
        incompatible=True,
    )
    assert decide(claim, [contra_pass], v2_config, Mode.COHERENT).verdict is Verdict.CONTRADICTED
    assert decide(claim, [contra_at], v2_config, Mode.COHERENT).verdict is Verdict.INSUFFICIENT_EVIDENCE


@pytest.mark.hd("HD-049")
def test_neutrality_ceiling_inclusive_and_top_ties_cast_no_vote(v2_config, make_observation):
    at_ceiling = make_observation(
        "n_at",
        entailment=0.05,
        contradiction=0.70,
        neutral=v2_config.neutrality_ceiling,
        incompatible=True,
    )
    above_ceiling = make_observation(
        "n_above",
        entailment=0.05,
        contradiction=0.70,
        neutral=math.nextafter(v2_config.neutrality_ceiling, 1.0),
        incompatible=True,
    )
    claim = at_ceiling.claim

    assert decide(claim, [at_ceiling], v2_config, Mode.COHERENT).verdict is Verdict.CONTRADICTED
    above = decide(claim, [above_ceiling], v2_config, Mode.COHERENT)
    assert above.verdict is Verdict.INSUFFICIENT_EVIDENCE

    low_config = dataclasses.replace(
        v2_config, entailment_threshold=0.30, contradiction_threshold=0.30
    )
    for tie_scores in ((0.40, 0.40, 0.20), (0.40, 0.20, 0.40), (0.20, 0.40, 0.40)):
        e, c, n = tie_scores
        tied = make_observation("tied", entailment=e, contradiction=c, neutral=n, incompatible=True)
        decision = decide(claim, [tied], low_config, Mode.COHERENT)
        assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert decision.supporting_evidence == ()
        assert decision.contradicting_evidence == ()


@pytest.mark.hd("HD-014")
def test_order_invariance_with_shuffled_inputs(v2_config, make_observation):
    observations = [
        make_observation("p1"),
        make_observation("p2", entailment=0.80, grounding=0.75),
        make_observation("p3", entailment=0.05, contradiction=0.85, neutral=0.10, incompatible=True),
        make_observation("p4", entailment=0.20, neutral=0.75),
        make_observation("p5", identity_resolved=False),
    ]
    baseline = decide(observations[0].claim, observations, v2_config, Mode.COHERENT)
    assert baseline.verdict is Verdict.CONFLICTING_EVIDENCE

    rng = random.Random(20261231)
    for _ in range(50):
        shuffled = list(observations)
        rng.shuffle(shuffled)
        assert decide(observations[0].claim, shuffled, v2_config, Mode.COHERENT) == baseline


def test_ranking_and_deterministic_id_ties(v2_config, make_observation):
    # Support rank = entailment * grounding; tie between p1 and p2 broken by ID.
    equal_a = make_observation("p1", entailment=0.80, grounding=0.80)
    equal_b = make_observation("p2", entailment=0.80, grounding=0.80)
    weaker = make_observation("p3", entailment=0.70, grounding=0.70)
    decision = decide(equal_a.claim, [weaker, equal_b, equal_a], v2_config, Mode.COHERENT)

    assert decision.supporting_evidence == ("p1", "p2", "p3")
    assert decision.primary_supporting_evidence == "p1"

    contra_high = make_observation(
        "c_high", entailment=0.05, contradiction=0.95, neutral=0.02, incompatible=True
    )
    contra_low = make_observation(
        "c_low", entailment=0.05, contradiction=0.75, neutral=0.05, incompatible=True
    )
    contra_tie = make_observation(
        "c_tie", entailment=0.05, contradiction=0.75, neutral=0.05, incompatible=True
    )
    conflicting = decide(
        contra_high.claim, [contra_low, contra_high, contra_tie], v2_config, Mode.COHERENT
    )
    assert conflicting.verdict is Verdict.CONTRADICTED
    assert conflicting.contradicting_evidence == ("c_high", "c_low", "c_tie")
    assert conflicting.primary_contradicting_evidence == "c_high"

    tie_only = decide(
        contra_low.claim, [contra_tie, contra_low], v2_config, Mode.COHERENT
    )
    assert tie_only.primary_contradicting_evidence == "c_low"


@pytest.mark.hd("HD-018")
def test_intrinsic_metadata_unavailable_keeps_verdict(v2_config, make_observation):
    supported = decide(make_observation("p1").claim, [make_observation("p1")], v2_config, Mode.COHERENT)
    with_unavailable = dataclasses.replace(
        supported,
        diagnostic_signals=(DiagnosticSignal("intrinsic_uncertainty", None, status="unavailable"),),
    )
    assert supported.diagnostic_signals == ()
    assert with_unavailable.verdict is Verdict.SUPPORTED
    assert with_unavailable.supporting_evidence == ("p1",)

    contra = make_observation(
        "c1", entailment=0.05, contradiction=0.90, neutral=0.05, incompatible=True
    )
    contradicted = decide(contra.claim, [contra], v2_config, Mode.COHERENT)
    contradicted_with_signal = dataclasses.replace(
        contradicted,
        diagnostic_signals=(DiagnosticSignal("intrinsic_uncertainty", 0.01),),
    )
    assert contradicted_with_signal.verdict is Verdict.CONTRADICTED


@pytest.mark.hd("HD-019")
def test_self_agreement_cannot_override_verdict(v2_config, make_observation):
    supported = decide(make_observation("p1").claim, [make_observation("p1")], v2_config, Mode.COHERENT)
    with_self_agreement = dataclasses.replace(
        supported,
        diagnostic_signals=(
            DiagnosticSignal("self_agreement", 0.0, status="available", detail="answers disagree"),
        ),
    )
    assert with_self_agreement.verdict is Verdict.SUPPORTED
    assert with_self_agreement.supporting_evidence == ("p1",)


@pytest.mark.hd("HD-020")
def test_multi_hop_composition_across_passages_not_supported(v2_config, make_observation):
    a = make_observation("p_a", entailment=0.55, grounding=0.80)
    b = make_observation("p_b", entailment=0.55, grounding=0.80)
    decision = decide(a.claim, [a, b], v2_config, Mode.COHERENT)
    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize(
    "field",
    ["nli_forward", "grounding", "identity", "numeric", "incompatibility"],
)
@pytest.mark.parametrize("status", ["failed", "unavailable"])
def test_any_required_measurement_failure_makes_whole_claim_incomplete(
    v2_config, make_observation, field, status
):
    support = make_observation("good")
    key = "forward_status" if field == "nli_forward" else f"{field}_status"
    broken = make_observation("bad", **{key: status})
    decision = decide(support.claim, [support, broken], v2_config, Mode.COHERENT)

    assert decision.status is Status.INCOMPLETE
    assert decision.verdict is None
    assert decision.reason_codes == (ReasonCode.PROCESSING_FAILURE,)
    assert [r.passage_id for r in decision.passage_reasons] == ["bad"]


def test_unavailable_grounding_feature_is_a_required_failure(v2_config, make_observation):
    broken = make_observation("p_bad", feature_unavailable=True)
    decision = decide(broken.claim, [broken], v2_config, Mode.COHERENT)
    assert decision.status is Status.INCOMPLETE


def test_reverse_nli_failure_and_recovered_forward_are_accepted(v2_config, make_observation):
    obs = make_observation("p1", reverse_status="failed", grounding_status="recovered")
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)
    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.SUPPORTED


def test_contradiction_votes_extend_beyond_support_pool(v2_config, make_observation):
    # Excluded from the support pool (numeric mismatch), yet still contradicts.
    obs = make_observation(
        "p_out",
        entailment=0.05,
        contradiction=0.92,
        neutral=0.03,
        incompatible=True,
        numeric_state=NumericState.MISMATCH,
    )
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)
    assert decision.verdict is Verdict.CONTRADICTED
    assert decision.contradicting_evidence == ("p_out",)


def test_unproven_incompatibility_with_high_nli_does_not_contradict(v2_config, make_observation):
    obs = make_observation(
        "p1", entailment=0.05, contradiction=0.92, neutral=0.03, incompatible=False
    )
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.contradicting_evidence == ()
    assert ReasonCode.INCOMPATIBILITY_UNPROVEN in decision.reason_codes


def test_identity_unresolved_blocks_pool_with_reason(v2_config, make_observation):
    obs = make_observation("p1", identity_resolved=False, grounding=0.95)
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)

    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert ReasonCode.IDENTITY_UNRESOLVED in decision.reason_codes


def test_numeric_reason_codes_carry_onto_passage(v2_config, make_observation):
    obs = make_observation(
        "p1",
        numeric_state=NumericState.UNRESOLVED,
        numeric_reason_codes=(ReasonCode.COMPETING_VALUES,),
    )
    decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)
    assert ReasonCode.COMPETING_VALUES in decision.reason_codes


@pytest.mark.hd("HD-015")
def test_exact_duplicate_observations_add_no_weight(v2_config, make_observation):
    obs = make_observation("p1")
    single = decide(obs.claim, [obs], v2_config, Mode.COHERENT)
    doubled = decide(obs.claim, [obs, obs], v2_config, Mode.COHERENT)
    assert single == doubled


def test_invalid_inputs_raise_value_error(v2_config, make_observation):
    base = make_observation("p1")

    other_claim = dataclasses.replace(base.claim, claim_id="c_other")
    with pytest.raises(ValueError):
        decide(base.claim, [dataclasses.replace(base, claim=other_claim)], v2_config, Mode.COHERENT)

    rewritten_claim = dataclasses.replace(base.claim, original_text="A different statement.")
    with pytest.raises(ValueError):
        decide(base.claim, [dataclasses.replace(base, claim=rewritten_claim)], v2_config, Mode.COHERENT)

    same_id_other_text = make_observation("p1", text="Different passage text entirely.")
    with pytest.raises(ValueError):
        decide(base.claim, [base, same_id_other_text], v2_config, Mode.COHERENT)

    same_id_other_scores = make_observation("p1", entailment=0.71)
    with pytest.raises(ValueError):
        decide(base.claim, [base, same_id_other_scores], v2_config, Mode.COHERENT)


def test_unknown_mode_rejected(v2_config, make_observation):
    claim = make_observation("p1").claim
    with pytest.raises(ValueError):
        decide(claim, [], v2_config, "not-a-mode")


def test_decisions_depend_on_config_thresholds(v2_config, make_observation):
    obs = make_observation("p1", entailment=0.80, grounding=0.80)
    claim = obs.claim

    strict_entail = dataclasses.replace(v2_config, entailment_threshold=0.85)
    strict_ground = dataclasses.replace(v2_config, grounding_threshold=0.85)
    assert decide(claim, [obs], strict_entail, Mode.COHERENT).verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decide(claim, [obs], strict_ground, Mode.COHERENT).verdict is Verdict.INSUFFICIENT_EVIDENCE

    contra = make_observation(
        "c1", entailment=0.05, contradiction=0.70, neutral=0.25, incompatible=True
    )
    high_c = dataclasses.replace(v2_config, contradiction_threshold=0.75)
    strict_neutral = dataclasses.replace(v2_config, neutrality_ceiling=0.20)
    assert decide(contra.claim, [contra], v2_config, Mode.COHERENT).verdict is Verdict.CONTRADICTED
    assert decide(contra.claim, [contra], high_c, Mode.COHERENT).verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decide(contra.claim, [contra], strict_neutral, Mode.COHERENT).verdict is Verdict.INSUFFICIENT_EVIDENCE


def test_serialized_decision_replay_is_identical(v2_config, make_observation):
    from src.v2 import V2Decision, loads

    a = make_observation("p_a")
    b = make_observation("p_b", entailment=0.70, grounding=0.70)
    first = decide(a.claim, [b, a], v2_config, Mode.COHERENT)
    second = decide(a.claim, [a, b], v2_config, Mode.COHERENT)

    assert dumps(first) == dumps(second)
    assert loads(dumps(first), V2Decision) == first


@pytest.mark.parametrize(
    ("b_entailment", "b_neutral"),
    [(0.55, 0.40), (0.01, 0.97)],
    ids=["weak-entailment", "neutral"],
)
def test_claim_reasons_do_not_deny_entailment_another_passage_passed(
    v2_config, make_observation, b_entailment, b_neutral
):
    a = make_observation("p_a", entailment=0.90, grounding=0.35)
    b = make_observation(
        "p_b",
        entailment=b_entailment,
        contradiction=0.02,
        neutral=b_neutral,
        grounding=0.79,
    )
    decision = decide(a.claim, [a, b], v2_config, Mode.COHERENT)

    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.reason_codes == (ReasonCode.INSUFFICIENT_GROUNDING,)
    b_code = (
        ReasonCode.NEUTRAL_EVIDENCE if b_neutral > 0.5 else ReasonCode.INSUFFICIENT_ENTAILMENT
    )
    assert [(r.passage_id, r.code) for r in decision.passage_reasons] == [
        ("p_a", ReasonCode.INSUFFICIENT_GROUNDING),
        ("p_b", b_code),
    ]


@pytest.mark.parametrize("mode", list(Mode))
def test_mixed_knowledge_base_versions_are_rejected(v2_config, make_observation, mode):
    a = make_observation("p_a", source_version="kb-v1")
    b = make_observation("p_b", source_version="kb-v2")

    with pytest.raises(ValueError, match="source_version"):
        decide(a.claim, [a, b], v2_config, mode)
