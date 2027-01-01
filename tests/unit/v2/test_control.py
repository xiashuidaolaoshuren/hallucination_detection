"""Tests for V2 Independent Control (T2b, HD-V2-001 §15.2)."""

from __future__ import annotations

import random

import pytest

from src.v2 import Mode, NumericState, ReasonCode, Status, Verdict
from src.v2.fusion import decide


def _coherent_and_control(claim, observations, config):
    coherent = decide(claim, observations, config, Mode.COHERENT)
    control = decide(claim, observations, config, Mode.INDEPENDENT_CONTROL)
    return coherent, control


@pytest.mark.hd("HD-059")
def test_split_support_is_control_supported_but_coherent_insufficient(v2_config, make_observation):
    # A passes entailment only; B passes grounding only; no contradiction.
    a = make_observation("p_a", entailment=0.91, grounding=0.35)
    b = make_observation("p_b", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.79)

    coherent, control = _coherent_and_control(a.claim, [a, b], v2_config)

    assert coherent.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert control.verdict is Verdict.SUPPORTED
    assert control.status is Status.COMPLETE
    assert control.supporting_evidence == ()
    assert control.primary_supporting_evidence is None
    assert ReasonCode.SPLIT_CONTRIBUTORS in control.reason_codes
    assert ReasonCode.DIRECT_SUPPORT not in control.reason_codes
    contributors = control.control_contributors
    assert contributors is not None
    assert contributors.split_only is True
    assert contributors.same_passage_support is False
    assert contributors.entailment.passage_id == "p_a"
    assert contributors.grounding.passage_id == "p_b"
    assert contributors.contradicting_evidence == ()
    split_reasons = {r.passage_id for r in control.passage_reasons if r.code is ReasonCode.SPLIT_CONTRIBUTORS}
    assert split_reasons == {"p_a", "p_b"}
    assert ReasonCode.DIRECT_SUPPORT not in {r.code for r in control.passage_reasons}


@pytest.mark.hd("HD-060")
def test_grounding_contributor_that_contradicts_gives_control_conflict(v2_config, make_observation):
    a = make_observation("p_a", entailment=0.91, grounding=0.35)
    b = make_observation(
        "p_b", entailment=0.05, contradiction=0.88, neutral=0.07, grounding=0.79, incompatible=True
    )

    coherent, control = _coherent_and_control(a.claim, [a, b], v2_config)

    assert coherent.verdict is Verdict.CONTRADICTED
    assert coherent.supporting_evidence == ()
    assert control.verdict is Verdict.CONFLICTING_EVIDENCE
    assert control.supporting_evidence == ()
    assert control.contradicting_evidence == ("p_b",)
    contributors = control.control_contributors
    assert contributors is not None
    assert contributors.grounding.passage_id == "p_b"
    assert contributors.contradicting_evidence == ("p_b",)
    assert contributors.split_only is True
    assert ReasonCode.SPLIT_CONTRIBUTORS in control.reason_codes
    assert ReasonCode.DIRECT_SUPPORT not in control.reason_codes
    assert ReasonCode.CONFLICTING_SOURCES in control.reason_codes


@pytest.mark.hd("HD-061")
def test_distinct_maximising_ids_with_a_both_passing_passage_are_not_split(v2_config, make_observation):
    a = make_observation("p_a", entailment=0.95, grounding=0.40)  # entailment only
    b = make_observation("p_b", entailment=0.05, contradiction=0.02, neutral=0.93, grounding=0.90)
    c = make_observation("p_c", entailment=0.80, grounding=0.85)  # passes both

    observations = [a, b, c]
    baseline = decide(a.claim, observations, v2_config, Mode.INDEPENDENT_CONTROL)
    permuted = decide(a.claim, [c, a, b], v2_config, Mode.INDEPENDENT_CONTROL)
    reversed_order = decide(a.claim, [b, c, a], v2_config, Mode.INDEPENDENT_CONTROL)

    assert baseline == permuted == reversed_order
    assert baseline.verdict is Verdict.SUPPORTED
    assert baseline.supporting_evidence == ("p_c",)
    assert baseline.primary_supporting_evidence == "p_c"
    contributors = baseline.control_contributors
    assert contributors is not None
    assert contributors.entailment.passage_id == "p_a"
    assert contributors.grounding.passage_id == "p_b"
    assert contributors.same_passage_support is True
    assert contributors.split_only is False
    assert ReasonCode.DIRECT_SUPPORT in baseline.reason_codes
    assert ReasonCode.SPLIT_CONTRIBUTORS not in baseline.reason_codes


def test_only_entailment_passing_is_not_support(v2_config, make_observation):
    a = make_observation("p_a", entailment=0.91, grounding=0.35)
    decision = decide(a.claim, [a], v2_config, Mode.INDEPENDENT_CONTROL)

    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.control_contributors.entailment.passage_id == "p_a"
    assert decision.control_contributors.grounding is None
    assert decision.control_contributors.split_only is False


def test_only_grounding_passing_is_not_support(v2_config, make_observation):
    b = make_observation("p_b", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.79)
    decision = decide(b.claim, [b], v2_config, Mode.INDEPENDENT_CONTROL)

    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.control_contributors.entailment is None
    assert decision.control_contributors.grounding.passage_id == "p_b"
    assert decision.control_contributors.split_only is False


def test_contributor_ties_break_on_smaller_passage_id(v2_config, make_observation):
    first = make_observation("p_1", entailment=0.90, grounding=0.35)
    second = make_observation("p_2", entailment=0.90, grounding=0.35)
    grounder_a = make_observation("p_3", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.80)
    grounder_b = make_observation("p_4", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.80)

    decision = decide(
        first.claim,
        [grounder_b, second, grounder_a, first],
        v2_config,
        Mode.INDEPENDENT_CONTROL,
    )

    assert decision.control_contributors.entailment.passage_id == "p_1"
    assert decision.control_contributors.grounding.passage_id == "p_3"


def test_empty_evidence_gives_control_insufficient_with_empty_contributors(v2_config, make_observation):
    claim = make_observation("p1").claim
    decision = decide(claim, [], v2_config, Mode.INDEPENDENT_CONTROL)

    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision.reason_codes == (ReasonCode.NO_EVIDENCE,)
    contributors = decision.control_contributors
    assert contributors is not None
    assert contributors.entailment is None
    assert contributors.grounding is None
    assert contributors.split_only is False


def test_required_failure_is_incomplete_in_control_with_no_contributors(v2_config, make_observation):
    a = make_observation("p_a", entailment=0.91, grounding=0.35)
    b = make_observation("p_b", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.79)
    broken = make_observation("p_bad", forward_status="failed", forward_error="NLI timeout")

    coherent, control = _coherent_and_control(a.claim, [a, b, broken], v2_config)

    for decision in (coherent, control):
        assert decision.status is Status.INCOMPLETE
        assert decision.verdict is None
    assert control.control_contributors is None
    assert control.reason_codes == (ReasonCode.PROCESSING_FAILURE,)


def test_contributors_come_only_from_the_support_pool(v2_config, make_observation):
    # Identity unresolved excludes the passage from the pool, even with strong NLI and grounding.
    excluded = make_observation("p_x", entailment=0.95, grounding=0.95, identity_resolved=False)
    b = make_observation("p_b", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.79)
    decision = decide(excluded.claim, [excluded, b], v2_config, Mode.INDEPENDENT_CONTROL)

    contributors = decision.control_contributors
    assert contributors.entailment is None
    assert contributors.grounding.passage_id == "p_b"
    assert contributors.split_only is False
    assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE


def test_control_never_lists_a_contributor_as_supporting(v2_config, make_observation):
    a = make_observation("p_a", entailment=0.91, grounding=0.35)
    b = make_observation("p_b", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.79)
    decision = decide(a.claim, [a, b], v2_config, Mode.INDEPENDENT_CONTROL)

    assert decision.supporting_evidence == ()
    assert decision.primary_supporting_evidence is None
    assert "p_a" not in decision.supporting_evidence
    assert "p_b" not in decision.supporting_evidence


def test_split_only_support_propagates_replacement_without_promoting_contributors(
    v2_config, make_observation
):
    a = make_observation(
        "p_a",
        entailment=0.91,
        grounding=0.35,
        numeric_state=NumericState.MATCH,
        numeric_reason_codes=(ReasonCode.LOCAL_REPLACEMENT,),
    )
    b = make_observation("p_b", entailment=0.01, contradiction=0.02, neutral=0.97, grounding=0.79)

    coherent, control = _coherent_and_control(a.claim, [a, b], v2_config)

    assert coherent.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert control.verdict is Verdict.SUPPORTED
    assert control.supporting_evidence == ()
    assert control.primary_supporting_evidence is None
    assert control.control_contributors.split_only is True
    assert control.control_contributors.same_passage_support is False
    assert control.reason_codes == (
        ReasonCode.LOCAL_REPLACEMENT,
        ReasonCode.SPLIT_CONTRIBUTORS,
    )
    assert ReasonCode.DIRECT_SUPPORT not in control.reason_codes
    assert ReasonCode.DIRECT_SUPPORT not in {r.code for r in control.passage_reasons}
    split_reasons = {
        r.passage_id for r in control.passage_reasons if r.code is ReasonCode.SPLIT_CONTRIBUTORS
    }
    assert split_reasons == {"p_a", "p_b"}
    a_codes = [r.code for r in control.passage_reasons if r.passage_id == "p_a"]
    assert a_codes.count(ReasonCode.LOCAL_REPLACEMENT) == 1


def test_split_only_conflict_propagates_contributor_replacement(v2_config, make_observation):
    a = make_observation(
        "p_a",
        entailment=0.91,
        grounding=0.35,
        numeric_state=NumericState.MATCH,
        numeric_reason_codes=(ReasonCode.LOCAL_REPLACEMENT,),
    )
    c = make_observation(
        "p_c",
        entailment=0.05,
        contradiction=0.88,
        neutral=0.07,
        grounding=0.79,
        incompatible=True,
    )

    coherent, control = _coherent_and_control(a.claim, [a, c], v2_config)

    assert coherent.verdict is Verdict.CONTRADICTED
    assert control.verdict is Verdict.CONFLICTING_EVIDENCE
    assert control.supporting_evidence == ()
    assert control.contradicting_evidence == ("p_c",)
    assert control.control_contributors.split_only is True
    assert control.control_contributors.entailment.passage_id == "p_a"
    assert control.control_contributors.grounding.passage_id == "p_c"
    assert control.reason_codes == (
        ReasonCode.DIRECT_CONTRADICTION,
        ReasonCode.CONFLICTING_SOURCES,
        ReasonCode.LOCAL_REPLACEMENT,
        ReasonCode.SPLIT_CONTRIBUTORS,
    )
    assert ReasonCode.DIRECT_SUPPORT not in control.reason_codes


def test_nonessential_contributors_do_not_leak_numeric_reasons_when_same_passage_supports(
    v2_config, make_observation
):
    a = make_observation(
        "p_a",
        entailment=0.95,
        grounding=0.40,
        numeric_state=NumericState.MATCH,
        numeric_reason_codes=(ReasonCode.LOCAL_REPLACEMENT,),
    )
    b = make_observation("p_b", entailment=0.05, contradiction=0.02, neutral=0.93, grounding=0.90)
    c = make_observation("p_c", entailment=0.80, grounding=0.85)

    control = decide(a.claim, [a, b, c], v2_config, Mode.INDEPENDENT_CONTROL)

    assert control.verdict is Verdict.SUPPORTED
    assert control.supporting_evidence == ("p_c",)
    assert control.control_contributors.same_passage_support is True
    assert control.control_contributors.split_only is False
    assert control.reason_codes == (ReasonCode.DIRECT_SUPPORT,)
    a_codes = [r.code for r in control.passage_reasons if r.passage_id == "p_a"]
    assert ReasonCode.LOCAL_REPLACEMENT in a_codes


def test_coherent_supported_implies_control_supported_randomized(v2_config, make_observation):
    rng = random.Random(20261231)
    coherent_supported = 0
    split_only_cases = 0

    def distribution():
        dominant = rng.choice(("e", "c", "n"))
        top = rng.uniform(0.34, 0.98)
        rest = 1.0 - top
        share = rng.uniform(0.0, 1.0)
        others = [rest * share, rest * (1.0 - share)]
        values = {"e": 0.0, "c": 0.0, "n": 0.0}
        values[dominant] = top
        remaining = [k for k in ("e", "c", "n") if k != dominant]
        values[remaining[0]] = others[0]
        values[remaining[1]] = others[1]
        return values["e"], values["c"], values["n"]

    for _ in range(300):
        claim = make_observation("p0").claim
        observations = []
        for index in range(rng.randint(1, 5)):
            e, c, n = distribution()
            observations.append(
                make_observation(
                    f"p{index}",
                    entailment=e,
                    contradiction=c,
                    neutral=n,
                    grounding=rng.random(),
                    identity_resolved=rng.random() > 0.15,
                    incompatible=rng.random() > 0.5,
                )
            )

        coherent = decide(claim, observations, v2_config, Mode.COHERENT)
        control = decide(claim, observations, v2_config, Mode.INDEPENDENT_CONTROL)
        shuffled = list(observations)
        rng.shuffle(shuffled)
        assert decide(claim, shuffled, v2_config, Mode.INDEPENDENT_CONTROL) == control

        assert coherent.status is control.status
        assert coherent.contradicting_evidence == control.contradicting_evidence
        if coherent.verdict is Verdict.SUPPORTED or coherent.verdict is Verdict.CONFLICTING_EVIDENCE:
            assert control.verdict in (Verdict.SUPPORTED, Verdict.CONFLICTING_EVIDENCE)
            assert set(coherent.supporting_evidence) <= set(control.supporting_evidence)
            coherent_supported += coherent.verdict is Verdict.SUPPORTED
        if coherent.verdict is Verdict.INSUFFICIENT_EVIDENCE and control.verdict is Verdict.SUPPORTED:
            assert control.control_contributors.split_only is True
            split_only_cases += 1
        if control.control_contributors is not None and control.control_contributors.split_only:
            assert ReasonCode.DIRECT_SUPPORT not in control.reason_codes

    assert coherent_supported >= 5, "randomized run must exercise Coherent support"
    assert split_only_cases >= 5, "randomized run must exercise split-only control support"
