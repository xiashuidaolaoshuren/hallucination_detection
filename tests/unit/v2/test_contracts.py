"""Contract tests for the shared, torch-free HD-V2-001 types (T1)."""

from __future__ import annotations

import dataclasses
from decimal import Decimal
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from src.v2 import (
    ComparisonConfiguration,
    ComparisonRecord,
    DiagnosticStatus,
    ConfigError,
    ControlContributors,
    DiagnosticSignal,
    EvidenceReference,
    FactResult,
    FeatureState,
    FeatureValue,
    Grounding,
    Identity,
    IdentityBinding,
    Incompatibility,
    Measurement,
    MeasurementAttempt,
    MeasurementStatus,
    Mode,
    NliScores,
    Numeric,
    NumericFact,
    NumericFactResult,
    NumericInterval,
    NumericQualifier,
    NumericState,
    Passage,
    PassageObservation,
    PassageReason,
    PreparedClaim,
    ProcessingTime,
    ReasonCode,
    RetrievalScore,
    ScoredPassage,
    SourceLineage,
    Status,
    V1Result,
    V1Status,
    V2Config,
    V2Decision,
    Verdict,
    dumps,
    load_v2_config,
    loads,
)


ROOT = Path(__file__).resolve().parents[3]


def make_claim() -> PreparedClaim:
    original = "Vale employed 20 people in 2020."
    return PreparedClaim(
        claim_id="c1",
        answer_id="a1",
        source_group_id="group-7",
        task_type="QA",
        original_text=original,
        effective_hypothesis="Vale employed 20 people in 2020.",
        char_span=(4, 4 + len(original)),
        source_mode="recorded",
    )


def make_passage() -> Passage:
    text = "Vale employed 20 people in 2020 and 35 in 2021."
    return Passage(
        passage_id="p1",
        source_id="source-1",
        start=100,
        end=100 + len(text),
        field_path="context[0]",
        text=text,
        retrieval_source="dense",
        retrieval_scores=(RetrievalScore("dense", 0.91), RetrievalScore("bm25", 3.5)),
        lineage=SourceLineage(
            origin="supplied_qa_passage",
            source_version="kb-v3",
            derived_from_answer=False,
            note="provided with question",
        ),
    )


def make_grounding(score: float | None = 0.7857142857142857) -> Grounding:
    return Grounding(
        score=score,
        entity=FeatureValue(FeatureState.APPLICABLE, 1.0),
        numeric=FeatureValue(FeatureState.NOT_APPLICABLE),
        lexical=FeatureValue(FeatureState.APPLICABLE, 0.5),
    )


def make_numeric() -> Numeric:
    fact = NumericFact(
        subject="Vale",
        relation="employee_headcount",
        quantity=NumericInterval(Decimal("20"), Decimal("20")),
        unit="people",
        qualifiers=(NumericQualifier("temporal", "2020", (28, 32)),),
        span=(14, 32),
        replaces=None,
        rule_id="numeric.extract.v1",
    )
    result = NumericFactResult(
        fact=fact,
        result=FactResult.MATCH,
        rationale="The same headcount is asserted for 2020.",
        passage_span=(14, 32),
        matched_fact=fact,
        rule_id="numeric.compare.v1",
        reason_codes=(),
    )
    return Numeric(
        state=NumericState.MATCH,
        coverage=1.0,
        facts=(result,),
        reason_codes=(),
    )


def make_observation() -> PassageObservation:
    return PassageObservation(
        claim=make_claim(),
        passage=make_passage(),
        nli_forward=Measurement(
            status=MeasurementStatus.SUCCESS,
            value=NliScores(0.82, 0.11, 0.07),
            attempts=(MeasurementAttempt(MeasurementStatus.SUCCESS),),
            fallback_used=False,
            error=None,
        ),
        nli_reverse=Measurement(
            status=MeasurementStatus.UNAVAILABLE,
            value=None,
            attempts=(),
            fallback_used=False,
            error="Optional reverse direction was not requested.",
        ),
        grounding=Measurement(
            status=MeasurementStatus.RECOVERED,
            value=make_grounding(),
            attempts=(
                MeasurementAttempt(MeasurementStatus.FAILED, error="batch failed"),
                MeasurementAttempt(MeasurementStatus.SUCCESS),
            ),
            fallback_used=False,
            error=None,
        ),
        identity=Measurement(
            status=MeasurementStatus.SUCCESS,
            value=Identity(
                all_resolved=True,
                bindings=(
                    IdentityBinding(
                        role="subject",
                        claim_span=(0, 4),
                        resolved=True,
                        passage_span=(0, 4),
                        mention="Vale",
                        matched_text="Vale",
                        alias_basis=None,
                        reason="Exact name in the asserted subject role.",
                    ),
                ),
            ),
            attempts=(MeasurementAttempt(MeasurementStatus.SUCCESS),),
            fallback_used=False,
            error=None,
        ),
        numeric=Measurement(
            status=MeasurementStatus.SUCCESS,
            value=make_numeric(),
            attempts=(MeasurementAttempt(MeasurementStatus.SUCCESS),),
            fallback_used=False,
            error=None,
        ),
        incompatibility=Measurement(
            status=MeasurementStatus.SUCCESS,
            value=Incompatibility(
                proven=False,
                refuted_role=None,
                claim_spans=(),
                passage_spans=(),
                reason="The passage does not deny the claim.",
            ),
            attempts=(MeasurementAttempt(MeasurementStatus.SUCCESS),),
            fallback_used=False,
            error=None,
        ),
    )


def make_coherent_decision(**overrides) -> V2Decision:
    values = dict(
        claim_id="c1",
        status=Status.COMPLETE,
        verdict=Verdict.SUPPORTED,
        supporting_evidence=("p1",),
        contradicting_evidence=(),
        primary_supporting_evidence="p1",
        primary_contradicting_evidence=None,
        control_contributors=None,
        reason_codes=(ReasonCode.DIRECT_SUPPORT,),
        passage_reasons=(
            PassageReason("p1", ReasonCode.DIRECT_SUPPORT, "Both tests passed."),
        ),
        rationale="Passage p1 independently supports the claim.",
        diagnostic_signals=(
            DiagnosticSignal("intrinsic_uncertainty", 0.12),
            DiagnosticSignal("self_agreement", None, status=DiagnosticStatus.UNAVAILABLE),
        ),
        configuration_version="1.0",
        mode=Mode.COHERENT,
    )
    values.update(overrides)
    return V2Decision(**values)


def make_control_decision(**overrides) -> V2Decision:
    values = dict(
        claim_id="c1",
        status=Status.COMPLETE,
        verdict=Verdict.SUPPORTED,
        supporting_evidence=(),
        contradicting_evidence=(),
        primary_supporting_evidence=None,
        primary_contradicting_evidence=None,
        control_contributors=ControlContributors(
            entailment=ScoredPassage("p2", 0.91),
            grounding=ScoredPassage("p3", 0.72),
            contradicting_evidence=(),
            same_passage_support=False,
            split_only=True,
        ),
        reason_codes=(ReasonCode.SPLIT_CONTRIBUTORS,),
        passage_reasons=(
            PassageReason("p2", ReasonCode.SPLIT_CONTRIBUTORS, "Entailment contributor."),
            PassageReason("p3", ReasonCode.SPLIT_CONTRIBUTORS, "Grounding contributor."),
        ),
        rationale="No single passage supplies both qualifying tests.",
        diagnostic_signals=(),
        configuration_version="1.0",
        mode=Mode.INDEPENDENT_CONTROL,
    )
    values.update(overrides)
    return V2Decision(**values)


def make_v1_fallback(**overrides) -> V1Result:
    values = dict(
        verdict="Low Confidence",
        status=V1Status.DECIDED,
        fallback=True,
        cause="NLI detector raised; V1 returned its Low Confidence fallback.",
    )
    values.update(overrides)
    return V1Result(**values)


def make_v1_missing(**overrides) -> V1Result:
    values = dict(
        verdict=None,
        status=V1Status.NO_DECISION,
        fallback=False,
        cause="V1 emitted no aggregated claim decision.",
    )
    values.update(overrides)
    return V1Result(**values)


def make_coherent_insufficient(**overrides) -> V2Decision:
    values = dict(
        verdict=Verdict.INSUFFICIENT_EVIDENCE,
        supporting_evidence=(),
        primary_supporting_evidence=None,
        reason_codes=(ReasonCode.INSUFFICIENT_GROUNDING,),
        passage_reasons=(),
        rationale="No passage independently supports the claim.",
    )
    values.update(overrides)
    return make_coherent_decision(**values)


def make_supported_control(**overrides) -> V2Decision:
    """A control decision where passage p1 passes both tests on its own."""

    values = dict(
        supporting_evidence=("p1",),
        primary_supporting_evidence="p1",
        control_contributors=ControlContributors(
            entailment=ScoredPassage("p1", 0.91),
            grounding=ScoredPassage("p1", 0.72),
            contradicting_evidence=(),
            same_passage_support=True,
            split_only=False,
        ),
        reason_codes=(ReasonCode.DIRECT_SUPPORT,),
        passage_reasons=(),
        rationale="Passage p1 independently supports the claim.",
    )
    values.update(overrides)
    return make_control_decision(**values)


def pair_comparison(control: V2Decision, coherent: V2Decision) -> ComparisonRecord:
    """Comparison whose change flags agree with the pair, so only the pair is under test."""

    base = make_comparison()
    coherent_label = coherent.verdict.value if coherent.verdict else None
    control_label = control.verdict.value if control.verdict else None
    return dataclasses.replace(
        base,
        control_decision=control,
        coherent_decision=coherent,
        changed_v1_to_coherent=base.v1.verdict != coherent_label,
        changed_control_to_coherent=control_label != coherent_label,
    )


def make_comparison() -> ComparisonRecord:
    return ComparisonRecord(
        claim_id="c1",
        task_type="QA",
        original_claim=make_claim().original_text,
        effective_hypothesis=make_claim().effective_hypothesis,
        original_evidence=(
            EvidenceReference("p1", "source-1", 100, 147, "context[0]"),
            EvidenceReference("p2", "source-1", 200, 230),
            EvidenceReference("p3", "source-2", 10, 40),
        ),
        v1=make_v1_fallback(),
        control_decision=make_control_decision(),
        coherent_decision=make_coherent_insufficient(),
        changed_v1_to_coherent=True,
        changed_control_to_coherent=True,
        reference_judgment=Verdict.SUPPORTED,
        processing_time=(
            ProcessingTime(ComparisonConfiguration.V1_BASELINE, 0.125),
            ProcessingTime(ComparisonConfiguration.V2_INDEPENDENT_CONTROL, 0.25),
            ProcessingTime(ComparisonConfiguration.V2_COHERENT, 0.03125),
        ),
        source_group_id="group-7",
    )


def write_config(tmp_path: Path, mutate) -> Path:
    data = {
        "verification_v2": {
            "version": "1.0",
            "thresholds": {
                "entailment": 0.65,
                "contradiction": 0.60,
                "grounding": 0.60,
                "neutral": 0.25,
            },
            "weights": {"entity": 0.40, "numeric": 0.30, "lexical": 0.30},
            "lexical_min_token_length": 2,
            "rule_versions": {
                "schema": "v2.0",
                "identity": "v1",
                "numeric_extraction": "v1",
                "numeric_comparison": "v1",
                "incompatibility": "v1",
            },
            "nli": {
                "sum_tolerance": 0.0001,
                "batch_size": 32,
                "pair_retries": 1,
                "max_length": 512,
                "reverse": True,
            },
        }
    }
    mutate(data)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_enum_vocabulary_is_exact() -> None:
    assert [item.value for item in Verdict] == [
        "Supported",
        "Contradicted",
        "Insufficient Evidence",
        "Conflicting Evidence",
    ]
    assert [item.value for item in Status] == ["Complete", "Incomplete"]
    assert [item.value for item in NumericState] == [
        "NOT_APPLICABLE",
        "MATCH",
        "PARTIAL_MATCH",
        "MISMATCH",
        "UNRESOLVED",
    ]
    assert [item.value for item in FactResult] == ["Match", "Mismatch", "Unresolved"]
    assert set(FactResult.__members__) == {"MATCH", "MISMATCH", "UNRESOLVED"}
    assert [item.value for item in ComparisonConfiguration] == [
        "v1_baseline",
        "v2_independent_control",
        "v2_coherent",
    ]
    assert [item.value for item in DiagnosticStatus] == [
        "available",
        "unavailable",
        "failed",
    ]
    assert [item.value for item in MeasurementStatus] == [
        "success",
        "recovered",
        "unavailable",
        "failed",
    ]
    assert [item.value for item in Mode] == ["coherent", "independent_control"]
    assert [item.value for item in V1Status] == ["DECIDED", "NO_DECISION"]
    assert [item.value for item in ReasonCode] == [
        "DIRECT_SUPPORT",
        "DIRECT_CONTRADICTION",
        "CONFLICTING_SOURCES",
        "IDENTITY_UNRESOLVED",
        "NO_APPLICABLE_GROUNDING",
        "INCOMPATIBILITY_UNPROVEN",
        "COMPETING_VALUES",
        "LOCAL_REPLACEMENT",
        "SPLIT_CONTRIBUTORS",
        "INSUFFICIENT_ENTAILMENT",
        "INSUFFICIENT_GROUNDING",
        "NUMERIC_MISMATCH",
        "NUMERIC_UNRESOLVED",
        "NEUTRAL_EVIDENCE",
        "NO_EVIDENCE",
        "PROCESSING_FAILURE",
    ]
    assert len(ReasonCode) == 16


def test_nested_observation_round_trip_preserves_types_and_provenance() -> None:
    observation = make_observation()

    restored = loads(dumps(observation), PassageObservation)

    assert restored == observation
    assert restored.claim_id == "c1"
    assert restored.passage_id == "p1"
    assert restored.claim.effective_hypothesis == restored.claim.original_text
    assert restored.claim.char_span == (4, 36)
    assert restored.passage.start == 100
    assert restored.passage.end == 147
    assert restored.passage.field_path == "context[0]"
    assert restored.passage.retrieval_scores[1] == RetrievalScore("bm25", 3.5)
    assert restored.passage.lineage.source_version == "kb-v3"

    forward = restored.nli_forward
    assert isinstance(forward, Measurement)
    assert isinstance(forward.value, NliScores)
    assert forward.value == NliScores(0.82, 0.11, 0.07)
    assert restored.nli_reverse.value is None
    assert restored.nli_reverse.status is MeasurementStatus.UNAVAILABLE

    grounding = restored.grounding
    assert grounding.status is MeasurementStatus.RECOVERED
    assert [attempt.status for attempt in grounding.attempts] == [
        MeasurementStatus.FAILED,
        MeasurementStatus.SUCCESS,
    ]
    assert grounding.attempts[0].error == "batch failed"
    assert isinstance(grounding.value, Grounding)
    assert grounding.value.lexical == FeatureValue(FeatureState.APPLICABLE, 0.5)

    identity = restored.identity.value
    assert isinstance(identity, Identity)
    assert identity.bindings[0].passage_span == (0, 4)
    assert identity.bindings[0].reason == "Exact name in the asserted subject role."

    numeric = restored.numeric.value
    assert isinstance(numeric, Numeric)
    fact = numeric.facts[0].fact
    assert isinstance(fact, NumericFact)
    assert fact.quantity.lower == Decimal("20")
    assert fact.qualifiers[0].span == (28, 32)
    assert fact.rule_id == "numeric.extract.v1"
    assert numeric.facts[0].rule_id == "numeric.compare.v1"
    assert isinstance(restored.incompatibility.value, Incompatibility)


def test_observation_embeds_distinct_original_and_effective_texts() -> None:
    claim = dataclasses.replace(
        make_claim(),
        original_text="They employed 20 people in 2020.",
        effective_hypothesis="Vale employed 20 people in 2020.",
    )
    observation = dataclasses.replace(make_observation(), claim=claim)

    restored = loads(dumps(observation), PassageObservation)

    assert restored.claim.original_text == "They employed 20 people in 2020."
    assert restored.claim.effective_hypothesis == "Vale employed 20 people in 2020."
    assert restored.claim.original_text != restored.claim.effective_hypothesis
    assert restored == observation


def test_observation_ids_are_derived_and_read_only() -> None:
    observation = make_observation()

    assert observation.claim_id == observation.claim.claim_id
    assert observation.passage_id == observation.passage.passage_id
    with pytest.raises(dataclasses.FrozenInstanceError):
        observation.claim_id = "other"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        observation.claim = make_claim()  # type: ignore[misc]


def test_round_trip_keeps_none_distinct_from_zero() -> None:
    zero = Grounding(
        score=0.0,
        entity=FeatureValue(FeatureState.NOT_APPLICABLE),
        numeric=FeatureValue(FeatureState.NOT_APPLICABLE),
        lexical=FeatureValue(FeatureState.APPLICABLE, 0.0),
    )
    undefined = Grounding(
        score=None,
        entity=FeatureValue(FeatureState.NOT_APPLICABLE),
        numeric=FeatureValue(FeatureState.NOT_APPLICABLE),
        lexical=FeatureValue(FeatureState.NOT_APPLICABLE),
    )

    zero_payload = dumps(zero)
    undefined_payload = dumps(undefined)

    assert '"score": 0.0' in zero_payload
    assert '"score": null' in undefined_payload
    assert loads(zero_payload, Grounding).score == 0.0
    assert loads(undefined_payload, Grounding).score is None


def test_round_trip_preserves_floats_at_threshold_precision() -> None:
    entailment = math.nextafter(0.65, 1.0)
    contradiction = math.nextafter(0.60, 0.0)
    scores = NliScores(entailment, contradiction, 0.25)

    restored = loads(dumps(scores), NliScores)

    assert restored.entailment.hex() == entailment.hex()
    assert restored.contradiction.hex() == contradiction.hex()
    assert restored.neutral == 0.25
    assert restored.entailment > 0.65
    assert restored.contradiction < 0.60


def test_numeric_interval_round_trip_uses_exact_decimal_strings() -> None:
    interval = NumericInterval(
        lower=Decimal("0.650000000000000000000000000000000001"),
        upper=Decimal("12.3400"),
        lower_inclusive=False,
        upper_inclusive=True,
        vague=True,
    )

    payload = dumps(interval)
    restored = loads(payload, NumericInterval)

    assert '"lower": "0.650000000000000000000000000000000001"' in payload
    assert '"upper": "12.3400"' in payload
    assert restored == interval
    assert str(restored.upper) == "12.3400"


def test_numeric_interval_supports_unbounded_ends() -> None:
    interval = NumericInterval(None, Decimal("20"), upper_inclusive=False)

    restored = loads(dumps(interval), NumericInterval)

    assert restored.lower is None
    assert restored.lower_inclusive is False
    assert restored.upper == Decimal("20")
    assert restored.upper_inclusive is False


def test_passage_normalizes_retrieval_scores_and_lineage_label() -> None:
    text = "A source passage."
    passage = Passage(
        passage_id="p9",
        source_id="s9",
        start=0,
        end=len(text),
        field_path=None,
        text=text,
        retrieval_source="supplied",
        retrieval_scores={"hybrid": 0.8, "dense": 0.7},
        lineage="independent document",
    )

    assert passage.retrieval_scores == (
        RetrievalScore("dense", 0.7),
        RetrievalScore("hybrid", 0.8),
    )
    assert passage.lineage == SourceLineage(origin="independent document")
    restored = loads(dumps(passage), Passage)
    assert restored == passage


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(passage_id="", source_id="s", start=0, end=1, field_path=None, text="x"), "passage_id"),
        (dict(passage_id="p", source_id="s", start=2, end=1, field_path=None, text=""), "end"),
        (dict(passage_id="p", source_id="s", start=0, end=3, field_path=None, text="ab"), "length"),
        (dict(passage_id="p", source_id="s", start=0, end=1, field_path=None, text="x", retrieval_source=""), "retrieval_source"),
    ],
)
def test_passage_rejects_invalid_provenance(kwargs, message: str) -> None:
    kwargs = {
        "retrieval_source": None,
        "retrieval_scores": (),
        "lineage": "provided",
        **kwargs,
    }
    with pytest.raises(ValueError, match=message):
        Passage(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(claim_id="", answer_id="a", source_group_id="g", task_type="QA", original_text="x", effective_hypothesis="x", char_span=(0, 1), source_mode="recorded"),
        dict(claim_id="c", answer_id="a", source_group_id="g", task_type="QA", original_text="x", effective_hypothesis="x", char_span=(1, 1), source_mode="recorded"),
        dict(claim_id="c", answer_id="a", source_group_id="g", task_type="QA", original_text="x", effective_hypothesis="x", char_span=(-1, 1), source_mode="recorded"),
        dict(claim_id="c", answer_id="a", source_group_id="g", task_type="QA", original_text="", effective_hypothesis="x", char_span=(0, 1), source_mode="recorded"),
    ],
)
def test_prepared_claim_rejects_invalid_identity_or_spans(kwargs) -> None:
    with pytest.raises(ValueError):
        PreparedClaim(**kwargs)


@pytest.mark.parametrize(
    ("status", "value", "attempts", "fallback", "error"),
    [
        (MeasurementStatus.SUCCESS, None, (MeasurementAttempt(MeasurementStatus.SUCCESS),), False, None),
        (MeasurementStatus.FAILED, 1.0, (MeasurementAttempt(MeasurementStatus.FAILED, error="boom"),), False, "boom"),
        (MeasurementStatus.SUCCESS, 1.0, (MeasurementAttempt(MeasurementStatus.SUCCESS),), True, None),
        (MeasurementStatus.RECOVERED, 1.0, (MeasurementAttempt(MeasurementStatus.SUCCESS),), False, None),
        (MeasurementStatus.FAILED, None, (), False, "boom"),
        (MeasurementStatus.FAILED, None, (MeasurementAttempt(MeasurementStatus.FAILED, error="boom"),), False, None),
    ],
)
def test_measurement_rejects_inconsistent_status_or_fallback(status, value, attempts, fallback, error) -> None:
    with pytest.raises(ValueError):
        Measurement(
            status=status,
            value=value,
            attempts=attempts,
            fallback_used=fallback,
            error=error,
        )


def test_failed_measurement_is_not_a_fabricated_value() -> None:
    failed = Measurement(
        status=MeasurementStatus.FAILED,
        value=None,
        attempts=(MeasurementAttempt(MeasurementStatus.FAILED, error="model error"),),
        fallback_used=False,
        error="model error",
    )

    restored = loads(dumps(failed), Measurement[NliScores])

    assert restored == failed
    assert restored.value is None


@pytest.mark.parametrize(
    ("state", "value"),
    [
        (FeatureState.APPLICABLE, None),
        (FeatureState.APPLICABLE, 1.1),
        (FeatureState.NOT_APPLICABLE, 0.0),
        (FeatureState.UNAVAILABLE, 0.0),
        (FeatureState.APPLICABLE, math.nan),
    ],
)
def test_feature_value_rejects_invalid_state_value_pair(
    state: FeatureState, value: float | None
) -> None:
    with pytest.raises(ValueError):
        FeatureValue(state, value)


def test_grounding_undefined_and_unavailable_rules() -> None:
    unavailable = FeatureValue(FeatureState.UNAVAILABLE, reason="tokenizer failed")
    entity = FeatureValue(FeatureState.APPLICABLE, 1.0)

    undefined = Grounding(
        None,
        FeatureValue(FeatureState.NOT_APPLICABLE),
        FeatureValue(FeatureState.NOT_APPLICABLE),
        FeatureValue(FeatureState.NOT_APPLICABLE),
    )
    with_unavailable = Grounding(
        None,
        entity,
        unavailable,
        FeatureValue(FeatureState.NOT_APPLICABLE),
    )

    assert undefined.score is None
    assert with_unavailable.numeric.state is FeatureState.UNAVAILABLE
    with pytest.raises(ValueError):
        Grounding(
            0.0,
            FeatureValue(FeatureState.NOT_APPLICABLE),
            FeatureValue(FeatureState.NOT_APPLICABLE),
            FeatureValue(FeatureState.NOT_APPLICABLE),
        )
    with pytest.raises(ValueError):
        Grounding(
            0.8,
            entity,
            unavailable,
            FeatureValue(FeatureState.NOT_APPLICABLE),
        )
    with pytest.raises(ValueError):
        Grounding(
            None,
            entity,
            FeatureValue(FeatureState.NOT_APPLICABLE),
            FeatureValue(FeatureState.NOT_APPLICABLE),
        )


def test_identity_requires_all_resolved_to_match_bindings() -> None:
    unresolved = IdentityBinding(
        role="signer",
        claim_span=(0, 4),
        resolved=False,
        reason="No matching participant role.",
    )
    resolved = IdentityBinding(
        role="agreement",
        claim_span=(5, 13),
        resolved=True,
        passage_span=(0, 9),
        matched_text="agreement",
        reason="Exact mention.",
    )

    assert Identity(False, (unresolved, resolved)).all_resolved is False
    with pytest.raises(ValueError):
        Identity(True, (unresolved, resolved))
    with pytest.raises(ValueError):
        Identity(False, (resolved,))


def test_numeric_state_consistency_and_coverage() -> None:
    fact = make_numeric().facts[0]

    assert Numeric(NumericState.NOT_APPLICABLE, None, (), ()).coverage is None
    with pytest.raises(ValueError):
        Numeric(NumericState.NOT_APPLICABLE, 0.0, (), ())
    with pytest.raises(ValueError):
        Numeric(NumericState.NOT_APPLICABLE, None, (fact,), ())
    with pytest.raises(ValueError):
        Numeric(NumericState.MATCH, 1.0, (dataclasses.replace(fact, result=FactResult.UNRESOLVED),), ())
    with pytest.raises(ValueError):
        Numeric(NumericState.PARTIAL_MATCH, 1.0, (fact,), ())
    with pytest.raises(ValueError):
        Numeric(NumericState.MISMATCH, 0.5, (fact,), ())


def test_incompatibility_proof_requires_aligned_spans() -> None:
    with pytest.raises(ValueError):
        Incompatibility(True, "headcount", (), ((0, 4),), "denied")
    with pytest.raises(ValueError):
        Incompatibility(True, None, ((0, 4),), ((0, 4),), "denied")
    with pytest.raises(ValueError):
        Incompatibility(False, "headcount", (), (), "not established")

    unproven = Incompatibility(
        False,
        None,
        ((0, 4),),
        (),
        "Not enough information to align the event.",
    )
    assert loads(dumps(unproven), Incompatibility) == unproven


def test_coherent_and_control_decisions_round_trip() -> None:
    coherent = make_coherent_decision()
    control = make_control_decision()

    assert loads(dumps(coherent), V2Decision) == coherent
    assert loads(dumps(control), V2Decision) == control
    assert control.supporting_evidence == ()
    assert control.primary_supporting_evidence is None
    assert control.control_contributors is not None
    assert control.control_contributors.split_only is True
    assert control.control_contributors.entailment.passage_id == "p2"
    assert control.control_contributors.grounding.passage_id == "p3"
    assert ReasonCode.DIRECT_SUPPORT not in control.reason_codes


def test_decision_rejects_incomplete_with_verdict_or_evidence() -> None:
    failed = dict(
        status=Status.INCOMPLETE,
        verdict=None,
        supporting_evidence=(),
        contradicting_evidence=(),
        primary_supporting_evidence=None,
        primary_contradicting_evidence=None,
        reason_codes=(ReasonCode.PROCESSING_FAILURE,),
        passage_reasons=(),
        rationale="Required forward NLI failed for a candidate passage.",
    )

    incomplete = make_coherent_decision(**failed)
    assert loads(dumps(incomplete), V2Decision) == incomplete

    with pytest.raises(ValueError):
        make_coherent_decision(**{**failed, "verdict": Verdict.SUPPORTED})
    with pytest.raises(ValueError):
        make_coherent_decision(**{**failed, "supporting_evidence": ("p1",)})
    with pytest.raises(ValueError):
        make_coherent_decision(**{**failed, "reason_codes": (ReasonCode.DIRECT_SUPPORT,)})
    with pytest.raises(ValueError):
        make_coherent_decision(status=Status.COMPLETE, verdict=None)


def test_decision_rejects_mismatched_evidence_and_primary() -> None:
    with pytest.raises(ValueError):
        make_coherent_decision(supporting_evidence=(), primary_supporting_evidence=None)
    with pytest.raises(ValueError):
        make_coherent_decision(primary_supporting_evidence="p9")
    with pytest.raises(ValueError):
        make_coherent_decision(verdict=Verdict.CONFLICTING_EVIDENCE, contradicting_evidence=(), primary_contradicting_evidence=None)
    with pytest.raises(ValueError):
        make_coherent_decision(mode=Mode.COHERENT, control_contributors=make_control_decision().control_contributors)


def test_control_split_support_cannot_claim_independent_support() -> None:
    contributors = make_control_decision().control_contributors
    assert contributors is not None

    with pytest.raises(ValueError):
        make_control_decision(
            supporting_evidence=("p2",),
            primary_supporting_evidence="p2",
        )
    with pytest.raises(ValueError):
        make_control_decision(
            control_contributors=dataclasses.replace(
                contributors,
                same_passage_support=True,
            )
        )
    with pytest.raises(ValueError):
        make_control_decision(
            control_contributors=dataclasses.replace(
                contributors,
                grounding=ScoredPassage("p2", 0.8),
            )
        )
    with pytest.raises(ValueError):
        make_control_decision(control_contributors=None)
    with pytest.raises(ValueError):
        make_control_decision(
            mode=Mode.INDEPENDENT_CONTROL,
            reason_codes=(ReasonCode.DIRECT_SUPPORT,),
        )


def test_coherent_never_exposes_control_contributors() -> None:
    with pytest.raises(ValueError):
        make_coherent_decision(control_contributors=make_control_decision().control_contributors)
    with pytest.raises(ValueError):
        make_control_decision(control_contributors=None)


@pytest.mark.parametrize(
    "v1_result",
    [
        V1Result("Supported", V1Status.DECIDED, False, None),
        make_v1_fallback(),
        make_v1_missing(),
    ],
)
def test_v1_results_round_trip_actual_and_missing_outcomes(v1_result: V1Result) -> None:
    assert loads(dumps(v1_result), V1Result) == v1_result


def test_v1_result_rejects_contradictory_status_and_fallback() -> None:
    with pytest.raises(ValueError):
        V1Result(None, V1Status.DECIDED, False, None)
    with pytest.raises(ValueError):
        V1Result("Supported", V1Status.NO_DECISION, False, None)
    with pytest.raises(ValueError):
        V1Result("Low Confidence", V1Status.DECIDED, True, None)
    with pytest.raises(ValueError):
        V1Result(None, V1Status.NO_DECISION, False, "")


def test_comparison_record_round_trip_exposes_every_outcome() -> None:
    record = make_comparison()

    restored = loads(dumps(record), ComparisonRecord)

    assert restored == record
    assert restored.v1.verdict == "Low Confidence"
    assert restored.v1.status is V1Status.DECIDED
    assert restored.v1.fallback is True
    assert "NLI detector" in restored.v1.cause
    assert restored.control_decision.verdict is Verdict.SUPPORTED
    assert restored.control_decision.status is Status.COMPLETE
    assert restored.coherent_decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert restored.coherent_decision.status is Status.COMPLETE
    assert restored.control_decision.control_contributors is not None
    assert restored.control_decision.control_contributors.split_only is True
    assert restored.control_decision.reason_codes == (ReasonCode.SPLIT_CONTRIBUTORS,)
    assert restored.coherent_decision.reason_codes == (ReasonCode.INSUFFICIENT_GROUNDING,)
    assert restored.reference_judgment is Verdict.SUPPORTED
    assert restored.processing_time[0].configuration is ComparisonConfiguration.V1_BASELINE
    assert restored.original_evidence[0].field_path == "context[0]"


def test_comparison_record_keeps_missing_v1_distinct_from_fallback() -> None:
    record = dataclasses.replace(make_comparison(), v1=make_v1_missing())

    restored = loads(dumps(record), ComparisonRecord)

    assert restored.v1.verdict is None
    assert restored.v1.status is V1Status.NO_DECISION
    assert restored.v1.fallback is False
    assert restored.v1.cause == "V1 emitted no aggregated claim decision."

def test_comparison_record_removes_forwarding_properties() -> None:
    record = make_comparison()
    removed = (
        "v1_verdict",
        "v1_comparison_status",
        "v1_fallback",
        "v1_cause",
        "control_verdict",
        "control_status",
        "control_contributors",
        "control_reason_codes",
        "coherent_verdict",
        "coherent_status",
        "coherent_reason_codes",
    )
    for name in removed:
        assert not hasattr(record, name), f"forwarding property {name} should be removed"


def test_comparison_record_rejects_inconsistent_change_flags_and_claim_ids() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(make_comparison(), changed_control_to_coherent=False)
    with pytest.raises(ValueError):
        dataclasses.replace(
            make_comparison(),
            coherent_decision=make_coherent_decision(claim_id="other"),
        )
    with pytest.raises(ValueError):
        dataclasses.replace(
            make_comparison(),
            coherent_decision=make_control_decision(mode=Mode.INDEPENDENT_CONTROL),
        )
    with pytest.raises(ValueError):
        dataclasses.replace(
            make_comparison(),
            original_evidence=(EvidenceReference("p1", "source-1", 100, 147),),
        )


def test_comparison_record_rejects_invalid_timing_and_evidence_offsets() -> None:
    with pytest.raises(ValueError):
        ProcessingTime(ComparisonConfiguration.V1_BASELINE, -0.1)
    with pytest.raises(ValueError):
        ProcessingTime(ComparisonConfiguration.V1_BASELINE, math.nan)
    with pytest.raises(ValueError):
        EvidenceReference("p1", "source-1", 10, 5)
    with pytest.raises(ValueError):
        dataclasses.replace(
            make_comparison(),
            processing_time=(
                ProcessingTime(ComparisonConfiguration.V1_BASELINE, 0.1),
                ProcessingTime(ComparisonConfiguration.V1_BASELINE, 0.2),
            ),
        )


def test_codec_rejects_invalid_enum_missing_extra_and_bad_numbers() -> None:
    payload = dumps(make_observation())

    with pytest.raises(ValueError):
        loads(payload.replace('"recovered"', '"invented"', 1), PassageObservation)

    data = json.loads(payload)
    data["unexpected"] = 1
    with pytest.raises(ValueError):
        loads(json.dumps(data), PassageObservation)

    data = json.loads(payload)
    del data["passage"]
    with pytest.raises(ValueError):
        loads(json.dumps(data), PassageObservation)

    with pytest.raises(ValueError):
        loads(payload, Passage)
    with pytest.raises(ValueError):
        loads('{"entailment": NaN, "contradiction": 0.1, "neutral": 0.1}', NliScores)
    with pytest.raises(ValueError):
        loads('{"lower":"not-a-number","upper":null}', NumericInterval)


def test_config_loads_root_v2_section_with_exact_initial_values() -> None:
    config = load_v2_config(ROOT / "config.yaml")

    assert isinstance(config, V2Config)
    assert config.version == "1.0"
    assert config.entailment_threshold == 0.65
    assert config.contradiction_threshold == 0.60
    assert config.grounding_threshold == 0.60
    assert config.neutrality_ceiling == 0.25
    assert config.entity_weight == 0.40
    assert config.numeric_weight == 0.30
    assert config.lexical_weight == 0.30
    assert config.lexical_min_token_length == 2
    assert config.nli_sum_tolerance == 0.0001
    assert config.nli_batch_size == 32
    assert config.nli_pair_retries == 1
    assert config.nli_max_length == 512
    assert config.nli_reverse is True
    assert set(config.rule_versions) >= {
        "schema",
        "identity",
        "numeric_extraction",
        "numeric_comparison",
        "incompatibility",
    }
    with pytest.raises(TypeError):
        config.rule_versions["schema"] = "changed"  # type: ignore[index]


def test_config_loader_defaults_to_root_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    assert load_v2_config() == load_v2_config(ROOT / "config.yaml")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.clear(),
        lambda d: d["verification_v2"]["thresholds"].pop("neutral"),
        lambda d: d["verification_v2"]["weights"].pop("lexical"),
        lambda d: d["verification_v2"]["rule_versions"].pop("identity"),
        lambda d: d["verification_v2"].__setitem__("version", " "),
        lambda d: d["verification_v2"].__setitem__("unexpected", True),
        lambda d: d["verification_v2"]["rule_versions"].__setitem__("identity", ""),
        lambda d: d["verification_v2"]["thresholds"].__setitem__("entailment", True),
        lambda d: d["verification_v2"]["thresholds"].__setitem__("contradiction", "0.60"),
        lambda d: d["verification_v2"]["thresholds"].__setitem__("grounding", -0.01),
        lambda d: d["verification_v2"]["thresholds"].__setitem__("neutral", 1.01),
        lambda d: d["verification_v2"]["thresholds"].__setitem__("entailment", math.nan),
        lambda d: d["verification_v2"]["weights"].update(
            {"entity": 0, "numeric": 0, "lexical": 0}
        ),
        lambda d: d["verification_v2"]["weights"].__setitem__("entity", math.inf),
        lambda d: d["verification_v2"].pop("lexical_min_token_length"),
        lambda d: d["verification_v2"].__setitem__("lexical_min_token_length", 0),
        lambda d: d["verification_v2"].__setitem__("lexical_min_token_length", -1),
        lambda d: d["verification_v2"].__setitem__("lexical_min_token_length", True),
        lambda d: d["verification_v2"].__setitem__("lexical_min_token_length", 2.0),
        lambda d: d["verification_v2"].__setitem__("lexical_min_token_length", "2"),
        lambda d: d["verification_v2"].pop("nli"),
        lambda d: d["verification_v2"].__setitem__("nli", None),
        lambda d: d["verification_v2"]["nli"].pop("sum_tolerance"),
        lambda d: d["verification_v2"]["nli"].pop("batch_size"),
        lambda d: d["verification_v2"]["nli"].pop("pair_retries"),
        lambda d: d["verification_v2"]["nli"].pop("max_length"),
        lambda d: d["verification_v2"]["nli"].pop("reverse"),
        lambda d: d["verification_v2"]["nli"].__setitem__("extra", 1),
        lambda d: d["verification_v2"]["nli"].__setitem__("sum_tolerance", 0.0),
        lambda d: d["verification_v2"]["nli"].__setitem__("sum_tolerance", -0.01),
        lambda d: d["verification_v2"]["nli"].__setitem__("sum_tolerance", 1.0),
        lambda d: d["verification_v2"]["nli"].__setitem__("sum_tolerance", math.nan),
        lambda d: d["verification_v2"]["nli"].__setitem__("sum_tolerance", math.inf),
        lambda d: d["verification_v2"]["nli"].__setitem__("sum_tolerance", True),
        lambda d: d["verification_v2"]["nli"].__setitem__("sum_tolerance", "0.0001"),
        lambda d: d["verification_v2"]["nli"].__setitem__("batch_size", 0),
        lambda d: d["verification_v2"]["nli"].__setitem__("batch_size", -1),
        lambda d: d["verification_v2"]["nli"].__setitem__("batch_size", True),
        lambda d: d["verification_v2"]["nli"].__setitem__("batch_size", 32.0),
        lambda d: d["verification_v2"]["nli"].__setitem__("batch_size", "32"),
        lambda d: d["verification_v2"]["nli"].__setitem__("pair_retries", -1),
        lambda d: d["verification_v2"]["nli"].__setitem__("pair_retries", True),
        lambda d: d["verification_v2"]["nli"].__setitem__("pair_retries", 1.0),
        lambda d: d["verification_v2"]["nli"].__setitem__("pair_retries", "1"),
        lambda d: d["verification_v2"]["nli"].__setitem__("max_length", 0),
        lambda d: d["verification_v2"]["nli"].__setitem__("max_length", 513),
        lambda d: d["verification_v2"]["nli"].__setitem__("max_length", True),
        lambda d: d["verification_v2"]["nli"].__setitem__("max_length", 512.0),
        lambda d: d["verification_v2"]["nli"].__setitem__("max_length", "512"),
        lambda d: d["verification_v2"]["nli"].__setitem__("reverse", 1),
        lambda d: d["verification_v2"]["nli"].__setitem__("reverse", "true"),
        lambda d: d["verification_v2"]["nli"].__setitem__("reverse", None),
    ],
)
def test_config_loader_rejects_missing_or_invalid_values(tmp_path: Path, mutate) -> None:
    path = write_config(tmp_path, mutate)

    with pytest.raises(ConfigError):
        load_v2_config(path)


def test_config_loader_reports_missing_section(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"verification": {"enabled": False}}), encoding="utf-8")

    with pytest.raises(ConfigError, match="verification_v2"):
        load_v2_config(path)


def test_config_direct_construction_is_validated_and_frozen() -> None:
    config = load_v2_config(ROOT / "config.yaml")

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.version = "other"  # type: ignore[misc]
    with pytest.raises(ConfigError):
        V2Config(
            "1.0",
            0.65,
            0.60,
            0.60,
            0.25,
            0.0,
            0.0,
            0.0,
            2,
            {"schema": "v2.0"},
            0.0001,
            32,
            1,
            512,
            True,
        )
    with pytest.raises(ConfigError, match="lexical_min_token_length"):
        dataclasses.replace(config, lexical_min_token_length=0)
    with pytest.raises(ConfigError, match="nli_sum_tolerance"):
        dataclasses.replace(config, nli_sum_tolerance=0.0)
    with pytest.raises(ConfigError, match="nli_batch_size"):
        dataclasses.replace(config, nli_batch_size=0)
    with pytest.raises(ConfigError, match="nli_pair_retries"):
        dataclasses.replace(config, nli_pair_retries=-1)
    with pytest.raises(ConfigError, match="nli_max_length"):
        dataclasses.replace(config, nli_max_length=513)
    with pytest.raises(ConfigError, match="nli_reverse"):
        dataclasses.replace(config, nli_reverse=1)  # type: ignore[arg-type]


def test_config_loader_accepts_zero_pair_retries_and_disabled_reverse(
    tmp_path: Path,
) -> None:
    path = write_config(
        tmp_path,
        lambda d: d["verification_v2"]["nli"].update(
            {"pair_retries": 0, "reverse": False, "max_length": 256, "batch_size": 1}
        ),
    )
    config = load_v2_config(path)
    assert config.nli_pair_retries == 0
    assert config.nli_reverse is False
    assert config.nli_max_length == 256
    assert config.nli_batch_size == 1


def test_t1_modules_import_and_load_config_without_model_dependencies() -> None:
    script = """
import json
import sys
import src.v2
import src.v2.types
import src.v2.enums
import src.v2.evidence
import src.v2.observations
import src.v2.decisions
import src.v2.fusion
import src.v2.config
import src.v2.serialization

config = src.v2.load_v2_config()
forbidden = {"torch", "transformers", "sentence_transformers"}
assert config.version == "1.0"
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


def _success(value) -> Measurement:
    return Measurement(
        MeasurementStatus.SUCCESS,
        value,
        (MeasurementAttempt(MeasurementStatus.SUCCESS),),
        False,
        None,
    )


def test_observation_requires_versioned_knowledge_base_scope() -> None:
    unversioned = dataclasses.replace(make_passage(), lineage=SourceLineage("supplied"))

    assert unversioned.lineage.source_version is None  # raw passages stay representable
    with pytest.raises(ValueError, match="source_version"):
        dataclasses.replace(make_observation(), passage=unversioned)


@pytest.mark.parametrize(
    "slot",
    ["nli_forward", "nli_reverse", "grounding", "identity", "numeric", "incompatibility"],
)
def test_observation_rejects_mismatched_measurement_payload(slot: str) -> None:
    wrong = make_grounding() if slot.startswith("nli") else NliScores(0.1, 0.2, 0.7)

    with pytest.raises(ValueError, match="must hold"):
        dataclasses.replace(make_observation(), **{slot: _success(wrong)})


# The claim text has 32 characters and the passage text 47.
_OUT_OF_CLAIM = (0, 33)
_OUT_OF_PASSAGE = (40, 48)


def _bad_incompatibility(**spans) -> Incompatibility:
    values = dict(claim_spans=((0, 4),), passage_spans=((0, 4),))
    values.update(spans)
    return Incompatibility(True, "subject", reason="Direct denial.", **values)


def _bad_identity(**spans) -> Identity:
    identity = make_observation().identity.value
    return Identity(True, (dataclasses.replace(identity.bindings[0], **spans),))


def _bad_numeric(change) -> Numeric:
    numeric = make_numeric()
    return dataclasses.replace(numeric, facts=(change(numeric.facts[0]),))


def _with_fact(side: str, **changes):
    return lambda result: dataclasses.replace(
        result, **{side: dataclasses.replace(getattr(result, side), **changes)}
    )


_OUT_OF_BOUNDS = {
    "incompatibility claim": ("incompatibility", lambda: _bad_incompatibility(claim_spans=(_OUT_OF_CLAIM,))),
    "incompatibility passage": ("incompatibility", lambda: _bad_incompatibility(passage_spans=(_OUT_OF_PASSAGE,))),
    "identity claim": ("identity", lambda: _bad_identity(claim_span=_OUT_OF_CLAIM)),
    "identity passage": ("identity", lambda: _bad_identity(passage_span=_OUT_OF_PASSAGE)),
    "numeric fact": ("numeric", lambda: _bad_numeric(_with_fact("fact", span=_OUT_OF_CLAIM))),
    "numeric fact replaces": ("numeric", lambda: _bad_numeric(_with_fact("fact", replaces=_OUT_OF_CLAIM))),
    "numeric fact qualifier": (
        "numeric",
        lambda: _bad_numeric(
            _with_fact("fact", qualifiers=(NumericQualifier("temporal", "2020", _OUT_OF_CLAIM),))
        ),
    ),
    "numeric passage": (
        "numeric",
        lambda: _bad_numeric(lambda result: dataclasses.replace(result, passage_span=_OUT_OF_PASSAGE)),
    ),
    "numeric matched fact": ("numeric", lambda: _bad_numeric(_with_fact("matched_fact", span=_OUT_OF_PASSAGE))),
}


@pytest.mark.parametrize("case", list(_OUT_OF_BOUNDS))
def test_observation_rejects_out_of_bounds_cited_spans(case: str) -> None:
    slot, build = _OUT_OF_BOUNDS[case]

    with pytest.raises(ValueError, match="out of bounds"):
        dataclasses.replace(make_observation(), **{slot: _success(build())})


def test_replayed_observation_rejects_out_of_bounds_span() -> None:
    observation = dataclasses.replace(
        make_observation(), incompatibility=_success(_bad_incompatibility())
    )
    data = json.loads(dumps(observation))
    data["incompatibility"]["value"]["passage_spans"] = [[1000, 1010]]

    with pytest.raises(ValueError, match="out of bounds"):
        loads(json.dumps(data), PassageObservation)


@pytest.mark.parametrize("code", [ReasonCode.DIRECT_SUPPORT, ReasonCode.PROCESSING_FAILURE])
def test_numeric_records_reject_non_numeric_reason_codes(code: ReasonCode) -> None:
    numeric = make_numeric()

    with pytest.raises(ValueError, match="numeric"):
        dataclasses.replace(numeric, reason_codes=(code,))
    with pytest.raises(ValueError, match="numeric"):
        dataclasses.replace(numeric.facts[0], reason_codes=(code,))


def test_not_applicable_numeric_rejects_reason_codes() -> None:
    with pytest.raises(ValueError, match="NOT_APPLICABLE"):
        Numeric(NumericState.NOT_APPLICABLE, None, (), (ReasonCode.NUMERIC_UNRESOLVED,))


def test_split_only_decision_rejects_direct_support_passage_reason() -> None:
    with pytest.raises(ValueError, match="DIRECT_SUPPORT"):
        make_control_decision(
            passage_reasons=(PassageReason("p2", ReasonCode.DIRECT_SUPPORT, "poisoned"),)
        )


def test_comparison_record_accepts_shared_independent_support() -> None:
    record = pair_comparison(make_supported_control(), make_coherent_decision())

    assert loads(dumps(record), ComparisonRecord) == record


_IMPOSSIBLE_PAIRS = {
    "status": lambda: (
        make_control_decision(),
        make_coherent_decision(
            status=Status.INCOMPLETE,
            verdict=None,
            supporting_evidence=(),
            primary_supporting_evidence=None,
            reason_codes=(ReasonCode.PROCESSING_FAILURE,),
        ),
    ),
    "configuration_version": lambda: (
        make_control_decision(),
        make_coherent_insufficient(configuration_version="2.0"),
    ),
    "supporting_evidence": lambda: (make_control_decision(), make_coherent_decision()),
    "primary_supporting_evidence": lambda: (
        make_supported_control(
            supporting_evidence=("p1", "p2"),
            primary_supporting_evidence="p2",
        ),
        make_coherent_decision(supporting_evidence=("p1", "p2")),
    ),
    "contradicting_evidence": lambda: (
        make_control_decision(),
        make_coherent_insufficient(
            verdict=Verdict.CONTRADICTED,
            contradicting_evidence=("p2",),
            primary_contradicting_evidence="p2",
        ),
    ),
    "primary_contradicting_evidence": lambda: (
        make_supported_control(
            verdict=Verdict.CONFLICTING_EVIDENCE,
            contradicting_evidence=("p2", "p3"),
            primary_contradicting_evidence="p2",
            control_contributors=ControlContributors(
                entailment=ScoredPassage("p1", 0.91),
                grounding=ScoredPassage("p1", 0.72),
                contradicting_evidence=("p2", "p3"),
                same_passage_support=True,
                split_only=False,
            ),
        ),
        make_coherent_decision(
            verdict=Verdict.CONFLICTING_EVIDENCE,
            contradicting_evidence=("p2", "p3"),
            primary_contradicting_evidence="p3",
        ),
    ),
}


@pytest.mark.parametrize("field", list(_IMPOSSIBLE_PAIRS))
def test_comparison_record_rejects_impossible_decision_pairs(field: str) -> None:
    control, coherent = _IMPOSSIBLE_PAIRS[field]()

    with pytest.raises(ValueError, match=f"must agree on {field}"):
        pair_comparison(control, coherent)


@pytest.mark.parametrize("bad_config", ["v1_baseline", "other", ""])
def test_processing_time_rejects_raw_or_unknown_configuration(bad_config: str) -> None:
    with pytest.raises(ValueError, match="ComparisonConfiguration"):
        ProcessingTime(bad_config, 0.1)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_status", ["available", "unavailable", "unknown", ""])
def test_diagnostic_signal_rejects_raw_or_unknown_status(bad_status: str) -> None:
    with pytest.raises(ValueError, match="DiagnosticStatus"):
        DiagnosticSignal("intrinsic_uncertainty", None, status=bad_status)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "configs",
    [
        (),
        (ComparisonConfiguration.V1_BASELINE, ComparisonConfiguration.V2_COHERENT),
    ],
)
def test_comparison_record_requires_timing_for_each_configuration(configs) -> None:
    timings = tuple(ProcessingTime(cfg, 0.1) for cfg in configs)

    with pytest.raises(ValueError, match="processing_time must"):
        dataclasses.replace(make_comparison(), processing_time=timings)


def _competing_result(**overrides) -> NumericFactResult:
    fact = make_numeric().facts[0].fact
    values = dict(
        fact=fact,
        result=FactResult.UNRESOLVED,
        rationale="The passage asserts both 20 and 35 for the same headcount.",
        passage_span=None,
        matched_fact=None,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.COMPETING_VALUES,),
        competing_spans=((14, 16), (36, 38)),
    )
    values.update(overrides)
    return NumericFactResult(**values)


def _competing_numeric(result: NumericFactResult | None = None) -> Numeric:
    return Numeric(
        NumericState.UNRESOLVED,
        0.0,
        (result if result is not None else _competing_result(),),
        (ReasonCode.COMPETING_VALUES,),
    )


def test_competing_numeric_spans_round_trip_without_selecting_a_winner() -> None:
    observation = dataclasses.replace(
        make_observation(), numeric=_success(_competing_numeric())
    )

    restored = loads(dumps(observation), PassageObservation)

    assert restored == observation
    numeric = restored.numeric.value
    assert isinstance(numeric, Numeric)
    result = numeric.facts[0]
    assert result.result is FactResult.UNRESOLVED
    assert result.competing_spans == ((14, 16), (36, 38))
    assert result.passage_span is None
    assert result.matched_fact is None
    assert result.reason_codes == (ReasonCode.COMPETING_VALUES,)
    assert numeric.reason_codes == (ReasonCode.COMPETING_VALUES,)


@pytest.mark.parametrize(
    "spans",
    [
        ((14, 14), (36, 38)),
        ((16, 14), (36, 38)),
        ((14, 16),),
        ((14, 16), (14, 16)),
        "not-a-tuple",
        [(14, 16), (36, 38)],
        ((14, 16), (36,)),
    ],
)
def test_competing_spans_require_two_distinct_well_formed_spans(spans) -> None:
    with pytest.raises(ValueError):
        _competing_result(competing_spans=spans)


def test_unresolved_fact_marked_competing_requires_competing_spans() -> None:
    with pytest.raises(ValueError, match="competing"):
        _competing_result(competing_spans=())


def test_competing_spans_require_the_competing_values_code() -> None:
    with pytest.raises(ValueError, match="COMPETING_VALUES"):
        _competing_result(reason_codes=())


@pytest.mark.parametrize("result", [FactResult.MATCH, FactResult.MISMATCH])
def test_competing_spans_only_apply_to_unresolved_facts(result: FactResult) -> None:
    with pytest.raises(ValueError, match="UNRESOLVED"):
        _competing_result(result=result)


def test_competing_spans_cannot_select_a_winner() -> None:
    with pytest.raises(ValueError, match="winner"):
        _competing_result(passage_span=(14, 16))
    with pytest.raises(ValueError, match="winner"):
        _competing_result(matched_fact=make_numeric().facts[0].fact)


def test_aggregate_competing_code_requires_a_fact_with_competing_spans() -> None:
    bare = _competing_result(competing_spans=(), reason_codes=())
    with pytest.raises(ValueError, match="COMPETING_VALUES"):
        Numeric(NumericState.UNRESOLVED, 0.0, (bare,), (ReasonCode.COMPETING_VALUES,))

    backed = Numeric(
        NumericState.UNRESOLVED,
        0.0,
        (_competing_result(),),
        (ReasonCode.COMPETING_VALUES,),
    )
    assert backed.reason_codes == (ReasonCode.COMPETING_VALUES,)


def test_observation_rejects_out_of_bounds_competing_spans() -> None:
    out_of_bounds = _competing_numeric(
        _competing_result(competing_spans=((14, 16), (40, 48)))
    )

    with pytest.raises(ValueError, match="out of bounds"):
        dataclasses.replace(make_observation(), numeric=_success(out_of_bounds))


def test_replayed_numeric_record_without_competing_spans_is_rejected() -> None:
    observation = dataclasses.replace(
        make_observation(), numeric=_success(_competing_numeric())
    )
    data = json.loads(dumps(observation))
    del data["numeric"]["value"]["facts"][0]["competing_spans"]

    with pytest.raises(ValueError, match="competing_spans"):
        loads(json.dumps(data), PassageObservation)


def test_explicit_local_replacement_round_trips_without_competing_spans() -> None:
    numeric = make_numeric()
    corrected_fact = dataclasses.replace(numeric.facts[0].fact, replaces=(14, 16))
    corrected_result = dataclasses.replace(
        numeric.facts[0],
        fact=corrected_fact,
        matched_fact=corrected_fact,
        passage_span=(36, 38),
        reason_codes=(ReasonCode.LOCAL_REPLACEMENT,),
    )
    corrected = Numeric(
        NumericState.MATCH,
        1.0,
        (corrected_result,),
        (ReasonCode.LOCAL_REPLACEMENT,),
    )
    observation = dataclasses.replace(make_observation(), numeric=_success(corrected))

    restored = loads(dumps(observation), PassageObservation)

    assert restored == observation
    result = restored.numeric.value.facts[0]
    assert result.competing_spans == ()
    assert result.fact.replaces == (14, 16)
    assert result.reason_codes == (ReasonCode.LOCAL_REPLACEMENT,)


def test_schema_version_records_competing_span_contract() -> None:
    config = load_v2_config(ROOT / "config.yaml")

    assert config.rule_versions["schema"] == "v2.1"


def make_coherent_incomplete(**overrides) -> V2Decision:
    values = dict(
        status=Status.INCOMPLETE,
        verdict=None,
        supporting_evidence=(),
        contradicting_evidence=(),
        primary_supporting_evidence=None,
        primary_contradicting_evidence=None,
        reason_codes=(ReasonCode.PROCESSING_FAILURE,),
        passage_reasons=(
            PassageReason("p1", ReasonCode.PROCESSING_FAILURE, "Required measurement failed."),
        ),
        rationale="Required verification could not be completed.",
        diagnostic_signals=(),
    )
    values.update(overrides)
    return make_coherent_decision(**values)


def make_control_incomplete(**overrides) -> V2Decision:
    values = dict(
        status=Status.INCOMPLETE,
        verdict=None,
        supporting_evidence=(),
        contradicting_evidence=(),
        primary_supporting_evidence=None,
        primary_contradicting_evidence=None,
        control_contributors=None,
        reason_codes=(ReasonCode.PROCESSING_FAILURE,),
        passage_reasons=(
            PassageReason("p1", ReasonCode.PROCESSING_FAILURE, "Required measurement failed."),
        ),
        rationale="Required verification could not be completed.",
        diagnostic_signals=(),
    )
    values.update(overrides)
    return make_control_decision(**values)


def test_comparison_missing_v1_and_incomplete_v2_count_as_changed_outcomes() -> None:
    record = dataclasses.replace(
        make_comparison(),
        v1=make_v1_missing(),
        control_decision=make_control_incomplete(),
        coherent_decision=make_coherent_incomplete(),
        changed_v1_to_coherent=True,
        changed_control_to_coherent=False,
    )

    restored = loads(dumps(record), ComparisonRecord)

    assert restored == record
    assert restored.v1.status is V1Status.NO_DECISION
    assert restored.v1.verdict is None
    assert restored.v1.cause == "V1 emitted no aggregated claim decision."
    assert restored.control_decision.status is Status.INCOMPLETE
    assert restored.coherent_decision.status is Status.INCOMPLETE
    assert restored.changed_v1_to_coherent is True
    assert restored.changed_control_to_coherent is False
    with pytest.raises(ValueError, match="changed_v1_to_coherent"):
        dataclasses.replace(record, changed_v1_to_coherent=False)
    with pytest.raises(ValueError, match="changed_control_to_coherent"):
        dataclasses.replace(record, changed_control_to_coherent=True)


def test_comparison_one_missing_verdict_counts_as_changed() -> None:
    record = dataclasses.replace(
        make_comparison(),
        v1=make_v1_missing(),
        control_decision=make_supported_control(),
        coherent_decision=make_coherent_decision(),
        changed_v1_to_coherent=True,
        changed_control_to_coherent=False,
    )

    assert record.changed_v1_to_coherent is True
    assert record.changed_control_to_coherent is False
    with pytest.raises(ValueError, match="changed_v1_to_coherent"):
        dataclasses.replace(record, changed_v1_to_coherent=False)


def test_comparison_actual_fallback_against_incomplete_v2_counts_as_changed() -> None:
    record = dataclasses.replace(
        make_comparison(),
        v1=make_v1_fallback(),
        control_decision=make_control_incomplete(),
        coherent_decision=make_coherent_incomplete(),
        changed_v1_to_coherent=True,
        changed_control_to_coherent=False,
    )

    assert record.v1.verdict == "Low Confidence"
    assert record.v1.fallback is True
    assert record.changed_v1_to_coherent is True
    with pytest.raises(ValueError, match="changed_v1_to_coherent"):
        dataclasses.replace(record, changed_v1_to_coherent=False)


def test_comparison_compares_actual_labels_when_both_verdicts_exist() -> None:
    same = dataclasses.replace(
        make_comparison(),
        v1=V1Result("Supported", V1Status.DECIDED, False, None),
        control_decision=make_supported_control(),
        coherent_decision=make_coherent_decision(),
        changed_v1_to_coherent=False,
        changed_control_to_coherent=False,
    )

    assert same.changed_v1_to_coherent is False
    assert same.changed_control_to_coherent is False
    with pytest.raises(ValueError, match="changed_v1_to_coherent"):
        dataclasses.replace(same, changed_v1_to_coherent=True)

    different = dataclasses.replace(
        same, v1=make_v1_fallback(), changed_v1_to_coherent=True
    )
    assert different.changed_v1_to_coherent is True
    with pytest.raises(ValueError, match="changed_v1_to_coherent"):
        dataclasses.replace(different, changed_v1_to_coherent=False)
