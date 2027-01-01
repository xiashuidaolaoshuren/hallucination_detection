"""Shared fixtures for V2 unit tests: synthetic observations, no models."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from src.v2 import (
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
    NliScores,
    Numeric,
    NumericFact,
    NumericFactResult,
    NumericInterval,
    NumericState,
    Passage,
    PassageObservation,
    PreparedClaim,
    ReasonCode,
    SourceLineage,
    load_v2_config,
)


ROOT = Path(__file__).resolve().parents[3]


def _status(value: MeasurementStatus | str) -> MeasurementStatus:
    return value if isinstance(value, MeasurementStatus) else MeasurementStatus(value)


def _measurement(status, value, error: str | None = None) -> Measurement:
    status = _status(status)
    error = error or f"measurement {status.value}"
    if status is MeasurementStatus.SUCCESS:
        return Measurement(status, value, (MeasurementAttempt(status),), False, None)
    if status is MeasurementStatus.RECOVERED:
        attempts = (
            MeasurementAttempt(MeasurementStatus.FAILED, error="batch failed"),
            MeasurementAttempt(MeasurementStatus.SUCCESS),
        )
        return Measurement(status, value, attempts, False, None)
    return Measurement(
        status,
        None,
        (MeasurementAttempt(status, error=error),),
        False,
        error,
    )


def _numeric(state: NumericState, reason_codes=()) -> Numeric:
    fact = NumericFact(
        subject="Vale",
        relation="employee_headcount",
        quantity=NumericInterval(Decimal("20"), Decimal("20")),
        unit="people",
        qualifiers=(),
        span=(0, 2),
        replaces=None,
        rule_id="numeric.extract.v1",
    )

    def result(kind: FactResult, codes=()) -> NumericFactResult:
        competing = ReasonCode.COMPETING_VALUES in codes
        return NumericFactResult(
            fact=fact,
            result=kind,
            rationale="fixture",
            passage_span=None if competing or kind is FactResult.UNRESOLVED else (0, 4),
            matched_fact=fact if kind is FactResult.MATCH else None,
            rule_id="numeric.compare.v1",
            reason_codes=tuple(codes),
            competing_spans=((0, 6), (7, 9)) if competing else (),
        )

    reason_codes = tuple(reason_codes)
    if state is NumericState.NOT_APPLICABLE:
        return Numeric(state, None, (), reason_codes)
    if state is NumericState.MATCH:
        return Numeric(state, 1.0, (result(FactResult.MATCH),), reason_codes)
    if state is NumericState.MISMATCH:
        return Numeric(state, 0.0, (result(FactResult.MISMATCH),), reason_codes)
    if state is NumericState.PARTIAL_MATCH:
        facts = (result(FactResult.MATCH), result(FactResult.UNRESOLVED))
        return Numeric(state, 0.5, facts, reason_codes)
    return Numeric(state, 0.0, (result(FactResult.UNRESOLVED, reason_codes),), reason_codes)


def _build_observation(
    passage_id: str = "p1",
    *,
    claim: PreparedClaim | None = None,
    text: str | None = None,
    entailment: float = 0.90,
    contradiction: float = 0.05,
    neutral: float = 0.05,
    grounding: float | None = 0.85,
    identity_resolved: bool = True,
    numeric_state: NumericState = NumericState.NOT_APPLICABLE,
    numeric_reason_codes=(),
    incompatible: bool = False,
    retrieval_source: str | None = "supplied",
    retrieval_scores=None,
    feature_unavailable: bool = False,
    forward_status="success",
    forward_error: str | None = None,
    reverse_status="unavailable",
    grounding_status="success",
    identity_status="success",
    numeric_status="success",
    incompatibility_status="success",
    source_version: str | None = "kb-v1",
) -> PassageObservation:
    if claim is None:
        original = "Vale employed 20 people in 2020."
        claim = PreparedClaim(
            claim_id="c1",
            answer_id="a1",
            source_group_id="sg1",
            task_type="QA",
            original_text=original,
            effective_hypothesis=original,
            char_span=(0, len(original)),
            source_mode="recorded",
        )
    passage_text = text if text is not None else f"Source {passage_id} states the fact."
    passage = Passage(
        passage_id=passage_id,
        source_id=f"source-{passage_id}",
        start=0,
        end=len(passage_text),
        field_path=None,
        text=passage_text,
        retrieval_source=retrieval_source,
        retrieval_scores=(
            retrieval_scores
            if retrieval_scores is not None
            else ({"dense": 0.9} if retrieval_source == "dense" else {})
        ),
        lineage=SourceLineage("independent supplied source", source_version=source_version),
    )

    if grounding is None:
        grounding_value = Grounding(
            None,
            FeatureValue(FeatureState.NOT_APPLICABLE),
            FeatureValue(FeatureState.NOT_APPLICABLE),
            FeatureValue(FeatureState.NOT_APPLICABLE),
        )
    elif feature_unavailable:
        grounding_value = Grounding(
            None,
            FeatureValue(FeatureState.APPLICABLE, 1.0),
            FeatureValue(FeatureState.NOT_APPLICABLE),
            FeatureValue(FeatureState.UNAVAILABLE, reason="overlap failed"),
        )
    else:
        grounding_value = Grounding(
            grounding,
            FeatureValue(FeatureState.APPLICABLE, min(1.0, grounding)),
            FeatureValue(FeatureState.NOT_APPLICABLE),
            FeatureValue(FeatureState.APPLICABLE, min(1.0, grounding)),
        )

    identity_value = Identity(
        identity_resolved,
        (
            IdentityBinding(
                role="subject",
                claim_span=(0, 4),
                resolved=True,
                passage_span=(0, 4),
                mention="Vale",
                matched_text="Vale",
                reason="Exact match in subject role.",
            ),
        )
        if identity_resolved
        else (
            IdentityBinding(
                role="subject",
                claim_span=(0, 4),
                resolved=False,
                mention="Vale",
                reason="Subject could not be bound.",
            ),
        ),
    )

    numeric_value = _numeric(numeric_state, numeric_reason_codes)

    incompatibility_value = Incompatibility(
        proven=incompatible,
        refuted_role="completion year" if incompatible else None,
        claim_spans=((0, min(20, len(claim.original_text))),) if incompatible else (),
        passage_spans=((0, min(20, len(passage_text))),) if incompatible else (),
        reason="Direct denial of the asserted role."
        if incompatible
        else "No refutation established.",
    )

    accepted = (MeasurementStatus.SUCCESS, MeasurementStatus.RECOVERED)
    return PassageObservation(
        claim=claim,
        passage=passage,
        nli_forward=_measurement(
            forward_status,
            NliScores(entailment, contradiction, neutral)
            if _status(forward_status) in accepted
            else None,
            forward_error,
        ),
        nli_reverse=_measurement(
            reverse_status,
            NliScores(0.1, 0.2, 0.7) if _status(reverse_status) in accepted else None,
        ),
        grounding=_measurement(
            grounding_status,
            grounding_value if _status(grounding_status) in accepted else None,
        ),
        identity=_measurement(
            identity_status,
            identity_value if _status(identity_status) in accepted else None,
        ),
        numeric=_measurement(
            numeric_status,
            numeric_value if _status(numeric_status) in accepted else None,
        ),
        incompatibility=_measurement(
            incompatibility_status,
            incompatibility_value
            if _status(incompatibility_status) in accepted
            else None,
        ),
    )


@pytest.fixture
def make_observation():
    return _build_observation


@pytest.fixture
def v2_config():
    return load_v2_config(ROOT / "config.yaml")
