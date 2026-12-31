"""Passage rules and claim-level fusion for V2 Coherent (HD-V2-001 §§10–13).

The module is model-free and deterministic.  Pool membership, the two support
tests, contradiction votes and required-measurement failure handling live in
shared private helpers so `V2 Independent Control` (T2b) reuses them unchanged
and differs only in how support is qualified.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .config import V2Config
from .types import (
    FeatureState,
    Grounding,
    Measurement,
    MeasurementStatus,
    Mode,
    NliScores,
    NumericState,
    PassageObservation,
    PassageReason,
    PreparedClaim,
    ReasonCode,
    Status,
    V2Decision,
    Verdict,
)


_ACCEPTED = (MeasurementStatus.SUCCESS, MeasurementStatus.RECOVERED)
_QUALIFYING_NUMERIC = (NumericState.MATCH, NumericState.NOT_APPLICABLE)
_REQUIRED_MEASUREMENTS = (
    "nli_forward",
    "grounding",
    "identity",
    "numeric",
    "incompatibility",
)
_CODE_ORDER = {code: index for index, code in enumerate(ReasonCode)}

_REASON_DETAIL = {
    ReasonCode.DIRECT_SUPPORT: "Passes both the entailment and grounding tests.",
    ReasonCode.DIRECT_CONTRADICTION: "Qualifying contradiction NLI and proven incompatibility.",
    ReasonCode.CONFLICTING_SOURCES: "Qualifying support and contradiction coexist.",
    ReasonCode.IDENTITY_UNRESOLVED: "An essential identity is not resolved in this passage.",
    ReasonCode.NO_APPLICABLE_GROUNDING: "Grounding has no applicable features and is undefined.",
    ReasonCode.INCOMPATIBILITY_UNPROVEN: (
        "Contradiction NLI passes its threshold, but incompatibility is not proven."
    ),
    ReasonCode.SPLIT_CONTRIBUTORS: "Support depends on separate passages.",
    ReasonCode.INSUFFICIENT_ENTAILMENT: "No dominant entailment above its threshold.",
    ReasonCode.INSUFFICIENT_GROUNDING: "Entailment passes but grounding is not above its threshold.",
    ReasonCode.NUMERIC_MISMATCH: "A required numeric fact mismatches this passage.",
    ReasonCode.NUMERIC_UNRESOLVED: "A required numeric fact is not matched.",
    ReasonCode.NEUTRAL_EVIDENCE: "Neutral is the dominant NLI class.",
    ReasonCode.NO_EVIDENCE: "No candidate evidence passages were supplied.",
    ReasonCode.PROCESSING_FAILURE: "A required measurement failed or is unavailable.",
}


@dataclass(frozen=True)
class _PassageAssessment:
    """One passage's pool, test, vote and reason state for a single claim."""

    observation: PassageObservation
    failures: tuple[str, ...]
    in_pool: bool
    passes_entailment: bool
    passes_grounding: bool
    supports: bool
    nli_contradiction_ok: bool
    incompatibility_proven: bool
    contradicts: bool
    codes: tuple[ReasonCode, ...]

    @property
    def passage_id(self) -> str:
        return self.observation.passage_id

    @property
    def nli(self) -> NliScores | None:
        value = self.observation.nli_forward.value
        return value if isinstance(value, NliScores) else None

    @property
    def grounding(self) -> Grounding | None:
        value = self.observation.grounding.value
        return value if isinstance(value, Grounding) else None

    @property
    def support_rank(self) -> float:
        scores = self.nli
        grounding = self.grounding
        assert scores is not None and grounding is not None and grounding.score is not None
        return scores.entailment * grounding.score

    @property
    def contradiction_rank(self) -> float:
        scores = self.nli
        assert scores is not None
        return scores.contradiction


def _sort_codes(codes) -> tuple[ReasonCode, ...]:
    return tuple(sorted(set(codes), key=_CODE_ORDER.__getitem__))


def _validate_and_sort(
    claim: PreparedClaim,
    observations: Sequence[PassageObservation],
) -> list[PassageObservation]:
    if not isinstance(claim, PreparedClaim):
        raise ValueError("claim must be a PreparedClaim")
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise ValueError("observations must be a sequence of PassageObservation")

    by_id: dict[str, PassageObservation] = {}
    for observation in observations:
        if not isinstance(observation, PassageObservation):
            raise ValueError("observations must contain PassageObservation instances")
        if observation.claim != claim:
            raise ValueError(
                f"Observation for claim {observation.claim_id!r} does not match "
                f"supplied claim {claim.claim_id!r}"
            )
        pid = observation.passage_id
        previous = by_id.get(pid)
        if previous is not None and previous != observation:
            raise ValueError(
                f"Passage ID {pid!r} appears with conflicting passage texts or measurements"
            )
        by_id[pid] = observation

    return [by_id[pid] for pid in sorted(by_id)]


def _required_failures(observation: PassageObservation) -> tuple[str, ...]:
    failures: list[str] = []
    for name in _REQUIRED_MEASUREMENTS:
        measurement: Measurement = getattr(observation, name)
        if measurement.status not in _ACCEPTED:
            detail = measurement.error or measurement.status.value
            failures.append(f"{name} ({detail})")

    grounding_measurement = observation.grounding
    if (
        grounding_measurement.status in _ACCEPTED
        and grounding_measurement.value is not None
    ):
        grounding: Grounding = grounding_measurement.value
        for feature_name in ("entity", "numeric", "lexical"):
            feature = getattr(grounding, feature_name)
            if feature.state is FeatureState.UNAVAILABLE:
                failures.append(f"grounding.{feature_name} (unavailable)")
    return tuple(failures)


def _assess_passage(
    observation: PassageObservation,
    config: V2Config,
) -> _PassageAssessment:
    failures = _required_failures(observation)
    failed = bool(failures)

    grounding = observation.grounding.value if observation.grounding.status in _ACCEPTED else None
    identity = observation.identity.value if observation.identity.status in _ACCEPTED else None
    numeric = observation.numeric.value if observation.numeric.status in _ACCEPTED else None
    incompatibility = (
        observation.incompatibility.value
        if observation.incompatibility.status in _ACCEPTED
        else None
    )
    scores = observation.nli_forward.value if observation.nli_forward.status in _ACCEPTED else None

    pool_reason: ReasonCode | None = None
    if not failed:
        assert identity is not None and numeric is not None and grounding is not None
        if not identity.all_resolved:
            pool_reason = ReasonCode.IDENTITY_UNRESOLVED
        elif numeric.state is NumericState.MISMATCH:
            pool_reason = ReasonCode.NUMERIC_MISMATCH
        elif numeric.state not in _QUALIFYING_NUMERIC:
            pool_reason = ReasonCode.NUMERIC_UNRESOLVED
        elif grounding.score is None:
            pool_reason = ReasonCode.NO_APPLICABLE_GROUNDING
    in_pool = not failed and pool_reason is None

    passes_entailment = False
    passes_grounding = False
    nli_contradiction_ok = False
    neutral_dominant = False

    if scores is not None:
        e, c, n = scores.entailment, scores.contradiction, scores.neutral
        entailment_dominant = e > c and e > n
        contradiction_dominant = c > e and c > n
        neutral_dominant = n > e and n > c
        nli_contradiction_ok = (
            contradiction_dominant
            and c > config.contradiction_threshold
            and n <= config.neutrality_ceiling
        )
        if in_pool:
            passes_entailment = entailment_dominant and e > config.entailment_threshold
            passes_grounding = (
                grounding is not None and grounding.score > config.grounding_threshold
            )
    elif in_pool:  # Defensive: in_pool already excludes missing forward NLI.
        passes_entailment = False
        passes_grounding = False

    supports = in_pool and passes_entailment and passes_grounding
    incompatibility_proven = incompatibility is not None and incompatibility.proven
    contradicts = nli_contradiction_ok and incompatibility_proven

    codes: list[ReasonCode] = []
    if failed:
        codes.append(ReasonCode.PROCESSING_FAILURE)
    else:
        if supports:
            codes.append(ReasonCode.DIRECT_SUPPORT)
        if contradicts:
            codes.append(ReasonCode.DIRECT_CONTRADICTION)
        if pool_reason is not None:
            codes.append(pool_reason)
        elif not supports and in_pool:
            if not passes_entailment:
                codes.append(
                    ReasonCode.NEUTRAL_EVIDENCE
                    if neutral_dominant
                    else ReasonCode.INSUFFICIENT_ENTAILMENT
                )
            elif not passes_grounding:
                codes.append(ReasonCode.INSUFFICIENT_GROUNDING)
        if nli_contradiction_ok and not incompatibility_proven:
            codes.append(ReasonCode.INCOMPATIBILITY_UNPROVEN)
        if numeric is not None:
            codes.extend(numeric.reason_codes)

    return _PassageAssessment(
        observation=observation,
        failures=failures,
        in_pool=in_pool,
        passes_entailment=passes_entailment,
        passes_grounding=passes_grounding,
        supports=supports,
        nli_contradiction_ok=nli_contradiction_ok,
        incompatibility_proven=incompatibility_proven,
        contradicts=contradicts,
        codes=_sort_codes(codes),
    )


def _assess_all(
    claim: PreparedClaim,
    observations: Sequence[PassageObservation],
    config: V2Config,
) -> list[_PassageAssessment]:
    return [
        _assess_passage(observation, config)
        for observation in _validate_and_sort(claim, observations)
    ]


def _failure_decision(
    claim: PreparedClaim,
    assessments: Sequence[_PassageAssessment],
    config: V2Config,
    mode: Mode,
) -> V2Decision:
    failing = [a for a in assessments if a.failures]
    failed_ids = [a.passage_id for a in failing]
    passage_reasons = tuple(
        PassageReason(
            a.passage_id,
            ReasonCode.PROCESSING_FAILURE,
            "Required measurement failed: " + "; ".join(a.failures),
        )
        for a in failing
    )
    rationale = (
        "Required verification could not be completed for passage(s) "
        + ", ".join(failed_ids)
        + ". Verdict withheld rather than inferred from partial evidence."
    )
    return V2Decision(
        claim_id=claim.claim_id,
        status=Status.INCOMPLETE,
        verdict=None,
        supporting_evidence=(),
        contradicting_evidence=(),
        primary_supporting_evidence=None,
        primary_contradicting_evidence=None,
        control_contributors=None,
        reason_codes=(ReasonCode.PROCESSING_FAILURE,),
        passage_reasons=passage_reasons,
        rationale=rationale,
        diagnostic_signals=(),
        configuration_version=config.version,
        mode=mode,
    )


def _passage_reasons(
    assessments: Sequence[_PassageAssessment],
) -> tuple[PassageReason, ...]:
    reasons: list[PassageReason] = []
    for assessment in assessments:
        for code in assessment.codes:
            reasons.append(
                PassageReason(assessment.passage_id, code, _REASON_DETAIL.get(code, ""))
            )
    return tuple(reasons)


def _coherent_verdict_and_codes(
    assessments: Sequence[_PassageAssessment],
) -> tuple[Verdict, tuple[str, ...], tuple[str, ...], str | None, str | None, tuple[ReasonCode, ...], str]:
    supporting = sorted(
        (a for a in assessments if a.supports),
        key=lambda a: (-a.support_rank, a.passage_id),
    )
    contradicting = sorted(
        (a for a in assessments if a.contradicts),
        key=lambda a: (-a.contradiction_rank, a.passage_id),
    )

    supporting_ids = tuple(sorted(a.passage_id for a in supporting))
    contradicting_ids = tuple(sorted(a.passage_id for a in contradicting))
    primary_support = supporting[0].passage_id if supporting else None
    primary_contradict = contradicting[0].passage_id if contradicting else None

    if supporting and contradicting:
        verdict = Verdict.CONFLICTING_EVIDENCE
        codes = (
            ReasonCode.DIRECT_SUPPORT,
            ReasonCode.DIRECT_CONTRADICTION,
            ReasonCode.CONFLICTING_SOURCES,
        )
        rationale = (
            "Qualifying support from passage(s) "
            + ", ".join(supporting_ids)
            + " and qualifying contradiction from passage(s) "
            + ", ".join(contradicting_ids)
            + "; neither side overrides the other."
        )
    elif supporting:
        verdict = Verdict.SUPPORTED
        codes = (ReasonCode.DIRECT_SUPPORT,)
        rationale = (
            f"Passage {primary_support} independently passes both the entailment and grounding tests"
            + (f"; {len(supporting_ids)} supporting passage(s) qualify." if len(supporting_ids) > 1 else ".")
        )
    elif contradicting:
        verdict = Verdict.CONTRADICTED
        codes = (ReasonCode.DIRECT_CONTRADICTION,)
        rationale = (
            f"Passage {primary_contradict} provides a qualifying contradiction with a proven incompatibility."
        )
    else:
        verdict = Verdict.INSUFFICIENT_EVIDENCE
        if not assessments:
            codes = (ReasonCode.NO_EVIDENCE,)
            rationale = "No candidate evidence passages were supplied."
        else:
            present = {code for a in assessments for code in a.codes}
            codes = tuple(c for c in ReasonCode if c in present)
            rationale = (
                "No passage independently supports or contradicts the claim; "
                + f"{len(assessments)} candidate passage(s) were insufficient."
            )

    return (
        verdict,
        supporting_ids,
        contradicting_ids,
        primary_support,
        primary_contradict,
        codes,
        rationale,
    )


def decide(
    claim: PreparedClaim,
    observations: Sequence[PassageObservation],
    config: V2Config,
    mode: Mode = Mode.COHERENT,
) -> V2Decision:
    """Decide one claim from its passage observations (V2 Coherent only in T2a)."""

    if not isinstance(mode, Mode):
        raise ValueError(f"mode must be a Mode, got {mode!r}")
    if mode is Mode.INDEPENDENT_CONTROL:
        raise NotImplementedError("V2 Independent Control is implemented in task T2b")
    if not isinstance(config, V2Config):
        raise ValueError("config must be a V2Config")

    assessments = _assess_all(claim, observations, config)
    if any(assessment.failures for assessment in assessments):
        return _failure_decision(claim, assessments, config, mode)

    (
        verdict,
        supporting_ids,
        contradicting_ids,
        primary_support,
        primary_contradict,
        codes,
        rationale,
    ) = _coherent_verdict_and_codes(assessments)

    return V2Decision(
        claim_id=claim.claim_id,
        status=Status.COMPLETE,
        verdict=verdict,
        supporting_evidence=supporting_ids,
        contradicting_evidence=contradicting_ids,
        primary_supporting_evidence=primary_support,
        primary_contradicting_evidence=primary_contradict,
        control_contributors=None,
        reason_codes=codes,
        passage_reasons=_passage_reasons(assessments),
        rationale=rationale,
        diagnostic_signals=(),
        configuration_version=config.version,
        mode=mode,
    )
