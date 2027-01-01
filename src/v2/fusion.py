"""Passage rules and claim-level fusion for HD-V2-001 §§10–13 and §15.2.

The module is model-free and deterministic. Pool membership, the two support
tests, contradiction votes and required-measurement failure handling are shared
by `V2 Coherent` and `V2 Independent Control`. The control differs only in how
support is qualified: its entailment and grounding contributors may come from
different passages, which yields split-only support that is never presented as
independent support.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .config import V2Config
from .types import (
    ControlContributors,
    DiagnosticSignal,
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
    ScoredPassage,
    Status,
    V2Decision,
    Verdict,
    _NUMERIC_REASON_CODES,
    resolve_verdict,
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
    ReasonCode.COMPETING_VALUES: "Incompatible values are asserted for the same numeric fact.",
    ReasonCode.LOCAL_REPLACEMENT: "A same-passage correction replaces an earlier value.",
    ReasonCode.NEUTRAL_EVIDENCE: "Neutral is the dominant NLI class.",
    ReasonCode.NO_EVIDENCE: "No candidate evidence passages were supplied.",
    ReasonCode.PROCESSING_FAILURE: "A required measurement failed or is unavailable.",
}


@dataclass(frozen=True)
class _PassageAssessment:
    """One passage's pool, test, vote and reason state for a single claim."""

    observation: PassageObservation
    failures: tuple[str, ...]
    passes_entailment: bool
    passes_grounding: bool
    supports: bool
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


@dataclass(frozen=True)
class _Outcome:
    """Shared fusion result; `Mode` only changes which support is qualified."""

    verdict: Verdict
    supporting: tuple[_PassageAssessment, ...]
    contradicting: tuple[_PassageAssessment, ...]
    entailment: _PassageAssessment | None
    grounding: _PassageAssessment | None
    split_only: bool
    codes: tuple[ReasonCode, ...]
    rationale: str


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

    versions = {o.passage.lineage.source_version for o in by_id.values()}
    if len(versions) > 1:
        raise ValueError(
            "observations mix knowledge-base source_version values: "
            + ", ".join(sorted(versions))
        )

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

    pool_reasons: list[ReasonCode] = []
    if not failed:
        assert identity is not None and numeric is not None and grounding is not None
        if not identity.all_resolved:
            pool_reasons.append(ReasonCode.IDENTITY_UNRESOLVED)
        if numeric.state is NumericState.MISMATCH:
            pool_reasons.append(ReasonCode.NUMERIC_MISMATCH)
        elif numeric.state not in _QUALIFYING_NUMERIC:
            pool_reasons.append(ReasonCode.NUMERIC_UNRESOLVED)
        if grounding.score is None:
            pool_reasons.append(ReasonCode.NO_APPLICABLE_GROUNDING)
    in_pool = not failed and not pool_reasons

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
        codes.extend(pool_reasons)
        if in_pool and not supports and not contradicts:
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
            for fact in numeric.facts:
                codes.extend(fact.reason_codes)

    return _PassageAssessment(
        observation=observation,
        failures=failures,
        passes_entailment=passes_entailment,
        passes_grounding=passes_grounding,
        supports=supports,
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


def _control_contributors(
    assessments: Sequence[_PassageAssessment],
) -> tuple[_PassageAssessment | None, _PassageAssessment | None]:
    """Highest passing entailment and highest passing grounding, ties by smaller ID."""

    entailment = min(
        (a for a in assessments if a.passes_entailment),
        key=lambda a: (-a.nli.entailment, a.passage_id),
        default=None,
    )
    grounding = min(
        (a for a in assessments if a.passes_grounding),
        key=lambda a: (-a.grounding.score, a.passage_id),
        default=None,
    )
    return entailment, grounding


def _numeric_codes(assessments: Sequence[_PassageAssessment]) -> set[ReasonCode]:
    """Numeric explanations contributed only by decisive passages (§13.1)."""

    return {
        code
        for assessment in assessments
        for code in assessment.codes
        if code in _NUMERIC_REASON_CODES
    }


def _outcome(
    assessments: Sequence[_PassageAssessment],
    mode: Mode,
) -> _Outcome:
    supporting = tuple(
        sorted(
            (a for a in assessments if a.supports),
            key=lambda a: (-a.support_rank, a.passage_id),
        )
    )
    contradicting = tuple(
        sorted(
            (a for a in assessments if a.contradicts),
            key=lambda a: (-a.contradiction_rank, a.passage_id),
        )
    )

    entailment: _PassageAssessment | None = None
    grounding: _PassageAssessment | None = None
    if mode is Mode.INDEPENDENT_CONTROL:
        entailment, grounding = _control_contributors(assessments)
    split_only = entailment is not None and grounding is not None and not supporting

    verdict = resolve_verdict(bool(supporting) or split_only, bool(contradicting))
    support_code = ReasonCode.DIRECT_SUPPORT if supporting else ReasonCode.SPLIT_CONTRIBUTORS
    numeric_support_codes = _numeric_codes(supporting)
    if split_only:
        numeric_support_codes |= _numeric_codes((entailment, grounding))
    numeric_contradiction_codes = _numeric_codes(contradicting)

    def support_phrase() -> str:
        if supporting:
            return "passage(s) " + ", ".join(sorted(a.passage_id for a in supporting))
        return (
            f"split contributors (entailment: {entailment.passage_id}, "
            f"grounding: {grounding.passage_id})"
        )

    if verdict is Verdict.CONFLICTING_EVIDENCE:
        codes = _sort_codes(
            (
                support_code,
                ReasonCode.DIRECT_CONTRADICTION,
                ReasonCode.CONFLICTING_SOURCES,
                *numeric_support_codes,
                *numeric_contradiction_codes,
            )
        )
        rationale = (
            "Qualifying support from "
            + support_phrase()
            + " and qualifying contradiction from passage(s) "
            + ", ".join(sorted(a.passage_id for a in contradicting))
            + "; neither side overrides the other."
        )
    elif verdict is Verdict.SUPPORTED:
        codes = _sort_codes((support_code, *numeric_support_codes))
        if supporting:
            rationale = (
                f"Passage {supporting[0].passage_id} independently passes both the entailment "
                "and grounding tests"
                + (
                    f"; {len(supporting)} supporting passage(s) qualify."
                    if len(supporting) > 1
                    else "."
                )
            )
        else:
            rationale = (
                f"No single passage passes both tests: entailment comes from "
                f"{entailment.passage_id} and grounding from {grounding.passage_id}, "
                "so the support is split-only and does not establish the claim."
            )
    elif verdict is Verdict.CONTRADICTED:
        codes = _sort_codes(
            (ReasonCode.DIRECT_CONTRADICTION, *numeric_contradiction_codes)
        )
        rationale = (
            f"Passage {contradicting[0].passage_id} provides a qualifying contradiction "
            "with a proven incompatibility."
        )
    else:
        if not assessments:
            codes = (ReasonCode.NO_EVIDENCE,)
            rationale = "No candidate evidence passages were supplied."
        else:
            present = {code for a in assessments for code in a.codes}
            # These two say no passage entails the claim, which is false claim-wide
            # once any passage passes the test (§13.1).
            if any(a.passes_entailment for a in assessments):
                present -= {ReasonCode.INSUFFICIENT_ENTAILMENT, ReasonCode.NEUTRAL_EVIDENCE}
            codes = tuple(c for c in ReasonCode if c in present)
            rationale = (
                "No passage independently supports or contradicts the claim; "
                + f"{len(assessments)} candidate passage(s) were insufficient."
            )

    return _Outcome(
        verdict=verdict,
        supporting=supporting,
        contradicting=contradicting,
        entailment=entailment,
        grounding=grounding,
        split_only=split_only,
        codes=codes,
        rationale=rationale,
    )


def _failure_decision(
    claim: PreparedClaim,
    assessments: Sequence[_PassageAssessment],
    config: V2Config,
    mode: Mode,
    diagnostic_signals: tuple[DiagnosticSignal, ...],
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
        diagnostic_signals=diagnostic_signals,
        configuration_version=config.version,
        mode=mode,
    )


def _passage_reasons(
    assessments: Sequence[_PassageAssessment],
    extra: Mapping[str, ReasonCode],
) -> tuple[PassageReason, ...]:
    reasons: list[PassageReason] = []
    for assessment in assessments:
        codes = set(assessment.codes)
        if assessment.passage_id in extra:
            codes.add(extra[assessment.passage_id])
        for code in _sort_codes(codes):
            reasons.append(
                PassageReason(assessment.passage_id, code, _REASON_DETAIL.get(code, ""))
            )
    return tuple(reasons)


def _control_record(outcome: _Outcome, mode: Mode) -> ControlContributors | None:
    if mode is not Mode.INDEPENDENT_CONTROL:
        return None
    entailment = outcome.entailment
    grounding = outcome.grounding
    return ControlContributors(
        entailment=(
            ScoredPassage(entailment.passage_id, entailment.nli.entailment)
            if entailment is not None
            else None
        ),
        grounding=(
            ScoredPassage(grounding.passage_id, grounding.grounding.score)
            if grounding is not None
            else None
        ),
        contradicting_evidence=tuple(sorted(a.passage_id for a in outcome.contradicting)),
        same_passage_support=bool(outcome.supporting),
        split_only=outcome.split_only,
    )


def decide(
    claim: PreparedClaim,
    observations: Sequence[PassageObservation],
    config: V2Config,
    mode: Mode = Mode.COHERENT,
    *,
    diagnostic_signals: tuple[DiagnosticSignal, ...] = (),
) -> V2Decision:
    """Decide one claim from its passage observations.

    `Mode.COHERENT` requires a single passage to pass both support tests.
    `Mode.INDEPENDENT_CONTROL` also reports split-only support from separate
    contributors, without listing them as supporting evidence. Optional
    `diagnostic_signals` are recorded unchanged and never affect the verdict.
    """

    if not isinstance(mode, Mode):
        raise ValueError(f"mode must be a Mode, got {mode!r}")
    if not isinstance(config, V2Config):
        raise ValueError("config must be a V2Config")

    assessments = _assess_all(claim, observations, config)
    if any(assessment.failures for assessment in assessments):
        return _failure_decision(claim, assessments, config, mode, diagnostic_signals)

    outcome = _outcome(assessments, mode)
    extra: dict[str, ReasonCode] = {}
    if outcome.split_only:
        extra[outcome.entailment.passage_id] = ReasonCode.SPLIT_CONTRIBUTORS
        extra[outcome.grounding.passage_id] = ReasonCode.SPLIT_CONTRIBUTORS

    return V2Decision(
        claim_id=claim.claim_id,
        status=Status.COMPLETE,
        verdict=outcome.verdict,
        supporting_evidence=tuple(sorted(a.passage_id for a in outcome.supporting)),
        contradicting_evidence=tuple(sorted(a.passage_id for a in outcome.contradicting)),
        primary_supporting_evidence=(
            outcome.supporting[0].passage_id if outcome.supporting else None
        ),
        primary_contradicting_evidence=(
            outcome.contradicting[0].passage_id if outcome.contradicting else None
        ),
        control_contributors=_control_record(outcome, mode),
        reason_codes=outcome.codes,
        passage_reasons=_passage_reasons(assessments, extra),
        rationale=outcome.rationale,
        diagnostic_signals=diagnostic_signals,
        configuration_version=config.version,
        mode=mode,
    )
