"""Decision records, comparison records, and the §11.2 verdict matrix for HD-V2-001."""

from __future__ import annotations

from dataclasses import dataclass
import math

from ._validation import (
    _bool,
    _enum_tuple,
    _enum_value,
    _finite_number,
    _nonempty_str,
    _optional_nonempty_str,
    _tuple_of,
    _unique_strings,
    _unit_float,
)
from .enums import (
    ComparisonConfiguration,
    DiagnosticStatus,
    Mode,
    ReasonCode,
    Status,
    V1Status,
    Verdict,
)
from .evidence import EvidenceReference


# (has_support, has_contradiction) -> verdict, the §11.2 decision matrix.
_VERDICT_MATRIX = {
    (True, True): Verdict.CONFLICTING_EVIDENCE,
    (True, False): Verdict.SUPPORTED,
    (False, True): Verdict.CONTRADICTED,
    (False, False): Verdict.INSUFFICIENT_EVIDENCE,
}


def resolve_verdict(has_support: bool, has_contradiction: bool) -> Verdict:
    return _VERDICT_MATRIX[(bool(has_support), bool(has_contradiction))]


_SHARED_DECISION_FIELDS = (
    "status",
    "configuration_version",
    "supporting_evidence",
    "primary_supporting_evidence",
    "contradicting_evidence",
    "primary_contradicting_evidence",
)


@dataclass(frozen=True)
class ScoredPassage:
    passage_id: str
    score: float

    def __post_init__(self) -> None:
        _nonempty_str(self.passage_id, "scored passage_id")
        object.__setattr__(self, "score", _unit_float(self.score, "scored passage score"))


@dataclass(frozen=True)
class ControlContributors:
    entailment: ScoredPassage | None
    grounding: ScoredPassage | None
    contradicting_evidence: tuple[str, ...]
    same_passage_support: bool
    split_only: bool

    def __post_init__(self) -> None:
        if self.entailment is not None and not isinstance(self.entailment, ScoredPassage):
            raise ValueError("entailment contributor must be a ScoredPassage or None")
        if self.grounding is not None and not isinstance(self.grounding, ScoredPassage):
            raise ValueError("grounding contributor must be a ScoredPassage or None")
        _unique_strings(self.contradicting_evidence, "control contradicting_evidence")
        _bool(self.same_passage_support, "same_passage_support")
        _bool(self.split_only, "split_only")

        if self.same_passage_support and self.split_only:
            raise ValueError("control support cannot be both same-passage and split-only")
        if self.same_passage_support and (
            self.entailment is None or self.grounding is None
        ):
            raise ValueError("same-passage support requires both qualifying contributors")
        if self.split_only:
            if self.entailment is None or self.grounding is None:
                raise ValueError("split-only support requires both qualifying contributors")
            if self.entailment.passage_id == self.grounding.passage_id:
                raise ValueError("split-only contributors must come from different passages")


@dataclass(frozen=True)
class PassageReason:
    passage_id: str
    code: ReasonCode
    detail: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.passage_id, "passage reason passage_id")
        _enum_value(self.code, ReasonCode, "passage reason code")
        if not isinstance(self.detail, str):
            raise ValueError("passage reason detail must be a string")


@dataclass(frozen=True)
class DiagnosticSignal:
    name: str
    value: float | int | bool | str | None
    status: DiagnosticStatus = DiagnosticStatus.AVAILABLE
    detail: str | None = None

    def __post_init__(self) -> None:
        _nonempty_str(self.name, "diagnostic signal name")
        _enum_value(self.status, DiagnosticStatus, "diagnostic signal status")
        if self.detail is not None:
            _nonempty_str(self.detail, "diagnostic signal detail")
        value = self.value
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("diagnostic signal float must be finite")
        if not (
            value is None
            or isinstance(value, (bool, int, float, str))
        ):
            raise ValueError("diagnostic signal value has an unsupported type")


@dataclass(frozen=True)
class V2Decision:
    claim_id: str
    status: Status
    verdict: Verdict | None
    supporting_evidence: tuple[str, ...]
    contradicting_evidence: tuple[str, ...]
    primary_supporting_evidence: str | None
    primary_contradicting_evidence: str | None
    control_contributors: ControlContributors | None
    reason_codes: tuple[ReasonCode, ...]
    passage_reasons: tuple[PassageReason, ...]
    rationale: str
    diagnostic_signals: tuple[DiagnosticSignal, ...]
    configuration_version: str
    mode: Mode

    def __post_init__(self) -> None:
        _nonempty_str(self.claim_id, "decision claim_id")
        _enum_value(self.status, Status, "decision status")
        if self.verdict is not None:
            _enum_value(self.verdict, Verdict, "decision verdict")
        _unique_strings(self.supporting_evidence, "supporting_evidence")
        _unique_strings(self.contradicting_evidence, "contradicting_evidence")
        _optional_nonempty_str(self.primary_supporting_evidence, "primary_supporting_evidence")
        _optional_nonempty_str(
            self.primary_contradicting_evidence, "primary_contradicting_evidence"
        )
        if self.control_contributors is not None and not isinstance(
            self.control_contributors, ControlContributors
        ):
            raise ValueError("control_contributors must be ControlContributors or None")
        _enum_tuple(self.reason_codes, ReasonCode, "decision reason_codes")
        if not self.reason_codes:
            raise ValueError("a decision must contain at least one reason code")
        _tuple_of(self.passage_reasons, PassageReason, "decision passage_reasons")
        _nonempty_str(self.rationale, "decision rationale")
        _tuple_of(self.diagnostic_signals, DiagnosticSignal, "decision diagnostic_signals")
        _nonempty_str(self.configuration_version, "decision configuration_version")
        _enum_value(self.mode, Mode, "decision mode")

        if not set(self.supporting_evidence).isdisjoint(self.contradicting_evidence):
            raise ValueError("a passage cannot be listed as both supporting and contradicting")
        if (self.primary_supporting_evidence is None) != (not self.supporting_evidence):
            raise ValueError("primary_supporting_evidence must be present exactly when support exists")
        if self.primary_supporting_evidence is not None and (
            self.primary_supporting_evidence not in self.supporting_evidence
        ):
            raise ValueError("primary_supporting_evidence must be listed in supporting_evidence")
        if (self.primary_contradicting_evidence is None) != (not self.contradicting_evidence):
            raise ValueError(
                "primary_contradicting_evidence must be present exactly when contradiction exists"
            )
        if self.primary_contradicting_evidence is not None and (
            self.primary_contradicting_evidence not in self.contradicting_evidence
        ):
            raise ValueError(
                "primary_contradicting_evidence must be listed in contradicting_evidence"
            )

        if self.status is Status.INCOMPLETE:
            if self.verdict is not None:
                raise ValueError("an incomplete decision cannot have a verdict")
            if self.supporting_evidence or self.contradicting_evidence:
                raise ValueError("an incomplete decision cannot cite evidence as decisive")
            if self.control_contributors is not None:
                raise ValueError("an incomplete decision cannot carry control contributors")
            if ReasonCode.PROCESSING_FAILURE not in self.reason_codes:
                raise ValueError("an incomplete decision must include PROCESSING_FAILURE")
        else:
            if self.verdict is None:
                raise ValueError("a complete decision must have a verdict")

        if self.mode is Mode.COHERENT:
            if self.control_contributors is not None:
                raise ValueError("a coherent decision cannot carry control contributors")
            has_support = bool(self.supporting_evidence)
        else:
            if self.status is Status.COMPLETE and self.control_contributors is None:
                raise ValueError("a complete control decision must record its contributors")
            cc = self.control_contributors
            if cc is not None:
                if cc.contradicting_evidence != self.contradicting_evidence:
                    raise ValueError(
                        "control contributor contradiction IDs must match contradicting_evidence"
                    )
                if cc.same_passage_support != bool(self.supporting_evidence):
                    raise ValueError(
                        "same_passage_support must agree with independently supporting passages"
                    )
                both_qualify = cc.entailment is not None and cc.grounding is not None
                if cc.split_only != (both_qualify and not cc.same_passage_support):
                    raise ValueError(
                        "split_only must mark qualifying contributors without an independent supporter"
                    )
                emitted = (*self.reason_codes, *(r.code for r in self.passage_reasons))
                if cc.split_only and ReasonCode.DIRECT_SUPPORT in emitted:
                    raise ValueError("split-only support cannot emit DIRECT_SUPPORT")
            has_support = bool(self.supporting_evidence) or (
                cc is not None and cc.split_only
            )

        if self.status is Status.COMPLETE:
            expected = resolve_verdict(has_support, bool(self.contradicting_evidence))
            if self.verdict is not expected:
                raise ValueError("verdict is inconsistent with cited evidence and mode")


@dataclass(frozen=True)
class V1Result:
    verdict: str | None
    status: V1Status
    fallback: bool
    cause: str | None

    def __post_init__(self) -> None:
        _optional_nonempty_str(self.verdict, "V1 verdict")
        _enum_value(self.status, V1Status, "V1 status")
        _bool(self.fallback, "V1 fallback")
        _optional_nonempty_str(self.cause, "V1 cause")
        if self.status is V1Status.DECIDED and self.verdict is None:
            raise ValueError("a DECIDED V1 result must include its actual verdict")
        if self.status is V1Status.NO_DECISION and self.verdict is not None:
            raise ValueError("a NO_DECISION V1 result must have a null verdict")
        if self.status is V1Status.NO_DECISION and self.cause is None:
            raise ValueError("a NO_DECISION V1 result must record its cause")
        if self.fallback and self.cause is None:
            raise ValueError("a V1 fallback must record its cause")


@dataclass(frozen=True)
class ProcessingTime:
    configuration: ComparisonConfiguration
    seconds: float

    def __post_init__(self) -> None:
        _enum_value(
            self.configuration,
            ComparisonConfiguration,
            "processing time configuration",
        )
        seconds = _finite_number(self.seconds, "processing time seconds")
        if seconds < 0.0:
            raise ValueError("processing time seconds cannot be negative")
        object.__setattr__(self, "seconds", seconds)


def _v1_outcome(result: V1Result) -> tuple[str, str]:
    if result.verdict is not None:
        return ("verdict", result.verdict)
    return ("status", result.status.value)


def _v2_outcome(decision: V2Decision) -> tuple[str, str]:
    if decision.verdict is not None:
        return ("verdict", decision.verdict.value)
    return ("status", decision.status.value)


@dataclass(frozen=True)
class ComparisonRecord:
    claim_id: str
    task_type: str
    original_claim: str
    effective_hypothesis: str
    original_evidence: tuple[EvidenceReference, ...]
    v1: V1Result
    control_decision: V2Decision
    coherent_decision: V2Decision
    changed_v1_to_coherent: bool
    changed_control_to_coherent: bool
    reference_judgment: Verdict | None
    processing_time: tuple[ProcessingTime, ...]
    source_group_id: str | None = None

    def __post_init__(self) -> None:
        for field in ("claim_id", "task_type", "original_claim", "effective_hypothesis"):
            _nonempty_str(getattr(self, field), field)
        _optional_nonempty_str(self.source_group_id, "comparison source_group_id")
        _tuple_of(self.original_evidence, EvidenceReference, "original_evidence")
        if not isinstance(self.v1, V1Result):
            raise ValueError("comparison v1 must be a V1Result")
        if not isinstance(self.control_decision, V2Decision):
            raise ValueError("comparison control_decision must be a V2Decision")
        if not isinstance(self.coherent_decision, V2Decision):
            raise ValueError("comparison coherent_decision must be a V2Decision")
        if self.control_decision.mode is not Mode.INDEPENDENT_CONTROL:
            raise ValueError("control_decision must use independent_control mode")
        if self.coherent_decision.mode is not Mode.COHERENT:
            raise ValueError("coherent_decision must use coherent mode")
        if (
            self.control_decision.claim_id != self.claim_id
            or self.coherent_decision.claim_id != self.claim_id
        ):
            raise ValueError("comparison decisions must share the record claim_id")
        if self.reference_judgment is not None:
            _enum_value(self.reference_judgment, Verdict, "reference_judgment")
        _bool(self.changed_v1_to_coherent, "changed_v1_to_coherent")
        _bool(self.changed_control_to_coherent, "changed_control_to_coherent")

        passage_ids: set[str] = set()
        spans: set[tuple[str, int, int, str | None]] = set()
        for reference in self.original_evidence:
            if reference.passage_id in passage_ids:
                raise ValueError("original_evidence contains a duplicate passage_id")
            passage_ids.add(reference.passage_id)
            span_key = (
                reference.source_id,
                reference.start,
                reference.end,
                reference.field_path,
            )
            if span_key in spans:
                raise ValueError("original_evidence contains a repeated source span")
            spans.add(span_key)

        cited_ids = self._cited_passage_ids()
        missing = cited_ids - passage_ids
        if missing:
            raise ValueError(
                "comparison cites passage IDs absent from original_evidence: "
                + ", ".join(sorted(missing))
            )

        _tuple_of(self.processing_time, ProcessingTime, "processing_time")
        configurations = [entry.configuration for entry in self.processing_time]
        if len(configurations) != len(set(configurations)):
            raise ValueError("processing_time contains duplicate configurations")
        if set(configurations) != set(ComparisonConfiguration):
            raise ValueError(
                "processing_time must time exactly these configurations: "
                + ", ".join(sorted(cfg.value for cfg in ComparisonConfiguration))
            )

        # §15.2: the two V2 configurations differ only in support qualification.
        for field in _SHARED_DECISION_FIELDS:
            if getattr(self.control_decision, field) != getattr(self.coherent_decision, field):
                raise ValueError(f"control and coherent decisions must agree on {field}")

        coherent_outcome = _v2_outcome(self.coherent_decision)
        control_outcome = _v2_outcome(self.control_decision)
        if self.changed_v1_to_coherent != (_v1_outcome(self.v1) != coherent_outcome):
            raise ValueError(
                "changed_v1_to_coherent disagrees with the recorded outcomes"
            )
        if self.changed_control_to_coherent != (control_outcome != coherent_outcome):
            raise ValueError(
                "changed_control_to_coherent disagrees with the recorded outcomes"
            )

    def _cited_passage_ids(self) -> set[str]:
        ids: set[str] = set()
        for decision in (self.control_decision, self.coherent_decision):
            ids.update(decision.supporting_evidence)
            ids.update(decision.contradicting_evidence)
            cc = decision.control_contributors
            if cc is not None:
                ids.update(cc.contradicting_evidence)
                if cc.entailment is not None:
                    ids.add(cc.entailment.passage_id)
                if cc.grounding is not None:
                    ids.add(cc.grounding.passage_id)
        return ids
