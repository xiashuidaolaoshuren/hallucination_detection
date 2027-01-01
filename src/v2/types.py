"""Shared, model-free data contracts for HD-V2-001 (T1).

The records in this module preserve what was observed, what failed and which
frozen inputs a measurement belongs to.  They deliberately contain no fusion,
binding, numeric-comparison or evaluation logic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
import math
from typing import Generic, TypeVar


Span = tuple[int, int]
T = TypeVar("T")


class Verdict(str, Enum):
    SUPPORTED = "Supported"
    CONTRADICTED = "Contradicted"
    INSUFFICIENT_EVIDENCE = "Insufficient Evidence"
    CONFLICTING_EVIDENCE = "Conflicting Evidence"


class Status(str, Enum):
    COMPLETE = "Complete"
    INCOMPLETE = "Incomplete"


class NumericState(str, Enum):
    NOT_APPLICABLE = "NOT_APPLICABLE"
    MATCH = "MATCH"
    PARTIAL_MATCH = "PARTIAL_MATCH"
    MISMATCH = "MISMATCH"
    UNRESOLVED = "UNRESOLVED"


class FactResult(str, Enum):
    MATCH = "Match"
    MISMATCH = "Mismatch"
    UNRESOLVED = "Unresolved"
    Match = "Match"
    Mismatch = "Mismatch"
    Unresolved = "Unresolved"


class MeasurementStatus(str, Enum):
    SUCCESS = "success"
    RECOVERED = "recovered"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class ReasonCode(str, Enum):
    DIRECT_SUPPORT = "DIRECT_SUPPORT"
    DIRECT_CONTRADICTION = "DIRECT_CONTRADICTION"
    CONFLICTING_SOURCES = "CONFLICTING_SOURCES"
    IDENTITY_UNRESOLVED = "IDENTITY_UNRESOLVED"
    NO_APPLICABLE_GROUNDING = "NO_APPLICABLE_GROUNDING"
    INCOMPATIBILITY_UNPROVEN = "INCOMPATIBILITY_UNPROVEN"
    COMPETING_VALUES = "COMPETING_VALUES"
    LOCAL_REPLACEMENT = "LOCAL_REPLACEMENT"
    SPLIT_CONTRIBUTORS = "SPLIT_CONTRIBUTORS"
    INSUFFICIENT_ENTAILMENT = "INSUFFICIENT_ENTAILMENT"
    INSUFFICIENT_GROUNDING = "INSUFFICIENT_GROUNDING"
    NUMERIC_MISMATCH = "NUMERIC_MISMATCH"
    NUMERIC_UNRESOLVED = "NUMERIC_UNRESOLVED"
    NEUTRAL_EVIDENCE = "NEUTRAL_EVIDENCE"
    NO_EVIDENCE = "NO_EVIDENCE"
    PROCESSING_FAILURE = "PROCESSING_FAILURE"


class Mode(str, Enum):
    COHERENT = "coherent"
    INDEPENDENT_CONTROL = "independent_control"


# (has_support, has_contradiction) -> verdict, the §11.2 decision matrix.
_VERDICT_MATRIX = {
    (True, True): Verdict.CONFLICTING_EVIDENCE,
    (True, False): Verdict.SUPPORTED,
    (False, True): Verdict.CONTRADICTED,
    (False, False): Verdict.INSUFFICIENT_EVIDENCE,
}


def resolve_verdict(has_support: bool, has_contradiction: bool) -> Verdict:
    return _VERDICT_MATRIX[(bool(has_support), bool(has_contradiction))]


_NUMERIC_REASON_CODES = frozenset(
    {
        ReasonCode.COMPETING_VALUES,
        ReasonCode.LOCAL_REPLACEMENT,
        ReasonCode.NUMERIC_MISMATCH,
        ReasonCode.NUMERIC_UNRESOLVED,
    }
)
_COMPARISON_CONFIGURATIONS = frozenset(
    {"v1_baseline", "v2_independent_control", "v2_coherent"}
)
_SHARED_DECISION_FIELDS = (
    "status",
    "configuration_version",
    "supporting_evidence",
    "primary_supporting_evidence",
    "contradicting_evidence",
    "primary_contradicting_evidence",
)


class FeatureState(str, Enum):
    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"
    UNAVAILABLE = "unavailable"


class V1Status(str, Enum):
    DECIDED = "DECIDED"
    NO_DECISION = "NO_DECISION"


def _nonempty_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _optional_nonempty_str(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _nonempty_str(value, field)


def _bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field} must be a boolean")
    return value


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _unit_float(value: object, field: str) -> float:
    number = _finite_number(value, field)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{field} must be between 0 and 1")
    return number


def _optional_unit_float(value: object, field: str) -> float | None:
    if value is None:
        return None
    return _unit_float(value, field)


def _enum_value(value: object, enum_type: type[Enum], field: str) -> Enum:
    if not isinstance(value, enum_type):
        raise ValueError(f"{field} must be a {enum_type.__name__}")
    return value


def _span(value: object, field: str, *, allow_empty: bool = False) -> Span:
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError(f"{field} must be a (start, end) tuple")
    start, end = value
    if type(start) is not int or type(end) is not int:
        raise ValueError(f"{field} offsets must be integers")
    if start < 0 or end < start:
        raise ValueError(f"{field} has invalid end offset")
    if not allow_empty and end == start:
        raise ValueError(f"{field} must cover at least one character")
    return value


def _tuple_of(value: object, item_type: type, field: str) -> tuple:
    if not isinstance(value, tuple):
        raise ValueError(f"{field} must be a tuple")
    if not all(isinstance(item, item_type) for item in value):
        raise ValueError(f"{field} has an item of the wrong type")
    return value


def _unique_strings(value: object, field: str) -> tuple[str, ...]:
    values = _tuple_of(value, str, field)
    seen: set[str] = set()
    for item in values:
        _nonempty_str(item, field)
        if item in seen:
            raise ValueError(f"{field} contains duplicate identifier {item!r}")
        seen.add(item)
    return values


def _enum_tuple(value: object, enum_type: type[Enum], field: str, *, unique: bool = True) -> tuple:
    values = _tuple_of(value, enum_type, field)
    if unique and len(set(values)) != len(values):
        raise ValueError(f"{field} contains duplicate values")
    return values


@dataclass(frozen=True)
class RetrievalScore:
    metric: str
    value: float

    def __post_init__(self) -> None:
        _nonempty_str(self.metric, "retrieval score metric")
        object.__setattr__(self, "value", _finite_number(self.value, "retrieval score value"))


@dataclass(frozen=True)
class SourceLineage:
    origin: str
    source_version: str | None = None
    derived_from_answer: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.origin, "lineage origin")
        _optional_nonempty_str(self.source_version, "lineage source_version")
        _bool(self.derived_from_answer, "lineage derived_from_answer")
        if not isinstance(self.note, str):
            raise ValueError("lineage note must be a string")


@dataclass(frozen=True)
class PreparedClaim:
    claim_id: str
    answer_id: str
    source_group_id: str
    task_type: str
    original_text: str
    effective_hypothesis: str
    char_span: Span
    source_mode: str

    def __post_init__(self) -> None:
        for field in (
            "claim_id",
            "answer_id",
            "source_group_id",
            "task_type",
            "original_text",
            "effective_hypothesis",
            "source_mode",
        ):
            _nonempty_str(getattr(self, field), field)
        _span(self.char_span, "char_span")


@dataclass(frozen=True)
class Passage:
    passage_id: str
    source_id: str
    start: int
    end: int
    field_path: str | None
    text: str
    retrieval_source: str | None
    retrieval_scores: tuple[RetrievalScore, ...] | Mapping[str, float]
    lineage: SourceLineage | str

    def __post_init__(self) -> None:
        _nonempty_str(self.passage_id, "passage_id")
        _nonempty_str(self.source_id, "source_id")
        if type(self.start) is not int or type(self.end) is not int:
            raise ValueError("passage offsets must be integers")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("passage end offset must be greater than start")
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("passage text must be non-empty")
        if len(self.text) != self.end - self.start:
            raise ValueError("passage text length must equal end - start")
        _optional_nonempty_str(self.field_path, "field_path")
        _optional_nonempty_str(self.retrieval_source, "retrieval_source")

        scores = self.retrieval_scores
        if isinstance(scores, Mapping):
            normalized_scores = tuple(
                RetrievalScore(metric, score_value)
                for metric, score_value in sorted(scores.items())
            )
        elif isinstance(scores, tuple) and all(
            isinstance(item, RetrievalScore) for item in scores
        ):
            normalized_scores = scores
        else:
            raise ValueError(
                "retrieval_scores must be a tuple of RetrievalScore or a mapping"
            )
        object.__setattr__(self, "retrieval_scores", normalized_scores)

        lineage = self.lineage
        if isinstance(lineage, str):
            lineage = SourceLineage(lineage)
        elif not isinstance(lineage, SourceLineage):
            raise ValueError("lineage must be SourceLineage or a string")
        object.__setattr__(self, "lineage", lineage)


@dataclass(frozen=True)
class MeasurementAttempt:
    status: MeasurementStatus
    error: str | None = None
    fallback_used: bool = False

    def __post_init__(self) -> None:
        _enum_value(self.status, MeasurementStatus, "attempt status")
        if self.status is MeasurementStatus.RECOVERED:
            raise ValueError("an individual attempt cannot have recovered status")
        if self.error is not None:
            _nonempty_str(self.error, "attempt error")
        _bool(self.fallback_used, "attempt fallback_used")
        if self.status is MeasurementStatus.FAILED and self.error is None:
            raise ValueError("a failed attempt must record an error")
        if self.status is MeasurementStatus.SUCCESS and self.fallback_used:
            raise ValueError("a successful attempt cannot use a fallback")


@dataclass(frozen=True)
class Measurement(Generic[T]):
    status: MeasurementStatus
    value: T | None
    attempts: tuple[MeasurementAttempt, ...]
    fallback_used: bool
    error: str | None

    def __post_init__(self) -> None:
        _enum_value(self.status, MeasurementStatus, "measurement status")
        _tuple_of(self.attempts, MeasurementAttempt, "measurement attempts")
        _bool(self.fallback_used, "measurement fallback_used")
        if self.error is not None:
            _nonempty_str(self.error, "measurement error")

        accepted = self.status in (
            MeasurementStatus.SUCCESS,
            MeasurementStatus.RECOVERED,
        )
        if accepted and self.value is None:
            raise ValueError("a successful or recovered measurement must have a value")
        if not accepted and self.value is not None:
            raise ValueError("an unavailable or failed measurement cannot have a value")

        if accepted:
            if self.fallback_used:
                raise ValueError("a successful or recovered measurement cannot use a fallback")
            if self.error is not None:
                raise ValueError("a successful or recovered measurement cannot carry a terminal error")
            if not self.attempts or self.attempts[-1].status is not MeasurementStatus.SUCCESS:
                raise ValueError("a successful or recovered measurement must end in a successful attempt")

        if self.status is MeasurementStatus.SUCCESS:
            if any(attempt.status is not MeasurementStatus.SUCCESS for attempt in self.attempts):
                raise ValueError("prior failures must be recorded as a recovered measurement")
        elif self.status is MeasurementStatus.RECOVERED:
            if len(self.attempts) < 2 or not any(
                attempt.status
                in (MeasurementStatus.FAILED, MeasurementStatus.UNAVAILABLE)
                for attempt in self.attempts[:-1]
            ):
                raise ValueError("a recovered measurement must retain a prior failed attempt")
        elif self.status is MeasurementStatus.FAILED:
            if not self.attempts or self.attempts[-1].status is not MeasurementStatus.FAILED:
                raise ValueError("a failed measurement must end in a failed attempt")
            if any(attempt.status is MeasurementStatus.SUCCESS for attempt in self.attempts):
                raise ValueError("a failed measurement cannot contain a successful attempt")
            if self.error is None:
                raise ValueError("a failed measurement must record an error")
        else:  # UNAVAILABLE
            if any(attempt.status is MeasurementStatus.SUCCESS for attempt in self.attempts):
                raise ValueError("an unavailable measurement cannot contain a successful attempt")


@dataclass(frozen=True)
class NliScores:
    entailment: float
    contradiction: float
    neutral: float

    def __post_init__(self) -> None:
        for field in ("entailment", "contradiction", "neutral"):
            object.__setattr__(self, field, _unit_float(getattr(self, field), field))


@dataclass(frozen=True)
class FeatureValue:
    state: FeatureState
    value: float | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        _enum_value(self.state, FeatureState, "feature state")
        if self.reason is not None:
            _nonempty_str(self.reason, "feature reason")
        if self.state is FeatureState.APPLICABLE:
            if self.value is None:
                raise ValueError("an applicable feature must have a value")
            object.__setattr__(self, "value", _unit_float(self.value, "feature value"))
        else:
            if self.value is not None:
                raise ValueError("a non-applicable or unavailable feature cannot have a value")


@dataclass(frozen=True)
class Grounding:
    score: float | None
    entity: FeatureValue
    numeric: FeatureValue
    lexical: FeatureValue

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", _optional_unit_float(self.score, "grounding score"))
        for field in ("entity", "numeric", "lexical"):
            if not isinstance(getattr(self, field), FeatureValue):
                raise ValueError(f"grounding {field} must be a FeatureValue")
        features = (self.entity, self.numeric, self.lexical)
        if any(feature.state is FeatureState.UNAVAILABLE for feature in features):
            if self.score is not None:
                raise ValueError("grounding with an unavailable feature must have no score")
        elif any(feature.state is FeatureState.APPLICABLE for feature in features):
            if self.score is None:
                raise ValueError("grounding with applicable features must have a score")
        elif self.score is not None:
            raise ValueError("grounding with no applicable features must be undefined")


@dataclass(frozen=True)
class IdentityBinding:
    role: str
    claim_span: Span
    resolved: bool
    passage_span: Span | None = None
    mention: str = ""
    matched_text: str | None = None
    alias_basis: str | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.role, "identity role")
        _span(self.claim_span, "identity claim_span")
        _bool(self.resolved, "identity resolved")
        if self.passage_span is not None:
            _span(self.passage_span, "identity passage_span")
        if not isinstance(self.mention, str):
            raise ValueError("identity mention must be a string")
        _optional_nonempty_str(self.matched_text, "identity matched_text")
        _optional_nonempty_str(self.alias_basis, "identity alias_basis")
        _nonempty_str(self.reason, "identity reason")
        if self.resolved:
            if self.passage_span is None:
                raise ValueError("a resolved identity must record its passage span")
            if self.matched_text is None:
                raise ValueError("a resolved identity must record the matched text")


@dataclass(frozen=True)
class Identity:
    all_resolved: bool
    bindings: tuple[IdentityBinding, ...]

    def __post_init__(self) -> None:
        _bool(self.all_resolved, "all_resolved")
        _tuple_of(self.bindings, IdentityBinding, "identity bindings")
        if self.all_resolved != all(binding.resolved for binding in self.bindings):
            raise ValueError("all_resolved must agree with every identity binding")


@dataclass(frozen=True)
class NumericInterval:
    lower: Decimal | None
    upper: Decimal | None
    lower_inclusive: bool = True
    upper_inclusive: bool = True
    vague: bool = False

    def __post_init__(self) -> None:
        for field in ("lower", "upper"):
            endpoint = getattr(self, field)
            if endpoint is not None:
                if not isinstance(endpoint, Decimal) or not endpoint.is_finite():
                    raise ValueError(f"numeric interval {field} must be a finite Decimal")
        _bool(self.lower_inclusive, "lower_inclusive")
        _bool(self.upper_inclusive, "upper_inclusive")
        _bool(self.vague, "numeric interval vague")

        if self.lower is None and self.lower_inclusive:
            object.__setattr__(self, "lower_inclusive", False)
        if self.upper is None and self.upper_inclusive:
            object.__setattr__(self, "upper_inclusive", False)

        if self.lower is not None and self.upper is not None:
            if self.lower > self.upper:
                raise ValueError("numeric interval lower bound exceeds upper bound")
            if self.lower == self.upper and not (
                self.lower_inclusive and self.upper_inclusive
            ):
                raise ValueError("numeric interval bounds describe an empty interval")

    @classmethod
    def exact(cls, value: Decimal) -> "NumericInterval":
        return cls(value, value)


@dataclass(frozen=True)
class NumericQualifier:
    kind: str
    value: str
    span: Span | None = None

    def __post_init__(self) -> None:
        _nonempty_str(self.kind, "numeric qualifier kind")
        _nonempty_str(self.value, "numeric qualifier value")
        if self.span is not None:
            _span(self.span, "numeric qualifier span")


@dataclass(frozen=True)
class NumericFact:
    subject: str | None
    relation: str | None
    quantity: NumericInterval
    unit: str | None
    qualifiers: tuple[NumericQualifier | str, ...]
    span: Span
    replaces: Span | None = None
    rule_id: str = ""

    def __post_init__(self) -> None:
        _optional_nonempty_str(self.subject, "numeric fact subject")
        _optional_nonempty_str(self.relation, "numeric fact relation")
        if not isinstance(self.quantity, NumericInterval):
            raise ValueError("numeric fact quantity must be a NumericInterval")
        _optional_nonempty_str(self.unit, "numeric fact unit")
        if not isinstance(self.qualifiers, tuple):
            raise ValueError("numeric fact qualifiers must be a tuple")
        qualifiers: list[NumericQualifier] = []
        for qualifier in self.qualifiers:
            if isinstance(qualifier, str):
                qualifier = NumericQualifier("text", qualifier)
            elif not isinstance(qualifier, NumericQualifier):
                raise ValueError("numeric fact qualifiers have an invalid item")
            qualifiers.append(qualifier)
        object.__setattr__(self, "qualifiers", tuple(qualifiers))
        _span(self.span, "numeric fact span")
        if self.replaces is not None:
            _span(self.replaces, "numeric fact replaces")
        if not isinstance(self.rule_id, str):
            raise ValueError("numeric fact rule_id must be a string")


def _fact_spans(fact: NumericFact) -> list[Span]:
    spans = [fact.span, fact.replaces, *(qualifier.span for qualifier in fact.qualifiers)]
    return [span for span in spans if span is not None]


def _numeric_reason_codes(value: object, field: str) -> None:
    codes = _enum_tuple(value, ReasonCode, field)
    foreign = [code.value for code in codes if code not in _NUMERIC_REASON_CODES]
    if foreign:
        raise ValueError(f"{field} has non-numeric codes: {', '.join(foreign)}")


@dataclass(frozen=True)
class NumericFactResult:
    fact: NumericFact
    result: FactResult
    rationale: str
    passage_span: Span | None = None
    matched_fact: NumericFact | None = None
    rule_id: str = ""
    reason_codes: tuple[ReasonCode, ...] = ()
    competing_spans: tuple[Span, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.fact, NumericFact):
            raise ValueError("numeric fact result must reference a NumericFact")
        _enum_value(self.result, FactResult, "fact result")
        _nonempty_str(self.rationale, "fact result rationale")
        if self.passage_span is not None:
            _span(self.passage_span, "fact result passage_span")
        if self.matched_fact is not None and not isinstance(self.matched_fact, NumericFact):
            raise ValueError("matched_fact must be a NumericFact or None")
        if not isinstance(self.rule_id, str):
            raise ValueError("fact result rule_id must be a string")
        _numeric_reason_codes(self.reason_codes, "fact result reason_codes")
        if not isinstance(self.competing_spans, tuple):
            raise ValueError("fact result competing_spans must be a tuple")
        spans = tuple(
            _span(span, "fact result competing span") for span in self.competing_spans
        )
        if len(set(spans)) != len(spans):
            raise ValueError("fact result competing_spans must be distinct")
        marked = ReasonCode.COMPETING_VALUES in self.reason_codes
        if spans:
            if len(spans) < 2:
                raise ValueError(
                    "competing numeric values require at least two distinct competing spans"
                )
            if not marked:
                raise ValueError(
                    "competing spans require the COMPETING_VALUES reason code"
                )
            if self.result is not FactResult.UNRESOLVED:
                raise ValueError("competing spans require an UNRESOLVED numeric fact")
            if self.passage_span is not None or self.matched_fact is not None:
                raise ValueError(
                    "competing spans retain both values without selecting a winner"
                )
        elif marked:
            raise ValueError(
                "COMPETING_VALUES requires at least two distinct competing spans"
            )


@dataclass(frozen=True)
class Numeric:
    state: NumericState
    coverage: float | None
    facts: tuple[NumericFactResult, ...]
    reason_codes: tuple[ReasonCode, ...]

    def __post_init__(self) -> None:
        _enum_value(self.state, NumericState, "numeric state")
        _tuple_of(self.facts, NumericFactResult, "numeric facts")
        _numeric_reason_codes(self.reason_codes, "numeric reason_codes")
        if ReasonCode.COMPETING_VALUES in self.reason_codes and not any(
            ReasonCode.COMPETING_VALUES in fact.reason_codes and fact.competing_spans
            for fact in self.facts
        ):
            raise ValueError(
                "numeric COMPETING_VALUES reason code requires a fact with competing spans"
            )

        if self.state is NumericState.NOT_APPLICABLE:
            if self.reason_codes:
                raise ValueError("NOT_APPLICABLE numeric verification cannot carry reason codes")
            if self.coverage is not None or self.facts:
                raise ValueError(
                    "NOT_APPLICABLE numeric verification requires no facts and no coverage"
                )
            return

        if not self.facts:
            raise ValueError("a numeric state other than NOT_APPLICABLE requires facts")
        if self.coverage is None:
            raise ValueError("a numeric state other than NOT_APPLICABLE requires coverage")
        coverage = _unit_float(self.coverage, "numeric coverage")
        object.__setattr__(self, "coverage", coverage)

        results = [fact.result for fact in self.facts]
        has_match = FactResult.MATCH in results
        has_mismatch = FactResult.MISMATCH in results
        has_unresolved = FactResult.UNRESOLVED in results

        if self.state is NumericState.MATCH:
            if has_mismatch or has_unresolved or coverage != 1.0:
                raise ValueError("MATCH requires every required fact to match and coverage 1.0")
        elif self.state is NumericState.PARTIAL_MATCH:
            if has_mismatch or not has_match or not has_unresolved:
                raise ValueError(
                    "PARTIAL_MATCH requires at least one match, one unresolved fact and no mismatch"
                )
            if not 0.0 < coverage < 1.0:
                raise ValueError("PARTIAL_MATCH requires coverage strictly between 0 and 1")
        elif self.state is NumericState.MISMATCH:
            if not has_mismatch:
                raise ValueError("MISMATCH requires at least one mismatched fact")
        else:  # UNRESOLVED
            if has_match or has_mismatch or not all(
                result is FactResult.UNRESOLVED for result in results
            ):
                raise ValueError("UNRESOLVED requires only unresolved facts")
            if coverage != 0.0:
                raise ValueError("UNRESOLVED requires coverage 0.0")


@dataclass(frozen=True)
class Incompatibility:
    proven: bool
    refuted_role: str | None
    claim_spans: tuple[Span, ...]
    passage_spans: tuple[Span, ...]
    reason: str

    def __post_init__(self) -> None:
        _bool(self.proven, "incompatibility proven")
        if self.refuted_role is not None:
            _nonempty_str(self.refuted_role, "refuted_role")
        if not isinstance(self.claim_spans, tuple):
            raise ValueError("claim_spans must be a tuple")
        for span in self.claim_spans:
            _span(span, "incompatibility claim span")
        if not isinstance(self.passage_spans, tuple):
            raise ValueError("passage_spans must be a tuple")
        for span in self.passage_spans:
            _span(span, "incompatibility passage span")
        _nonempty_str(self.reason, "incompatibility reason")
        if self.proven:
            if self.refuted_role is None:
                raise ValueError("a proven incompatibility must name the refuted role")
            if not self.claim_spans or not self.passage_spans:
                raise ValueError("a proven incompatibility must cite claim and passage spans")
        elif self.refuted_role is not None:
            raise ValueError("an unproven incompatibility cannot name a refuted role")


@dataclass(frozen=True)
class PassageObservation:
    claim: PreparedClaim
    passage: Passage
    nli_forward: Measurement[NliScores]
    nli_reverse: Measurement[NliScores]
    grounding: Measurement[Grounding]
    identity: Measurement[Identity]
    numeric: Measurement[Numeric]
    incompatibility: Measurement[Incompatibility]

    def __post_init__(self) -> None:
        if not isinstance(self.claim, PreparedClaim):
            raise ValueError("observation claim must be a PreparedClaim")
        if not isinstance(self.passage, Passage):
            raise ValueError("observation passage must be a Passage")
        if self.passage.lineage.source_version is None:
            raise ValueError("observation passage lineage must record a source_version")
        for field, payload_type in (
            ("nli_forward", NliScores),
            ("nli_reverse", NliScores),
            ("grounding", Grounding),
            ("identity", Identity),
            ("numeric", Numeric),
            ("incompatibility", Incompatibility),
        ):
            measurement = getattr(self, field)
            if not isinstance(measurement, Measurement):
                raise ValueError(f"observation {field} must be a Measurement")
            if measurement.value is not None and not isinstance(measurement.value, payload_type):
                raise ValueError(f"observation {field} must hold {payload_type.__name__}")
        self._validate_cited_spans()

    def _validate_cited_spans(self) -> None:
        """Every cited span must lie inside the frozen text it refers to (§10.4)."""

        claim_spans: list[Span] = []
        passage_spans: list[Span] = []
        if self.incompatibility.value is not None:
            claim_spans.extend(self.incompatibility.value.claim_spans)
            passage_spans.extend(self.incompatibility.value.passage_spans)
        if self.identity.value is not None:
            for binding in self.identity.value.bindings:
                claim_spans.append(binding.claim_span)
                if binding.passage_span is not None:
                    passage_spans.append(binding.passage_span)
        if self.numeric.value is not None:
            for result in self.numeric.value.facts:
                claim_spans.extend(_fact_spans(result.fact))
                passage_spans.extend(result.competing_spans)
                if result.passage_span is not None:
                    passage_spans.append(result.passage_span)
                if result.matched_fact is not None:
                    passage_spans.extend(_fact_spans(result.matched_fact))

        for spans, text, label in (
            (claim_spans, self.claim.original_text, "claim"),
            (passage_spans, self.passage.text, "passage"),
        ):
            for span in spans:
                if span[1] > len(text):
                    raise ValueError(f"{label} span {span} is out of bounds for its text")

    @property
    def claim_id(self) -> str:
        return self.claim.claim_id

    @property
    def passage_id(self) -> str:
        return self.passage.passage_id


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
    status: str = "available"
    detail: str | None = None

    def __post_init__(self) -> None:
        _nonempty_str(self.name, "diagnostic signal name")
        _nonempty_str(self.status, "diagnostic signal status")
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
class EvidenceReference:
    passage_id: str
    source_id: str
    start: int
    end: int
    field_path: str | None = None

    def __post_init__(self) -> None:
        _nonempty_str(self.passage_id, "evidence passage_id")
        _nonempty_str(self.source_id, "evidence source_id")
        if type(self.start) is not int or type(self.end) is not int:
            raise ValueError("evidence reference offsets must be integers")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("evidence reference has invalid end offset")
        _optional_nonempty_str(self.field_path, "evidence field_path")


@dataclass(frozen=True)
class ProcessingTime:
    configuration: str
    seconds: float

    def __post_init__(self) -> None:
        _nonempty_str(self.configuration, "processing time configuration")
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
        if set(configurations) != _COMPARISON_CONFIGURATIONS:
            raise ValueError(
                "processing_time must time exactly these configurations: "
                + ", ".join(sorted(_COMPARISON_CONFIGURATIONS))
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

    @property
    def v1_verdict(self) -> str | None:
        return self.v1.verdict

    @property
    def v1_comparison_status(self) -> V1Status:
        return self.v1.status

    @property
    def v1_fallback(self) -> bool:
        return self.v1.fallback

    @property
    def v1_cause(self) -> str | None:
        return self.v1.cause

    @property
    def control_verdict(self) -> Verdict | None:
        return self.control_decision.verdict

    @property
    def control_status(self) -> Status:
        return self.control_decision.status

    @property
    def control_contributors(self) -> ControlContributors | None:
        return self.control_decision.control_contributors

    @property
    def control_reason_codes(self) -> tuple[ReasonCode, ...]:
        return self.control_decision.reason_codes

    @property
    def coherent_verdict(self) -> Verdict | None:
        return self.coherent_decision.verdict

    @property
    def coherent_status(self) -> Status:
        return self.coherent_decision.status

    @property
    def coherent_reason_codes(self) -> tuple[ReasonCode, ...]:
        return self.coherent_decision.reason_codes
