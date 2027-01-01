"""Measurement envelopes, detector payloads, and passage observations for HD-V2-001."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Generic

from ._validation import (
    Span,
    T,
    _bool,
    _enum_tuple,
    _enum_value,
    _nonempty_str,
    _optional_nonempty_str,
    _optional_unit_float,
    _span,
    _tuple_of,
    _unit_float,
)
from .enums import (
    FactResult,
    FeatureState,
    MeasurementStatus,
    NumericState,
    ReasonCode,
    _NUMERIC_REASON_CODES,
)
from .evidence import Passage, PreparedClaim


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
