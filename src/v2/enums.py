"""Shared domain enumerations for HD-V2-001."""

from __future__ import annotations

from enum import Enum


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


class FeatureState(str, Enum):
    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"
    UNAVAILABLE = "unavailable"


class V1Status(str, Enum):
    DECIDED = "DECIDED"
    NO_DECISION = "NO_DECISION"


class ComparisonConfiguration(str, Enum):
    V1_BASELINE = "v1_baseline"
    V2_INDEPENDENT_CONTROL = "v2_independent_control"
    V2_COHERENT = "v2_coherent"


class DiagnosticStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


_NUMERIC_REASON_CODES = frozenset(
    {
        ReasonCode.COMPETING_VALUES,
        ReasonCode.LOCAL_REPLACEMENT,
        ReasonCode.NUMERIC_MISMATCH,
        ReasonCode.NUMERIC_UNRESOLVED,
    }
)
