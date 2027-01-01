"""Frozen claim, passage, and evidence-reference records for HD-V2-001."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ._validation import (
    Span,
    _bool,
    _finite_number,
    _nonempty_str,
    _optional_nonempty_str,
    _span,
    _validate_evidence_location,
)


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
        _validate_evidence_location(
            self.passage_id,
            self.source_id,
            self.start,
            self.end,
            self.field_path,
            prefix="",
        )
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("passage text must be non-empty")
        if len(self.text) != self.end - self.start:
            raise ValueError("passage text length must equal end - start")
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
class EvidenceReference:
    passage_id: str
    source_id: str
    start: int
    end: int
    field_path: str | None = None

    def __post_init__(self) -> None:
        _validate_evidence_location(
            self.passage_id,
            self.source_id,
            self.start,
            self.end,
            self.field_path,
            prefix="evidence",
        )
