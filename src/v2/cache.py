"""Scoped raw-NLI score cache keyed by full HD-V2-001 §15.4 compatibility."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .enums import MeasurementStatus
from .evidence import Passage, PreparedClaim
from .nli import NliCompatibility, NliDirection, validate_nli_scores
from .observations import Measurement, MeasurementAttempt, NliScores
from .serialization import dumps, loads


def _nonempty_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _exact_text(value: object, field: str) -> str:
    # Same rule as Passage.text: whitespace is content, only "" is absent.
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _is_valid_cached_measurement(measurement: object, sum_tolerance: float) -> bool:
    if not isinstance(measurement, Measurement):
        return False
    if measurement.status not in (
        MeasurementStatus.SUCCESS,
        MeasurementStatus.RECOVERED,
    ):
        return False
    if measurement.fallback_used is not False or measurement.error is not None:
        return False
    if not isinstance(measurement.attempts, tuple) or not measurement.attempts:
        return False
    if not all(isinstance(a, MeasurementAttempt) for a in measurement.attempts):
        return False
    if measurement.attempts[-1].status is not MeasurementStatus.SUCCESS:
        return False
    if measurement.status is MeasurementStatus.SUCCESS:
        if any(a.status is not MeasurementStatus.SUCCESS for a in measurement.attempts):
            return False
    else:
        if len(measurement.attempts) < 2 or not any(
            a.status in (MeasurementStatus.FAILED, MeasurementStatus.UNAVAILABLE)
            for a in measurement.attempts[:-1]
        ):
            return False
    try:
        validate_nli_scores(measurement.value, sum_tolerance)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class CacheKey:
    scope_id: str
    answer_id: str
    kb_version: str
    premise: str
    hypothesis: str
    direction: NliDirection
    compatibility: NliCompatibility

    def __post_init__(self) -> None:
        _nonempty_str(self.scope_id, "cache key scope_id")
        _nonempty_str(self.answer_id, "cache key answer_id")
        _nonempty_str(self.kb_version, "cache key kb_version")
        _exact_text(self.premise, "cache key premise")
        _exact_text(self.hypothesis, "cache key hypothesis")
        if not isinstance(self.direction, NliDirection):
            raise ValueError("cache key direction must be an NliDirection")
        if not isinstance(self.compatibility, NliCompatibility):
            raise ValueError("cache key compatibility must be an NliCompatibility")


@dataclass(frozen=True)
class CacheEntry:
    key: CacheKey
    measurement: Measurement[NliScores]

    def __post_init__(self) -> None:
        if not isinstance(self.key, CacheKey):
            raise ValueError("cache entry key must be a CacheKey")
        if not _is_valid_cached_measurement(
            self.measurement, self.key.compatibility.sum_tolerance
        ):
            raise ValueError(
                "cache entry measurement must be a validated SUCCESS or RECOVERED "
                "NliScores measurement with success provenance"
            )


def _entry_sort_key(key: CacheKey) -> tuple[str, ...]:
    return (
        key.scope_id,
        key.answer_id,
        key.kb_version,
        key.direction.value,
        key.premise,
        key.hypothesis,
        dumps(key.compatibility),
    )


class NliCache:
    """In-memory raw-NLI score cache with strict compatibility keys and JSONL persistence."""

    def __init__(
        self,
        *,
        scope_id: str,
        compatibility: NliCompatibility,
        answer_id: str | None = None,
        kb_version: str | None = None,
    ) -> None:
        self._scope_id = _nonempty_str(scope_id, "cache scope_id")
        if not isinstance(compatibility, NliCompatibility):
            raise ValueError("cache compatibility must be an NliCompatibility")
        self._compatibility = compatibility
        self._answer_id = (
            _nonempty_str(answer_id, "cache answer_id") if answer_id is not None else None
        )
        self._kb_version = (
            _nonempty_str(kb_version, "cache kb_version") if kb_version is not None else None
        )
        self._entries: dict[CacheKey, Measurement[NliScores]] = {}

    @property
    def scope_id(self) -> str:
        return self._scope_id

    @property
    def compatibility(self) -> NliCompatibility:
        return self._compatibility

    @property
    def answer_id(self) -> str | None:
        return self._answer_id

    @property
    def kb_version(self) -> str | None:
        return self._kb_version

    def __len__(self) -> int:
        return len(self._entries)

    def _matches_scope(self, key: CacheKey) -> bool:
        if key.scope_id != self._scope_id:
            return False
        if key.compatibility != self._compatibility:
            return False
        if self._answer_id is not None and key.answer_id != self._answer_id:
            return False
        if self._kb_version is not None and key.kb_version != self._kb_version:
            return False
        return True

    def make_key(
        self,
        *,
        answer_id: str,
        kb_version: str,
        premise: str,
        hypothesis: str,
        direction: NliDirection,
        compatibility: NliCompatibility | None = None,
    ) -> CacheKey:
        """Build a full frozen cache key scoped to this cache's ``scope_id``."""

        return CacheKey(
            scope_id=self._scope_id,
            answer_id=answer_id,
            kb_version=kb_version,
            premise=premise,
            hypothesis=hypothesis,
            direction=direction,
            compatibility=self._compatibility if compatibility is None else compatibility,
        )

    def key_for_pair(
        self,
        claim: PreparedClaim,
        passage: Passage,
        direction: NliDirection,
        *,
        compatibility: NliCompatibility | None = None,
    ) -> CacheKey:
        """Build the exact cache key for one ``(claim, passage, direction)`` pair."""

        if not isinstance(claim, PreparedClaim):
            raise ValueError("claim must be a PreparedClaim")
        if not isinstance(passage, Passage):
            raise ValueError("passage must be a Passage")
        if passage.lineage.source_version is None:
            raise ValueError("passage lineage must record a source_version for caching")
        if not isinstance(direction, NliDirection):
            raise ValueError("direction must be an NliDirection")

        if direction is NliDirection.FORWARD:
            premise, hypothesis = passage.text, claim.effective_hypothesis
        else:
            premise, hypothesis = claim.effective_hypothesis, passage.text
        return self.make_key(
            answer_id=claim.answer_id,
            kb_version=passage.lineage.source_version,
            premise=premise,
            hypothesis=hypothesis,
            direction=direction,
            compatibility=compatibility,
        )

    def lookup(self, key: CacheKey) -> Measurement[NliScores] | None:
        """Return a validated raw measurement on an exact compatible hit, else ``None``."""

        if not isinstance(key, CacheKey) or not self._matches_scope(key):
            return None
        measurement = self._entries.get(key)
        if measurement is None:
            return None
        if not _is_valid_cached_measurement(measurement, key.compatibility.sum_tolerance):
            return None
        return measurement

    def lookup_pair(
        self,
        claim: PreparedClaim,
        passage: Passage,
        direction: NliDirection,
        *,
        compatibility: NliCompatibility | None = None,
    ) -> Measurement[NliScores] | None:
        """Read a cached measurement for one exact claim–passage pair without a scorer."""

        key = self.key_for_pair(claim, passage, direction, compatibility=compatibility)
        return self.lookup(key)

    def store(self, key: CacheKey, measurement: Measurement[NliScores]) -> bool:
        """Store a validated compatible measurement; returns ``False`` if rejected."""

        if not isinstance(key, CacheKey) or not self._matches_scope(key):
            return False
        if not _is_valid_cached_measurement(measurement, key.compatibility.sum_tolerance):
            return False
        self._entries[key] = measurement
        return True

    def entries(self) -> tuple[CacheEntry, ...]:
        """Return all valid cache entries in deterministic sorted order."""

        items = [
            CacheEntry(key=key, measurement=measurement)
            for key, measurement in self._entries.items()
            if _is_valid_cached_measurement(measurement, key.compatibility.sum_tolerance)
        ]
        items.sort(key=lambda entry: _entry_sort_key(entry.key))
        return tuple(items)

    def export_jsonl(self) -> str:
        """Serialize valid entries as deterministic sorted JSONL."""

        lines = [dumps(entry) for entry in self.entries()]
        return ("\n".join(lines) + "\n") if lines else ""

    def save_jsonl(self, path: str | Path) -> Path:
        """Write deterministic sorted JSONL to ``path``."""

        target = Path(path)
        target.write_text(self.export_jsonl(), encoding="utf-8")
        return target

    def import_jsonl(self, payload: str) -> int:
        """Validate and load JSONL entries strictly; rejects any malformed or invalid line."""

        if not isinstance(payload, str):
            raise ValueError("JSONL payload must be a string")
        parsed: list[CacheEntry] = []
        # JSON strings may hold U+2028/U+2029/U+0085 raw; only "\n" ends a record.
        for line_no, raw_line in enumerate(payload.split("\n"), start=1):
            stripped = raw_line.strip(" \t\r")
            if not stripped:
                continue
            try:
                entry = loads(stripped, CacheEntry)
            except ValueError as exc:
                raise ValueError(f"invalid cache JSONL at line {line_no}: {exc}") from exc
            parsed.append(entry)

        for entry in parsed:
            self._entries[entry.key] = entry.measurement
        return len(parsed)

    def load_jsonl(self, path: str | Path) -> int:
        """Read and strictly validate cache JSONL from ``path``."""

        target = Path(path)
        return self.import_jsonl(target.read_text(encoding="utf-8"))
