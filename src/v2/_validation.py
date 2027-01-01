"""Internal validation helpers shared across HD-V2-001 contract modules."""

from __future__ import annotations

from enum import Enum
import math
from typing import TypeVar


Span = tuple[int, int]
T = TypeVar("T")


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


def _validate_evidence_location(
    passage_id: str,
    source_id: str,
    start: int,
    end: int,
    field_path: str | None,
    *,
    prefix: str,
) -> None:
    """Validate provenance identifiers, half-open character offsets, and field path."""

    name = f"{prefix} " if prefix else ""
    _nonempty_str(passage_id, f"{name}passage_id")
    _nonempty_str(source_id, f"{name}source_id")
    _span((start, end), f"{prefix} reference" if prefix else "passage")
    _optional_nonempty_str(field_path, f"{name}field_path")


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
