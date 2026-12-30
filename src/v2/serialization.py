"""Lossless JSON codec for the explicit T1 contract records.

The payload is plain JSON: enums use their values, tuples use arrays, optional
values use null and Decimal endpoints use exact decimal strings.  Reconstruction
is driven only by the requested root type and the static annotations of known
records; input JSON never names or imports a Python class.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
import json
from types import UnionType
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints


def _encode(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("cannot serialize a non-finite float")
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("cannot serialize a non-finite Decimal")
        return str(value)
    if isinstance(value, Enum):
        if not isinstance(value.value, str):
            raise TypeError("only string-valued enums can be serialized")
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _encode(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _encode(item) for key, item in value.items()}
    raise TypeError(f"unsupported record value type: {type(value).__name__}")


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {token}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def dumps(record: Any) -> str:
    """Serialize a contract record without rounding numeric values."""

    return json.dumps(
        _encode(record),
        ensure_ascii=False,
        allow_nan=False,
    )


def _decode(value: Any, annotation: Any, typevars: dict[TypeVar, Any], path: str) -> Any:
    if annotation is Any:
        if isinstance(value, (dict, list)):
            raise ValueError(f"{path}: arbitrary JSON containers are not allowed")
        return value
    if isinstance(annotation, TypeVar):
        if annotation not in typevars:
            raise ValueError(f"{path}: unresolved generic type variable {annotation!r}")
        return _decode(value, typevars[annotation], typevars, path)

    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        options = get_args(annotation)
        if value is None and type(None) in options:
            return None
        errors: list[str] = []
        for option in options:
            if option is type(None):
                continue
            try:
                return _decode(value, option, typevars, path)
            except (TypeError, ValueError) as exc:
                errors.append(str(exc))
        raise ValueError(f"{path}: value does not match {annotation!r} ({'; '.join(errors)})")

    if origin is tuple:
        if not isinstance(value, list):
            raise ValueError(f"{path}: expected a JSON array for a tuple")
        args = get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(
                _decode(item, args[0], typevars, f"{path}[{index}]")
                for index, item in enumerate(value)
            )
        if not args:
            return tuple(value)
        if len(value) != len(args):
            raise ValueError(f"{path}: expected {len(args)} tuple items, got {len(value)}")
        return tuple(
            _decode(item, item_type, typevars, f"{path}[{index}]")
            for index, (item, item_type) in enumerate(zip(value, args))
        )

    if origin in (Mapping, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{path}: expected a JSON object for a mapping")
        args = get_args(annotation)
        key_type, item_type = args if len(args) == 2 else (str, Any)
        if key_type not in (str, Any):
            raise ValueError(f"{path}: only string mapping keys are supported")
        return {
            key: _decode(item, item_type, typevars, f"{path}.{key}")
            for key, item in value.items()
        }

    if origin is not None and is_dataclass(origin):
        params = getattr(origin, "__parameters__", ())
        args = get_args(annotation)
        nested = dict(typevars)
        if params and args:
            if len(params) != len(args):
                raise ValueError(f"{path}: wrong number of generic arguments")
            for parameter, argument in zip(params, args):
                nested[parameter] = argument
        return _decode_dataclass(origin, value, nested, path)

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        if not isinstance(value, str):
            raise ValueError(f"{path}: expected an enum value string")
        try:
            return annotation(value)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid {annotation.__name__} value {value!r}") from exc

    if annotation is str:
        if not isinstance(value, str):
            raise ValueError(f"{path}: expected a string")
        return value
    if annotation is bool:
        if type(value) is not bool:
            raise ValueError(f"{path}: expected a boolean")
        return value
    if annotation is int:
        if type(value) is not int:
            raise ValueError(f"{path}: expected an integer")
        return value
    if annotation is float:
        if type(value) is not float:
            raise ValueError(f"{path}: expected a floating-point number")
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{path}: non-finite float is not allowed")
        return value
    if annotation is Decimal:
        if not isinstance(value, str):
            raise ValueError(f"{path}: expected a decimal string")
        try:
            decimal_value = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"{path}: invalid decimal string {value!r}") from exc
        if not decimal_value.is_finite():
            raise ValueError(f"{path}: non-finite decimal is not allowed")
        return decimal_value
    if annotation is type(None):
        if value is not None:
            raise ValueError(f"{path}: expected null")
        return None

    if is_dataclass(annotation):
        return _decode_dataclass(annotation, value, typevars, path)

    raise ValueError(f"{path}: unsupported record annotation {annotation!r}")


def _decode_dataclass(
    record_type: type,
    value: Any,
    typevars: dict[TypeVar, Any],
    path: str,
) -> Any:
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object for {record_type.__name__}")
    try:
        hints = get_type_hints(record_type)
    except (NameError, TypeError) as exc:
        raise ValueError(f"{path}: cannot resolve {record_type.__name__} annotations") from exc
    names = [field.name for field in fields(record_type)]
    expected = set(names)
    provided = set(value)
    missing = [name for name in names if name not in provided]
    extra = sorted(provided - expected)
    if missing:
        raise ValueError(
            f"{path}: {record_type.__name__} is missing fields: {', '.join(missing)}"
        )
    if extra:
        raise ValueError(
            f"{path}: {record_type.__name__} has unknown fields: {', '.join(extra)}"
        )

    kwargs: dict[str, Any] = {}
    for name in names:
        field_path = f"{path}.{name}" if path else name
        if name not in hints:
            raise ValueError(f"{field_path}: field annotation is unavailable")
        kwargs[name] = _decode(value[name], hints[name], typevars, field_path)
    try:
        return record_type(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid {record_type.__name__}: {exc}") from exc


def loads(payload: str | bytes | bytearray, record_type: Any) -> Any:
    """Reconstruct a requested contract type and validate every invariant."""

    try:
        value = json.loads(
            payload,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON payload: {exc}") from exc

    origin = get_origin(record_type)
    root = origin if origin is not None else record_type
    if not (isinstance(root, type) and is_dataclass(root)):
        raise ValueError("record_type must be a contract dataclass or its generic alias")
    return _decode(value, record_type, {}, record_type.__name__ if hasattr(record_type, "__name__") else str(record_type))
