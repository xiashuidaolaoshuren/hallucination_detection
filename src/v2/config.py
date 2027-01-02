"""Loader for the V2 section of configuration; never touches V1 Config/CUDA."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml


REQUIRED_RULE_VERSIONS = (
    "schema",
    "identity",
    "numeric_extraction",
    "numeric_comparison",
    "incompatibility",
)

_SECTION_KEYS = frozenset(
    {
        "version",
        "thresholds",
        "weights",
        "lexical_min_token_length",
        "rule_versions",
        "nli",
    }
)
_THRESHOLD_KEYS = frozenset({"entailment", "contradiction", "grounding", "neutral"})
_WEIGHT_KEYS = frozenset({"entity", "numeric", "lexical"})
_NLI_KEYS = frozenset(
    {"sum_tolerance", "batch_size", "pair_retries", "max_length", "reverse"}
)


class ConfigError(ValueError):
    """The V2 configuration section is missing, incomplete or invalid."""


def _nonempty(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} must be a non-empty string")
    return value


def _unit(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{field} must be a finite number")
    if not 0.0 <= number <= 1.0:
        raise ConfigError(f"{field} must be between 0 and 1")
    return number


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{field} must be a mapping")
    return value


def _exact_keys(value: Mapping[str, Any], expected: frozenset[str], field: str) -> None:
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing:
        raise ConfigError(f"{field} is missing keys: {', '.join(missing)}")
    if extra:
        raise ConfigError(f"{field} has unknown keys: {', '.join(extra)}")


@dataclass(frozen=True)
class V2Config:
    version: str
    entailment_threshold: float
    contradiction_threshold: float
    grounding_threshold: float
    neutrality_ceiling: float
    entity_weight: float
    numeric_weight: float
    lexical_weight: float
    lexical_min_token_length: int
    rule_versions: Mapping[str, str]
    nli_sum_tolerance: float
    nli_batch_size: int
    nli_pair_retries: int
    nli_max_length: int
    nli_reverse: bool

    def __post_init__(self) -> None:
        _nonempty(self.version, "verification_v2.version")
        fields = (
            "entailment_threshold",
            "contradiction_threshold",
            "grounding_threshold",
            "neutrality_ceiling",
            "entity_weight",
            "numeric_weight",
            "lexical_weight",
        )
        for field in fields:
            object.__setattr__(self, field, _unit(getattr(self, field), field))
        if self.entity_weight + self.numeric_weight + self.lexical_weight == 0.0:
            raise ConfigError("verification_v2.weights cannot all be zero")
        if type(self.lexical_min_token_length) is not int or self.lexical_min_token_length < 1:
            raise ConfigError(
                "verification_v2.lexical_min_token_length must be a positive integer"
            )

        versions = _mapping(self.rule_versions, "verification_v2.rule_versions")
        normalized: dict[str, str] = {}
        for name, value in versions.items():
            _nonempty(name, "verification_v2.rule_versions key")
            _nonempty(value, f"verification_v2.rule_versions.{name}")
            normalized[name] = value
        missing = [name for name in REQUIRED_RULE_VERSIONS if name not in normalized]
        if missing:
            raise ConfigError(
                "verification_v2.rule_versions is missing: " + ", ".join(missing)
            )
        object.__setattr__(self, "rule_versions", MappingProxyType(normalized))

        if isinstance(self.nli_sum_tolerance, bool) or not isinstance(
            self.nli_sum_tolerance, (int, float)
        ):
            raise ConfigError("verification_v2.nli.nli_sum_tolerance must be a finite number")
        tol = float(self.nli_sum_tolerance)
        if not math.isfinite(tol) or not 0.0 < tol < 1.0:
            raise ConfigError(
                "verification_v2.nli.nli_sum_tolerance must be finite and strictly between 0 and 1"
            )
        object.__setattr__(self, "nli_sum_tolerance", tol)

        if type(self.nli_batch_size) is not int or self.nli_batch_size < 1:
            raise ConfigError("verification_v2.nli.nli_batch_size must be a positive integer")
        if type(self.nli_pair_retries) is not int or self.nli_pair_retries < 0:
            raise ConfigError(
                "verification_v2.nli.nli_pair_retries must be a non-negative integer"
            )
        if type(self.nli_max_length) is not int or not 1 <= self.nli_max_length <= 512:
            raise ConfigError(
                "verification_v2.nli.nli_max_length must be an integer between 1 and 512"
            )
        if type(self.nli_reverse) is not bool:
            raise ConfigError("verification_v2.nli.nli_reverse must be a boolean")


def load_v2_config(path: str | Path = "config.yaml") -> V2Config:
    """Read only ``verification_v2`` from YAML, without V1 validation or defaults."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        try:
            document = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ConfigError(f"cannot parse YAML configuration {config_path}: {exc}") from exc
    if not isinstance(document, dict) or "verification_v2" not in document:
        raise ConfigError("configuration must contain a verification_v2 section")
    section = _mapping(document["verification_v2"], "verification_v2")
    _exact_keys(section, _SECTION_KEYS, "verification_v2")

    thresholds = _mapping(section["thresholds"], "verification_v2.thresholds")
    _exact_keys(thresholds, _THRESHOLD_KEYS, "verification_v2.thresholds")
    weights = _mapping(section["weights"], "verification_v2.weights")
    _exact_keys(weights, _WEIGHT_KEYS, "verification_v2.weights")
    rule_versions = _mapping(section["rule_versions"], "verification_v2.rule_versions")
    nli = _mapping(section["nli"], "verification_v2.nli")
    _exact_keys(nli, _NLI_KEYS, "verification_v2.nli")

    return V2Config(
        version=section["version"],
        entailment_threshold=thresholds["entailment"],
        contradiction_threshold=thresholds["contradiction"],
        grounding_threshold=thresholds["grounding"],
        neutrality_ceiling=thresholds["neutral"],
        entity_weight=weights["entity"],
        numeric_weight=weights["numeric"],
        lexical_weight=weights["lexical"],
        lexical_min_token_length=section["lexical_min_token_length"],
        rule_versions=rule_versions,
        nli_sum_tolerance=nli["sum_tolerance"],
        nli_batch_size=nli["batch_size"],
        nli_pair_retries=nli["pair_retries"],
        nli_max_length=nli["max_length"],
        nli_reverse=nli["reverse"],
    )
