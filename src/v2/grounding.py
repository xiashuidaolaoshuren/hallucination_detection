"""Applicable-feature grounding for one claim and one passage (§§8.2-8.3)."""

from __future__ import annotations

import re

from .config import ConfigError, V2Config
from .enums import FeatureState, NumericState
from .identity import PRONOUN_ROLE_PREFIX
from .observations import FeatureValue, Grounding, Identity, Numeric


def _tokens(text: str, min_token_length: int) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if len(t) >= min_token_length]


def _lcs_length(first: list[str], second: list[str]) -> int:
    row = [0] * (len(second) + 1)
    for token in first:
        diagonal = 0
        for j, other in enumerate(second, 1):
            above = row[j]
            row[j] = diagonal + 1 if token == other else max(above, row[j - 1])
            diagonal = above
    return row[-1]


def lexical_overlap(claim_text: str, passage_text: str, min_token_length: int) -> float | None:
    """V1 token-LCS F1; ``None`` when the claim has no usable tokens."""

    claim = _tokens(claim_text, min_token_length)
    if not claim:
        return None
    passage = _tokens(passage_text, min_token_length)
    if not passage:
        return 0.0
    common = _lcs_length(claim, passage)
    precision = common / len(passage)
    recall = common / len(claim)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def _entity(identity: Identity) -> FeatureValue:
    named = [b for b in identity.bindings if not b.role.startswith(PRONOUN_ROLE_PREFIX)]
    if not named:
        return FeatureValue(FeatureState.NOT_APPLICABLE, reason="no required named roles")
    matched = sum(b.resolved for b in named)
    return FeatureValue(
        FeatureState.APPLICABLE,
        matched / len(named),
        f"{matched}/{len(named)} required named roles matched",
    )


def compute_grounding(
    claim_text: str,
    passage_text: str,
    identity: Identity,
    numeric: Numeric,
    config: V2Config,
) -> Grounding:
    """Weighted mean of the applicable features; undefined when none applies."""

    entity = _entity(identity)
    if numeric.state is NumericState.NOT_APPLICABLE:
        numbers = FeatureValue(FeatureState.NOT_APPLICABLE, reason="no numeric facts")
    else:
        numbers = FeatureValue(
            FeatureState.APPLICABLE, numeric.coverage, f"numeric state {numeric.state.value}"
        )
    overlap = lexical_overlap(claim_text, passage_text, config.lexical_min_token_length)
    if overlap is None:
        lexical = FeatureValue(FeatureState.NOT_APPLICABLE, reason="claim has no usable tokens")
    else:
        lexical = FeatureValue(FeatureState.APPLICABLE, overlap, "token LCS F1")

    weighted = [
        (weight, feature.value)
        for weight, feature in (
            (config.entity_weight, entity),
            (config.numeric_weight, numbers),
            (config.lexical_weight, lexical),
        )
        if feature.state is FeatureState.APPLICABLE
    ]
    score = None
    if weighted:
        total = sum(weight for weight, _ in weighted)
        if total == 0:
            raise ConfigError("applicable grounding features all have zero weight")
        score = min(1.0, sum(weight * value for weight, value in weighted) / total)
    return Grounding(score, entity, numbers, lexical)
