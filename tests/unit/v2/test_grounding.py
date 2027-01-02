"""Applicable-feature grounding (T4, HD-V2-001 §§8.2–8.3)."""

from __future__ import annotations

import dataclasses
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.v2 import (
    ConfigError,
    FactResult,
    FeatureState,
    Identity,
    IdentityBinding,
    Numeric,
    NumericFact,
    NumericFactResult,
    NumericInterval,
    NumericState,
    load_v2_config,
)
from src.v2.grounding import compute_grounding, lexical_overlap
from src.v2.identity import resolve_identity


ROOT = Path(__file__).resolve().parents[3]
CONFIG = load_v2_config(ROOT / "config.yaml")
NO_IDENTITY = Identity(True, ())
NO_NUMERIC = Numeric(NumericState.NOT_APPLICABLE, None, (), ())


@pytest.fixture(scope="module")
def nlp():
    spacy = pytest.importorskip("spacy")
    return spacy.load("en_core_web_sm")


def numeric(state: NumericState, coverage: float, result: FactResult) -> Numeric:
    fact = NumericFact("vale", "employ", NumericInterval.exact(Decimal(20)), "people", (), (14, 16))
    return Numeric(state, coverage, (NumericFactResult(fact, result, "injected"),), ())


def ground(nlp, claim: str, passage: str, numbers: Numeric = NO_NUMERIC):
    identity = resolve_identity(claim, passage, nlp, CONFIG)
    return compute_grounding(claim, passage, identity, numbers, CONFIG)


@pytest.mark.hd("HD-006")
@pytest.mark.hd("HD-050")
def test_usable_tokens_without_overlap_measure_zero(nlp) -> None:
    grounding = ground(nlp, "Rain falls.", "Snow melts.")

    assert grounding.score == 0.0
    assert grounding.entity.state is FeatureState.NOT_APPLICABLE
    assert grounding.numeric.state is FeatureState.NOT_APPLICABLE
    assert grounding.lexical.state is FeatureState.APPLICABLE
    assert grounding.lexical.value == 0.0


def test_row_lexical_only(nlp) -> None:
    grounding = ground(nlp, "The river flows north today.", "The river flows south today.")

    assert grounding.lexical.value == pytest.approx(0.8)
    assert grounding.score == pytest.approx(0.8)


def test_row_entity_and_lexical_is_unrounded(nlp) -> None:
    grounding = ground(
        nlp, "Ada Lin signed.", "Ada Lin signed the final version of the agreement."
    )

    assert grounding.entity.value == 1.0
    assert grounding.lexical.value == pytest.approx(0.5)
    assert grounding.score == pytest.approx(0.55 / 0.7, abs=1e-12)


@pytest.mark.parametrize(
    "passage_word, state, coverage, result, expected",
    [
        ("30", NumericState.MISMATCH, 0.0, FactResult.MISMATCH, 0.64),
        ("30", NumericState.MATCH, 1.0, FactResult.MATCH, 0.94),
    ],
)
def test_rows_with_numeric_coverage(nlp, passage_word, state, coverage, result, expected) -> None:
    grounding = ground(
        nlp,
        "Vale employed 20 people permanently.",
        f"Vale employed {passage_word} people permanently.",
        numeric(state, coverage, result),
    )

    assert grounding.entity.value == 1.0
    assert grounding.numeric.value == coverage
    assert grounding.lexical.value == pytest.approx(0.8)
    assert grounding.score == pytest.approx(expected)


def test_unresolved_numeric_stays_in_the_denominator() -> None:
    grounding = compute_grounding(
        "twenty people", "twenty people", NO_IDENTITY,
        numeric(NumericState.UNRESOLVED, 0.0, FactResult.UNRESOLVED), CONFIG,
    )

    assert grounding.numeric.state is FeatureState.APPLICABLE
    assert grounding.score == pytest.approx(0.5)


@pytest.mark.hd("HD-039")
@pytest.mark.parametrize(
    "claim, passage, lexical",
    [
        ("Ada Lin signed the Vale agreement", "Lin signed the Vale agreement", 10 / 11),
        (
            "Ada Lin signed the Vale agreement during the public meeting",
            "Lin gladly signed the Vale agreement during the public meeting",
            0.9,
        ),
    ],
)
def test_unresolved_signer_halves_entity_coverage(nlp, claim, passage, lexical) -> None:
    grounding = ground(nlp, claim, passage)

    assert grounding.entity.value == 0.5
    assert grounding.lexical.value == pytest.approx(lexical)
    assert grounding.score == pytest.approx((0.4 * 0.5 + 0.3 * lexical) / 0.7)


def test_pronoun_roles_are_not_in_the_entity_denominator() -> None:
    pronoun = IdentityBinding("pronoun:sign:agent", (0, 2), False, reason="unresolved pronoun")
    grounding = compute_grounding(
        "He signed", "He signed", Identity(False, (pronoun,)), NO_NUMERIC, CONFIG
    )

    assert grounding.entity.state is FeatureState.NOT_APPLICABLE
    assert grounding.score == 1.0


@pytest.mark.hd("HD-050")
def test_no_applicable_features_is_undefined() -> None:
    grounding = compute_grounding("a !", "Snow melts.", NO_IDENTITY, NO_NUMERIC, CONFIG)

    assert grounding.score is None
    assert {grounding.entity.state, grounding.numeric.state, grounding.lexical.state} == {
        FeatureState.NOT_APPLICABLE
    }


def test_usable_claim_against_unusable_passage_is_zero() -> None:
    grounding = compute_grounding("Rain falls", "!", NO_IDENTITY, NO_NUMERIC, CONFIG)

    assert grounding.lexical.state is FeatureState.APPLICABLE
    assert grounding.score == 0.0


def test_minimum_token_length_comes_from_config() -> None:
    longer = dataclasses.replace(CONFIG, lexical_min_token_length=5)

    assert lexical_overlap("rain fall", "rain fall", CONFIG.lexical_min_token_length) == 1.0
    assert compute_grounding("rain fall", "rain fall", NO_IDENTITY, NO_NUMERIC, longer).score is None


def test_applicable_features_with_zero_total_weight_are_a_config_error() -> None:
    config = dataclasses.replace(CONFIG, lexical_weight=0.0)

    with pytest.raises(ConfigError):
        compute_grounding("Rain falls", "Rain falls", NO_IDENTITY, NO_NUMERIC, config)


PARITY_PAIRS = [
    ("The Eiffel Tower is in Paris", "The famous Eiffel Tower stands in Paris, France"),
    ("ÉCOLE Straße snake_case 42", "école straße SNAKE_CASE costs 42 or 43"),
    ("a I x ok", "x ok I a ok"),
    ("one two three three two", "three two one three two two"),
    ("usable claim words", "!"),
    ("Ada Lin signed", "Ada Lin signed " + "the final version of the agreement " * 30),
]


def test_lexical_overlap_matches_v1() -> None:
    for module in ("torch", "spacy", "transformers", "sentence_transformers"):
        pytest.importorskip(module)
    v1 = pytest.importorskip("src.verification.retrieval_grounded")
    yaml = pytest.importorskip("yaml")
    raw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    min_length = raw["verification"]["grounded"]["min_token_length"]
    detector = v1.RetrievalGroundedDetector.__new__(v1.RetrievalGroundedDetector)
    detector.logger = SimpleNamespace(debug=lambda *a, **k: None, error=lambda *a, **k: None)
    detector.min_token_length = min_length

    assert CONFIG.lexical_min_token_length == min_length
    for claim, passage in PARITY_PAIRS:
        expected = detector._calculate_token_overlap(
            SimpleNamespace(claim_id="c", text=claim), SimpleNamespace(text=passage)
        )
        assert lexical_overlap(claim, passage, min_length) == expected
