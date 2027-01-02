"""Unit and end-to-end tests for numeric fact extraction and binding (T5)."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.v2 import (
    ConfigError,
    FactResult,
    NumericFact,
    NumericInterval,
    NumericState,
    ReasonCode,
    load_v2_config,
)
from src.v2.numeric_compare import compare_facts
from src.v2.numeric_extract import (
    NUMERIC_EXTRACTION_VERSION,
    extract_facts,
    extract_facts_from_parsed,
)
from src.v2.parsing import parse_text


ROOT = Path(__file__).resolve().parents[3]
CONFIG = load_v2_config(ROOT / "config.yaml")


@pytest.fixture(scope="module")
def nlp():
    spacy = pytest.importorskip("spacy")
    return spacy.load("en_core_web_sm")


def _extract(nlp, text: str) -> list[NumericFact]:
    return extract_facts(text, nlp, CONFIG)


def _compare(nlp, claim: str, passage: str):
    claim_facts = _extract(nlp, claim)
    passage_facts = _extract(nlp, passage)
    return compare_facts(claim_facts, passage_facts, CONFIG)


def _quals(fact: NumericFact) -> set[tuple[str, str]]:
    return {(q.kind.casefold(), q.value.casefold()) for q in fact.qualifiers}


# ---------------------------------------------------------------------------
# Import hygiene, config validation, wrapper parity, error propagation
# ---------------------------------------------------------------------------


def test_numeric_extract_imports_without_model_dependencies() -> None:
    script = """
import json, sys
import src.v2.numeric_extract
forbidden = {"torch", "transformers", "sentence_transformers", "spacy"}
print(json.dumps(sorted(forbidden & set(sys.modules))))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == []


def test_unsupported_rule_version_raises_config_error(nlp) -> None:
    bad_versions = dict(CONFIG.rule_versions)
    bad_versions["numeric_extraction"] = "v999"
    bad_config = replace(CONFIG, rule_versions=bad_versions)
    with pytest.raises(ConfigError, match="numeric_extraction"):
        extract_facts("Vale employed 20 people.", nlp, bad_config)
    parsed = parse_text("Vale employed 20 people.", nlp, CONFIG)
    with pytest.raises(ConfigError, match="numeric_extraction"):
        extract_facts_from_parsed(parsed, bad_config)


def test_invalid_config_type_raises_value_error(nlp) -> None:
    parsed = parse_text("Vale employed 20 people.", nlp, CONFIG)
    with pytest.raises(ValueError, match="V2Config"):
        extract_facts_from_parsed(parsed, None)  # type: ignore[arg-type]


def test_parser_failure_propagates() -> None:
    def boom(_text: str):
        raise RuntimeError("parser exploded")

    with pytest.raises(RuntimeError, match="parser exploded"):
        extract_facts("Vale employed 20 people.", boom, CONFIG)


def test_extract_from_parsed_matches_extract_facts(nlp) -> None:
    text = "Vale employed 20 people in 2019 and 35 in 2020."
    parsed = parse_text(text, nlp, CONFIG)
    assert extract_facts_from_parsed(parsed, CONFIG) == extract_facts(text, nlp, CONFIG)
    assert NUMERIC_EXTRACTION_VERSION == "v1"


def test_every_fact_carries_versioned_rule_id_and_valid_spans(nlp) -> None:
    texts = [
        "Vale employed 20 people in 2020.",
        "Vale employed several people.",
        "It employed 20 people.",
        "Vale was founded in 1990. Correction: Vale was founded in 1985.",
        "Vale had 1,23 employees.",
    ]
    for text in texts:
        facts = _extract(nlp, text)
        assert facts, f"expected facts for {text!r}"
        for fact in facts:
            assert fact.rule_id.startswith("numeric.extract.v1.")
            assert 0 <= fact.span[0] < fact.span[1] <= len(text)
            if fact.replaces is not None:
                assert 0 <= fact.replaces[0] < fact.replaces[1] <= len(text)
            for qual in fact.qualifiers:
                assert qual.span is not None
                assert 0 <= qual.span[0] < qual.span[1] <= len(text)


# ---------------------------------------------------------------------------
# All 15 literal §9.8 rows end-to-end through T3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "passage", "expected_state", "expected_coverage"),
    [
        ("20 employees", "2020 employees", NumericState.MISMATCH, 0.0),
        ("5 participants", "150 participants", NumericState.MISMATCH, 0.0),
        ("1,000 residents", "1000 residents", NumericState.MATCH, 1.0),
        ("10% growth", "10 employees", NumericState.UNRESOLVED, 0.0),
        ("5 kilometres", "5 miles", NumericState.MISMATCH, 0.0),
        ("8.04672 kilometres", "5 international miles", NumericState.MATCH, 1.0),
        ("Founded in 1990", "Expanded in 1990", NumericState.UNRESOLVED, 0.0),
        (
            "Vale employed 20 people in 2020",
            "Vale employed 20 people in 2019 and 35 in 2020",
            NumericState.MISMATCH,
            0.0,
        ),
        (
            "Vale employed 20 engineers",
            "Vale employed 20 sales staff and 35 engineers",
            NumericState.MISMATCH,
            0.0,
        ),
        ("At least 20 employees", "25 employees", NumericState.MATCH, 1.0),
        ("25 employees", "At least 20 employees", NumericState.UNRESOLVED, 0.0),
        ("10–20 employees", "25–30 employees", NumericState.MISMATCH, 0.0),
        ("10–20 employees", "15–25 employees", NumericState.UNRESOLVED, 0.0),
        (
            "20 people in 2020 and 30 in 2021",
            "20 people in 2020 and 35 in 2021",
            NumericState.MISMATCH,
            0.5,
        ),
        ("No numeric facts", "Vale employed 20 people in 2020.", NumericState.NOT_APPLICABLE, None),
    ],
)
def test_all_15_literal_section_9_8_rows(
    nlp, claim: str, passage: str, expected_state: NumericState, expected_coverage: float | None
) -> None:
    result = _compare(nlp, claim, passage)
    assert result.state is expected_state, f"{claim!r} vs {passage!r}: {result}"
    assert result.coverage == expected_coverage


# ---------------------------------------------------------------------------
# HD marks & full-sentence matched-subject controls
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-007")
def test_hd007_substring_number_does_not_match(nlp) -> None:
    assert _compare(nlp, "20 employees", "2020 employees").state is NumericState.MISMATCH
    assert (
        _compare(nlp, "Vale had 20 employees.", "Vale had 2020 employees.").state
        is NumericState.MISMATCH
    )


@pytest.mark.hd("HD-009")
def test_hd009_same_number_different_relation_does_not_match(nlp) -> None:
    assert _compare(nlp, "10% growth", "10 employees").state is NumericState.UNRESOLVED
    assert _compare(nlp, "Founded in 1990", "Expanded in 1990").state is NumericState.UNRESOLVED
    assert (
        _compare(nlp, "Vale was founded in 1990.", "Vale expanded in 1990.").state
        is NumericState.UNRESOLVED
    )
    # Positive control: founding relation equivalents DO match for the same subject.
    assert (
        _compare(nlp, "Vale was founded in 1990.", "Vale was established in 1990.").state
        is NumericState.MATCH
    )
    # Active founding construction binds the object, not the founder agent.
    active = _extract(nlp, "Acme founded Vale in 1990.")
    assert len(active) == 1
    assert active[0].subject == "vale"
    assert active[0].relation == "founded"
    assert active[0].quantity == NumericInterval.exact(Decimal("1990"))
    assert _compare(nlp, "Vale was founded in 1990.", "Acme founded Vale in 1990.").state is NumericState.MATCH


@pytest.mark.hd("HD-028")
def test_hd028_wrong_year_qualifier(nlp) -> None:
    result = _compare(
        nlp,
        "Vale employed 20 people in 2020.",
        "Vale employed 20 people in 2019 and 35 in 2020.",
    )
    assert result.state is NumericState.MISMATCH
    assert result.facts[0].result is FactResult.MISMATCH


@pytest.mark.hd("HD-029")
def test_hd029_wrong_subgroup_qualifier(nlp) -> None:
    result = _compare(
        nlp,
        "Vale employed 20 engineers.",
        "Vale employed 20 sales staff and 35 engineers.",
    )
    assert result.state is NumericState.MISMATCH
    assert result.facts[0].result is FactResult.MISMATCH


def test_fragment_never_matches_named_assertion(nlp) -> None:
    assert (
        _compare(nlp, "20 employees", "Vale had 20 employees.").state
        is NumericState.UNRESOLVED
    )
    assert (
        _compare(nlp, "5 miles", "The distance was 5 miles.").state
        is NumericState.UNRESOLVED
    )
    assert (
        _compare(nlp, "10% growth", "Vale reported growth of 10%.").state
        is NumericState.UNRESOLVED
    )


def test_full_sentence_distance_and_employment_equivalents(nlp) -> None:
    assert (
        _compare(nlp, "The distance was 5 miles.", "The distance was 8.04672 kilometres.").state
        is NumericState.MATCH
    )
    assert (
        _compare(nlp, "Vale employed 20 people.", "Vale had 20 employees.").state
        is NumericState.MATCH
    )
    assert (
        _compare(nlp, "Vale employed 20 people.", "Vale had a workforce of 20.").state
        is NumericState.MATCH
    )
    assert (
        _compare(nlp, "Vale employed 20 people.", "Vale had a staff of 20.").state
        is NumericState.MATCH
    )


# ---------------------------------------------------------------------------
# Quantity forms, signs, scales, English cardinals, exact Decimal
# ---------------------------------------------------------------------------


def test_signed_decimals_commas_and_unicode_minus(nlp) -> None:
    minus_fact = _extract(nlp, "Revenue changed by \u22125.25%.")[0]
    assert minus_fact.quantity == NumericInterval.exact(Decimal("-5.25"))
    assert minus_fact.unit == "%"

    neg_fact = _extract(nlp, "Revenue changed by -12%.")[0]
    assert neg_fact.quantity == NumericInterval.exact(Decimal("-12"))

    pos_fact = _extract(nlp, "Revenue changed by +3.5%.")[0]
    assert pos_fact.quantity == NumericInterval.exact(Decimal("3.5"))

    comma_fact = _extract(nlp, "1,234,567.89 residents")[0]
    assert comma_fact.quantity == NumericInterval.exact(Decimal("1234567.89"))


def test_english_cardinals_and_explicit_scales_exact_decimal(nlp) -> None:
    card = _extract(nlp, "Vale employed twenty-one people.")[0]
    assert card.quantity == NumericInterval.exact(Decimal("21"))
    assert card.unit == "people"

    scaled = _extract(nlp, "Vale earned $1.5 million in 2020.")[0]
    assert scaled.quantity == NumericInterval.exact(Decimal("1500000"))
    assert scaled.unit == "usd"
    assert ("temporal", "2020") in _quals(scaled)

    billion = _extract(nlp, "Vale earned €2.25 billion in 2021.")[0]
    assert billion.quantity == NumericInterval.exact(Decimal("2250000000"))
    assert billion.unit == "eur"

    thousand = _extract(nlp, "Vale employed 1.2 thousand people.")[0]
    assert thousand.quantity == NumericInterval.exact(Decimal("1200"))


# ---------------------------------------------------------------------------
# Bounds, ranges, vague and malformed expressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Vale employed at least 20 people.", NumericInterval(Decimal("20"), None, True, False)),
        ("Vale employed at most 20 people.", NumericInterval(None, Decimal("20"), False, True)),
        ("Vale employed more than 20 people.", NumericInterval(Decimal("20"), None, False, False)),
        ("Vale employed over 20 people.", NumericInterval(Decimal("20"), None, False, False)),
        ("Vale employed greater than 20 people.", NumericInterval(Decimal("20"), None, False, False)),
        ("Vale employed exceeding 20 people.", NumericInterval(Decimal("20"), None, False, False)),
        ("Vale employed less than 20 people.", NumericInterval(None, Decimal("20"), False, False)),
        ("Vale employed fewer than 20 people.", NumericInterval(None, Decimal("20"), False, False)),
        ("Vale employed under 20 people.", NumericInterval(None, Decimal("20"), False, False)),
        ("Vale employed below 20 people.", NumericInterval(None, Decimal("20"), False, False)),
        ("Vale employed >= 20 people.", NumericInterval(Decimal("20"), None, True, False)),
        ("Vale employed ≤ 20 people.", NumericInterval(None, Decimal("20"), False, True)),
        ("Vale employed > 20 people.", NumericInterval(Decimal("20"), None, False, False)),
        ("Vale employed < 20 people.", NumericInterval(None, Decimal("20"), False, False)),
        ("Vale employed between 10 and 30 people.", NumericInterval(Decimal("10"), Decimal("30"), True, True)),
        ("Vale had from 10 to 20 employees.", NumericInterval(Decimal("10"), Decimal("20"), True, True)),
        ("Vale had 10-20 employees.", NumericInterval(Decimal("10"), Decimal("20"), True, True)),
        ("Vale had 25\u201330 employees.", NumericInterval(Decimal("25"), Decimal("30"), True, True)),
    ],
)
def test_bounds_and_ranges(nlp, text: str, expected: NumericInterval) -> None:
    facts = _extract(nlp, text)
    assert len(facts) == 1, f"{text!r} -> {facts}"
    assert facts[0].quantity == expected


@pytest.mark.parametrize(
    "text",
    [
        "Vale employed about 20 people.",
        "Vale employed approximately 20 people.",
        "Vale employed around 20 people.",
        "Vale employed nearly 20 people.",
        "Vale employed roughly 20 people.",
    ],
)
def test_approximate_modifiers_set_vague_true_with_value(nlp, text: str) -> None:
    facts = _extract(nlp, text)
    assert len(facts) == 1
    assert facts[0].quantity.vague is True
    assert facts[0].quantity.lower == Decimal("20")
    assert facts[0].quantity.upper == Decimal("20")
    assert _compare(nlp, text, "Vale employed 20 people.").state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    "text",
    [
        "Vale employed several people.",
        "Vale employed many people.",
        "Vale employed dozens of people.",
        "Vale had 1,23 employees.",
        "Vale had 20\u201310 employees.",
        "Vale employed between 30 and 10 people.",
    ],
)
def test_vague_malformed_and_reversed_expressions_stay_single_unresolved(nlp, text: str) -> None:
    facts = _extract(nlp, text)
    assert len(facts) == 1, f"{text!r} -> {facts}"
    assert facts[0].quantity == NumericInterval(None, None, vague=True)
    result = compare_facts(facts, _extract(nlp, "Vale employed 20 people."), CONFIG)
    assert result.state is NumericState.UNRESOLVED


# ---------------------------------------------------------------------------
# Units: currencies, ambiguous/unknown abstention, "in 2020" != inches
# ---------------------------------------------------------------------------


def test_ambiguous_and_unknown_units_abstain(nlp) -> None:
    for text in (
        "The package weighed 5 pounds.",
        "The distance was 5 nautical miles.",
        "The distance was 5 us survey miles.",
        "Vale sold 10 widgets.",
    ):
        facts = _extract(nlp, text)
        assert len(facts) == 1, f"{text!r} -> {facts}"
        assert facts[0].subject is None
        assert facts[0].relation is None
        assert _compare(nlp, text, text).state is NumericState.UNRESOLVED


def test_currency_gbp_and_international_miles(nlp) -> None:
    gbp = _extract(nlp, "Vale earned £500 in 2020.")[0]
    assert gbp.unit == "gbp"
    assert gbp.quantity == NumericInterval.exact(Decimal("500"))

    intl = _extract(nlp, "5 international miles")[0]
    assert intl.unit == "international miles"
    assert intl.qualifiers == ()

    # "in 2020" must be a temporal qualifier, NEVER inches!
    emp = _extract(nlp, "Vale employed 20 people in 2020.")
    assert len(emp) == 1
    assert emp[0].unit == "people"
    assert ("temporal", "2020") in _quals(emp[0])

    # Sentence-final compound currency and ambiguous compound units keep exact unit handling.
    assert _extract(nlp, "Vale earned 1000 US dollars.")[0].unit == "usd"
    assert _extract(nlp, "Vale earned 1000 British pounds.")[0].unit == "gbp"
    assert _extract(nlp, "Vale earned 1000 pound sterling.")[0].unit == "gbp"
    tons = _extract(nlp, "Vale sold 5 metric tons.")[0]
    assert tons.subject is None and tons.relation is None


# ---------------------------------------------------------------------------
# Qualifiers and relation distinctions
# ---------------------------------------------------------------------------


def test_temporal_quarter_consumed_as_one_qualifier(nlp) -> None:
    facts = _extract(nlp, "Vale employed 20 people in Q1 2021.")
    assert len(facts) == 1
    assert facts[0].quantity == NumericInterval.exact(Decimal("20"))
    assert ("temporal", "q1 2021") in _quals(facts[0])


def test_subgroup_location_and_permanence_qualifiers(nlp) -> None:
    facts = _extract(nlp, "Vale employed 20 permanent engineers in Oslo in 2020.")
    assert len(facts) == 1
    quals = _quals(facts[0])
    assert ("subgroup", "engineers") in quals
    assert ("permanence", "permanent") in quals
    assert ("location", "oslo") in quals
    assert ("temporal", "2020") in quals

    # Singular vs plural subgroup canonicalizes to the same plural string, without trailing period.
    sg_text = "Vale employed 1 full-time engineer."
    sg = _extract(nlp, sg_text)[0]
    assert ("subgroup", "engineers") in _quals(sg)
    assert ("permanence", "full-time") in _quals(sg)
    for qual in sg.qualifiers:
        assert not sg_text[slice(*qual.span)].endswith(".")


def test_revenue_vs_sales_and_rose_by_vs_rose_to(nlp) -> None:
    rev = _compare(nlp, "Revenue rose 10% in 2020.", "Revenue growth of 10% in 2020.")
    assert rev.state is NumericState.MATCH

    rev_by = _compare(nlp, "Revenue grew by 10% in 2020.", "Revenue growth of 10% in 2020.")
    assert rev_by.state is NumericState.MATCH

    rev_vs_sales = _compare(nlp, "Revenue rose 10% in 2020.", "Sales rose 10% in 2020.")
    assert rev_vs_sales.state is NumericState.UNRESOLVED

    rose_to = _compare(nlp, "Revenue rose 10% in 2020.", "Revenue rose to 10% in 2020.")
    assert rose_to.state is NumericState.UNRESOLVED


# ---------------------------------------------------------------------------
# Coordination
# ---------------------------------------------------------------------------


def test_coordinated_temporal_and_metric_facts(nlp) -> None:
    facts = _extract(nlp, "Revenue rose 10% in 2020 and 15% in 2021.")
    assert len(facts) == 2
    assert facts[0].quantity == NumericInterval.exact(Decimal("10"))
    assert facts[1].quantity == NumericInterval.exact(Decimal("15"))
    assert ("temporal", "2020") in _quals(facts[0])
    assert ("temporal", "2021") in _quals(facts[1])
    assert ("temporal", "2020") not in _quals(facts[1])
    assert facts[0].subject == facts[1].subject
    assert facts[0].relation == facts[1].relation
    assert facts[0].unit == facts[1].unit == "%"


def test_coordination_does_not_leak_across_disjunction(nlp) -> None:
    facts = _extract(nlp, "Vale employed 20 people in 2019 or 35 in 2020.")
    assert len(facts) == 2
    assert ("temporal", "2019") not in _quals(facts[1])
    # Second conjunct after 'or' must NOT inherit subject/relation into a definitive match.
    assert facts[1].subject is None or facts[1].relation is None


# ---------------------------------------------------------------------------
# Pronouns, ambiguity, negation, modality (HD-042)
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-042")
@pytest.mark.parametrize(
    "text",
    [
        "It employed 20 people.",
        "They employed 20 people.",
        "Vale or Acme employed 20 people.",
        "Vale did not employ 20 people.",
        "Vale may employ 20 people.",
        "If Vale employed 20 people, it grew.",
    ],
)
def test_hd042_pronoun_disjunction_negation_and_non_asserted_abstain(nlp, text: str) -> None:
    facts = _extract(nlp, text)
    assert facts, f"expected unresolved fact for {text!r}"
    assert any(f.subject is None or f.relation is None for f in facts)
    res = compare_facts(facts, _extract(nlp, "Vale employed 20 people."), CONFIG)
    assert res.state is NumericState.UNRESOLVED


# ---------------------------------------------------------------------------
# Conflicts vs explicit same-passage corrections (HD-046, HD-047)
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-046")
def test_hd046_independent_conflicting_values_remain_competing(nlp) -> None:
    passage = "Vale was founded in 1990. Vale was founded in 1985."
    p_facts = _extract(nlp, passage)
    assert len(p_facts) == 2
    assert all(f.replaces is None for f in p_facts)

    res = compare_facts(_extract(nlp, "Vale was founded in 1990."), p_facts, CONFIG)
    assert res.state is NumericState.UNRESOLVED
    assert ReasonCode.COMPETING_VALUES in res.reason_codes
    assert len(res.facts[0].competing_spans) == 2
    assert res.facts[0].passage_span is None
    assert res.facts[0].matched_fact is None


@pytest.mark.hd("HD-047")
@pytest.mark.parametrize(
    "passage",
    [
        "Vale was founded in 1990. Correction: Vale was founded in 1985.",
        "Vale was founded in 1990, later revised to 1985.",
        "Vale was founded in 1990, corrected to 1985.",
        "Vale's founding year was corrected from 1990 to 1985.",
        "Vale's founding year was updated from 1990 to 1985.",
        "Vale was founded in 1990; the 1990 figure was erroneous, and it was actually founded in 1985.",
    ],
)
def test_hd047_explicit_local_corrections_link_replacement(nlp, passage: str) -> None:
    p_facts = _extract(nlp, passage)
    replaces_facts = [f for f in p_facts if f.replaces is not None]
    assert len(replaces_facts) == 1, f"{passage!r} -> {p_facts}"
    new_fact = replaces_facts[0]
    assert new_fact.quantity == NumericInterval.exact(Decimal("1985"))
    old_span = new_fact.replaces
    assert passage[slice(*old_span)] == "1990"
    assert passage[slice(*new_fact.span)] == "1985"

    res_old = compare_facts(_extract(nlp, "Vale was founded in 1990."), p_facts, CONFIG)
    assert res_old.state is NumericState.MISMATCH
    assert ReasonCode.LOCAL_REPLACEMENT in res_old.reason_codes

    res_new = compare_facts(_extract(nlp, "Vale was founded in 1985."), p_facts, CONFIG)
    assert res_new.state is NumericState.MATCH
    assert ReasonCode.LOCAL_REPLACEMENT in res_new.reason_codes


@pytest.mark.hd("HD-047")
def test_hd047_revised_headcount_inherits_omitted_unit(nlp) -> None:
    passage = "Vale employed 20 people in 2020, later updated to 25."
    p_facts = _extract(nlp, passage)
    replaced = [f for f in p_facts if f.replaces is not None]
    assert len(replaced) == 1
    assert replaced[0].unit == "people"
    assert replaced[0].quantity == NumericInterval.exact(Decimal("25"))
    assert compare_facts(_extract(nlp, "Vale employed 25 people in 2020."), p_facts, CONFIG).state is NumericState.MATCH
    assert compare_facts(_extract(nlp, "Vale employed 20 people in 2020."), p_facts, CONFIG).state is NumericState.MISMATCH


@pytest.mark.parametrize(
    "passage",
    [
        "Vale was founded in 1990. Later, Vale was founded in 1985.",
        "Vale was founded in 1990. Actually, Vale was founded in 1985.",
        "Vale was founded in 1990. Another report says Vale was founded in 1985.",
        "Vale was founded in 1990. Vale was founded in 1992. Correction: Vale was founded in 1985.",
        "Vale employed 20 people in 2020. Correction: Vale employed 25 people in 2021.",
        "The distance was 5 km, corrected to 10 kg.",
    ],
)
def test_non_correction_or_ambiguous_or_incompatible_does_not_link(nlp, passage: str) -> None:
    p_facts = _extract(nlp, passage)
    assert all(f.replaces is None for f in p_facts), f"{passage!r} -> {p_facts}"


# ---------------------------------------------------------------------------
# Citation masking preserves offsets and ignores label numbers
# ---------------------------------------------------------------------------


def test_citation_labels_are_masked_and_spans_match_original(nlp) -> None:
    text = "Vale employed 20 people in 2020 [1] (Smith, 2020) [Source: Ben Lin]."
    facts = _extract(nlp, text)
    assert len(facts) == 1
    fact = facts[0]
    assert fact.quantity == NumericInterval.exact(Decimal("20"))
    assert text[slice(*fact.span)] == "20"
    assert ("temporal", "2020") in _quals(fact)
    for qual in fact.qualifiers:
        assert "2020" in text[slice(*qual.span)]


# ---------------------------------------------------------------------------
# Review round 1 regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "passage", "exact"),
    [
        ("-1.00000000000000000000000000001", "-1", "-1.00000000000000000000000000001"),
        ("1.00000000000000000000000000001 million", "1000000", "1000000.00000000000000000000001"),
    ],
)
def test_sign_and_scale_preserve_exact_decimal(nlp, claim: str, passage: str, exact: str) -> None:
    claim_facts = _extract(nlp, f"Vale employed {claim} people.")
    assert claim_facts[0].quantity == NumericInterval.exact(Decimal(exact))
    result = _compare(nlp, f"Vale employed {claim} people.", f"Vale employed {passage} people.")
    assert result.state is NumericState.MISMATCH


@pytest.mark.parametrize(
    ("passage", "state"),
    [
        ("Vale employed 20 people in 2019.", NumericState.UNRESOLVED),
        ("Vale employed 35 people in 2019.", NumericState.UNRESOLVED),
        ("Vale employed 20 people in 2020.", NumericState.MATCH),
    ],
)
def test_fronted_temporal_qualifies_the_following_quantity(nlp, passage, state) -> None:
    claim = "In 2020, Vale employed 20 people."
    assert ("temporal", "2020") in _quals(_extract(nlp, claim)[0])
    assert _compare(nlp, claim, passage).state is state


@pytest.mark.parametrize(
    "text",
    [
        "In 2020, Vale employed 20 people and 35 in 2021.",
        "In 2020, Vale employed 20 people and Acme employed 30 people.",
    ],
)
def test_fronted_temporal_does_not_leak_across_conjunction(nlp, text) -> None:
    first, second = _extract(nlp, text)
    assert ("temporal", "2020") in _quals(first)
    assert ("temporal", "2020") not in _quals(second)


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Vale won in 2020.", "Vale won in 2019."),
        ("Vale won in Q1 2021.", "Vale won in Q2 2021."),
        ("Vale won in March 2020.", "Vale won in May 2020."),
    ],
)
def test_unattached_temporal_is_unresolved_not_absent(nlp, claim, passage) -> None:
    (fact,) = _extract(nlp, claim)
    assert fact.subject is None and fact.relation is None
    assert fact.rule_id.endswith(".unbound_temporal")
    assert _compare(nlp, claim, passage).state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        ("Vale opened for 2000 people.", "people"),
        ("Vale expanded by 2000 employees.", "people"),
    ],
)
def test_count_after_preposition_is_not_a_year(nlp, text, unit) -> None:
    (fact,) = _extract(nlp, text)
    assert fact.unit == unit
    assert fact.quantity == NumericInterval.exact(Decimal("2000"))
    assert ("temporal", "2000") not in _quals(fact)
    assert _compare(nlp, "Vale opened in 1990.", text).state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    ("prep", "expected"),
    [
        ("by", NumericInterval(None, Decimal("1995"), False, True)),
        ("until", NumericInterval(None, Decimal("1995"), False, True)),
        ("before", NumericInterval(None, Decimal("1995"), False, False)),
        ("since", NumericInterval(Decimal("1995"), None, True, False)),
        ("after", NumericInterval(Decimal("1995"), None, False, False)),
    ],
)
def test_directional_year_prepositions_are_bounds(nlp, prep, expected) -> None:
    (fact,) = _extract(nlp, f"Vale was founded {prep} 1995.")
    assert fact.relation == "founded"
    assert fact.quantity == expected


@pytest.mark.parametrize(
    ("claim", "passage", "state"),
    [
        ("Vale was founded in 1990.", "Vale was founded by 1995.", NumericState.UNRESOLVED),
        ("Vale was founded by 1995.", "Vale was founded in 1990.", NumericState.MATCH),
        ("Vale was founded by 1995.", "Vale was founded in 2000.", NumericState.MISMATCH),
        ("Vale employed 20 people in 2020.", "Vale employed 20 people before 2020.", NumericState.UNRESOLVED),
        ("Vale employed 20 people in March 2020.", "Vale employed 20 people by March 2020.", NumericState.UNRESOLVED),
    ],
)
def test_directional_year_comparison(nlp, claim, passage, state) -> None:
    assert _compare(nlp, claim, passage).state is state


def test_decades_are_not_seconds(nlp) -> None:
    facts = _extract(nlp, "Vale operated in the 1980s.")
    assert facts and all(f.unit != "s" for f in facts)
    assert (
        _compare(nlp, "Vale operated in the 1980s.", "Vale operated in the 1990s.").state
        is NumericState.UNRESOLVED
    )


@pytest.mark.parametrize("text", ["Vale raised $5m.", "Vale employed 20k people."])
def test_glued_ambiguous_suffix_stays_an_unresolved_fact(nlp, text) -> None:
    facts = _extract(nlp, text)
    assert facts and all(f.subject is None and f.relation is None for f in facts)
    assert _compare(nlp, text, text).state is NumericState.UNRESOLVED


def test_glued_multi_letter_unit_is_still_read(nlp) -> None:
    (fact,) = _extract(nlp, "The distance was 5km.")
    assert fact.unit == "km"


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Vale paid $10 million.", "Vale donated $5 million."),
        ("Vale's revenue was $5 million.", "Vale's profit was $2 million."),
        ("Vale reported $5 million in revenue.", "Vale reported $2 million in profit."),
        ("Vale fired 20 employees.", "Vale had 100 employees."),
        ("Vale fired 35 people.", "Vale employed 20 people."),
        ("Ada ran 5 miles.", "Ada drove 10 miles."),
        ("Revenue rose 10%.", "Revenue fell 10%."),
    ],
)
def test_different_predicates_do_not_align(nlp, claim, passage) -> None:
    assert _compare(nlp, claim, passage).state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Revenue fell 10%.", "Revenue decrease of 10%."),
        ("Ada ran 5 miles.", "Ada ran 8.04672 km."),
    ],
)
def test_same_predicate_still_aligns(nlp, claim, passage) -> None:
    assert _compare(nlp, claim, passage).state is NumericState.MATCH


@pytest.mark.parametrize(
    "text",
    ["Vale earned between $5 and $10 million.", "Vale earned $5-10 million."],
)
def test_range_shares_an_elided_trailing_scale(nlp, text) -> None:
    (fact,) = _extract(nlp, text)
    assert fact.quantity == NumericInterval(Decimal("5000000"), Decimal("10000000"), True, True)
    assert _compare(nlp, text, "Vale earned $1 million.").state is NumericState.MISMATCH
    assert _compare(nlp, text, "Vale earned $7 million.").state is NumericState.MATCH


def test_range_keeps_an_unscaled_lower_end_that_would_invert(nlp) -> None:
    (fact,) = _extract(nlp, "Vale earned between $500 and $1 million.")
    assert fact.quantity == NumericInterval(Decimal("500"), Decimal("1000000"), True, True)


def test_range_with_mixed_currencies_abstains(nlp) -> None:
    (fact,) = _extract(nlp, "Vale earned between $5 and €10.")
    assert fact.quantity == NumericInterval(None, None, vague=True)
    assert fact.subject is None


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("20 people or 35 people", "20 people"),
        ("Vale employed 20 people or 35 people.", "Vale employed 20 people."),
        ("Vale employed 20 people or Acme employed 35 people.", "Vale employed 20 people."),
        ("Vale employed 20 people, nor did Acme employ 35 people.", "Vale employed 20 people."),
    ],
)
def test_disjunction_abstains_both_sides(nlp, text, plain) -> None:
    facts = _extract(nlp, text)
    assert len(facts) == 2
    assert all(f.subject is None and f.relation is None for f in facts), facts
    assert _compare(nlp, text, plain).state is NumericState.UNRESOLVED
    assert _compare(nlp, plain, text).state is NumericState.UNRESOLVED


def test_correction_marker_must_introduce_the_replacing_sentence(nlp) -> None:
    passage = "Vale was founded in 1990. Correction: The address changed. Vale was founded in 1985."
    assert all(f.replaces is None for f in _extract(nlp, passage))
    result = _compare(nlp, "Vale was founded in 1990.", passage)
    assert result.state is NumericState.UNRESOLVED
    assert ReasonCode.COMPETING_VALUES in result.reason_codes


# ---------------------------------------------------------------------------
# Round 2 review findings
# ---------------------------------------------------------------------------


def _by_value(facts: list[NumericFact], value: str) -> NumericFact:
    (fact,) = [f for f in facts if f.quantity == NumericInterval.exact(Decimal(value))]
    return fact


@pytest.mark.parametrize(
    "passage",
    [
        "Vale employed 20 people, but in 2020 Vale employed 35 people.",
        "Vale employed 20 people in 2019, but in 2020 Vale employed 35 people.",
        "Vale employed 20 people; in 2020 Vale employed 35 people.",
    ],
)
def test_fronted_temporal_of_a_later_clause_does_not_attach_backwards(nlp, passage) -> None:
    facts = _extract(nlp, passage)
    assert ("temporal", "2020") in _quals(_by_value(facts, "35"))
    assert ("temporal", "2020") not in _quals(_by_value(facts, "20"))
    assert _compare(nlp, "Vale employed 20 people in 2020.", passage).state is NumericState.MISMATCH


def test_fronted_location_of_a_later_clause_does_not_attach_backwards(nlp) -> None:
    facts = _extract(nlp, "Vale employed 20 people in Paris, but in Oslo Vale employed 35 people.")
    assert ("location", "oslo") in _quals(_by_value(facts, "35"))
    assert ("location", "oslo") not in _quals(_by_value(facts, "20"))


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Vale employed 20 people in Q1 2021.", "Vale employed 20 people by Q1 2021."),
        ("Vale employed 20 people in the 1980s.", "Vale employed 20 people before the 1980s."),
        ("Vale employed 30 people.", "Vale employed 20 people before March 2020."),
        ("Vale employed 30 people.", "Vale employed 20 people after March 2020."),
        ("Vale employed 30 people.", "Vale employed 20 people in early 2020."),
        ("Vale employed 30 people.", "Vale employed 20 people in mid-2020."),
        ("Vale employed 30 people.", "Vale employed 20 people in late 2020."),
        ("Vale employed 30 people.", "Vale employed 20 people in the early 1980s."),
    ],
)
def test_qualified_dates_stay_qualifiers(nlp, claim, passage) -> None:
    (fact,) = _extract(nlp, passage)
    assert fact.quantity == NumericInterval.exact(Decimal("20"))
    assert [k for k, _ in _quals(fact)] == ["temporal"], fact
    assert _compare(nlp, claim, passage).state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    ("text", "unit"),
    [("Vale weighs 5-7kg.", "kg"), ("Vale ran 5–10km.", "km")],
)
def test_glued_unit_on_a_dash_range_is_one_fact(nlp, text, unit) -> None:
    (fact,) = _extract(nlp, text)
    hi = Decimal("7") if unit == "kg" else Decimal("10")
    assert fact.quantity == NumericInterval(Decimal("5"), hi, True, True)
    assert fact.unit == unit


@pytest.mark.parametrize(
    ("claim", "passage", "state"),
    [
        ("Vale weighs 6kg.", "Vale weighs 5-7kg.", NumericState.UNRESOLVED),
        ("Vale weighs 5-7kg.", "Vale weighs 6kg.", NumericState.MATCH),
        ("Vale weighs 10kg.", "Vale weighs 5-7kg.", NumericState.MISMATCH),
        ("Vale ran 10km.", "Vale ran 5–10km.", NumericState.UNRESOLVED),
    ],
)
def test_glued_dash_range_comparison(nlp, claim, passage, state) -> None:
    assert _compare(nlp, claim, passage).state is state


def test_ambiguous_glued_suffix_on_a_dash_range_abstains(nlp) -> None:
    facts = _extract(nlp, "Vale weighs 5-7k.")
    assert facts and all(f.subject is None and f.relation is None for f in facts)
    assert any(f.rule_id.endswith(".unknown_unit") for f in facts)


@pytest.mark.parametrize(
    ("passage", "state"),
    [
        ("Vale's revenue rose to €10 million.", NumericState.UNRESOLVED),
        ("Vale's revenue rose to €5 million.", NumericState.UNRESOLVED),
        ("Vale's revenue rose to $5 million.", NumericState.MISMATCH),
    ],
)
def test_level_after_change_verb_keeps_its_currency(nlp, passage, state) -> None:
    claim = "Vale's revenue rose to $10 million."
    (fact,) = _extract(nlp, claim)
    assert fact.unit == "usd"
    assert _compare(nlp, claim, passage).state is state


def test_spaced_letter_after_currency_amount_abstains(nlp) -> None:
    (fact,) = _extract(nlp, "Vale raised $5 M.")
    assert fact.unit != "m" and fact.subject is None and fact.relation is None
    assert fact.rule_id.endswith(".ambiguous_unit")
    assert _compare(nlp, "Vale raised $5 M.", "Vale raised €5 M.").state is NumericState.UNRESOLVED


def test_matching_currency_code_after_amount_is_kept(nlp) -> None:
    (fact,) = _extract(nlp, "Vale raised $5 million USD.")
    assert fact.unit == "usd" and fact.subject == "vale"


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Vale's revenue declined 10%.", "Vale's revenue declined to 10%."),
        ("Vale's revenue declined 10%.", "Vale's revenue declined to 30%."),
        ("Vale's revenue had grown to 10%.", "Vale's revenue grew 10%."),
        ("Vale's margin rose 5%.", "Vale's margin rose from 5% to 10%."),
    ],
)
def test_levels_and_changes_do_not_align(nlp, claim, passage) -> None:
    assert _compare(nlp, claim, passage).state is NumericState.UNRESOLVED


def test_change_from_to_yields_start_and_end_levels(nlp) -> None:
    start, end = _extract(nlp, "Vale's revenue declined from 10% to 5%.")
    assert start.quantity == NumericInterval.exact(Decimal("10"))
    assert start.relation.endswith("start_level")
    assert end.quantity == NumericInterval.exact(Decimal("5"))
    assert end.relation.endswith("level") and not end.relation.endswith("start_level")


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Vale's revenue rose 10%.", "Vale's profit rose 20%."),
        ("Vale's revenue increased by $5 million.", "Vale's revenue decreased by $10 million."),
        ("Vale accepted 5 participants.", "Vale rejected 10 participants."),
        ("Vale enrolled 500 participants.", "Vale excluded 50 participants."),
        ("Vale had 1000 residents.", "Vale lost 50 residents."),
        ("Vale weighed 10 kg.", "Vale lifted 10 kg."),
        ("Vale lasted 5 years.", "Vale delayed 5 years."),
        ("Vale won 40%.", "Vale lost 40%."),
    ],
)
def test_metric_and_predicate_are_preserved(nlp, claim, passage) -> None:
    assert _compare(nlp, claim, passage).state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    ("claim", "passage", "state"),
    [
        ("Revenue rose 10% in 2020.", "Revenue growth of 10% in 2020.", NumericState.MATCH),
        ("Vale's revenue rose 10%.", "Vale's revenue rose 20%.", NumericState.MISMATCH),
        ("Vale enrolled 500 participants.", "Vale enrolled 50 participants.", NumericState.MISMATCH),
    ],
)
def test_same_metric_and_predicate_still_compare(nlp, claim, passage, state) -> None:
    assert _compare(nlp, claim, passage).state is state


@pytest.mark.parametrize(
    "text",
    [
        "Vale employed 35 people, 25 people or 20 people.",
        "35 people, 25 people or 20 people",
        "Vale employed 35, 25, or 20 people.",
    ],
)
def test_comma_or_chain_abstains_every_item(nlp, text) -> None:
    facts = _extract(nlp, text)
    assert len(facts) == 3
    assert all(f.subject is None and f.relation is None for f in facts), facts
    for claim in ("20 people", "35 people"):
        assert _compare(nlp, claim, text).state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    "text",
    [
        "Vale employed 20 people in 2020 or in 2021.",
        "20 people in 2020 or in 2021",
        "In 2020 or in 2021, Vale employed 20 people.",
        "In 2020 or 2021, Vale employed 20 people.",
        "Vale employed 20 people in Oslo or Paris.",
    ],
)
def test_disjoined_qualifiers_abstain_the_quantity(nlp, text) -> None:
    fact = _by_value(_extract(nlp, text), "20")
    assert fact.subject is None and fact.relation is None
    for claim in (
        "Vale employed 20 people in 2020.",
        "Vale employed 20 people in 2021.",
        "Vale employed 20 people in Oslo.",
    ):
        assert _compare(nlp, claim, text).state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    "tail",
    ["or fewer", "or less", "or below", "and below", "and under"],
)
def test_trailing_upper_bound(nlp, tail) -> None:
    passage = f"Vale employed 35 people {tail}."
    (fact,) = _extract(nlp, passage)
    assert fact.quantity == NumericInterval(None, Decimal("35"), False, True)
    assert fact.subject == "vale"
    assert _compare(nlp, "Vale employed 20 people.", passage).state is NumericState.UNRESOLVED
    assert _compare(nlp, "Vale employed 40 people.", passage).state is NumericState.MISMATCH


@pytest.mark.parametrize(
    "passage",
    [
        "Vale employed 20 people or more.",
        "Vale employed 20 people or above.",
        "Vale employed 20 people and above.",
        "Vale employed 20 people and up.",
        "Vale employed 20 or more people.",
    ],
)
def test_trailing_lower_bound(nlp, passage) -> None:
    (fact,) = _extract(nlp, passage)
    assert fact.quantity == NumericInterval(Decimal("20"), None, True, False)
    assert fact.subject == "vale" and fact.unit == "people"
    assert _compare(nlp, "Vale employed 35 people.", passage).state is NumericState.UNRESOLVED
    assert _compare(nlp, "Vale employed 10 people.", passage).state is NumericState.MISMATCH


def test_trailing_bound_matches_itself_and_keeps_later_qualifiers(nlp) -> None:
    text = "Vale employed 35 people or fewer in 2020."
    (fact,) = _extract(nlp, text)
    assert ("temporal", "2020") in _quals(fact)
    assert _compare(nlp, text, text).state is NumericState.MATCH


@pytest.mark.parametrize(
    "text",
    [
        "Vale employed 35 people or less than 20.",
        "Vale employed 35 people and over 10 contractors.",
    ],
)
def test_prefix_modifier_of_a_later_number_is_not_a_trailing_bound(nlp, text) -> None:
    first = _extract(nlp, text)[0]
    assert first.quantity == NumericInterval.exact(Decimal("35"))


def test_trailing_bound_conflicting_with_a_prefix_bound_abstains(nlp) -> None:
    (fact,) = _extract(nlp, "Vale employed at most 35 people or more.")
    assert fact.subject is None and fact.relation is None


@pytest.mark.parametrize(
    "claim, passage, state",
    [
        ("Vale employed 15 people.", "Vale employed 10 to 20 people.", NumericState.UNRESOLVED),
        ("Vale employed 20 people.", "Vale employed 10 to 20 people.", NumericState.UNRESOLVED),
        ("Vale employed 25 people.", "Vale employed 10 to 20 people.", NumericState.MISMATCH),
        ("Vale employed 10 to 20 people.", "Vale employed 15 people.", NumericState.MATCH),
        ("Vale's revenue rose 7%.", "Vale's revenue rose 5% to 10%.", NumericState.UNRESOLVED),
    ],
)
def test_bare_x_to_y_is_a_closed_range(nlp, claim, passage, state) -> None:
    assert _compare(nlp, claim, passage).state is state


def test_bare_range_inherits_the_trailing_scale(nlp) -> None:
    (fact,) = _extract(nlp, "Vale paid $5 to $10 million.")
    assert fact.quantity == NumericInterval(
        Decimal("5000000"), Decimal("10000000"), True, True
    )


def test_from_change_transition_is_not_a_bare_range(nlp) -> None:
    facts = _extract(nlp, "Vale's margin rose from 5% to 10%.")
    assert [f.quantity for f in facts] == [
        NumericInterval.exact(Decimal("5")),
        NumericInterval.exact(Decimal("10")),
    ]


@pytest.mark.parametrize(
    "claim_money, passage_money",
    [
        ("HK$5 million", "US$5 million"),
        ("HK$5 million", "$5 million"),
        ("C$5 million", "A$5 million"),
        ("NZ$5 million", "$5 million"),
        ("XY$5 million", "$5 million"),
    ],
)
def test_prefixed_dollars_never_match_another_currency(nlp, claim_money, passage_money) -> None:
    for first, second in ((claim_money, passage_money), (passage_money, claim_money)):
        result = _compare(nlp, f"Vale paid {first}.", f"Vale paid {second}.")
        assert result.state is NumericState.UNRESOLVED


@pytest.mark.parametrize(
    "money, unit",
    [
        ("US$5 million", "usd"),
        ("HK$5 million", "hkd"),
        ("CA$5 million", "cad"),
        ("AU$5 million", "aud"),
        ("SG$5 million", "sgd"),
        ("NT$5 million", "twd"),
        ("MX$5 million", "mxn"),
        ("R$5 million", "brl"),
    ],
)
def test_dollar_prefix_names_the_currency(nlp, money, unit) -> None:
    (fact,) = _extract(nlp, f"Vale paid {money}.")
    assert fact.unit == unit
    assert fact.quantity == NumericInterval.exact(Decimal("5000000"))


def test_us_dollar_prefix_matches_plain_dollar(nlp) -> None:
    result = _compare(nlp, "Vale paid US$5 million.", "Vale paid $5 million.")
    assert result.state is NumericState.MATCH


@pytest.mark.parametrize(
    "text, participant",
    [
        ("Vale paid Ada $5 million.", "ada"),
        ("Vale paid $5 million to Ada.", "ada"),
        ("Vale acquired Beta for $5 million.", "beta"),
    ],
)
def test_named_participant_qualifies_the_fact(nlp, text, participant) -> None:
    (fact,) = _extract(nlp, text)
    assert ("participant", participant) in _quals(fact)
    assert fact.subject == "vale"


@pytest.mark.parametrize(
    "text",
    ["Vale weighed 5 kg.", "Vale employed 20 people in Oslo.", "Vale paid HK$5 million."],
)
def test_units_locations_and_currencies_are_not_participants(nlp, text) -> None:
    (fact,) = _extract(nlp, text)
    assert "participant" not in {kind for kind, _ in _quals(fact)}


def test_pronoun_participant_leaves_the_fact_unbound(nlp) -> None:
    (fact,) = _extract(nlp, "Vale paid him $5 million.")
    assert fact.subject is None


@pytest.mark.parametrize(
    "text",
    [
        "Vale employed 20 people in 2019 and 2020.",
        "Vale employed 20 people during 2019 and 2020.",
        "Vale employed 20 people in 2019, 2020, and 2021.",
    ],
)
def test_coordinated_years_are_temporal_not_headcount(nlp, text) -> None:
    (fact,) = _extract(nlp, text)
    assert fact.quantity == NumericInterval.exact(Decimal("20"))
    assert {kind for kind, _ in _quals(fact)} == {"temporal"}
    result = _compare(nlp, "Vale employed 2020 people.", text)
    assert result.state is NumericState.UNRESOLVED


def test_year_like_count_with_its_own_date_is_still_a_quantity(nlp) -> None:
    facts = _extract(nlp, "Vale employed 20 people in 2019 and 2000 in 2021.")
    assert [f.quantity for f in facts] == [
        NumericInterval.exact(Decimal("20")),
        NumericInterval.exact(Decimal("2000")),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Vale employed 20 people from 2019 to 2020.",
        "Vale employed 20 people between 2019 and 2020.",
        "Vale employed 20 people during 2019–2020.",
        "Vale employed 20 people, 2019-2020.",
        "From 2019 to 2020, Vale employed 20 people.",
    ],
)
def test_year_range_qualifies_the_quantity(nlp, text) -> None:
    (fact,) = _extract(nlp, text)
    assert fact.quantity == NumericInterval.exact(Decimal("20"))
    assert "temporal" in {kind for kind, _ in _quals(fact)}
    result = _compare(nlp, "Vale employed 35 people.", text)
    assert result.state is NumericState.UNRESOLVED


def test_year_range_without_another_quantity_is_retained_unresolved(nlp) -> None:
    (fact,) = _extract(nlp, "Vale operated from 2019 to 2020.")
    assert fact.subject is None and fact.quantity.vague


@pytest.mark.parametrize(
    "text",
    [
        "Vale employed from 2000 to 2100 people.",
        "Vale employed 2000-2100 people.",
    ],
)
def test_year_like_range_with_a_unit_stays_a_quantity(nlp, text) -> None:
    (fact,) = _extract(nlp, text)
    assert fact.quantity == NumericInterval(Decimal("2000"), Decimal("2100"), True, True)
