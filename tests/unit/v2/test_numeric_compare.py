"""Unit tests for bound numeric fact comparison (T3, HD-V2-001 §§9.3–9.8)."""

from __future__ import annotations

import dataclasses
from decimal import Decimal
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.v2 import (
    FactResult,
    Numeric,
    NumericFact,
    NumericInterval,
    NumericQualifier,
    NumericState,
    ReasonCode,
    dumps,
    loads,
)
from src.v2.numeric_compare import UNIT_CONVERSION_VERSION, compare_facts


ROOT = Path(__file__).resolve().parents[3]


def _fact(
    lower: str | Decimal | None,
    upper: str | Decimal | None = None,
    *,
    subject: str | None = "Vale",
    relation: str | None = "employee_headcount",
    unit: str | None = "employees",
    qualifiers: tuple[NumericQualifier | str, ...] = (),
    lower_inclusive: bool = True,
    upper_inclusive: bool = True,
    vague: bool = False,
    span: tuple[int, int] = (0, 2),
    replaces: tuple[int, int] | None = None,
    rule_id: str = "numeric.extract.v1",
) -> NumericFact:
    lo = Decimal(lower) if isinstance(lower, str) else lower
    if upper is None and lower is not None and lower_inclusive and upper_inclusive:
        hi = lo
    else:
        hi = Decimal(upper) if isinstance(upper, str) else upper
    return NumericFact(
        subject=subject,
        relation=relation,
        quantity=NumericInterval(
            lower=lo,
            upper=hi,
            lower_inclusive=lower_inclusive,
            upper_inclusive=upper_inclusive,
            vague=vague,
        ),
        unit=unit,
        qualifiers=qualifiers,
        span=span,
        replaces=replaces,
        rule_id=rule_id,
    )


def _at_least(value: str, **kwargs) -> NumericFact:
    return _fact(value, None, lower_inclusive=True, upper_inclusive=False, **kwargs)


def _more_than(value: str, **kwargs) -> NumericFact:
    return _fact(value, None, lower_inclusive=False, upper_inclusive=False, **kwargs)


def _at_most(value: str, **kwargs) -> NumericFact:
    return _fact(None, value, lower_inclusive=False, upper_inclusive=True, **kwargs)


def _fewer_than(value: str, **kwargs) -> NumericFact:
    return _fact(None, value, lower_inclusive=False, upper_inclusive=False, **kwargs)


def _range(lo: str, hi: str, **kwargs) -> NumericFact:
    return _fact(lo, hi, **kwargs)


def _exact(value: str, **kwargs) -> NumericFact:
    return _fact(value, value, **kwargs)


# ---------------------------------------------------------------------------
# Empty / NOT_APPLICABLE
# ---------------------------------------------------------------------------


def test_no_claim_facts_returns_not_applicable(v2_config):
    result = compare_facts([], [_exact("20")], v2_config)

    assert result == Numeric(NumericState.NOT_APPLICABLE, None, (), ())


def test_rule_id_uses_config_numeric_comparison_version(v2_config):
    result = compare_facts([_exact("20")], [_exact("20")], v2_config)
    expected_rule = f"numeric.compare.{v2_config.rule_versions['numeric_comparison']}"

    assert result.facts[0].rule_id == expected_rule
    assert UNIT_CONVERSION_VERSION == "v1"


# ---------------------------------------------------------------------------
# Directional interval logic (§9.4, HD-030–HD-033)
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-030")
def test_exact_value_satisfies_claimed_lower_bound(v2_config):
    result = compare_facts([_at_least("20")], [_exact("25")], v2_config)

    assert result.state is NumericState.MATCH
    assert result.coverage == 1.0
    assert result.facts[0].result is FactResult.MATCH
    assert result.facts[0].passage_span == (0, 2)
    assert result.facts[0].matched_fact is not None
    assert result.facts[0].competing_spans == ()


@pytest.mark.hd("HD-031")
def test_lower_bound_evidence_against_exact_claim_is_unresolved(v2_config):
    result = compare_facts([_exact("25")], [_at_least("20")], v2_config)

    assert result.state is NumericState.UNRESOLVED
    assert result.coverage == 0.0
    assert result.facts[0].result is FactResult.UNRESOLVED
    assert ReasonCode.NUMERIC_UNRESOLVED in result.facts[0].reason_codes
    assert ReasonCode.NUMERIC_UNRESOLVED in result.reason_codes


@pytest.mark.hd("HD-032")
def test_disjoint_ranges_are_mismatch(v2_config):
    result = compare_facts([_range("10", "20")], [_range("25", "30")], v2_config)

    assert result.state is NumericState.MISMATCH
    assert result.coverage == 0.0
    assert result.facts[0].result is FactResult.MISMATCH
    assert ReasonCode.NUMERIC_MISMATCH in result.facts[0].reason_codes
    assert ReasonCode.NUMERIC_MISMATCH in result.reason_codes


@pytest.mark.hd("HD-033")
def test_partially_overlapping_ranges_are_unresolved(v2_config):
    result = compare_facts([_range("10", "20")], [_range("15", "25")], v2_config)

    assert result.state is NumericState.UNRESOLVED
    assert result.coverage == 0.0
    assert result.facts[0].result is FactResult.UNRESOLVED


@pytest.mark.parametrize(
    ("claim_fact", "passage_fact", "expected"),
    [
        # §9.4 rows
        (_at_least("20"), _exact("25"), FactResult.MATCH),
        (_exact("25"), _at_least("20"), FactResult.UNRESOLVED),
        (_fewer_than("20"), _exact("25"), FactResult.MISMATCH),
        (_range("10", "30"), _range("15", "20"), FactResult.MATCH),
        (_range("10", "20"), _range("15", "25"), FactResult.UNRESOLVED),
        (_exact("20", vague=True), _exact("21"), FactResult.UNRESOLVED),
        # Open / closed boundaries
        (_at_least("20"), _exact("20"), FactResult.MATCH),
        (_more_than("20"), _exact("20"), FactResult.MISMATCH),
        (_fewer_than("20"), _exact("20"), FactResult.MISMATCH),
        (_at_most("20"), _exact("20"), FactResult.MATCH),
        (_range("10", "20", upper_inclusive=False), _range("20", "30"), FactResult.MISMATCH),
        (_range("10", "20"), _range("20", "30"), FactResult.UNRESOLVED),
        (_range("10", "20"), _range("20", "30", lower_inclusive=False), FactResult.MISMATCH),
        (_range("10", "30", lower_inclusive=False, upper_inclusive=False), _range("10", "20"), FactResult.UNRESOLVED),
        (_range("10", "30"), _range("10", "20", lower_inclusive=False), FactResult.MATCH),
        # Vagueness on either side
        (_exact("20", vague=True), _exact("20"), FactResult.UNRESOLVED),
        (_exact("20"), _exact("20", vague=True), FactResult.UNRESOLVED),
        # Signed / negative numbers
        (_exact("-5"), _exact("5"), FactResult.MISMATCH),
        (_exact("-5"), _exact("-5"), FactResult.MATCH),
        (_range("-10", "-5"), _exact("-7"), FactResult.MATCH),
        (_range("-10", "-5"), _exact("-20"), FactResult.MISMATCH),
        # Exact decimal representation equivalence
        (_exact("1000"), _exact("1000.00"), FactResult.MATCH),
    ],
)
def test_directional_interval_and_boundary_cases(v2_config, claim_fact, passage_fact, expected):
    result = compare_facts([claim_fact], [passage_fact], v2_config)

    assert result.facts[0].result is expected


# ---------------------------------------------------------------------------
# Coverage and precedence (§9.3, §9.5, HD-034)
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-034")
def test_one_match_and_one_mismatch_gives_mismatch_with_half_coverage(v2_config):
    claim_2020 = _exact("20", unit="people", qualifiers=(NumericQualifier("temporal", "2020"),), span=(0, 9))
    claim_2021 = _exact("30", unit="people", qualifiers=(NumericQualifier("temporal", "2021"),), span=(14, 23))
    pass_2020 = _exact("20", unit="people", qualifiers=(NumericQualifier("temporal", "2020"),), span=(0, 9))
    pass_2021 = _exact("35", unit="people", qualifiers=(NumericQualifier("temporal", "2021"),), span=(14, 23))

    result = compare_facts([claim_2020, claim_2021], [pass_2020, pass_2021], v2_config)

    assert result.state is NumericState.MISMATCH
    assert result.coverage == 0.5
    assert [f.result for f in result.facts] == [FactResult.MATCH, FactResult.MISMATCH]
    assert ReasonCode.NUMERIC_MISMATCH in result.reason_codes


def test_match_and_unresolved_gives_partial_match(v2_config):
    claim_2020 = _exact("20", unit="people", qualifiers=(NumericQualifier("temporal", "2020"),), span=(0, 9))
    claim_2021 = _exact("30", unit="people", qualifiers=(NumericQualifier("temporal", "2021"),), span=(14, 23))
    pass_2020 = _exact("20", unit="people", qualifiers=(NumericQualifier("temporal", "2020"),), span=(0, 9))

    result = compare_facts([claim_2020, claim_2021], [pass_2020], v2_config)

    assert result.state is NumericState.PARTIAL_MATCH
    assert result.coverage == 0.5
    assert [f.result for f in result.facts] == [FactResult.MATCH, FactResult.UNRESOLVED]
    assert ReasonCode.NUMERIC_UNRESOLVED in result.reason_codes


def test_mismatch_takes_precedence_over_partial_match_and_unresolved(v2_config):
    f1 = _exact("20", qualifiers=(NumericQualifier("temporal", "2019"),), span=(0, 2))
    f2 = _exact("30", qualifiers=(NumericQualifier("temporal", "2020"),), span=(4, 6))
    f3 = _exact("40", qualifiers=(NumericQualifier("temporal", "2021"),), span=(8, 10))
    p1 = _exact("20", qualifiers=(NumericQualifier("temporal", "2019"),), span=(0, 2))
    p2 = _exact("35", qualifiers=(NumericQualifier("temporal", "2020"),), span=(4, 6))

    result = compare_facts([f1, f2, f3], [p1, p2], v2_config)

    assert result.state is NumericState.MISMATCH
    assert result.coverage == pytest.approx(1 / 3)
    assert [f.result for f in result.facts] == [
        FactResult.MATCH,
        FactResult.MISMATCH,
        FactResult.UNRESOLVED,
    ]


# ---------------------------------------------------------------------------
# Unit normalization and exact conversion (§9.6, HD-045)
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-045")
@pytest.mark.parametrize(
    ("claim_val", "claim_unit", "pass_val", "pass_unit", "expected"),
    [
        ("5", "international miles", "8.04672", "km", FactResult.MATCH),
        ("8.04672", "kilometres", "5", "international miles", FactResult.MATCH),
        ("5", "km", "5", "miles", FactResult.MISMATCH),
        ("5", "miles", "8", "furlongs", FactResult.UNRESOLVED),
        ("5", "miles", "5", "nautical miles", FactResult.UNRESOLVED),
        ("5", "miles", "5", "us survey miles", FactResult.UNRESOLVED),
        ("5", "miles", "5", "kg", FactResult.UNRESOLVED),
        ("100", "USD", "90", "EUR", FactResult.UNRESOLVED),
        ("100", "dollars", "100", "USD", FactResult.MATCH),
        ("1", "ft", "12", "in", FactResult.MATCH),
        ("1", "yd", "3", "ft", FactResult.MATCH),
        ("1", "km", "1000", "metres", FactResult.MATCH),
        ("1", "lb", "16", "oz", FactResult.MATCH),
        ("1", "hr", "60", "minutes", FactResult.MATCH),
        ("10", "%", "10", "percent", FactResult.MATCH),
        ("10", "widgets", "10", "widgets", FactResult.UNRESOLVED),
        ("10", "widgets", "20", "widgets", FactResult.UNRESOLVED),
        ("10", "widgets", "10", "gadgets", FactResult.UNRESOLVED),
        ("1990", None, "1990", None, FactResult.MATCH),
        ("1990", None, "1990", "years", FactResult.UNRESOLVED),
        ("10", "percent", "10", None, FactResult.UNRESOLVED),
        # Ambiguous "pound" must not silently equate mass and currency
        ("5", "pounds", "5", "lb", FactResult.UNRESOLVED),
        ("5", "pounds", "5", "GBP", FactResult.UNRESOLVED),
    ],
)
def test_unit_conversion_and_unknown_units(
    v2_config, claim_val, claim_unit, pass_val, pass_unit, expected
):
    cf = _exact(claim_val, relation="distance", unit=claim_unit)
    pf = _exact(pass_val, relation="distance", unit=pass_unit)
    result = compare_facts([cf], [pf], v2_config)

    assert result.facts[0].result is expected


@pytest.mark.parametrize("unit", ["furlongs", "pounds", "widgets"])
@pytest.mark.parametrize("passage_value", ["same", "other"])
def test_unknown_units_are_unresolved_even_when_spelled_alike(v2_config, unit, passage_value):
    claim_value, other_value = ("10", "20") if unit == "widgets" else ("5", "8")
    cf = _exact(claim_value, relation="distance", unit=unit)
    pf = _exact(
        claim_value if passage_value == "same" else other_value,
        relation="distance",
        unit=unit,
    )

    result = compare_facts([cf], [pf], v2_config)

    assert result.facts[0].result is FactResult.UNRESOLVED
    assert ReasonCode.NUMERIC_UNRESOLVED in result.facts[0].reason_codes


def test_unit_conversion_preserves_exact_decimal_precision(v2_config):
    cf = _exact("5", relation="distance", unit="international miles")
    pf = _exact("8.04672000000000000000000000001", relation="distance", unit="km")

    result = compare_facts([cf], [pf], v2_config)

    assert result.facts[0].result is FactResult.MISMATCH


def test_unit_conversion_applies_to_interval_endpoints(v2_config):
    cf = _at_least("5", relation="distance", unit="international miles")
    match_pf = _exact("8.04672", relation="distance", unit="km")
    mismatch_pf = _exact("8.04671", relation="distance", unit="km")

    assert compare_facts([cf], [match_pf], v2_config).state is NumericState.MATCH
    assert compare_facts([cf], [mismatch_pf], v2_config).state is NumericState.MISMATCH


# ---------------------------------------------------------------------------
# §9.8 comparison rows
# ---------------------------------------------------------------------------


def test_section_9_8_comparison_rows(v2_config):
    # 20 employees vs 2020 employees -> Mismatch
    assert (
        compare_facts([_exact("20")], [_exact("2020")], v2_config).state
        is NumericState.MISMATCH
    )
    # 5 participants vs 150 participants -> Mismatch
    assert (
        compare_facts(
            [_exact("5", relation="participants", unit="participants")],
            [_exact("150", relation="participants", unit="participants")],
            v2_config,
        ).state
        is NumericState.MISMATCH
    )
    # 1,000 residents vs 1000 residents -> Match
    assert (
        compare_facts(
            [_exact("1000", relation="population", unit="residents")],
            [_exact("1000.0", relation="population", unit="residents")],
            v2_config,
        ).state
        is NumericState.MATCH
    )
    # 10% growth vs 10 employees -> Unresolved
    assert (
        compare_facts(
            [_exact("10", relation="growth", unit="%")],
            [_exact("10", relation="employee_headcount", unit="employees")],
            v2_config,
        ).state
        is NumericState.UNRESOLVED
    )
    # 5 kilometres vs 5 miles -> Mismatch
    assert (
        compare_facts(
            [_exact("5", relation="distance", unit="kilometres")],
            [_exact("5", relation="distance", unit="miles")],
            v2_config,
        ).state
        is NumericState.MISMATCH
    )
    # 8.04672 kilometres vs 5 international miles -> Match
    assert (
        compare_facts(
            [_exact("8.04672", relation="distance", unit="kilometres")],
            [_exact("5", relation="distance", unit="international miles")],
            v2_config,
        ).state
        is NumericState.MATCH
    )
    # Founded in 1990 vs Expanded in 1990 -> Unresolved
    assert (
        compare_facts(
            [_exact("1990", relation="founded", unit=None)],
            [_exact("1990", relation="expanded", unit=None)],
            v2_config,
        ).state
        is NumericState.UNRESOLVED
    )
    # Vale employed 20 people in 2020 vs 20 in 2019 and 35 in 2020 -> Mismatch
    assert (
        compare_facts(
            [_exact("20", unit="people", qualifiers=(NumericQualifier("temporal", "2020"),))],
            [
                _exact("20", unit="people", qualifiers=(NumericQualifier("temporal", "2019"),), span=(0, 2)),
                _exact("35", unit="people", qualifiers=(NumericQualifier("temporal", "2020"),), span=(10, 12)),
            ],
            v2_config,
        ).state
        is NumericState.MISMATCH
    )
    # Vale employed 20 engineers vs 20 sales staff and 35 engineers -> Mismatch
    assert (
        compare_facts(
            [_exact("20", unit="people", qualifiers=(NumericQualifier("subgroup", "engineers"),))],
            [
                _exact("20", unit="people", qualifiers=(NumericQualifier("subgroup", "sales staff"),), span=(0, 2)),
                _exact("35", unit="people", qualifiers=(NumericQualifier("subgroup", "engineers"),), span=(10, 12)),
            ],
            v2_config,
        ).state
        is NumericState.MISMATCH
    )


# ---------------------------------------------------------------------------
# Alignment, missing bindings, and deduplication (§9.2, §9.5)
# ---------------------------------------------------------------------------


def test_missing_subject_or_relation_is_unresolved(v2_config):
    no_subject = _exact("20", subject=None)
    no_relation = _exact("20", relation=None)
    pf = _exact("20")

    assert compare_facts([no_subject], [pf], v2_config).state is NumericState.UNRESOLVED
    assert compare_facts([no_relation], [pf], v2_config).state is NumericState.UNRESOLVED
    assert compare_facts([pf], [no_subject], v2_config).state is NumericState.UNRESOLVED
    assert compare_facts([pf], [no_relation], v2_config).state is NumericState.UNRESOLVED


def test_alignment_normalizes_case_whitespace_and_qualifier_order(v2_config):
    cf = _exact(
        "20",
        subject="  Vale   Corp ",
        relation="Employee_Headcount",
        qualifiers=(
            NumericQualifier("Subgroup", "Engineers"),
            NumericQualifier("Temporal", "2020"),
        ),
    )
    pf = _exact(
        "20",
        subject="vale corp",
        relation="employee_headcount",
        qualifiers=(
            NumericQualifier("temporal", "2020"),
            NumericQualifier("subgroup", "engineers"),
        ),
    )

    assert compare_facts([cf], [pf], v2_config).state is NumericState.MATCH


def test_qualifier_presence_mismatch_is_unresolved(v2_config):
    scoped = _exact("20", qualifiers=(NumericQualifier("temporal", "2020"),))
    unscoped = _exact("20", qualifiers=())

    assert compare_facts([scoped], [unscoped], v2_config).state is NumericState.UNRESOLVED
    assert compare_facts([unscoped], [scoped], v2_config).state is NumericState.UNRESOLVED


def test_repeated_identical_claim_facts_are_deduplicated(v2_config):
    first = _exact("20", span=(0, 2))
    duplicate = _exact("20", span=(20, 22))
    other = _exact("30", qualifiers=(NumericQualifier("temporal", "2021"),), span=(30, 32))

    result = compare_facts([first, duplicate, other], [_exact("20")], v2_config)

    assert len(result.facts) == 2
    assert result.state is NumericState.PARTIAL_MATCH
    assert result.coverage == 0.5


# ---------------------------------------------------------------------------
# Competing values and local replacement (§9.3, HD-046, HD-047)
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-046")
def test_competing_values_in_passage_stay_unresolved_without_winner(v2_config):
    p_1990 = _exact("1990", relation="founded", unit=None, span=(17, 21))
    p_1985 = _exact("1985", relation="founded", unit=None, span=(42, 46))

    # Even if claim matches one of the competing values, do not cherry-pick
    for claim_year in ("1990", "2000"):
        result = compare_facts(
            [_exact(claim_year, relation="founded", unit=None)],
            [p_1985, p_1990],
            v2_config,
        )
        assert result.state is NumericState.UNRESOLVED
        assert result.coverage == 0.0
        fact_res = result.facts[0]
        assert fact_res.result is FactResult.UNRESOLVED
        assert fact_res.passage_span is None
        assert fact_res.matched_fact is None
        assert fact_res.competing_spans == ((17, 21), (42, 46))
        assert ReasonCode.COMPETING_VALUES in fact_res.reason_codes
        assert ReasonCode.COMPETING_VALUES in result.reason_codes

        # Round-trip preserves competing_spans contract
        assert loads(dumps(result), Numeric) == result


def test_duplicate_equivalent_passage_values_are_not_competing(v2_config):
    cf = _exact("5", relation="distance", unit="international miles")
    p_mi = _exact("5", relation="distance", unit="miles", span=(0, 6))
    p_km = _exact("8.04672", relation="distance", unit="km", span=(15, 25))

    result = compare_facts([cf], [p_mi, p_km], v2_config)

    assert result.state is NumericState.MATCH
    assert result.facts[0].competing_spans == ()
    assert ReasonCode.COMPETING_VALUES not in result.reason_codes


def test_consistent_interval_refinement_in_passage_is_not_competing(v2_config):
    p_bound = _at_least("20", span=(0, 10))
    p_exact = _exact("25", span=(20, 22))

    match_res = compare_facts([_exact("25")], [p_bound, p_exact], v2_config)
    mismatch_res = compare_facts([_exact("20")], [p_bound, p_exact], v2_config)

    assert match_res.state is NumericState.MATCH
    assert match_res.facts[0].passage_span == (20, 22)
    assert mismatch_res.state is NumericState.MISMATCH
    assert mismatch_res.facts[0].passage_span == (20, 22)


def test_overlapping_non_nested_passage_ranges_are_competing(v2_config):
    p1 = _range("10", "20", span=(0, 5))
    p2 = _range("15", "25", span=(10, 15))

    result = compare_facts([_exact("17")], [p1, p2], v2_config)

    assert result.state is NumericState.UNRESOLVED
    assert result.facts[0].competing_spans == ((0, 5), (10, 15))
    assert ReasonCode.COMPETING_VALUES in result.reason_codes


def test_three_competing_values_retain_all_spans_sorted(v2_config):
    p1 = _exact("1985", relation="founded", unit=None, span=(30, 34))
    p2 = _exact("1990", relation="founded", unit=None, span=(5, 9))
    p3 = _exact("1995", relation="founded", unit=None, span=(50, 54))

    result = compare_facts([_exact("1990", relation="founded", unit=None)], [p1, p2, p3], v2_config)

    assert result.state is NumericState.UNRESOLVED
    assert result.facts[0].competing_spans == ((5, 9), (30, 34), (50, 54))


@pytest.mark.hd("HD-047")
def test_explicit_local_replacement_compares_only_replacement(v2_config):
    earlier = _exact("1990", relation="founded", unit=None, span=(17, 21))
    replacement = _exact("1985", relation="founded", unit=None, span=(52, 56), replaces=(17, 21))

    for_withdrawn = compare_facts(
        [_exact("1990", relation="founded", unit=None)],
        [earlier, replacement],
        v2_config,
    )
    assert for_withdrawn.state is NumericState.MISMATCH
    fr_w = for_withdrawn.facts[0]
    assert fr_w.result is FactResult.MISMATCH
    assert fr_w.passage_span == (52, 56)
    assert fr_w.matched_fact == replacement
    assert fr_w.matched_fact.replaces == (17, 21)
    assert fr_w.competing_spans == ()
    assert ReasonCode.LOCAL_REPLACEMENT in fr_w.reason_codes
    assert ReasonCode.LOCAL_REPLACEMENT in for_withdrawn.reason_codes
    assert "17" in fr_w.rationale and "21" in fr_w.rationale

    for_replacement = compare_facts(
        [_exact("1985", relation="founded", unit=None)],
        [earlier, replacement],
        v2_config,
    )
    assert for_replacement.state is NumericState.MATCH
    fr_r = for_replacement.facts[0]
    assert fr_r.passage_span == (52, 56)
    assert fr_r.matched_fact == replacement
    assert fr_r.competing_spans == ()
    assert ReasonCode.LOCAL_REPLACEMENT in fr_r.reason_codes
    assert loads(dumps(for_replacement), Numeric) == for_replacement


def test_chained_local_replacement_keeps_terminal_fact(v2_config):
    f1 = _exact("1990", relation="founded", unit=None, span=(0, 4))
    f2 = _exact("1988", relation="founded", unit=None, span=(10, 14), replaces=(0, 4))
    f3 = _exact("1985", relation="founded", unit=None, span=(20, 24), replaces=(10, 14))

    result = compare_facts([_exact("1985", relation="founded", unit=None)], [f1, f2, f3], v2_config)

    assert result.state is NumericState.MATCH
    assert result.facts[0].passage_span == (20, 24)
    assert ReasonCode.LOCAL_REPLACEMENT in result.reason_codes


def test_unlinked_later_value_or_dangling_replaces_does_not_suppress(v2_config):
    earlier = _exact("1990", relation="founded", unit=None, span=(0, 4))
    dangling = _exact("1985", relation="founded", unit=None, span=(20, 24), replaces=(99, 103))

    result = compare_facts(
        [_exact("1985", relation="founded", unit=None)],
        [earlier, dangling],
        v2_config,
    )

    assert result.state is NumericState.UNRESOLVED
    assert result.facts[0].competing_spans == ((0, 4), (20, 24))
    assert ReasonCode.COMPETING_VALUES in result.reason_codes
    assert ReasonCode.LOCAL_REPLACEMENT not in result.reason_codes


def test_cyclic_local_replacement_is_rejected_symmetrically(v2_config):
    f1 = _exact("1990", relation="founded", unit=None, span=(0, 4), replaces=(10, 14))
    f2 = _exact("1985", relation="founded", unit=None, span=(10, 14), replaces=(0, 4))

    result = compare_facts([_exact("1985", relation="founded", unit=None)], [f1, f2], v2_config)

    assert result.state is NumericState.UNRESOLVED
    assert result.facts[0].competing_spans == ((0, 4), (10, 14))
    assert ReasonCode.COMPETING_VALUES in result.reason_codes
    assert ReasonCode.LOCAL_REPLACEMENT not in result.reason_codes


def test_replacement_plus_independent_conflict_remains_competing(v2_config):
    f1 = _exact("1990", relation="founded", unit=None, span=(0, 4))
    f2 = _exact("1985", relation="founded", unit=None, span=(10, 14), replaces=(0, 4))
    f3 = _exact("1992", relation="founded", unit=None, span=(20, 24))

    result = compare_facts([_exact("1985", relation="founded", unit=None)], [f1, f2, f3], v2_config)

    assert result.state is NumericState.UNRESOLVED
    assert result.facts[0].competing_spans == ((10, 14), (20, 24))
    assert ReasonCode.COMPETING_VALUES in result.reason_codes
    assert ReasonCode.LOCAL_REPLACEMENT in result.reason_codes


# ---------------------------------------------------------------------------
# Determinism, validation, and torch-free import
# ---------------------------------------------------------------------------


def test_order_invariance_over_passage_facts(v2_config):
    cf = _exact("20", unit="people", qualifiers=(NumericQualifier("temporal", "2020"),))
    p_a = _exact("20", unit="people", qualifiers=(NumericQualifier("temporal", "2019"),), span=(0, 2))
    p_b = _exact("35", unit="people", qualifiers=(NumericQualifier("temporal", "2020"),), span=(10, 12))
    p_c = _exact("40", unit="people", qualifiers=(NumericQualifier("temporal", "2021"),), span=(20, 22))

    first = compare_facts([cf], [p_a, p_b, p_c], v2_config)
    second = compare_facts([cf], [p_c, p_a, p_b], v2_config)

    assert first == second


def _rejected_candidates():
    year_2019 = (NumericQualifier("temporal", "2019"),)
    year_2020 = (NumericQualifier("temporal", "2020"),)
    return [
        _exact("20", qualifiers=year_2019, span=(0, 2)),
        _exact("20", relation="founded", qualifiers=year_2020, span=(10, 12)),
        _exact("20", subject="Acme", qualifiers=year_2020, span=(20, 22)),
        _exact("20", subject=None, relation=None, qualifiers=year_2020, span=(30, 32)),
    ]


_REJECTION_NOTES = (
    "Rejected passage candidates: ",
    "[0, 2) (qualifiers differ)",
    "[10, 12) (relationship differs)",
    "[20, 22) (subject differs)",
    "[30, 32) (unbound subject, unbound relationship)",
)


@pytest.mark.parametrize(
    ("aligned_value", "expected"),
    [(None, FactResult.UNRESOLVED), ("20", FactResult.MATCH), ("35", FactResult.MISMATCH)],
)
def test_rejected_passage_candidates_are_retained_with_reasons(v2_config, aligned_value, expected):
    qualifiers = (NumericQualifier("temporal", "2020"),)
    claim = _exact("20", qualifiers=qualifiers)
    passage = _rejected_candidates()
    if aligned_value is not None:
        passage.append(_exact(aligned_value, qualifiers=qualifiers, span=(40, 42)))

    result = compare_facts([claim], passage, v2_config)

    assert result.facts[0].result is expected
    for note in _REJECTION_NOTES:
        assert note in result.facts[0].rationale
    assert "[40, 42) (" not in result.facts[0].rationale
    assert compare_facts([claim], list(reversed(passage)), v2_config) == result
    assert loads(dumps(result), Numeric) == result


def test_invalid_inputs_raise_value_error(v2_config):
    with pytest.raises(ValueError, match="V2Config"):
        compare_facts([], [], None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NumericFact"):
        compare_facts(["not-a-fact"], [], v2_config)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="NumericFact"):
        compare_facts([], ["not-a-fact"], v2_config)  # type: ignore[list-item]


def test_numeric_compare_imports_without_model_dependencies():
    script = """
import json, sys
import src.v2.numeric_compare
forbidden = {"torch", "transformers", "sentence_transformers"}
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
