"""Numeric fact comparison over bound facts for HD-V2-001 §§9.3–9.7.

This module is model-free, deterministic, and uses exact ``Decimal`` arithmetic
for directional interval comparisons and allowlisted unit conversions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext

from ._validation import Span
from .config import V2Config
from .enums import FactResult, NumericState, ReasonCode
from .observations import Numeric, NumericFact, NumericFactResult, NumericInterval


UNIT_CONVERSION_VERSION = "v1"

_CODE_ORDER = {code: index for index, code in enumerate(ReasonCode)}


@dataclass(frozen=True)
class _UnitSpec:
    dimension: str
    canonical: str | None
    to_base: Decimal
    known: bool = True


def _unit_entry(dimension: str, canonical: str, factor: str) -> _UnitSpec:
    return _UnitSpec(dimension=dimension, canonical=canonical, to_base=Decimal(factor))


def _build_unit_allowlist() -> dict[str, _UnitSpec]:
    """Versioned allowlist of exact scale factors and same-unit spellings (§9.6)."""
    table: dict[str, _UnitSpec] = {}

    def add(aliases: tuple[str, ...], spec: _UnitSpec) -> None:
        for alias in aliases:
            table[alias] = spec

    # Length (base: metre, exact international definitions including 1 mi = 1.609344 km)
    add(("mm", "millimeter", "millimeters", "millimetre", "millimetres"), _unit_entry("length", "mm", "0.001"))
    add(("cm", "centimeter", "centimeters", "centimetre", "centimetres"), _unit_entry("length", "cm", "0.01"))
    add(("m", "meter", "meters", "metre", "metres"), _unit_entry("length", "m", "1"))
    add(("km", "kilometer", "kilometers", "kilometre", "kilometres"), _unit_entry("length", "km", "1000"))
    add(("in", "inch", "inches"), _unit_entry("length", "in", "0.0254"))
    add(("ft", "foot", "feet"), _unit_entry("length", "ft", "0.3048"))
    add(("yd", "yard", "yards"), _unit_entry("length", "yd", "0.9144"))
    add(
        ("mi", "mile", "miles", "international mile", "international miles"),
        _unit_entry("length", "mi", "1609.344"),
    )

    # Mass (base: kilogram, exact avoirdupois definitions; bare "pound" omitted as ambiguous)
    add(("mg", "milligram", "milligrams", "milligramme", "milligrammes"), _unit_entry("mass", "mg", "0.000001"))
    add(("g", "gram", "grams", "gramme", "grammes"), _unit_entry("mass", "g", "0.001"))
    add(("kg", "kilogram", "kilograms", "kilogramme", "kilogrammes"), _unit_entry("mass", "kg", "1"))
    add(("oz", "ounce", "ounces"), _unit_entry("mass", "oz", "0.028349523125"))
    add(
        ("lb", "lbs", "avoirdupois pound", "avoirdupois pounds"),
        _unit_entry("mass", "lb", "0.45359237"),
    )

    # Time (base: second; variable calendar durations intentionally excluded)
    add(("ms", "millisecond", "milliseconds"), _unit_entry("time", "ms", "0.001"))
    add(("s", "sec", "secs", "second", "seconds"), _unit_entry("time", "s", "1"))
    add(("min", "mins", "minute", "minutes"), _unit_entry("time", "min", "60"))
    add(("h", "hr", "hrs", "hour", "hours"), _unit_entry("time", "h", "3600"))
    add(("d", "day", "days"), _unit_entry("time", "d", "86400"))

    # Proportions
    add(("%", "percent", "pct", "percentage", "percentages"), _unit_entry("percent", "percent", "1"))

    # Currencies (same-currency normalization only; no cross-currency conversions)
    add(("$", "usd", "dollar", "dollars", "us dollar", "us dollars"), _unit_entry("currency:usd", "usd", "1"))
    add(("€", "eur", "euro", "euros"), _unit_entry("currency:eur", "eur", "1"))
    add(("£", "gbp", "british pound", "british pounds", "pound sterling"), _unit_entry("currency:gbp", "gbp", "1"))

    # Count spelling/plural normalization (each kept in its own distinct dimension)
    for canonical, aliases in (
        ("people", ("person", "persons", "people")),
        ("employees", ("employee", "employees")),
        ("residents", ("resident", "residents")),
        ("participants", ("participant", "participants")),
        ("engineers", ("engineer", "engineers")),
        ("years", ("year", "years", "yr", "yrs")),
    ):
        add(aliases, _unit_entry(f"unit:{canonical}", canonical, "1"))

    return table


_UNIT_ALLOWLIST = _build_unit_allowlist()


def _sort_codes(codes: Sequence[ReasonCode] | set[ReasonCode]) -> tuple[ReasonCode, ...]:
    return tuple(sorted(set(codes), key=_CODE_ORDER.__getitem__))


def _normalize_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def _resolve_unit(unit: str | None) -> _UnitSpec:
    if unit is None:
        return _UnitSpec(dimension="unitless", canonical=None, to_base=Decimal("1"))
    key = _normalize_text(unit)
    spec = _UNIT_ALLOWLIST.get(key)
    if spec is None and key.endswith("."):
        spec = _UNIT_ALLOWLIST.get(key.rstrip("."))
    if spec is not None:
        return spec
    return _UnitSpec(dimension=f"unknown:{key}", canonical=key, to_base=Decimal("1"), known=False)


def _scale_decimal(value: Decimal, factor: Decimal) -> Decimal:
    if factor == 1:
        return value
    precision = max(50, len(value.as_tuple().digits) + len(factor.as_tuple().digits) + 10)
    with localcontext() as ctx:
        ctx.prec = precision
        return value * factor


def _convert_interval(interval: NumericInterval, factor: Decimal) -> NumericInterval:
    if factor == 1:
        return interval
    lower = _scale_decimal(interval.lower, factor) if interval.lower is not None else None
    upper = _scale_decimal(interval.upper, factor) if interval.upper is not None else None
    return NumericInterval(
        lower=lower,
        upper=upper,
        lower_inclusive=interval.lower_inclusive,
        upper_inclusive=interval.upper_inclusive,
        vague=interval.vague,
    )


def _is_subset(inner: NumericInterval, outer: NumericInterval) -> bool:
    """Return True iff every value permitted by ``inner`` is permitted by ``outer``."""
    # Lower end: inner >= outer
    if outer.lower is not None:
        if inner.lower is None:
            return False
        if inner.lower < outer.lower:
            return False
        if inner.lower == outer.lower and inner.lower_inclusive and not outer.lower_inclusive:
            return False
    # Upper end: inner <= outer
    if outer.upper is not None:
        if inner.upper is None:
            return False
        if inner.upper > outer.upper:
            return False
        if inner.upper == outer.upper and inner.upper_inclusive and not outer.upper_inclusive:
            return False
    return True


def _is_disjoint(a: NumericInterval, b: NumericInterval) -> bool:
    """Return True iff ``a`` and ``b`` share no permitted value."""
    if a.upper is not None and b.lower is not None:
        if a.upper < b.lower:
            return True
        if a.upper == b.lower and not (a.upper_inclusive and b.lower_inclusive):
            return True
    if b.upper is not None and a.lower is not None:
        if b.upper < a.lower:
            return True
        if b.upper == a.lower and not (b.upper_inclusive and a.lower_inclusive):
            return True
    return False


def _compare_intervals(claim_q: NumericInterval, passage_q: NumericInterval) -> FactResult:
    if claim_q.vague or passage_q.vague:
        return FactResult.UNRESOLVED
    if _is_subset(passage_q, claim_q):
        return FactResult.MATCH
    if _is_disjoint(passage_q, claim_q):
        return FactResult.MISMATCH
    return FactResult.UNRESOLVED


def _alignment_key(fact: NumericFact) -> tuple[str, str, frozenset[tuple[str, str]]] | None:
    if fact.subject is None or fact.relation is None:
        return None
    qualifiers = frozenset(
        (_normalize_text(q.kind), _normalize_text(q.value)) for q in fact.qualifiers
    )
    return (_normalize_text(fact.subject), _normalize_text(fact.relation), qualifiers)


def _converted_key(fact: NumericFact) -> tuple[str, Decimal | None, Decimal | None, bool, bool, bool]:
    spec = _resolve_unit(fact.unit)
    q = _convert_interval(fact.quantity, spec.to_base)
    return (spec.dimension, q.lower, q.upper, q.lower_inclusive, q.upper_inclusive, q.vague)


def _dedupe_claim_facts(claim_facts: Sequence[NumericFact]) -> list[NumericFact]:
    seen: set[tuple] = set()
    deduped: list[NumericFact] = []
    for fact in claim_facts:
        ak = _alignment_key(fact)
        ck = _converted_key(fact)
        key = (ak, ck) if ak is not None else ("unbound", fact.span, ck)
        if key not in seen:
            seen.add(key)
            deduped.append(fact)
    return deduped


def _find_cycle_nodes(link_map: dict[Span, Span]) -> set[Span]:
    """Return every span participating in a replacement cycle."""
    cycle_nodes: set[Span] = set()
    for start in link_map:
        path: list[Span] = []
        index_by_node: dict[Span, int] = {}
        current: Span | None = start
        while current is not None and current in link_map:
            if current in index_by_node:
                cycle_nodes.update(path[index_by_node[current] :])
                break
            index_by_node[current] = len(path)
            path.append(current)
            current = link_map[current]
    return cycle_nodes


def _resolve_replacements(
    aligned: list[NumericFact],
) -> tuple[list[NumericFact], bool, tuple[Span, ...]]:
    """Withdraw facts explicitly superseded by another aligned same-passage fact."""
    present_spans = {f.span for f in aligned}
    raw_links: dict[Span, Span] = {}
    for fact in sorted(aligned, key=lambda f: f.span):
        if fact.replaces is not None and fact.replaces in present_spans and fact.replaces != fact.span:
            raw_links[fact.span] = fact.replaces

    cycle_nodes = _find_cycle_nodes(raw_links)
    link_map = {
        src: dst
        for src, dst in raw_links.items()
        if src not in cycle_nodes and dst not in cycle_nodes
    }

    superseded = set(link_map.values())
    active = [f for f in aligned if f.span not in superseded]
    if not active:
        return aligned, False, ()
    return active, bool(superseded), tuple(sorted(superseded))


def _resolve_active_passage_facts(
    active: list[NumericFact],
) -> tuple[NumericFact | None, tuple[Span, ...]]:
    """Select one representative fact, or return competing spans when disputed."""
    ordered = sorted(active, key=lambda f: (f.span, f.replaces is None))
    unique_by_value: dict[tuple, NumericFact] = {}
    for fact in ordered:
        ck = _converted_key(fact)
        existing = unique_by_value.get(ck)
        if existing is None or (existing.replaces is None and fact.replaces is not None):
            unique_by_value[ck] = fact

    unique = list(unique_by_value.values())
    if len(unique) == 1:
        return unique[0], ()

    # Allow consistent refinement when one non-vague interval entails every other.
    specs = [_resolve_unit(f.unit) for f in unique]
    if (
        all(s.known for s in specs)
        and len({s.dimension for s in specs}) == 1
        and not any(f.quantity.vague for f in unique)
    ):
        converted = [_convert_interval(f.quantity, s.to_base) for f, s in zip(unique, specs)]
        for idx, candidate in enumerate(converted):
            if all(_is_subset(candidate, other) for j, other in enumerate(converted) if j != idx):
                return unique[idx], ()

    competing_spans = tuple(sorted({f.span for f in unique}))
    if len(competing_spans) >= 2:
        return None, competing_spans
    return None, ()


def _format_spans(spans: Sequence[Span]) -> str:
    return ", ".join(f"[{start}, {end})" for start, end in spans)


def _mismatch_reasons(claim_fact: NumericFact, passage_fact: NumericFact) -> tuple[str, ...]:
    """Name every alignment requirement a non-aligned passage candidate fails (§9.2)."""
    reasons: list[str] = []
    for label, claimed, offered in (
        ("subject", claim_fact.subject, passage_fact.subject),
        ("relationship", claim_fact.relation, passage_fact.relation),
    ):
        if offered is None:
            reasons.append(f"unbound {label}")
        elif claimed is None:
            reasons.append(f"claim {label} is unbound")
        elif _normalize_text(claimed) != _normalize_text(offered):
            reasons.append(f"{label} differs")
    claim_qualifiers, passage_qualifiers = (
        frozenset((_normalize_text(q.kind), _normalize_text(q.value)) for q in f.qualifiers)
        for f in (claim_fact, passage_fact)
    )
    if claim_qualifiers != passage_qualifiers:
        reasons.append("qualifiers differ")
    return tuple(reasons)


def _rejected_note(claim_fact: NumericFact, passage_facts: Sequence[NumericFact]) -> str:
    claim_key = _alignment_key(claim_fact)
    rejected = sorted(
        (f.span, ", ".join(_mismatch_reasons(claim_fact, f)))
        for f in passage_facts
        if claim_key is None or _alignment_key(f) != claim_key
    )
    if not rejected:
        return ""
    entries = "; ".join(f"{_format_spans((span,))} ({reasons})" for span, reasons in rejected)
    return f" Rejected passage candidates: {entries}."


def _compare_one_fact(
    claim_fact: NumericFact,
    aligned_by_key: dict[tuple[str, str, frozenset[tuple[str, str]]], list[NumericFact]],
    rule_id: str,
) -> NumericFactResult:
    ak = _alignment_key(claim_fact)
    if ak is None:
        return NumericFactResult(
            fact=claim_fact,
            result=FactResult.UNRESOLVED,
            rationale="Claim numeric fact lacks a bound subject or relationship.",
            rule_id=rule_id,
            reason_codes=(ReasonCode.NUMERIC_UNRESOLVED,),
        )

    aligned = aligned_by_key.get(ak)
    if not aligned:
        return NumericFactResult(
            fact=claim_fact,
            result=FactResult.UNRESOLVED,
            rationale="No passage fact aligned on subject, relationship and qualifiers.",
            rule_id=rule_id,
            reason_codes=(ReasonCode.NUMERIC_UNRESOLVED,),
        )

    active, replaced, withdrawn_spans = _resolve_replacements(aligned)
    replacement_note = (
        f" Explicit local replacement withdrew span(s) {_format_spans(withdrawn_spans)}."
        if replaced
        else ""
    )

    winner, competing_spans = _resolve_active_passage_facts(active)
    if competing_spans:
        codes = [ReasonCode.COMPETING_VALUES]
        if replaced:
            codes.append(ReasonCode.LOCAL_REPLACEMENT)
        return NumericFactResult(
            fact=claim_fact,
            result=FactResult.UNRESOLVED,
            rationale=(
                f"Passage asserts competing values at spans {_format_spans(competing_spans)} "
                f"for the same fact.{replacement_note}"
            ),
            passage_span=None,
            matched_fact=None,
            rule_id=rule_id,
            reason_codes=_sort_codes(codes),
            competing_spans=competing_spans,
        )

    if winner is None:
        codes = [ReasonCode.NUMERIC_UNRESOLVED]
        if replaced:
            codes.append(ReasonCode.LOCAL_REPLACEMENT)
        return NumericFactResult(
            fact=claim_fact,
            result=FactResult.UNRESOLVED,
            rationale=f"Multiple active passage values could not be resolved.{replacement_note}",
            rule_id=rule_id,
            reason_codes=_sort_codes(codes),
        )

    claim_spec = _resolve_unit(claim_fact.unit)
    pass_spec = _resolve_unit(winner.unit)
    if not claim_spec.known or not pass_spec.known or claim_spec.dimension != pass_spec.dimension:
        codes = [ReasonCode.NUMERIC_UNRESOLVED]
        if replaced:
            codes.append(ReasonCode.LOCAL_REPLACEMENT)
        return NumericFactResult(
            fact=claim_fact,
            result=FactResult.UNRESOLVED,
            rationale=(
                f"Units {claim_fact.unit!r} and {winner.unit!r} are incompatible or lack an "
                f"allowlisted conversion ({UNIT_CONVERSION_VERSION}).{replacement_note}"
            ),
            passage_span=winner.span,
            matched_fact=winner,
            rule_id=rule_id,
            reason_codes=_sort_codes(codes),
        )

    claim_q = _convert_interval(claim_fact.quantity, claim_spec.to_base)
    pass_q = _convert_interval(winner.quantity, pass_spec.to_base)
    outcome = _compare_intervals(claim_q, pass_q)

    codes: list[ReasonCode] = []
    if replaced:
        codes.append(ReasonCode.LOCAL_REPLACEMENT)
    if outcome is FactResult.MATCH:
        rationale = f"Passage interval entails the claim interval.{replacement_note}"
    elif outcome is FactResult.MISMATCH:
        codes.append(ReasonCode.NUMERIC_MISMATCH)
        rationale = f"Passage interval is disjoint from the claim interval.{replacement_note}"
    else:
        codes.append(ReasonCode.NUMERIC_UNRESOLVED)
        if claim_q.vague or pass_q.vague:
            rationale = f"Vague numeric modifier prevents decisive comparison.{replacement_note}"
        else:
            rationale = f"Passage interval neither entails nor refutes the claim interval.{replacement_note}"

    return NumericFactResult(
        fact=claim_fact,
        result=outcome,
        rationale=rationale,
        passage_span=winner.span,
        matched_fact=winner,
        rule_id=rule_id,
        reason_codes=_sort_codes(codes),
    )


def _validate_facts(facts: object, label: str) -> Sequence[NumericFact]:
    if isinstance(facts, (str, bytes)) or not isinstance(facts, Sequence):
        raise ValueError(f"{label} must be a sequence of NumericFact")
    if not all(isinstance(fact, NumericFact) for fact in facts):
        raise ValueError(f"{label} must contain only NumericFact instances")
    return facts


def compare_facts(
    claim_facts: Sequence[NumericFact],
    passage_facts: Sequence[NumericFact],
    config: V2Config,
) -> Numeric:
    """Compare bound claim numeric facts against bound passage numeric facts."""
    if not isinstance(config, V2Config):
        raise ValueError("config must be a V2Config")
    validated_claim = _validate_facts(claim_facts, "claim_facts")
    validated_passage = _validate_facts(passage_facts, "passage_facts")

    deduped_claim = _dedupe_claim_facts(validated_claim)
    if not deduped_claim:
        return Numeric(NumericState.NOT_APPLICABLE, None, (), ())

    rule_id = f"numeric.compare.{config.rule_versions['numeric_comparison']}"
    aligned_by_key: dict[tuple[str, str, frozenset[tuple[str, str]]], list[NumericFact]] = {}
    for fact in validated_passage:
        ak = _alignment_key(fact)
        if ak is not None:
            aligned_by_key.setdefault(ak, []).append(fact)

    compared = (
        (claim_fact, _compare_one_fact(claim_fact, aligned_by_key, rule_id))
        for claim_fact in deduped_claim
    )
    results = tuple(
        replace(result, rationale=result.rationale + _rejected_note(claim_fact, validated_passage))
        for claim_fact, result in compared
    )

    total = len(results)
    matched = sum(1 for r in results if r.result is FactResult.MATCH)
    has_mismatch = any(r.result is FactResult.MISMATCH for r in results)

    if has_mismatch:
        state = NumericState.MISMATCH
    elif matched == total:
        state = NumericState.MATCH
    elif matched > 0:
        state = NumericState.PARTIAL_MATCH
    else:
        state = NumericState.UNRESOLVED

    coverage = matched / total
    reason_codes = _sort_codes(
        [code for result in results for code in result.reason_codes]
    )
    return Numeric(
        state=state,
        coverage=coverage,
        facts=results,
        reason_codes=reason_codes,
    )
