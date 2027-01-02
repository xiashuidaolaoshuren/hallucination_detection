"""Numeric fact extraction and binding over parsed text (HD-V2-001 §§9.2–9.8, 12.4).

Bounded, deterministic, model-free rules (revision ``numeric_extraction: v1``)
over a :class:`ParsedText` produced by :func:`src.v2.parsing.parse_text`.

All character offsets are half-open offsets into the original text.  Scanning
runs on ``parsed.doc.text`` (which has citation labels blanked to spaces at the
same length) so citation numbers and labels never become numeric facts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
import re
from typing import Any

from ._validation import Span
from .config import ConfigError, V2Config
from .numeric_compare import _resolve_unit, _scale_decimal
from .observations import NumericFact, NumericInterval, NumericQualifier
from .parsing import (
    AliasLink,
    Clause,
    ParsedText,
    Role,
    parse_text,
    passage_aliases,
)


NUMERIC_EXTRACTION_VERSION = "v1"

# ---------------------------------------------------------------------------
# Controlled vocabularies & rule tables
# ---------------------------------------------------------------------------

_FOUNDING_VERBS = frozenset({"found", "establish", "incorporate", "co-found", "cofound"})
_YEAR_PREDICATE_MAP: dict[str, str] = {
    "found": "founded",
    "establish": "founded",
    "incorporate": "founded",
    "co-found": "founded",
    "cofound": "founded",
    "expand": "expanded",
    "create": "created",
    "form": "formed",
    "launch": "launched",
    "open": "opened",
    "close": "closed",
    "complete": "completed",
    "finish": "completed",
    "build": "built",
    "construct": "built",
    "begin": "started",
    "start": "started",
    "end": "ended",
    "born": "born",
    "die": "died",
}

_CORRECTION_VERBS = frozenset({"correct", "revise", "update", "amend"})
_CHANGE_VERBS = frozenset(
    {"increase", "decrease", "rise", "fall", "grow", "drop", "jump", "move", "shift", "go", "change"}
)

_HEADCOUNT_VERBS = frozenset({"employ", "have", "retain", "maintain", "keep"})
_GROWTH_VERBS = frozenset({"rise", "grow", "increase"})
_DECLINE_VERBS = frozenset({"fall", "drop", "decrease", "decline"})
_FINANCIAL_METRICS: dict[str, str] = {
    **{
        noun: noun
        for noun in (
            "revenue", "income", "profit", "loss", "turnover", "cost", "expense", "debt",
            "budget", "funding", "investment", "dividend", "salary", "price", "valuation",
        )
    },
    "sale": "sales",
    "sales": "sales",
    "earning": "earnings",
    "earnings": "earnings",
}
_EMPLOYMENT_GENERIC_NOUNS = frozenset(
    {"people", "person", "persons", "employee", "employees", "staff", "workforce", "personnel", "worker", "workers"}
)
_SUBGROUP_CANONICAL: dict[str, str] = {
    "engineer": "engineers",
    "engineers": "engineers",
    "designer": "designers",
    "designers": "designers",
    "developer": "developers",
    "developers": "developers",
    "researcher": "researchers",
    "researchers": "researchers",
    "scientist": "scientists",
    "scientists": "scientists",
    "manager": "managers",
    "managers": "managers",
    "analyst": "analysts",
    "analysts": "analysts",
    "contractor": "contractors",
    "contractors": "contractors",
    "intern": "interns",
    "interns": "interns",
    "teacher": "teachers",
    "teachers": "teachers",
    "doctor": "doctors",
    "doctors": "doctors",
    "nurse": "nurses",
    "nurses": "nurses",
    "lawyer": "lawyers",
    "lawyers": "lawyers",
    "pilot": "pilots",
    "pilots": "pilots",
    "driver": "drivers",
    "drivers": "drivers",
    "accountant": "accountants",
    "accountants": "accountants",
    "technician": "technicians",
    "technicians": "technicians",
    "specialist": "specialists",
    "specialists": "specialists",
    "consultant": "consultants",
    "consultants": "consultants",
    "salesperson": "sales staff",
    "salespeople": "sales staff",
}
_STAFF_MODIFIERS = frozenset(
    {
        "sales",
        "marketing",
        "support",
        "engineering",
        "operations",
        "finance",
        "hr",
        "admin",
        "administrative",
        "clinical",
        "medical",
        "teaching",
        "technical",
        "research",
        "legal",
        "security",
        "design",
        "product",
        "it",
        "qa",
    }
)

_PERMANENCE_MODIFIERS: dict[str, str] = {
    "permanent": "permanent",
    "temporary": "temporary",
    "full-time": "full-time",
    "part-time": "part-time",
    "seasonal": "seasonal",
    "contract": "contract",
    "freelance": "freelance",
}
_PERIOD_MODIFIERS: dict[str, str] = {
    "annual": "annual",
    "annually": "annual",
    "yearly": "annual",
    "quarterly": "quarterly",
    "monthly": "monthly",
    "weekly": "weekly",
    "daily": "daily",
}
_METRIC_MODIFIERS = frozenset({"gross", "net", "operating", "annualized", "adjusted", "diluted", "yoy"})

_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
)

# Unit tables (aligned with numeric_compare._UNIT_ALLOWLIST; ambiguous/compound excluded here).
_AMBIGUOUS_COMPOUND_UNITS = (
    "nautical miles", "nautical mile",
    "us survey miles", "us survey mile",
    "u.s. survey miles", "u.s. survey mile",
    "survey miles", "survey mile",
    "statute miles", "statute mile",
    "metric tons", "metric ton",
    "short tons", "short ton",
    "long tons", "long ton",
    "troy ounces", "troy ounce",
    "troy pounds", "troy pound",
    "fluid ounces", "fluid ounce",
    "imperial gallons", "imperial gallon",
    "us gallons", "us gallon",
)
_AMBIGUOUS_SINGLE_UNITS = frozenset(
    {"pound", "pounds", "ton", "tons", "gallon", "gallons", "stone", "stones"}
)

_COMPOUND_ALLOWED_UNITS: dict[str, str] = {
    "international miles": "international miles",
    "international mile": "international miles",
    "avoirdupois pounds": "avoirdupois pounds",
    "avoirdupois pound": "avoirdupois pounds",
    "british pounds": "gbp",
    "british pound": "gbp",
    "pounds sterling": "gbp",
    "pound sterling": "gbp",
    "us dollars": "usd",
    "us dollar": "usd",
    "u.s. dollars": "usd",
    "u.s. dollar": "usd",
}

_SINGLE_ALLOWED_UNITS: dict[str, str] = {
    # Length
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "in": "in", "inch": "in", "inches": "in",
    "ft": "ft", "foot": "ft", "feet": "ft",
    "yd": "yd", "yard": "yd", "yards": "yd",
    "mi": "mi", "mile": "mi", "miles": "mi",
    # Mass
    "mg": "mg", "milligram": "mg", "milligrams": "mg", "milligramme": "mg", "milligrammes": "mg",
    "g": "g", "gram": "g", "grams": "g", "gramme": "g", "grammes": "g",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg", "kilogramme": "kg", "kilogrammes": "kg",
    "oz": "oz", "ounce": "oz", "ounces": "oz",
    "lb": "lb", "lbs": "lb",
    # Time
    "ms": "ms", "millisecond": "ms", "milliseconds": "ms",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "d": "d", "day": "d", "days": "d",
    # Proportions
    "%": "%", "percent": "%", "pct": "%", "percentage": "%", "percentages": "%",
    # Currencies
    "$": "usd", "usd": "usd", "dollar": "usd", "dollars": "usd",
    "€": "eur", "eur": "eur", "euro": "eur", "euros": "eur",
    "£": "gbp", "gbp": "gbp",
    # Counts (allowed directly)
    "year": "years", "years": "years", "yr": "years", "yrs": "years",
    "participant": "participants", "participants": "participants",
    "resident": "residents", "residents": "residents",
}

_CURRENCY_SYMBOL_MAP = {"$": "usd", "€": "eur", "£": "gbp"}
# Any other "XX$" prefix keeps its own code, so it never equals "usd".
_DOLLAR_PREFIX_MAP = {
    "US": "usd", "HK": "hkd", "C": "cad", "CA": "cad", "CAD": "cad", "NZ": "nzd",
    "AU": "aud", "A": "aud", "S": "sgd", "SG": "sgd", "NT": "twd", "MX": "mxn", "R": "brl",
}
_SCALE_MAP: dict[str, Decimal] = {
    "thousand": Decimal("1000"),
    "million": Decimal("1000000"),
    "billion": Decimal("1000000000"),
}

_ONES: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

# Stopwords that cannot be treated as an unknown trailing unit.
_NON_UNIT_WORDS = frozenset(
    {
        "in", "on", "at", "of", "to", "for", "from", "by", "with", "about", "as",
        "and", "or", "nor", "but", "if", "when", "while", "where", "than", "that",
        "which", "who", "was", "were", "is", "are", "be", "been", "being", "had",
        "have", "has", "did", "do", "does", "will", "would", "may", "might", "can",
        "could", "should", "must", "not", "no", "also", "then", "later", "earlier",
        "correction", "erroneous", "wrong", "incorrect", "actually", "per", "each",
        "every", "the", "a", "an", "this", "these", "those", "it", "they", "their",
        "there", "here", "total", "only", "just", "more", "less", "fewer", "figure",
        "number", "amount", "value", "total", "between", "under", "over", "above",
        "below", "after", "before", "during", "since", "until", "growth", "revenue",
        "sales", "income", "profit", "loss", "distance", "population", "headcount",
        "workforce", "staff", "people", "person", "persons", "employee", "employees",
        "worker", "workers", "personnel",
    }
)

# ---------------------------------------------------------------------------
# Compiled regexes for scanning parsed.doc.text
# ---------------------------------------------------------------------------

_ONES_ALT = "|".join(sorted(_ONES, key=len, reverse=True))
_TENS_ALT = "|".join(sorted(_TENS, key=len, reverse=True))
_HYPH_CARDINAL = rf"(?:{_TENS_ALT})(?:-(?:one|two|three|four|five|six|seven|eight|nine))?"
_UNDER_100 = rf"(?:{_HYPH_CARDINAL}|{_ONES_ALT})"
_ENGLISH_CARDINAL = rf"(?:{_UNDER_100}\s+hundred(?:\s+(?:and\s+)?{_UNDER_100})?|{_UNDER_100})"
_SCALE_RE = r"(?:\s+(?:thousand|million|billion)\b)?"
_CURRENCY_RE = r"(?:(?<![A-Za-z])(?-i:[A-Z]{1,3})\$|[$€£])"

# Matches malformed OR valid comma-grouped numbers, decimals, or English cardinals.
_DIGIT_CORE = r"(?:\d+(?:,\d+)+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
_NUM_ATOM = rf"(?:(?P<sign>[+\-\u2212])?\s*)?(?:(?P<cur>{_CURRENCY_RE})\s*)?(?:(?P<digits>{_DIGIT_CORE})|(?P<words>\b{_ENGLISH_CARDINAL}\b))(?P<scale>{_SCALE_RE})(?P<pct>%)?"
_NUM_ATOM_SIMPLE = rf"(?:[+\-\u2212]\s*)?(?:{_CURRENCY_RE}\s*)?(?:{_DIGIT_CORE}|\b{_ENGLISH_CARDINAL}\b)(?:{_SCALE_RE})(?:%)?"

_VALID_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_CORRECTION_FROM_TO_RE = re.compile(
    rf"\b(?P<verb>corrected|revised|updated|amended)\s+from\s+(?P<old>{_NUM_ATOM_SIMPLE})\s+to\s+(?P<new>{_NUM_ATOM_SIMPLE})",
    re.I,
)
_YEAR_NUM = r"(?:1[5-9]\d{2}|20\d{2}|21\d{2})"
_DATE_PREP = r"in|during|for|by|since|until|before|after|as of"
_PERIOD_PART = r"(?:(?P<part>early|mid|late)(?:\s+|-))"
_DATE_LEAD = rf"(?:\b(?P<prep>{_DATE_PREP})\s+(?:the\s+)?{_PERIOD_PART}?)?"
_QUARTER_RE = re.compile(
    rf"{_DATE_LEAD}(?<![A-Za-z0-9_])(?P<q>Q[1-4]\s+{_YEAR_NUM})\b",
    re.I,
)
_MONTH_ALT = "|".join(_MONTH_NAMES)
_MONTH_YEAR_RE = re.compile(
    rf"\b(?P<prep>{_DATE_PREP})\s+(?:the\s+)?{_PERIOD_PART}?(?P<my>(?:{_MONTH_ALT})\.?\s+{_YEAR_NUM})\b",
    re.I,
)
# "in early 2020" / "in mid-2020": never a plain year, never "-2020".
_MODIFIED_YEAR_RE = re.compile(
    rf"\b(?P<prep>{_DATE_PREP})\s+(?:the\s+)?{_PERIOD_PART}(?P<yr>{_YEAR_NUM})(?!\w)",
    re.I,
)
_YEAR_PREP_RE = re.compile(
    r"\b(?P<prep>in|during|by|since|until|before|after|as of|for)\s+(?P<yr>(?:1[5-9]\d{2}|20\d{2}|21\d{2}))(?!\w)",
    re.I,
)
_ALTERNATIVE_YEAR_RE = re.compile(rf"\s+(?:or|nor)\s+(?P<yr>{_YEAR_NUM})(?!\w)", re.I)
_YEAR_RANGE_RE = re.compile(
    rf"(?<![\w$€£.,])(?:from\s+(?P<f1>{_YEAR_NUM})\s+to\s+(?P<f2>{_YEAR_NUM})"
    rf"|between\s+(?P<b1>{_YEAR_NUM})\s+and\s+(?P<b2>{_YEAR_NUM})"
    rf"|(?P<d1>{_YEAR_NUM})\s*[\u2013\u2014-]\s*(?P<d2>{_YEAR_NUM}))(?![\w%]|[.,]\d)",
    re.I,
)
_YEAR_RANGE_LEAD_RE = re.compile(
    r"\b(?:in|during|over|for|from)\s+(?:the\s+)?(?:(?:years?|period)\s+)?$", re.I
)
# "2019 and 2020", "2019, 2020, and 2021": the list must close with "and".
_COORDINATED_YEARS_RE = re.compile(
    rf"(?:\s*,\s*{_YEAR_NUM}(?!\w))*\s*,?\s+and\s+{_YEAR_NUM}(?![\w%]|[.,]\d)", re.I
)
_DECADE_RE = re.compile(
    rf"{_DATE_LEAD}(?<!\w)(?P<decade>(?:1[5-9]\d|20\d|21\d)0['’]?s)(?!\w)",
    re.I,
)
# Prepositions whose year is a bound rather than the stated point in time.
_DIRECTIONAL_PREPS = frozenset({"by", "until", "before", "since", "after"})
# Prepositions whose year only ever scopes another assertion.
_QUALIFIER_ONLY_PREPS = frozenset({"for", "as of"})
_BETWEEN_RANGE_RE = re.compile(
    rf"\bbetween\s+(?P<lo>{_NUM_ATOM_SIMPLE})\s+and\s+(?P<hi>{_NUM_ATOM_SIMPLE})",
    re.I,
)
_FROM_TO_RANGE_RE = re.compile(
    rf"\bfrom\s+(?P<lo>{_NUM_ATOM_SIMPLE})\s+to\s+(?P<hi>{_NUM_ATOM_SIMPLE})",
    re.I,
)
_BARE_TO_RANGE_RE = re.compile(
    rf"(?<![\w.,])(?P<lo>{_NUM_ATOM_SIMPLE})\s+to\s+(?P<hi>{_NUM_ATOM_SIMPLE})(?![\d_])",
    re.I,
)
# "from 5 to 10" and "revised 5 to 10" state transitions, not closed ranges.
_TRANSITION_LEAD_RE = re.compile(
    r"\b(?:from|revised|corrected|updated|amended)\b[^\d.;]{0,20}$", re.I
)
_DASH_RANGE_RE = re.compile(
    rf"(?<!\w)(?P<lo>{_NUM_ATOM_SIMPLE})\s*[\u2013\u2014-]\s*(?P<hi>{_NUM_ATOM_SIMPLE})(?![\d_])",
    re.I,
)
_VAGUE_QUANT_RE = re.compile(
    r"\b(?P<vq>dozens\s+of|hundreds\s+of|thousands\s+of|millions\s+of|billions\s+of|several|many|numerous)\b",
    re.I,
)
_MODIFIED_NUM_RE = re.compile(
    rf"(?:(?P<mod>"
    rf"at\s+least|no\s+less\s+than|no\s+fewer\s+than|(?:a\s+)?minimum\s+of"
    rf"|at\s+most|no\s+more\s+than|up\s+to|(?:a\s+)?maximum\s+of"
    rf"|more\s+than|greater\s+than|exceeding|exceeds|exceeded|over|above"
    rf"|less\s+than|fewer\s+than|under|below"
    # "CA$5" is a currency, not "ca. $5".
    rf"|approximately|approx\.?|around|about|nearly|roughly|circa|ca(?!\$)\.?"
    rf"|exactly|precisely"
    rf"|>=|\u2265|<=|\u2264|>|<|~|\u2248|="
    # A number may not start inside an identifier such as "B52" or "Q1".
    rf")\s*)?(?!(?<=[A-Za-z0-9_])[A-Za-z0-9_])(?P<num>{_NUM_ATOM_SIMPLE})",
    re.I,
)
_SINGLE_ATOM_RE = re.compile(_NUM_ATOM, re.I)
# "35 people or fewer": the "or"/"and" belongs to the bound, not to a second item.
# "or less than 20" / "and over 10" open a new quantity instead.
_TRAILING_BOUND_RE = re.compile(
    r"[ \t]*\b(?:(?P<upper>or\s+(?:fewer|less|below)|and\s+(?:below|under))"
    r"|(?P<lower>or\s+(?:more|above)|and\s+(?:above|up)))(?![\w-])(?!\s+(?:than\b|to\b|[\d$€£]))",
    re.I,
)

# The marker must open the sentence that ends at the replacing quantity.
_CORRECTION_PREFIX_RE = re.compile(
    r"(?:^|[.!?;]\s*)(?:correction|corrigendum|erratum)\s*:[^.!?;]*$",
    re.I,
)
_REVISED_TO_RE = re.compile(
    r",\s*(?:later\s+|subsequently\s+|then\s+)?(?:revised|corrected|updated|amended)\s+to\s+$",
    re.I,
)
_ERRONEOUS_WITHDRAWAL_RE = re.compile(
    r"(?:erroneous|in\s+error|an\s+error|incorrect|mistaken)\b.*\bactually\b",
    re.I | re.S,
)
_YEAR_STR_RE = re.compile(r"^(?:1[5-9]\d{2}|20\d{2}|21\d{2})$")
_FOUNDING_NOUN_RE = re.compile(r"\b(?:founding|establishment)\s+year\b|\byear\s+(?:of\s+founding|founded|established)\b", re.I)


# ---------------------------------------------------------------------------
# Internal candidate structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ParsedAtom:
    value: Decimal | None
    currency: str | None
    percent: bool
    malformed: bool
    is_year_like: bool
    scale: Decimal | None = None


@dataclass(frozen=True)
class _RawCandidate:
    span: Span
    kind: str  # "exact" | "range" | "bound" | "vague" | "vague_quant" | "malformed" | "reversed_range" | "correction_old" | "correction_new" | "year_prep"
    quantity: NumericInterval
    currency: str | None
    percent: bool
    rule_suffix: str
    value_span: Span  # core numeric span (e.g. "1990" inside "in 1990" or "20" inside "at least 20")
    linked_old_span: Span | None = None
    correction_verb_span: Span | None = None
    prep: str | None = None
    coord_head: Span | None = None  # first year of the "and" list this one belongs to


@dataclass
class _DraftFact:
    span: Span
    value_span: Span
    quantity: NumericInterval
    subject: str | None
    relation: str | None
    unit: str | None
    qualifiers: list[NumericQualifier]
    rule_suffix: str
    replaces: Span | None = None
    clause_id: int | None = None
    sentence_index: int | None = None
    token_indices: tuple[int, ...] = ()
    head_token_index: int | None = None
    disjoined: bool = False
    has_explicit_unit: bool = False
    unit_uncertain: bool = False
    abstain_reason: str | None = None
    linked_old_span: Span | None = None
    is_erroneous_ref: bool = False
    is_fragment: bool = False
    raw_kind: str = "exact"
    is_metric_subject: bool = False


# ---------------------------------------------------------------------------
# Exact Decimal number parsing helpers
# ---------------------------------------------------------------------------


def _parse_english_under_100(text: str) -> int | None:
    t = text.casefold().strip()
    if t in _ONES:
        return _ONES[t]
    if t in _TENS:
        return _TENS[t]
    if "-" in t:
        parts = t.split("-", 1)
        if parts[0] in _TENS and parts[1] in _ONES and 1 <= _ONES[parts[1]] <= 9:
            return _TENS[parts[0]] + _ONES[parts[1]]
    return None


def _parse_english_cardinal(text: str) -> Decimal | None:
    t = " ".join(text.casefold().split())
    if " hundred" in t:
        left, _, right = t.partition(" hundred")
        h = _parse_english_under_100(left)
        if h is None or h == 0:
            return None
        rest = right.strip()
        if rest.startswith("and "):
            rest = rest[4:].strip()
        if not rest:
            return Decimal(h * 100)
        r = _parse_english_under_100(rest)
        if r is None:
            return None
        return Decimal(h * 100 + r)
    val = _parse_english_under_100(t)
    return Decimal(val) if val is not None else None


def _parse_atom(raw: str) -> _ParsedAtom:
    m = _SINGLE_ATOM_RE.fullmatch(raw.strip())
    if not m:
        return _ParsedAtom(None, None, False, True, False)
    sign_str = m.group("sign")
    cur_str = m.group("cur")
    digits = m.group("digits")
    words = m.group("words")
    scale_str = (m.group("scale") or "").strip().casefold()
    pct = bool(m.group("pct"))
    currency = None
    if cur_str:
        prefix = cur_str[:-1]
        currency = (
            _DOLLAR_PREFIX_MAP.get(prefix.upper(), prefix.lower())
            if cur_str.endswith("$") and prefix
            else _CURRENCY_SYMBOL_MAP[cur_str]
        )

    if digits is not None:
        if "," in digits:
            if not _VALID_COMMA_RE.fullmatch(digits):
                return _ParsedAtom(None, currency, pct, True, False)
            clean = digits.replace(",", "")
        else:
            clean = digits
        try:
            value = Decimal(clean)
        except InvalidOperation:
            return _ParsedAtom(None, currency, pct, True, False)
        is_year_like = (
            sign_str is None
            and cur_str is None
            and not scale_str
            and not pct
            and "." not in digits
            and "," not in digits
            and bool(_YEAR_STR_RE.fullmatch(digits))
        )
    elif words is not None:
        value = _parse_english_cardinal(words)
        if value is None:
            return _ParsedAtom(None, currency, pct, True, False)
        is_year_like = False
    else:
        return _ParsedAtom(None, currency, pct, True, False)

    if scale_str:
        value = _scale_decimal(value, _SCALE_MAP[scale_str])
    if sign_str in ("-", "\u2212"):
        # Unary minus would round to the ambient 28-digit context.
        value = value.copy_negate()

    scale = _SCALE_MAP[scale_str] if scale_str else None
    return _ParsedAtom(value, currency, pct, False, is_year_like, scale)


def _modifier_to_interval(mod: str, atom: _ParsedAtom) -> tuple[NumericInterval, str]:
    if atom.malformed or atom.value is None:
        return NumericInterval(None, None, vague=True), "malformed"
    val = atom.value
    key = " ".join(mod.casefold().split())
    if key in ("at least", "no less than", "no fewer than", "minimum of", "a minimum of", ">=", "\u2265"):
        return NumericInterval(val, None, True, False), "lower_inclusive"
    if key in ("at most", "no more than", "up to", "maximum of", "a maximum of", "<=", "\u2264"):
        return NumericInterval(None, val, False, True), "upper_inclusive"
    if key in ("more than", "greater than", "exceeding", "exceeds", "exceeded", "over", "above", ">"):
        return NumericInterval(val, None, False, False), "lower_exclusive"
    if key in ("less than", "fewer than", "under", "below", "<"):
        return NumericInterval(None, val, False, False), "upper_exclusive"
    if key in ("approximately", "approx", "approx.", "around", "about", "nearly", "roughly", "circa", "ca", "ca.", "~", "\u2248"):
        return NumericInterval(val, val, True, True, vague=True), "approximate"
    if key in ("exactly", "precisely", "="):
        return NumericInterval.exact(val), "exact_modified"
    return NumericInterval.exact(val), "exact"


def _make_range_interval(
    lo_raw: str, hi_raw: str, rule_name: str
) -> tuple[NumericInterval, str, str, str | None, bool]:
    lo = _parse_atom(lo_raw)
    hi = _parse_atom(hi_raw)
    currency = lo.currency or hi.currency
    pct = lo.percent or hi.percent
    mixed = lo.currency and hi.currency and lo.currency != hi.currency
    if mixed or lo.malformed or hi.malformed or lo.value is None or hi.value is None:
        return NumericInterval(None, None, vague=True), "malformed", "malformed_range", currency, pct
    low = lo.value
    # "$5-10 million": the trailing scale covers both ends unless that inverts them.
    if lo.scale is None and hi.scale is not None:
        scaled = _scale_decimal(low, hi.scale)
        if scaled <= hi.value:
            low = scaled
    if low > hi.value:
        return NumericInterval(None, None, vague=True), "reversed_range", "reversed_range", currency, pct
    return NumericInterval(low, hi.value, True, True), "range", rule_name, currency, pct


def _overlaps(span: Span, occupied: list[Span]) -> bool:
    s, e = span
    return any(s < oe and os_ < e for os_, oe in occupied)


def _normalized_prep(raw: str) -> str:
    return " ".join(raw.casefold().split())


def _temporal_value(prep: str, value: str) -> str:
    """Keep a direction in the qualifier so "before 2020" never equals "in 2020"."""
    return f"{prep} {value}" if prep in _DIRECTIONAL_PREPS else value


def _year_interval(prep: str, year: Decimal) -> NumericInterval:
    if prep in ("by", "until"):
        return NumericInterval(None, year, False, True)
    if prep == "before":
        return NumericInterval(None, year, False, False)
    if prep == "since":
        return NumericInterval(year, None, True, False)
    if prep == "after":
        return NumericInterval(year, None, False, False)
    return NumericInterval.exact(year)


def _is_prep_object(doc: Any, start: int, prep: str) -> bool:
    """True when the token at ``start`` is the object of ``prep``, not a count."""
    return any(
        t.idx == start and t.dep_ == "pobj" and t.head.lower_ == prep.split()[-1]
        for t in doc
    )


def _trim_span(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end)


# ---------------------------------------------------------------------------
# Stage 1: Longest non-overlapping scan over masked text
# ---------------------------------------------------------------------------


_CHANGE_PAST_FORMS = frozenset(
    {
        "corrected", "revised", "updated", "amended", "changed", "increased",
        "decreased", "declined", "rose", "risen", "fell", "fallen", "grew", "grown",
        "dropped", "jumped", "moved", "shifted", "went",
    }
)
# Forms that double as nouns ("increases from 5 to 10") only count as verbs.
_CHANGE_PRESENT_FORMS = frozenset(
    {
        "rise", "rises", "rising", "fall", "falls", "falling", "grow", "grows",
        "growing", "increase", "increases", "increasing", "decrease", "decreases",
        "decreasing", "decline", "declines", "declining", "drop", "drops", "dropping",
    }
)


def _follows_change_verb(doc: Any, masked: str, start: int) -> bool:
    words = list(re.finditer(r"[A-Za-z]+", masked[max(0, start - 40) : start]))
    if not words:
        return False
    word = words[-1].group(0).casefold()
    if word in _CHANGE_PAST_FORMS:
        return True
    if word not in _CHANGE_PRESENT_FORMS:
        return False
    at = max(0, start - 40) + words[-1].start()
    return any(t.idx == at and t.pos_ in ("VERB", "AUX") for t in doc)


def _year_range_temporal(doc: Any, masked: str, m: re.Match[str]) -> str | None:
    """The temporal value of a year range, or ``None`` when it is a quantity."""
    low, high = (int(y) for y in m.group(*(
        ("f1", "f2") if m.group("f1") else ("b1", "b2") if m.group("b1") else ("d1", "d2")
    )))
    # "from 2000 to 2100 people" counts people.
    if low >= high or _unit_after_span(masked, m.end(), doc)[1] is not None:
        return None
    if m.group("b1"):
        return f"between {low} and {high}"
    if m.group("f1"):
        # "headcount rose from 2019 to 2020" is a change; "rose 5% from ..." is dated.
        before = masked[: m.start()].rstrip()
        if before[-1:].isalpha() and _follows_change_verb(doc, masked, m.start()):
            return None
    elif not _YEAR_RANGE_LEAD_RE.search(masked, 0, m.start()):
        # An undated "2019-2020" is a date only beside another number.
        tokens = _tokens_for_span(doc, m.span())
        sent = tokens[0].sent
        rest = masked[sent.start_char : m.start()] + masked[m.end() : sent.end_char]
        if not re.search(r"\d", rest):
            return None
    return f"from {low} to {high}"


def _scan_candidates(
    doc: Any,
) -> tuple[list[_RawCandidate], list[tuple[Span, str, str]]]:
    """Return ``(quantity_candidates, temporal_spans)`` in text order."""
    masked = doc.text
    occupied: list[Span] = []
    candidates: list[_RawCandidate] = []
    temporals: list[tuple[Span, str, str]] = []  # (span, canonical_value, kind)

    def claim(span: Span) -> None:
        occupied.append(span)

    # 1. Correction "corrected/revised/updated/amended from X to Y" (before ranges).
    for m in _CORRECTION_FROM_TO_RE.finditer(masked):
        full = m.span()
        if _overlaps(full, occupied):
            continue
        old_span = _trim_span(masked, m.start("old"), m.end("old"))
        new_span = _trim_span(masked, m.start("new"), m.end("new"))
        verb_span = m.span("verb")
        old_atom = _parse_atom(masked[old_span[0] : old_span[1]])
        new_atom = _parse_atom(masked[new_span[0] : new_span[1]])
        old_q = (
            NumericInterval(None, None, vague=True)
            if old_atom.malformed or old_atom.value is None
            else NumericInterval.exact(old_atom.value)
        )
        new_q = (
            NumericInterval(None, None, vague=True)
            if new_atom.malformed or new_atom.value is None
            else NumericInterval.exact(new_atom.value)
        )
        candidates.append(
            _RawCandidate(
                span=old_span,
                kind="correction_old",
                quantity=old_q,
                currency=old_atom.currency,
                percent=old_atom.percent,
                rule_suffix="correction_from_to_old",
                value_span=old_span,
                correction_verb_span=verb_span,
            )
        )
        candidates.append(
            _RawCandidate(
                span=new_span,
                kind="correction_new",
                quantity=new_q,
                currency=new_atom.currency,
                percent=new_atom.percent,
                rule_suffix="correction_from_to_new",
                value_span=new_span,
                linked_old_span=old_span,
                correction_verb_span=verb_span,
            )
        )
        claim(full)

    # 2. Quarters, month+year, modified years and decades (always temporal qualifiers).
    for pattern, group in (
        (_QUARTER_RE, "q"),
        (_MONTH_YEAR_RE, "my"),
        (_MODIFIED_YEAR_RE, "yr"),
        (_DECADE_RE, "decade"),
    ):
        for m in pattern.finditer(masked):
            full = m.span()
            if _overlaps(full, occupied):
                continue
            value = " ".join(m.group(group).split()).casefold()
            if m.group("part"):
                value = f"{m.group('part').casefold()} {value}"
            if m.group("prep"):
                value = _temporal_value(_normalized_prep(m.group("prep")), value)
            temporals.append((m.span(group), value, "temporal"))
            claim(full)

    # Year ranges date another assertion; they are not quantities.
    for m in _YEAR_RANGE_RE.finditer(masked):
        if _overlaps(m.span(), occupied):
            continue
        value = _year_range_temporal(doc, masked, m)
        if value is not None:
            temporals.append((m.span(), value, "temporal"))
            claim(m.span())

    # 3. Ranges (between X and Y, from X to Y, X–Y / X-Y).
    for m in _BETWEEN_RANGE_RE.finditer(masked):
        full = _trim_span(masked, m.start(), m.end())
        if _overlaps(full, occupied):
            continue
        q, kind, rule, cur, pct = _make_range_interval(m.group("lo"), m.group("hi"), "range_between")
        candidates.append(_RawCandidate(full, kind, q, cur, pct, rule, full))
        claim(full)

    for m in _FROM_TO_RANGE_RE.finditer(masked):
        full = _trim_span(masked, m.start(), m.end())
        if _overlaps(full, occupied):
            continue
        # Do not treat change/correction "from X to Y" as a range.
        if _follows_change_verb(doc, masked, full[0]):
            # Let individual numbers be handled below (not as a range).
            continue
        q, kind, rule, cur, pct = _make_range_interval(m.group("lo"), m.group("hi"), "range_from_to")
        candidates.append(_RawCandidate(full, kind, q, cur, pct, rule, full))
        claim(full)

    for m in _BARE_TO_RANGE_RE.finditer(masked):
        full = _trim_span(masked, m.start(), m.end())
        if _overlaps(full, occupied) or _TRANSITION_LEAD_RE.search(masked, 0, full[0]):
            continue
        lo, hi = _parse_atom(m.group("lo")), _parse_atom(m.group("hi"))
        # "in 2020 to 35" is not a range, nor is "5% to $10 million".
        if lo.is_year_like or (lo.percent and not hi.percent):
            continue
        q, kind, rule, cur, pct = _make_range_interval(m.group("lo"), m.group("hi"), "range_to")
        candidates.append(_RawCandidate(full, kind, q, cur, pct, rule, full))
        claim(full)

    for m in _DASH_RANGE_RE.finditer(masked):
        full = _trim_span(masked, m.start(), m.end())
        if _overlaps(full, occupied):
            continue
        # Avoid consuming hyphenated English cardinals like "twenty-one".
        if re.fullmatch(rf"{_HYPH_CARDINAL}", masked[full[0] : full[1]], re.I):
            continue
        # Avoid consuming negative sign after whitespace/verb as range: check lo is valid.
        lo_raw = m.group("lo")
        hi_raw = m.group("hi")
        q, kind, rule, cur, pct = _make_range_interval(lo_raw, hi_raw, "range_dash")
        candidates.append(_RawCandidate(full, kind, q, cur, pct, rule, full))
        claim(full)

    # 4. Prepositional years (may become primary year OR temporal qualifier in Stage 2).
    for m in _YEAR_PREP_RE.finditer(masked):
        yr_span = m.span("yr")
        prep = _normalized_prep(m.group("prep"))
        if _overlaps(yr_span, occupied) or not _is_prep_object(doc, yr_span[0], prep):
            continue
        atom = _parse_atom(masked[yr_span[0] : yr_span[1]])
        assert atom.value is not None
        candidates.append(
            _RawCandidate(
                span=yr_span,
                kind="year_prep",
                prep=prep,
                quantity=_year_interval(prep, atom.value),
                currency=None,
                percent=False,
                rule_suffix="year_prep",
                value_span=yr_span,
            )
        )
        claim(yr_span)
        listed = _COORDINATED_YEARS_RE.match(masked, yr_span[1])
        years = (
            [y.span() for y in re.compile(_YEAR_NUM).finditer(masked, *listed.span())]
            if listed
            else []
        )
        # A year-like count carries its own unit or date ("and 2000 in 2021").
        if years and not any(
            _overlaps(y, occupied)
            or _unit_after_span(masked, y[1], doc)[1] is not None
            or _YEAR_PREP_RE.match(masked[y[1] :].lstrip())
            for y in years
        ):
            for span in years:
                year = _parse_atom(masked[span[0] : span[1]]).value
                candidates.append(
                    _RawCandidate(
                        span=span,
                        kind="year_prep",
                        prep=prep,
                        quantity=_year_interval(prep, year),
                        currency=None,
                        percent=False,
                        rule_suffix="year_prep",
                        value_span=span,
                        coord_head=yr_span,
                    )
                )
                claim(span)
        alternative = _ALTERNATIVE_YEAR_RE.match(masked, yr_span[1])
        if alternative is None:
            continue
        alt_span = alternative.span("yr")
        if _overlaps(alt_span, occupied) or not any(
            t.idx == alt_span[0] and t.dep_ == "conj" and t.head.idx == yr_span[0]
            for t in doc
        ):
            continue
        alt_year = _parse_atom(masked[alt_span[0] : alt_span[1]]).value
        candidates.append(
            _RawCandidate(
                span=alt_span,
                kind="year_prep",
                prep=prep,
                quantity=_year_interval(prep, alt_year),
                currency=None,
                percent=False,
                rule_suffix="year_prep",
                value_span=alt_span,
            )
        )
        claim(alt_span)

    # 5. Vague non-numeric quantifiers (several, many, dozens of, ...).
    for m in _VAGUE_QUANT_RE.finditer(masked):
        full = m.span("vq")
        if _overlaps(full, occupied):
            continue
        candidates.append(
            _RawCandidate(
                span=full,
                kind="vague_quant",
                quantity=NumericInterval(None, None, vague=True),
                currency=None,
                percent=False,
                rule_suffix="vague_quantifier",
                value_span=full,
            )
        )
        claim(full)

    # 6. Single quantities with optional bound / vague modifier.
    for m in _MODIFIED_NUM_RE.finditer(masked):
        num_span = _trim_span(masked, m.start("num"), m.end("num"))
        if _overlaps(num_span, occupied):
            continue
        # Guard: if the number is immediately followed by word chars, skip.
        mod_raw = m.group("mod") or ""
        mod_span = _trim_span(masked, m.start("mod"), m.end("mod")) if mod_raw else num_span
        full_span = _trim_span(masked, mod_span[0], num_span[1]) if mod_raw else num_span
        # Make sure modifier doesn't overlap an already-claimed span.
        if mod_raw and _overlaps((mod_span[0], mod_span[1]), occupied):
            mod_raw = ""
            full_span = num_span
        atom = _parse_atom(masked[num_span[0] : num_span[1]])
        # If there's a leading minus/U+2212 sign just before num_span, it's already inside _NUM_ATOM_SIMPLE.
        if mod_raw:
            interval, rule = _modifier_to_interval(mod_raw, atom)
            kind = "malformed" if atom.malformed else ("vague" if interval.vague else "bound")
        else:
            if atom.malformed or atom.value is None:
                interval, rule, kind = NumericInterval(None, None, vague=True), "malformed", "malformed"
            else:
                interval, rule, kind = NumericInterval.exact(atom.value), "exact", "exact"
        candidates.append(
            _RawCandidate(
                span=full_span,
                kind=kind,
                quantity=interval,
                currency=atom.currency,
                percent=atom.percent,
                rule_suffix=rule,
                value_span=num_span,
            )
        )
        claim(full_span)

    candidates.sort(key=lambda c: (c.span[0], c.span[1]))
    temporals.sort(key=lambda t: (t[0][0], t[0][1]))
    return candidates, temporals


# ---------------------------------------------------------------------------
# Stage 2: Token & clause mapping
# ---------------------------------------------------------------------------


def _tokens_for_span(doc: Any, span: Span) -> list[Any]:
    s, e = span
    return [t for t in doc if t.idx < e and t.idx + len(t) > s]


def _owner_clause(clauses: tuple[Clause, ...], token_indices: list[int]) -> Clause | None:
    if not token_indices:
        return None
    idx_set = set(token_indices)
    # Match strictly against clause.token_indices (NOT clause.span alone).
    for clause in clauses:
        if any(i in idx_set for i in clause.token_indices):
            return clause
    return None


def _unit_after_span(
    masked: str, end: int, doc: Any | None = None
) -> tuple[str | None, str | None, str | None, Span | None, list[NumericQualifier], bool]:
    """Inspect words immediately after a quantity span.

    Returns ``(canonical_unit, domain_kind, raw_unit_or_subgroup, unit_span, extra_qualifiers, uncertain)``.
    ``domain_kind`` is one of: ``employment``, ``employment_subgroup``, ``participant``,
    ``resident``, ``distance``, ``growth``, ``currency``, ``percent``, ``measurement``,
    ``year_duration``, ``unknown``, or ``None``.
    """
    tail = masked[end : end + 64]
    # Skip leading horizontal spaces only.
    ws_match = re.match(r"^[ \t]*", tail)
    offset = ws_match.end() if ws_match else 0
    rest = tail[offset:]
    if not rest:
        return None, None, None, None, [], False

    # Check if masked text already had "%" right at end (inside span).
    if masked[max(0, end - 1) : end] == "%":
        after_pct = re.match(r"^[ \t]*(growth|increase|decrease)\b", tail, re.I)
        if after_pct:
            return "%", "growth", after_pct.group(1).casefold(), (end - 1, end), [], False
        return "%", "percent", "%", (end - 1, end), [], False

    # Scan up to 4 words immediately following.
    word_matches = list(re.finditer(r"[A-Za-z][A-Za-z.'-]*", rest))
    if not word_matches:
        return None, None, None, None, [], False
    # Stop if there is punctuation (other than space) before the first word.
    if word_matches[0].start() > 0:
        return None, None, None, None, [], False
    # Letters glued to the number are a unit only when unambiguous ("5km"), never
    # a single letter ("1980s", "$5m"); anything else abstains.
    if offset == 0:
        glued = word_matches[0].group(0).rstrip(".")
        if len(glued) < 2 or glued.casefold() not in _SINGLE_ALLOWED_UNITS:
            return glued.casefold(), "unknown", glued, (end, end + len(glued)), [], True

    qualifiers: list[NumericQualifier] = []
    idx = 0
    # Consume leading permanence / period / metric modifiers between number and noun.
    while idx < len(word_matches):
        w_m = word_matches[idx]
        if idx > 0:
            gap = rest[word_matches[idx - 1].end() : w_m.start()]
            if not re.fullmatch(r"[ \t]+", gap):
                break
        w_low = w_m.group(0).casefold().rstrip(".")
        w_span = (end + offset + w_m.start(), end + offset + w_m.end())
        if w_low in _PERMANENCE_MODIFIERS:
            qualifiers.append(NumericQualifier("permanence", _PERMANENCE_MODIFIERS[w_low], w_span))
            idx += 1
            continue
        if w_low in _PERIOD_MODIFIERS:
            qualifiers.append(NumericQualifier("period", _PERIOD_MODIFIERS[w_low], w_span))
            idx += 1
            continue
        if w_low in _METRIC_MODIFIERS:
            qualifiers.append(NumericQualifier("metric", w_low, w_span))
            idx += 1
            continue
        break

    if idx >= len(word_matches):
        return None, None, None, None, qualifiers, False
    if idx > 0:
        gap = rest[word_matches[idx - 1].end() : word_matches[idx].start()]
        if not re.fullmatch(r"[ \t]+", gap):
            return None, None, None, None, qualifiers, False

    def phrase_of(count: int) -> tuple[str, Span] | None:
        if idx + count > len(word_matches):
            return None
        parts = []
        for k in range(count):
            cur = word_matches[idx + k]
            if k > 0:
                gap = rest[word_matches[idx + k - 1].end() : cur.start()]
                if not re.fullmatch(r"[ \t]+", gap):
                    return None
            word_txt = cur.group(0).rstrip(".") if k == count - 1 else cur.group(0)
            parts.append(word_txt.casefold())
        s = end + offset + word_matches[idx].start()
        last_txt = word_matches[idx + count - 1].group(0)
        e = end + offset + word_matches[idx + count - 1].start() + len(last_txt.rstrip("."))
        return " ".join(parts), (s, e)

    # 1. Check ambiguous compound units (e.g. "us survey miles", "nautical miles").
    for n in (3, 2):
        ph = phrase_of(n)
        if ph and ph[0] in _AMBIGUOUS_COMPOUND_UNITS:
            return ph[0], "ambiguous", ph[0], ph[1], qualifiers, True

    # 2. Check allowed compound units (e.g. "international miles", "british pounds").
    for n in (2,):
        ph = phrase_of(n)
        if ph and ph[0] in _COMPOUND_ALLOWED_UNITS:
            canon = _COMPOUND_ALLOWED_UNITS[ph[0]]
            dk = "distance" if canon == "international miles" else ("currency" if canon in ("usd", "eur", "gbp") else "measurement")
            return canon, dk, ph[0], ph[1], qualifiers, False

    # 3. Check "<modifier> staff/employees/workers/people" (e.g. "sales staff").
    ph2 = phrase_of(2)
    if ph2:
        w1, w2 = ph2[0].split(" ", 1)
        if w1 in _STAFF_MODIFIERS and w2 in _EMPLOYMENT_GENERIC_NOUNS:
            subgroup_str = f"{w1} {w2}"
            if w2 in ("employee", "employees"):
                subgroup_str = f"{w1} employees"
            elif w2 in ("worker", "workers"):
                subgroup_str = f"{w1} workers"
            elif w2 in ("person", "persons", "people"):
                subgroup_str = f"{w1} people"
            else:
                subgroup_str = f"{w1} staff"
            qualifiers.append(NumericQualifier("subgroup", subgroup_str, ph2[1]))
            return "people", "employment_subgroup", subgroup_str, ph2[1], qualifiers, False

    # 4. Single word unit check.
    w0_m = word_matches[idx]
    w0_clean = w0_m.group(0).rstrip(".")
    w0 = w0_clean.casefold()
    w0_span = (end + offset + w0_m.start(), end + offset + w0_m.start() + len(w0_clean))

    if w0 in _AMBIGUOUS_SINGLE_UNITS:
        return w0, "ambiguous", w0, w0_span, qualifiers, True

    if w0 in _SUBGROUP_CANONICAL:
        sg = _SUBGROUP_CANONICAL[w0]
        qualifiers.append(NumericQualifier("subgroup", sg, w0_span))
        return "people", "employment_subgroup", sg, w0_span, qualifiers, False

    if w0 in _EMPLOYMENT_GENERIC_NOUNS:
        raw_noun = "employee" if w0 in ("employee", "employees") else ("people" if w0 in ("people", "person", "persons") else w0)
        return "people", "employment", raw_noun, w0_span, qualifiers, False

    if w0 in _SINGLE_ALLOWED_UNITS:
        # Never mistake the preposition "in" (e.g. "35 in 2020", "$1.5 million in 2020") for inches.
        if w0 == "in":
            after_in = rest[w0_m.end() :]
            toks_in = _tokens_for_span(doc, w0_span) if doc is not None else []
            if (toks_in and (toks_in[0].pos_ == "ADP" or toks_in[0].dep_ == "prep")) or re.match(
                r"^[ \t]+(?:\d|Q[1-4]\b|[A-Z]|the\b|a\b|an\b|this\b|that\b)", after_in
            ):
                return None, None, None, None, qualifiers, False
        canon = _SINGLE_ALLOWED_UNITS[w0]
        if canon in ("mm", "cm", "m", "km", "in", "ft", "yd", "mi"):
            dk = "distance"
        elif canon in ("usd", "eur", "gbp"):
            dk = "currency"
        elif canon == "%":
            dk = "percent"
            if idx + 1 < len(word_matches):
                gap = rest[w0_m.end() : word_matches[idx + 1].start()]
                if re.fullmatch(r"[ \t]+", gap) and word_matches[idx + 1].group(0).casefold() in ("growth", "increase", "decrease"):
                    dk = "growth"
        elif canon == "participants":
            dk = "participant"
        elif canon == "residents":
            dk = "resident"
        elif canon == "years":
            dk = "year_duration"
        else:
            dk = "measurement"
        return canon, dk, canon, w0_span, qualifiers, False

    if w0 in ("growth", "increase", "decrease"):
        return None, "growth", w0, w0_span, qualifiers, False

    # Unknown trailing word that is not a stopword -> potential unknown unit.
    if w0 not in _NON_UNIT_WORDS and w0.isalpha():
        return w0, "unknown", w0, w0_span, qualifiers, True

    return None, None, None, None, qualifiers, False


def _clause_subject(
    clause: Clause | None,
    doc: Any,
    relation_hint: str | None,
) -> tuple[str | None, bool, str | None]:
    """Return ``(subject_key, is_metric_subject, abstain_reason)`` for a clause."""
    if clause is None:
        return None, False, "no_clause"

    # Non-asserted factuality or negation cues abstain.
    if clause.factuality in ("hypothetical", "modal"):
        return None, False, "non_asserted"
    if any(cue.kind == "negation" for cue in clause.cues):
        return None, False, "negated"

    # Filter out /alias placeholders; check primary roles.
    roles = [r for r in clause.roles if not r.slot.endswith("/alias")]

    # Founding verbs: passive patient OR active object (patient) is the founded entity.
    if clause.lemma in _FOUNDING_VERBS:
        patients = [r for r in roles if r.slot == "patient"]
        if len(patients) == 1:
            r = patients[0]
            if r.kind == "pronoun":
                return None, False, "pronoun_subject"
            if r.ambiguity is not None:
                return None, False, "ambiguous_subject"
            if r.kind == "named":
                return r.key, False, None
        elif len(patients) > 1:
            named_p = [r for r in patients if r.kind == "named"]
            if len(named_p) == 1 and named_p[0].ambiguity is None:
                return named_p[0].key, False, None
            if len(named_p) > 1:
                return None, False, "multiple_subjects"

    # Check agent / patient / subject slots.
    if clause.lemma in _YEAR_PREDICATE_MAP:
        for slot in ("patient", "agent", "subject"):
            slot_roles = [r for r in roles if r.slot == slot and r.kind != "common" and not r.attachment]
            if len(slot_roles) == 1:
                r = slot_roles[0]
                if r.kind == "pronoun":
                    return None, False, "pronoun_subject"
                if r.ambiguity is not None:
                    return None, False, "ambiguous_subject"
                return r.key, False, None
            if len(slot_roles) > 1:
                return None, False, "ambiguous_subject"

    # General agent/subject slots.
    direct_subjects = [
        r for r in roles if r.slot in ("agent", "subject") and not r.attachment
    ]
    named_subj = [r for r in direct_subjects if r.kind == "named"]
    pron_subj = [r for r in direct_subjects if r.kind == "pronoun"]
    common_subj = [r for r in direct_subjects if r.kind == "common"]

    if any(r.ambiguity is not None for r in direct_subjects):
        return None, False, "ambiguous_subject"

    if len(named_subj) > 1:
        return None, False, "multiple_subjects"
    if len(named_subj) == 1:
        return named_subj[0].key, False, None

    # Possessor of a common subject (e.g. "Vale's founding year", "Vale's revenue").
    poss_named = [
        r for r in roles if r.slot in ("agent", "subject", "patient") and r.kind == "named" and r.attachment
    ]
    if len(poss_named) == 1 and poss_named[0].ambiguity is None:
        # Make sure the attachment is a metric/year/headcount noun, not a location prep.
        if not any(a.startswith("prep:") for a in poss_named[0].attachment):
            return poss_named[0].key, False, None

    if pron_subj:
        return None, False, "pronoun_subject"

    # Metric common-noun subject ("Revenue rose 10%", "Sales rose 10%", "The distance was 5 miles").
    if len(common_subj) == 1:
        key = common_subj[0].key
        if key in ("revenue", "sales", "sale", "income", "profit", "distance", "population"):
            canonical_metric = "sales" if key == "sale" else key
            if canonical_metric == "distance":
                return "distance", True, None
            return f"metric:{canonical_metric}", True, None

    # Check if clause has a passive patient that is a metric/named entity.
    patients = [r for r in roles if r.slot == "patient" and not r.attachment]
    named_pat = [r for r in patients if r.kind == "named"]
    if len(named_pat) == 1 and named_pat[0].ambiguity is None:
        return named_pat[0].key, False, None

    return None, False, "no_subject"


def _has_intervening_disjunction(doc: Any, span_a: Span, span_b: Span) -> bool:
    """Return True if an ``or``/``nor`` token lies strictly between two spans."""
    for tok in doc:
        if span_a[1] <= tok.idx and tok.idx + len(tok) <= span_b[0]:
            if tok.lower_ in ("or", "nor"):
                return True
    return False


def _has_intervening_conjunction(doc: Any, span_a: Span, span_b: Span) -> bool:
    """Return True if an ``and`` token lies strictly between two spans."""
    for tok in doc:
        if span_a[1] <= tok.idx and tok.idx + len(tok) <= span_b[0]:
            if tok.lower_ == "and":
                return True
    return False


def _extract_location_qualifiers(doc: Any, masked: str) -> list[tuple[Span, str, int]]:
    """Return ``(span, location_key, head_token_index)`` for ``in <PROPN>`` qualifiers."""
    found: list[tuple[Span, str, int]] = []
    for tok in doc:
        if tok.lower_ != "in" or tok.dep_ != "prep":
            continue
        pobjs = [c for c in tok.children if c.dep_ == "pobj" and c.pos_ == "PROPN"]
        if len(pobjs) != 1:
            continue
        pobj = pobjs[0]
        # Exclude quarters like "in Q1 2021".
        if re.fullmatch(r"Q[1-4]", pobj.text, re.I):
            continue
        # Gather contiguous compound PROPN tokens.
        parts = [c for c in pobj.subtree if c.pos_ == "PROPN"]
        parts.sort(key=lambda t: t.i)
        # "in Oslo Vale employed": the parser can fold the following clause's
        # subject into the place name when that verb is left without one.
        verb = tok.head
        if verb.pos_ == "VERB" and not any(c.dep_.startswith("nsubj") for c in verb.children):
            subjects = {t.lower_ for t in doc if t.dep_.startswith("nsubj")}
            while len(parts) > 1 and parts[-1].lower_ in subjects and parts[-1].i < verb.i:
                parts.pop()
        s = parts[0].idx
        e = parts[-1].idx + len(parts[-1])
        val = " ".join(t.text for t in parts).casefold()
        found.append(((s, e), val, tok.head.i))
    return found


def _unit_compatible(unit_a: str | None, unit_b: str | None) -> bool:
    """Guard replacement links so incompatible units never supersede each other."""
    spec_a, spec_b = _resolve_unit(unit_a), _resolve_unit(unit_b)
    return spec_a.known and spec_b.known and spec_a.dimension == spec_b.dimension


def _is_primary_year(
    cand: _RawCandidate,
    clause: Clause | None,
    has_other_primary_in_clause: bool,
    masked: str,
) -> bool:
    """Decide whether a ``in <YEAR>`` candidate is a primary fact or temporal qualifier."""
    if cand.kind != "year_prep" or cand.prep in _QUALIFIER_ONLY_PREPS:
        return False
    if clause is None:
        return False
    if clause.lemma in _YEAR_PREDICATE_MAP and not has_other_primary_in_clause:
        return True
    # Check if clause explicitly is a founding/year assertion in passive or fragment.
    if clause.lemma in _CORRECTION_VERBS and not has_other_primary_in_clause:
        return True
    # Explicit "actually founded in 1985" where clause is found/establish.
    return False


def _detect_change_role(masked: str, clause: Clause, span: Span) -> str | None:
    """The stated level a ``from``/``to`` quantity names, as opposed to a change."""
    prefix = masked[max(clause.span[0], span[0] - 16) : span[0]]
    if re.search(r"\bfrom\s*$", prefix, re.I):
        return "start_level"
    if re.search(r"\bto\s*$", prefix, re.I):
        return "level"
    return None


def _clause_metric(
    clause: Clause | None, masked: str, span: Span, is_metric_subject: bool
) -> tuple[str | None, bool]:
    """Return ``(metric, ambiguous)`` naming what a change or level measures.

    A metric subject already carries the metric in the fact's subject key.
    """
    if clause is None or is_metric_subject:
        return None, False
    text = masked[slice(*clause.span)]
    found = set()
    for word in re.findall(r"[A-Za-z]+", text):
        low = word.casefold()
        for form in (low, low[:-1] if low.endswith("s") else low):
            if form == "margin":
                found.add(form)
                break
            if form in _FINANCIAL_METRICS:
                found.add(_FINANCIAL_METRICS[form])
                break
    if not found:
        common = {
            r.key
            for r in clause.roles
            if r.kind == "common" and r.slot in ("agent", "subject")
        }
        if len(common) == 1:
            found = common
    if len(found) > 1:
        return None, True
    return (found.pop() if found else None), False


def _trailing_bound(
    masked: str, end: int, value_span: Span, candidates: list[_RawCandidate]
) -> tuple[int, bool] | None:
    """Return ``(end, is_upper)`` of a bound phrase stated right after ``end``."""
    m = _TRAILING_BOUND_RE.match(masked, end)
    if m is None:
        return None
    if any(c.value_span != value_span and _overlaps(c.span, [(end, m.end())]) for c in candidates):
        return None
    return m.end(), m.group("upper") is not None


def _resolve_relation(
    clause: Clause | None,
    domain_kind: str | None,
    raw_noun: str | None,
    currency: str | None,
    pct: bool,
    cand_kind: str,
    masked: str,
    span: Span,
    is_fragment: bool,
    is_metric_subject: bool,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(relation, unit, abstain_reason)``."""
    lemma = clause.lemma if clause else ""

    def of_metric(suffix: str, unit: str | None) -> tuple[str | None, str | None, str | None]:
        metric, ambiguous = _clause_metric(clause, masked, span, is_metric_subject)
        if ambiguous:
            return None, unit, "ambiguous_metric"
        return (f"{metric}:{suffix}" if metric else suffix), unit, None

    def preserving(relation: str, stative: tuple[str, ...]) -> str:
        return relation if is_fragment or lemma in ("", *stative) else f"{relation}:{lemma}"

    # Founding / year predicates.
    if cand_kind == "year_prep" and lemma in _YEAR_PREDICATE_MAP:
        return _YEAR_PREDICATE_MAP[lemma], None, None

    # Correction "from X to Y" on founding year.
    if cand_kind in ("correction_old", "correction_new"):
        if clause is not None:
            clause_text = masked[slice(*clause.span)]
            if _FOUNDING_NOUN_RE.search(clause_text):
                return "founded", None, None

    # Employment verbs or explicit employment nouns.  The predicate is preserved
    # outside the listed equivalents: firing 20 is not employing 20.
    headcount = is_fragment or not lemma or lemma in _HEADCOUNT_VERBS
    if domain_kind in ("employment", "employment_subgroup"):
        return ("employee_headcount" if headcount else f"employment:{lemma}"), "people", None

    # "Vale had a workforce of 20" / "Vale had a staff of 20"
    if lemma in _HEADCOUNT_VERBS and currency is None and domain_kind != "currency":
        clause_text = masked[slice(*clause.span)].casefold()
        if re.search(r"\b(?:workforce|staff|personnel|headcount)\s+of\b", clause_text):
            return "employee_headcount", "people", None

    # Growth and decline are opposite relations.
    if lemma in _GROWTH_VERBS or lemma in _DECLINE_VERBS:
        role = _detect_change_role(masked, clause, span)
        if role is not None:
            # "rose to 10%" is a level, not a delta/growth rate!
            level_unit = "%" if pct else (currency or raw_noun)
            return of_metric(role, _COMPOUND_ALLOWED_UNITS.get(level_unit, level_unit))
        direction = "growth" if lemma in _GROWTH_VERBS else "decline"
        if pct or domain_kind in ("percent", "growth"):
            return of_metric(direction, "%")
        if domain_kind in ("currency", "measurement") or currency is not None:
            delta_unit = currency or raw_noun
            return of_metric(direction, _COMPOUND_ALLOWED_UNITS.get(delta_unit, delta_unit))

    if domain_kind == "growth":
        direction = "decline" if raw_noun == "decrease" else "growth"
        return of_metric(direction, "%" if pct or raw_noun != "growth" else None)

    if domain_kind == "participant":
        return preserving("participants", ("have", "include", "be")), "participants", None

    if domain_kind == "resident":
        return preserving("population", ("have", "be")), "residents", None

    if domain_kind == "distance":
        stated = is_fragment or lemma in ("", "be", "measure", "span")
        return ("distance" if stated else f"distance:{lemma}"), raw_noun, None

    if domain_kind == "currency" or currency is not None:
        unit = currency or raw_noun
        if unit in _COMPOUND_ALLOWED_UNITS:
            unit = _COMPOUND_ALLOWED_UNITS[unit]
        metrics = {
            _FINANCIAL_METRICS[r.key]
            for r in (clause.roles if clause else ())
            if r.kind == "common" and r.key in _FINANCIAL_METRICS
        }
        if len(metrics) > 1:
            return None, unit, "ambiguous_metric"
        if metrics:
            return metrics.pop(), unit, None
        if lemma in ("earn", "generate"):
            return "revenue", unit, None
        if lemma == "sell":
            return "sales", unit, None
        if is_fragment or not lemma:
            return "amount", unit, None
        return f"currency:{lemma}", unit, None

    if domain_kind == "percent" or pct:
        if clause is not None:
            clause_text = masked[slice(*clause.span)].casefold()
            if re.search(r"\b(?:growth|increase)\s+of\b", clause_text):
                return of_metric("growth", "%")
            if re.search(r"\b(?:decrease|decline)\s+of\b", clause_text):
                return of_metric("decline", "%")
        return preserving("percent", ("be",)), "%", None

    if domain_kind == "measurement":
        return preserving("measurement", ("be", "measure")), raw_noun, None

    if domain_kind == "year_duration":
        return preserving("duration", ("be", "last", "span")), "years", None

    if is_fragment and raw_noun:
        return raw_noun, raw_noun, None

    return None, None, "no_relation"


def _fragment_subject(
    domain_kind: str | None,
    raw_noun: str | None,
    unit: str | None,
) -> str | None:
    """Assign a distinct ``fragment:<noun>`` subject for participant-less §9.8 fragments."""
    if domain_kind == "employment":
        if raw_noun in ("employee", "employees"):
            return "fragment:employee"
        return "fragment:people"
    if domain_kind == "employment_subgroup":
        return "fragment:employee"
    if domain_kind == "participant":
        return "fragment:participant"
    if domain_kind == "resident":
        return "fragment:resident"
    if domain_kind == "distance":
        return "fragment:distance"
    if domain_kind == "growth":
        return "fragment:growth"
    if domain_kind == "percent" and unit == "%":
        return "fragment:percent"
    return None


def _is_erroneous_reference(masked: str, span: Span) -> bool:
    """True when a number sits inside a phrase like 'the 1990 figure was erroneous'."""
    before = masked[max(0, span[0] - 8) : span[0]].casefold()
    after = masked[span[1] : min(len(masked), span[1] + 32)].casefold()
    return bool(
        re.search(r"\bthe\s+$", before)
        and re.match(
            r"^\s+(?:figure|year|number|value)\s+(?:was|is)\s+(?:erroneous|incorrect|wrong|an\s+error)\b",
            after,
        )
    )


# ---------------------------------------------------------------------------
# Stage 3: Build drafts, attach qualifiers, resolve coordination
# ---------------------------------------------------------------------------


def _disjoined_qualifier_spans(
    drafts: list[_DraftFact], spans: list[Span], doc: Any
) -> set[Span]:
    """Date/place spans that are only alternatives of one another."""
    found: set[Span] = set()
    for span in spans:
        for tok in _tokens_for_span(doc, span):
            governors = [tok]
            if tok.dep_ == "pobj":
                governors.append(tok.head)
            governors.extend(g.head for g in list(governors) if g.dep_ == "conj")
            if any(c.dep_ == "cc" and c.lower_ in ("or", "nor") for g in governors for c in g.children):
                found.add(span)
    ordered = sorted(spans)
    for first, second in zip(ordered, ordered[1:]):
        between = (first[1], second[0])
        if any(between[0] <= d.span[0] < between[1] for d in drafts):
            continue
        if any(t.is_sent_start and between[0] <= t.idx <= second[0] for t in doc):
            continue
        if _has_intervening_disjunction(doc, first, second):
            found.update((first, second))
    return found


def _attach_qualifiers(
    drafts: list[_DraftFact],
    temporals: list[tuple[Span, str, str]],
    locations: list[tuple[Span, str, int]],
    doc: Any,
    clauses: tuple[Clause, ...],
) -> list[tuple[Span, str, str]]:
    """Attach qualifiers to drafts and return the temporals no draft can own."""
    unattached: list[tuple[Span, str, str]] = []
    alternatives = _disjoined_qualifier_spans(
        drafts, [t[0] for t in temporals] + [l[0] for l in locations], doc
    )
    disjoined_owners: list[_DraftFact] = []

    def note_alternative(span: Span, owner: _DraftFact | None) -> None:
        if span not in alternatives:
            return
        if owner is None:
            # A fronted alternative qualifies the quantity it introduces.
            toks = _tokens_for_span(doc, span)
            end = toks[0].sent.end_char if toks else span[1]
            following = [d for d in drafts if d.span[0] >= span[1] and d.span[1] <= end]
            owner = min(following, key=lambda d: d.span[0]) if following else None
        if owner is not None:
            disjoined_owners.append(owner)

    def owner_for_temporal(t_span: Span) -> _DraftFact | None:
        t_toks = _tokens_for_span(doc, t_span)
        t_head = None
        if t_toks:
            # Walk up from temporal token to prep 'in', then its head.
            tok = t_toks[0]
            if tok.dep_ == "pobj" and tok.head.dep_ == "prep":
                t_head = tok.head.head.i
            elif tok.head.dep_ == "pobj" and tok.head.head.dep_ == "prep":
                t_head = tok.head.head.head.i
        # 1. Exact dependency attachment to a draft's quantity token(s).
        if t_head is not None:
            for d in drafts:
                if t_head in d.token_indices:
                    return d
        # 2. Nearest preceding draft of the same sentence and clause before any
        # 'and'/'or'; a later clause's fronted temporal never attaches backwards.
        clause = _owner_clause(clauses, [t.i for t in t_toks])
        same_sent = [
            d
            for d in drafts
            if d.span[1] <= t_span[0] and (clause is None or d.clause_id == clause.id)
        ]
        if t_toks:
            sent_start = t_toks[0].sent.start_char
            sent_end = t_toks[0].sent.end_char
            same_sent = [d for d in same_sent if sent_start <= d.span[0] and d.span[1] <= sent_end]
        if same_sent:
            chosen = max(same_sent, key=lambda d: d.span[1])
            # Do not attach across a sentence boundary or intervening 'and'/'or'.
            if not _has_intervening_conjunction(doc, chosen.span, t_span) and not _has_intervening_disjunction(doc, chosen.span, t_span):
                return chosen
        # 3. Fronted temporal: the next draft of the same sentence and clause.
        if clause is not None:
            following = [
                d
                for d in drafts
                if d.span[0] >= t_span[1]
                and d.span[1] <= t_toks[0].sent.end_char
                and d.clause_id == clause.id
            ]
            if following:
                chosen = min(following, key=lambda d: d.span[0])
                if not _has_intervening_conjunction(doc, t_span, chosen.span) and not _has_intervening_disjunction(doc, t_span, chosen.span):
                    return chosen
        return None

    for t_span, t_val, t_kind in temporals:
        owner = owner_for_temporal(t_span)
        note_alternative(t_span, owner)
        if owner is None:
            unattached.append((t_span, t_val, t_kind))
        else:
            # Avoid duplicating an identical qualifier.
            if not any(q.kind == t_kind and q.value == t_val for q in owner.qualifiers):
                owner.qualifiers.append(NumericQualifier(t_kind, t_val, t_span))

    for l_span, l_val, head_i in locations:
        owner = None
        for d in drafts:
            if head_i in d.token_indices:
                owner = d
                break
        if owner is None:
            # Same rule as temporals: closest preceding draft of the clause, else
            # the draft a fronted location introduces.
            l_toks = _tokens_for_span(doc, l_span)
            if l_toks:
                sent_start = l_toks[0].sent.start_char
                sent_end = l_toks[0].sent.end_char
                clause = _owner_clause(clauses, [t.i for t in l_toks])
                in_clause = [
                    d for d in drafts
                    if sent_start <= d.span[0] and d.span[1] <= sent_end
                    and (clause is None or d.clause_id == clause.id)
                ]
                preceding = [d for d in in_clause if d.span[1] <= l_span[0]]
                if preceding:
                    cand = max(preceding, key=lambda d: d.span[1])
                    if not _has_intervening_conjunction(doc, cand.span, l_span) and not _has_intervening_disjunction(doc, cand.span, l_span):
                        owner = cand
                following = [d for d in in_clause if d.span[0] >= l_span[1]]
                if owner is None and clause is not None and following:
                    cand = min(following, key=lambda d: d.span[0])
                    if not _has_intervening_conjunction(doc, l_span, cand.span) and not _has_intervening_disjunction(doc, l_span, cand.span):
                        owner = cand
        note_alternative(l_span, owner)
        if owner is not None:
            if not any(q.kind == "location" and q.value == l_val for q in owner.qualifiers):
                owner.qualifiers.append(NumericQualifier("location", l_val, l_span))
    for draft in disjoined_owners:
        _abstain_disjoined(draft)
    return unattached


def _unbound_temporal_draft(span: Span) -> _DraftFact:
    """An unresolved fact so that a stated date is never treated as 'not numeric'."""
    return _DraftFact(
        span=span,
        value_span=span,
        quantity=NumericInterval(None, None, vague=True),
        subject=None,
        relation=None,
        unit=None,
        qualifiers=[],
        rule_suffix="unbound_temporal",
        abstain_reason="unbound_temporal",
    )


def _abstain_disjoined(draft: _DraftFact) -> None:
    """Neither side of an ``or``/``nor`` is asserted on its own."""
    draft.disjoined = True
    draft.subject = None
    draft.relation = None
    draft.abstain_reason = "disjoined_conjunct"


def _disjoined_clause_ids(doc: Any, clauses: tuple[Clause, ...]) -> set[int]:
    """Ids of clauses that are alternatives of a clause-level ``or``/``nor``."""
    by_head = {clause.head_index: clause.id for clause in clauses}
    found: set[int] = set()
    for token in doc:
        if token.lower_ not in ("or", "nor") or token.head.i not in by_head:
            continue
        group = [token.head]
        while group[0].dep_ == "conj" and group[0].head.i in by_head:
            group = [group[0].head]
        for member in group:
            group.extend(c for c in member.children if c.dep_ == "conj" and c.i in by_head)
        # A single member means the conjunction joins nouns, not clauses.
        if len(group) > 1:
            found.update(by_head[member.i] for member in group)
    return found


def _resolve_coordination(drafts: list[_DraftFact], doc: Any) -> None:
    """Carry unambiguous omitted subject/relation/unit through ``and`` within a clause.

    Never carries qualifiers across conjuncts, and never carries across ``or``/``nor``,
    new subjects, unrelated clauses, or uncertain units.
    """
    for i in range(1, len(drafts)):
        cur = drafts[i]
        prev = drafts[i - 1]
        if cur.sentence_index != prev.sentence_index or cur.clause_id != prev.clause_id:
            continue
        if _has_intervening_disjunction(doc, prev.span, cur.span):
            _abstain_disjoined(prev)
            _abstain_disjoined(cur)
            # "35, 25 or 20": earlier comma-listed items are alternatives too.
            j = i - 1
            while j > 0:
                before, first = drafts[j - 1], drafts[j]
                if (
                    before.sentence_index != first.sentence_index
                    or before.clause_id != first.clause_id
                ):
                    break
                gap = doc.text[before.span[1] : first.span[0]]
                if "," not in gap or ";" in gap or re.search(r"\band\b", gap, re.I):
                    break
                _abstain_disjoined(before)
                j -= 1
            continue
        if not _has_intervening_conjunction(doc, prev.span, cur.span):
            continue
        if cur.unit_uncertain or prev.unit_uncertain:
            continue
        # Only inherit when current conjunct omits subject/relation/unit and prev is bound.
        if prev.subject is not None and prev.relation is not None and not prev.disjoined:
            if cur.subject is None and cur.abstain_reason in (None, "no_subject", "no_clause"):
                cur.subject = prev.subject
                cur.is_fragment = prev.is_fragment
                cur.is_metric_subject = prev.is_metric_subject
                cur.abstain_reason = None
            if cur.relation is None:
                cur.relation = prev.relation
            if cur.unit is None and not cur.has_explicit_unit:
                cur.unit = prev.unit


def _attach_participants(
    drafts: list[_DraftFact],
    clauses: tuple[Clause, ...],
    other_spans: list[Span],
) -> None:
    """Qualify each bound fact by the other named participants of its clause.

    An unidentifiable participant leaves the fact unbound.
    """
    by_id = {clause.id: clause for clause in clauses}
    # Quantities ("HK$5 million"), dates and places are not participants.
    taken = [d.span for d in drafts] + other_spans
    for draft in drafts:
        clause = by_id.get(draft.clause_id)
        if clause is None or draft.subject is None or draft.relation is None:
            continue
        unit = (draft.unit or "").casefold()
        for role in clause.roles:
            if not (role.slot in ("recipient", "patient") or role.slot.startswith("prep:")):
                continue
            if role.key == draft.subject or _overlaps(role.span, taken):
                continue
            # spaCy can tag a unit symbol ("kg") as a proper noun.
            if (
                draft.span[0] <= role.span[0] <= draft.span[1] + 1
                and role.key.casefold().rstrip(".") == unit
            ):
                continue
            if role.kind == "pronoun" or role.ambiguity is not None:
                draft.subject = None
                draft.relation = None
                draft.abstain_reason = "unidentified_participant"
                break
            if role.kind == "named" and not any(
                q.kind == "participant" and q.value == role.key for q in draft.qualifiers
            ):
                draft.qualifiers.append(NumericQualifier("participant", role.key, role.span))


def _participant_alias_copies(
    facts: list[NumericFact], aliases: Mapping[str, AliasLink]
) -> list[NumericFact]:
    """One-hop copies naming each alias-linked participant by its other local name."""
    copies = []
    for fact in facts:
        qualifiers = tuple(
            replace(q, value=aliases[q.value].other)
            if q.kind == "participant" and q.value in aliases
            else q
            for q in fact.qualifiers
        )
        if qualifiers != fact.qualifiers:
            copies.append(replace(fact, qualifiers=qualifiers))
    return copies


# ---------------------------------------------------------------------------
# Stage 4: Explicit same-passage corrections (HD-046 / HD-047)
# ---------------------------------------------------------------------------


def _link_corrections(drafts: list[_DraftFact], masked: str) -> None:
    """Link only tightly bounded, unambiguous same-passage explicit corrections."""
    by_span: dict[Span, _DraftFact] = {d.span: d for d in drafts}

    # Pattern A: explicit "from X to Y" correction pair already linked during scan.
    for d in drafts:
        if d.linked_old_span is None:
            continue
        old = by_span.get(d.linked_old_span)
        if old is None:
            continue
        if old.subject is not None and old.relation is not None:
            d.subject = old.subject
            d.relation = old.relation
            d.qualifiers = list(old.qualifiers)
            if d.unit is None:
                d.unit = old.unit
        elif d.subject is not None and d.relation is not None:
            old.subject = d.subject
            old.relation = d.relation
            old.qualifiers = list(d.qualifiers)
            if old.unit is None:
                old.unit = d.unit
        if (
            old.subject is not None
            and old.relation is not None
            and d.subject == old.subject
            and d.relation == old.relation
            and _qual_key(d.qualifiers) == _qual_key(old.qualifiers)
            and _unit_compatible(old.unit, d.unit)
            and not old.unit_uncertain
            and not d.unit_uncertain
        ):
            d.replaces = old.span

    # Helper to find one unambiguous antecedent before a position with identical key.
    def unique_antecedent(
        target: _DraftFact,
        before_pos: int,
        require_exact_key: bool,
    ) -> _DraftFact | None:
        cands = [
            cand
            for cand in drafts
            if cand is not target
            and not cand.is_erroneous_ref
            and cand.span[1] <= before_pos
            and cand.subject is not None
            and cand.relation is not None
        ]
        if require_exact_key:
            cands = [
                cand
                for cand in cands
                if cand.subject == target.subject
                and cand.relation == target.relation
                and _qual_key(cand.qualifiers) == _qual_key(target.qualifiers)
                and _unit_compatible(cand.unit, target.unit)
            ]
        else:
            # For ", later revised to Y" where Y omits subject/relation/qualifiers/unit.
            cands = [
                cand
                for cand in cands
                if cand.sentence_index == target.sentence_index
                and (target.unit is None or _unit_compatible(cand.unit, target.unit))
            ]
        return cands[0] if len(cands) == 1 else None

    for i, d in enumerate(drafts):
        if d.replaces is not None or d.is_erroneous_ref or d.disjoined:
            continue

        # Pattern B: "..., [later] revised/corrected/updated/amended to Y"
        prev_slice = masked[max(0, d.span[0] - 60) : d.span[0]]
        if _REVISED_TO_RE.search(prev_slice):
            ant = unique_antecedent(d, d.span[0], require_exact_key=False)
            if ant is not None and not d.unit_uncertain and not ant.unit_uncertain:
                if d.unit is None or _unit_compatible(ant.unit, d.unit):
                    d.subject = ant.subject
                    d.relation = ant.relation
                    d.qualifiers = list(ant.qualifiers)
                    if d.unit is None:
                        d.unit = ant.unit
                    d.abstain_reason = None
                    d.replaces = ant.span
            continue

        # Pattern C: explicit intervening "Correction:" / "Corrigendum:" / "Erratum:" marker.
        if d.subject is not None and d.relation is not None:
            # Inspect masked text between end of previous non-marker sentence and start of d's sentence.
            earlier = [
                c for c in drafts
                if c is not d and not c.is_erroneous_ref and c.span[1] <= d.span[0]
            ]
            if earlier:
                last_end = max(c.span[1] for c in earlier)
                between = masked[last_end : d.span[0]]
                # Match "Correction: Vale was founded in " ending at d.
                if _CORRECTION_PREFIX_RE.search(between):
                    # Verify no scope mismatch and exactly one unambiguous antecedent.
                    ant = unique_antecedent(d, d.span[0], require_exact_key=True)
                    if ant is not None and not d.unit_uncertain and not ant.unit_uncertain:
                        d.replaces = ant.span
                    continue

        # Pattern D: explicit erroneous-X / but-actually-Y withdrawal.
        earlier_match = [
            c
            for c in drafts
            if c is not d
            and not c.is_erroneous_ref
            and c.span[1] <= d.span[0]
            and c.subject is not None
            and c.relation is not None
        ]
        if earlier_match:
            # Restrict to single unambiguous antecedent before an explicit erroneous+actually bridge.
            ant_candidates = []
            for c in earlier_match:
                between = masked[c.span[1] : d.span[0]]
                if _ERRONEOUS_WITHDRAWAL_RE.search(between):
                    if (
                        (d.subject is None or d.subject == c.subject)
                        and (d.relation is None or d.relation == c.relation)
                        and _unit_compatible(c.unit, d.unit)
                        and not c.unit_uncertain
                        and not d.unit_uncertain
                    ):
                        # Only accept if qualifiers match when d carries explicit qualifiers.
                        if not d.qualifiers or _qual_key(d.qualifiers) == _qual_key(c.qualifiers):
                            ant_candidates.append(c)
            if len(ant_candidates) == 1:
                ant = ant_candidates[0]
                d.subject = ant.subject
                d.relation = ant.relation
                d.qualifiers = list(ant.qualifiers)
                if d.unit is None:
                    d.unit = ant.unit
                d.abstain_reason = None
                d.replaces = ant.span


def _qual_key(qualifiers: list[NumericQualifier]) -> frozenset[tuple[str, str]]:
    return frozenset((q.kind.casefold(), q.value.casefold()) for q in qualifiers)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_facts_from_parsed(
    parsed: ParsedText, config: V2Config, *, alias_participants: bool = True
) -> list[NumericFact]:
    """Extract bound numeric facts from an already-parsed text.

    ``alias_participants`` adds passage-side copies for alias-linked participants;
    pass ``False`` for a claim so it is not counted twice.
    """
    if not isinstance(config, V2Config):
        raise ValueError("config must be a V2Config")
    if config.rule_versions["numeric_extraction"] != NUMERIC_EXTRACTION_VERSION:
        raise ConfigError(
            f"unsupported numeric_extraction rule version: "
            f"{config.rule_versions['numeric_extraction']}"
        )

    doc = parsed.doc
    masked = doc.text
    version = config.rule_versions["numeric_extraction"]
    clauses = parsed.clauses

    candidates, temporals = _scan_candidates(doc)
    if not candidates and not temporals:
        return []

    # Pre-identify which clauses have non-year_prep primary candidates.
    clauses_with_other_primary: set[int] = set()
    cand_clauses: list[tuple[_RawCandidate, list[Any], Clause | None]] = []
    for cand in candidates:
        toks = _tokens_for_span(doc, cand.value_span)
        clause = _owner_clause(clauses, [t.i for t in toks])
        cand_clauses.append((cand, toks, clause))
        if cand.kind != "year_prep" and clause is not None:
            clauses_with_other_primary.add(clause.id)

    drafts: list[_DraftFact] = []
    for cand, toks, clause in cand_clauses:
        if cand.kind == "year_prep":
            has_other = clause is not None and clause.id in clauses_with_other_primary
            if not _is_primary_year(cand, clause, has_other, masked):
                # Demote to temporal qualifier; an "and" list is one qualifier.
                if cand.coord_head is None:
                    end = max(
                        [cand.value_span[1]]
                        + [c.value_span[1] for c in candidates if c.coord_head == cand.value_span]
                    )
                    span = (cand.value_span[0], end)
                    yr_text = " ".join(masked[span[0] : span[1]].split()).casefold()
                    temporals.append((span, _temporal_value(cand.prep, yr_text), "temporal"))
                continue

        # Malformed / reversed / vague non-numeric quantifier: retain unresolved candidate.
        if cand.kind in ("malformed", "reversed_range", "vague_quant"):
            drafts.append(
                _DraftFact(
                    span=cand.span,
                    value_span=cand.value_span,
                    quantity=cand.quantity,
                    subject=None,
                    relation=None,
                    unit=None,
                    qualifiers=[],
                    rule_suffix=cand.rule_suffix,
                    clause_id=clause.id if clause else None,
                    sentence_index=clause.sentence_index if clause else None,
                    token_indices=tuple(t.i for t in toks),
                    head_token_index=toks[0].i if toks else None,
                    abstain_reason=cand.rule_suffix,
                    raw_kind=cand.kind,
                )
            )
            continue

        # Erroneous-figure reference inside explicit withdrawal ("the 1990 figure was erroneous").
        err_ref = _is_erroneous_reference(masked, cand.value_span)

        # Inspect trailing unit/modifier words.
        canon_unit, domain_kind, raw_noun, _unit_span, extra_quals, unit_uncertain = _unit_after_span(
            masked, cand.span[1], doc
        )
        # A trailing bound sits either before the unit ("20 or more people") or
        # after it ("35 people or fewer").
        bound_span, quantity = cand.span, cand.quantity
        rule_suffix, raw_kind, bound_conflict = cand.rule_suffix, cand.kind, False
        bound = _trailing_bound(masked, cand.span[1], cand.value_span, candidates)
        if bound is not None:
            canon_unit, domain_kind, raw_noun, _unit_span, extra_quals, unit_uncertain = (
                _unit_after_span(masked, bound[0], doc)
            )
        elif _unit_span is not None:
            bound = _trailing_bound(masked, _unit_span[1], cand.value_span, candidates)
        if bound is not None and cand.kind != "year_prep":
            bound_end, is_upper = bound
            bound_span = (cand.span[0], bound_end)
            suffix = "upper_inclusive" if is_upper else "lower_inclusive"
            value = cand.quantity.upper if is_upper else cand.quantity.lower
            if cand.kind == "exact" or cand.rule_suffix == suffix:
                rule_suffix, raw_kind = suffix, "bound"
                quantity = (
                    NumericInterval(None, value, False, True)
                    if is_upper
                    else NumericInterval(value, None, True, False)
                )
            else:
                quantity = NumericInterval(None, None, vague=True)
                rule_suffix, raw_kind, bound_conflict = "conflicting_bound", "vague", True

        # "$5 M" or "$5 staff": a trailing unit that contradicts the currency symbol.
        if cand.currency is not None and canon_unit is not None:
            if domain_kind != "currency" or canon_unit != cand.currency:
                canon_unit, domain_kind, unit_uncertain = cand.currency, "ambiguous", True
        # If the quantity itself contains a currency prefix (e.g. "$10 million"), prefer it.
        if cand.currency is not None and canon_unit is None:
            canon_unit = cand.currency
            domain_kind = "currency"
            raw_noun = cand.currency
        elif cand.percent and canon_unit is None:
            canon_unit = "%"
            domain_kind = "growth" if domain_kind == "growth" else "percent"
            raw_noun = "%"

        # Detect whether clause has any named/pronoun participant or verb/copula/metric subject.
        roles_non_alias = [r for r in (clause.roles if clause else ()) if not r.slot.endswith("/alias")]
        has_named_or_pronoun = any(r.kind in ("named", "pronoun") for r in roles_non_alias)
        has_verb_or_aux = clause is not None and any(
            t.pos_ in ("VERB", "AUX") for t in doc if t.i in clause.token_indices
        )
        metric_noun_match = None
        if clause is not None and not has_named_or_pronoun:
            clause_prefix = masked[clause.span[0] : cand.span[0]].casefold()
            metric_noun_match = re.search(
                r"\b(revenue|sales|income|profit)\s+(growth|increase|decrease|decline)\s+of\s*$",
                clause_prefix,
            )
        is_fragment = not has_named_or_pronoun and metric_noun_match is None and (
            clause is None
            or clause.lemma in _EMPLOYMENT_GENERIC_NOUNS
            or clause.lemma in ("participant", "resident", "kilometre", "kilometer", "mile", "growth", "people", "employee")
            or (clause.relation == "root" and not has_verb_or_aux)
        )

        # Bind subject & relation.
        abstain_reason: str | None = None
        is_metric_subject = False
        if bound_conflict:
            subject = None
            relation = None
            unit = canon_unit
            abstain_reason = "conflicting_bound"
        elif err_ref:
            subject = None
            relation = None
            unit = canon_unit
            abstain_reason = "erroneous_reference"
        elif unit_uncertain:
            subject = None
            relation = None
            unit = canon_unit
            abstain_reason = "ambiguous_unit" if domain_kind == "ambiguous" else "unknown_unit"
        else:
            metric_subject = metric_noun_match is not None or (
                not is_fragment and _clause_subject(clause, doc, None)[1]
            )
            relation, unit, rel_abstain = _resolve_relation(
                clause,
                domain_kind,
                raw_noun,
                cand.currency,
                cand.percent,
                cand.kind,
                masked,
                cand.span,
                is_fragment,
                metric_subject,
            )
            if is_fragment:
                # Bare "Founded in 1990" / "Expanded in 1990" stay unbound (subject=None).
                if cand.kind == "year_prep":
                    subject = None
                    abstain_reason = "fragment_no_subject"
                else:
                    subject = _fragment_subject(domain_kind, raw_noun, unit)
                    if subject is None:
                        abstain_reason = "no_subject"
            elif metric_noun_match is not None:
                subject = f"metric:{metric_noun_match.group(1)}"
                is_metric_subject = True
                if relation in (None, "percent"):
                    direction = metric_noun_match.group(2)
                    relation = "decline" if direction in ("decrease", "decline") else "growth"
            else:
                subject, is_metric_subject, subj_abstain = _clause_subject(clause, doc, relation)
                if subj_abstain is not None:
                    # Wait: allow coordinated conjuncts to inherit later if subj_abstain is just "no_subject".
                    abstain_reason = subj_abstain
                    if subj_abstain in ("negated", "non_asserted", "pronoun_subject", "ambiguous_subject", "multiple_subjects"):
                        relation = None
                elif rel_abstain is not None:
                    abstain_reason = rel_abstain
            if is_metric_subject and subject == "distance" and relation == "measurement":
                relation = "distance"
            if is_metric_subject and subject in ("metric:revenue", "metric:sales") and relation == "growth":
                pass
            if is_metric_subject and subject in ("metric:revenue", "metric:sales") and relation == "level":
                pass

        # Collect token indices including attached noun token so dependency heads match.
        tok_indices = set(t.i for t in toks)
        for t in toks:
            if t.dep_ in ("nummod", "compound", "quantmod") and t.head.pos_ in ("NOUN", "PROPN"):
                tok_indices.add(t.head.i)
        # Also include any immediate trailing noun token if part of the unit expression.
        if _unit_span is not None:
            for ut in _tokens_for_span(doc, _unit_span):
                tok_indices.add(ut.i)

        drafts.append(
            _DraftFact(
                span=bound_span,
                value_span=cand.value_span,
                quantity=quantity,
                subject=subject,
                relation=relation,
                unit=unit,
                qualifiers=list(extra_quals),
                rule_suffix=rule_suffix,
                clause_id=clause.id if clause else None,
                sentence_index=clause.sentence_index if clause else None,
                token_indices=tuple(sorted(tok_indices)),
                head_token_index=toks[0].i if toks else None,
                has_explicit_unit=unit is not None or canon_unit is not None,
                unit_uncertain=unit_uncertain,
                abstain_reason=abstain_reason,
                linked_old_span=cand.linked_old_span,
                is_erroneous_ref=err_ref,
                is_fragment=is_fragment,
                raw_kind=raw_kind,
                is_metric_subject=is_metric_subject,
            )
        )

    # Sort before attaching qualifiers and resolving coordination.
    drafts.sort(key=lambda d: (d.span[0], d.span[1]))
    temporals.sort(key=lambda t: (t[0][0], t[0][1]))

    locations = _extract_location_qualifiers(doc, masked)
    unattached = _attach_qualifiers(drafts, temporals, locations, doc, clauses)
    _resolve_coordination(drafts, doc)
    disjoined = _disjoined_clause_ids(doc, clauses)
    for draft in drafts:
        if draft.clause_id in disjoined:
            _abstain_disjoined(draft)
    _attach_participants(
        drafts, clauses, [t[0] for t in temporals] + [loc[0] for loc in locations]
    )
    _link_corrections(drafts, masked)
    # Added last so coordination and corrections can never bind them.
    drafts.extend(_unbound_temporal_draft(t_span) for t_span, _, _ in unattached)

    facts: list[NumericFact] = []
    for d in drafts:
        if d.replaces is not None:
            suffix = "local_correction"
        elif d.abstain_reason is not None and (d.subject is None or d.relation is None):
            suffix = d.abstain_reason
        else:
            suffix = d.rule_suffix
        rule_id = f"numeric.extract.{version}.{suffix}"
        quals = tuple(
            sorted(
                d.qualifiers,
                key=lambda q: (q.span[0] if q.span is not None else -1, q.kind, q.value),
            )
        )
        facts.append(
            NumericFact(
                subject=d.subject,
                relation=d.relation,
                quantity=d.quantity,
                unit=d.unit,
                qualifiers=quals,
                span=d.span,
                replaces=d.replaces,
                rule_id=rule_id,
            )
        )
    if alias_participants:
        facts.extend(_participant_alias_copies(facts, passage_aliases(parsed)))
    facts.sort(key=lambda f: (f.span[0], f.span[1]))
    return facts


def extract_facts(text: str, nlp, config: V2Config) -> list[NumericFact]:
    """Parse ``text`` once and extract bound numeric facts; parser failures propagate."""
    if not isinstance(config, V2Config):
        raise ValueError("config must be a V2Config")
    if config.rule_versions["numeric_extraction"] != NUMERIC_EXTRACTION_VERSION:
        raise ConfigError(
            f"unsupported numeric_extraction rule version: "
            f"{config.rule_versions['numeric_extraction']}"
        )
    parsed = parse_text(text, nlp, config)
    return extract_facts_from_parsed(parsed, config)
