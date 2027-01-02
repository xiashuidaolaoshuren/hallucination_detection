"""Aligned refutation: direct denial, exclusive alternative or incompatible quantity.

Implements HD-V2-001 §10.4 over already-parsed texts (T4), bound numeric facts
(T5) and their comparison result (T3).  This module is model-free and
deterministic; it performs no parsing, no extraction, no re-comparison of
numeric intervals and never consults NLI scores, grounding, identity gates or
human labels.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Any

from ._validation import Span
from .config import ConfigError, V2Config
from .enums import FactResult, NumericState, ReasonCode
from .identity import match_role, role_label
from .numeric_extract import _disjoined_clause_ids
from .observations import Incompatibility, Numeric, NumericFact, NumericFactResult
from .parsing import (
    AliasLink,
    Clause,
    Cue,
    ParsedText,
    Role,
    is_acronym_expansion,
    passage_aliases,
    passage_ambiguous_names,
)


INCOMPATIBILITY_RULE_VERSION = "v1"
UNPROVEN_REASON = (
    "incompatibility.v1.unproven: No aligned denial, exclusive alternative or "
    "incompatible quantity established."
)

_PRIORITY_DENIAL = 0
_PRIORITY_EXCLUSIVE = 1
_PRIORITY_NUMERIC = 2

_HEDGE_WORDS = frozenset(
    {
        "reportedly",
        "allegedly",
        "supposedly",
        "purportedly",
        "apparently",
        "seemingly",
        "ostensibly",
        "reputedly",
        "according",
        "rumoured",
        "rumored",
    }
)
_REPORT_VERBS = frozenset(
    {
        "say",
        "says",
        "said",
        "report",
        "reports",
        "reported",
        "claim",
        "claims",
        "claimed",
        "allege",
        "alleges",
        "alleged",
        "state",
        "states",
        "stated",
        "suggest",
        "suggests",
        "suggested",
        "indicate",
        "indicates",
        "indicated",
        "seem",
        "seems",
        "seemed",
        "appear",
        "appears",
        "appeared",
        "purport",
        "purports",
        "purported",
        "rumor",
        "rumors",
        "rumour",
        "rumours",
        "rumored",
        "rumoured",
    }
)
_CONDITIONAL_MARKS = frozenset(
    {
        "if",
        "unless",
        "whether",
        "provided",
        "assuming",
        "supposing",
        "suppose",
    }
)
_ALIAS_CLAUSE_LEMMAS = frozenset({"know", "call", "name"})
_QUOTE_CHARACTERS = frozenset("\"'`\u201c\u201d\u00ab\u00bb\u2018\u2019")
_NEGATION_LOWER = frozenset({"not", "n't", "never"})
_ARTICLES = frozenset({"the", "a", "an"})
_NOMINAL_CROSSWALK = {"signer": "of", "signatory": "to"}
_NOMINAL_SLOT_MAP = {"holder": "agent", "org": "patient", "prep:to": "patient"}


# ---------------------------------------------------------------------------
# Parsed-text context and validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ParsedContext:
    parsed: ParsedText
    doc: Any
    clauses_by_id: dict[int, Clause]
    sentence_tokens: dict[int, tuple[Any, ...]]
    sentence_clauses: dict[int, tuple[Clause, ...]]
    conj_children: dict[int, tuple[Clause, ...]]


def _build_context(parsed: ParsedText) -> _ParsedContext:
    doc = parsed.doc
    sentence_tokens = {
        index: tuple(sentence) for index, sentence in enumerate(doc.sents)
    }
    clauses_by_id: dict[int, Clause] = {clause.id: clause for clause in parsed.clauses}
    sentence_clauses: dict[int, list[Clause]] = {}
    conj_children: dict[int, list[Clause]] = {}
    for clause in parsed.clauses:
        sentence_clauses.setdefault(clause.sentence_index, []).append(clause)
        if clause.relation == "conj" and clause.parent is not None:
            conj_children.setdefault(clause.parent, []).append(clause)
    return _ParsedContext(
        parsed=parsed,
        doc=doc,
        clauses_by_id=clauses_by_id,
        sentence_tokens=sentence_tokens,
        sentence_clauses={k: tuple(v) for k, v in sentence_clauses.items()},
        conj_children={k: tuple(v) for k, v in conj_children.items()},
    )


def _check_span(span: object, limit: int, label: str) -> Span:
    if (
        not isinstance(span, tuple)
        or len(span) != 2
        or type(span[0]) is not int
        or type(span[1]) is not int
    ):
        raise ValueError(f"{label} must be a (start, end) pair of integers")
    start, end = span
    if start < 0 or end <= start or end > limit:
        raise ValueError(
            f"{label} {span} is out of range for text of length {limit}"
        )
    return span


def _validate_parsed(parsed: ParsedText, text: str, side: str) -> None:
    if parsed.text != text:
        raise ValueError(f"parse {side} text must equal the supplied {side} text")
    try:
        doc_len = len(parsed.doc)
        list(parsed.doc.sents)
    except Exception as exc:  # pragma: no cover - defensive type check
        raise ValueError(f"parse {side} document is invalid") from exc
    limit = len(text)
    for clause in parsed.clauses:
        _check_span(clause.span, limit, f"{side} clause span")
        if not 0 <= clause.head_index < doc_len:
            raise ValueError(f"{side} clause head index is out of range")
        if clause.parent is not None:
            if not isinstance(clause.parent, int):
                raise ValueError(f"{side} clause parent must be an integer")
        for role in clause.roles:
            _check_span(role.span, limit, f"{side} role span")
            if not 0 <= role.head_index < doc_len:
                raise ValueError(f"{side} role head index is out of range")
        for cue in clause.cues:
            _check_span(cue.span, limit, f"{side} cue span")
            if not 0 <= cue.token_index < doc_len:
                raise ValueError(f"{side} cue token index is out of range")
        for token_index in clause.token_indices:
            if not 0 <= token_index < doc_len:
                raise ValueError(f"{side} clause token index is out of range")
    for start, end, head in parsed.mentions:
        _check_span((start, end), limit, f"{side} mention span")
        if not 0 <= head < doc_len:
            raise ValueError(f"{side} mention head index is out of range")
    for span in parsed.citation_spans:
        _check_span(span, limit, f"{side} citation span")


def _validate_fact(fact: NumericFact, limit: int, label: str) -> None:
    _check_span(fact.span, limit, f"{label} span")
    if fact.replaces is not None:
        _check_span(fact.replaces, limit, f"{label} replaces span")
    for qualifier in fact.qualifiers:
        if qualifier.span is not None:
            _check_span(qualifier.span, limit, f"{label} qualifier span")


def _validate_numeric(numeric: object, claim_text: str, passage_text: str) -> Numeric:
    if not isinstance(numeric, Numeric):
        raise ValueError("numeric must be a Numeric")
    claim_limit, passage_limit = len(claim_text), len(passage_text)
    for result in numeric.facts:
        _validate_fact(result.fact, claim_limit, "claim numeric fact")
        if result.passage_span is not None:
            _check_span(result.passage_span, passage_limit, "numeric passage span")
        for span in result.competing_spans:
            _check_span(span, passage_limit, "numeric competing span")
        if result.matched_fact is not None:
            _validate_fact(result.matched_fact, passage_limit, "passage numeric fact")
    return numeric


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _normalize_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def _token_span(token: Any) -> Span:
    return (token.idx, token.idx + len(token))


def _tokens_in_span(doc: Any, span: Span) -> tuple[int, ...]:
    start, end = span
    return tuple(
        token.i for token in doc if token.idx < end and token.idx + len(token) > start
    )


def _token_index_at_offset(doc: Any, offset: int) -> int | None:
    for token in doc:
        if token.idx <= offset < token.idx + len(token):
            return token.i
    return None


def _is_quote_token(token: Any) -> bool:
    text = token.text.strip()
    if not text:
        return False
    return all(character in _QUOTE_CHARACTERS for character in text)


def _collect_aux(doc: Any, head_index: int) -> tuple[Any, ...]:
    found: dict[int, Any] = {}
    stack = [doc[head_index]]
    while stack:
        token = stack.pop()
        for child in token.children:
            if child.dep_ in {"aux", "auxpass", "aux:pass"} and child.i not in found:
                found[child.i] = child
                stack.append(child)
    return tuple(found[i] for i in sorted(found))


def _is_be(token: Any) -> bool:
    return token.lemma_.casefold() == "be"


# ---------------------------------------------------------------------------
# Sentence / clause eligibility
# ---------------------------------------------------------------------------


def _sentence_is_clean(ctx: _ParsedContext, sentence_index: int) -> bool:
    for clause in ctx.sentence_clauses.get(sentence_index, ()):
        if clause.relation in {"root", "conj", "descriptor"}:
            continue
        if (
            clause.relation == "acl"
            and clause.lemma in _ALIAS_CLAUSE_LEMMAS
            and clause.factuality == "asserted"
        ):
            continue
        return False

    tokens = ctx.sentence_tokens.get(sentence_index, ())
    for token in tokens:
        if "?" in token.text:
            return False
        if _is_quote_token(token):
            return False
        low = token.lower_
        if low in _HEDGE_WORDS:
            return False
        if token.pos_ in {"VERB", "AUX"} and low in _REPORT_VERBS:
            return False
        if token.dep_ == "mark" and low in _CONDITIONAL_MARKS:
            return False

    # Auxiliary-before-subject inversion is a question even without "?".
    for clause in ctx.sentence_clauses.get(sentence_index, ()):
        if clause.relation != "root":
            continue
        head = ctx.doc[clause.head_index]
        subjects = [
            child
            for child in head.children
            if child.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"}
        ]
        auxiliaries = [
            child
            for child in head.children
            if child.dep_ in {"aux", "auxpass", "aux:pass"}
        ]
        if subjects and auxiliaries:
            first_subject = min(child.i for child in subjects)
            if any(child.i < first_subject for child in auxiliaries):
                return False
    return True


def _clause_modality_free(ctx: _ParsedContext, clause: Clause) -> bool:
    if any(cue.kind == "modality" for cue in clause.cues):
        return False
    return not any(ctx.doc[index].tag_ == "MD" for index in clause.token_indices)


def _has_shared_dependent_conj(ctx: _ParsedContext, clause: Clause) -> bool:
    for child in ctx.conj_children.get(clause.id, ()):
        head = ctx.doc[child.head_index]
        own_aux = any(
            ctx.doc[index].dep_ in {"aux", "auxpass", "aux:pass"}
            and ctx.doc[index].head.i == child.head_index
            for index in child.token_indices
        )
        if head.tag_ not in {"VBD", "VBZ", "VBP"} and not own_aux:
            return True
    return False


def _has_negation_or_modality(ctx: _ParsedContext, clause: Clause) -> bool:
    if any(cue.kind in {"negation", "modality"} for cue in clause.cues):
        return True
    return any(ctx.doc[index].tag_ == "MD" for index in clause.token_indices)


def _handles_shared_scope(ctx: _ParsedContext, clause: Clause) -> bool:
    """Reject coordination where negation/modality scope is left unscoped."""

    if _has_negation_or_modality(ctx, clause) and _has_shared_dependent_conj(ctx, clause):
        return False
    if clause.relation != "conj":
        return True
    parent = ctx.clauses_by_id.get(clause.parent) if clause.parent is not None else None
    if parent is None:
        return True
    if not _has_negation_or_modality(ctx, parent):
        return True
    head = ctx.doc[clause.head_index]
    own_aux = any(
        ctx.doc[index].dep_ in {"aux", "auxpass", "aux:pass"}
        and ctx.doc[index].head.i == clause.head_index
        for index in clause.token_indices
    )
    return head.tag_ in {"VBD", "VBZ", "VBP"} or own_aux


def _conj_connector_ok(ctx: _ParsedContext, clause: Clause) -> bool:
    parent = ctx.clauses_by_id.get(clause.parent) if clause.parent is not None else None
    if parent is None:
        return False
    parent_token = ctx.doc[parent.head_index]
    head_token = ctx.doc[clause.head_index]
    coordinators = [
        child
        for child in parent_token.children
        if child.dep_ == "cc" and parent_token.i < child.i < head_token.i
    ]
    return len(coordinators) == 1 and coordinators[0].lower_ == "and"


def _in_clause_disjunction(ctx: _ParsedContext, clause: Clause) -> bool:
    """Neither alternative of an ``or``/``nor`` clause coordination is asserted."""
    return clause.id in _disjoined_clause_ids(ctx.doc, ctx.parsed.clauses)


def _clause_root_or_conj_ok(ctx: _ParsedContext, clause: Clause) -> bool:
    if _in_clause_disjunction(ctx, clause):
        return False
    if clause.factuality != "asserted":
        return False
    if clause.relation not in {"root", "conj"}:
        return False
    if not _sentence_is_clean(ctx, clause.sentence_index):
        return False
    if not _clause_modality_free(ctx, clause):
        return False
    if not _handles_shared_scope(ctx, clause):
        return False
    if clause.relation == "conj":
        parent = ctx.clauses_by_id.get(clause.parent) if clause.parent is not None else None
        if parent is None:
            return False
        if not _clause_root_or_conj_ok(ctx, parent):
            return False
        if not _conj_connector_ok(ctx, clause):
            return False
    return True


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FrameRole:
    original: Role
    mapped: Role

    @property
    def slot(self) -> str:
        return self.mapped.slot

    @property
    def key(self) -> str:
        return self.mapped.key

    @property
    def kind(self) -> str:
        return self.mapped.kind

    @property
    def span(self) -> Span:
        return self.mapped.span

    @property
    def attachment(self) -> tuple[str, ...]:
        return self.mapped.attachment

    @property
    def head_index(self) -> int:
        return self.mapped.head_index

    @property
    def ambiguity(self) -> str | None:
        return self.mapped.ambiguity


@dataclass(frozen=True)
class _Frame:
    parsed: ParsedText
    kind: str  # "verbal" | "nominal"
    clause: Clause
    clauses: tuple[Clause, ...]
    display_lemma: str
    predicate_key: str
    predicate_indices: tuple[int, ...]
    predicate_head_index: int
    roles: tuple[_FrameRole, ...]
    cues: tuple[Cue, ...]
    polarity: str  # "affirmative" | "negative"
    neg_indices: tuple[int, ...]
    exclusivity_indices: tuple[int, ...]
    tense: tuple[str, str]
    token_indices: tuple[int, ...]
    aux_indices: tuple[int, ...]
    residue: tuple[tuple[int, str, str], ...]
    descriptor_index: int | None = None
    nominal_lemma: str | None = None
    nominal_prep_index: int | None = None

    def residue_signature(self, *, exclude_exclusivity: bool) -> tuple[tuple[str, str], ...]:
        excluded = set(self.exclusivity_indices) if exclude_exclusivity else set()
        return tuple(
            sorted(
                (lower, dep)
                for index, lower, dep in self.residue
                if index not in excluded
            )
        )

    def residue_token_indices(self, *, exclude_exclusivity: bool) -> tuple[int, ...]:
        excluded = set(self.exclusivity_indices) if exclude_exclusivity else set()
        return tuple(index for index, _, _ in self.residue if index not in excluded)


def _role_span_tokens(doc: Any, roles: tuple[_FrameRole, ...]) -> set[int]:
    tokens: set[int] = set()
    for role in roles:
        tokens.update(_tokens_in_span(doc, role.span))
    return tokens


def _residue_tokens(
    doc: Any,
    token_indices: tuple[int, ...],
    roles: tuple[_FrameRole, ...],
    predicate_indices: set[int],
    aux_indices: set[int],
    neg_indices: set[int],
    nominal_prep_index: int | None,
    role_spans: tuple[Span, ...] = (),
) -> tuple[tuple[int, str, str], ...]:
    role_tokens = _role_span_tokens(doc, roles)
    for span in role_spans:
        role_tokens.update(_tokens_in_span(doc, span))
    residue: list[tuple[int, str, str]] = []
    for index in token_indices:
        if (
            index in role_tokens
            or index in predicate_indices
            or index in aux_indices
            or index in neg_indices
        ):
            continue
        token = doc[index]
        if token.is_space or token.is_punct:
            continue
        if token.dep_ == "cc":
            continue
        if token.dep_ == "agent":
            continue
        if (
            token.pos_ == "DET"
            and token.dep_ == "det"
            and token.lower_ in _ARTICLES
        ):
            continue
        if nominal_prep_index is not None and index == nominal_prep_index:
            continue
        residue.append((index, token.lower_, token.dep_))
    return tuple(residue)


def _tense_signature(doc: Any, predicate_index: int) -> tuple[str, str] | None:
    predicate = doc[predicate_index]
    aux = _collect_aux(doc, predicate_index)
    if predicate.tag_ == "MD" or any(token.tag_ == "MD" for token in aux):
        return None

    have = [token for token in aux if token.lemma_.casefold() == "have"]
    be_aux = [
        token
        for token in aux
        if token.lemma_.casefold() == "be" and token.dep_ == "aux"
    ]
    auxpass = [token for token in aux if token.dep_ in {"auxpass", "aux:pass"}]
    do_aux = [token for token in aux if token.lemma_.casefold() == "do"]

    if have:
        if be_aux and predicate.tag_ == "VBG":
            return None
        tense = "past" if any(token.tag_ == "VBD" for token in have) else "present"
        return (tense, "perfect")
    if be_aux and predicate.tag_ == "VBG":
        tense = "past" if be_aux[0].tag_ == "VBD" else "present"
        return (tense, "progressive")
    if do_aux:
        tense = "past" if any(token.tag_ == "VBD" for token in do_aux) else "present"
        return (tense, "simple")
    if auxpass:
        tense = "past" if auxpass[0].tag_ == "VBD" else "present"
        return (tense, "simple")

    tag = predicate.tag_
    if tag == "VBD":
        return ("past", "simple")
    if tag in {"VBZ", "VBP", "VB"}:
        return ("present", "simple")
    return None


def _polarity(
    doc: Any,
    cues: tuple[Cue, ...],
    predicate_head_index: int,
    aux_indices: tuple[int, ...],
) -> str:
    neg_cues = [cue for cue in cues if cue.kind == "negation"]
    if not neg_cues:
        return "affirmative"
    if len(neg_cues) != 1:
        return "invalid"
    cue = neg_cues[0]
    token = doc[cue.token_index]
    if token.lower_ not in _NEGATION_LOWER:
        return "invalid"
    if token.dep_ != "neg":
        return "invalid"
    allowed_heads = {predicate_head_index} | set(aux_indices)
    if token.head.i not in allowed_heads:
        return "invalid"
    return "negative"


def _combine_cues(*groups: tuple[Cue, ...]) -> tuple[Cue, ...]:
    by_index: dict[int, Cue] = {}
    for group in groups:
        for cue in group:
            by_index.setdefault(cue.token_index, cue)
    return tuple(sorted(by_index.values(), key=lambda cue: (cue.token_index, cue.kind)))


def _build_verbal_frame(ctx: _ParsedContext, clause: Clause) -> _Frame | None:
    if not _clause_root_or_conj_ok(ctx, clause):
        return None
    doc = ctx.doc
    cues = tuple(sorted(clause.cues, key=lambda cue: (cue.token_index, cue.kind)))
    token_indices = tuple(sorted(set(clause.token_indices)))
    if any(cue.kind == "modality" for cue in cues):
        return None
    if any(doc[index].tag_ == "MD" for index in token_indices):
        return None

    raw_roles = [role for role in clause.roles if not role.slot.endswith("/alias")]
    if not raw_roles:
        return None
    if any(role.ambiguity is not None for role in raw_roles):
        return None
    if any(role.kind == "pronoun" for role in raw_roles):
        return None
    frame_roles = tuple(_FrameRole(role, role) for role in raw_roles)

    head_token = doc[clause.head_index]
    if _is_be(head_token):
        # A bare copula with no predicate complement is an argument-free fragment.
        has_content = any(
            child.dep_ in {"acomp", "attr", "oprd", "dobj", "prep", "xcomp"}
            for child in head_token.children
        )
        if not has_content and not any(role.slot != "subject" for role in frame_roles):
            return None

    aux = _collect_aux(doc, clause.head_index)
    aux_indices = tuple(token.i for token in aux)
    tense = _tense_signature(doc, clause.head_index)
    if tense is None:
        return None
    cues = _combine_cues(cues)
    polarity = _polarity(doc, cues, clause.head_index, aux_indices)
    if polarity == "invalid":
        return None

    neg_indices = tuple(
        sorted({cue.token_index for cue in cues if cue.kind == "negation"})
    )
    exclusivity_indices = tuple(
        sorted({cue.token_index for cue in cues if cue.kind == "exclusivity"})
    )
    predicate_indices = (clause.head_index,)
    residue = _residue_tokens(
        doc,
        token_indices,
        frame_roles,
        set(predicate_indices),
        set(aux_indices),
        set(neg_indices),
        None,
        tuple(role.span for role in clause.roles),
    )
    return _Frame(
        parsed=ctx.parsed,
        kind="verbal",
        clause=clause,
        clauses=(clause,),
        display_lemma=clause.lemma,
        predicate_key=clause.lemma,
        predicate_indices=predicate_indices,
        predicate_head_index=clause.head_index,
        roles=frame_roles,
        cues=cues,
        polarity=polarity,
        neg_indices=neg_indices,
        exclusivity_indices=exclusivity_indices,
        tense=tense,
        token_indices=token_indices,
        aux_indices=aux_indices,
        residue=residue,
    )


def _build_nominal_frame(
    ctx: _ParsedContext, be_clause: Clause, descriptor_clause: Clause
) -> _Frame | None:
    if not _clause_root_or_conj_ok(ctx, be_clause):
        return None
    if descriptor_clause.factuality != "asserted":
        return None
    doc = ctx.doc
    descriptor_token = doc[descriptor_clause.head_index]
    if descriptor_token.pos_ != "NOUN":
        return None
    if descriptor_token.dep_ != "attr" or descriptor_token.head.i != be_clause.head_index:
        return None
    if not _is_be(doc[be_clause.head_index]):
        return None

    be_roles_raw = [role for role in be_clause.roles if not role.slot.endswith("/alias")]
    if len(be_roles_raw) != 1:
        return None
    be_role = be_roles_raw[0]
    if be_role.slot != "complement" or be_role.head_index != descriptor_clause.head_index:
        return None

    raw_roles = [
        role for role in descriptor_clause.roles if not role.slot.endswith("/alias")
    ]
    if not raw_roles:
        return None
    if any(role.ambiguity is not None for role in raw_roles):
        return None
    if any(role.kind == "pronoun" for role in raw_roles):
        return None

    descriptor_lemma = descriptor_clause.lemma
    nominal_prep_index: int | None = None
    if descriptor_lemma in _NOMINAL_CROSSWALK:
        expected_prep = _NOMINAL_CROSSWALK[descriptor_lemma]
        if descriptor_token.tag_ != "NN":
            return None
        prep_children = [
            child for child in descriptor_token.children if child.dep_ == "prep"
        ]
        if len(prep_children) != 1 or prep_children[0].lower_ != expected_prep:
            return None
        expected_slot = "org" if descriptor_lemma == "signer" else "prep:to"
        if not any(role.slot == expected_slot for role in raw_roles):
            return None
        pobjs = [child for child in prep_children[0].children if child.dep_ == "pobj"]
        if len(pobjs) != 1:
            return None
        nominal_prep_index = prep_children[0].i

    mapped_roles: list[_FrameRole] = []
    for role in raw_roles:
        mapped_slot = _NOMINAL_SLOT_MAP.get(role.slot, role.slot)
        mapped = role if mapped_slot == role.slot else replace(role, slot=mapped_slot)
        mapped_roles.append(_FrameRole(role, mapped))
    frame_roles = tuple(mapped_roles)

    cues = _combine_cues(be_clause.cues, descriptor_clause.cues)
    token_indices = tuple(
        sorted(set(be_clause.token_indices) | set(descriptor_clause.token_indices))
    )
    if any(cue.kind == "modality" for cue in cues):
        return None
    if any(doc[index].tag_ == "MD" for index in token_indices):
        return None

    aux = _collect_aux(doc, be_clause.head_index)
    aux_indices = tuple(token.i for token in aux)
    tense = _tense_signature(doc, be_clause.head_index)
    if tense is None:
        return None
    polarity = _polarity(doc, cues, be_clause.head_index, aux_indices)
    if polarity == "invalid":
        return None

    neg_indices = tuple(
        sorted({cue.token_index for cue in cues if cue.kind == "negation"})
    )
    exclusivity_indices = tuple(
        sorted({cue.token_index for cue in cues if cue.kind == "exclusivity"})
    )
    predicate_indices = tuple(
        sorted({be_clause.head_index, descriptor_clause.head_index})
    )
    residue = _residue_tokens(
        doc,
        token_indices,
        frame_roles,
        set(predicate_indices),
        set(aux_indices),
        set(neg_indices),
        nominal_prep_index,
        tuple(role.span for role in descriptor_clause.roles)
        + tuple(role.span for role in be_clause.roles),
    )
    if descriptor_lemma in _NOMINAL_CROSSWALK:
        display_lemma = "sign"
        predicate_key = "sign"
    else:
        display_lemma = descriptor_lemma
        predicate_key = f"descriptor:{descriptor_lemma}"
    return _Frame(
        parsed=ctx.parsed,
        kind="nominal",
        clause=descriptor_clause,
        clauses=(be_clause, descriptor_clause),
        display_lemma=display_lemma,
        predicate_key=predicate_key,
        predicate_indices=predicate_indices,
        predicate_head_index=be_clause.head_index,
        roles=frame_roles,
        cues=cues,
        polarity=polarity,
        neg_indices=neg_indices,
        exclusivity_indices=exclusivity_indices,
        tense=tense,
        token_indices=token_indices,
        aux_indices=aux_indices,
        residue=residue,
        descriptor_index=descriptor_clause.head_index,
        nominal_lemma=descriptor_lemma,
        nominal_prep_index=nominal_prep_index,
    )


def _build_frames(ctx: _ParsedContext) -> tuple[_Frame, ...]:
    parsed = ctx.parsed
    frames: list[_Frame] = []
    for clause in parsed.clauses:
        if clause.relation not in {"root", "conj"}:
            continue
        head_token = ctx.doc[clause.head_index]
        if _is_be(head_token):
            descriptors = [
                child
                for child in parsed.clauses
                if child.relation == "descriptor"
                and child.parent == clause.id
                and ctx.doc[child.head_index].dep_ == "attr"
                and ctx.doc[child.head_index].head.i == clause.head_index
            ]
            if descriptors:
                if len(descriptors) == 1:
                    frame = _build_nominal_frame(ctx, clause, descriptors[0])
                    if frame is not None:
                        frames.append(frame)
                continue
        frame = _build_verbal_frame(ctx, clause)
        if frame is not None:
            frames.append(frame)
    frames.sort(
        key=lambda frame: (
            frame.clause.head_index,
            frame.kind,
            frame.predicate_key,
        )
    )
    return tuple(frames)


# ---------------------------------------------------------------------------
# Role matching and aliases
# ---------------------------------------------------------------------------


def _role_sort_key(role: _FrameRole) -> tuple:
    return (role.slot, role.kind, role.key, role.span, role.attachment, role.head_index)


def _roles_compatible(
    claim_role: _FrameRole,
    passage_role: _FrameRole,
    aliases: dict[str, AliasLink],
    passage_text: str,
    ambiguous_keys: Collection[str],
) -> tuple[str | None, Span | None] | None:
    if claim_role.ambiguity is not None or passage_role.ambiguity is not None:
        return None
    if claim_role.kind == "pronoun" or passage_role.kind == "pronoun":
        return None
    if claim_role.kind == "named" and passage_role.kind == "named":
        matched, basis = match_role(
            claim_role.mapped, passage_role.mapped, aliases, passage_text, ambiguous_keys
        )
        if not matched:
            return None
        link_span: Span | None = None
        if basis is not None:
            link = aliases.get(passage_role.key)
            if link is not None:
                link_span = link.span
        return (basis, link_span)
    if claim_role.kind == "common" and passage_role.kind == "common":
        if (
            claim_role.slot == passage_role.slot
            and claim_role.attachment == passage_role.attachment
            and claim_role.key == passage_role.key
        ):
            return (None, None)
    return None


def _match_role_lists(
    claim_roles: tuple[_FrameRole, ...],
    passage_roles: tuple[_FrameRole, ...],
    aliases: dict[str, AliasLink],
    passage_text: str,
    ambiguous_keys: Collection[str],
) -> list[tuple[_FrameRole, _FrameRole, str | None, Span | None]] | None:
    if len(claim_roles) != len(passage_roles):
        return None
    if not claim_roles:
        return []
    passage_order = sorted(
        range(len(passage_roles)), key=lambda position: _role_sort_key(passage_roles[position])
    )
    candidates: list[list[tuple[int, str | None, Span | None]]] = []
    for claim_role in claim_roles:
        options: list[tuple[int, str | None, Span | None]] = []
        for position in passage_order:
            compatible = _roles_compatible(
                claim_role, passage_roles[position], aliases, passage_text, ambiguous_keys
            )
            if compatible is not None:
                options.append((position, compatible[0], compatible[1]))
        if not options:
            return None
        candidates.append(options)
    claim_order = sorted(
        range(len(claim_roles)), key=lambda position: _role_sort_key(claim_roles[position])
    )
    used: set[int] = set()
    chosen: dict[int, tuple[int, str | None, Span | None]] = {}

    def backtrack(step: int) -> bool:
        if step == len(claim_order):
            return True
        claim_index = claim_order[step]
        for position, basis, link_span in candidates[claim_index]:
            if position in used:
                continue
            used.add(position)
            chosen[claim_index] = (position, basis, link_span)
            if backtrack(step + 1):
                return True
            used.remove(position)
            del chosen[claim_index]
        return False

    if not backtrack(0):
        return None
    return [
        (
            claim_roles[index],
            passage_roles[chosen[index][0]],
            chosen[index][1],
            chosen[index][2],
        )
        for index in range(len(claim_roles))
    ]


def _distinct_named_roles(
    claim_role: _FrameRole,
    passage_role: _FrameRole,
    aliases: dict[str, AliasLink],
    ambiguous_keys: Collection[str],
) -> bool:
    if claim_role.kind != "named" or passage_role.kind != "named":
        return False
    if claim_role.ambiguity is not None or passage_role.ambiguity is not None:
        return False
    if claim_role.original.slot.endswith("/alias") or passage_role.original.slot.endswith(
        "/alias"
    ):
        return False
    claim_key, passage_key = claim_role.key, passage_role.key
    if claim_key == passage_key:
        return False
    if claim_key in ambiguous_keys or passage_key in ambiguous_keys:
        return False
    if is_acronym_expansion(claim_role.mapped.mention, passage_role.mapped.mention):
        return False
    for key, other_key in ((passage_key, claim_key), (claim_key, passage_key)):
        link = aliases.get(key)
        if link is not None and link.other == other_key:
            return False
    claim_words = [word.strip(".") for word in claim_key.split() if word.strip(".")]
    passage_words = [
        word.strip(".") for word in passage_key.split() if word.strip(".")
    ]
    if not claim_words or not passage_words:
        return False
    if any(len(word) <= 1 for word in claim_words + passage_words):
        return False
    if len(claim_words) == len(passage_words):
        for first, second in zip(claim_words, passage_words):
            if first == second:
                continue
            if first.startswith(second) or second.startswith(first):
                return False
        return True
    shorter, longer = sorted(
        (claim_words, passage_words), key=lambda words: len(words)
    )
    # A shorter name whose words all occur in the longer one is a partial name.
    if all(
        any(word == other or other.startswith(word) for other in longer)
        for word in shorter
    ):
        return False
    return True


# ---------------------------------------------------------------------------
# Exclusive construction
# ---------------------------------------------------------------------------


def _valid_exclusive_cue(frame: _Frame) -> int | None:
    if frame.polarity != "affirmative":
        return None
    if frame.predicate_key != "sign":
        return None
    exclusivity = [cue for cue in frame.cues if cue.kind == "exclusivity"]
    if len(exclusivity) != 1:
        return None
    cue = exclusivity[0]
    doc = frame.parsed.doc
    token = doc[cue.token_index]

    if frame.kind == "nominal":
        if frame.nominal_lemma not in _NOMINAL_CROSSWALK:
            return None
        if frame.descriptor_index is None:
            return None
        descriptor_index = frame.descriptor_index
        descriptor = doc[descriptor_index]
        if token.lower_ not in {"only", "sole"}:
            return None
        if token.dep_ != "amod" or token.head.i != descriptor_index:
            return None
        if token.i + 1 != descriptor_index:
            return None
        if descriptor.tag_ != "NN":
            return None
        determiners = [
            child
            for child in descriptor.children
            if child.dep_ == "det" and child.lower_ == "the"
        ]
        if len(determiners) != 1:
            return None
        allowed_children = {determiners[0].i, token.i}
        if frame.nominal_prep_index is not None:
            allowed_children.add(frame.nominal_prep_index)
        for child in descriptor.children:
            if child.i not in allowed_children:
                return None
        return token.i

    # Verbal `sign` frame.
    if frame.clause.lemma != "sign":
        return None
    predicate_index = frame.clause.head_index
    predicate_token = doc[predicate_index]
    agents = [role for role in frame.roles if role.slot == "agent"]
    if len(agents) != 1:
        return None
    agent = agents[0]
    if agent.kind != "named" or agent.ambiguity is not None:
        return None
    aux = _collect_aux(doc, predicate_index)
    passive = (
        any(child.dep_ in {"auxpass", "aux:pass"} for child in aux)
        or agent.original.rule == "dep:pobj"
    )
    if not passive:
        if token.lower_ != "only":
            return None
        if token.dep_ != "advmod" or token.head.i != agent.head_index:
            return None
        start_index = _token_index_at_offset(doc, agent.span[0])
        if start_index is None or token.i + 1 != start_index:
            return None
        return token.i

    if token.lower_ not in {"solely", "exclusively"}:
        return None
    if token.dep_ != "advmod" or token.head.i != predicate_index:
        return None
    by_tokens = [
        child
        for child in predicate_token.children
        if child.dep_ == "agent" and child.head.i == predicate_index and child.lower_ == "by"
    ]
    if len(by_tokens) != 1:
        return None
    by_token = by_tokens[0]
    if token.i + 1 != by_token.i:
        return None
    pobjs = [child for child in by_token.children if child.dep_ == "pobj"]
    if len(pobjs) != 1 or pobjs[0].i != agent.head_index:
        return None
    return token.i


# ---------------------------------------------------------------------------
# Proof spans and descriptions
# ---------------------------------------------------------------------------


def _proof_spans(
    frame: _Frame,
    *,
    exclude_exclusivity_from_scope: bool,
    extra_spans: tuple[Span, ...] = (),
) -> tuple[Span, ...]:
    doc = frame.parsed.doc
    spans: set[Span] = set()
    for role in frame.roles:
        spans.add(role.span)
    for index in frame.predicate_indices:
        spans.add(_token_span(doc[index]))
    for index in frame.aux_indices:
        spans.add(_token_span(doc[index]))
    for cue in frame.cues:
        if cue.kind in {"negation", "exclusivity"}:
            spans.add(cue.span)
    for index in frame.residue_token_indices(
        exclude_exclusivity=exclude_exclusivity_from_scope
    ):
        spans.add(_token_span(doc[index]))
    for span in extra_spans:
        spans.add(span)
    return tuple(sorted(spans))


def _frame_phrase(frame: _Frame) -> str:
    doc = frame.parsed.doc
    indices = set(frame.token_indices)
    indices.update(frame.predicate_indices)
    for role in frame.roles:
        indices.update(_tokens_in_span(doc, role.span))
    words = [
        index
        for index in sorted(indices)
        if not doc[index].is_punct and not doc[index].is_space
    ]
    if not words:
        return ""
    start = doc[words[0]].idx
    last = doc[words[-1]]
    return frame.parsed.text[start : last.idx + len(last)]


def _roles_description(frame: _Frame) -> str:
    parts = []
    for role in sorted(frame.roles, key=_role_sort_key):
        text = role.mapped.mention
        if role.attachment:
            text += "[" + "+".join(role.attachment) + "]"
        parts.append(f"{role.slot}={text}")
    return ", ".join(parts)


def _scope_description(frame: _Frame, *, exclude_exclusivity: bool) -> str:
    doc = frame.parsed.doc
    tokens = [
        doc[index].lower_
        for index in frame.residue_token_indices(
            exclude_exclusivity=exclude_exclusivity
        )
    ]
    return " ".join(tokens) if tokens else "none"


# ---------------------------------------------------------------------------
# Textual proofs
# ---------------------------------------------------------------------------


def _denial_proofs(
    claim_frames: tuple[_Frame, ...],
    passage_frames: tuple[_Frame, ...],
    aliases: dict[str, AliasLink],
    passage_text: str,
    ambiguous_keys: Collection[str],
) -> list[_Proof]:
    proofs: list[_Proof] = []
    for claim_frame in claim_frames:
        for passage_frame in passage_frames:
            if claim_frame.predicate_key != passage_frame.predicate_key:
                continue
            if claim_frame.polarity == passage_frame.polarity:
                continue
            if claim_frame.tense != passage_frame.tense:
                continue
            if claim_frame.residue_signature(
                exclude_exclusivity=False
            ) != passage_frame.residue_signature(exclude_exclusivity=False):
                continue
            pairing = _match_role_lists(
                claim_frame.roles, passage_frame.roles, aliases, passage_text, ambiguous_keys
            )
            if pairing is None:
                continue
            alias_spans = tuple(
                link_span for _, _, _, link_span in pairing if link_span is not None
            )
            claim_spans = _proof_spans(
                claim_frame, exclude_exclusivity_from_scope=False
            )
            passage_spans = _proof_spans(
                passage_frame,
                exclude_exclusivity_from_scope=False,
                extra_spans=alias_spans,
            )
            refuted_role = f"{claim_frame.display_lemma}:polarity"
            reason = (
                f"incompatibility.{INCOMPATIBILITY_RULE_VERSION}.denial: "
                f"aligned '{claim_frame.display_lemma}' event with "
                f"{_roles_description(claim_frame)}, scope "
                f"[{_scope_description(claim_frame, exclude_exclusivity=False)}], "
                f"tense {claim_frame.tense[0]} {claim_frame.tense[1]}; "
                f"claim is {claim_frame.polarity} ('{_frame_phrase(claim_frame)}') "
                f"and passage is {passage_frame.polarity} "
                f"('{_frame_phrase(passage_frame)}')."
            )
            proofs.append(
                _Proof(
                    priority=_PRIORITY_DENIAL,
                    refuted_role=refuted_role,
                    claim_spans=claim_spans,
                    passage_spans=passage_spans,
                    reason=reason,
                )
            )
    return proofs


def _exclusive_proofs(
    claim_frames: tuple[_Frame, ...],
    passage_frames: tuple[_Frame, ...],
    aliases: dict[str, AliasLink],
    passage_text: str,
    ambiguous_keys: Collection[str],
) -> list[_Proof]:
    proofs: list[_Proof] = []
    for claim_frame in claim_frames:
        if claim_frame.predicate_key != "sign":
            continue
        if claim_frame.polarity != "affirmative":
            continue
        claim_agents = [role for role in claim_frame.roles if role.slot == "agent"]
        if len(claim_agents) != 1:
            continue
        claim_agent = claim_agents[0]
        if claim_agent.kind != "named" or claim_agent.ambiguity is not None:
            continue
        for passage_frame in passage_frames:
            if passage_frame.predicate_key != "sign":
                continue
            if passage_frame.polarity != "affirmative":
                continue
            if _valid_exclusive_cue(passage_frame) is None:
                continue
            passage_agents = [
                role for role in passage_frame.roles if role.slot == "agent"
            ]
            if len(passage_agents) != 1:
                continue
            passage_agent = passage_agents[0]
            if not _distinct_named_roles(claim_agent, passage_agent, aliases, ambiguous_keys):
                continue
            if claim_frame.tense != passage_frame.tense:
                continue
            if claim_frame.residue_signature(
                exclude_exclusivity=True
            ) != passage_frame.residue_signature(exclude_exclusivity=True):
                continue
            claim_rest = tuple(
                role for role in claim_frame.roles if role is not claim_agent
            )
            passage_rest = tuple(
                role for role in passage_frame.roles if role is not passage_agent
            )
            pairing = _match_role_lists(
                claim_rest, passage_rest, aliases, passage_text, ambiguous_keys
            )
            if pairing is None:
                continue
            alias_spans = tuple(
                link_span for _, _, _, link_span in pairing if link_span is not None
            )
            claim_spans = _proof_spans(
                claim_frame, exclude_exclusivity_from_scope=True
            )
            passage_spans = _proof_spans(
                passage_frame,
                exclude_exclusivity_from_scope=True,
                extra_spans=alias_spans,
            )
            refuted_role = role_label(claim_frame.clause, claim_agent.original)
            scope_text = _scope_description(claim_frame, exclude_exclusivity=True)
            reason = (
                f"incompatibility.{INCOMPATIBILITY_RULE_VERSION}.exclusive: "
                f"aligned '{claim_frame.display_lemma}' event with "
                f"{_roles_description(claim_frame)}, scope [{scope_text}], "
                f"tense {claim_frame.tense[0]} {claim_frame.tense[1]}; claim asserts "
                f"agent '{claim_agent.mapped.mention}' "
                f"('{_frame_phrase(claim_frame)}'), while the passage asserts "
                f"exclusive agent '{passage_agent.mapped.mention}' "
                f"('{_frame_phrase(passage_frame)}') excluding the distinct claim agent."
            )
            proofs.append(
                _Proof(
                    priority=_PRIORITY_EXCLUSIVE,
                    refuted_role=refuted_role,
                    claim_spans=claim_spans,
                    passage_spans=passage_spans,
                    reason=reason,
                )
            )
    return proofs


# ---------------------------------------------------------------------------
# Numeric proofs
# ---------------------------------------------------------------------------


def _clauses_owning_span(ctx: _ParsedContext, span: Span) -> list[Clause]:
    token_indices = set(_tokens_in_span(ctx.doc, span))
    if not token_indices:
        return []
    owners = [
        clause
        for clause in ctx.parsed.clauses
        if any(index in token_indices for index in clause.token_indices)
    ]
    return owners


def _numeric_context_ok(ctx: _ParsedContext, span: Span) -> Clause | None:
    """Return the single clause asserting ``span``, or ``None`` if it cannot prove."""
    owners = _clauses_owning_span(ctx, span)
    if len(owners) != 1:
        return None
    clause = owners[0]
    if _in_clause_disjunction(ctx, clause):
        return None
    if clause.factuality != "asserted":
        return None
    if clause.relation not in {"root", "conj"}:
        return None
    if not _sentence_is_clean(ctx, clause.sentence_index):
        return None
    if not _clause_modality_free(ctx, clause):
        return None
    if any(cue.kind == "negation" for cue in clause.cues):
        return None
    if not _handles_shared_scope(ctx, clause):
        return None
    if clause.relation == "conj":
        if not _conj_connector_ok(ctx, clause):
            return None
        parent = ctx.clauses_by_id.get(clause.parent) if clause.parent is not None else None
        if parent is None:
            return None
        if parent.factuality != "asserted":
            return None
    return clause


def _non_subject_numeric_roles(
    clause: Clause,
    fact: NumericFact,
    aliases: dict[str, AliasLink],
    ambiguous_keys: Collection[str],
    *,
    is_passage: bool,
) -> tuple[_FrameRole, ...] | None:
    """Named participants besides the fact's subject; ``None`` if one is unidentifiable."""
    subject = _normalize_text(fact.subject or "")
    unit = (fact.unit or "").casefold()
    found: list[_FrameRole] = []
    for role in clause.roles:
        if role.slot.endswith("/alias"):
            continue
        key = _normalize_text(role.key)
        if key == subject:
            continue
        if is_passage:
            link, back = aliases.get(role.key), aliases.get(subject)
            if (link is not None and link.other == subject) or (
                back is not None and back.other == role.key
            ):
                continue
        # spaCy can tag a unit symbol ("kg") as a proper noun; it is not a participant.
        if (
            fact.span[0] <= role.span[0] <= fact.span[1] + 1
            and role.key.casefold().rstrip(".") == unit
        ):
            continue
        if role.kind == "pronoun" or role.ambiguity is not None or role.key in ambiguous_keys:
            return None
        if role.kind == "named":
            found.append(_FrameRole(role, role))
    return tuple(found)


def _format_interval(interval: Any) -> str:
    lower, upper = interval.lower, interval.upper
    if (
        lower is not None
        and upper is not None
        and lower == upper
        and interval.lower_inclusive
        and interval.upper_inclusive
    ):
        return str(lower)
    left = "[" if interval.lower_inclusive else "("
    right = "]" if interval.upper_inclusive else ")"
    low = "-inf" if lower is None else str(lower)
    high = "inf" if upper is None else str(upper)
    return f"{left}{low}, {high}{right}"


def _format_qualifiers(fact: NumericFact) -> str:
    if not fact.qualifiers:
        return "none"
    return ", ".join(
        sorted(f"{_normalize_text(q.kind)}={_normalize_text(q.value)}" for q in fact.qualifiers)
    )


def _numeric_reason(
    claim_fact: NumericFact,
    matched_fact: NumericFact,
    result: NumericFactResult,
) -> str:
    replacement = ""
    if matched_fact.replaces is not None:
        replacement = (
            f"; selected local replacement at [{matched_fact.span[0]}, "
            f"{matched_fact.span[1]}) withdraws earlier span "
            f"[{matched_fact.replaces[0]}, {matched_fact.replaces[1]})"
        )
    elif ReasonCode.LOCAL_REPLACEMENT in result.reason_codes:
        replacement = "; explicit same-passage local replacement selected"
    claim_unit = f" {claim_fact.unit}" if claim_fact.unit else ""
    passage_unit = f" {matched_fact.unit}" if matched_fact.unit else ""
    return (
        f"incompatibility.{INCOMPATIBILITY_RULE_VERSION}.numeric: "
        f"aligned fact subject '{claim_fact.subject}', relation "
        f"'{claim_fact.relation}', qualifiers "
        f"[{_format_qualifiers(claim_fact)}]; claim asserts "
        f"{_format_interval(claim_fact.quantity)}{claim_unit} at "
        f"[{claim_fact.span[0]}, {claim_fact.span[1]}), while passage asserts "
        f"{_format_interval(matched_fact.quantity)}{passage_unit} at "
        f"[{matched_fact.span[0]}, {matched_fact.span[1]}){replacement}."
    )


def _numeric_proofs(
    claim_ctx: _ParsedContext,
    passage_ctx: _ParsedContext,
    numeric: Numeric,
    aliases: dict[str, AliasLink],
    passage_text: str,
    ambiguous_keys: Collection[str],
) -> list[_Proof]:
    if numeric.state is not NumericState.MISMATCH:
        return []
    withdrawn_spans = {
        result.matched_fact.replaces
        for result in numeric.facts
        if result.matched_fact is not None
        and result.matched_fact.replaces is not None
    }
    proofs: list[_Proof] = []
    for result in numeric.facts:
        if result.result is not FactResult.MISMATCH:
            continue
        matched = result.matched_fact
        if matched is None:
            continue
        if result.passage_span != matched.span:
            continue
        if matched.span in withdrawn_spans:
            continue
        claim_fact = result.fact
        if (
            claim_fact.subject is None
            or claim_fact.relation is None
            or matched.subject is None
            or matched.relation is None
        ):
            continue
        if _normalize_text(claim_fact.subject) != _normalize_text(matched.subject):
            continue
        if _normalize_text(claim_fact.relation) != _normalize_text(matched.relation):
            continue
        claim_qualifiers = frozenset(
            (_normalize_text(q.kind), _normalize_text(q.value))
            for q in claim_fact.qualifiers
        )
        passage_qualifiers = frozenset(
            (_normalize_text(q.kind), _normalize_text(q.value))
            for q in matched.qualifiers
        )
        if claim_qualifiers != passage_qualifiers:
            continue
        claim_clause = _numeric_context_ok(claim_ctx, claim_fact.span)
        passage_clause = _numeric_context_ok(passage_ctx, matched.span)
        if claim_clause is None or passage_clause is None:
            continue
        claim_others = _non_subject_numeric_roles(
            claim_clause, claim_fact, aliases, ambiguous_keys, is_passage=False
        )
        passage_others = _non_subject_numeric_roles(
            passage_clause, matched, aliases, ambiguous_keys, is_passage=True
        )
        if claim_others is None or passage_others is None:
            continue
        pairing = _match_role_lists(
            claim_others, passage_others, aliases, passage_text, ambiguous_keys
        )
        if pairing is None:
            continue
        link_spans = {link_span for _, _, _, link_span in pairing if link_span is not None}

        claim_spans = tuple(
            sorted(
                {
                    claim_fact.span,
                    *(q.span for q in claim_fact.qualifiers if q.span is not None),
                }
            )
        )
        passage_spans = tuple(
            sorted(
                {
                    matched.span,
                    *(q.span for q in matched.qualifiers if q.span is not None),
                    *link_spans,
                }
            )
        )
        proofs.append(
            _Proof(
                priority=_PRIORITY_NUMERIC,
                refuted_role=f"{_normalize_text(claim_fact.relation)}:quantity",
                claim_spans=claim_spans,
                passage_spans=passage_spans,
                reason=_numeric_reason(claim_fact, matched, result),
            )
        )
    return proofs


# ---------------------------------------------------------------------------
# Proof selection and public API
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Proof:
    priority: int
    refuted_role: str
    claim_spans: tuple[Span, ...]
    passage_spans: tuple[Span, ...]
    reason: str

    def sort_key(self) -> tuple:
        claim_anchor = self.claim_spans[0][0] if self.claim_spans else 0
        passage_anchor = self.passage_spans[0][0] if self.passage_spans else 0
        return (
            self.priority,
            claim_anchor,
            passage_anchor,
            self.claim_spans,
            self.passage_spans,
            self.refuted_role,
            self.reason,
        )


def find_incompatibility(
    claim_text: str,
    passage_text: str,
    parse: tuple[ParsedText, ParsedText],
    numeric: Numeric,
    config: V2Config,
) -> Incompatibility:
    """Decide whether ``passage_text`` refutes a necessary part of ``claim_text``."""

    if not isinstance(config, V2Config):
        raise ValueError("config must be a V2Config")
    if config.rule_versions.get("incompatibility") != INCOMPATIBILITY_RULE_VERSION:
        raise ConfigError(
            "unsupported incompatibility rule version: "
            f"{config.rule_versions.get('incompatibility')}"
        )
    if not isinstance(claim_text, str) or not isinstance(passage_text, str):
        raise ValueError("claim_text and passage_text must be strings")
    if not isinstance(parse, tuple) or len(parse) != 2:
        raise ValueError("parse must be an ordered (claim, passage) pair of ParsedText")
    claim_parsed, passage_parsed = parse
    if not isinstance(claim_parsed, ParsedText) or not isinstance(
        passage_parsed, ParsedText
    ):
        raise ValueError("parse must contain ParsedText instances")
    if claim_parsed.text != claim_text:
        raise ValueError("parse claim text must equal claim_text")
    if passage_parsed.text != passage_text:
        raise ValueError("parse passage text must equal passage_text")
    _validate_parsed(claim_parsed, claim_text, "claim")
    _validate_parsed(passage_parsed, passage_text, "passage")
    numeric = _validate_numeric(numeric, claim_text, passage_text)

    claim_ctx = _build_context(claim_parsed)
    passage_ctx = _build_context(passage_parsed)
    aliases = dict(passage_aliases(passage_parsed))

    claim_frames = _build_frames(claim_ctx)
    passage_frames = _build_frames(passage_ctx)

    proofs: list[_Proof] = []
    ambiguous = passage_ambiguous_names(passage_parsed)
    proofs.extend(
        _denial_proofs(claim_frames, passage_frames, aliases, passage_text, ambiguous)
    )
    proofs.extend(
        _exclusive_proofs(claim_frames, passage_frames, aliases, passage_text, ambiguous)
    )
    proofs.extend(
        _numeric_proofs(claim_ctx, passage_ctx, numeric, aliases, passage_text, ambiguous)
    )

    if not proofs:
        return Incompatibility(False, None, (), (), UNPROVEN_REASON)
    best = min(proofs, key=lambda proof: proof.sort_key())
    return Incompatibility(
        proven=True,
        refuted_role=best.refuted_role,
        claim_spans=best.claim_spans,
        passage_spans=best.passage_spans,
        reason=best.reason,
    )
