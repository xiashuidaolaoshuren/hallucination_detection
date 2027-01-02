"""Clause and role parsing shared by identity, numeric and incompatibility rules.

Bounded, deterministic rules (revision ``identity: v1``) over a dependency parse
from an injected spaCy pipeline.  All offsets are half-open character offsets
into the original text.  Nothing here is cached or shared between texts, and
parser exceptions propagate to the caller.

Citation labels are blanked (same length) before parsing, so ``ParsedText.doc``
has the original offsets but not the label characters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any
import unicodedata

from .config import ConfigError, V2Config


IDENTITY_RULE_VERSION = "v1"

_CITATION_PATTERNS = (
    # Explicit labels, anywhere: [Source: Ben Lin]
    re.compile(r"[\[(]\s*(?:source|sources|ref|reference|citation|cite)\s*:[^\[\]()]*[\])]", re.I),
    # Numeric markers: [1], [2, 3]
    re.compile(r"\[\s*\d+(?:\s*[,-]\s*\d+)*\s*\]"),
    # Trailing bracket label: "... signed [Ben Lin]."
    re.compile(r"\[[^\[\]]*\](?=(?:\s*\[[^\[\]]*\])*\s*(?:[.!?;]|$))"),
    # Author/year: (Smith, 2020), (Lee et al. 2019)
    re.compile(
        r"\(\s*[A-Z][\w'’-]*(?:\s+(?:et al\.?|(?:and|&)\s+[A-Z][\w'’-]*))?,?"
        r"\s+(?:19|20)\d{2}[a-z]?\s*\)"
    ),
)

_NAME_ENTITIES = frozenset(
    {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW"}
)
_QUANTITY_ENTITIES = frozenset(
    {"DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY", "MONEY", "PERCENT"}
)
_PRONOUNS = frozenset(
    "i me my mine we us our ours you your yours he him his she her hers it its "
    "they them their theirs this these those".split()
)
_IMPERSONAL_VERBS = frozenset({"rain", "snow", "hail", "drizzle", "seem", "appear", "happen"})
_EXCLUSIVITY = frozenset({"only", "sole", "solely", "exclusively", "alone"})
_NEGATIONS = frozenset({"no", "not", "never", "n't", "neither", "nor"})
_SUBJECT_DEPS = frozenset({"nsubj", "nsubjpass", "csubj", "csubjpass"})
_NOUN_MODIFIER_DEPS = frozenset({"compound", "nmod", "amod", "npadvmod", "poss"})
_ORGANIZATION_PREPS = frozenset({"at", "of"})


@dataclass(frozen=True)
class Cue:
    kind: str  # "negation" | "exclusivity" | "modality"
    token_index: int
    span: tuple[int, int]
    text: str


@dataclass(frozen=True)
class Role:
    slot: str  # agent, patient, recipient, subject, complement, org, holder, prep:<p>, ...
    head_index: int
    mention: str
    key: str
    span: tuple[int, int]
    kind: str  # "named" | "common" | "pronoun"
    attachment: tuple[str, ...]  # noun lemmas between the predicate and the mention
    rule: str
    ambiguity: str | None = None


@dataclass(frozen=True)
class Clause:
    id: int
    sentence_index: int
    head_index: int
    lemma: str
    span: tuple[int, int]
    relation: str
    parent: int | None
    factuality: str  # asserted | embedded | controlled | hypothetical | modal
    token_indices: tuple[int, ...]  # own tokens, excluding child clauses
    roles: tuple[Role, ...]
    cues: tuple[Cue, ...]


@dataclass(frozen=True)
class AliasLink:
    other: str
    rule: str
    span: tuple[int, int]


@dataclass(frozen=True)
class ParsedText:
    text: str
    doc: Any
    clauses: tuple[Clause, ...]
    citation_spans: tuple[tuple[int, int], ...]
    mentions: tuple[tuple[int, int, int], ...]  # (start, end, head token index) of names


def name_key(text: str) -> str:
    """Normalize a full name without removing any internal word boundary."""

    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    words = normalized.split()
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    joined = " ".join(words)
    return joined[:-2] if joined.endswith("'s") else joined


def _citation_spans(text: str) -> tuple[tuple[int, int], ...]:
    spans = sorted(m.span() for pattern in _CITATION_PATTERNS for m in pattern.finditer(text))
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return tuple(merged)


def _is_quantity(token) -> bool:
    return token.like_num or token.ent_type_ in _QUANTITY_ENTITIES


def _names(doc) -> list[tuple[int, int]]:
    """Token ranges of named mentions: proper-noun runs widened by named spans."""

    marked: set[int] = set()
    joins: set[int] = set()  # i such that tokens i-1 and i belong to one mention
    for entity in doc.ents:
        start = entity.start
        while start < entity.end and doc[start].dep_ == "det":
            start += 1
        span = doc[start : entity.end]
        if (
            entity.label_ not in _NAME_ENTITIES
            or not len(span)
            or span.root.pos_ != "PROPN"
            or any(t.lower_ in {"and", "or", ",", "(", ")"} for t in span)
        ):
            continue
        marked.update(range(start, entity.end))
        joins.update(range(start + 1, entity.end))
    for token in doc:
        if token.pos_ == "PROPN" and not _is_quantity(token):
            marked.add(token.i)
    for i in marked:
        previous = i - 1
        if previous in marked and (
            doc[previous].head.i == i and doc[previous].dep_ == "compound"
            or doc[i].head.i == previous and doc[i].dep_ == "compound"
        ):
            joins.add(i)
    ranges: list[tuple[int, int]] = []
    for i in sorted(marked):
        if ranges and ranges[-1][1] == i and i in joins:
            ranges[-1] = (ranges[-1][0], i + 1)
        else:
            ranges.append((i, i + 1))
    return ranges


class _Builder:
    def __init__(self, doc, text: str) -> None:
        self.doc = doc
        self.text = text
        self.mention_of: dict[int, tuple[int, int]] = {}  # head token -> token range
        self.inside: set[int] = set()
        for start, end in _names(doc):
            head = doc[start:end].root
            self.mention_of[head.i] = (start, end)
            self.inside.update(i for i in range(start, end) if i != head.i)
        self.descriptors = self._descriptors()
        self.predicates = self._predicates()

    # -- structure ---------------------------------------------------------

    def _is_name(self, token) -> bool:
        return token.i in self.mention_of

    def _descriptors(self) -> set[int]:
        """Common nouns that assert a description of a named participant."""

        found: set[int] = set()
        for token in self.doc:
            if token.dep_ == "appos":
                head = token.head
                if self._is_name(head) and token.pos_ == "NOUN":
                    found.add(token.i)
                elif self._is_name(token) and head.pos_ == "NOUN":
                    found.add(head.i)
                elif self._genitive_anchor(token) is not None:
                    found.add(self._genitive_anchor(token).i)
            elif token.dep_ == "attr" and token.pos_ == "NOUN" and token.head.lemma_ == "be":
                if any(c.dep_ == "nsubj" and self._is_name(c) for c in token.head.children):
                    found.add(token.i)
        return found

    def _genitive_anchor(self, token):
        """'The director of Vale, Ada Lin,' parsed as Lin appos Vale: return 'director'."""

        head = token.head
        if not (token.dep_ == "appos" and self._is_name(token) and self._is_name(head)):
            return None
        prep = head.head
        if head.dep_ != "pobj" or prep.lower_ != "of" or prep.head.pos_ != "NOUN":
            return None
        between = self.doc[head.i + 1 : token.i]
        return prep.head if any(t.text == "," for t in between) else None

    def _predicates(self) -> set[int]:
        heads: set[int] = set()
        for token in self.doc:
            if token.pos_ == "VERB" or (token.pos_ == "AUX" and token.dep_ not in {"aux", "auxpass"}):
                heads.add(token.i)
            elif token.dep_ == "ROOT" and not token.is_punct and not token.is_space:
                heads.add(token.i)
        return heads

    def factuality(self, token) -> str:
        while True:
            if any(c.dep_ == "aux" and c.tag_ == "MD" for c in token.children):
                return "modal"
            if token.dep_ == "xcomp":
                return "controlled"
            if token.dep_ == "advcl" and any(
                c.dep_ == "mark" and c.lower_ in {"if", "unless", "whether"} for c in token.children
            ):
                return "hypothetical"
            if token.dep_ == "ccomp":
                low, high = sorted((token.i, token.head.i))
                if not any(t.text == ";" for t in self.doc[low:high]):
                    return "embedded"
            if token.head.i == token.i:
                return "asserted"
            token = token.head

    # -- attachment --------------------------------------------------------

    def attach(self, token, seen: frozenset = frozenset()):
        """Yield ``(predicate index, slot, attachment, ambiguity)`` for a participant."""

        if token.i in seen:
            return
        seen = seen | {token.i}
        head, dep = token.head, token.dep_

        if token.tag_ in {"WP", "WDT"}:
            return
        if dep == "conj":
            ambiguity = None
            if any(c.dep_ == "cc" and c.lower_ in {"or", "nor"} for c in head.children) or any(
                c.dep_ == "cc" and c.lower_ in {"or", "nor"} for c in token.children
            ):
                ambiguity = "disjunction"
            for pred, slot, context, inherited in self.attach(head, seen):
                yield pred, slot, context, inherited or ambiguity
            return
        if any(c.dep_ == "cc" and c.lower_ in {"or", "nor"} for c in token.children):
            for pred, slot, context, _ in self._attach_head(token, head, dep, seen):
                yield pred, slot, context, "disjunction"
            return
        yield from self._attach_head(token, head, dep, seen)

    def _attach_head(self, token, head, dep, seen):
        if dep in _SUBJECT_DEPS:
            if head.lemma_ == "be":
                described = [c for c in head.children if c.i in self.descriptors]
                if described and self._is_name(token):
                    for descriptor in described:
                        yield descriptor.i, "holder", (), None
                    return
                yield head.i, "subject", (), None
            else:
                yield head.i, "patient" if dep.endswith("pass") else "agent", (), None
        elif dep in {"dobj", "oprd"}:
            yield head.i, "patient", (), None
        elif dep in {"dative", "iobj"} and token.pos_ != "ADP":
            yield head.i, "recipient", (), None
        elif dep in {"attr", "acomp"}:
            yield head.i, "complement", (), None
        elif dep == "pobj":
            yield from self._attach_prep(token, head, seen)
        elif dep == "appos":
            yield from self._attach_appos(token, head, seen)
        elif dep in _NOUN_MODIFIER_DEPS and head.pos_ in {"NOUN", "PROPN"}:
            if head.i in self.descriptors:
                yield head.i, "org", (), None
                return
            noun = head.lemma_.casefold()
            for pred, slot, context, ambiguity in self.attach(head, seen):
                yield pred, slot, context + (noun,), ambiguity
        elif dep == "ROOT" and self._is_name(token):
            yield token.i, "mention", (), "fragment without a predicate"
        elif dep != "ROOT":
            yield head.i, f"dep:{dep}", (), f"unhandled attachment {dep}"

    def _attach_prep(self, token, prep, seen):
        governor = prep.head
        marker = prep.lower_
        if prep.dep_ == "agent":
            yield governor.i, "agent", (), None
        elif prep.dep_ == "dative":
            yield governor.i, "recipient", (), None
        elif governor.i in self.descriptors:
            slot = "org" if marker in _ORGANIZATION_PREPS else f"prep:{marker}"
            yield governor.i, slot, (), None
        elif governor.pos_ in {"VERB", "AUX"}:
            sisters = [c for c in governor.children if c.i in self.descriptors]
            if sisters and marker in _ORGANIZATION_PREPS:
                yield sisters[0].i, "org", (), None
            else:
                slot = "recipient" if marker == "to" else f"prep:{marker}"
                yield governor.i, slot, (), None
        else:
            noun = governor.lemma_.casefold()
            for pred, slot, context, ambiguity in self.attach(governor, seen):
                yield pred, slot, context + (noun, f"prep:{marker}"), ambiguity

    def _attach_appos(self, token, head, seen):
        anchor = self._genitive_anchor(token)
        if anchor is not None:
            yield anchor.i, "holder", (), None
            yield from self.attach(anchor, seen)
        elif token.i in self.descriptors:
            return
        elif head.i in self.descriptors and self._is_name(token):
            yield head.i, "holder", (), None
            yield from self.attach(head, seen)
        elif self._is_name(head) and self._is_name(token):
            for pred, slot, context, ambiguity in self.attach(head, seen):
                if _is_expansion(self._mention_text(head), self._mention_text(token)):
                    yield pred, f"{slot}/alias", context, ambiguity
                else:
                    yield pred, slot, context, ambiguity or "unexplained apposition"
        else:
            yield from self.attach(head, seen)

    # -- records -----------------------------------------------------------

    def _mention_text(self, token) -> str:
        return self._role_text(token)[0]

    def _role_text(self, token) -> tuple[str, tuple[int, int]]:
        start, end = self.mention_of.get(token.i, (token.i, token.i + 1))
        if self.doc[end - 1].tag_ == "POS":
            end -= 1
        span = (self.doc[start].idx, self.doc[end - 1].idx + len(self.doc[end - 1]))
        return self.text[slice(*span)], span

    def _participants(self):
        """Yield ``(token, kind)`` for every potential role filler."""

        for token in self.doc:
            if token.i in self.inside:
                continue
            if self._is_name(token):
                yield token, "named"
            elif token.lower_ in _PRONOUNS and token.pos_ in {"PRON", "DET"}:
                if token.dep_ in {"det", "expl"}:
                    continue
                if token.lower_ == "it" and token.head.lemma_ in _IMPERSONAL_VERBS:
                    continue
                yield token, "pronoun"
            elif token.pos_ == "NOUN" and token.dep_ in (
                _SUBJECT_DEPS | {"dobj", "pobj", "dative", "attr"}
            ):
                yield token, "common"

    def roles(self) -> dict[int, list[Role]]:
        roles: dict[int, list[Role]] = {index: [] for index in self.predicates}
        roles.update({index: [] for index in self.descriptors})

        def add(pred, slot, context, ambiguity, token, kind, rule):
            mention, span = self._role_text(token)
            key = name_key(mention) if kind == "named" else token.lemma_.casefold()
            role = Role(slot, token.i, mention, key, span, kind, context, rule, ambiguity)
            bucket = roles.setdefault(pred, [])
            if role not in bucket:
                bucket.append(role)

        for token, kind in self._participants():
            for pred, slot, context, ambiguity in self.attach(token):
                add(pred, slot, context, ambiguity, token, kind, f"dep:{token.dep_}")

        # Relative pronouns hand their slot to the antecedent.
        for token in self.doc:
            if token.tag_ not in {"WP", "WDT"} or token.head.dep_ != "relcl":
                continue
            antecedent = token.head.head
            kind = "named" if self._is_name(antecedent) else "common"
            slot = {"nsubj": "agent", "nsubjpass": "patient", "dobj": "patient"}.get(token.dep_)
            if slot is not None:
                if token.head.lemma_ == "be":
                    slot = "subject"
                add(token.head.i, slot, (), None, antecedent, kind, "relative")

        # A name described by an appositive is the holder of that description.
        for index in sorted(self.descriptors):
            noun = self.doc[index]
            if noun.dep_ == "appos" and self._is_name(noun.head):
                add(index, "holder", (), None, noun.head, "named", "apposition")

        # Coordinated predicates inherit a uniquely shared subject.
        for index in sorted(self.predicates):
            token = self.doc[index]
            if token.dep_ != "conj" or any(c.dep_ in _SUBJECT_DEPS for c in token.children):
                continue
            parent = token.head
            subjects = [c for c in parent.children if c.dep_ in _SUBJECT_DEPS]
            if len(subjects) != 1:
                continue
            passive = any(c.dep_ in {"auxpass", "agent"} for c in token.children)
            if passive != subjects[0].dep_.endswith("pass"):
                continue
            slot = "patient" if passive else ("subject" if token.lemma_ == "be" else "agent")
            group = [subjects[0], *subjects[0].conjuncts]
            for subject in group:
                if subject.i in self.inside:
                    continue
                kind = (
                    "named"
                    if self._is_name(subject)
                    else "pronoun" if subject.lower_ in _PRONOUNS else "common"
                )
                add(index, slot, (), None, subject, kind, "shared subject")
        return roles

    def cues(self, indices) -> tuple[Cue, ...]:
        found: list[Cue] = []
        for i in indices:
            token = self.doc[i]
            if token.dep_ == "neg" or token.lower_ in _NEGATIONS:
                kind = "negation"
            elif token.lower_ in _EXCLUSIVITY:
                kind = "exclusivity"
            elif token.tag_ == "MD":
                kind = "modality"
            else:
                continue
            found.append(Cue(kind, i, (token.idx, token.idx + len(token)), token.text))
        return tuple(found)

    def clauses(self) -> tuple[Clause, ...]:
        roles = self.roles()
        heads = sorted(index for index in roles if roles[index] or index in self.predicates)
        ids = {head: number for number, head in enumerate(heads)}
        sentences = {t.i: n for n, sentence in enumerate(self.doc.sents) for t in sentence}

        owner: dict[int, int] = {}
        for token in self.doc:
            current = token
            while current.i not in ids and current.head.i != current.i:
                current = current.head
            if current.i in ids:
                owner[token.i] = current.i

        clauses = []
        for head in heads:
            token = self.doc[head]
            parent, current = None, token
            while current.head.i != current.i:
                current = current.head
                if current.i in ids:
                    parent = ids[current.i]
                    break
            own = tuple(i for i, owned_by in owner.items() if owned_by == head)
            covered = own or (head,)
            first, last = self.doc[min(covered)], self.doc[max(covered)]
            lemma = token.lemma_.casefold()
            # Negation and modality of a copula govern the description it asserts.
            cue_indices = set(own)
            if head in self.descriptors and token.dep_ == "attr":
                cue_indices.update(c.i for c in token.head.children if c.dep_ in {"neg", "aux"})
            relation = token.dep_.casefold()
            clauses.append(
                Clause(
                    id=ids[head],
                    sentence_index=sentences[head],
                    head_index=head,
                    lemma=lemma,
                    span=(first.idx, last.idx + len(last)),
                    relation="descriptor" if head in self.descriptors else relation,
                    parent=parent,
                    factuality=self.factuality(token),
                    token_indices=own,
                    roles=tuple(sorted(roles[head], key=lambda r: (r.span, r.slot))),
                    cues=self.cues(sorted(cue_indices)),
                )
            )
        return tuple(clauses)


def parse_text(text: str, nlp, config: V2Config) -> ParsedText:
    """Parse one text into flat clause records; failures propagate."""

    if config.rule_versions["identity"] != IDENTITY_RULE_VERSION:
        raise ConfigError(
            f"unsupported identity rule version: {config.rule_versions['identity']}"
        )
    citations = _citation_spans(text)
    masked = text
    for start, end in citations:
        masked = masked[:start] + " " * (end - start) + masked[end:]
    doc = nlp(masked)
    for annotation in ("DEP", "TAG", "POS", "LEMMA"):
        if len(doc) and not doc.has_annotation(annotation):
            raise ValueError(f"parser output is missing the {annotation} annotation")
    builder = _Builder(doc, text)
    mentions = []
    for head in sorted(builder.mention_of):
        _, span = builder._role_text(doc[head])
        mentions.append((*span, head))
    return ParsedText(text, doc, builder.clauses(), citations, tuple(mentions))


def _is_expansion(first: str, second: str) -> bool:
    """True when one name is the written acronym of the other."""

    short, long = sorted((first.strip(), second.strip()), key=len)
    words = [w for w in long.split() if w[:1].isupper()]
    return (
        len(short) > 1
        and short.isupper()
        and len(words) > 1
        and short == "".join(w[0] for w in words)
    )


def is_acronym_expansion(first: str, second: str) -> bool:
    """True when two names could be one written initialism and its long form.

    Broader than alias establishment (dotted short forms, initials that include
    connector words); use it only to *withhold* a claim of distinctness.
    """

    short, long = sorted((first.strip(), second.strip()), key=len)
    short = short.replace(".", "")
    words = long.replace("-", " ").split()
    if len(words) > 1 and words[0].casefold() == "the":
        words = words[1:]
    return (
        len(short) > 1
        and short.isupper()
        and len(words) > 1
        and short
        in (
            "".join(w[0] for w in words if w[:1].isupper()),
            "".join(w[0] for w in words).upper(),
        )
    )


_CALLED = re.compile(
    r"\s*(?:[,(]\s*(?:(?:who|which)\s+(?:is|was)\s+)?|(?:is|was)\s+)"
    r"(?:(?:also|formerly|previously)\s+)?(?:known\s+as|called)\s+",
    re.I,
)
_FORMERLY = re.compile(r"\s*[,(]\s*formerly\s+", re.I)


def _collect_alias_candidates(parsed: ParsedText) -> dict[str, dict[str, AliasLink]]:
    """Every alias link each name has in this text, ambiguous or not."""

    text, doc = parsed.text, parsed.doc
    candidates: dict[str, dict[str, AliasLink]] = {}

    def add(first: str, second: str, rule: str, span: tuple[int, int]) -> None:
        a, b = name_key(first), name_key(second)
        if a != b:
            candidates.setdefault(a, {}).setdefault(b, AliasLink(b, rule, span))
            candidates.setdefault(b, {}).setdefault(a, AliasLink(a, rule, span))

    factual = {c.head_index: c.factuality for c in parsed.clauses}

    def asserted(head: int) -> bool:
        token = doc[head]
        while token.i not in factual and token.head.i != token.i:
            token = token.head
        return factual.get(token.i, "asserted") == "asserted"

    mentions = parsed.mentions
    for (start, end, head), (next_start, next_end, next_head) in zip(mentions, mentions[1:]):
        first, second = text[start:end], text[next_start:next_end]
        between = text[end:next_start]
        if not asserted(head):
            continue
        if between.strip() == "(" and text[next_end : next_end + 1] == ")":
            if _is_expansion(first, second):
                add(first, second, "parenthetical expansion", (start, next_end + 1))
        elif _CALLED.fullmatch(between) or _FORMERLY.fullmatch(between):
            add(first, second, "explicit alias cue", (start, next_end))
        elif between.strip().lower() in {"is", "was"}:
            verb = doc[head].head
            if (
                doc[head].dep_ == "nsubj"
                and doc[next_head].head.i == verb.i
                and doc[next_head].dep_ == "attr"
                and not any(c.dep_ in {"neg", "aux"} for c in verb.children)
            ):
                add(first, second, "name copula", (start, next_end))

    return candidates


def passage_ambiguous_names(parsed: ParsedText) -> frozenset[str]:
    """Name keys that this one text links to more than one other name (§8.4)."""

    return frozenset(
        key for key, links in _collect_alias_candidates(parsed).items() if len(links) > 1
    )


def passage_aliases(parsed: ParsedText) -> Mapping[str, AliasLink]:
    """Direct, unambiguous symmetric alias links stated inside this one text.

    A name linked to more than one other name is ambiguous and gets no link.
    There is no transitive closure.
    """

    candidates = _collect_alias_candidates(parsed)
    return MappingProxyType(
        {
            key: next(iter(links.values()))
            for key, links in candidates.items()
            if len(links) == 1 and len(candidates[next(iter(links))]) == 1
        }
    )
