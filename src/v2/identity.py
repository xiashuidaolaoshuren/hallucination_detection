"""Essential identity: bind every asserted named role against one passage (§8.4)."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from .config import V2Config
from .numeric_extract import _EMPLOYMENT_GENERIC_NOUNS, _SUBGROUP_CANONICAL
from .observations import Identity, IdentityBinding
from .parsing import (
    AliasLink,
    Clause,
    ParsedText,
    Role,
    parse_text,
    passage_aliases,
    passage_ambiguous_names,
)


PRONOUN_ROLE_PREFIX = "pronoun:"

# Bounded relation equivalents shared with numeric relation binding (§§8.4, 9.2).
_FOUNDING_LEMMAS = frozenset({"found", "establish", "incorporate"})
_POSSESSION_LEMMAS = frozenset({"have", "retain", "maintain", "keep"})
_EMPLOYMENT_NOUNS = _EMPLOYMENT_GENERIC_NOUNS | _SUBGROUP_CANONICAL.keys()


def _clause_relation_key(clause: Clause) -> str:
    """The relation a clause asserts, folding only the listed equivalents."""

    patients = [role for role in clause.roles if role.slot == "patient"]
    if clause.lemma in _FOUNDING_LEMMAS and all(role.kind != "common" for role in patients):
        return "found"
    if clause.lemma in _POSSESSION_LEMMAS and any(
        role.kind == "common" and role.key in _EMPLOYMENT_NOUNS for role in patients
    ):
        return "employ"
    return clause.lemma


def role_label(clause: Clause, role: Role) -> str:
    """Stable predicate/slot/event-context key, free of occurrence offsets."""

    label = f"{clause.lemma}:{role.slot}"
    if role.attachment:
        label += "/" + "/".join(role.attachment)
    return PRONOUN_ROLE_PREFIX + label if role.kind == "pronoun" else label


def match_role(
    claim_role: Role,
    passage_role: Role,
    aliases: Mapping[str, AliasLink],
    passage_text: str,
    ambiguous_keys: Collection[str] = (),
) -> tuple[bool, str | None]:
    """Return ``(matched, alias_basis)`` for two named roles in compatible slots."""

    if passage_role.kind != "named" or passage_role.ambiguity is not None:
        return False, None
    if passage_role.key in ambiguous_keys or claim_role.key in ambiguous_keys:
        return False, None
    slot = claim_role.slot.removesuffix("/alias")
    if (passage_role.slot, passage_role.attachment) != (slot, claim_role.attachment):
        return False, None
    # A claim-stated alias needs the passage to establish the link itself.
    if passage_role.key == claim_role.key and not claim_role.slot.endswith("/alias"):
        return True, None
    link = aliases.get(passage_role.key)
    if link is None or link.other != claim_role.key:
        return False, None
    start, end = link.span
    return True, f"{link.rule}: {passage_text[start:end]!r} [{start}:{end}]"


def _bind_clause(
    clause: Clause,
    roles: list[Role],
    passage: ParsedText,
    aliases: Mapping[str, AliasLink],
    ambiguous_keys: Collection[str],
) -> list[IdentityBinding]:
    """Bind one claim assertion using a single passage clause as evidence."""

    relation = _clause_relation_key(clause)
    frames = [
        candidate
        for candidate in passage.clauses
        if _clause_relation_key(candidate) == relation
        and candidate.factuality in ("asserted", clause.factuality)
    ]
    best_matches: dict[int, tuple[Role, str | None]] = {}
    best_frame: Clause | None = None
    for frame in frames:
        matches: dict[int, tuple[Role, str | None]] = {}
        for position, role in enumerate(roles):
            if role.kind != "named" or role.ambiguity is not None:
                continue
            for other in frame.roles:
                matched, basis = match_role(role, other, aliases, passage.text, ambiguous_keys)
                if matched:
                    matches[position] = (other, basis)
                    break
        if len(matches) > len(best_matches):
            best_matches, best_frame = matches, frame

    bindings = []
    for position, role in enumerate(roles):
        label = role_label(clause, role)
        if position in best_matches:
            other, basis = best_matches[position]
            rule = "alias" if basis else "exact full name"
            bindings.append(
                IdentityBinding(
                    label,
                    role.span,
                    True,
                    other.span,
                    role.mention,
                    passage.text[slice(*other.span)],
                    basis,
                    f"{rule} in the same role of '{best_frame.lemma}' at {best_frame.span}",
                )
            )
            continue
        if role.kind == "pronoun":
            reason = "referential pronoun has no claim-local antecedent"
        elif role.ambiguity is not None:
            reason = f"ambiguous claim binding: {role.ambiguity}"
        elif role.key in ambiguous_keys:
            reason = "the passage gives this name competing referents"
        elif not frames:
            reason = f"no compatible '{clause.lemma}' assertion in the passage"
        else:
            reason = f"no matching name in this role of one '{clause.lemma}' assertion"
        bindings.append(IdentityBinding(label, role.span, False, mention=role.mention, reason=reason))
    return bindings


def resolve_identity(claim_text: str, passage_text: str, nlp, config: V2Config) -> Identity:
    """Resolve every asserted participant of the original claim against one passage."""

    claim = parse_text(claim_text, nlp, config)
    passage = parse_text(passage_text, nlp, config)
    aliases = passage_aliases(passage)
    ambiguous = passage_ambiguous_names(passage)

    unique: dict[tuple[str, str], IdentityBinding] = {}
    for clause in claim.clauses:
        roles = [role for role in clause.roles if role.kind != "common"]
        if not roles:
            continue
        bound = _bind_clause(clause, roles, passage, aliases, ambiguous)
        for role, binding in zip(roles, bound):
            key = (binding.role, role.key)
            # A repeated assertion counts once; any unresolved occurrence is kept.
            if key not in unique or (unique[key].resolved and not binding.resolved):
                unique[key] = binding
    bindings = tuple(unique.values())
    return Identity(all(binding.resolved for binding in bindings), bindings)
