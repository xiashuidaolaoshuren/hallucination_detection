"""Role binding and essential identity (T4, HD-V2-001 §§8.4, 9.2)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import subprocess
import sys

import pytest

from src.v2 import ConfigError, load_v2_config
from src.v2.identity import resolve_identity
from src.v2.parsing import parse_text, passage_aliases


ROOT = Path(__file__).resolve().parents[3]
CONFIG = load_v2_config(ROOT / "config.yaml")
SIGNED = "Ada Lin signed the Vale agreement."


@pytest.fixture(scope="module")
def nlp():
    spacy = pytest.importorskip("spacy")
    return spacy.load("en_core_web_sm")


def bind(nlp, claim: str, passage: str):
    return resolve_identity(claim, passage, nlp, CONFIG)


def unresolved(identity) -> set[str]:
    return {b.mention for b in identity.bindings if not b.resolved}


def resolved(identity) -> set[str]:
    return {b.mention for b in identity.bindings if b.resolved}


def test_exact_roles_resolve_with_original_spans(nlp) -> None:
    passage = "In May, Ada Lin signed the Vale agreement."
    identity = bind(nlp, SIGNED, passage)

    assert identity.all_resolved
    assert resolved(identity) == {"Ada Lin", "Vale"}
    assert len(identity.bindings) == 2
    for binding in identity.bindings:
        assert SIGNED[slice(*binding.claim_span)] == binding.mention
        assert passage[slice(*binding.passage_span)] == binding.matched_text
        assert binding.alias_basis is None
        assert binding.reason


@pytest.mark.hd("HD-039")
@pytest.mark.parametrize(
    "claim, passage",
    [
        (SIGNED, "Lin signed the Vale agreement."),
        (
            "Ada Lin signed the Vale agreement during the public meeting",
            "Lin gladly signed the Vale agreement during the public meeting",
        ),
    ],
)
def test_surname_alone_leaves_signer_unresolved(nlp, claim, passage) -> None:
    identity = bind(nlp, claim, passage)

    assert not identity.all_resolved
    assert unresolved(identity) == {"Ada Lin"}
    assert resolved(identity) == {"Vale"}


@pytest.mark.parametrize(
    "passage",
    ["A. Lin signed the Vale agreement.", "Ben Lin signed the Vale agreement."],
)
def test_initials_or_shared_surname_do_not_establish_identity(nlp, passage) -> None:
    assert unresolved(bind(nlp, SIGNED, passage)) == {"Ada Lin"}


@pytest.mark.hd("HD-040")
@pytest.mark.parametrize(
    "passage",
    [
        "International Business Machines (IBM) opened a lab.",
        "IBM (International Business Machines) opened a lab.",
    ],
)
def test_local_parenthetical_expansion_establishes_alias(nlp, passage) -> None:
    claim = (
        "IBM opened a lab."
        if passage.startswith("International")
        else "International Business Machines opened a lab."
    )
    identity = bind(nlp, claim, passage)

    assert identity.all_resolved
    (binding,) = identity.bindings
    assert binding.alias_basis is not None
    assert "parenthetical" in binding.alias_basis
    assert passage[slice(*binding.passage_span)] == binding.matched_text


@pytest.mark.hd("HD-040")
def test_acronym_without_local_expansion_is_unresolved(nlp) -> None:
    identity = bind(nlp, "IBM opened a lab.", "International Business Machines opened a lab.")

    assert unresolved(identity) == {"IBM"}


@pytest.mark.hd("HD-040")
def test_expansion_from_another_passage_is_not_carried_over(nlp) -> None:
    claim = "International Business Machines opened a lab."
    assert bind(nlp, claim, "International Business Machines (IBM) opened a lab.").all_resolved
    assert not bind(nlp, claim, "IBM opened a lab.").all_resolved


@pytest.mark.parametrize(
    "passage",
    [
        "Ada King, also known as Ada Lin, signed the Vale agreement.",
        "Ada King is Ada Lin. Ada King signed the Vale agreement.",
    ],
)
def test_explicit_local_alias_links_resolve(nlp, passage) -> None:
    identity = bind(nlp, SIGNED, passage)

    assert identity.all_resolved
    assert any(b.alias_basis for b in identity.bindings)


@pytest.mark.parametrize(
    "passage",
    [
        "Ada King is not Ada Lin. Ada King signed the Vale agreement.",
        "Ada King may be known as Ada Lin. Ada King signed the Vale agreement.",
        "Ada King, Ada Lin and Ben Ho met. Ada King signed the Vale agreement.",
        "Ada King, also known as Ada Lin, sang. Ada King, also known as Ada Ray, "
        "signed the Vale agreement.",
        "Ada Lin sang. Ada King signed the Vale agreement.",
    ],
)
def test_weak_negated_or_colliding_links_are_not_aliases(nlp, passage) -> None:
    assert "Ada Lin" in unresolved(bind(nlp, SIGNED, passage))


def test_alias_in_claim_is_not_evidence(nlp) -> None:
    identity = bind(
        nlp,
        "Ada Lin, also known as Ada King, signed the Vale agreement.",
        "Ada King signed the Vale agreement.",
    )

    assert "Ada Lin" in unresolved(identity)


def test_alias_definition_alone_does_not_fill_a_role(nlp) -> None:
    identity = bind(nlp, SIGNED, "Ada Lin is Ada King.")

    assert not identity.all_resolved


@pytest.mark.hd("HD-041")
def test_unsupported_asserted_affiliation_is_unresolved(nlp) -> None:
    claim = "Ada Lin, a director at Vale, signed the Oslo agreement."
    identity = bind(nlp, claim, "Ada Lin signed the Oslo agreement.")

    assert not identity.all_resolved
    assert "Vale" in unresolved(identity)
    assert "Oslo" in resolved(identity)
    assert len(identity.bindings) == 4


@pytest.mark.hd("HD-041")
@pytest.mark.parametrize(
    "passage",
    [
        "Ada Lin signed the Oslo agreement. Ada Lin is a director at Vale.",
        "Vale's director Ada Lin signed the Oslo agreement.",
        "The director of Vale, Ada Lin, signed the Oslo agreement.",
        "Ada Lin, a director of Vale, signed the Oslo agreement.",
    ],
)
def test_affiliation_evidenced_elsewhere_in_the_same_passage(nlp, passage) -> None:
    claim = "Ada Lin, a director at Vale, signed the Oslo agreement."

    assert bind(nlp, claim, passage).all_resolved


@pytest.mark.hd("HD-041")
@pytest.mark.parametrize(
    "claim",
    [
        "[Source: Ben Ho] Ada Lin signed the Vale agreement.",
        "Ada Lin signed the Vale agreement [Ben Ho].",
        "Ada Lin signed the Vale agreement (Smith, 2020).",
    ],
)
def test_citation_only_names_are_not_asserted_roles(nlp, claim) -> None:
    identity = bind(nlp, claim, SIGNED)

    assert identity.all_resolved
    assert resolved(identity) == {"Ada Lin", "Vale"}


def test_citation_in_passage_is_not_evidence(nlp) -> None:
    identity = bind(nlp, SIGNED, "The Vale agreement was signed [Source: Ada Lin].")

    assert unresolved(identity) == {"Ada Lin"}


def test_roles_are_not_mixed_across_evidence_frames(nlp) -> None:
    identity = bind(nlp, "Ada Lin signed Vale.", "Ada Lin signed Oslo; Ben Ho signed Vale.")

    assert not identity.all_resolved
    assert len(resolved(identity)) == 1


def test_swapped_roles_do_not_resolve(nlp) -> None:
    identity = bind(nlp, "Ada Lin thanked Ben Ho.", "Ben Ho thanked Ada Lin.")

    assert unresolved(identity) == {"Ada Lin", "Ben Ho"}


def test_passive_voice_binds_the_same_roles(nlp) -> None:
    assert bind(nlp, SIGNED, "The Vale agreement was signed by Ada Lin.").all_resolved


@pytest.mark.parametrize(
    "passage",
    [
        "Ben Ho said Ada Lin signed the Vale agreement.",
        "If Ada Lin signed the Vale agreement, Ben Ho gained.",
        "Ada Lin may sign the Vale agreement.",
        "Ada Lin wanted to sign the Vale agreement.",
    ],
)
def test_reported_or_hypothetical_events_are_not_unconditional_facts(nlp, passage) -> None:
    assert not bind(nlp, SIGNED, passage).all_resolved


def test_conjoined_participants_are_each_required(nlp) -> None:
    identity = bind(nlp, "Ada Lin and Ben Ho signed the deal.", "Ada Lin signed the deal.")

    assert resolved(identity) == {"Ada Lin"}
    assert unresolved(identity) == {"Ben Ho"}


def test_coordinated_predicate_inherits_the_shared_subject(nlp) -> None:
    claim = "Ada Lin met Ben Ho and signed the Vale agreement."
    identity = bind(nlp, claim, "Ada Lin met Ben Ho. Ada Lin signed the Vale agreement.")

    assert identity.all_resolved
    assert len(identity.bindings) == 4


def test_relative_clause_binds_its_antecedent(nlp) -> None:
    claim = "Ada Lin, who founded Vale, signed the deal."

    assert bind(nlp, claim, "Ada Lin founded Vale. Ada Lin signed the deal.").all_resolved
    assert "Vale" in unresolved(bind(nlp, claim, "Ada Lin signed the deal."))


def test_disjunction_is_unresolved(nlp) -> None:
    claim = "Ada Lin or Ben Ho signed the deal."
    identity = bind(nlp, claim, claim)

    assert unresolved(identity) == {"Ada Lin", "Ben Ho"}


def test_referential_pronoun_is_an_unresolved_tagged_role(nlp) -> None:
    identity = bind(nlp, "He signed the Vale agreement.", SIGNED)

    assert not identity.all_resolved
    (pronoun,) = [b for b in identity.bindings if b.role.startswith("pronoun:")]
    assert pronoun.mention == "He" and not pronoun.resolved


@pytest.mark.parametrize("claim", ["It rained.", "Rain falls.", "The company hired 20 people."])
def test_expletives_generics_and_quantities_are_not_identities(nlp, claim) -> None:
    identity = bind(nlp, claim, claim)

    assert identity.all_resolved
    assert identity.bindings == ()


def test_repeated_assertion_counts_once(nlp) -> None:
    identity = bind(nlp, f"{SIGNED} {SIGNED}", SIGNED)

    assert len(identity.bindings) == 2


def test_parsed_text_keeps_offsets_and_clause_structure(nlp) -> None:
    text = "Ada Lin did not sign the Vale agreement [Source: Ben Ho]."
    parsed = parse_text(text, nlp, CONFIG)

    assert parsed.text == text
    assert [text[slice(*span)] for span in parsed.citation_spans] == ["[Source: Ben Ho]"]
    (clause,) = [c for c in parsed.clauses if c.lemma == "sign"]
    assert {cue.kind for cue in clause.cues} == {"negation"}
    assert {r.mention for r in clause.roles if r.kind == "named"} == {"Ada Lin", "Vale"}
    for role in clause.roles:
        assert text[slice(*role.span)] == role.mention
    assert parsed.doc[clause.head_index].lemma_ == "sign"
    with pytest.raises(dataclasses.FrozenInstanceError):
        clause.lemma = "other"  # type: ignore[misc]


def test_passage_aliases_are_symmetric_and_cite_the_definition(nlp) -> None:
    text = "International Business Machines (IBM) opened a lab."
    aliases = passage_aliases(parse_text(text, nlp, CONFIG))

    assert set(aliases) == {"ibm", "international business machines"}
    link = aliases["ibm"]
    assert link.other == "international business machines"
    assert text[slice(*link.span)] == "International Business Machines (IBM)"


@pytest.mark.parametrize(
    "claim, passage",
    [
        (
            "IBM signed the Vale agreement.",
            "International Business Machines (IBM) met. Innovative Bio Mechanics (IBM) met. "
            "IBM signed the Vale agreement.",
        ),
        (
            "Ada King signed the Vale agreement.",
            "Ada King, also known as Ada Lin, sang. Ada King, also known as Ada Ray, sang. "
            "Ada King signed the Vale agreement.",
        ),
    ],
)
def test_competing_referents_leave_the_shared_name_unresolved(nlp, claim, passage) -> None:
    identity = bind(nlp, claim, passage)

    assert unresolved(identity) == {claim.split(" signed")[0]}
    assert resolved(identity) == {"Vale"}
    (binding,) = [b for b in identity.bindings if not b.resolved]
    assert "competing referents" in binding.reason


def test_non_colliding_name_still_resolves_beside_competing_referents(nlp) -> None:
    passage = (
        "International Business Machines (IBM) met. Innovative Bio Mechanics (IBM) met. "
        "International Business Machines signed the Vale agreement."
    )

    assert bind(nlp, "International Business Machines signed the Vale agreement.", passage).all_resolved


@pytest.mark.parametrize(
    "claim, passage",
    [
        ("Vale was founded in 1990.", "Vale was established in 1990."),
        ("Vale was founded in 1990.", "Vale was incorporated in 1990."),
        ("Vale employed 20 people.", "Vale had 20 employees."),
        ("Vale employed 20 people.", "Vale had a workforce of 20."),
        ("Vale employed 20 people.", "Vale had a staff of 20."),
    ],
)
def test_bounded_relation_equivalents_bind_roles(nlp, claim, passage) -> None:
    identity = bind(nlp, claim, passage)

    assert identity.all_resolved
    assert resolved(identity) == {"Vale"}


@pytest.mark.parametrize(
    "claim, passage",
    [
        ("Vale employed 20 people.", "Vale had a car."),
        ("Vale employed 20 people.", "Vale fired 20 employees."),
        ("Ada founded Vale.", "Ada found Vale."),
        ("Vale was founded in 1990.", "Vale expanded in 1990."),
    ],
)
def test_other_relations_do_not_bind_as_equivalents(nlp, claim, passage) -> None:
    assert not bind(nlp, claim, passage).all_resolved


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("IBM", "International Business Machines", True),
        ("International Business Machines", "I.B.M.", True),
        ("DOD", "Department of Defense", True),
        ("IBM", "Innovative Bio Labs", False),
        ("Ada", "Ada Lin", False),
    ],
)
def test_acronym_expansion_recognition(first, second, expected) -> None:
    from src.v2.parsing import is_acronym_expansion

    assert is_acronym_expansion(first, second) is expected


def test_unsupported_rule_revision_fails(nlp) -> None:
    config = dataclasses.replace(
        CONFIG, rule_versions={**CONFIG.rule_versions, "identity": "v999"}
    )

    with pytest.raises(ConfigError):
        resolve_identity(SIGNED, SIGNED, nlp, config)


def test_parser_exceptions_propagate() -> None:
    def broken(_text):
        raise RuntimeError("parser crashed")

    with pytest.raises(RuntimeError, match="parser crashed"):
        resolve_identity(SIGNED, SIGNED, broken, CONFIG)


def test_missing_dependency_annotations_propagate() -> None:
    spacy = pytest.importorskip("spacy")

    with pytest.raises(ValueError, match="annotation"):
        resolve_identity(SIGNED, SIGNED, spacy.blank("en"), CONFIG)


def test_modules_import_without_heavy_dependencies() -> None:
    script = (
        "import sys, src.v2.parsing, src.v2.identity, src.v2.grounding\n"
        "bad = [m for m in ('spacy', 'torch', 'transformers', 'sentence_transformers', "
        "'src.verification') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True)
