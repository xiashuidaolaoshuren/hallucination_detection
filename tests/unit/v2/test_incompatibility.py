"""Aligned refutation tests (T6, HD-V2-001 §10.4)."""

from __future__ import annotations

import dataclasses
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.v2 import (
    ConfigError,
    FactResult,
    Incompatibility,
    Measurement,
    MeasurementAttempt,
    MeasurementStatus,
    Mode,
    Numeric,
    NumericFact,
    NumericFactResult,
    NumericInterval,
    NumericQualifier,
    NumericState,
    PreparedClaim,
    ReasonCode,
    Status,
    Verdict,
)
from src.v2.fusion import decide
from src.v2.incompatibility import find_incompatibility
from src.v2.numeric_compare import compare_facts
from src.v2.numeric_extract import extract_facts_from_parsed
from src.v2.parsing import parse_text


ROOT = Path(__file__).resolve().parents[3]
SIGNED = "Ada Lin signed the Vale agreement."
DENIED = "Ada Lin did not sign the Vale agreement."
UNPROVEN_REASON = (
    "incompatibility.v1.unproven: No aligned denial, exclusive alternative or "
    "incompatible quantity established."
)


@pytest.fixture(scope="module")
def nlp():
    spacy = pytest.importorskip("spacy")
    return spacy.load("en_core_web_sm")


def _parse_pair(nlp, config, claim: str, passage: str):
    claim_parsed = parse_text(claim, nlp, config)
    passage_parsed = parse_text(passage, nlp, config)
    return claim_parsed, passage_parsed


def _numeric_for(claim_parsed, passage_parsed, config) -> Numeric:
    claim_facts = extract_facts_from_parsed(claim_parsed, config)
    passage_facts = extract_facts_from_parsed(passage_parsed, config)
    return compare_facts(claim_facts, passage_facts, config)


def _find(nlp, config, claim: str, passage: str) -> Incompatibility:
    pair = _parse_pair(nlp, config, claim, passage)
    numeric = _numeric_for(pair[0], pair[1], config)
    return find_incompatibility(claim, passage, pair, numeric, config)


def _assert_unproven(result: Incompatibility) -> None:
    assert result == Incompatibility(False, None, (), (), UNPROVEN_REASON)


# ---------------------------------------------------------------------------
# Import hygiene, config validation, input validation
# ---------------------------------------------------------------------------


def test_module_imports_without_heavy_dependencies() -> None:
    script = (
        "import json, sys\n"
        "import src.v2.incompatibility\n"
        "forbidden = {'torch', 'transformers', 'sentence_transformers', 'spacy', "
        "'src.verification'}\n"
        "print(json.dumps(sorted(forbidden & set(sys.modules))))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == []


def test_unsupported_rule_version_raises_config_error(nlp, v2_config) -> None:
    pair = _parse_pair(nlp, v2_config, SIGNED, DENIED)
    numeric = _numeric_for(pair[0], pair[1], v2_config)
    bad_config = dataclasses.replace(
        v2_config,
        rule_versions={**v2_config.rule_versions, "incompatibility": "v999"},
    )
    with pytest.raises(ConfigError, match="incompatibility"):
        find_incompatibility(SIGNED, DENIED, pair, numeric, bad_config)


def test_invalid_inputs_raise_value_error(nlp, v2_config) -> None:
    claim_parsed, passage_parsed = _parse_pair(nlp, v2_config, SIGNED, DENIED)
    numeric = _numeric_for(claim_parsed, passage_parsed, v2_config)
    pair = (claim_parsed, passage_parsed)

    with pytest.raises(ValueError, match="V2Config"):
        find_incompatibility(SIGNED, DENIED, pair, numeric, None)  # type: ignore[arg-type]

    for bad_parse in (
        nlp,
        None,
        (claim_parsed,),
        (claim_parsed, passage_parsed, claim_parsed),
        [claim_parsed, passage_parsed],
        (claim_parsed, "not parsed"),
        (claim_parsed, None),
    ):
        with pytest.raises(ValueError):
            find_incompatibility(SIGNED, DENIED, bad_parse, numeric, v2_config)

    with pytest.raises(ValueError, match="text"):
        find_incompatibility(SIGNED, DENIED, (passage_parsed, claim_parsed), numeric, v2_config)
    with pytest.raises(ValueError, match="text"):
        find_incompatibility("Different claim.", DENIED, pair, numeric, v2_config)
    with pytest.raises(ValueError, match="text"):
        find_incompatibility(SIGNED, "Different passage.", pair, numeric, v2_config)

    for bad_numeric in (None, object(), numeric.facts[0] if numeric.facts else object()):
        with pytest.raises(ValueError, match="Numeric"):
            find_incompatibility(SIGNED, DENIED, pair, bad_numeric, v2_config)  # type: ignore[arg-type]

    # Out-of-range spans on the parsed structure.
    bad_clause = dataclasses.replace(claim_parsed.clauses[0], span=(0, 999))
    bad_parsed = dataclasses.replace(claim_parsed, clauses=(bad_clause,))
    empty_numeric = compare_facts([], [], v2_config)
    with pytest.raises(ValueError):
        find_incompatibility(SIGNED, DENIED, (bad_parsed, passage_parsed), empty_numeric, v2_config)

    # Out-of-range spans on the supplied numeric output.
    claim = "Vale was founded in 1990."
    passage = "Vale was founded in 1985."
    c_parsed, p_parsed = _parse_pair(nlp, v2_config, claim, passage)
    claim_fact = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1990")),
        unit=None,
        qualifiers=(),
        span=(20, 24),
        rule_id="numeric.extract.v1.year_prep",
    )
    out_of_range = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1985")),
        unit=None,
        qualifiers=(),
        span=(20, 999),
        rule_id="numeric.extract.v1.year_prep",
    )
    result = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MISMATCH,
        rationale="disjoint",
        passage_span=(20, 999),
        matched_fact=out_of_range,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.NUMERIC_MISMATCH,),
    )
    bad_number = Numeric(
        NumericState.MISMATCH, 0.0, (result,), (ReasonCode.NUMERIC_MISMATCH,)
    )
    with pytest.raises(ValueError):
        find_incompatibility(claim, passage, (c_parsed, p_parsed), bad_number, v2_config)


def test_parse_text_uses_original_text_not_masked_doc_text(nlp, v2_config) -> None:
    claim = "Ada Lin signed the Vale agreement [Source: Ben Ho]."
    passage = "Ada Lin did not sign the Vale agreement."
    result = _find(nlp, v2_config, claim, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"


# ---------------------------------------------------------------------------
# §10.4 four-row table, HD-043, HD-044
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-044")
def test_direct_denial_row(nlp, v2_config) -> None:
    result = _find(nlp, v2_config, SIGNED, DENIED)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert result.reason.startswith("incompatibility.v1.denial: ")
    assert result.claim_spans == ((0, 7), (8, 14), (19, 23), (24, 33))
    assert result.passage_spans == (
        (0, 7),
        (8, 11),
        (12, 15),
        (16, 20),
        (25, 29),
        (30, 39),
    )
    # Spans are local, never the broad enclosing clause span.
    assert (0, len(DENIED)) not in result.passage_spans
    for start, end in result.claim_spans:
        assert 0 <= start < end <= len(SIGNED)
    for start, end in result.passage_spans:
        assert 0 <= start < end <= len(DENIED)


@pytest.mark.hd("HD-044")
def test_reverse_polarity_direct_denial(nlp, v2_config) -> None:
    result = _find(nlp, v2_config, DENIED, SIGNED)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert result.reason.startswith("incompatibility.v1.denial: ")


@pytest.mark.hd("HD-044")
@pytest.mark.parametrize(
    "passage",
    [
        "Ada Lin never signed the Vale agreement.",
        "Ada Lin didn't sign the Vale agreement.",
    ],
)
def test_other_single_predicate_negations_prove_denial(nlp, v2_config, passage) -> None:
    result = _find(nlp, v2_config, SIGNED, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"


def test_present_perfect_aspect_mismatch_abstains(nlp, v2_config) -> None:
    _assert_unproven(_find(nlp, v2_config, SIGNED, "Ada Lin has not signed the Vale agreement."))


@pytest.mark.hd("HD-044")
def test_passive_voice_with_same_slots_proves_denial(nlp, v2_config) -> None:
    passage = "The Vale agreement was not signed by Ada Lin."
    result = _find(nlp, v2_config, SIGNED, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert result.reason.startswith("incompatibility.v1.denial: ")
    assert (23, 26) in result.passage_spans  # not
    assert (27, 33) in result.passage_spans  # signed
    assert (37, 44) in result.passage_spans  # Ada Lin

    reverse = _find(nlp, v2_config, passage, SIGNED)
    assert reverse.proven is True
    assert reverse.refuted_role == "sign:polarity"


@pytest.mark.hd("HD-044")
def test_distinct_sole_signer_refutes_same_agreement(nlp, v2_config) -> None:
    passage = "Ben Lin was the only signer of the Vale agreement."
    result = _find(nlp, v2_config, SIGNED, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:agent"
    assert result.reason.startswith("incompatibility.v1.exclusive: ")
    assert result.claim_spans == ((0, 7), (8, 14), (19, 23), (24, 33))
    assert result.passage_spans == (
        (0, 7),
        (8, 11),
        (16, 20),
        (21, 27),
        (35, 39),
        (40, 49),
    )
    # Holder, copula and cue are all cited; not the enclosing clause span.
    assert (0, len(passage)) not in result.passage_spans
    assert (8, 11) in result.passage_spans
    assert (16, 20) in result.passage_spans


@pytest.mark.hd("HD-044")
@pytest.mark.parametrize(
    "passage",
    [
        "Ben Lin was the sole signer of the Vale agreement.",
        "Ben Lin was the only signatory to the Vale agreement.",
        "Ben Lin was the sole signatory to the Vale agreement.",
        "Only Ben Lin signed the Vale agreement.",
        "The Vale agreement was signed solely by Ben Lin.",
        "The Vale agreement was signed exclusively by Ben Lin.",
    ],
)
def test_explicit_exclusivity_constructions_prove_exclusive(nlp, v2_config, passage) -> None:
    result = _find(nlp, v2_config, SIGNED, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:agent"
    assert result.reason.startswith("incompatibility.v1.exclusive: ")


@pytest.mark.hd("HD-043")
@pytest.mark.parametrize(
    "passage",
    [
        "Ben Lin signed the Vale agreement.",
        "Ada Lin did not sign the Oslo agreement.",
    ],
)
def test_hd043_non_exclusive_addition_and_unrelated_denial_do_not_contradict(
    nlp, v2_config, passage
) -> None:
    _assert_unproven(_find(nlp, v2_config, SIGNED, passage))


@pytest.mark.hd("HD-043")
def test_hd043_high_contradiction_nli_without_alignment_is_insufficient(
    v2_config, nlp, make_observation
) -> None:
    for passage in (
        "Ben Lin signed the Vale agreement.",
        "Ada Lin did not sign the Oslo agreement.",
    ):
        inc = _find(nlp, v2_config, SIGNED, passage)
        assert inc.proven is False
        obs = _with_incompatibility(
            make_observation, SIGNED, passage, inc, contradiction=0.90
        )
        decision = decide(obs.claim, [obs], v2_config, Mode.COHERENT)
        assert decision.status is Status.COMPLETE
        assert decision.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert ReasonCode.INCOMPATIBILITY_UNPROVEN in decision.reason_codes
        assert decision.contradicting_evidence == ()


# ---------------------------------------------------------------------------
# Exclusive alternatives: abstention cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "passage",
    [
        "Ada Lin was the only signer of the Vale agreement.",
        "Ada Lin was the sole signer of the Vale agreement.",
        "Lin was the only signer of the Vale agreement.",
        "A. Lin was the only signer of the Vale agreement.",
        "Ben Lin only signed the Vale agreement.",
        "Ben Lin signed only the Vale agreement.",
        "Ben Lin alone signed the Vale agreement.",
        "Ben Lin was not the only signer of the Vale agreement.",
        "Ben Lin was the only American signer of the Vale agreement.",
        "Ben Lin was the only signers of the Vale agreement.",
        "Ben Lin was the only signer of the Oslo agreement.",
        "Ben Lin was the only signer of Vale.",
        "Ben Lin was the only signer of the agreement.",
        "The Vale agreement was signed by Ben Lin solely.",
        "Ben Lin was a signer of the Vale agreement.",
    ],
)
def test_non_exclusive_or_misaligned_alternatives_abstain(nlp, v2_config, passage) -> None:
    _assert_unproven(_find(nlp, v2_config, SIGNED, passage))


def test_alias_name_is_not_a_distinct_exclusive_alternative(nlp, v2_config) -> None:
    claim = "Ada King signed the Vale agreement."
    passage = "Ada Lin, also known as Ada King, was the only signer of the Vale agreement."

    _assert_unproven(_find(nlp, v2_config, claim, passage))


def test_exclusivity_is_not_inferred_for_other_predicates_or_titles(nlp, v2_config) -> None:
    _assert_unproven(
        _find(
            nlp,
            v2_config,
            "Ada Lin signed the Vale agreement.",
            "Ben Lin was the only person to sign the Vale agreement.",
        )
    )
    _assert_unproven(
        _find(
            nlp,
            v2_config,
            "Ada Lin was born in Oslo.",
            "Ben Lin was born in Oslo.",
        )
    )
    _assert_unproven(
        _find(
            nlp,
            v2_config,
            "Ada Lin was the CEO of Vale.",
            "Ben Lin is the only CEO of Vale.",
        )
    )


# ---------------------------------------------------------------------------
# Negation scope, cue, qualifier and event alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "passage",
    [
        "Ada Lin did not sign the Vale agreement.",  # same (negative) polarity
        "Ben Lin did not sign the Vale agreement.",  # different agent
        "Ada Lin did not sign the Oslo agreement.",  # different agreement
        "Ada Lin did not sign the Vale company.",  # different object head
        "Ada Lin did not sign the Vale agreement in 2020.",  # scope omitted in claim
        "Ada Lin did not sign the Vale agreement yesterday.",
        "Not only Ada Lin signed the Vale agreement.",
        "Neither Ada Lin nor Ben Lin signed the Vale agreement.",
        "Ada Lin did not sign and ratify the Vale agreement.",  # unscoped shared negation
        "Ada Lin will not sign the Vale agreement.",  # modal
        "If Ben Lin attended, Ada Lin did not sign the Vale agreement.",  # conditional
        "Ada Lin reportedly did not sign the Vale agreement.",  # hedged
        "According to the report, Ada Lin did not sign the Vale agreement.",
        "Ben Lin said Ada Lin did not sign the Vale agreement.",  # reported
        'The report said "Ada Lin did not sign the Vale agreement".',  # quotation
        '"Ada Lin did not sign the Vale agreement," said Ben Lin.',
        "Did Ada Lin not sign the Vale agreement?",  # question
        "Did Ada Lin not sign the Vale agreement",
        "Ada Lin did not ever sign the Vale agreement.",  # residual modifier mismatch
        "Ada Lin signed the Vale agreement, not the Oslo agreement.",  # asymmetric role
    ],
)
def test_negation_cue_scope_and_context_mismatches_abstain(nlp, v2_config, passage) -> None:
    claim = DENIED if passage.startswith("Ada Lin did not sign the Vale agreement.") else SIGNED
    if claim == DENIED and passage == DENIED:
        _assert_unproven(_find(nlp, v2_config, claim, passage))
        return
    _assert_unproven(_find(nlp, v2_config, claim, passage))


@pytest.mark.parametrize(
    "claim, passage",
    [
        # Same polarity, both negative.
        (DENIED, DENIED),
        # Claim-side context problems also abstain.
        ("Ada Lin reportedly did not sign the Vale agreement.", SIGNED),
        ("According to the report, Ada Lin did not sign the Vale agreement.", SIGNED),
        ("If Ben Lin attended, Ada Lin did not sign the Vale agreement.", SIGNED),
        ("Did Ada Lin not sign the Vale agreement?", SIGNED),
        # Mismatched year scope.
        (
            "Ada Lin signed the Vale agreement in 2019.",
            "Ada Lin did not sign the Vale agreement in 2020.",
        ),
        # Different tense/aspect.
        (SIGNED, "Ada Lin has not signed the Vale agreement."),
        (SIGNED, "Ada Lin will not sign the Vale agreement."),
    ],
)
def test_same_polarity_mismatched_scope_and_unasserted_claims_abstain(
    nlp, v2_config, claim, passage
) -> None:
    _assert_unproven(_find(nlp, v2_config, claim, passage))


def test_matching_year_scope_allows_denial(nlp, v2_config) -> None:
    claim = "Ada Lin signed the Vale agreement in 2020."
    passage = "Ada Lin did not sign the Vale agreement in 2020."
    result = _find(nlp, v2_config, claim, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert (37, 41) in result.claim_spans  # 2020
    assert (43, 47) in result.passage_spans


def test_compound_claim_one_refuted_conjunct_suffices(nlp, v2_config) -> None:
    claim = (
        "Ada Lin signed the Vale agreement and Ben Lin signed the Oslo agreement."
    )
    result = _find(nlp, v2_config, claim, DENIED)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    # Only the refuted conjunct's spans, not Ben Lin's event.
    assert (0, 7) in result.claim_spans
    assert (19, 23) in result.claim_spans
    assert (38, 45) not in result.claim_spans
    assert (57, 61) not in result.claim_spans


def test_affiliation_in_claim_does_not_block_refuting_signing_component(nlp, v2_config) -> None:
    claim = "Ada Lin, a director at Vale, signed the Oslo agreement."
    passage = "Ada Lin did not sign the Oslo agreement."
    result = _find(nlp, v2_config, claim, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"


def test_conjoined_predicate_inherits_subject_without_combining_events(nlp, v2_config) -> None:
    claim = "Ada Lin signed the Vale agreement and did not sign the Oslo agreement."
    result = _find(nlp, v2_config, claim, "Ada Lin signed the Oslo agreement.")

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert (55, 59) in result.claim_spans  # Oslo in the negated conjunct

    passage = "Ada Lin did not sign the Oslo agreement, and Ben Lin did not sign the Vale agreement."
    _assert_unproven(_find(nlp, v2_config, SIGNED, passage))


def test_conjoined_passage_clause_proves_its_own_event(nlp, v2_config) -> None:
    passage = "Ada Lin did not sign the Oslo agreement, and did not sign the Vale agreement."
    result = _find(nlp, v2_config, SIGNED, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert (62, 66) in result.passage_spans  # Vale in the refuting conjunct


def test_roles_are_never_combined_across_separate_events(nlp, v2_config) -> None:
    passage = "Ada Lin did not sign the Oslo agreement. Ben Lin did not sign the Vale agreement."
    _assert_unproven(_find(nlp, v2_config, SIGNED, passage))


def test_shared_negation_with_conjoined_predicate_is_unscoped(nlp, v2_config) -> None:
    passage = "Ada Lin did not sign and ratify the Vale agreement."
    _assert_unproven(_find(nlp, v2_config, SIGNED, passage))


# ---------------------------------------------------------------------------
# Alias locality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "claim, passage, link_span",
    [
        (
            "IBM signed the Vale agreement.",
            "International Business Machines (IBM) did not sign the Vale agreement.",
            (0, 37),
        ),
        (
            "International Business Machines signed the Vale agreement.",
            "IBM (International Business Machines) did not sign the Vale agreement.",
            (0, 37),
        ),
        (
            SIGNED,
            "Ada King, also known as Ada Lin, did not sign the Vale agreement.",
            (0, 31),
        ),
    ],
)
def test_local_alias_links_support_denial_and_record_the_link_span(
    nlp, v2_config, claim, passage, link_span
) -> None:
    result = _find(nlp, v2_config, claim, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert link_span in result.passage_spans
    assert passage[slice(*link_span)] in {
        "International Business Machines (IBM)",
        "IBM (International Business Machines)",
        "Ada King, also known as Ada Lin",
    }
    assert result.passage_spans == tuple(sorted(set(result.passage_spans)))


@pytest.mark.parametrize(
    "claim, passage",
    [
        (
            "IBM signed the Vale agreement.",
            "International Business Machines did not sign the Vale agreement.",
        ),
        (SIGNED, "Lin did not sign the Vale agreement."),
        (SIGNED, "A. Lin did not sign the Vale agreement."),
        (
            "Ada Lin, also known as Ada King, signed the Vale agreement.",
            "Ada King did not sign the Vale agreement.",
        ),
        (
            "International Business Machines did not sign the Vale agreement.",
            "IBM signed the Vale agreement.",
        ),
    ],
)
def test_aliases_require_a_local_link_in_this_passage(nlp, v2_config, claim, passage) -> None:
    _assert_unproven(_find(nlp, v2_config, claim, passage))


# ---------------------------------------------------------------------------
# Numeric incompatibility through T5 + T3 output
# ---------------------------------------------------------------------------


@pytest.mark.hd("HD-044")
def test_numeric_mismatch_proves_incompatible_quantity(nlp, v2_config) -> None:
    claim = "Vale employed 20 people in 2020."
    passage = "Vale employed 35 people in 2020."
    result = _find(nlp, v2_config, claim, passage)

    assert result.proven is True
    assert result.refuted_role == "employee_headcount:quantity"
    assert result.reason.startswith("incompatibility.v1.numeric: ")
    assert result.claim_spans == ((14, 16), (27, 31))
    assert result.passage_spans == ((14, 16), (27, 31))
    assert "20" in result.reason and "35" in result.reason
    assert "2020" in result.reason


def test_founding_year_mismatch_proves_via_bound_numeric_facts(nlp, v2_config) -> None:
    claim = "Vale was founded in 1990."
    passage = "Vale was founded in 1985."
    result = _find(nlp, v2_config, claim, passage)

    assert result.proven is True
    assert result.refuted_role == "founded:quantity"
    assert result.reason.startswith("incompatibility.v1.numeric: ")
    assert result.claim_spans == ((20, 24),)
    assert result.passage_spans == ((20, 24),)


@pytest.mark.hd("HD-043")
@pytest.mark.parametrize(
    "claim, passage",
    [
        ("Vale employed 20 people in 2020.", "Vale employed 20 people in 2020."),  # MATCH
        ("Vale employed 20 people in 2020.", "Vale employed 20 people in 2019."),  # unresolved
        ("Vale employed 20 people.", "Vale employed at least 20 people."),  # unresolved
        (
            "Vale employed 20 engineers in 2020.",
            "Vale employed 35 engineers in 2019.",
        ),  # different qualifier scope, unresolved
    ],
)
def test_non_mismatch_numeric_outcomes_never_prove(nlp, v2_config, claim, passage) -> None:
    _assert_unproven(_find(nlp, v2_config, claim, passage))


@pytest.mark.hd("HD-043")
@pytest.mark.parametrize(
    "claim, passage",
    [
        ("Vale employed 20 people in 2020.", "Vale reportedly employed 35 people in 2020."),
        ("Vale reportedly employed 20 people in 2020.", "Vale employed 35 people in 2020."),
        (
            "Vale employed 20 people in 2020.",
            "According to the report, Vale employed 35 people in 2020.",
        ),
        ("Vale employed 20 people in 2020.", "If Vale employed 35 people in 2020, profits rose."),
        (
            "Vale employed 20 people in 2020.",
            "Did Vale employ 35 people in 2020?",
        ),
    ],
)
def test_numeric_mismatch_in_hedged_or_unasserted_context_abstains(
    nlp, v2_config, claim, passage
) -> None:
    _assert_unproven(_find(nlp, v2_config, claim, passage))


def test_corrected_quantity_uses_replacement_and_keeps_withdrawal_provenance(
    nlp, v2_config
) -> None:
    claim = "Vale was founded in 1990."
    passage = "Vale was founded in 1990. Correction: Vale was founded in 1985."
    result = _find(nlp, v2_config, claim, passage)

    assert result.proven is True
    assert result.refuted_role == "founded:quantity"
    assert result.passage_spans == ((58, 62),)
    assert "replacement" in result.reason.lower()
    assert "[20, 24)" in result.reason or "[20,24)" in result.reason
    assert "1985" in result.reason

    # Against the corrected claim value, the same passage matches and cannot refute.
    _assert_unproven(_find(nlp, v2_config, "Vale was founded in 1985.", passage))


def test_withdrawn_numeric_value_is_never_used_for_a_proof(nlp, v2_config) -> None:
    claim = "Vale was founded in 1985."
    passage = "Vale was founded in 1990. Correction: Vale was founded in 1985."
    pair = _parse_pair(nlp, v2_config, claim, passage)
    claim_fact = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1985")),
        unit=None,
        qualifiers=(),
        span=(20, 24),
        rule_id="numeric.extract.v1.year_prep",
    )
    old_fact = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1990")),
        unit=None,
        qualifiers=(),
        span=(20, 24),
        rule_id="numeric.extract.v1.year_prep",
    )
    replacement_fact = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1985")),
        unit=None,
        qualifiers=(),
        span=(58, 62),
        replaces=(20, 24),
        rule_id="numeric.extract.v1.local_correction",
    )
    old_result = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MISMATCH,
        rationale="stale withdrawn value",
        passage_span=(20, 24),
        matched_fact=old_fact,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.NUMERIC_MISMATCH,),
    )
    replacement_result = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MATCH,
        rationale="replacement matches",
        passage_span=(58, 62),
        matched_fact=replacement_fact,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.LOCAL_REPLACEMENT,),
    )
    numeric = Numeric(
        NumericState.MISMATCH,
        0.5,
        (old_result, replacement_result),
        (ReasonCode.LOCAL_REPLACEMENT, ReasonCode.NUMERIC_MISMATCH),
    )

    _assert_unproven(find_incompatibility(claim, passage, pair, numeric, v2_config))


def test_competing_values_never_supply_a_numeric_proof(nlp, v2_config) -> None:
    claim = "Vale was founded in 1990."
    passage = "Vale was founded in 1985. Vale was founded in 1992."
    _assert_unproven(_find(nlp, v2_config, claim, passage))
    passage_mixed = "Vale was founded in 1985. Vale was founded in 1990."
    _assert_unproven(_find(nlp, v2_config, claim, passage_mixed))


def test_mismatch_result_without_full_binding_abstains(nlp, v2_config) -> None:
    claim = "Vale was founded in 1990."
    passage = "Vale was founded in 1985."
    pair = _parse_pair(nlp, v2_config, claim, passage)
    claim_fact = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1990")),
        unit=None,
        qualifiers=(),
        span=(20, 24),
        rule_id="numeric.extract.v1.year_prep",
    )
    passage_fact = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1985")),
        unit=None,
        qualifiers=(),
        span=(20, 24),
        rule_id="numeric.extract.v1.year_prep",
    )

    missing_match = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MISMATCH,
        rationale="mismatch without binding",
        passage_span=None,
        matched_fact=None,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.NUMERIC_MISMATCH,),
    )
    numeric_missing = Numeric(
        NumericState.MISMATCH, 0.0, (missing_match,), (ReasonCode.NUMERIC_MISMATCH,)
    )
    _assert_unproven(
        find_incompatibility(claim, passage, pair, numeric_missing, v2_config)
    )

    span_mismatch = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MISMATCH,
        rationale="passage span disagrees with matched fact",
        passage_span=(0, 4),
        matched_fact=passage_fact,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.NUMERIC_MISMATCH,),
    )
    numeric_span = Numeric(
        NumericState.MISMATCH, 0.0, (span_mismatch,), (ReasonCode.NUMERIC_MISMATCH,)
    )
    _assert_unproven(find_incompatibility(claim, passage, pair, numeric_span, v2_config))

    unaligned_subject = passage_fact
    other_subject = NumericFact(
        subject="Vale Holdings",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1985")),
        unit=None,
        qualifiers=(),
        span=(20, 24),
        rule_id="numeric.extract.v1.year_prep",
    )
    unaligned = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MISMATCH,
        rationale="subject differs",
        passage_span=other_subject.span,
        matched_fact=other_subject,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.NUMERIC_MISMATCH,),
    )
    numeric_unaligned = Numeric(
        NumericState.MISMATCH, 0.0, (unaligned,), (ReasonCode.NUMERIC_MISMATCH,)
    )
    _assert_unproven(find_incompatibility(claim, passage, pair, numeric_unaligned, v2_config))
    assert unaligned_subject.subject == "Vale"


def test_separate_proven_mismatch_counts_despite_another_disputed_fact(nlp, v2_config) -> None:
    claim = "Vale was founded in 1990."
    passage = "Vale was founded in 1985. Vale was founded in 1992."
    pair = _parse_pair(nlp, v2_config, claim, passage)

    claim_fact = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1990")),
        unit="%",  # distinct qualifier-free unit so the two facts stay distinct
        qualifiers=(),
        span=(20, 24),
        rule_id="numeric.extract.v1.year_prep",
    )
    matched_fact = NumericFact(
        subject="Vale",
        relation="founded",
        quantity=NumericInterval.exact(Decimal("1985")),
        unit="%",
        qualifiers=(),
        span=(20, 24),
        rule_id="numeric.extract.v1.year_prep",
    )
    mismatch_result = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MISMATCH,
        rationale="Passage interval is disjoint from the claim interval.",
        passage_span=(20, 24),
        matched_fact=matched_fact,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.NUMERIC_MISMATCH,),
    )

    other_claim_fact = NumericFact(
        subject="Vale",
        relation="employee_headcount",
        quantity=NumericInterval.exact(Decimal("20")),
        unit="people",
        qualifiers=(),
        span=(0, 4),
        rule_id="numeric.extract.v1",
    )
    disputed_result = NumericFactResult(
        fact=other_claim_fact,
        result=FactResult.UNRESOLVED,
        rationale="Passage asserts competing values for the same fact.",
        passage_span=None,
        matched_fact=None,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.COMPETING_VALUES,),
        competing_spans=((20, 24), (46, 50)),
    )

    first = Numeric(
        NumericState.MISMATCH,
        0.0,
        (mismatch_result, disputed_result),
        (ReasonCode.NUMERIC_MISMATCH, ReasonCode.COMPETING_VALUES),
    )
    second = Numeric(
        NumericState.MISMATCH,
        0.0,
        (disputed_result, mismatch_result),
        (ReasonCode.NUMERIC_MISMATCH, ReasonCode.COMPETING_VALUES),
    )

    result_first = find_incompatibility(claim, passage, pair, first, v2_config)
    result_second = find_incompatibility(claim, passage, pair, second, v2_config)

    assert result_first.proven is True
    assert result_first == result_second
    assert result_first.refuted_role == "founded:quantity"
    assert result_first.claim_spans == ((20, 24),)
    assert result_first.passage_spans == ((20, 24),)


def test_qualifier_pairs_are_compared_without_span_equality(nlp, v2_config) -> None:
    claim = "Vale employed 20 people in 2020."
    passage = "Vale employed 35 people in 2020."
    pair = _parse_pair(nlp, v2_config, claim, passage)

    def fact(subject, lower, span, qualifier_span):
        return NumericFact(
            subject=subject,
            relation="employee_headcount",
            quantity=NumericInterval.exact(Decimal(lower)),
            unit="people",
            qualifiers=(
                NumericQualifier("Temporal", "  2020 ", span=qualifier_span),
                NumericQualifier("subgroup", "Sales Staff", span=(0, 3)),
            ),
            span=span,
            rule_id="numeric.extract.v1.exact",
        )

    claim_fact = fact("Vale", "20", (14, 16), (27, 31))
    passage_fact = fact("  vale ", "35", (14, 16), (27, 31))
    result = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MISMATCH,
        rationale="disjoint",
        passage_span=passage_fact.span,
        matched_fact=passage_fact,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.NUMERIC_MISMATCH,),
    )
    numeric = Numeric(NumericState.MISMATCH, 0.0, (result,), (ReasonCode.NUMERIC_MISMATCH,))
    # Subgroup spans/values differ in case and spacing but normalize equal; temporal too.
    outcome = find_incompatibility(claim, passage, pair, numeric, v2_config)
    assert outcome.proven is True
    assert outcome.claim_spans == ((0, 3), (14, 16), (27, 31))
    assert outcome.passage_spans == ((0, 3), (14, 16), (27, 31))

    # A different qualifier value never aligns even when subject/relation match.
    other = NumericFact(
        subject="Vale",
        relation="employee_headcount",
        quantity=NumericInterval.exact(Decimal("35")),
        unit="people",
        qualifiers=(
            NumericQualifier("temporal", "2021", span=(27, 31)),
            NumericQualifier("subgroup", "sales staff", span=(0, 3)),
        ),
        span=(14, 16),
        rule_id="numeric.extract.v1.exact",
    )
    mismatched = NumericFactResult(
        fact=claim_fact,
        result=FactResult.MISMATCH,
        rationale="disjoint",
        passage_span=other.span,
        matched_fact=other,
        rule_id="numeric.compare.v1",
        reason_codes=(ReasonCode.NUMERIC_MISMATCH,),
    )
    bad_numeric = Numeric(
        NumericState.MISMATCH, 0.0, (mismatched,), (ReasonCode.NUMERIC_MISMATCH,)
    )
    _assert_unproven(find_incompatibility(claim, passage, pair, bad_numeric, v2_config))


# ---------------------------------------------------------------------------
# Determinism and proof priority
# ---------------------------------------------------------------------------


def test_proof_priority_prefers_denial_before_exclusive_regardless_of_offsets(
    nlp, v2_config
) -> None:
    passage = (
        "Ada Lin did not sign the Vale agreement. "
        "Ben Lin was the only signer of the Vale agreement."
    )
    result = _find(nlp, v2_config, SIGNED, passage)
    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert result.reason.startswith("incompatibility.v1.denial: ")

    exclusive_first = (
        "Ben Lin was the only signer of the Vale agreement. "
        "Ada Lin did not sign the Vale agreement."
    )
    result_exclusive_first = _find(nlp, v2_config, SIGNED, exclusive_first)
    assert result_exclusive_first.proven is True
    assert result_exclusive_first.refuted_role == "sign:polarity"
    assert result_exclusive_first.reason.startswith("incompatibility.v1.denial: ")


def test_earliest_claim_and_passage_anchors_break_ties(nlp, v2_config) -> None:
    claim = "Ada Lin signed the Vale agreement. Ben Lin signed the Oslo agreement."
    passage = (
        "Ada Lin did not sign the Vale agreement. "
        "Ben Lin did not sign the Oslo agreement."
    )
    result = _find(nlp, v2_config, claim, passage)

    assert result.proven is True
    assert result.refuted_role == "sign:polarity"
    assert result.claim_spans == ((0, 7), (8,14), (19, 23), (24, 33))

    duplicate = "Ada Lin did not sign the Vale agreement. Ada Lin did not sign the Vale agreement."
    result_dup = _find(nlp, v2_config, SIGNED, duplicate)
    assert result_dup.proven is True
    assert all(end <= len("Ada Lin did not sign the Vale agreement.") for _, end in result_dup.passage_spans)

    repeated = _find(nlp, v2_config, SIGNED, duplicate)
    assert repeated == result_dup


@pytest.mark.parametrize(
    "claim, passage",
    [
        (SIGNED, "Ada Lin did not sign the Vale agreement or Ben Lin lied."),
        ("Ada Lin signed the Vale agreement or Ben Lin lied.", DENIED),
        ("Vale employed 20 people in 2020.", "Vale employed 35 people in 2020 or Ben Lin lied."),
    ],
)
def test_clause_level_disjunction_never_proves(nlp, v2_config, claim, passage) -> None:
    _assert_unproven(_find(nlp, v2_config, claim, passage))


@pytest.mark.parametrize(
    "claim, passage",
    [
        (
            "International Business Machines signed the Vale agreement.",
            "IBM was the only signer of the Vale agreement.",
        ),
        (
            "IBM signed the Vale agreement.",
            "International Business Machines was the only signer of the Vale agreement.",
        ),
        (
            "International Business Machines signed the Vale agreement.",
            "I.B.M. was the only signer of the Vale agreement.",
        ),
    ],
)
def test_unexpanded_initialism_is_not_a_distinct_signer(nlp, v2_config, claim, passage) -> None:
    _assert_unproven(_find(nlp, v2_config, claim, passage))


_COLLIDING = "International Business Machines (IBM) met. Innovative Bio Mechanics (IBM) met. "


@pytest.mark.parametrize(
    "claim, passage",
    [
        ("IBM signed the Vale agreement.", _COLLIDING + "IBM did not sign the Vale agreement."),
        ("Ben Lin signed the Vale agreement.", _COLLIDING + "IBM was the only signer of the Vale agreement."),
        ("IBM signed the Vale agreement.", _COLLIDING + "Ben Lin was the only signer of the Vale agreement."),
    ],
)
def test_competing_passage_referents_never_prove(nlp, v2_config, claim, passage) -> None:
    _assert_unproven(_find(nlp, v2_config, claim, passage))


def test_result_is_deterministic(nlp, v2_config) -> None:
    first = _find(nlp, v2_config, SIGNED, "Ben Lin was the only signer of the Vale agreement.")
    second = _find(nlp, v2_config, SIGNED, "Ben Lin was the only signer of the Vale agreement.")
    assert first == second


# ---------------------------------------------------------------------------
# Fusion gate: numeric mismatch / incompatibility need qualifying NLI
# ---------------------------------------------------------------------------


def _observed(
    make_observation,
    claim_text: str,
    passage_text: str,
    *,
    contradiction: float,
    entailment: float = 0.05,
    neutral: float | None = None,
    grounding: float = 0.20,
    numeric_value: Numeric | None = None,
):
    if neutral is None:
        neutral = round(1.0 - entailment - contradiction, 2)
    obs = make_observation(
        "p1",
        claim=_claim(claim_text),
        text=passage_text,
        entailment=entailment,
        contradiction=contradiction,
        neutral=neutral,
        grounding=grounding,
        numeric_state=NumericState.NOT_APPLICABLE,
        incompatible=False,
        identity_resolved=False,
    )
    if numeric_value is not None:
        obs = dataclasses.replace(obs, numeric=_measured(numeric_value))
    return obs


def _claim(text: str) -> PreparedClaim:
    return PreparedClaim(
        claim_id="c1",
        answer_id="a1",
        source_group_id="sg1",
        task_type="QA",
        original_text=text,
        effective_hypothesis=text,
        char_span=(0, len(text)),
        source_mode="recorded",
    )


def _measured(value) -> Measurement:
    return Measurement(
        MeasurementStatus.SUCCESS,
        value,
        (MeasurementAttempt(MeasurementStatus.SUCCESS),),
        False,
        None,
    )


def _with_incompatibility(make_observation, claim_text, passage_text, inc, **kwargs):
    obs = _observed(make_observation, claim_text, passage_text, **kwargs)
    return dataclasses.replace(obs, incompatibility=_measured(inc))


@pytest.mark.hd("HD-044")
def test_numeric_mismatch_alone_never_contradicts_without_qualifying_nli(
    v2_config, nlp, make_observation
) -> None:
    claim = "Vale employed 20 people in 2020."
    passage = "Vale employed 35 people in 2020."
    pair = _parse_pair(nlp, v2_config, claim, passage)
    numeric = _numeric_for(pair[0], pair[1], v2_config)
    inc = find_incompatibility(claim, passage, pair, numeric, v2_config)
    assert numeric.state is NumericState.MISMATCH
    assert inc.proven is True

    below = _with_incompatibility(
        make_observation,
        claim,
        passage,
        inc,
        contradiction=0.55,
        entailment=0.05,
        neutral=0.40,
        grounding=0.20,
        numeric_value=numeric,
    )
    assert below.claim.original_text == claim
    assert below.numeric.value.state is NumericState.MISMATCH
    decision_below = decide(below.claim, [below], v2_config, Mode.COHERENT)
    assert decision_below.status is Status.COMPLETE
    assert decision_below.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert decision_below.contradicting_evidence == ()

    qualifying = _with_incompatibility(
        make_observation,
        claim,
        passage,
        inc,
        contradiction=0.90,
        entailment=0.05,
        neutral=0.05,
        grounding=0.20,
        numeric_value=numeric,
    )
    decision = decide(qualifying.claim, [qualifying], v2_config, Mode.COHERENT)
    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.CONTRADICTED
    assert decision.contradicting_evidence == ("p1",)
    assert ReasonCode.DIRECT_CONTRADICTION in decision.reason_codes
    assert ReasonCode.NUMERIC_MISMATCH in decision.reason_codes


@pytest.mark.hd("HD-044")
@pytest.mark.parametrize(
    "claim, passage",
    [
        (SIGNED, DENIED),
        (SIGNED, "Ben Lin was the only signer of the Vale agreement."),
    ],
)
def test_direct_denial_or_sole_signer_requires_qualifying_nli_and_low_grounding_suffices(
    v2_config, nlp, make_observation, claim, passage
) -> None:
    inc = _find(nlp, v2_config, claim, passage)
    assert inc.proven is True

    without_nli = _with_incompatibility(
        make_observation,
        claim,
        passage,
        inc,
        contradiction=0.55,
        entailment=0.05,
        neutral=0.40,
        grounding=0.20,
    )
    decision_without = decide(without_nli.claim, [without_nli], v2_config, Mode.COHERENT)
    assert decision_without.verdict is Verdict.INSUFFICIENT_EVIDENCE

    with_nli = _with_incompatibility(
        make_observation,
        claim,
        passage,
        inc,
        contradiction=0.90,
        entailment=0.05,
        neutral=0.05,
        grounding=0.10,
    )
    decision = decide(with_nli.claim, [with_nli], v2_config, Mode.COHERENT)
    assert decision.status is Status.COMPLETE
    assert decision.verdict is Verdict.CONTRADICTED
    assert decision.contradicting_evidence == ("p1",)
    assert ReasonCode.DIRECT_CONTRADICTION in decision.reason_codes


# ---------------------------------------------------------------------------
# Round 2 review findings: named participants in numeric proofs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Vale paid Ada $5 million.", "Vale paid Ben $7 million."),
        ("Vale paid Acme $5 million.", "Vale paid Beta $8 million."),
        ("Vale paid Ada $5 million.", "Vale paid $7 million."),
        ("Vale paid Ada $5 million.", "Vale paid her $7 million."),
        ("Vale paid $5 million for Project Alpha.", "Vale paid $7 million for Project Beta."),
    ],
)
def test_numeric_mismatch_with_other_participants_is_unproven(
    nlp, v2_config, claim, passage
) -> None:
    _assert_unproven(_find(nlp, v2_config, claim, passage))


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Vale paid Ada $5 million.", "Vale paid Ada $7 million."),
        ("Vale weighs 10kg.", "Vale weighs 5-7kg."),
    ],
)
def test_numeric_mismatch_with_same_participants_still_proves(
    nlp, v2_config, claim, passage
) -> None:
    assert _find(nlp, v2_config, claim, passage).proven


def test_numeric_proof_carries_the_participant_alias_span(nlp, v2_config) -> None:
    passage = "Ada Lin, also known as Ada, is a vendor. Vale paid Ada Lin $7 million."
    result = _find(nlp, v2_config, "Vale paid Ada $5 million.", passage)
    assert result.proven
    assert any(end <= passage.index("is a vendor") for _, end in result.passage_spans)
