# Implementation plan: evidence-coherent verification (HD-V2-001)

**Spec:** [HD-V2-001 v1.2](../specs/2026-12-17-evidence-coherent-verification-design.md). The spec is authoritative; `§` numbers below refer to it.
**Created:** 2026-12-23
**Goal scope:** `V1 Baseline (offline)`, `V2 Independent Control` and `V2 Coherent` produce decisions on identical frozen RAGTruth claims and passages, and are scored against blinded reference labels.
**Excluded:** §4.2 items; HD-V2-000 resumable-run infrastructure and HD-V2-008 standalone entry point (only the minimal Colab runner in T10b is built here); UI and mitigation.

## Discovery notes

### Shared constraints (every task inherits these)

- V2 uses only the supplied passages. No external lookup, no `EntityMatcher` LLM tier, no DeepSeek calls, no generator sampling.
- Do not modify files under `src/verification/`, `src/pipelines/`, `src/evaluation/` or `src/mitigation/`. V1 decision logic is pinned to `f1ef9eb5206c8c43a7af5b3da738ae6fbc3ef5ad`; `src/` is currently unchanged since that commit.
- New code lives in `src/v2/`. It must import without torch, transformers or sentence-transformers. Model-backed imports are lazy and Colab-only. Importing anything from `src.verification` pulls in all three.
- All thresholds, weights and rule versions live in the `verification_v2` section of `config.yaml`. Initial values: entailment `> 0.65`, contradiction `> 0.60`, grounding `> 0.60`, neutral `<= 0.25`; weights entity `0.40`, numeric `0.30`, lexical `0.30`. Compare unrounded scores.
- Parsing uses `spacy==3.8.7` with `en_core_web_sm` 3.8.0 (the root pins, and what is installed locally).
- A failed measurement is never replaced by a default value (§14).
- Evidence IDs, character offsets and the immutable answer are preserved throughout. No feature value crosses passages.
- Tests for a spec scenario carry `@pytest.mark.hd("HD-0xx")`.
- Model-dependent work and official evaluation run in Google Colab.

### Reuse

- `extract_claims` and `RAGTruthEvaluator`'s QA normalization and claim filters define the claim set.
- `VerifierHub._resolve_claim_text_for_nli` defines the effective NLI hypothesis. It depends on claim order within an answer.
- `RetrievalGroundedDetector._calculate_token_overlap` is the "existing lexical-overlap measurement" (ROUGE-L F1). Reproduce it in `src/v2/` and add a parity test.
- `VerifierHub.verify_claims_batch` with `RuleBasedAggregator` is the V1 decision path.
- `chunk_data2txt` turns Data2txt records into text contexts.

### Things that affect the work

- V1 swallows detector errors and substitutes `(0.33, 0.34, 0.33)` or zero coverage. V2 therefore measures with its own strict calls, and V1 is fed from V2's cached raw scores.
- `.gitignore` ignores every `*.json` and `*.jsonl`. Committed fixtures need an exception.
- The Colab env pins `spacy==3.7.2`. The V2 notebook installs the pins above on top of it, so V1 notebooks and their lock file stay unchanged.
- `Config` checks for CUDA when `processing.device` is `cuda`, so the V2 config loader reads YAML directly.
- ROUGE-L F1 falls as passages get longer. A claim with no entities or numbers needs F1 `> 0.60`, so it will rarely be supported against long passages. This follows the spec; T14b must measure it before anything is frozen.
- Confirmed 2026-12-23: passages are the supplied source units (QA passages, the Summary article, Data2txt contexts), split only when oversized (§7.2). No top-k sentence retrieval.

### Local test commands

`python -m pytest tests/unit/v2/...` runs the torch-free tests with the system interpreter. Tests that import V1 need the full root environment (`uv run pytest ...`, which downloads the CUDA torch build) or Colab, and use `pytest.importorskip` so the light run skips them.

## File map

All new paths are provisional.

| Task | Path | Create/modify | Responsibility |
|---|---|---|---|
| T1 | `src/v2/{__init__,types,_validation,enums,evidence,observations,decisions,config,serialization}.py` | create | Shared contracts (focused modules + `types.py` facade), config loader, JSON round-trip |
| T1 | `config.yaml`, `pytest.ini`, `.gitignore` | modify | `verification_v2` section, `hd` marker, `!tests/fixtures/v2/*.json` |
| T2a, T2b | `src/v2/fusion.py` | create | T2a: pool, votes, verdicts, reasons; T2b: independent control |
| T3 | `src/v2/numeric_compare.py` | create | Fact comparison, units, coverage, precedence |
| T4 | `src/v2/{parsing,identity,grounding}.py`, `src/v2/config.py`, `config.yaml` (`verification_v2` only) | create / modify | Role binding, identity resolution, grounding; expose `verification_v2.lexical_min_token_length` |
| T5 | `src/v2/numeric_extract.py` | create | Parse-based fact extraction and binding |
| T6 | `src/v2/incompatibility.py` | create | Aligned refutation |
| T7 | `src/v2/{observe,nli,cache}.py`, `src/v2/config.py`, `config.yaml` (`verification_v2` only) | create / modify | Measurement boundary, strict NLI, reuse rules; expose `verification_v2.nli` settings |
| T8a | `src/v2/prepare_claims.py` | create | Claims, answer spans, effective hypotheses |
| T8b | `src/v2/prepare_passages.py` | create | Splitting, lineage, repeated spans |
| T8c | `src/v2/freeze.py`, `scripts/v2_freeze_dataset.py` | create | `prepare_sample`, source groups, splits, frozen files |
| T9a, T9b | `src/v2/v1_baseline.py`, `configs/v1_offline_baseline.yaml` | create | T9a: offline replay; T9b: fallback and missing-decision capture |
| T10a | `src/v2/compare.py`, `scripts/v2_compare.py` | create | Comparison records, manifest, run and replay |
| T10b | `colab/notebooks/colab_v2_comparison.ipynb`, `tests/integration/test_v2_colab.py` | create | Colab run and integration check |
| T11a, T11b | `src/v2/annotation.py`, `scripts/v2_annotation.py` | create | T11a: blinded export; T11b: ingestion, agreement, adjudication |
| T11a | `docs/v2/annotation-guide.md` | create | Annotation rules |
| T12a, T12b | `src/v2/evaluation.py`, `scripts/v2_evaluate.py` | create | T12a: metrics and accounting; T12b: intervals and gates |
| T13 | `src/v2/power.py`, `scripts/v2_size_study.py` | create | Source-grouped joint-power simulator |
| T14a–T16b | `docs/v2/{pilot-report,freeze-record,evaluation-report}.md`; `README.md`, `docs/v2-roadmap.md` | create / modify | Evidence, frozen decisions, results |
| All code | `tests/unit/v2/`, `tests/fixtures/v2/` | create | Scenario tests and synthetic fixtures |

## Blast radius

- `config.yaml`: add one top-level section only. V1 keys keep their values.
- `.gitignore`: the exception covers only `tests/fixtures/v2/`. Real benchmark text and labels stay ignored.
- V1 comparator: runs V1 code unchanged with configuration overrides and an injected NLI object. Default V1 behavior outside comparison is untouched (§15.1).
- Test split: no task may read test predictions before T15b is recorded.

## Subtasks

### Slice 1 — Decisions from controlled observations

**Exit:** A hand-written observation fixture in which entailment and grounding come from different passages yields `Insufficient Evidence` for Coherent and `Supported` with `SPLIT_CONTRIBUTORS` for the control.

#### T1 — Shared contracts and configuration

- [x] **Do:** Define the types every later task exchanges, the V2 config loader and lossless JSON serialization.
- **Consumes:** §§7, 10.1–10.2, 13.1, 15.3.
- **Produces:**
  - Enums: `Verdict` (`Supported`, `Contradicted`, `Insufficient Evidence`, `Conflicting Evidence`), `Status` (`Complete`, `Incomplete`), `NumericState` (§9.3, five values), `FactResult` (`Match`, `Mismatch`, `Unresolved`), `MeasurementStatus` (`success`, `recovered`, `unavailable`, `failed`), `ReasonCode` (all 16 in §13.1), `Mode` (`coherent`, `independent_control`), `ComparisonConfiguration` (`v1_baseline`, `v2_independent_control`, `v2_coherent`), `DiagnosticStatus` (`available`, `unavailable`, `failed`).
  - `PreparedClaim(claim_id, answer_id, source_group_id, task_type, original_text, effective_hypothesis, char_span, source_mode)`
  - `Passage(passage_id, source_id, start, end, field_path, text, retrieval_source, retrieval_scores, lineage)`
  - `Measurement(status, value, attempts, fallback_used, error)`; `value` is `None` unless status is `success` or `recovered`.
  - `PassageObservation(claim: PreparedClaim, passage: Passage, nli_forward, nli_reverse, grounding, identity, numeric, incompatibility)`, each a `Measurement` of `NliScores`, `Grounding(score: float | None, entity, numeric, lexical)`, `Identity(all_resolved, bindings)`, `Numeric(state, coverage, facts, reason_codes)` or `Incompatibility(proven, refuted_role, claim_spans, passage_spans, reason)`. Read-only `claim_id` and `passage_id` properties derive from the embedded records.
  - `NumericFact(subject, relation, quantity, unit, qualifiers, span, replaces)`, with `quantity` an interval that records open or closed ends and vagueness.
  - `NumericFactResult` retains independent competing value spans (`competing_spans: tuple[Span, ...]`, schema `v2.1`) for an `UNRESOLVED` fact with `COMPETING_VALUES`: at least two distinct valid spans, no selected winner. An explicit same-passage correction uses `NumericFact.replaces`, not `competing_spans`. `loads` rejects stale numeric JSON missing the field. T3 and T5 populate it; T2a carries aggregate codes only when backed by a fact.
  - `ComparisonRecord` with every §15.3 field. Its two changed-decision flags compare outcomes as booleans: actual verdict labels when both sides have one; otherwise status, so V1 `NO_DECISION` vs V2 `Incomplete` is changed, two incomplete V2 results are unchanged, and one missing verdict is changed. Neither flag implies improvement.
  - `V2Decision` with every §7.5 field.
  - `load_v2_config(path="config.yaml") -> V2Config`, carrying a `version` string.
- **Acceptance:** Round-trip preserves floats exactly and keeps `None` distinct from `0`. A missing or out-of-range config value raises. Importing `src.v2` leaves `torch` out of `sys.modules`.
- **Blocked by:** —
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_contracts.py` passes; `git check-ignore tests/fixtures/v2/x.json` exits 1.

#### T2a — `V2 Coherent` passage rules and claim fusion

- [x] **Do:** Implement the support pool, both tests, contradiction votes, the decision matrix, ranking, reason codes and rationales.
- **Consumes:** T1 types.
- **Produces:** `decide(claim: PreparedClaim, observations: list[PassageObservation], config: V2Config, mode: Mode, *, diagnostic_signals: tuple[DiagnosticSignal, ...] = ()) -> V2Decision`, supporting `coherent`; `independent_control` raises `NotImplementedError` until T2b.
  - Optional diagnostics (§5.3) are claim-level inputs recorded unchanged on complete and incomplete decisions; they never enter the support pool or alter votes.
  - Passage reasons record every applicable per-passage exclusion and numeric fact code without duplicates on that passage's ID; decision codes merge the verdict's base codes with numeric explanations from independent contributors only. Suppress generic weak-support diagnostics for a passage that casts a qualifying contradiction vote; unrelated reasons stay local.
- **Acceptance:**
  - §§5.3–5.4, 10–12, 13, 18.1–18.2.
  - Contradiction votes use all candidates, not only the pool, and never depend on a retrieval score.
  - A required measurement failure on any candidate gives `Incomplete` with no verdict. Reverse NLI failure does not.
  - Empty evidence gives `Insufficient Evidence` with `NO_EVIDENCE`.
  - Input order does not change the output; ties break by passage ID.
  - A claim ID mismatch, or one passage ID with two texts, raises `ValueError`.
  - Scenarios HD-001–005, 008, 010, 011, 013, 014, 016–020, 048, 049.
- **Blocked by:** T1
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_fusion.py` passes, including a randomized order-invariance check.

#### T2b — `V2 Independent Control`

- [x] **Do:** Add the control support rule, record its contributors separately and mark split-only support.
- **Consumes:** T2a `decide` and its shared pool, votes and failure handling.
- **Produces:** `decide(..., mode=Mode.independent_control)`, filling the §7.5 control-contributor fields. Split-only support propagates the selected contributors' numeric explanations to the decision without promoting either contributor to independent support or leaking reasons from nonessential candidates.
- **Acceptance:**
  - §15.2. The control differs from Coherent only in support qualification.
  - It never emits `DIRECT_SUPPORT` for split support and never lists a contributor as supporting.
  - Every Coherent `Supported` is also a control `Supported`, and both modes return the same status.
  - Scenarios HD-059–061.
- **Blocked by:** T2a
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_control.py tests/unit/v2/test_fusion.py` passes, including a randomized nesting check and the Slice 1 exit.

### Slice 2 — Raw text to decisions on CPU

**Exit:** Given a claim, passages and a fake NLI scorer, one call returns both V2 decisions with traceable bindings and spans, and replaying the serialized observations returns identical verdicts and evidence IDs.

#### T3 — Numeric comparison over bound facts

- [x] **Do:** Compare claim facts with passage facts: alignment, directional interval logic, exact unit conversion, competing values, local replacement, coverage and overall state.
- **Consumes:** `NumericFact`.
- **Produces:** `compare_facts(claim_facts, passage_facts, config) -> Numeric`
- **Acceptance:** §§9.3–9.7, with a small versioned conversion list including 1 international mile = 1.609344 km. Unaligned, vague or unknown-unit cases are `Unresolved`. HD-030–034, 045, and the comparison rows of §9.8.
- **Blocked by:** T1
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_numeric_compare.py` passes.

#### T4 — Role binding, essential identity and grounding

- [x] **Do:** Bind every asserted participant role in a claim, resolve each against one passage, and compute applicable-feature grounding.
- **Consumes:** T1 types; the V1 lexical-overlap algorithm.
- **Produces:** `resolve_identity(claim_text, passage_text, nlp, config) -> Identity`; `compute_grounding(claim_text, passage_text, identity, numeric, config) -> Grounding`; a clause and role parse helper that T5 and T6 reuse; required `verification_v2.lexical_min_token_length` (initially `2`, positive non-bool int) in `config.yaml` and `V2Config`.
- **Acceptance:** §§8.2–8.4. Only original claim text is bound. Aliases are established only by unambiguous links inside the passage. No applicable features gives `score=None`; no overlap between usable tokens gives measured `0.0`. Parser exceptions propagate to the caller. HD-006, 039–041, 050, and every row of the §8.3 table.
- **Compatibility:** Lexical overlap equals V1's value on a shared set of pairs (parity test, skipped without the full environment).
- **Blocked by:** T1
- **TDD suitable:** yes
- **Plan mode:** high (bounded role patterns are the main unknown; the accepted constructions and abstention rules need design)
- **Verification:** `python -m pytest tests/unit/v2/test_identity.py tests/unit/v2/test_grounding.py` passes.

#### T5 — Numeric fact extraction and binding

- [x] **Do:** Extract bound numeric facts from claims and passages with versioned patterns, including qualifiers, coordination, relation equivalents and explicit same-passage corrections.
- **Consumes:** T4 parse helper; T1 `NumericFact`; T3 comparison.
- **Produces:** `extract_facts(text, nlp, config) -> list[NumericFact]`, with the matching rule recorded on each fact.
- **Acceptance:** §§9.2, 9.3, 9.6, 9.8. A quantity that cannot be parsed reliably never becomes `NOT_APPLICABLE`. Claim subjects come only from the original text. Every row of §9.8 passes end to end through T3. HD-007, 009, 028, 029, 042, 046, 047.
- **Blocked by:** T3, T4
- **TDD suitable:** yes
- **Plan mode:** high (parser behavior on ranges, coordination and corrections is unverified)
- **Verification:** `python -m pytest tests/unit/v2/test_numeric_extract.py` passes.

#### T6 — Aligned refutation

- [x] **Do:** Decide whether a passage is demonstrably incompatible with a necessary part of the claim, independently of NLI scores.
- **Consumes:** T4 roles, T5 facts, T3 comparison.
- **Produces:** `find_incompatibility(claim_text, passage_text, parse, numeric, config) -> Incompatibility`
- **Acceptance:** §10.4: direct denial, mutually exclusive alternative, or incompatible quantity for the same fact, aligned on event and scope. Unclear alignment returns `proven=False`. A numeric mismatch alone never yields a contradiction verdict without qualifying NLI. HD-043, 044 and the four Ada Lin rows.
- **Blocked by:** T4, T5
- **TDD suitable:** yes
- **Plan mode:** high (which predicates make alternatives exclusive needs a bounded rule list)
- **Verification:** `python -m pytest tests/unit/v2/test_incompatibility.py` passes.

#### T7 — Observation assembly, strict NLI and reuse

- [x] **Do:** Run all measurements per claim–passage pair, record attempts and failures at the boundary, validate NLI distributions, and cache raw scores with compatibility keys.
- **Consumes:** T1, T2b, T3–T6 functions.
- **Produces:**
  - `NliScorer` protocol: `score(premises: list[str], hypotheses: list[str]) -> list[NliScores]`, raising on failure, with immutable `NliCompatibility` metadata for cache reuse.
  - Colab implementation in `src/v2/nli.py` using the V1 detector's model, tokenizer and label mapping, never `detect()` or `detect_batch()`, and never truncating.
  - `build_observations(claim, passages, scorer, config, cache=None, *, nlp=None) -> list[PassageObservation]` and `verify_claim(claim, passages, scorer, config, cache=None, *, nlp=None) -> tuple[list[PassageObservation], V2Decision, V2Decision]`.
  - A scoped cache (`src/v2/cache.py`) keyed on request or sample, `answer_id`, knowledge-base version, exact strings, direction, model and tokenizer revision, label mapping, preprocessing and inference settings (§15.4), with JSONL export/import and public key/lookup for T9a/T10a.
  - Required `verification_v2.nli` section (`sum_tolerance: 0.0001`, `batch_size: 32`, `pair_retries: 1`, `max_length: 512`, `reverse: true`) in `config.yaml` and mirrored validated `V2Config` fields, keeping V1 untouched.
- **Acceptance:** §14. A batch error followed by a successful exact-pair retry is `recovered` with history kept. Non-finite, out-of-range or unnormalized outputs are `failed`. A genuine `(0.33, 0.34, 0.33)` is accepted. A cache entry without success provenance is ignored. HD-012, 023, 051–053, 056.
- **Blocked by:** T3, T4, T5, T6
- **TDD suitable:** partial
- **TDD suitable reason:** Retry, validation and cache logic are tested with fake scorers; the real model call is checked in Colab (T10b).
- **Plan mode:** medium (tolerance, retry count and how OOM batch halving counts as attempts)
- **Verification:** `python -m pytest tests/unit/v2/test_observe.py` passes, including the Slice 2 exit.

### Slice 3 — Frozen three-way comparison

**Exit:** A Colab smoke run over a few RAGTruth samples writes a manifest and comparison records for all three configurations, a local CPU replay of the exported observations gives identical V2 verdicts, and NLI inference counts show no pair scored twice.

#### T8a — Claim preparation

- [ ] **Do:** Build claims from recorded RAGTruth answers, map their spans to the immutable answer and freeze effective hypotheses.
- **Consumes:** T1 types; V1 extraction, QA normalization, claim filters and pronoun rewrite.
- **Produces:** `prepare_claims(sample, config) -> (list[PreparedClaim], exclusions)`
- **Acceptance:**
  - §§7.2, 7.3.
  - Original claim spans index the immutable answer even where QA normalization changed the text. An unmappable claim is logged, not guessed.
  - Hypotheses are frozen in original claim order within each answer. Both claim texts are kept.
  - HD-035.
- **Blocked by:** T1
- **TDD suitable:** yes
- **Plan mode:** medium (mapping normalized QA claims back to answer offsets)
- **Verification:** `python -m pytest tests/unit/v2/test_prepare_claims.py` passes.

#### T8b — Passage preparation

- [ ] **Do:** Split oversized source units, check lineage and collapse repeated spans.
- **Consumes:** T1 types; effective hypothesis strings; an injected token counter.
- **Produces:** `prepare_passages(sources, hypotheses, count_tokens, config) -> (list[Passage], exclusions, failures)`
- **Acceptance:**
  - §§7.2, 10.7.
  - Fit is checked with the actual pair and special tokens, in both directions, against the longest hypothesis in the answer, so all claims of an answer share one passage set.
  - Splits happen at paragraph or sentence boundaries with original offsets. A hypothesis that cannot fit, or an unsplittable span, is recorded as `Incomplete`.
  - Known answer-derived sources are rejected, unknown lineage is quarantined and reported.
  - HD-015, 024, 025, 054, 055.
- **Blocked by:** T1
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_prepare_passages.py` passes with a fake token counter.

#### T8c — Freezing, source groups and splits

- [ ] **Do:** Compose claim and passage preparation, assign source groups and dataset splits, and write frozen files.
- **Consumes:** T8a, T8b.
- **Produces:** `prepare_sample(sample, count_tokens, config) -> PreparedSample` (claims, passages, exclusions, failures); frozen files with a content hash, held separately from labels.
- **Acceptance:**
  - §§7.2, 16.1, 16.3.
  - All answers of one source stay in one split, and groups are assigned before development cases are reviewed.
  - Exclusions and task distributions are recorded.
  - Files used for annotation are generated with the pinned tokenizer, not the fake counter.
- **Blocked by:** T8a, T8b
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_freeze.py` passes; a run with the pinned tokenizer finds no pair over 512 tokens.

#### T9a — Offline V1 replay

- [ ] **Do:** Run V1 decisions over frozen inputs from cached raw NLI scores.
- **Consumes:** T7 cache, T8c frozen inputs, V1 `VerifierHub` and `RuleBasedAggregator`.
- **Produces:** `run_v1(prepared_sample, cache, config_path) -> dict[claim_id, V1Result(verdict | None, status, fallback, cause)]`, `status` being `DECIDED` or `NO_DECISION`.
- **Acceptance:** §15.1. Claims run in original order, one answer at a time, over all passages, bidirectional. Entity LLM matching, intrinsic and self-agreement are off even with credentials present. No second NLI inference. HD-021, 058.
- **Compatibility:** `configs/v1_offline_baseline.yaml` matches the V1 sections of `config.yaml` at the pinned commit apart from the three disabled features. The default profile is unchanged.
- **Blocked by:** T7, T8c
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `uv run pytest tests/unit/v2/test_v1_baseline.py` passes, including a case that matches a direct V1 `verify_claims_batch` call on the same scores.

#### T9b — V1 fallbacks and missing decisions

- [ ] **Do:** Record why V1 fell back or emitted nothing.
- **Consumes:** T9a `run_v1`.
- **Produces:** `V1Result.status`, `fallback` and `cause` populated for every claim.
- **Acceptance:** §§15.1, 16.4. A returned `Low Confidence` fallback is kept as returned, with its cause. No output gives a null verdict with `NO_DECISION`, never a dropped row. V1 code is not modified. HD-057.
- **Blocked by:** T9a
- **TDD suitable:** yes
- **Plan mode:** medium (V1 logs and swallows detector errors, so how to attribute causes per claim needs a short investigation)
- **Verification:** `uv run pytest tests/unit/v2/test_v1_fallbacks.py tests/unit/v2/test_v1_baseline.py` passes.

#### T10a — Comparison records, manifest and replay

- [ ] **Do:** Execute the three configurations, write comparison records, observations and the run manifest, and add CPU replay.
- **Consumes:** T1 `ComparisonRecord` and serialization, T2b, T7, T8c, T9b.
- **Produces:** `python scripts/v2_compare.py run|replay ...`; output files under `outputs/v2/<run_id>/` (ignored by Git).
- **Acceptance:** §§15.2–15.4. Records include per-configuration timing and NLI inference count. The manifest pins revisions, versions, hashes and seeds, and holds no secrets. V2 triggers no filtering, reranking, regeneration or citation change. Replay needs no torch. HD-022.
- **Blocked by:** T2b, T7, T8c, T9b
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_compare.py` passes with fake scorers.

#### T10b — Colab run

- [ ] **Do:** Add a thin Colab notebook and integration test, and run a smoke comparison.
- **Consumes:** T10a runner.
- **Produces:** A notebook that installs the parser pins, runs the comparison and saves the run directory, including peak GPU memory.
- **Acceptance:** Meets the Slice 3 exit. The fit check finds no pair over 512 tokens with the pinned tokenizer. V1 notebooks and `colab/env/` are unchanged.
- **Blocked by:** T10a
- **TDD suitable:** no
- **TDD suitable reason:** Notebook wiring and real inference, checked by the smoke run; runner logic is tested in T10a.
- **Plan mode:** skip
- **Verification:** In Colab, the notebook smoke run and `pytest tests/integration/test_v2_colab.py` pass; local replay of the exported observations gives identical V2 verdicts.

### Slice 4 — Scoring against blinded labels

**Exit:** A synthetic set of comparison records and labels produces the full metric report, separate system and H1 conclusions, and a sizing estimate.

#### T11a — Annotation guide and blinded packets

- [ ] **Do:** Write the annotation guide and export blinded review packets.
- **Consumes:** T8c frozen files.
- **Produces:** The guide, and one packet per reviewer with a documented label format: reference assertion, four-class label, passage IDs and spans, ambiguity flag, H2/H3 tags, retraction and within-passage tags.
- **Acceptance:** §§16.1–16.2. Packets contain the answer and passages only: no predictions, scores, rewrites or other reviewers' decisions. HD-026, 027, 037.
- **Blocked by:** T8c
- **TDD suitable:** partial
- **TDD suitable reason:** Export blinding and format are testable; the guide is reviewed by hand.
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_annotation_export.py` passes; the guide contains every scenario row of §16.2.

#### T11b — Label import, agreement and adjudication

- [ ] **Do:** Ingest initial labels and adjudication, compute agreement and write the exclusion log.
- **Consumes:** T11a label format.
- **Produces:** A reference-label file per claim, with initial ratings, adjudication rationale and final decision kept apart; an agreement report.
- **Acceptance:** §§16.1–16.2. Raw agreement and unweighted Cohen's κ use pre-adjudication labels, and undefined κ is reported as such. Only unjudgeable claims are excluded, counted by task. HD-036, 062.
- **Blocked by:** T11a
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_annotation_ingest.py` passes.

#### T12a — Metrics and incomplete accounting

- [ ] **Do:** Compute observed and adjusted metrics, secondary breakdowns and H1 opportunity counts.
- **Consumes:** `ComparisonRecord`; the §16.2 label fields.
- **Produces:** `evaluate(records, references, config) -> EvaluationReport`
- **Acceptance:** §§16.3.1, 16.4–16.5. Zero approvals gives an undefined proportion. V1 `NO_DECISION` counts as missed support on a `Supported` reference. Rows match one-to-one across configurations, or the run is rejected. HD-038 and the §16.4 worked example.
- **Blocked by:** T1
- **TDD suitable:** yes
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2/test_evaluation.py` passes.

#### T12b — Paired intervals and gates

- [ ] **Do:** Add the paired source-group bootstrap and the pass / not met / inconclusive conclusions.
- **Consumes:** T12a metric functions.
- **Produces:** `EvaluationReport` with intervals and separate system and H1 conclusions.
- **Acceptance:** §16.6. 10,000 draws by default with a recorded seed, preserving task strata and group multiplicity, recomputing `U` and denominators each draw. Undefined draws are counted and shown, never dropped silently. Zero approvals cannot pass. HD-063, 064.
- **Blocked by:** T12a
- **TDD suitable:** yes
- **Plan mode:** medium (percentile interval and reliability checks for sparse or degenerate cases)
- **Verification:** `python -m pytest tests/unit/v2/test_inference.py tests/unit/v2/test_evaluation.py` passes.

#### T13 — Joint-power simulator

- [ ] **Do:** Simulate source-grouped paired outcomes to estimate the probability that all three §16.6 bounds pass together.
- **Consumes:** T12b conclusions; simulation parameters as inputs. The study with pilot numbers is run in T15b.
- **Produces:** Power tables by group count, effect size, class mix and discordance, with assumptions recorded.
- **Acceptance:** §16.3.2. Joint power per comparison, within-source dependence preserved, rare losses of correct approvals can be set above zero even when the pilot count is zero.
- **Blocked by:** T12b
- **TDD suitable:** yes
- **Plan mode:** medium (the generative model for grouped outcomes)
- **Verification:** `python -m pytest tests/unit/v2/test_power.py` passes, including a seeded reproducibility case and a null-effect case with near-zero pass rate.

### Slice 5 — Pilot, freeze and confirmatory run

**Exit:** Every §19.3 gate has recorded evidence, and the frozen test comparison is reported whatever its outcome.

These tasks need people and Colab time that code cannot supply: two independent reviewers and a third adjudicator.

#### T14a — Annotation calibration

- [ ] **Do:** Annotate about 100 development claims from at least 30 source groups and meet the agreement targets.
- **Consumes:** T8c development files, T11a, T11b. The detector is not needed.
- **Produces:** Development reference labels; an agreement record with reviewer time, adjudication load, class mix and exclusions.
- **Acceptance:** §§16.2, 16.3.1. At least 85% exact agreement and κ ≥ 0.70 before adjudication; if missed or undefined, revise the guide and re-calibrate on fresh development claims. No test-split data is opened.
- **Blocked by:** T11b
- **TDD suitable:** no
- **TDD suitable reason:** A study run; any code fix it prompts goes back to the owning task with its own tests.
- **Plan mode:** skip
- **Verification:** The agreement report from T11b meets both targets, with denominators and the disagreement table.

#### T14b — Detector pilot and report

- [ ] **Do:** Run the comparison on the pilot claims and analyse errors.
- **Consumes:** T10b, T12a, T14a labels.
- **Produces:** `docs/v2/pilot-report.md`: T14a results, binding errors and abstentions by task, lexical-overlap effect on support, H1 opportunity counts.
- **Acceptance:** §16.3.1. Detector errors are separated from annotation ambiguity. Safeguards are not weakened to create H1 differences.
- **Blocked by:** T10b, T12a, T14a
- **TDD suitable:** no
- **TDD suitable reason:** A study run; any code fix it prompts goes back to the owning task with its own tests.
- **Plan mode:** skip
- **Verification:** Report covers every item above and states which §19.3 gates remain open.

#### T15a — Validation annotation and tuning

- [ ] **Do:** Annotate the validation split, then finish rule and threshold decisions on development and validation data.
- **Consumes:** T14b.
- **Produces:** Validation reference labels; final role patterns, equivalents, conversion list and thresholds with the evidence for each change.
- **Acceptance:** §§16.3, 19.3. Test data is not used. A rule or code change goes to its owning task with tests.
- **Blocked by:** T14b
- **TDD suitable:** no
- **TDD suitable reason:** A study run; any code fix it prompts goes back to the owning task with its own tests.
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2` passes after the final changes, and each change cites development or validation evidence.

#### T15b — Experiment freeze

- [ ] **Do:** Run the sizing study and record the frozen decisions.
- **Consumes:** T13, T15a.
- **Produces:** `docs/v2/freeze-record.md`: code commit, config version, rule lists, sampling and exclusion rules, guide version, target sizes, expected power, interval construction and reliability checks, runtime pins verified in Colab.
- **Acceptance:** §§16.3, 19.3. An infeasible target is recorded as a shortfall, gates are not relaxed. All HD-001–HD-064 have a passing test.
- **Blocked by:** T13, T15a
- **TDD suitable:** partial
- **TDD suitable reason:** Add a test that fails if any HD ID lacks a marked test; the rest is study and documentation.
- **Plan mode:** skip
- **Verification:** `python -m pytest tests/unit/v2` and, in the full environment, the V1-importing tests pass with no skips; every §19.3 row has linked evidence.

#### T16a — Test-set annotation

- [ ] **Do:** Annotate and adjudicate the test set blind.
- **Consumes:** T15b freeze record and guide, T8c test files.
- **Produces:** Frozen test reference labels.
- **Acceptance:** §§16.1–16.3. Adjudication finishes before anyone inspects test predictions.
- **Blocked by:** T15b
- **TDD suitable:** no
- **TDD suitable reason:** A study run; any code fix it prompts goes back to the owning task with its own tests.
- **Plan mode:** skip
- **Verification:** Every test claim has a final label or a logged exclusion, and counts match the freeze record.

#### T16b — Frozen comparison and report

- [ ] **Do:** Run the frozen comparison once, evaluate it and update the docs.
- **Consumes:** T16a labels, T15b record.
- **Produces:** `docs/v2/evaluation-report.md`; updated `README.md` and `docs/v2-roadmap.md`.
- **Acceptance:** §§16.4–16.6, 21. No configuration changes after test access. Negative and inconclusive outcomes are reported as they are.
- **Blocked by:** T16a
- **TDD suitable:** no
- **TDD suitable reason:** Execution and reporting of already tested code.
- **Plan mode:** skip
- **Verification:** The report's manifest matches the freeze record, and each §21 item is checked or explained.

## Plan changelog

| Date | Change | Kind |
|------|--------|------|
| 2026-12-23 | Initial plan | — |
| 2026-12-23 | Split T2, T8–T12 and T14–T16 (replacement IDs carry an `a`/`b`/`c` suffix); rewired dependencies; added validation-set annotation (T15a); moved the pilot-based sizing run from T13 to T15b. Approved by the user; no task had started. | Material |
| 2026-12-30 | T1: embed the frozen claim and passage on each observation; retain derived IDs for §7.4 replay and T2a text checks. User selected this contract. | Material |
| 2026-12-31 | T1/T2a/T2b review: retain per-fact competing spans (schema v2.1), compare outcomes for missing verdicts, pass optional diagnostics through both modes, and clarify passage vs decision reasons. HD-015 remains T8b. | Material |
| 2026-12-31 | T1 Standards cleanup: split `types.py` into `_validation`, `enums`, `evidence`, `observations`, and `decisions` with `types.py` as a compatibility facade; add `ComparisonConfiguration` and `DiagnosticStatus` enums; remove `FactResult` PascalCase aliases and `ComparisonRecord` forwarding properties; deduplicate evidence-location, config, and finite-float checks. JSON schema `v2.1` unchanged. | Material |
| 2027-01-02 | T1/T4: expose and validate V2 lexical minimum token length (`verification_v2.lexical_min_token_length`, initially `2` for V1 parity); keep V1 unchanged. | Material |
| 2027-01-02 | T1/T7: centralize strict NLI validation, batching/retry, token window and reverse settings under `verification_v2.nli`; specify scoped compatible raw-score reuse and one-call dual V2 verification; preserve V1 and observation schema. | Material |
