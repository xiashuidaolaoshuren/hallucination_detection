# V2 implementation roadmap

**Status:** Two project decisions confirmed; implementation milestones proposed · **Baseline:** V1 at `f1ef9eb` · **Reviewed design:** [HD-V2-001 v1.2 — Evidence-coherent verification](superpowers/specs/2026-12-17-evidence-coherent-verification-design.md)

**Goal:** Build a standalone, trainless verifier that checks an existing answer against a knowledge base supplied at detection time. Show which passages support or contradict each claim. When corrections are available, measure both the errors prevented and the correct information retained.

## Project decisions

1. **Evaluation runs only on Google Colab.** Run model inference, model-backed integration tests, benchmark scoring, ablations, performance measurements and live demos in Colab. Local development requires only CPU-based unit tests, small observation replays and inspection of exported results. No local GPU, model weights or benchmark indexes are required.
2. **The supplied knowledge base is the only source of evidence.** V2 neither builds nor loads a Wikipedia knowledge base. It never falls back to Wikipedia, web search, another request's documents or the generator's own knowledge. It accepts answers from any generator without requiring access to that generator.

V2 evaluates **faithfulness to the supplied sources**, not truth in the wider world. A true statement absent from those sources is not necessarily false. If no passage establishes or contradicts it, the verdict is **Insufficient Evidence**.

V1 stays available for reproducibility. Retire Wikipedia-specific setup, configuration, preprocessing and index checks from V2, not by deleting V1 code or existing datasets. Only HD-V2-001 is an approved implementation design. The remaining specifications and release decisions below are proposals.

## Release sequence and specification registry

| Milestone | Specification | Deliverable | Depends on |
|---|---|---|---|
| M0 · Colab infrastructure | HD-V2-000 (proposed) | Resumable Colab runs, trustworthy labels and lightweight CPU replay | Start now |
| M1 · Standalone verifier | HD-V2-008 (proposed) | Answer + custom knowledge base, with no generator or global corpus dependency | Start alongside M0; share the observation format |
| M2 · Detector comparison | HD-V2-001 (approved) | Compare V1 and V2 decisions before any edits | M0 and M1 for live comparison |
| M3 · Atomic claims | HD-V2-002 | Locate individual facts and preserve their original spans | Stable M2 decision interface |
| M4 · Context-bounded retrieval | HD-V2-003 | Select claim-specific evidence from the supplied sources | M1 context representation and M3 claims |
| M5 · Uncertainty research | HD-V2-004, HD-V2-005, HD-V2-006 | Measure the value and cost of optional model signals | Stable observations and spans; parallel to M4–M7 |
| M6 · Read-only demo | HD-V2-007, read-only scope | Inspect verdicts, conflicts and citations in Colab | M2 interface; M3–M4 for end-to-end validation |
| M7 · Safe correction | HD-V2-007, editing scope | Preview, accept or reject a verified edit | M6 and independent before/after evaluation |
| M8 · Comparative evaluation and release | Release review | Reproduce results and decide which capabilities to promote | M0–M4 and M6; M7 only for editing; M5 only for adopted signals |

Specification IDs are stable identifiers, not implementation order. **First research deliverable:** M0–M2, a reproducible comparison without UI or mitigation changes. **First user-facing release:** M6, a read-only verifier. Neither uncertainty experiments nor automatic correction should block it.

## M0 — Colab evaluation and observation replay · HD-V2-000

### M0.1 · Separate the execution environments

| Environment | Responsibilities | Boundary |
|---|---|---|
| Local CPU | Edit code, run deterministic unit tests, replay compact fixtures, inspect errors and exported reports | No PyTorch, Transformers, FAISS, downloaded models, Drive mount or API keys required for the replay path |
| Google Colab | Prepare supplied datasets, run inference and integration checks, execute all evaluations, produce reports and host the live demo | Use runtime storage for temporary high-I/O work. Pin the Git revision and verify it before running. |
| Google Drive | Persist authorized benchmark data, scoped indexes, observation shards, manifests, checkpoints and results across sessions | Keep credentials out of artifacts. Do not persist private user contexts by default. |

- [ ] Split the lightweight replay dependencies from the [Colab environment](../colab/env/pyproject.toml). Keep notebooks as thin launchers for versioned scripts, not separate implementations of the detector or metrics.
- [ ] Provide a small Colab smoke run and a full evaluation run. Preflight the selected revision, runtime, models, dataset split, permissions and only the resources required for that run. Never require a Wikipedia strategy. A missing required resource stops the run with recovery instructions.
- [ ] Make third-party entity matching and paid judges explicit opt-ins. A Colab run must work without sending supplied evidence to additional providers. Record enabled providers and fallbacks without secrets or raw private prompts. Keep trained composite scoring separate from trainless results.

### M0.2 · Capture once, replay without models

- [ ] In Colab, export versioned **pre-aggregation** observations keyed by answer, claim, knowledge-base version and passage. Retain original spans, evidence IDs, source provenance, raw NLI scores, grounding inputs, feature availability and failures. Include optional generation diagnostics only when available. Keep labels separate from detector inputs.
- [ ] Export a small synthetic or approved, redacted fixture for CPU replay. Include original text and quantities when needed to exercise numeric matching. When text cannot leave Colab, limit local replay to rules supported by the exported features. Do not require full-vocabulary logits for replay.
- [ ] Let local tests change deterministic rules and inspect individual verdict differences without invoking models. Run official comparisons and metric calculations in Colab, including those that can reuse cached observations. Confirm replay and live decisions agree on the same inputs.

| Change | Reuse rule |
|---|---|
| Threshold, weight or fusion rule | Reuse compatible observations; issue a new decision run ID |
| Numeric matching or grounding logic | Recompute from retained text and extracted facts if sufficient; otherwise regenerate the affected features in Colab |
| Answer, claim, source text, chunking or evidence selection | Invalidate affected mappings and any observations whose claim–passage inputs changed |
| Model, tokenizer, prompt or sampling settings | Regenerate affected model outputs and dependent observations in Colab |

### M0.3 · Survive runtime interruptions

- [ ] Save a manifest with commit, effective configuration, schema version, model and dataset revisions, context and index fingerprints, selected IDs, seeds, hardware, precision, enabled detectors and failures. Separate observation compatibility from decision-run compatibility.
- [ ] Write completed batches to runtime storage, verify their checksums on Drive, then mark their IDs complete. Resume from verified batches in a fresh runtime, avoiding duplicate or skipped IDs. Reject an incompatible resume rather than mixing experiments.
- [ ] Keep one experiment ID across restarts. Preserve observations for every evaluated claim, even if the human-readable sample report is capped. Document benchmark setup without committing nested checkouts, credentials or generated artifacts.

### M0.4 · Separate the evaluation tasks

| Question | Valid reference | What to report in Colab |
|---|---|---|
| Did the detector flag a recorded RAGTruth answer? | Original response, supplied context and its annotations; mitigation off | Response-level precision, recall and F1 by task; span localization separately |
| Did V2 approve an unsupported claim? | Independent four-way judgments on fixed claims and the exact candidate passages | False approval count and proportion, supported recall, incomplete cases |
| Did generation or correction improve the answer? | Fresh, blinded judgments of the actual before/after texts against the same sources | Errors resolved, residual and new errors, supported facts retained |
| Are the citations useful? | Final answer and the exported passage list, plus independent citation checks | Citation correctness, coverage and invalid references; CiteEval results by mode |

- [ ] Keep the original answer immutable. Map normalized QA text to original offsets and use stored claim spans rather than first-occurrence string search. Test repeated sentences, removed preambles and numbered lists.
- [ ] Never transfer a recorded response's gold labels to a regenerated answer. Identify the historical scoring protocol separately. Do not compare corrected metrics with legacy results as if the protocol were unchanged.
- [ ] Split development, validation and test data by source, not just response ID. Document annotation rules, adjudicate disagreements without showing predictions, and reserve untouched examples for later end-to-end changes. Use earlier error analyses for development only.

**Exit check:** A fresh Colab runtime resumes an interrupted smoke run with no missing or duplicate IDs. An offline CPU replay of its shareable fixture returns identical verdicts and evidence IDs. A changed answer cannot inherit a gold span, and the second occurrence of a repeated sentence can be annotated independently.

Starting points: [Colab setup](../colab/README.md), [RAGTruth notebook](../colab/notebooks/colab_verifier_eval_ragtruth.ipynb), [CiteBench notebook](../colab/notebooks/colab_verifier_eval_citebench.ipynb), [evaluation runner](../scripts/demo_ragtruth_eval.py), [RAGTruth evaluator](../src/evaluation/ragtruth_evaluator.py).

## M1 — Standalone verifier and custom knowledge context · HD-V2-008

### Detection contract

| Input | Requirement | Use |
|---|---|---|
| Answer | Required | Existing text to verify, kept immutable |
| Knowledge base | Required | Only permitted source of factual evidence for this request or benchmark sample |
| Original query | Optional | Interpretation aid, not evidence |
| Existing citations | Optional | Validate references against supplied passage IDs |
| Alternative generations | Optional | Self-agreement diagnostics, not independent sources |
| Generation metadata | Optional | Token uncertainty diagnostics, labeled by origin |

- [ ] Support plain text, multiple passages and structured JSON first. Map RAGTruth QA passages, Summary documents, Data2txt records and CiteBench passages into the same context representation. Defer file-format adapters for PDF, Markdown and tables until the basic path is validated.
- [ ] Preserve collection ID and content hash, document/passage/sentence IDs, original text and offsets or structured field paths, and source metadata. Namespace every lookup and cache entry by the permitted context. Never pool evidence across samples or requests.
- [ ] Treat a missing knowledge-base argument as invalid input. An explicitly empty collection yields Insufficient Evidence with `NO_EVIDENCE` for each valid claim. A failed parse or required scoring failure must be visible as an error, not an empty collection. Never substitute an external source.
- [ ] Route verification directly from supplied inputs to extraction, passage scoring and decisions. Do not initialize the [V1 RAG pipeline](../src/pipelines/baseline_rag.py), load a generator, scan for persistent indexes or prompt for a Wikipedia strategy. Keep V1 launchers separate. During M2, hold claim extraction and candidate passages fixed across versions.
- [ ] Support answer-only generator access (black box) by default: answer plus sources are enough. Alternative samples enable agreement checks; original logits enable intrinsic uncertainty. Label optional teacher-forced rescoring by another model as surrogate uncertainty, never the original generator's confidence. Missing diagnostics stay unavailable.

**Exit check:** In a clean Colab runtime with no Wikipedia files, generator weights or external API keys, verify a supplied answer against each initial input format. Run the same answer against two different contexts: one supports the claim, the other contradicts it. The second run must not use evidence, citations or cached verdicts from the first. Offline synthetic tests cover the same isolation rules.

Starting points: [user-context handling](../src/ui/controlled_ui.py), [text and structured-data chunking](../src/data_processing/text_chunker.py), [sentence retriever](../src/retrieval/sentence_retriever.py). The [V1 demo launcher](../scripts/demo_full_pipeline.py) and [V1 evaluation runner](../scripts/demo_ragtruth_eval.py) currently assume a baseline pipeline; their setup is not a V2 prerequisite.

## M2 — Deliver the approved detector comparison · HD-V2-001

The [approved specification](superpowers/specs/2026-12-17-evidence-coherent-verification-design.md) is authoritative for this milestone. Use V1's decision logic as the comparator, not its Wikipedia retrieval workflow. Feed both versions the same claims, supplied passages and compatible raw observations before mitigation.

- [ ] Preserve passage identity, raw NLI results, feature availability and failures before V1 aggregation. Keep V1 output unchanged and reuse compatible inference.
- [ ] Normalize only applicable grounding features. Match complete quantities in context, including signs and units. Missing required numbers block support; absence alone does not establish contradiction.
- [ ] Require resolved essential identities, numeric eligibility and defined grounding in both V2 support pools. Coherent requires one passage to establish the whole claim. Contradiction requires a traceable incompatibility and qualifying NLI. Return Supported, Contradicted, Insufficient Evidence or Conflicting Evidence; Incomplete is a processing status, not a fifth verdict.
- [ ] Compare `V1 Baseline (offline)`, `V2 Independent Control` and `V2 Coherent` without editing answers, reordering evidence or modifying citations. Record decisions, passages, reasons and timing. Distinguish control contributors from supporting citations and preserve V1 fallbacks and missing decisions.
- [ ] Run the [64 regression scenarios](superpowers/specs/2026-12-17-evidence-coherent-verification-design.md#17-required-regression-tests) across detector logic, evidence preparation, annotation protocol and evaluation accounting (controlled CPU tests locally; model-backed checks and the frozen comparison in Colab). Report disagreements by task, reason and error type.

**Research gate:** Judge `V2 Coherent` separately against offline V1 (full redesign) and `V2 Independent Control` (H1). Both require lower adjusted false approval count and proportion, carrying forward baseline errors that become `Incomplete`, with supported-claim recall no more than **5 percentage points** lower. A run with no actual approvals cannot pass. Apply the [paired source-group interval criteria](superpowers/specs/2026-12-17-evidence-coherent-verification-design.md#166-acceptance-criteria); a point pass with unreliable or insufficient bounds is inconclusive. Report H2 and H3 descriptively on independently annotated subsets. Preserve negative and inconclusive results and investigate on development data only.

**Engineering gate:** V1 compatibility, deterministic replay, all regression cases and no redundant NLI calls when raw scores are reusable. Passing engineering checks is not evidence of better detection.

Starting points: [verifier hub](../src/verification/verifier_hub.py), [grounding](../src/verification/retrieval_grounded.py), [V1 aggregator](../src/verification/rule_based_aggregator.py), [shared data structures](../src/utils/data_structures.py).

## M3 — Atomic facts and source spans · HD-V2-002

- [ ] Split coordinated facts and relative clauses while preserving subject, negation, modality, dates, units and attribution. Store parent sentence, original span or spans, and normalized verification text separately.
- [ ] Resolve references only when the antecedent is clear. Retain the original wording and expose unresolved references instead of guessing from capitalization. Use the same extraction contract across QA, Summary, Data2txt and the demo.
- [ ] Measure missed facts, invented facts, boundary errors and hallucinated-span localization on manually marked examples. Use common reference facts or original spans, not raw counts over different numbers of extracted claims.

**Exit check:** Localize a wrong date without discarding the supported fact in the same sentence. Reconstruct every highlighted span in the original answer. Keep the M2 comparison set untouched.

Starting point: [claim extraction](../src/generation/claim_extractor.py).

## M4 — Retrieve within the supplied knowledge base · HD-V2-003

- [ ] Check all relevant evidence units for small inputs. For longer collections, rank passages per claim using lexical, semantic or hybrid retrieval. Compare strategies in Colab before choosing size cutoffs. No global index or corpus-wide fallback.
- [ ] Build temporary indexes only for the request's context. Reuse authorized benchmark sentence indexes only when source fingerprints match, filtering to the current sample before ranking. Keep structured records associated with their original field paths.
- [ ] Preserve sub-question boundaries and test neighbouring sentences for pronouns and attribution. Retain original offsets, retrieval method and raw score semantics. Context expansion must not silently turn separate passages into a multi-hop proof.
- [ ] Compare query-level ranking where queries exist, claim-level top-k and all-sentence scoring on fixed claims. Measure relevant-passage recall at k, truncation misses, false approvals, latency and NLI pairs per claim. Distinguish retrieval misses from verifier mistakes. Revalidate labels when the candidate evidence changes.

**Exit check:** An answer without a query is verifiable. A relevant passage in another sample is never returned, even if it ranks highest globally. Changing the context invalidates stale indexes. Test extraction and retrieval changes separately.

Starting points: [sentence retrieval](../src/retrieval/sentence_retriever.py), [hybrid retrieval](../src/retrieval/hybrid_retriever.py), [BM25](../src/retrieval/bm25_retriever.py), [benchmark sentence-index notebook](../colab/notebooks/colab_build_sentence_index.ipynb).

## M5 — Optional uncertainty research · HD-V2-004–006

Run these experiments in Colab when their inputs are available. Do not make a generator mandatory or change the HD-V2-001 verdict rules mid-comparison.

| Proposed spec | Experiment | Evidence needed to adopt it |
|---|---|---|
| HD-V2-004 · Fact-aware uncertainty | Align tokens and spans, including seq2seq start tokens. Distinguish raw logits, processed sampling scores and surrogate rescoring. Compare mean, upper-tail and factual-token uncertainty once per claim. | Correct alignment on known sequences and better ranking of erroneous claims than mean entropy. Missing metadata stays unavailable. |
| HD-V2-005 · Semantic agreement | Compare entailment, contradiction and omission across cached samples with the variance baseline. Test semantic entropy separately. | Uniformly dissimilar samples cannot imply perfect agreement. Demonstrate useful error separation beyond NLI + grounding and report generation cost. |
| HD-V2-006 · Adaptive verification | Compare NLI alone, NLI + grounding, all signals and selective checks on identical eligible inputs and seeds. | Report false approvals and recall alongside risk–coverage, median and p95 latency, generations, NLI calls and peak memory. Adopt only if quality or cost improves without unacceptable regression. |

Use a separate validation partition for fitted calibration and report calibration error and Brier score. Label fitted variants separately from trainless results. Internal model confidence never substitutes for missing evidence.

Starting points: [generation metadata](../src/generation/generator_wrapper.py), [intrinsic uncertainty](../src/verification/intrinsic_uncertainty.py), [self-agreement](../src/verification/self_agreement.py), [ablation runner](../scripts/evaluate_verifier_signals.py).

## M6 — Read-only Colab demo and citations · HD-V2-007

- [ ] Open the demo directly on answer and knowledge-base inputs. Make the query optional. Run live inference in Colab; use synthetic or explicitly authorized examples for sharing. Keep the V1 generation demo separate.
- [ ] Show original claim spans, plain-language verdicts and decisive excerpts. Show both sides of conflicts, distinguish missing evidence from failure and avoid presenting heuristic scores as probabilities.
- [ ] Bind citations to qualifying supporting passage IDs, not the highest retrieval score. Label counterevidence separately. Preserve stable passage ordering and validate every one-based marker against the supplied passage list.
- [ ] Invalidate decisions, citations and generation metadata when the answer or context changes. Check agreement across CLI, UI and batch entry points. Test citation structure with CPU fixtures; run CiteBench/CiteEval Full and Cited evaluations separately in Colab.

**Exit check:** Inspect a supported fact, a wrong number, a conflicting pair and a processing failure without altering the answer. Each reference opens the supplied passage used for that decision. An edited input never displays stale results.

Starting points: [controlled UI](../src/ui/controlled_ui.py), [confidence UI](../src/ui/confidence_ui.py), [citation formatter](../src/citation/citation_formatter.py), [CiteBench runner](../scripts/evaluate_mitigation_citebench.py).

## M7 — Safe, optional correction · HD-V2-007

- [ ] Keep editing separate from detection and the V1 Low Confidence filter. Preserve Supported text, flag insufficient or conflicting evidence for review and take no automatic action on Incomplete. Offer a correction for a contradiction only with traceable evidence.
- [ ] If an optional generator is available, treat its rewrite as a candidate. Record attempted, failed, rejected and accepted outcomes separately. Re-extract claims, use the candidate's own metadata, reverify against the same supplied sources and rebuild citations. Honor iteration limits. Never treat the rewrite itself as evidence.
- [ ] Show a before/after diff and allow rejection or rollback. Record actual changed claim IDs, spans, replacement text and reasons. A router-skipped filter removes nothing, regardless of predictions.
- [ ] Use one action policy across batch and interactive paths. Test pre-rerank contradiction handling, failed rewrites, placeholder spans, pronoun repair and citation alignment after edits.
- [ ] Independently evaluate edits in Colab. Separate partial improvement from fully corrected answers. Count remaining and newly introduced errors, supported facts removed, answer retention and citation quality. A shorter or empty answer is not automatically safer.

**Exit check:** A missing generator leaves verification usable. A failed rewrite preserves the answer and records no improvement. Removing one of two errors is a partial repair. Before automatic changes, approve retention and new-error limits on validation data and verify them on untouched examples. Otherwise keep corrections preview-only.

Starting points: [orchestration](../src/mitigation/orchestrator.py), [router](../src/mitigation/policy_router.py), [re-prompting](../src/mitigation/reprompt.py), [filtering](../src/mitigation/claim_filter.py), [mitigation evaluation](../scripts/evaluate_mitigation_ragtruth.py).

## M8 — Comparative evaluation, documentation and release

- [ ] **Continuous checks from M0:** run model-free CPU fixtures offline without API keys. Keep Colab model-backed smoke tests, full benchmarks and paid evaluations separately selectable. Check single/batch parity and replay/live agreement.
- [ ] **Maintainability:** separate context ingestion, claim preparation, sample-level policy, metrics and run serialization as each area changes. Keep task-specific benchmark rules out of the general verifier. Validate configuration and record effective values.
- [ ] **Performance:** profile repeated NLP parsing, duplicate NLI calls, sample reuse and storage of full-vocabulary logits. Report Colab hardware, throughput, peak memory, elapsed time and cache use alongside accuracy.
- [ ] **Documentation:** reconcile the [README](../README.md), [architecture](../System_Architecture_Design.md) and [Colab instructions](../colab/README.md) with two tested workflows: offline CPU replay and fresh-runtime Colab evaluation using supplied contexts. Mark Wikipedia preprocessing and global indexes as V1-only. Keep the [original FYP checklist](../TODO_List.md) as history.
- [ ] **Release record:** include frozen manifests, per-task results, uncertainty estimates, representative regressions, cost, limitations and a V1 rollback procedure. Exclude sensitive text and restricted data from distributed artifacts. Require a separate decision to change the default or enable automatic edits.

**Release decision:** A clean CPU checkout replays the offline example. A fresh Colab session reproduces the benchmark from the pinned revision and authorized artifacts without a Wikipedia corpus. Recheck end-to-end quality on the reserved set after extraction, retrieval and UI changes. Report detection, answer quality and citation quality separately. If only the detector comparison passes, release that result without claiming better generated answers.

## First work items

1. **M0 / HD-V2-000:** Specify a versioned observation export, CPU replay fixture and interrupted-run recovery test. Include a mixed-passage false approval and a conflict. Start independent annotation early.
2. **M1 / HD-V2-008:** Specify the answer-plus-context entry point and benchmark adapters. Test the same answer against two isolated knowledge bases with no Wikipedia or generator setup.
3. **M2 / HD-V2-001:** Use the reviewed v1.2 rules and controlled fixtures (`HD-001`–`HD-064`). Before the frozen comparison, address the [pilot and experiment-freeze gates](superpowers/specs/2026-12-17-evidence-coherent-verification-design.md#193-pending-pilot-and-experiment-freeze-gates): start with about 100 development claims from at least 30 original source groups, measure binding errors and H1 opportunities, and document feasible test size, power and runtime pins.
4. **Checkpoint:** Review paired errors before adding models. Resolve rule failures on correct inputs first; prioritize M3 for mixed claims and M4 for missing decisive passages.
