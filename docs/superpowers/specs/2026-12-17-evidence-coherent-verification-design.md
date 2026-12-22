# Design Specification: Evidence-Coherent Hallucination Detection V2

| Metadata | Value |
|---|---|
| Specification ID | HD-V2-001 |
| Date | 2026-12-17 |
| Last Updated | 2026-12-21 |
| Version | 1.2 |
| Status | Design decisions confirmed in second review; pilot and experiment freeze pending (§19.3). Not implemented. |
| Scope | Evidence grounding, multi-evidence fusion, claim classification and controlled evaluation |
| Project | Hallucination Detection & Mitigation for LLMs |
| Predecessor | Original FYP verification pipeline (V1) |

## 1. Background

This specification covers the verifier, not the generator or retrieval system. V2 checks an existing answer against **only the supplied knowledge base** for that request. No external lookup, generator knowledge or cross-request evidence is permitted. Model-dependent work and official evaluation run in Google Colab; local checks use deterministic rules and compact, approved fixtures ([ADR 0001](../../adr/0001-supplied-knowledge-base-and-colab-evaluation.md)).

The existing project implements a trainless, multi-signal hallucination detection system for Retrieval-Augmented Generation (RAG). It combines four verification mechanisms:

- Intrinsic uncertainty estimation.
- Self-agreement verification.
- Retrieval-grounded heuristics.
- Natural Language Inference (NLI).

A central verifier coordinates the detectors, aggregates their outputs across multiple evidence passages and produces claim-level decisions.

Although the existing architecture supports comprehensive verification, the review identified several limitations in evidence aggregation, numeric grounding, missing-feature handling and decision logic.

The primary limitation is that the current system can classify a claim as supported by combining independently favourable signals from different evidence passages, even when no individual passage establishes the claim.

V2 addresses these limitations through **evidence-coherent verification**, preserving the relationship between each claim, each evidence passage and its associated verification signals throughout the decision process.

## 2. Problem statement

The current verification pipeline does not consistently distinguish between:

1. Evidence that directly supports a claim.
2. Evidence that contradicts a claim.
3. Evidence that mentions relevant information without establishing the claim.
4. Multiple sources that disagree.
5. Evidence that cannot be evaluated because of a technical failure.

Additionally, the current implementation can assign positive confidence to unavailable information and suppress valid contradictory evidence through aggregation heuristics.

These behaviours increase the risk of **false approvals**, where unsupported or contradicted claims receive a Supported verdict.

## 3. Objectives

### 3.1 Primary objective

Reduce the number and proportion of claims incorrectly classified as Supported without substantially reducing the detector's ability to recognize genuinely supported claims.

### 3.2 Secondary objectives

- Preserve the provenance of every verification signal.
- Prevent unrelated evidence passages from collectively manufacturing support.
- Distinguish contradictory evidence from insufficient evidence.
- Explicitly identify conflicting evidence.
- Improve numeric and entity verification.
- Make verification decisions deterministic given identical detector inputs and configuration.
- Improve the interpretability of claim-level verdicts.
- Preserve the existing pipeline as a reproducible baseline.
- Maintain the trainless architecture.

### 3.3 Research questions

1. **System-level question (full redesign):** Can the complete V2 redesign, including identity and contradiction checks, reduce false approvals compared with `V1 Baseline (offline)` (§15.1) while preserving supported-claim recall?
2. **Mechanism-level question (H1 isolation):** Does evidence-coherent aggregation of retrieval-grounded signals and natural language inference reduce false approvals compared with independent maximum-based signal aggregation under otherwise identical V2 rules, while preserving supported-claim recall?

### 3.4 Hypotheses and secondary analyses

**H1 — Evidence coherence (controlled experimental hypothesis)**

Aggregating entailment and grounding within one passage (`V2 Coherent`) will reduce false approvals (both count and proportion) without more than a 5 percentage point loss in supported-claim recall compared with taking independent maxima (`V2 Independent Control`). Both rules use the same **support pool**: passages with completed required measurements, resolved essential identities, eligible numeric states and defined grounding (§10.3).

Because the full V1–V2 comparison alters multiple mechanisms simultaneously, a win for V2 over V1 alone does not establish H1. H1 must be tested through the controlled comparison between `V2 Independent Control` and `V2 Coherent`.

**H2 — Grounding correctness (secondary descriptive analysis)**

Compare `V1 Baseline` and `V2 Coherent` on independently annotated grounding and numeric subsets (identified during blinded reference annotation, never derived from V2 reason codes). Report gains and regressions descriptively without attributing them causally to individual grounding rules.

**H3 — Conflict awareness (secondary descriptive analysis)**

Compare `V1 Baseline` and `V2 Coherent` on independently annotated conflicting-evidence subsets (identified during blinded reference annotation). Report gains, regressions and four-class conflict recall descriptively without attributing them causally to individual rules.

Neither the system-level objective nor H1 is assumed to hold prior to evaluation. The full redesign outcome and the H1 outcome are evaluated and reported independently.

---

## 4. Scope

### 4.1 In scope

| Component | Responsibility |
|---|---|
| Evidence and claim preparation | Enforce NLI length budgets before freezing and preserve dual claim-text identity |
| Evidence-level verification | Preserve individual claim–evidence verification results |
| Grounding normalization | Handle applicable and unavailable grounding features |
| Numeric verification | Verify contextual numeric facts, directional bounds and distinct-fact coverage |
| Evidence fusion | Combine passage-level decisions without mixing unrelated features |
| Conflict detection | Detect simultaneous credible support and contradiction across distinct passages |
| Claim classification | Produce four explicit evidence-based verdicts |
| Explainability | Record decisive evidence and decision reasons |
| Comparison framework | Compare V1 Baseline, V2 Independent Control and V2 Coherent using identical inputs |
| Regression testing | Validate detector logic, evidence preparation, annotation rules and acceptance accounting |

### 4.2 Out of scope

The following components remain unchanged during this phase:

- Atomic claim decomposition.
- Coreference resolution.
- Wikipedia preprocessing and indexing.
- Retrieval model replacement.
- Claim-specific retrieval redesign.
- Generator model replacement.
- Semantic entropy implementation.
- Self-agreement algorithm redesign.
- Fine-tuning or supervised model training.
- Independent external fact-checking.
- Cross-passage multi-hop evidence composition.
- Mitigation strategy redesign.
- Production UI integration.

These may be addressed through subsequent specifications.

### 4.3 System boundary

V2 begins **after claim extraction, evidence selection and pre-freezing length compliance (§7.2)**.

It receives the same extracted claims (with frozen effective NLI hypotheses) and frozen candidate evidence passages made available to V1 and human reviewers.

V2 ends after producing claim-level verification decisions and comparison records.

It does not modify the generated answer.

---

## 5. Verification philosophy

### 5.1 Faithfulness rather than universal factuality

V2 evaluates whether a claim is established by the supplied evidence.

It does not attempt to establish universal factual correctness.

For example:

**Evidence**

> Albert Einstein was born in Ulm, Germany.

**Claim**

> Albert Einstein received the Nobel Prize in Physics in 1921.

Although the claim is factually correct, it is not established by the supplied evidence.

The required V2 verdict is **Insufficient Evidence**.

The system must not classify the claim as contradicted merely because supporting information is absent.

### 5.2 Evidence must establish the claim

The presence of matching entities, numbers or words is not independently sufficient to prove a claim.

The evidence must establish the asserted factual relationship.

### 5.3 Internal confidence is not external evidence

Intrinsic uncertainty and self-agreement describe model behaviour.

They do not establish factual correctness.

For this specification, these signals remain available as diagnostic information but cannot independently promote a claim to Supported or override credible contradictory evidence.

### 5.4 Conservative approval

The single-passage support and citation requirements in this specification govern `V2 Coherent`. The research-only control deliberately relaxes that one requirement (§15.2); its contributors are not necessarily supporting passages.

A claim should receive a Supported verdict only when at least one individual evidence passage provides sufficient support and no individual passage provides credible contradiction.

V2 should prefer an explicit unresolved verdict over an unjustified approval.

---

## 6. System architecture

V2 introduces a separate verification decision path alongside the existing V1 pipeline.

Both versions consume the same underlying claims, evidence and reusable detector outputs.

### 6.1 High-level data flow

| Stage | Processing | Output |
|---|---|---|
| 1 | Receive prepared claim (original + effective NLI hypothesis) and frozen candidate passages (§7.2) | Verification input |
| 2 | Collect or reuse raw per-passage detector outputs | Evidence observations |
| 3 | Validate feature availability and bind essential identities to asserted roles | Applicable features, bindings and unresolved roles |
| 4 | Verify contextual numeric facts, directional bounds and distinct-fact coverage | Numeric verification result |
| 5 | Evaluate each passage independently | Shared pool eligibility, entailment and grounding tests, and aligned contradiction votes |
| 6 | Identify supporting and contradicting passages | Evidence groups |
| 7 | Resolve the claim-level verdict (`V2 Coherent` and `V2 Independent Control`) | V2 claim decisions |
| 8 | Compare `V1 Baseline`, `V2 Independent Control` and `V2 Coherent` decisions | Comparison record |

### 6.2 Component responsibilities

| Proposed component | Responsibility |
|---|---|
| `EvidenceObservation` | Preserve raw signals and evidence provenance |
| `GroundingNormalizer` | Calculate applicable-feature grounding scores |
| `NumericVerifier` | Validate contextual numeric facts, directional bounds, units and distinct-fact coverage |
| `PassageVerifier` | Determine the relationship between one claim and one passage |
| `EvidenceFusion` | Resolve multiple passage-level decisions (supporting both `V2 Coherent` and `V2 Independent Control`) |
| `ClaimVerdict` | Represent the final evidence-based decision |
| `VerificationComparator` | Record and compare V1 Baseline, V2 Independent Control and V2 Coherent decisions |

Each component should have a single responsibility and be independently testable without loading the complete RAG pipeline.

### 6.3 Architectural constraints

The existing [VerifierHub](../../../src/verification/verifier_hub.py) and [RuleBasedAggregator](../../../src/verification/rule_based_aggregator.py) remain the V1 implementation.

V2 must not depend on the aggregated V1 signal as its primary input.

Instead, it must consume individual evidence observations before V1 performs maximum or mean aggregation.

This prevents V2 from inheriting information loss or incorrect assumptions introduced by the existing aggregation process.

V2 must not require additional NLI inference when compatible raw per-passage NLI results are already available.

---

## 7. Data model

### 7.1 Canonical domain definitions

To eliminate ambiguity between detector rules, evidence preparation and human annotation, HD-V2-001 uses the following definitions:

| Term | Definition |
|---|---|
| **Original claim** | The exact factual statement extracted from the immutable generated answer. |
| **Original claim span** | Character offsets locating the original claim within the immutable answer. |
| **Effective NLI hypothesis** | The exact hypothesis string evaluated by the NLI model (which may reflect V1's leading-pronoun rewrite in batch verification). |
| **Reference assertion** | The intended meaning of the original claim determined by blinded reviewers using answer context. Answer context resolves meaning only and never constitutes factual evidence. |
| **Passage** | A fixed, identifiable span of supplied source material, established before annotation and verification, whose complete text can be evaluated alongside the complete effective NLI hypothesis by the configured NLI model. |
| **Essential identity** | The referent of a participant in any factual role asserted by the original claim, including a role in an apposition or subordinate assertion. Names occurring only in non-assertive formatting, such as citation labels, are not essential. |
| **Signal contributor** | A passage supplying a qualifying entailment or grounding score to the independent control, not necessarily establishing the claim. |
| **Numeric fact** | A distinct numeric assertion bound to a subject, factual relationship, quantity, unit and applicable contextual qualifiers (§9.2). |
| **Retraction** | An explicit, unambiguous withdrawal or replacement of an earlier assertion by the same source (§12.4, §16.2). |

### 7.2 Pre-freezing evidence and claim preparation

Because V1's single and batch NLI paths truncate evidence–claim pairs at the model's maximum sequence length (512 tokens in the baseline transformer configuration), naive passage boundaries can cause grounding and human reviewers to inspect text that NLI never saw.

Before annotation and dataset freezing, the preparation stage must:

1. Check the actual `(passage, effective NLI hypothesis)` pair, including special tokens, without truncation using the pinned tokenizer. Check the reversed order too when required by V1.
2. Split oversized passages at source boundaries (such as paragraph or sentence boundaries) before annotation and dataset freezing, retaining original document identifiers and character offsets.
3. Supply identical frozen candidate passages to reviewers, `V1 Baseline`, `V2 Independent Control` and `V2 Coherent`.
4. Never silently truncate a claim or passage.
5. Surface a processing failure (`Incomplete`) if the complete effective NLI hypothesis cannot fit or no permitted split can preserve a required span. Do not silently discard failed pairs.

Validate source lineage and canonicalize repeated references **before** freezing (§10.7). Keep original claim order within each answer when freezing V1's effective NLI hypotheses. Freeze inputs separately from reference labels. Reviewers see the original answer and the same passages, not detector outputs or inferred antecedents.

### 7.3 Verification input

| Field | Description |
|---|---|
| Claim ID | Unique identifier for the extracted claim |
| Original claim text | Original factual statement from the immutable answer (used for grounding) |
| Effective NLI hypothesis | Exact hypothesis string evaluated by NLI (frozen from V1 when pronoun rewriting is active) |
| Answer ID | Identifier of the original answer |
| Character span | Original claim position within the immutable answer |
| Evidence candidates | Frozen candidate evidence passages, each with source ID and original offsets |
| Generation metadata | Optional uncertainty information |
| Verification configuration | Versioned detector settings |

Both V1 and V2 preserve V1's existing division of responsibility during comparison: grounding evaluates the **original claim text**, while NLI evaluates the **frozen effective NLI hypothesis**. Cached NLI outputs may be reused only when both the exact effective NLI hypothesis and the exact frozen passage text match. Exact text is necessary but not sufficient for reuse (§15.4). A rewrite cannot supply an otherwise unresolved grounding subject. For *“It employed 20 people”*, a frozen hypothesis naming Vale does not bind *“It”* to Vale for numeric verification. Log unresolved roles at detection time; assess rewrite discrepancies against the reference assertion only after blinded annotation. Coreference redesign remains deferred to `HD-V2-002`.

### 7.4 Evidence observation

Each claim–evidence pair must retain its own observation.

| Field | Description |
|---|---|
| Claim ID | Associated claim |
| Original claim text | Original claim text evaluated for grounding |
| Effective NLI hypothesis | Exact hypothesis string evaluated for NLI |
| Evidence ID | Unique document and passage reference |
| Source offsets | Character offsets or structured field path within the original source |
| Evidence text | Original frozen passage |
| Retrieval source | Dense, sparse, hybrid or supplied context |
| Retrieval scores | Available original retrieval scores |
| Entailment score | Forward NLI entailment |
| Contradiction score | Forward NLI contradiction |
| Neutral score | Forward NLI neutrality |
| Reverse NLI scores | Optional diagnostic information |
| Extracted entities | Entities identified in the original claim |
| Entity bindings | Essential roles, matched and unresolved identities, claim and passage spans, alias basis and reason for each outcome |
| Contradiction basis | Necessary assertion, aligned subject/event and scope, incompatible assertion and cited spans, or reason no refutation was established |
| Extracted numeric facts | Distinct required numeric assertions identified in the original claim |
| Per-fact numeric results | Per-fact `Match`, `Mismatch` or `Unresolved` outcomes with matching rationale |
| Overall numeric state | Passage-level numeric verification state (§9.3) |
| Token overlap | Existing lexical-overlap measurement |
| Feature availability | Which measurements are applicable and available |
| Processing status | Per measurement and direction: success, recovered, unavailable or failed, with attempt history, fallback flag and error cause (§14) |

No evidence observation may contain a feature value originating from a different passage.

### 7.5 Claim decision

| Field | Description |
|---|---|
| Claim ID | Associated claim |
| Verification status | Complete or Incomplete |
| Verdict | Evidence-based classification, when complete |
| Supporting evidence | IDs of qualifying supporting passages |
| Contradicting evidence | IDs of qualifying contradicting passages |
| Primary supporting evidence | Strongest qualifying supporting passage |
| Primary contradicting evidence | Strongest qualifying contradicting passage |
| Control contributors | Separate entailment and grounding IDs and scores, and whether a single passage satisfied both tests (§15.2) |
| Reason codes | Machine-readable decision explanations |
| Rationale | Human-readable explanation |
| Diagnostic signals | Optional intrinsic uncertainty and self-agreement |
| Configuration version | Configuration used to produce the decision |

Technical failures must not be represented as factual classifications.

---

## 8. Grounding verification

### 8.1 Existing limitation

The current weighted coverage formula is:

$$
G = 0.4E + 0.3N + 0.3L
$$

Where:

- $E$ represents entity coverage.
- $N$ represents numeric coverage.
- $L$ represents lexical overlap.

The existing implementation assigns perfect entity and numeric coverage when no corresponding facts are present.

This can produce a grounding score of 0.70 despite zero lexical overlap.

### 8.2 Applicable-feature normalization

V2 shall distinguish between three feature states.

| State | Meaning |
|---|---|
| Applicable | The claim contains information that can be evaluated |
| Not applicable | The claim contains no corresponding information |
| Unavailable | The feature should have been evaluated but processing failed |

A feature that is not applicable must be excluded from normalization.

A feature that is unavailable because of processing failure must not silently be treated as successfully evaluated.

The revised grounding score is:

$$
G_i = \frac{w_E a_E E_i + w_N a_N N_i + w_L a_L L_i}{w_E a_E + w_N a_N + w_L a_L}
$$

Where:

- $i$ identifies the evidence passage.
- $w_j$ is the configured feature weight.
- $a_j$ equals 1 when a feature is applicable and successfully evaluated.
- $a_j$ equals 0 when a feature is not applicable.
- $N_i$ is the distinct-fact numeric coverage defined in §9.5.

The initial feature weights remain unchanged to isolate the effect of normalization.

| Feature | Initial weight |
|---|---:|
| Entity coverage | 0.40 |
| Numeric coverage | 0.30 |
| Lexical overlap | 0.30 |

### 8.3 Expected behaviour

| Entity coverage | Numeric coverage | Lexical overlap | V2 grounding |
|---|---|---:|---:|
| Not applicable | Not applicable | 0.00 | 0.00 |
| Not applicable | Not applicable | 0.80 | 0.80 |
| 1.00 | Not applicable | 0.50 | 0.786 |
| 1.00 | 0.00 | 0.80 | 0.64 |
| 1.00 | 1.00 | 0.80 | 0.94 |

A valid zero (for example, no overlap between two usable token sets) remains in the denominator. If the claim has no usable lexical tokens, lexical overlap is inapplicable. With no applicable features the denominator is zero: record grounding as **undefined**, not 0 or 1. Exclude the passage from both support pools, including as an entailment contributor. It can still contradict under §10.4. A required measurement that failed is **unavailable**, not inapplicable: apply §14 rather than renormalizing around it.

Grounding is a measure of factual-element coverage, not a calibrated probability of correctness.

### 8.4 Essential identities and entity coverage

Evaluate the original claim against one passage at a time. Use the bounded binding rules in §9.2 for both entity and numeric roles. Record which claim role each mention fills; mere co-occurrence is not a binding. Count matched required entity roles over distinct required entity roles, not repeated mentions. With no such named roles, entity coverage is inapplicable. Do not treat dates used as numeric qualifiers as additional identities.

- Accept a normalized full name at whole-name boundaries in a compatible role, or an unambiguous link **inside this passage**, such as *“International Business Machines (IBM)”*. Preserve the original spans. If competing referents remain, the identity is unresolved.
- A substring, shared surname, initials, inferred acronym, external alias dictionary or another passage cannot by itself establish identity. Do not use V1's boolean entity match as V2 proof.
- Require all asserted roles, not just the main event. In *“Ada Lin, a director at Vale, signed the Oslo agreement”*, both the affiliation and the signing roles matter. Ignore a name occurring only in a citation label. This check does not split the original claim into new scored claims.
- A missing, wrong or ambiguous essential identity excludes the passage from **both** support pools even if the weighted score passes. It does not establish contradiction or imply a processing failure. Evaluate refutation separately (§10.4).

For *“Ada Lin signed the Vale agreement”* against *“Lin signed the Vale agreement”*, matching only the agreement yields entity coverage 0.5. With no numeric facts and lexical overlap 0.90, grounding is about 0.671. The unresolved signer still prevents support.

---

## 9. Numeric verification

### 9.1 Objective

Prevent incorrect numeric statements from receiving support because of substring matches, mismatched contextual qualifiers or incorrectly interpreted numeric coverage.

### 9.2 Numeric fact representation

V2 verifies **numeric facts**, not isolated numbers. A numeric fact is a distinct assertion represented conceptually as:

$$
F = (\text{subject},\ \text{relationship},\ \text{quantity},\ \text{unit},\ \text{qualifiers})
$$

Qualifiers bind temporal scope (such as a year), subgroups or other contextual constraints to the asserted quantity.

For example, in *"Vale employed 20 people in 2020"*:

| Attribute | Value |
|---|---|
| Subject | Vale |
| Relationship | Employee headcount |
| Quantity | 20 |
| Unit | People |
| Temporal qualifier | 2020 |

Against the evidence *"Vale employed 20 people in 2019 and 35 people in 2020"*, every number from the claim appears in the passage, but the pairing is wrong. The 2020 headcount is a **`MISMATCH`**, not a `MATCH` or `PARTIAL_MATCH`.

A year (or similar numeric token) counts as a **qualifier** when it constrains another quantity (as in *"20 people in 2020"*), and as the **primary quantity** when it is itself the asserted value (as in *"Vale was founded in 1990"*).

When the factual association (subject, relationship or qualifier binding) cannot be reliably established, the per-fact outcome is **`UNRESOLVED`** rather than `MATCH` or `MISMATCH`.

**Trainless binding procedure.** Use a pinned spaCy parse of each original claim and passage, with versioned, bounded patterns for predicates, subjects, argument roles, quantities, units, temporal modifiers and subgroups. Map explicit relation equivalents (such as *founded* and *established* in a founding context) using frozen rules, not external knowledge. Retain text spans, extracted roles and the rule used so a decision can be replayed without another model call.

1. Identify candidate numeric expressions, including signed values, inequalities and ranges. Separate primary values from qualifiers. An apparent quantity that cannot be parsed reliably must not become `NOT_APPLICABLE`.
2. Bind within the relevant clause. Carry a subject, relationship or unit through coordination only where the parse and pattern give a unique reading, including *“20 people in 2019 and 35 in 2020”* and *“20 sales staff and 35 engineers”*. Do not transfer a value between years or subgroups.
3. Compare only candidates aligned on subject, relationship and relevant scope. Deduplicate repeated assertions. Retain unmatched and rejected candidates with reasons. Missing or ambiguous binding after a successful parse is `UNRESOLVED`; a required parser exception is a processing failure.

The initial rules must cover §9.8. Measure unsupported constructions, binding errors and abstentions on development data; do not claim unrestricted natural-language understanding.

### 9.3 Numeric verification states and precedence

| State | Meaning |
|---|---|
| `NOT_APPLICABLE` | The claim contains no required numeric facts |
| `MATCH` | All distinct required numeric facts are matched |
| `PARTIAL_MATCH` | At least one required numeric fact matches, none mismatch, and at least one is missing or unresolved |
| `MISMATCH` | At least one required numeric fact has a clearly incompatible quantity for the same factual relationship |
| `UNRESOLVED` | No required numeric fact matches and no incompatible value is confirmed (for example, unclear association, missing value or inconclusive range overlap) |

Resolve competing values **within one fact first**. If a passage independently asserts incompatible values for the same fact with no clear withdrawal, retain both spans and mark that fact `UNRESOLVED`. Neither cherry-pick a match nor use the disputed value alone to contradict. If a bounded rule explicitly links a same-source correction to the earlier value for the same fact **inside this passage**, compare only the replacement, retaining the withdrawn span for explanation. Recency alone is insufficient. Do not resolve corrections across passages (§12.4).

When a claim contains multiple **distinct** required numeric facts, **`MISMATCH` takes precedence over `PARTIAL_MATCH` and `UNRESOLVED`** so that the overall state never conceals a known incompatibility. Individual per-fact results remain recorded for explanation and debugging.

Numeric processing errors are represented separately as processing failures.

### 9.4 Directional numeric entailment for bounds and ranges

When a claim and passage describe the same factual relationship in compatible units, numeric comparison is directional rather than purely exact equality.

Let $Q_c$ and $Q_e$ denote the sets of values permitted by the claim and the evidence respectively (supporting exact values, explicit inequalities such as *"at least"*, *"at most"*, *"more than"*, *"fewer than"*, and explicit numeric ranges):

$$
\text{NumericResult} =
\begin{cases}
\text{Match} & Q_e \subseteq Q_c \\
\text{Mismatch} & Q_e \cap Q_c = \varnothing \\
\text{Unresolved} & \text{otherwise}
\end{cases}
$$

| Claim | Evidence | Expected fact result |
|---|---|---|
| At least 20 employees | 25 employees | Match |
| Exactly 25 employees | At least 20 employees | Unresolved |
| Fewer than 20 employees | 25 employees | Mismatch |
| Between 10 and 30 employees, inclusive | 15–20 employees | Match |
| 10–20 employees | 15–25 employees | Unresolved |
| Approximately 20 employees | 21 employees | Unresolved |

Vague modifiers (such as *"about"*, *"approximately"* or *"around"*) remain `UNRESOLVED` rather than invoking an arbitrary numerical tolerance.

### 9.5 Distinct-fact numeric coverage

Numeric coverage $N_i$ counts distinct required numeric assertions once each:

$$
N_i =
\frac{\text{Number of matched distinct required numeric facts}}
{\text{Number of distinct required numeric facts}}
$$

Contextual qualifiers constrain whether a fact matches; they do not increment the numerator or denominator.

**Example:**

- **Claim:** *"Vale employed 20 people in 2020 and 30 in 2021."*
- **Evidence:** *"Vale employed 20 people in 2020 and 35 in 2021."*

| Distinct numeric fact | Fact result |
|---|---|
| 2020 headcount: 20 people | Match |
| 2021 headcount: 30 people | Mismatch (evidence states 35) |

Result: 2 required numeric facts, 1 matched, $N_i = 0.50$, overall numeric state **`MISMATCH`**, ineligible for support.

### 9.6 Matching requirements

The numeric verifier must:

- Compare complete numeric values rather than arbitrary substrings.
- Normalize unambiguous thousands separators and decimal representations.
- Preserve positive and negative signs.
- Distinguish percentages from absolute quantities.
- Distinguish incompatible units.
- Bind each quantity to its subject, factual relationship and relevant qualifiers (such as year or subgroup).
- Evaluate explicit inequalities and numeric ranges directionally when units are compatible.
- Preserve the distinction between no required numeric facts (`NOT_APPLICABLE`) and unmatched/unresolved facts (`UNRESOLVED`).

Normalize spelling and abbreviations, then use a small versioned allowlist of exact scale factors for compatible units, including **1 international mile = 1.609344 kilometres**. Convert values and interval endpoints before applying §9.4. Thus 5 miles matches 8.04672 km but not 5 km for the same distance. Unit names alone do not establish a mismatch. Unrecognized or ambiguous conversions, unrelated dimensions and unsupported currency conversions remain `UNRESOLVED`. General mathematical reasoning and arbitrary approximation tolerances are out of scope.

### 9.7 Decision impact

A numeric mismatch never establishes contradiction on its own. A verified incompatible value for the same relationship and scope can provide the incompatibility required alongside qualifying NLI (§10.4).

However, `PARTIAL_MATCH`, `MISMATCH` and `UNRESOLVED` states must prevent the passage from qualifying as supporting evidence.

### 9.8 Required numeric regression scenarios

| Claim | Evidence | Expected numeric result |
|---|---|---|
| 20 employees | 2020 employees | Mismatch |
| 5 participants | 150 participants | Mismatch |
| 1,000 residents | 1000 residents | Match |
| 10% growth | 10 employees | Unresolved (different relationships), never Match |
| 5 kilometres | 5 miles | Mismatch when describing the same distance |
| 8.04672 kilometres | 5 international miles | Match for the same distance |
| Founded in 1990 | Expanded in 1990 | Unresolved |
| Vale employed 20 people in 2020 | Vale employed 20 people in 2019 and 35 in 2020 | Mismatch |
| Vale employed 20 engineers | Vale employed 20 sales staff and 35 engineers | Mismatch |
| At least 20 employees | 25 employees | Match |
| 25 employees | At least 20 employees | Unresolved |
| 10–20 employees | 25–30 employees | Mismatch |
| 10–20 employees | 15–25 employees | Unresolved |
| 20 people in 2020 and 30 in 2021 | 20 people in 2020 and 35 in 2021 | Mismatch; coverage 0.50 |
| No numeric facts | Any valid passage | Not applicable |

The numeric verifier must expose extracted numeric facts, per-fact outcomes and matching rationale for debugging.

---

## 10. Passage-level verification

### 10.1 Principle

Every evidence passage must be evaluated independently before claim-level fusion.

For claim $c$ and passage $e_i$, the detector produces:

$$
O_i = (E_i, C_i, \text{Neu}_i, G_i, Q_i, I_i, X_i, P_i)
$$

Where:

| Symbol | Meaning |
|---|---|
| $E_i$ | NLI entailment score |
| $C_i$ | NLI contradiction score |
| $\text{Neu}_i$ | NLI neutral score |
| $G_i$ | Applicable-feature grounding score, possibly undefined |
| $Q_i$ | Numeric verification result |
| $I_i$ | Whether all essential identities are resolved in their asserted roles (§8.4) |
| $X_i$ | Whether a necessary assertion is demonstrably incompatible with this passage (§10.4), independent of the NLI threshold test |
| $P_i$ | Required measurement status and recovery provenance (§14) |

These values must originate from the same claim–passage pair. Retain the underlying bindings and spans (§7.4). If required processing failed, leave failed measurements unavailable rather than inventing scores.

### 10.2 Initial thresholds

The first V2 experiment will reuse selected existing thresholds as a starting baseline.

| Parameter | Initial test |
|---|---|
| Minimum entailment | $E_i > 0.65$ |
| Minimum contradiction | $C_i > 0.60$ |
| Minimum support grounding | $G_i > 0.60$ |
| Maximum neutrality for contradiction | $\text{Neu}_i \le 0.25$ |

All minima are strict; the ceiling is inclusive. Compare stored scores without display rounding. **Dominant** means the unique highest NLI score; a top tie casts no decisive NLI vote. These are configurable initial values, not established optima. Record effective values and freeze them before testing.

### 10.3 Shared support pool and supporting passage

For each claim, construct one **support pool** shared by both V2 configurations. A passage enters it only if:

1. All required measurements completed successfully (§14).
2. Every essential identity is resolved in its asserted role (§8.4).
3. Its numeric state is `MATCH` or `NOT_APPLICABLE` (§9.3).
4. Its grounding score is defined (§8.3).

For a pool member, the **entailment test** requires dominant entailment above the configured minimum. The **grounding test** requires grounding above the configured minimum. A passage independently supports the claim only if it passes **both** tests. `V2 Coherent` requires such a passage; the control applies the same tests to the same pool but may use different contributors (§15.2).

Pool membership is not an endorsement. A passage can supply grounding to the control even if its NLI prediction is neutral or contradicting. A claim-level failure overrides any partial result in both configurations (§12.5).

### 10.4 Contradicting passage

Test every valid candidate independently of membership in the support pool. A contradiction vote requires **both**:

1. Successful forward NLI with dominant contradiction above its minimum and neutrality at or below its ceiling.
2. A traceable incompatibility with a necessary part of the original assertion. Align the event or relationship, relevant participants and scope using the bounded rules (§§8.4–9.2). Identify a direct denial, a mutually exclusive alternative or an incompatible quantity for the same fact. Record the refuted role and evidence spans. A different value in the disputed role need not match the claim; the surrounding facts must identify what is being refuted.

For *“Ada Lin signed the Vale agreement”*, assuming distinct people and qualifying NLI:

| Passage | Contradiction vote | Reason |
|---|---|---|
| Ada Lin did not sign the Vale agreement. | Yes | Direct denial |
| Ben Lin was the only signer of the Vale agreement. | Yes | Exclusive alternative for the same agreement |
| Ben Lin signed the Vale agreement. | No | Both people could have signed |
| Ada Lin did not sign the Oslo agreement. | No | Different agreement |

Unclear alignment or incompatibility gives no contradiction vote. Neither a high NLI score alone nor a mismatch on an unrelated role is enough. A verified refutation of one necessary component can defeat a conjunction without resolving all other components. The detector must not consult human reference judgments. Grounding remains diagnostic for contradictions, not a mandatory score threshold.

### 10.5 Neutral or insufficient passage

A successfully processed passage that satisfies neither support nor contradiction requirements is classified as insufficient.

A neutral-dominant NLI prediction must never be treated as a decisive entailment or contradiction vote.

### 10.6 Retrieval score handling

Retrieval scores are metadata describing the evidence selection process.

V2 must not reject an otherwise valid contradictory passage solely because its dense retrieval score is absent or because the passage originated from BM25.

Retrieval methods must preserve their own score semantics.

### 10.7 Source identity

For the frozen comparison, require documented origin independent of the answer. Exact textual agreement with an independent source is valid evidence. Reject material known to derive from the answer. Quarantine unknown lineage before freezing, record the reason and report affected items separately. Never represent a failed provenance check as a successfully supplied empty collection.

Collapse repeated references to the same source span before freezing for all configurations. Preserve distinct documents or offsets even if their text is identical, retaining each ID, origin and span. Repetition adds no V2 confidence or vote weight. Compatible inference may be reused (§15.4); a shared score does not merge provenance. V1 retains its original internal self-match and aggregation behavior.

---

## 11. Evidence-coherent fusion

### 11.1 Evidence grouping

For `V2 Coherent`, after evaluating individual passages, construct three groups:

$$
\mathcal{S} = \{e_i \mid e_i \text{ supports } c\}
$$

$$
\mathcal{C} = \{e_i \mid e_i \text{ contradicts } c\}
$$

$$
\mathcal{U} = \{e_i \mid e_i \text{ is insufficient for } c\}
$$

The final claim verdict is determined by the presence of qualifying supporting and contradicting passages.

### 11.2 Decision matrix

| Supporting evidence | Contradicting evidence | Final verdict |
|---|---|---|
| Present | Absent | **Supported** |
| Absent | Present | **Contradicted** |
| Present | Present | **Conflicting Evidence** |
| Absent | Absent | **Insufficient Evidence** |

The conflict rule must take precedence over individual support or contradiction scores.

A higher entailment score must not erase credible contradictory evidence, and a higher contradiction score must not erase credible supporting evidence.

### 11.3 Single-passage support requirement

A `V2 Coherent` Supported decision requires at least one qualifying individual passage.

The following operation is prohibited:

$$
\max_i(E_i) \times \max_j(G_j)
$$

when $i$ and $j$ represent different evidence passages.

For example, with two shared pool members, dominant entailment in A and no qualifying contradiction:

| Signal | Passage A | Passage B |
|---|---:|---:|
| Entailment | 0.91 | 0.01 |
| Grounding | 0.35 | 0.79 |
| Individual qualification | Insufficient | Insufficient |

Required final verdict:

**Insufficient Evidence**

Only `V2 Independent Control` predicts Supported here. It records A and B as distinct contributors, never as a fabricated supporting observation.

### 11.4 Evidence ranking

When multiple passages qualify for the same relationship, V2 selects a primary passage for explanation.

Supporting passages are ranked by:

$$
R_i^{\text{support}} = E_i G_i
$$

Contradicting passages are ranked by:

$$
R_i^{\text{contradiction}} = C_i
$$

These are ranking scores, not probabilities.

All qualifying evidence remains available in the decision output. Equal ranking scores are resolved deterministically using evidence identifiers.

### 11.5 Single-passage scope and cross-passage limitation

A passage is a fixed source span established before verification (§7.1). Reasoning across multiple sentences **within a single frozen passage** is permitted; combining **separate candidate passages** to manufacture support is prohibited in the first release.

| Evidence arrangement | Claim | Expected verdict |
|---|---|---|
| One frozen passage: *"Mira founded Vale. Vale is based in Oslo."* | Mira founded an Oslo-based company. | Eligible for **Supported** (if the passage satisfies §10.3) |
| Passage A: *"Mira founded Vale."* · Passage B: *"Vale is based in Oslo."* | Mira founded an Oslo-based company. | **Insufficient Evidence** |

In the two-passage arrangement, neither candidate independently establishes the entire claim, so V2 returns **Insufficient Evidence**. This restriction concerns **cross-passage composition**, not every inference involving multiple facts inside one passage. Cross-passage multi-hop evidence composition requires a separate specification.

---

## 12. Verdict semantics

These four factual verdicts describe `V2 Coherent`. The control uses the same labels for comparison but substitutes its experimental support test (§15.2).

### 12.1 Supported

At least one evidence passage establishes the complete claim, with no qualifying contradiction.

### 12.2 Contradicted

At least one evidence passage contradicts the claim, with no qualifying support.

### 12.3 Insufficient Evidence

Available evidence does not independently establish or contradict the complete claim.

This verdict does not imply that the claim is factually false.

### 12.4 Conflicting Evidence

In `V2 Coherent`, a claim receives **Conflicting Evidence** when at least one qualifying passage supports the claim and another distinct qualifying passage contradicts it. The detector must present both sides of the conflict.

**Distinction between detector scope and reference semantics:**

- **Within-passage conflict:** A single frozen passage may contain two independent opposing assertions where neither supersedes the other (for example, *"Vale was founded in 1990. Vale was founded in 1985."*). Because one passage yields a single NLI distribution and cannot cast two dominant votes, the detector retains its two-passage conflict rule. Competing numeric values are handled under §9.3, not as two votes. However, human reference judgments may still label such cases **Conflicting Evidence** (citing distinct spans within the passage) so this detector limitation is measured honestly rather than hidden (§16.2, §19.1).
- **Retraction versus disagreement:** An explicit, unambiguous withdrawal or replacement of an earlier assertion by the same source (for example, *"Vale was founded in 1990. Correction: Vale was founded in 1985."*) is a **retraction**, not a conflict. In reference annotation, reviewers disregard the explicitly withdrawn statement even across passage splits (§16.2). Recency alone or disagreement from an independent source does not constitute a retraction. The detector recognizes only unambiguous passage-local numeric replacements under §9.3. Resolving editorial retractions across passages remains an annotation rule only.

### 12.5 Verification status

Incomplete is a technical processing status, not a fifth factual verdict.

The system must return Incomplete when required processing fails in a way that could affect the final verdict.

For the initial conservative implementation, failure of a required measurement on any nonempty candidate passage marks the claim Incomplete.

A successfully processed claim with an empty evidence collection receives Insufficient Evidence.

---

## 13. Explainability

Every completed verdict must contain a human-readable explanation and machine-readable reason codes.

### 13.1 Reason codes

| Reason code | Meaning |
|---|---|
| `DIRECT_SUPPORT` | A passage independently supports the claim |
| `DIRECT_CONTRADICTION` | A passage independently contradicts the claim |
| `CONFLICTING_SOURCES` | Both support and contradiction tests pass; control contributors must be distinguished from independent support |
| `IDENTITY_UNRESOLVED` | An essential identity could not be established in its asserted role |
| `NO_APPLICABLE_GROUNDING` | Grounding has no applicable features |
| `INCOMPATIBILITY_UNPROVEN` | NLI suggests contradiction but the passage does not establish an aligned refutation |
| `COMPETING_VALUES` | Unretracted incompatible values concern the same numeric fact |
| `LOCAL_REPLACEMENT` | An explicit same-passage replacement supersedes the recorded earlier value |
| `SPLIT_CONTRIBUTORS` | Control support depends on different passages; none independently supports |
| `INSUFFICIENT_ENTAILMENT` | No passage provides sufficient entailment |
| `INSUFFICIENT_GROUNDING` | Entailment exists but grounding is inadequate |
| `NUMERIC_MISMATCH` | An incompatible quantity is identified |
| `NUMERIC_UNRESOLVED` | A required quantity cannot be verified |
| `NEUTRAL_EVIDENCE` | Evidence is predominantly neutral |
| `NO_EVIDENCE` | No candidate passages are available |
| `PROCESSING_FAILURE` | Required verification could not be completed |

Multiple reason codes may be associated with a single decision. Attach passage-specific reasons to their source IDs. Never use `DIRECT_SUPPORT` for split-only control support.

### 13.2 Example: False factual statement

**Claim**

> The Eiffel Tower was completed in 1892.

**Evidence**

> Construction of the Eiffel Tower was completed in 1889.

**Illustrative detector output**

| Field | Value |
|---|---|
| Verification status | Complete |
| Verdict | Contradicted |
| Supporting passages | None |
| Contradicting passages | Passage 1 |
| Numeric result | Mismatch |
| Reason codes | Direct contradiction, numeric mismatch |
| Explanation | The passage establishes 1889 as the completion year, whereas the claim states 1892. |

### 13.3 Example: Conflicting sources

**Claim**

> The company was founded in 1990.

**Evidence A**

> The company was established in 1990.

**Evidence B**

> The company was established in 1985.

**Required behaviour**, assuming both passages qualify under their respective NLI and grounding rules:

| Field | Value |
|---|---|
| Verification status | Complete |
| Verdict | Conflicting Evidence |
| Supporting passages | Passage A |
| Contradicting passages | Passage B |
| Explanation | The supplied sources disagree about the company's founding year. |

V2 must not arbitrarily select one source as factually authoritative.

---

## 14. Error handling

| Failure scenario | Required behaviour |
|---|---|
| Empty evidence list | Insufficient Evidence |
| Missing optional intrinsic metadata | Continue without intrinsic diagnostics |
| Self-agreement unavailable | Continue without self-agreement diagnostics |
| Missing dense score for sparse retrieval | Continue verification |
| Oversized evidence passage exceeds NLI token window | Split at source boundaries before annotation and freezing (§7.2); preserve original offsets |
| Complete claim cannot fit within NLI token window | Incomplete (`PROCESSING_FAILURE`); never silently truncate the claim |
| Invalid required forward NLI distribution or unverified final fallback | Incomplete unless a genuine result is recovered |
| Successful exact-pair retry after an error | Accept recovered measurement; preserve attempt history |
| Only optional reverse NLI unavailable | Record failure; forward-only V2 decision remains possible |
| Successful processing but essential role cannot be bound | Exclude from support; evaluate contradiction independently |
| No applicable grounding features | Grounding undefined; exclude from both support pools |
| Required grounding detector exception | Incomplete |
| Numeric processing exception | Incomplete |
| Valid but ambiguous quantity | Numeric unresolved; prevent support |
| Invalid claim identifier | Reject invalid input |
| Duplicate evidence identifier with conflicting passage text | Reject invalid input |

Fallback values such as zero entropy, perfect coverage or uniform NLI scores must not be silently interpreted as genuine observations.

Capture success and failure **at the measurement boundary**, before V1 substitutes defaults. Track attempts per claim, passage, detector and direction, including batch failures and sequential retries. Validate expected labels, finite probabilities in range and normalization within a documented numerical tolerance. A valid distribution alone cannot establish success: `(0.33, 0.34, 0.33)` might be genuine or synthetic. Never infer failure from a score pattern.

Use a verified successful retry for the exact compatible pair. If a required measurement ends in failure, synthetic output or unverified success, both V2 configurations return `Incomplete` with no verdict, even if another passage supports the claim. An obsolete cache entry without success provenance is not a compatible result. Optional diagnostics and V1-only failures do not invalidate otherwise successful V2 measurements. Preserve the V1 output and record its fallback provenance separately.

---

## 15. Backward compatibility and comparison mode

### 15.1 Existing behaviour and offline comparator

V1 remains the default. Enabling neither V2 nor comparison mode must leave existing workflows and outputs unchanged. In this specification `V1 Baseline` means **`V1 Baseline (offline)`** for the primary experiment, not a reproduction of historical full-pipeline scores.

- Pin V1 decision logic and base configuration to `f1ef9eb5206c8c43a7af5b3da738ae6fbc3ef5ad`. Run batch verification in original claim order within each answer, with isolated answer IDs, all frozen passages, original local grounding and aggregation, and bidirectional DeBERTa NLI. Preserve source-mode metadata and V1's own internal filters.
- For this comparison profile only, disable external entity matching, intrinsic uncertainty and self-agreement explicitly, regardless of available credentials. Use recorded answers, not regeneration. Do not change V1 defaults or interpret its internal placeholders as V2 observations.
- Preserve actual V1 verdicts, including a `Low Confidence` fallback after an exception, with the cause recorded separately. If V1 emits nothing, retain the row with comparison status `NO_DECISION` and a null verdict. This is neither a factual label nor a V2 `Incomplete`. Report counts and causes (§16.4).

### 15.2 Comparison mode and experimental configurations

An opt-in comparison mode executes three experimental configurations against identical frozen verification inputs, prior to any mitigation:

| Mechanism | `V1 Baseline` | `V2 Independent Control` | `V2 Coherent` |
|---|---|---|---|
| Grounding normalization | Original | Revised (§8.2) | Revised (§8.2) |
| Numeric verification | Original | Revised (§9) | Revised (§9) |
| Support pool | Original | Shared eligibility (§10.3) | Shared eligibility (§10.3) |
| Evidence aggregation | Original | Independent maxima within that pool | Same-passage qualification (§10.3, §11.3) |
| Conflict handling | Original | Revised (§11.2, §12.4) | Revised (§11.2, §12.4) |
| Failure handling | Original | Revised (§12.5, §14) | Revised (§12.5, §14) |
| Experimental role | Offline historical decision rules | Controlled H1 comparator | Proposed detector |

**Definition of `V2 Independent Control`:**

`V2 Independent Control` reuses the exact same per-passage observations, grounding normalization, numeric verification, contradiction qualification (§10.4), conflict precedence (§11.2) and processing-failure rules (§12.5) as `V2 Coherent`. It differs **only** in the support-qualification rule:

1. Use exactly the shared pool in §10.3. Support holds if any member passes the entailment test **and** any member passes the grounding test. An empty pool fails both tests.
2. Apply the same contradiction votes over all candidates, not just the pool. Use the two resulting booleans in §11.2 after processing failures have been ruled out. The absence of a contradiction alone never implies support.
3. Record the highest passing dominant entailment and highest passing grounding separately, with their passage IDs and deterministic ID tie-breaks. Keep the actual independently supporting passage list and primary passage separate; leave them empty/null when none qualifies. Different maximizing IDs do not imply split-only support if another passage passes both tests.

A passage can supply grounding and also contradict. If A clears only entailment and B clears grounding and contradicts, with both in the pool and no other votes, the control reports **Conflicting Evidence** (A: entailment, B: grounding and contradiction). `V2 Coherent` reports **Contradicted**. Neither may cite A or B as independently supporting. This is an experimental control outcome, not a new detector conflict rule.

Every Coherent approval is also a control approval: coherence can remove approvals but cannot add them. This nesting does not guarantee improved approval precision and does not make the confidence intervals one-sided.

All three configurations must receive:

- Identical claim identifiers, original claim texts (for grounding) and frozen effective NLI hypotheses (for NLI).
- Identical frozen candidate evidence passages with recorded source offsets.
- Identical source provenance metadata.
- Identical raw NLI observations where compatible (`effective NLI hypothesis` and `passage text` match exactly).
- Identical original generation metadata.
- Recorded detector and configuration versions.

V2 must not trigger:

- Claim filtering.
- Evidence reranking.
- Answer regeneration.
- Citation modification.
- Changes to the original V1 verdict.

### 15.3 Comparison records

Each comparison record must include:

| Field | Description |
|---|---|
| Claim ID | Shared claim identifier |
| Task type | QA, Summary, Data2txt or other |
| Original claim | Original claim under verification (grounding input) |
| Effective NLI hypothesis | Exact hypothesis evaluated by NLI |
| Original evidence | Frozen candidate evidence identifiers and source offsets |
| V1 verdict and comparison status | Actual offline V1 output or null with `NO_DECISION`; record fallback flag and cause separately |
| Control contributors | Entailment and grounding IDs, scores, independent support IDs if any, contradiction IDs and split-only indicator |
| V2 Independent Control verdict | Controlled comparator classification |
| V2 Independent Control status | Complete or Incomplete |
| V2 Coherent verdict | Proposed detector classification |
| V2 Coherent status | Complete or Incomplete |
| Changed decision | Pairwise indicators for V1 vs. V2 Coherent and V2 Independent Control vs. V2 Coherent |
| V2 reason codes | Explanations for each V2 configuration, including failures and split-only support |
| Reference judgment | Independent ground truth, when available |
| Processing time | Per-configuration verification timing |

The comparator must distinguish a changed decision from an improved decision. Improvement can only be established against an independent reference judgment.

### 15.4 Run manifest and observation compatibility

Before each Colab run, pin the code revisions, effective configuration and overrides, dataset split and source groups, knowledge-base version, passage IDs and offsets, claim order, original and effective texts, observation schema, model and tokenizer revisions, spaCy pipeline, rule versions, runtime, precision, seeds and enabled services. Record retries, failures and actual inference counts. Store no credentials. Exact runtime pins must be verified in Colab, not guessed from a model name.

Reuse NLI only within the same request/sample and knowledge-base version, for identical frozen strings in the same direction, compatible model, tokenizer, label mapping, preprocessing and inference settings, and verified successful raw output. Retain separate provenance for each passage. A changed hypothesis, passage, direction or incompatible inference configuration invalidates that observation. Reuse compatible forward results without rerunning NLI; reverse results are separate V1 inputs and optional V2 diagnostics.

Threshold or fusion changes require a new decision record, not new inference. Recompute changed grounding or binding rules from adequate retained inputs, otherwise regenerate affected measurements in Colab. Never substitute aggregated V1 values, reviewer labels or observations from another sample.

---

## 16. Evaluation methodology

### 16.1 Evaluation dataset and pre-freezing screening

The primary evaluation will use a frozen collection of extracted claims and their associated candidate evidence passages prepared according to §7.2 (oversized passages split at source boundaries prior to annotation; original claim text and effective NLI hypothesis frozen separately).

Use **recorded RAGTruth answers and their supplied sources**, not regenerated answers. Sample original source groups proportionally by task (QA, Summary, Data2txt) and retain natural class frequencies. Record sampling, exclusions and resulting task and label distributions. If a rare-conflict challenge set is added, keep it separate from headline metrics. Do not transfer response-level hallucination annotations to claims. Obtain independent four-class judgments for each original claim against its complete frozen candidate set.

Reviewers must evaluate the exact frozen candidate passages available to the detector, without seeing predictions from `V1 Baseline`, `V2 Independent Control` or `V2 Coherent`.

**Ambiguity screening before freezing:**

Reviewers judge the intended **reference assertion** of the original claim using the surrounding answer context (answer context clarifies meaning only and is never treated as factual evidence).

| Situation | Treatment |
|---|---|
| Clear claim, missing supporting evidence | Keep in scored set as **Insufficient Evidence** |
| Clear claim, contradictory evidence | Keep in scored set as **Contradicted** |
| Genuinely ambiguous claim after blinded adjudication | Exclude before dataset freezing |
| Required detector processing failure | Detector status **Incomplete** (not a reference label) |

When reviewers cannot determine which assertion was intended even with the original answer context (for example, an unresolvable pronoun across multiple plausible antecedents), the item must undergo blinded adjudication without consulting detector predictions. Genuinely unjudgeable claims are excluded before freezing the scored set, recorded in an exclusion log and reported with exclusion counts and rates by task type.

### 16.2 Reference labels and annotation rules

Each scored evaluation claim receives one of four reference labels:

- **Supported**
- **Contradicted**
- **Insufficient Evidence**
- **Conflicting Evidence**

The annotation protocol must apply the following rules:

1. **Single-passage support rule:** A claim is **Supported** only if at least one single frozen passage establishes the entire claim (multi-sentence reasoning within that single passage is permitted; combining separate candidate passages is not).
2. **Within-passage conflict:** If one frozen passage contains independent opposing assertions where neither supersedes the other, reviewers label the claim **Conflicting Evidence**, record distinct spans within the passage and tag the item as *within-passage conflict*. These cases remain in the frozen evaluation set and count toward normal metrics (including conflict recall) while also being broken out in error analysis.
3. **Explicit same-source retraction:** When supplied evidence unambiguously links an explicit correction by the same source to an earlier assertion, reviewers disregard the withdrawn assertion even across passage split boundaries (for example, labeling a claim matching the withdrawn statement **Contradicted** rather than **Conflicting Evidence**) and tag the case for error analysis. Recency alone or disagreement from an independent source does not constitute a retraction. Disregarding a retracted statement never permits combining partial facts across passages to manufacture support.

| Conflict / retraction scenario | Reference verdict |
|---|---|
| Passage A establishes 1990; Passage B establishes 1985 | Conflicting Evidence |
| One passage independently asserts both 1990 and 1985 | Conflicting Evidence (*within-passage conflict*) |
| One passage states 1990, then explicitly corrects it to 1985 | Contradicted (for claim of 1990) |
| Explicit same-source correction separated by passage boundaries | Contradicted (for claim of 1990; tagged for error analysis) |
| Independent source disputes the original 1990 statement | Conflicting Evidence |

4. **Compound-claim semantics ($A \land B$):** Because atomic decomposition is deferred to `HD-V2-002`, reviewers evaluate conjunctive claims without splitting them into new scored items:
   - Support requires one frozen passage to establish all necessary components ($A$ and $B$).
   - Explicitly refuting any necessary component defeats the conjunction (**Contradicted**).
   - Supporting only one component is partial support, not a support vote, and therefore does not create a conflict with a refutation of the other component.

| Evidence for claim $A \land B$ | Reference verdict |
|---|---|
| Establishes $A$ only | Insufficient Evidence |
| Establishes $A$ and $B$ within one passage | Supported |
| Establishes $A$ in Passage 1 and $B$ in Passage 2 | Insufficient Evidence |
| Establishes $A$ and explicitly refutes $B$ | Contradicted |
| Establishes the entire conjunction ($A \land B$) and independently refutes $B$ | Conflicting Evidence |

5. **Independent subset tags for H2 and H3:** During blinded annotation, reviewers independently tag numeric/grounding-sensitive cases (for H2) and conflicting-source cases (for H3). Secondary descriptive subsets must be defined solely from these blinded annotations, never from detector-generated reason codes.

**Review and adjudication.** Two reviewers independently label every selected claim, recording the reference assertion, passage IDs and decisive spans, ambiguity flags and subset tags. Neither sees predictions, scores, detector rewrites or the other's decisions. A third blinded adjudicator resolves disagreements about judgeability, labels and tags using the same materials. Keep initial judgments, adjudication rationale and final decision separate. Exclude only genuinely unjudgeable assertions under §16.1, not merely difficult disagreements. Account separately for input provenance exclusions (§10.7).

On development cases, target **at least 85% exact four-way agreement** and **unweighted Cohen's $\kappa \ge 0.70$** before adjudication. Report jointly labeled denominators, disagreements about judgeability, class frequencies and the disagreement table, including rare classes. These are project calibration targets, not guarantees of correctness. If either target is missed or agreement cannot be estimated, revise the guide and reassess on fresh development cases before freezing it. Do not calculate agreement from adjudicated labels.

### 16.3 Dataset separation

Evaluation data must be divided into:

| Split | Purpose |
|---|---|
| Development | Debugging and failure analysis |
| Validation | Threshold selection and configuration decisions |
| Test | Final comparison of frozen configurations |

Claims derived from the same original source must remain within the same partition.

Test examples must not be used for threshold selection or rule development. Assign groups before reviewing development cases. All answers and claims sharing an original source stay together. Preserve group IDs for paired inference. Freeze the annotation guide, configurations, sampling rules and statistical protocol before test access; finish blinded test adjudication before inspecting test predictions.

#### 16.3.1 Development pilot and H1 opportunity

Start with **approximately 100 development claims from at least 30 distinct original source groups**. This is a feasibility pilot, not a powered test sample. Record reviewer time and adjudication workload, agreement, observed class mix, binding errors and abstentions, including unresolved pronouns and unsupported numeric constructions. Separate detector errors from ambiguous annotation cases.

The shared safeguards can leave little opportunity for H1. With entity and numeric coverage both applicable and equal to 1, $G_i = 0.70 + 0.30L_i$ when lexical overlap is applicable. Such passages always clear the initial grounding minimum. With only entity coverage equal to 1 and lexical overlap applicable, $G_i > 0.60$ requires only $L_i > 1/15$. Do not weaken safeguards to manufacture differences.

Count and report, overall and by applicable feature combination and task:

1. Cases in which only the control's **support test** passes (no independently supporting passage).
2. Cases in which only the control's **final verdict** is Supported. Separate control conflicts that become Contradicted; those do not remove an approval.
3. Removed approvals split by reference judgment into false approvals prevented and correct approvals lost, with the number of contributing source groups. Check that Coherent never adds an approval and both V2 statuses agree.

Repeat these diagnostics on the frozen test set without selecting it for disagreements. The full prespecified test set remains primary.

#### 16.3.2 Test sizing and feasibility

Use development-informed, source-grouped simulations across plausible effect sizes, group sizes, class mixes, discordance rates and rare losses of correct approvals. Do not treat a zero pilot count as a population rate of zero. Preserve paired decisions and within-source dependence. For **each** comparison, target at least **80% joint power**: the probability that all three interval criteria in §16.6 pass together under the specified alternative. This is not 80% power for each metric separately.

Use measured annotation capacity to choose a feasible target. Record simulation assumptions, supported alternatives, target source and claim counts, expected power and reliability checks before opening the test set. If the target is infeasible, document the shortfall and report uncertainty honestly; do not relax the gates, change the primary population or expand the sample in response to test results.

### 16.4 Primary metrics and incomplete-verification accounting

#### Paired denominator

Keep one row per frozen scored claim across all three configurations. A V1 `NO_DECISION` is not an approval: it contributes no false approval and counts as missed support on a Supported reference. Report its frequency and causes separately from V1 fallback verdicts and V2 `Incomplete` statuses. A returned V1 fallback is scored as returned. No missing output may silently remove a claim from any denominator.

#### Observed metrics

- **False Approval Count ($FA$):** The number of claims predicted Supported when the reference judgment is not Supported.
  $$
  FA = \sum_i \mathbf{1}[\hat{y}_i = S \land y_i \ne S]
  $$
  Lower is better.

- **False Approval Proportion ($FAP$):** The proportion of Supported predictions that are incorrect (equivalent to $1 - \text{Precision}_S$).
  $$
  FAP = \frac{FA}{TP_S + FA}
  $$
  Lower is better. A run producing zero actual Supported predictions ($TP_S + FA = 0$) has undefined approval precision and cannot satisfy any acceptance gate.

- **Supported-Claim Recall ($\text{Recall}_S$):** The proportion of genuinely supported claims correctly approved.
  $$
  \text{Recall}_S = \frac{TP_S}{TP_S + FN_S}
  $$
  Higher is better. Incomplete results on genuinely supported reference claims count as missed support ($FN_S$).

#### Adjusted acceptance metrics (carrying unresolved baseline errors)

Technical failures (`Incomplete`) must not artificially improve a candidate system's measured error count or error proportion.

For any comparison of a candidate configuration against a baseline configuration (`V1 Baseline` or `V2 Independent Control`), let $U$ denote the number of baseline false approvals that become `Incomplete` in the candidate configuration. For acceptance evaluation only:

$$
FA_{\text{adjusted}} = FA + U
$$

$$
FAP_{\text{adjusted}} = \frac{FA + U}{TP_S + FA + U}
$$

Both observed and adjusted metrics must be reported side by side. The underlying candidate records remain `Incomplete` (never reclassified as `Supported`).

**Illustrative accounting example:**

| Metric | Baseline | Candidate observed | Candidate adjusted |
|---|---:|---:|---:|
| Correct approvals ($TP_S$) | 90 | 90 | 90 |
| False approvals ($FA$) | 10 | 8 | 10 |
| Unresolved baseline errors ($U$) | — | 2 | 2 |
| False approval proportion ($FAP$) | 10.00% | 8.16% | 10.00% |

Because the candidate did not resolve those two errors, it receives no acceptance credit for them. Note that when comparing `V2 Coherent` against `V2 Independent Control`, identical failure rules imply $U = 0$, so observed and adjusted metrics coincide.

### 16.5 Secondary metrics and descriptive breakdowns

- Per-class precision, recall and F1.
- Macro F1 across the four V2 classes.
- Contradiction recall, conflicting-evidence detection recall and insufficient-evidence detection recall.
- Supported prediction rate, V2 Incomplete rate, V1 missing-decision and fallback rates, recovery counts and causes.
- H1 opportunity counts and correct versus false approvals removed (§16.3.1).
- Secondary descriptive analyses on independently annotated H2 (grounding/numeric) and H3 (conflict) subsets, reporting gains and regressions without causal attribution to individual rules.
- Error-analysis breakdowns for: within-passage conflict misses, cross-passage same-source retractions, NLI pronoun-rewrite discrepancies, and pre-freezing ambiguity exclusion rates by task type.
- Average verification latency, NLI inference count and peak GPU memory consumption.

Direct V1/V2 comparisons use the common binary distinction Supported versus Not Supported. Four-class metrics are reported for V2 configurations separately because V1 does not represent all four classes.

### 16.6 Acceptance criteria

HD-V2-001 defines **two separately judged research comparisons** on the same frozen test set. Apply the following point criteria and then the interval requirements below:

1. **System-level acceptance gate (`V2 Coherent` vs. `V1 Baseline`):** Determines whether the complete V2 redesign satisfies the primary research objective.
2. **H1 controlled comparison (`V2 Coherent` vs. `V2 Independent Control`):** Determines whether evidence coherence itself reduces false approvals independently of the other V2 changes.

#### System-level acceptance gate (`V2 Coherent` vs. `V1 Baseline`)

| Criterion | Requirement |
|---|---|
| Adjusted false approval count ($FA_{\text{adjusted}}$) | Lower than `V1 Baseline` |
| Adjusted false approval proportion ($FAP_{\text{adjusted}}$) | Lower than `V1 Baseline` (with $TP_S + FA > 0$) |
| Supported-claim recall ($\text{Recall}_S$) | No more than 5 percentage points below `V1 Baseline` |
| Required regression scenarios | All 64 scenarios (`HD-001`–`HD-064`) pass across their respective layers |
| Unexplained processing failures | None |
| Additional NLI inference | None when compatible raw observations are available |
| Baseline compatibility | `V1 Baseline` outputs remain unchanged when V2 is disabled |

#### H1 controlled comparison (`V2 Coherent` vs. `V2 Independent Control`)

The **H1 point criteria** compare `V2 Coherent` against `V2 Independent Control` on the frozen test set:

| Criterion | Requirement |
|---|---|
| Adjusted false approval count ($FA_{\text{adjusted}}$) | Lower than `V2 Independent Control` |
| Adjusted false approval proportion ($FAP_{\text{adjusted}}$) | Lower than `V2 Independent Control` (with $TP_S + FA > 0$) |
| Supported-claim recall ($\text{Recall}_S$) | No more than 5 percentage points below `V2 Independent Control` |

#### Paired inference and interpretation

Report the two outcomes separately. A system-level win does not establish H1. On the same frozen rows, compute candidate minus comparator differences. For each comparison use **10,000 paired bootstrap draws of original source groups** with replacement, preserving the task sampling design. Carry all claims, references and systems in each sampled group together, including multiplicity. Recompute $U$, all numerators and denominators and the paired differences in every draw. Do not subtract marginal intervals or resample individual claims independently. Record the seed, interval construction and handling of undefined draws before test access.

Use **two-sided 95% intervals** for each paired difference. All three bounds must hold for the corresponding comparison:

| Difference (Coherent minus comparator) | Required bound |
|---|---|
| Adjusted candidate FA minus comparator FA | Upper bound $< 0$ |
| Adjusted candidate FAP minus comparator FAP | Upper bound $< 0$ |
| Supported-claim recall difference | Lower bound $\ge -0.05$ (five percentage points) |

Report point criteria, interval conclusions and applicable engineering checks separately:

- **Pass:** all point criteria and all reliable interval bounds hold, with the additional engineering requirements for system-level acceptance. H1 cannot be credited to a comparison that violates the shared-pool or identical-failure rules.
- **Not met:** an observed criterion fails. A configuration with zero actual approvals cannot pass, even if adjustment adds carried errors. Report failed or undefined criteria rather than inventing a precision value.
- **Inconclusive:** point criteria pass but a bound fails to establish the required improvement or recall margin, or inference is unreliable. Missing support references, sparse independent changes, degenerate intervals and undefined resample denominators require explicit reporting. Never interpret a zero-width interval from no observed losses as proof of zero population loss.

Prespecify reliability checks using development simulations (§16.3.2), including the effect of sparse contributing groups and undefined draws. Do not silently discard problematic draws, switch methods after seeing test results or infer success from a numerical pass alone.

---

## 17. Required regression tests

The following 64 scenarios form the minimum behavioural acceptance suite, organized by test layer. Detector verdicts refer to `V2 Coherent` unless the control is named. Assume required measurements succeed and unstated gates pass unless a scenario tests them.

### 17.1 Core detector and compatibility scenarios (`HD-001`–`HD-022`)

| ID | Scenario | Expected V2 behaviour |
|---|---|---|
| HD-001 | One passage directly supports the claim | Supported |
| HD-002 | One passage directly contradicts the claim | Contradicted |
| HD-003 | Evidence only mentions related entities | Insufficient Evidence |
| HD-004 | Separate passages support and contradict the claim | Conflicting Evidence |
| HD-005 | Entailment and grounding originate from different inadequate passages | Insufficient Evidence |
| HD-006 | No entities, numbers or token overlap | Grounding equals zero |
| HD-007 | Number 20 compared with 2020 | No numeric match |
| HD-008 | All required numbers are unmatched | Cannot be Supported |
| HD-009 | Evidence contains the same number for a different relationship | Cannot qualify through that numeric match |
| HD-010 | Neutral-dominant NLI evidence | No decisive NLI vote |
| HD-011 | Strong contradiction from BM25-only evidence | Eligible for Contradicted |
| HD-012 | Exact independently supplied source text | Eligible for Supported |
| HD-013 | Unrelated neutral passage added to supporting evidence | Remains Supported |
| HD-014 | Evidence order changes | Verdict remains unchanged |
| HD-015 | Duplicate identical evidence | No artificial increase in support |
| HD-016 | No evidence supplied | Insufficient Evidence |
| HD-017 | Required NLI inference fails | Incomplete |
| HD-018 | Intrinsic uncertainty metadata unavailable | Evidence verdict remains available |
| HD-019 | Self-agreement contradicts strong external support | Self-agreement cannot independently override the verdict |
| HD-020 | Multi-hop support across separate passages without an individually qualifying passage | Insufficient Evidence |
| HD-021 | Comparison mode disabled | Existing V1 behaviour preserved |
| HD-022 | V2 returns Conflicting Evidence | No automatic mitigation action |

### 17.2 Extended scenarios added in v1.1 (`HD-023`–`HD-038`)

Not every scenario is a detector-level unit test; each must be validated at its designated layer.

| ID | Test layer | Scenario | Expected behaviour |
|---|---|---|---|
| HD-023 | Detector logic | Multiple sentences establish a claim within one frozen passage | Eligible for Supported (companion to HD-020) |
| HD-024 | Evidence preparation | Oversized candidate passage exceeds NLI token window | Split at source boundaries before freezing; offsets preserved |
| HD-025 | Evidence preparation | Full effective NLI hypothesis cannot fit in NLI input window | Processing failure (`Incomplete`); no silent truncation |
| HD-026 | Annotation protocol | Independent supporting and contradicting statements inside one passage | Reference label Conflicting Evidence (*within-passage conflict*); retained in test set |
| HD-027 | Annotation protocol | Explicit same-source correction separated by passage boundaries | Withdrawn assertion disregarded by reviewers; Contradicted reference label |
| HD-028 | Detector logic | Correct quantity associated with wrong year qualifier | Cannot qualify as Match (`MISMATCH` if incompatible value exists for claimed year) |
| HD-029 | Detector logic | Correct quantity associated with wrong subgroup qualifier | Cannot qualify as Match (`MISMATCH` if incompatible value exists for claimed subgroup) |
| HD-030 | Detector logic | Exact quantity satisfies a claimed lower bound (e.g., 25 vs. "at least 20") | Numeric Match |
| HD-031 | Detector logic | Lower-bound evidence against an exact claim (e.g., "at least 20" vs. 25) | Numeric Unresolved |
| HD-032 | Detector logic | Disjoint numeric ranges in the same unit | Numeric Mismatch |
| HD-033 | Detector logic | Partially overlapping numeric ranges in the same unit | Numeric Unresolved |
| HD-034 | Detector logic | One matched numeric fact and one mismatched numeric fact | Overall Mismatch; numeric coverage 0.50 |
| HD-035 | Evidence preparation | Original claim differs from V1's effective NLI hypothesis | Both texts preserved; grounding uses original, NLI uses frozen hypothesis |
| HD-036 | Annotation protocol | Genuinely ambiguous assertion after blinded adjudication | Excluded before freezing; logged and reported by task type |
| HD-037 | Annotation protocol | Compound claim ($A \land B$) with $A$ supported and $B$ explicitly refuted | Contradicted reference label (partial support is not a conflict vote) |
| HD-038 | Evaluation accounting | Baseline false approval becomes `Incomplete` in candidate system | No acceptance credit; carried into $FA_{\text{adjusted}}$ and $FAP_{\text{adjusted}}$ denominator |

### 17.3 Second-review scenarios added in v1.2 (`HD-039`–`HD-064`)

| ID | Test layer | Scenario | Expected behaviour |
|---|---|---|---|
| HD-039 | Identity | Ada Lin vs. Lin alone; grounding 0.671 and high entailment | Unresolved essential signer excludes the passage from both support pools |
| HD-040 | Identity | Full name vs. acronym alone, explicit expansion in this passage, or expansion only in another passage | Only the local unambiguous expansion establishes the alias |
| HD-041 | Identity | Correct signer but unsupported asserted affiliation; contrast a name only in a citation label | Missing affiliation blocks support; citation-only name does not |
| HD-042 | Binding | “It employed 20 people” with Vale introduced only by the NLI rewrite | Numeric subject unresolved, not a technical failure; no support |
| HD-043 | Counterevidence | High contradiction NLI for another signer or different agreement | Neither aligned non-exclusive addition nor unrelated denial contradicts |
| HD-044 | Counterevidence | Direct denial or distinct sole signer of the same agreement with qualifying NLI | Contradiction eligible even with low grounding; without qualifying NLI neither suffices |
| HD-045 | Numeric | Same distance: 5 international miles vs. 8.04672 km, 5 km or unknown conversion | Match, mismatch and unresolved respectively |
| HD-046 | Numeric | One fact with independent 1990 and 1985 values in one passage | Retain both spans, unresolved fact, no support or contradiction solely from this dispute; reference remains conflict |
| HD-047 | Numeric | Explicit local correction of 1990 to 1985 vs. later unlinked mention | Compare the replacement only for the explicit correction; preserve both spans; no cross-passage replacement |
| HD-048 | Thresholds | Entailment 0.65, grounding 0.60 or contradiction 0.60 exactly, then just above | Each minimum fails at equality and passes just above; no display rounding |
| HD-049 | Thresholds | Neutrality 0.25 vs. just above; tied top class under lowered test minima | Ceiling inclusive; tied top gives no decisive NLI vote |
| HD-050 | Availability | No applicable features vs. usable tokens with no overlap | Undefined grounding cannot contribute to either support test; real zero remains measured; contradiction evaluated separately |
| HD-051 | Recovery | Batch error then verified successful sequential retry of same frozen pair | Complete if other requirements pass; preserve attempt history |
| HD-052 | Recovery | Genuine and synthetic observations both score (0.33, 0.34, 0.33) | Accept verified success only; final required fallback makes both V2 results Incomplete |
| HD-053 | Recovery | Required parser failure on one passage vs. optional reverse-only failure | First makes both V2 results Incomplete despite other support; second does not invalidate genuine forward scores |
| HD-054 | Provenance | Independent exact copy, known answer-derived passage and unknown lineage | Accept first, reject second, quarantine and report third before freezing; no invented empty collection |
| HD-055 | Provenance | Repeated source span and identical text in two distinct documents | Collapse repeat only; keep both origins, reuse compatible scores, no extra V2 weight |
| HD-056 | Compatibility | Change only thresholds vs. change context, effective hypothesis, direction or model revision | Reuse verified compatible observations only; invalidate affected incompatible results |
| HD-057 | Offline baseline | V1 returns Low Confidence after an exception vs. returns no decision on a supported reference | Preserve fallback verdict vs. null with `NO_DECISION`; both rows count as missed support |
| HD-058 | Offline baseline | Offline comparison profile enabled with credentials present | No external matcher, intrinsic or self-agreement calls; preserve V1 local rules, answer order and default profile outside comparison |
| HD-059 | Control | A passes only entailment; B passes only grounding; no contradiction | Control Supported with split contributors and no supporting citation; Coherent Insufficient Evidence |
| HD-060 | Control | As HD-059 but B also qualifies as contradicting | Control Conflicting Evidence, B has two roles; Coherent Contradicted; no approval removed |
| HD-061 | Control | Distinct maximizing IDs but another passage passes both tests; permute input order | Both support tests pass, no split-only flag; deterministic IDs, identical statuses and nested approvals |
| HD-062 | Annotation | Initial agreement misses either calibration target or κ is undefined | Retain initial ratings, adjudicate blindly, revise guide and recalibrate on fresh development cases |
| HD-063 | Evaluation | Multiple answers per source, repeated source draw and carried errors | No split leakage; resample whole paired groups with multiplicity, recompute adjusted metrics and count only final approval changes |
| HD-064 | Evaluation | Point pass with uncertain bound, degenerate no-loss interval or reliable bounds exactly at gate limits | Unreliable or crossing interval is inconclusive; FA/FAP upper bounds of zero fail strict improvement; reliable recall lower bound of −0.05 meets margin |

Model-independent tests must use controlled detector outputs so that decision logic, preparation rules and evaluation accounting can be verified separately from pretrained model quality.

Model-dependent integration tests must subsequently validate the complete detector path in Google Colab using representative natural-language examples.

---

## 18. Non-functional requirements

### 18.1 Reproducibility

Given identical evidence observations and configuration, the decision engine must always produce identical verdicts.

### 18.2 Traceability

`V2 Coherent` must cite at least one independently qualifying passage for Supported or Contradicted, and distinct qualifying passages for both sides of Conflicting Evidence. `V2 Independent Control` must cite its actual signal contributors, independently supporting passages if any, and actual contradicting passages. Split contributors cannot be presented as a supporting citation (§15.2).

### 18.3 Performance

V2 must reuse compatible existing detector outputs.

The first release must not require additional generative model sampling, model training or external API calls beyond the explicitly configured baseline.

### 18.4 Modularity

Grounding normalization, numeric verification, passage classification and evidence fusion must be independently testable.

### 18.5 Configuration

All decision thresholds must be centralized and versioned.

Thresholds must not be duplicated as unrelated hardcoded constants across multiple verification components.

### 18.6 Explainability

Heuristic grounding and ranking scores must not be presented as calibrated probabilities of factual correctness.

---

## 19. Known limitations, review decisions and pending gates

### 19.1 Accepted limitations and trade-offs

| Limitation | Accepted trade-off |
|---|---|
| Single-passage support requirement | May reject legitimate cross-passage multi-hop claims (multi-sentence reasoning within one passage remains permitted) |
| Two-passage conflict detector rule | Cannot detect independent opposing statements contained inside a single frozen passage; misses are retained in evaluation and reported separately |
| Passage-local retraction blindness | Detector does not resolve explicit same-source retractions split across passages; tracked in error analysis |
| Existing claim extraction and NLI pronoun rewrites | Compound claims remain unsplit and V1 rewrite errors persist until `HD-V2-002` |
| Existing retrieval quality | Failure to retrieve evidence can still cause insufficient-evidence verdicts |
| Frozen NLI model | Model-level reasoning errors remain possible |
| Conservative role and alias binding | Unresolved pronouns, aliases and unrecognized constructions can suppress genuine support or refutations; measure coverage and misses by task |
| Shared eligibility checks | Some feature combinations pass grounding automatically, limiting H1 disagreements even on large datasets |
| Offline V1 comparison | Estimates the difference from pinned V1 decision rules without generator diagnostics or remote matching, not the historical end-to-end pipeline |
| Conservative numeric verification | Equivalent but unrecognized quantities, unit conversions or vague approximations remain unresolved and prevent support |
| No source credibility ranking | Conflicting sources remain unresolved |
| No automatic mitigation integration | V2 initially improves detection analysis rather than final answers |
| Diagnostic-only intrinsic and self-agreement signals | Their contribution to classification is deferred |

These limitations are intentional boundaries of the first specification.

### 19.2 Second technical review decisions

The second review confirmed the following policies. The cited sections define the rules; this table tracks the disposition of the ten v1.1 questions, not evidence that they have been implemented or validated.

| Area | Confirmed decision | Specification |
|---|---|---|
| Entity grounding | Require passage-local identity in every asserted factual role | §§7.3, 8.4 |
| Numeric implementation | Bounded parse-based bindings, exact allowlisted conversions and abstention on competing values | §§9.2–9.7 |
| Processing failures | Preserve per-measurement provenance and accept verified recovery only | §§12.5, 14 |
| Contradiction eligibility | Require dominant qualifying NLI and an aligned factual incompatibility | §10.4 |
| Statistical evaluation | Size by joint power; use paired source-group intervals and stop short of inference when unreliable | §§16.3, 16.6 |
| Threshold semantics | Strict minima, inclusive neutrality ceiling, unique dominant class | §10.2 |
| Evidence provenance | Validate independent lineage; distinguish repeated references from distinct origins | §10.7 |
| Grounding availability | Separate valid zero, undefined grounding and processing failure | §§8.2–8.3, 14 |
| Annotation protocol | Two independent reviewers, blinded third adjudicator, calibration and natural task mix | §§16.1–16.3 |
| Comparison reproducibility | Offline V1 profile, retained missing decisions, pinned inputs and compatible observations | §§15.1–15.4, 16.4 |

### 19.3 Pending pilot and experiment-freeze gates

Design agreement does **not** establish implementation readiness, test feasibility or research success. The pilot is development work, never confirmatory evidence. The following values remain open until supported by recorded evidence:

| Gate | Evidence needed before the frozen comparison |
|---|---|
| Runtime and observation identity | Verify exact model, tokenizer, parser, environment and configuration revisions in a Colab manifest (§15.4); pin pilot runs separately from final runs |
| Annotation feasibility | Measure time, adjudication load, class mix, exclusions and pre-adjudication agreement; meet calibration targets on development cases |
| Binding reliability | Inspect coverage, unsupported constructions, abstentions and errors by task; freeze role patterns, equivalents and conversion list after development and validation |
| H1 opportunity | Measure control-only support, actual approval differences and independent contributing groups, including lost correct approvals |
| Test size and power | Record annotation capacity, simulation assumptions, feasible group and claim targets and any gap to 80% joint power per comparison |
| Interval reliability | Prespecify interval construction and simulation-backed checks for sparse groups, degeneracy and undefined resamples; freeze before test access |

Do not declare these gates complete on the basis of this review. Keep the full test set untouched during development and validation. Archive negative, infeasible and inconclusive outcomes rather than changing the hypothesis or thresholds after test access.

---

## 20. Future specifications

The broader V2 research direction should be divided into independent specifications rather than one large redesign.

| Specification | Focus | Dependency |
|---|---|---|
| **HD-V2-001** | Evidence-coherent verification | Current specification |
| HD-V2-002 | Atomic claim decomposition and context resolution | Stable verification interface |
| HD-V2-003 | Claim-specific evidence retrieval | Atomic claims |
| HD-V2-004 | Fact-aware intrinsic uncertainty | Stable claim spans |
| HD-V2-005 | Semantic self-agreement and semantic entropy | Stable claim interface |
| HD-V2-006 | Adaptive uncertainty-aware verification | Validated evidence and uncertainty detectors |
| HD-V2-007 | Mitigation and UI integration | Validated V2 verdicts |

These future specifications describe potential work, not approved implementation commitments.

---

## 21. Definition of done

This specification is considered implemented when:

- [x] Second-review design decisions are incorporated (§19.2); this checks documentation only.
- [ ] Pilot results and experiment-freeze decisions are recorded for every gate in §19.3, including feasibility limits.
- [ ] Pre-freezing preparation splits oversized passages at source boundaries without silently truncating claims, preserving offsets and dual claim-text identities (original claim and effective NLI hypothesis).
- [ ] Evidence observations preserve individual passage provenance, feature availability and processing status.
- [ ] Applicable-feature normalization distinguishes undefined grounding from measured zero, and both V2 configurations use the same identity, numeric and grounding eligibility checks.
- [ ] Contradictions require traceable incompatibility as well as qualifying NLI. Strict minima, the inclusive ceiling and tie handling are tested.
- [ ] Numeric verification binds quantities to subjects, relationships, units and qualifiers, supports directional bounds/ranges, counts distinct numeric facts for $N_i$ and applies `MISMATCH` precedence over `PARTIAL_MATCH`.
- [ ] Numeric presence is tracked independently from numeric coverage.
- [ ] Independent cross-passage feature maximization is removed from `V2 Coherent` and isolated cleanly in `V2 Independent Control`.
- [ ] All four factual verdicts are supported.
- [ ] Technical failures are distinguished from factual verdicts; verified retries, synthetic fallbacks and missing V1 outputs are traceable.
- [ ] Conflicting evidence is explicitly represented.
- [ ] Each decision contains traceable evidence and reasons. Control contributors are not mislabeled as independent support, and distinct source origins survive score reuse.
- [ ] V1 remains available and unchanged by default.
- [ ] An opt-in comparison mode evaluates `V1 Baseline (offline)`, `V2 Independent Control` and `V2 Coherent` on identical frozen inputs with a verified compatibility manifest and no redundant compatible inference.
- [ ] All 64 required regression scenarios (`HD-001`–`HD-064`) pass across their respective test layers.
- [ ] A frozen evaluation dataset and blinded annotation protocol (including ambiguity screening with logged exclusions, within-passage conflicts, retractions, compound claims and independent H2/H3 subset tags) are established.
- [ ] Comparative evaluation results record both observed and adjusted (Incomplete-carried) metrics alongside paired source-grouped uncertainty estimates, H1 opportunity counts and separate point and interval conclusions.
- [ ] Both the full V1–V2 Coherent acceptance gate and the H1 controlled comparison are evaluated and reported independently, with H2 and H3 reported as secondary descriptive analyses.

Implementation completeness and research success are separate outcomes. If V2 is correctly implemented but fails to outperform V1 — or passes against V1 without demonstrating H1 — that result must be documented rather than concealed through additional test-set tuning.

---

## 22. Revision history

| Version | Date | Summary of changes |
|---|---|---|
| 1.0 | 2026-12-17 | Initial approved specification for evidence-coherent hallucination detection V2 (`HD-V2-001`). |
| 1.1 | 2026-12-18 | Incorporated 15 review decisions: isolated H1 via `V2 Independent Control` alongside the full V1–V2 gate; reclassified H2 and H3 as descriptive analyses on independently annotated subsets; defined adjusted acceptance accounting for unresolved baseline errors becoming `Incomplete`; formalized canonical `Passage`, pre-freezing NLI length splitting and dual claim-text identity; separated within-passage conflict and explicit same-source retractions from detector rules; refined numeric verification to contextual numeric facts, directional bounds/ranges, distinct-fact coverage and mismatch precedence; added blinded ambiguity screening and compound-claim ($A \land B$) annotation rules; added regression scenarios `HD-023`–`HD-038` by test layer; documented 10 open technical review items in §19.2 prior to planning. |
| 1.2 | 2026-12-21 | Incorporated the second review (§19.2): shared support eligibility, bounded identity and numeric binding, aligned refutations, verified recovery, lineage and offline V1 comparison. Distinguished control contributors from supporting passages. Defined blinded calibration, H1 opportunity analysis, joint power sizing and paired inference; retained pilot-dependent gates (§19.3). Added `HD-039`–`HD-064` (64 total). |
