# Design Specification: Evidence-Coherent Hallucination Detection V2

| Metadata | Value |
|---|---|
| Specification ID | HD-V2-001 |
| Date | 2026-12-17 |
| Last Updated | 2026-12-18 |
| Version | 1.1 |
| Status | Approved (v1.1 — pending second technical review of open items in §19.2) |
| Scope | Evidence grounding, multi-evidence fusion, claim classification and controlled evaluation |
| Project | Hallucination Detection & Mitigation for LLMs |
| Predecessor | Original FYP verification pipeline (V1) |

## 1. Background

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

1. **System-level question (full redesign):** Can the complete V2 redesign — combining evidence-coherent aggregation, applicable-feature grounding normalization, contextual numeric verification, explicit conflict handling and failure separation — reduce false approvals compared with V1 while preserving supported-claim recall?
2. **Mechanism-level question (H1 isolation):** Does evidence-coherent aggregation of retrieval-grounded signals and natural language inference reduce false approvals compared with independent maximum-based signal aggregation under otherwise identical V2 rules, while preserving supported-claim recall?

### 3.4 Hypotheses and secondary analyses

**H1 — Evidence coherence (controlled experimental hypothesis)**

Aggregating entailment and grounding within the same numerically eligible passage before making a claim-level decision will reduce false approvals (both count and proportion) without more than a 5 percentage point loss in supported-claim recall, compared with an otherwise identical V2 decision rule that takes independent maxima of entailment and grounding across numerically eligible passages (`V2 Independent Control`).

Because the full V1–V2 comparison alters multiple mechanisms simultaneously, a win for V2 over V1 alone does not establish H1. H1 must be tested through the controlled comparison between `V2 Independent Control` and `V2 Coherent`.

**H2 — Grounding correctness (secondary descriptive analysis)**

Compare full `V1 Baseline` and `V2 Coherent` on independently annotated grounding and numeric subsets (identified during blinded reference annotation, never derived from V2 reason codes). Report gains and regressions descriptively without attributing them causally to individual grounding rules.

**H3 — Conflict awareness (secondary descriptive analysis)**

Compare full `V1 Baseline` and `V2 Coherent` on independently annotated conflicting-evidence subsets (identified during blinded reference annotation). Report gains, regressions and four-class conflict recall descriptively without attributing them causally to individual rules.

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
| 3 | Validate grounding feature availability | Applicable grounding features |
| 4 | Verify contextual numeric facts, directional bounds and distinct-fact coverage | Numeric verification result |
| 5 | Evaluate each passage independently | Passage-level decisions |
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
| **Numeric fact** | A distinct numeric assertion bound to a subject, factual relationship, quantity, unit and applicable contextual qualifiers (§9.2). |
| **Retraction** | An explicit, unambiguous withdrawal or replacement of an earlier assertion by the same source (§12.4, §16.2). |

### 7.2 Pre-freezing evidence and claim preparation

Because V1's single and batch NLI paths truncate evidence–claim pairs at the model's maximum sequence length (512 tokens in the baseline transformer configuration), naive passage boundaries can cause grounding and human reviewers to inspect text that NLI never saw.

Before annotation and dataset freezing, the preparation stage must:

1. Tokenize the actual `(passage, effective NLI hypothesis)` pair using the configured NLI tokenizer.
2. Split oversized passages at source boundaries (such as paragraph or sentence boundaries) before annotation and dataset freezing, retaining original document identifiers and character offsets.
3. Supply identical frozen candidate passages to reviewers, `V1 Baseline`, `V2 Independent Control` and `V2 Coherent`.
4. Never silently truncate a claim or passage.
5. Surface a processing failure (`Incomplete`) if the complete effective NLI hypothesis cannot fit within the configured NLI token budget.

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

Both V1 and V2 preserve V1's existing division of responsibility during comparison: grounding evaluates the **original claim text**, while NLI evaluates the **frozen effective NLI hypothesis**. Cached NLI outputs may be reused only when both the exact effective NLI hypothesis and the exact frozen passage text match. Rewrite errors (where V1's pronoun rewrite diverges from the intended reference assertion) are logged for subsequent error analysis; coreference redesign remains deferred to `HD-V2-002`.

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
| Matched entities | Entities found in the evidence |
| Extracted numeric facts | Distinct required numeric assertions identified in the original claim |
| Per-fact numeric results | Per-fact `Match`, `Mismatch` or `Unresolved` outcomes with matching rationale |
| Overall numeric state | Passage-level numeric verification state (§9.3) |
| Token overlap | Existing lexical-overlap measurement |
| Feature availability | Which measurements are applicable and available |
| Processing status | Complete or failed |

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

If no grounding features are applicable, the passage cannot establish positive support.

Grounding is a measure of factual-element coverage, not a calibrated probability of correctness.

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

### 9.3 Numeric verification states and precedence

| State | Meaning |
|---|---|
| `NOT_APPLICABLE` | The claim contains no required numeric facts |
| `MATCH` | All distinct required numeric facts are matched |
| `PARTIAL_MATCH` | At least one required numeric fact matches, none mismatch, and at least one is missing or unresolved |
| `MISMATCH` | At least one required numeric fact has a clearly incompatible quantity for the same factual relationship |
| `UNRESOLVED` | No required numeric fact matches and no incompatible value is confirmed (for example, unclear association, missing value or inconclusive range overlap) |

When a claim contains multiple required numeric facts, **`MISMATCH` takes precedence over `PARTIAL_MATCH` and `UNRESOLVED`** so that the overall state never conceals a known incompatibility. Individual per-fact results remain recorded for explanation and debugging.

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

The first release is not required to implement general mathematical reasoning, arbitrary approximation tolerances, currency conversion or unrestricted unit conversion. Unrecognized or ambiguous conversions must remain `UNRESOLVED`.

> **Implementation note:** The trainless mechanism for reliably binding quantities to subjects, relationships and qualifiers is tracked as a high-priority open technical review item in §19.2 prior to implementation planning.

### 9.7 Decision impact

A numeric mismatch cannot independently establish contradiction unless the incompatible values refer to the same factual relationship; in the initial V2 rules, NLI still determines whether the passage qualifies as a contradiction (§10.4).

However, `PARTIAL_MATCH`, `MISMATCH` and `UNRESOLVED` states must prevent the passage from qualifying as supporting evidence.

### 9.8 Required numeric regression scenarios

| Claim | Evidence | Expected numeric result |
|---|---|---|
| 20 employees | 2020 employees | Mismatch |
| 5 participants | 150 participants | Mismatch |
| 1,000 residents | 1000 residents | Match |
| 10% growth | 10 employees | Unresolved or incompatible, never Match |
| 5 kilometres | 5 miles | Mismatch when describing the same distance |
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
O_i = (E_i, C_i, \text{Neu}_i, G_i, Q_i)
$$

Where:

| Symbol | Meaning |
|---|---|
| $E_i$ | NLI entailment score |
| $C_i$ | NLI contradiction score |
| $\text{Neu}_i$ | NLI neutral score |
| $G_i$ | Applicable-feature grounding score |
| $Q_i$ | Numeric verification result |

These values must originate from the same claim–passage pair.

### 10.2 Initial thresholds

The first V2 experiment will reuse selected existing thresholds as a starting baseline.

| Parameter | Initial value |
|---|---:|
| Minimum entailment | 0.65 |
| Minimum contradiction | 0.60 |
| Minimum support grounding | 0.60 |
| Maximum neutrality for contradiction | 0.25 |

These are initial experimental parameters, not established optimal thresholds.

Thresholds must be configurable and recorded in evaluation outputs.

### 10.3 Supporting passage

A passage qualifies as supporting evidence only when:

1. Entailment is the dominant NLI class.
2. Entailment exceeds the configured minimum.
3. Grounding exceeds the configured support threshold.
4. Numeric verification is either Match or Not Applicable.
5. All required verification measurements completed successfully.

A passage must not inherit grounding features from other passages to satisfy these requirements.

### 10.4 Contradicting passage

A passage qualifies as contradicting evidence when:

1. Contradiction is the dominant NLI class.
2. Contradiction exceeds the configured minimum.
3. Neutrality does not exceed the configured maximum.
4. The NLI measurement completed successfully.
5. The evidence is evaluated against the intended claim rather than an unrelated claim.

Grounding measurements remain available as diagnostics for contradictions. The original weighted grounding threshold is not used as a mandatory contradiction gate in the initial V2 baseline, because genuinely incorrect entities and quantities may naturally reduce overlap.

This design choice must be evaluated for false-positive behaviour.

### 10.5 Neutral or insufficient passage

A successfully processed passage that satisfies neither support nor contradiction requirements is classified as insufficient.

A neutral-dominant NLI prediction must never be treated as a decisive entailment or contradiction vote.

### 10.6 Retrieval score handling

Retrieval scores are metadata describing the evidence selection process.

V2 must not reject an otherwise valid contradictory passage solely because its dense retrieval score is absent or because the passage originated from BM25.

Retrieval methods must preserve their own score semantics.

### 10.7 Source identity

Exact textual agreement with an independently supplied source is valid evidence.

A passage must not be excluded merely because its text matches the generated claim.

However, generated answers must not be introduced into the evidence collection and subsequently treated as independent supporting sources.

Source provenance, rather than textual similarity alone, determines whether self-verification is occurring.

---

## 11. Evidence-coherent fusion

### 11.1 Evidence grouping

After evaluating individual passages, construct three groups:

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

A Supported decision requires at least one qualifying individual passage.

The following operation is prohibited:

$$
\max_i(E_i) \times \max_j(G_j)
$$

when $i$ and $j$ represent different evidence passages.

For example:

| Signal | Passage A | Passage B |
|---|---:|---:|
| Entailment | 0.91 | 0.01 |
| Grounding | 0.35 | 0.79 |
| Individual qualification | Insufficient | Insufficient |

Required final verdict:

**Insufficient Evidence**

V2 must not combine these passages to produce an artificial supporting observation.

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

V2 introduces four explicit factual verdicts.

### 12.1 Supported

At least one evidence passage establishes the complete claim, with no qualifying contradiction.

### 12.2 Contradicted

At least one evidence passage contradicts the claim, with no qualifying support.

### 12.3 Insufficient Evidence

Available evidence does not independently establish or contradict the complete claim.

This verdict does not imply that the claim is factually false.

### 12.4 Conflicting Evidence

In the V2 detector, a claim receives **Conflicting Evidence** when at least one qualifying passage supports the claim and another distinct qualifying passage contradicts it. The detector must present both sides of the conflict.

**Distinction between detector scope and reference semantics:**

- **Within-passage conflict:** A single frozen passage may contain two independent opposing assertions where neither supersedes the other (for example, *"Vale was founded in 1990. Vale was founded in 1985."*). Because one passage yields a single NLI distribution and cannot cast two dominant votes, the initial V2 detector retains its two-passage conflict rule. However, human reference judgments may still label such cases **Conflicting Evidence** (citing distinct spans within the passage) so this detector limitation is measured honestly rather than hidden (§16.2, §19.1).
- **Retraction versus disagreement:** An explicit, unambiguous withdrawal or replacement of an earlier assertion by the same source (for example, *"Vale was founded in 1990. Correction: Vale was founded in 1985."*) is a **retraction**, not a conflict. In reference annotation, reviewers disregard the explicitly withdrawn statement even across passage splits (§16.2). Recency alone or disagreement from an independent source does not constitute a retraction. Resolving editorial retractions across passages is an annotation rule for accurate ground truth, not an expansion of the initial detector's passage-local rules.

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
| `CONFLICTING_SOURCES` | Both support and contradiction exist |
| `INSUFFICIENT_ENTAILMENT` | No passage provides sufficient entailment |
| `INSUFFICIENT_GROUNDING` | Entailment exists but grounding is inadequate |
| `NUMERIC_MISMATCH` | An incompatible quantity is identified |
| `NUMERIC_UNRESOLVED` | A required quantity cannot be verified |
| `NEUTRAL_EVIDENCE` | Evidence is predominantly neutral |
| `NO_EVIDENCE` | No candidate passages are available |
| `PROCESSING_FAILURE` | Required verification could not be completed |

Multiple reason codes may be associated with a single decision.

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
| Invalid NLI distribution | Incomplete |
| Required grounding detector exception | Incomplete |
| Numeric processing exception | Incomplete |
| Valid but ambiguous quantity | Numeric unresolved; prevent support |
| Invalid claim identifier | Reject invalid input |
| Duplicate evidence identifier with conflicting passage text | Reject invalid input |

Fallback values such as zero entropy, perfect coverage or uniform NLI scores must not be silently interpreted as genuine observations.

Where V1 uses synthetic fallback values internally, the shared observation mechanism must preserve whether the underlying detector actually succeeded.

---

## 15. Backward compatibility and comparison mode

### 15.1 Existing behaviour

V1 remains the default verification pipeline.

Existing users must be able to execute their current workflows without enabling V2.

### 15.2 Comparison mode and experimental configurations

An opt-in comparison mode executes three experimental configurations against identical frozen verification inputs, prior to any mitigation:

| Mechanism | `V1 Baseline` | `V2 Independent Control` | `V2 Coherent` |
|---|---|---|---|
| Grounding normalization | Original | Revised (§8.2) | Revised (§8.2) |
| Numeric verification | Original | Revised (§9) | Revised (§9) |
| Evidence aggregation | Original | Independent maxima across numerically eligible passages | Same-passage qualification (§10.3, §11.3) |
| Conflict handling | Original | Revised (§11.2, §12.4) | Revised (§11.2, §12.4) |
| Failure handling | Original | Revised (§12.5, §14) | Revised (§12.5, §14) |
| Experimental role | Historical baseline | Controlled H1 comparator | Proposed detector |

**Definition of `V2 Independent Control`:**

`V2 Independent Control` reuses the exact same per-passage observations, grounding normalization, numeric verification, contradiction qualification (§10.4), conflict precedence (§11.2) and processing-failure rules (§12.5) as `V2 Coherent`. It differs **only** in the support-qualification rule:

1. Restrict the candidate pool to successfully processed passages whose numeric verification result is `MATCH` or `NOT_APPLICABLE`.
2. Support holds if at least one passage in that pool has entailment as its dominant NLI class exceeding the minimum entailment threshold, **and** at least one passage in that pool (not necessarily the same passage) has grounding exceeding the minimum support grounding threshold.
3. If no passage qualifies as a contradiction and no processing failure marks the claim `Incomplete`, the claim is classified `Supported`; if a qualifying contradiction is also present, the conflict rule still yields `Conflicting Evidence`.

Because both maxima are restricted to the same pool of numerically eligible passages, `V2 Independent Control` isolates cross-passage mixing of entailment and grounding without bypassing numeric verification. Furthermore, every approval made by `V2 Coherent` is also approved by `V2 Independent Control`, so the H1 comparison is strictly one-sided (coherence can remove approvals but cannot add them).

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
| V1 verdict | `V1 Baseline` classification |
| V2 Independent Control verdict | Controlled comparator classification |
| V2 Independent Control status | Complete or Incomplete |
| V2 Coherent verdict | Proposed detector classification |
| V2 Coherent status | Complete or Incomplete |
| Changed decision | Pairwise indicators for V1 vs. V2 Coherent and V2 Independent Control vs. V2 Coherent |
| V2 reason codes | Explanation of the V2 Coherent decision |
| Reference judgment | Independent ground truth, when available |
| Processing time | Per-configuration verification timing |

The comparator must distinguish a changed decision from an improved decision. Improvement can only be established against an independent reference judgment.

---

## 16. Evaluation methodology

### 16.1 Evaluation dataset and pre-freezing screening

The primary evaluation will use a frozen collection of extracted claims and their associated candidate evidence passages prepared according to §7.2 (oversized passages split at source boundaries prior to annotation; original claim text and effective NLI hypothesis frozen separately).

RAGTruth may serve as the source of candidate examples. However, existing response-level hallucination annotations must not automatically be treated as complete four-class claim-level ground truth. Independent reference judgments must be created for the selected claim–evidence pairs. Reviewers must evaluate the exact frozen candidate passages available to the detector, without seeing predictions from `V1 Baseline`, `V2 Independent Control` or `V2 Coherent`.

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

### 16.3 Dataset separation

Evaluation data must be divided into:

| Split | Purpose |
|---|---|
| Development | Debugging and failure analysis |
| Validation | Threshold selection and configuration decisions |
| Test | Final comparison of frozen configurations |

Claims derived from the same original source must remain within the same partition.

Test examples must not be used for threshold selection or rule development.

### 16.4 Primary metrics and incomplete-verification accounting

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
- Supported prediction rate and Incomplete verification rate.
- Secondary descriptive analyses on independently annotated H2 (grounding/numeric) and H3 (conflict) subsets, reporting gains and regressions without causal attribution to individual rules.
- Error-analysis breakdowns for: within-passage conflict misses, cross-passage same-source retractions, NLI pronoun-rewrite discrepancies, and pre-freezing ambiguity exclusion rates by task type.
- Average verification latency, NLI inference count and peak GPU memory consumption.

Direct V1/V2 comparisons use the common binary distinction Supported versus Not Supported. Four-class metrics are reported for V2 configurations separately because V1 does not represent all four classes.

### 16.6 Acceptance criteria

HD-V2-001 defines **two independent research comparisons** on the frozen test set:

1. **System-level acceptance gate (`V2 Coherent` vs. `V1 Baseline`):** Determines whether the complete V2 redesign satisfies the primary research objective.
2. **H1 controlled comparison (`V2 Coherent` vs. `V2 Independent Control`):** Determines whether evidence coherence itself reduces false approvals independently of the other V2 changes.

#### System-level acceptance gate (`V2 Coherent` vs. `V1 Baseline`)

| Criterion | Requirement |
|---|---|
| Adjusted false approval count ($FA_{\text{adjusted}}$) | Lower than `V1 Baseline` |
| Adjusted false approval proportion ($FAP_{\text{adjusted}}$) | Lower than `V1 Baseline` (with $TP_S + FA > 0$) |
| Supported-claim recall ($\text{Recall}_S$) | No more than 5 percentage points below `V1 Baseline` |
| Required regression scenarios | All 38 scenarios (`HD-001`–`HD-038`) pass across their respective layers |
| Unexplained processing failures | None |
| Additional NLI inference | None when compatible raw observations are available |
| Baseline compatibility | `V1 Baseline` outputs remain unchanged when V2 is disabled |

#### H1 controlled comparison (`V2 Coherent` vs. `V2 Independent Control`)

Evidence supports **H1** when all three numerical quality criteria hold on the frozen test set against `V2 Independent Control`:

| Criterion | Requirement |
|---|---|
| Adjusted false approval count ($FA_{\text{adjusted}}$) | Lower than `V2 Independent Control` |
| Adjusted false approval proportion ($FAP_{\text{adjusted}}$) | Lower than `V2 Independent Control` (with $TP_S + FA > 0$) |
| Supported-claim recall ($\text{Recall}_S$) | No more than 5 percentage points below `V2 Independent Control` |

The two outcomes are independent and must be reported separately (for example, `V2 Coherent` may pass the full V1–V2 gate while H1 is not demonstrated).

Both comparisons must report paired uncertainty estimates (preferably via bootstrap resampling grouped by original source). Any comparison that meets the numerical thresholds but is statistically inconclusive must be explicitly flagged as inconclusive.

---

## 17. Required regression tests

The following 38 scenarios form the minimum behavioural acceptance suite, organized by test layer.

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

Model-independent tests must use controlled detector outputs so that decision logic, preparation rules and evaluation accounting can be verified separately from pretrained model quality.

Model-dependent integration tests must subsequently validate the complete detector path in Google Colab using representative natural-language examples.

---

## 18. Non-functional requirements

### 18.1 Reproducibility

Given identical evidence observations and configuration, the decision engine must always produce identical verdicts.

### 18.2 Traceability

Every Supported or Contradicted decision must reference at least one qualifying evidence passage.

Every Conflicting Evidence decision must reference both supporting and contradicting evidence.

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

## 19. Known limitations, trade-offs and open technical review items

### 19.1 Accepted limitations and trade-offs

| Limitation | Accepted trade-off |
|---|---|
| Single-passage support requirement | May reject legitimate cross-passage multi-hop claims (multi-sentence reasoning within one passage remains permitted) |
| Two-passage conflict detector rule | Cannot detect independent opposing statements contained inside a single frozen passage; misses are retained in evaluation and reported separately |
| Passage-local retraction blindness | Detector does not resolve explicit same-source retractions split across passages; tracked in error analysis |
| Existing claim extraction and NLI pronoun rewrites | Compound claims remain unsplit and V1 rewrite errors persist until `HD-V2-002` |
| Existing retrieval quality | Failure to retrieve evidence can still cause insufficient-evidence verdicts |
| Frozen NLI model | Model-level reasoning errors remain possible |
| Conservative numeric verification | Equivalent but unrecognized quantities, unit conversions or vague approximations remain unresolved and prevent support |
| No source credibility ranking | Conflicting sources remain unresolved |
| No automatic mitigation integration | V2 initially improves detection analysis rather than final answers |
| Diagnostic-only intrinsic and self-agreement signals | Their contribution to classification is deferred |

These limitations are intentional boundaries of the first specification.

### 19.2 Open technical review items (unresolved prior to planning)

The following technical matters were identified during the v1.1 review as **not yet resolved** and must not be treated as approved design decisions. They require a second technical review before generating an implementation plan (`/writing-plans`):

| Priority | Area | Outstanding issue to resolve |
|---|---|---|
| High | Entity grounding | Alias matching, entity identity, partial names and incorrect entities |
| High | Numeric implementation | How a trainless verifier reliably associates quantities with subjects, factual relationships and qualifiers |
| High | Processing failures | Propagating genuine detector failures cleanly through V1 fallback mechanisms |
| High | Contradiction eligibility | Distinguishing strong but unrelated NLI contradictions from valid counterevidence |
| High | Statistical evaluation | Target dataset size, confidence interval methodology and formal interpretation of inconclusive results |
| Medium | Threshold semantics | Strict (`>`) versus inclusive (`>=`) boundary comparisons and tied NLI classes |
| Medium | Evidence provenance | Duplicate passages, generated-text contamination and source identity checks |
| Medium | Grounding availability | Empty feature sets and unavailable versus inapplicable features |
| Medium | Annotation protocol | Reviewer agreement targets, adjudication workflow and expected class distribution |
| Medium | Comparison reproducibility | Exact V1 configuration pinning and observation compatibility rules |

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

- [ ] Open technical review items in §19.2 are resolved and incorporated before implementation planning.
- [ ] Pre-freezing preparation splits oversized passages at source boundaries without silently truncating claims, preserving offsets and dual claim-text identities (original claim and effective NLI hypothesis).
- [ ] Evidence observations preserve individual passage provenance, feature availability and processing status.
- [ ] Applicable-feature normalization is implemented.
- [ ] Numeric verification binds quantities to subjects, relationships, units and qualifiers, supports directional bounds/ranges, counts distinct numeric facts for $N_i$ and applies `MISMATCH` precedence over `PARTIAL_MATCH`.
- [ ] Numeric presence is tracked independently from numeric coverage.
- [ ] Independent cross-passage feature maximization is removed from `V2 Coherent` and isolated cleanly in `V2 Independent Control`.
- [ ] All four factual verdicts are supported.
- [ ] Technical failures are distinguished from factual verdicts.
- [ ] Conflicting evidence is explicitly represented.
- [ ] Each decision contains traceable evidence and reasons.
- [ ] V1 remains available and unchanged by default.
- [ ] An opt-in comparison mode evaluates `V1 Baseline`, `V2 Independent Control` and `V2 Coherent` on identical frozen inputs.
- [ ] All 38 required regression scenarios (`HD-001`–`HD-038`) pass across their respective test layers.
- [ ] A frozen evaluation dataset and blinded annotation protocol (including ambiguity screening with logged exclusions, within-passage conflicts, retractions, compound claims and independent H2/H3 subset tags) are established.
- [ ] Comparative evaluation results record both observed and adjusted (Incomplete-carried) metrics alongside paired source-grouped uncertainty estimates.
- [ ] Both the full V1–V2 Coherent acceptance gate and the H1 controlled comparison are evaluated and reported independently, with H2 and H3 reported as secondary descriptive analyses.

Implementation completeness and research success are separate outcomes. If V2 is correctly implemented but fails to outperform V1 — or passes against V1 without demonstrating H1 — that result must be documented rather than concealed through additional test-set tuning.

---

## 22. Revision history

| Version | Date | Summary of changes |
|---|---|---|
| 1.0 | 2026-12-17 | Initial approved specification for evidence-coherent hallucination detection V2 (`HD-V2-001`). |
| 1.1 | 2026-12-18 | Incorporated 15 review decisions: isolated H1 via `V2 Independent Control` alongside the full V1–V2 gate; reclassified H2 and H3 as descriptive analyses on independently annotated subsets; defined adjusted acceptance accounting for unresolved baseline errors becoming `Incomplete`; formalized canonical `Passage`, pre-freezing NLI length splitting and dual claim-text identity; separated within-passage conflict and explicit same-source retractions from detector rules; refined numeric verification to contextual numeric facts, directional bounds/ranges, distinct-fact coverage and mismatch precedence; added blinded ambiguity screening and compound-claim ($A \land B$) annotation rules; added regression scenarios `HD-023`–`HD-038` by test layer; documented 10 open technical review items in §19.2 prior to planning. |
