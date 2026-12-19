# Design Specification: Evidence-Coherent Hallucination Detection V2

| Metadata | Value |
|---|---|
| Specification ID | HD-V2-001 |
| Date | 2026-12-17 |
| Version | 1.0 |
| Status | Approved |
| Scope | Evidence grounding, multi-evidence fusion and claim classification |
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

### 3.3 Research question

> Can evidence-coherent aggregation of retrieval-grounded signals and natural language inference reduce false approvals compared with independent maximum-based signal aggregation, while preserving supported-claim recall?

### 3.4 Hypotheses

**H1 — Evidence coherence**

Aggregating verification signals within individual evidence passages before making a claim-level decision will reduce false approvals compared with independently maximizing signal values across passages.

**H2 — Grounding correctness**

Correctly handling unavailable features and numeric mismatches will improve the reliability of grounding-based verification.

**H3 — Conflict awareness**

Explicitly representing conflicting evidence will reduce incorrect high-confidence support decisions when retrieved passages disagree.

These hypotheses must be evaluated experimentally. They are not assumed to be true.

---

## 4. Scope

### 4.1 In scope

| Component | Responsibility |
|---|---|
| Evidence-level verification | Preserve individual claim–evidence verification results |
| Grounding normalization | Handle applicable and unavailable grounding features |
| Numeric verification | Compare numeric values without substring matching |
| Evidence fusion | Combine passage-level decisions without mixing unrelated features |
| Conflict detection | Detect simultaneous credible support and contradiction |
| Claim classification | Produce four explicit evidence-based verdicts |
| Explainability | Record decisive evidence and decision reasons |
| Comparison framework | Compare V1 and V2 using identical inputs |
| Regression testing | Validate known failure scenarios |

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
- Multi-hop evidence composition.
- Mitigation strategy redesign.
- Production UI integration.

These may be addressed through subsequent specifications.

### 4.3 System boundary

V2 begins **after claim extraction and evidence selection**.

It receives the same extracted claims and candidate evidence passages made available to V1.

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
| 1 | Receive extracted claim and candidate evidence | Verification input |
| 2 | Collect or reuse raw per-passage detector outputs | Evidence observations |
| 3 | Validate grounding feature availability | Applicable grounding features |
| 4 | Verify numeric quantities | Numeric verification result |
| 5 | Evaluate each passage independently | Passage-level decisions |
| 6 | Identify supporting and contradicting passages | Evidence groups |
| 7 | Resolve the claim-level verdict | V2 claim decision |
| 8 | Compare V1 and V2 decisions | Comparison record |

### 6.2 Component responsibilities

| Proposed component | Responsibility |
|---|---|
| `EvidenceObservation` | Preserve raw signals and evidence provenance |
| `GroundingNormalizer` | Calculate applicable-feature grounding scores |
| `NumericVerifier` | Validate numeric values and associated units |
| `PassageVerifier` | Determine the relationship between one claim and one passage |
| `EvidenceFusion` | Resolve multiple passage-level decisions |
| `ClaimVerdict` | Represent the final evidence-based decision |
| `VerificationComparator` | Record V1 and V2 differences |

Each component should have a single responsibility and be independently testable without loading the complete RAG pipeline.

### 6.3 Architectural constraints

The existing [VerifierHub](../../../src/verification/verifier_hub.py) and [RuleBasedAggregator](../../../src/verification/rule_based_aggregator.py) remain the V1 implementation.

V2 must not depend on the aggregated V1 signal as its primary input.

Instead, it must consume individual evidence observations before V1 performs maximum or mean aggregation.

This prevents V2 from inheriting information loss or incorrect assumptions introduced by the existing aggregation process.

V2 must not require additional NLI inference when compatible raw per-passage NLI results are already available.

---

## 7. Data model

### 7.1 Verification input

| Field | Description |
|---|---|
| Claim ID | Unique identifier for the extracted claim |
| Claim text | Original factual statement |
| Answer ID | Identifier of the original answer |
| Character span | Original claim position within the answer |
| Evidence candidates | Original candidate evidence passages |
| Generation metadata | Optional uncertainty information |
| Verification configuration | Versioned detector settings |

### 7.2 Evidence observation

Each claim–evidence pair must retain its own observation.

| Field | Description |
|---|---|
| Claim ID | Associated claim |
| Evidence ID | Unique document and passage reference |
| Evidence text | Original passage |
| Retrieval source | Dense, sparse, hybrid or supplied context |
| Retrieval scores | Available original retrieval scores |
| Entailment score | Forward NLI entailment |
| Contradiction score | Forward NLI contradiction |
| Neutral score | Forward NLI neutrality |
| Reverse NLI scores | Optional diagnostic information |
| Extracted entities | Entities identified in the claim |
| Matched entities | Entities found in the evidence |
| Extracted quantities | Numeric quantities identified in the claim |
| Numeric matches | Matching quantities |
| Numeric mismatches | Unmatched or incompatible quantities |
| Token overlap | Existing lexical-overlap measurement |
| Feature availability | Which measurements are applicable and available |
| Processing status | Complete or failed |

No evidence observation may contain a feature value originating from a different passage.

### 7.3 Claim decision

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

Prevent incorrect numeric statements from receiving support because of substring matches or incorrectly interpreted numeric coverage.

### 9.2 Numeric verification states

| State | Meaning |
|---|---|
| `NOT_APPLICABLE` | The claim contains no numeric quantities |
| `MATCH` | All required quantities are matched |
| `PARTIAL_MATCH` | Some required quantities are matched |
| `MISMATCH` | An incompatible quantity is identified for the same fact |
| `UNRESOLVED` | Required quantities cannot be reliably verified |

Numeric processing errors are represented separately as processing failures.

### 9.3 Matching requirements

The numeric verifier must:

- Compare complete numeric values rather than arbitrary substrings.
- Normalize unambiguous thousands separators and decimal representations.
- Preserve positive and negative signs.
- Distinguish percentages from absolute quantities.
- Distinguish incompatible units.
- Retain the association between a quantity and its surrounding factual context.
- Preserve the distinction between no quantity and an unmatched quantity.

The first release is not required to implement general mathematical reasoning, currency conversion or arbitrary unit conversion.

Unrecognized or ambiguous conversions must remain unresolved.

### 9.4 Decision impact

A numeric mismatch cannot independently establish contradiction unless the incompatible values refer to the same factual relationship.

However, partial matches, mismatches and unresolved required quantities must prevent the passage from qualifying as complete support.

### 9.5 Required regression scenarios

| Claim | Evidence | Expected numeric result |
|---|---|---|
| 20 employees | 2020 employees | Mismatch |
| 5 participants | 150 participants | Mismatch |
| 1,000 residents | 1000 residents | Match |
| 10% growth | 10 employees | Unresolved or incompatible, never Match |
| 5 kilometres | 5 miles | Mismatch when describing the same distance |
| Founded in 1990 | Expanded in 1990 | Unresolved |
| No numeric facts | Any valid passage | Not applicable |

The numeric verifier must expose the extracted quantities and matching rationale for debugging.

---

## 10. Passage-level verification

### 10.1 Principle

Every evidence passage must be evaluated independently before claim-level fusion.

For claim $c$ and passage $e_i$, the detector produces:

$$
O_i = (E_i, C_i, N_i, G_i, Q_i)
$$

Where:

| Symbol | Meaning |
|---|---|
| $E_i$ | NLI entailment score |
| $C_i$ | NLI contradiction score |
| $N_i$ | NLI neutral score |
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

### 11.5 Multi-hop limitation

The following case is deliberately unresolved in the first release:

> Passage A: Mira founded Vale.  
> Passage B: Vale is based in Oslo.  
> Claim: Mira founded an Oslo-based company.

Neither passage independently establishes the entire claim.

V2 returns Insufficient Evidence.

This is an accepted limitation of the conservative single-passage policy. Multi-hop evidence verification requires a separate specification.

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

At least one qualifying passage supports the claim and another qualifying passage contradicts it.

The detector must present both sides of the conflict.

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

### 15.2 Comparison mode

An opt-in comparison mode executes V1 and V2 against identical verification inputs.

The comparison must occur before mitigation.

Both versions must receive:

- Identical claim text and identifiers.
- Identical evidence candidates.
- Identical source information.
- Identical raw NLI observations where applicable.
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
| Original claim | Claim under verification |
| Original evidence | Candidate evidence identifiers |
| V1 verdict | Baseline classification |
| V2 verdict | New classification |
| V2 status | Complete or Incomplete |
| Changed decision | Whether classification changed |
| V2 reason codes | Explanation of the new decision |
| Reference judgment | Independent ground truth, when available |
| Processing time | Per-version verification timing |

The comparator must distinguish a changed decision from an improved decision. Improvement can only be established against an independent reference judgment.

---

## 16. Evaluation methodology

### 16.1 Evaluation dataset

The primary evaluation will use a frozen collection of extracted claims and their associated evidence passages.

RAGTruth may serve as the source of candidate examples.

However, existing response-level hallucination annotations must not automatically be treated as complete four-class claim-level ground truth.

Independent reference judgments must be created for the selected claim–evidence pairs.

Reviewers must evaluate the same candidate passages available to the detector, without seeing the V1 or V2 predictions.

### 16.2 Reference labels

Each evaluation claim receives one of the following labels:

- Supported.
- Contradicted.
- Insufficient Evidence.
- Conflicting Evidence.

The annotation protocol must follow the same single-passage evidence requirement established in this specification.

### 16.3 Dataset separation

Evaluation data must be divided into:

| Split | Purpose |
|---|---|
| Development | Debugging and failure analysis |
| Validation | Threshold selection and configuration decisions |
| Test | Final comparison of frozen configurations |

Claims derived from the same original source must remain within the same partition.

Test examples must not be used for threshold selection or rule development.

### 16.4 Primary metrics

#### False Approval Count

The number of claims predicted Supported when the reference judgment is not Supported.

$$
FA = \sum_i \mathbf{1}[\hat{y}_i = S \land y_i \ne S]
$$

Lower is better.

#### False Approval Proportion

The proportion of Supported predictions that are incorrect.

$$
FAP = \frac{FA}{TP_S + FA}
$$

This is equivalent to one minus Supported-class precision.

A run producing no Supported predictions has undefined approval precision and cannot satisfy the acceptance gate.

#### Supported-Claim Recall

The proportion of genuinely supported claims correctly approved.

$$
\text{Recall}_S = \frac{TP_S}{TP_S + FN_S}
$$

Higher is better.

This metric prevents the new detector from achieving a low false-approval proportion simply by abstaining on most claims.

### 16.5 Secondary metrics

- Per-class precision, recall and F1.
- Macro F1 across the four V2 classes.
- Contradiction recall.
- Conflicting-evidence detection recall.
- Insufficient-evidence detection recall.
- Supported prediction rate.
- Incomplete verification rate.
- Average verification latency.
- NLI inference count.
- Peak GPU memory consumption.

Direct V1/V2 comparisons use the common binary distinction Supported versus Not Supported. Four-class metrics are reported for V2 separately because V1 does not represent all four classes.

### 16.6 Acceptance criteria

V2 satisfies the primary research objective when all the following conditions hold on the frozen test set:

| Criterion | Requirement |
|---|---|
| False approval count | Lower than V1 |
| False approval proportion | Lower than V1 |
| Supported-claim recall | No more than 5 percentage points below V1 |
| Required regression scenarios | All pass |
| Unexplained processing failures | None |
| Additional NLI inference | None when reusable observations are available |
| Baseline compatibility | V1 outputs remain unchanged when V2 is disabled |

Incomplete verification results must be reported, not discarded or counted as corrected false approvals.

For acceptance, a V1 false approval that becomes Incomplete under V2 must not contribute to the claimed reduction. Incomplete results on genuinely supported claims count as missed support.

The comparison report should include paired uncertainty estimates, preferably through bootstrap resampling grouped by original source.

A result that meets the numerical thresholds but is statistically inconclusive must be reported as such.

---

## 17. Required regression tests

The following scenarios form the minimum behavioural acceptance suite.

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
| HD-020 | Multi-hop support without an individually qualifying passage | Insufficient Evidence |
| HD-021 | Comparison mode disabled | Existing V1 behaviour preserved |
| HD-022 | V2 returns Conflicting Evidence | No automatic mitigation action |

Model-independent tests must use controlled detector outputs so that decision logic can be verified separately from pretrained model quality.

Model-dependent integration tests must subsequently validate the complete detector path using representative natural-language examples.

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

## 19. Known limitations and trade-offs

| Limitation | Accepted trade-off |
|---|---|
| Single-passage support requirement | May reject legitimate multi-hop claims |
| Existing claim extraction | Compound claims may remain difficult to verify |
| Existing retrieval quality | Failure to retrieve evidence can still cause insufficient-evidence verdicts |
| Frozen NLI model | Model-level reasoning errors remain possible |
| Conservative numeric verification | Equivalent but unrecognized quantities may prevent support |
| No source credibility ranking | Conflicting sources remain unresolved |
| No automatic mitigation integration | V2 initially improves detection analysis rather than final answers |
| Diagnostic-only intrinsic and self-agreement signals | Their contribution to classification is deferred |

These limitations are intentional boundaries of the first specification.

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

- [ ] Evidence observations preserve individual passage provenance.
- [ ] Applicable-feature normalization is implemented.
- [ ] Numeric matching no longer relies on arbitrary substring matching.
- [ ] Numeric presence is tracked independently from numeric coverage.
- [ ] Independent cross-passage feature maximization is removed from V2.
- [ ] All four factual verdicts are supported.
- [ ] Technical failures are distinguished from factual verdicts.
- [ ] Conflicting evidence is explicitly represented.
- [ ] Each decision contains traceable evidence and reasons.
- [ ] V1 remains available and unchanged by default.
- [ ] An opt-in comparison mode is available.
- [ ] All required regression tests pass.
- [ ] A frozen evaluation dataset and annotation protocol are established.
- [ ] Comparative evaluation results are recorded.
- [ ] Research hypotheses are evaluated against the acceptance criteria.

Implementation completeness and research success are separate outcomes. If V2 is correctly implemented but fails to outperform V1, that result must be documented rather than concealed through additional test-set tuning.
