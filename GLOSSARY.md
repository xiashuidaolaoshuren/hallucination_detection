# Hallucination Verification V2

Standalone, trainless verification of claims in an existing generated answer against a knowledge base supplied at detection time, evaluating faithfulness rather than universal factuality.

## Language

### Claims and evidence

**Original claim**:
The exact factual statement extracted from the immutable generated answer.
_Avoid_: Raw claim, grounding claim

**Original claim span**:
The character offsets locating an original claim within the immutable generated answer.
_Avoid_: Span, highlight index

**Effective NLI hypothesis**:
The exact hypothesis string evaluated by the NLI model, which may differ from the original claim when pronoun rewriting is active.
_Avoid_: Rewritten claim, NLI claim

**Reference assertion**:
The intended meaning of an original claim as determined by blinded reviewers using surrounding answer context.
_Avoid_: Gold claim, intended rewrite

**Supplied knowledge base**:
The closed set of source material provided for a single verification request or benchmark sample, and the only permitted source of factual evidence.
_Avoid_: Corpus, Wikipedia index, context store

**Passage**:
A fixed, identifiable span of supplied source material established before annotation and verification whose full text fits alongside the full effective NLI hypothesis inside the NLI token window.
_Avoid_: Chunk, snippet, document

**Essential identity**:
The referent of a participant in a factual role asserted by the original claim, including an asserted affiliation or other secondary role.
_Avoid_: Name match, keyword match

**Numeric fact**:
A distinct numeric assertion bound to a subject, factual relationship, quantity, unit and applicable contextual qualifiers.
_Avoid_: Number, quantity mention

**Retraction**:
An explicit, unambiguous withdrawal or replacement of an earlier assertion by the same source.
_Avoid_: Update, newer statement, override

### Verdicts and processing status

**Supported**:
The verdict for a claim established in full by at least one single passage with no qualifying contradicting passage.
_Avoid_: True, verified, factual, approved

**Contradicted**:
The verdict for a claim refuted by at least one qualifying contradicting passage with no qualifying supporting passage.
_Avoid_: False, hallucinated, unsupported

**Insufficient Evidence**:
The verdict for a clear claim that the supplied knowledge base neither establishes in full nor contradicts.
_Avoid_: Unknown, unverified, missing, false

**Conflicting Evidence**:
The verdict for a claim with both qualifying support and qualifying contradiction in the supplied evidence.
_Avoid_: Ambiguous, mixed, disputed

**Incomplete**:
A technical processing status indicating that required verification could not finish reliably, never a factual verdict.
_Avoid_: Error verdict, fifth class, indeterminate

**Within-passage conflict**:
Two independent opposing assertions inside a single passage where neither retracts the other.
_Avoid_: Self-contradiction, passage ambiguity

### Evaluation and comparison

**False approval**:
A claim predicted as Supported when the independent reference label is not Supported.
_Avoid_: False positive (when ambiguity exists between contradiction and insufficiency)

**V1 Baseline**:
The original verification rules used as the offline comparator for existing answers, distinct from the full historical generation pipeline.
_Avoid_: Legacy, old model

**Support pool**:
The passages eligible to contribute to support in either V2 configuration. Eligibility alone does not mean a passage supports the claim.
_Avoid_: Supporting passages, all candidates

**Signal contributor**:
A passage supplying entailment or grounding to the independent control without necessarily establishing the claim on its own.
_Avoid_: Supporting passage (unless it independently supports the claim)

**V2 Independent Control**:
The controlled comparator identical to V2 Coherent except that entailment and grounding may come from different passages in the same support pool.
_Avoid_: Ablation, ungrounded V2

**V2 Coherent**:
The proposed verifier requiring one passage to establish support with aligned essential identities, numeric eligibility, entailment and grounding.
_Avoid_: V2, new verifier (when distinguishing from V2 Independent Control)

**Reference judgment**:
An independent, blinded four-class label assigned to a frozen claim and its exact frozen candidate passages.
_Avoid_: Gold RAGTruth label, ground truth (when referring to response-level annotations)
