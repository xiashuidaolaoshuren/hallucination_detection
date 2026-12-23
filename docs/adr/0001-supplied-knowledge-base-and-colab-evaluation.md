---
status: accepted
---

# Evaluate faithfulness to a supplied knowledge base only, with model work on Google Colab

V2 evaluates whether an existing answer is faithful to the knowledge base supplied at detection time, with no Wikipedia dependency, web lookup, cross-request evidence or generator parametric-knowledge fallback. All model-dependent work (inference, benchmarks, ablations, integration checks and live demos) runs on Google Colab; local environments run only CPU-based deterministic checks and compact observation replays.

## Considered Options

- Keep V1's Wikipedia hybrid index as a fallback — rejected because it mixes universal factuality with faithfulness to supplied sources and breaks standalone verification on arbitrary documents.
- Require local GPU setups for verification and tests — rejected because local machines are not assumed to hold GPU hardware, downloaded model weights or large benchmark indexes.

## Consequences

- True statements absent from the supplied knowledge base receive **Insufficient Evidence**, not **Contradicted** or **Supported**.
- V1's Wikipedia tooling remains in the repository strictly for baseline reproducibility and is out of scope for V2.
- Every V2 dataset, cache entry and observation must be scoped to its supplied knowledge base and versioned so Colab runs can produce lightweight, model-free CPU replay fixtures.
