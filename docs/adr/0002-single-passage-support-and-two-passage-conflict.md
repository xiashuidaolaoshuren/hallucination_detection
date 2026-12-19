---
status: accepted
---

# Require single-passage support and distinct passages for conflict detection

In HD-V2-001, a claim qualifies as **Supported** only when a single frozen passage independently satisfies entailment, grounding and numeric verification, and the detector emits **Conflicting Evidence** only when qualifying support and contradiction come from distinct passages. Reasoning across multiple sentences *within* one frozen passage is permitted, while combining separate candidate passages to manufacture support is prohibited; human reference annotation may still label independent opposing spans inside one passage as **Conflicting Evidence** so the detector's limitation is measured honestly.

## Considered Options

- Allow independent cross-passage maximization of entailment and grounding — rejected because unrelated passages can jointly manufacture false approvals; retained solely as `V2 Independent Control` to isolate H1 experimentally.
- Require a single sentence per evidence unit — rejected because splitting prose into isolated sentences discards local context and breaks multi-sentence entailment within a paragraph.
- Detect within-passage conflicts inside V2 — rejected for the first release because a single passage produces one NLI distribution and expanding to span-level conflict inference would broaden HD-V2-001's scope and compute cost.

## Consequences

- Legitimate cross-passage multi-hop claims (for example, facts split across two passages) return **Insufficient Evidence** until a future specification addresses multi-hop composition.
- Oversized passages must be split at source boundaries *before* annotation and dataset freezing so NLI never evaluates a silently truncated subset of what reviewers or grounding see.
- Within-passage conflicts stay in the frozen evaluation set and count toward conflict recall as known detector misses, tracked separately in error analysis.
