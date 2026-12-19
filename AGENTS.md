# Agent Instructions — AIST-FYP

## Project Overview

This repository is a Final Year Project on trainless hallucination detection and mitigation for Large Language Model (LLM) outputs, originally focused on Retrieval-Augmented Generation (RAG).

- **V1 (implemented, default):** Original FYP pipeline. Combines hybrid retrieval (FAISS + BM25) over a Wikipedia index, answer generation, spaCy claim extraction, four verifier signals (intrinsic uncertainty, retrieval grounding, zero-shot NLI, self-agreement), a rule-based aggregator, optional mitigation, citation formatting, Gradio UI, and RAGTruth/CiteBench evaluation.
- **V2 (proposed, not yet implemented):** Standalone hallucination verifier taking an existing answer plus a **supplied knowledge base** as input. No Wikipedia dependency, no required generator. See [docs/v2-roadmap.md](docs/v2-roadmap.md) and the approved [HD-V2-001 spec](docs/superpowers/specs/2026-12-17-evidence-coherent-verification-design.md).

Do not assume V2 code exists yet. Preserve V1 behavior and reproducibility unless a task explicitly targets V2.

## Hard Constraints

1. **Evaluation runs only on Google Colab.** Model-dependent work (LLM/NLI inference, model-backed integration tests, benchmarks, ablations, live demos) runs in Colab. Local work is limited to CPU-only unit tests, deterministic rule checks, lightweight replay of compact observation fixtures, and inspecting exported results. Do not assume a local GPU, downloaded model weights, or large local indexes.
2. **V2 uses only the supplied knowledge base as evidence.** No Wikipedia lookup, web search, cross-request evidence, or generator parametric knowledge fallback. V1's Wikipedia tooling stays for baseline reproducibility but is out of scope for V2.
3. **Faithfulness, not universal factuality.** V2 checks whether supplied sources establish/contradict a claim. Absent evidence yields Insufficient Evidence, not Contradicted.
4. **V2 verdicts:** Supported, Contradicted, Insufficient Evidence, Conflicting Evidence. Incomplete is a processing status, not a verdict.
5. **No silent third-party calls.** DeepSeek entity matching and judge calls require explicit opt-in and `DEEPSEEK_API_KEY`; never print or commit secrets. `.env` is git-ignored.
6. **Do not commit nested benchmark checkouts** (`benchmark/CiteEval/`, `benchmark/RAGTruth/`), model weights, indexes, or generated outputs.

## Repository Map

| Path | Purpose |
|---|---|
| `src/pipelines/baseline_rag.py` | V1 RAG pipeline (retrieval → generation → claims → verification) |
| `src/verification/verifier_hub.py` | V1 detector orchestration; multi-evidence aggregation lives in `_aggregate_signals` |
| `src/verification/rule_based_aggregator.py` | V1 decision rules and thresholds |
| `src/verification/{intrinsic_uncertainty,retrieval_grounded,nli_detector,self_agreement,entity_matcher}.py` | Individual V1 detectors |
| `src/mitigation/` | Rerank, re-prompt, claim filter, policy router, orchestrator |
| `src/citation/citation_formatter.py` | Inline citation markers and CiteEval export |
| `src/evaluation/` | RAGTruth evaluator and composite scorer |
| `src/ui/` | Gradio confidence UI and controlled debugging UI |
| `src/retrieval/`, `src/data_processing/` | Retrieval and Wikipedia preprocessing (V1) |
| `src/utils/` | Config, data structures, logging, NLP helpers |
| `scripts/` | Standalone entry points (data prep, demos, evaluation, format converters) |
| `colab/notebooks/` | Colab evaluation notebooks; `colab/env/` is the minimal Colab environment |
| `tests/unit/`, `tests/integration/` | Pytest suites; integration/GPU tests require data or models |
| `reference/` | Research paper PDFs and summaries |
| `docs/` | V2 roadmap and approved specs |
| `config.yaml` | V1 runtime and evaluation configuration |
| `TODO_List.md` | Historical FYP month-by-month checklist (do not treat as current V2 work plan) |

## Development Guidelines

- **Configuration:** All thresholds and runtime parameters go through `config.yaml` / `Config`; avoid duplicated hardcoded thresholds. Keep V1 configuration compatible.
- **Claims and evidence:** Preserve original answer text, claim character spans, evidence IDs, and provenance. Do not mix signal values across unrelated passages.
- **Determinism and testing:** New or changed behavior should have tests. Prefer model-free tests with controlled detector inputs. From the repo root: `uv run pytest tests/unit/` for unit tests; run model/GPU-dependent tests in Colab. Follow the user's active TDD rules when implementing.
- **Docs:** Keep `README.md`, `docs/v2-roadmap.md`, and specs aligned with actual behavior. Mark V2 items as proposed until implemented.
- **Scope discipline:** Do not delete V1 code or local data as part of V2 work unless explicitly asked. Do not add unrelated refactoring.
- **Dependencies:** Main project targets Python 3.12 (`pyproject.toml`); Colab env is in `colab/env/pyproject.toml`. Avoid adding heavy dependencies to the local replay path.
- **Git:** Commit only requested changes; leave unrelated working-tree changes and untracked benchmark directories alone.

## Research Tasks

When summarizing papers in `reference/`, cite the source paper, state the concrete method/finding rather than vague claims, and note limitations. A useful structure: problem/motivation, method, key results, limitations, relevance to this FYP. Use the existing `*_Summary.md` files as examples. Do not overwrite existing summaries unless asked.

## Interaction

- Be concise and concrete. Ask for clarification when a request is ambiguous.
- Check `docs/v2-roadmap.md` before proposing V2 implementation order; the approved design spec is authoritative for HD-V2-001 details.
