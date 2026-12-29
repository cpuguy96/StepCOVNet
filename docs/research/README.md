# Research documentation

Lab notebook and paper-oriented notes for StepCOVNet research (onset detection and related tracks).

**Agent entry:** [AGENTS.md](../../AGENTS.md) → this README for research tasks. Docs index: [docs/README.md](../README.md) · Camera-ready manuscript: [paper/README.md](../../paper/README.md) · Agent workspace layout & process journal: [project-layout.md](../agents/project-layout.md) · [self-journal.md](../agents/self-journal.md).

## Active research docs

| File                                                                       | Role                                                          |
| -------------------------------------------------------------------------- | ------------------------------------------------------------- |
| [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md)                       | **North star** — two-tier pure-PyTorch pipeline (Tier 1 Perception → Stage 1 Placement → Stage 2A Planner → Stage 2B Selection → Best-of-8 Verifier) |
| [ONSET_METRICS.md](ONSET_METRICS.md)                                       | **Metrics** — `M-slot48`, `M-ddc-20ms`, `M-event-20ms`, `M-grounding`, `timing_match` |
| [ONSET_METRICS_TRAINING.md](ONSET_METRICS_TRAINING.md)                     | **Training logs** — TensorBoard scalars and checkpoint gates across PyTorch trainers |
| [ONSET_METRICS_EVALUATION.md](ONSET_METRICS_EVALUATION.md)               | **Offline eval** — placement, raw-audio (`Beat This!` vs Oracle), selection, and scoreboards |
| [ONSET_METRICS_NAMING.md](ONSET_METRICS_NAMING.md)                         | **Naming convention** — PyTorch metric keys + `onset_metric_names.py` canonical tiers |
| [TRAINING_DATA_SETUP.md](TRAINING_DATA_SETUP.md) | **Recreate corpora** — Fraxtil A/B & SMO prep → manifests → MERT / Beat This! caches |
| [CORPUS_EXPANSION_V2_PLAN.md](CORPUS_EXPANSION_V2_PLAN.md) | **Corpus v2 expansion** — staged `2.2k -> 4k -> 5.5k` multi-genre plan, Wave-1 pack shortlist, quality gates & ROI gate |
| [DATASET_PREP_PIPELINE.md](DATASET_PREP_PIPELINE.md)                       | **Raw simfile → prepared corpora** — pure-Python parser, schemas, CLIs, P0–P9 (complete) |
| [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)                                     | **Authoritative** run log — § Current phase + § Verified findings & falsified hypotheses (`EXP-YYYYMMDD-NN`) |
| [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md)                                 | Conversation insights — newest first (`NOTE-YYYYMMDD-NN`)     |
| [PAPER_OUTLINE.md](PAPER_OUTLINE.md)                                       | Paper draft skeleton — promote findings from log when drafting |
| [PAPER_LEDGER.md](PAPER_LEDGER.md) · [paper.bib](paper.bib)                 | **Citations and paper tracking** — cite keys, claims, datasets, metrics |

## Archived (superseded)

| File                                                                       | Scope                                                         |
| -------------------------------------------------------------------------- | ------------------------------------------------------------- |
| [archive/DECISIONS_CHECKLIST.md](archive/DECISIONS_CHECKLIST.md)           | Retired Keras K-query event & AR onset decision checklist     |
| [archive/AR_ONSET_DESIGN.md](archive/AR_ONSET_DESIGN.md)                   | Retired Keras autoregressive onset design draft               |
| [archive/AR_SCALING_LADDER.md](archive/AR_SCALING_LADDER.md)               | Halted AR scaling protocol (nested subset context retained)   |
| [archive/AR_TIDE_OVERFIT_ITER_LOG.md](archive/AR_TIDE_OVERFIT_ITER_LOG.md) | Closed 2026-06-30 AR tide overfit iteration log               |
| [archive/onset_events_plan.md](archive/onset_events_plan.md)               | Historical event-onset work-package plan                      |
| [archive/PHASE_HISTORY_2026.md](archive/PHASE_HISTORY_2026.md)             | Earlier 2026 research phase summaries                         |

## For agents and contributors

Rule [docs-and-research.md](../../.agents/rules/docs-and-research.md) requires persisting **both** discussion and experiments here during research work, not only in chat.

**Workflow:**

1. **Discuss / explore** → prepend `NOTE-…` to `DISCUSSION_NOTES.md` (index row at top)
2. **Run / measure** → prepend `EXP-…` to `EXPERIMENT_LOG.md` (index row + entry)
3. **Design shifts** → update planning doc + [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) if stage contract changes
4. **Paper** → add citations to [PAPER_LEDGER.md](PAPER_LEDGER.md) + [paper.bib](paper.bib) when a work is used as prior art or baseline; promote selected results to `PAPER_OUTLINE.md` only when drafting

Logs are **newest-first** under each index; `Current phase` / `Recommended next step` in `EXPERIMENT_LOG.md` stay at the top for routing.
