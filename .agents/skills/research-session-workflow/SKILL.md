---
name: research-session-workflow
description: Starts a research session and logs EXP and NOTE entries with timestamps. Use when beginning research work, logging experiments, or writing discussion notes. Promote findings to PAPER_OUTLINE only when drafting the paper.
---

# Research session workflow

## Session start

1. [docs/research/README.md](../../../docs/research/README.md) — load **one** linked doc, not the full log
2. [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) § **Current phase** / **Recommended next step**
3. One `EXP-…` row from the same log index if needed
4. Skim [DISCUSSION_NOTES.md](../../../docs/research/DISCUSSION_NOTES.md) for open questions (newest first)

North star: [PIPELINE_ARCHITECTURE.md](../../../docs/research/PIPELINE_ARCHITECTURE.md).

## During work

Tag changes by pipeline stage: `pre` | `model` | `post` | `metric` | `train`.

Plan docs with JSON/schemas: [docs-and-research.md](../../rules/docs-and-research.md) and [DATASET_PREP_PIPELINE.md §6.3](../../../docs/research/DATASET_PREP_PIPELINE.md#63-schema-versions-and-field-rationale).

**Config-diff audit before cloning a new wave/corpus:** Whenever cloning an existing training config onto a new corpus or wave, diff its `model` and `run` fields against prior winning configs and the config dataclass so proven augmentations or heads (e.g. `beat_grid_jitter_max_frames` enabled in W18/W19) are never silently reset to `0`/`false` by template inertia.

## Log experiment (`EXP-YYYYMMDD-NN`)

**Same turn, no ask:** After any measurable run or offline eval (`eval_itgpt_placement.py`, `eval_ddcl_placement.py`, `eval_dense_onset.py`, threshold sweep, training finish), prepend or update [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) in the **same session** — do not offer to log or wait for user confirmation.

**Complete the series:** When a thread has multiple runs (multi-seed, sweep variants, logs under `logs/` or `experiments/colab/`), append **every** run’s key numbers to the same `EXP-…` entry in the session you discover them — not only the latest run.

**Before suggesting a re-run:** `grep` [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) and `logs/` for the checkpoint/config — if evaluation already exists on disk, read it and update the log instead of proposing the job again.

**Before suggesting a new experiment / loss / architecture probe:** gather **evidence first** (existing ckpt metrics, ablation, cheap analysis). Do not recommend a train because Current phase named a lever — that line is a candidate until measurements support it. See [whats-next § Evidence before recommending a run](../whats-next/SKILL.md#evidence-before-recommending-a-run).

Write new entries in the **sharded layout** (keeps hot indexes under `25 KB` while preserving one-click links):

- Create `docs/research/experiments/YYYY-MM-DD/EXP-YYYYMMDD-NN.md` with YAML frontmatter (`stage_tag`, `question`, `status`, `outcome`) and run `python scripts/sync_doc_indexes.py` to regenerate `## Experiment index` in [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) and roll older rows into `docs/research/experiments/INDEX_ARCHIVE.md`.
- **Timestamp:** `YYYY-MM-DD HH:MM:SS` from system clock (`Get-Date -Format "yyyy-MM-dd HH:mm:ss"` / `date +"%Y-%m-%d %H:%M:%S"`). No approximate suffixes.
- Track, status, config paths, key numbers (`F1@0.5`, `F1_max`, grounding drops, error slices), and conclusion
- Increment `NN` per calendar day; check latest ID before prepending

## Log discussion (`NOTE-YYYYMMDD-NN`)

Create `docs/research/notes/YYYY-MM-DD/NOTE-YYYYMMDD-NN.md` with YAML frontmatter (`timestamp`, `topic`) and run `python scripts/sync_doc_indexes.py` to update `## Recent notes` in [DISCUSSION_NOTES.md](../../../docs/research/DISCUSSION_NOTES.md) and roll older rows into `docs/research/notes/INDEX_ARCHIVE.md` — even without a new run. Match existing entry format:

- Fields: Timestamp (`YYYY-MM-DD HH:MM:SS`), Topic, Context, Discovery, Implication, Open (optional), Related.

## Log citation (prior art)

When a paper, official code, dataset pack, or metric definition is used as prior art, baseline, method, or data source, add it **same turn** to [PAPER_LEDGER.md](../../../docs/research/PAPER_LEDGER.md) and [paper.bib](../../../docs/research/paper.bib). Cite by key (`donahue2017ddc`). Recreating a published pipeline is how we get a comparable baseline — name the source, split, and metric. Do not describe prior art as stealing.

## Update paper (optional — when drafting for publication)

Do **not** log every run in [PAPER_OUTLINE.md](../../../docs/research/PAPER_OUTLINE.md). [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) is the authoritative experiment record. [PAPER_LEDGER.md](../../../docs/research/PAPER_LEDGER.md) is the citation/claim/dataset/metric catalog.

When a result is paper-worthy, promote it to the outline:

| Section | Action |
| ------- | ------ |
| Abstract / Results | Selected numbers and claims only |
| Related work / Methods | Citation keys from the ledger |
| Methods | Align with PIPELINE_ARCHITECTURE.md |
| Discussion | Hypotheses supported by promoted EXP + NOTE |

Cite `EXP-…` / `NOTE-…` and bibliography keys. Link back to EXPERIMENT_LOG for full history.

## Session end

- Prepend [self-journal.md](../../../docs/agents/self-journal.md) if a process gap was found → [agent-maintenance](../agent-maintenance/SKILL.md)
- After any `EXP-…` that changes routing (pass, fail, abort, new gate), refresh the compact block at the top of § **Current phase** in [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) **same turn** — at minimum **Updated**, **Next action**, and **Blockers** (see [whats-next § Maintenance](../whats-next/SKILL.md#maintenance-agents))
- Keep detail tables below the compact block; do not duplicate long prose in **Next action**
