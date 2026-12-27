---
name: research-session-workflow
description: Starts and governs non-autoresearch ML research, training, retraining, corpus/feature upgrades, and multi-model waves, enforcing autoresearch experiment rigor (canary falsification, E2E gates, Plateau Auto-Pivot, orthogonal exploration, incremental EXP/NOTE logging with timestamps). Promote findings to PAPER_OUTLINE only when drafting the paper.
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

**Config-diff audit before cloning a new wave/corpus:** Whenever cloning an existing training config onto a new corpus or wave, diff its `model` and `run` fields against prior winning configs and the config dataclass (plus `scripts/audit_config_vs_champion.py`, never `--allow-config-drift`) so proven augmentations or heads are never silently reset by template inertia.

## Experiment discipline (autoresearch rigor in ad-hoc sessions)

Every non-autoresearch ML training, retraining, corpus/feature upgrade, or multi-model wave follows the same core empirical discipline as [autoresearch](../autoresearch/SKILL.md):

1. **Falsify on 1–2 canaries before scaling (no big-bang waves) — and scale immediately once the target-slot canary passes:** Never queue a full multi-model or KD wave (`>= 3` models) blindly before proving the changes win. Isolate causal factors when feasible and run **1–2 fast canary runs** gated on real downstream **E2E delta vs. frozen Champion** before committing remaining slots. Once a canary passes on its **intended replacement slot** (beating its counterpart on val/SLSQP and lifting target-stage E2E metrics), immediately reuse the warm VM (`--reuse-session`) to scale the remaining intended family slots rather than stopping the VM or ending with a passive suggestion — and never conflate an unrelated specialist-anchor slot eviction (which fails its specialist OOD slice) with falsifying the target-slot upgrade.
2. **Pre-launch evidence & 30s CPU falsification:** Cite measured headroom (error breakdown, OOF weights, prior deltas) before every GPU/TPU launch, avoid unmotivated seed repeats, and falsify on saved logits or worst-3 songs on CPU (~30s) when feasible before spending GPU compute.
3. **Plateau Auto-Pivot & early abort:** Inspect Ep 2–3 telemetry and abort dominated runs early. When **`>= 3` consecutive runs gain `< +10 bps`** on the primary E2E/val metric, immediately halt repeating/cloning the same recipe or KD generation — **do not just re-slice or re-run the same stalled levers**; pivot to a **structural Tier-C / loss / data / exposure-bias fix** targeting the #1 attribution bottleneck before launching further canaries.
4. **Orthogonal exploration lane & incremental checkpoints:** On multi-GPU waves, reserve at least one lane for diagnosing or fixing the #1 error slice rather than spending every GPU replicating existing ensemble slots. Even without an explicit user deadline, enforce an E2E falsification checkpoint after the canary and log `EXP-…` incrementally plus a 4-question wave audit every 3–5 runs — never defer evaluation or logging until a big-bang wave finishes.
5. **Generalization-first selection before Blind OOD (never overfit to user-reported songs):** Treat user-reported problem songs and packs strictly as **problem discovery, verification, and tie-breakers among general-ID winners** — never as the primary objective for candidate selection or promotion. Before touching read-only Blind OOD, filter every candidate mechanically through `python -m tools.research.candidate_gate --input <candidates.json> --strict` (JSON items `{"name", "general_id_deltas_bps": {suite: bps}, "diagnostic_deltas_bps": {...}}`; requires `general ID mean >= 0 bps` and no general ID suite regressing `>= 10 bps`, e.g., `AllPAD` + `ID MG`; diagnostic gains only break ties within `<= 1.0 bps` on general ID) and send **only the single pre-registered winner** to Blind OOD. Never gate an ID-regressing candidate ahead of a general-ID winner just because it scores higher on a user-reported track/pack, and never "gate B on Blind OOD first and fall back to A if it fails" (adaptive Blind OOD selection leakage). Fix any general-slice regression on ID splits first before re-entering the gate.

## Log experiment (`EXP-YYYYMMDD-NN`)

**Same turn, no ask:** After any measurable run or offline eval (`eval_itgpt_placement.py`, `eval_ddcl_placement.py`, `eval_ddc_placement.py`, threshold sweep, training finish), prepend or update [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) in the **same session** — do not offer to log or wait for user confirmation.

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
