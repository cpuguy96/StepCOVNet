---
name: research-session-workflow
description: Starts and governs non-autoresearch ML research, training, retraining, corpus/feature upgrades, multi-model waves, and champion/fast preset promotion parity, enforcing autoresearch experiment rigor (canary falsification, E2E gates, Plateau Auto-Pivot, orthogonal exploration, automatic fast.json follow-through on champion promotions, incremental EXP/NOTE logging with timestamps). Promote findings to PAPER_OUTLINE only when drafting the paper.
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

1. **Falsify on 1–2 canaries before scaling — and scale immediately once the target-slot canary passes:** Never queue a `>= 3`-model wave blindly before proving changes win. Run **1–2 fast canaries** gated on downstream **E2E delta vs. frozen Champion**. Once a canary passes on its **intended slot** (val/SLSQP + target E2E), immediately reuse the warm VM (`--reuse-session`) to scale the remaining target slots instead of stopping or asking — never conflate an unrelated specialist-anchor eviction with falsifying the target upgrade.
2. **Pre-launch evidence & 30s CPU falsification:** Cite measured headroom (error slices, OOF weights, prior deltas) before GPU/TPU launches, avoid unmotivated seed repeats, and falsify on saved logits or worst-3 songs on CPU (~30s) first when feasible.
3. **Plateau Auto-Pivot & early abort:** Inspect Ep 2–3 telemetry and abort dominated runs early. When **`>= 3` consecutive runs gain `< +10 bps`**, halt repeating/cloning the same recipe or KD generation and pivot to a **structural Tier-C / loss / data / exposure-bias fix** targeting the #1 attribution bottleneck.
4. **Orthogonal lane & incremental checkpoints:** Reserve at least one lane for diagnosing/fixing the #1 error slice on multi-GPU waves; enforce an E2E checkpoint after the canary and log `EXP-…` incrementally (with a 4-question wave audit every 3–5 runs).
5. **Generalization-first selection before Blind OOD (never overfit to user-reported songs):** Treat user-reported songs/packs strictly as **discovery, verification, and tie-breakers (`<= 1.0 bps`) among general-ID winners**. Filter every candidate mechanically through `python -m tools.research.candidate_gate --input <candidates.json> --strict` (`general ID mean >= 0 bps`, no general ID suite regressing `>= 10 bps`) and send **only the single pre-registered winner** to Blind OOD — never gate an ID-regressing candidate ahead of a general-ID winner or "gate B on Blind OOD first and fall back to A" (adaptive Blind OOD leakage).
6. **Automatic `fast.json` parity on every `champion.json` promotion:** Never stop after updating `champion.json` or ask whether to update `fast.json`. Follow the promotion checklist below to carry eligible upgrades forward to `configs/generation/fast.json` (`1m+1m`, `N=1`) in the **same promotion wave**.

## Preset promotion & `fast.json` parity

Run this sequence whenever a `champion` upgrade clears 2-seed general ID (`candidate_gate.py --strict`) and Blind OOD:

1. **Promote `champion.json` & inspect `[FAST-PARITY]`:** `python scripts/promote_champion.py --name champion --from_e2e_json <e2e.json> --version "<YYYY.MM.DD>-<tag>" --description "<summary>" --no-sync_models --no-publish_weights` (stages under `models/release/`, hashes SHA-256, prints `[FAST-PARITY]` drift vs `fast.json`; defer syncing/publishing until `fast` finishes in the same wave).
2. **Same-wave `fast.json` parity (`1m+1m`, `N=1`):** Preserve `fast.json`'s `1m+1m, N=1` speed budget and **never blindly copy** ensemble-only knobs (`selection_best_of_n > 1`, `meta_stacker_path`, `selection_kind_planner_logodds_beta`, or sharp-KD weights that regress solo). Gate compatible solo candidates on 2-seed general ID (`candidate_gate.py --strict`) + single-shot Blind OOD, then promote via `python scripts/promote_champion.py --name fast --from_e2e_json <fast_e2e.json> --version "<YYYY.MM.DD>-<fast_tag>" --description "<summary>" --no-sync_models --no-publish_weights` (or log solo falsification in `EXP-…`).
3. **Sync private Drive AND publish public GitHub `weights` release (mandatory, never optional `--dry-run`):** Run `python scripts/sync_generation_models.py --push` (private Drive backup) **AND** `python scripts/publish_weights_release.py` (enabled by default in `promote_champion.py` for single-preset promotions). `publish_weights_release.py` uploads verified `.pt` checkpoints **additively** (`--clobber` without deleting older `.pt` assets so older app binaries stay unbroken) alongside `preset--champion.json`, `preset--fast.json`, and `weights-manifest.json` (`required_capabilities` + SHA-256). Desktop (`launch.refresh_remote_presets` + `ensure_preset_weights`) and CLI (`preset_sync.ensure_cli_preset_ready`) auto-pull verified checkpoints and updated preset manifests without manual sync commands or Drive credentials—gating every automatic preset-manifest update on **runtime capability compatibility** (`required_capabilities ⊆ RUNTIME_PRESET_CAPABILITIES`) **and schema compatibility** (`presets.load_preset` + pinned SHA-256s; incompatible future presets are skipped cleanly) while respecting `HF_HUB_OFFLINE=1`, `STEPCOVNET_WEIGHTS_BASE_URL=off`, and `--no-auto_download_preset`. If Modal is live, also run `python deploy/modal/sync_weights.py`.
4. **Pack audit & preset tests:** Audit regenerated packs (`python scripts/audit_generated_charts.py "<pack_dir>"`, `Challenge` + `--difficulty Hard`) and update pinned assertions in `tests/generator/presets_test.py` and `tests/e2e_eval/preset_cli_test.py`.
5. **Log `EXP-…`, clean VMs, audit, push & CI:** Write `EXP-YYYYMMDD-NN.md` (`date +"%Y-%m-%d %H:%M:%S"`), refresh `EXPERIMENT_LOG.md`, run `python scripts/sync_doc_indexes.py`, confirm `0` active Colab VMs (`~/.local/bin/colab --auth=oauth2 sessions`), pass `python pre_submit.py --skip-install --no-cov` + blind `pro` audit, push (`GIT_TERMINAL_PROMPT=0 git push origin master`), and verify CI green (`python scripts/check_github_ci.py --wait`).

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
