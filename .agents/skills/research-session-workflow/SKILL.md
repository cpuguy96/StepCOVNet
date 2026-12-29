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
   - **Anti-vacuous post-processing / anti-rule-creep ban:** Never stack, extract, or iteratively sculpt narrow post-processing rescue heuristics or exclusion thresholds until General ID false positives return to `0.00 bps` parity — vacuous `0.00 bps` parity with `0` General ID activations (or sub-1-bps noise-floor lift) is song-specific overfitting, not generalization. Gate any new or modified post-processing heuristic through `python -m tools.research.candidate_gate --input <candidates.json> --postproc-heuristic --strict` (or set `"is_postproc_heuristic": true` on post-proc entries in mixed comparisons), requiring `general_id_changed_songs >= 5` AND genuine General ID gain `>= +1.0 bps` (pure reverts/deletions of overfit heuristics are exempt). If a user-reported defect (count-in beeps, intro downbeat dropouts, drumless riffs, solo-vocal intros) fails that bar, stop post-proc rule-stacking and redirect to Stage-1 model, training-data, or representation fixes (or simplifying blunt decode/intro thresholds).
6. **Automatic `fast.json` parity on every `champion.json` promotion:** Never stop after updating `champion.json` or ask about `fast.json`; carry eligible upgrades to `configs/generation/fast.json` (`1m+1m`, `N=1`) in the **same promotion wave**.
7. **Corpus / wave target completion gate before extraction or handoff:** When a corpus-expansion wave has a locked `target_songs` and slice quotas (multi-diff spread, single-diff cap, immediate intros `< 8b`, low-BPM `< 105`), never treat `85–95%` as "close enough", never launch full feature extraction or Drive archive uploads on an incomplete fill, and never hand off asking whether to add an optional top-up while non-overlapping candidate packs remain. Immediately source an attrition-buffered batch (accounting for `~30%` audit/dedup loss and the `val` split) targeting the lagging slices, and gate the manifest with `python scripts/build_unified_corpus_manifest.py ... --strict_target --strict_caps` (exits non-zero on any train-song shortfall and prints `[QUOTA SHORTFALL]`; pass only held-out OOD pack subdirs in `--protected_roots`, never a parent directory containing included training packs—see `docs/research/CORPUS_EXPANSION_V2_PLAN.md` §7) before extraction or Step-1 retraining.

## Preset promotion & `fast.json` parity

Run whenever a `champion` upgrade clears 2-seed general ID (`candidate_gate.py --strict`) and Blind OOD:

1. **Promote `champion.json` & inspect `[FAST-PARITY]`:** `python scripts/promote_champion.py --name champion --from_e2e_json <e2e.json> --version "<YYYY.MM.DD>-<tag>" --description "<summary>" --no-sync_models --no-publish_weights` (stages under `models/release/`, hashes SHA-256, prints `[FAST-PARITY]` drift vs `fast.json`; defer sync/publish until `fast` completes).
2. **Same-wave `fast.json` parity (`1m+1m`, `N=1`):** Preserve `fast.json`'s speed budget and never blindly copy ensemble-only knobs (`selection_best_of_n > 1`, `meta_stacker_path`, `selection_kind_planner_logodds_beta`, or sharp-KD weights that regress solo). Gate solo candidates on 2-seed general ID (`candidate_gate.py --strict`) + single-shot Blind OOD, then promote via `promote_champion.py --name fast ... --no-sync_models --no-publish_weights` (or log solo falsification in `EXP-…`).
3. **Sync private Drive AND publish public GitHub `weights` release (mandatory, never optional `--dry-run`):** Run `python scripts/sync_generation_models.py --push` (private Drive backup) **AND** `python scripts/publish_weights_release.py` (enabled by default in `promote_champion.py`). Uploads verified `.pt` checkpoints **additively** (`--clobber` without deleting older `.pt` assets so older app binaries stay unbroken) with `preset--champion.json`, `preset--fast.json`, and `weights-manifest.json` (`required_capabilities` + SHA-256). Desktop (`refresh_remote_presets` + `ensure_preset_weights`) and CLI (`ensure_cli_preset_ready`) auto-pull verified checkpoints and compatible updated preset manifests without manual sync commands or Drive credentials—gated on `required_capabilities ⊆ RUNTIME_PRESET_CAPABILITIES`, schema compatibility, and pinned SHA-256s while respecting `HF_HUB_OFFLINE=1`, `STEPCOVNET_WEIGHTS_BASE_URL=off`, and `--no-auto_download_preset`. If Modal is live, run `python deploy/modal/sync_weights.py`.
4. **Pack audit & preset tests:** Audit regenerated packs (`python scripts/audit_generated_charts.py "<pack_dir>"`, `Challenge` + `--difficulty Hard`) and update pinned assertions in `tests/generator/presets_test.py` and `tests/e2e_eval/preset_cli_test.py`.
5. **Log `EXP-…`, clean VMs, audit, push & CI:** Write `EXP-YYYYMMDD-NN.md` (`date +"%Y-%m-%d %H:%M:%S"`), refresh `EXPERIMENT_LOG.md`, run `python scripts/sync_doc_indexes.py`, confirm `0` active Colab VMs (`~/.local/bin/colab --auth=oauth2 sessions`), pass `python pre_submit.py --skip-install --no-cov` + blind `pro` audit, push (`GIT_TERMINAL_PROMPT=0 git push origin master`), and verify CI green (`python scripts/check_github_ci.py --wait`).

## Log experiment (`EXP-YYYYMMDD-NN`)

- **Same turn, no ask:** After any measurable run or offline eval, log/update [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) in the **same session** — never offer to log or wait for approval. Append **every** run in a multi-run/sweep thread to the same `EXP-…` entry.
- **Check disk & gather evidence first:** `grep` [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) and `logs/` before re-running; gather existing metrics/ablations before proposing a new train ([whats-next § Evidence](../whats-next/SKILL.md#evidence-before-recommending-a-run)).
- **Sharded layout:** Create `docs/research/experiments/YYYY-MM-DD/EXP-YYYYMMDD-NN.md` with YAML frontmatter (`stage_tag`, `question`, `status`, `outcome`), exact system-clock `YYYY-MM-DD HH:MM:SS` timestamp, track/status/configs/metrics/conclusion, and increment `NN` per day. Run `python scripts/sync_doc_indexes.py` to update [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) and `INDEX_ARCHIVE.md`.

## Log discussion (`NOTE-YYYYMMDD-NN`)

Create `docs/research/notes/YYYY-MM-DD/NOTE-YYYYMMDD-NN.md` with YAML frontmatter (`timestamp`, `topic`) and fields (`Timestamp`, `Topic`, `Context`, `Discovery`, `Implication`, `Open`, `Related`), then run `python scripts/sync_doc_indexes.py` to update [DISCUSSION_NOTES.md](../../../docs/research/DISCUSSION_NOTES.md).

## Log citation (prior art)

When citing a paper, official code, dataset pack, or metric definition as prior art/baseline/data source, add it **same turn** to [PAPER_LEDGER.md](../../../docs/research/PAPER_LEDGER.md) and [paper.bib](../../../docs/research/paper.bib) by key (`donahue2017ddc`), naming source, split, and metric.

## Update paper (optional — when drafting for publication)

Do **not** log every run in [PAPER_OUTLINE.md](../../../docs/research/PAPER_OUTLINE.md) ([EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) is the authoritative experiment record; [PAPER_LEDGER.md](../../../docs/research/PAPER_LEDGER.md) is the citation/claim catalog). Promote only paper-worthy findings (Abstract/Results, Related work/Methods, Discussion) citing `EXP-…`/`NOTE-…` and bib keys.

## Session end

- Prepend [self-journal.md](../../../docs/agents/self-journal.md) if a process gap was found → [agent-maintenance](../agent-maintenance/SKILL.md).
- Refresh the compact top block of § **Current phase** in [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) (**Updated**, **Next action**, **Blockers**) **same turn** whenever an `EXP-…` changes routing.
