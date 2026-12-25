# Profile: e2e-generation

Autonomous multi-stage hill-climbing loop for **end-to-end audio-to-StepMania chart generation** (`Beat This!` / `librosa` → Stage-1 placement → Stage-2 selection → POST decoding → playable `.sm` packs) scored and routed via [eval_e2e_charts.py](../../../../scripts/eval_e2e_charts.py) and [e2e_scoreboard.py](../../../../scripts/e2e_scoreboard.py).

Use when optimizing **end-to-end chart quality and latency** across stages instead of chasing isolated single-stage proxy metrics (`M-slot48` or teacher-forced Stage-2 NLL).

## Quick-Card (Flash / Worker Reference)

- **Tier-1 Cached Screen (12 songs):** `python scripts/eval_e2e_charts.py --training_index_paths data/literature_fraxtil_orig/training_index_standard.json --modes e2e --max_songs 12 --cache_dir _tmp/e2e_cache --run_name <run>_screen --output experiments/e2e/<run>/eval_e2e_screen.json`
- **Tier-2 Full 94v Gate (3 modes × 2 seeds + silence):** `--training_index_paths data/literature_fraxtil_orig/training_index_standard.json data/final_data/training_index.json --modes e2e oracle_grid oracle_onsets --seeds 42 123 --check_silence_fp`
- **Blind OOD Generalization Audit (read-only — never tune on it):** Compare baseline vs. champion on untouched `fraxtil_s_cute_charts` (`data/literature_fraxtil_exp/training_index_standard.json`, excluding trained/val bundles) at mid-campaign sanity check and final closeout.
- **Scoreboard & Compare:** `python scripts/e2e_scoreboard.py --roots experiments/e2e` (and `--compare-before ... --compare-after ... --include-swarm-telemetry`).
- **Hard stop gates:** promote only if all 11 guardrails pass (`guardrails_pass`, including `crossover` and `candle`), `perf_profile.status == PASS` (fix `eval_total>300s`, `gen_sec_per_song>30s`, or `overhead>30pct` before continuing), and `colab --auth=oauth2 sessions` reports `0` active VMs at handoff.

## Success criteria & pinned E2E promotion gates

**Primary metric:** Composite **`e2e_score`** on mode `e2e` (`0.40 * ev_f1_20ms + 0.25 * alignment_quality + 0.25 * playability_quality + 0.10 * density_cal`), tracked alongside Pareto optimality on `(e2e_score ↑, sec_per_song ↓)` and every individual axis:

- **Timing & Structure:** `ev_f1_20ms`, `ev_f1_50ms`, `density_ratio`, `pack_monotonicity_rate`
- **Matched Musical Alignment:** `matched_note_kind_acc`, `matched_k4_arrow_acc`, `matched_hold_f1`, `matched_jump_f1`, `note_kind_dist_match`
- **Playability & Human-Likeness:** `arrow_dist_match` (`1 - JSD`), `style_match` (ergonomic L1 distance vs human GT across hold/jump/crossover/jack/doublestep rates + panel entropy), `n_violations`, `sm_tick_collisions`, `max_same_panel_streak`
- **Latency & Eval Perf:** `sec_per_song`, `perf_profile.status` (`PASS` / `WARN`)

**Mandatory hard guardrails (every promoted run must pass all eleven checks; default decoding uses batched `decode_pack_arrows_for_onsets` with `--selection_doublestep_penalty 3.0` and `--selection_precision auto`):**

| Gate | Requirement | Why |
| ---- | ----------- | --- |
| **Chart validity (`violations`)** | `n_violations == 0` | Blocks broken holds (`unmatched_3`, `tap_during_hold`, `nested_hold`, `unterminated_hold`) |
| **`.sm` quantization (`sm_collisions`)** | `sm_tick_collisions == 0` | Prevents multiple steps collapsing onto one 192-tick row during `.sm` export |
| **Silence hallucinations (`silence_fp`)** | `silence_n_pred == 0` (`--check_silence_fp` on Tier-2 gate) | Blocks Stage-1 silence false positives on zeroed audio |
| **Doublestep ceiling (`doublestep`)** | `doublestep_rate <= max(0.015, 2.0 * gt_doublestep_rate)` | Blocks unplayable same-foot transitions |
| **Fast-jack ceiling (`fast_jack`)** | `fast_jack_rate <= max(0.05, 2.5 * gt_fast_jack_rate)` | Blocks autoregressive jack-loop lock-in |
| **Crossover ceiling (`crossover`)** | `crossover_rate <= max(0.08, 1.45 * gt_crossover_rate)` | Blocks legacy crossover boosts from over-twisting Stage-2 transitions vs human GT |
| **Candle ceiling (`candle`)** | `candle_rate <= max(0.015, 2.0 * gt_candle_rate)` | Blocks excessive 180° candle switches (`L↔R` across `U`/`D`) disguised by high `e2e_score` |
| **Arrow distribution (`arrow_dist`)** | `arrow_dist_match >= 0.92` | Blocks mode collapse to trivial patterns |
| **Panel balance (`panel_entropy`)** | `panel_entropy >= 0.90` | Blocks single-panel / bias collapse (normalized `[0, 1]`) |
| **Streak ceiling (`streak`)** | `max_same_panel_streak <= max(6, gt_max_same_panel_streak)` | Blocks repetitive single-panel runs |
| **Pack scaling (`monotonicity`)** | `pack_monotonicity_rate >= 0.90` | Ensures Beginner → Challenge difficulty progression scales monotonically |

Do **not** relax guardrails or alter evaluation splits mid-campaign.

## Two-tier E2E evaluation funnel

1. **Tier 1 — Fast Cached Screen (~12 songs, `e2e` mode or `--sweep_config`):**
   Screen Stage-2 checkpoints, cross-stage wiring, or POST decoding tweaks quickly while reusing cached beat grids and Stage-1 onsets under `_tmp/e2e_cache`:
   ```bash
   python scripts/eval_e2e_charts.py \
     --training_index_paths data/literature_fraxtil_orig/training_index_standard.json \
     --modes e2e \
     --max_songs 12 \
     --cache_dir _tmp/e2e_cache \
     --run_name <run_name>_screen \
     --output experiments/e2e/<run_name>/eval_e2e_screen.json
   ```
   For structural inference ablations or a **single coarse calibration pass** immediately after a major model/ensemble upgrade, run candidate configs in one in-memory song-first pass via `--sweep_config _tmp/e2e_sweep.json` and save results under `experiments/e2e/<run_name>/` (never hide repeated val sweeps in `_tmp/`). Discard candidates that fail any hard guardrail or trail the live champion on `e2e_score` without a clear latency Pareto gain.

2. **Tier 2 — Full-Corpus 3-Mode Multi-Seed Promotion Gate (`AllPAD 94v`: `45v + 49v`):**
   Before crowning any new E2E champion or merging Tier-C code to `master`, run all three attribution modes (`e2e`, `oracle_grid`, `oracle_onsets`) with multi-seed averaging (`--seeds 42 123`) and silence grounding (`--check_silence_fp`) across the full validation corpus:
   ```bash
   python scripts/eval_e2e_charts.py \
     --training_index_paths data/literature_fraxtil_orig/training_index_standard.json data/final_data/training_index.json \
     --modes e2e oracle_grid oracle_onsets \
     --seeds 42 123 \
     --check_silence_fp \
     --cache_dir _tmp/e2e_cache \
     --run_name <run_name> \
     --output experiments/e2e/<run_name>/eval_e2e.json
   ```
   A run is promoted only when it passes all 11 guardrails (including `crossover`, `candle`, `sm_tick_collisions == 0`, and `silence_n_pred == 0`), shows positive paired per-song `evF1@20ms` win rate via `e2e_scoreboard.py --compare-before ... --compare-after ...`, **and** either improves `e2e_score` (`> +0.0020`) or establishes a new Pareto-optimal `(e2e_score, sec_per_song)` point.

3. **Generalization, Post-Shift Decode Reset & Anti-Val-Overfitting Protocol (Mandatory):**
   - **Mandatory Post-Distribution-Shift Decode Reset & Ergonomic Audit:** Whenever Stage-1 or Stage-2 undergoes a major corpus, loss, or ensemble upgrade, you **must** run one coarse decode reset + ergonomic audit on `AllPAD` before crowning a champion: explicitly test resetting legacy decode priors (`--selection_crossover_penalty 0.0 --selection_crossover_deadband 0.0`, `s1_hold_prior_*`) alongside the prior recipe, and audit `XO` (`crossover_rate` vs `gt_crossover_rate`), `Candle` (`candle_rate` vs `gt_candle_rate`), `hold_start_rate`, and `jump_rate` in `e2e_scoreboard.py` and `EXP` reports. Never crown a record `e2e_score` while ergonomic rates drift above the `1.45x` `crossover` or `2.0x` `candle` ceilings.
   - **Legitimate E2E work includes BOTH training-time AND structural inference wins (never over-correct into training-only):**
     - *Training-time:* Stage-1/Stage-2 model architectures, SSL fusion, structural losses (e.g., hold-structure loss), distillation.
     - *Structural inference / DSP / cross-stage:* beat-tracking lattice/octave fixes, physical acoustic silence/quiet-gap gates, Stage-1→Stage-2 probability handoff (`hs`/`he`), algorithmic decoding (constrained MBR, playability/streak guards), plus **at most 1 coarse decode calibration pass** immediately after a major model/ensemble upgrade shifts global probability scale or ergonomic bias (`density_ratio`, `crossover_rate`, `candle_rate`, `hold_start_rate`).
   - **Banned val-overfitting traps:** Forbid repeated scalar decode micro-tuning sweeps (`threshold` ±0.002, `nkT` ±0.05, rate-control band nudges) chasing `< +20 bps` (`+0.0020`) on the 40-song `AllPAD val` set; reject any pack- or difficulty-specific heuristic whose effect flips sign across packs (e.g., helping `tsunamix_iii` while hurting `fraxtil_beast`); never stash val sweeps under `_tmp/` to bypass `e2e_scoreboard.py` plateau tracking.
   - **Read-only Blind OOD Holdout Audit:** At mid-campaign sanity check and final Tier-2 closeout, evaluate baseline vs. champion **read-only** on untouched OOD packs (`data/literature_fraxtil_exp/training_index_standard.json` filtered to `fraxtil_s_cute_charts`, or unseen `output/` packs). **Never tune decode knobs, fit SLSQP weights, or train MetaStackers on the OOD pack.** Require verified OOD transfer over baseline before claiming real-world generalization to new music.

## Outer-Loop RSI & Efficiency Protocol

Apply the same RSI discipline from [SKILL.md](../SKILL.md) across both inner training and outer E2E evaluation:

1. **Per-stage E2E profiler gate (`perf_profile`):** Every `eval_e2e_charts.py` run emits `perf_profile` (`audio_load_s`, `beat_track_s`, `stage1_s`, `stage2_s`, `scoring_s`, `gen_sec_per_song`, `overhead_pct`, `cache_hit_pct`). Treat `[PERF WARNING] eval_total>300s`, `[PERF WARNING] gen_sec_per_song>30s`, or `[PERF WARNING] overhead>30pct` as blocking auto-fix triggers — optimize batching/CUDA compilation/caching before launching further waves.
2. **Song-first `O(1)` RAM & per-song Stage-1/Stage-2 batching:** Never preload all corpus SSL arrays into RAM simultaneously; stream one song at a time, batch Stage-1 via `predict_itgpt_pack_from_audio`, and batch Stage-2 pack decoding (`>=10×` speedup) via `generator.decode_pack_arrows_for_onsets`.
3. **Warm Colab sessions & host CPU mutex:** On remote Colab training lanes, reuse streamed datasets and XLA caches across runs via `--idle-timeout 25` on run 1 and `--reuse-session --idle-timeout 25` on runs `2..N` (dropping `--keep` on final stop and verifying `0` active VMs):
   ```bash
   bash scripts/colab_run_remote.sh \
     --gpu L4 \
     --session exp-<idea> \
     --state-config /tmp/colab_exp_<idea>.json \
     --run-name <run_name> \
     --script scripts/train_selection.py \
     --config configs/stage2/<config>.json \
     --datasets final_data__meta,final_data__mert_l2_6_10_16 \
     --eval-cmd "python scripts/eval_e2e_charts.py --training_index_paths data/literature_fraxtil_orig/training_index_standard.json --arrow_model_path {RUN_DIR}/best.pt --modes e2e --max_songs 12 --cache_dir _tmp/e2e_cache --output {RUN_DIR}/eval_e2e_screen.json" \
     --max-poll-seconds 420 \
     --idle-timeout 25
   ```
   Split local locks: wrap local GPU E2E evals (`eval_e2e_charts.py`, GPU benchmarks) in `flock /tmp/stepcovnet_gpu.lock ...`, and wrap heavy CPU checks (`pre_submit.py --fast`, `pyright`, multi-module `pytest`, CPU E2E sweeps) in `flock /tmp/stepcovnet_cpu_tests.lock env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ...`.

## Stage-blame attribution & hypothesis routing

Every 3-mode report (`e2e`, `oracle_grid`, `oracle_onsets`) outputs `attribution.primary_bottleneck` and `ranked_bottlenecks` quantifying lost `e2e_score` per stage. Prioritize the highest-loss bottleneck **while enforcing the Worst-Song Coverage Gate** ([swarm-coordinator.md § Outer meta-loop Q1](../references/swarm-coordinator.md#outer-meta-loop-every-35-runs)): proactively inspect bottom-10 `modes.e2e.per_song` / `worst_songs` at every 3–5 run wave boundary and whenever gains shrink `< +20 bps` (`0.0020`), cluster them against GT chart metadata into actionable vs. audio-ceiling buckets, and dispatch any actionable bucket with zero active coverage in that same wave:

| `primary_bottleneck` | Measured symptom | Highest-EV hypothesis class & target |
| -------------------- | ---------------- | ------------------------------------ |
| **`beat_tracking`** | `oracle_grid.ev_f1_20ms - e2e.ev_f1_20ms` dominates | Zero-Colab local fixes in `src/stepcovnet/beat_tracking/` (lattice regularization, octave rescue, attack snapping) per [raw-audio-onset](raw-audio-onset.md) |
| **`stage1_placement`** | `1 - oracle_grid.ev_f1_20ms` dominates | Stage-1 backbone/SSL/loss upgrades (`MuQ`+`MERT` fusion, subdivision calibration) per [onset-detection](onset-detection.md) |
| **`density_calibration`** | `|density_ratio - 1.0|` or monotonicity fails | Single-pass coarse global threshold / `target_density` calibration after a Stage-1 change (reject per-difficulty/pack thresholds that flip sign across packs) |
| **`stage1_to_stage2_handoff`** | `oracle_onsets` beats `oracle_grid` on `alignment_quality` / `playability_quality` | **Cross-stage Tier-C bets:** expose Stage-1 slot/hold-head probabilities (`hs`/`he`) in `src/stepcovnet/generator/` or train Stage-2 with Stage-1/jittered onset timestamps to close exposure mismatch |
| **`stage2_or_post_decoding`** | `oracle_onsets` non-timing gap dominates | Structural algorithmic decoding upgrades (MBR, hold-end handoff, playability guards), Stage-2 training/distillation per [step-selection](step-selection.md), or **at most 1 coarse decode calibration pass** after a major model upgrade (forbid repeated `< +20 bps` scalar micro-sweeps on val) |

## Preflight & Orient

1. Print the live E2E scoreboard and check plateau status:
   ```bash
   python scripts/e2e_scoreboard.py --roots experiments/e2e
   ```
2. Read [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) § Current phase and recent `EXP-…` entries for the live E2E champion and active decoding defaults.
3. Inspect the current E2E champion JSON (`attribution.ranked_bottlenecks` + `modes.e2e.worst_songs`) to target the largest measured E2E score loss.
4. Check active GPUs (`colab --auth=oauth2 sessions` and local `nvidia-smi`). Never run two training jobs on the same GPU.

## Multi-stage portfolio lanes & Swarm mode (`e2e-generation`)

Follow the shared swarm protocol in [SKILL.md § Swarm mode](../SKILL.md#swarm-mode-multi-agent-autoresearch):

- **Single E2E promotion gate (`@coordinator` + `@verifier`):** Individual stages (`beat_tracking`, Stage-1, Stage-2, POST) may train on separate lanes, **but `@coordinator` promotes a branch/recipe to `master` only after Tier-2 `eval_e2e_charts.py` passes on disk** and is verified on `scripts/e2e_scoreboard.py`.
- **Attribution-driven lane dispatch:**
  - **CPU / Zero-GPU lane:** `eval_e2e_charts.py` cached screens, structural `beat_tracking.py`/DSP/cross-stage inference fixes, at most 1 coarse post-model calibration pass, read-only blind OOD audits, and worst-song `.sm` forensics (never filler scalar decode micro-sweeps on val).
  - **`L4` / `T4` / `TPU` training lanes (`workspace:"share"`):** Dispatched to whichever stage (`stage1_placement`, `stage1_to_stage2_handoff`, or `stage2_or_post_decoding`) owns the top `score_loss` in `attribution.ranked_bottlenecks`.
- **Mandatory board report fields per finished E2E run:** `e2e_score`, `ev_f1_20ms`, `ev_f1_50ms`, `matched_note_kind_acc`, `matched_k4_arrow_acc`, `arrow_dist_match`, `style_match`, `crossover_rate` (vs GT / `XO`), `candle_rate` (vs GT / `Candle`), `density_ratio`, `n_violations`, `pack_monotonicity_rate`, `sec_per_song`, `guardrails_pass`, `primary_bottleneck`, report JSON path, and commit hash.

## Keep / Discard git discipline (Tier C)

1. **Before GPU or full-Corpus E2E runs on Tier-C edits:** run targeted `pytest` (including `tests/e2e_eval/e2e_eval_test.py`, `tests/tools/research/e2e_scoreboard_test.py`, `tests/generator/generator_test.py`) + `python pre_submit.py --fast` inside the isolated worktree (`scripts/colab_worktree.sh create <idea>`).
2. **Keep (Tier-2 E2E promoted):** cherry-pick/merge onto `master`, verify tests + `pre_submit.py --fast`, prepend `EXP-…` (**promoted**) to [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md), and delete the worktree (`bash scripts/colab_worktree.sh remove <idea> --delete-branch`).
3. **Discard:** log `EXP-…` (**rejected**) with exact `e2e_score` / guardrail / attribution delta and delete the worktree + branch.

## Log & Before vs. After Scorecard

Follow [research-session-workflow](../../research-session-workflow/SKILL.md): prepend `EXP-…` to [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md). Generate the mandatory Part-1 (E2E Quality + Paired Per-Song Verification) + Part-2 (Swarm Burn & Perf Audit) Before vs. After scorecard at checkpoints and final handoff via:

```bash
python scripts/e2e_scoreboard.py \
  --compare-before experiments/e2e/baseline/eval_e2e.json \
  --compare-after experiments/e2e/candidate/eval_e2e.json \
  --include-swarm-telemetry
```

## Anti-spam & Plateau

- `scripts/e2e_scoreboard.py` raises a plateau warning after **5 consecutive timestamped E2E runs** without `> +0.0020` `e2e_score` gain. Record every E2E wave under `experiments/e2e/` (never hide repeated `< +20 bps` val decode sweeps in `_tmp/` to dodge plateau detection). When plateaued, forbid single-knob decoder/hyperparameter nudges; escalate to cross-stage Tier-C hypotheses or training-time upgrades targeting `attribution.primary_bottleneck`.

## Gotchas

| Gotcha | What to do |
| ------ | ---------- |
| **Stale Stage-1 onset cache after changing onset model/threshold** | `eval_e2e_charts.py` fingerprints onset checkpoints + threshold + beat tracker automatically, but delete `_tmp/e2e_cache` if you overwrite a checkpoint file in place or edit `beat_tracking.py` / `generator.py` Stage-1 decoding |
| **Comparing Stage-1 proxy wins that hurt E2E** | Never promote a Stage-1 or Stage-2 checkpoint on proxy metrics alone when `e2e_score` or any E2E guardrail regresses |
| **Comparing fast `max_songs` screen against full `94v` gate** | Always pass `--min-charts` on `scripts/e2e_scoreboard.py` or separate screen vs full JSONs so 12-song screens aren't ranked against 94-song runs |
| **Chasing `0` crossovers or `0` holds as "safer"** | `style_match` and `arrow_dist_match` penalize under-expressive collapse just as much as excessive jacks/doublesteps |
| **Carrying legacy `-1.75 / deadband 2.5` across Stage-2 upgrades** | A `1,859`-song Stage-2 already has native ITG crossovers; always benchmark `--selection_crossover_penalty 0.0 --selection_crossover_deadband 0.0` before promoting |
