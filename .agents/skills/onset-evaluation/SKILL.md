---
name: onset-evaluation
description: Evaluates StepCOVNet onset and placement checkpoints (ITGPT, DDCL, DDC, raw-audio Beat This! vs Oracle, dense onset), runs grounding, error-breakdown, and full-pack multi-difficulty musicality/choreography & feel audits (audit_generated_charts.py, pack_feel_audit.py, musicality_metrics.py), and ranks runs via itgpt_scoreboard.py. Use when evaluating models, inspecting worst failing songs/slices, auditing generated .sm packs or feel gaps/defects, comparing beat trackers, or checking scoreboards.
---

# Onset and placement evaluation

Canonical metric definitions live in [ONSET_METRICS.md](../../../docs/research/ONSET_METRICS.md). Follow [python-env.md](../../rules/python-env.md) for Python executables and [wsl-gpu-stepcovnet](../wsl-gpu-stepcovnet/SKILL.md) if running GPU eval locally (serial GPU lock).

## Track → script & metric map

Never mix incompatible metrics across tracks in one comparison table:

| Track / scope | Script | Primary metrics & diagnostics |
| ------------- | ------ | ----------------------------- |
| **ITGPT placement** | `scripts/eval_itgpt_placement.py` | `M-slot48` `F1@0.5`, `F1_max`, `--diagnose_grounding`, `--error_breakdown`, `--diagnose_decoding` |
| **Raw-audio end-to-end** (Beat This! vs Oracle GT beat grids) | `scripts/eval_raw_audio_onset.py` | ±20 ms event F1 across `oracle`, `beat_this_raw`, `beat_this_reg`, `beat_this_full`, `librosa` |
| **DDCL placement** | `scripts/eval_ddcl_placement.py` | `M-slot48` F1, `--diagnose_grounding`, `--diagnose_timing` |
| **DDC placement** | `scripts/eval_ddc_placement.py` | `M-ddc-20ms` Hamming ±20 ms `F-score_c` / `F-score_m`, optional `--slot48` |
| **Scoreboard ranking** | `scripts/itgpt_scoreboard.py` | Ranks `experiments/colab/` and `models_wsl/ddc/` runs by `f1_at_05` + guardrails |
| **Stage-1 CPU decode sweep** | `scripts/sweep_s1_decode_cpu.py` | Extracts raw `(N_beats, 48)` Stage-1 probs once on GPU, sweeps post-proc decode knobs (`phrase_consistency`, `threshold`, `gap4_nms`, `density_clamp`, `allowed_slots`) on CPU in ms (`~100×+` faster) with micro `evF1@20ms`/`50ms` + `STAGE2_GATE` |
| **Generated `.sm` musical & playability audit** | `scripts/audit_generated_charts.py` | Detects tempo-seam bridge dips, duplicate meters, frequency-band recall gaps (kick/mid/isolated hi-hat), energy-density correlation, intro/outro gaps, loud mid-intro & mid-song dropouts (`intro_dropout`, `mid_song_dropout`), cross-difficulty Hard late starts & intro dropouts (`cross_diff_late_start`, `hard_intro_dropout`, `non_monotonic_density`), jump droughts (`very_low_jumps`, `jump_drought`), repeated-percussion crossovers (`repeated_percussion_crossover`), fast Stage-2 jacks/jump-overlaps (`< 180 ms`), pack-export hygiene (`title_artist_prefix`, `missing_media`, `stray_pack_files`), and reference-free choreography/musicality metrics (`musicality_metrics.py`: wandering tap streaks, staircases, 2-foot Viterbi flow cost, pitch-repeat jack lift, motif K4 lift, jump accent lift, hold sustain dB) |

## Standard diagnostics

### ITGPT grounding + error breakdown (single pass)

`--diagnose_grounding --error_breakdown` reuses the uncorrupted forward pass for both grounding drops and `eval_val_breakdown.json` (zero redundant inference):

```bash
python scripts/eval_itgpt_placement.py \
  --config configs/stage1/<config>.json \
  --model_path <run_dir>/best.pt \
  --output <run_dir>/eval_val_grounding_best.json \
  --diagnose_grounding \
  --error_breakdown
```

Add `--diagnose_decoding` to compare zero-training decoding strategies (`fixed 0.5`, top-K density matching, clamped top-K, LOSO subdivision thresholds).

**Mandatory ITGPT champion guardrails:**

- Audio grounding (shuffle): `slot_f1_drop_shuffle >= 0.08`
- Audio grounding (zeros): `slot_f1_drop_zeros >= 0.10`
- Slice audit (`eval_val_breakdown.json`): no unmotivated regression on `intro`, `16th_off`, `24th`, or worst charts

### Raw-audio end-to-end eval (`eval_raw_audio_onset.py`)

```bash
python scripts/eval_raw_audio_onset.py \
  --training_index_path data/literature_fraxtil_orig/training_index_standard.json \
  --model_path <run_dir>/best_slot_f1.pt \
  --split val \
  --output <run_dir>/eval_raw_audio.json
```

Compare `oracle` upper bound against `beat_this_raw`, `beat_this_reg`, `beat_this_full`, and `librosa`.

### Scoreboard check

```bash
python scripts/itgpt_scoreboard.py --filter fraxtil_orig
python scripts/itgpt_scoreboard.py --filter 300t_50v
```

### Generated `.sm` musical & playability audit (mandatory after pack generation)

Scalar `evF1@20ms` hides real musical, playability, and pack-export defects (bridge BPM dips, duplicate pack meters, hi-hat/high-band blind spots, flat dynamic range, rapid Stage-2 jacks/jump-overlaps, dropped sibling media, artist-prefixed `#TITLE` tags, and stray report files). Always run the automated audit on generated packs before claiming quality parity or shipping champion changes:

```bash
python scripts/audit_generated_charts.py output/
```

- **Human-made pack export hygiene:** When staging a StepMania pack archive for generation/GT comparison, extract the **full song folders** (preserving banners, backgrounds, `CDTitle.png`, `.avi`/`.mp4` videos, `.lrc` lyrics, and reference `.sm` so `media.discover_sibling_media()` copies original artwork/videos/lyrics and re-syncs `#BGCHANGES` automatically instead of falling back to synthetic art). Never pass `'Artist - Title'` folder basenames as `--song_title` (leave `--song_title` empty or pass the clean `#TITLE` so `#TITLE` never duplicates `#ARTIST`). Keep exported `output/<Pack>/` folders strictly clean StepMania song directories—write all comparison reports, summaries, and logs to `logs/` or scratch, never inside `output/<Pack>/`.
- **Proactive full-pack multi-difficulty feel triage (mandatory before saying "done"):** Never declare a regenerated pack done from aggregate `evF1@20ms` or by spot-checking only the 1–2 songs the user previously reported. Always run both `python scripts/audit_generated_charts.py "output/<Pack>/"` (which audits `Challenge` plus automatic cross-difficulty `Hard` checks — `cross_diff_late_start`, `hard_intro_dropout`, `non_monotonic_density`, `non_strict_meters` — via `src/stepcovnet/e2e_eval/pack_feel_audit.py`) and `python scripts/audit_generated_charts.py "output/<Pack>/" --difficulty Hard` (full `Hard` mid-song dropout, jump-drought, and repeated-percussion audit) across **every song** before handoff. Triage **every** reported `FLAGS:` item across the whole pack — including `intro_dropout`, `mid_song_dropout`, `late_start`, `early_end`, `cross_diff_late_start`, `hard_intro_dropout`, `non_monotonic_density`, `very_low_jumps`, `jump_drought`, `repeated_percussion_crossover`, `short_bpm_seg`, `non_strict_meters`, `fast_single_jacks`, `fast_jump_overlaps`, `low_high_band_cov`, `low_energy_corr`, `quiet_notes`, `title_artist_prefix`, `missing_media`, and `stray_pack_files` — plus GT-paired per-song comparison when a reference pack exists, and fix or explicitly report every remaining song defect instead of waiting for human playtesting to surface it.
- **Playtest-to-metric promotion & reference-free musicality scorecard (before retraining/sweeps):** Whenever human playtesting or a one-off probe uncovers recurring choreography/musicality feel gaps hidden by saturated `e2e_score` (`Viol=0`, `ArrowJSD~0.995`, `Style~0.991`), promote them into reusable reference-free metrics in `src/stepcovnet/e2e_eval/musicality_metrics.py` (wired into `chart_musical_audit.py` / `scripts/audit_generated_charts.py`) **before** launching Stage-2 retraining or decoding sweeps—never stop at a one-off probe. Track the 5 reference-free dimensions side-by-side (`max_unpunctuated_tap_run` / `wandering_tap_frac` / `generic_staircase_rate`, 2-foot `viterbi_flow_cost`, `pitch_repeat_jack_lift`, `motif_k4_similarity` / `motif_k4_lift`, and `jump_accent_lift` / `hold_sustain_db`), validate every new metric empirically on real packs against **`Human GT > Generated > Shuffled`** (dropping or re-classifying as a regression guard any metric that fails to separate Human GT from generated/shuffled), and keep composite `e2e_score` **frozen** as the historical benchmark and safety floor rather than mutating it in place.

### Stage-1 decode sweep methodology

Follow these four steps directly (no need to mine old `EXP`/`NOTE` archives when designing a decode sweep):

- **Extract once on GPU, sweep fast on CPU (`scripts/sweep_s1_decode_cpu.py`):** **Never** loop sequential full GPU `scripts/eval_e2e_charts.py` runs across pure post-Stage-1 decode knobs (`s1_phrase_consistency_*`, `threshold`, `s1_gap4_nms_prob_cap`, `s1_density_clamp_band`, `s1_quiet_rel_db`, `allowed_slots`). Run `python scripts/sweep_s1_decode_cpu.py --preset <fast|champion> --training_index_paths ... --phrase_alphas ... --phrase_lags ... --phrase_sim_thresholds ...` instead: it hashes only the raw neural model inputs into `raw_s1_sweep/<raw_fp>/` (excluding post-Stage-1 decode knobs), extracts raw `(N_beats, 48)` probabilities + precomputed causal beat lag similarities **once** on GPU, and sweeps every arm purely on CPU in milliseconds (`~100×+` faster than full GPU E2E per arm).
- **Gate Stage-2 GPU E2E strictly behind CPU `evF1`:** `sweep_s1_decode_cpu.py` reports exact pooled **micro-averaged `evF1@20ms` / `evF1@50ms`** (matching `eval_e2e.json` rather than macro F1 alone) plus `onset_changed_pct` against the `alpha=0.0` baseline and prints `STAGE2_GATE=SKIP_STAGE2` vs `RUN_STAGE2`. If CPU `evF1@20ms` is flat/negative (or `onset_changed_pct == 0%`), stop immediately with zero Stage-2 GPU cost; only promote positive CPU winners to full `eval_e2e_charts.py`.
- **Inspect rare-slot quantiles before slot relaxation:** Pass `--inspect_rare_quantiles` to inspect raw unmasked probability quantiles (`p50`/`p90`/`p99`) and max values on rare non-16th/24th slots (`32nd`/`64th`) to diagnose training-prevalence under-prediction before wiring pass-through `--s1_allowed_slots` relaxation.
- **Separate eval-harness knobs from raw-audio `generate.py` transfer:** Keep oracle-grid / oracle-`target_n` eval-harness knobs separate from deployable raw-audio `scripts/generate.py` transfer (where `DifficultyPreset` supplies target density), and validate promoted decode changes end-to-end on `scripts/generate.py` packs.

## Hygiene and interpretation rules

- **Check disk before re-running:** Inspect [EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md), `experiments/colab/`, and `logs/` first — if an eval JSON already exists for that checkpoint, read it rather than re-running.
- **Inspect worst slices before claiming saturation:** Never call a stage "saturated" or "at diminishing returns" without auditing worst failing songs/slices in `eval_val_breakdown.json` or per-song raw-audio outputs.
- **Leave frozen baselines alone:** Do not add extra diagnostic columns to an accepted/frozen baseline checkpoint unless explicitly asked.
- **Log same turn:** Prepend/update `EXP-…` after measurable eval runs via [research-session-workflow](../research-session-workflow/SKILL.md).
