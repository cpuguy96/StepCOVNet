# Onset & selection metrics during evaluation

**Purpose:** Offline evaluation scripts run **after** training on saved PyTorch `.pt` checkpoints. These produce the authoritative numbers recorded in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) and scoreboards.

**Training-time logs:** [ONSET_METRICS_TRAINING.md](ONSET_METRICS_TRAINING.md) · **Definitions:** [ONSET_METRICS.md](ONSET_METRICS.md) · **Runbook skill:** [onset-evaluation](../../.agents/skills/onset-evaluation/SKILL.md)

---

## Evaluation scripts by track

| Situation | Script | Key flags & outputs |
| --------- | ------ | ------------------- |
| **Stage-1 ITGPT placement + grounding + breakdown** | `scripts/eval_itgpt_placement.py` | `--diagnose_grounding --error_breakdown --diagnose_decoding` (`eval_val_breakdown.json`) |
| **Raw-audio end-to-end (`Beat This!` vs Oracle)** | `scripts/eval_raw_audio_onset.py` | Scores `oracle`, `beat_this_raw`, `beat_this_reg`, `beat_this_full`, `librosa` (`evF1`) |
| **Stage-1 DDCL placement** | `scripts/eval_ddcl_placement.py` | `M-slot48` `F1@0.5`/`F1_max`, `--diagnose_grounding`, `--diagnose_timing` |
| **Stage-1 DDC placement** | `scripts/eval_ddc_placement.py` | `M-ddc-20ms` (`F-score_c`, `F-score_m`) + parallel `timing_match`, optional `--slot48` |
| **Stage-2 step selection (single checkpoint)** | `scripts/eval_selection.py` | `--diagnose_grounding --diagnose_freerun`, `Top-1`, `HoldAcc`, FR violations |
| **Stage-2 multi-family selection ensemble** | `scripts/eval_selection_ensemble.py` | Ensembles saved `DDC`/`DDCL`/`ITGPT` checkpoints with optional `--diagnose_freerun` |
| **Dense onset baseline** | `scripts/eval_dense_onset.py` | Peak-picked ±20 ms `micro_event_f1` & `micro_timing_match`, optional `--corruption` |
| **Spectral-flux baseline** | `scripts/eval_spectral_flux_onset.py` | Non-neural baseline event F1 (`--data_dir`) |
| **Scoreboards** | `scripts/itgpt_scoreboard.py`, `scripts/selection_scoreboard.py` | Ranks completed runs under `experiments/colab/` and `models_wsl/` |

---

## Standard evaluation workflows

### 1. Stage-1 ITGPT placement (`eval_itgpt_placement.py`)

Single pass computing `M-slot48`, continuous-time `evF1`, audio-grounding drops (`none` vs `shuffle` vs `zeros`), and `eval_val_breakdown.json`:

```bash
python scripts/eval_itgpt_placement.py \
  --config configs/ddc/<config>.json \
  --model_path <run_dir>/best_slot_f1.pt \
  --output <run_dir>/eval_val_grounding_best.json \
  --diagnose_grounding \
  --error_breakdown
```

Add `--diagnose_decoding` to compare threshold/density decoding strategies (`fixed 0.5`, top-K density match, clamped top-K, LOSO subdivision thresholds).

**Mandatory champion guardrails:**
- `slot_f1_drop_shuffle >= 0.08`
- `slot_f1_drop_zeros >= 0.10`
- Slice audit in `eval_val_breakdown.json`: verify no unmotivated regressions on `intro`, `16th_off`, `24th`, or worst failing charts.

### 2. End-to-end raw-audio onset evaluation (`eval_raw_audio_onset.py`)

Tests placement checkpoints without oracle `.sm` beat grids:

```bash
python scripts/eval_raw_audio_onset.py \
  --training_index_path data/literature_fraxtil_orig/training_index_standard.json \
  --model_path <run_dir>/best_slot_f1.pt \
  --split val \
  --output <run_dir>/eval_raw_audio.json
```

Compare `oracle` upper bound against `beat_this_raw`, `beat_this_reg`, `beat_this_full`, and offline `librosa`.

### 3. Stage-2 step selection (`eval_selection.py` & `eval_selection_ensemble.py`)

Always pair teacher-forced accuracy (`Top-1`, `HoldAcc`) with grounding (`--diagnose_grounding`) and free-run ergonomic validity (`--diagnose_freerun`):

```bash
python scripts/eval_selection.py \
  --checkpoint models_wsl/selection/<run>/best_acc.pt \
  --diagnose_grounding \
  --diagnose_freerun \
  --output_json models_wsl/selection/<run>/eval_val.json
```

Report `val/top1_acc`, `val/hold_acc`, `shuffle` / `zeros` accuracy drops, and free-run hold violations (`0` expected on hold-aware models) + doublestep rates.

### 4. Scoreboard ranking

```bash
python scripts/itgpt_scoreboard.py --filter fraxtil_orig
python scripts/selection_scoreboard.py
```
