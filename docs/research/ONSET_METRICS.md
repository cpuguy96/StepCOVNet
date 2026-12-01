# Onset & placement evaluation metrics

**Purpose:** Canonical reference for how StepCOVNet evaluates **Stage-1 step placement**, **raw-audio end-to-end onset timing**, and **Stage-2 step selection** across PyTorch models.

**Where metrics appear:**

| Doc | Scope |
| --- | ----- |
| [ONSET_METRICS_NAMING.md](ONSET_METRICS_NAMING.md) | **Naming** — active PyTorch metrics + `onset_metric_names.py` canonical tiers |
| [ONSET_METRICS_TRAINING.md](ONSET_METRICS_TRAINING.md) | **Training logs** — TensorBoard scalars and checkpoint gates in pure PyTorch |
| [ONSET_METRICS_EVALUATION.md](ONSET_METRICS_EVALUATION.md) | **Offline eval** — placement, raw-audio, selection, and dense eval scripts |

**Related:** [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) · [configs/README.md](../../configs/README.md) · [.agents/skills/onset-evaluation/SKILL.md](../../.agents/skills/onset-evaluation/SKILL.md) · archived [AR_ONSET_DESIGN.md](archive/AR_ONSET_DESIGN.md)

---

## Core rule: never mix incompatible metrics

Each Stage-1 formulation predicts on a different temporal grid or post-processing rule. Always keep incompatible families separated across comparison tables:

| Metric family | Track(s) | Implementation | Primary summary fields |
| ------------- | -------- | -------------- | ---------------------- |
| **`M-slot48`** | **ITGPT**, **DDCL** beat-slot placement | `src/stepcovnet/slot48_eval.py`, `ddcl/evaluation.py`, `itgpt/evaluation.py` | Beat-aligned 48-slot micro `F1@0.5` and swept `F1_max` |
| **`M-ddc-20ms`** | **DDC** frame placement | `src/stepcovnet/ddc/peak_pick.py`, `ddc/evaluation.py` | Hamming-smoothed 10 ms peak-pick ±20 ms `F-score_c` & `F-score_m` |
| **`M-event-20ms`** | Decoded Stage-1 placement, **raw-audio e2e**, dense onset | `src/stepcovnet/onset_events/matching.py`, `metrics.py` | Bipartite ±20 ms event F1 (`evF1`) on continuous timestamps |
| **`M-grounding`** | Stage-1 placement & Stage-2 selection | `slot48_eval.py`, `itgpt/evaluation.py`, `selection/evaluation.py` | Audio corruption sensitivity (`shuffle` & `zeros` drops) + `onset_null_baseline.py` |
| **`timing_match`** | Ordered rank-aligned diagnostic | `src/stepcovnet/timing_match.py` | Strict index-by-index ±20 ms match rate `n_matched / max(n_pred, n_ref)` |

---

## `M-slot48` (beat-aligned ITGPT & DDCL placement)

Divides each beat into **48 discrete temporal slots** (supporting 4th, 8th, 12th, 16th, 24th, 32nd, 48th subdivisions).

- **`F1@0.5` (`f1_at_05`):** Micro F1 across validation beat-slots at sigmoid probability cutoff `0.5`.
- **`F1_max` (`f1_max`):** Micro F1 at the best probability threshold swept on validation predictions.
- **Error slices (`--error_breakdown`):** Breaks errors down by subdivision (`quarter`, `8th`, `12th`, `16th_off`, `24th`, `32nd+`), timing offsets, packs, meters, beat phase, song sections (`intro`, `body`, `outro`), calibration, and worst failing charts (`eval_val_breakdown.json`).

---

## `M-ddc-20ms` (frame-level DDC C-LSTM placement)

Matches the original Dance Dance Convolution protocol (`donahue2017ddc`) over 10 ms frame salience:

1. Apply a Hamming smoothing window over frame salience predictions.
2. Pick local maxima above per-difficulty thresholds (`ddc/peak_pick.py`).
3. Perform greedy ±20 ms matching against ground-truth timestamps:
   - **`F-score_c`:** Mean per-chart event F1.
   - **`F-score_m`:** Micro-averaged event F1 across all charts.

Do not mix `M-ddc-20ms` numbers into `M-slot48` comparison rows; `scripts/eval_ddc_placement.py` also supports `--slot48` to inspect snapped peaks separately.

---

## `M-event-20ms` (continuous-time bipartite ±20 ms event F1)

Evaluates decoded continuous onset timestamps in seconds without requiring identical beat-grid subdivisions:

- Uses one-to-one bipartite assignment (`scipy.optimize.linear_sum_assignment` in `onset_events/matching.py`), keeping matched pairs with `|pred - ref| <= 0.02s` (`20 ms`).
- Reports TP, FP, FN, Precision, Recall, and micro F1 (`evF1`).
- Used for:
  - Decoded continuous timing from Stage-1 beat-slot checkpoints (`itgpt_mert` `evF1`, capturing fractional-beat gimmick tracks where beat grids distort `M-slot48`).
  - End-to-end raw-audio evaluation (`scripts/eval_raw_audio_onset.py`) comparing `oracle` `.sm` grids against `Beat This!` (`beat_this_raw`, `beat_this_reg`, `beat_this_full`) and offline `librosa`.
  - Legacy dense frame onset checkpoints (`scripts/eval_dense_onset.py`, optional `--corruption`).

---

## `M-grounding` and audio-blind null baselines

High teacher-forced accuracy or beat-slot F1 on metrical grids can mask an **audio-blind** model that over-relies on BPM, meter, beat phase, or autoregressive history (`EXP-20261119-01`, `C9`, `C17`).

### Grounding corruptions (`--diagnose_grounding`)

Both Stage-1 (`eval_itgpt_placement.py`, `eval_ddcl_placement.py`) and Stage-2 (`eval_selection.py`) evaluate the **same checkpoint** under three audio inputs while holding non-audio conditioning (`meter`, `bpm`, difficulty, causal hold state) unchanged:

| Mode | Audio perturbation | What drop measures |
| ---- | ------------------ | ------------------ |
| `none` | Clean audio features | Normal checkpoint performance |
| `shuffle` | Distribution-preserving permutation across beat/step features within song | Genuine audio-temporal dependence (**primary grounding test**) |
| `zeros` | Silence / zeroed audio tensor | Dependence on non-zero acoustic energy |

**ITGPT Stage-1 champion guardrails** (from [onset-evaluation skill](../../.agents/skills/onset-evaluation/SKILL.md)):
- `slot_f1_drop_shuffle >= 0.08`
- `slot_f1_drop_zeros >= 0.10`

### Audio-blind chance floors (`onset_null_baseline.py`)

**Module:** `src/stepcovnet/onset_null_baseline.py` · **Tests:** `tests/onset_null_baseline_test.py`

Because ±20 ms bipartite matching is order-free, predicting near-uniform timestamps or shuffled intervals achieves a non-trivial random F1 (~`0.22–0.34` on dense charts). Compute the count-matched floor whenever interpreting dense/event F1:

```python
from stepcovnet import onset_null_baseline

counts = onset_null_baseline.null_counts_for_song(
    gt_times,
    duration_sec=duration,
    n_pred=n_pred_model,
    tolerance_sec=0.02,
)
floors = onset_null_baseline.aggregate_null_counts([counts])
kind, floor = onset_null_baseline.strongest_null(floors)
skill = onset_null_baseline.skill_over_null(model_f1, floor)  # <= 0 means no skill
```

---

## Ordered `timing_match` (`src/stepcovnet/timing_match.py`)

Strict rank-ordered comparison where the `i`-th earliest predicted onset must land within `tolerance_sec` (default `0.02s`) of the `i`-th earliest reference onset:

- **Formula:** `n_matched / max(n_pred, n_ref)`.
- **Why it is auxiliary on multi-song models (`EXP-20261118-01`):** any single inserted (`FP`) or missed (`FN`) onset shifts every downstream index `i`, collapsing ordered `timing_match` toward zero (`~0.002–0.015`) even when `M-ddc-20ms` or `M-event-20ms` precision/recall is strong. Retain `timing_match` strictly for single-song overfit diagnostics or parallel index-alignment inspection.

```python
from stepcovnet import timing_match

report = timing_match.timing_match_report(
    pred_times,
    ref_times,
    tolerance_sec=0.02,
)
# report: n_matched, n_pred, n_ref, n_denom, rate, tolerance_sec

rate = timing_match.timing_match_rate_numpy(pred_times, ref_times, tolerance_sec=0.02)
```

---

## Choosing a metric for an experiment

| Goal | Primary metric(s) | Required diagnostics / guards |
| ---- | ----------------- | ----------------------------- |
| **Stage-1 ITGPT / DDCL placement** | `M-slot48` `F1@0.5` + `F1_max` | `--diagnose_grounding` (`shuffle` / `zeros`), `--error_breakdown`, and `evF1` (`M-event-20ms`) on decoded timestamps |
| **Stage-1 DDC placement** | `M-ddc-20ms` (`F-score_c`, `F-score_m`) | Optional `--slot48` for POST comparison against beat-slot models |
| **Raw-audio end-to-end eval** | `M-event-20ms` `evF1` (`eval_raw_audio_onset.py`) | Compare `oracle` vs `beat_this_raw`, `beat_this_reg`, `beat_this_full`, and `librosa` + step density ratio |
| **Stage-2 step selection** | Val `top1_acc`, `top2_acc`, `hold_acc`, val loss / PPL | `--diagnose_grounding` (`shuffle` / `zeros`) + `--diagnose_freerun` (`0` hold violations, doublestep rate) |
| **Legacy dense frame onset** | `micro_event_f1` @ fixed or swept threshold | Check `onset_null_baseline` floor + optional `--corruption` |

**Tests:** `tests/ddc/slot48_test.py` · `tests/ddc/peak_pick_test.py` · `tests/ddcl/slots_test.py` · `tests/itgpt/evaluation_test.py` · `tests/selection/playability_test.py` · `tests/timing_match_test.py` · `tests/onset_null_baseline_test.py` · `tests/dense_overfit_eval_test.py`
