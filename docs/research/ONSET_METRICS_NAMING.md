# Onset & selection metric naming convention

**Purpose:** Shared vocabulary across PyTorch training logs, TensorBoard scalars, offline evaluation JSONs, and research reports.

**Code & helpers:** [`src/stepcovnet/slot48/metric_names.py`](../../src/stepcovnet/slot48/metric_names.py) · [`src/stepcovnet/slot48/eval.py`](../../src/stepcovnet/slot48/eval.py)

**Where metrics appear:** [ONSET_METRICS_TRAINING.md](ONSET_METRICS_TRAINING.md) · [ONSET_METRICS_EVALUATION.md](ONSET_METRICS_EVALUATION.md)

---

## Active Stage-1 & Stage-2 metric vocabulary

| Track | Canonical family | TensorBoard / Eval JSON keys | Decision use |
| ----- | ---------------- | ---------------------------- | ------------ |
| **ITGPT / DDCL Placement** | **`M-slot48`** | `val_slot_f1_at_05`, `val_slot_f1_max`, `f1_at_05`, `f1_max` | **Primary** checkpoint & scoreboard selection (`best_slot_f1.pt`) |
| **ITGPT / DDCL Hold Heads** | Aux hold-event | `val_hold_start_f1`, `val_hold_end_f1` (+ `_max`) | **Support** hold-onset calibration diagnostics |
| **Continuous Timing / Raw-Audio** | **`M-event-20ms`** | `evF1` (`event_f1` @ 20 ms), `oracle`, `beat_this_full`, `librosa` | **Primary** end-to-end raw-audio & gimmick-song timing comparison |
| **DDC C-LSTM Placement** | **`M-ddc-20ms`** | `F-score_c` (per-chart mean), `F-score_m` (micro), `loss/val` | **Primary** DDC literature comparison (`eval_ddc_placement.py`) |
| **Audio Grounding** | **`M-grounding`** | `slot_f1_drop_shuffle`, `slot_f1_drop_zeros`, selection `shuffle` / `zeros` drops | **Guardrail** — verifies audio dependence beyond metrical/symbolic priors |
| **Stage-2 Step Selection** | `M-sel-acc` / Playability | `val/top1_acc`, `val/top2_acc`, `val/hold_acc`, `val/loss`, `val/ppl`, free-run violations | **Primary** accuracy & free-run playability selection (`best_acc.pt`) |

---

## Shared onset timing tier constants (`onset_metric_names.py`)

`src/stepcovnet/slot48/metric_names.py` defines standardized tier prefixes used by ordered `timing_match` and legacy onset eval JSON payloads:

| Prefix / Constant | Tier | Examples | Use |
| ----------------- | ---- | -------- | --- |
| `gate_*` | **Gate** | `gate_teacher`, `gate_ar_decode` | Composite pass/fail gates |
| `timing_match_*` | **Primary** | `timing_match_teacher`, `timing_match_micro` | Exact rank-ordered ±20 ms match rate |
| `aux_*` | **Auxiliary** | `aux_f1_hungarian`, `aux_f1_hungarian_mingap`, `aux_timing_match_chart` | Order-free Hungarian F1 or raw-chart comparisons |
| `loss_*` | **Loss** | `loss`, `token_loss`, `residual_loss` | Optimization terms only |
| `diag_*` | **Debug** | `abs_error_ms`, `worst_onsets`, `eval_elapsed_sec` | Offline per-song inspection |

### Legacy → canonical map (`onset_metric_names.py`)

`CANONICAL_TO_LEGACY_METRIC` and `LEGACY_METRIC_ALIASES` maintain backward compatibility when parsing or summarizing older eval artifacts:

| Legacy key | Canonical key |
| ---------- | ------------- |
| `overfit_gate` | `gate_teacher` |
| `ordered_onset_match` | `timing_match_teacher` |
| `event_onset_f1` | `aux_f1_hungarian` |
| `event_onset_f1_mingap` | `aux_f1_hungarian_mingap` |
| `ar_decode_ordered_onset_match` | `timing_match_ar_decode` |
| `ar_decode_event_f1` | `aux_f1_hungarian_ar_decode` |
| `micro_timing_match` | `timing_match_micro` |
| `micro_event_f1` | `aux_f1_hungarian` (micro scope) |
| `onset_f1_score` | `frame_onset_f1` |

---

## Related

- [ONSET_METRICS.md](ONSET_METRICS.md) — metric definitions, chance floors, and selection guide
- [ONSET_METRICS_TRAINING.md](ONSET_METRICS_TRAINING.md) — TensorBoard scalars per PyTorch trainer
- [ONSET_METRICS_EVALUATION.md](ONSET_METRICS_EVALUATION.md) — offline CLI workflows
