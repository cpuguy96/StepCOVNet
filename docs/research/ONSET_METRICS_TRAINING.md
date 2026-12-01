# Onset & placement metrics during training

**Purpose:** What StepCOVNet pure-PyTorch trainers log to stdout and TensorBoard while training runs, and how best checkpoints are selected. For canonical metric definitions, see [ONSET_METRICS.md](ONSET_METRICS.md). For offline checkpoint evaluation, see [ONSET_METRICS_EVALUATION.md](ONSET_METRICS_EVALUATION.md).

**Implementations:**
- **Stage-1 ITGPT placement:** [`src/stepcovnet/itgpt/trainers.py`](../../src/stepcovnet/itgpt/trainers.py) (`scripts/train_itgpt_placement.py`)
- **Stage-1 DDCL placement:** [`src/stepcovnet/ddcl/trainers.py`](../../src/stepcovnet/ddcl/trainers.py) (`scripts/train_ddcl_placement.py`)
- **Stage-1 DDC placement:** [`src/stepcovnet/ddc/trainers.py`](../../src/stepcovnet/ddc/trainers.py) (`scripts/train_ddc_placement.py`)
- **Stage-2 Step selection:** [`src/stepcovnet/selection/trainers.py`](../../src/stepcovnet/selection/trainers.py) (`scripts/train_selection.py`)
- **Legacy dense / arrow:** [`src/stepcovnet/core/trainers.py`](../../src/stepcovnet/core/trainers.py) · [`src/stepcovnet/trainers.py`](../../src/stepcovnet/trainers.py) (`scripts/train_onset.py`, `scripts/train_arrow.py`)

---

## Stage-1 ITGPT & DDCL placement

Logged per epoch (loss/LR every epoch; `M-slot48` validation every `eval_slot_f1_every` epochs and final epoch):

| Scalar tag | Tier | Meaning & checkpoint use |
| ---------- | ---- | ------------------------ |
| `val_slot_f1_at_05` | **Primary / Gate** | Micro `M-slot48` F1 at threshold `0.5` — saves `best_slot_f1.pt` (EMA weights when EMA enabled) |
| `val_slot_f1_max` | **Support** | Swept max `M-slot48` F1 across validation thresholds |
| `val_hold_start_f1`, `val_hold_end_f1` (+ `_max`) | **Support (ITGPT optional)** | Hold-event auxiliary head F1 when `hold_event_head` is enabled |
| `loss/train`, `loss/val` | **Loss / Gate** | Training / validation placement loss — `loss/val` saves `best.pt` |
| `lr` | **Debug** | Current learning rate from warmup/cosine/plateau schedule |

**Checkpoint artifacts:** `best_slot_f1.pt`, `best.pt`, and `last.pt` under `run.model_output_dir` (exact preference order used by offline evaluators).

---

## Stage-1 DDC C-LSTM placement (`train_ddc_placement.py`)

| Scalar tag | Tier | Meaning |
| ---------- | ---- | ------- |
| `loss/train`, `loss/val` | **Loss / Gate** | Mean train and val BCE frame salience loss — saves `best.pt` |

Hamming peak-pick `M-ddc-20ms` (`F-score_c` / `F-score_m`) is computed offline via `scripts/eval_ddc_placement.py` rather than inside the inner epoch loop.

---

## Stage-2 Step Selection (`train_selection.py`)

Logged every epoch across `DDC` LSTM, `DDCL` ConvLSTM, and `ITGPT` Transformer selection models:

| Scalar tag | Tier | Meaning & checkpoint use |
| ---------- | ---- | ------------------------ |
| `val/top1_acc` | **Primary / Gate** | Teacher-forced 256-class exact arrow-row Top-1 accuracy — saves `best_acc.pt` |
| `val/top2_acc` | **Support** | Top-2 teacher-forced accuracy (`single->single` misses often place GT at `#2`) |
| `val/hold_acc` | **Support** | Accuracy restricted to ground-truth steps containing holds (`2` or `3`) |
| `val/step_acc` | **Support** | Non-empty step accuracy |
| `val/loss`, `val/ppl` | **Primary / Loss** | Validation cross-entropy loss and perplexity (often saves lowest-loss ensemble candidates) |
| `train/total_loss`, `train/step0_ce`, `train/lr` | **Loss / Debug** | Training loss terms (CE + optional R-Drop / note-kind aux) and LR |

Audio grounding (`shuffle` / `zeros`) and free-run chart generation validity (`0` hold violations, doublesteps) are run offline after training via `scripts/eval_selection.py`.

---

## Legacy dense frame onset (`train_onset.py`)

Logs frame-level binary F1 and BCE/focal loss (`loss/train`, `loss/val`) per epoch and optionally exports post-hoc event F1 checkpoints when configured. Authoritative ±20 ms peak-picked validation event F1 comes from running `scripts/eval_dense_onset.py` offline.
