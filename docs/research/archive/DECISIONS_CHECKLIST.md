> [!NOTE]
> **Archived (superseded):** Covers the retired Keras K-query event and AR onset tracks (`onset_ar/`, `train_onset_event.py`). For current StepCOVNet architecture, metrics, and experiment status, see [PIPELINE_ARCHITECTURE.md](../PIPELINE_ARCHITECTURE.md), [ONSET_METRICS.md](../ONSET_METRICS.md), and [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md).

# Decisions checklist — onset event pipeline

**Purpose:** Items to decide before / during ablation runs. Mark status as we go: `open` · `decided` · `deferred`.

**Timestamps:** Research log entries use `YYYY-MM-DD HH:MM:SS` from the system clock at write time (see [docs-and-research.md](../../.agents/rules/docs-and-research.md) and [research-session-workflow skill](../../.agents/skills/research-session-workflow/SKILL.md)).

**Pipeline:** audio → **pre** → **model** → raw outputs → **post** → final list → **metrics** → training feedback

**Related:** [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md) · [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) · [AR_ONSET_DESIGN.md](AR_ONSET_DESIGN.md) · [planning doc](../onset_output_targets_planning.md)

---

## A. Metric contract (what we optimize and report)

| #   | Decision                                 | Options / notes                                                                    | Status                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| --- | ---------------------------------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A1  | **Primary val metric for checkpointing** | Frame F1 during train; canonical event F1 post-hoc (`eval_dense_onset.py`)         | **decided** – dense: in-train save on **`val_onset_f1_score`** (frame @ 0.5); auto post-hoc event-F1 ckpt+threshold export opt-in via `RunConfig.post_hoc_event_f1_export` ([NOTE-20260610-01](../notes/2026-06-10/NOTE-20260610-01.md)); manual `sweep_val_onset_ckpts.py` + POST sweep otherwise (EXP-11/12, NOTE-09/11); `DenseValEventF1Callback` disabled ([NOTE-20260608-01](../notes/2026-06-08/NOTE-20260608-01.md)) |
| A2  | **Match tolerance**                      | 20 ms default (`tolerance_sec=0.02`) — keep or sweep?                              | **decided** — keep 20 ms for v1 comparisons                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| A3  | **Confidence threshold**                 | 0.5 default — sweep on best checkpoint?                                            | **decided** — **always** val-sweep POST per checkpoint; Gaussian dense ~**0.35** (EXP-07/12); binary ~0.20 (EXP-08-01); never report default 0.05 alone                                                                                                                                                                                                                                                                                                                                              |
| A4  | **Min onset gap (post)**                 | 50 ms default — matches inference + `event_onset_f1_mingap`                        | **decided** — implemented in metrics; dense/event report both paths; **AR primary eval off** (`eval-min-gap`) — optional secondary only |
| A5  | **Train vs eval matching**               | Ordered (legacy) vs Hungarian L1 in training loss (`assign_onset_pairs_l1`)        | **decided** — Hungarian L1 in `losses.py` (EXP-08)                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| A6  | **Dense baseline metric parity**         | Same event F1 on extracted peaks vs frame F1 — document both when comparing tracks | **decided** — checkpoint on `val_dense_event_onset_f1`; frame F1 diagnostic; report via `eval_dense_onset.py`                                                                                                                                                                                                                                                                                                                                                                                        |

---

## B. Pre-processing (input to core model)

| #   | Decision                         | Options / notes                                                            | Status                                                            |
| --- | -------------------------------- | -------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| B1  | **Frontend for event model v1**  | Raw Conv1D vs cached mel vs cached MERT (`preprocess.py` + model frontend) | **decided** — EXP-20260606-07: MERT > mel >> conv1d on tide smoke |
| B2  | **Cache vs on-the-fly features** | MERT/mel `.npy` cache (fast) vs STFT in Keras graph (e2e)                  | **open** — AR: tide cache OK for gates; wire `final_data` MERT per `final-data-mert` before `gate-val-vs-dense` |
| B3  | **Audio I/O**                    | 44.1 kHz mono, peak norm, 300 s cap — keep?                                | **decided** — matches rest of repo                                |
| B4  | **Augmentation**                 | `apply_audio_augment` off for initial ablations?                           | **open** — recommend off until baseline works                     |

---

## C. Core model (middle)

### Dense / K-query event track

| #   | Decision               | Options / notes                                                                             | Status                                       |
| --- | ---------------------- | ------------------------------------------------------------------------------------------- | -------------------------------------------- |
| C1  | **Output formulation (scoreboard)** | K query slots vs dense frames vs **AR tokens** | **open** — **dense** is current val baseline (0.686, EXP-20260610-03); K-query plateau ~30%; AR **`gate-tide-overfit` passed** on tide (EXP-20260627-04); val TBD |
| C2  | **`num_queries` K**    | 1024 vs tied to `n_max_onsets` — enforce `K >= max steps`                                   | **decided** — **2048** in `onset_event_audio_baseline.json` (align with `max_steps_per_chart`) |
| C3  | **Time head**          | Learnable deltas + uniform grid (normal); GT refs only when `pipeline_check_shortcuts=true` | **decided** — event track only |
| C4  | **Encoder capacity**   | Current U-Net + 2 decoder layers — scale up only after pre ablation                         | **deferred** — dense/event |
| C5  | **Loss weights**       | `lambda_cls`, `lambda_time` (tide overfit used 20 for time)                                 | **open** for full val train — event track |

### AR onset — slug registry

Locked **2026-06** in [AR_ONSET_DESIGN.md §11](AR_ONSET_DESIGN.md#11-decision-registry). Use `` `slug` `` in EXP/NOTE text (not `AR1` numbering).

**Architecture & data**

| Slug              | Topic                         | Status      | Locked choice                                |
| ----------------- | ----------------------------- | ----------- | -------------------------------------------- |
| `package`         | Code layout                   | **decided** | `src/stepcovnet/onset_ar/`                   |
| `alignment`       | Decoder step ↔ audio memory   | **decided** | pointer+residual                             |
| `tokens`          | Time tokenization             | **decided** | `delta_bucketed`                             |
| `patch-size`      | MERT frames per encoder token | **decided** | P=8 (80 ms)                                  |
| `encoder-hop`     | PRE feature grid              | **decided** | 10 ms (`HOP_COEFF`)                          |
| `mert-finetune`   | MERT weights                  | **decided** | frozen for `gate-tide-overfit`               |
| `mert-input-norm` | Per-song MERT z-score (AR)    | **decided** | **raw** — reject norm (EXP-20260630-03)      |
| `delta-buckets`   | Long-gap vocab edges          | **open**    | histogram before full `final_data` scale-up    |
| `final-data-mert` | Nested MERT cache             | **decided** | after tide gates (**both passed** EXP-20260627-04, EXP-20260630-01) |

**Training & eval**

| Slug                       | Topic                | Status      | Locked choice               |
| -------------------------- | -------------------- | ----------- | --------------------------- |
| `train-checkpoint`         | Val model selection  | **decided** | decoded event F1            |
| `train-scheduled-sampling` | Exposure bias        | **decided** | ramp p → ~0.5; **off** until `gate-tide-overfit` **(passed EXP-20260627-04)** — enable for `gate-ar-decode` |
| `train-aux-time-loss`      | λ_time on \|t̂−t\|    | **decided** | ramp **0→1.0** over **100 ep** on tide (`lambda_time_ramp_epochs`) |
| `train-aux-residual-loss`  | λ_residual MSE        | **decided** | **5.0** on tide overfit (EXP-20260627-04) |
| `eval-min-gap`             | 50 ms POST before F1 | **decided** | off for primary metric      |
| `dense-baseline`           | Scoreboard vs dense  | **decided** | dense until AR beats val F1 |

**v1 stack:** `onset_ar/` · pointer+residual · `delta_bucketed` · P=8 · frozen MERT · decoded F1 checkpoint · scheduled sampling ramp (post-tide) · eval min-gap off.

### AR experiment gates (in order)

| Slug                    | Pass criterion                                                                 |
| ----------------------- | ------------------------------------------------------------------------------ |
| `gate-tide-overfit`     | Teacher forcing; scheduled sampling off; pointer+residual F1 ≈ 1.0 on tide — **PASS** (EXP-20260627-04) |
| `gate-ar-decode`        | Free-run ordered **634/634** @ 20 ms vs `target_times` on tide — **PASS** (EXP-20260630-01, scratch iter175) |
| `gate-10song-smoke`     | Batches build on `training_index_10songs.json`; loss ↓; no all-EOS collapse — **PASS** (EXP-20260630-02) |
| `gate-val-vs-dense`     | Micro event F1 @ swept threshold vs dense baseline on `final_data` val         |

Full protocol: [AR_ONSET_DESIGN.md §10](AR_ONSET_DESIGN.md#10-experiment-protocol).

---

## D. Post-processing (raw outputs → final list)

| #   | Decision              | Options / notes                                            | Status                                          |
| --- | --------------------- | ---------------------------------------------------------- | ----------------------------------------------- |
| D1  | **Order of ops**      | conf threshold → min-gap → Hungarian (metrics mingap path) | **decided**                                     |
| D2  | **Min-gap tie-break** | Keep earlier time (current) vs higher confidence           | **decided** — earlier time (matches dense path) |
| D3  | **Extra NMS / dedup** | Needed beyond min-gap for chart clusters?                  | **open** — measure on val                       |
| D4  | **Count derivation**  | From filtered confidences only — no count head             | **decided**                                     |

---

## E. Training protocol

| #   | Decision                | Options / notes                                                      | Status                                                             |
| --- | ----------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------------ |
| E1  | **First serious run**   | Tide single-song overfit smoke, no shortcuts, all frontends          | **decided** — `configs/overfit_tide/`, `run_overfit_tide_suite.py` |
| E2  | **Epochs / LR**         | 300 ep cap overfit, Adam 5e-3 / 2e-3 normal                          | **decided** for tide smoke                                         |
| E3  | **Overfit gate**        | Real overfit = normal training path; shortcuts = pipeline check only | **decided**                                                        |
| E4  | **WSL GPU**             | All training/eval on WSL venv                                        | **decided**                                                        |
| E5  | **What to log per run** | loss, `event_onset_f1`, `event_onset_f1_mingap`, TP/FP/FN both paths | **decided** — metrics in trainer                                   |

---

## F. Comparison / paper direction

| #   | Decision                        | Options / notes                                               | Status                                           |
| --- | ------------------------------- | ------------------------------------------------------------- | ------------------------------------------------ |
| F1  | **Fair feature ablation table** | Same event head + metric; swap pre only (A–D in planning doc) | **partial** — tide suite (EXP-07); val scale TBD |
| F2  | **Success bar on val**          | Target F1 before mel-in-graph / seq2seq — TBD                 | **open**                                         |
| F3  | **Ship path** (`ship-path`)     | Dense MERT baseline vs AR times vs K-query event list for downstream generator | **open** — AR `dense-baseline`: keep dense scoreboard until `gate-val-vs-dense` |

---

## G. Dataset prep (`final_data`)

| #   | Decision                         | Options / notes                                              | Status                                                                 |
| --- | -------------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------- |
| G1  | **Prep output layout**           | Nested `{bundle}/{id}/` + multi-chart JSON                 | **decided** — [DATASET_PREP_PIPELINE.md](DATASET_PREP_PIPELINE.md) §1  |
| G2  | **Training loader (P9)**         | `chart_index` per row; `.chart.json` primary                 | **decided** — `training_loader.py`, `pairing.list_training_samples`    |
| G3  | **Train/val split (P8)**         | `training_index.json` + `stratified_song_v1`                   | **decided** — `build_training_index.py`; song-level split per bundle |
| G4  | **Step cap**                     | 2048 steps per chart at export and load                      | **decided** — all 1942 local rows pass cap (EXP-20260622-01)           |
| G5  | **Legacy `.txt` during migration** | Fallback `chart_index=0` for `data/v2`                     | **decided** — `final_data` uses `.chart.json`; `data/v2` until retired |

---

## Suggested order of work

### Dataset prep

1. ~~**P8 — `training_index.json` + train/val split**~~ — done (`stratified_song_v1`, EXP-20260623-02)
2. ~~**Training manifest hookup**~~ — dense + event `--training_index_path` (EXP-20260624-01/02)
3. **First full `final_data` GPU run** — dense MERT (or mel) with `--training_index_path=data/final_data/training_index.json`; then `eval_dense_onset.py` + threshold sweep

### Onset research

1. ~~**A5 — Hungarian train loss**~~ — done → [EXP-20260606-08](EXPERIMENT_LOG.md#experiment-index)
2. ~~**Debug conv1d 0% F1**~~ — root cause in [NOTE-20260606-13](../notes/2026-06-06/NOTE-20260606-13.md)
3. ~~**Compare EXP-08 vs EXP-07**~~ — Hungarian train: conv1d 0%→27%; all frontends ~27–29% ([EXP-20260606-08](EXPERIMENT_LOG.md#experiment-index))
4. ~~**100 ep tide suite**~~ — no overfit → EXP-09
5. ~~**Threshold / loss / arch ablations**~~ — none break plateau → EXP-10
6. ~~**Tide bisection (diagnose + half-cheat)**~~ — formulation ceiling, not bug → EXP-11
7. **Full `final_data` dense val** — primary baseline on new dataset (unblocks F1/F3/`gate-val-vs-dense`)
8. **Dense MERT tide overfit** — formulation control experiment (`data/v2`)
9. ~~**AR onset — `gate-10song-smoke`**~~ — **PASS** (EXP-20260630-02). **Next:** `final-data-mert` → **`gate-val-vs-dense`** ([AR_ONSET_DESIGN.md §10.6](AR_ONSET_DESIGN.md#106-gate-ar-decode-notes-2026-06-28--2026-06-30))
10. Multi-song event val on `final_data` — after dense baseline or explicit waive

Update this file when a row moves to **decided**; link the deciding `EXP-…` or `NOTE-…`.
