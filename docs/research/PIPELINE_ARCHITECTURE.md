# Pipeline architecture — two-stage PyTorch pipeline

**Purpose:** North-star mental model for StepCOVNet audio-to-StepMania chart generation. Implementation, tests, ablations, and the paper align to this pure-PyTorch two-stage pipeline decomposition (**PRE → MODEL [Stage 1 Placement → Stage 2 Selection] → POST → METRICS → Training feedback**).

**Related:** [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) · [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md) · [PAPER_LEDGER.md](PAPER_LEDGER.md) · [PAPER_OUTLINE.md](PAPER_OUTLINE.md) · [ONSET_METRICS.md](ONSET_METRICS.md) · [DATASET_PREP_PIPELINE.md](DATASET_PREP_PIPELINE.md) · archived [DECISIONS_CHECKLIST.md](archive/DECISIONS_CHECKLIST.md) · archived [AR_ONSET_DESIGN.md](archive/AR_ONSET_DESIGN.md)

**Origin:** First structured in [NOTE-20260606-10](notes/NOTE-20260606-10.md) and evolved into the current two-stage DDR/ITG architecture (`donahue2017ddc`, `omalley2025ddcl`, `omalley2026itgpt`).

---

## End-to-end flow

```mermaid
flowchart LR
  A[Audio + Simfile] --> PRE
  subgraph PRE["PRE — data & features"]
    P1[dataset_prep: .sm/.ssc -> .chart.json + training_index]
    P2[Beat tracking: Beat This! lattice-reg / librosa]
    P3[SSL & spectral features: MERT / Beat This! / mel]
    P1 --> P2 --> P3
  end
  PRE --> S1
  subgraph S1["MODEL Stage 1 — Step Placement"]
    M1[ITGPT Transformer / DDCL ConvLSTM / DDC C-LSTM]
  end
  S1 -->|"slot probs / salience -> step times"| S2
  subgraph S2["MODEL Stage 2 — Step Selection"]
    M2[256-class ITGPT / DDCL / DDC-LSTM + causal hold state]
  end
  S2 --> POST
  subgraph POST["POST — decoding & export"]
    D1[Threshold / top-K / peak-pick placement]
    D2[Nucleus/greedy decoding + hold-state validity]
    D3[.sm / 5-difficulty pack / cover art export]
    D1 --> D2 --> D3
  end
  POST --> METRICS
  subgraph METRICS["METRICS — evaluation & grounding"]
    E1[M-slot48 / M-ddc-20ms / M-event-20ms]
    E2[M-grounding: shuffle & zeros + null baselines]
    E3[Selection Top-1 / HoldAcc / FR violations]
    E1 --> E2 --> E3
  end
  METRICS --> FEEDBACK["PyTorch Training Feedback\n(AMP, EMA, cosine LR, TensorBoard)"]
  FEEDBACK -.-> S1
  FEEDBACK -.-> S2
```

ASCII summary:

```text
audio (+ oracle simfile during training prep)
  → [PRE]      dataset_prep pure-Python parser → .chart.json + training_index*.json;
               Beat This! (+ librosa offline fallback) beat grid; cached MERT / mel / beat activations
  → [STAGE 1]  beat-aligned 48-slot/beat (ITGPT, DDCL) or 10 ms frame (DDC) placement probs
  → [STAGE 2]  step-aligned 256-class arrow/hold-state sequence prediction (ITGPT, DDCL, DDC-LSTM)
  → [POST]     placement threshold/top-K/peak-pick → valid 4-panel decode → playable .sm folder
  → [METRICS]  M-slot48 / M-ddc-20ms / M-event-20ms + M-grounding + Selection Top-1 / HoldAcc / viol
  → [FEEDBACK] pure-PyTorch loss & validation metrics update Stage 1 and Stage 2 weights
```

---

## Stage definitions

### PRE — corpus preparation, beat grids, and features

**Inputs:** Raw StepMania `.sm`/`.ssc` packs (`data/raw_data/`, `data/raw_literature/`, `data/raw_literature_exp/`) for training; user audio files (`.mp3`, `.wav`, `.ogg`, `.flac`) for inference.  
**Outputs:** Prepared `{bundle}/{id}/{id}.chart.json` + audio, split manifests (`training_index*.json`), neural/spectral beat grids, and cached frame features.

| Sub-stage | Role | Implementation |
| --------- | ---- | -------------- |
| **Raw pack ingestion** | Pure-Python MSD/SSC/SM parse, slug normalization, timing conversion, hold validation, stratified manifests | `src/stepcovnet/dataset_prep/` (`simfile_parser.py`, `training_index.py`, `training_loader.py`) |
| **Beat grid extraction** | 50 Hz neural `Beat This!` (`foscarin2024beatthis`) with octave-folded lattice regularization, Beat-0 preservation, per-section attack snapping, bar-phase alignment, and offline `librosa` fallback | `src/stepcovnet/beat_this_model.py`, `src/stepcovnet/beat_tracking.py` |
| **Feature extraction** | Cached multi-layer `MERT-v1-330M` embeddings (e.g. layers `(2, 6, 10, 16)`), `Beat This!` 50 Hz activations, and log-mel spectrograms | `src/stepcovnet/ssl_features.py`, `scripts/extract_mert_features.py`, `scripts/extract_beat_this_features.py` |

**Ablation rule:** When comparing PRE feature sets (scratch log-mel vs single-layer MERT vs multi-layer MERT + beat activations) or beat trackers (`oracle` vs `beat_this_raw` vs `beat_this_reg` vs `beat_this_full` vs `librosa`), keep downstream MODEL heads, POST decoding, and METRICS fixed.

---

### MODEL — two-stage chart generation

| Stage | Architecture families | Input representation | Raw model outputs |
| ----- | --------------------- | -------------------- | ----------------- |
| **Stage 1: Step Placement** | **ITGPT** hierarchical Transformer (`src/stepcovnet/itgpt/`), **DDCL** ConvLSTM (`src/stepcovnet/ddcl/`), **DDC** C-LSTM (`src/stepcovnet/ddc/`) | Beat-aligned 48-slot MERT/mel + optional density/beat-aux conditioning (`ITGPT`/`DDCL`), or 10 ms frame features (`DDC`) | 48-slot per-beat step logits (+ optional hold-start / hold-end event heads), or frame salience probabilities |
| **Stage 2: Step Selection** | **ITGPT** Transformer, **DDCL** ConvLSTM, **DDC** LSTM + causal motif/MERT-accent cues (`src/stepcovnet/selection/`) | Step-aligned pre/post onset MERT windows, step deltas, difficulty/meter, and causal 4-panel hold-state + prev-motif context | Per-step 256-class quaternary (`0`–`3` across 4 columns) logits (+ optional note-kind aux heads) |
| **Legacy baselines** | Dense frame onset BiLSTM/CNN/TCN & standalone arrow LSTM (`src/stepcovnet/core/`) | 10 ms mel/MERT frames & timing deltas | Per-frame onset probabilities / arrow column codes |

**Swappable:** Feature frontend (`MERT` layer mix vs log-mel), Stage-1 backbone (`DDC` / `DDCL` / `ITGPT`), loss terms (soft-Dice, `fine_subdiv` Dice, beat-aux, R-Drop, silence negatives), Stage-2 causal context window and motif retrieval heads.

---

### POST — decoding and StepMania export

| Path | Decoding / post-processing | Notes |
| ---- | -------------------------- | ----- |
| **Stage-1 beat-slot (`ITGPT` / `DDCL`)** | Fixed threshold (`0.5` or swept `F1_max`), density-matched top-K, clamped top-K, or LOSO subdivision thresholds → continuous step timestamps | See `src/stepcovnet/itgpt/evaluation.py`, `src/stepcovnet/ddcl/evaluation.py` |
| **Stage-1 frame (`DDC`)** | Hamming smoothing over 10 ms salience + local maxima peak picking | See `src/stepcovnet/ddc/peak_pick.py` |
| **Stage-2 selection** | Temperature-calibrated nucleus sampling (`top_p`) or greedy argmax with repetition penalty and causal 4-panel hold-state legality enforcement | See `src/stepcovnet/selection/hold_state.py`, `src/stepcovnet/selection/playability.py` |
| **Inference packaging** | Combines beat grid + Stage 1 + Stage 2 into `.sm` / `.txt` or full playable folders with cover art & 5-difficulty packs | See `src/stepcovnet/generator.py`, `scripts/generate.py`, `scripts/generate_ui.py` |

**Ablation rule:** POST sweeps (`--diagnose_decoding`, threshold/temperature sweeps) run **without retraining** on saved `.pt` checkpoints.

---

### METRICS — evaluation, grounding, and playability

**Canonical reference:** [ONSET_METRICS.md](ONSET_METRICS.md)

| Metric family | Track(s) | Implementation | Role |
| ------------- | -------- | -------------- | ---- |
| **`M-slot48`** | `ITGPT`, `DDCL` placement | `src/stepcovnet/slot48_eval.py`, `ddcl/evaluation.py`, `itgpt/evaluation.py` | Primary beat-grid placement (`F1@0.5`, `F1_max`) + error slice breakdown |
| **`M-ddc-20ms`** | `DDC` placement | `src/stepcovnet/ddc/peak_pick.py` | Hamming peak-pick ±20 ms `F-score_c` and micro `F-score_m` |
| **`M-event-20ms`** | Decoded Stage 1, raw-audio e2e, dense baseline | `src/stepcovnet/onset_events/matching.py`, `metrics.py` | Continuous-time ±20 ms bipartite event F1 (`evF1`) independent of `.sm` beat grid |
| **`M-grounding`** | Stage 1 & Stage 2 | `slot48_eval.py`, `itgpt/evaluation.py`, `selection/evaluation.py` | Audio sensitivity under distribution-preserving permutation (`shuffle`) vs silence (`zeros`) + `onset_null_baseline.py` |
| **Selection metrics** | `DDC` / `DDCL` / `ITGPT` selection | `src/stepcovnet/selection/evaluation.py`, `selection/playability.py` | Loss, PPL, Top-1 / Top-2 accuracy, `HoldAcc`, free-run hold violations & doublesteps |
| **`timing_match`** | Legacy overfit / ordered diagnostic | `src/stepcovnet/timing_match.py` | Strict index-aligned ±20 ms match rate |

**Core rule:** Never mix incompatible metrics (`M-slot48` vs `M-ddc-20ms` vs `M-event-20ms`) in a single comparison table without matching POST and units.

---

### Training feedback

All active models train in **pure PyTorch** (zero TensorFlow/Keras dependencies, enforced by `tests/no_tensorflow_guard_test.py`) using shared utilities in `src/stepcovnet/runtime.py` (CUDA / TPU XLA / MPS / CPU, `bf16`/AMP, TF32, cosine/plateau LR schedulers, EMA weights, `torch.compile`, and TensorBoard `SummaryWriter`).

| Trainer module | CLI script | Checkpoint criteria |
| -------------- | ---------- | ------------------- |
| `src/stepcovnet/itgpt/trainers.py` | `scripts/train_itgpt_placement.py` | `best_slot_f1.pt` / `best.pt` (`val_slot_f1_at_05` / `loss/val`) |
| `src/stepcovnet/ddcl/trainers.py` | `scripts/train_ddcl_placement.py` | `best_slot_f1.pt` (`val_slot_f1_at_05`) |
| `src/stepcovnet/ddc/trainers.py` | `scripts/train_ddc_placement.py` | Best validation loss |
| `src/stepcovnet/selection/trainers.py` | `scripts/train_selection.py` | `best_acc.pt` (`val/top1_acc`) |
| `src/stepcovnet/core/trainers.py`, `src/stepcovnet/trainers.py` | `scripts/train_onset.py`, `scripts/train_arrow.py` | Legacy dense onset & arrow baselines |

---

## Repo mapping (current modules & CLIs)

| Stage | Module(s) | Key scripts |
| ----- | --------- | ----------- |
| **PRE (packs & manifests)** | `src/stepcovnet/dataset_prep/*`, `src/stepcovnet/pairing.py` | `scripts/preprocess_dataset.py`, `scripts/build_training_index.py`, `scripts/build_training_index_standard.py`, `scripts/build_training_index_subset.py` |
| **PRE (beats & features)** | `src/stepcovnet/beat_this_model.py`, `beat_tracking.py`, `ssl_features.py`, `mel_onset.py` | `scripts/extract_mert_features.py`, `scripts/extract_beat_this_features.py` |
| **MODEL Stage 1** | `src/stepcovnet/itgpt/*`, `src/stepcovnet/ddcl/*`, `src/stepcovnet/ddc/*` | `scripts/train_itgpt_placement.py`, `scripts/train_ddcl_placement.py`, `scripts/train_ddc_placement.py` |
| **MODEL Stage 2** | `src/stepcovnet/selection/*` | `scripts/train_selection.py` |
| **MODEL Legacy** | `src/stepcovnet/core/*`, `src/stepcovnet/models.py`, `losses.py`, `datasets.py` | `scripts/train_onset.py`, `scripts/train_arrow.py` |
| **POST (inference)** | `src/stepcovnet/generator.py`, `core/generator.py`, `selection/hold_state.py`, `selection/playability.py` | `scripts/generate.py`, `scripts/generate_ui.py` |
| **METRICS & Scoreboards** | `src/stepcovnet/slot48_eval.py`, `timing_match.py`, `onset_events/*`, `onset_null_baseline.py`, `metrics.py`, `itgpt/scoreboard.py` | `scripts/eval_itgpt_placement.py`, `scripts/eval_raw_audio_onset.py`, `scripts/eval_ddcl_placement.py`, `scripts/eval_ddc_placement.py`, `scripts/eval_selection.py`, `scripts/eval_selection_ensemble.py`, `scripts/eval_dense_onset.py`, `scripts/itgpt_scoreboard.py`, `scripts/selection_scoreboard.py` |

---

## Ablation matrix (research protocol)

Tag each `EXP-…` entry with the stage under test:

| Tag | Question example |
| --- | ---------------- |
| `pre` | Scratch log-mel vs single-layer MERT vs multi-layer `(2,6,10,16)` MERT; `BeatThis` vs `librosa` beat tracking |
| `model` | `DDC` vs `DDCL` vs `ITGPT`; density conditioning; beat-aux / hold-event heads; causal motif retrieval |
| `post` | Fixed 0.5 vs density top-K decoding; selection temperature / repetition penalty; beat-snapping tolerance |
| `metric` | `M-slot48` vs `M-event-20ms` calibration; `M-grounding` shuffle/zeros drops; playability violation audits |
| `train` | Cosine LR + EMA + SpecAugment + soft-Dice / `fine_subdiv` Dice + R-Drop + joint All-PAD data scaling |

**Do not co-vary two stages** in a single controlled comparison unless testing a combined recipe against a locked baseline.

---

## Paper alignment

When writing methods or results:

1. Describe the pipeline through **PRE → Stage 1 Placement → Stage 2 Selection → POST → METRICS**.
2. Report same-split comparisons separately from published split citations (Dataset A `D-frax-orig` seed 42, Dataset B `D-frax-exp`, and joint All-PAD transfer sets — see [PAPER_LEDGER.md](PAPER_LEDGER.md)).
3. Report **`M-grounding`** (`shuffle` and `zeros` deltas) alongside accuracy/F1 so scores cannot hide audio-blind priors.

Promote verified claims into [PAPER_LEDGER.md](PAPER_LEDGER.md), [paper.bib](paper.bib), and [PAPER_OUTLINE.md](PAPER_OUTLINE.md) via [research-session-workflow skill](../../.agents/skills/research-session-workflow/SKILL.md). Running experiment history stays in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

---

## Open design questions

Active technical questions tracked in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) and [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md) (retired Keras K-query / AR onset questions are archived in [archive/DECISIONS_CHECKLIST.md](archive/DECISIONS_CHECKLIST.md) and [archive/AR_ONSET_DESIGN.md](archive/AR_ONSET_DESIGN.md)):

| Question | Current status |
| -------- | -------------- |
| End-to-end raw-audio placement vs oracle `.sm` beat grids | **Active** — lattice-regularized `BeatThis` + attack snapping surpasses oracle grids on Dataset A (`eval_raw_audio_onset.py`) |
| Subdivision-selective loss calibration (`fine_subdiv` Dice, silence negatives, hold-event calibration) under All-PAD scaling | **Active** — balancing Dataset A transfer vs multi-pack `94v` / `49v` / `ITL` performance |
| Cross-family Stage-2 ensembling (`DDC-LSTM` + `DDCL` + `ITGPT`) + causal motif / Klein-4 symmetry augmentation vs single-model distillation | **Active** — evaluating calibrated free-run playability (`0` hold violations, minimal doublesteps) on real-world packs |
| End-to-end playable chart quality across diverse tempo-varying & multi-pack audio in `scripts/generate.py` | **Active** — multi-pack human/automatic playability audits on exported `.sm` charts |
