# Pipeline architecture — two-tier PyTorch pipeline

**Purpose:** North-star mental model for StepCOVNet raw-audio-to-StepMania chart generation. Implementation, tests, generation presets, `resources/architecture.svg`, and the paper align to this pure-PyTorch two-tier decomposition (**Tier 1 Shared Perception → Tier 2 Per-Difficulty Choreography [Stage 1 Placement → Stage 2A Note-Kind Planner → Stage 2B Arrow Selection → Verifier & Pack Export] → METRICS → Training feedback**).

**Related:** [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) · [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md) · [PAPER_LEDGER.md](PAPER_LEDGER.md) · [PAPER_OUTLINE.md](PAPER_OUTLINE.md) · [ONSET_METRICS.md](ONSET_METRICS.md) · [DATASET_PREP_PIPELINE.md](DATASET_PREP_PIPELINE.md) · [resources/architecture.svg](../../resources/architecture.svg) · archived [DECISIONS_CHECKLIST.md](archive/DECISIONS_CHECKLIST.md) · archived [AR_ONSET_DESIGN.md](archive/AR_ONSET_DESIGN.md)

**Origin:** First structured in [NOTE-20260606-10](notes/2026-06-06/NOTE-20260606-10.md) and evolved from classic two-stage DDR/ITG modeling (`donahue2017ddc`, `omalley2025ddcl`, `omalley2026itgpt`) into the current two-tier multi-stage architecture with bidirectional note-kind planning, Klein-4 symmetry, causal motif retrieval, meta-stacking, and Best-of-8 reference-free musicality verification.

---

## End-to-end flow

```mermaid
flowchart LR
  A["01 Raw Audio\n(MP3/OGG/FLAC/WAV)"] --> B["02 Beat & Lattice Sync\n(Beat This! + lattice)"]
  B -->|"Audio + Beats"| C["03 Feature Stack\n(48 frames/beat: Tri-SSL + Flux + Stems + Grid)"]
  C -->|"Shared 48-frame/beat features"| S1["04 Stage 1: Step Placement\n(UNet-DeltaNet · Axial2D · Conformer)"]
  C -->|"Shared features"| S2A["05 Stage 2A: Note-Kind Planner\n(Bi-Conformer soft priors)"]
  C -->|"Shared features"| S2B["06 Stage 2B: Arrow Selection\n(ITGPT · DeltaNet · GLA · DDCL + GRU MetaStacker)"]
  S1 -->|"Step Times + Sustain"| S2A
  S2A -->|"Note-Kind Priors (Tap · Jump · Hold)"| S2B
  S2B -->|"N Candidate Charts"| V["07 Verifier & Export\n(Best-of-N rerank -> .sm song folder)"]
  A -.->|"Audio · Beats · Art bypass"| V
```

ASCII summary:

```text
Tier 1 — Shared Per-Song Perception (runs once per song, reused zero-copy across all difficulties):
  [01 Raw Audio]     MP3 / OGG / FLAC / WAV stereo audio + embedded cover art
  [02 Beat Sync]     Beat This! neural tracker + octave-folded tempo lattice + drum-attack snapping
  [03 Feature Stack] 48 frames/beat: Tri-SSL (OMAR-RQ, MuQ, MERT) + 44.1 kHz spectral transients
                     + HT Demucs 4-stem / 3-band drums + beat/downbeat phase

Tier 2 — Per-Difficulty Choreography & Pack Export (runs per difficulty: Beginner -> Challenge):
  [04 Stage 1]       Step Placement: 48-slot/beat step timing + hold-sustain (HoldAct) ensemble
  [05 Stage 2A]      Note-Kind Planner: full-song bidirectional Bi-Conformer (RoPE) soft priors
                     (Tap / Jump / Hold odds pooled into Stage 2B; Viterbi used in offline eval)
  [06 Stage 2B]      Arrow Selection: Klein-4 (V4) pad-equivariant ensemble + Causal GRU MetaStacker
                     + causal Motif v3 + drum local similarity + hard legality mask -> N candidate takes
  [07 Verifier]      Reference-free Best-of-N musicality reranking + merges all difficulties with
                     bypassed Audio, Beats & Art into 1 playable StepMania / ITGmania .sm song folder
```

---

## Release presets (single source of truth: `configs/generation/`)

| Preset | Manifest | Choreography models | Decode / Verifier | Stage composition & lineage |
| ------ | -------- | ------------------- | ----------------- | --------------------------- |
| **`champion`** | [`configs/generation/champion.json`](../../configs/generation/champion.json) | **18 choreography models** | **`Best-of-8`** | `8` Stage 1 (`UNet-DeltaNet`, `Axial2D`, `Conformer`) + `1` Stage 2A (`Bi-Conformer` MuQ + stems48 + s1grid) + `8` Stage 2B (`ITGPT`, `DeltaNet`, `GLA`, `DDCL`) + `1` Causal GRU `MetaStacker` |
| **`fast`** | [`configs/generation/fast.json`](../../configs/generation/fast.json) | **3 choreography models** | **`Single take`** (`N=1`) | Pairs **ensemble-distilled Stage 1 & 2B** (Champion's shared `kdv10` Stage 1 + 5-corpus `mv2` KD `k4_itgpt` `cross4` Stage 2B) + **solo Stage 2A planner** (`MuQ`-only `Bi-Conformer`, unshared) with no `MetaStacker` |

---

## Stage definitions

### Tier 1 (PRE) — corpus preparation, beat grids, and shared features

**Inputs:** Raw StepMania `.sm`/`.ssc` packs (`data/raw_data/`, `data/raw_literature/`, `data/raw_literature_exp/`) for training; user audio files (`.mp3`, `.wav`, `.ogg`, `.flac`) for inference.
**Outputs:** Prepared `{bundle}/{id}/{id}.chart.json` + audio, split manifests (`training_index*.json`), neural beat grids, and cached 48-frame/beat features.

| Sub-stage | Role | Implementation |
| --------- | ---- | -------------- |
| **Raw pack ingestion** | Pure-Python MSD/SSC/SM parse, slug normalization, timing conversion, hold validation, stratified manifests | `src/stepcovnet/dataset_prep/` (`simfile_parser.py`, `training_index.py`, `training_loader.py`) |
| **Beat & lattice sync** | Pure-PyTorch `Beat This!` (`foscarin2024beatthis`) with octave-folded lattice regularization, Beat-0 preservation, per-section attack snapping, bar-phase alignment, and offline `librosa` fallback | `src/stepcovnet/beat_tracking/beat_this/model.py`, `src/stepcovnet/beat_tracking/` |
| **Shared 48-frame/beat feature stack** | Cached Tri-SSL (`OMAR-RQ`, `MuQ`, `MERT-v1-330M`), `44.1 kHz` spectral transients (`spectral48`), `HT Demucs` 4-stem + 3-band drum stems (`stems48`), and beat/downbeat phase | `src/stepcovnet/ssl/`, `src/stepcovnet/slot48/`, `scripts/extract_mert_features.py`, `scripts/extract_beat_this_features.py`, `scripts/extract_stems48_features.py` |

**Ablation rule:** When comparing PRE feature sets or beat trackers (`oracle` vs `beat_this_raw` vs `beat_this_reg` vs `beat_this_full` vs `librosa`), keep downstream MODEL heads, POST decoding, and METRICS fixed.

---

### Tier 2 (MODEL + POST) — multi-stage choreography, verification, and export

| Stage | Architecture families | Inputs & outputs | Implementation |
| ----- | --------------------- | ---------------- | -------------- |
| **Stage 1: Step Placement** | **UNet-DeltaNet**, **Axial2D**, **Conformer** (plus frozen paper baselines **ITGPT**, **DDCL**, **DDC**) | Shared 48-slot/beat features + target difficulty density → 48-slot step timing logits + hold-sustain (`HoldAct`) priors, with disallowed-slot folding & intro rescues | `src/stepcovnet/stage1/`, `src/stepcovnet/baselines/` |
| **Stage 2A: Note-Kind Planner** | Full-song bidirectional **Bi-Conformer (RoPE)** (`8.3M` Champion stems48 / `8.2M` Fast MuQ-only) | Placed step times + MuQ + 44.1 kHz stem context → continuous bidirectional soft note-kind posteriors/log-odds (`Tap`, `Jump`, `Hold`) fused into Stage 2B live (`viterbi_decode_note_kinds` used for offline standalone eval) | `src/stepcovnet/stage2/kind_planner/`, `src/stepcovnet/generator/kind_planner_runtime.py` |
| **Stage 2B: Arrow Selection** | Exact Klein-4 ($V_4$) equivariant **ITGPT**, **DeltaNet**, **GLA**, **DDCL** + 5-fold **Causal GRU MetaStacker** | Step-aligned audio + causal hold state + causal Klein-4 Motif v3 + drum-stem local similarity + Stage 1/2A priors → hard legality-masked 256-class decoding (MBR beam + kind-preserving top-$p$) sampling `N` candidate takes | `src/stepcovnet/stage2/`, `src/stepcovnet/stacking/` |
| **Verifier & Pack Export** | Reference-free **Best-of-N Musicality Verifier** (`N=8` Champion, `N=1` Fast) | Ranks `N` candidates on rhythm, flow, variety, and pad legality (`0` violations/collisions) and bundles all difficulties with bypassed `Audio · Beats · Art` into one playable `.sm` song folder | `src/stepcovnet/musicality/`, `src/stepcovnet/generator/best_of_n_rerank.py`, `src/stepcovnet/generator/` |

**Ablation rule:** POST decoding / verifier sweeps run **without retraining** on saved `.pt` checkpoints.

---

### METRICS — evaluation, grounding, and playability

**Canonical reference:** [ONSET_METRICS.md](ONSET_METRICS.md)

| Metric family | Track(s) | Implementation | Role |
| ------------- | -------- | -------------- | ---- |
| **`M-slot48`** | Stage 1 placement | `src/stepcovnet/slot48/eval.py`, `src/stepcovnet/stage1/evaluation/` | Primary beat-grid placement (`F1@0.5`, `F1_max`) + error slice breakdown |
| **`M-ddc-20ms`** | Frozen `DDC` baseline | `src/stepcovnet/core/peak_pick.py` | Hamming peak-pick ±20 ms `F-score_c` and micro `F-score_m` |
| **`M-event-20ms`** | Decoded Stage 1 & raw-audio E2E | `src/stepcovnet/onset_events/matching.py`, `src/stepcovnet/onset_events/metrics.py` | Continuous-time ±20 ms bipartite event F1 (`evF1`) independent of `.sm` beat grid |
| **`M-grounding`** | Stage 1 & Stage 2 | `src/stepcovnet/stage1/evaluation/`, `src/stepcovnet/stage2/evaluation/` | Audio sensitivity under distribution-preserving permutation (`shuffle`) vs silence (`zeros`) |
| **Selection & E2E Musicality** | Stage 2A, Stage 2B, Verifier | `src/stepcovnet/stage2/evaluation/`, `src/stepcovnet/musicality/`, `src/stepcovnet/e2e_eval/` | OOF NLL, Top-1, Note-Kind Acc, `HoldAcc`, 11-guardrail E2E composite, 5-dim reference-free musicality, `0` hold/collision violations |

**Core rule:** Never mix incompatible metrics (`M-slot48` vs `M-ddc-20ms` vs `M-event-20ms`) in a single comparison table without matching POST and units.

---

### Training feedback

All active models train in **pure PyTorch** (zero TensorFlow/Keras dependencies, enforced by `tests/no_tensorflow_guard_test.py`) using shared utilities in `src/stepcovnet/runtime/` (CUDA / TPU XLA / MPS / CPU, `bf16`/AMP, TF32, cosine/plateau LR schedulers, EMA weights, `torch.compile`, and TensorBoard `SummaryWriter`).

| Trainer module | CLI script | Checkpoint criteria |
| -------------- | ---------- | ------------------- |
| `src/stepcovnet/stage1/trainers/` | `scripts/train_itgpt_placement.py` | `best_slot_f1.pt` / `best.pt` (`val_slot_f1_at_05` / `loss/val`) |
| `src/stepcovnet/stage2/kind_planner/` | `scripts/train_kind_planner.py` | `best_ema.pt` (note-kind / hold-span val F1 & NLL) |
| `src/stepcovnet/stage2/trainers.py` | `scripts/train_selection.py` | `best_ema.pt` / `best_acc.pt` (`val/nll` & `val/top1_acc`) |
| `src/stepcovnet/stacking/` | `scripts/train_selection_meta_stacker.py` | 5-fold song-CV OOF NLL |
| `src/stepcovnet/baselines/ddcl/trainers.py` | `scripts/train_ddcl_placement.py` | `best_slot_f1.pt` (`val_slot_f1_at_05`) |
| `src/stepcovnet/baselines/ddc/trainers.py` | `scripts/train_ddc_placement.py` | Best validation loss |

---

## Repo mapping (current modules & CLIs)

| Stage | Module(s) | Key scripts |
| ----- | --------- | ----------- |
| **PRE (packs & manifests)** | `src/stepcovnet/dataset_prep/` | `scripts/preprocess_dataset.py`, `scripts/build_training_index.py` |
| **PRE (beats & features)** | `src/stepcovnet/beat_tracking/`, `src/stepcovnet/ssl/`, `src/stepcovnet/slot48/` | `scripts/extract_mert_features.py`, `scripts/extract_beat_this_features.py`, `scripts/extract_stems48_features.py` |
| **Stage 1 (Placement)** | `src/stepcovnet/stage1/`, `src/stepcovnet/baselines/` | `scripts/train_itgpt_placement.py`, `scripts/eval_itgpt_placement.py`, `scripts/cache_stage1_teacher_probs.py` |
| **Stage 2A (Note-Kind Planner)** | `src/stepcovnet/stage2/kind_planner/`, `src/stepcovnet/generator/kind_planner_runtime.py` | `scripts/train_kind_planner.py` |
| **Stage 2B (Selection & Stacking)** | `src/stepcovnet/stage2/`, `src/stepcovnet/stacking/` | `scripts/train_selection.py`, `scripts/eval_selection.py`, `scripts/train_selection_meta_stacker.py`, `scripts/cache_selection_teacher_logits.py` |
| **Verifier, Presets & Export** | `src/stepcovnet/musicality/`, `src/stepcovnet/generator/`, `src/stepcovnet/desktop/` | `scripts/generate.py`, `scripts/generate_ui.py`, `scripts/promote_champion.py`, `scripts/sync_generation_models.py` |
| **METRICS & E2E Audits** | `src/stepcovnet/e2e_eval/`, `src/stepcovnet/onset_events/` | `scripts/eval_e2e_charts.py`, `scripts/eval_raw_audio_onset.py`, `scripts/itgpt_scoreboard.py` |

---

## Ablation matrix & paper alignment

Tag each `EXP-…` entry with the stage under test (`pre`, `model`, `post`, `metric`, `train`) and never co-vary two stages in a single controlled comparison unless testing a combined recipe against a locked baseline.

When writing methods or results, report same-split comparisons separately from published split citations (see [PAPER_LEDGER.md](PAPER_LEDGER.md)), report `M-grounding` (`shuffle` and `zeros` deltas) alongside accuracy/F1, and promote verified claims into [PAPER_LEDGER.md](PAPER_LEDGER.md), [paper.bib](paper.bib), and [PAPER_OUTLINE.md](PAPER_OUTLINE.md) via [research-session-workflow skill](../../.agents/skills/research-session-workflow/SKILL.md). Cross-repo parity across `configs/generation/{champion,fast}.json`, `resources/architecture.svg`, `README.md`, `configs/README.md`, and this document is enforced mechanically in `tests/docs_integrity_test.py` and `web/tests/architecture_svg.test.ts`.
