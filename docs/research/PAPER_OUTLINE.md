# StepCOVNet — Paper Outline (Draft)

**Status:** Active full-pipeline paper draft outline backed by verified claims `C1`–`C29` in [PAPER_LEDGER.md](PAPER_LEDGER.md). Lab logs stay in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) and [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md).

**Citations and claim tracking:** [PAPER_LEDGER.md](PAPER_LEDGER.md) · [paper.bib](paper.bib). Every citation key below has a matching BibTeX entry in `paper.bib` and a ledger row in `PAPER_LEDGER.md`.

**Architecture reference:** [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) — PRE → MODEL → POST → METRICS → training feedback.

---

## Working title

**Representation Over Architecture — and How to Tell If Your Chart Generator Listens to the Music: Beat-Aligned SSL Step Placement, Audio-Grounded Step Selection, and Raw-Audio Robustness for DDR/ITG**

---

## Abstract (draft)

Automatic step-chart generation for four-panel rhythm games (DDR/ITG) decomposes into beat-aligned step placement and four-panel step selection (`donahue2017ddc`, `omalley2025ddcl`, `omalley2026itgpt`). Yet three fundamental questions remain unmeasured: (1) how much of a model's score actually depends on audio versus symbolic, beat-grid, or difficulty priors, (2) whether architectural scaling or pretrained music representations and supervision signals drive real gains across both stages, and (3) how well beat-grid placement and selection survive real-world raw audio and diverse multi-pack choreography. On **Stage 1 (placement)**, we introduce an architecture-agnostic **audio-grounding diagnostic** (`M-grounding`) pairing distribution-preserving permutation (`shuffle`) and silence (`zeros`) with decoded ±20 ms bipartite event skill (`M-event-20ms`), showing in a controlled **2×2 factorization** on Original Fraxtil (`D-frax-orig`, 81/9 train/val songs, 45 val charts) that replacing scratch log-mel with beat-aligned `MERT-v1-330M` embeddings (`li2024mert`) lifts DDCL by **+7.07 pp** (`0.6804 → 0.7511` F1@0.5) and ITGPT by **+4.15 pp** (`0.7104 → 0.7519`, max-F1 **0.7633**). Adding multi-layer MERT `(2, 6, 10, 16)`, chart density conditioning, downbeat-preserving SpecAugment (`park2019specaugment`), `ItgptBeatAuxHead + dice + pw`, and R-Drop (`liang2021rdrop`) lifts from-scratch Dataset A ITGPT-MERT to **0.7797** peak (**0.8009** `evF1`); scaling across `48 → 197 → 294 → 1,713` non-Fraxtil charts reaches **0.8649** on frozen `48v` and transfers via **subdivision-selective `fine_subdiv` soft-Dice** to **0.7904** F1@0.5 / **0.8130** `evF1` (`7,549` errors, `+8.00 pp` over log-mel ITGPT), while **Pure-Pad `AllPAD` (`94v`)** with hold-head calibration (`Arm 1`) achieves **`0.7995` F1@0.50 exact** (**`0.8096` `PAD 49v`**, **`0.8027` `ITL`**, **`0.7124` `Intro`**, `0/0` silence FPs). On raw audio without oracle `.sm` beat grids, pure-PyTorch `BeatThis` (`foscarin2024beatthis`) plus octave-folded lattice regularization, Beat-0 preservation + per-section attack snapping, and downbeat bar-phase alignment reaches `0.9254` `BeatF1@70ms` and **surpasses oracle `.sm` beat grids across all models (`0.8204` Arm K `101.0%` at `100.5%` density; `0.8196` zero-shot `1,713t` `102.2%`)**. On **Stage 2 (256-class step selection)**, `M-grounding` proves paper-faithful ITGPT (`13.11M`, RVQ `zeghidour2021soundstream` + ProphetNet `qi2020prophetnet`) is audio-blind on 81 songs (`shuffle +0.10 pp Top-1 / +0.09 pp HoldAcc`), whereas DDCL grounds holds (`−8.79 pp`). Explicit causal 4-panel hold-state input, pre/post onset MERT attack-sustain, and leak-free gated step-aligned fusion cure ITGPT blindness (`HoldAcc 0.4013`, `shuffle HoldAcc −8.19 pp`, `0` free-run violations) and push DDCL-MERT to `0.5607 / 0.5823`. Finally, adding **causal phrase-MERT Motif v2 retrieval (Klein-4 symmetry, top-5 prev-aligned reranking, prev-2 lock)** + **6-d MERT-native accent cues** across all three Joint All-PAD families (`920–925t/94v`) lifts single models to **`0.6520` `94v` / `0.6690` `45v` (`DDCL-XL` `D7`, `0.9781` Loss)**, **`0.6458` (`DDC-512u` `C5v2`, `+9.6 pp`, zero raw audio encoder)**, and **`0.6239` (`ITGPT-Large` `I3`, `+10.06 pp`)**, pushes 3-family Motif-native ensembles to **`0.9318` Loss / `2.539` PPL / `0.6610` Top-1 (`94v`)**, **`0.6502` (`PAD 49v`)**, & **`0.6760` (`Fraxtil 45v`)** (`0` FR violations, `93.7–95.9%` human-matched motif self-consistency at `T=0.90`), and delivers **`18/18` valid 5-pack end-to-end `.sm` charts** (`0` hold/hand viol, `8/9` `0.0` ds). Scaling further via an **ITG2 `-9 ms` sync-normalized `5×` pad corpus (`D-padexp`: `1,859` songs / `6,468` charts, `0` val/OOD overlap)** unlocks 24-ch HT Demucs `.stems48` (`rouard2023htdemucs`) and Tri-SSL (`OMAR-RQ` `alonso2025omarrq` + `MuQ` `zhu2025muq` + `MERT`), pushing 4-architecture Stage-1 (`UNet-DeltaNet` `yang2025gateddeltanet`, `Conformer` `gulati2020conformer`, `Axial2D`, `BiGLA-Conformer` `yang2024gla`) to **`0.8594` solo / `0.8650` 5-fold OOF F1** (`0` `meter` leakage). On Stage 2, exact Klein-4 4-family scaling (`DeltaNet`, `GLA`, `ITGPT`, `DDCL-Attn2`) with `.eval()` Pass-1 scheduled sampling, 8-bucket hold-duration (`hdur_only`), an architecture-specific PolyLoss split (`leng2022polyloss`), Round-2 `KDv13` Fresh+KD hybrid distillation, and a Klein-4 Roll (`4...3`) head drives Causal GRU MetaStacker OOF NLL to **`0.7341` (`pruned10m`) / `0.7346` (`top8_kdv13`, 2m Roll `BCE 0.3424`)**. Under a strict **11-guardrail E2E protocol (`M-e2e-11g`)** with ID-only decode recalibration and CUDA superbatch coalescing (`-32.4%` Stage-2 latency), the Roll-enabled **`top8_kdv13` champion clears `11/11` guardrails across `AllPAD 94v+2` (`0.9134`, `HoldF1 0.3639`, `oracle_onsets HoldF1 0.5000`, `0.82 s/ch`) and two strictly untouched Blind OOD packs (`fraxtil_s_cute_charts 0.9111 / HoldF1 0.3800`, `sweet_arrows_and_hella_steps_vol_3 0.9149 / XO 1.19× / Candle 0.52×`; non-roll `7m` `0.9139 / 0.9109 / 0.9152`)**.

---

## 1. Introduction

- **Problem (`C1`):** StepMania / DDR / ITG chart generation decomposes into **step placement** (when notes occur) and **step selection** (which arrows/holds occur; `donahue2017ddc`). Placement errors cascade directly into unplayable or off-beat charts.
- **Hidden failure modes in onset placement (`C8`, `C9`, `C15`, `C16`):**
  1. High `M-slot48` F1 on a beat-aligned grid does **not** guarantee audio grounding: a model conditioning on beat position, BPM, and chart meter can score >0.72 F1 while ignoring `beat_audio` almost completely (`EXP-20261119-01`).
  2. Naive ordered `timing_match` collapses near zero on real placement models even at strong ±20 ms timing precision because any single `FP` or `FN` shifts all subsequent indices (`EXP-20261118-01`), while fractional-beat BPM gimmicks (`tsunamix_iii/isis`) can collapse `M-slot48` (`0.3274`) even when continuous-time ±20 ms `evF1` doubles (`0.6564`; `EXP-20261127-06`).
  3. Standard beat-grid benchmarks assume oracle `.sm` beat grids unavailable on raw user audio; unaligned automatic beat trackers suffer severe ±20 ms timing collapse (`0.0369` raw `librosa`, `0.5804` raw `BeatThis`).
- **Hidden failure modes in Stage-2 step selection (`C17`–`C20`):**
  1. High autoregressive teacher-forced accuracy can hide an audio-blind step-selection Transformer (`ITGPT`: `+0.10 pp Top-1 / +0.09 pp HoldAcc` under audio shuffle), while unaligned free-run generation produces hundreds of invalid hold state transitions (`277–383` violations).
  2. Real-world `challenge` & stamina packs (`itl_online_2026`, `40.2%` of all `94v` errors) fail disproportionately on medium/wide beat-gap (`0.26–1.01`) hold starts and jumps (`36.8%` non-single error mass), while `69.0%` of `single->single` misses already rank GT at `#2`.
- **Contributions (`C8`–`C29`):**
  1. **Reproducible Dataset A baseline suite (`T-repro`, `T-sel-repro`):** Paper-faithful reimplementations of DDC (`donahue2017ddc`), DDCL (`omalley2025ddcl`), and ITGPT (`omalley2026itgpt`) across both Stage-1 placement and Stage-2 selection on a documented song-grouped split (`D-frax-orig`, seed 42), separating published-split citations from same-split comparisons (`C5`).
  2. **Audio-grounding & transfer-ratio protocol (`M-grounding`, `C9`):** Distribution-preserving beat/step permutation (`shuffle`) vs silence (`zeros`) paired with decoded ±20 ms bipartite skill (`M-event-20ms`) and train→val audio transfer ratios.
  3. **Dataset A 2×2 factorization & zero-param Stage-1 champion recipe (`T-frax-2x2`, `C10`, `C13`):** Isolating audio representation (scratch log-mel vs beat-aligned `MERT-v1-330M`, `li2024mert`) from placement architecture (DDCL vs ITGPT), then demonstrating cumulative gains from multi-layer MERT `(2, 6, 10, 16)`, density conditioning, downbeat-preserving SpecAugment (`park2019specaugment`), `beat_aux + dice + pw` loss synergy, and R-Drop (`liang2021rdrop`) while falsifying 14 extra-parameter architectural hypotheses (`EXP-20261127-03`).
  4. **Multi-pack scaling & subdivision-selective `fine_subdiv` soft-Dice transfer (`T-ladder-scale`, `T-transfer-scaling`, `C11`, `C14`):** 4-point scaling (`48 → 197 → 294 → 1,713` charts, `48v 0.86493`), zero-shot transfer beating in-domain Fraxtil MERT mean (`0.77870` / `0.80337` `evF1`), and `fine_subdiv` soft-Dice transfer shattering **`0.790`** from a single checkpoint (`Arm K`: **`0.79043` / `0.81303` `evF1` / `7,549` errors / `shuffle −0.1466`**, 2-seed verified `0.78882 / 0.81134`).
  5. **Per-song error audit & real-world raw-audio beat tracking (`T-error-audit`, `T-raw-audio-beats`, `C15`, `C16`):** Identifying the `tsunamix_iii/isis` fractional-BPM artifact (`8/9` songs at `0.8193`) and demonstrating an end-to-end pure-PyTorch `BeatThis` (`foscarin2024beatthis`) + octave-folded global/piecewise lattice-regularized + per-section attack-snapped + downbeat bar-phase-aligned pipeline reaching `0.9254` `BeatF1@70ms` and **surpassing oracle `.sm` beat grids (`0.8204` Arm K `101.0%` at `100.5%` density, `0.8196` zero-shot `1,713t` `102.2%`, `0.8193` Arm C `101.4%`)** directly from raw audio.
  6. **Causal hold-state & audio-grounded Stage-2 step selection (`T-sel-ablations`, `C17`, `C18`):** Eliminating `100%` of unconstrained free-run violations (`277–617 → 0`), lifting DDCL-MERT to `0.5607 / 0.5823` (`−13.33 pp` hold grounding), and curing ITGPT audio blindness via leak-free gated step-aligned MERT fusion + T5 cross-attn bias + factored 4-panel step input (`HoldAcc 0.4013`, `shuffle HoldAcc +0.09 → −8.19 pp`).
  7. **Real-World Joint All-PAD (`925t/94v`) scaling, `94v` error audit, & non-motif 3-family ensembles (`T-sel-scaling`, `T-sel-error-audit`, `C19`, `C20`):** Joint training (`D-allpad`) beats single-dataset fine-tuning (`DDCL-MERT-Large-AllPAD 0.5714` `45v` zero FT, `ctx128` + weighted `note_kind_aux 0.4169` `94v` HoldAcc vs unweighted ablation, `AllPAD_3fam_8m_d3` **`0.5760 / 0.5980 / 1.1495`** `94v` / `0` FR viol / `ds=0.000041`, and **9/9** valid multi-pack `.sm` charts).
  8. **Stage-2 causal phrase-MERT Motif Retrieval (`v1`/`v2`), MERT-Accent, & 3-Family Motif-Native Ensembles (`T-sel-motif-3fam`, `C21`, `C22`):** Strictly causal `84`-d Motif v2 (`top-5` prev-aligned reranking, full Klein-4 symmetry, `prev-2` lock, `lag ∈ [2, 4)` fallback) + 6-d MERT-native norm/attack/sustain cues + `aux_head_skip` lifts **all 3 families** (`DDCL-XL` `D7`: `0.9781 / 0.6520` `94v` / `0.8909 / 0.6690` `45v`; zero-raw-audio `DDC-512u` `C5v2`: `1.0024 / 0.6458`, `+9.6 pp`; `ITGPT-Large` `I3`: `1.0474 / 0.6239`, `+10.06 pp`), pushing 3-family Motif ensembles to **`0.9318` Loss / `0.6610` `94v` / `0.6502` `49v` / `0.6760` `45v`** and human-matched `T=0.90` motif self-consistency (`93.7–95.9%`).
  9. **Pure-Pad Stage-1 `AllPAD` (`Arm 1 = 0.7995`) & Shared-MERT 5-Pack `18/18` E2E Pipeline (`T-allpad-e2e`, `C23`):** Calibrated hold-event `Arm 1` (`0.7995` `94v`, `0.8096` `49v`, `0.7124` `Intro`, `0` silence FPs) paired with `D7-XL` solo and `Ens4-3Fam` inside shared-1×-MERT `scripts/generate.py` delivers **`18/18` valid StepMania `.sm` charts** across all 5 dance packs (`0` hold/hand viol, `8/9` `0.0` ds).
  10. **ITG2 `-9 ms` Sync Discovery & OOD-Disjoint `5×` Pad Expansion (`T-padexp-sync`, `C24`):** Auditing `39` clean dance-pad packs (`1,498` train songs / `5,548` charts; `0` val/OOD overlap) exposes a bimodal `9 ms` sync convention (`27/39` ITG2 `-9 ms` vs `12/39` Null); `+0.009 s` alignment converges `GT - BT_peak` from `-16.81 → -9.48 ms` (within `0.09 ms` of `AllPAD val -9.39 ms`) across `1,859` combined songs / `6,468` charts (`115.64 GB` verified finite 6-modality cache).
  11. **Stage-1 `5×` Multi-Backbone Scaling (`Tri-SSL` + `.stems48` + `8m` Lock) & Conditioning Audit (`T-padexp-s1`, `C25`):** `5×` scale unlocks HT Demucs `.stems48` (`rouard2023htdemucs`, `+16..34 bps` all 3 splits), lifts solo Stage-1 to **`0.85941`** (`s1_unet_deltanet_kdv10`), locks a 4-arch `8m` ensemble at **5-fold OOF `BCE 0.017299 / F1@0.45 0.86501`** with decoupled `onset_hold_weights`, and proves `0` `meter` leakage across all `8/8` checkpoints (`NOTE-20261212-01`).
  12. **Stage-2 Klein-4 4-Family Scaling, `KDv13` Fresh+KD MetaStacker, & Klein-4 Roll (`4...3`) Head (`T-k4-s2-kdv13`, `C26`, `C27`):** Exact Klein-4 `DeltaNet`/`GLA`/`ITGPT`/`DDCL-Attn2` scaling with `.eval()` Pass-1 SS, `hdur_only`, and the `polyloss_eps` split (`leng2022polyloss`) cuts OOF NLL `-680.5 bps` (`0.736167` fresh `7m`) and via `KDv13` hybrid distillation reaches **`0.734081` (`pruned10m`) / `0.734629` (`top8_kdv13`)** (`k4_deltanet_kdv13 0.7748` solo) plus calibrated 2m Klein-4 Roll (`BCE 0.3424 / ROC-AUC 0.7202`).
  13. **11-Guardrail E2E Framework, Dual-Pack Blind OOD Generalization, CUDA Coalescing, & Versioned Presets (`T-e2e-ood`, `C28`, `C29`):** Strictly ID-only decode recalibration sweeps **`11/11` guardrails across `AllPAD 94v+2` and untouched Blind OOD `Cute` + `Sweet3`** (`top8_kdv13`: `0.9134 / 0.9111 / 0.9149`, `HoldF1 0.3639 / 0.3800 / 0.2602`, `oracle_onsets HoldF1 0.5000`; `7m`: `0.9139 / 0.9109 / 0.9152`), while CUDA superbatch coalescing eliminates graph thrashing (`-32.4%` `Sweet3` Stage-2 latency) and versioned presets package one-command CLI/UI generation.

---

## 2. Related work

All keys verified in [PAPER_LEDGER.md](PAPER_LEDGER.md) and [paper.bib](paper.bib):

- **DDR/ITG chart generation (`C1`, `C2`):** Placement-then-selection with 10 ms C-LSTM (`donahue2017ddc`), beat-aligned 48-slot ConvLSTM (`omalley2025ddcl`), hierarchical full-song Transformer (`omalley2026itgpt`), and beat-aligned sequence generation (`yi2023goct`). Adjacent rhythm-game work: `halina2021taikonation`, `lin2018generationmania`, `tsujino2018ddg`, `okeeffe2003dancingmonkeys`.
- **Stage-2 sequence & codec components:** Residual vector quantization (`zeghidour2021soundstream`) and future n-gram multi-step prediction (`qi2020prophetnet`) used in ITGPT step selection (`omalley2026itgpt`).
- **Musical onset detection, SSL representations, source separation, and beat tracking:** Classical spectral onset detection (`bello2005onset`), BLSTM (`eyben2010blstm`), CNN on multi-scale 80-band log-mel spectrograms (`schluter2014onset`, `hamel2012multiscale`), non-causal rhythm-game BPM estimation (`vandewetering2016bpm`), neural beat/downbeat tracking without DBN postprocessing (`foscarin2024beatthis`), Hybrid Transformer Demucs 4-stem source separation (`rouard2023htdemucs`), and self-supervised music foundation models: `MERT` (`li2024mert`), `MuQ` (`zhu2025muq`), and `OMAR-RQ` (`alonso2025omarrq`).
- **Modern sequence backbones, regularization, and loss signals:** Convolution-augmented Transformers (`gulati2020conformer`), Gated Linear Attention (`yang2024gla`), Gated Delta Networks (`yang2025gateddeltanet`), SpecAugment (`park2019specaugment`), R-Drop dropout consistency (`liang2021rdrop`), and PolyLoss polynomial cross-entropy (`leng2022polyloss`).
- **Set prediction and autoregressive timing (diagnostic contrast, `C3`):** Distinguish literature AR (**arrows given known times**) from continuous-time AR (`onset_ar`) and DETR-style K-query slots (`carion2020detr`). Brief note in Methods/Discussion on why beat-grid 48-slot placement outperforms K-query ceilings (~31% oracle) and avoids absolute-index pointer collapse (`EXP-20260804-05`).

---

## 3. Methods

### 3.1 Datasets and splits (`C4`, `C5`)

- **`D-frax-orig` (Dataset A — Original Fraxtil, `donahue2017ddc`):** 90 songs / 450 standard charts across 3 packs (*Tsunamix III*, *Fraxtil's Arrow Arrangements*, *Fraxtil's Beast Beats*); song-grouped `stratified_song_v1` (seed 42) → **81 / 9** train/val songs (**405 / 45** charts, **17,523** val beats, **17,868** val GT steps).
- **`D-frax-exp` (Dataset B — Expanded Fraxtil, `omalley2026itgpt`):** 222 exported songs / 722 standard charts (201/21 split; Vol. 4 unavailable) — reported separately, never mixed into Dataset A tables.
- **`D-final` (StepCOVNet multi-pack corpus):** *ITL Online 2026*, *Mizuki's Simfiles*, and *Vocaloid Project Pad Pack 4th*. Full valid corpus (`10` negative-BPM Vocaloid songs excluded): **1,109** songs, **1,713 / 176** train/val charts (**61,347** full-val beats, **134,327** full-val GT steps; `60.08 GB` float32 multi-layer MERT cache loaded via bounded LRU lazy caching). Frozen-val 4-point scaling ladder evaluated on the exact same **48 val charts** (**40** songs, **17,057** beats, **37,617** GT steps, `0` song overlap with all 4 train rungs): `48t`, `197t`, `294t`, and `1,713t`.
- **`D-allpad` (StepCOVNet Joint All-PAD Stage-2 corpus):** Merging pure 2-foot PAD packs from `D-final` (*ITL Online 2026* + *Vocaloid Project Pad Pack 4th*, excluding 4K keyboard `mizuki_s_simfiles`, `edit` charts, and the `10` neg-BPM songs) with `D-frax-orig` via `SelectionDatasetConfig.extra_sources`: **362 / 38** train/val songs, **925 / 94** standard charts, **405,629 / 42,053** steps (`PAD 49v`: `49` charts / `24,185` steps; `Fraxtil 45v`: `45` charts / `17,868` steps; E2E `AllPAD 94v+2` adds 2 repaired songs → `40` songs / `104` charts).
- **`D-padexp` (`5×` Sync-Normalized Pad Expansion, `EXP-20261209-05`):** `39` clean, train-only community dance-pad packs (`1,498` songs / `5,548` charts: `984` Beginner, `1,013` Easy, `1,009` Medium, `1,068` Hard, `1,474` Challenge; `0` ID, title, or SHA-256 overlap with `AllPAD 94v+2` or Blind OOD) merged with `D-allpad` train (`361 / 920`) → **`1,859` combined train songs / `6,468` train charts** (`115.64 GB` finite 6-modality cache: `spectral48`, `stems48`, `beat_this_act`, `omar_rq`, `muq`, `mert_l2_6_10_16`). All `27/39` ITG2 `-9 ms` packs (`1,202` songs) are shifted `+0.009 s` to match Null sync (`-9.48 ms` vs `AllPAD val -9.39 ms`).
- **Strictly Untouched Dual-Pack Blind OOD (`D-ood-cute`, `D-ood-sweet3`):** *Fraxtil's Cute Charts* (`18` songs / `90` standard charts across all 5 difficulties) and *Sweet Arrows and Hella Steps Vol. 3* (`27` songs / `32` high-difficulty ITG charts: `27` Challenge, `4` Hard, `1` Medium). Never used for training, hyperparameter search, or model selection — evaluated read-only after ID lock.

### 3.2 Beat-aligned 48-slot placement, MERT frontends, and champion training recipe

- **Beat-grid formulation (`omalley2025ddcl`, `omalley2026itgpt`):** Each integer beat is quantized into 48 sub-beat slots (covering 16ths, 24ths/triplets, 32nds, and micro-divisions). Oracle decoding of ground-truth slot centers via `#OFFSET`/`#BPMS` achieves **0.999972** ±20 ms `timing_match` (`EXP-20261010-01`).
- **Scratch log-mel baselines:**
  - *DDCL (`omalley2025ddcl`):* 32 frames/beat × 80-band 3-channel multi-scale log-mel (`schluter2014onset`, `hamel2012multiscale`), 16-beat causal/anti-causal `ConvLSTM2D` windows (`memlen=15`) fused with per-beat `[meter, bpm]`, dense `[512, 256]`, focal BCE.
  - *ITGPT (`omalley2026itgpt`):* Full-song beat tensor padded to multiples of 64; `ItgptBeatCNNEncoder` maps `(32, 80, 3) → (24, d_model)` into 5 hierarchical intra-chunk attention levels (`1/4/16/32/64` beats), gated frame/beat compression, 8-layer global Transformer (`d_model=256`, `n_heads=8`) conditioned on scalar `diff_tok` + `bpm_tok`, residual depthwise `ConvHead`, and grid-weighted BCE.
- **Beat-aligned MERT frontends (`li2024mert`):** Precomputed 100 Hz float32 hidden states of `m-a-p/MERT-v1-330M` (dim `1024`), resampled per beat and shared zero-copy across difficulties of the same song:
  - *Controlled 2×2 swap:* single layer-6 MERT (`DDCL-MERT` 16 frames/beat, `ITGPT-MERT` 24 frames/beat matching `CNN_FRAMES_OUT = 24`).
  - *Multi-layer MERT `(2, 6, 10, 16)`:* per-layer normalized mean of layers `(2, 6, 10, 16)` (guided by SUPERB-style learnable layer weights in `EXP-20261125-07`), keeping identical `(T, 1024)` disk/RAM/parameter footprint while unlocking 5.5× higher triplet (`24th`) recall (`EXP-20261125-03/10`).
- **Zero-extra-inference-parameter champion recipe (`C13`):**
  1. *Optimization:* Warmup + Cosine LR decay + EMA (`0.995`) + per-block `torch.compile(dynamic=True)` in PyTorch (`bf16` on L4, 3.5× faster than Keras with full parity, `EXP-20261126-05/06`).
  2. *Cross-pack density conditioning (`difficulty_source="density"`):* Replaces pack-specific integer `#METER` with chart average step density (`steps/beat`), lifting both in-domain F1 and cross-pack zero-shot transfer (`EXP-20261126-14/15`).
  3. *Downbeat-preserving SpecAugment (`park2019specaugment`, `keep0`):* 4 MERT time/feature masks (`p=0.15`) that never mask beat frame `0` (preserving downbeat alignment; `EXP-20261126-15/16`).
  4. *Loss + auxiliary + silence-negative synergy:* `ItgptBeatAuxHead` (per-beat activity + count auxiliary supervision, dropped at inference) + masked soft-Dice (`0.05` global from scratch; **subdivision-selective `fine_subdiv` soft-Dice** on `16th_off` + `24th` slots with Laplace `smooth=1.0` and zero-target gating during transfer fine-tuning to keep sparse `<=8` charts calibrated while boosting fine-subdivision recall) + positive class weighting (`bce_pos_weight`: `1.25–1.35` from scratch, `0.92–1.00` during transfer fine-tuning for exact `τ=0.50` calibration) + bidirectional Bernoulli R-Drop (`liang2021rdrop`, `rdrop_kl_weight=2.0`) + optional `silence_negative_prob` (zeroing audio and slot targets on full charts or 4–32 beat spans while retaining `difficulty` and `bpm` conditioning to suppress silent-audio hallucinations; `EXP-20261127-01/02/05/11`, `EXP-20261128-01/03`).
- **End-to-end raw-audio beat tracking (`foscarin2024beatthis`, `C16`):** Self-contained pure-PyTorch implementation of Beat This! (`stepcovnet.beat_tracking.beat_this.model`, loading CPJKU `final0.ckpt` `strict=True`, plus 3-point parabolic sub-frame peak refinement), octave-folded global/piecewise lattice regularization (`2.5 s` initial progressive span + anti-phantom-sublattice guard + integer-BPM lock), Beat-0 `[-5 ms, 0)` preservation + per-section zero-lag attack snapping, and ITGPT downbeat bar-phase alignment (`index % 4 == 0`) feeding directly into MERT beat alignment, slot decoding, and downbeat-anchored `.sm` export (`#OFFSET`, `#BPMS`).
- **`5×` Multi-Backbone Stage-1 Architecture & Tri-SSL + `.stems48` Expansion (`C25`):** At `48` frames/beat, we fuse `OMAR-RQ` (`alonso2025omarrq`) + `MuQ` (`zhu2025muq`) or `MERT` + `MuQ` with 32-ch `spectral48` transients and optional 24-ch HT Demucs 4-stem `.stems48` (`rouard2023htdemucs`) across four distinct backbones — `Stage1UNetDeltaNet` (`yang2025gateddeltanet`), `Stage1Conformer` (`gulati2020conformer`), `Stage1Axial2D`, and `Stage1BiGLAConformer` (`yang2024gla`) — distilled via active-slot bias-calibrated `stage1_kd_teacher_v10` and ensembled with separate `onset_weights` and `onset_hold_weights` so onset and hold-start discrimination do not trade off (`EXP-20261210-02`).

### 3.3 Evaluation and audio-grounding protocol (`M-slot48`, `M-event-20ms`, `M-grounding`)

- **`M-slot48`:** Pooled micro F1 at τ=0.5 and threshold-swept `max-F1`, reported beside the beat-shuffled GT null floor (`M-null`: `0.3971` Dataset A; `0.6007` `D-final` ladder val).
- **`M-event-20ms`:** Decode occupied slots (τ=0.5) to onset times in seconds and score bipartite Hungarian ±20 ms (plus ±50 ms for raw-audio beat tracking) F1 and headroom-normalized skill `(F1 − F1_null) / (1 − F1_null)` over the strongest audio-blind null (`ioi_shuffle`, `regular_grid`, `uniform_duration`).
- **`M-grounding` (`--diagnose_grounding`):** Score identical checkpoints under three `beat_audio` conditions while keeping metadata and positional embeddings intact: `none`, `shuffle` (beat/step permutation within each chart), and `zeros`. Report `slot_f1_drop_shuffle`, `event_skill_drop_shuffle`, `1 − IoU`, train→val audio transfer (`val_drop_shuffle / train_drop_shuffle`) for Stage 1, and `top1_drop_shuffle` / `hold_acc_drop_shuffle` for Stage 2.
- **`M-sel-acc` & Stage-2 Playability (`eval_selection.py` / `eval_selection_ensemble.py`):** Teacher-forced 256-class accuracy (`micro` & `macro` `Loss`, `PPL`, `Top-1/2/3/5`, `StepAcc`, `Single`, `HoldAcc` [`Start` / `End`], `JumpAcc`), unconstrained vs. causal-masked (`hold_state.valid_action_mask`) free-run validity & arrow/note-kind distribution match (`dist`, `kind`), and 2-foot DDR/ITG playability metrics (`doublestep`, `footswitch`, `crossover`, `candle`, `hand`, `completed/unterminated/nested/unmatched holds`).
- **`M-e2e-11g` (11-Guardrail Composite E2E Benchmark & 3-Mode Attribution, `scripts/eval_e2e_charts.py`):** Evaluates full raw-audio `e2e`, `oracle_grid`, and `oracle_onsets` modes alongside a silence-grounding check (`Silence n_pred = 0`), combining `evF1@20ms`, `matched_note_kind_acc`, `HoldF1`, `JumpF1`, `density_cal`, and `Style` under 11 strict pass/fail guardrails (`Viol=0`, `SMCol=0`, `Mono=1.000`, `crossover <= max(0.08, 1.45×GT)`, `candle <= max(0.015, 2.0×GT)`, `max_same_panel_streak`, `doublestep`, `fast_jack`, `density_ratio`, `panel_entropy`, `Silence=0`).
- **`M-roll` (`scripts/eval_selection_ensemble.py --roll_head_only`):** Evaluates sustain-conditioned Klein-4 Roll (`4...3`) vs Hold (`2...3`) discrimination (`BCE`, `PR-AUC`, `ROC-AUC`, `@0.50` F1 & predicted roll rate vs `7.81%` GT on `AllPAD 94v` `296 / 3,791` sustains).

### 3.4 Stage-2 step selection architectures, causal hold-state modeling, and marginal note-kind supervision (`C17`–`C20`)

- **Three baseline families (`donahue2017ddc`, `omalley2025ddcl`, `omalley2026itgpt`):** (1) *DDC LSTM* (`0.24M`–`1.92M`): audio-free autoregressive LSTM conditioned on previous 256-class action + beat timing & difficulty; (2) *DDCL ConvLSTM* (`2.61M`): causal/anti-causal branched `ConvLSTM2D` over step-centered `±8` beat-aligned log-mel windows + previous-step LSTM; (3) *ITGPT Selection* (`13.11M` ref): full-song hierarchical decoder (`ctx=500`) fusing causal self-attention, 4-codebook `512`-entry cosine RVQ (`zeghidour2021soundstream`) log-mel cross-attention, dual FiLM, and ProphetNet 4-step lookahead (`qi2020prophetnet`).
- **StepCOVNet upgrades (`EXP-20261129-02`–`10`):**
  1. *Causal 4-panel hold-state input (`use_hold_state_input`):* Feeds the explicit `{-1, 0, +1}^4` previous active-hold vector at each step (strictly stripped from bidirectional audio encoders to prevent future hold leakage, unit-tested at `1e-6`), pairing naturally with `valid_action_mask` at inference.
  2. *Pre/post onset MERT (`L2+6+10+16`) & leak-free aligned fusion:* Splits audio context symmetrically around each step onset (`ddcl_mert` `±8` steps; `ITGPT-MERT-Aligned` with `0.1`-init `aligned_audio_gate`, T5 cross-attention bias, symmetric/causal encoder isolation, and factored 17-dim `bag_of_arrows` step embedding).
  3. *Wave-2 conditioning & 5-way marginal `note_kind_aux`:* Continuous `panel_recency`, `ddcl_future_rhythm`, `density`, `beat_phase`, `panel_aux_loss_weight=0.15`, plus an exhaustive 5-way marginal CE head (`single_tap`, `jump_or_hand`, `hold_start`, `hold_end`, `empty`) derived directly from `logsumexp(log_softmax(logits))` with optional mild rare-kind weights (`[1.0, 1.5, 1.5, 1.0, 1.0]`).
  4. *End-to-end throughput & boot engineering:* Native Colab `torch_tpu` (`16.4×–17.1×` Transformer speedup on `V5E1`), preserving `float16` audio dtype across CPU gather and H2D transfers (`_match_audio_dtype` autocast guard), per-mirror `SelectionChart._aux_cache` + `include_step_audio=False` for `ddc_lstm` (`2.87×` DDCL `T4` speedup to `27.0 s/ep`; `3.5–10.5 s/ep` on `L4`), and POSIX zero-copy `np.load(..., mmap_mode="r")` + ext4 `float16` mirror (`~10×` local WSL RTX 2080 speedup).
  5. *Causal phrase-MERT Motif Retrieval (`v1`/`v2`), MERT-Accent, & `aux_head_skip` (`C21`, `C22`):* `src/stepcovnet/stage2/motif.py` queries strictly earlier phrase-MERT segments (`t' < t`, `lag ≥ 4` beats, bit-exact between vectorized training and incremental free-run); Motif v2 (`84`-d) upgrades single-best argmax (`40`-d) with top-5 causal `prev_step` reranking, all four Klein-4 `V_4 = {id, LR, DU, rot180}` equivariant transforms, `prev-2` lock flags, and `lag ∈ [2, 4)` half-bar fallback, paired with 6 song-relative MERT-native norm/attack/sustain accent scalars and an opt-in MLP `aux_head_skip` residual before each family's output head.
  6. *Klein-4 Equivariant 4-Family Scaling, `.eval()` Pass-1 SS, `hdur_only`, `KDv13` MetaStacker, & Roll Head (`C26`–`C29`):* Upgrading Stage-2 to exact Klein-4 (`V_4`) equivariant architectures across four families (`k4_deltanet` `yang2025gateddeltanet`, `k4_gla_cross4` `yang2024gla`, `k4_itgpt_cross4`, and `k4_ddcl_attn2` / `k4_ddcl_mert`), training with `.eval()` Pass-1 scheduled sampling (`eval_mode_context`), joint 8-bucket hold-duration supervision (`hdur_only`, `hdur_w=0.5`), the architecture-specific PolyLoss split (`leng2022polyloss`: `0.5` for Transformer/GLA/DeltaNet vs `0.0` for DDCLs), and a Klein-4 equivariant binary Roll (`4...3`) head conditioned on sustain starts. Multi-family K4-TTA logits are fused by a 5-fold Song-CV **Causal GRU MetaStacker** trained with scheduled sampling (`rollout_ss_prob=0.15`, `weight_decay=5e-2`, `dropout=0.40`), served at inference via cost-guided CUDA superbatch coalescing (`stage2_packing.py`, `L=3072` warm-graph reuse) and packaged behind versioned local generation presets (`configs/generation/{default,champion,fast}.json`, `tools/promote_champion.py`).

---

## 4. Results

### 4.1 Dataset A literature baseline recreation (`T-repro`, `C6`, `C7`)

All reimplementations scored on `D-frax-orig` (`81 / 9` songs, `45` val charts, `17,523` beats, seed 42). Do **not** compare against published Table 2 Expanded Fraxtil (`0.78 / 0.80`) on a different split.

| Model | Grid / Metric | Our `D-frax-orig` Val | Null Floor | Reference Context | Source |
| ----- | ------------- | --------------------- | ---------- | ----------------- | ------ |
| DDC C-LSTM (`donahue2017ddc`) | `M-ddc-20ms` (F-score_c / F-score_m) | **0.652 / 0.734** | `+0.397` skill (8-ep) | Published Fraxtil: `0.681 / 0.756` (unpublished split) | `EXP-20260815-03` |
| DDC peak-snap (frozen) | `M-slot48` @ 0.5 | `0.364` | `0.397` (`−0.033` skill) | Confirms 10 ms peaks do not transfer zero-shot to 48-slot | `EXP-20260819-04` |
| DDCL ConvLSTM (`omalley2025ddcl`) | `M-slot48` @ 0.5 / max-F1 | **0.6804 / 0.6849** | `0.3971` (`+0.2833`) | Same split as ITGPT below | `EXP-20260817-01` |
| ITGPT log-mel (`omalley2026itgpt`) | `M-slot48` @ 0.5 / max-F1 | **0.7104 / 0.7166** | `0.3971` (`+0.3133`) | Beats DDCL by **+3.00 pp** on matched split | `EXP-20260819-03` |

*(Dataset B `D-frax-exp` 201/21 ITGPT log-mel `last`: **0.735 / 0.740** max-F1 vs null `0.390`, `EXP-20260819-02` — reported as separate corpus.)*

### 4.2 Dataset A 2×2 factorization & from-scratch recipe progression (`T-frax-2x2`, `C10`, `C13`)

Controlled frontend swap (`log-mel → MERT`) and cumulative from-scratch recipe upgrades on `D-frax-orig` (`81/9` songs, `45` val charts, `17,523` beats, `17,868` GT steps, `null F1 = 0.3971`).

| Architecture | Frontend & Recipe | Ckpt | `M-slot48` F1@0.5 | `M-slot48` max-F1 | ±20 ms `evF1` | `shuffle` drop (F1) | Errors | Source |
| ------------ | ----------------- | ---- | ----------------- | ----------------- | ------------- | ------------------- | ------ | ------ |
| DDCL (BiLSTM) | Scratch log-mel | `last` (ep 128) | `0.6804` | `0.6849` @ 0.45 | `0.7008` | `−0.0181` | — | `EXP-20260817-01`, `EXP-20261123-03` |
| ITGPT (Transformer) | Scratch log-mel | `last` (ep 128) | `0.7104` | `0.7166` @ 0.35 | `0.7291` | `−0.1192` | — | `EXP-20260819-03`, `EXP-20261123-02` |
| DDCL (BiLSTM) | MERT L6 | `last` (ep 128) | `0.7511` (+7.07 pp) | `0.7554` @ 0.45 | `0.7689` | `−0.1312` (7.3×) | — | `EXP-20261123-03` |
| ITGPT (Transformer) | MERT L6 (`const128`) | `best` (ep 38) | `0.7519` (+4.15 pp) | `0.7633` @ 0.35 | `0.7679` | `−0.1296` | — | `EXP-20261123-02` |
| ITGPT (Transformer) | MERT `L2+6+10+16` + Cos64 + EMA | `best` (ep 41) | `0.7680` | `0.7698` @ 0.45 | `0.7848` | `−0.1396` | `8,182` | `EXP-20261125-10` |
| ITGPT (Transformer) | + `density` + `ls=0.01` | `best_slot_f1` (ep 20) | `0.7729` | `0.7740` @ 0.45 | `0.7923` | `−0.1447` | `8,166` | `EXP-20261126-15` |
| **ITGPT (Transformer)** | **+ `beat_aux=0.10` + `dice=0.05` + `pw=1.35`** | **peak (3-run mean)** | **`0.7797`** (`0.7759 ± 0.0034`) | **`0.7797`** @ 0.50 | **`0.8009`** (`0.7963 ± 0.0040`) | **`−0.1420`** | **`8,024`** | `EXP-20261127-01` |

*(Adding `rdrop=2.0` beat matched `EXP-20261127-01` on 2/2 seeds and pushed `last.pt` to `0.7659` / `0.7684` at `rdrop=4.0`, `EXP-20261127-02`; swapping `fine_subdiv 0.03 + pw=1.00` from scratch cut errors to an all-time from-scratch low of `7,984`, `99.97%` exact density, and `shuffle −0.1484` at `0.7766` F1@0.5 / `0.7966` `evF1`, `EXP-20261128-02`; adding 1-channel `downbeat` Beat This! activations reached `0.7787` F1@0.5 / `0.8003` `evF1` / `shuffle −0.1529` / `8,094` err vs 2-channel `[beat, downbeat]` `0.7732`, `EXP-20261128-08/12`.)*

### 4.3 Multi-pack transfer and 4-point data scaling (`T-ladder-scale`, `C11`, `C12`)

All runs evaluated on the **exact same frozen 48 val charts** of `D-final` (`17,057` beats, `37,617` GT steps, `null F1 = 0.6007`, `0` song overlap with full `1,713t` train).

| Model & Recipe | Train Charts | Ckpt | Val `M-slot48` F1@0.5 | Val max-F1 | Val ±20 ms `evF1` | Val `shuffle` drop | Errors | Source |
| -------------- | ------------ | ---- | --------------------- | ---------- | ----------------- | ------------------ | ------ | ------ |
| Log-mel DDCL (`best_val_loss`) | `48` | `best` | `0.7272` | `0.7272` | `0.7272` | `−0.0048` (~blind) | — | `EXP-20261119-01` |
| Log-mel DDCL | `48` | `last` (ep 128) | `0.7307` | `0.7308` | `0.7308` | `−0.0230` (11.6% xfer) | — | `EXP-20261119-02/03` |
| MERT-LSTM (`Adam`, `drop=0.2`) | `48` | `last` (ep 128) | `0.7647` | `0.7712` @ 0.35 | — | `−0.0782` (33.6% xfer) | — | `EXP-20261119-04/05` |
| ITGPT-MERT L6 (`const128`) | `48` | `best_slot_f1` | `0.7719` | `0.7728` | — | `−0.0848` (32.0% xfer) | — | `EXP-20261123-01` |
| ITGPT-MERT L6 (`const128`) | `197` | `best_slot_f1` | `0.8181` | `0.8192` | — | `−0.1103` (42.3% xfer) | — | `EXP-20261124-01` |
| ITGPT-MERT L6 (`const128`) | `294` | `best` | `0.8276` | `0.8324` | — | `−0.1189` (44.7% xfer) | — | `EXP-20261124-02` |
| ITGPT-MERT (`L2+6+10+16`, Cos64, `#METER`) | `294` | `best_slot_f1` | `0.8388` | `0.8388` @ 0.50 | — | `−0.1151` | `12,276` | `EXP-20261124-03` |
| ITGPT-MERT + `density` + `keep0` + `beat_aux` + `dice` + `pw=1.25` | `294` | `best_slot_f1` | `0.8497` | `0.8500` @ 0.45 | `0.8499` | `−0.1226` | `11,593` | `EXP-20261127-01` |
| **ITGPT-MERT full `final_data` (same recipe)** | **`1,713`** (`1,109` songs) | **`best_slot_f1` (ep 8)** | **`0.8649`** (+1.52 pp) | **`0.8649`** @ 0.50 | **`0.8650`** | **`−0.1371`** | **`10,507`** (−9.4%) | `EXP-20261127-04` |

*(Full 176-chart val on `1,713t` (`61,347` beats, `134,327` GT steps): **`0.8422` F1@0.5 @ `0.50` exact** (`EXP-20261127-04`). Retraining the full `1,713t` foundation model with `fine_subdiv 0.03 + pw=1.15 + silence_negative_prob=0.02` + `float16` host MERT RAM caching + Dynamo shape/cache fixes (`EXP-20261128-13`) doubles L4 training throughput (`278–315 → 141.3–144.6 s/ep`, `88.6 min` vs `2 h 49 min`), eliminates 100% of `zeros` hallucinations (`46,001 / 39,452 → 0/0/0` across `best_slot_f1`, `best`, and `last`), reaches **`0.8421` `176v` `best.pt == best_slot_f1.pt`** (`+0.19 pp` on `best.pt`, `42,996` err vs `43,139`), and holds **`0.8629` F1@0.5 / `0.8635 @ 0.55` / `0.8629 evF1`** on frozen `48v`. Frozen `48v` subdivision jumps from `300t → 1,713t` (`11,593 → 10,507` err, `EXP-20261128-10`): `8th 0.8869 → 0.8988`, `16th_off 0.7278 → 0.7635` (+3.57 pp; still `44.7%` of remaining errors with `2/2` `<=1`-slot jitter), `24th 0.5358 → 0.5922` (+5.64 pp), `intro 0.7951 → 0.8327` (+3.76 pp, 100% from step-bearing intro recall `FN 523 → 320`). Pre-`1,713t` `300t/50v` screens (`EXP-20261128-03`–`11`): global `dice=0.05, pw=1.25, d=256, rdrop=0.0` keeps `0.8497` (`rdrop=1.0` `0.8480`, `rdrop=2.0` `0.8485 / last 0.8407`); `fine_subdiv 0.03 + pw=1.15` reaches `0.8489` (`24th 0.5401`); `silence_negative_prob` hits a sharp `zeros = 0` phase boundary between `0.001–0.002` (leaking `2,462–12,347`) and `0.005` (`0/0/0` floor @ `0.8472`), while real quiet music `<= -30 dB` already has `0/0` FPs even at `0.0` (`EXP-20261128-07/09`) and `silneg=0.02` stays best overall (`0.8468` solo; **`0.8492 @ 0.50` exact** + `0/0/0` silence FPs with `fd115`, `EXP-20261128-05`); scaling capacity to `d_model=384, L=8` scores `0.8484` (`intro 0.8200`, `zeros −0.0819`); and `use_song_progress` scores `0.8462` (`zeros −0.0849`). Zero-training ensembles (`EXP-20261128-06`) reach `0.8525` (`3×` cost), while soups/TTA/LOSO thresholds are flat.)*

### 4.4 Metric diagnostic: why rank-indexed `timing_match` breaks (`T-timing-diag`, `C8`)

Counterfactual masks on the `D-final` 48-val DDCL checkpoint (`EXP-20261118-01`; oracle `EXP-20261010-01`):

| Mask Condition | `M-slot48` F1 | Ordered `timing_match` (±20 ms) | Bipartite `micro_event_f1` / `skill_event_f1` | Interpretation |
| -------------- | ------------- | ------------------------------- | --------------------------------------------- | -------------- |
| Oracle GT slot centers | `1.0000` | **0.999972** (`1.0000` on local 48v) | `1.0000` / `+1.0000` | 48-slot grid loses virtually zero ±20 ms precision |
| Raw model predictions (τ=0.5) | `0.7272` | `0.0072` | **0.7272 / +0.6155** | Strong ±20 ms timing hidden by cumulative rank drift |
| `fp_removed` (strip FPs only) | — | `0.0536` | — | Removing FPs alone does not fix drift (FNs still shift ranks) |
| `fn_filled` (fill FNs only) | — | `0.0408` | — | Filling FNs alone does not fix drift (FPs still shift ranks) |
| `chart_top_k` (match chart count) | — | `0.0201` | — | Chart-level count match still drifts mid-song |
| `beat_top_k` (match per-beat count) | — | **0.8338** | — | Zeroing per-beat `FP − FN` drift immediately recovers `timing_match` |

### 4.5 Cross-corpus pretraining & subdivision-selective `fine_subdiv` soft-Dice on Dataset A (`T-transfer-scaling`, `C14`)

All rows clearly labeled by training regime (never mixed with from-scratch Dataset A claims). Evaluated on `D-frax-orig` (`45` val charts, `17,868` GT steps).

| Regime & Model | Dataset A Train Songs | `M-slot48` F1@0.5 | `±20 ms evF1` | Errors | `<=8` / `16th_off` / `24th` F1 | Source |
| -------------- | --------------------- | ----------------- | ------------- | ------ | ------------------------------ | ------ |
| From-scratch log-mel ITGPT | `81` | `0.7104` | `0.7291` | — | — | `EXP-20260819-03` |
| From-scratch ITGPT-MERT (3-run mean / peak) | `81` | `0.7759` / `0.7797` | `0.7963` / `0.8009` | `8,024` | — / `0.643` / `0.366` | `EXP-20261127-01` |
| **Zero-shot `1,713t` → Dataset A** | **`0`** | **`0.7787`** | **`0.8034`** | — | `0.7225` / `0.6845` / `0.4057` | `EXP-20261127-04` |
| Fine-tuned Arm C (`keep0`, global Dice `0.05`, `pw=1.00`) | `81` | `0.7857` | `0.8083` | `7,946` | `0.7349` / `0.6606` / `0.3532` | `EXP-20261127-05` |
| Fine-tuned `Soup_F_H_I` (no Dice `0.0`, 3-ckpt soup) | `81` | `0.7873` | `0.8085` | `7,708` | `0.7393` / `0.6435` / `0.2573` | `EXP-20261127-11` |
| Fine-tuned Arm J (`fine_subdiv` Dice `0.02`, `pw=1.00`, `s=42`) | `81` | `0.7888` | `0.8115` | `7,658` | `0.7392` / `0.6654` / `0.3618` | `EXP-20261128-01` |
| Fine-tuned Arm L (`fine_subdiv` Dice `0.03`, `pw=0.92`, `s=123`) | `81` | `0.7872` | `0.8096` | `7,778` | `0.7372` / `0.6736` / `0.3738` | `EXP-20261128-01` |
| **Fine-tuned Arm K (`fine_subdiv` Dice `0.03`, `pw=0.92`, single `.pt`)** | **`81`** | **`0.7904`** (+8.00 pp) | **`0.8130`** | **`7,549`** | **`0.7402` / `0.6706` / `0.3889`** | `EXP-20261128-01` |

*(2-seed mean `Arm K + L`: **`0.7888` F1 / `0.8113` `evF1`** vs no-Dice 2-seed mean `Arm F + I`: `0.7857 / 0.8071`; `Soup_K_L` reaches `0.7891` with `16th_off 0.6751`; prior 3-model logit ensemble `C+D+ZS` scored `0.8092` `evF1`, now surpassed by all 3 single `fine_subdiv` checkpoints. Upgraded zero-shot `1,713t` (`EXP-20261128-13`, `fine_subdiv 0.03 + pw=1.15 + silneg=0.02`) scores **`0.7772` F1 / `0.8008` `evF1`** with `0` `zeros` FPs and **`24th = 0.4316` (`+2.59 pp` over `EXP-20261127-04`)**.)*

### 4.6 Per-song error audit on Dataset A (`T-error-audit`, `C15`)

Auditing `Arm C` (`0.78574` overall, `7,946` errors across 9 val songs / 45 charts, `EXP-20261127-06`):

| Subset | Songs / Charts | `M-slot48` F1@0.5 | ±20 ms `evF1` | Errors (% of total) | Root Cause |
| ------ | -------------- | ----------------- | ------------- | ------------------- | ---------- |
| Clean 8/9 val songs | `8 / 40` | **`0.8193`** (`0.764–0.868`) | **`0.8195`** | `6,245` (`78.6%`) | Standard constant/clean BPM grids |
| Outlier: `tsunamix_iii/isis` | `1 / 5` | `0.3274` | **`0.6564`** (2.0×) | `1,701` (`21.4%`) | `31` fractional-beat BPM gimmicks → `61.4%` `micro/32nd` slots |

*(Auditing champion `Arm K` (`0.79043`, `7,549` err, `EXP-20261128-03`) shows only `10.3%` of FPs and `11.2%` of FNs are `<=1`-slot near-misses; `intro` (`0.7382`) trails `body` (`0.7957`), and all bottom 8 charts are `m=1 beginner` difficulties.)*

### 4.7 End-to-end raw-audio beat tracking robustness (`T-raw-audio-beats`, `C16`)

Evaluating **`Arm K`** (`fine_subdiv` champion), **Zero-Shot `1,713t`** (`0` Fraxtil songs), and `Arm C` on Dataset A val (`9` songs / `45` charts / `17,868` GT steps) with **zero `.sm` beat grid** via [`scripts/eval_raw_audio_onset.py`](../../scripts/eval_raw_audio_onset.py) (`EXP-20261127-07`–`EXP-20261128-01`; prior raw slot-center baseline in `EXP-20261127-06`):

| Beat Grid Pipeline (`Arm K` / `ZS 1,713t` / `Arm C`) | Beat `F1@70ms` | ±20 ms `evF1` (`%` oracle) | ±35 ms `evF1` | ±50 ms `evF1` (`%` oracle) | Notes |
| ---------------------------------------------------- | -------------- | -------------------------- | ------------- | -------------------------- | ----- |
| Oracle `.sm` beat grid | `1.0000` | `0.8125` / `0.8021` / `0.8079` (`100%`) | `0.8137` / `0.8067` / `0.8098` | `0.8183` / `0.8161` / `0.8151` (`100%`) | Upper bound (exact grid-edge + musical slots) |
| Raw `BeatThis` (slot-center, prior `EXP-20261127-06`) | — | `0.5804` (`71.8%`) | — | `0.7747` (`95.2%`) | `12.9 ms` MIR-annotation phase lag |
| `beat_this_raw` (exact grid-edge + bar-phase align) | `0.7965` | `0.7151` / `0.7128` / `0.7159` (`88.0%`) | `0.7707` / `0.7755` / `0.7748` | `0.7770` / `0.7835` / `0.7812` (`95.0%`) | Exact grid-edge decoding removes half-slot jitter |
| `beat_this_reg` (+ octave-folded global/piecewise lattice & int-BPM lock) | **`0.9257`** | `0.8004` / `0.7940` / `0.7989` (`98.5%`) | `0.8193` / `0.8139` / `0.8182` | `0.8231` / `0.8180` / `0.8221` (`100.6%`) | Unifies `0.5×/1×/2×` flickers & locks medley sections |
| **`beat_this_full` (+ Beat-0 clamp, per-section attack snap, & bar-phase align)** | **`0.9254`** | **`0.8204` (`101.0%`) / `0.8196` (`102.2%`) / `0.8193` (`101.4%`)** | **`0.8210` / `0.8214` / `0.8202`** | **`0.8244` (`100.7%`) / `0.8248` (`101.1%`) / `0.8235` (`101.0%`)** | **`+24.00 pp` over prior; ALL models surpass oracle; `Arm K` breaks `0.820` at `100.5%` exact density (`P=0.818 R=0.822`); `9/9` ZS songs within `0.57 pp` of or beating oracle** |
| `librosa` (+ octave-folded lattice reg & attack snap) | `0.6112` | `0.7593` / `0.7636` / `0.7566` | `0.7643` / `0.7713` / `0.7627` | `0.7691` / `0.7782` / `0.7686` | Offline fallback (`0.0369 → 0.7593–0.7636` with reg+snap; anti-phantom-sublattice guard prevents `2×` doubling) |

*(Out-of-domain raw-audio generalization on `D-final` `48v` (`40` songs / `48` charts, `1,713t` champion `0.86493`, `EXP-20261128-10`): `beat_this_reg` hits **`0.9240` `BeatF1@70ms`**, `0.7666 @ 20ms` / **`0.8500 @ 35ms` (`97.4%` oracle `0.8723`)** / **`0.8572 @ 50ms` (`98.1%` oracle `0.8735`)** vs `beat_this_raw` `0.7181 / 0.8245 / 0.8454`; `beat_this_full` lifts ITL (`n=7`: `0.8681` @ 20 ms vs oracle `0.8732`, `|off| = 1.0 ms`) and Vocaloid (`n=5`: `0.8210` vs oracle `0.8268`, `|off| = 1.5 ms`), but exposes pack `#OFFSET` convention sensitivity on `mizuki_s_simfiles` (`n=28`), where charts already lead Beat This! by `4–14 ms`, so attack snapping overshoots `±20 ms` (`0.7169 → 0.3793 @ 20ms`) while holding `0.8557 @ 50ms`.)*

### 4.8 Stage-2 step selection 3-way literature recreation (`T-sel-repro`, `C17`)

Strictly recreated baselines on `D-frax-orig` (`81/9` songs, `45` val charts, `17,868` GT steps, `4×` mirror aug, `seed=42`, `EXP-20261129-01`):

| Model (Params) | Ckpt | Micro `Loss` / `PPL` | Micro `Top-1` / `Top-2` | Macro `Top-1` | `HoldAcc` (`Start` / `End`) | `JumpAcc` | `M-grounding` `shuffle` (`Top-1` / `Hold`) | Free-run Uncon / Con `viol` (`dist/kind`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **DDC LSTM** (`0.24M`, no audio) | `best` / `best_acc` | **`1.2215` / `3.392`** | `0.5391` / **`0.5410`** (`0.7921`) | `0.5566` / `0.5587` | `0.3223` (`0.1761` / `0.4924`) | `0.0744` | N/A | `0` / `0` (`0.9798/0.9816`, holds `4.3×` collapse) |
| **DDCL ConvLSTM** (`2.61M`, mel) | `best` / `best_acc` | `1.2525` (`best`) | `0.5406` / **`0.5538`** (`0.7934`) | `0.5567` / **`0.5766`** | **`0.3737` (`0.2558` / `0.5126`)** | `0.1039` | **`−0.0183` / `−0.0879`** (`best`) | `277` / **`0`** (**`0.9821/0.9878`**) |
| **ITGPT Transformer** (`13.11M`, mel+RVQ) | `best` / `best_acc` | `1.3625` (`last 1.86`) | `0.4929` / `0.4998` (`0.7529`) | `0.5030` / `0.5197` | `0.3340` (`0.2126` / `0.4815`) | **`0.1169`** | **`+0.0010` / `+0.0009` (blind)** | `383` / **`0`** (`0.9764/0.9793`) |

### 4.9 Stage-2 StepCOVNet Dataset A ablations (`T-sel-ablations`, `C18`)

Additive improvements over `EXP-20261129-01` on identical `D-frax-orig` `45v` (`EXP-20261129-02/03/04`):

| Model & Recipe | Params | Micro `Loss` (`best` / `best_acc`) | Micro `Top-1` / `Top-2` | Macro `Top-1` | `HoldAcc` (`Micro` / `Macro`) | `JumpAcc` | `shuffle` (`Top-1` / `Hold`) | Uncon FR `viol` (`dist/kind`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **DDC + HoldState** | `0.24M` | **`1.2133` (`PPL 3.365`)** | `0.5479` / `0.7982` | `0.5669` | `0.3022` / `0.3074` | `0.0885` | N/A | **`0`** (`0.9776/0.9793`, `2.1–2.4×` richer) |
| **DDCL (mel) + HoldState** | `2.62M` | `1.2385` (`best`) | `0.5506` (`best_acc`) / `0.7985` | `0.5750` | `0.3817` / `0.3908` (`last`) | `0.1122` | `−0.0182` / `−0.0912` (`last −0.1006`) | **`0`** (**`0.9946/0.9971`**, `277 → 0`) |
| **DDCL-MERT** (pre/post MERT) | `4.56M` | `1.2358` (`best`) | **`0.5607`** / `0.8026` (`last 0.8037`) | `0.5791` | `0.3803` / `0.3843` | `0.1405` | `−0.0228` / `−0.1216` | `100` (`0.9884/0.9905`) |
| **DDCL-MERT + HoldState** | `4.56M` | `1.2500` (`best`) | `0.5596` / `0.8023` (`last 0.8149` mac T2) | **`0.5823`** | `0.3896` / `0.3965` (`last`) | **`0.1617`** | **`−0.0251` / `−0.1333` (`last`)** | **`8`** (`0.9999`, `100 → 8`) |
| **DDCL-MERT Wave 2** (`recency + futrhythm + paux015`) | `4.64M` | **`1.2356` (`best`)** | **`0.5615`** / `0.8009` | **`0.5860`** | — | — | — | `1` (`best_acc`) / **`0`** (`last 0.5853`) |
| **ITGPT-MERT-Aligned + Factored + HoldState v3** | `7.08M` | `1.3441` (`best`) | `0.4947` / `0.7455` | `0.4995` | **`0.4013` / `0.4021`** | `0.1594` | **`−0.0254` / `−0.0819`** | **`0`** (`0.9901/0.9928`, `617 → 0`) |
| **ITGPT Wave 2** (`as+noabs+recency+rd05+paux`) | `6.88M` | `1.3310` (`r=3, ctx=500`) | **`0.5013`** (`r=7, ctx=256`) / `0.7509` | **`0.5117`** | `0.3882` (`r=3, ctx=500`) | **`0.1736`** | **`Δzeros −0.0318` (`Top-1`)** | `1` (`r=3, best`) / **`0`** constrained |

*(Clean `rdrop=0.5 + panel_aux=0.15` isolation on RTX 2080 (`r=3, ctx=500`, `EXP-20261129-04`) gives `+0.79 pp` Micro `Top-1` `0.4875 → 0.4954`, `+0.78 pp` Macro `0.4971 → 0.5049`, `+0.80 pp HoldAcc 0.3634 → 0.3714`, `−0.0260 Loss`.)*

### 4.10 Multi-pack PAD transfer, Joint All-PAD scaling (`925t/94v`), & 3-family ensembles (`T-sel-scaling`, `C19`)

Evaluating pure Real-World Joint All-PAD single models (`D-allpad`: `925t/94v` charts across `itl_online_2026`, `vocaloid_project_pad_pack_4th`, and `D-frax-orig`), Wave 3b PAD-to-Fraxtil transfer, grand probability ensembles, and end-to-end `scripts/generate.py` `.sm` output (`EXP-20261129-05`, `EXP-20261129-06`, `EXP-20261129-09`):

| Model / Ensemble (`best_acc.pt`) | Split | `Loss` / `PPL` (Macro) | `Top-1` / `Top-2` | `Macro Top-1` | `HoldAcc` (`Start` / `End`) | `JumpAcc` | FR / Playability / Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `DDCL-MERT PAD → FT` (`28–48` ep FT) | `Fraxtil 45v` | **`1.1578` / `3.183`** (`best`) | `0.5695` (`Cos48`) / `0.8102` | `0.5870` | `0.4205` (`0.2583`/`0.5864`) | `0.1629` | `1` unc viol (`EXP-20261129-05/06`) |
| `DDCL-MERT-Large cos56` (`D1`, `0` FT) | `Combined 94v` | `1.2399` / `3.455` (`1.1804`) | **`0.5597` / `0.7988`** | **`0.5803`** | `0.4032` (`0.2583`/`0.5529`) | `0.1566` | **`0` unc viol (`94/94`)**, `EXP-20261129-06` |
| `DDCL-MERT-Large cos56` (`D1`, `0` FT) | `PAD 49v` / `Fraxtil 45v` | `1.2993` / **`1.1596`** | `0.5510` / **`0.5714`** (`0.8141`) | `0.5730` / **`0.5883`** | `0.3928` / `0.4224` | `0.1570` / `0.1558` | **`0` unc viol**, `Δzeros −49.38 pp`, `EXP-20261129-06` |
| `ITGPT-MERT-Large 384d` (`I1`, `19.7M`) | `94v` / `49v` / `45v` | `1.3180` / `1.3615` / `1.2591` | `0.5233` / `0.5295` / `0.5149` | `0.5378` / `0.5512` / `0.5231` | `0.3910` / `0.3833` / `0.4051` | **`0.1859` / `0.1921`** | All-time ITGPT `94v`/`49v` (`EXP-20261129-06`) |
| `DDC-256u / 384u All-PAD` (`4-way`) | `94v` | `1.1981` (4-way `d=1`) | `0.5653` (`single max 0.5577`) | `0.5874` | `0.3801` | `0.1009` | `0` FR viol (`831` holds, `ds=0.0000`) |
| `AllPAD_3fam_8m_eq` (`D1,D2,I1,I2,C1..C4`) | `94v` / `49v` / `45v` | `1.1521` / `1.1990` / `1.0887` | `0.5750` / `0.5681` / `0.5843` | `0.5967` / `0.5920` / `0.6019` | `0.4190` / `0.4086` / `0.4383` | `0.1369` | Prior All-PAD champion (`EXP-20261129-06`) |
| **`AllPAD_3fam_8m_d3`** (`D1,D3,I1,I2,C1..C4`) | **`Combined 94v`** | **`1.1495` / `3.157`** | **`0.5760` / `0.8128`** | **`0.5980`** | **`0.4205`** (`0.2741` St) | `0.1441` | **ALL-TIME `94v` CHAMPION** (`EXP-20261129-09`) |
| **`AllPAD_3fam_8m_d3`** (`D1,D3,I1,I2,C1..C4`) | **`PAD 49v` / `Fraxtil 45v`** | **`1.1965` / `1.0858`** | **`0.5689` / `0.5856`** (`0.8266`) | **`0.5926` / `0.6039`** | `0.4098` / **`0.4401`** | `0.1460` / `0.1405` | **`45v` beats FT `E7a` ZERO FT** (`EXP-20261129-09`) |
| `AllPAD_2fam_6m_d3` (`D1,D3,C1..C4`) | `Combined 94v` | `1.1678` / `3.215` (`1.1119`) | `0.5701` / `0.8080` | `0.5918` | `0.4144` (`0.2718`/`0.5688`) | `0.1491` | **Official `94v` FR: `1.0000 (0 viol)`, `dist/kind 0.9834/0.9859`, `ds=0.000041`, `1,537` holds** |
| **`E8_soup_acc_eq`** (`6m`, Fraxtil FT + `D1`) | `Fraxtil 45v` | **`1.0785` / `2.940`** (**`1.0425`**) | **`0.5869` / `0.8255`** | **`0.6054`** | `0.4336` (`0.2733`/`0.6200`) | `0.1452` | **ALL-TIME DATASET A CHAMPION** (`E8_2x`: `0` FR viol, `ds=0.0000`, `636` holds, `EXP-20261129-06`) |

*(Audio-only `AllPAD_MERT_5m_65_35` hits `HoldAcc 0.4296` (`94v`), `0.4542` (`45v`), & `JumpAcc 0.1700` (`94v`, `0.1772` `49v`). Multi-pack E2E `scripts/generate.py` audit across 9 charts covering `deal_with_it` [`Fraxtil`, `130 BPM`], `4349_10_deborah` [`ITL`, `132 BPM`], and `loop` [`Vocaloid`, `80 BPM`] across `DDCL-MERT-Large-AllPAD`, `DDCL-PAD-FT` soup, and `DDC-384u` achieves **`0` hold violations, `0` doublesteps, and `0` hands** on 9/9 charts, `EXP-20261129-06`.)*

### 4.11 Stage-2 `94v` error audit & 5-way marginal `note_kind_aux` ablation (`T-sel-error-audit`, `C20`)

Auditing `D1` (`cos56`, `94` charts, `42,053` steps, `18,519` errors, `EXP-20261129-07`) isolated why `PAD 49v` (`0.5510`) trails `Fraxtil 45v` (`0.5714`): `vocaloid_project_pad_pack_4th` (`25` ch) hits `0.6323` Top-1 / `1.0607` Loss / `0.4648` HoldAcc, whereas **`itl_online_2026` (`24/24` `challenge`, `14,917` steps) drops to `0.5004` Top-1 / `1.4475` Loss / `0.3595` HoldAcc and contributes `40.2%` (`7,452`) of all `94v` errors**. On `challenge` (`38` ch, `0.5244` vs non-challenge `0.6101`), fast `<=0.26`-beat streams stay high (`0.5676`), whereas medium/wide gaps plunge (`0.5127` at `0.26–0.51`, `0.4557` at `0.51–1.01`) with `36.8%` non-single errors (`hold_start->single 815`, `hold_end->other 736`, `jump->single 691`), and `69.0%` of `12,398` `single->single` errors already rank GT at `#2` (`Top-2 0.7988`). Testing **`ctx128` + 5-way marginal `note_kind_aux` (`w=0.2`)** with `1.5×` weighting on `jump_or_hand`/`hold_start` (`D3`, `EXP-20261129-08`) vs unweighted `1.0×` (`D4`, `EXP-20261129-10`) on Colab `L4`:

| Model (`best_acc.pt`) | `Combined 94v` `Loss / Top-1 / Hold / Jump` | `PAD 49v` `Top-1 / Hold / Jump` | `Fraxtil 45v` `Top-1 / Hold` | `itl_online_2026` `Top-1 / Hold` | `challenge` `Top-1 / Hold` | Uncon `94v` FR `viol` |
| --- | --- | --- | --- | --- | --- | --- |
| **`D1` (`cos56`, Ep 54)** | **`1.2398` / `0.5596`** / `0.4032` / `0.1566` | `0.5510` / `0.3928` / `0.1570` | **`0.5714`** / `0.4224` | `0.5004` / `0.3595` | `0.5244` / `0.3790` | **`0`** |
| **`D3` (`ctx128 + 1.5×`, Ep 56)** | `1.2449` / `0.5581` / **`0.4169` / `0.1658`** | **`0.5532` / `0.4065` / `0.1726`** | `0.5647` / **`0.4359`** | **`0.5044` / `0.3830`** | **`0.5261` / `0.4016`** | `55` (`0.9997`) |
| **`D4` (`ctx128 + 1.0×`, Ep 44)** | `1.2488` / `0.5564` / `0.4039` / `0.1524` | `0.5508` / `0.3917` / `0.1486` | `0.5640` / `0.4261` | `0.5014` / `0.3648` | `0.5240` / `0.3839` | **`0`** (`dist/kind 0.9908/0.9930`) |

*(Live `float16` audio H2D preservation + `15.29 GiB` PAD-only Drive MERT archive `final_data_pad__mert_l2_6_10_16.tar` [`113.7s` unpack @ `137.7 MiB/s`] cut Colab `L4` epoch time `2.25×` [`60.4–61.3s → 26.5–28.2s/ep`], `EXP-20261129-10`.)*

### 4.12 Stage-2 causal Motif v1/v2 + MERT-Accent across all 3 families & 3-family ensembles (`T-sel-motif-3fam`, `C21`, `C22`)

Causal phrase-MERT Motif v1/v2 + 6-d MERT-native accent cues + `aux_head_skip` evaluated on identical Joint All-PAD splits (`94v`, `49v`, `45v`, `EXP-20261130-01`–`06`):

| Model / Ensemble (`best` or `best_acc`) | Params | `94v` `Loss` / `Top-1` / `Macro` / `Hold` / `Jump` | `PAD 49v` `Loss / Top-1` | `Fraxtil 45v` `Loss / Top-1 / Hold` | Grounding / Notes |
| --- | --- | --- | --- | --- | --- |
| `D3` (non-motif baseline) | `5.70M` | `1.2449` / `0.5581` / `0.5784` / `0.4169` / `0.1658` | `1.2995` / `0.5532` | `1.1710` / `0.5647` / `0.4359` | `itl 0.5044` |
| `D5` (`DDCL Motif v1`) | `5.81M` | `1.0149` / `0.6345` / `0.6407` / `0.5296` / `0.3128` | `1.0758` / `0.6277` | `0.9323` / `0.6437` / `0.5566` | `Δshuf −10.04 / −19.28 pp H` |
| `D6` (`DDCL Motif v2`, `cos56`) | `5.92M` | `0.9863` / `0.6480` / `0.6525` / **`0.5516`** / `0.3312` | `1.0496` / `0.6385` | `0.9008` / `0.6608` / `0.5851` | `Δshuf −10.62 / −20.15 pp H` |
| **`D7-XL` (`DDCL-512u Motif v2`, `s123`)** | **`7.72M`** | **`0.9781`** (`best`) / **`0.6520`** / **`0.6549`** / `0.5503` / **`0.3371`** | **`1.0426` / `0.6396`** | **`0.8909` / `0.6690` / `0.5856`** | **`itl 0.6344`**, `Δshuf −10.18 / −19.34 pp H` |
| **`C5v2` (`DDC-512u` zero raw audio enc)** | **`3.65M`** | `1.0024` / **`0.6458`** (`+9.6 pp`) / `0.6496` / `0.5303` / `0.3023` | `1.0668` / `0.6375` | `0.9151` / `0.6570` / `0.5538` | `include_step_audio=False`, `Δshuf −8.60 pp` |
| **`I3` (`ITGPT-Large Motif v2`)** | **`19.80M`** | `1.0474` / **`0.6239`** (`+10.06 pp`) / `0.6289` / `0.5146` / `0.3250` | `1.1055` / `0.6171` | `0.9687` / `0.6331` / `0.5435` | `Δshuf −11.10 / −16.21 pp H` |
| **Pure 4-Model 3-Fam (`D7+D6+C5v2+I3`, `prob`)** | — | **`0.9325`** / **`0.6608`** / `0.6646` / `0.5625` / **`0.3545`** | **`0.9915` / `0.6502`** | `0.8525` / `0.6750` / `0.5940` | First pure-v2 `> 0.660` `94v` & `> 0.650` `49v` (`logp`: `0.5659` H / `0.6006` `45v` H) |
| **Grand3F (`D7+D6+C5v2+I3+D5+E8`, `logp`)** | — | **`0.9318`** (`PPL 2.539`) / **`0.6610`** / **`0.6652`** / `0.5648` | **`0.9908` / `0.6500`** | **`0.8519` / `0.6760` / `0.5978`** | **`itl 0.6443`**, **`vocaloid 0.6607`**, **`arrow/beast 0.6790`** |

*(At `T=0.90` kind-preserving decoding on 15 stratified charts, `D7-XL`, `D6`, `D5`, and 3-model Motif v2 achieve `0` constrained free-run violations, `0.00000–0.00071` doublesteps, `dist/kind 0.9943/0.9980`, and `93.7–95.9%` motif same-kind consistency vs GT `93.6–94.0%`, `EXP-20261130-02`–`05`.)*

### 4.13 Pure-Pad Stage-1 `AllPAD 94v` campaign & 5-pack E2E `.sm` audit (`T-allpad-e2e`, `C23`)

Pure-pad Stage-1 training (`5` dance-pad packs, `35,395` val beats / `42,053` GT onsets, `EXP-20261130-07`):

| Stage-1 Model (`tau=0.50`) | `94v` `F1@0.50` (`err`) | `micro_ev` | `PAD 49v` (`ITL` / `Vocaloid`) | `Fraxtil 45v` | `Intro` | `zeros n_pred` | `Δshuf` (`slot` / `ev`) | `hs_F1 / he_F1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Legacy `1,713t` (zero-shot) | `0.7916` | — | — | — | `0.6738` | `46,056` | — | — |
| `cos40` Baseline (uncal `hold_head`) | `0.7972` | `0.8153` | `0.8043` (`0.7979 / 0.8141`) | **`0.7879`** | `0.6977` | **`0`** | `−0.1522 / −0.1609` | `0.2555 / 0.0102` |
| **Arm 1 (`abl1_holdcal`, Champion)** | **`0.7995`** (`16,955`) | `0.8148` | **`0.8096`** (**`0.8027`** / `0.8202`) | `0.7864` | **`0.7124`** | **`0`** | `−0.1554 / −0.1624` | `0.3023 / 0.1510` |
| Arm 2 (`abl2_holdcal_tconv`) | `0.7968` | `0.8165` | `0.8066` (`0.7970 / 0.8215`) | `0.7842` | `0.7016` | **`0`** | `−0.1536 / −0.1638` | **`0.3126 / 0.2069`** (`Ep 8 0.318/0.209`) |
| Arm 3 (`abl3_rdrop`, `rdrop=2.0`) | `0.7979` | `0.8149` | `0.8090` (`0.8007` / **`0.8216`**) | `0.7833` | `0.7102` | **`0`** | **`−0.1592 / −0.1673`** | `0.2791 / 0.0510` |
| Arm 1+3 (`cos24_rdrop2_holdcal`) | `0.7987` | **`0.8169`** | `0.8071` (`0.7987 / 0.8202`) | `0.7876` | `0.7122` | **`0`** | `−0.1544 / −0.1625` | `0.3001 / 0.1462` |

Pairing Stage-1 **Arm 1** (`beat_tracker=auto`, `snap_beats=True`) with both **D7-XL** solo and **Ens4-3Fam** (`D7+D6+C5v2+I3`) via shared 1× MERT `scripts/generate.py` produces **`18/18` valid playable `.sm` charts** across all 5 packs (`Beginner`–`Challenge` + 4 single `Challenge` songs: `0` hold violations, `0.0` hands, `0.9934–0.9999` 4-panel entropy, `0.00000` doublesteps on `8/9` `Ens4-3Fam` charts in `20.6–45.9s` on RTX 2080).

### 4.14 ITG2 `-9 ms` Sync Normalization & `5×` OOD-Disjoint Corpus (`T-padexp-sync`, `C24`)

Measuring `median(GT_beat - BeatThis_peak)` and physical audio onset alignment (`spectral48` parabolic `FluxPk`) across all `39` clean expansion packs (`1,498` train songs / `5,548` charts; `0` ID, title, or SHA-256 overlap with `AllPAD 94v+2` or Blind OOD `Cute`/`Sweet3`, `EXP-20261209-05`):

| Group | Bundles (`Songs`) | Pre-Norm `GT - BT_peak` | Pre-Norm `w20` | Physical `FluxPk` vs GT Beat | Post-Norm (`+9.0 ms`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`AllPAD` Baseline (`val`)** | `2` (`31` matched) | **`-9.39 ms`** (`itl -8.72`, `voc -11.13`) | `0.63–0.74` | `itl +0.73 ms`, `voc +1.71 ms` | Reference |
| **`AllPAD` Full Packs (`final` / `fraxtil`)** | `5` (`409`) | **`-10.07` / `-10.25 ms`** | `0.69–0.77` | `+0.65` to `+1.71 ms` | Reference |
| **Expansion Null-Synced Cluster** | `12` (`298`) | `-7.07` to `-12.67 ms` | `0.56–0.81` | `-0.31` to `+3.19 ms` | Left untouched |
| **Expansion ITG2 `-9 ms` Cluster** | `27` (`1,202`) | `-13.21` to `-21.60 ms` | `0.32–0.67` | **`+7.23` to `+12.24 ms`** | Shifted `+0.009 s` |
| **Expansion Overall (`1,498` clean)** | **`39` (`1,498`)** | **`-16.81 ms`** | — | Bimodal (`4 ms` gap) | **`-9.48 ms`** (`w20 0.73–0.80`) |

*(Combined `D-padexp` training set: **`1,859` songs / `6,468` charts**, backed by `8,988` verified finite sidecar caches totaling `115.64 GB` across `spectral48`, `stems48`, `beat_this_act`, `omar_rq`, `muq`, and `mert_l2_6_10_16`.)*

### 4.15 Stage-1 `5×` Multi-Backbone Scaling & Conditioning Audit (`T-padexp-s1`, `C25`)

Training `14/14` grounded Stage-1 models (`zeros.n_pred = 0`) across `5` architectures (`9` Round-1 fresh + `5` Round-2 `stage1_kd_teacher_v10`) on `D-padexp` (`1,859` songs / `6,468` charts) and auditing 5-fold Song-CV on frozen `AllPAD 94v` (`EXP-20261210-01/02`, `NOTE-20261211-01`, `NOTE-20261212-01`):

| Stage-1 Model / Ensemble (`AllPAD 94v`) | Round / Features | OOF / Val `BCE` | `F1@0.45` | `F1@0.50` | `hs_f1` (`j_hs AUROC`) |
| --- | --- | ---: | ---: | ---: | ---: |
| Prior `409`-song `Arm 1` (`EXP-20261130-07`) | Fresh (`MERT`) | — | — | `0.7995` | `0.3023` (—) |
| `s1_conformer_omar_muq_48f_padexp_fresh` | R1 (`OMAR+MuQ`) | **`0.017995`** | `0.86030` | `0.85901` | `0.3873` (`0.6098`) |
| **`s1_unet_deltanet_omar_muq_48f_kdv10`** | **R2 `kdv10` (`OMAR+MuQ`)** | `0.018047` | **`0.86039`** | **`0.85941`** (`0.8607 max`) | `0.3782` (`0.5973`) |
| `s1_conformer_dual_ssl_48f_stems48_fresh` | R1 (`MERT+MuQ+stems48`) | `0.018128` | `0.85825` | `0.85709` | `0.3803` (`0.5853`) |
| `s1_axial2d_omar_muq_48f_kdv10` | R2 `kdv10` (`OMAR+MuQ`) | `0.018173` | `0.85844` | `0.85631` | `0.3940` (**`0.6372`**) |
| `s1_deltanet_conformer_stems48_kdv10` | R2 `kdv10` (`OMAR+MuQ+stems48`) | `0.018389` | `0.85873` | `0.85744` | **`0.3948`** (`0.6293`) |
| `s1_bigla_conformer_stems48_fresh` | R1 (`OMAR+MuQ+stems48`) | `0.018428` | `0.85694` | `0.85613` | `0.3857` (`0.6347`) |
| **Locked `top_8_by_w` (`8m`, 4-Arch, 5-Fold OOF)** | **R1+R2 (`Tri-SSL` + `stems48`)** | **`0.017299`** | **`0.86501`** | **`0.86390`** | Separate `onset_hold_weights` |

*(Paired `.stems48` `50/50` blend lifts `evF1@20ms` across all 3 splits at `5×` scale: `AllPAD 0.8574→0.8593`, `OOD Cute 0.8338→0.8372`, `OOD Sweet3 0.8426→0.8442`. Zero-training audits in `NOTE-20261211-01` & `NOTE-20261212-01` confirm `90.4%` of remaining `8m` errors are Bayes-calibrated `4th/8th/16th` stylistic choices [`60.0%` 8-model unanimous], all `8/8` Stage-1 checkpoints strictly use `difficulty_source="density"` [`0` `meter` leakage], and `vampire_s_territory` [`ibi_ratio=2.000`] scales cleanly unclipped to beat `oracle_grid` by `+286 bps`.)*

### 4.16 Stage-2 Klein-4 `6,468`-Chart Scaling, `KDv13` MetaStacker, & Klein-4 Roll Head (`T-k4-s2-kdv13`, `C26`, `C27`)

Evaluating fresh (`0`-KD) and `padexp_kd_teacher_v13`-distilled (`0.6314` teacher NLL) Klein-4 models, 5-fold Song-CV Causal GRU MetaStackers, and sustain-conditioned Roll heads on `AllPAD 94v` (`42,053` steps, `296` rolls / `3,791` sustains = `7.81%`, `EXP-20261210-03`, `EXP-20261212-01/02`):

| Stage-2 Model / Ensemble (`AllPAD 94v`) | Regime / Backbone | `94v` K4-TTA / OOF NLL | `Δ` vs Ref | Top-1 | Hold / Jump | `ECE` / Roll (`BCE` / `ROC-AUC`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Old `409`-song `10m` `w24_final` MetaStacker | Distilled (`409` songs) | `0.804218` | — | — | — | `ECE 0.004405` |
| `k4_deltanet_padexp_fresh` (`0` KD) | Fresh (`MuQ`) | `0.7942` | — | `0.7145` | — | Solo Fresh best |
| `k4_gla_cross4_padexp_fresh` (`s42`/`s123`) | Fresh (`MuQ`) | `0.7943` / `0.7961` | — | `0.7150` | — | — |
| `k4_itgpt_cross4_padexp_fresh` (`A100`/`V5E1`) | Fresh (`MuQ`) | `0.7981` / `0.8022` | — | `0.7148` | — | — |
| **`k4_deltanet_kdv13` (Solo Record)** | **`KDv13` (`MuQ`, Roll)** | **`0.7748`** | **`-195 bps`** | `0.7168` | **`0.6496`** / `0.4824` | Roll `PR 0.1908 / ROC 0.6562` |
| **`k4_itgpt_kdv13` (`s2026`, `V5E1`)** | **`KDv13` (`MuQ`, Roll)** | `0.7766` | **`-280 bps`** | **`0.7171`** | — | **Roll `PR 0.2243 / ROC 0.7464`** |
| `k4_gla_cross4_kdv13` | `KDv13` (`MuQ`, Roll) | `0.7849` | `-94 bps` | `0.7128` | `0.6410` / **`0.4832`** | Roll `PR 0.1647 / ROC 0.6741` |
| `k4_ddcl_attn2_kdv13` / `k4_ddcl_mert_kdv13` | `KDv13` (`MuQ` / `MERT`) | `0.8274` / `0.8489` | `-196` / `-136` | `0.6902` / `0.6839` | `0.6164` / `0.4154` | Backbone diversity |
| `7m` Fresh MetaStacker (`EXP-20261210-03`) | `7` Fresh (`0` KD) | `0.736167` (`PPL 2.088`) | `-680.5 bps` vs `w24` | `0.72145` | `0.6526` / `0.4874` | `ECE 0.004792` |
| `swap7_kdv13` MetaStacker (`1` Fr + `6` KD) | Pure-KD replacement | `0.735484` | `-6.8 bps` vs `7m` | `0.72073` | `0.6509` / `0.4879` | `ECE 0.005087` |
| **`top8_kdv13_base` (Locked Compact `8m`)** | **`5` Fresh + `3` `KDv13`** | **`0.734629`** | **`-15.4 bps` vs `7m`** | **`0.72185`** | **`0.6546`** / `0.4879` | `ECE 0.004147` · **2m Roll `0.3424 / 0.7202`** |
| **`pruned10m_base` (All-Time NLL Record)** | **`6` Fresh + `4` `KDv13`** | **`0.734081`** (`PPL 2.084`) | **`-20.9 bps` vs `7m`** | `0.72171` | `0.6532` / `0.4874` | **`ECE 0.003855`** · 3m Roll `0.3427 / 0.7184` |

### 4.17 11-Guardrail Tier-2 E2E & Dual-Pack Blind OOD Leaderboard (`T-e2e-ood`, `C28`, `C29`)

Paired `8m` Stage-1 + Stage-2 evaluations across `AllPAD 94v+2` (`40` songs / `104` charts, `2` seeds + `Silence=0`) and strictly read-only Blind OOD `D-ood-cute` (`90` ch) & `D-ood-sweet3` (`32` ch) under `M-e2e-11g` (`EXP-20261210-04`, `EXP-20261211-01/02`, `EXP-20261212-01/02/03`):

| Benchmark (`Mode`) | Stage-2 (`xo_p / db`) | `e2e_score` | `evF1@20` | `KindAcc` | `HoldF1` | `JumpF1` | `DblStep` | `XO` (`×GT`) | `Cndl` (`×GT`) | `Style` | `s/ch` | `Pass11` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `AllPAD` (`e2e`, `2s`) | `7m` legacy (`-1.75/2.5`) | `0.9125` | `0.8625` | **`0.7837`** | `0.3169` | `0.3252` | `0.00014` | `0.275` (`1.50×`) | `0.0234` (`2.19×`) | `0.9750` | `2.46` | `FAIL` |
| **`AllPAD` (`e2e`, `2s`)** | **`7m` (`0.0 / 0.5`)** | **`0.9139`** | `0.8625` | `0.7765` | `0.3513` | **`0.3304`** | `0.00023` | `0.145` (`0.79×`) | `0.0034` (`0.32×`) | `0.9870` | `0.65` | **`PASS`** |
| **`AllPAD` (`e2e`, `2s`)** | **`top8_kdv13` (`0.25/0.0`, Roll)** | `0.9134` | `0.8624` | `0.7728` | **`0.3639`** | `0.3180` | **`0.00010`** | `0.141` (`0.77×`) | **`0.0014` (`0.13×`)** | **`0.9874`** | `0.82` | **`PASS`** |
| `AllPAD` (`oracle_grid`) | `top8_kdv13` (`0.25/0.0`) | **`0.9095`** | `0.8546` | `0.7768` | **`0.3725`** | **`0.3394`** | **`0.00005`** | `0.118` (`0.64×`) | `0.0013` (`0.12×`) | `0.9829` | `0.82` | **`PASS`** |
| `AllPAD` (`oracle_onsets`) | `top8_kdv13` (`0.25/0.0`) | `0.9754` | `1.0000` | **`0.8217`** | **`0.5000`** | `0.4184` | **`0.00007`** | `0.109` (`0.60×`) | `0.0026` (`0.24×`) | `0.9846` | `0.82` | **`PASS`** |
| `OOD Cute` (`90ch`, `e2e`) | `7m` legacy (`-1.75/2.5`) | `0.9099` | `0.8405` | **`0.8437`** | `0.3349` | `0.3186` | `0.00000` | `0.332` (`1.90×`) | `0.0137` (`2.39×`) | `0.9660` | `2.18` | `FAIL` |
| `OOD Cute` (`90ch`, `e2e`) | `7m` (`0.0 / 0.5`) | `0.9109` | `0.8405` | `0.8314` | `0.3524` | **`0.3281`** | `0.00031` | `0.130` (`0.75×`) | `0.0020` (`0.35×`) | `0.9846` | `1.33` | **`PASS`** |
| **`OOD Cute` (`90ch`, `e2e`)** | **`top8_kdv13` (`0.25/0.0`, Roll)** | **`0.9111`** | `0.8407` | `0.8295` | **`0.3800`** | `0.2999` | **`0.00014`** | `0.152` (`0.87×`) | **`0.0008` (`0.14×`)** | **`0.9881`** | `1.53` | **`PASS`** |
| `OOD Sweet3` (`32ch`, `e2e`) | `7m` legacy (`-1.75/2.5`) | `0.9115` | `0.8487` | **`0.8501`** | `0.2297` | `0.2832` | `0.00013` | `0.395` (`2.60×`) | `0.0336` (`5.56×`) | `0.9469` | `11.16` | `FAIL` |
| `OOD Sweet3` (`32ch`, `e2e`) | `pruned10m` (`0.0 / 0.5`) | `0.9136` | `0.8483` | `0.8335` | `0.2462` | **`0.3156`** | **`0.00006`** | `0.243` (`1.60×`) | `0.0107` (`1.77×`) | `0.9770` | `6.29` | `FAIL (xo)` |
| **`OOD Sweet3` (`32ch`, `e2e`)** | **`7m` (`0.0 / 0.5`)** | **`0.9152`** | `0.8487` | `0.8380` | `0.2486` | `0.3105` | `0.00022` | `0.203` (`1.33×`) | `0.0115` (`1.90×`) | `0.9833` | `4.40` | **`PASS`** |
| **`OOD Sweet3` (`32ch`, `e2e`)** | **`top8_kdv13` (`0.25/0.0`, Roll)** | `0.9149` | `0.8483` | `0.8324` | **`0.2602`** | `0.2707` | **`0.00013`** | **`0.181` (`1.19×`)** | **`0.0032` (`0.52×`)** | **`0.9875`** | `4.55` | **`PASS`** |

*(All `PASS` rows achieve `0` hold/hand violations, `0` SM collisions, `1.000` pack monotonicity, `max_same_panel_streak = 6`, and `Silence n_pred = 0`. CUDA cross-bucket superbatch coalescing + `L=3072` warm-graph reuse cut `OOD Sweet3` Stage-2 latency `-32.4%` [`208.37 → 140.88 s`, `28 → 7` captures, `0` evictions, `EXP-20261211-01`]; follow-up `AllPAD` sweeps confirm Stage-2 decoding sits at the `±1 bp` Pareto floor [`EXP-20261211-02`, `EXP-20261212-03`], leaving `stage1_placement` [`evF1@20 = 0.8624`, `620 bps` gap to `oracle_onsets 0.9754`] as the `#1` E2E bottleneck.)*

---

## 5. Discussion

1. **Why log-mel ITGPT beat log-mel DDCL (`C10`):** Our 2×2 grounding matrix reveals that log-mel DDCL on Dataset A was largely a metadata/beat-grid model (`shuffle` drop `−0.0181`), whereas log-mel ITGPT grounded 6.6× more strongly in audio (`−0.1192`). Providing beat-aligned MERT repairs DDCL's audio pathway (`−0.1312`, 7.3×) and collapses the architecture gap on homogeneous Fraxtil, while full-song Transformer attention still provides an edge on higher-diversity multi-pack charts (`D-final`) and scales smoothly to `1,713` charts.
2. **Why `shuffle` is the architecture-agnostic grounding metric (`C9`):** Under `zeros`, MERT-LSTM/DDCL-MERT collapses completely because zeroed inputs push Conv/LSTM biases off-manifold, whereas ITGPT-MERT's RMSNorm + residuals gracefully fall back to a prior template (and adding `silence_negative_prob=0.04` eliminates `zeros` template hallucinations `35,462 → 0` FPs across all checkpoints, `EXP-20261128-03`). Distribution-preserving `shuffle` keeps activations in-distribution and cleanly measures audio steering across architectures.
3. **Training signals & data > extra architecture parameters (`C12`, `C13`, `C14`):** Fourteen extra-parameter architectural probes (`EXP-20261127-03`: RoPE at level6, SwiGLU, sub-beat skip/refinement heads, multiscale conv heads, delta features), scaling capacity to `d_model=384, n_layers=8` (`0.84836`, `EXP-20261128-03`), and explicit normalized `use_song_progress` conditioning (`0.84623`, `intro 0.8095`, `zeros −0.08487`, `EXP-20261128-04`) were cleanly falsified relative to `d_model=256, n_layers=6` (`0.84974`), whereas zero-inference-cost representation and training-signal upgrades delivered massive cumulative gains. In particular, auditing sparse-chart (`<=8`) `+15.2%` over-prediction exposed a clean mechanism: per-chart global soft-Dice scales positive gradients ~9× stronger on sparse charts (where ~98% of steps are quarters/8ths), whereas dropping Dice completely (`Soup_F_H_I`, `0.7873`) collapsed `24th` triplet recall (`−9.6 pp`). Restricting Laplace-smoothed soft-Dice strictly to `16th_off` + `24th` slots (`dice_slot_scope="fine_subdiv"`, zero-gated when a chart has no fine subdivisions, `EXP-20261128-01`) resolved the Pareto tradeoff completely — pushing a single checkpoint (`Arm K`) to **`0.7904` F1@0.50 / `0.8130` `evF1` / `7,549` errors (`−397` vs Arm C)** while simultaneously lifting `<=8` (`0.7402`), `8th` (`0.7964`), `16th_off` (`0.6706`), `24th` (`0.3889`), and audio grounding (`shuffle −0.1466 / zeros −0.1593`).
4. **Scale unlocks cross-corpus zero-shot and intro generalization (`C11`, `C14`):** Scaling `ITGPT-MERT` to `1,713` non-Fraxtil charts lifts frozen `48v` to **0.8649** (`16th_off +3.57 pp`, `24th +5.64 pp`), beats in-domain Fraxtil MERT mean **zero-shot** (`0.7787` / `0.8034` `evF1`), and after fine-tuning boosts Fraxtil `intro` F1 by **+6.8–8.4 pp** (`0.670 → 0.738–0.754`).
5. **Continuous-time `M-event-20ms` exposes fractional-BPM artifacts and raw-audio parity (`C15`, `C16`):** Exact-slot `M-slot48` penalizes `tsunamix_iii/isis`'s 31 fractional-BPM gimmicks by `−33 pp` vs continuous-time ±20 ms `evF1` (`0.3274` vs `0.6564`). On raw audio without `.sm` beats, raw Beat This! (`foscarin2024beatthis`) suffers a ~13 ms MIR-annotation phase lag (`0.5804` ±20 ms `evF1`), mid-song octave flickers (`0.5×/1×/2×`), medley fragmentation, and 4-beat bar-phase misalignment (`index % 4 != 0`) into ITGPT's `level2` bar chunks. Fixing all four via octave-folded global/piecewise lattice regularization (`BeatF1@70ms 0.7965 → 0.9254`), Beat-0 `[-5 ms, 0)` preservation + per-section zero-lag attack snapping, and downbeat bar-phase alignment lifts raw-audio ±20 ms `evF1` by **`+24.00 pp`** — **surpassing oracle `.sm` beat grids across all models (`Arm K 0.8204` = `101.0%` at `100.5%` density, zero-shot `1,713t 0.8196` = `102.2%`, `Arm C 0.8193` = `101.4%`)** by matching clean `.sm` grids within `0.2–0.6 pp` while outperforming noisy/gimmick human grids (`isis +19–21 pp`, `right_osiris +3.3–3.9 pp`).
6. **Why dense/event/AR-on-times tracks were diagnostic rather than primary (`C3`):** K-query event prediction hit a ~31% oracle ceiling (`EXP-20260606-11`), dense TCNs plateaued at `+0.414` event skill (`EXP-20260824-01`), and AR-on-times `Dense(max_patches)` pointers passed single-song overfit while being 99.96% audio-blind (`EXP-20260804-05`), directly motivating `M-grounding`.
7. **Curing Stage-2 ITGPT audio blindness & free-run hold collapse (`C17`, `C18`):** Reference-faithful ITGPT (`omalley2026itgpt`) cross-attention fails to align autoregressive step `t` with `audio_ctx[t]` on 81 songs, overfitting symbolically while `shuffle HoldAcc` reads `+0.09 pp`. Providing explicit leak-free causal `hold_state_input`, pre/post onset MERT attack-sustain, and gated step-aligned audio fusion breaks `0.4013` `HoldAcc`, cuts unconstrained violations to `0`, and delivers `−8.19 pp` (`ITGPT`) to `−13.33 pp` (`DDCL-MERT`) hold grounding.
8. **Why Joint All-PAD (`925t/94v`) + 3-family ensembling outperforms Dataset-A specialization (`C19`, `C20`):** Across `94v`, `69.0%` of `single->single` errors rank exact GT second (`Top-2 = 0.7988`) with low mirror symmetry (`19.1%`), so diverse `DDCL-MERT + ITGPT-MERT + DDC-LSTM` probability ensembles (`AllPAD_3fam_8m_d3`) break binary routing ties (`0.5597 → 0.5760` `94v`, `0.5510 → 0.5689` `49v`, `0.5714 → 0.5856` zero-FT `45v`).
9. **Why `1.5×` rare-kind weighting is load-bearing in marginal `note_kind_aux` (`C20`):** Unweighted 5-way marginal CE (`D4` `[1,1,1,1,1]`) is dominated by single taps (`81.4%` of steps), duplicating standard 256-way CE and dropping `HoldAcc` (`0.4039` vs `D3` `0.4169`) and `JumpAcc` (`0.1524` vs `0.1658`), whereas `1.5×` weighting on `jump_or_hand` and `hold_start` specifically recovers `itl_online_2026` (`+2.35 pp Hold`) and `challenge` holds (`+2.26 pp`) while pairing cleanly with `D1` in `AllPAD_3fam_8m_d3`.
10. **Why causal Motif v2 + MERT-Accent transforms all 3 Stage-2 families (`C21`, `C22`):** Charting conventions repeat local arrow motifs verbatim or under Klein-4 symmetries (`V_4`) whenever musical phrases repeat (`73.4%` of `94v` steps have multiple near-best matches, and `16.9%` follow `D↔U` or `rot180` transforms), while `T=0.90` kind-preserving decoding restores natural hold/jump density with `0` violations. Even zero-raw-audio `DDC-LSTM` (`C5v2`, `3.65M`, `include_step_audio=False`) leaps `+9.6 pp` (`0.6458`) when given causal Motif v2 + MERT-Accent + `use_ddc_aux_head_skip`, giving clean architectural diversity alongside `DDCL-XL` (`0.6520`) and `ITGPT-Large` (`0.6239`) (`Grand3F 0.6610`).
11. **Why Pure-Pad Stage-1 `AllPAD` `Arm 1` completes end-to-end production quality (`C23`):** Removing non-pad keyboard charts (`mizuki_s_simfiles`) and calibrating Stage-1 hold heads (`-4.5` bias, `dice=0.05`, `lr_mult=5.0`) alongside `silence_negative_prob=0.02` eliminates silent hallucinations (`46,056 → 0`), hits `0.7995` `94v` (`0.8096` `49v`, `0.7124` `Intro`), and couples seamlessly with `Ens4-3Fam` to produce `18/18` clean `.sm` charts across all 5 dance packs.
12. **Why ITG2 `-9 ms` sync normalization and `5×` data unlock `.stems48` (`C24`, `C25`):** Modern ITG community packs split cleanly between Null (`0 ms`) and ITG2 `-9 ms` sync (`27/39` expansion packs); without `+0.009 s` alignment, `±20 ms` onset supervision blurs across a `9 ms` gap. Normalizing sync to `-9.48 ms` (within `0.09 ms` of `AllPAD val -9.39 ms`) and expanding `409 → 1,859` songs flips HT Demucs `.stems48` from overfitting on `409` songs to lifting `evF1@20ms` across all three splits (`+16` to `+34 bps`), while zero-training audits confirm `0` Stage-1 `meter` leakage and show `90.4%` of remaining `8m` placement errors are Bayes-calibrated `4th/8th/16th` stylistic choices (`NOTE-20261211-01`, `NOTE-20261212-01`).
13. **Cross-stage SSL asymmetry & the Stage-2 `polyloss_eps` split (`C25`, `C26`):** Pretrained music backbones specialize sharply by stage and architecture: `OMAR-RQ + MuQ` leads Stage-1 placement, whereas `OMAR-RQ` regresses Stage-2 selection (`1.1591` NLL), where `MuQ` leads Transformer/GLA/DeltaNet/DDCL-Attn2 and `MERT` remains complementary for `k4_ddcl`. Similarly, `PolyLoss` (`leng2022polyloss`) splits cleanly by inductive bias: `polyloss_eps=0.5` is required for Transformer/GLA/DeltaNet while `0.0` is required for DDCLs (`+92 bps` regression at `0.5`).
14. **Why Fresh+KD hybrid ensembles outperform pure-KD replacement & why cross-attention leads Roll prediction (`C27`):** `KDv13` lifts every solo Stage-2 student (`-94` to `-280 bps`, `k4_deltanet_kdv13 0.7748`), yet keeping `52.8%` Fresh (`0`-KD) teachers alongside `47.2%` `KDv13` students beats pure-KD replacement by `-12..15 bps` OOF NLL (`pruned10m 0.734081` & `top8_kdv13 0.734629` vs `swap7_kdv13 0.735545`) because distilled students inherit correlated teacher biases. On Klein-4 Roll (`4...3`) prediction, cross-attentive `k4_itgpt` (`PR-AUC 0.2243 / ROC-AUC 0.7464`) decisively outperforms recurrent `k4_deltanet`/`k4_gla` because roll placement depends on broader sustain-phrase audio context.
15. **Why scalar NLL alone hides ergonomic failures & why Stage-1 placement is the `#1` remaining bottleneck (`C28`, `C29`):** Under `M-e2e-11g`, both legacy `-1.75/2.5` crossover bonuses and uncalibrated `pruned10m` (`0.734081`, all-time best NLL) failed Blind OOD `Sweet3` `crossover <= 1.45×` (`1.60–2.60×`). Strictly ID-only decode recalibration (`top8_kdv13` @ `xo_p=0.25 / db=0.0`) cleared `11/11` guardrails across all 3 benchmarks (`Cute 0.9111`, `Sweet3 0.9149`, `XO 1.19×`, `Candle 0.52×`, `oracle_onsets HoldF1 0.5000`), while 3-mode attribution confirms `stage1_placement` (`620 bps` gap to `oracle_onsets 0.9754`) now accounts for the vast majority of remaining E2E loss.

---

## 6. Conclusion and Future Work

Beat-aligned multi-layer pretrained music representations (`li2024mert`), causal hold-state & audio-aligned Stage-2 modeling, zero-inference-cost training signals, and architecture-agnostic audio-grounding diagnostics (`M-grounding`) deliver decisive gains across **both** stages of DDR/ITG chart generation:
- **Stage 1 (step placement):** Lifting DDCL (`+7.07 pp`) and ITGPT (`+6.93 pp` from scratch / `+8.00 pp` transferred to **`0.7904` F1@0.5 / `0.8130` `evF1` / `7,549` errors**) on Dataset A, scaling monotonically to **`0.8649`** (`0.8629` with `0/0/0` silence FPs) on `1,713`-chart community data, and scaling further via ITG2 `-9 ms` sync-normalized `D-padexp` (`1,859` songs / `6,468` charts) + Tri-SSL (`OMAR-RQ`+`MuQ`+`MERT`) + `.stems48` to **`0.8594` solo (`s1_unet_deltanet_kdv10`) / `0.8650` 5-fold OOF F1 (`8m` 4-arch ensemble, `0` `meter` leakage)** while **surpassing oracle `.sm` beat grids end-to-end on raw audio (`AllPAD +79..107 bps`, Dataset A `0.8204` Arm K `101.0%` oracle; `BeatF1@70ms 0.9254`)**.
- **Stage 2 (256-class step selection + Roll head) & E2E Blind OOD:** Curing ITGPT's `+0.09 pp` audio blindness (`HoldAcc 0.4013`), eliminating `100%` of unconstrained free-run hold violations, advancing from Motif v2 `Grand3F` (`0.9318` Loss) to **Klein-4 4-family `6,468`-chart scaling + `.eval()` Pass-1 SS + `hdur_only` + `KDv13` Fresh+KD MetaStackers (`pruned10m 0.7341`, compact `top8_kdv13 0.7346`, 2m Klein-4 Roll `BCE 0.3424`)**, clearing **`11/11` E2E guardrails across `AllPAD 94v+2` (`0.9134`, `HoldF1 0.3639`, `oracle_onsets HoldF1 0.5000`, `0.82 s/ch`) and strictly untouched Dual-Pack Blind OOD (`Cute 0.9111 / HoldF1 0.3800`, `Sweet3 0.9149 / XO 1.19× / Candle 0.52×`; non-roll `7m` `0.9139 / 0.9109 / 0.9152`)** with CUDA superbatch coalescing (`-32.4%` `Sweet3` Stage-2 latency) and one-command versioned generation presets (`configs/generation/champion.json`).

**Future work:** (1) drafting the camera-ready manuscript + generating paper figures (`F-pipeline`, `4`-point + `5×` scaling curves, Stage-2 `M-grounding` bars, and `AllPAD` / Blind OOD 11-guardrail comparisons), (2) closing the `#1` remaining E2E bottleneck (`stage1_placement`, `620 bps` gap to `oracle_onsets`), and (3) multi-author evaluation on `D-itg`.

---

## Appendix

- Paper ledger (citations, claims, datasets, metrics): [PAPER_LEDGER.md](PAPER_LEDGER.md)
- BibTeX: [paper.bib](paper.bib)
- Pipeline: [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md)
- Experiment log (authoritative): [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)
- Design reasoning: [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md)
- Onset metrics: [ONSET_METRICS.md](ONSET_METRICS.md)
- Config references (seed 42 / `123`): `configs/ddc/{ddcl,itgpt}_placement_fraxtil*.json`, `configs/ddc/itgpt_mert_placement_ladder_{50t,200t,300t}_50v.json`, `configs/stage1/itgpt_mert_placement_final_full_cosine32_l2_6_10_16_ema_density_specaug_keep0_beataux015_dice005_pw125.json`, `configs/ddc/itgpt_mert_placement_allpad_*.json`, `configs/ddc/s1_*_padexp*.json`, `configs/selection/{ddc,ddcl,itgpt}_selection_fraxtil_orig.json`, `configs/selection/*_allpad_*.json`, `configs/selection/*motif*.json`, `configs/selection/k4_*_padexp*.json`, `configs/generation/{default,champion,fast}.json`
