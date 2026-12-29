# Corpus expansion v2 plan — staged multi-genre scaling, quality gates & unified manifest

**Status:** Locked design spec (2026-12-28)
**Scope:** Two-wave add-on corpus expansion (`2,243 -> ~4,000 -> ~5,500` clean unique songs) on top of existing audited feature caches, unified multi-root manifest with pack/charter caps, strict pad-legality + per-song sync admission gates, dual-tier fast evaluation funnel, and quantitative Wave-1 -> Wave-2 scaling ROI gate.

**Related:** [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) · [DATASET_PREP_PIPELINE.md](DATASET_PREP_PIPELINE.md) · [TRAINING_DATA_SETUP.md](TRAINING_DATA_SETUP.md) · [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) · [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md)

---

## 1. Locked design decisions

| Branch | Locked Decision | Rationale |
| --- | --- | --- |
| **Target scale & cadence** | **Two staged waves:** Wave 1 adds **`+1,500–2,000`** clean non-ITG songs (`-> ~4,000` total) + quantitative ROI gate before Wave 2 (`+1,500` `-> ~5,500` total). | Current `8–19M` models sit right at the data-capacity knee (`~0.22` raw / `<1` K4-equiv steps/param on `3.49M` steps): Stage-2A overfits at Ep 5/12 and non-KD Stage-2B `k4_gla` memorizes `+12` aux dims ([EXP-20261227-01](experiments/2026-12-27/EXP-20261227-01.md)). `5,000–6,000` songs (`~8–10M` steps) closes both gaps without exceeding Colab/Drive practicality (`~350–400 GB`). |
| **Corpus architecture** | **Add-on + unified clean manifest:** Keep all existing `2,243` audited songs & cached features untouched (zero wasted re-extraction; `multigenre__mert_l2_6_10_16.tar` already lives on Drive at `22.7 GB`), stage Wave 1/2 in a new root (`data/multigenre_v2/`), and enforce pack/charter caps & genre balancing via a single unified manifest + sampling weights. | Existing `1,859` `padexp` songs already fill the `~35%` core DDR/ITG/EDM bucket at `~5,500` total songs and hold `~140–160 GB` of verified `44.1 kHz` caches. |
| **Sourcing workflow** | **Hybrid:** Curated, non-overlapping candidate pack shortlist from `itgpacks.com` / `itgdb.s1sh.xyz`, Zenius-I-vanisher, and StepMania Online across the 5 non-ITG genre buckets, gated strictly by automated audit tooling. | Avoids keyboard dumps, mis-synced rips, and duplicate songs already in `AllPAD`, `pad_expansion`, `multigenre`, `ood_cute`, `ood_sweet3`, or `ood_multigenre`. |
| **Admission gates** | **Strict pad-only + per-song sync + diversity telemetry:** Extend `src/stepcovnet/slot48/pack_audit.py` (via `src/stepcovnet/slot48/pack_ergonomics.py`) with (1) pad-legality / anti-keyboard filter, (2) per-song sync outlier rejection (`|flux_ms - pack_med| > 15 ms`), (3) single-difficulty cap (`<= 15%` of new wave), and (4) live diversity/quota dashboard (`src/stepcovnet/slot48/corpus_manifest.py`). | Calibrated on live corpus: clean pad charts have `<= 0.95%` hand rows vs `46–50%` in excluded keyboard packs (`mizuki_s_simfiles`); per-song sync filtering eliminates `±20 ms` outlier tracks inside clean packs ([NOTE-20261221-02](notes/2026-12-21/NOTE-20261221-02.md)). |
| **Canonical feature stack** | **Canonical `44.1 kHz` + `float32` MERT / `fp16` OMAR-RQ & MuQ parity (8 streams):** `.omar_rq.npy` (`fp16`), `.muq.npy` (`fp16`), `.mert_l2_6_10_16.npy` (`float32` on disk per Colab policy; cast to `fp16` in host RAM via `mert_cache_dtype="float16"`), `.spectral48_44k.npy`, `.stems48_44k.npy`, `.accomp_hpss48.npy`, `.chroma.npy`, `.beat_this_act.npy`. Reuse existing `multigenre__mert_l2_6_10_16.tar` on Drive; drop legacy `22.05 kHz` / `superflux48` / `struct_bar` on Wave 1/2. | Ensures 100% uniform coverage across Tri-SSL Stage-1, `stems48_44k` Stage-2A, and `k4_ddcl_mert` / `drum_local_sim` / `chroma_contour_sim` Stage-2B without wasting storage on retired features. |
| **Splits & fast eval funnel** | **Dual-tier benchmarks + 3-tier funnel:** Keep legacy 5-suite + `228v` **100% frozen**; add offline `val_v2` (`~250–300` songs, `<45s`), compact `~100`-song stratified E2E ID screen (1-seed, cached Stage-1), and compact `~120`-song (`10–12`-pack) `blind_ood_v2` run **only** on final promotion candidates (optionally offloaded to Colab T4). Fit meta-learners on pack-grouped OOF over training/meta splits, never `67` val songs. | Eliminates the `+28.07 bps` `67`-song combiner OOD reversal ([EXP-20261228-02](experiments/2026-12-28/EXP-20261228-02.md)) and cuts val variance `~2.3×` while keeping iteration fast and avoiding local GPU contention. |
| **Extraction compute** | **Hybrid 0-CU-first:** Preprocessing, `pack_audit`, `beat_this_act`, `spectral48_44k`, and `chroma` locally (`0 CU`); heavy GPU extractors (`HT Demucs` `stems48_44k` + `accomp_hpss48`, `OMAR-RQ`, `MuQ`, `MERT float32`) sharded on Colab T4/L4 directly into Drive archives (or overnight on local GPU when idle). | Maximizes Colab CU efficiency while leveraging `810 GB` free local WSL ext4 space. |
| **Retraining sequence** | **Clean two-step Wave-1 retrain:** Step 1 trains exact-twin architectures (`10–19M` S1 retiring legacy `22k`, regularized S2A, `15–16M` S2B with `drum_local_sim` + `chroma_contour_sim` + KD) to measure unconfounded data-scaling ROI; Step 2 tests optional hold/jump style conditioning (with dropout for zero-knob default) as a single-factor upgrade. | Isolates pure data-scaling gains from architectural/conditioning confounds before committing Wave 2. |

---

## 2. Baseline corpus inventory snapshot (2026-12-28)

Excluding `mizuki_s_simfiles`, `edit` charts, and permanent holdouts:

| Source Root | Train Songs | Train Charts | Train Steps | Val Songs / Charts | Packs | Key Skew / Gap Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `data/final_data` | `280` | `515` | `247,904` | `29 / 49` | `2` | `itl_online_2026` (`221` train) is Challenge-only |
| `data/literature_fraxtil_orig` | `81` | `405` | `155,948` | `9 / 45` | `3` | Full 5-diff pad gold standard |
| `data/pad_expansion` (clean) | `1,498` | `5,548` | `2,473,410` | `0 / 0` | `39` | `tech_spectrum_super` (`224`) + heavy ITG `b>=16` intro skew |
| `data/multigenre` (clean) | `384` | `1,714` | `613,599` | `29 / 134` | `11` | `55%` from `jbean_originals_2021–2023`; `0/25` local train MERT sample |
| **Current Combined (`multigenre`)** | **`2,243`** | **`8,182`** | **`3,490,861`** | **`67 / 228`** | **`55`** | `~83.3 h` unique audio; `~83%` ITG/pad vs `~17%` multi-genre |

**Protected zero-leakage corpora (never admitted into train):**
- Legacy ID Val: `AllPAD 94v` (`38` songs / `94` charts) + `ID MG` (`29` songs / `134` charts)
- Legacy Blind OOD: `fraxtil_s_cute_charts` (`18` songs), `sweet_arrows_and_hella_steps_vol_3` (`27` songs; `vol_1` and `vol_2` under `data/literature_fraxtil_exp/` are also excluded from training), `data/ood_multigenre` (`86` songs / `5` packs)
- Playtest benchmark: `Vocaloid Party` (`26` songs, `10` permanent holdout IDs excluded in configs)

---

## 3. Target quotas & breakdown (Wave 1 -> Wave 2)

### 3.1 Musical genre / acoustic domain targets

| Bucket ID | Acoustic / Musical Domain | Current (`2,243`) | Wave-1 Add (`+1,750`) | Wave-1 Total (`~4,000`) | Wave-2 Target (`~5,500`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `electronic_itg` | Core DDR / ITG / EDM / Dance / Hardcore / Eurobeat | `~1,750` (`78%`) | `+100` | `~1,850` (`46%`) | `~1,925` (`35%`) |
| `pop_vocaloid_anime` | Pop / Synthpop / J-Pop / K-Pop / Vocaloid / Anime | `~135` (`6%`) | `+550` | `~685` (`17%`) | `~1,100` (`20%`) |
| `rock_metal_punk` | Rock / Metal / Pop-Punk / Indie / Alternative | `~90` (`4%`) | `+400` | `~490` (`12%`) | `~825` (`15%`) |
| `hiphop_rnb_funk` | Hip-Hop / R&B / Funk / Disco / Soul | `~70` (`3%`) | `+250` | `~320` (`8%`) | `~550` (`10%`) |
| `acoustic_piano_vgm` | Acoustic / Piano / Classical / Jazz / Orchestral / VGM | `~90` (`4%`) | `+250` | `~340` (`9%`) | `~550` (`10%`) |
| `world_chiptune_edge` | World / Latin / Chiptune / Multi-BPM / High-BPM Edge | `~108` (`5%`) | `+200` | `~308` (`8%`) | `~550` (`10%`) |

### 3.2 Structural, difficulty, ergonomics & concentration quotas

- **Pack & charter concentration caps (enforced in `corpus_manifest.py` via song weights):** No single pack `> 5.0%` (`max_pack_share=0.05`) and no single author/charter `> 8.0%` (`max_charter_share=0.08`) across `>= 120` packs.
- **Difficulty spread:** `>= 80%` multi-difficulty (`>= 3` diffs) on new Wave 1/2 songs; hard cap on single-difficulty songs **`<= 15%`** (`--max_single_diff_share 0.15`). Target chart share: Challenge `22–25%`, Hard `20%`, Medium `20%`, Easy `18–20%`, Beginner `15–18%`.
- **Pad-legality / anti-keyboard admission gates (calibrated against clean pad vs `mizuki_s_simfiles`):**
  - `hand_press_rate <= 0.03` (clean pad max `0.95%` vs Mizuki `46–50%`),
  - `fast_jack_100ms_rate <= 0.08` (same-panel `< 100 ms` repeat rate),
  - `dump_sub80ms_rate <= 0.55` (`dt < 80 ms` step fraction; clean `AllPAD`/`multigenre` `p95 <= 0.12` vs Mizuki `0.74+`),
  - `single_meter_only <= 16`.
- **Per-song sync outlier gate:** In addition to pack-level Null vs ITG2 (`-9 ms -> +9 ms`) classification (`IQR <= 15 ms`), reject individual songs with `|flux_peak_ms - pack_median| > 15.0 ms` (`song_sync_outlier`).
- **Acoustic & rhythmic edge-case targets across combined corpus:**
  - Immediate intros (`first_note_beat < 8`): `>= 40%` of songs (up from `~26–30%`),
  - BPM distribution: `< 105 BPM` `15%` · `105–145 BPM` `45%` · `145–185 BPM` `30%` · `>= 185 BPM` `10%`,
  - Hold-rate spread: low (`< 6%`), standard (`6–15%`), and freeze-heavy (`>= 15%`) present inside each major genre bucket,
  - Triplet-active (`12th/24th`) songs `>= 15%`; musical `32nd`-active songs (Challenge / hardest chart) `>= 10%`.

---

## 4. Curated Wave-1 candidate pack shortlist (zero overlap with existing 55+ packs)

All candidates below were cross-checked against every bundle currently in `data/{final_data,literature_fraxtil_orig,literature_fraxtil_exp,pad_expansion,multigenre,ood_multigenre}`. Every candidate still passes through `scripts/audit_and_ingest_packs.py` before admission (any pack failing bandwidth, sync IQR, or pad-legality is rejected automatically).

| Target Bucket | Candidate Pack / Series | Primary Source | Expected Style / Why It Fills a Gap | Admission Watch-Outs |
| --- | --- | --- | --- | --- |
| `pop_vocaloid_anime` | **Ben Speirs' SPEIRMIX** (*GALAXY*, *RESPECT*, *WEEBMIX*) | Zenius-I-vanisher | Full Beginner–Challenge pad spreads across western pop, rock, show tunes, anime, VGM; non-blank intros, strong jump/hold variety | Check per-song sync variance & audio bandwidth on older entries; cap per-author weight at `<= 8%` |
| `pop_vocaloid_anime` | **Jubo's OtakuVibes / Otaku's Dream Pad Mixes** | Otaku's Dream / ZIv | Explicit 4-panel pad mixes of Anime, J-Pop, Vocaloid with full lowers | Verify Pad Mix editions only (exclude older KB-only mixes via `pack_ergonomics`) |
| `pop_vocaloid_anime` | **Vocaloid Project Pad Pack Vols. 1, 2, 3, 5, 6** (Gpop & Friends) | StepMania Forums / ITGdb | Directly extends `4th` (already in `final_data`) with full-diff pad Vocaloid charts | Dedup against `final_data` + `Vocaloid Party` holdouts |
| `pop_vocaloid_anime` | **Highflyer's Korean Air** & curated full-lower K-Pop pad packs | ITGpacks / SMO | K-Pop pop/dance hooks, rapid vocal phrasing, immediate intros | Filter out expert-only packs via `--max_single_diff_share` |
| `pop_vocaloid_anime` | **Dr. Ulator's RxSteps Series** | ITGpacks / ZIv | Western pop/rock/rap, clean toes-only pad ergonomics with graded lowers | Standard bandwidth + sync check |
| `rock_metal_punk` | **Rock Out!** (Rikame's Simfiles) | SMO / ZIv | Classic & modern rock with full lower difficulties, live drums | Check `44.1 kHz` HF bandwidth cutoff on legacy MP3s |
| `rock_metal_punk` | **Saitama's Starter Weapon** & **Ultimate Weapon** | ITGpacks / ITGdb | Guitar-driven synth-rock & metal arrangements (`Starter` supplies lowers) | Verify `fast_jack` & `dump_sub80ms` gates on highest diffs |
| `rock_metal_punk` | **Official DDR Arcade / Console Mixes** (DDR EXTREME / SuperNOVA / X–A3 / World licensed tracks) | Zenius-I-vanisher | Authentic 5-diff DDR pad choreography across rock, pop-punk, pop, hip-hop, classical crossovers | Strict bandwidth (`>= 44.1 kHz`) + Null/ITG2 sync check; dedup songs across mixes |
| `rock_metal_punk` | **ITGpacks Rock / Indie / Punk Full-Lower Packs** (filter Target Diff start `1–3` on `itgpacks.com`) | `itgpacks.com` / `itgdb.s1sh.xyz` | Broadens charter diversity beyond `pop_punk_and_pals` (`1.97%` holds) and `squirrel_metal_2` | Confirm diverse hold rates (`6–20%`) across rock charters |
| `hiphop_rnb_funk` | **SpeakToMeBones' Custom Disco/Funk/Nu-Disco Packs** | ITGpacks / Community | Disco, nu-disco, funk, R&B (`95–125 BPM` syncopated pad grooves) | Standard sync & bandwidth check |
| `hiphop_rnb_funk` | **ITGpacks Hip-Hop / R&B / Funk Full-Lower Releases** | `itgpacks.com` / ZIv | Extends `zib_s_hip_hop` (`24` songs) & `summer_vibes` `1–4` in `75–115 BPM` halftime regime | Watch for halftime BPM grid accuracy + `44.1 kHz` audio |
| `acoustic_piano_vgm` | **Tech-Bit Adventures Vols. 1, 2, 3** | ITGpacks / Reddit | Full-difficulty VGM & chiptune remixes, melodic/piano synth leads, clean pad tech | Dedup against `vgmixtape` |
| `acoustic_piano_vgm` | **Curated VGM / Piano / Jazz-Hop / Classical Pad Packs** | ZIv / `itgpacks.com` | Extends `classical_classics` (`30` songs) with drumless intros, chimes, descending piano runs, `12th/24th` swing | Strict per-song sync gate (acoustic/rubato tracks often have loose manual offsets) |
| `world_chiptune_edge` | **80s Greatest Hits / Decade Era Pad Packs** + **World / Latin / Chiptune Full-Lower Packs** | ITGpacks / ZIv | Broad acoustic & rhythmic variety (classic synth, Latin syncopation, chiptune transients, multi-BPM) | Cap single-diff packs `<= 15%`, check HF bandwidth |

**Reserved for `blind_ood_v2` (`10–12` completely held-out packs, `~120` songs total, never placed in `train`):**
Hold back **2 unseen packs per non-ITG genre bucket** (`10` packs) plus **2 unseen electronic/pad packs** (`~10–12` songs each after audit) inside `data/blind_ood_v2/`, verified disjoint by `normalized_id`, `(artist, title)` slug, and audio SHA-256 against all training and legacy validation roots.

---

## 5. Dual-tier split policy & fast evaluation funnel

1. **Legacy frozen benchmarks (untouched for apples-to-apples & paper tables):**
   - `228v` offline val (`38` AllPAD + `29` ID MG), 5-suite canonical E2E (`AllPAD`, `ID MG`, `ood_cute`, `ood_sweet3`, `blind_mg_ood`).
2. **Expanded v2 splits:**
   - **`val_v2` (`~250–300` songs, `>= 25` packs):** Stratified song-grouped ID validation covering legacy `228v` + `~180–230` Wave-1 songs across all 6 buckets.
   - **`blind_ood_v2` (`~120` songs, `10–12` unseen packs):** Pack-disjoint multi-genre Blind OOD suite with balanced hold/jump styles (`~20` songs/bucket).
   - **Meta-learning OOF pool:** Stage-2 MetaStacker and any future Stage-1 combiner train exclusively on **5-fold pack-grouped OOF predictions** over `>= 500` pack-disjoint songs (or full training split), never on `67` val songs.
3. **3-tier fast evaluation funnel (high confidence without blocking local GPU):**
   - **Tier 0 (offline, `< 45 s` on GPU/TPU):** `val_v2` Stage-1 `M-slot48` / BCE / HoldAct AUC and Stage-2 `K4-TTA NLL` + 5-fold OOF NLL prune weak runs immediately.
   - **Tier 1 (fast ID screen, `~5–8 min`):** `~100`-song stratified ID E2E subset (`AllPAD` + `ID MG` + `~30`-song stratified Wave-1 sample, 1-seed, cached Stage-1).
   - **Tier 2 (promotion gate ONLY, single-shot, optionally offloaded to Colab T4):** Full legacy 5-suite + `blind_ood_v2` (`N=8` Best-of-8, `Viol=0`, `SMCol=0`, `Mono=1.000`).

---

## 6. Canonical feature stack & hybrid extraction workflow

Every Wave-1/2 song extracts exactly **8 canonical streams** (`~85–95 MB/song` total: `float32` MERT + `fp16` OMAR-RQ/MuQ + `44.1 kHz` spectral/stems/accomp/chroma/beat_this), while `multigenre_clean` reuses its existing `multigenre__mert_l2_6_10_16.tar` (`22.7 GB`) Drive archive:

1. **Local CPU / light GPU (`0 CU`, run immediately after `audit_and_ingest_packs.py`):**
   - `.beat_this_act.npy` (`scripts/extract_beat_this_features.py`)
   - `.spectral48_44k.npy` (`scripts/extract_beat_sync_48slot_features.py --fullband_44k`)
   - `.chroma.npy` (`scripts/extract_chroma_features.py`)
2. **Colab T4/L4 sharded directly into Drive archives (or overnight local GPU when idle):**
   - `.stems48_44k.npy` (`scripts/extract_stems48_features.py`, `44.1 kHz` HT Demucs)
   - `.accomp_hpss48.npy` (`scripts/extract_accomp_hpss48_features.py`, `44.1 kHz` HT Demucs vocal-free `drums+bass+other` + 2D median Wiener HPSS from raw audio)
   - `.omar_rq.npy` (`fp16`), `.muq.npy` (`fp16`), `.mert_l2_6_10_16.npy` (`float32` on disk, never `fp16`) via `scripts/colab_extract_job.py` / `scripts/extract_mert_features.py`.
3. **Explicitly retired on Wave 1/2:** Legacy `22.05 kHz` `.spectral48.npy` / `.stems48.npy`, `.superflux48.npy`, `.struct_bar.npy`, `.transient_24f.npy`.

---

## 7. Operational CLI commands (audit -> unified manifest -> quota dashboard)

1. **Preprocess raw staged Wave-1 packs:**
   ```bash
   python scripts/preprocess_dataset.py --input-dir data/raw_multigenre_v2 --output-dir data/multigenre_v2 --workers 8
   python scripts/build_training_index.py --output-dir data/multigenre_v2 --val-fraction 0.12 --seed 42 --overwrite
   ```
2. **Run strict pad-legality + bandwidth + per-song sync + zero-leakage audit:**
   ```bash
   python scripts/audit_and_ingest_packs.py \
     --data_root data/multigenre_v2 \
     --protected_roots data/final_data data/literature_fraxtil_orig data/literature_fraxtil_exp data/pad_expansion data/multigenre data/ood_multigenre data/blind_ood_v2 \
     --exclude_normalized_ids hold_release_rakshasa_and_carcasses news_39 pantomime splatter_party the_daughter_of_evil the_rampage_of_hatsune_miku the_servant_of_evil toluthin_antenna viva_happy vrosteroid zombie_maker \
     --apply_sync_shift \
     --max_song_sync_outlier_ms 15.0 \
     --max_single_diff_share 0.15 \
     --output_clean_index data/multigenre_v2/training_index_clean.json \
     --report_json logs/audit_multigenre_v2.json
   ```
3. **Build unified clean manifest + pack/charter caps + strict target gate + live quota dashboard:**
   ```bash
   python scripts/build_unified_corpus_manifest.py \
     --sources final_data=data/final_data/training_index.json \
               fraxtil_orig=data/literature_fraxtil_orig/training_index_standard.json \
               pad_expansion=data/pad_expansion/training_index_clean.json \
               multigenre=data/multigenre/training_index_clean.json \
               multigenre_v2=data/multigenre_v2/training_index_clean.json \
     --protected_roots data/ood_multigenre data/blind_ood_v2 \
                       data/literature_fraxtil_exp/fraxtil_s_cute_charts \
                       data/literature_fraxtil_exp/sweet_arrows_and_hella_steps_vol_1 \
                       data/literature_fraxtil_exp/sweet_arrows_and_hella_steps_vol_2 \
                       data/literature_fraxtil_exp/sweet_arrows_and_hella_steps_vol_3 \
     --exclude_bundles mizuki_s_simfiles \
     --exclude_normalized_ids hold_release_rakshasa_and_carcasses news_39 pantomime splatter_party the_daughter_of_evil the_rampage_of_hatsune_miku the_servant_of_evil toluthin_antenna viva_happy vrosteroid zombie_maker \
     --max_pack_share 0.05 \
     --max_charter_share 0.08 \
     --strict_caps \
     --target_songs 4000 \
     --strict_target \
     --output_manifest data/unified_v2_manifest.json \
     --report_json logs/corpus_v2_quota_dashboard.json
   ```

---

## 8. Wave-1 retraining sequence & Wave-1 -> Wave-2 quantitative ROI gate

1. **Step 1 — Unconfounded Wave-1 exact-twin retrain (`~4,000` songs):**
   - **Stage 2A (`8.3M` Bi-Conformer):** Retrain with canonical `MuQ + stems48_44k + accomp_hpss48 + s1grid` to verify Ep-5 overfitting clears and `val_v2` NLL improves.
   - **Stage 2B (`15–16M` 4-family ensemble + KD + `drum_local_sim` + `chroma_contour_sim`):** Retrain ITGPT, DeltaNet, GLA (testing non-KD memorization closure), DDCL-Attn2, and DDCL-MERT (now with full `multigenre` MERT coverage); refit MetaStacker on pack-grouped OOF.
   - **Stage 1 (`10–19M` 3-family `44.1 kHz` `tr_dim=88` + `intro25+spdrop50`):** Retrain UNet-DeltaNet, Axial2D, and Conformer across the unified `~4,000`-song `44.1 kHz` corpus, retiring legacy `22.05 kHz` anchors while preserving 2-family `HoldAct`.
2. **Wave-1 -> Wave-2 Go/No-Go ROI Gate:** Greenlight Wave 2 (`+1,500` songs `-> ~5,500` total) **if and only if** Wave 1 clears all three bars:
   - **Stage-2B scaling:** `>= 15–20 bps` reduction in 5-fold OOF NLL on locked `228v` (and `val_v2`), with non-KD `k4_gla` `drum_local_sim` overfitting closed,
   - **Stage-2A generalization:** Lower `val_v2` NLL with Ep-5 memorization gap reduced/eliminated,
   - **End-to-end generalization:** Positive Blind OOD E2E improvement across legacy 3-OOD and `blind_ood_v2` (`Viol=0`, `SMCol=0`, `Mono=1.000`) with `0` legacy ID/ITG regression.
3. **Step 2 (Controlled follow-up after Step 1 gate):** Test explicit **target hold-rate / jump-rate style conditioning** (with style-dropout for zero-knob default) in Stage-2A and Stage-2B to resolve the `11.5×` within-genre charter style spread cleanly without hurting standard packs.
