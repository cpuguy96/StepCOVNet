# Discussion notes archive

Historical archive of older `NOTE-…` entries stored under `docs/research/notes/`.

Back to [DISCUSSION_NOTES.md](../DISCUSSION_NOTES.md).

| ID | Timestamp | Topic |
| -- | --------- | ----- |
| [NOTE-20261212-01](2026-12-12/NOTE-20261212-01.md) | 2026-12-12 14:52:52 | **Stage-1 `meter`, `target_density`, and Halftime `eff_td` Conditioning Audit (`AllPAD 94v+2` + `D-padexp`):** Zero `src/` bugs — all `8/8` champion Stage-1 checkpoints use `difficulty_source="density"` (`0` `meter` leakage; `0/104` `AllPAD` & `6/5,548` [`0.11%`] `D-padexp` `meter<=1` anomalies); sole octave-shifted track (`vampire_s_territory`, `ibi_r=2.000`) scales cleanly unclipped (`+286 bps` over `oracle_grid`); beat-span length ratio (`r=0.6723`) explains benign `+1.92%` `dr_e2e/dr_og` shift (`1.0059` vs `0.9873`) |
| [NOTE-20261211-02](2026-12-11/NOTE-20261211-02.md) | 2026-12-11 15:31:17 | **Locked `6,468`-Chart `7m` Stage-2 (`0.736167` MetaStacker) Error Anatomy & Round-2 KD Go/No-Go:** `NLL 0.7444 = 0.1093 kind (14.7%) + 0.6351 arrow\|kind (85.3%)`, `hold_start+jump` = `12.5%` steps / `63.8%` `NLL_k`; `matched_note_kind_acc` drives `86.5–92.1%` of Stage-2 `e2e_score` loss (`cold-start` `NLL_k` `2.4–3.1×` continuation explains `-38.1 pp` free-run `HoldF1`/`JumpF1` cliff); **STRONG GO on Stage-2 R2 KD** (`-580.7 bps` MetaStacker headroom, `1,091–2,732 bps` `KL(7m\|\|solo)` on `hold_start`/`jump`, `48.1%` recoverable kind errors -> `Oracle-of-7 KindAcc 98.03%`) + cheap `s1_hold_prior`/`hdur` decode sweep (`100%` of `Sweet3 HoldF1` `0.2923->0.2374` drop traced to `padexp` S1 hold-prior shift) |
| [NOTE-20261211-01](2026-12-11/NOTE-20261211-01.md) | 2026-12-11 14:05:30 | **Locked `1,859`-Song `8m` Stage-1 Error Anatomy (`AllPAD 94v` + Blind OOD `Cute`/`Sweet3`):** `4th/8th/16th` = `90.4%` of errors & Bayes-calibrated (`0.98–1.01×`), `89.6%` isolated stylistic/section choices (`60.0%` 8-model unanimous, `+8.4 bps` per-diff thr, `-38.9 bps` per-chart Top-K); explains `e2e > oracle_grid` (`+79 bps`, ITL/Vocaloid gimmick `#STOPS`/`#WARPS`), falsifies `lattice.py` constant-BPM flattening (`changed=False` on all 4 Sweet3 tracks), & isolates `Sweet3 Hard=0.6051` `meter` collisions (`name_of_oath m=1`) |
| [NOTE-20261204-01](2026-12-04/NOTE-20261204-01.md) | 2026-12-04 06:30:00 | **Stage-1 `AllPAD 94v` 12-Hour Campaign Synthesis (Waves 1–20):** **`1×` `0.8100` raw / `0.8133` Cal (`+1.38 pp` vs Arm 1)**, **`62P_ORA 0.9158` (`6,928` Err)**, **`8C 0.8151` / `Stage-1.5 v4d 0.8160` (`v6b gated 0.8147`)**, cross-family KD vs self-distillation, cross-seed soup failure (`0.14–0.53`), live `spectral48` E2E wiring (`b52e11f`, `0` viol), & pivot to raw-audio beat alignment + Stage-2 Selection |
| [NOTE-20261203-06](2026-12-03/NOTE-20261203-06.md) | 2026-12-03 18:24:55 | **Wave-8 Synthesis & Meta-Loop #6 (`pw=1.16, kdw=0.35` Wave-9 vs. `KD v4`):** `W8-A100-1` **`0.8038` raw / `0.8064` Verified `1×` Soup65 (`#469` PASS) / `0.8079` Cal**, `W8-T4-1` `0.8055` Cal (`Intro 0.7689`, `18.4%` `8C SLSQP`), stop Wave-8 on `BiGRU` (`0.7919`), **skip `KD v4` -> Wave-9 (`pw=1.16, kdw=0.35`) + Wave-8 `BiGLA c64 TPU` + refreshed `8C` pool** |
| [NOTE-20261203-05](2026-12-03/NOTE-20261203-05.md) | 2026-12-03 16:44:01 | **Wave-6 Synthesis & Meta-Loop #5 (`16:45–20:00 CST`):** `1×` Same-EMA Soup breaks **`0.8058` solo (`16,044` err, `0.8072` max, `#379` PASS)**, `stage1_kd_teacher_v3` (**`0.8597`**, `W7-L4-1` **`0.8026`**) precision skew (`-834..-926` FN) diagnosed (`+0.40 pp` via `OOF T/delta`), **`src/` Moonshot #7 falsified -> stay `config/`+post-proc (`UNet-BiGRU KD v3` + recall-balanced `T=1.5, pw=1.06` 2nd seeds)** |
| [NOTE-20261203-04](2026-12-03/NOTE-20261203-04.md) | 2026-12-03 15:12:05 | **Wave-4/5 Synthesis & Meta-Loop #4:** Strict `<=8`-shard **`8COREv3_OOF + Soft HMM` breaks `0.8128` (`15,535` err, `-1,420` vs Arm 1, `Clean86v 0.8449`, `20P_ORA 0.9010`)**; 20-ep 1-pass **`W5-A100-1` (`unet_bigla + Moonshot #5`) hits `0.8032 / 0.8049` HMM in `15.3m` (`2.24×` faster)**; fixed **`W4-T4-1` (`Stage1DeltaConformer`) hits `0.8026 / 0.8041` HMM (`Intro 0.7605`, `±20ms 0.8233`, `Δshuf 0.1724`)**; + **Wave-6 Dynamic Transition HMM & `unet_deltanet`** |
| [NOTE-20261203-03](2026-12-03/NOTE-20261203-03.md) | 2026-12-03 13:22:00 | **Wave-3 Synthesis & Meta-Loop #3:** 8-model Stage-1 multi-family blend breaks **`0.8105` `94v` (`15,725` err, `-1,230` vs Arm 1, `Clean86v 0.8429`, `ORA 0.8987 / 0.9245`)**; `W3-L4-KD1` breaks `Intro 0.7488` (`+3.30 pp`), `W3-T4-KD1` breaks `24th 0.4311`; **Beat-Pattern Vocab (`K=126 -> 128` MXU = `99.50%` Clean86v, `+7.51 pp` Oracle) + `unet_bigla` + `Gated DeltaNet` + Selective `verifier` & Coordination RSI (`JRN-03/04/05`)** |
| [NOTE-20261203-02](2026-12-03/NOTE-20261203-02.md) | 2026-12-03 12:26:09 | **Wave-2 Synthesis & Meta-Loop #2:** `W2-L4-1` **`Stage1BiGLAConformer` breaks `0.80` solo (`0.8017` / `0.8036 @ 0.40`, `16,418` err [`-538` vs Arm 1], `Tsunamix 0.7559`, `ECE 0.001853`)**, PR #6 lifts `W2-A100` (`24th 0.4152`, `kokeshi 0.7943`) & `W2-LOCAL` (`+12.76 pp 24th`), `stage1_kd_teacher_v1` (`0.8085 / 15,892 err`), TPU retired (`281s/ep`), + Wave-3 Bans `(e)–(h)` |
| [NOTE-20261203-01](2026-12-03/NOTE-20261203-01.md) | 2026-12-03 11:22:15 | **Wave 1/1b Adversarial Meta-Loop & Retrospective Slot-ROI Audit:** Multi-family Stage-1 OOF (`Arm 1 + W1b-ITGPTv2 + Conformer + BiGLA-Conf`) reaches **`0.8075` `94v` (`15,995` err, `-961` vs Arm 1) / `0.8401` `Clean86v` / `ORA 0.8797` (`0.9070` `Clean86v`)**, `BiGLA` breaks `Intro` (`0.7330`) & `kokeshi`/`right_osiris` (`+46.5/+49.2 pp`), plus 4 explicit Wave-2+ bans |
| [NOTE-20261202-01](2026-12-02/NOTE-20261202-01.md) | 2026-12-02 14:17:24 | **`KDv7` 15-Donor 7-Family Teacher Bundle Minted + `1.74×` L4 Caching Speedup:** **`loss=0.642999` (`-0.0204` vs `KDv6`), `ppl=1.902177`, `top1=0.749574` (`+0.77 pp`), `top2=0.931113`, `hold=0.730309` (`+1.69 pp`)** (`920c / 403,852` steps, Drive `allpad_kd_teacher_v7.tar`); `audio_radius` grouping + CUDA batching cuts L4 mint **`48.4m -> 27.8m`** (`mean_prob_diff=4.03e-6`) |
| [NOTE-20261201-14](2026-12-01/NOTE-20261201-14.md) | 2026-12-02 04:38:16 | **Final `158m` (`81` Runs) 7-Family Grand OOF (`K4-DDCL` `33.3%` #1 Family + `KDv7` Recipe):** **ALL-TIME Oracle (`0.442644 / 85.52%`), Stage-0 (`0.856793`, `+cal 0.854334`), Stage-1 (`0.852711 / 0.410385 J`), & `45v` Macro (`0.715249`)**, plus `act62` vs `act44` Stage-2 `197`-col richness finding (`PASS #1318`) |
| [NOTE-20261201-13](2026-12-01/NOTE-20261201-13.md) | 2026-12-02 03:23:28 | **Mid-Ext `146m` (`62` Active) 7-Family Grand OOF (`PR #28+30` + `PR #37` Causal GRU):** **ALL-TIME `0.842310` NLL / `2.3217` PPL / `69.07%` Top-1 / `69.40%` Macro / `0.5999` Hold / `49v 0.9049` / `45v 0.7575 (71.06%)`**, `k4_ddcl` `25.25%` + `k4_itgpt` `25.99%` SLSQP (`PASS #1301`) |
| [NOTE-20261201-12](2026-12-01/NOTE-20261201-12.md) | 2026-12-01 22:22:26 | **Wave-10/10b `106m` 6-Family OOF + PR #28 (`CandV4w`):** `k4_itgpt` jumps straight to #2 family (`14.93%` SLSQP / `18.54%` `hier6`); Stage-1 `0.860055` (`+cal 0.405779 Jump`), `candv4w+h=64` `0.853329` (`Jump 0.404523`); active-set dedup fix for Wave-11/12 `KDv6` |
| [NOTE-20261201-11](2026-12-01/NOTE-20261201-11.md) | 2026-12-01 19:33:57 | **Wave-9 `86m` 5-Family OOF + PR #28 (`CandV4w`) Shatters `0.852967` NLL (`49v 0.9151`) & `0.690123` Macro (`68.73%` Top-1):** `candv4w` + `h=64` lowers NLL across every head; `k4_gla` `14.4–15.1%` supersedes `gla_hybrid` (`0.0000`) |
| [NOTE-20261201-10](2026-12-01/NOTE-20261201-10.md) | 2026-12-01 17:18:07 | **Wave-6b `61m` 5-Family OOF Crushes ALL-TIME `0.854718` NLL & `68.53%` Top-1 (`0.6894 M / 0.4003 J`):** all 5 families weighted cleanly (`k4_gla .0845–.0942`), `oracle=0.5073 / 0.8284` |
| [NOTE-20261201-09](2026-12-01/NOTE-20261201-09.md) | 2026-12-01 15:17:08 | Wave-6a `48m` OOF (`PR #16 + #17 + #20`) Breaks `0.8601` NLL (`49v 0.9233`, `45v 0.7746`) & `68.41%` Top-1 (`0.6881` Macro, `0.0059` ECE) |
| [NOTE-20261201-08](2026-12-01/NOTE-20261201-08.md) | 2026-12-01 12:24:35 | Wave-5b `34m` PR #14b + PR #16 Breaks `0.8662` NLL (`49v 0.9289`) & `68.21%` Top-1 (`45v 0.7025`, `HGB ECE` Signal for PR #17) |
| [NOTE-20261201-07](2026-12-01/NOTE-20261201-07.md) | 2026-12-01 11:19:46 | Wave-5b `29`-Model 4-Family OOF + PR #16 Shatters `0.8673` NLL (`49v 0.9297`, `G1` `0.1733` wt) & Q1 Oracle Audit (`81.2%` Ora29) |
| [NOTE-20261201-06](2026-12-01/NOTE-20261201-06.md) | 2026-12-01 10:16:35 | Wave-5 `23`-Model PR #13 OOF Shatters `68.0%` / `70.0%` (`0.8725 / 2.3930 PPL / 0.6809`, `45v 0.7005`) & `lin_cal_prob_Tm` Finding |
| [NOTE-20261201-05](2026-12-01/NOTE-20261201-05.md) | 2026-12-01 09:56:00 | Wave-4 `19`-Model PR #13 OOF Shatters Sub-`2.40` PPL (`0.8751 / 2.3991 / 0.6793`, `45v 0.7914 / 0.6992`) |
| [NOTE-20261201-04](2026-12-01/NOTE-20261201-04.md) | 2026-12-01 09:07:00 | Wave-3 15-Model OOF Hits `0.8856 / 0.6750` (`0.6917` `45v`), Probe 11 (`0.7909` Oracle), & Wave-4 Records (`C9` `0.6714`, `I7` `0.9502`) |
| [NOTE-20261201-03](2026-12-01/NOTE-20261201-03.md) | 2026-12-01 07:01:00 | Wave-2 11-Model Grand Ensemble Breaks `0.890` NLL (`0.8883` / `0.6780` Macro, `0` FR Viol) & RSI Speedups PR #1–#2 on `master` |
| [NOTE-20261201-02](2026-12-01/NOTE-20261201-02.md) | 2026-12-01 04:24:00 | Wave-2 Synthesis — `D8` Shatters `0.9143 / 0.6663` Solo, `C6v3-KD` (`0.9371 / 0.6649`), `I5` (`−0.0576` NLL / `+2.08 pp`), Hybrid Meta-Router (`0.8968`), & Wave-3 Speed/EMA Upgrades |
| [NOTE-20261201-01](2026-12-01/NOTE-20261201-01.md) | 2026-12-01 01:46:00 | Wave 1 / 1.5 Synthesis — `C6` Scaling, `K4-TTA` (`−0.008` NLL) + Linear Meta-Router (`0.9212`), `7.3×` / `5.33×` Speedups, & `C6-MotifV3` Shattering `0.6611` `94v` / `0.6812` `45v` Solo |
| [NOTE-20261130-07](2026-11-30/NOTE-20261130-07.md) | 2026-11-30 23:57:00 | Post-Motif-v2 Stage-2 Error Audit (`Ora4 = 0.7541`, `77%` Non-Temp NLL Gap, Hold/Jump & Top-5 Collapse) & Ranked Next Experiments |
| [NOTE-20261130-06](2026-11-30/NOTE-20261130-06.md) | 2026-11-30 15:45:00 | 3-Family Motif-v2 Completion (`DDC-512u` `C5v2`, `3.65M`) Shatters `0.6610` `94v` / `0.6502` `PAD 49v` / `0.6760` `Fraxtil 45v` / `0.9318` Loss |
| [NOTE-20261130-05](2026-11-30/NOTE-20261130-05.md) | 2026-11-30 15:00:00 | R-Drop `DDCL-XL Motif v2` (`D7`, `0.6520` Solo) & Sub-`0.94` / `0.6596` Multi-Family Ensemble + Human-Calibrated 3-Model Free-Run |
| [NOTE-20261130-04](2026-11-30/NOTE-20261130-04.md) | 2026-11-30 12:00:00 | ITGPT-MERT Motif v2 (`+10.06 pp`), True Motif-Native 2-Family Synergy (`0.9445` Loss / `0.6573` `94v` / `0.6707` `Fraxtil 45v`), & Local Ext4 `mmap_mode="r"` `10×` I/O Speedup |
| [NOTE-20261130-03](2026-11-30/NOTE-20261130-03.md) | 2026-11-30 09:45:00 | Motif v2 Breaks Sub-`0.99` Loss Solo (`0.9863 / 0.6480` `94v`, `0.6608` `Fraxtil 45v`) & Per-Mirror Aux Caching Cuts DDCL Training `2.87×` |
| [NOTE-20261130-02](2026-11-30/NOTE-20261130-02.md) | 2026-11-30 02:01:04 | Why Motif v2 (Causal Prev-Aligned Top-K Reranking + Full Klein-4 Symmetry + Prev-2 Alignment) Is the Next High-Leverage Stage-2 Leap, Plus Sub-1.00 Cached Ensemble & `T=0.90` Free-Run Calibration |
| [NOTE-20261130-01](2026-11-30/NOTE-20261130-01.md) | 2026-11-30 01:36:47 | Causal Phrase-MERT Motif Retrieval + MERT-Native Accent Cues Shatter the Stage-2 Ceiling (`+7.64 pp` Top-1, `2×` JumpAcc, `0.6345` Single Model > `0.5760` 8-Model Ensemble) |
| [NOTE-20261129-08](2026-11-29/NOTE-20261129-08.md) | 2026-11-29 21:02:42 | Unweighted vs. `1.5×` Note-Kind Aux, Live `2.25×` Speedups, & Final Stage-2 All-PAD Ensemble Frontier |
| [NOTE-20261129-07](2026-11-29/NOTE-20261129-07.md) | 2026-11-29 19:22:24 | Fix #1 + Fix #2 Verification — `context_len=128` + Marginal Note-Kind Aux Lifts `HoldAcc` (`+1.37 pp`), `challenge` Hold (`+2.26 pp`), & `itl_online_2026` (`+0.40 pp`), Plus Stage-2 I/O Speedups |
| [NOTE-20261129-06](2026-11-29/NOTE-20261129-06.md) | 2026-11-29 17:00:00 | Real-World Joint All-PAD `94v` Error Audit — Why `itl_online_2026` (`40.2%` of errors) & `challenge` `0.26–1.01` beat-gap holds/jumps drive the remaining headroom |
| [NOTE-20261129-05](2026-11-29/NOTE-20261129-05.md) | 2026-11-29 16:13:00 | Real-World Joint All-PAD (`925t/94v`) beats Dataset-A specialization outright (`0.5714 / 0.5883`, `0` viol across all 94 charts); 3-Family Grand Ensemble hits `0.5750 / 0.5967` (`94v`), `0.5681` (`49v`), `0.5843` (`45v`); Native Colab `torch_tpu` speedups & HBM fixes |
| [NOTE-20261129-04](2026-11-29/NOTE-20261129-04.md) | 2026-11-29 11:13:00 | Pure 2-foot PAD-pack pretraining + `--init_weights` transfer shatters single-model Stage-2 Loss (`1.1578 / PPL 3.183`) & HoldAcc (`0.4205`); `DDC-256u` hits `1.2069` (2-seed); ensembles reach `0.5716 / 0.5925 / 1.1298` with `0` doublesteps |
| [NOTE-20261129-03](2026-11-29/NOTE-20261129-03.md) | 2026-11-29 10:08:00 | Wave-1/2 causal synthesis — `84.4%` parity gap, `rdrop + panel_aux` strict win (`+0.79 pp`), `attack_sustain + no_abs` breaks `0.5013` on `ITGPT`, and full `DDCL-MERT` hits `0.5615 / 0.5860` |
| [NOTE-20261129-02](2026-11-29/NOTE-20261129-02.md) | 2026-11-29 08:10:00 | Stage-2 StepCOVNet ablations shatter `HoldAcc > 0.40`, cure ITGPT's audio blindness (`+0.09 pp → −8.19 pp`), lift `DDCL-MERT` to `0.5607/0.5823` (`−13.33 pp` hold grounding), and eliminate `100%` of unconstrained free-run violations |
| [NOTE-20261129-01](2026-11-29/NOTE-20261129-01.md) | 2026-11-29 04:45:30 | Dataset A 3-way Stage-2 step selection recreation reveals **DDCL ConvLSTM** leads (`0.5538/0.5766`, `−8.79 pp` hold grounding) while reference-faithful **ITGPT** (`13.11M`) is audio-blind (`+0.09 pp` hold) and overfits on 81 songs |
| [NOTE-20261126-03](2026-11-26/NOTE-20261126-03.md) | 2026-11-26 07:19:40 | Mild binary label smoothing (`label_smoothing = 0.01`) breaks **0.7711** F1@0.5 / **0.7722** max-F1 / **+0.6904** ±20 ms skill on Dataset A (parallel Colab `L4` + `T4`) |
| [NOTE-20261126-02](2026-11-26/NOTE-20261126-02.md) | 2026-11-26 02:35:28 | Random bar-aligned beat-shift (`max_bar_shift = 15`) breaks song-start phrase alignment (**−1.42 pp**, `intro` **−13.7 pp**) — 13-ablation synthesis |
| [NOTE-20261126-01](2026-11-26/NOTE-20261126-01.md) | 2026-11-26 00:55:14 | Appending 100 Hz spectral flux/energy to MERT regresses **−0.78 pp** — pure MERT `2,6,10,16` wins cleanly |
| [NOTE-20261125-10](2026-11-25/NOTE-20261125-10.md) | 2026-11-25 23:01:26 | Static 2D MERT `layers 2,6,10,16` + EMA sets new Dataset A highs (**0.7680** F1@0.5 / **8,182** errors / **0.7709** `last` max-F1) — promoted |
| [NOTE-20261125-09](2026-11-25/NOTE-20261125-09.md) | 2026-11-25 20:19:51 | `AdamW` EMA (`0.995`) sets new Dataset A single-checkpoint record (**0.7679** F1 / **+0.6871** ±20 ms skill / `last` **0.7638**) — promoted |
| [NOTE-20261125-08](2026-11-25/NOTE-20261125-08.md) | 2026-11-25 18:30:05 | `gradient_accumulation_steps = 4` cuts optimizer updates 4× and under-trains recall (**−1.73 pp**) |
| [NOTE-20261125-07](2026-11-25/NOTE-20261125-07.md) | 2026-11-25 16:57:15 | Learnable 5-layer MERT mixer reveals `L10 > L6 > L16 > L2 > L0` and pushes `16th` F1 **+4.8 pp** (`0.680`) and `last` **+0.35 pp** (`0.7633`) |
| [NOTE-20261125-06](2026-11-25/NOTE-20261125-06.md) | 2026-11-25 14:27:33 | Per-beat `Conv1D` zero-padding acts as a downbeat anchor (`continuous_beat_conv = true` loses **−1.17 pp**) |
| [NOTE-20261125-05](2026-11-25/NOTE-20261125-05.md) | 2026-11-25 10:52:03 | Cyclic measure position (**−0.52 pp**) closes the 6-ablation pre-scaling sweep — locked recipe for full `final_data` |
| [NOTE-20261125-04](2026-11-25/NOTE-20261125-04.md) | 2026-11-25 08:20:14 | `grid_weight_24th = 2.0` overfits triplets (**−1.18 pp**), confirming representation > loss reweighting |
| [NOTE-20261125-03](2026-11-25/NOTE-20261125-03.md) | 2026-11-25 05:55:00 | Multi-layer MERT (`layers 2,6,10`) cuts Dataset A errors **10.4%** to **0.7664** F1 / **0.7697** max-F1 and **5.5×** triplet F1 |
| [NOTE-20261125-02](2026-11-25/NOTE-20261125-02.md) | 2026-11-25 03:01:17 | Cosine-64 generalizes to Dataset A (**0.7580** F1 / **+0.6752** ±20 ms skill / `last` **0.7562**, **−0.1402** `shuffle`) |
| [NOTE-20261125-01](2026-11-25/NOTE-20261125-01.md) | 2026-11-25 01:26:31 | Why Early FiLM overfit (**−0.92 pp**) and what the completed 3-ablation ladder proves |
| [NOTE-20261124-04](2026-11-24/NOTE-20261124-04.md) | 2026-11-24 23:19:42 | Why Focal Loss hurt stepchart placement (**−0.92 pp**) and validated one-knob discipline |
| [NOTE-20261124-03](2026-11-24/NOTE-20261124-03.md) | 2026-11-24 19:22:33 | Single-knob 64-ep Cosine LR beats 128-ep constant LR by **+1.12 pp** (**0.8388** F1) and lifts 16th/24th subdivisions **+4.8 / +3.8 pp** |
| [NOTE-20261124-02](2026-11-24/NOTE-20261124-02.md) | 2026-11-24 15:11:45 | `300t/50v` completes a textbook log-linear scaling curve (**0.772 → 0.818 → 0.828** F1 / **0.832** max-F1, **32.0% → 42.3% → 44.7%** audio transfer) |
| [NOTE-20261124-01](2026-11-24/NOTE-20261124-01.md) | 2026-11-24 00:26:44 | Scaling ITGPT-MERT 4× (`48t → 197t`) delivers **+4.6 pp** purely from generalized audio grounding (**0.818** val F1, **42.3%** audio transfer) |
| [NOTE-20261123-03](2026-11-23/NOTE-20261123-03.md) | 2026-11-23 22:16:44 | Dataset A 2×2 factorization proves representation (+4.2 to +7.1 pp) dominates architecture (+0.1 to +0.8 pp under MERT) and explains ITGPT's original log-mel lead as a 6.6× audio-grounding gap |
| [NOTE-20261123-02](2026-11-23/NOTE-20261123-02.md) | 2026-11-23 19:00:34 | Single-knob MERT swap lifts Dataset A (Fraxtil) ITGPT by **+4.2 pp** F1@0.5 (**+4.7 pp** max-F1, **+5.5 pp** ±20 ms event skill) with stronger audio grounding |
| [NOTE-20261123-01](2026-11-23/NOTE-20261123-01.md) | 2026-11-23 15:31:42 | Beat-aligned ITGPT-MERT sets a new ladder champion (**0.772** F1, **−0.085** `shuffle` drop) and saturates the 48-song split (**0.993** train F1) |
| [NOTE-20261119-06](2026-11-19/NOTE-20261119-06.md) | 2026-11-19 23:25:11 | Heavy MERT regularization pushes the head back onto `[meter, bpm]` — keep light regularization and move to an attention/Transformer head |
| [NOTE-20261119-05](2026-11-19/NOTE-20261119-05.md) | 2026-11-19 21:33:49 | MERT triples audio transfer (**33.6%** vs **11.6%**), leaving a clear ep-20→128 overfitting gap to close with regularization + `val_slot_f1` checkpointing |
| [NOTE-20261119-04](2026-11-19/NOTE-20261119-04.md) | 2026-11-19 21:25:28 | Beat-aligned MERT turns ladder 48-slot placement into a genuinely audio-grounded model (**3.4×** `shuffle` lift, **0.771** max-F1, **9×** faster) |
| [NOTE-20261119-03](2026-11-19/NOTE-20261119-03.md) | 2026-11-19 20:46:09 | Train-split grounding rules out `[meter, bpm]` shortcutting — raw log-mel audio lift collapses **8.6×** from train (`+0.199`) to val (`+0.023`) |
| [NOTE-20261119-02](2026-11-19/NOTE-20261119-02.md) | 2026-11-19 20:25:27 | Epoch-128 `last.keras` reads audio (`1 − IoU = 0.30`), but val F1 lift over `shuffle` is only `+0.023` |
| [NOTE-20261119-01](2026-11-19/NOTE-20261119-01.md) | 2026-11-19 18:23:08 | Beat-grid + `[meter, bpm]` prior accounts for 98.7% of ladder DDCL `best.keras`'s `+0.616` event-F1 skill |
| [NOTE-20261118-01](2026-11-18/NOTE-20261118-01.md) | 2026-11-18 05:23:02 | Neither FP removal nor FN filling rescues rank-indexed `timing_match` — decoded 48-slot times already beat dense TCN on ±20 ms skill |
| [NOTE-20261010-02](2026-10-10/NOTE-20261010-02.md) | 2026-10-10 22:18:08 | Slot F1 skill does not produce ordered times |
| [NOTE-20261010-01](2026-10-10/NOTE-20261010-01.md) | 2026-10-10 00:04:56 | Slot-center quantization clears the 20 ms bar |
| [NOTE-20260824-01](2026-08-24/NOTE-20260824-01.md) | 2026-08-24 19:46:51 | `val_skill_event_f1` ranks dense checkpoints; `onset_density` does not help |
| [NOTE-20260819-03](2026-08-19/NOTE-20260819-03.md) | 2026-08-19 18:45:33 | DDC peak-snap has no M-slot48 skill |
| [NOTE-20260819-02](2026-08-19/NOTE-20260819-02.md) | 2026-08-19 13:43:05 | Held recreations are not a 3-way table yet |
| [NOTE-20260819-01](2026-08-19/NOTE-20260819-01.md) | 2026-08-19 13:27:16 | Stop ITGPT placement at 128-ep |
| [NOTE-20260818-01](2026-08-18/NOTE-20260818-01.md) | 2026-08-18 22:23:43 | SAHS Vol. 4 SM5 zip 404; 10 dumpstream songs skipped |
| [NOTE-20260816-01](2026-08-16/NOTE-20260816-01.md) | 2026-08-16 18:16:53 | Recreate DDCL then ITGPT; `final_data` is not the paper set |
| [NOTE-20260815-01](2026-08-15/NOTE-20260815-01.md) | 2026-08-15 00:28:51 | Tsunamix III SM5 zip 404; pack reconstructed unpacked |
| [NOTE-20260814-02](2026-08-14/NOTE-20260814-02.md) | 2026-08-14 22:15:45 | Cite prior art; track paper ledger not chat |
| [NOTE-20260814-01](2026-08-14/NOTE-20260814-01.md) | 2026-08-14 18:56:31 | Literature recreation before incremental claims |
| [NOTE-20260808-04](2026-08-08/NOTE-20260808-04.md) | 2026-08-08 20:51:33 | AR learnings that transfer to the dense track |
| [NOTE-20260808-03](2026-08-08/NOTE-20260808-03.md) | 2026-08-08 20:51:33 | Windowed dense training — measured epoch cost |
| [NOTE-20260808-02](2026-08-08/NOTE-20260808-02.md) | 2026-08-08 19:53:44 | Whole-design review — AR formulation is the plateau; dense is the ship path |
| [NOTE-20260808-01](2026-08-08/NOTE-20260808-01.md) | 2026-08-08 01:43:22 | Soft-α / hard-R locality path — closed |
| [NOTE-20260807-15](2026-08-07/NOTE-20260807-15.md) | 2026-08-07 22:58:58 | Soft-α anneal does not fix prior dependence |
| [NOTE-20260807-14](2026-08-07/NOTE-20260807-14.md) | 2026-08-07 22:24:53 | Soft Δ on content-gap collapses without the prior |
| [NOTE-20260807-13](2026-08-07/NOTE-20260807-13.md) | 2026-08-07 18:07:18 | Soft Δ prior on content-gap — timing up, prior class TBD |
| [NOTE-20260807-12](2026-08-07/NOTE-20260807-12.md) | 2026-08-07 17:46:26 | Content-gap leftover is wrong-far Δ soup |
| [NOTE-20260807-11](2026-08-07/NOTE-20260807-11.md) | 2026-08-07 16:08:08 | R2 content gap clears ptrloss bar |
| [NOTE-20260807-10](2026-08-07/NOTE-20260807-10.md) | 2026-08-07 15:52:00 | Content gap passes tide audio gate |
| [NOTE-20260807-09](2026-08-07/NOTE-20260807-09.md) | 2026-08-07 15:35:57 | Dense gap head is audio-blind (Phase 3 FAIL) |
| [NOTE-20260807-08](2026-08-07/NOTE-20260807-08.md) | 2026-08-07 15:24:59 | Gap alignment Phase 2 — model + loss landed |
| [NOTE-20260807-07](2026-08-07/NOTE-20260807-07.md) | 2026-08-07 14:53:53 | Relative gap (Δ) alignment head — v1 spec |
| [NOTE-20260807-06](2026-08-07/NOTE-20260807-06.md) | 2026-08-07 12:39:00 | Hard R is diagnostic, not the holistic system |
| [NOTE-20260807-05](2026-08-07/NOTE-20260807-05.md) | 2026-08-07 11:53:22 | Inside r=32 the soup shrinks to ~33-way; GT is left-skewed |
| [NOTE-20260807-04](2026-08-07/NOTE-20260807-04.md) | 2026-08-07 11:47:29 | Prev-relative local CE works — but hard-mask CE needs OOD skip |
| [NOTE-20260807-03](2026-08-07/NOTE-20260807-03.md) | 2026-08-07 10:34:45 | Far_ahead at ep2 is diffuse mono-suffix mass, not confident wrong peaks |
| [NOTE-20260807-02](2026-08-07/NOTE-20260807-02.md) | 2026-08-07 10:16:09 | At selected weights both splits are weak — late train localization is memorization |
| [NOTE-20260807-01](2026-08-07/NOTE-20260807-01.md) | 2026-08-07 00:26:58 | Train localizes; val does not — gap is the binding failure |
| [NOTE-20260806-03](2026-08-06/NOTE-20260806-03.md) | 2026-08-06 19:57:00 | Remaining defect inventory after encode-then-PE |
| [NOTE-20260806-02](2026-08-06/NOTE-20260806-02.md) | 2026-08-06 13:02:01 | Pe-free keys skipped the encoder — encode-then-PE fixes it |
| [NOTE-20260806-01](2026-08-06/NOTE-20260806-01.md) | 2026-08-06 10:35:59 | Hard `λ_time` never trains the pointer; soft `E[patch]` is non-localizing; offline drops monotonic |
| [NOTE-20260805-06](2026-08-05/NOTE-20260805-06.md) | 2026-08-06 00:53:53 | Tide `lambda_residual: 30` does not beat lam5 hard-time R2 |
| [NOTE-20260805-05](2026-08-05/NOTE-20260805-05.md) | 2026-08-05 21:51:02 | Hard pointer time moves timing ~10× — soft time was starving the pointer |
| [NOTE-20260805-04](2026-08-05/NOTE-20260805-04.md) | 2026-08-05 21:39:29 | Monotonic pointer is not why R2 timing stays at zero |
| [NOTE-20260805-03](2026-08-05/NOTE-20260805-03.md) | 2026-08-05 21:16:11 | Fixed-stack R2 still has no timing signal — even on train |
| [NOTE-20260805-02](2026-08-05/NOTE-20260805-02.md) | 2026-08-05 20:18:58 | Decoder-audio fixes land — zeros (not shuffle) is the query probe |
| [NOTE-20260805-01](2026-08-05/NOTE-20260805-01.md) | 2026-08-05 19:49:17 | “Pointer gate PASS” was keys-only — the decoder never read the audio |
| [NOTE-20260804-05](2026-08-04/NOTE-20260804-05.md) | 2026-08-04 23:00:00 | No-ES 120ep confirms val timing is stuck at ep 16 — not an early-stop artifact |
| [NOTE-20260804-04](2026-08-04/NOTE-20260804-04.md) | 2026-08-04 22:15:00 | R2 content-pointer fails on val by generalization, not wiring — and the val ablation gate lies at the timing floor |
| [NOTE-20260804-03](2026-08-04/NOTE-20260804-03.md) | 2026-08-04 20:32:40 | The pointer head is absolute-index classification, so the model never had to hear the audio |
| [NOTE-20260804-02](2026-08-04/NOTE-20260804-02.md) | 2026-08-04 20:05:45 | The ladder was climbing a chance floor — scale was never the binding problem |
| [NOTE-20260804-01](2026-08-04/NOTE-20260804-01.md) | 2026-08-04 12:25:23 | Scale-up fails on EOS termination; timing is recoverable once length is forced |
| [NOTE-20260803-01](2026-08-03/NOTE-20260803-01.md) | 2026-08-03 01:31:44 | Difficulty is unconditioned and unfiltered, but it is not what caps the ladder |
| [NOTE-20260725-02](2026-07-25/NOTE-20260725-02.md) | 2026-07-25 22:35:29 | Subset sampling gives every train size a different val set |
| [NOTE-20260725-01](2026-07-25/NOTE-20260725-01.md) | 2026-07-25 22:35:29 | The 50t/50v rebuild gap is val-side, not recipe or early stopping |
| [NOTE-20260724-02](2026-07-24/NOTE-20260724-02.md) | 2026-07-24 22:40:39 | Hypotheses eliminated for multi-song free-run under-generation |
| [NOTE-20260724-01](2026-07-24/NOTE-20260724-01.md) | 2026-07-24 22:40:39 | `eos_token_weight_scale` is a no-op under `token_class_weight: none` |
| [NOTE-20260716-01](2026-07-16/NOTE-20260716-01.md) | 2026-07-16 01:15:49 | AR attention-mask semantics were inverted |
| [NOTE-20260703-01](2026-07-03/NOTE-20260703-01.md) | 2026-07-03 01:48:00 | Class weights need co-tuned loss recipe (deferred) |
| [NOTE-20260701-01](2026-07-01/NOTE-20260701-01.md) | 2026-07-01 01:00:00 | AR tide overfit — reject per-song MERT z-score |
| [NOTE-20260630-01](2026-06-30/NOTE-20260630-01.md) | 2026-06-30 19:30:00 | AR free-run primary vs `target_times` |
| [NOTE-20260628-03](2026-06-28/NOTE-20260628-03.md) | 2026-06-28 20:00:00 | Tide overfit primary metric — ordered onset match |
| [NOTE-20260628-02](2026-06-28/NOTE-20260628-02.md) | 2026-06-28 15:00:45 | Tide overfit free-run bar **1.0** |
| [NOTE-20260628-01](2026-06-28/NOTE-20260628-01.md) | 2026-06-28 05:15:00 | `gate-ar-decode` v2 infra (eager AR-val + KV cache) |
| [NOTE-20260627-02](2026-06-27/NOTE-20260627-02.md) | 2026-06-27 19:53:03 | `gate-tide-overfit` resolution |
| [NOTE-20260627-01](2026-06-27/NOTE-20260627-01.md) | 2026-06-27 18:46:29 | `gate-tide-overfit` plateau and open hypotheses |
| [NOTE-20260624-01](2026-06-24/NOTE-20260624-01.md) | 2026-06-24 12:00:00 | final_data ready for multi-song training |
| [NOTE-20260622-01](2026-06-22/NOTE-20260622-01.md) | 2026-06-22 09:25:00 | P9 loaders validated on full final_data |
| [NOTE-20260614-01b](2026-06-14/NOTE-20260614-01b.md) | 2026-06-14 18:01:36 | schema_version and per-field rationale in plan docs |
| [NOTE-20260614-01](2026-06-14/NOTE-20260614-01.md) | 2026-06-14 18:00:00 | Autoregressive onset v1 stack and gates |
| [NOTE-20260610-03](2026-06-10/NOTE-20260610-03.md) | 2026-06-10 11:19:14 | Round-2 BiLSTM width wins; TCN depth rejected |
| [NOTE-20260610-02](2026-06-10/NOTE-20260610-02.md) | 2026-06-10 05:59:51 | BiLSTM wins arch smoke; transformer OOM |
| [NOTE-20260610-01](2026-06-10/NOTE-20260610-01.md) | 2026-06-10 01:20:52 | Auto post-hoc event-F1 export implemented |
| [NOTE-20260609-11](2026-06-09/NOTE-20260609-11.md) | 2026-06-09 12:33:15 | 50-train 200ep frame export mis-ranks event F1 |
| [NOTE-20260609-10](2026-06-09/NOTE-20260609-10.md) | 2026-06-09 09:46:42 | Final-weight export protocol |
| [NOTE-20260609-09](2026-06-09/NOTE-20260609-09.md) | 2026-06-09 09:45:12 | Frame-F1 checkpoint mis-ranks event F1 |
| [NOTE-20260609-08](2026-06-09/NOTE-20260609-08.md) | 2026-06-09 09:09:04 | Callback export, not final weights |
| [NOTE-20260609-07](2026-06-09/NOTE-20260609-07.md) | 2026-06-09 05:01:34 | 200ep does not fix ep11 checkpoint |
| [NOTE-20260609-06](2026-06-09/NOTE-20260609-06.md) | 2026-06-09 04:04:23 | Gaussian 100-train underperforms smaller runs |
| [NOTE-20260609-05](2026-06-09/NOTE-20260609-05.md) | 2026-06-09 03:19:17 | Gaussian 50-train and 100-train re-run |
| [NOTE-20260609-04](2026-06-09/NOTE-20260609-04.md) | 2026-06-09 02:49:21 | Gaussian scaling breakthrough |
| [NOTE-20260609-03](2026-06-09/NOTE-20260609-03.md) | 2026-06-09 02:09:14 | arch_large small-data collapse |
| [NOTE-20260609-02](2026-06-09/NOTE-20260609-02.md) | 2026-06-09 01:48:26 | Gaussian vs binary 10-train comparison |
| [NOTE-20260609-01](2026-06-09/NOTE-20260609-01.md) | 2026-06-09 01:20:00 | Per-checkpoint threshold sweep protocol |
| [NOTE-20260608-03](2026-06-08/NOTE-20260608-03.md) | 2026-06-09 00:56:51 | Spectral-flux baseline ceiling |
| [NOTE-20260608-02](2026-06-08/NOTE-20260608-02.md) | 2026-06-08 00:44:14 | 100-train threshold recalibration breakthrough |
| [NOTE-20260608-01](2026-06-08/NOTE-20260608-01.md) | 2026-06-08 02:00:00 | Disable dense val event F1 callback |
| [NOTE-20260607-06](2026-06-07/NOTE-20260607-06.md) | 2026-06-07 20:01:00 | Phase 2 100-train scaling |
| [NOTE-20260607-05](2026-06-07/NOTE-20260607-05.md) | 2026-06-07 12:25:00 | Dense train/eval metric alignment |
| [NOTE-20260607-04](2026-06-07/NOTE-20260607-04.md) | 2026-06-07 11:17:32 | Phase 1 canonical dense eval |
| [NOTE-20260607-03](2026-06-07/NOTE-20260607-03.md) | 2026-06-07 09:57:48 | Val-wide threshold sweep, test-time threshold, OOD bottom 3 |
| [NOTE-20260607-02](2026-06-07/NOTE-20260607-02.md) | 2026-06-07 09:46:11 | Bad val threshold sweep and feature profiles |
| [NOTE-20260607-01](2026-06-07/NOTE-20260607-01.md) | 2026-06-07 05:15:00 | Onset detection literature and pipeline options |
| [NOTE-20260606-17](2026-06-06/NOTE-20260606-17.md) | 2026-06-06 17:17:55 | Multi-song eval missing normalization |
| [NOTE-20260606-16](2026-06-06/NOTE-20260606-16.md) | 2026-06-06 16:54:25 | Dense seed must precede model init |
| [NOTE-20260606-15](2026-06-06/NOTE-20260606-15.md) | 2026-06-06 16:37:35 | Timestamp format — system clock at write |
| [NOTE-20260606-14](2026-06-06/NOTE-20260606-14.md) | 2026-06-06 17:20:00 | Uniform grid oracle matches F1 plateau |
| [NOTE-20260606-13](2026-06-06/NOTE-20260606-13.md) | 2026-06-06 14:12:41 | Conv1d zero F1 — confidence collapse from ordered training |
| [NOTE-20260606-12](2026-06-06/NOTE-20260606-12.md) | 2026-06-06 14:10:00 | Hungarian L1 training loss implemented |
| [NOTE-20260606-11](2026-06-06/NOTE-20260606-11.md) | 2026-06-06 11:12:00 | Hungarian matching and clustered predictions |
| [NOTE-20260606-10](2026-06-06/NOTE-20260606-10.md) | 2026-06-06 11:00:00 | Pipeline — pre, model, post, and metrics |
| [NOTE-20260606-09](2026-06-06/NOTE-20260606-09.md) | 2026-06-06 10:30:00 | Research notebook — experiments plus discussion |
| [NOTE-20260606-08](2026-06-06/NOTE-20260606-08.md) | 2026-06-06 09:21:00 | Raw audio vs mel — two separate difficulties |
| [NOTE-20260606-07](2026-06-06/NOTE-20260606-07.md) | 2026-06-06 09:18:00 | `num_queries` vs `n_max_onsets` |
| [NOTE-20260606-06](2026-06-06/NOTE-20260606-06.md) | 2026-06-06 09:15:00 | Overfit shortcuts (GT refs and frozen deltas) |
| [NOTE-20260606-05](2026-06-06/NOTE-20260606-05.md) | 2026-06-06 09:12:00 | Count from times, not a separate head |
| [NOTE-20260606-04](2026-06-06/NOTE-20260606-04.md) | 2026-06-06 09:09:00 | Gap and cluster charts break index alignment |
| [NOTE-20260606-03](2026-06-06/NOTE-20260606-03.md) | 2026-06-06 09:06:00 | Seq2seq goal vs DETR-style K slots |
| [NOTE-20260606-02](2026-06-06/NOTE-20260606-02.md) | 2026-06-06 09:03:00 | Train ordered vs eval Hungarian |
| [NOTE-20260606-01](2026-06-06/NOTE-20260606-01.md) | 2026-06-06 09:00:00 | How event eval works |
