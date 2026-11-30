# Discussion notes

Insights, Q&A, and design reasoning (newest entries first) from research conversations. IDs: `NOTE-YYYYMMDD-NN`. Each entry includes **Timestamp** (`YYYY-MM-DD HH:MM:SS`, local system time at write).

**Related:** [experiment log](EXPERIMENT_LOG.md) · [paper ledger](PAPER_LEDGER.md) · [paper outline](PAPER_OUTLINE.md) · [pipeline architecture](PIPELINE_ARCHITECTURE.md) · [AR onset design](AR_ONSET_DESIGN.md) · [decisions checklist](DECISIONS_CHECKLIST.md)

## Session 2026-11-29 — Stage-2 Step Selection Literature Recreation & StepCOVNet Ablations

### NOTE-20261129-07: Fix #1 + Fix #2 Verification — `context_len=128` + Marginal Note-Kind Aux Lifts `HoldAcc` (`+1.37 pp`), `challenge` Hold (`+2.26 pp`), & `itl_online_2026` (`+0.40 pp`), Plus Stage-2 I/O Speedups

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-29 19:22:24 |
| **Topic** | Evaluation of Fix #1 (`selection_note_kind_marginal_ce`, `w=0.2`, `class_weights=[1.0, 1.5, 1.5, 1.0, 1.0]`) + Fix #2 (`context_len=128`) on `ddcl_mert_allpad_large`, plus `float16` H2D audio & `15.29 GiB` PAD-only MERT Drive archive |

**Context.** Following [`NOTE-20261129-06`](#note-20261129-06-real-world-joint-all-pad-94v-error-audit-why-itl_online_2026-402-of-errors--challenge-026101-gaps-drive-the-remaining-headroom), we tested whether doubling DDCL history (`context_len 64 → 128`) and supervising the 5 exhaustive note kinds directly on top of the 256-way logits (`[single_tap, jump_or_hand, hold_start, hold_end, empty]` with mild `1.5×` weight on rare `jump_or_hand` and `hold_start`) would recover the missed holds/jumps on `challenge` and `itl_online_2026` (`EXP-20261129-08`).

**Discovery.**

1. **Both fixes hit the exact diagnosed weaknesses on `PAD 49v`, `itl_online_2026`, and `challenge`:** Compared against `ddcl_mert_allpad_large_cos56` (`ep 54`), `ctx128_nkaux_cos56` (`ep 56`) lifted `Combined 94v` **`HoldAcc 0.4032 → 0.4169` (`+1.37 pp`**, `Start 0.2583 → 0.2781` `+1.98 pp`) and **`JumpAcc 0.1566 → 0.1658` (`+0.92 pp`)**, lifted **`itl_online_2026` (`+0.40 pp` Top-1 `0.5004 → 0.5044`, `Loss 1.4475 → 1.4431`, `+2.35 pp` Hold `0.3595 → 0.3830`, `+1.54 pp` Jump)**, lifted **`PAD 49v`** (`0.5510 → 0.5532` Top-1, `0.4065` Hold, `0.1726` Jump), lifted **`challenge`** (`0.5244 → 0.5261`, **`HoldAcc +2.26 pp` `0.3790 → 0.4016`**, `0.26–0.51` gap `+0.38 pp`), and cut `"other"` / `hold_end->other` / `hold_start->single` errors (`−70` / `−14` / `−13`).
2. **Why `1.5×` class weighting involves a small `Top-1` calibration trade-off (`−0.16 pp` `94v`, `−0.66 pp` `Fraxtil 45v`):** Because easier `Fraxtil` / non-challenge charts (`81.35%` single taps overall) don't suffer as strongly from hold/jump under-prediction, applying `1.5×` universally slightly raised false-positive `single->hold_start` (`466 → 495`) and `single->jump` (`413 → 439`), nudging `Fraxtil 45v` Top-1 `0.5714 → 0.5648` (`Loss 1.1596 → 1.1710`) while still setting an all-time Fraxtil single-model `HoldAcc` (`0.4359`) and `1` unconstrained FR violation (`dist/kind 0.9943/0.9972`).
3. **Stage-2 I/O & boot efficiency fixed cleanly for future runs:** Keeping `audio_cache_dtype="float16"` intact through `gather_step_audio_windows` / `build_ddcl_step_examples` and guarding non-autocast `fp32` paths with `_match_audio_dtype` halves DDCL's `37.7 GB/epoch` CPU→GPU PCIe traffic cleanly, while packing `final_data_pad__mert_l2_6_10_16.tar` (`15.29 GiB`, `316` ITL + Vocaloid files, `0` Mizuki) eliminates downloading `~43 GB` of unused Mizuki features on Stage-2 Colab launches.

**Implication.** Stage-2 modeling has reached a clean Pareto frontier on `All-PAD 94v`: `cos56` (`0.5597` Top-1 / `1.2399` Loss) + `ctx128_nkaux` (`0.4169` HoldAcc / `0.5532` PAD 49v / `0.5044` ITL) + `AllPAD_3fam_8m_eq` (`0.5750` `94v`). Ready to promote into [`PAPER_OUTLINE.md`](PAPER_OUTLINE.md).

**Related.** [EXP-20261129-08](EXPERIMENT_LOG.md#exp-20261129-08-real-world-joint-all-pad-context_len128--5-way-marginal-note-kind-aux-loss-ddcl_mert_allpad_large_ctx128_nkaux_cos56--stage-2-speedups-float16-h2d--1529-gib-pad-mert-archive) · [NOTE-20261129-06](#note-20261129-06-real-world-joint-all-pad-94v-error-audit-why-itl_online_2026-402-of-errors--challenge-026101-gaps-drive-the-remaining-headroom)

### NOTE-20261129-06: Real-World Joint All-PAD `94v` Error Audit — Why `itl_online_2026` (`40.2%` of errors) & `challenge` `0.26–1.01` beat-gap holds/jumps drive the remaining headroom

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-29 17:00:00 |
| **Topic** | Root-cause breakdown of `ddcl_mert_allpad_large_cos56/best_acc.pt` across all `94` held-out validation charts (`42,053` steps, `18,519` errors, zero-CU local RTX 2080) |

**Context.** After `EXP-20261129-06` achieved `0.5597 / 0.5803` (`Combined 94v`) and `0.5714 / 0.5883` (`Fraxtil 45v`) with `DDCL-MERT-Large-AllPAD`, aggregate difficulty/super-split stats still showed `challenge` (`38` charts, `58.9%` of steps) lagging `hard` (`0.5245` vs `0.5974`) and `PAD 49v` lagging `Fraxtil 45v` (`0.5510` vs `0.5714`). We extracted MERT `L2+6+10+16` locally for the `17` missing `itl_online_2026` val songs and ran a full per-pack, per-chart, beat-gap, and rank-2 error audit ([EXP-20261129-07](EXPERIMENT_LOG.md#exp-20261129-07-real-world-joint-all-pad-94v-error-audit-ddcl_mert_allpad_large_cos56--isolating-the-itl_online_2026-402-of-errors-challenge-026101-gap-drops--690-top-2-coin-flip-regime)).

**Discovery.**

1. **`PAD 49v` vs `Fraxtil 45v` is a bimodal pack split, not a `Vocaloid` weakness:** `vocaloid_project_pad_pack_4th` (`25` ch, `9,268` steps) actually scores **`0.6323` Top-1 / `1.0607` Loss / `0.4648` HoldAcc / `0.2142` JumpAcc** (nearly tying `fraxtil_s_beast_beats` `0.6372`), and its `challenge` subset hits `0.5857`. The entire `PAD 49v` drag (`0.5510 / 1.2993`) comes from **`itl_online_2026`** (`24/24` `challenge` charts, `14,917` steps = `35.5%` of all `94v` steps and `60.2%` of all `challenge` steps), which scores **`0.5004` Top-1 / `1.4475` Loss / `0.3595` HoldAcc (`HoldStart 0.2140`) / `0.1240` JumpAcc** and contributes **`7,452 / 18,519 = 40.2%` of ALL `94v` errors**. Notably, unlike Fraxtil/Vocaloid (5 difficulties per song), all `24/24` ITL val songs (`221` train songs) are single-chart tech/stamina `challenge` releases (`m=7..13`, `mean_density=2.07`), with huge song-to-song variance (`0.3898` on `7300_12_tau_exended` [`1,005` err alone = `5.4%` of `94v`] vs `0.6604` on `3247_09`). On the Fraxtil side, `tsunamix_iii/challenge` (`5` ch, `3,229` steps) is the lowest slice (`0.4745` Top-1 / `1.5897` Loss), dominated by non-`single->single` errors on `spirit` (`252/423` errors).
2. **`challenge` fails at medium/wide beat gaps (`0.26–1.01`) and note-type transitions, NOT fast 16th streams:** Contrary to intuition, `challenge` (`38` ch, `24,786` steps) achieves its **highest** accuracy on fast `<=0.26`-beat streams (**`0.5676` Top-1**; `0.6083` on Fraxtil!), but drops to `0.5127` at `0.26–0.51` (`5,981` errors = `50.7%` of challenge errors) and plunges to **`0.4557`** at `0.51–1.01` (`−14.78 pp` vs `non-challenge` `0.6035`!). Why: on `challenge`, `36.8%` of all errors (`4,342 / 11,787` vs `26.4%` non-challenge) are hold/jump/other errors (`hold_start->single 815`, `hold_end->other 736`, `jump->single 691`, `other 1,515`), leaving `HoldStart = 0.2331` and `JumpAcc = 0.1388` while `single->single` stays much tighter.
3. **`69.0%` of `single->single` misses already rank GT at #2 (`Top-2 = 0.7988` vs `Top-1 = 0.5596`):** Across all `94v`, `Top-2` is **`+23.92 pp`** above `Top-1` (`0.7667` vs `0.5244` on `challenge`), and `8,558 / 12,398` (`69.0%`) `single->single` mispredictions have exact GT as the runner-up class (while symmetric mirrors account for only `19.1%`, `lr_mirror 5.9%`). That directly explains why diverse `DDCL + ITGPT + DDC` probability ensembles (`AllPAD_3fam_8m_eq`) gained `+1.53 pp` overall (`0.5597 → 0.5750`) and `+1.71 pp` on `PAD 49v` (`0.5510 → 0.5681`): ensembling helps break the two-choice routing tie, whereas future single-model gains on `94v` require better **hold-start / jump recall on `challenge` (`0.26–1.01` gaps)** and/or **`single->single` forward lookahead**.

**Implication.** This gives a complete, publishable diagnostic story for `PAPER_OUTLINE.md` (`C17`–`C19`): (1) real-world `94v` error mass concentrates heavily in single-chart tech `challenge` packs (`itl_online_2026` `40.2%`, `tsunamix_iii/challenge` `0.4745`), (2) `challenge` difficulty fails disproportionately on expressive `hold_start` / `jump` transitions across `0.26–1.01` beat gaps (`36.8%` of errors) rather than fast streams, and (3) `69.0%` of `single->single` errors lie in rank-2 binary routing choices (`Top-2 0.7988`). Either promote cleanly into paper drafting now, or target one focused Stage-2 follow-up at `hold_start`/`jump` loss/factorization on `challenge` (`D-allpad`).

**Related.** [EXP-20261129-07](EXPERIMENT_LOG.md#exp-20261129-07-real-world-joint-all-pad-94v-error-audit-ddcl_mert_allpad_large_cos56--isolating-the-itl_online_2026-402-of-errors-challenge-026101-gap-drops--690-top-2-coin-flip-regime) · [NOTE-20261129-05](DISCUSSION_NOTES.md#note-20261129-05-real-world-joint-all-pad-925t94v-beats-dataset-a-specialization-outright-05714--05883-0-viol-across-all-94-charts-3-family-grand-ensemble-hits-05750--05967-94v-05681-49v-05843-45v-native-colab-torch_tpu-speedups--hbm-fixes)

### NOTE-20261129-05: Real-World Joint All-PAD (`925t/94v`) beats Dataset-A specialization outright (`0.5714 / 0.5883`, `0` viol across all 94 charts); 3-Family Grand Ensemble hits `0.5750 / 0.5967` (`94v`), `0.5681` (`49v`), `0.5843` (`45v`); Native Colab `torch_tpu` speedups & HBM fixes

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-29 16:13:00 |
| **Topic** | Real-World Joint All-PAD (`925t/94v`) scaling across DDCL / ITGPT / DDC, Wave 4 `E7`/`E8`/`AllPAD_3fam_8m` ensembles, 9-chart multi-pack E2E `.sm` verification, and native Colab `torch_tpu` engineering |

**Context.** Following Wave 2b/3 (`NOTE-20261129-04`), we pushed PAD→Fraxtil transfer (`DDCL-PAD-FT Cos48`, `ITGPT-PAD-FT` 2-seed soup, `E6`/`E7`/`E8` on Dataset A), then pivoted our main track to a **Real-World General-Purpose Joint All-PAD (`D-allpad`)** selector trained jointly across all 3 pure 2-foot dance-pad packs (`itl_online_2026 + vocaloid_project_pad_pack_4th + literature_fraxtil_orig`, `362t/38v` songs, **`925t/94v` std charts**, `405,629 / 42,053` steps via `SelectionDatasetConfig.extra_sources`), evaluated across `Combined 94v`, `PAD 49v`, and `Fraxtil 45v`. Alongside training, we added native Colab `torch_tpu` support (`5b2738b` → `4d35518`) and audited 9 end-to-end `scripts/generate.py` `.sm` outputs across all 3 packs.

**Discovery.**

1. **Joint All-PAD scaling with higher capacity beats single-dataset fine-tuning outright (`EXP-20261129-06`):** Scaling `DDCL-MERT` from `4.64M` (`256u`, `[8,16]`) to **`5.70M` (`384u`, `conv=[16,32]`)** on `925t/94v` (`ddcl_mert_allpad_large_cos56`) beat even our PAD→Fraxtil fine-tuned champion on `Fraxtil 45v` (**`0.5714` Micro / `0.5883` Macro / `0.8141` Top-2 / `1.1596` Loss / `0.4224` HoldAcc / `0` unconstrained violations / `−49.38 pp` Δzeros**) with **zero** Fraxtil-only fine-tuning, while holding **`0.5597 / 0.5803` and `0` unconstrained violations across all 94 combined val charts** and `0.5510 / 0.5730` on `PAD 49v`. Across all 3 families (`DDCL-Large 5.70M`, `ITGPT-Large 19.7M` hitting `0.5233/0.5378` `94v` & `0.5295/0.5512` `49v`, `DDC 256u/384u` hitting `0.5577/0.5807` `94v`), joint multi-pack diversity improved generalization on both Fraxtil and ITL/Vocaloid simultaneously.
2. **3-family probability ensembling unlocks massive real-world & benchmark gains (`0.5750` `94v`, `0.5869` `45v`), while weight soups cut ITGPT violations `17.3×` (`104 → 6`) at `1×` cost:** Combining `2× DDCL-MERT-Large + 2× ITGPT-MERT + 4× DDC` with equal probability weights (`AllPAD_3fam_8m_eq`) pushed **Combined `94v` to `0.5750 / 0.5967 / 1.1521`**, **`PAD 49v` to `0.5681 / 0.5920 / 1.1990`** (`+1.71 pp` over single `D1`), and **`Fraxtil 45v` to `0.5843 / 0.6019 / 1.0887` (`0.4383` HoldAcc)** — nearly tying the Dataset-A fine-tuned **`E8_soup_acc_eq` champion (`0.5869 / 0.6054 / 1.0785`, `PPL 2.940`)**. Official `94v` constrained FR (`AllPAD_2fam_6m_ddcl_ddc`) verified **`0` violations across all 94 charts (`1.0000`)**, `dist/kind 0.9842/0.9866`, `1,612` clean holds, and `doublestep=0.000062`. Meanwhile, a zero-overhead 50/50 weight soup of `s42 + s123` `ITGPT-PAD-FT` (`1×` cost) reached `0.5189 / 0.5294 / 0.7731 Top-2 / 0.4153 Hold` and cut unconstrained FR violations `104 → 6`.
3. **End-to-end `.sm` chart generation passes cleanly across all 3 real-world genres (`9/9` valid playable charts):** Running `scripts/generate.py` (Stage-1 `1,713t silneg002` + Stage-2 `DDCL-MERT-Large-AllPAD`, `DDCL-PAD-FT` soup, or `DDC-384u`) across held-out `Fraxtil` (`deal_with_it`, `130 BPM`), `itl_online_2026` (`4349_10_deborah`, `132 BPM`), and `vocaloid_4th` (`loop`, `80 BPM`) yielded **`0` hold violations, `0` doublesteps, and `0` hands on all 9 generated `.sm` charts**, with MERT-conditioned selectors generating far richer holds and jumps (`72/17/18` holds on `DDCL-MERT-Large-AllPAD`) than audio-free `DDC-384u` (`22/8/1`).
4. **Native Colab `torch_tpu 0.2.0` engineering lessons (`5b2738b`, `c9e018f`, `4d35518`):** Colab TPUs ship native `torch_tpu` (`PrivateUse1`, using `torch.accelerator.*` since `torch.tpu.{is_available,synchronize}` are internal-only) rather than `torch_xla`. Eliminating `losses.py` boolean masking + wrapping `nn.LayerNorm` in FP32 (`prepare_model_for_tpu`) + explicit TPU attention + `torch.compile(backend="tpu")` accelerated live `V5E1` epochs **`16.4×–17.1×` (`139.2s → 8.5s`)**. A full `925t/94v` `ITGPT` `V5E1` run then surfaced two deeper TPU pitfalls (`ep 001=1055s` from `361` variable-length val compilations + `ep 003` HBM0 OOM at `16 GiB`): `mark_step`/`optimizer_step` had been no-ops on `device.type == "tpu"` (letting host prefetch race ahead of `MaterializationWorker`), and `_run_itgpt_window` / `DDCL` eval altered mask presence / tail batch shapes. Adding per-step `synchronize(device)` barriers, static masks/tail padding, and dedicated compiled `eval_model` reuse resolved both cleanly (`4d35518`).

**Implication.** **Main research objective achieved:** StepCOVNet now has both a validated **Dataset A literature benchmark** (`E8_soup_acc_eq` `0.5869 / 0.6054 / 1.0785`, `Arm K` Stage-1 `0.7904 / 0.8130 evF1 / 0.8204 raw-audio`) and a **real-world general-purpose Joint All-PAD Stage-2 system** (`DDCL-MERT-Large-AllPAD` single-model `0.5597/0.5803` `94v` & `0.5714/0.5883` `45v`, `AllPAD_3fam_8m_eq` `0.5750/0.5967/1.1521` `94v`, `9/9` valid E2E `.sm` charts across Fraxtil + ITL + Vocaloid), plus first-class CUDA and TPU compute backends ready for paper drafting (`PAPER_LEDGER.md` / `PAPER_OUTLINE.md`).

**Related.** [EXP-20261129-06](EXPERIMENT_LOG.md#exp-20261129-06-real-world-joint-all-pad-925t94v-single-model--3-family-grand-ensemble-champions-wave-3b4-e8-dataset-a-record-multi-pack-e2e-sm-audit--native-colab-tpu-support) · [PAPER_LEDGER.md](PAPER_LEDGER.md) (`C19`, `D-allpad`, `T-sel-scaling`)

### NOTE-20261129-04: Pure 2-foot PAD-pack pretraining + `--init_weights` transfer shatters single-model Stage-2 Loss (`1.1578 / PPL 3.183`) & HoldAcc (`0.4205`); `DDC-256u` hits `1.2069` (2-seed); ensembles reach `0.5716 / 0.5925 / 1.1298` with `0` doublesteps

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-29 11:13:00 |
| **Topic** | Wave 2b/3 PAD-pack pretraining + transfer (`ddcl_mert_pad_cos48 -> ddcl_mert_pad_ft_fraxtil`), `DDC-256u` 2-seed scaling, `ITGPT` 2×2 grounding/recency matrix, and Wave 3 playability + E2E verification |

**Context.** Following Wave 2 (`EXP-20261129-04`), we isolated `ITGPT` recency/context/radius trade-offs, fixed `DDC` underfitting (`128u+cos80 → 256u+plateau80`, plus `seed=123` and `rdrop=0.3`), trained `DDCL-MERT Wave 2` on `final_data` pure 2-foot PAD packs (`281t/29v`, `520t/49v` charts) with Dataset A `--init_weights` fine-tuning, and ran cross-family ensemble + `playability.py` + `scripts/generate.py` end-to-end checks.

**Discovery.**

1. **Pure 2-foot PAD pretraining (`ddcl_mert_pad_cos48`) transfers super-linearly onto Dataset A:** Filtering `final_data` strictly to pure 2-foot PAD packs (`itl_online_2026 + vocaloid_project_pad_pack_4th`, excluding `mizuki` 4K keyboard + 10 neg-BPM + `edit` charts) gave Zero-Shot Dataset A `HoldAcc 0.3891`, `0` viol, `dist/kind 0.9924/0.9965` (`hold_start 0.0530` vs GT `0.0526`). Fine-tuning via `--init_weights` (`ddcl_mert_pad_ft_fraxtil`) shattered every prior single-model Stage-2 calibration & hold record: **`Loss 1.1578 / PPL 3.183`** (`−0.0778` vs from-scratch Wave 2 DDCL `1.2356`), **`HoldAcc 0.4205`** (`HoldEnd 0.5864`, `+1.92 pp` over `ITGPT v3`), **`Top-2 0.8101`**, `0.5599 / 0.5752`, **`Δzeros −43.16 pp`**, and was still climbing at Ep 28 (`best_acc == last`).
2. **2×2 ITGPT causal decomposition separates grounding from pattern transitions:** `attack_sustain + no_abs_pos` doubles/triples audio sensitivity (`Δzeros −5.64 pp` without recency; `−3.34 pp` with `r=3, ctx=500`), whereas **`panel_recency + density` is required for `+1.38 pp` Top-1 (`0.5013` vs `0.4875`) and `+6.03 pp` JumpAcc (`0.1736` vs `0.1133`)**. Meanwhile `r=3, ctx=500` delivers lowest `ITGPT` Loss (`1.3310 / PPL 3.785`) & highest `ITGPT` HoldAcc with recency (`0.3882`).
3. **`DDC-256u + Plateau80` (`888k`, `no audio`) replicates cleanly across seeds:** Moving from `128u+cos80+EMA` (which underfit to `1.2377`) to `256u+plateau80` without EMA lag pushed `DDC` to **`1.2069–1.2090` Loss / `0.5490–0.5509` Micro / `0.5698–0.5736` Macro / `HoldAcc 0.3564` / `JumpAcc 0.1015`**.
4. **Playability & E2E verification (`playability.py` + `generate.py`):** Cross-family `E3` (`0.5697 / 0.5886 / 1.1298 Loss / 0.4130 HoldAcc`) and `E4b` (`0.5716 / 0.5925 / 1.1334`) achieve **`0.0000` doublesteps**, `0` hold violations, and `671` clean holds. Real end-to-end `scripts/generate.py` on `deal_with_it.ogg` (`Stage-1 1,713t silneg002 + Stage-2 DDCL-W2`) produces a valid `130.000 BPM` `.sm` with `594` steps, `61` holds, `0` hold violations, and `0` doublesteps.

**Implication.** Next: (1) push `DDCL-PAD-FT` with `Cos48 lr=5e-4` on `A100` (`exp-sel-a100`) and pretrain `ITGPT-MERT` on `final_data` PAD (`exp-sel-l4`) → `--init_weights` Dataset A fine-tune; (2) check `ITGPT` `r=7, ctx=500` on `T4` (`exp-sel-t4`); (3) evaluate `E5` ensembles incorporating `DDCL-PAD-FT` + `ITGPT-PAD-FT` + `DDC-256u` 2-seed soup.

**Related.** [EXP-20261129-05](EXPERIMENT_LOG.md#exp-20261129-05-wave-2b3-stage-2-breakthroughs--ddcl-pad-ft-11578-loss--04205-holdacc--08101-top-2-ddc-256u-2-seed-12069-loss--05509-itgpt-grounding-matrix--05716--05925--11298-ensembles--e2e-generatepy)

### NOTE-20261129-03: Wave-1/2 causal synthesis — `84.4%` parity gap, `rdrop + panel_aux` strict win (`+0.79 pp`), `attack_sustain + no_abs` breaks `0.5013` on `ITGPT`, and full `DDCL-MERT` hits `0.5615 / 0.5860`

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-29 10:08:00 |
| **Topic** | Stage-2 Step Selection Wave 1 error diagnostics + Wave 2 Tier-C ablations (`DDCL-MERT` `0.5615/0.5860`, `ITGPT-MERT` `0.5013/0.5117`, `rdrop + panel_aux` causal ablation) |

**Context.** Following `EXP-20261129-02`, we audited Dataset A (`45v`, `17,868` steps) errors quantitatively, swept ensembles and decoding strategies, and designed Wave-2 Tier-C features (`panel_recency`, `ddcl_future_rhythm`, `density`, `mert_attack_sustain`, `use_abs_pos=false`, `rdrop_kl_weight`, `panel_aux_loss_weight`).

**Discovery.**

1. **Where Stage-2 errors live (`EXP-20261129-03`):** On `DDCL-MERT + HoldState`, `84.4%` (`ITGPT`: `85.4%`) of all Top-1 errors occur on `>0.26`-beat gaps (`single -> single` mirror/footing parity errors account for `71.5%`/`73.9%`), followed by `hold_start_only -> single` (`458`) and `jump -> single` (`369`). Missing `use_difficulty_input` explained ITGPT's `−12.1 pp` gap on `meter 1–4`.
2. **`rdrop=0.5 + panel_aux=0.15` is a strict win on Dataset A (`EXP-20261129-04`):** In matched `r=3, ctx=500` RTX 2080 runs, enabling `rdrop=0.5 + panel_aux=0.15` beat `0.0/0.0` on **every metric** (`+0.79 pp` Micro `0.4875 → 0.4954`, `+0.78 pp` Macro `0.4971 → 0.5049`, `+0.80 pp` HoldAcc `0.3634 → 0.3714`, `−0.0260` `best_acc` Loss, zero Ep-36 loss drift `1.4014 → 1.3740`).
3. **`use_mert_attack_sustain` + `use_abs_pos=false` lifts ITGPT past `0.5013` and doubles `Δzeros` audio sensitivity:** Adding pre/post onset attack-sustain pooling and removing absolute token position pushed `ITGPT-MERT` from `0.4947 → 0.5013` Micro (`+1.22 pp` Macro `0.4995 → 0.5117`), `JumpAcc 0.1736`, and `Δzeros Top-1 −3.18 pp`.
4. **Full Tier-C `DDCL-MERT` sets new all-time Stage-2 records (`0.5615` Micro / `0.5860` Macro / `1.2356` `best` Loss / `0` `last` viol):** Adding `panel_recency + ddcl_future_rhythm + density + panel_aux=0.15` raised `DDCL-MERT` Macro Top-1 by `+0.88 pp` over Wave 1 (`0.5772 → 0.5860`) and lowered `best_acc` Loss by `−0.0518` vs `EXP-20261129-02`, with a minor `HoldAcc` dip (`0.3873 → 0.3793`, symmetric with `ITGPT`'s `panel_recency` dip `0.4013 → 0.3714`).
5. **Cross-architecture probability ensembles unlock substantial free headroom:** Averaging probabilities (`prob` > `logit`) of `DDCL-NoHS + DDCL-HS + ITGPT-HS` hit `0.5678` Micro / `0.5874` Macro / `1.1612` Loss / `0.4013` HoldAcc (`DDCL-HS + ITGPT-HS + DDC-HS` reached **`1.1432` Loss / `PPL 3.137`**).

**Implication.** Next: (1) isolate `ITGPT v3 + rdrop=0.5 + panel_aux=0.15` without `panel_recency` (`RTX 2080`) and synthesize `r=3 + ctx=500 + attack_sustain + no_abs` (`T4`), (2) test `rdrop_kl_weight=0.3` on `DDCL-MERT` (`A100`), and (3) scale both `DDCL-MERT` and `ITGPT-MERT` on `final_data` pure 2-foot PAD packs (`281t/29v` valid, excluding `mizuki` 4K keyboard + 10 negative-BPM/edit tracks) and transfer to Dataset A via `--init_weights`.

**Related.** [EXP-20261129-03](EXPERIMENT_LOG.md#exp-20261129-03-wave-1-stage-2-dataset-a-diagnostics-error-audit-ensembles-decoding--ablations-ddcl-hsbpdiffcos80-best-160-pp--Δshuf-hold-−1408-pp-itgpt-compact-r7-jumpacc-01783) · [EXP-20261129-04](EXPERIMENT_LOG.md#exp-20261129-04-wave-2-stage-2-tier-c-records-ddcl-mert-0561505860-itgpt-mert-0501305117--Δzeros-−318-pp-clean-rdrop05paux015-079-pp-ablation)

### NOTE-20261129-02: Stage-2 StepCOVNet ablations shatter `HoldAcc > 0.40`, cure ITGPT's audio blindness (`+0.09 pp → −8.19 pp`), lift `DDCL-MERT` to `0.5607/0.5823` (`−13.33 pp` hold grounding), and eliminate `100%` of unconstrained free-run violations

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-29 08:10:00 |
| **Topic** | Stage-2 StepCOVNet Dataset A (`D-frax-orig`, `45v`, `17,868` steps) ablations: (1) explicit causal 4-panel hold-state input (`use_hold_state_input=true`) across DDC / DDCL / DDCL-MERT / ITGPT-MERT; (2) Stage-2 MERT (`L2+6+10+16`, pre/post onset attack-sustain split) + leak-free gated step-aligned audio fusion + T5 cross-attention bias + factored 4-panel step input |

**Context.** After locking the 3-way Dataset A Stage-2 literature baseline table ([EXP-20261129-01](EXPERIMENT_LOG.md#exp-20261129-01-stage-2-step-selection-literature-baseline-recreation-on-dataset-a-ddc-lstm-ddcl-convlstm-itgpt-transformer--ddcl-leads-at-0553805766--879-pp-hold-grounding-itgpt-131m-is-audio-blind-on-81-songs)), we executed the two planned StepCOVNet Stage-2 ablations on identical Dataset A (`seed=42`, `4×` mirror aug) while keeping every new architectural flag `default=False` so paper-faithful baselines remain bit-for-bit reproducible.

**Discovery.**

- **Causal leakage catch in `ItgptSelectionModel`:** Before running `use_hold_state_input=true` on ITGPT, we caught a subtle causality bug: feeding `hold_states` into the bidirectional `audio_layers` (`audio_aux_enc`) would leak `codes[t]` via `hold_states[t+1]`. Adding `SelectionDatasetConfig.audio_aux_indices` strips `hold_states` before `audio_aux_enc` (verified to `1e-6` in `test_itgpt_aligned_fusion_hold_state_causality_and_prefix_parity`), preserving both exact autoregressive causality and single-pass `pre_audio_ctx` decoding speed.
- **Finding 1 — Explicit causal 4-panel hold-state input (`use_hold_state_input=true`) eliminates unconstrained free-run grammar violations across every family:**
  - **DDCL (mel):** Unconstrained violations collapse **`277 → 0` (`100.0%` valid without inference masking!)**, free-run distribution fidelity hits **all-time highs `dist = 0.9946 / kind = 0.9971`** (vs `0.9828 / 0.9875`), over-generated `hold_start` drops from `0.1273 → 0.0434` (vs GT `0.0526`), `best.pt` calibration improves (`val_loss 1.2525 → 1.2385`), `HoldAcc` rises (`0.3770` `best` / `0.3817` micro / `0.3908` macro `last`), and `shuffle HoldAcc` strengthens (`−8.79 → −9.12 / −10.06 pp`).
  - **DDCL-MERT:** Unconstrained violations drop **`12.5×` (`100 → 8`, `val = 0.9999`)**, free-run `hold_start` (`0.0299 → 0.0474`) and `fast_jack` (`0.0107 → 0.0245`) snap right toward GT (`0.0526 / 0.0298`), while `best_acc` sets **all-time Stage-2 highs on `Macro Top-1` (`0.5823`), `JumpAcc` (`0.1617`), and `shuffle HoldAcc` (`−12.77 pp` / `last −13.33 pp`)** and lifts `HoldAcc` to **`0.3873 / 0.3896` micro (`0.3965` macro, `HoldEnd 0.5554`)**.
  - **ITGPT-MERT:** Unconstrained violations collapse **`617 → 0` (`100.0%` valid vs `383` on paper ITGPT)**, while lifting `HoldAcc` to **`0.4013` micro / `0.4021` macro**!
  - **DDC (audio-free):** Sets **all-time lowest Stage-2 `val_loss = 1.2133` (`PPL 3.365`)**, boosts `Top-1 +0.69 pp` (`0.5410 → 0.5479`, macro `0.5587 → 0.5669`), `Top-2 0.7982`, and `JumpAcc +1.41 pp`. *(Honest nuance: on audio-free DDC, `HoldAcc` dips `0.3223 → 0.3022` because knowing a panel is held prevents illegal steps on other panels but cannot detect when a sustained sound ends without audio.)*
- **Finding 2 — Stage-2 MERT (`L2+6+10+16`, pre/post onset attack-sustain split) dominates log-mel DDCL across every metric:**
  - Just like Stage-1 `C10`, replacing scratch 2D log-mel ConvLSTM with pre/post onset split MERT (`Linear(2048, 256)` + `lstm_dropout`) lifts DDCL to **all-time micro `Top-1 = 0.5607`** (`+0.69 pp` vs log-mel `0.5538`), **`Top-2 = 0.8026 / 0.8037`** (first `>0.800`), `Loss 1.2358` (vs `1.2525`), `HoldAcc 0.3803` (`+HoldState 0.3896 / 0.3965` macro), `JumpAcc 0.1405` (`+HoldState 0.1617`, `+5.78 pp`), and **`1.38–1.52×` stronger `M-grounding` (`shuffle HoldAcc −12.16 to −13.33 pp` vs `−8.79 pp`, `zeros Top-1 −42.33 pp`)**.
- **Finding 3 — Step-aligned gated audio fusion + T5 cross-attention bias + factored 4-panel step input completely cures ITGPT's audio blindness and breaks `0.400` `HoldAcc`:**
  - Un-gated `10.9M` v1 immediately proved the diagnosis (`shuffle Top-1 −3.26 pp / HoldAcc −8.79 pp` at Ep 8 vs paper's `+0.10 / +0.09 pp`) but overfit 81 songs (`tr_ce 0.75` by Ep 14).
  - Adding `0.1`-init learnable `aligned_audio_gate` + `audio_dropout=0.5` + `radius=3` + `3+1+2` blocks (`v2`, `6.25M`, `13.6 s/ep` = `4.4×` faster) stopped collapse, kept strong grounding (`shuffle HoldAcc −8.33 pp`, `zeros −11.23 pp`), and hit `dist 0.9932 / kind 0.9964` (`jump 0.0479` vs GT `0.0478`), exposing that ITGPT's remaining `StepAcc` gap came from opaque 256-ID embeddings + `20%` `history_dropout` + missing post-cross `step_aux` FiLM.
  - Fixing all three via `use_factored_step_input=true` (17-dim 4-panel `bag_of_arrows` + post-cross `step_aux` FiLM) + `history_dropout_max=0.0` + `beat_phase` + `use_hold_state_input=true` (`v3`, `7.08M`, `14.0 s/ep`) beat paper ITGPT on calibration (`1.3441` vs `1.3625`), jumped `+2.76 pp` `Top-1` over v2 (`0.4947` micro / `0.4995` macro), hit **all-time highest `HoldAcc = 0.4013` micro / `0.4021` macro** (`HoldStart 0.2558`, `HoldEnd 0.5520`) and `JumpAcc = 0.1594`, held `shuffle HoldAcc −7.86 to −8.19 pp`, and produced **`0` unconstrained free-run violations**.

**Implication.** `PAPER_LEDGER` §6's hold-note goal (**beat log-mel DDCL's `0.3737` `HoldAcc` with verified causal hold validity**) is now decisively achieved by BOTH `DDCL-MERT + HoldState` (`0.3896` micro / `0.3965` macro, overall Dataset A `Macro Top-1 = 0.5823` & `JumpAcc = 0.1617` champion) and `ITGPT-MERT-Aligned + Factored + HoldState` (`0.4013` micro / `0.4021` macro `HoldAcc`, `0` unconstrained violations). On 81 songs, `DDCL-MERT (+ HoldState)` wins overall `Top-1` (`0.5607/0.5823` vs `0.4947/0.4995`) because its local `±8`-step recurrence has lower variance than a `7.08M` full-chart Transformer; the natural next step (Option 3) is scaling **both** `DDCL-MERT + HoldState` and `ITGPT-MERT-Aligned + Factored + HoldState` to full `final_data` (`1,713t / 176v`, `21×` more songs) — where Transformer capacity should overtake ConvLSTM just as in Stage 1 — and wiring the winning Stage-2 selector into `src/stepcovnet/generator.py` for end-to-end raw-audio → playable `.sm` generation.

**Related.** [EXP-20261129-02](EXPERIMENT_LOG.md#exp-20261129-02-stage-2-step-selection-stepcovnet-ablations-on-dataset-a-causal-hold-state-input--mert-l261016--step-aligned-gated-fusion--factored-step-input--ddcl-mert-wins-overall-0560705823--1333-pp-hold-grounding-itgpt-mert-breaks-04013-holdacc--0-free-run-violations) · [EXP-20261129-01](EXPERIMENT_LOG.md#exp-20261129-01-stage-2-step-selection-literature-baseline-recreation-on-dataset-a-ddc-lstm-ddcl-convlstm-itgpt-transformer--ddcl-leads-at-0553805766--879-pp-hold-grounding-itgpt-131m-is-audio-blind-on-81-songs) · [PAPER_LEDGER.md](PAPER_LEDGER.md) (`C17`, `C18`, `T-sel-ablations`)

### NOTE-20261129-01: Dataset A 3-way Stage-2 step selection recreation reveals **DDCL ConvLSTM** leads (`0.5538/0.5766`, `−8.79 pp` hold grounding) while reference-faithful **ITGPT** (`13.11M`) is audio-blind (`+0.09 pp` hold) and overfits on 81 songs

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-29 04:45:30 |
| **Topic** | Dedicated `src/stepcovnet/selection/` Stage-2 package + paper-faithful Dataset A (`D-frax-orig`, `81/9` songs, `405/45` standard charts, `17,868` val steps) recreation of DDC (`donahue2017ddc`), DDCL (`omalley2025ddcl`), and ITGPT (`omalley2026itgpt`) with `M-grounding` and free-run validity diagnostics |

**Context.** After locking Stage-1 step placement (`Arm K` `0.79043` / `0.81303` `evF1` / `0.8204` raw-audio on Dataset A; `1,713t` `0.86493` `48v` / `0.84206` silence-safe `176v`), we moved to **Stage-2 step selection** (predicting 4-panel StepMania arrow patterns `0..255` given placed step times). Following the same literature-first protocol (`NOTE-20260814-01`), we built a dedicated `src/stepcovnet/selection/` package (leaving legacy `core/arrow_models.py` untouched) and trained strictly paper-faithful recreations of **DDC LSTM**, **DDCL ConvLSTM**, and **ITGPT Transformer** (aligned 1-to-1 with official `miguelomalley/ITGPT` `sym.py` / `sym_config.py` / `sym_encoders.py`) on Dataset A before running any StepCOVNet improvements.

**Discovery.**

- **DDCL ConvLSTM (`2.61M`, log-mel `radius=7`, `±8` step audio window) wins Dataset A cleanly (`EXP-20261129-01`):**
  - `best_acc.pt` (Ep 76): **`0.5538` micro / `0.5766` macro `Top-1`** (`+1.28 / +1.79 pp` over DDC), `StepAcc 0.5790`, `HoldAcc 0.3690`, `JumpAcc 0.1039`. `best.pt` (Ep 38): `Loss 1.2525` (`PPL 3.499`), **`HoldAcc 0.3737`** (`HoldStart 0.2558` vs DDC `0.1761`, **`+7.97 pp`**; `HoldEnd 0.5126`).
  - **Audio grounding (`M-grounding`) proves O'Malley's core hold-note hypothesis quantitatively:** Shuffling step audio across steps in a chart drops DDCL overall `Top-1` by `−1.83 pp` (`loss +0.1235`), **and drops `HoldAcc` by `−8.79 pp` (`0.3737 → 0.2858`)**! Because DDCL feeds step `t`'s `±8` neighboring step spectrograms directly into its fusion MLP with zero alignment ambiguity, the audio path genuinely drives hold-note decisions.
- **DDC LSTM (`0.24M`, no audio, 4× mirror symmetry) is a surprisingly strong symbolic prior — but collapses expressive patterns in free-run:**
  - `best.pt` (Ep 62) achieves the **best calibration (`val_loss = 1.2215`, `PPL = 3.392`)** and `best_acc.pt` (Ep 58) reaches **`0.5410` micro / `0.5587` macro `Top-1`** (exceeding DDCL's published DDC `0.4974` by `+4.4 pp`, aided by 4× DDR mirror symmetry).
  - Yet in free-running generation (`best.pt`), DDC collapses expressive patterns: `hold_start = 0.0127` (`4.1×` below GT `0.0526`), `jump = 0.0122` (`3.9×` below GT `0.0478`), `fast_jack = 0.0041` (`7.2×` below GT `0.0298`).
- **Reference-faithful ITGPT Transformer (`13.11M`, 4-codebook `512`-entry cosine RVQ + CNN bypass gate + T5 `rel_pos_bias` + 13-bucket musical-rhythm `AuxEncoder` + dual FiLM + 6+2 interleaved cross/self + 6 + ProphetNet 4-step) is ~100% audio-blind and overfits heavily on 81-song Dataset A:**
  - Peaks early at Ep 12 (`best.pt`: `Loss 1.3625`, `PPL 3.906`, `Top-1 0.4929 / 0.5030`, `HoldAcc 0.3340`, **best `JumpAcc 0.1169`**) / Ep 18 (`best_acc.pt`: `Top-1 0.4998 / 0.5197`), then overfits steeply (`tr_ce 0.7539` vs `val_loss 1.8616` at Ep 64) — consistent with `13.1M` params having been designed for 3.3× larger Expanded Fraxtil (`253` songs / `952` charts).
  - **Paper-defining `M-grounding` diagnosis:** At peak (`best.pt` / `best_acc.pt`), shuffling step audio changes ITGPT's `Top-1` by **`+0.0010` / `+0.0015`** and `HoldAcc` by **`+0.0009` / `−0.0037`** (`loss +0.0052 / +0.0014`) — **effectively 100% audio-blind!** Unlike DDCL's aligned fusion, ITGPT's `CrossAttentionBlock` has no step-to-step alignment bias or direct `h_t + audio_t` residual (and uses separate random `tok_pos` vs `audio_pos` embeddings), so on 81 songs the 13.1M-param decoder memorizes symbolic sequences before cross-attention ever learns to align step `t` with `audio_ctx[t]`.
- **Free-run causal hold-state validity (`hold_state.valid_action_mask`):** Unconstrained, DDCL emits `277` invalid hold-state transitions (`99.61%` valid) and ITGPT emits `383` (`99.46%`), whereas applying our exact causal 4-panel hold-state mask guarantees **`100.0%` hard validity (`0` violations)** while preserving arrow/note-kind distribution match (`0.9821 / 0.9878` on DDCL). Even under teacher forcing, all three models emit `4,372–8,296` hold-state violations because none receive explicit active-hold state as an input!
- **Systems speedup:** Aligning `ItgptSelectionModel` with `miguelomalley/ITGPT` + deterministic async CPU prefetch + CUDA fused `AdamW` + `--compile` on L4 cut epoch time **2.58×** (`80.1 s/ep` on T4 → `31.1 s/ep` on L4, `0` Dynamo recompiles) and lifted Ep-6 val accuracy by `+10.0 pp` (`0.370 → 0.470`) over our initial prose-only draft.

**Implication.** This gives us a crystal-clear, causally grounded StepCOVNet Stage-2 roadmap (strictly additive on top of the locked Dataset A literature table):
1. **Explicit causal 4-panel hold-state input (`use_hold_state_input=true`, already wired into `datasets.py`):** Give the model the exact active-hold bitmask at step `t` to crush teacher-forced hold violations (`4,848–8,296`) and beat DDCL's `0.3737` `HoldAcc` (`PAPER_LEDGER` §6 goal).
2. **Stage-2 2×2 MERT swap (`log-mel → MERT L2+6+10+16`) + direct step-aligned audio fusion in ITGPT (`h_t + audio_ctx[t]` / relative cross-attention + Dataset-A-appropriate capacity/regularization):** Directly targets ITGPT's audio blindness while replacing expensive per-step 21-frame log-mel + RVQ with pre-cached MERT embeddings (~8–10× faster).
3. **Scale Stage-2 selection to `final_data` (`1,713t / 176v`, `4.2×` Dataset A)** and wire the winning selector into `generator.py` for end-to-end raw-audio → `.sm` chart generation.

**Related.** [EXP-20261129-01](EXPERIMENT_LOG.md#exp-20261129-01-stage-2-step-selection-literature-baseline-recreation-on-dataset-a-ddc-lstm-ddcl-convlstm-itgpt-transformer--ddcl-leads-at-0553805766--879-pp-hold-grounding-itgpt-131m-is-audio-blind-on-81-songs) · [PAPER_LEDGER.md](PAPER_LEDGER.md) (`C6`, `C17`, `T-sel-repro`)

## Session 2026-11-26 — Hybrid spectral-flux, bar-shift, & Colab parallel label-smoothing ablations

### NOTE-20261126-03: Mild binary label smoothing (`label_smoothing = 0.01`) breaks **0.7711** F1@0.5 / **0.7722** max-F1 / **+0.6904** ±20 ms skill on Dataset A (parallel Colab `L4` + `T4`)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-26 07:19:40 |
| **Topic** | Dataset A batch 2 #4 (`label_smoothing = 0.01` & `0.02` run in parallel on Colab `L4` + `T4` via isolated `git worktree` + `google-colab-cli`) |

**Context.** While the local RTX 2080 ran batch 2 #2 (`mert_spectral_flux`) and #3 (`max_bar_shift = 15`), we stood up automated multi-GPU Colab execution (`scripts/colab_run_remote.sh`, `scripts/colab_sync.sh`, `scripts/colab_worktree.sh`, `colab-gpu-stepcovnet` skill) and ran batch 2 #4 (`label_smoothing = 0.01` on `L4` and `0.02` on `T4` simultaneously) on top of the `1953704` (`0.7680`) champion.

**Discovery.**

- **New all-time Dataset A single-checkpoint highs (`EXP-20261126-03`):** `label_smoothing = 0.01` (`best.keras` ep 26, fp32) set records across **`slot_f1_at_05` (0.7711, `+0.31 pp`)**, **`slot_f1_max` (0.7722 @ `0.45`, `+0.24 pp`)**, **±20 ms `micro_event_f1` (0.7873, `+0.59 pp`)**, **`skill_event_f1` (+0.6904, `+0.91 pp`)**, and **audio grounding (`shuffle −0.1427`, `zeros −0.7357` → `0.0` skill on silence)** while keeping balanced density (`+1.7%`). `label_smoothing = 0.02` matched `0.7711` at exact `τ = 0.50` calibration (`best_threshold = 0.50`) but had higher errors (`8,338` vs `8,250`) and slightly weaker `shuffle` grounding (`−0.1353`).
- **Late-epoch drift caveat:** Both `0.01` and `0.02` peaked at ep 16–26 and drifted down by ep 64 (`last` `0.7556` / `0.7574` vs unsmoothed `0.7650`), so early-stopped `best.keras` selection is essential on 81-song Dataset A.
- **Colab concurrency finding:** Colab enforces **1 active GPU per accelerator type** on this account, so pairing `L4` (`2.33 CU/hr`) + `T4` (`1.24 CU/hr`) + local RTX 2080 (free) yields **3 simultaneous TF-identical GPUs** (~5.9 CU total for two full 64-epoch runs).

**Implication.** Keep `label_smoothing = 0.0` as default in `ItgptRunConfig`, and run a head-to-head **`label_smoothing = 0.01` vs `0.0`** check on `300t/50v` (`L2+6+10+16 + Cosine-64 + EMA`) on Colab `L4` + `T4` to confirm whether `0.01` stacks cleanly on larger data without late-epoch drift.

**Related.** [EXP-20261126-03](EXPERIMENT_LOG.md#exp-20261126-03-mild-binary-label-smoothing-label_smoothing--001--002-colab-l4--t4-sets-new-dataset-a-peakeventgrounding-records-07711-f105--07722-max-f1--06904-20-ms-skill-with-late-epoch-last-drift) · [EXP-20261125-10](EXPERIMENT_LOG.md#exp-20261125-10-static-2d-mert-layers-261016--cosine-64--ema-sets-new-dataset-a-records-07680-f105--8182-errors--last-07650--07709-max-f1--promoted)

### NOTE-20261126-02: Random bar-aligned beat-shift (`max_bar_shift = 15`) breaks song-start phrase alignment (**−1.42 pp**, `intro` **−13.7 pp**) — 13-ablation synthesis

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-26 02:35:28 |
| **Topic** | Dataset A batch 2 #3 negative result (`max_bar_shift = 15`: `0.7680 → 0.7538`) and complete 13-ablation synthesis |

**Context.** As batch 2 #3 on top of `L2+6+10+16 + Cosine-64 + EMA` (`0.7680`), we randomly prepended `0..60` (`4k`) masked leading beats during training to break fixed `level3..5` chunk boundaries and `level6_pos` memorization while preserving 4/4 bar phase.

**Discovery.**

- **Clean train/eval alignment failure (`EXP-20261126-02`):** `best_slot_f1` (ep 40, fp32) dropped **−1.42 pp** to **0.7538** (`last 0.7465`, `−1.85 pp`; `skill +0.6638`, `−1.75 pp`), with **`intro (0–10%)` collapsing −13.7 pp (`0.622 → 0.485`)** because 94% of training steps shifted song intros away from `beat 0` / `level6_pos(0..32)` and misaligned 4/8/16-bar musical phrases across `level3..5` chunks.
- **Complete 13-ablation scoreboard (strictly one knob at a time):**
  - **3 PROMOTED wins (all Representation or Optimization):**
    1. **Multi-layer MERT `layers 2,6,10,16`** (`L2+6+10` `+0.84 pp` over L6, learned softmax ranking `L10 > L6 > L16 > L2 > L0`, then `L2+6+10+16` → **0.7680**, **8,182** errors, **0.7709** `last` max-F1)
    2. **64-ep Warmup + Cosine LR** (`+1.12 pp` on `300t/50v` → **0.8388**, `+0.61 pp` / `+1.41 pp` `last` on Dataset A)
    3. **`AdamW` EMA (`0.995`) + `SwapEMAWeights`** (`+0.15 pp` peak / `+0.40 pp` `last` / `+0.34 pp` ±20 ms skill, zero inference/RAM cost)
  - **10 REJECTED / non-promoted tweaks:** `Focal γ=1.0` (`−0.92 pp`), `Early FiLM` (`−0.92 pp`), `grid_weight_24th=2.0` (`−1.18 pp`), `cyclic_measure_pos` (`−0.52 pp`), `continuous_beat_conv` (`−1.17 pp`), `gradaccum4` (`−1.73 pp`), `mert_spectral_flux` (`−0.78 pp`), `max_bar_shift=15` (`−1.42 pp`), plus 5-layer stacked fp16 mixer (matched peak, 5× RAM — distilled into static 2D `2,6,10,16`).

**Implication.** **Keep `max_bar_shift = 0`.** The pre-scaling recipe is now thoroughly battle-tested: **Pure 2D MERT (`layers 2,6,10,16`) + Vanilla ITGPT + 64-ep Cosine LR + `AdamW` EMA (`0.995`)**. Next high-value step is verifying this stacked recipe on `300t/50v` (against L6 Cosine-64 `0.8388`) and then scaling to full `final_data` (~1,750 train charts / 1,119 songs).

**Related.** [EXP-20261126-02](EXPERIMENT_LOG.md#exp-20261126-02-random-bar-aligned-beat-shift-augmentation-max_bar_shift--15-regresses-l261016--ema-by-142-pp-07538-vs-07680--rejected) · [EXP-20261126-01](EXPERIMENT_LOG.md#exp-20261126-01-hybrid-mert--3-band-spectral-flux-side-channel-regresses-l261016--ema-by-078-pp-07602-vs-07680--rejected) · [EXP-20261125-10](EXPERIMENT_LOG.md#exp-20261125-10-static-2d-mert-layers-261016--cosine-64--ema-sets-new-dataset-a-records-07680-f105--8182-errors--last-07650--07709-max-f1--promoted)

### NOTE-20261126-01: Appending 100 Hz spectral flux/energy to MERT regresses **−0.78 pp** — pure MERT `2,6,10,16` wins cleanly

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-26 00:55:14 |
| **Topic** | Dataset A batch 2 #2 negative result (`mert_spectral_flux = true`: `0.7680 → 0.7602`) |

**Context.** To test whether sub-10 ms acoustic attack contrast improves on MERT's 75 Hz frontend, we appended 6 z-scored 100 Hz 3-band positive spectral-flux + energy channels (from cached `*.ddc_mel.npy`) onto our `L2+6+10+16 + Cosine-64 + EMA` champion (`0.7680`).

**Discovery.**

- **Clear regression and halved silence grounding (`EXP-20261126-01`):** `best_slot_f1` (ep 40, fp32) fell **−0.78 pp** to **0.7602** (`last 0.7532`, `−1.18 pp`; `val_loss 0.04842` vs `0.04661`; `zeros` drop `−0.2308 → −0.1076`), hurting `quarter` (`0.848 → 0.836`), `intro` (`0.622 → 0.580`), and low meters (`meter 01 0.496 → 0.416`, `meter 03 0.628 → 0.499`) despite a small `16th` uptick (`0.600 → 0.621`).

**Implication.** **Keep `mert_spectral_flux = false`** — pure multi-layer MERT (`layers 2,6,10,16`) generalizes better and avoids generating `*.ddc_mel.npy` caches on full `final_data`. Moving immediately to batch 2 #3 (random bar-aligned beat-shift augmentation) on top of the `0.7680` champion.

**Related.** [EXP-20261126-01](EXPERIMENT_LOG.md#exp-20261126-01-hybrid-mert--3-band-spectral-flux-side-channel-regresses-l261016--ema-by-078-pp-07602-vs-07680--rejected) · [EXP-20261125-10](EXPERIMENT_LOG.md#exp-20261125-10-static-2d-mert-layers-261016--cosine-64--ema-sets-new-dataset-a-records-07680-f105--8182-errors--last-07650--07709-max-f1--promoted)

## Session 2026-11-25 — Early FiLM ablation, Dataset A Cosine-64 & pre-scaling ablations

### NOTE-20261125-10: Static 2D MERT `layers 2,6,10,16` + EMA sets new Dataset A highs (**0.7680** F1@0.5 / **8,182** errors / **0.7709** `last` max-F1) — promoted

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 23:01:26 |
| **Topic** | Dataset A batch 2 #1: pre-averaged `layers 2,6,10,16` (guided by `EXP-20261125-07`'s learned ranking) on top of Cosine-64 + EMA `0.995` |

**Context.** Run 2's learnable softmax mixer ranked MERT layers `L10 (0.223) > L6 (0.208) > L16 (0.204) > L2 (0.186) > L0 (0.180)`. We tested dropping `L0` and pre-averaging `(2, 6, 10, 16)` into a standard 2D `(T, 1024)` cache on top of our `0.7679` EMA champion (`EXP-20261125-09`).

**Discovery.**

- **Clean win across peak, `last`, `F1_max`, errors, and silence grounding (`EXP-20261125-10`):** `best.keras` (ep 41, fp32) hit **0.7680** F1@0.5 with **8,182** total errors (lowest ever, `−172` fewer than `L2+6+10 + EMA`), `zeros` drop strengthened `−0.1500 → −0.2308`, and `last.keras` (ep 64) reached **0.7650** F1@0.5 / **0.7709** max-F1 (peaking at **0.7723** max-F1 @ ep 48 — first single checkpoint past `0.770`). Both `fraxtil_s_arrow_arrangements` (**0.8427**) and `tsunamix_iii` (**0.7180**) set new highs, and `<=1 slot` micro-jitter dropped `6.9%/7.4% → 6.0%/5.3%`.

**Implication.** **Promote `layers 2,6,10,16` as our standard MERT extraction recipe** (1× disk/RAM/speed, zero extra params). Proceeding immediately to batch 2 #2 (hybrid MERT + 3-band spectral flux side-channel) on top of this new `0.7680` champion.

**Related.** [EXP-20261125-10](EXPERIMENT_LOG.md#exp-20261125-10-static-2d-mert-layers-261016--cosine-64--ema-sets-new-dataset-a-records-07680-f105--8182-errors--last-07650--07709-max-f1--promoted) · [EXP-20261125-09](EXPERIMENT_LOG.md#exp-20261125-09-adamw-ema-ema_momentum--0995--swapemaweights-sets-new-dataset-a-single-checkpoint-record-07679-f105--06871-20-ms-skill-last-07638--promoted) · [EXP-20261125-07](EXPERIMENT_LOG.md#exp-20261125-07-learnable-5-layer-mert-mixer-0261016-sets-new-dataset-a-skill16thlastshuffle-records-and-reveals-optimal-layer-ranking-l10--l6--l16--l2--l0)

### NOTE-20261125-09: `AdamW` EMA (`0.995`) sets new Dataset A single-checkpoint record (**0.7679** F1 / **+0.6871** ±20 ms skill / `last` **0.7638**) — promoted

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 20:19:51 |
| **Topic** | Dataset A knob #4 win (`use_ema = true`, `ema_momentum = 0.995`) and synthesis of the 4-run Dataset A follow-up batch |

**Context.** Motivated by our free checkpoint-soup finding (`best` ep 38 + `best_slot_f1` ep 40 → `0.7700` by canceling 3.4 pp P/R oscillation), we added built-in Keras 3 `AdamW` EMA (`ema_momentum = 0.995`, ~1 epoch averaging window) + `SwapEMAWeights(swap_on_epoch=True)` so validation and checkpointing evaluate/save EMA weights while training keeps all `12,800` `batch_size=1` updates.

**Discovery.**

- **New all-time Dataset A single-checkpoint champion (`EXP-20261125-09`):** `best_slot_f1` (ep 40, fp32) reached **0.7679** F1@0.5 (`+0.15 pp` vs `L2+6+10` `best` `0.7664`, `+0.34 pp` vs `best_slot_f1` `0.7645`), **+0.6871** ±20 ms `skill_event_f1` (`+0.34 pp`), `last` **0.7638** (`+0.40 pp`, staying `>=0.7636` from ep 40–64), and strong grounding (`shuffle −0.1419`, `zeros −0.1500`). Lifted `intro` `+3.6 pp` (`0.663`), `8th` `+2.2 pp` (`0.762`), `fraxtil_s_arrow_arrangements` **0.8413**, and `tsunamix_iii` **0.7166** (zero extra inference cost/RAM).
- **4-run Dataset A batch summary (on top of `L2+6+10 + Cosine-64` `0.7664`):**
  1. `continuous_beat_conv = true` (`EXP-20261125-06`): **0.7547** (`−1.17 pp`) — **REJECT** (per-beat zero-padding anchors downbeat phase).
  2. Learnable 5-layer MERT mixer `(0,2,6,10,16)` (`EXP-20261125-07`): **0.7661** / `skill +0.6847` / `last 0.7633` / `16th 0.680` (`+4.8 pp`) / `shuffle −0.1457` — **INSIGHT** (`L10 > L6 > L16 > L2 > L0`, validating static multi-layer MERT centered on `L6–L16` + `L2`).
  3. `gradient_accumulation_steps = 4` (`EXP-20261125-08`): **0.7491** (`−1.73 pp`) — **REJECT** (4× fewer updates under-trained recall at `lr=1e-4`).
  4. `AdamW` EMA `0.995` (`EXP-20261125-09`): **0.7679** / `skill +0.6871` / `last 0.7638` — **PROMOTED**.

**Implication.** Our **three promoted single-knob wins** all lie squarely on **Audio Representation + Optimization**: (1) **Multi-layer MERT** (`2,6,10` or `2,6,10,16`), (2) **Cosine-64 LR**, and (3) **`AdamW` EMA (`0.995`)** (plus free nearby-checkpoint weight souping at inference).

**Related.** [EXP-20261125-09](EXPERIMENT_LOG.md#exp-20261125-09-adamw-ema-ema_momentum--0995--swapemaweights-sets-new-dataset-a-single-checkpoint-record-07679-f105--06871-20-ms-skill-last-07638--promoted) · [EXP-20261125-07](EXPERIMENT_LOG.md#exp-20261125-07-learnable-5-layer-mert-mixer-0261016-sets-new-dataset-a-skill16thlastshuffle-records-and-reveals-optimal-layer-ranking-l10--l6--l16--l2--l0) · [EXP-20261125-03](EXPERIMENT_LOG.md#exp-20261125-03-multi-layer-mert-layers-2610-lifts-dataset-a-084-pp-to-07664-f1--07697-max-f1-560-pp-over-log-mel-itgpt)

### NOTE-20261125-08: `gradient_accumulation_steps = 4` cuts optimizer updates 4× and under-trains recall (**−1.73 pp**)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 18:30:05 |
| **Topic** | Dataset A knob #3 negative result (`gradient_accumulation_steps = 4`: `0.7664 → 0.7491`) |

**Context.** To test whether reducing `batch_size=1` gradient variance improves on `L2+6+10 + Cosine-64` (`0.7664`), we enabled Keras 3 `gradient_accumulation_steps = 4` at the same `64 ep × 200` micro-batch budget and `lr = 1e-4` (after verifying Keras 3 `CosineDecay` tracks micro-batches).

**Discovery.**

- **Clean under-training signature (`EXP-20261125-08`):** `best_slot_f1` / `last` (ep 64, fp32) reached **0.7491** F1@0.5 (`−1.73 pp`, `P=0.785 R=0.716`), max-F1 **0.7610** @ `0.30`, and ±20 ms `skill_event_f1` **+0.6490**, despite hitting `val_loss 0.04528` and still climbing monotonically through ep 64 (`0.730 → 0.741 → 0.745 → 0.749`). High precision + low recall on `24th` (`P=0.839 R=0.047`), `16th` (`R=0.518`), and `meter 01` (`R=0.291`) confirms `3,200` AdamW updates at `1e-4` is simply too few updates to finish converging.

**Implication.** **Keep `gradient_accumulation_steps = 1`.** Moving immediately to knob #4 (**`AdamW` EMA**), which smooths `batch_size=1` weight noise continuously *without* cutting the number of optimizer updates.

**Related.** [EXP-20261125-08](EXPERIMENT_LOG.md#exp-20261125-08-gradient_accumulation_steps--4-under-trains-at-fixed-64-ep-lr1e-4-budget-07491-vs-07664--rejected) · [EXP-20261125-03](EXPERIMENT_LOG.md#exp-20261125-03-multi-layer-mert-layers-2610-lifts-dataset-a-084-pp-to-07664-f1--07697-max-f1-560-pp-over-log-mel-itgpt)

### NOTE-20261125-07: Learnable 5-layer MERT mixer reveals `L10 > L6 > L16 > L2 > L0` and pushes `16th` F1 **+4.8 pp** (`0.680`) and `last` **+0.35 pp** (`0.7633`)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 16:57:15 |
| **Topic** | Dataset A knob #2: SUPERB-style learnable softmax weights over MERT layers `(0, 2, 6, 10, 16)` |

**Context.** After equal-weighted `L2+6+10` jumped `+0.84 pp` over `L6` (`EXP-20261125-03`), we cached 5 per-layer-standardized MERT layers `(0, 2, 6, 10, 16)` in fp16 and added 5 learnable softmax layer weights inside `ItgptBeatMertEncoder` (`EXP-20261125-07`).

**Discovery.**

- **Clear, stable learned layer hierarchy across all checkpoints:** **`L10 (0.223) > L6 (0.208) > L16 (0.204) > L2 (0.186) > L0 (0.180)`** (`logits = [-0.091, -0.054, +0.058, +0.125, +0.036]`). The model consistently prefers mid-to-upper structural/rhythmic layers (`L6, L10, L16`) while keeping moderate early percussive weight (`L2`) and down-weighting raw CNN `L0`.
- **New single-checkpoint records on secondary metrics, parity on peak F1@0.5:** `best_slot_f1` (ep 40, fp32) matched `L2+6+10` peak (`0.7661` vs `0.7664`) while setting new records on ±20 ms `skill_event_f1` (**+0.6847**), audio grounding (`shuffle −0.1457`, **8.0×** mel DDCL), `val_loss` (**0.04510**), `F1_max` (**0.7699**), `last` F1 (**0.7633**, `+0.35 pp`), and **`16th` off-beat F1 (`0.632 → 0.680`, `+4.8 pp`!)**.

**Implication.** Great validation of multi-layer MERT (and tells us to keep `L6, L10, L16` + `L2` — skip `L0` — when baking a compact 2D pre-averaged cache for full `final_data`). Because 5-layer stacked tensors use 5× RAM and 1.5× step time with nearly identical peak F1@0.5, Runs 3 (`gradient_accumulation_steps = 4`) and 4 (`AdamW` EMA) stay on the clean, fast 2D `L2+6+10` baseline (`0.7664`) for pure single-knob optimization comparisons.

**Related.** [EXP-20261125-07](EXPERIMENT_LOG.md#exp-20261125-07-learnable-5-layer-mert-mixer-0261016-sets-new-dataset-a-skill16thlastshuffle-records-and-reveals-optimal-layer-ranking-l10--l6--l16--l2--l0) · [EXP-20261125-03](EXPERIMENT_LOG.md#exp-20261125-03-multi-layer-mert-layers-2610-lifts-dataset-a-084-pp-to-07664-f1--07697-max-f1-560-pp-over-log-mel-itgpt)

### NOTE-20261125-06: Per-beat `Conv1D` zero-padding acts as a downbeat anchor (`continuous_beat_conv = true` loses **−1.17 pp**)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 14:27:33 |
| **Topic** | Dataset A knob #1 negative result (`continuous_beat_conv = true`: `0.7664 → 0.7547`) and free checkpoint-soup diagnostic (`best + best_slot_f1 → 0.7700`) |

**Context.** Before running 4 Dataset A ablations on top of the `L2+6+10 + Cosine-64` champion (`0.7664`), a free checkpoint weight-soup check (`best` ep 38 + `best_slot_f1` ep 40) lifted Dataset A to **0.7700** F1@0.5 / **+0.6915** ±20 ms skill (`+0.36 / +0.78 pp`) by canceling a 3.4 pp P/R swing between consecutive epochs. We then ran knob #1 (`continuous_beat_conv = true`, zero extra params) to test whether making `beat_mert`'s `Conv1D(k=3)` span beat boundaries improves downbeat/lead-in accuracy.

**Discovery.**

- **Clean regression across all subdivisions (`EXP-20261125-06`):** `best.keras` (ep 40, fp32) dropped **−1.17 pp** to **0.7547** F1@0.5 (max-F1 **0.7612**, ±20 ms `skill_event_f1` **+0.6654** `−1.83 pp`, `last` **0.7490**), adding `+362` total errors (`8,288 → 8,650`).
- **Mechanism:** Isolating `Conv1D(k=3, padding="same")` per beat makes frame `0` and frame `23` boundary-marked before `level1`, reinforcing exact downbeat alignment; removing that boundary cue blurs local beat phase while `level2` (4-beat chunks) already provides cross-beat context.

**Implication.** **Keep `continuous_beat_conv = false`.** Moving directly to Dataset A knob #2: **learnable multi-layer MERT mixer** (SUPERB-style softmax weights over layers `0, 2, 4, 6, 9, 12`).

**Related.** [EXP-20261125-06](EXPERIMENT_LOG.md#exp-20261125-06-continuous-cross-beat-conv1d-in-beat_mert-regresses-dataset-a-l2610-by-117-pp-07547-vs-07664--rejected) · [EXP-20261125-03](EXPERIMENT_LOG.md#exp-20261125-03-multi-layer-mert-layers-2610-lifts-dataset-a-084-pp-to-07664-f1--07697-max-f1-560-pp-over-log-mel-itgpt)

### NOTE-20261125-05: Cyclic measure position (**−0.52 pp**) closes the 6-ablation pre-scaling sweep — locked recipe for full `final_data`

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 10:52:03 |
| **Topic** | Pre-scaling knob #3 negative result (`cyclic_measure_pos = true`: `0.8388 → 0.8336`) and final 6-ablation synthesis |

**Context.** As the third and final pre-scaling single-knob ablation, we added zero-initialized cyclic `beat % 4` + `beat % 16` positional embeddings in `level6` (`5,120` params) on top of `300t/50v` Cosine-64 (`0.8388`).

**Discovery.**

- **Mild regression via non-audio bar-grid bias (`EXP-20261125-05`):** `best_slot_f1.keras` (ep 56, fp32) scored **0.8336** F1@0.5 (`−0.52 pp` vs `0.8388`), ±20 ms `skill_event_f1` **+0.7540** (`−0.74 pp`), and weakened `zeros` suppression (`−0.1172 → −0.0932`, `zeros` F1 `0.7216 → 0.7404`). Quarters/8ths edged up (`+0.2 / +0.1 pp`), while fine audio subdivisions (`16th −2.4 pp`, `24th −2.9 pp`) and song outros (`−1.5 pp`) fell. ITGPT's 4-beat (`level2`) and 16-beat (`level3`) chunks already encode local bar/phrase structure.
- **Complete 6-ablation synthesis (strictly one knob at a time):**
  - **PROMOTED (+wins):** **Cosine-64 LR** (`+1.12 pp` on `300t/50v` → **0.8388**, `+0.61 pp` / `+1.41 pp` `last` on Dataset A → **0.7580**) + **Multi-layer MERT `layers 2,6,10`** (`+0.84 pp` F1 / `+0.89 pp` max-F1 / `−10.4%` errors / **5.5×** triplets on Dataset A → **0.7664 / 0.7697 max-F1**).
  - **REJECTED (−regressions):** `Focal gamma=1.0` (`−0.92 pp`), `Early FiLM` (`−0.92 pp`), `grid_weight_24th=2.0` (`−1.18 pp`), `cyclic_measure_pos` (`−0.52 pp`).

**Implication.** Every loss and architecture tweak hurt; only **optimization (Cosine-64)** and **audio representation (multi-layer MERT `2,6,10`)** delivered clean, orthogonal gains. We now have a battle-tested, locked recipe ready to scale to full `final_data` (~1,750 train charts / 1,119 songs via lazy MERT loader).

**Related.** [EXP-20261125-05](EXPERIMENT_LOG.md#exp-20261125-05-cyclic-measurephrase-position-beat--4--beat--16-regresses-cosine-64-by-052-pp-08336-vs-08388--rejected) · [EXP-20261125-03](EXPERIMENT_LOG.md#exp-20261125-03-multi-layer-mert-layers-2610-lifts-dataset-a-084-pp-to-07664-f1--07697-max-f1-560-pp-over-log-mel-itgpt) · [EXP-20261124-03](EXPERIMENT_LOG.md#exp-20261124-03-single-knob-64-ep-cosine-lr-lifts-300t50v-itgpt-mert-112-pp-to-08388-f1-and-743-audio-transfer)

### NOTE-20261125-04: `grid_weight_24th = 2.0` overfits triplets (**−1.18 pp**), confirming representation > loss reweighting

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 08:20:14 |
| **Topic** | Pre-scaling knob #2 negative result (`grid_weight_24th = 2.0`: `0.8388 → 0.8270`) contrasted with multi-layer MERT (`EXP-20261125-03`) |

**Context.** As pre-scaling knob #2 on `300t/50v`, we raised `grid_weight_24th` from `1.0 → 2.0` (matching 16th weight `2.0`) on top of Cosine-64 (`0.8388`) to target `24th` under-prediction (`50.4%` F1, `37.1%` recall).

**Discovery.**

- **Severe memorization and −1.18 pp regression (`EXP-20261125-04`):** Train loss dropped to `0.0242` while `val_loss` blew up to `0.1406` (vs `0.0402 / 0.0784` on `w24=1.0`); `best.keras` (ep 19, fp32) scored **0.8270** F1@0.5 (`−1.18 pp`), max-F1 **0.8319** (`−0.69 pp`), ±20 ms `skill_event_f1` **+0.7472** (`−1.42 pp`), and weakened both `shuffle` (`−0.1090` vs `−0.1151`) and `zeros` (`−0.0762` vs `−0.1172`) grounding.
- **Even the target slice regressed:** `24th` dropped `0.504 → 0.469` (`−3.5 pp`), and `16th` collapsed `0.700 → 0.628` (`−7.2 pp`).
- **Two failed loss tweaks (`Focal −0.92 pp`, `w24=2.0 −1.18 pp`) vs one huge representation win (`MERT L2+6+10 +0.84 pp` overall, `5.5×` triplets):** Reweighting BCE cannot create missing transient evidence; giving the model layer-2 percussive features (`EXP-20261125-03`) directly unlocks fine subdivisions without distorting optimization.

**Implication.** Keep ITGPT's original grid weights (`grid_weight_24th = 1.0`, `focal_gamma = 0.0`). Proceeding to pre-scaling knob #3 (cyclic `beat % 4` + `beat % 16` position in `level6`) on top of Cosine-64 (`0.8388`).

**Related.** [EXP-20261125-04](EXPERIMENT_LOG.md#exp-20261125-04-raising-grid_weight_24th-10--20-on-300t50v-overfits-and-regresses-cosine-64-by-118-pp-08270-vs-08388--rejected) · [EXP-20261125-03](EXPERIMENT_LOG.md#exp-20261125-03-multi-layer-mert-layers-2610-lifts-dataset-a-084-pp-to-07664-f1--07697-max-f1-560-pp-over-log-mel-itgpt) · [EXP-20261124-03](EXPERIMENT_LOG.md#exp-20261124-03-single-knob-64-ep-cosine-lr-lifts-300t50v-itgpt-mert-112-pp-to-08388-f1-and-743-audio-transfer)

### NOTE-20261125-03: Multi-layer MERT (`layers 2,6,10`) cuts Dataset A errors **10.4%** to **0.7664** F1 / **0.7697** max-F1 and **5.5×** triplet F1

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 05:55:00 |
| **Topic** | Pre-scaling knob #1: per-layer normalized mean of MERT layers `(2, 6, 10)` vs single layer `6` on Dataset A |

**Context.** Before extracting ~730 more `*.mert.npy` files for full `final_data`, we tested whether blending early percussive (L2), mid rhythmic (L6), and upper structural (L10) hidden states of `MERT-v1-330M` via per-layer standardization + mean (`1024`-d, same disk/RAM/params) beats single layer 6 on Dataset A (`EXP-20261125-02` control: **0.7580** F1@0.5 / **0.7608** max-F1 / `+0.6752` ±20 ms skill).

**Discovery.**

- **Decisive win across every checkpoint and metric (`EXP-20261125-03`):**
  - `best.keras` (ep 38, `val_loss 0.04550`, fp32): **0.7664** F1@0.5 (**+0.84 pp** vs L6 Cosine-64, **+5.60 pp** vs paper-faithful log-mel ITGPT `0.7104`), **0.7697** max-F1 (`+0.89 pp`), **+0.6837** ±20 ms `skill_event_f1` (`+0.85 pp`, **+7.52 pp** vs mel ITGPT), total errors down **−10.4%** (`9,248 → 8,288`).
  - `last.keras` (ep 64, fp32): **0.7599** F1@0.5 / **0.7646** max-F1 with **−0.1437** `shuffle` drop (**7.9×** log-mel DDCL — strongest audio grounding yet on Dataset A).
- **The exact hypothesized audio physics showed up in the error breakdown:** Adding early layer 2 (percussive attacks) and upper layer 10 (phrase structure) lifted `16th` off-beats **+3.4 pp** (`0.598 → 0.632`), multiplied `24th` triplet F1 by **5.5×** (`0.046 → 0.253`), lifted song intros **+4.7 pp** (`0.580 → 0.626`), and pushed `fraxtil_s_arrow_arrangements` to **0.8280** (`+2.2 pp`) and `fraxtil_s_beast_beats` to **0.8176** (`+1.4 pp`), with near-perfect probability calibration.

**Implication.** **Promote `layers 2,6,10` (per-layer normalized mean) as our standard MERT representation for full `final_data` extraction** — zero extra disk/RAM/parameters, huge subdivision and intro gains. Proceeding next to pre-scaling knob #2 (`grid_weight_24th = 2.0` on `300t/50v`) and knob #3 (cyclic measure/phrase position on `300t/50v`).

**Related.** [EXP-20261125-03](EXPERIMENT_LOG.md#exp-20261125-03-multi-layer-mert-layers-2610-lifts-dataset-a-084-pp-to-07664-f1--07697-max-f1-560-pp-over-log-mel-itgpt) · [EXP-20261125-02](EXPERIMENT_LOG.md#exp-20261125-02-dataset-a-cosine-64-lifts-itgpt-mert-to-07580-f105--06752-20-ms-skill-last-07562-shuffle-01402)

### NOTE-20261125-02: Cosine-64 generalizes to Dataset A (**0.7580** F1 / **+0.6752** ±20 ms skill / `last` **0.7562**, **−0.1402** `shuffle`)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 03:01:17 |
| **Topic** | Cross-dataset confirmation of 64-ep Cosine LR on Dataset A (`81/9` Fraxtil) |

**Context.** After Cosine-64 delivered `+1.12 pp` on `final_data` `300t/50v` (`EXP-20261124-03`), we ran the exact same single-knob LR swap (`64` ep, `warmup=4`, `1e-4 → 1e-6`) on Dataset A (`EXP-20261125-02`) against `EXP-20261123-02` (`const128`: `best` `0.7519`, `last` `0.7421`, `skill_event_f1 +0.6638`).

**Discovery.**

- **Clean cross-dataset win in half the epochs (~85 min):**
  - `best_slot_f1.keras` (ep 24, fp32): **0.7580** F1@0.5 (**+0.61 pp** over `const128`, **+4.76 pp** over paper-faithful log-mel ITGPT `0.7104`), **+0.6752** ±20 ms `skill_event_f1` (**+1.14 pp**), and **−0.5243** `zeros` drop (`zeros 0.2337`).
  - `last.keras` (ep 64, fp32): **0.7562** F1@0.5 (**+1.41 pp** over `const128` `last` `0.7421`, beating `const128` `best` `0.7519`), with **−0.1402** `shuffle` drop (**7.7×** log-mel DDCL — strongest audio grounding recorded on Dataset A) and monotonic `val_loss` down to **0.04622** (vs `0.0496`).
- **Cosine-64 is now proven across two completely independent datasets** (`final_data` and Dataset A), while Focal Loss (`−0.92 pp`) and Early FiLM (`−0.92 pp`) were cleanly rejected.

**Implication.** ITGPT-MERT + 64-ep Cosine LR (`focal_gamma=0`, `early_film=false`) is our locked placement recipe on both benchmarks. Next high-ROI onset lever is scaling to full `final_data` (~1,750 train charts via lazy MERT loader), or freezing the onset head for Stage 2 step selection.

**Related.** [EXP-20261125-02](EXPERIMENT_LOG.md#exp-20261125-02-dataset-a-cosine-64-lifts-itgpt-mert-to-07580-f105--06752-20-ms-skill-last-07562-shuffle-01402) · [EXP-20261124-03](EXPERIMENT_LOG.md#exp-20261124-03-single-knob-64-ep-cosine-lr-lifts-300t50v-itgpt-mert-112-pp-to-08388-f1-and-743-audio-transfer) · [EXP-20261123-02](EXPERIMENT_LOG.md#exp-20261123-02-itgpt-mert-single-knob-swap-lifts-dataset-a-fraxtil-42-pp-over-paper-faithful-itgpt-0752-vs-0710)

### NOTE-20261125-01: Why Early FiLM overfit (**−0.92 pp**) and what the completed 3-ablation ladder proves

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-25 01:26:31 |
| **Topic** | Negative result on `early_film = true` (`0.8388 → 0.8296`) and synthesis of the full 3-knob ablation ladder (`#4 Cosine LR`, `#2 Focal`, `#3 Early FiLM`) |

**Context.** To complete our strict one-knob-at-a-time ablation ladder on `300t/50v`, we tested zero-initialized Early FiLM (`[difficulty, bpm]` before `level1` and `level6`, `EXP-20261125-01`) cleanly on top of the promoted Cosine-64 base (`0.8388`, `focal_gamma = 0.0`).

**Discovery.**

- **Early FiLM accelerated training (`+1.37 pp` ahead at ep 16) then stalled and overfit (`−0.92 pp` final):** `best_slot_f1.keras` (ep 40, fp32) reached **0.8296** (`−0.92 pp` vs `0.8388`), max-F1 **0.8308** (`−0.80 pp`), ±20 ms `skill_event_f1` **+0.7489** (`−1.25 pp`), with lower train loss (`0.0367` vs `0.0402`) and higher val loss (`0.0852` vs `0.0784`).
- **Late conditioning is a protective inductive bias:** Letting `[difficulty, bpm]` modulate `levels 1–5` allows the sub-beat encoder to specialize early to chart-level `(meter, bpm)` fingerprints on 294 training charts rather than sharing one difficulty-invariant audio encoder across all charts. Even on the target `meter <= 8` bucket, higher precision (`0.682 → 0.715`) was offset by lower recall (`0.906 → 0.842`, F1 `0.778 → 0.774`), while `meter 13+` (`−2.03 pp`), `16th` (`−2.2 pp`), and `24th` (`−3.9 pp`) all degraded.
- **Complete 3-ablation scorecard (`300t/50v`, frozen `48` val charts, fp32):**
  1. **#4 Cosine LR (64 ep):** `0.8276 → 0.8388` (**`+1.12 pp`**, **PROMOTED**)
  2. **#2 Focal Loss (`gamma=1.0`):** `0.8388 → 0.8296` (**`−0.92 pp`**, **REJECTED**)
  3. **#3 Early FiLM (`[difficulty, bpm]`):** `0.8388 → 0.8296` (**`−0.92 pp`**, **REJECTED**)

**Implication.** ITGPT's original late-conditioning + plain grid-weighted BCE architecture paired with **MERT + 64-ep Cosine LR** is already clean and hard to beat with loss/conditioning tweaks at `294` training charts. The highest-ROI path to push onset F1 much further (~`0.88–0.90`) is **data scaling to full `final_data` (~1,750 train charts via a lazy/disk-backed MERT loader)** — or freezing **`0.8388`** as our production onset head and starting **Stage 2 step selection**.

**Related.** [EXP-20261125-01](EXPERIMENT_LOG.md#exp-20261125-01-single-knob-early-film-difficulty-bpm-regresses-cosine-64-by-092-pp-08296-vs-08388--rejected) · [EXP-20261124-04](EXPERIMENT_LOG.md#exp-20261124-04-single-knob-focal-loss-focal_gamma--10-regresses-cosine-64-by-092-pp-08296-vs-08388--rejected) · [EXP-20261124-03](EXPERIMENT_LOG.md#exp-20261124-03-single-knob-64-ep-cosine-lr-lifts-300t50v-itgpt-mert-112-pp-to-08388-f1-and-743-audio-transfer)

## Session 2026-11-24 — ITGPT-MERT ladder scaling (`200t/50v` & `300t/50v`) & single-knob ablations

### NOTE-20261124-04: Why Focal Loss hurt stepchart placement (**−0.92 pp**) and validated one-knob discipline

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-24 23:19:42 |
| **Topic** | Negative result on `focal_gamma = 1.0` (`0.8388 → 0.8296`) and why label ambiguity breaks focal modulation on human stepcharts |

**Context.** On top of our promoted 64-ep Cosine LR champion (`0.8388`, `EXP-20261124-03`), we tested `focal_gamma = 1.0` alone (`EXP-20261124-04`) to see whether down-weighting easy quarters/empty slots would lift `16th` (`0.700`) and `24th` (`0.504`) ranking.

**Discovery.**

- **Clear single-knob regression across the board:** `best_slot_f1.keras` (ep 56, fp32) fell **−0.92 pp** (`0.8388 → 0.8296`), max-F1 fell **−0.73 pp** (`0.8388 → 0.8315`), and ±20 ms `skill_event_f1` fell **−1.10 pp** (`+0.7614 → +0.7504`).
- **The exact target slices suffered most:** `16th` off-beats dropped **−3.1 pp** (`0.700 → 0.669`, recall `71.3% → 65.6%`), `24th` triplets dropped **−0.7 pp** (`0.504 → 0.497`), song intros dropped **−3.0 pp** (`0.797 → 0.767`), and `vocaloid_project_pad_pack_4th` dropped **−1.95 pp** (`0.806 → 0.787`).
- **Root cause (irreducible charting ambiguity):** Unlike object detection where hard examples have an objective ground-truth box, "hard" 16th slots in human stepcharts carry genuine stylistic ambiguity between chartists. Focal modulation `(1 - p_t)` shifts gradient mass away from clean rhythmic regularities onto noisy stylistic edge cases, causing earlier `val_loss` divergence (ep 19 vs ep 30) and a `−3.0 pp` recall drop.
- **Why one-knob-at-a-time saved the project:** Had we bundled Cosine LR (#4) + Focal Loss (#2) together, their effects (`+1.12 pp` and `−0.92 pp`) would have nearly canceled (`~0.830`), completely hiding Cosine LR's `+1.12 pp` jump!

**Implication.** Reject `focal_gamma = 1.0` and keep plain grid-weighted BCE (`focal_gamma = 0.0`). Next single-knob ablation on top of `0.8388`: **Ablation 3 (#3 — early FiLM difficulty + BPM conditioning)**, which directly targets the still-unaddressed `meter <= 8` over-prediction (`0.778`, `P=0.682 / R=0.906` vs `meter 11–12` `0.853`).

**Related.** [EXP-20261124-04](EXPERIMENT_LOG.md#exp-20261124-04-single-knob-focal-loss-focal_gamma--10-regresses-cosine-64-by-092-pp-08296-vs-08388--rejected) · [EXP-20261124-03](EXPERIMENT_LOG.md#exp-20261124-03-single-knob-64-ep-cosine-lr-lifts-300t50v-itgpt-mert-112-pp-to-08388-f1-and-743-audio-transfer)

### NOTE-20261124-03: Single-knob 64-ep Cosine LR beats 128-ep constant LR by **+1.12 pp** (**0.8388** F1) and lifts 16th/24th subdivisions **+4.8 / +3.8 pp**

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-24 19:22:33 |
| **Topic** | One-knob-at-a-time ablation #1 (`CosineDecay`, 64 ep) + Step 0 cross-validated subdivision calibration diagnostic |

**Context.** Before stacking multiple modeling/loss/schedule changes, we committed to a strict one-knob-at-a-time ablation ladder on `300t/50v` (`EXP-20261124-02` control: **0.8276** F1@0.5 / **0.8324** max-F1 @ `0.35` / `last` **0.8177**). First we ran a 30-second song-grouped 5-fold CV calibration diagnostic (Step 0) on the control checkpoint; then we tested **Cosine LR alone** (`warmup_epochs=4`, `1e-4 → 1e-6`, `64` epochs, EMA off, identical model/loss/split/seed).

**Discovery.**

- **Step 0 diagnostic:** On `EXP-20261124-02` `best.keras`, a 5-fold song-CV global threshold (`τ ≈ 0.364`) gave a real `+0.49 pp` (`0.8276 → 0.8324`), while per-subdivision thresholds *hurt* pooled F1 (`0.8271`, since well-calibrated probabilities have a single Bayes-optimal pooled-F1 threshold). PR-AUC proved `16th` (`0.7401`) and `24th` (`0.4994`) are genuine ranking bottlenecks rather than threshold bias.
- **Cosine LR alone delivered an across-the-board +1.12 pp jump in half the epochs:**
  - `best_slot_f1.keras` (ep 56, fp32): **0.8388** F1@0.5 (**+1.12 pp**), **0.8388** max-F1 @ **`0.50`** (**+0.64 pp**), **+0.7614** ±20 ms `skill_event_f1` (**+1.52 pp**).
  - `last.keras` (ep 64): **0.8359** (**+1.82 pp** over constant-LR `last` **0.8177**), eliminating late-epoch drift (`0.0007` peak-to-last gap).
  - **Stronger grounding & dramatically less memorization:** Val `shuffle` drop strengthened (`−0.1122 → −0.1151`), `zeros` drop strengthened (`−0.0903 → −0.1172`), train F1 settled cleanly at `0.8999` (instead of memorizing to `0.9862`), narrowing the train–val gap from `16.9 pp → 6.1 pp` and lifting train→val audio transfer to **74.3%**.
  - **Where the gain landed:** `16th` off-beats jumped **+4.8 pp** (`0.652 → 0.700`, recall `59.4% → 71.3%`), `24th` triplets jumped **+3.8 pp** (`0.466 → 0.504`, recall `32.1% → 37.1%`), song intros (`0–10%`) jumped **+3.2 pp** (`0.765 → 0.797`), and `meter 11–12` jumped **+1.4 pp** (`0.839 → 0.853`).
- **What stays exposed for the next isolated knobs:**
  - **#2 (Subdivision loss):** `16th` (`0.700`, `46.7%` of errors) + `24th` (`0.504`, `11.9%` of errors) still account for **58.6%** of all errors.
  - **#3 (Early FiLM difficulty/BPM conditioning):** `meter <= 8` still heavily over-predicts (`0.778` F1, `P=0.682 / R=0.906`, `957 FP` vs `212 FN`), whereas `meter 11–12` is now balanced at `0.853` (`P=0.848 / R=0.858`).

**Implication.** Promote 64-ep Cosine LR as the new champion (`0.8388`) and fast, low-noise baseline for Ablation 2 (#2 subdivision loss) and Ablation 3 (#3 early FiLM conditioning).

**Related.** [EXP-20261124-03](EXPERIMENT_LOG.md#exp-20261124-03-single-knob-64-ep-cosine-lr-lifts-300t50v-itgpt-mert-112-pp-to-08388-f1-and-743-audio-transfer) · [EXP-20261124-02](EXPERIMENT_LOG.md#exp-20261124-02-300t50v-completes-3-point-itgpt-mert-scaling-curve-at-0828-f1--0832-max-f1-and-447-audio-transfer)

### NOTE-20261124-02: `300t/50v` completes a textbook log-linear scaling curve (**0.772 → 0.818 → 0.828** F1 / **0.832** max-F1, **32.0% → 42.3% → 44.7%** audio transfer)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-24 15:11:45 |
| **Topic** | 3-point `final_data` scaling law (`48t → 197t → 294t`) on frozen 48 val charts and why `best_val_loss` realigns with peak F1 at ~300+ charts |

**Context.** After `200t/50v` jumped +4.62 pp to **0.8181** (`42.3%` transfer; `EXP-20261124-01`), we ran `300t/50v` (`294` valid train charts / `277` songs, exact same frozen 48 val charts, matched 128 passes/chart) to establish a 3-point data-scaling curve (`48t → 197t → 294t`).

**Discovery.**

- **Strictly monotonic scaling across every metric:**
  - Peak val `M-slot48` F1@0.5: **0.7719 → 0.8181 → 0.8276** (**+5.57 pp** total; ~**+3.2 pp** per doubling of train charts!).
  - Peak val `M-slot48` max-F1: **0.7728 → 0.8192 → 0.8324** (**+5.96 pp** total; **+10.16 pp** over log-mel DDCL!).
  - Peak val ±20 ms `skill_event_f1`: **+0.6695 → +0.7330 → +0.7462** (**+7.67 pp** total!).
  - `last.keras` val `shuffle` drop: **−0.0848 → −0.1103 → −0.1189** (**5.2×** log-mel; `event_skill` drop **−0.1744**, `1 − IoU = 0.423`).
  - Train→val audio transfer: **32.0% → 42.3% → 44.7%** (**3.9×** log-mel's `11.6%`).
- **`best.keras` (`val_loss`) realigns with peak F1 once data reaches ~300+ charts:** At `48t` (`EXP-20261123-01`) and `197t` (`EXP-20261124-01`), `best_slot_f1.keras` beat `best.keras`. At `294t` — mirroring Dataset A's `405` train charts (`EXP-20261123-02`) — `best.keras` (`val_loss = 0.07223` @ ep 29) beat both `best_slot_f1` (`0.8223`) and `last` (`0.8177`), cutting false positives by **33%** vs `200t` (`8,749 → 5,863`) while matching total step count (`36,553` pred vs `37,617` GT).
- **Predictable extrapolation to full `final_data` (~1,750 train charts ≈ 6× `294t`):** At the measured ~+3.2 pp/doubling slope, full `final_data` (requiring a lazy/disk-backed MERT loader for 1,119 songs) should project toward **~0.86–0.88** F1, while **0.8276 / 0.8324 max-F1** is already an outstanding placement foundation for Stage 2 step selection.

**Implication.** The onset placement scaling story is now complete and publication-grade across both Dataset A (2×2 matrix) and `final_data` (3-point scaling law). Ready to either proceed to Stage 2 step selection or build the lazy MERT loader for full `final_data`.

**Related.** [EXP-20261124-02](EXPERIMENT_LOG.md#exp-20261124-02-300t50v-completes-3-point-itgpt-mert-scaling-curve-at-0828-f1--0832-max-f1-and-447-audio-transfer) · [EXP-20261124-01](EXPERIMENT_LOG.md#exp-20261124-01-scaling-itgpt-mert-to-200t50v-shatters-080-with-0818-val-f1-and-423-audio-transfer) · [EXP-20261123-01](EXPERIMENT_LOG.md#exp-20261123-01-beat-aligned-itgpt-mert-beats-mert-lstm-on-both-val-f1-0772-and-shuffle-grounding-0085)

### NOTE-20261124-01: Scaling ITGPT-MERT 4× (`48t → 197t`) delivers **+4.6 pp** purely from generalized audio grounding (**0.818** val F1, **42.3%** audio transfer)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-24 00:26:44 |
| **Topic** | `final_data` ladder scaling (`48t → 197t`) on frozen 48 val charts: separating audio-grounding scaling from prior scaling |

**Context.** On `48t/48v`, ITGPT-MERT hit **0.9928** train F1 vs **0.7719** val F1 with **32.0%** train→val audio transfer (`EXP-20261123-01`), pointing to the 48-song training budget as the binding bottleneck. We scaled to `training_index_ladder_v1_200t_50v.json` (`197` valid train charts / `187` songs, exact same frozen `48` val charts) with `AdamW(wd=0.01)` and matched per-chart passes (`128` ep × `200` steps).

**Discovery.**

- **100% of the +4.62 pp scaling lift is audio generalization:** Val `M-slot48` F1@0.5 jumped from **0.7719 → 0.8181** (`best_slot_f1`, ep 64; **0.8192** max-F1 @ `0.55`; decoded ±20 ms `skill_event_f1` **+0.6695 → +0.7330**, **+6.35 pp**). Meanwhile the `shuffle` prior floor stayed completely flat (**0.7100 → 0.7088** on `best_slot_f1`, **0.7048** on `last`), meaning every point of gain came from stronger generalized audio steering (`shuffle` drop **−0.0619 → −0.1092** `best_slot_f1`, **−0.0848 → −0.1103** `last`, **4.8×** log-mel DDCL).
- **Audio transfer climbs +10.3 pp:** Train→val audio transfer (`val shuffle drop / train shuffle drop`) climbed cleanly from **11.6%** (log-mel `48t`) → **32.0%** (ITGPT-MERT `48t`) → **42.3%** (ITGPT-MERT `197t`).
- **Substantial headroom still remains:** Even at 197 train charts, `last.keras` still hits **0.9875** train F1 (`57.7%` of train audio lift still un-transferred), showing the model is far from capacity-limited — `300t/50v` or full `final_data` (~1,750 train charts) has clear runway to climb further.

**Implication.** Beat-aligned **ITGPT-MERT** scales cleanly and predictably with data: more songs directly convert memorized train audio lift into val audio grounding without inflating the non-audio prior. Ready to either scale further (`300t/50v` / full `final_data`), update `PAPER_OUTLINE.md` / `PAPER_LEDGER.md`, or freeze this **0.818** onset head for Stage 2 step selection.

**Related.** [EXP-20261124-01](EXPERIMENT_LOG.md#exp-20261124-01-scaling-itgpt-mert-to-200t50v-shatters-080-with-0818-val-f1-and-423-audio-transfer) · [EXP-20261123-01](EXPERIMENT_LOG.md#exp-20261123-01-beat-aligned-itgpt-mert-beats-mert-lstm-on-both-val-f1-0772-and-shuffle-grounding-0085) · [EXP-20261123-03](EXPERIMENT_LOG.md#exp-20261123-03-ddcl-mert-completes-dataset-a-2x2-matrix--71-pp-and-73x-audio-grounding-over-log-mel-ddcl)

## Session 2026-11-23 — Beat-aligned ITGPT-MERT hierarchical Transformer on ladder 48t/48v & Dataset A

### NOTE-20261123-03: Dataset A 2×2 factorization proves representation (+4.2 to +7.1 pp) dominates architecture (+0.1 to +0.8 pp under MERT) and explains ITGPT's original log-mel lead as a 6.6× audio-grounding gap

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-23 22:16:44 |
| **Topic** | Completing the Dataset A **Log-mel vs MERT × DDCL vs ITGPT** 2×2 matrix with matched audio-grounding ablations |

**Context.** To separate the effect of pretrained MERT representations from ITGPT's hierarchical Transformer on the standard Fraxtil Dataset A benchmark (`81/9` songs, `45` val charts), we trained `DDCL-MERT` (`EXP-20261123-03`) as a strict single-knob swap over `EXP-20260817-01` and ran `--diagnose_grounding` on both `DDCL-MERT` and baseline log-mel `DDCL` (`ddcl_placement_fraxtil_128ep.keras`).

**Discovery.**

- **Explains why log-mel ITGPT beat log-mel DDCL:** On Dataset A, log-mel DDCL (`0.6804`) had almost zero distribution-preserving audio grounding (`shuffle` drop **−0.0181**, `event_skill` drop **−0.0331**) — just like on `final_data` (`−0.0230`), the scratch ConvLSTM2D under-extracted audio relative to `[meter, bpm]`. Log-mel ITGPT (`0.7104`) had **6.6×** stronger `shuffle` grounding (**−0.1192**, `event_skill` **−0.1827**).
- **MERT closes almost the entire architecture gap on Dataset A:** Giving DDCL beat-aligned MERT lifts F1@0.5 by **+7.07 pp** (`0.6804 → 0.7511`), ±20 ms `skill_event_f1` by **+9.53 pp** (`+0.5670 → +0.6623`), increases `shuffle` drop **7.3×** (`−0.0181 → −0.1312`), and achieves **100% silence suppression** (`0` predicted steps under `zeros`) — all in **~34 min** (~4.5× faster than ITGPT-MERT). Under MERT, ITGPT's lead over DDCL narrows from **+3.00 pp** to **+0.08 pp** F1@0.5 (**0.7519** vs **0.7511**) and **+0.79 pp** max-F1 (**0.7633** vs **0.7554**).
- **Cross-dataset interaction with pack diversity:** On single-author/homogeneous Fraxtil Dataset A (81 train songs, 5 charts/song), DDCL-MERT nearly ties ITGPT-MERT at τ=0.5 (**0.7511** vs **0.7519**), though ITGPT-MERT peaks higher in max-F1 (**0.7633** vs **0.7554**) and much earlier (ep 38 vs ep 128). On the harder, multi-pack, 1-chart/song `48t/48v` `final_data` ladder (`EXP-20261123-01` vs `EXP-20261119-04`), ITGPT-MERT's full-song attention opens a clearer lead (**0.7719 / −0.0848** vs **0.7647 / −0.0782**).

**Implication.** This 2×2 matrix is a clean, self-contained, publishable centerpiece for StepCOVNet's onset placement section. Ready to either fold it into `PAPER_OUTLINE.md` / `PAPER_LEDGER.md`, scale ITGPT-MERT up the `final_data` ladder (`200t/50v` → `300t/50v`), or start Stage 2 step selection.

**Related.** [EXP-20261123-03](EXPERIMENT_LOG.md#exp-20261123-03-ddcl-mert-completes-dataset-a-2x2-matrix--71-pp-and-73x-audio-grounding-over-log-mel-ddcl) · [EXP-20261123-02](EXPERIMENT_LOG.md#exp-20261123-02-itgpt-mert-single-knob-swap-lifts-dataset-a-fraxtil-42-pp-over-paper-faithful-itgpt-0752-vs-0710) · [EXP-20260819-03](EXPERIMENT_LOG.md#exp-20260819-03-itgpt-48-slot-placement-128-ep-on-dataset-a) · [EXP-20260817-01](EXPERIMENT_LOG.md#exp-20260817-01-ddcl-48-slot-placement-128-ep-on-dataset-a)

### NOTE-20261123-02: Single-knob MERT swap lifts Dataset A (Fraxtil) ITGPT by **+4.2 pp** F1@0.5 (**+4.7 pp** max-F1, **+5.5 pp** ±20 ms event skill) with stronger audio grounding

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-23 19:00:34 |
| **Topic** | Publishable Dataset A literature comparison: ITGPT-MERT vs paper-faithful log-mel ITGPT vs DDCL |

**Context.** After ITGPT-MERT won on the `final_data` `48t/48v` ladder (`EXP-20261123-01`), we ran a strict single-knob ablation on Dataset A (original Fraxtil, **90** songs / **450** standard charts, **81 / 9** split): keeping every hyperparameter identical to `EXP-20260819-03` (`AdamW 1e-4, wd=0.01`, `dropout=0.1`, `128 × 200`, `seed=42`) and swapping only `ItgptBeatCNNEncoder` (log-mel) → `ItgptBeatMertEncoder` (`24` sub-beat MERT frames).

**Discovery.**

- **Large, clean Dataset A headline jump:** On the exact same 45 val charts (`17,523` beats), ITGPT-MERT `best.keras` (ep 38) hits **0.7519** F1@0.5 (**+0.0415** over log-mel ITGPT **0.7104**, **+0.0719** over DDCL **0.680**), **0.7633** max-F1 @ `0.35` (**+0.0467**), and **+0.6638** decoded ±20 ms `skill_event_f1` (**+0.0553** over log-mel's **+0.6085**). Even `last.keras` (ep 128) holds **0.7421** (**+0.0317**), and ITGPT-MERT already passed ep-128 log-mel (`0.7103`) by **epoch 16** (`0.7146`).
- **Beats 2.5× larger Dataset B log-mel with 81 songs:** ITGPT-MERT on 81 Dataset A songs (**0.7519 / 0.7633** max-F1) exceeds our 201-song Dataset B log-mel ITGPT (**0.735 / 0.740**, `EXP-20260819-02`), demonstrating that pretrained music-foundation representations substitute for substantial raw chart volume.
- **Stronger audio grounding across both perturbations:** Compared to baseline log-mel ITGPT `last.keras`, ITGPT-MERT `best.keras` widens `shuffle` drop (**−0.1296** vs **−0.1192** F1; **−0.1965** vs **−0.1827** `skill_event_f1`) and nearly quadruples `zeros` drop (**−0.2692** vs **−0.0713** F1; `n_pred 16,587 → 9,622`, `1 − IoU = 0.566`).
- **Light `AdamW(wd=0.01)` + `dropout=0.1` works well without audio noise:** Unlike DDCL's heavy regularization (`dropout=0.4 + noise=0.05`, `EXP-20261119-06`), paper `AdamW(wd=0.01)` with zero audio noise prevented the severe `val_loss` explosion seen on `48t/48v` and let `best.keras` (`val_loss = 0.0496` @ ep 38) achieve peak val F1, max-F1, and grounding simultaneously.
- **Zero-copy per-song MERT sharing (`src/stepcovnet/ddcl/datasets.py`):** Sharing one read-only beat-aligned MERT array per song across difficulty charts (`[:n_beats]` views) cut Dataset A RAM ~5× (~17 GB → ~3.4 GB), keeping multi-difficulty training comfortable on WSL.

**Implication.** We now have a strong, clean, single-knob Dataset A literature result (**DDCL 0.680 → ITGPT 0.710 → ITGPT-MERT 0.752 / 0.763 max-F1**) backed by audio-grounding ablations on both Dataset A and `final_data` `48t/48v`. Next choices: scale ITGPT-MERT up the `final_data` ladder (`200t/50v` → `300t/50v`), update `PAPER_OUTLINE.md` / `PAPER_LEDGER.md`, or start Stage 2 step selection.

**Related.** [EXP-20261123-02](EXPERIMENT_LOG.md#exp-20261123-02-itgpt-mert-single-knob-swap-lifts-dataset-a-fraxtil-42-pp-over-paper-faithful-itgpt-0752-vs-0710) · [EXP-20260819-03](EXPERIMENT_LOG.md#exp-20260819-03-itgpt-48-slot-placement-128-ep-on-dataset-a) · [EXP-20260817-01](EXPERIMENT_LOG.md#exp-20260817-01-ddcl-48-slot-placement-128-ep-on-dataset-a) · [EXP-20261123-01](EXPERIMENT_LOG.md#exp-20261123-01-beat-aligned-itgpt-mert-beats-mert-lstm-on-both-val-f1-0772-and-shuffle-grounding-0085)

### NOTE-20261123-01: Beat-aligned ITGPT-MERT sets a new ladder champion (**0.772** F1, **−0.085** `shuffle` drop) and saturates the 48-song split (**0.993** train F1)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-23 15:31:42 |
| **Topic** | Full-song hierarchical Transformer + beat-aligned MERT vs MERT-LSTM on fixed ladder `48t/48v`, why `shuffle` beats `zeros` as the architecture-agnostic grounding test, and the 48-song data ceiling |

**Context.** `EXP-20261119-06` showed heavy regularization (`AdamW wd=0.01`, `dropout=0.4`, `noise=0.05`) hurt both val F1 and audio grounding on MERT-LSTM by starving the 1024-dim MERT pathway relative to `[meter, bpm]`. We kept light regularization (`Adam 1e-4`, `dropout=0.1`, zero audio noise) and swapped the LSTM head for ITGPT's full-song hierarchical Transformer (`level1..level6`) fed by `ItgptBeatMertEncoder` at 24 sub-beat MERT frames/beat (`EXP-20261123-01`).

**Discovery.**

- **Beats MERT-LSTM on both placement F1 and `shuffle` audio grounding:** `best_slot_f1.keras` (ep 32, right near the ep-29 `val_loss` minimum) achieves **0.7719** val F1@0.5 (`0.7728` in-train fp16), **0.7728** max-F1 (`0.7735` fp16), and **+0.6695** decoded ±20 ms `skill_event_f1` — ahead of MERT-LSTM (**0.7647** / **0.7712** / **+0.6656**). Training to epoch 128 (`last.keras`) trades just **−0.0017** clean val F1 (**0.7702**) for the strongest distribution-preserving val audio grounding measured yet: **−0.0848** `shuffle` F1 drop (**3.7×** log-mel, beating MERT-LSTM's **−0.0782**), **−0.1226** `skill_event_f1` drop, and **`1 − IoU = 0.407`**.
- **`shuffle` is the true architecture-agnostic grounding probe (not `zeros`):** On ITGPT-MERT `last.keras`, `zeros` drops F1 only **−0.0412** (**0.7290**) while `shuffle` drops F1 **−0.0848** (**0.6854**). Because `ItgptRmsNorm` + residual connections + `diff_tok`/`bpm_tok`/`level6_pos` gracefully degrade to a difficulty/BPM/position template on zeroed inputs (rather than shifting biases off-manifold like MERT-LSTM's `0.1296` collapse), `zeros` measures out-of-distribution sensitivity whereas `shuffle` cleanly isolates in-distribution audio steering.
- **48 training songs are now completely saturated:** `last.keras` reaches **0.9928** train F1 (`41,055` TP / `227` FP / `371` FN; `loss = 0.0027`, `val_loss = 0.2884`) with **−0.2649** train `shuffle` drop and **32.0%** train→val audio transfer (virtually identical to MERT-LSTM's **33.6%**). Both MERT architectures now extract ~1/3 of their learned audio lift on unseen val songs from just 48 training charts; **~68%** of the remaining gap is small-N training memorization.
- **Harness hardening:** Switching ITGPT `model.fit` from a raw Python generator to `tf.data.Dataset.from_generator` with an explicit `output_signature` (`shape=(1, None, ...)`) permanently eliminates Keras 3 `GeneratorDataAdapter` shape-locking crashes when two initial charts share the same 64-beat padded bucket.

**Implication.** On fixed `48t/48v`, beat-aligned **ITGPT-MERT** is the clear active champion and has hit the 48-song data saturation ceiling (**0.9928** train F1). The highest-leverage next step is unlocking the next ladder rung (`training_index_200t_50v.json` / `300t_50v`, where `*.mert.npy` is already cached on disk — awaiting user approval to scale the ladder), or optionally running one light fixed-`48t/48v` `AdamW(wd=0.01)` (`dropout=0.1`, no audio noise) ablation first.

**Related.** [EXP-20261123-01](EXPERIMENT_LOG.md#exp-20261123-01-beat-aligned-itgpt-mert-beats-mert-lstm-on-both-val-f1-0772-and-shuffle-grounding-0085) · [EXP-20261119-06](EXPERIMENT_LOG.md#exp-20261119-06-heavy-regularization-hurts-both-mert-val-f1-and-audio-grounding-by-pushing-back-onto-meter-bpm) · [EXP-20261119-04](EXPERIMENT_LOG.md#exp-20261119-04-beat-aligned-mert-lifts-ladder-48-slot-f1-to-0765-and-triples-val-audio-grounding-at-9x-speed) · [NOTE-20261119-06](#note-20261119-06-heavy-mert-regularization-pushes-the-head-back-onto-meter-bpm--keep-light-regularization-and-move-to-an-attentiontransformer-head)

## Session 2026-11-19 — Beat-slot audio-grounding audit

### NOTE-20261119-06: Heavy MERT regularization pushes the head back onto `[meter, bpm]` — keep light regularization and move to an attention/Transformer head

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-19 23:25:11 |
| **Topic** | Why `AdamW(0.01) + dropout(0.4) + noise(0.05)` hurt both val F1 and audio grounding on MERT 48-slot placement |

**Context.** `EXP-20261119-05` showed MERT `last.keras` overfit train (`0.9622`) vs val (`0.7647`, `val_loss` `0.0138 → 0.0300`). We tested stronger regularization (`AdamW wd=0.01`, `dropout=0.4`, `mert_noise_std=0.05`) plus periodic `val_slot_f1` checkpointing (`eval_slot_f1_every=4`).

**Discovery.**

- **Regularization asymmetry against the audio branch:** Compared to unregularized MERT (`EXP-20261119-04`), `best_slot_f1.keras` (ep 96) scored *lower* with real audio (**0.7612** vs **0.7647**; `max-F1` **0.7612** vs **0.7712**) while scoring *higher* with shuffled audio (**0.7079** vs **0.6866**) and zeroed audio (**0.5232** vs **0.1296**). Heavy noise/dropout selectively degrades the 1024-dim MERT pathway while leaving the 2-dim `[meter, bpm]` pathway clean, shifting predictions back toward the metadata template (`shuffle` drop fell **−0.0782 → −0.0533**).
- **`ValSlot48CheckpointCallback` works as designed:** Live val `M-slot48` rose steadily from ep 4 (**0.722**) to peak at ep 96 (**0.7612**), beating both early `val_loss` (`best.keras` **0.7580**) and late overfit (`last.keras` **0.7557**). Use `eval_slot_f1_every=16` (instead of `4`) to keep eval overhead low (~10 min vs ~45 min).

**Implication.** Do not stack stronger noise/dropout/weight-decay on the MERT+LSTM head — it starves audio reliance in favor of `[meter, bpm]`. Keep `Adam(1e-4)` + `dropout=0.2` + `noise=0.0` as the base recipe, and test replacing the LSTM beat-context head with a beat-aligned **MERT hierarchical Transformer (ITGPT-style)** head on fixed ladder `48t/48v` (ITGPT beat DDCL by **+0.030** on Dataset A in `EXP-20260819-03`).

**Related.** [EXP-20261119-06](EXPERIMENT_LOG.md#exp-20261119-06-heavy-regularization-hurts-both-mert-val-f1-and-audio-grounding-by-pushing-back-onto-meter-bpm) · [EXP-20261119-04](EXPERIMENT_LOG.md#exp-20261119-04-beat-aligned-mert-lifts-ladder-48-slot-f1-to-0765-and-triples-val-audio-grounding-at-9x-speed) · [EXP-20260819-03](EXPERIMENT_LOG.md#exp-20260819-03-itgpt-48-slot-placement-128-ep-on-dataset-a)

### NOTE-20261119-05: MERT triples audio transfer (**33.6%** vs **11.6%**), leaving a clear ep-20→128 overfitting gap to close with regularization + `val_slot_f1` checkpointing

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-19 21:33:49 |
| **Topic** | Quantifying MERT train→val transfer ratio and post-epoch-20 overfitting on ladder `48t/48v` |

**Context.** `EXP-20261119-04` showed beat-aligned MERT `last.keras` reached **0.7647** val F1 (**+0.0782** `shuffle` lift) even though `val_loss` had drifted from **0.01383** at epoch 20 to **0.0300** at epoch 128 (`loss = 0.0037`). We ran `--diagnose_grounding --split train` on MERT `last.keras` to measure how much audio signal is still memorized on the 48 training songs.

**Discovery.**

- On train, MERT `last.keras` hits **0.9622** F1 with **+0.2324** `shuffle` audio lift (`0.9622 → 0.7298`, `1 − IoU = 0.424`) and collapses to **0.1484** under `zeros` (`1 − IoU = 0.919`).
- Across the matched 48t/48v split, MERT transfers **33.6%** of its train audio lift to val (`+0.0782 / +0.2324`) versus **11.6%** for raw log-mel (`+0.0230 / +0.1989`) — a **2.9×** improvement in audio generalization — while still memorizing **66.4%** of its train audio lift over epochs 21–128.

**Implication.** Before switching architectures (e.g. Transformer/ITGPT) or adding songs, the highest-ROI fixed-`48t/48v` experiment is fixing the two obvious training bottlenecks revealed by ep 20→128: (1) track and checkpoint **periodic full-val `M-slot48` F1** (rather than early `val_loss` at ep 20 or overfit `last` at ep 128), and (2) add **`AdamW` weight decay + stronger dropout** to curb memorization (`loss = 0.0037`).

**Related.** [EXP-20261119-05](EXPERIMENT_LOG.md#exp-20261119-05-mert-train-grounding-shows-29x-better-audio-transfer-than-log-mel-with-66-overfit-headroom-left) · [EXP-20261119-04](EXPERIMENT_LOG.md#exp-20261119-04-beat-aligned-mert-lifts-ladder-48-slot-f1-to-0765-and-triples-val-audio-grounding-at-9x-speed) · [EXP-20261119-03](EXPERIMENT_LOG.md#exp-20261119-03-train-split-grounding-proves-raw-log-mel-overfitting-not-a-meter-bpm-shortcut-causes-the-weak-val-audio-lift)

### NOTE-20261119-04: Beat-aligned MERT turns ladder 48-slot placement into a genuinely audio-grounded model (**3.4×** `shuffle` lift, **0.771** max-F1, **9×** faster)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-19 21:25:28 |
| **Topic** | Single-knob log-mel → beat-aligned MERT comparison on fixed ladder `48t/48v` |

**Context.** `EXP-20261119-03` proved scratch raw log-mel DDCL memorized the 48 training songs (**+0.199** train `shuffle` lift) and lost **88%** of its audio signal on val (**+0.023**). To fix the audio frontend without touching split, metadata, downstream LSTM/dense widths, loss, or seed, we built `build_mert_placement_model` (16 sub-beat MERT frames × 1024 → shared 4D `LN → Dense(128) → Dropout → Conv2D(64, (1,3)) → AvgPool2D(1,2)` → identical bidirectional LSTM(200) + `[meter, bpm]` + Dense(512, 256) + 48-slot sigmoid).

**Discovery.**

- **Genuinely audio-grounded on val:** On `last.keras`, distribution-preserving `shuffle` drops `M-slot48` F1@0.5 by **−0.0782** (**0.7647 → 0.6866**, **3.4×** raw log-mel's **−0.0230**) and decoded ±20 ms `skill_event_f1` by **−0.1085** (**3.6×** raw log-mel's **−0.0301**). Zeroing `beat_audio` (`zeros`) collapses predictions by **92%** (`36,416 → 3,007` steps, F1 **0.1296**, `1 − IoU = 0.928`), showing MERT learned that silence produces no steps.
- **Even `best_val_loss` (`best.keras`) is now grounded:** `best.keras` improves `val_loss` (`0.01383` vs `0.01592`), lifts F1@0.5 to **0.7626** (**+0.0354**), and increases `shuffle` drop **6.5×** (**−0.0314** vs log-mel **−0.0048**).
- **Large speed + quality gain:** 128 epochs ran in **~20 min** (8 s/ep vs ~3 hr for `ConvLSTM2D`), lifting val `max-F1` to **0.7712** @ `0.35` (**+4.0 pp** over log-mel).

**Implication.** Beat-aligned MERT is now the clear active frontend for fixed-ladder 48-slot placement. Because `last.keras` continued gaining audio grounding (`−0.031 → −0.078` `shuffle` drop) even as `val_loss` rose from `0.0138 → 0.0300`, run a 15-second `--diagnose_grounding --split train` check on MERT `last.keras` next to measure remaining train→val overfitting before deciding between `val_slot_f1` checkpointing / stronger regularization vs a beat-aligned MERT Transformer head.

**Related.** [EXP-20261119-04](EXPERIMENT_LOG.md#exp-20261119-04-beat-aligned-mert-lifts-ladder-48-slot-f1-to-0765-and-triples-val-audio-grounding-at-9x-speed) · [EXP-20261119-03](EXPERIMENT_LOG.md#exp-20261119-03-train-split-grounding-proves-raw-log-mel-overfitting-not-a-meter-bpm-shortcut-causes-the-weak-val-audio-lift)

### NOTE-20261119-03: Train-split grounding rules out `[meter, bpm]` shortcutting — raw log-mel audio lift collapses **8.6×** from train (`+0.199`) to val (`+0.023`)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-19 20:46:09 |
| **Topic** | Train vs val audio-corruption grounding on `last.keras` and justification for beat-aligned MERT features |

**Context.** `EXP-20261119-02` showed epoch-128 `last.keras` moved **30.2%** of predicted val steps under `shuffle`, yet gained only **+0.0230** val F1 over `shuffle`. That left two competing causes: `[meter, bpm]` starving gradients into the ConvLSTM audio branch, versus scratch raw log-mel overfitting 48 diverse `final_data` songs.

**Discovery.**

- On the **48 train charts**, `last.keras` scores **0.9392** `M-slot48` F1 (`skill_event_f1` **+0.8983**) with real audio and drops sharply to **0.7404** under `shuffle` (**−0.1989** F1, **−0.3203** `skill_event_f1`, `1 − IoU = 0.401`) and **0.7397** under `zeros` (**−0.1995** F1).
- Comparing train vs val separates the two branches cleanly: the metadata/grid prior (`shuffle`) generalizes (`0.7404` train → `0.7077` val), while the learned raw-log-mel audio signal loses **88%** of its lift (`+0.1989` train → `+0.0230` val; **8.6×** F1 drop, **10.6×** `skill_event_f1` drop).
- As a bonus confirmation of `NOTE-20261118-01`, even on train at **0.9392** F1 (`39,089` TP / `2,720` FP / `2,337` FN), rank-indexed `micro_timing_match` is still only **0.0512**.

**Implication.** Do **not** remove `[meter, bpm]` or tune focal/threshold hyperparameters to chase audio grounding — the ConvLSTM already uses `beat_audio` heavily on train. The single highest-leverage, evidence-backed change on fixed ladder `48t/48v` is replacing scratch raw log-mel with **beat-aligned pretrained MERT features** (already cached as `*.mert.npy` on disk for all 48t/48v songs and proven to generalize with **+0.414** genuine audio skill on this exact split in `EXP-20260824-01`).

**Related.** [EXP-20261119-03](EXPERIMENT_LOG.md#exp-20261119-03-train-split-grounding-proves-raw-log-mel-overfitting-not-a-meter-bpm-shortcut-causes-the-weak-val-audio-lift) · [EXP-20261119-02](EXPERIMENT_LOG.md#exp-20261119-02-epoch-128-lastkeras-reads-beat_audio-75x-more-than-bestkeras-but-val-lift-over-shuffle-is-only-0023) · [EXP-20260824-01](EXPERIMENT_LOG.md#exp-20260824-01-windowed-tcn-on-ladder-50t50v--onset_density-is-a-wash)

### NOTE-20261119-02: Epoch-128 `last.keras` reads audio (`1 − IoU = 0.30`), but val F1 lift over `shuffle` is only `+0.023`

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-19 20:25:27 |
| **Topic** | Separating early `val_loss` audio-blindness (`best.keras`) from epoch-128 audio generalization (`last.keras`) |

**Context.** `EXP-20261119-01` showed early `best.keras` was nearly audio-blind (`1 − IoU = 0.042`, F1 drop `0.0055`). Because `best.keras` was written ~10 min into the 3-hour run, we ran the identical `--diagnose_grounding` check on epoch-128 `last.keras`.

**Discovery.**

- **Checkpoint-selection effect confirmed:** `last.keras` moves **30.2%** of predicted steps under `shuffle` and **30.7%** under `zeros` (**7.5×** more than `best.keras`'s `4.0% / 4.2%`). Early `val_loss` selection froze `best.keras` in the metadata-prior phase before the ConvLSTM started using `beat_audio`.
- **Two distinct failure mechanisms on `zeros` vs `shuffle`:** Under `zeros`, `last.keras` over-fires (**68,228** steps vs **37,617** GT), dropping F1@0.5 by **−0.0624** (**0.7307 → 0.6683**); however, re-thresholding `zeros` to τ=**0.90** recovers `max-F1` **0.7220** (identical to `best.keras` `zeros` **0.7217**). Distribution-preserving `shuffle` avoids that threshold shift (`n_pred` **44,779** vs **47,438**) and shows the true unshifted val audio lift is **+0.0230** F1 (**0.7307** vs **0.7077**) — only **+0.0090** above an audio-blind template (**0.7217**).

**Implication.** Moving off `best_val_loss` is necessary (it selects an audio-blind epoch), but epoch-128 DDCL on raw log-mel still gets very little val F1 out of `beat_audio` (**+0.023** over `shuffle`). Before changing features (e.g. MERT beat features) or ablating `[meter, bpm]`, run `--diagnose_grounding --split train` on `last.keras`: a large train audio drop proves raw log-mel is overfitting 48 diverse songs (generalization bottleneck), whereas a tiny train audio drop proves the `[meter, bpm]` shortcut / ConvLSTM isn't extracting audio even on train.

**Related.** [EXP-20261119-02](EXPERIMENT_LOG.md#exp-20261119-02-epoch-128-lastkeras-reads-beat_audio-75x-more-than-bestkeras-but-val-lift-over-shuffle-is-only-0023) · [EXP-20261119-01](EXPERIMENT_LOG.md#exp-20261119-01-ladder-ddcl-bestkeras-is-almost-entirely-audio-blind--958-of-steps-survive-zeroed-audio) · [NOTE-20261119-01](#note-20261119-01-beat-grid--meter-bpm-prior-accounts-for-987-of-ladder-ddcl-bestkerass-0616-event-f1-skill)

### NOTE-20261119-01: Beat-grid + `[meter, bpm]` prior accounts for 98.7% of ladder DDCL `best.keras`'s `+0.616` event-F1 skill

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-19 18:23:08 |
| **Topic** | Audio-corruption grounding failure on ladder `best.keras` and why `ioi_shuffle` is not an audio-blind floor for beat-grid models |

**Context.** `EXP-20261118-01` showed ladder DDCL `best.keras` reached `M-slot48` F1 **0.727** and decoded ±20 ms `skill_event_f1` **+0.616** over `ioi_shuffle` (**0.291**), seemingly beating windowed MERT-TCN (**+0.414**). Per the grounding rule (`EXP-20260804-05`), we ran `--diagnose_grounding` (`none`, `shuffle`, `zeros` on `beat_audio` with `[meter, bpm]` unchanged) before believing the score or training ITGPT on ladder `48t/48v`.

**Discovery.**

- Replacing all beat spectrograms with **zeros** leaves `M-slot48` F1@0.5 at **0.7217** (vs **0.7272** real audio, drop **0.0055**) and decoded ±20 ms `skill_event_f1` at **+0.6077** (vs **+0.6155**, drop **0.0078**). **95.8%** of occupied slots (`1 − IoU = 0.0421`) are identical without audio.
- Permuting `beat_audio` across beats (`shuffle`) gives almost the same result: F1@0.5 **0.7224** (drop **0.0048**), **96.0%** identical steps (`1 − IoU = 0.0402`), `mean_abs_prob_delta = 0.0109`.
- Comparing `zeros` (**0.7217**) to beat-shuffle GT null (**0.6007**) and `ioi_shuffle` (**0.2906**) reveals a metric trap: a deterministic meter/BPM-conditioned metric-grid template (always emitting high-prior subdivisions on the known `#OFFSET` / `#BPMS` beat grid) beats beat-shuffled GT by **+0.121** and beats grid-blind `ioi_shuffle` by **+0.608** headroom skill with **zero** audio input.

**Implication.**

- **Retract** any claim that ladder DDCL `best.keras` beat windowed MERT-TCN on onset skill — MERT-TCN's **+0.414** (`EXP-20260824-01`) collapsed to ~0 under audio corruption, whereas `best.keras`'s genuine audio lift is **+0.0055** slot F1 / **+0.0078** event skill.
- Never read `skill_event_f1` vs `ioi_shuffle` or `M-slot48` vs beat-shuffle alone as audio skill for a beat-grid + `[meter, bpm]` model; the true audio-blind baseline is the model's own **`zeros`/`shuffle` audio-corrupted score**.
- Next: run `--diagnose_grounding` on the saved 128-ep `last.keras` (no retrain) to check whether early `best_val_loss` checkpointing simply froze `best.keras` in the metric-prior phase before the ConvLSTM began using audio, or whether epoch-128 DDCL is audio-blind too.

**Related.** [EXP-20261119-01](EXPERIMENT_LOG.md#exp-20261119-01-ladder-ddcl-bestkeras-is-almost-entirely-audio-blind--958-of-steps-survive-zeroed-audio) · [EXP-20261118-01](EXPERIMENT_LOG.md#exp-20261118-01-counterfactual-slot-masks-prove-rank-drift-breaks-timing_match-while-decoded-slot-times-beat-dense-tcn) · [EXP-20260804-05](EXPERIMENT_LOG.md#exp-20260804-05-the-ar-pointer-never-reads-the-audio--the-head-is-absolute-index-classification-not-a-pointer)

## Session 2026-11-18 — Counterfactual 48-slot timing diagnostic

### NOTE-20261118-01: Neither FP removal nor FN filling rescues rank-indexed `timing_match` — decoded 48-slot times already beat dense TCN on ±20 ms skill

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-18 05:23:02 |
| **Topic** | Why `timing_match` collapses to **0.007** on a **0.727**-F1 48-slot mask, and what metric actually measures decoded timing quality |

**Context.** `EXP-20261010-01` showed an oracle 48-slot mask decodes to `timing_match` **0.999972**, while `EXP-20261010-02` showed a trained DDCL ConvLSTM (`M-slot48` F1 **0.717**) drops to `timing_match` **0.0053**. Before changing losses or architectures, we ran a seeded 128-ep local rebuild (`best.keras` F1@0.5 **0.727** vs null **0.601** on 48t/48v) and scored six counterfactual masks plus a threshold sweep via `--diagnose_timing`.

**Discovery.**

- **Decoded slot centers already have strong ±20 ms timing skill:** At τ=0.5, raw decoded times hit bipartite Hungarian ±20 ms `micro_event_f1` **0.727** (**0.745** @ τ=0.45) against an `ioi_shuffle` floor of **0.291**, giving **`skill_event_f1` = +0.616** — well ahead of windowed MERT-TCN on the same ladder split (**+0.414** skill, **0.569** micro F1 in `EXP-20260824-01`). Every single slot TP (**26,036**) lands within ±20 ms of its GT step (`event_tp == slot_tp`).
- **False slots alone are not the culprit:** Stripping all **7,949** false positives (`fp_removed`, 100% precision) lifts `timing_match` only from **0.0072 → 0.0536** because the **11,581** missed steps shift subsequent rank indices by **112.0** steps on average. Restoring all **11,581** misses (`fn_filled`, 100% recall) lifts `timing_match` only to **0.0408** (mean drift **86.1** steps).
- **Even oracle chart count fails; zeroing cross-beat drift restores 0.834:** Selecting exact `n_ref` slots per chart (`chart_top_k`) still scores **0.0201** (`20.5`-step mid-chart rank excursions), whereas selecting the oracle step count *within each beat* (`beat_top_k`, zero cross-beat cumulative `FP - FN`) jumps **116×** to **`timing_match` 0.8338** (`skill_timing_match` **+0.832**). No global threshold τ ∈ `[0.05, 0.95]` exceeds **0.0105**.

**Implication.** Just as `NOTE-20260824-01` established for dense peak-picking, rank-paired `|pred[i] - ref[i]| <= 0.02` cannot rank any imperfect multi-song onset model because one unpaired FP or FN shifts every later index. Do **not** add precision hacks or threshold tweaks trying to raise `timing_match` directly. Score multi-song beat-slot onset heads on `M-slot48` skill + decoded ±20 ms `skill_event_f1` (keep `timing_match` as an exact-sequence diagnostic), and run the audio-corruption grounding check on `best.keras` before comparing ITGPT vs DDCL on ladder 48t/48v.

**Related.** [EXP-20261118-01](EXPERIMENT_LOG.md#exp-20261118-01-counterfactual-slot-masks-prove-rank-drift-breaks-timing_match-while-decoded-slot-times-beat-dense-tcn) · [EXP-20261010-02](EXPERIMENT_LOG.md#exp-20261010-02-ladder-48-slot-head-has-slot-skill-and-timing_match-at-the-floor) · [NOTE-20260824-01](#note-20260824-01-val_skill_event_f1-ranks-dense-checkpoints-onset_density-does-not-help)

## Session 2026-10-10 — Ladder 48-slot head

### NOTE-20261010-02: Slot F1 skill does not produce ordered times

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-10-10 22:18:08 |
| **Topic** | Trained 48-slot mask versus decoded `timing_match` |

**Context.** The oracle showed a perfect 48-slot mask decodes to `timing_match` **0.999972** on this val set. The next run trained the existing DDCL ConvLSTM on the same ladder split.

**Discovery.** Best-`val_loss` slot F1@0.5 is **0.717** against a beat-shuffle null of **0.579** (skill **+0.138**). Decoded `timing_match` at the same 0.5 cutoff is **0.0053** (**187 / 35123**). Last weights are weaker on both (**0.687** slot F1, `timing_match` **0.0035**) and emit **41195** times against **35123** chart steps. Best weights still have **8688** false slots and **10646** misses.

**Implication.** Slot F1 and ordered time answer different questions. A slot can be right in the grid and the sorted time list can still be wrong as soon as extra or missing slots appear. Do not train another head until a no-retrain count of those errors shows whether they are what drops `timing_match` from the oracle to the floor.

**Related.** [EXP-20261010-02](EXPERIMENT_LOG.md#exp-20261010-02-ladder-48-slot-head-has-slot-skill-and-timing_match-at-the-floor) · [EXP-20261010-01](EXPERIMENT_LOG.md#exp-20261010-01-48-slot-oracle-clears-timing_match-on-ladder-val)

## Session 2026-10-10 — 48-slot oracle on ladder val

### NOTE-20261010-01: Slot-center quantization clears the 20 ms bar

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-10-10 00:04:56 |
| **Topic** | Whether a perfect 48-slot mask can meet ordered `timing_match` |

**Context.** Dense peak models sit near `timing_match` **0.004** while event F1 has skill. DDCL and ITGPT show skill only when the 48-slot mask is trained. The open question was whether that mask, decoded at slot centers, is already coarser than 20 ms on the ladder val set.

**Discovery.** On 48 of 50 val rows the reconstruction matches **35122 / 35123** steps (**0.999972**). No two steps share a slot. `news_39` (2 rows) has a BPM segment of **−132.001**, and `time_to_beat` refuses non-positive BPM.

**Implication.** The next onset change is a beat-slot head on this split, scored with decoded `timing_match` and slot F1. Quantization is not the binding failure. `news_39` stays out of that train until the converter accepts a negative BPM segment. The Dataset A 2-way stays held.

**Related.** [EXP-20261010-01](EXPERIMENT_LOG.md#exp-20261010-01-48-slot-oracle-clears-timing_match-on-ladder-val) · [EXP-20260824-01](EXPERIMENT_LOG.md#exp-20260824-01-windowed-tcn-on-ladder-50t50v--onset_density-is-a-wash)

## Session 2026-08-24 — Dense TCN ladder A/B

### NOTE-20260824-01: `val_skill_event_f1` ranks dense checkpoints; `onset_density` does not help

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-24 19:46:51 |
| **Topic** | Dense ladder selection metric and chart-oracle density A/B |

**Context.** [NOTE-20260808-04](#note-20260808-04-ar-learnings-that-transfer-to-the-dense-track) item 4 named ordered `timing_match` as the dense primary. Windowed TCN training on ladder 50t/50v showed that metric sits at the chance floor (~0.003–0.007) across the whole threshold sweep, even when Hungarian F1 has skill. A single inserted or dropped peak desynchronizes ranks, so it cannot rank partially-correct checkpoints.

**Discovery.**

- In-train selection now sweeps thresholds and ranks on **`val_skill_event_f1`** (Hungarian F1 minus the audio-blind floor at that threshold's peak count). `val_timing_match` stays a diagnostic.
- Windowed TCN (1024 frames × 16 windows/song, batch 32) early-stops at epoch **61**, best epoch **11**. Offline on the 50-song val set: skill_event_f1 **0.414** @ τ=0.25 (micro F1 **0.569**). Shuffle corruption collapses skill; zeros is ~0 — the model reads audio.
- Chart-oracle `onset_density` (1025 input channels) is a wash: skill **0.412** @ τ=0.20, micro F1 **0.571**. Same early-stop pattern (best epoch 11).
- Post-hoc export under a shared `callback_root_dir` can load a 1024-channel checkpoint while scoring 1025-channel features and write a corrupt `.keras`. Eval the callback checkpoint directly.

**Implication.** Keep `checkpoint_metric: val_skill_event_f1` on multi-song dense val. Do not treat density conditioning as a win. Beat-phase work stays deferred; exclude variable-BPM rows if it starts. Literature recreation remains Current phase.

**Related.** [EXP-20260824-01](EXPERIMENT_LOG.md#exp-20260824-01-windowed-tcn-on-ladder-50t50v--onset_density-is-a-wash) · [NOTE-20260808-02](#note-20260808-02-whole-design-review--ar-formulation-is-the-plateau-dense-is-the-ship-path)

## Session 2026-08-19 — Three-way DDC / DDCL / ITGPT

### NOTE-20260819-03: DDC peak-snap has no M-slot48 skill

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-19 18:45:33 |
| **Topic** | Frozen DDC Hamming peaks on the Dataset A slot grid |

**Context.** After ITGPT-on-A ([EXP-20260819-03](EXPERIMENT_LOG.md#exp-20260819-03-itgpt-48-slot-placement-128-ep-on-dataset-a)), the remaining 3-way block was metric: DDC still `M-ddc-20ms`. User asked to score frozen DDC peaks with `M-slot48` (no new train, no larger B).

**Discovery.** The first snap used float32 `gt_times`. That moved 48-slot labels: n_beats **17555** vs DDCL **17523**, null **0.208** vs **0.397**. Storing float64 times and keeping the GT beat span restored the DDCL grid (null **0.397** exactly). On that grid, Hamming-peak snap F1@0.5 is **0.364** (skill **−0.033**).

**Implication.** DDC can share the Dataset A `M-slot48` **grid** without sharing **skill**. Peak-snap **0.364** is POST, not DDC trained with slot BCE. The comparable trained-slot pair stays ITGPT **0.710** vs DDCL **0.680**. Do not put **0.364** next to those as a 3-way method table.

**Related.** [EXP-20260819-04](EXPERIMENT_LOG.md#exp-20260819-04-ddc-hamming-peak-snap-onto-m-slot48-on-dataset-a) · [NOTE-20260819-02](#note-20260819-02-held-recreations-are-not-a-3-way-table-yet) · `donahue2017ddc`

### NOTE-20260819-02: Held recreations are not a 3-way table yet

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-19 13:43:05 |
| **Topic** | Comparing DDC vs DDCL vs ITGPT without a larger corpus |

**Context.** User does not want more Dataset B songs. Question is whether the three held placement recreations can be compared to each other now.

**Discovery.** Two mismatches, either of which blocks a single table:

1. **Corpus.** DDC and DDCL are on Dataset A (90 songs / 450 standard). ITGPT is on Dataset B (222 / 747). ITGPT Table 2 compared all three on **expanded** Fraxtil.
2. **Metric.** DDC held number is `M-ddc-20ms` F-score_c / F-score_m **0.652 / 0.734**. DDCL and ITGPT are `M-slot48` F1@0.5 / max-F1 (**0.680 / 0.685** on A; **0.735 / 0.740** on B). Those metrics are not interchangeable.

Each model vs its own null (and DDC vs the original DDC paper) is valid. DDC **0.652** vs DDCL **0.680** vs ITGPT **0.735** is not.

**Implication.** Do not hunt Vol. 4 for this goal. Smallest path without growing B: train ITGPT on Dataset A (same 81/9 split as DDC/DDCL) **and** score all three with one metric (`M-slot48` for DDC, or `M-ddc-20ms` for DDCL/ITGPT). Until then there is no 3-way in-repo table.

**Related.** [EXP-20260815-03](EXPERIMENT_LOG.md#exp-20260815-03-ddc-128-ep-placement-closes-most-of-the-paper-gap) · [EXP-20260817-01](EXPERIMENT_LOG.md#exp-20260817-01-ddcl-48-slot-placement-128-ep-on-dataset-a) · [EXP-20260819-02](EXPERIMENT_LOG.md#exp-20260819-02-itgpt-48-slot-placement-128-ep-on-dataset-b) · C5 in [PAPER_LEDGER.md](PAPER_LEDGER.md)

## Session 2026-08-19 — Stop ITGPT placement at 128-ep

### NOTE-20260819-01: Stop ITGPT placement at 128-ep

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-19 13:27:16 |
| **Topic** | Dataset B ITGPT epoch budget |

**Context.** After [EXP-20260819-02](EXPERIMENT_LOG.md#exp-20260819-02-itgpt-48-slot-placement-128-ep-on-dataset-b), the paper analog was 200 epochs. User chose to stop at 128 because the curve was not still improving.

**Discovery.** Best `val_loss` **0.03983** @ ep **107**; last ep-128 `val_loss` **0.0669**. Last F1@0.5 **0.735** still beat best-`val_loss` F1@0.5 **0.725**, but `val_loss` had already turned up. Extra epochs would be a paper-budget check on an already-risen val curve, not a likely skill gain.

**Implication.** Hold 128-ep last **0.735**. Do not start a 200-ep train unless asked again. Still do not cite vs Table 2 **0.78 / 0.80**. Stay on onset; selection stays off.

**Related.** [EXP-20260819-02](EXPERIMENT_LOG.md#exp-20260819-02-itgpt-48-slot-placement-128-ep-on-dataset-b) · `omalley2026itgpt`

## Session 2026-08-18 — Dataset B ingest

### NOTE-20260818-01: SAHS Vol. 4 SM5 zip 404; 10 dumpstream songs skipped

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-18 22:23:43 |
| **Topic** | Dataset B ingest caveat |

**Context.** ITGPT README lists Sweet Arrows and Hella Steps vols **1–4**. Official fra.xtil.net has pack pages and SM5 zips for vols 1–3 only; `/simfiles/sweetarrows/4/` is 404.

**Discovery.** Raw folders: **232** (90 Dataset A + 20 Cute Charts + 34+52+36 SAHS). Prep exported **222** songs / **747** charts. Ten SAHS songs have no exportable `dance-single` (doubles-only, mines emptying the chart, or custom difficulties). Paper size is **253 / 952**.

**Implication.** Dataset B is usable for ITGPT **placement** with a documented shortfall. Do not treat **222 / 747** as a T-repro corpus vs Table 2. Vol. 4 remains unresolved.

**Related.** [EXP-20260818-01](EXPERIMENT_LOG.md#exp-20260818-01-expanded-fraxtil-dataset-b-ingested) · [TRAINING_DATA_SETUP.md](TRAINING_DATA_SETUP.md) · `omalley2026itgpt`

## Session 2026-08-16 — Literature chain is Current phase

### NOTE-20260816-01: Recreate DDCL then ITGPT; `final_data` is not the paper set

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-16 18:16:53 |
| **Topic** | Current-phase routing vs DDC → DDCL → ITGPT |

**Context.** User rejected a full-index `final_data` dense train: that corpus is not known to be a valid literature stand-in, and the goal is an increment over published chart-generation papers (same shape as the Dataset A DDC T-repro). Next work is **DDCL**, then **ITGPT**.

**Discovery.** [NOTE-20260814-01](#note-20260814-01-literature-recreation-before-incremental-claims) already had this protocol; Current phase had drifted to a `final_data` scoreboard after DDC eval closed. DDC placement on A is **accepted**; there is still **no** in-repo 48-slot PRE or `M-slot48` eval.

**Implication.** Current phase is literature recreation: DDCL on Dataset A, then ITGPT on Dataset B, then incremental ablations. `final_data` stays transfer/generalization (C4). Do not mix `M-ddc-20ms` with `M-slot48`.

**Related.** `omalley2025ddcl` · `omalley2026itgpt` · [EXP-20260815-03](EXPERIMENT_LOG.md#exp-20260815-03-ddc-128-ep-placement-closes-most-of-the-paper-gap) · [PAPER_LEDGER.md](PAPER_LEDGER.md)

## Session 2026-08-15 — Dataset A ingest


### NOTE-20260815-01: Tsunamix III SM5 zip 404; pack reconstructed unpacked

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-15 00:28:51 |
| **Topic** | Dataset A ingest caveat |

**Context.** Official DDC README zip for Tsunamix III `[SM5]` returns nginx 404. Arrow Arrangements and Beast Beats SM5 zips still download.

**Discovery.** Song files remain on fra.xtil.net under `/simfiles/data/tsunamix/III/pack/<folder>/` (`Folder.sm` + `Folder.ogg`; `ufd` audio is `UFD.ogg`). 50/50 songs reconstructed. Prep then exported **90** songs / **463** charts (13 are `edit`).

**Implication.** Dataset A is usable. Cite `donahue2017ddc` and record that Tsunamix came from unpacked SM5 files, not the missing zip. Extra edit charts vs the paper’s 450 should be filtered or reported separately when matching DDC tables.

**Related.** [EXP-20260815-01](EXPERIMENT_LOG.md#exp-20260815-01-original-fraxtil-dataset-a-ingested-90-songs) · [TRAINING_DATA_SETUP.md](TRAINING_DATA_SETUP.md)

## Session 2026-08-14 — Recreate DDC / DDCL / ITGPT, then improve

### NOTE-20260814-02: Cite prior art; track paper ledger not chat

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-14 22:15:45 |
| **Topic** | What the research paper must keep, vs lab notes |

**Context.** Recreation of DDC / DDCL / ITGPT is understanding and citing prior art, not copying without attribution. Need a durable citation + claim catalog for the eventual paper.

**Discovery.** Until now, related work in [PAPER_OUTLINE.md](PAPER_OUTLINE.md) was uncited bullets, and there was no `.bib`. Chat and NOTE-20260814-01 named the papers but keys were not catalogued.

**Implication.** Keep a **paper ledger** separate from the experiment log:

- Citations (`donahue2017ddc`, `omalley2025ddcl`, `omalley2026itgpt`, …) in [PAPER_LEDGER.md](PAPER_LEDGER.md) + [paper.bib](paper.bib)
- Claims with EXP/NOTE evidence
- Dataset packs and split rules
- Metric IDs so 20 ms peak-pick and 48-slot F1 are never mixed
- What is a **cited baseline** vs a **measured contribution**

Same-turn rule: if a paper or pack is used, add the key. Promote numbers to the outline only when drafting.

**Related.** NOTE-20260814-01 · [PAPER_LEDGER.md](PAPER_LEDGER.md)

### NOTE-20260814-01: Literature recreation before incremental claims

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-14 18:56:31 |
| **Topic** | Top-down research structure vs DDC → DDCL → ITGPT |

**Context.** Goal is a better implementation of chart generation, with incremental gains over Dance Dance Convolution (DDC; Donahue et al. 2017), Dance Dance ConvLSTM (DDCL; O’Malley 2025, arXiv:2507.01644), and ITGPT (O’Malley 2026, arXiv:2607.14148; [github.com/miguelomalley/ITGPT](https://github.com/miguelomalley/ITGPT)). Current StepCOVNet work is onset-as-seconds-list on ITL/Mizuki/Vocaloid (`final_data`), not the Fraxtil literature corpus.

**Discovery.** All three papers share one pipeline: **step placement** then **step selection**. Incremental gains are almost entirely (1) how time is discretized and (2) how much musical context the second stage sees.

| Paper | Placement | Selection | Corpus |
| ----- | --------- | --------- | ------ |
| **DDC** | 10 ms log-mel (23/46/93 ms STFT → 80 bands) + C-LSTM, difficulty one-hot, Hamming peak-pick, **±20 ms** F1 | LSTM over 256 arrow classes; Δ-time / Δ-beat / beat-phase; **no audio** | Original Fraxtil: 90 songs / 450 charts (3 packs). Also ITG: 133 / 652 |
| **DDCL** | ArrowVortex BPM first; **32 frames/beat**; **48 binary slots/beat**; branched ConvLSTM; BPM + fine difficulty | LSTM + ConvLSTM **audio** around each placed step; 64-step context | Same original Fraxtil (paper says “95 charts”; DDC table is 450) |
| **ITGPT** | Same beat grid; hierarchical transformer, up to **2000 beats**; diagnostic net for BPM/difficulty | Transformer, **500**-step context, RVQ audio, ProphetNet 4-step curriculum | **Expanded** Fraxtil: 8 packs, **253 songs / 952 charts** (~3× DDC Fraxtil) |

Published placement F1 on ITGPT’s expanded-Fraxtil comparison (threshold 0.5 / max-F1): DDC **0.50 / 0.73**, DDCL **0.70 / 0.76**, ITGPT **0.78 / 0.80**. Selection top-1: DDC **0.45**, DDCL **0.55**, ITGPT **0.59**. DDCL still wins **hold** accuracy (0.41 vs ITGPT 0.38). Original DDC paper numbers are **not** the same metric (20 ms peak-pick F-score_m **0.756** Fraxtil C-LSTM).

StepCOVNet’s current setup cannot claim those increments:

1. **Wrong dataset.** `TRAINING_DATA_SETUP.md` is ITL Online 2026 + Mizuki + Vocaloid (~1942 charts), not Fraxtil/ITG.
2. **Wrong time grid.** Dense/AR tracks emit seconds lists + `timing_match` @ 20 ms. DDCL/ITGPT classify 48 slots per beat and drop the 20 ms window. DDC uses 10 ms + peak-pick.
3. **Wrong AR object.** Literature AR generates **arrows given known times**. StepCOVNet AR generates **times**. That is a harder, different problem (audio-blind pointer, [EXP-20260804-05](EXPERIMENT_LOG.md#exp-20260804-05-the-ar-pointer-never-reads-the-audio--the-head-is-absolute-index-classification-not-a-pointer)).
4. **Missing first-class BPM/difficulty.** DDCL/ITGPT’s main placement win is beat-aligned sampling + aux conditioning, not “a bigger net.”

ITGPT training packs (README): Fraxtil’s Arrow Arrangements, Beast Beats, Cute Charts, Sweet Arrows and Hella Steps vols 1–4, Tsunamix III. DDC original is the first two + Tsunamix III only; ITG 1/2 are the multi-author DDC set.

**Implication.** Structure research as **recreate → match published numbers → ablate one increment on a frozen test set**. Do not scale AR-on-times or train `final_data` as the literature comparison. Keep PRE / MODEL / POST / METRICS ([PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md)), but add a **beat-grid placement** track and a **256-class selection** track that can swap DDC / DDCL / ITGPT heads. Apply the audio-blind / null-floor hygiene from EXP-20260804-03/05 to any recreation.

**Proposed phases (not yet Current-phase routing).**

0. Freeze protocol: Dataset A = original Fraxtil (DDC/DDCL); Dataset B = expanded Fraxtil (ITGPT); 80/10/10 **song-grouped** split; dual metrics (20 ms peak-pick **and** 48-slot F1; selection top-1/2 + hold acc).
1. Recreate DDC on A until numbers are in the published ballpark.
2. Recreate DDCL on A (BPM + 48-slot + ConvLSTM + audio-in-selection).
3. Recreate ITGPT on B (their `smfiler.py` / `onset.py` / `sym.py` are the reference; port into this repo rather than treating the GitHub as a black box).
4. Only then incremental PRE/MODEL ablations on B’s frozen test set (MERT vs 80-band mel, hold modeling, larger multi-author data).
5. Transfer: Fraxtil → ITL/Mizuki as a **generalization** experiment, not the first scoreboard.

**Open.** Dataset A split uses documented seed-42 song-grouped IDs, not DDC’s unpublished 80/10/10. Current phase is this recreation track as of [NOTE-20260816-01](#note-20260816-01-recreate-ddcl-then-itgpt-final_data-is-not-the-paper-set).

**Related.** [TRAINING_DATA_SETUP.md](TRAINING_DATA_SETUP.md) · [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) · DDC [arxiv:1703.06891](https://arxiv.org/abs/1703.06891) · DDCL [arxiv:2507.01644](https://arxiv.org/abs/2507.01644) · ITGPT [arxiv:2607.14148](https://arxiv.org/abs/2607.14148)

## Session 2026-08-08 — Design review: pivot prediction to dense track

### NOTE-20260808-04: AR learnings that transfer to the dense track

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-08 20:51:33 |
| **Topic** | Carrying AR-era methodology into dense so the same mistakes are not repeated |

The AR track's most durable output was **methodology**, not architecture. These carry over:

| # | AR finding | Dense transfer | Status |
| - | ---------- | -------------- | ------ |
| 1 | Raw F1 unreadable without a chance floor ([EXP-20260804-03](EXPERIMENT_LOG.md#exp-20260804-03-every-ladder-rung-is-at-or-below-an-audio-blind-baseline--the-metric-not-the-data-is-what-broke)) | `eval_dense_val_event_f1` reports `null_floors` + `skill_*`. **`data/v2` 0.686 has never been floor-checked** | **Done** (harness) |
| 2 | Single-song overfit cannot detect an audio-blind model — tide passed with reversed audio ([EXP-20260804-05](EXPERIMENT_LOG.md#exp-20260804-05-the-ar-pointer-never-reads-the-audio--the-head-is-absolute-index-classification-not-a-pointer)) | Dense tide ~98% (EXP-20260606-12) proves nothing about grounding; `--corruption {shuffle,zeros}` added | **Done** (harness) |
| 3 | Fixing prediction **count** ≠ fixing **timing**; density conditioning rode the null curve ([EXP-20260803-03](EXPERIMENT_LOG.md#exp-20260803-03-onset_density-beats-meter-density-on-r2-free-run) retracted) | **Threshold sweep is the dense analogue** — lowering threshold changes peak count and moves the floor. Sweep now selects on `skill_timing_match`, keeps `raw_f1_best_threshold` for contrast | **Done** (harness) |
| 4 | `timing_match` floor ≈ 0 vs Hungarian F1 floor **0.225–0.336** | `timing_match` is the honest primary for dense; F1 stays auxiliary/comparable to history | **Done** (selection default) |
| 5 | Checkpoint-selection defects: `val_loss` best was **32×** worse on F1 ([EXP-20260725-02](EXPERIMENT_LOG.md#exp-20260725-01-ladder-r0-are-local-mert-features-and-the-tide-champion-still-good)); ptrloss vs patch-acc ([EXP-20260807-02](EXPERIMENT_LOG.md#exp-20260807-02-ckpt-on-val_pointer_loss-picks-ep-2)) | Dense has the same defect on record: post-hoc **0.671** vs frame-F1 ckpt **0.654** (EXP-20260609-11). Keep `post_hoc_event_f1_export`; selection must be null-aware | **Partial** — post-hoc export on |
| 6 | Scale is not monotonic — R3 (200) scored **below** R2 (50) ([EXP-20260802-02](EXPERIMENT_LOG.md#exp-20260802-02-ladder-r3-does-200-train-rows-beat-r2s-0227-on-the-frozen-val-set)) | Dense runs use the **same frozen `ladder_v1_*_50v`** val set and nested rungs | **Done** (configs) |
| 7 | Local rebuilds did not reproduce logged runs ([EXP-20260724-04](EXPERIMENT_LOG.md#exp-20260724-04-does-a-local-50t50v-rebuild-reproduce-the-early-eos-free-run-collapse)) | Seed every dense run; treat cross-machine numbers as unverified | **Open** |
| 8 | Class weights need a co-tuned loss recipe ([NOTE-20260703-01](#note-20260703-01-class-weights-need-co-tuned-loss-recipe-deferred)) | Do not drop class weights onto dense Gaussian targets without co-tuning | **Advisory** |

**Not transferable.** Teacher-forcing vs free-run gap, EOS/termination, scheduled sampling, pointer/QK-LN work — all AR-decoder-specific.

**Open data question.** Every AR multi-song failure was on `final_data`; the dense **0.686** was on `data/v2`. `final_data` audio↔chart alignment at 20 ms has never been independently confirmed. The dense ladder run is the discriminator: a good dense score clears the data, a floor-level score implicates prep.

**Related.** [NOTE-20260808-02](#note-20260808-02-whole-design-review--ar-formulation-is-the-plateau-dense-is-the-ship-path) · [NOTE-20260808-03](#note-20260808-03-windowed-dense-training--measured-epoch-cost)


### NOTE-20260808-03: Windowed dense training — measured epoch cost

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-08 20:51:33 |
| **Topic** | Why dense epochs were slow, and what windowing actually bought |

**Problem.** Whole-song dense training is batch-1 over 9k–28.6k MERT frames (p50 **12.5k**) through 2 stacked BiLSTM layers. Measured **~500 s/epoch** on ladder 50t.

**Measured breakdown (whole-song → first windowed attempt, 4096 frames × batch 8):**

| Phase | Cost | Cause |
| ----- | ---- | ----- |
| Shuffle buffer refill | ~140 s/epoch | 200 buffered windows × 16.8 MB = **3.4 GB**, refilled each epoch |
| Train (25 steps) | ~100 s | 4096 sequential LSTM timesteps per step |
| Validation | **~260 s** | all 50 val songs, whole-song, batch 1 |

**Fixes.** Shuffle buffer capped to a few batches; window **1024** × batch **32** (RNN wall-clock scales with *sequence length*, batch is parallel — same audio, ¼ the sequential depth); in-train `val_take_count: 15` (full 50-song scoring stays post-hoc in `eval_dense_onset.py`).

**Result.** Epoch **500 s → 163 s** steady-state (~**3×**), train portion 100 s → ~50 s. **Validation still ~110 s of the 163 s** — it remains the dominant cost because whole-song BiLSTM inference is sequential.

**Config surface.** `OnsetDatasetConfig.train_window_frames` / `train_windows_per_song`; validation is always whole-song and forced to batch 1 when windowing is on.

**Caveat for future measurements.** Epoch 1 includes one-time feature caching from `/mnt/c` (386 s windowed). **Do not compare an epoch-1 step time against another run's steady-state step time** — measure at epoch ≥ 2.

**Next levers.** `validation_freq` (amortize the 110 s); TCN backbone (parallel over time, historically **0.664** vs BiLSTM **0.677**, EXP-20260610-01).

**Related.** [NOTE-20260808-02](#note-20260808-02-whole-design-review--ar-formulation-is-the-plateau-dense-is-the-ship-path)

### NOTE-20260808-02: Whole-design review — AR formulation is the plateau; dense is the ship path

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-08 19:53:44 |
| **Topic** | Why onset prediction plateaued, and what replaces it |

**Question.** All AR attempts feel plateaued — is the problem the prediction design, and what different method would properly do prediction + validation for onset generation?

**Diagnosis (from the log, not new runs).**

| Evidence | Implication |
| -------- | ----------- |
| No AR rung clears an audio-blind baseline on the frozen val set ([EXP-20260804-03](EXPERIMENT_LOG.md#exp-20260804-03-every-ladder-rung-is-at-or-below-an-audio-blind-baseline--the-metric-not-the-data-is-what-broke)) | Multi-song AR has never demonstrated skill |
| Original pointer head never read the audio ([EXP-20260804-05](EXPERIMENT_LOG.md#exp-20260804-05-the-ar-pointer-never-reads-the-audio--the-head-is-absolute-index-classification-not-a-pointer)); after content fixes, every localization mechanism is prior-dependent or near-floor ([NOTE-20260808-01](#note-20260808-01-soft-α--hard-r-locality-path--closed)) | Open-set localization inside the AR decoder is an unsolved research problem, not a tuning gap |
| Dense frame classifier: **0.686** micro event F1 on `data/v2` ([EXP-20260610-03](EXPERIMENT_LOG.md#exp-20260610-03-bilstm-256u-50-train-200ep-scale-up)); ~98% event F1 tide overfit (EXP-20260606-12) | The dense formulation already does the required prediction; it was never scaled to `final_data` |
| Dense model's only input is audio features → per-frame probs | Cannot be audio-blind the way the AR decoder (which can lean on token history/position priors) can; corruption probe still added as proof |

**Decision.** Prediction pivots to the dense track (MERT → BiLSTM frame probs → peak-pick → onset list). AR stays a research track only; `gate-val-vs-dense` is effectively being run now with dense as the incumbent.

**Validation contract (new, in-harness).** `eval_dense_onset.py` / `dense_overfit_eval.eval_dense_val_event_f1` now report audio-blind **null floors** (`onset_null_baseline`, same convention as the AR offline harness) and **skill_over_null** beside every score, plus a `--corruption {none,shuffle,zeros}` grounding ablation. Dense runs use the **ladder frozen val set** (`training_index_ladder_v1_*_50v.json`) so dense and AR numbers are directly comparable.

**First run.** Dense BiLSTM-256 MERT on ladder 50t/50v ([`configs/dense/ladder_v1_50t_50v_mert_bilstm.json`](../../configs/dense/ladder_v1_50t_50v_mert_bilstm.json)) — same data budget as AR R2. MERT coverage verified: 50t and 200t subsets complete; 300t missing 57 files (extract before an R4-scale dense run).

**Related.** [NOTE-20260808-01](#note-20260808-01-soft-α--hard-r-locality-path--closed) · [AR_SCALING_LADDER.md](AR_SCALING_LADDER.md) § dense-track reuse · EXP entry to follow after the run

## Session 2026-08-07 — Content-gap soft-α closed (prior dependence)

### NOTE-20260808-01: Soft-α / hard-R locality path — closed

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-08 01:43:22 |
| **Topic** | Final wrap-up for decode-prior localization |

**Chain (R2, content gap unless noted).**

| Step | Result |
| ---- | ------ |
| Content gap alone | Timing **0.0075** — beats ptrloss, still near floor ([EXP-16](EXPERIMENT_LOG.md#exp-20260807-16-r2-content-gap-beats-ptrloss-timing-still-near-floor)) |
| Error dig | **92%** wrong_far; pred Δ p50 **92** vs GT **2** ([EXP-17](EXPERIMENT_LOG.md#exp-20260807-17-content-gap-r2-errors-are-wrong-far-δ-soup--not-stickiness)) |
| Soft Δ α=0.5 | Timing **0.0968** with prior on ([EXP-18](EXPERIMENT_LOG.md#exp-20260807-18-content-gap--soft-δ-prior-raises-r2-timing--still-prior-class)) |
| α=0 eval | Collapse **0.0019** ([EXP-19](EXPERIMENT_LOG.md#exp-20260807-19-content-gap-soft-α-collapses-at-α0-eval)) |
| Anneal 0.5→0 | Still collapse **0.0016** ([EXP-20](EXPERIMENT_LOG.md#exp-20260807-20-content-gap-soft-α-anneal-still-collapses-at-α0)) |

**Closed as product path.** Soft Δ prior, soft-α anneal, and hard prev-local R are diagnostic crutches: they raise matched-prior numbers and vanish when removed. Same class as absolute soft-α ([EXP-13](EXPERIMENT_LOG.md#exp-20260807-13-soft-distance-prior-beats-full-ce-still-prior-dependent)) and hard-R unmask ([EXP-12](EXPERIMENT_LOG.md#exp-20260807-12-r4-weights-collapse-without-hard-window)).

**Still standing.** Content gap (`gap_head: content`) passes tide audio grounding ([EXP-15](EXPERIMENT_LOG.md#exp-20260807-15-content-gap-tide-gate-pass--audio-grounded)); keep as alignment head. Phase 5 “design default = gap” stays held until localization works **without** a decode prior.

**Do not.** Stack another α / R / force-advance recipe; treat soft-α as shippable; ladder scale-up to paper over open-set localization.

**Next (when resuming).** A non-prior mechanism with a concrete binding hypothesis — not a schedule tweak. Harness keeps soft-α / anneal knobs for diagnostics only.

**Related.** [NOTE-20260807-15](#note-20260807-15-soft-α-anneal-does-not-fix-prior-dependence) · [NOTE-20260807-06](#note-20260807-06-hard-r-is-diagnostic-not-the-holistic-system) · EXP-12…20

### NOTE-20260807-15: Soft-α anneal does not fix prior dependence

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 22:58:58 |
| **Topic** | Anneal α 0.5→0 on content-gap |

**Verdict.** [EXP-20260807-20](EXPERIMENT_LOG.md#exp-20260807-20-content-gap-soft-α-anneal-still-collapses-at-α0): α=0 timing **0.0016**. Hold+anneal does not teach localization that survives without the prior.

**Implication.** Soft-α (fixed or annealed) is closed as a product path. Next needs a non-prior mechanism; do not stack another α schedule.

**Related.** [NOTE-20260807-14](#note-20260807-14-soft-δ-on-content-gap-collapses-without-the-prior) · [`ladder_r2_gap_content_soft_anneal_probe.json`](../../configs/ar/ladder_r2_gap_content_soft_anneal_probe.json)

### NOTE-20260807-14: Soft Δ on content-gap collapses without the prior

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 22:24:53 |
| **Topic** | α=0 decode after soft-Δ train |

**Verdict.** [EXP-20260807-19](EXPERIMENT_LOG.md#exp-20260807-19-content-gap-soft-α-collapses-at-α0-eval): α=0 timing **0.0019** vs matched **0.0968**. Soft Δ is a crutch — same class as absolute soft-α ([EXP-20260807-13](EXPERIMENT_LOG.md#exp-20260807-13-soft-distance-prior-beats-full-ce-still-prior-dependent)).

**Follow-up.** Anneal → still collapses ([NOTE-20260807-15](#note-20260807-15-soft-α-anneal-does-not-fix-prior-dependence)).

**Related.** [NOTE-20260807-13](#note-20260807-13-soft-δ-prior-on-content-gap--timing-up-prior-class-tbd) · [`ladder_r2_gap_content_soft_a0_eval.json`](../../configs/ar/ladder_r2_gap_content_soft_a0_eval.json)

### NOTE-20260807-13: Soft Δ prior on content-gap — timing up, prior class TBD

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 18:07:18 |
| **Topic** | Soft Δ prior after wrong-far dig |

**Verdict.** [EXP-20260807-18](EXPERIMENT_LOG.md#exp-20260807-18-content-gap--soft-δ-prior-raises-r2-timing--still-prior-class): α=0.5 offline timing **0.0968** (~**13×** vs content-gap **0.0075**); F1 skill **−0.056**. Magnitude matches absolute soft-α ([EXP-20260807-13](EXPERIMENT_LOG.md#exp-20260807-13-soft-distance-prior-beats-full-ce-still-prior-dependent)).

**Follow-up.** α=0 → collapse ([NOTE-20260807-14](#note-20260807-14-soft-δ-on-content-gap-collapses-without-the-prior)).

**Related.** [NOTE-20260807-12](#note-20260807-12-content-gap-leftover-is-wrong-far-δ-soup) · [`ladder_r2_gap_content_soft_a0p5_probe.json`](../../configs/ar/ladder_r2_gap_content_soft_a0p5_probe.json)

### NOTE-20260807-12: Content-gap leftover is wrong-far Δ soup

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 17:46:26 |
| **Topic** | Error-mode dig after Phase 4 |

**Verdict.** [EXP-20260807-17](EXPERIMENT_LOG.md#exp-20260807-17-content-gap-r2-errors-are-wrong-far-δ-soup--not-stickiness): val **92%** wrong_far; GT Δ p50 **2** vs pred **92**; H/Huni **0.93**. Not the hard-R stickiness mode.

**Follow-up.** Soft Δ prior → [EXP-20260807-18](EXPERIMENT_LOG.md#exp-20260807-18-content-gap--soft-δ-prior-raises-r2-timing--still-prior-class).

**Related.** [EXP-20260807-16](EXPERIMENT_LOG.md#exp-20260807-16-r2-content-gap-beats-ptrloss-timing-still-near-floor) · `_tmp/r2_gap_content/error_mix.json`

### NOTE-20260807-11: R2 content gap clears ptrloss bar

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 16:08:08 |
| **Topic** | Phase 4 short probe |

**Verdict.** [EXP-20260807-16](EXPERIMENT_LOG.md#exp-20260807-16-r2-content-gap-beats-ptrloss-timing-still-near-floor): offline timing **0.0075** vs ptrloss **0.0035** (~**2.1×**), no α / hard R. F1 skill still **−0.43** — beats the open-set CE floor but not chance.

**Follow-up.** Error dig ([NOTE-20260807-12](#note-20260807-12-content-gap-leftover-is-wrong-far-δ-soup)) → soft Δ prior next.

**Related.** [NOTE-20260807-10](#note-20260807-10-content-gap-passes-tide-audio-gate) · [`ladder_r2_gap_content_probe.json`](../../configs/ar/ladder_r2_gap_content_probe.json)

### NOTE-20260807-10: Content gap passes tide audio gate

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 15:52:00 |
| **Topic** | Phase 3 re-gate after content gap head |

**Verdict.** [EXP-20260807-15](EXPERIMENT_LOG.md#exp-20260807-15-content-gap-tide-gate-pass--audio-grounded): teacher **626/634 (0.987)**; ablation **PASS** — shuffle/zeros collapse timing to **0** / `same_pred` **0**. Fixes Dense gap FAIL ([EXP-20260807-14](EXPERIMENT_LOG.md#exp-20260807-14-tide-gap-residual-overfit--timing-near1-audio-blind) / [NOTE-20260807-09](#note-20260807-09-dense-gap-head-is-audio-blind-phase-3-fail)).

**Follow-up.** Phase 4 **PASS** on timing bar ([NOTE-20260807-11](#note-20260807-11-r2-content-gap-clears-ptrloss-bar)).

**Related.** [NOTE-20260807-07](#note-20260807-07-relative-gap-δ-alignment-head--v1-spec) · `gap_head: content` in [`tide_gap_residual.json`](../../configs/ar/tide_gap_residual.json)

### NOTE-20260807-09: Dense gap head is audio-blind (Phase 3 FAIL)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 15:35:57 |
| **Topic** | Tide gate result for `gap_residual` v1 |

**Verdict.** [EXP-20260807-14](EXPERIMENT_LOG.md#exp-20260807-14-tide-gap-residual-overfit--timing-near1-audio-blind): teacher **632/634**, ablation **identical** under reverse/shuffle/zeros (`same_pred` **1.0**). Relative Δ CE alone does not force audio use when the head is `Dense(gap_vocab)` over decoder state — same class as absolute index classification ([EXP-20260804-05](EXPERIMENT_LOG.md#exp-20260804-05-the-ar-pointer-never-reads-the-audio--the-head-is-absolute-index-classification-not-a-pointer)).

**Follow-up.** Content gap landed and re-gated **PASS** ([NOTE-20260807-10](#note-20260807-10-content-gap-passes-tide-audio-gate) / [EXP-20260807-15](EXPERIMENT_LOG.md#exp-20260807-15-content-gap-tide-gate-pass--audio-grounded)). Keep `gap_head: dense` only to rebuild this FAIL.

**Related.** [NOTE-20260807-07](#note-20260807-07-relative-gap-δ-alignment-head--v1-spec) · [NOTE-20260807-08](#note-20260807-08-gap-alignment-phase-2--model--loss-landed) · [EXP-20260804-06](EXPERIMENT_LOG.md#exp-20260804-06-content-based-pointer-restores-audio-grounding-and-still-passes-the-tide-gate)

### NOTE-20260807-08: Gap alignment Phase 2 — model + loss landed

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 15:24:59 |
| **Topic** | Gap head + CE wiring (no long GPU train) |

**Context.** [NOTE-20260807-07](#note-20260807-07-relative-gap-δ-alignment-head--v1-spec) Phase 0–1 shipped targets. Phase 2 wires the head and objective.

**Landed.**

| Piece | Detail |
| ----- | ------ |
| Config | `alignment: gap_residual` · `keep_absolute_pointer_head` · `patch_delta_*` · `gap_loss_weight` · helpers `gap_alignment_active` / `absolute_pointer_head_active` |
| Model | `gap_logits` Dense over `PatchGapVocab`; absolute pointer optional for A/B |
| Loss | Gap CE on `target_gap_ids` (teacher-forced prev); times = resolved `prev+Δ` + residual; **no** soft α / hard R on gap path |
| Decode / ablation | Teacher-fed + free-run + KV + audio ablation resolve via Δ |
| Tide config | [`configs/ar/tide_gap_residual.json`](../../configs/ar/tide_gap_residual.json) |

**Tests.** 80+ unit tests green across losses/models/targets/datasets/ablation; inference/kv/trainers also green. Log: `logs/gap_phase2_unit_test.log`.

**Phase 3.** Dense FAIL → content gap **PASS** ([EXP-20260807-15](EXPERIMENT_LOG.md#exp-20260807-15-content-gap-tide-gate-pass--audio-grounded), [NOTE-20260807-10](#note-20260807-10-content-gap-passes-tide-audio-gate)).

**Next.** Phase 4 R2 probe. Hold design-doc default until R2 clears.

**Related.** [NOTE-20260807-07](#note-20260807-07-relative-gap-δ-alignment-head--v1-spec) · `src/stepcovnet/onset_ar/{models,losses,trainers,inference}.py`

### NOTE-20260807-07: Relative gap (Δ) alignment head — v1 spec

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 14:53:53 |
| **Topic** | Spec for replacing absolute `patch_idx` CE with a relative gap head |

**Context.** Absolute pointer + full CE collapses on open-set localization (ptrloss ep2 timing **~0.0035**). Hard prev-local R=4 and soft distance α=0.5 raise timing but skill **vanishes** when the prior/mask is removed ([EXP-20260807-12](EXPERIMENT_LOG.md#exp-20260807-12-r4-weights-collapse-without-hard-window), [EXP-20260807-13](EXPERIMENT_LOG.md#exp-20260807-13-soft-distance-prior-beats-full-ce-still-prior-dependent)). Token LM already uses `delta_bucketed`; the alignment head is still absolute. Hard-R / force-advance stay diagnostic-only ([NOTE-20260807-06](#note-20260807-06-hard-r-is-diagnostic-not-the-holistic-system)).

**Representation (v1).**

| Step | Target | Decode |
| ---- | ------ | ------ |
| First onset | Absolute patch as Δ from virtual `prev=0` | `patch = clamp(Δ, 0…T′−1)` |
| Later | `Δpatch = patch − prev` (≥0; same-patch allowed) | `patch = clamp(prev + Δ, 0…T′−1)` |
| All | `residual_sec` in landed patch | `t = patch·P·hop + residual` |

Content gather uses the **resolved** absolute index after choosing Δ. Train/decode must not require soft α or hard R.

**Vocab edges (fit: `_tmp/r2_qk_ln_gap/`, R2 50t/50v).**

| Stat | Train | Val |
| ---- | ----- | --- |
| Later Δ p50 / p95 / p99 / max | 2 / 4 / 7 / 82 | 2 / 5 / 12 / 134 |
| First-abs p50 / p95 / max | 19.5 / 109 / 141 | 22 / 137 / 187 |
| Later Δ=0 fraction | ~2.0% | ~1.5% |

Defaults in `PatchGapVocab`: **`delta_max_dense=256`** (exact ids `0…256`), **`n_log_buckets=16`** for overflow. On R2 every later gap and first-abs is dense-exact (max 187 &lt; 256). Vocab size = **273**.

**Overflow.** `Δ > 256` → last log bucket (encode clamps); decode uses bin center. Rare on R2; acceptable lossy path for OOD long pauses/intros. No separate OVERFLOW id in v1.

**Mask.** `onset_step_mask` gates gap CE (same as pointer); pad/EOS steps ignored. Batch fields: `target_delta_patches` (raw Δ), `target_gap_ids` (vocab), keep `target_patch_indices` for residual/A/B.

**Success criteria (phased).**

1. **Unit:** dense Δ round-trip exact; gap-id → patch → time matches pointer+residual on tide/synthetic.
2. **Tide gate:** no soft α / hard R; teacher timing ≈1; audio ablation must move the **gap** head.
3. **R2 probe:** beat ptrloss baseline (**timing ~0.0035**) **without** decode prior; log EXP.
4. **Cleanup:** default alignment = gap+residual; soft α / hard R diagnostic-only in design doc.

**Out of scope for v1.** Anneal-α on absolute pointer; ladder R3+; hard-R stacking.

**Implementation status.** Phase 0–3 done for content gap ([EXP-20260807-15](EXPERIMENT_LOG.md#exp-20260807-15-content-gap-tide-gate-pass--audio-grounded)). Dense gap closed as FAIL. Next: Phase 4 R2 probe.

**Related.** [NOTE-20260807-06](#note-20260807-06-hard-r-is-diagnostic-not-the-holistic-system) · [NOTE-20260807-08](#note-20260807-08-gap-alignment-phase-2--model--loss-landed) · [EXP-20260807-12](EXPERIMENT_LOG.md#exp-20260807-12-r4-weights-collapse-without-hard-window) · [EXP-20260807-13](EXPERIMENT_LOG.md#exp-20260807-13-soft-distance-prior-beats-full-ce-still-prior-dependent) · `src/stepcovnet/onset_ar/targets.py` · JRN-20260807-03

### NOTE-20260807-06: Hard R is diagnostic, not the holistic system

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 12:39:00 |
| **Topic** | Steering: hard prev-local windows are crutches |

**Context.** Prev-local R shrink (32→8→4) produced large timing gains, and the agent proposed force-advance / further R tricks.

**User steering.** Improving val by hard-restricting the pointer to “notes are nearby” is not the long-term approach. The goal is a **holistic** system that can predict open-ended timing — including long pauses — not one that overfits the train/val gap histogram. Hard-R gains are informative, not a product recipe to stack.

**Implication.**

1. Keep hard-R EXPs as **evidence** that diffuse full-suffix CE was a real failure mode.
2. Stop recommending R-shrink / force-advance / min_ahead as **Now** unless the user explicitly asks for a diagnostic-only probe.
3. Prefer learned localization under mono/full support that does not hard-fail long gaps.

**Follow-up.** Unmasked eval → **Done** [EXP-20260807-12](EXPERIMENT_LOG.md#exp-20260807-12-r4-weights-collapse-without-hard-window): **collapse** (timing **0.156→0.0016**).

**Follow-up.** Soft distance prior → **Done** [EXP-20260807-13](EXPERIMENT_LOG.md#exp-20260807-13-soft-distance-prior-beats-full-ce-still-prior-dependent): α=0.5 timing **0.105** / F1 **0.279**; α=0 eval still collapses.

**Evidence-backed next.** Localization that survives **without** a decode prior (relative gap head, or anneal α→0). Soft prior &gt; hard-R as a crutch, not the product path.

**Related.** [EXP-20260807-10](EXPERIMENT_LOG.md#exp-20260807-10-prev-local-r4-beats-r8) · [EXP-20260807-11](EXPERIMENT_LOG.md#exp-20260807-11-r4-error-mix--stickiness-not-mid-window-soup) · [EXP-20260807-12](EXPERIMENT_LOG.md#exp-20260807-12-r4-weights-collapse-without-hard-window) · [EXP-20260807-13](EXPERIMENT_LOG.md#exp-20260807-13-soft-distance-prior-beats-full-ce-still-prior-dependent) · JRN-20260807-03 · whats-next § No hard locality hacks

### NOTE-20260807-05: Inside r=32 the soup shrinks to ~33-way; GT is left-skewed

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 11:53:22 |
| **Topic** | In-window error geometry on prev-local v3 ckpt |

**Context.** [EXP-20260807-06](EXPERIMENT_LOG.md#exp-20260807-06-prev-relative-local-ce-beats-ptrloss-ep2) raised timing to **0.0228** but patch-acc stayed ~**5.5%**.

**Discovery** (12 val / 8 train, decode mask on). Val: GT `target−prev` p50 **2**, pred `pred−prev` p50 **15**, H/Huni **0.95**, **63%** wrong-far-in-window. Mask integrity OK (0 outside / behind).

**Implication.** Failures are not “stuck at prev”; the model still spreads mass across the allowed window while true gaps hug the left edge. Shrinking **R** is the one-knob match to measured gap mass (p50=2, p95≈5, p99≈12).

**Follow-up.** R=8 probe → **Done** [EXP-20260807-08](EXPERIMENT_LOG.md#exp-20260807-08-prev-local-r8-beats-r32): timing **0.0697**, patch-acc **16.6%**. In-window/residual mix → **Done** [EXP-20260807-09](EXPERIMENT_LOG.md#exp-20260807-09-r8-still-diffuse--residual-secondary): still H/Huni **0.96**; **83%** patch_wrong vs **10%** residual-tax.

**Follow-up (cont).** R=4 → **Done** [EXP-20260807-10](EXPERIMENT_LOG.md#exp-20260807-10-prev-local-r4-beats-r8): timing **0.156**, F1 **0.251** (skill **−0.084**).

**Follow-up (cont).** R=4 error-mix → **Done** [EXP-20260807-11](EXPERIMENT_LOG.md#exp-20260807-11-r4-error-mix--stickiness-not-mid-window-soup): **31%** at_prev; R=2 starves **20%**.

**Open.** Superseded by [NOTE-20260807-06](#note-20260807-06-hard-r-is-diagnostic-not-the-holistic-system): no more hard-mask stacking; learn localization without hard R.

**Related.** [EXP-20260807-07](EXPERIMENT_LOG.md#exp-20260807-07-in-window-errors-are-left-skewed-gt-vs-diffuse-mid-window-preds) · [EXP-20260807-08](EXPERIMENT_LOG.md#exp-20260807-08-prev-local-r8-beats-r32) · [EXP-20260807-09](EXPERIMENT_LOG.md#exp-20260807-09-r8-still-diffuse--residual-secondary) · [EXP-20260807-10](EXPERIMENT_LOG.md#exp-20260807-10-prev-local-r4-beats-r8) · [EXP-20260807-11](EXPERIMENT_LOG.md#exp-20260807-11-r4-error-mix--stickiness-not-mid-window-soup) · `_tmp/r2_qk_ln_gap/r4_error_mix.json`

### NOTE-20260807-04: Prev-relative local CE works — but hard-mask CE needs OOD skip

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 11:47:29 |
| **Topic** | Decode-consistent `[prev, prev+R]` CE + traps that poison sparse CE |

**Context.** Target-centered local CE failed ([EXP-20260807-05](EXPERIMENT_LOG.md#exp-20260807-05-clean-local-ce-r32--no-beat--88-preds-outside-window)). Prev-relative probe hit two CE poison modes before a fair train.

**Traps.**

1. **First onset (`prev=0`)** — ~38% of val songs start after patch 32. Upper-bound `[0, R]` masks the label → mean CE ~1e6. Fix: no upper bound when `prev==0`.
2. **Section gaps `>R`** — rare (val **0.13%**, max gap **134** patches) but enough to keep mean CE ~**1e6** after (1). Fix: drop those steps from pointer CE; keep decode at fixed R.

**Result.** [EXP-20260807-06](EXPERIMENT_LOG.md#exp-20260807-06-prev-relative-local-ce-beats-ptrloss-ep2): offline timing **0.0228** vs ptrloss **0.0035**; timing skill **+0.0145**. F1 skill still **−0.40**.

**Implication.** Binding failure is no longer “800-way soup”; it is **in-window miss** (~5.5% patch-acc). → **Done** [NOTE-20260807-05](#note-20260807-05-inside-r32-the-soup-shrinks-to-33-way-gt-is-left-skewed): ~33-way diffuse mid-window vs left-skewed GT.

**Related.** `_tmp/r2_qk_ln_gap/prev_local_gaps.json` · `pointer_mask.prev_relative_ce_step_mask` · configs `ladder_r2_prev_local_ce_probe.json` (v3)

### NOTE-20260807-03: Far_ahead at ep2 is diffuse mono-suffix mass, not confident wrong peaks

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 10:34:45 |
| **Topic** | Entropy / top-k of mono-masked pointer softmax — ep2 vs ep31 |

**Context.** [NOTE-20260807-02](#note-20260807-02-at-selected-weights-both-splits-are-weak--late-train-localization-is-memorization) left open whether ~97% far_ahead is near-uniform over the allowed suffix vs peaked wrong. Scale-up declined.

**Discovery** (`_tmp/r2_qk_ln_gap/far_ahead_entropy.json`, 8 train / 12 val; mono-masked softmax).

| Ckpt / split | far_ahead frac | mean n_allowed | H / H_uniform | mean top-1 | mean top-5 | target rank p50 |
| ------------ | -------------- | -------------- | ------------- | ---------- | ---------- | --------------- |
| **ep2 val** | 0.974 | **809** | **0.921** | **0.016** | 0.062 | **153** |
| ep2 train | 0.942 | 759 | 0.909 | 0.020 | 0.077 | 66 |
| ep31 val | 0.956 | 809 | 0.584 | **0.202** | 0.419 | 94 |
| ep31 train | 0.742 | 746 | 0.643 | 0.100 | 0.310 | 11 |

**Implication.**

1. At the **selected** ep2 weights, far_ahead is **diffuse**: entropy ≈ uniform over ~**800** allowed patches; top-1 mass **~1.6%**. Not “confident wrong peaks.”
2. Late ep31 **does** peak (val top-1 **~20%**) but on the **wrong** patches (target still rank ~**94**) — memorized wrong modes, matching worse-than-uniform NLL.
3. Binding failure at the fair operating point: the model never concentrates mass near the target early; CE fights a ~800-way mono-suffix soup.

**Evidence-backed next (fixed R2, no scale).** Clean **local pointer CE** short probe (`pointer_local_ce_radius` > 0, hard time, **no** STE, ckpt `val_pointer_loss`). → **Done** [EXP-20260807-05](EXPERIMENT_LOG.md#exp-20260807-05-clean-local-ce-r32--no-beat--88-preds-outside-window): **not supported**; **88%** of val preds outside ±32 — train/infer mismatch.

**Follow-up.** Decode-consistent prev-relative CE → **Done** [EXP-20260807-06](EXPERIMENT_LOG.md#exp-20260807-06-prev-relative-local-ce-beats-ptrloss-ep2) / [NOTE-20260807-04](#note-20260807-04-prev-relative-local-ce-works--but-hard-mask-ce-needs-ood-skip).

**Open.** In-window error modes; best R; soft outside-window penalty.

**Related.** [EXP-20260807-04](EXPERIMENT_LOG.md#exp-20260807-04-far_ahead-entropy--ep2-diffuse-ep31-peaked-wrong) · [EXP-20260807-05](EXPERIMENT_LOG.md#exp-20260807-05-clean-local-ce-r32--no-beat--88-preds-outside-window) · [EXP-20260807-06](EXPERIMENT_LOG.md#exp-20260807-06-prev-relative-local-ce-beats-ptrloss-ep2) · `_tmp/r2_qk_ln_gap/diagnose_far_ahead_entropy.py` · JRN-20260807-02

### NOTE-20260807-02: At selected weights both splits are weak — late train localization is memorization

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 10:16:09 |
| **Topic** | Train/val gap at the fair `val_pointer_loss` ckpt (ep2) vs the late patch-acc ckpt (ep31) |

**Context.** After [EXP-20260807-02](EXPERIMENT_LOG.md#exp-20260807-02-val_pointer_loss-selection-picks-ep2--timing-worse-than-patch-acc-ckpt), Current phase still said “attack transfer with reg/data,” but which knob was unmeasured. Prior error-modes ([NOTE-20260807-01](#note-20260807-01-train-localizes-val-does-not--gap-is-the-binding-failure)) were on the **ep31** export.

**Discovery.**

| Source | Finding |
| ------ | ------- |
| Epoch curves (`_tmp/r2_qk_ln_gap/epoch_curves.json`) | Best val NLL @ **ep2**: train patch-acc **0.0138** ≈ val **0.0137**. Late epochs: train climbs to **~0.08+** while val stays **~0.015–0.019** and val NLL drifts to/above uniform |
| Offline teacher, ptrloss ep2 | Train (8): timing **13/3361 = 0.0039**; val (50): **124/35439 = 0.0035** — same floor. `logs/r2_qk_ln_ptrloss_teacher_train.log` |
| Error-modes ptrloss ep2 | Train patch-acc **2.7%**, NLL **5.57** (−1.7 vs uniform), median \|Δ\| **107**, far_ahead **97%**. Val **1.2%**, NLL **6.12** (−1.2), median **157**, far_ahead **98%**. `_tmp/r2_qk_ln_ptrloss_diag/error_modes.json` |
| Contrast ep31 (old) | Train **11.5%** / NLL **3.64** / median **12** vs val **1.7%** / NLL **7.65** (worse than uniform) — the “train localizes” story is **late memorization**, not the selected operating point |

**Implication.**

1. At the **exported** weights there is **no large train≫val gap** — both splits are weak. Dropout/reg aimed at “stop late overfit” does not create early transferable skill.
2. Late train localization (11% patch-acc) is real but **anti-correlated** with val NLL; it is not a transfer success waiting for a better monitor.
3. Binding failure reframed: **50-song R2 never learns a generalizable pointer early**; it only later memorizes train. Architecture grounding (ablation PASS on late train) is necessary but not sufficient for transferable skill.

**Evidence-backed next (no scale-up).** Stay on fixed R2. First close the open from [NOTE-20260807-01](#note-20260807-01-train-localizes-val-does-not--gap-is-the-binding-failure): is **far_ahead** diffuse mass over the mono-allowed suffix vs confident wrong peaks (entropy / top-1–top-k mass on ep2 vs ep31)? → **Done** [NOTE-20260807-03](#note-20260807-03-far_ahead-at-ep2-is-diffuse-mono-suffix-mass-not-confident-wrong-peaks): ep2 diffuse (H/Huni **0.92**); next = clean local CE probe.

**Open.** Closed for entropy; see NOTE-03 for local-CE radius.

**Related.** [EXP-20260807-02](EXPERIMENT_LOG.md#exp-20260807-02-val_pointer_loss-selection-picks-ep2--timing-worse-than-patch-acc-ckpt) · [EXP-20260807-03](EXPERIMENT_LOG.md#exp-20260807-03-gap-diagnosis--selected-ep2-both-splits-weak) · `_tmp/r2_qk_ln_gap/` · JRN-20260807-01 · JRN-20260807-02

### NOTE-20260807-01: Train localizes; val does not — gap is the binding failure

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-07 00:26:58 |
| **Topic** | Error-mode diagnosis on [`ladder_r2_qk_ln_probe`](../../configs/ar/ladder_r2_qk_ln_probe.json) ckpt before proposing another loss |

**Context.** After the defect sweep ([NOTE-20260806-03](#note-20260806-03-remaining-defect-inventory-after-encode-then-pe)), R2 still sits at ~**1.7%** val patch-acc / timing **~0.007**. Speculative attn-mass was deferred until measurements justified a lever.

**Discovery (existing logs + new diag).**

| Source | Finding |
| ------ | ------- |
| Train log (34 ep) | Best **val** patch-acc **0.0185 @ ep 31** with `val_pointer_loss` **7.39 ≈ uniform (~7.37)**. Best **val NLL** was earlier (**5.97 @ ep 2**) with lower patch-acc. Train ends ~**6.9%** patch-acc / pointer CE **~4.2** |
| Offline val (50 songs) | Timing **0.0070**, `patch_wrong` **34828/35439**, F1 skill **−0.43** |
| Ablation (12 val) | Pointer **PASS** (shuffle same_pred **0**); zeros query moves; tokens barely move |
| New diag (`_tmp/r2_qk_ln_diag/error_modes.json`, 8 train / 12 val) | **Train:** patch-acc **0.115**, NLL **3.64** vs uniform **7.31** (−**3.68** nats), median \|Δpatch\| **12**. **Val:** patch-acc **0.017**, NLL **7.65** vs uniform **7.37** (**+0.28**, *worse* than uniform), median \|Δpatch\| **127**. Signed Δ strongly positive (pred ahead). **96.6%** of val preds are `far_ahead` of `prev+1` |

**Implication.**

1. The pointer **can** learn on train songs — this is not “CE cannot localize.” Attn-mass / more CE strength is the wrong next bet.
2. Binding failure is **train→val transfer** (and/or selection): val is anti-calibrated vs uniform while train is strongly peaked.
3. `val_pointer_patch_accuracy` alone picked an epoch whose val NLL is ~uniform; early NLL-better epochs were discarded — selection is part of the problem.

**Evidence-backed next (in order).**

1. **Train-split ablation** on the same ckpt — confirm train pointer grounding (expect PASS, not keys-only). → **Done** [EXP-20260807-01](EXPERIMENT_LOG.md#exp-20260807-01-qk-ln-train-ablation-pass--ckpt-on-val_pointer_loss): full gate PASS; matched timing **0.043**, NLL **3.64**.
2. **Selection fix:** early-stop / checkpoint with a metric that prefers NLL under uniform (e.g. `val_pointer_loss` min) — justified by ep2 vs ep31 numbers above. → **Done** in ladder content-pointer configs (`val_pointer_loss`); retrain still required to export a new best.
3. Only after (1)–(2): attack the **generalization gap** (reg / data / recipe), not another pointer-head aux — start with the `val_pointer_loss` retrain so selection is not still confounding the gap. → **Done** [EXP-20260807-02](EXPERIMENT_LOG.md#exp-20260807-02-val_pointer_loss-selection-picks-ep2--timing-worse-than-patch-acc-ckpt): ep2 selected; offline timing **worse** than ep31. Gap remains.

**Open.** Whether val “far ahead” is mostly near-uniform mass over the mono-allowed suffix (geometric bias) vs confident wrong peaks — NLL at/above uniform on val favors the latter or diffuse high-entropy wrong mass.

**Related.** [EXP-20260806-07](EXPERIMENT_LOG.md#exp-20260806-07-pointer-qk-layernorm--tide-pass-r2-patch-acc-visible-timing-flat) · [EXP-20260807-01](EXPERIMENT_LOG.md#exp-20260807-01-qk-ln-train-ablation-pass--ckpt-on-val_pointer_loss) · `logs/r2_qk_ln_error_modes.log` · JRN-20260807-01

## Session 2026-08-06 — pointer time objective is broken (not a recipe miss)

### NOTE-20260806-03: Remaining defect inventory after encode-then-PE

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-06 19:57:00 |
| **Topic** | Exhaustive follow-up — do not stop at one architecture win |

**Closed this pass (code + unit / tide proof).**

| # | Defect | Fix |
| - | ------ | --- |
| 1 | Ablation timing clause always fails when matched &lt; `GATE_TIMING_MATCH_EPS` (0.02) | Skip timing≈matched when matched below eps; rely on `same_pred` |
| 2 | No logged patch top-1; ckpt on floor `val_timing_match_teacher` | `pointer_patch_accuracy` metric; ladder configs can monitor it |
| 3 | Patch-acc / ablation NLL omitted teacher mono mask | Mono before metric / NLL |
| 4 | PE keys footgun if `encoder_memory` reused without pe-free keys | Refuse silent fallback in kv_decode / trainer / parallel decode |
| 5 | Infer `pe_free_keys` from config only | Prefer `cross_memory` topology |
| 6 | `Lambda(content + 0·PE)` not safe-reloadable | `ContentOnlyCrossMemory` registered layer |

**Ruled out with proof.**

| Hypothesis | Result |
| ---------- | ------ |
| Decoder cross content-only (no PE residual) | **Tide regresses** — peak timing **0.67** vs encode-then-PE mix **~0.94**. Default stays **False**; R2 A/B only |

**Proved this pass.**

| Item | Result |
| ---- | ------ |
| QK LayerNorm | Tide gate **PASS** (~0.99). R2 short: offline timing **0.0070** ≈ ctx-pefree **0.0069**; patch-acc **~1.7%** ([EXP-20260806-07](EXPERIMENT_LOG.md#exp-20260806-07-pointer-qk-layernorm--tide-pass-r2-patch-acc-visible-timing-flat)) |
| Ablation floor fix | R2 val gate pointer **PASS** (shuffle same_pred **0**) — previously always FAIL on timing≈floor |

**Still open (binding for R2 localization).**

| # | Issue | Status |
| - | ----- | ------ |
| A | Hard `λ_time` still `grad_pointer=0` in ladder recipe | Known; STE exists, recipe closed vs hard CE |
| B | Shuffle query cos still ~1 (pooling); zeros is the decoder probe | Not a wiring bug; optional attn-mass aux |
| C | Absolute skill still ≪ null on R2 | Need patch-acc ≫ chance / positive F1 skill |

### NOTE-20260806-02: Pe-free keys skipped the encoder — encode-then-PE fixes it

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-06 13:02:01 |
| **Topic** | Architecture root cause after STE recipe branch closed |

**Verdict.** `pointer_keys_pe_free: true` used ``Dense(MERT)`` (`patch_embed`) as keys — **before** any encoder layer — because post-encoder `memory` was PE-dominated when PE was applied *before* encoding. That avoided PE but threw away contextualization.

**Fix.** Encode on `patch_embed` **without** absolute PE, then add `enc_pos`. Pe-free keys = encoder output; `memory` = content + PE for positional decoder paths.

**Proof ([EXP-20260806-04](EXPERIMENT_LOG.md#exp-20260806-04-encode-then-pe--contextualized-pe-free-keys-beat-hard-short-probe)).**
- Unit: content ≠ raw `patch_embed`
- Tide gate **PASS** (timing **0.94**)
- R2 50-ep: val + offline timing **0.0069** vs hard short **0.005**; val pointer NLL **6.14** &lt; uniform

**Full R2 ([EXP-20260806-05](EXPERIMENT_LOG.md#exp-20260806-05-full-r2-encode-then-pe-beats-prior-hard-time-full-run)).** Best val **0.00945** / offline **0.0094** vs prior hard **0.0085 / 0.0086**; F1 **0.046** vs **0.021**. Fix confirmed at full scale. Still negative null skill.

**Open.** See [NOTE-20260806-03](#note-20260806-03-remaining-defect-inventory-after-encode-then-pe) — content-only ruled out; QK LN + metric/gate fixes landed.

### NOTE-20260806-01: Hard `λ_time` never trains the pointer; soft `E[patch]` is non-localizing; offline drops monotonic

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-06 10:35:59 |
| **Topic** | Root cause of “R2 never learns meaningful timing” after hard-time / wiring probes |

**Verdict.** Recipe probes (λ_residual, monotonic off, ramp/dropout) are the wrong lever. Three concrete defects explain the floor:

1. **Hard-argmax `λ_time` → `grad_pointer = 0`.** In `predicted_times_from_outputs`, `use_soft_expected=false` uses `tf.argmax`, which is non-differentiable. Isolating `λ_time=1`, `pointer_loss_weight=0`, `λ_residual=0`: hard → `grad_pointer=0.0` / `grad_residual=0.707`; soft → `grad_pointer=0.068` / same residual. STE (`soft + stop_gradient(hard−soft)`) restores soft grads while keeping hard forward loss. Documented earlier as a gap ([NOTE-20260805-01](#note-20260805-01-pointer-gate-pass-was-keys-only--the-decoder-never-read-the-audio) item 3) then contradicted by EXP-05’s hypothesis that hard time “backprops into the pointer.”

2. **Soft `E[patch]` MAE is non-localizing.** A bimodal `p` with `E[patch]=target` has soft abs-err **0** and `p(target)=0` (hard err = many patches). Soft R2 after the wiring fix kept train **and** val timing at ~**10⁻³** while tokens overfit ([EXP-20260805-03](EXPERIMENT_LOG.md#exp-20260805-03-fixed-stack-r2-content-pointer-still-at-timing-floor)) — consistent with minimizing soft seconds without peaking the pointer. STE alone reintroduces that soft gradient; it is necessary for “hard metric + differentiable time,” **not sufficient** as the sole localization loss.

3. **Offline teacher decode omits monotonic; in-train / ablation keep it.** `eval_ar_onset_offline.py` calls `decode_teacher_fed_times_numpy` without `target_patch_indices` / `monotonic`. Same hard-time R2 ckpt: in-train val **0.0085**, ablation matched **0.0071**, offline **0.00079** (~**11%** of ablation). Toy: constant argmax@0 → free mean abs err **0.67** s; teacher-forced mono → **0.24** s without any pointer learning. The train/offline “cliff” is mostly a **metric bug**. Ablation still shows real failure: `pointer_nll` **11.2** ≫ uniform **7.37**, `patch_wrong` **98.5%**, shuffle `query_cosine` ≈ **1.0**.

**Implication.** Do **not** run another tide-parity hyperparam probe next. Fix the objective + metric:

| Fix | Proof already in hand | Remaining proof |
| --- | -------------------- | --------------- |
| A. Localizing pointer loss (full/local CE primary; optional entropy / attention-mass aux). Keep hard decode for metrics. | Soft non-localizing toy; hard grad=0; val NLL worse than uniform | 50-ep R2: train **and** offline `patch_wrong` fall; val `pointer_nll` &lt; uniform |
| B. If retaining `λ_time` on seconds: STE or soft-for-loss + hard-for-metric; mask `time_loss` to correct-patch steps (or `stop_gradient` patch) so residual is not corrupted when patch is wrong | STE unit grad; residual_loss already ~0 while time_loss ~20 s on wrong patches | Short probe vs hard baseline |
| C. Offline teacher path mirrors train/ablation monotonic | Call-site + metric bridge 0.0085≈0.0071≫0.00079 | Re-score same ckpt offline with `monotonic=True` → ~ablation timing |
| D. Keep demanding shuffle-sensitive queries (architecture) | Ablation shuffle query cos ≈ 1 | Gate must keep failing until queries move |

**Follow-up ([EXP-20260806-01](EXPERIMENT_LOG.md#exp-20260806-01-ste--local-ce--offline-monotonic-fix)–[03](EXPERIMENT_LOG.md#exp-20260806-03-ste-without-correct-patch--grads-live-still-below-hard-ce)).** Fix **C landed and proved**: offline teacher on hard R2 **0.00079 → 0.0086**. STE variants (local CE **0.0037**, full CE+correct-patch **0.004**, full CE no-mask **0.0041** with live `time_loss` ~**21**) all **miss** hard short probe (**0.005**). Soft/`STE` seconds are not the multi-song lever. Next: architecture — shuffle-sensitive pointer queries.

**Defer.** `lambda_time_ramp_epochs`, `dropout_rate: 0`, R3+ — until a localizing objective beats hard-time in-train.

**Related:** [EXP-20260806-01](EXPERIMENT_LOG.md#exp-20260806-01-ste--local-ce--offline-monotonic-fix) · [EXP-20260805-03](EXPERIMENT_LOG.md#exp-20260805-03-fixed-stack-r2-content-pointer-still-at-timing-floor) · [EXP-20260805-05](EXPERIMENT_LOG.md#exp-20260805-05-hard-pointer-time-probe-raises-timing-10-but-still-at-floor) · [EXP-20260805-06](EXPERIMENT_LOG.md#exp-20260805-06-full-r2-hard-pointer-time--timing-rises-still-below-skill) · [NOTE-20260805-01](#note-20260805-01-pointer-gate-pass-was-keys-only--the-decoder-never-read-the-audio)

## Session 2026-08-05 — content-pointer decoder is audio-blind

### NOTE-20260805-06: Tide `lambda_residual: 30` does not beat lam5 hard-time R2

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-06 00:53:53 |
| **Topic** | Recipe probe after full hard-time R2 still at offline floor |

**Verdict.** Hard time + `lambda_residual: 30` on 50t/50v peaks in-train val timing **0.0065 @ ep 16** ([EXP-20260805-07](EXPERIMENT_LOG.md#exp-20260805-07-hard-time--tide-lambda_residual30--no-beat-over-lam5-r2)). That is ~**1.3×** the lam5 hard short probe (**0.005 @ ep 7**) but **below** the full lam5 hard R2 (**0.0085 @ ep 96**). Tide residual weight alone is not the missing multi-song ingredient.

**Next.** Other tide-vs-ladder diffs: `lambda_time_ramp_epochs`, `dropout_rate: 0`, incremental consistency — or offline eval on this ckpt to see whether the train/offline val gap persists.

### NOTE-20260805-05: Hard pointer time moves timing ~10× — soft time was starving the pointer

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-05 21:51:02 |
| **Topic** | Recipe probe after monotonic ruled out |

**Verdict.** `use_soft_pointer_time: false` on 50t/50v peaks val timing **0.005 @ ep 7** vs **0.00054** with soft time + no monotonic ([EXP-20260805-05](EXPERIMENT_LOG.md#exp-20260805-05-hard-pointer-time-probe-raises-timing-10-but-still-at-floor)). Still at the null floor, but the first axis that measurably moves the needle. Soft expected time likely decouples `lambda_time` from sparse pointer CE on multi-song charts.

**Next.** Full R2 with hard time, or hard time + tide `lambda_residual: 30`.

### NOTE-20260805-04: Monotonic pointer is not why R2 timing stays at zero

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-05 21:39:29 |
| **Topic** | First recipe probe after wiring fix |

**Verdict.** Offline teacher on 5 train songs with the fixed R2 ckpt: **1/1796** timing matches, **1793** patch wrong, F1 skill **−0.60** vs null ([EXP-20260805-04](EXPERIMENT_LOG.md#exp-20260805-04-r2-no-monotonic-probe-still-at-timing-floor)). Short retrain with `monotonic_pointer: false` peaks val timing **0.00054 @ ep 7** — same floor. Monotonic is ruled out; probe logs show `time_loss` ≫ pointer CE in nats but timing still does not move — investigate hard-argmax time vs soft, and tide λ_residual/dropout parity.

### NOTE-20260805-03: Fixed-stack R2 still has no timing signal — even on train

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-05 21:16:11 |
| **Topic** | Post-wiring R2 retrain vs tide |

**Verdict.** The decoder-audio package is tide-validated ([EXP-20260805-02](EXPERIMENT_LOG.md#exp-20260805-02-decoder-audio-fix--tide-content-pointer-passes-queryzeros-gate)) but R2 under the same recipe never leaves the timing floor ([EXP-20260805-03](EXPERIMENT_LOG.md#exp-20260805-03-fixed-stack-r2-content-pointer-still-at-timing-floor)): best val timing **0.0014 @ ep 4**, and **train timing also stays ~10⁻³** while tokens overfit to ~0.42. That differs from the pre-fix R2, where train timing climbed to ~0.42 via keys-only lookup.

**Implication.** Do not re-litigate mask polarity or “is the gate wrong?” for this failure. Ask why the pointer time/CE path does not train across 50 songs (recipe, capacity, monotonic+soft interaction, data). Commit the wiring/tests/docs first; then diagnose with train-split probes.

**Related:** [EXP-20260805-03](EXPERIMENT_LOG.md#exp-20260805-03-fixed-stack-r2-content-pointer-still-at-timing-floor)

### NOTE-20260805-02: Decoder-audio fixes land — zeros (not shuffle) is the query probe

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-05 20:18:58 |
| **Topic** | Shipping the three fixes from [NOTE-20260805-01](#note-20260805-01-pointer-gate-pass-was-keys-only--the-decoder-never-read-the-audio) and what “fixed” means |

**Verdict.** Tide content-pointer retrained with corrected masks, PE-free pointer/decoder cross-attn on `patch_embed`, monotonic pointer, soft time, and a gate that demands zeros query/token sensitivity now **PASSes** with matched timing **0.94** and zeros `query_cosine` **0.42** ([EXP-20260805-02](EXPERIMENT_LOG.md#exp-20260805-02-decoder-audio-fix--tide-content-pointer-passes-queryzeros-gate)). Pre-fix tide had query cos ≈ **1.0** under zeros too.

**Gotcha that almost fooled us.** First retrain still pointed `pointer_cross_attn` at post-encoder `memory`, which stays shuffle-invariant (cos **~0.99**) because PE dominates — so queries stayed fixed while pe-free **keys** flipped the pointer. Fix: cross-attn values/keys for the pointer (and a `patch_embed + Dense(memory)` mix for the decoder) must read the PE-free stream.

**Gate calibration.** Requiring shuffle `query_cosine` ≪ 1 rejects legitimate attention-pooled models (near-uniform / decoder-dominated attention is permutation-invariant). The keys-only bug fails **zeros**; the standing gate now keys decoder pass/fail off zeros token **or** zeros query, while shuffle still must collapse the **pointer**.

**Next.** R2 retrain with the fixed config — prior ladder content-pointer checkpoints are invalid for transfer claims.

**Related:** [EXP-20260805-02](EXPERIMENT_LOG.md#exp-20260805-02-decoder-audio-fix--tide-content-pointer-passes-queryzeros-gate) · [EXP-20260805-01](EXPERIMENT_LOG.md#exp-20260805-01-content-pointer-audio-signal-is-keys-only--decoder-is-audio-blind)

### NOTE-20260805-01: “Pointer gate PASS” was keys-only — the decoder never read the audio

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-05 19:49:17 |
| **Topic** | Why content-pointer R2 has zero val skill: architecture/wiring, not regularization |

**Verdict.** The content-pointer head can fail the audio ablation on **pointer scores** while the **decoder is completely audio-blind**. On the R2 ep-16 checkpoint, shuffling `mert_patches` leaves `pointer_query` / decoder / token logits at cosine ≈ **1.0**; only `pointer_key(memory)` moves. Swapping shuffled queries onto matched keys does not change patch accuracy; swapping shuffled keys onto matched queries collapses it. So train “grounding” is **chart-conditioned queries × audio keys**, not cross-attentional listening. Val cannot transfer that lookup. Numbers: [EXP-20260805-01](EXPERIMENT_LOG.md#exp-20260805-01-content-pointer-audio-signal-is-keys-only--decoder-is-audio-blind).

**Second defect.** `ArModelConfig.legacy_inverted_attention_masks` defaults to **`True`**. [`configs/ar/tide_overfit_content_pointer.json`](../../configs/ar/tide_overfit_content_pointer.json) never sets it false, so the tide content-pointer run that “proved” the head ([EXP-20260804-06](EXPERIMENT_LOG.md#exp-20260804-06-content-based-pointer-restores-audio-grounding-and-still-passes-the-tide-gate)) trained with **inverted** cross/self-attn masks (`valid_region_true_frac = 0`). Residual patch embeddings still reach `pointer_key`, which is why the pointer ablation could pass with a deaf decoder. R2 configs correctly set the flag false — and the decoder is *still* deaf — so mask polarity alone does not fix multi-song transfer; it does invalidate the tide proof as decoder grounding.

**Why prior notes misled.** [NOTE-20260804-04](#note-20260804-04-r2-content-pointer-fails-on-val-by-generalization-not-wiring--and-the-val-ablation-gate-lies-at-the-timing-floor) treated train pointer PASS as evidence the model reads audio. The standing gate’s token criterion already failed on that same train ablation (`same_token_as_matched` ≈ **0.996** under shuffle) and was under-weighted. Regularization ([NOTE-20260804-05](#note-20260804-05-no-es-120ep-confirms-val-timing-is-stuck-at-ep-16--not-an-early-stop-artifact)) is the wrong next lever.

**Coupled gaps (code inspection + same ablations).**
1. **PE still in “content” keys** — `pointer_key` projects post-`enc_pos` encoder memory, so absolute patch index remains in the key space; the content head is an incomplete fix for index-head blindness.
2. **Monotonic pointer never implemented** — [AR_ONSET_DESIGN.md](AR_ONSET_DESIGN.md) §7 specifies `patch_idx ≥ patch_idx_prev`; repo has no monotonic mask in train/decode (free `argmax` over all patches).
3. **Hard-argmax time loss** — with `use_soft_pointer_time: false`, `lambda_time` does not train the pointer (only residual); pointer learns from sparse CE alone.
4. Ruled out as root cause of this failure: val metric mismatch, wrong ES epoch, poisoned val MERT/`chart_index`, train/val loader fork.

**Next.**
1. Default `legacy_inverted_attention_masks` to **false** for new models; fix tide content-pointer config; re-verify tide with a **query/decoder** sensitivity gate.
2. Extend `audio_ablation_ar_onset.py --gate` so pointer PASS also requires `cos_query` (or token/`same_token`) to collapse under shuffle — keys-only collapse must not pass.
3. Force decoder audio + PE-free (or pre-`enc_pos`) pointer keys; add monotonic pointer mask per design; consider soft/local pointer loss.
4. Hygiene: ladder export via `_latest_best_checkpoint_path` over shared `callbacks/ar/ladder` can pick the wrong run’s `best.keras` — not the cause of EXP-07/08, but fix when touching export.

**Related:** [EXP-20260805-01](EXPERIMENT_LOG.md#exp-20260805-01-content-pointer-audio-signal-is-keys-only--decoder-is-audio-blind) · [EXP-20260804-06](EXPERIMENT_LOG.md#exp-20260804-06-content-based-pointer-restores-audio-grounding-and-still-passes-the-tide-gate) · [EXP-20260804-08](EXPERIMENT_LOG.md#exp-20260804-08-r2-content-pointer-val-transfer-diagnosis--generalization-not-wiring) · [NOTE-20260716-01](#note-20260716-01-ar-attention-mask-semantics-were-inverted)

## Session 2026-08-04 — what ladder scaling breaks

### NOTE-20260804-05: No-ES 120ep confirms val timing is stuck at ep 16 — not an early-stop artifact

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-04 23:00:00 |
| **Topic** | Ruling out early stopping as the cause of ep-16 checkpoint selection |

**Verdict.** Disabling early stopping and training content-pointer R2 to **120** epochs changed nothing on val: best `timing_match_teacher` remains **0.0022 @ ep 16**; offline val timing mean is **bit-identical** to the ES run ([EXP-20260804-09](EXPERIMENT_LOG.md#exp-20260804-09-no-es-120ep--val-timing-never-improves-after-ep-16)). Train timing climbs to **51%** by ep 120 while val falls to **0.15%**.

**Next.** ES patience and epoch budget are ruled out. Change the recipe: dropout, LR schedule, weight decay, or checkpoint on `val_aux_f1_hungarian` (timing metric peaks at noise floor).

### NOTE-20260804-04: R2 content-pointer fails on val by generalization, not wiring — and the val ablation gate lies at the timing floor

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-04 22:15:00 |
| **Topic** | Why tide-fixed pointer still has zero val skill; how to read the ablation gate on a broken checkpoint |

**Verdict.** The content pointer is **not** still audio-blind at multi-song scale. On **train** songs, corrupting `mert_patches` collapses teacher timing from **3.6%** to **0.08%** under shuffle ([EXP-20260804-08](EXPERIMENT_LOG.md#exp-20260804-08-r2-content-pointer-val-transfer-diagnosis--generalization-not-wiring)). On **val**, matched timing is already **0.10%**, so shuffle at **0.03%** fails the gate trivially — the model is broken, not blind.

**Train/val gap.** Offline per-song eval on the ep-**16** checkpoint: train timing mean **2.5%** (best song **11%**), val mean **0.2%** (best **0.7%**). Training log: val `timing_match_teacher` peaked @ ep **16** (**0.22%**) and never improved while train climbed to **42%** by ep **66**. ES restore is correct; there is no saved ep-**66** weight to compare.

**Implication.** Scheduled sampling and scale were **downstream** of a model that never transferred pointer learning to val. Next lever is **training dynamics** (early val peak, overfit, regularization) — not SS by default. Run train-split ablation (or per-song val probes) whenever val timing is near zero; do not treat val gate FAIL alone as proof of audio-blindness.

### NOTE-20260804-03: The pointer head is absolute-index classification, so the model never had to hear the audio

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-04 20:32:40 |
| **Topic** | Root cause behind the chance-floor result, and why every gate missed it |

**Verdict.** The AR onset model does not use the audio. Corrupting **only** `mert_patches` — leaving the decoder prefix and every target untouched — changes essentially nothing: R2 val F1 goes **0.1886 → 0.1885** with all features zeroed, and the argmax patch is unchanged on **99.96%** of onset steps. Numbers: [EXP-20260804-05](EXPERIMENT_LOG.md#exp-20260804-05-the-ar-pointer-never-reads-the-audio--the-head-is-absolute-index-classification-not-a-pointer).

**The bug.** `models.py:358` builds the pointer as

```python
pointer_logits = keras.layers.Dense(max_patches, name="pointer_logits")(decoder)
```

Logit *k* is a learned output unit standing for **absolute patch index k**. It is never scored against `memory[k]`. Three consequences follow directly:

- **Not content-addressed.** Nothing in the head's structure ties logit *k* to what patch *k* sounds like. Audio can only reach the decision indirectly, by cross-attention shifting the decoder state, and measurably it does not.
- **Cannot length-generalize.** Index 1523 means a different absolute time in every song. A 90-second song and a 200-second song share no output units in any meaningful way, so nothing transfers across songs of different length.
- **Wasteful and sparsely trained.** **1,443,750** parameters (`max_patches` 3750 × `d_model` 384), where each output unit only receives gradient when an onset happens to land at that exact index.

**Why every gate missed it.** A single-song overfit is fully determined by the teacher-forced prefix, so an audio-blind model can score a perfect 1.0. The tide champion — the **PASS** that gated the whole AR stack — scores an identical **0.9984** with the audio **reversed**, **shuffled**, or **swapped for another song**, and `patch_wrong` is **0.0000** in all of them including all-zero input. The overfit gate cannot distinguish a model that hears from one that does not, so it never did.

**How this closes the loop.** [NOTE-20260804-02](#note-20260804-02-the-ladder-was-climbing-a-chance-floor--scale-was-never-the-binding-problem) established that no rung beat an audio-blind baseline. This says why: the model *is* an audio-blind baseline. The two findings are the same fact measured from opposite ends, which is the strongest confirmation available without a retrain.

**Fix — landed 2026-08-04.** `model.pointer_head: content` computes `logits[k] = q(dec_state) · k(memory[k]) / √d` over encoder memory, still masked by `patch_mask`. Tide now scores **0.9921** on real audio and **0.18** under shuffled audio — the gate is no longer passable blind ([EXP-20260804-06](EXPERIMENT_LOG.md#exp-20260804-06-content-based-pointer-restores-audio-grounding-and-still-passes-the-tide-gate)). Head cost falls **1,443,750 → 295,680** params and stops scaling with `max_patches`. `pointer_head: index` still exists to rebuild old runs, and the inference builder detects the head from the loaded model rather than the config, so existing checkpoints keep working.

**Still to do.** Promote the corruption ablation to a standing gate in `scripts/`; ablate the **token** head, which has not been checked; and re-run a ladder rung to get the first AR number with real skill over its null.

**What this retires.** Every open AR item framed as data, termination, or regularization — EOS weighting, scheduled sampling, density variants, R4–R5, dropout/capacity tuning — was downstream of a model that ignores its input. None of them can be evaluated until the head is fixed.

### NOTE-20260804-02: The ladder was climbing a chance floor — scale was never the binding problem

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-04 20:05:45 |
| **Topic** | Why "more data does not help" was the wrong reading, and what to fix instead |

**Verdict.** Hungarian F1 @ 20 ms on dense charts has a chance floor of **0.225–0.336**, and **no AR rung has ever cleared it**. Every conclusion drawn from rung-to-rung F1 deltas — the plateau, the non-monotonicity, the density ranking, the EOS diagnosis, the choice of a "generation champion" — was drawn from noise above a floor nobody had measured. Full numbers: [EXP-20260804-03](EXPERIMENT_LOG.md#exp-20260804-03-every-ladder-rung-is-at-or-below-an-audio-blind-baseline--the-metric-not-the-data-is-what-broke).

**Why the floor is high.** The frozen val set averages **5.52** onsets/sec (mean inter-onset interval **181 ms**). A ±20 ms match window therefore covers ~22% of the timeline, so a predictor that emits the right *number* of onsets and ignores the audio entirely already scores ~0.23, and one that reuses the song's own inter-onset-interval distribution scores ~0.34.

**Model vs its own floor, at matched prediction count:**

| Variant | pred/GT | Reported F1 | Uniform | Metronome | IOI-shuffle | Verdict |
| ------- | ------- | ----------- | ------- | --------- | ----------- | ------- |
| Teacher, any rung | 1.00 | 0.178–0.227 | 0.225 | 0.275 | 0.336 | below all |
| R2 bare free-run | 0.36 | 0.132 | 0.128 | 0.154 | 0.182 | below all |
| R2+meter free-run | 0.82 | 0.234 | 0.208 | 0.250 | 0.295 | beats uniform only |
| R2+onset_density free-run | 0.90 | **0.263** | 0.217 | 0.261 | 0.313 | ties metronome |
| R3+density free-run | 0.16 | 0.034 | 0.072 | 0.079 | 0.084 | below all |
| R3 `min_onset_tokens=200` | 1.05 | 0.200 | 0.228 | 0.282 | 0.336 | below all |

**What the density work actually did.** Free-run F1 moves with `pred/GT` along the null curve and nowhere else. Conditioning taught the decoder *how many* onsets to emit, which is worth real F1 on a count-sensitive metric, and taught it nothing about *when*. [NOTE-20260804-01](#note-20260804-01-scale-up-fails-on-eos-termination-timing-is-recoverable-once-length-is-forced)'s "timing content after step 15 exists" reads the same way: forcing length past early EOS moved `pred/GT` from 0.02 to 1.05, and the resulting **0.200** is below the **0.239** floor at that count.

**Three independent confirmations that do not depend on the chance argument:**

1. Ordered `timing_match` (floor ≈ **0**, nulls 0.000–0.029) measures **0.0026** on val — the model is at the floor of the discriminative metric too.
2. Val `pointer_loss` is **15.6–18.6** nats where uniform guessing over ~810 patches costs **ln(810) ≈ 6.7**. The pointer is *confidently wrong* on held-out audio, not merely uninformed.
3. `n_patch_wrong` is **0.99–1.00** on all 50 val songs, with teacher-forced median timing error **1.1–73 s** against a 20 ms tolerance.

**The real failure is generalization, not scale.** At each run's best epoch, train/val Hungarian F1 is **0.746/0.227** (R2), **0.529/0.199** (R3), **0.736/0.227** (R2+density), **0.539/0.206** (R3+density); train token accuracy **0.98** vs val **0.37**; train `pointer_loss` **0.01–0.04** vs val **~16**. The model memorizes training songs and transfers nothing. Adding rows to a recipe with zero transfer cannot produce a trend, which is exactly what the ladder observed.

**Fixes landed this session:**

| Fix | What |
| --- | ---- |
| Floor is now measured in-harness | `stepcovnet.onset_null_baseline` — audio-blind baselines at matched prediction count + `skill_over_null`; wired into `eval_ar_onset_offline.py`, which now prints `Null F1 @ matched count` and `Skill over strongest null` for both teacher and free-run blocks, and emits `null_baseline` in the JSON |
| A low-floor metric exists on multi-song runs | `timing_match_teacher` was created only when `overfit_one_song` was true, so multi-song runs had **no** near-zero-floor metric to select on. Now always published; `checkpoint_metric: val_timing_match_teacher` already resolves |

**Action order:**

1. **Re-score, do not retrain.** Run the four existing checkpoints through the updated harness for skill-over-null and `timing_match`.
2. **Change selection.** Ladder configs move to `checkpoint_metric: val_timing_match_teacher`; `val_aux_f1_hungarian` never exceeded its own floor, so it was selecting on noise.
3. **Change the promotion rule.** A rung counts only if val skill over the strongest null is positive — beating the previous rung is not sufficient.
4. **Then attack generalization** (regularization, capacity, augmentation, held-out-song curriculum) — the 0.75/0.23 train/val split, not row count.
5. **Hold** R4–R5, EOS weighting, and further density variants.

**Related:** [EXP-20260804-03](EXPERIMENT_LOG.md#exp-20260804-03-every-ladder-rung-is-at-or-below-an-audio-blind-baseline--the-metric-not-the-data-is-what-broke) · [NOTE-20260804-01](#note-20260804-01-scale-up-fails-on-eos-termination-timing-is-recoverable-once-length-is-forced) · [AR_SCALING_LADDER.md](AR_SCALING_LADDER.md) · [ONSET_METRICS.md](ONSET_METRICS.md)

### NOTE-20260804-01: Scale-up fails on EOS termination; timing is recoverable once length is forced

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-04 12:25:23 |
| **Topic** | Why R3 (200t) does not climb over R2 on free-run, and what to fix next |

**Superseded by [NOTE-20260804-02](#note-20260804-02-the-ladder-was-climbing-a-chance-floor--scale-was-never-the-binding-problem).** Every F1 below sits at or under an audio-blind floor at its own prediction count, so the termination story reads a count effect as a timing effect. The length-force "recovery" (**0.200**) is below the **0.239** null at that count. The table stays for the record; do not act on it.

**Verdict.** The ladder is not failing because more data destroys timing skill. It fails because free-run **termination** collapses at 200t, and density conditioning that fixed R2 does not transfer.

**Proof (recomputed from logged decodes + existing 5-song probes):**

| Variant | Teacher F1 | Free-run F1 | pred/GT | Length signature |
| ------- | ---------- | ----------- | ------- | ---------------- |
| R2 bare | 0.227 | 0.132 | 0.356 | **252×50**, corr(pred,GT)=0 |
| R3 bare | 0.199 | 0.003 | 0.021 | **15×50**, corr=0 |
| R2+onset_density | 0.227 | **0.263** | 0.900 | 9 modes, corr=**0.78** |
| R3+onset_density | 0.206 | **0.034** | 0.159 | **15×21 + 19×15** (36/50 early), corr=**−0.42** |

Bare R3 length-control probe (`_tmp/ladder_debug/r3_probe*.json`, 5 songs matching bare stop@15):

| Control | Free-run F1 | Stop |
| ------- | ----------- | ---- |
| none | 0.0007 | 15×5 |
| `eos_logit_bias=+3` | 0.0007 | 15×5 |
| `min_onset_tokens=200` | **0.200** | 603×5 |

Forcing past early EOS recovers ~teacher-scale free-run on that subset. Content after step 15 is usable; the model just refuses to emit it.

**Secondary contributors (not the binding ceiling at current F1):**

- Multi-chart conflict rows: **4%** (R2) → **15.5%** (R3), spreads up to **659** steps — candidate poison for EOS, still open ([NOTE-20260803-01](#note-20260803-01-difficulty-is-unconditioned-and-unfiltered-but-it-is-not-what-caps-the-ladder)).
- `eos_token_weight_scale` under `token_class_weight: none` is still a no-op ([NOTE-20260724-01](#note-20260724-01-eos_token_weight_scale-is-a-no-op-under-token_class_weight-none)) — cannot down-weight EOS in CE today.
- Teacher F1 is also non-monotonic (R3 **0.199** &lt; R2 **0.227**), so scale-up is imperfect even under teacher forcing, but free-run is the gate that actually breaks usability.

**Action order:**

1. **P0 (no retrain):** full-val R3+onset_density decode with density-derived `min_onset_tokens` — extend the proven 5-song probe.
2. **P1:** make EOS scale work under `scheme=none`, retrain R3+onset_density with `eos_token_weight_scale &lt; 1`.
3. **P2:** one-chart-per-audio R3′ ablation to test conflict poisoning.
4. **Hold:** no R4; generation champion stays R2+onset_density (**0.263**).

**Related:** [EXP-20260804-01](EXPERIMENT_LOG.md#exp-20260804-01-r3--onset_density-lifts-teacher-but-free-run-still-collapses) · [EXP-20260804-02](EXPERIMENT_LOG.md#exp-20260804-02-r3-early-eos-is-the-scaling-failure--length-force-recovers-free-run) · [AR_SCALING_LADDER.md](AR_SCALING_LADDER.md)

## Session 2026-08-03 — ladder difficulty composition and the audio-only ceiling

### NOTE-20260803-01: Difficulty is unconditioned and unfiltered, but it is not what caps the ladder

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-08-03 01:31:44 |
| **Topic** | Which chart difficulties the `ladder_v1` manifests select, whether the mix is consistent across splits and rungs, and whether the model's lack of a difficulty input is blocking progress |

**The model has no difficulty input.** `ArOnsetTrainingModel._model_inputs` passes only `mert_patches`, `patch_mask`, `decoder_input_ids`, `decoder_mask`; `onset_ar/datasets.py` never mentions `difficulty` or `meter`. Sampling is over chart **rows**, with no difficulty filter, so the same audio can appear under several charts with different onset counts and one prediction is scored against all of them.

**Composition (audit of all four `ladder_v1` manifests):**

| Split | beginner | easy | medium | hard | challenge | edit | rows / songs |
| ----- | -------- | ---- | ------ | ---- | --------- | ---- | ------------ |
| Val (frozen, identical at every rung) | 28% | 4% | 2% | 8% | 56% | 2% | 50 / 39 |
| R1 train | 20% | — | — | — | 80% | — | 10 / 10 |
| R2 train | 16% | 4% | 2% | 2% | 76% | — | 50 / 49 |
| R3 train | 26% | 4% | 2% | 4% | 63% | 0.5% | 200 / 183 |
| R4 train | 27% | 5% | 4% | 4% | 60% | 0.3% | 300 / 270 |

**Protocol checks pass:** zero train/val **song** overlap at every rung (no leakage), train sets properly nested R1 ⊂ R2 ⊂ R3 ⊂ R4, and the val row set is byte-identical across all four manifests.

**Protocol gap:** rungs are **not** matched on difficulty mix — the challenge share falls 80% → 76% → 63% → 60% as the ladder climbs, so "train size is the only variable" is not strictly true. This cuts *against* the observed non-monotonicity rather than explaining it: R3's mix is closer to val's than R2's is, yet R3 scored **0.199** vs R2's **0.227** ([EXP-20260802-02](EXPERIMENT_LOG.md#exp-20260802-02-ladder-r3--200-train-rows-does-not-beat-r2-on-frozen-val)).

**Audio-only ceiling = 0.9574.** For each val song, take the single onset sequence that maximizes matches across that song's charts, then micro-average at 20 ms tolerance: **tp 35280 / fp 2982 / fn 159 → F1 0.9574**. Multi-chart ambiguity therefore costs at most ~4 F1 points, because charts of one song overlap heavily in time. Against a current **0.227** teacher / **0.132** free-run, difficulty ambiguity is **not** the binding constraint — it becomes one above ~0.9.

**Difficulty labels are partly wrong**, so "normalize by difficulty label" would launder bad metadata:

| Song | Charts (onsets) | Pairwise F1 @ 20 ms |
| ---- | --------------- | ------------------- |
| `see_the_lights.ogg` | challenge 624, medium 351, easy 198, beginner 85 | 0.24–0.70 — sane ladder |
| `idola.ogg` | challenge 880, beginner 138 | 0.27 |
| `started.mp3` | **beginner 735**, challenge 724, hard 524 | 0.81–0.98 |
| `act_000000.mp3` | challenge 979, **beginner 980** | 1.00 |

`started.mp3` lists its beginner slot at **meter 12**, equal to its challenge — the numeric `meter` corroborates the mislabeling, making it a more trustworthy signal than the difficulty string.

**Secondary effects worth remembering.** Val rows are unevenly weighted by audio: `see_the_lights` contributes 8% of the metric from one audio file (4 charts) while a single-chart song contributes 2%. Conflicting-target rows in **training** grow with rung size — 4% of rows at R2, 15% at R3, 18% at R4 — a candidate contributor to R3 < R2, though the high pairwise agreement above suggests the conflict is mild.

**Reading / options (no action taken):**

| Option | Effect |
| ------ | ------ |
| Deduplicate to one chart per song when rebuilding manifests | Removes ambiguity and the uneven audio weighting; costs 11 val rows; requires a fresh ladder (breaks comparability with R1–R3) |
| Condition on **measured onset density** (or numeric `meter`) via encoder input or BOS token | The substantive fix. Sidesteps unreliable labels, makes multi-chart data an asset (3–4× rows), gives difficulty control at generation time, and supplies the **length prior** the model currently lacks |
| Filter to one difficulty tier | Rejected — labels are unreliable, so this does not guarantee homogeneity |

Density conditioning is the option that also attacks the open free-run pathology: R2 emits exactly **252** onsets for all 50 val songs while R3 stops at **15** ([EXP-20260802-04](EXPERIMENT_LOG.md#exp-20260802-04-ladder-r2-vs-r3-offline-val-free-run-compare)). "How dense should this chart be" is the same missing information as difficulty.

**Related:** [AR_SCALING_LADDER.md](AR_SCALING_LADDER.md) § 3 · [EXP-20260802-04](EXPERIMENT_LOG.md#exp-20260802-04-ladder-r2-vs-r3-offline-val-free-run-compare) · [NOTE-20260724-02](#note-20260724-02-hypotheses-eliminated-for-multi-song-free-run-under-generation)

## Session 2026-07-25 — AR 50t/50v rebuild gap triage

### NOTE-20260725-01: The 50t/50v rebuild gap is val-side, not recipe or early stopping

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-07-25 22:35:29 |
| **Topic** | Why [EXP-20260724-04](EXPERIMENT_LOG.md#exp-20260724-04-ar-50t50v-local-rebuild--free-run-fails-in-the-opposite-direction) reached ~10× worse val Hungarian F1 than [EXP-20260724-01](EXPERIMENT_LOG.md#exp-20260724-01-ar-corrected-mask-50t50v-500-ep-scale-up) on the same config |

Desk analysis of committed artifacts only — no new runs. Three candidate explanations are removed or sharpened:

| Candidate | Verdict |
| --------- | ------- |
| Recipe drift when `smoke_50t_50v.json` was renamed to `scale_50t_50v.json` | **Eliminated** — `git show c282002 -- configs/ar/` shows the rename changed only `early_stopping_patience: 25` and the two output paths; every hyperparameter is identical |
| Early stopping truncated a run whose F1 was still climbing | **Insufficient** — val F1 was indeed still rising when ES fired at ep **131** (0.0012 @ ep10 → 0.0128 @ ep129), but the gap exists at **matched** epochs: ep **50** gives **0.0058** here vs **0.126** in the logged 50-ep run, with comparable `val_loss` (**24.8** vs **21.0**) |
| Training-side degradation (features, code, hardware affecting fit) | **Narrowed to the val side** — at ep 131 the rebuild has train `aux_f1_hungarian` **0.0499** / train `token_accuracy` **0.4691** against val `token_accuracy` **0.0925**. The logged run reported val token accuracy **0.43** at ep 65, i.e. roughly the rebuild's *train* level. The local model fits its train songs at a plausible rate and then fails to transfer at all |

**Reading:** val loss tracks the logged run while val F1 and val token accuracy do not, which is the signature of a val-split or feature problem rather than an optimization problem. Both the subset sample and the MERT features were regenerated locally (91 unique audio, `--device=cuda`), and the original subset index was overwritten, so neither is byte-comparable to the logged run.

**Cheapest discriminating test:** re-extract MERT for the tide song with the current local pipeline and diff numerically against the known-good features behind the champion overfit.

**Result — feature drift eliminated.** Run the same evening as [EXP-20260725-01](EXPERIMENT_LOG.md#exp-20260725-01-ladder-r0--mert-extraction-is-bit-identical-tide-champion-artifact-was-overwritten): the re-extracted tide features are **bit-for-bit identical** (`np.array_equal` True, max abs diff **0.0**), and a real checkpoint decodes at **98.9%** teacher with correct EOS placement. Local extraction is not the cause of the rebuild gap, so the remaining candidates are the val **subset** itself ([NOTE-20260725-02](#note-20260725-02-subset-sampling-gives-every-train-size-a-different-val-set)) and per-song val-split composition.

**Related:** [EXP-20260724-04](EXPERIMENT_LOG.md#exp-20260724-04-ar-50t50v-local-rebuild--free-run-fails-in-the-opposite-direction) · `logs/ar_scale_50t_50v_rebuild.log` · `callbacks/ar/scale_50t_50v_corrected_masks/`

### NOTE-20260725-02: Subset sampling gives every train size a different val set

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-07-25 22:35:29 |
| **Topic** | Whether a small-to-large scaling ladder can be trusted with the current subset builder |

**Discovery:** `training_index.build_training_index_subset` draws both splits from a single generator, train first:

```python
rng = random.Random(seed)
sampled = rng.sample(train_pool, train_rows) + rng.sample(val_pool, val_rows)
```

`rng.sample` consumes generator state proportional to the draw, so changing `train_rows` shifts the **val** draw as well. Reproduced against a 1755/186 pool with `train_rows` ∈ {10, 50, 200, 300} and identical `seed=42`, `val_rows=50`: four different val samples.

**Why it matters:** every AR scale-up rung logged so far was scored on a **different** held-out set. The apparent plateau across 10 / 50 / 200 rows (**0.11** / **0.126** / **0.120** val teacher F1) may be val-set variance rather than a data-scale ceiling, and cannot be read either way. It also compounds [NOTE-20260725-01](#note-20260725-01-the-50t50v-rebuild-gap-is-val-side-not-recipe-or-early-stopping): the rebuild's val songs were never the logged run's val songs.

**Second-order finding:** the source manifest is gitignored and has drifted — on disk **1755/186** rows, created 2026-07-03, against the **1745/197** recorded in [EXP-20260623-02](EXPERIMENT_LOG.md#exp-20260623-02-p8-trainval-manifest-on-full-final_data). A fixed seed cannot reproduce a subset whose source pool changed.

**Proposed fix (not yet applied):** independent generator per split plus shuffle-then-take, which both stabilizes val and makes train sets **nest** as the ladder climbs; record the source SHA-256 in the subset summary. Protocol and rungs: [AR_SCALING_LADDER.md](AR_SCALING_LADDER.md).

**Related:** [`src/stepcovnet/dataset_prep/training_index.py`](../../src/stepcovnet/dataset_prep/training_index.py) L619–620 · [`scripts/build_training_index_subset.py`](../../scripts/build_training_index_subset.py)

---

## Session 2026-07-24 — AR free-run length collapse diagnosis

### NOTE-20260724-01: `eos_token_weight_scale` is a no-op under `token_class_weight: none`

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-07-24 22:40:39 |
| **Topic** | EOS loss weighting while diagnosing multi-song free-run under-generation |

**Discovery:** `losses.build_token_class_weights_numpy` returns `None` immediately when `scheme == "none"`, **before** `eos_token_weight_scale` is applied. Every config that pairs `token_class_weight: none` with `eos_token_weight_scale != 1.0` therefore trains with **uniform** token CE, including the champion [`configs/ar/tide_overfit.json`](../../configs/ar/tide_overfit.json) (`0.2`) and its `v8` / `v9` variants.

**Correction to prior notes:** the recipe table in [NOTE-20260703-01](#note-20260703-01-class-weights-need-co-tuned-loss-recipe-deferred) lists `eos_token_weight_scale` **0.2** as a champion-v8 differentiator versus the historical gate-tide bundle. That row never took effect — v8 and the historical recipe both trained with unscaled EOS. The historical recipe used `inverse_freq`, so its EOS scale of `1.0` was applied but changed nothing either.

**Why it matters now:** [EXP-20260724-02](EXPERIMENT_LOG.md#exp-20260724-02-ar-corrected-mask-200t50v-train--offline-val-decode) shows multi-song free-run collapsing through early EOS (~**70** predictions/song vs ~**700** GT). Down-weighting EOS in the token CE is an obvious first training-side lever, and the config surface implies it is already available. It is not. Enabling it currently requires turning on full inverse-frequency class weighting, which [EXP-20260703-01](EXPERIMENT_LOG.md#exp-20260703-01-ar-tide-token-class-weight-ablation-champion-recipe) showed hurts free-run.

**Proposed fix (not yet applied):** apply the EOS scale for **any** scheme by returning a ones-vector with `EOS_ID` scaled when `scheme == "none"`, and simultaneously set `eos_token_weight_scale: 1.0` in every config that currently relies on the value being ignored, so past results stay reproducible. Touches a graduated champion config, so it needs an explicit decision.

**Related:** [`src/stepcovnet/onset_ar/losses.py`](../../src/stepcovnet/onset_ar/losses.py) · [EXP-20260724-03](EXPERIMENT_LOG.md#exp-20260724-03-ar-decode-length-control--eos-trace-diagnostics)

### NOTE-20260724-02: Hypotheses eliminated for multi-song free-run under-generation

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-07-24 22:40:39 |
| **Topic** | Source review of the AR decode/target path before retraining |

Reading `onset_ar/{datasets,targets,losses,inference,kv_decode}.py` against the [EXP-20260724-02](EXPERIMENT_LOG.md#exp-20260724-02-ar-corrected-mask-200t50v-train--offline-val-decode) failure removes three plausible causes:

| Hypothesis | Verdict |
| ---------- | ------- |
| Charts over `max_steps_per_chart` are truncated and teach `<EOS>` at arbitrary positions | **Eliminated** — `_filter_valid_ar_samples` **skips** charts that exceed the cap (`charts.chart_exceeds_step_cap`); no truncated sequence reaches training |
| Audio capped at `max_audio_seconds` while targets keep later onsets | **Eliminated** — `load_ar_sample` applies `event_targets.clip_times_to_duration(raw_times, duration_sec)` after truncation |
| `<EOS>` is over-represented in the token CE | **Eliminated as over-representation** — one `<EOS>` per ~700-token sequence; if anything it is rare |

**Remaining live hypothesis:** exposure bias. `scale_200t_50v.json` trains with `scheduled_sampling_max_p: 0.0`, so the decoder only ever conditions on ground-truth prefixes. With a `delta_bucketed` (relative) token scheme, free-run drift compounds, and `<EOS>` becomes the argmax once the prefix leaves the training manifold. Consistent with teacher F1 (**0.120**) transferring while free-run F1 (**0.036**) does not.

**Contrast measured on tide** ([EXP-20260724-03](EXPERIMENT_LOG.md#exp-20260724-03-ar-decode-length-control--eos-trace-diagnostics)): a well-fit single-song checkpoint holds EOS probability at ~**0.0017** mean across 635 steps and first crosses 0.5 at step **634** — the correct end. The new `eos_trace` block makes this directly comparable against a collapsing multi-song checkpoint.

---

## Session 2026-07-16 — AR training correctness and throughput

### NOTE-20260716-01: AR attention-mask semantics were inverted

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-07-16 01:15:49 |
| **Topic** | Keras `MultiHeadAttention` mask semantics during dynamic-padding work |

**Context:** Dynamic padding for [EXP-20260716-01](EXPERIMENT_LOG.md#exp-20260716-01-ar-validation-aggregation--dynamic-length-bucketing) removes most padded positions. The first dynamic run changed loss more than expected, prompting inspection of Keras 3.13.2 mask handling.

**Discovery:** Keras softmax **keeps** positions where `attention_mask=True` and zeros positions where it is false. The AR `PairwiseValidMask`, `CrossAttentionMask`, and `DecoderSelfAttentionMask` implemented the opposite contract: valid pairs were false and padded/future pairs true. Historical models therefore learned with attention directed at padding (while residual paths still carried inputs).

**Compatibility decision:**

- New smoke/scale-up models set `legacy_inverted_attention_masks: false` and use correct keep-valid masks.
- `ArModelConfig` defaults the compatibility flag to `true`, so existing JSON recipes retain their historical behavior unless explicitly migrated.
- Serialized historical mask layers omit `keep_valid`; its default remains `false`, preserving old checkpoint behavior when loaded.
- Dynamic padding is opt-in (`dataset.dynamic_padding: true`); historical configs remain fixed-padding by default.

**Implication:** Tide champion results remain valid as historical overfit measurements, but they do **not** demonstrate useful audio cross-attention. Do not silently compare a corrected-mask scale-up against champion training curves as if only padding changed. The corrected stack needs its own overfit and multi-song validation gates.

**Related:** [EXP-20260716-01](EXPERIMENT_LOG.md#exp-20260716-01-ar-validation-aggregation--dynamic-length-bucketing) · [`src/stepcovnet/onset_ar/models.py`](../../src/stepcovnet/onset_ar/models.py) · [`configs/ar/smoke.json`](../../configs/ar/smoke.json)

---

## Session 2026-07-03 — AR token class weights on champion recipe

### NOTE-20260703-01: Class weights need co-tuned loss recipe (deferred)

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-07-03 01:48:00                                                   |
| **Topic**     | `token_class_weight` on champion v8 vs historical gate-tide bundle      |

**Context:** [EXP-20260703-01](EXPERIMENT_LOG.md#exp-20260703-01-ar-tide-token-class-weight-ablation-champion-recipe) swapped `inverse_freq` / `inverse_sqrt_freq` onto the **v8 champion** stack (`lambda_residual=30`, `d_model=384`, …) only. Teacher timing reached **634/634**; free-run decode failed (**≤360/634**). Easy read: “class weights don’t work.”

**Nuance:** `inverse_freq` **did** fix majority-token collapse in the **older** gate-tide recipe ([NOTE-20260627-02](DISCUSSION_NOTES.md#note-20260627-02-gate-tide-overfit-resolution)) as part of a **bundle**, not in isolation:

| Parameter | Historical gate-tide (`v1` + `inverse_freq`) | Champion v8 (PASS) |
| --------- | ---------------------------------------------- | ------------------ |
| `token_class_weight` | `inverse_freq` | `none` |
| `lambda_residual` | **5.0** | **30.0** |
| `lambda_time_ramp_epochs` | **100** | **0** |
| `d_model` | 256 | 384 |
| `eos_token_weight_scale` | 1.0 | **0.2** |

High `lambda_residual` lets pointer+residual hit perfect **teacher** timing while token argmax stays weak — so class weights on the champion stack are **not a fair single-knob test**.

**Open follow-ups (later, not blocking scale-up):**

1. Re-run class weights with a **matched low-residual recipe** (e.g. `lambda_residual=5`, `lambda_time_ramp_epochs=100`, checkpoint on `val_gate_teacher`, judge `--ar_decode`).
2. **`inverse_sqrt_freq`** or **capped** inverse weights (less aggressive than `inverse_freq`).
3. **Manifest-derived** weights (multi-song freq) instead of single-batch tide histogram.
4. **Focal token CE** — mentioned in [NOTE-20260627-01](DISCUSSION_NOTES.md#note-20260627-01-gate-tide-overfit-plateau-and-open-hypotheses); not implemented.

**Decision (for now):** Champion [`configs/ar/tide_overfit.json`](../../configs/ar/tide_overfit.json) stays **`token_class_weight: none`**. Proceed to **`final-data-mert`** / **`gate-val-vs-dense`**. Revisit class weights only with a deliberate co-tuned recipe ablation.

**Related:** [`v9_inverse_freq.json`](../../configs/ar/versions/tide_overfit/v9_inverse_freq.json) · [`v9_inverse_sqrt_freq.json`](../../configs/ar/versions/tide_overfit/v9_inverse_sqrt_freq.json) · [AR_ONSET_DESIGN.md §11](AR_ONSET_DESIGN.md#11-decision-registry-locked-2026-06)

---

## Session 2026-07-01 — AR MERT input normalization A/B

### NOTE-20260701-01: AR tide overfit — reject per-song MERT z-score

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-07-01 01:00:00                                                   |
| **Topic**     | Raw vs dense-style `normalize_onset_spectrogram` on MERT before patching |

**Context:** Dense onset applies per-dimension z-score across time within each song (`datasets.normalize_onset_spectrogram`). AR tide gates used **raw** hidden states from `.mert.npy`. Question: would the same normalization speed tide perfect overfit (`val_overfit_gate` → 1.0)?

**Experiment:** [EXP-20260630-03](EXPERIMENT_LOG.md#exp-20260630-03-ar-tide-mert-normalization-ab). Matched scratch tide recipe (`d_model=384`, `lr=1e-4`, `lambda_residual=30`, 400 ep, seed 42); only `dataset.normalize_mert_features` toggled. **`lambda_incremental_consistency=0`** in both arms (RTX 3070 Ti OOM at 0.01 on epoch 2 — champion iter175 used 0.01; A/B isolates input norm only).

**Results** (`val_overfit_gate` = `min(val_token_accuracy, val_ordered_onset_match)`):

| Milestone | Raw MERT | Normalized MERT |
| --------- | -------- | ---------------- |
| ≥ 0.90 | ep 154 | ep 152 |
| ≥ 0.95 | ep 210 | ep 209 |
| ≥ 0.99 | ep 289 | ep 282 |
| ≥ 0.999 | ep **399** | **never** |
| ≥ 0.9999 (perfect) | ep **399** (gate **1.0**) | **never** (best **0.9984** @ ep 313) |

Normalized was marginally faster early but **plateaued below perfect**; raw reached gate **1.0** at epoch 399 (same ballpark as iter175 @ ~390 without norm).

**Decision:** AR **default = raw MERT** after hop-grid resample (`normalize_mert_features: false`). Do **not** adopt dense per-song z-score for AR training or decode unless a new ablation reopens it. Optional flag remains in `ArDatasetConfig` for experiments. Dense track keeps its own norm path — train/eval must stay consistent there ([NOTE-20260606-17](DISCUSSION_NOTES.md#note-20260606-17-multi-song-eval-missing-normalization)).

**Related:** `mert-input-norm` in [AR_ONSET_DESIGN.md §11](AR_ONSET_DESIGN.md#11-decision-registry-locked-2026-06)

---

## Session 2026-06-30 — AR free-run eval reference

### NOTE-20260630-01: AR free-run primary vs `target_times`

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-30 19:30:00                                                   |
| **Topic**     | Align free-run ordered gate with training labels                      |

**Context:** iter175 scratch teacher **634/634** and free-run **634/634 tokens**, but free-run ordered scored vs raw `gt_times` read **633/634** while teacher ordered (vs `target_times`) read **634/634**. At onset index 318 the model predicts the same time in teacher and free-run; residual is ~19 ms vs `target_times` and ~26 ms vs raw chart (~7 ms hop-quantization gap). Overnight decode sweeps could not beat 633/634 vs raw chart.

**Decision:** On tide overfit, **primary** ordered match for **both** teacher-fed and free-run uses **`target_times`** (training patch+residual decode). **Aux:** `chart_ordered_onset_match` vs raw `gt_times`, Hungarian `event_f1` vs chart. Implementation: `scripts/eval_ar_onset_offline.py`, `run_exp.py` pass gate.

**Related:** [ONSET_METRICS.md](ONSET_METRICS.md), [NOTE-20260628-03](#note-20260628-03-tide-overfit-primary-metric--ordered-onset-match)

---

## Session 2026-06-28 — Tide overfit free-run bar

### NOTE-20260628-02: Tide overfit free-run bar **1.0**

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-28 15:00:45                                                   |
| **Topic**     | `gate-ar-decode` / perfect-overfit pass criterion on tide             |

**Context:** EXP-20260628-02 run2 reached offline AR F1 **0.978** with exact tokens; prior docs used a **0.95** free-run threshold inherited from exposure-bias intuition, not single-chart overfit.

**Decision:** On tide (one chart, 634 onsets), **free-run autoregressive decode event F1 must be 1.0** — same bar as teacher-fed overfit. Partial match is unacceptable when the training set is a single example the model must memorize.

**Implication:** Run1 (**~0.954**) and run2 (**0.978**) remain **fail** on `gate-ar-decode` / perfect-overfit until offline `--ar_decode` hits **634/634** ordered matches @ 20 ms (see [NOTE-20260628-03](#note-20260628-03-tide-overfit-primary-metric-ordered-onset-match)). `gate-val-vs-dense` on multi-song val keeps a separate, lower scoreboard bar.

**Related:** [AR_ONSET_DESIGN.md §10.1](AR_ONSET_DESIGN.md#101-experiment-gates-in-order), [EXP-20260628-02](EXPERIMENT_LOG.md#exp-20260628-02-ar-tide-perfect-overfit-val_overfit_gate)

---

### NOTE-20260628-03: Tide overfit primary metric — ordered onset match

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-28 20:00:00                                                   |
| **Topic**     | Align tide overfit gate with per-step timing truth                     |

**Context:** Teacher Hungarian `event_f1` could read **1.0** while per-step timing was **633/634** @ 20 ms (residual error ~25 ms on one onset). That is not chart-perfect on a single-song overfit.

**Decision:** On tide overfit, **primary** metrics are **`ordered_onset_match`** / **`timing_match`** (teacher) and **`ar_decode_ordered_onset_match`** (free-run, two-pass): ordered pairs with `|pred[i] − ref[i]| ≤ 20 ms` where **`ref` = `target_times`** (training labels); rate = **`n_matched / max(n_pred, n_ref)`**. Pass only at **rate 1.0** (634/634 when counts match). Hungarian `event_f1` vs raw chart remains **aux**. `val_overfit_gate` = `min(val_token_accuracy, val_ordered_onset_match)`. Free-run reference clarified in [NOTE-20260630-01](DISCUSSION_NOTES.md#note-20260630-01-ar-free-run-primary-vs-target_times). Full spec: [ONSET_METRICS.md](ONSET_METRICS.md).

**Related:** `src/stepcovnet/timing_match.py`, `src/stepcovnet/onset_ar/trainers.py` (`ArOrderedOnsetMatchMetric`), `scripts/eval_ar_onset_offline.py`

---

## Session 2026-06-28 — AR `gate-ar-decode` v2

### NOTE-20260628-01: `gate-ar-decode` v2 infra (eager AR-val + KV cache)

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-28 05:15:00                                                   |
| **Topic**     | Free-running validation speed + scheduled-sampling decode training    |

**Context:** After `gate-tide-overfit` pass, the PASS checkpoint (informal alias **`gate_v5`** → `models_wsl/ar/gate_tide_overfit/`) free-runs fail early-EOS (~12/634 onsets). v2 recipe warm-starts that checkpoint, ramps scheduled sampling, checkpoints on `val_ar_decode_event_f1` ([EXP-20260628-01](EXPERIMENT_LOG.md#exp-20260628-01-ar-gate-ar-decode-v2-wsl-150ep-warm-start-gate_v5)).

**Infra fixes (2026-06-28):**

1. **`ArDecodeValidationCallback`** — AR decode moved out of compiled `test_step` (was frozen by `tf.function`; `every_n_epochs` never skipped). Callback runs eagerly in `on_epoch_end`, writes `val_ar_decode_*` into logs before `ModelCheckpoint`.
2. **KV-cache decode** — `kv_decode.ArOnsetKvDecoder` incremental self-attn; encoder once per sequence. Default in `inference.decode_autoregressive_with_stats_numpy`. Prefix loop kept as `use_kv_cache=False`.
3. **Parity** — KV vs prefix logits can differ slightly (Keras MHA seq_len=1 vs full); metrics comparable, traces not bit-identical. Tests: `tests/onset_ar/kv_decode_test.py`.

**Run 1 (pre-restart):** Best `val_ar_decode_event_f1` **~0.50**; full-chart decode from ep 7; teacher-fed F1 degraded under token-only SS. Log archived: `logs/ar_tide_overfit_gate_decode_v2_run1.log`.

**Related:** [AR_ONSET_DESIGN.md §10.6](AR_ONSET_DESIGN.md#106-gate-ar-decode-notes-2026-06-28), `configs/ar/decode/v2.json`

---

## Session 2026-06-27 — AR `gate-tide-overfit` pass

### NOTE-20260627-02: `gate-tide-overfit` resolution

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-27 19:53:03                                                   |
| **Topic**     | AR tide overfit — training recipe that reaches teacher-fed F1 ≈ 1.0   |

**Context:** After EXP-20260627-02 failure and fix chain (EXP-20260627-03), **`gate-tide-overfit` passed** (EXP-20260627-04) with `val_event_onset_f1` **1.0** on tide.

**Root cause (confirmed):**

1. **Token collapse** — unweighted CE + majority token 83 (**305/635**) → argmax accuracy stuck at **0.4803** after one step; fixed with **`token_class_weight: inverse_freq`** and **`dropout_rate: 0`**.
2. **Soft vs hard decode** — F1 and early `time_loss` used soft expected patch; fixed with **`use_soft_pointer_time: false`** (argmax).
3. **Missing residual gradient** — with `lambda_time=0`, only pointer CE trained patch index; F1 uses `patch × duration + residual`. At F1 **~0.83**, debug showed **`n_patch_wrong: 0`**, **`n_patch_ok_timing_wrong: 103`**. Fixed with **`lambda_residual: 5.0`** (MSE on `target_residual_sec`).
4. **λ_time phasing** — immediate `lambda_time=1.0` destabilized early training; **`lambda_time_ramp_epochs: 100`** (linear 0→1) allowed pointer to learn first.

**Locked tide config:** champion [`configs/ar/tide_overfit.json`](../../configs/ar/tide_overfit.json); history [`configs/ar/versions/tide_overfit/`](../../configs/ar/versions/tide_overfit/).

**Diagnostics:** `scripts/eval_ar_onset_offline.py` — per-onset patch vs residual error split.

**Next:** **`gate-ar-decode`** — scheduled sampling; free-running decode F1 **1.0** on tide (see [NOTE-20260628-02](DISCUSSION_NOTES.md#note-20260628-02-tide-overfit-free-run-bar-10)).

**Related:** [EXP-20260627-03](EXPERIMENT_LOG.md#exp-20260627-03-ar-tide-overfit-training-fixes-λ-ramp-ablation), [EXP-20260627-04](EXPERIMENT_LOG.md#exp-20260627-04-ar-gate-tide-overfit-pass-wsl-300ep), [NOTE-20260627-01](DISCUSSION_NOTES.md#note-20260627-01-gate-tide-overfit-plateau-and-open-hypotheses)

---

## Session 2026-06-27 — AR Phase 0+1 + `gate-tide-overfit` failure

### NOTE-20260627-01: `gate-tide-overfit` plateau and open hypotheses

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-27 18:46:29                                                   |
| **Topic**     | AR tide overfit — `val_token_accuracy` ~0.48, F1 ≪ 1.0              |

**Context:** Phase 0+1 landed in `onset_ar/` (EXP-20260627-01). First full WSL **`gate-tide-overfit`** run (300 ep, EXP-20260627-02) still fails pass criterion (teacher-fed event F1 ≈ 1.0). Dense tide overfit remains ~98% F1 (EXP-20260606-12) on the same song.

**Confirmed observations:**

- Tide decoder targets: **635** steps; token **83** appears **305** times → **305/635 ≈ 0.4803**, matching logged `val_token_accuracy` on most epochs.
- Token 83 encodes inter-onset delta **17 frames (170 ms)** — dominant spacing on tide (305/633 raw deltas).
- `val_token_loss` decreases while argmax accuracy stays at ~0.48 — consistent with a **fixed majority-class argmax**, not necessarily with learning per-step tokens.
- `val_pointer_loss` ~**6.46** vs uniform baseline log(1607) ≈ **7.38** — pointer head only weakly better than uniform.
- `val_event_onset_f1` peaked **~0.137** mid-training then fell to **0.0**; checkpoint metric is decoded event F1, not token accuracy.
- Epoch 1: train token acc **~0.02**, val **~0.48** — large train/eval gap; dropout 0.1 may contribute.
- **CPU 50-step probe (local, mask-fix code):** after **1** Adam step, train **and** eval accuracy both jump to **0.4803**; after 50 steps eval **0.52**, train **0.53**; argmax dominated by token **83** (544/635 steps). Collapse is not eval-only — happens immediately in both modes.
- Random-init argmax accuracy **~0.005** — plateau is post-training behavior, not a metric init bug.

**Fixes attempted (partial):**

- Trainer: `apply_training_seed`; F1 metric tensor reshape (`e1ad6b9`).
- Attention masks: Keras polarity (`True` = masked) + causal direction — **local uncommitted** change; 15-ep smoke showed moving F1 (~0.11) but full 300-ep run still failed gate.

**Open hypotheses (needs verification):**

- Token-head collapse to majority delta class; class-weighted / focal CE or phased training (`lambda_time=0` first).
- Loss balance: `lambda_time=1.0` with `time_loss` ~15–30 may dominate gradients vs token CE ~1.7.
- Metric/train mismatch: F1 from soft expected patch; pointer CE on hard patch index.
- Label or mask bugs beyond attention (EOS step, padding, teacher-forcing alignment) — not ruled out.
- Overfit hygiene: dropout off, LR, longer smoke before 300 ep.

**Implication:** Resolved in [NOTE-20260627-02](DISCUSSION_NOTES.md#note-20260627-02-gate-tide-overfit-resolution) / [EXP-20260627-04](EXPERIMENT_LOG.md#exp-20260627-04-ar-gate-tide-overfit-pass-wsl-300ep). Historical context only.

**Related:** [EXP-20260627-01](EXPERIMENT_LOG.md#exp-20260627-01-ar-phase-01-implementation--tide-verify), [EXP-20260627-02](EXPERIMENT_LOG.md#exp-20260627-02-ar-gate-tide-overfit-wsl-300ep-tide)

---

## Session 2026-06-14 — AR onset design locked

### NOTE-20260614-01: Autoregressive onset v1 stack and gates

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-14 18:00:00                                                   |
| **Topic**     | AR seq2seq onset formulation vs dense / K-query                       |

**Context:** Dense MERT val best **0.686** (EXP-20260610-03); K-query event plateau ~30% with oracle ~31% (EXP-20260606-11). Chart times are an ordered sparse list — AR avoids Hungarian assignment and may interface with future chart generation.

**Decisions locked (slug registry in [AR_ONSET_DESIGN.md §11](AR_ONSET_DESIGN.md#11-decision-registry)):**

- **Package:** `src/stepcovnet/onset_ar/` (not extending `onset_events/`)
- **Model:** patched frozen MERT (P=8) → encoder–decoder; **pointer+residual** alignment + **`delta_bucketed`** token LM
- **Eval:** primary event F1 **without** min-gap (`eval-min-gap`); checkpoint on **decoded** event F1 (`train-checkpoint`)
- **Training:** teacher forcing first; scheduled sampling ramp **after** `gate-tide-overfit` (`gate-ar-decode`)
- **Scoreboard:** keep dense baseline until `gate-val-vs-dense` (`dense-baseline`)

**Open:** `delta-buckets` vocab edges, `train-aux-time-loss` (λ_time), `ship-path` (F3).

**Implication:** Two parallel tracks — **Track A** full `final_data` dense baseline; **Track B** implement AR and run gates on tide → 10-song smoke → val vs dense.

**Related:** [DECISIONS_CHECKLIST.md § C](DECISIONS_CHECKLIST.md#c-core-model-middle) · [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) (AR track)

---

## Session 2026-06-24 — P8 complete + training manifest wiring

### NOTE-20260624-01: final_data ready for multi-song training

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-24 12:00:00                                                   |
| **Topic**     | P8 manifest + dense/event trainer hookup on `final_data`              |

**Context:** P8 (`422a985`) and manifest-as-pointer wiring (`95367e7`) landed; docs still routed agents to build index / blocked val on P8.

**Discovery:**

- `training_index.json`: **1010** / **110** songs, **1745** / **197** chart rows (`stratified_song_v1`, val_fraction 0.1)
- Dense + event trainers accept `--training_index_path`; 10-song CPU smoke **10/10** batches each track
- Event baseline caps raised to **2048** (`n_max_onsets`, `max_steps_per_chart`, `num_queries`) — required for Raputa (1164 steps)

**Implication:**

- **Current phase:** first full GPU dense train on `data/final_data/training_index.json`, then val eval + threshold sweep
- Legacy `data_dir=val_data_dir=data/final_data` remains but does not replace the P8 song split

**Related:** [EXP-20260623-02](EXPERIMENT_LOG.md#exp-20260623-02-p8-trainval-manifest-on-full-final_data), [EXP-20260624-01](EXPERIMENT_LOG.md#exp-20260624-01-10-song-dense-training-smoke-training_index_path), [DATASET_PREP_PIPELINE.md](DATASET_PREP_PIPELINE.md) §2

---

## Session 2026-06-22 — P9 smoke + doc sync

### NOTE-20260622-01: P9 loaders validated on full final_data

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-22 09:25:00                                                   |
| **Topic**     | P9 training loader smoke on local `data/final_data`                   |

**Context:** P9 committed (`5810ee8`); docs still described loaders as future work.

**Discovery:**

- `discover_training_rows` / `list_training_samples`: **1942** rows; 0 missing audio or `.chart.json`
- Bundle breakdown: ITL 246, Mizuki 1310, Vocaloid 386 chart rows; **822** with `chart_index > 0`
- Multi-chart indexing loads distinct step counts per index; TF onset dataset builds with GT when audio window covers chart offset (first ITL easy chart starts ~6.86s)

**Implication:**

- P9 **done**; ~~P8 is the remaining gate~~ **Update (2026-06-24):** P8 done — `training_index.json` + dense/event `--training_index_path` (EXP-20260623-02, EXP-20260624-01/02)
- Synced [DATASET_PREP_PIPELINE.md](DATASET_PREP_PIPELINE.md) §2/§10/§13/§16, [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), [project-layout.md](../agents/project-layout.md), [AGENTS.md](../../AGENTS.md), [README.md](../../README.md)

**Related:** [EXP-20260622-01](EXPERIMENT_LOG.md#exp-20260622-01-p9-final_data-loader-smoke), DATASET_PREP_PIPELINE §10

---

## Session 2026-06-14 — design doc field rationale convention

### NOTE-20260614-01: schema_version and per-field rationale in plan docs

| Field         | Value                                                                 |
| ------------- | --------------------------------------------------------------------- |
| **Timestamp** | 2026-06-14 18:01:36                                                   |
| **Topic**     | Document field decisions in plan docs, not only chat                  |

**Context:** User asked what `schema_version` is; clarified that loaders need a version contract and that each field's *why* should live in documentation.

**Discovery:**

- `schema_version` is an integer **contract tag** on JSON artifacts (chart, manifest, report) so loaders can branch or fail on unknown layouts; v2 planned for deferred stats (`steps_per_second`, `mine_times_sec`, §15.2/15.4).
- Explanations like this belong in the **plan doc** as field rationale tables, not only in conversation.

**Implication:**

- Added [DATASET_PREP_PIPELINE.md §6.3](DATASET_PREP_PIPELINE.md#63-schema-versions-and-field-rationale) (version changelog + field tables).
- New always-on rule [`.cursor/rules/design-doc-field-decisions.mdc`](../../.cursor/rules/design-doc-field-decisions.mdc); `research-notebook.mdc` and [docs/agents/research.md](../agents/research.md) updated.

**Related:** DATASET_PREP_PIPELINE §6.3, §14, §15; AGENTS.md rules table

---

## Session 2026-06-10 — architecture smoke suite

### NOTE-20260610-02: BiLSTM wins arch smoke; transformer OOM

| Field         | Value                                                                              |
| ------------- | ---------------------------------------------------------------------------------- |
| **Timestamp** | 2026-06-10 05:59:51                                                                |
| **Topic**     | Onset backbone comparison @ 10-train / 50-ep smoke budget                          |

**Context:** [EXP-20260610-01](EXPERIMENT_LOG.md#exp-20260610-01-arch-smoke-suite-manifest) — 9 configs via `run_arch_research_suite.py`, Gaussian + MERT, `post_hoc_event_f1_export`.

**Discovery:**

- **BiLSTM** (128 units, depth 2) leads: micro **0.677** @ thr=0.15 — +4.4 pp vs EXP-03 U-Net baseline (0.633 @ 40 ep) at comparable train size.
- **TCN** (4 blocks, dilations 1–8) is #2: **0.664** @ 0.25; scaling to 20-train only reaches **0.657** (underfits vs 10-train TCN on this budget).
- **U-Net** ablations cluster **0.646–0.656** — depth-1 wide best among variants; σ=0.5 peaks at thr=0.10 (0.655).
- **Transformer** (2 layers, 4 heads, 64 filters) **OOM** on epoch 1: attention softmax `[1,4,12714,12714]` ≈ 2.4 GiB — full-sequence self-attention incompatible with ~12.7k-frame songs on current GPU without chunking/local attention.

**Implication:** For dense onset @ MERT, prefer **BiLSTM or TCN** over U-Net tweaks at 10-train smoke scale. Transformer deferred until chunked attention or shorter sequences. Round-2 probes BiLSTM 20-train, TCN depth, binary vs Gaussian on BiLSTM.

**Open (updated EXP-20260610-02):** BiLSTM 20-train reaches **0.680** @ 50 ep — still −0.3 pp vs EXP-12 (0.683 @ 50-train/200ep). Gap likely needs **200 ep + 50 train**, not arch swap alone.

**Related:** EXP-20260610-01/02, `configs/research/arch/manifest_round2.json`, `OnsetModelConfig.onset_architecture`

### NOTE-20260610-03: Round-2 BiLSTM width wins; TCN depth rejected

| Field         | Value                                                                              |
| ------------- | ---------------------------------------------------------------------------------- |
| **Timestamp** | 2026-06-10 11:19:14                                                                |
| **Topic**     | BiLSTM hyperparameter follow-ups @ smoke budget                                    |

**Discovery:** `recurrent_units=256` → **0.680** @ 0.25 (best overall). Binary BiLSTM **0.674** — Gaussian still +0.6 pp on same backbone. `tcn_blocks=6` → **0.655**, below blocks=4 **0.664**.

**Implication:** Scale **BiLSTM 256u** to 50-train / 200ep; do not invest in deeper TCN or full-seq transformer without chunked attention.

**Related:** EXP-20260610-02

---

## Session 2026-06-10 — auto post-hoc event-F1 export

### NOTE-20260610-01: Auto post-hoc event-F1 export implemented

| Field         | Value                                                                              |
| ------------- | ---------------------------------------------------------------------------------- |
| **Timestamp** | 2026-06-10 01:20:52                                                                |
| **Topic**     | Wire post-hoc checkpoint+threshold event-F1 selection into the dense onset trainer |

**Context:** [NOTE-20260609-09](#note-20260609-09-frame-f1-checkpoint-mis-ranks-event-f1) and [NOTE-20260609-11](#note-20260609-11-50train-200ep-frame-export-mis-rank) showed the frame-F1 `ModelCheckpoint` monitor mis-ranks event F1: the exported peak-frame ckpt loses ~1–2 pp to a mid-train ckpt at the tuned POST threshold. Previously this required two manual scripts after every run (`sweep_val_onset_ckpts.py` + `sweep_val_threshold.py`).

**Discovery / change:** Implemented the sweep inside `run_train_from_config`, opt-in via `RunConfig.post_hoc_event_f1_export` (+ `post_hoc_event_f1_thresholds`, default 0.05–0.50 grid).

- `dense_overfit_eval.sweep_thresholds_dense_val_event_f1` predicts **once per val pair** and re-scores cached traces across all thresholds (cost ≈ one inference pass over val, not n_thresholds passes).
- `trainers._select_best_event_f1_checkpoint` loads every `VAL_ONSET_F1_SCORE-*.keras` callback, sweeps thresholds, and picks the (checkpoint, threshold) with max micro event F1.
- `trainers._export_best_event_f1_checkpoint` overwrites the exported `.keras` with that checkpoint and writes `event_f1_sweep.json` (best ckpt/threshold + per-checkpoint table) under `model_output_dir`.

**Implication:** When enabled, the exported model is the event-F1-optimal checkpoint rather than the frame-F1 peak, and the winning POST threshold is recorded for eval. Default is **off** (frame-F1 export unchanged), so fast iteration runs are unaffected. **No training run yet** — feature + tests only; needs a real run to confirm it reproduces the EXP-12 0.683 selection automatically.

**Related:** NOTE-20260609-09/11, EXP-20260609-11/12, `src/stepcovnet/trainers.py`, `src/stepcovnet/dense_overfit_eval.py`, `src/stepcovnet/config.py`; DECISIONS_CHECKLIST A1.

---

## Session 2026-06-09 — Gaussian 50-train 200ep eval

### NOTE-20260609-11: 50-train 200ep frame export mis-ranks event F1

| Field         | Value                                                             |
| ------------- | ----------------------------------------------------------------- |
| **Timestamp** | 2026-06-09 12:33:15                                               |
| **Topic**     | Frame-F1 checkpoint export vs post-hoc event-F1 on 50-train 200ep |

**Context:** EXP-20260609-12 completed 200/200 ep; canonical eval + threshold sweep + callback sweep.

**Discovery:** Exported frame-F1 peak ckpt (0.79480) reaches micro 0.674 @ POST thr=0.35 (ties EXP-07). Mid-train ckpt 0.77102 reaches 0.683 @ same threshold (+0.9 pp). Frame-F1 monitor again mis-ranks event-F1 weights.

**Implication:** Run post-hoc ckpt sweep at tuned POST thr before trusting exported weights.

**Related:** EXP-20260609-12, EXP-20260609-07, NOTE-20260609-09

---

## Index

| ID                                                                                              | Timestamp           | Topic                                                                   |
| ----------------------------------------------------------------------------------------------- | ------------------- | ----------------------------------------------------------------------- |
| [NOTE-20260610-01](#note-20260610-01-auto-post-hoc-event-f1-export-implemented)                 | 2026-06-10 01:20:52 | Auto post-hoc event-F1 checkpoint+threshold export wired into trainer   |
| [NOTE-20260609-11](#note-20260609-11-50train-200ep-frame-export-mis-rank)                       | 2026-06-09 12:33:15 | 50-train 200ep: frame peak export 0.674 vs ckpt 0.683 @ 0.35            |
| [NOTE-20260609-10](#note-20260609-10-final-weight-export-protocol)                              | 2026-06-09 09:46:42 | Final-epoch export via `callback_root_dir=""` — 100-train protocol      |
| [NOTE-20260609-09](#note-20260609-09-frame-f1-checkpoint-mis-ranks-event-f1)                    | 2026-06-09 09:45:12 | Mid-train frame ckpt **0.671** event F1 beats frame-F1 peak **0.654**   |
| [NOTE-20260609-08](#note-20260609-08-callback-export-not-final-weights)                         | 2026-06-09 09:09:04 | no-ES 200ep still **0.654** — `_write_model` exports best frame ckpt    |
| [NOTE-20260609-07](#note-20260609-07-200ep-does-not-fix-ep11-checkpoint)                        | 2026-06-09 05:01:34 | 200ep + patience 25 → identical **0.654**; frame-F1 ES blocks scale     |
| [NOTE-20260609-06](#note-20260609-06-gaussian-100train-underperforms-smaller-runs)              | 2026-06-09 04:04:23 | 100-train Gaussian 40ep **0.654** — below 50-train; need longer train   |
| [NOTE-20260609-05](#note-20260609-05-gaussian-50train-and-100train-rerun)                       | 2026-06-09 03:19:17 | 50-train **0.674** @ thr=0.35 — recommend 100-train Gaussian re-run     |
| [NOTE-20260609-04](#note-20260609-04-gaussian-scaling-breakthrough)                             | 2026-06-09 02:49:21 | Gaussian 20-train **0.667** @ thr=0.25 — beats 100-train 0.635          |
| [NOTE-20260609-03](#note-20260609-03-arch-large-small-data-collapse)                            | 2026-06-09 02:09:14 | 3.5M-param U-Net collapses on 10 songs — epoch-1 restore, F1≈flux       |
| [NOTE-20260609-02](#note-20260609-02-gaussian-vs-binary-10train-comparison)                     | 2026-06-09 01:48:26 | Gaussian 10-train @ tuned POST beats binary (+2.4 pp); ≈100-train scale |
| [NOTE-20260609-01](#note-20260609-01-per-checkpoint-threshold-sweep-protocol)                   | 2026-06-09 01:20:00 | Always sweep POST thr per checkpoint; 0.20 median for dense MERT        |
| [NOTE-20260608-03](#note-20260608-03-spectral-flux-baseline-ceiling)                            | 2026-06-09 00:56:51 | Librosa flux ~32% micro F1 — far below MERT dense @ tuned POST          |
| [NOTE-20260608-02](#note-20260608-02-100train-threshold-recalibration-breakthrough)             | 2026-06-08 00:44:14 | 100-train needs thr≈0.20 not 0.05 — +6.3 pp micro F1 (POST only)        |
| [NOTE-20260608-01](#note-20260608-01-disable-dense-val-event-f1-callback)                       | 2026-06-08 02:00:00 | Disable in-train event F1 callback for faster dense scaling             |
| [NOTE-20260607-06](#note-20260607-06-phase-2-100-train-scaling)                                 | 2026-06-07 20:01:00 | Phase 2: 100-train config + smoke + full run started                    |
| [NOTE-20260607-05](#note-20260607-05-dense-train-eval-metric-alignment)                         | 2026-06-07 12:25:00 | Dense train checkpoint on peak-pick event F1 @ config threshold         |
| [NOTE-20260607-04](#note-20260607-04-phase-1-canonical-dense-eval)                              | 2026-06-07 11:17:32 | Phase 1: uncapped GT + `eval_dense_onset.py`; dual-threshold reporting  |
| [NOTE-20260607-03](#note-20260607-03-val-wide-threshold-sweep-test-time-threshold-ood-bottom-3) | 2026-06-07 09:57:48 | Full val threshold sweep, test-time threshold options, OOD bottom 3     |
| [NOTE-20260607-02](#note-20260607-02-bad-val-threshold-sweep-and-feature-profiles)              | 2026-06-07 09:46:11 | EXP-21 worst val songs: threshold sweep + MERT/pred profile comparison  |
| [NOTE-20260607-01](#note-20260607-01-onset-detection-literature-and-pipeline-options)           | 2026-06-07 05:15:00 | MIR onset literature vs StepCOVNet; viable pipeline changes             |
| [NOTE-20260606-17](#note-20260606-17-multi-song-eval-missing-normalization)                     | 2026-06-06 17:17:55 | Per-pair dense eval skipped feature normalization                       |
| [NOTE-20260606-16](#note-20260606-16-dense-seed-before-model-init)                              | 2026-06-06 16:54:25 | Root cause of dense tide train instability                              |
| [NOTE-20260606-15](#note-20260606-15-timestamp-format-system-clock-at-write)                    | 2026-06-06 16:37:35 | Full timestamps from system clock; no approximate suffixes              |
| [NOTE-20260606-14](#note-20260606-14-uniform-grid-oracle-matches-f1-plateau)                    | 2026-06-06 17:20:00 | Grid oracle ~31%; bisection closes bug hunt                             |
| [NOTE-20260606-13](#note-20260606-13-conv1d-zero-f1--confidence-collapse-from-ordered-training) | 2026-06-06 14:12:41 | Ordered train collapsed all confidences → 0 F1 on conv1d                |
| [NOTE-20260606-12](#note-20260606-12-hungarian-l1-training-loss-implemented)                    | 2026-06-06 14:10:00 | Training loss uses Hungarian L1 assignment                              |
| [NOTE-20260606-11](#note-20260606-11-hungarian-matching-and-clustered-predictions)              | 2026-06-06 11:12:00 | Clustering many preds on one onset vs spread GT                         |
| [NOTE-20260606-10](#note-20260606-10-pipeline-pre-model-post-and-metrics)                       | 2026-06-06 11:00:00 | Pipeline framing → [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) |
| [NOTE-20260606-09](#note-20260606-09-research-notebook-experiments-plus-discussion)             | 2026-06-06 10:30:00 | Notebook covers experiments _and_ discussion                            |
| [NOTE-20260606-08](#note-20260606-08-raw-audio-vs-mel-two-separate-difficulties)                | 2026-06-06 09:21:00 | Input representation vs output/loss are separate problems               |
| [NOTE-20260606-07](#note-20260606-07-num_queries-vs-n_max_onsets)                               | 2026-06-06 09:18:00 | `num_queries` vs chart length; K=634 not magic                          |
| [NOTE-20260606-06](#note-20260606-06-overfit-shortcuts-gt-refs-and-frozen-deltas)               | 2026-06-06 09:15:00 | GT query refs + frozen deltas are pipeline checks, not production       |
| [NOTE-20260606-05](#note-20260606-05-count-from-times-not-a-separate-head)                      | 2026-06-06 09:12:00 | Count should come from times + confidence, not its own head             |
| [NOTE-20260606-04](#note-20260606-04-gap-and-cluster-charts-break-index-alignment)              | 2026-06-06 09:09:00 | Strict index alignment fails on gap/cluster charts                      |
| [NOTE-20260606-03](#note-20260606-03-seq2seq-goal-vs-detr-style-k-slots)                        | 2026-06-06 09:06:00 | Product goal is seq2seq; implementation uses K query slots              |
| [NOTE-20260606-02](#note-20260606-02-train-ordered-vs-eval-hungarian)                           | 2026-06-06 09:03:00 | Training uses ordered assignment; eval uses Hungarian                   |
| [NOTE-20260606-01](#note-20260606-01-how-event-eval-works)                                      | 2026-06-06 09:00:00 | Event eval: padding, K slots, Hungarian, TP/FP/FN                       |

---

## Session 2026-06-09 — autonomous onset research (continued)

### NOTE-20260609-10: Final-weight export protocol

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 09:46:42 |

**Topic:** How to eval epoch-200 weights for 100-train Gaussian

**Context:** `_write_model` copies best `VAL_ONSET_F1_SCORE-*.keras` when `callback_root_dir` is set ([NOTE-20260609-08](DISCUSSION_NOTES.md#note-20260609-08-callback-export-not-final-weights)). Post-hoc sweep already recovered **0.671** (EXP-11); late-epoch weights untested.

**Discovery:** Set `"callback_root_dir": ""` in run config — `_build_callbacks` returns empty list; `_write_model` saves in-memory final-epoch weights to `model_output_dir`. Smoke config: `configs/research/gaussian_10train_3ep_final_weights.json` (10 songs, 3 ep, no callbacks). Compare against sibling run with callbacks on same seed.

**Implication:** Run `gaussian_100train_3ep_final_weights` (or clone 100-train with `callback_root_dir=""` + low epoch) when GPU free; eval with `eval_dense_onset.py` + threshold sweep. Alternative: keep callbacks and rank via `scripts/sweep_val_onset_ckpts.py`.

**Related:** `src/stepcovnet/trainers.py` `_write_model`, EXP-20260609-11, EXP-20260609-12

---

### NOTE-20260609-09: Frame-F1 checkpoint mis-ranks event F1

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 09:45:12 |

**Topic:** Post-hoc sweep recovers +1.7 pp on 100-train Gaussian

**Context:** [EXP-20260609-11](EXPERIMENT_LOG.md#exp-20260609-11-gaussian-100train-callback-sweep) — nine `VAL_ONSET_F1_SCORE` checkpoints from 200ep no-ES run.

**Discovery:** Exported peak-frame ckpt (`0.78830`) → **0.654** @ 0.25. Mid-training ckpt (`0.75754`) → **0.671** @ thr=0.30. Higher frame F1 does not imply higher event F1 after POST threshold tuning.

**Implication:** Always sweep POST threshold per checkpoint; consider event-F1-based checkpoint selection or post-hoc callback ranking. 100-train Gaussian ceiling ~**0.671** — still below 50-train **0.674**.

**Related:** EXP-20260609-10/11, NOTE-20260609-08, NOTE-20260609-01

---

### NOTE-20260609-08: Callback export, not final weights

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 09:09:04 |

**Topic:** `early_stopping_patience=0` still yields ep11-equivalent eval

**Context:** [EXP-20260609-10](EXPERIMENT_LOG.md#exp-20260609-10-gaussian-100train-200ep-no-es) — full 200-epoch train, no early stopping.

**Discovery:** Eval micro F1 **0.654** @ thr=0.25 bit-identical to EXP-08/09. `trainers._write_model` loads best `VAL_ONSET_F1_SCORE-*.keras` from `callback_root_dir` (peak **0.788** @ ~ep11), ignoring final-epoch weights.

**Implication:** To test late-epoch 100-train Gaussian: set `callback_root_dir=""` for final-weight export, or sweep all saved callback checkpoints with `eval_dense_onset.py`. Session best remains 50-train **0.674**.

**Related:** EXP-20260609-08/09/10, `src/stepcovnet/trainers.py` `_write_model`

---

### NOTE-20260609-07: 200ep does not fix ep11 checkpoint

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 05:01:34 |

**Topic:** Longer training cap blocked by frame-F1 early stopping

**Context:** [EXP-20260609-09](EXPERIMENT_LOG.md#exp-20260609-09-gaussian-100train-200ep-early-stop-blocked) — 200 ep, patience 25 vs 40ep/patience 15 in EXP-08.

**Discovery:** Both runs early-stop and restore **epoch 11**; eval micro F1 **0.654** @ thr=0.25 is bit-identical. Session best remains 50-train **0.674**.

**Implication:** Epoch cap is not the bottleneck — **checkpoint metric** is. Next experiments: disable early stop for 100-train Gaussian, or checkpoint on swept event F1, or save top-N epoch weights for POST sweep.

**Related:** EXP-20260609-08/09, EXP-20260609-07

---

### NOTE-20260609-06: Gaussian 100-train underperforms smaller runs

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 04:04:23 |

**Topic:** 100-train Gaussian @ 40ep does not beat 50-train at POST-tuned eval

**Context:** [EXP-20260609-08](EXPERIMENT_LOG.md#exp-20260609-08-gaussian-100train-40ep-undertrained) — early stop ep26, best **ep11**.

**Discovery:** Gaussian @ optimal POST does not monotonically scale with train count under fixed 40ep / frame-F1 checkpoint:

| train | best thr | micro F1  |
| ----- | -------- | --------- |
| 20    | 0.25     | 0.667     |
| 50    | 0.35     | **0.674** |
| 100   | 0.25     | 0.654     |

100-train still beats binary 100-train **0.635** (+1.9 pp) but loses to mid-scale Gaussian runs.

**Implication:** Frame-F1 early stopping underfits at 100 songs; rerun with **200 ep** / higher patience before concluding Gaussian scaling fails. **50-train checkpoint remains session best** for deployment experiments.

**Related:** EXP-20260609-06/07/08, NOTE-20260609-05

---

### NOTE-20260609-05: Gaussian 50-train and 100-train re-run

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 03:19:17 |

**Topic:** 50-train smoke clears 0.67 bar; queue 100-train Gaussian

**Context:** [EXP-20260609-07](EXPERIMENT_LOG.md#exp-20260609-07-gaussian-50train-40ep-threshold-sweep) — early stop @ ep21 restored **epoch 6** weights.

**Discovery:** Gaussian scaling @ swept optimal POST:

| train      | best thr | micro F1 @ optimal | micro @ 0.05 |
| ---------- | -------- | ------------------ | ------------ |
| 20         | 0.25     | 0.667              | 0.642        |
| 50         | 0.35     | **0.674**          | 0.566        |
| 100 binary | 0.20     | 0.635              | 0.572        |

50-train edges 20-train slightly (+0.7 pp) but needs higher POST thr (0.35). Raw @ 0.05 regresses — checkpoint selection (ep6) may be suboptimal for event eval.

**Implication:** **Recommend full 100-train Gaussian** re-run (≥50 ep, sweep POST). Deprioritize binary 100-train as production baseline. Consider longer patience or event-F1 checkpoint for 50+ song runs.

**Related:** EXP-20260609-06/07, EXP-20260608-01

---

### NOTE-20260609-04: Gaussian scaling breakthrough

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 02:49:21 |

**Topic:** Gaussian targets scale better than binary with train size

**Context:** [EXP-20260609-06](EXPERIMENT_LOG.md#exp-20260609-06-gaussian-20train-40ep-threshold-sweep) vs 10-train and 100-train baselines.

**Discovery:** Gaussian train-size curve @ swept optimal POST:

| train songs  | best thr | micro F1  |
| ------------ | -------- | --------- |
| 10           | 0.25     | 0.633     |
| **20**       | 0.25     | **0.667** |
| 100 (binary) | 0.20     | 0.635     |

20-train Gaussian already beats 100-train binary-scale with 5× less data. Even @ fixed thr=0.05, 20-train hits **0.642**.

**Implication:** Promote Gaussian as default TRAIN target; run 50-train smoke next. Revisit whether 100-train binary checkpoint is obsolete for dense onset.

**Related:** EXP-20260609-03/06, EXP-20260608-01

---

### NOTE-20260609-03: arch_large small-data collapse

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 02:09:14 |

**Topic:** Large U-Net fails on 10-song dense onset

**Context:** [EXP-20260609-04](EXPERIMENT_LOG.md#exp-20260609-04-arch-large-10train-40ep-collapse) — 32 filters / depth 3 / dropout 0.1 vs baseline 16f/depth2 (229K params).

**Discovery:** After epoch 1, train frame `onset_f1_score` stayed at 0; early stopping @ ep16 restored **epoch 1** checkpoint. Event eval micro F1 **0.326** @ thr=0.10 — same ballpark as librosa flux (~0.32), −28 pp vs Gaussian.

**10-train comparison @ optimal POST:**

| Variant    | params | best thr | micro F1  |
| ---------- | ------ | -------- | --------- |
| Gaussian   | 230K   | 0.25     | **0.633** |
| Binary     | 230K   | 0.20     | 0.609     |
| arch_large | 3.5M   | 0.10     | 0.326     |

**Implication:** Capacity scaling without more data hurts; prefer Gaussian targets + modest U-Net. Do not scale arch before train-set size.

**Related:** EXP-20260609-01/03/04, EXP-20260608-03

---

### NOTE-20260609-02: Gaussian vs binary 10-train comparison

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 01:48:26 |

**Topic:** Target shape ablation at 10 songs with per-run optimal POST

**Context:** [EXP-20260609-01](EXPERIMENT_LOG.md#exp-20260609-01-binary-10train-40ep-threshold-sweep) vs [EXP-20260609-03](EXPERIMENT_LOG.md#exp-20260609-03-gaussian-10train-40ep-threshold-sweep).

**Discovery:** At each run's swept optimal threshold:

| Target   | best thr | micro F1 @ 0.05 | micro F1 @ optimal |
| -------- | -------- | --------------- | ------------------ |
| Binary   | 0.20     | 0.505           | **0.609**          |
| Gaussian | 0.25     | 0.586           | **0.633**          |

Gaussian wins +2.4 pp at matched protocol; approaches 100-train ceiling (0.635) with 10× less data.

**Implication:** Soft Gaussian targets may be a better TRAIN default for dense onset; arch_large run tests capacity separately.

**Related:** EXP-20260609-01, EXP-20260609-03, EXP-20260608-01

---

### NOTE-20260609-01: Per-checkpoint threshold sweep protocol

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 01:20:00 |

**Topic:** Always sweep POST confidence threshold per checkpoint

**Context:** Binary 10-train eval @ fixed 0.05 gave micro **0.505**; sweep → **0.609** @ 0.20 (same median as 100-train). 75-train @ 0.20 only **0.550** — confirms 100-train **0.635** is real scaling, not universal higher-threshold trick.

**Discovery:** Dense MERT checkpoints consistently peak near thr≈**0.20** on val (median per-song optimal). Fixed 0.05 systematically under-reports event F1 for larger train sets.

**Implication:** Report micro F1 at swept optimal thr alongside default 0.05. Gaussian vs binary comparison must use per-run optimal thr, not shared 0.05.

**Related:** [EXP-20260609-01](EXPERIMENT_LOG.md#exp-20260609-01-binary-10train-40ep-threshold-sweep), [EXP-20260609-02](EXPERIMENT_LOG.md#exp-20260609-02-75train-thr020-apples-to-apples), [EXP-20260608-01](EXPERIMENT_LOG.md#exp-20260608-01-100train-threshold-sweep-post-breakthrough)

---

### NOTE-20260608-03: Spectral-flux baseline ceiling

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-09 00:56:51 |

**Topic:** Librosa onset-strength baseline vs dense MERT

**Context:** Research direction #5 — classical spectral-flux upper bound on val subset.

**Discovery:** New `scripts/eval_spectral_flux_onset.py`; 5-song val pilot with threshold sweep peaks at micro **0.317** @ thr=0.05. Dense 100-train @ thr=0.20 is **0.635** on full val — ~2× absolute F1 gap. Flux is high-recall / low-precision (many spurious peaks on game audio).

**Implication:** MERT+U-Net value is not replaceable by off-the-shelf flux; tune POST on neural checkpoints instead. Full 40-song flux sweep optional for paper table.

**Related:** [EXP-20260608-03](EXPERIMENT_LOG.md#exp-20260608-03-spectral-flux-baseline-5-val-songs), NOTE-20260607-01

---

## Session 2026-06-08 — autonomous onset research

### NOTE-20260608-02: 100-train threshold recalibration breakthrough

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-08 00:44:14 |
| **Tags**      | post, metric, train |

**Context:** EXP-20260607-02 looked like a regression (micro **0.572** @ thr=0.05 vs 75-train **0.577**). User requested autonomous research on better onset approaches.

**Discovery:** Val-wide threshold sweep on the **same** 100-train checkpoint (`val_threshold_sweep.json`) shows optimal global thr=**0.20** → micro event F1 **0.6349** (+6.3 pp vs 0.05). Confirmed via `eval_dense_onset.py @ 0.20`. Oracle per-song thr ceiling micro **0.6457** (median thr 0.20). The 75-train-tuned thr=0.05 does **not** transfer — 100-train logits are better calibrated at higher confidence cutoffs.

**Implication:** Phase 2 scaling **did help**; we mis-reported due to fixed threshold from a different checkpoint. **Always re-sweep val threshold** after retrain or scale-up. Cheap POST win — no architecture change.

**Open:** Does thr=0.20 hold on held-out test? Score-percentile calibration vs fixed thr?

**Related:** [EXP-20260608-01](EXPERIMENT_LOG.md#exp-20260608-01-100train-threshold-sweep-post-breakthrough), NOTE-20260607-03, EXP-20260607-02

---

## Session 2026-06-08 — Disable dense val event F1 callback

### NOTE-20260608-01: Disable dense val event F1 callback

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-08 02:00:00 |

**Topic:** Comment out `DenseValEventF1Callback`; checkpoint on frame F1 again

**Context:** Phase 2 100-train with per-epoch peak-pick event F1 added ~30–45 s/epoch (~1.6× wall time) with no evidence of training failures; user wants faster scaling runs.

**Discovery:** `run_train_from_config` no longer inserts `DenseValEventF1Callback`; `ONSET_CHECKPOINT_MONITOR` reverted to **`val_onset_f1_score`**. Helper `_build_dense_val_event_f1_callback` and callback class remain for later re-enable. Report event F1 via `scripts/eval_dense_onset.py` post-hoc (EXP-21 pattern).

**Smoke A/B (100-train, 3 ep, same config):** With metric **970.9 s** total (ep3 **103 s**); without metric **827.3 s** (**−144 s**, **15%**); steady ep3 **69 s** vs **103 s** (**−34 s**, **33%**). No `val_dense_event_onset_f1` in no-metric log. Artifacts: `callbacks/dense_mert_v2_100train_smoke_nometric/`.

**Implication:** Scaling runs optimize frame F1 @ 0.5 during train; canonical micro event F1 @ ~0.05 is eval-only until callback cost is acceptable or optimized (e.g. every-N epochs). At ~69 s/ep steady, 200 epochs ≈ **3.8 h** vs ~**5.7 h** with callback.

**Related:** `trainers.py`, [NOTE-20260607-05](#note-20260607-05-dense-train-eval-metric-alignment), `scripts/eval_dense_onset.py`

---

## Session 2026-06-07 — Phase 2 100-train scaling

### NOTE-20260607-06: Phase 2 100-train scaling

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-07 20:01:00 |

**Topic:** Phase 2 val-scale run with aligned checkpoint metric

**Context:** Phase 1 established canonical eval ([EXP-20260607-01](EXPERIMENT_LOG.md#exp-20260607-01-phase-1-canonical-dense-val-eval)) and train/eval alignment ([NOTE-20260607-05](#note-20260607-05-dense-train-eval-metric-alignment)). Next scaling step before 144-train.

**Discovery:** Created `configs/dense_mert_v2_100train.json` (100 songs, same arch as 75-train). 3-epoch WSL smoke confirms `val_dense_event_onset_f1` in logs and checkpoint path; ep3 smoke val **0.506** (early-training; not comparable to final eval). Full 200-ep train launched with early stopping (patience 25).

**Implication:** Compare post-train `eval_dense_onset.py` micro F1 @ 0.05 against EXP-21 **0.577** bar. Success → 144-train with same config contract.

**Related:** [EXP-20260607-02](EXPERIMENT_LOG.md#exp-20260607-02-dense-mert-100-train-event-f1-checkpoint), `configs/dense_mert_v2_100train.json`

---

## Session 2026-06-07 — Dense train/eval metric alignment

### NOTE-20260607-05: Dense train/eval metric alignment

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-07 12:25:00 |

**Topic:** Checkpoint and early-stop on the same peak-pick event F1 as eval

**Context:** Phase 1 reported event F1 @ 0.05 but training still checkpointed on frame F1 @ 0.5.

**Discovery:** Added `RunConfig.confidence_threshold` (default **0.05**), `tolerance_sec`, `min_onset_distance_ms`, `early_stopping_patience` (default **25**). Training runs `DenseValEventF1Callback` each epoch (same peak-pick path as `eval_dense_onset.py`) and checkpoints/early-stops on **`val_dense_event_onset_f1`**. Frame `onset_f1_score` remains logged as a diagnostic only.

**Implication:** Phase 2 scaling runs optimize the metric we report. Set `early_stopping_patience=0` to disable early stop.

**Related:** `dense_overfit_eval.py`, `trainers.py`, [DECISIONS_CHECKLIST](DECISIONS_CHECKLIST.md) A1/A3/A6

---

## Session 2026-06-07 — Phase 1 canonical dense eval

### NOTE-20260607-04: Phase 1 canonical dense eval

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-07 11:17:32 |

**Topic:** Phase 1 eval plumbing — uncapped GT and canonical script

**Context:** Prior EXP-21 event eval capped charts at 1024 steps and used a manual `uncapped_gt_songs` workaround for five long val charts.

**Discovery:** `build_gt_batch` now loads full chart length; `scripts/eval_dense_onset.py` wraps `eval_dense_val_event_f1` for reproducible val reports. Re-run on EXP-21 checkpoint matches old @ thr=0.5 (micro **0.450**); @ thr=0.05 micro **0.577** aligns with global sweep.

**Implication:** Checkpoint on frame F1 (`val_onset_f1_score`); **report** dense track numbers at val-tuned threshold (~0.05). Safe to proceed to Phase 2 (100-train) without re-auditing GT caps.

**Related:** [EXP-20260607-01](EXPERIMENT_LOG.md#exp-20260607-01-phase-1-canonical-dense-val-eval), `scripts/eval_dense_onset.py`, [DECISIONS_CHECKLIST](DECISIONS_CHECKLIST.md) A3/A6

---

## Session 2026-06-07 — val-wide threshold sweep and OOD (EXP-21)

### NOTE-20260607-03: Val-wide threshold sweep, test-time threshold, OOD bottom 3

| Field         | Value                    |
| ------------- | ------------------------ |
| **Timestamp** | 2026-06-07 09:57:48      |
| **Tags**      | post, metric, model, val |

**Context:** User requested full 40-song val threshold sweep (global + per-song oracle), test-time threshold guidance, and OOD analysis for bottom 3 val songs (`1_2_fanclub`, `dna`, `hakurei_shrine…`). Script: `scripts/sweep_val_threshold.py` → `models_wsl/dense_mert_v2_75train_200ep/val_threshold_sweep.json`.

**Discovery:**

1. **Global sweep (same grid 0.05–0.6, peak-pick POST):** Optimum at **thr=0.05** (grid floor — F1 still rising at lowest point). Mean event F1 **0.565** vs **0.437 @ 0.5** (+12.8 pp); micro F1 **0.577** vs **0.450** (+12.7 pp). Thr 0.10 is nearly tied (micro 0.575). Default 0.5 leaves substantial recall on the table.

2. **Per-song oracle (upper bound):** Mean F1 **0.580**, micro F1 **0.591** — only **+1.4 pp** above global best @ 0.05. Most songs share one low global threshold; per-song tuning is a small incremental gain, not a silver bullet. Threshold distribution: median **0.05**, **21/40** songs best at 0.05, p75=0.15, max=0.45; none prefer ≥0.5.

3. **Test-time threshold without GT:** Per-song oracle is **not deployable** on test (requires GT F1). Practical options ranked:
   - **Global val-tuned threshold** — sweep on held-out val, apply fixed thr to all test songs. Cheapest; here thr≈0.05–0.10. Risk: val/test calibration drift.
   - **Validation-set grid search on proxy metric** — if a small labeled dev set exists, same sweep; otherwise use val micro-F1 curve.
   - **Score-distribution calibration** — set thr from predicted prob percentiles (e.g. peaks above song-level p95 of frame scores) so dense vs sparse charts self-scale. No GT per song; needs validation that percentile rule generalizes.
   - **Metadata-conditioned threshold** — regress optimal thr from BPM, duration, step density, or MERT stats learned on val. Requires labeled val pairs per song; generalizes only if metadata→calibration relationship holds OOD.
   - **Avoid:** tuning thr on test predictions matched to leaked GT; using train-set oracle thresholds per song ID (test IDs unseen).

4. **OOD verdict for bottom 3:** All three are **not in the 75-song train subset** (seed 42) — held-out val, so zero train exposure. **MERT features are not outliers:** |z| < 1.5 for raw mean/std and per-dim variance vs 75-train distribution. Metadata mildly atypical: fanclub/hakurei shorter duration (−0.84σ), lower step density (−0.75 to −1.03σ), fewer steps (−0.92 to −1.14σ); dna BPM 200 (+1.24σ) but otherwise normal. **Pred calibration is the failure mode:** `pred_prob_at_gt_frames_mean` ≈ 0.004–0.005 vs non-GT ≈ 0.024–0.052 — model fires on wrong frames (GT inversion from NOTE-02). Threshold sweep barely helps (oracle F1 0.058 / 0.113 / 0.115). Verdict: **coverage gap + model miscalibration**, not MERT/audio OOD.

**Implication:** Adopt **global thr≈0.05–0.10** as default POST for EXP-21 checkpoint (+13 pp micro F1, free). Per-song oracle ceiling ~59% micro — remaining gap needs MODEL/TRAIN (include similar val styles in train, Gaussian targets, or calibration-aware loss). Bottom 3 need train coverage or style-specific heads, not threshold or feature fixes.

**Open:** Does thr=0.05 over-predict on truly unseen test? Finer grid below 0.05? Would metadata-conditioned thr beat global 0.05 on a second val fold?

**Related:** [NOTE-20260607-02](#note-20260607-02-bad-val-threshold-sweep-and-feature-profiles), EXP-21, `val_threshold_sweep.json`, `investigate_bad_val.json`.

---

## Session 2026-06-07 — bad val case investigation (EXP-21)

### NOTE-20260607-02: Bad val threshold sweep and feature profiles

| Field         | Value                    |
| ------------- | ------------------------ |
| **Timestamp** | 2026-06-07 09:46:11      |
| **Tags**      | post, metric, model, pre |

**Context:** After EXP-21 eval (mean event F1 0.437 @ thr=0.5), user asked to investigate the 7 worst val songs via threshold sweep and MERT/audio feature comparison vs 5 best songs. Script: `scripts/investigate_bad_val_cases.py` → `models_wsl/dense_mert_v2_75train_200ep/investigate_bad_val.json`.

**Discovery:**

1. **Threshold 0.5 is too high globally.** Best songs peak at thr 0.10–0.20 (+8–16 pp F1). Worst songs also prefer lower thr, but gains are uneven:
   - _Recall-fixable:_ `intersect_thunderbolt` 0.146→0.447 @ 0.05; `strobo_nights_ddrkirbys_summer_night_mix` 0.274→0.527; `the_purpose_song` 0.153→0.349; `bridge_no_one_passes` 0.188→0.297.
   - _Not fixable by POST alone:_ `1_2_fanclub` 0.037→0.058; `dna` 0.044→0.113; `hakurei_shrine…` 0.097→0.115.

2. **Three failure archetypes** (feature profiles @ thr=0.5):
   - **GT inversion** (fanclub, dna, hakurei): `pred_prob_at_gt_frames_mean` ≈ 0.005 vs best mean 0.32; `pred_prob_at_non_gt_mean` same as best (~0.034). Model fires on wrong frames; peak count often near GT but `peak_matched_frac` 4–10%. Frame recall @ 0.5 ≈ 0.
   - **Under-firing / recall** (intersect, purpose, bridge): MERT stats normal; model under-detects dense charts (8+ Hz). `bridge_no_one_passes` has _higher_ prob at GT (0.071) than non-GT (0.038) — signal exists, peaks too sparse.
   - **Calibration mismatch** (strobo): strong GT alignment (`pred_prob_at_gt` 0.158 vs non-GT 0.018, frame recall 12%) but very few peaks @ 0.5; lower thr recovers to ~0.53 F1.

3. **MERT input is not the differentiator.** Raw/normalized feature mean/std, step density, and chart length are similar between worst and best groups. Failure is **model calibration / generalization**, not missing or misaligned MERT cache.

**Implication:** Per-song or global threshold tuning (POST) is low-cost and helps ~4/7 worst cases materially; bottom 3 need **MODEL/TRAIN** fixes (more train coverage of those styles, Gaussian targets, or fine-tuned MERT). Global micro recall 0.34 is partly POST (threshold) and partly MODEL (GT frames get low logits on hard songs). Next: val-wide threshold sweep for aggregate F1; listen to fanclub/dna/hakurei for chart/audio mismatch.

**Open:** Are fanclub/dna/hakurei out-of-distribution vs 75-song train? Does per-song threshold on full val beat a single global optimum?

**Related:** EXP-21 eval (`eval_val_event_f1.json`), [NOTE-20260607-01](#note-20260607-01-onset-detection-literature-and-pipeline-options), `scripts/investigate_bad_val_cases.py`.

---

## Session 2026-06-07 — onset detection literature

### NOTE-20260607-01: Onset detection literature and pipeline options

| Field         | Value                                       |
| ------------- | ------------------------------------------- |
| **Timestamp** | 2026-06-07 05:15:00                         |
| **Tags**      | pre, model, post, metric, train, literature |

**Context:** User asked how others solve long-audio onset detection and which pipeline stages could improve StepCOVNet beyond current dense MERT U-Net (~48% val F1 @ 50 train, EXP-20).

**Discovery:** Standard MIR pipelines are **frame activation → peak picking → event list**, not threshold-every-frame. SOTA on benchmarks (OnsetDB, MAESTRO) uses TCN/CNN on mel at 10 ms + madmom-style peak picking (F1 ~0.90+). SSL encoders (MERT, wav2vec) + task head + optional multi-task (onset+pitch) are recent. Alternatives to binary frame labels: Gaussian bumps, time-to-event (TTE/TSE) density models. Seq2seq Transformers output sparse onset tokens directly (piano transcription). Our dense path skips peak picking; event path uses K-slot set prediction (~30% plateau).

**Implication:** Highest ROI changes likely **POST** (peak pick + threshold sweep on frozen checkpoints) and **TRAIN targets** (Gaussian already in code, unused). Next tier: **MODEL** (TCN/Seq-U-Net, larger capacity, fine-tune MERT not frozen cache). Seq2seq is viable but larger refactor. Domain gap: game/EDM charts ≠ piano/percussion benchmarks — expect lower absolute F1; scaling train data already helps (EXP-19→20).

**Open:** Does madmom-style peak picking on dense MERT logits close recall gap without retrain? Fine-tune vs frozen MERT?

**Related:** [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md), EXP-19/20/21, [onset_output_targets_planning.md](../onset_output_targets_planning.md) § External literature

---

## Session 2026-06-06 — multi-song dense overfit

### NOTE-20260606-17: Multi-song eval missing normalization

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-06 17:17:55 |
| **Tags**      | metric, pre, dense  |

**Context:** EXP-20260606-17 3-song run initially reported ~4% mean event F1 while training val F1 ~99.9%.

**Discovery:** `eval_dense_event_f1` loads features through `create_dataset`, which always applies `normalize_onset_spectrogram`. `eval_dense_event_f1_for_pair` used raw `load_onset_features`. Models trained on normalized MERT inputs produce near-zero logits on raw features.

**Implication:** Multi-song **did** overfit all three charts (~99.9% event F1 after fix). Adding a few songs at 100 ep does not inherently collapse metrics at N=3. Fix in `dense_overfit_eval.py`.

**Related:** EXP-20260606-17, `scripts/run_dense_multi_song_overfit.py`

---

## Session 2026-06-06 — Training stability

### NOTE-20260606-16: Dense seed must precede model init

| Field         | Value                         |
| ------------- | ----------------------------- |
| **Timestamp** | 2026-06-06 16:54:25           |
| **Tags**      | train, reproducibility, dense |

**Context:** EXP-12 hit ~98% event F1 on tide; EXP-13/14 with same config + seed 42 stuck ~35%. User blocked further work until training is stable.

**Discovery:** `run_train_from_config` built the U-Net **before** `_fit_and_save_model` called `tf.random.set_seed(42)`. Weight initialization was unseeded — effectively a lottery each run. After `reproducibility.apply_training_seed()` before model build, two 100-epoch runs are bit-identical (~95% event F1, val_pr_auc 0.991).

**Implication:** EXP-13/14 rankings (MERT > mel) may still hold but MERT numbers were invalid. Re-run suite with fix. Always seed before model construction.

**Related:** EXP-15, EXP-13, EXP-14, `stepcovnet/reproducibility.py`, `scripts/check_dense_mert_reproducibility.py`

---

## Session 2026-06-06 — Documentation conventions

### NOTE-20260606-15: Timestamp format — system clock at write

| Field         | Value               |
| ------------- | ------------------- |
| **Timestamp** | 2026-06-06 16:37:35 |
| **Tags**      | meta, documentation |

**Context:** User asked that all research timestamps use full `YYYY-MM-DD HH:MM:SS` and that agents capture the machine clock when logging — not estimated or `(approx.)` suffixes.

**Discovery:** Prior rule allowed backfilled stagger times with `(approx.)`; many index rows and entries used that suffix.

**Implication:** `.cursor/rules/research-notebook.mdc`, skills, templates, and agent docs now require reading system time at write (shell `Get-Date` / `date`). Strip `(approx.)` from existing entries; new logs use live clock only.

**Related:** JRN-20260606-08, `research-session-workflow` skill

---

## Session 2026-06-06 — Formulation bisection (EXP-11)

### NOTE-20260606-14: Uniform grid oracle matches F1 plateau

| Field         | Value                        |
| ------------- | ---------------------------- |
| **Timestamp** | 2026-06-06 17:20:00          |
| **Tags**      | formulation, overfit, oracle |

**Context:** User asked whether tide ~30% F1 is a code bug before starting full val training.

**Discovery:**

- Baseline MERT checkpoint: **927/1024** slots conf ≥ 0.5 (mass over-firing), 233 TP, 200 Hungarian-L1 within tol.
- **Oracle:** only **195/634** GT onsets have a uniform-grid slot within 20 ms (~31%).
- Half-cheat A (GT refs + learn Δ): 32% F1 — anchoring helps slightly, not overfit.
- Half-cheat B (uniform + frozen Δ): 40% F1 but **159 TP, 0 FP** — confidence-only on fixed grid tops out at oracle-like recall.

**Implication:** Smoke gate failure is **formulation**, not wiring. Current K-query head cannot memorize tide without shortcuts. Next: dense MERT control on tide (EXP-20260606-12), then **AR seq2seq** prototype ([AR_ONSET_DESIGN.md](AR_ONSET_DESIGN.md), NOTE-20260614-01).

**Related:** EXP-11, `scripts/run_overfit_tide_bisection.py`, `diagnostics.oracle_uniform_grid_coverage`

---

## Session 2026-06-06 — Hungarian training loss and conv1d zero-F1 debug

### NOTE-20260606-13: Conv1d zero F1 — confidence collapse from ordered training

| Field         | Value                                                              |
| ------------- | ------------------------------------------------------------------ |
| **Timestamp** | 2026-06-06 14:12:41                                                |
| **Tags**      | failure-modes, overfit, debug                                      |
| **Related**   | EXP-20260606-07, EXP-20260606-08, `scripts/debug_onset_overfit.py` |

**Context:** EXP-20260606-07 conv1d reached 0 TP / 0 FP / 634 FN after 50 ep (F1 = 0), while EXP-20260606-02 raw conv1d reached ~28% F1 at ~100 ep.

**Discovery** (diagnostics on `models_wsl/overfit_tide/conv1d/onset_event_model.keras` before Hungarian retrain):

| Signal                            | Value                                   |
| --------------------------------- | --------------------------------------- |
| Max confidence                    | **0.00023** (all slots ≪ 0.5 threshold) |
| Ordered pairs within 20 ms        | **0 / 634**                             |
| Hungarian L1 pairs within 20 ms   | **162 / 634**                           |
| Hungarian eval pairs within 20 ms | **200 / 634**                           |

- Pred times span the song (~0.07–128 s); times are not stuck at one point.
- With **ordered** training, uniform grid slot _i_ → _i_-th sorted GT: **zero** pairs within tolerance → loss pushes **all** confidences toward 0.
- Eval then has nothing above threshold → 0 TP despite ~200 time-accurate Hungarian eval pairings.

**Implication:** Conv1d 0 F1 in EXP-07 is primarily a **train/eval + ordered-assignment** failure mode, not a crash or empty forward pass. Hungarian training should allow confidence to rise on the ~162–200 near matches. EXP-02’s ~28% F1 likely benefited from longer training and/or slightly different dynamics before the suite config.

**Open:** ~~After EXP-08 rerun, compare conv1d F1 to EXP-07.~~ EXP-08: conv1d ~27% F1 (was 0% in EXP-07); mel ~28%; MERT ~29% at 50 ep — still no overfit.

---

## Session 2026-06-06 — Formulation bisection (EXP-11)

---

### NOTE-20260606-12: Hungarian L1 training loss implemented

| Field         | Value                                           |
| ------------- | ----------------------------------------------- |
| **Timestamp** | 2026-06-06 14:10:00                             |
| **Tags**      | training, design-decision                       |
| **Related**   | `losses.py`, `matching.py`, EXP-20260606-08, A5 |

**Context:** EXP-20260606-07 smoke showed weak learning; leading hypothesis was ordered train vs Hungarian eval.

**Discovery:**

- `_l1_training_losses` now calls `matching.assign_onset_pairs_l1` (Hungarian on raw L1 cost, no tolerance gate on pairing).
- Confidence targets unchanged: within `tolerance_sec` → push conf toward 1; outside → toward 0; unmatched slots → 0.
- Eval still uses tolerance-gated Hungarian (`match_onsets_numpy`).

**Implication:** Training gradients follow nearest-slot pairing, aligned with eval semantics. Tide suite re-run at 50 ep compares to EXP-07.

---

---

## Session 2026-06-06 — Pipeline architecture (pre / model / post)

### NOTE-20260606-11: Hungarian matching and clustered predictions

| Field         | Value                                                                      |
| ------------- | -------------------------------------------------------------------------- |
| **Timestamp** | 2026-06-06 11:12:00                                                        |
| **Tags**      | evaluation, matching, failure-modes                                        |
| **Related**   | `matching.py`, `metrics.py`, `losses.py`, `inference.py`; NOTE-20260606-02 |

**Context:** User concern — if the model learns “onset-like” audio at one time, it might fire many query slots near that single time. Would Hungarian matching still yield a high score, or would missed onsets elsewhere force predictions to spread?

**Discovery — Hungarian is one-to-one:**

- Build pairwise costs `|pred_i − gt_j|`. Pairs within **20 ms** tolerance get low cost; outside get a huge penalty (`1e6`).
- Hungarian picks a **global assignment** that minimizes total cost, with **at most one pred per GT** and **at most one GT per pred**.
- After matching, **metrics** (`metrics.py`): matched + conf ≥ threshold → TP; unmatched pred + high conf → **FP**; unmatched GT → **FN**.

**Toy example — clustering fails F1:**

- GT: 100 onsets spread across the song (1 s, 2 s, …).
- Model: 50 slots at ~10.0 s (all high confidence), rest low.
- Hungarian: **one** pred matches the GT nearest 10 s → at most **1 TP**.
- Other 49 clustered preds: **unmatched** → if conf ≥ 0.5, **49 FP**.
- Other 99 GT onsets: no pred within 20 ms → **99 FN**.
- Recall ≈ 1/100, precision ≈ 1/50 → **F1 ≈ 0**. Clustering does **not** game the metric.

**What _would_ raise F1:** preds **spread** so many GT each get a unique partner within tolerance (and confidence on).

**Training vs eval:**

- **Eval** uses Hungarian with tolerance gate (`match_onsets_numpy`).
- **Training loss** uses Hungarian L1 without tolerance gate on assignment (`assign_onset_pairs_l1`); confidence still uses per-pair tolerance after matching.

**Post-processing gap:**

- `inference.predict_onsets` applies **min onset distance** (default 50 ms) after thresholding — collapses nearby preds for deployment.
- **Val / eval F1** today uses **raw K slots** — no min-gap. Extra clustered high-conf slots count as **FP** until post-processing is added to the metric path (or model learns to suppress duplicates).

**Implication:** Hungarian + F1 already penalizes “many preds, one place.” Remaining risks: duplicate preds below conf threshold; chart **clusters** still need distinct preds within tolerance.

**Open:** Add optional min-gap/NMS to metric pipeline for parity with inference? Diversity or repulsion loss on query times?

---

## Session 2026-06-06 — Hungarian training loss and conv1d zero-F1 debug

---

### NOTE-20260606-10: Pipeline — pre, model, post, and metrics

| Field         | Value                                                                                                                                                                            |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp** | 2026-06-06 11:00:00                                                                                                                                                              |
| **Tags**      | architecture, research-strategy                                                                                                                                                  |
| **Related**   | [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) (canonical); `audio.py`, `frontend.py`, `models.py`, `inference.py`, `metrics.py`, `losses.py`; planning § problem reframed |

**Context:** User’s mental model for the full onset system: audio → preprocessing → core model → raw outputs → postprocessing → final predictions → compare to GT for metrics and training feedback. Open research question: best preprocessing, best core model, best postprocessing — each swappable independently where possible.

**Discovery:** The unified pipeline (PRE → MODEL → POST → METRICS → training feedback), repo mapping, ablation axes, and mermaid/ASCII diagrams live in **[PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md)**. That doc is the north star for implementation, tests, and the paper methods section.

**Implication — research should isolate one stage at a time** (see architecture doc § Ablation matrix):

1. **PRE** — raw vs mel vs MERT on same event head + metrics.
2. **MODEL** — query slots vs dense vs seq2seq on same PRE where possible.
3. **POST** — threshold / min-gap sweeps on fixed checkpoints.
4. **METRICS / train** — matching and loss alignment with eval.

The “best model in the middle” only makes sense once PRE and POST+metric contract are fixed or explicitly co-varied in a grid.

**Open:** See [PIPELINE_ARCHITECTURE.md § Open design questions](PIPELINE_ARCHITECTURE.md#open-design-questions).

**Next:** Log each ablation as `EXP-…` with stage tag (`pre` / `model` / `post` / `metric` / `train`); update [PAPER_OUTLINE.md](PAPER_OUTLINE.md) when results land.

---

---

## Session 2026-06-06 — Research documentation

### NOTE-20260606-09: Research notebook — experiments plus discussion

| Field         | Value                                 |
| ------------- | ------------------------------------- |
| **Timestamp** | 2026-06-06 10:30:00                   |
| **Tags**      | meta, workflow                        |
| **Related**   | `.cursor/rules/research-notebook.mdc` |

**Context:** User wants documentation beyond formal experiments — tracking discussions and discoveries as we go, toward a future paper.

**Discovery:**

- **Experiment log** = reproducible runs (what we tried, numbers, accept/reject).
- **Discussion notes** (this file) = conversational insights, Q&A, design reasoning, open questions.
- **Planning doc** = stable synthesis; **paper outline** = promoted claims only.

**Implication:** Agent should prepend here after substantive threads, not only after GPU runs (newest entries first).

---

## Session 2026-06-06 — Pipeline architecture (pre / model / post)

---

## Session 2026-06-06 — Onset event model evaluation & design

### NOTE-20260606-08: Raw audio vs mel — two separate difficulties

| Field         | Value                                                                          |
| ------------- | ------------------------------------------------------------------------------ |
| **Timestamp** | 2026-06-06 09:21:00                                                            |
| **Tags**      | features, open-question                                                        |
| **Related**   | EXP-20260606-01, EXP-20260606-06, EXP-20260606-07, planning § raw audio vs mel |

**Context:** Whether raw-audio event onsets are “futile” compared to mel/MERT.

**Discovery:**

- **Difficulty (1):** input representation — raw Conv1D vs cached mel/MERT vs mel-in-graph.
- **Difficulty (2):** output formulation — dense frames vs K queries vs seq2seq; matching and loss.
- Tide ~28% F1 with learnable deltas is mostly a (2) story; dense MERT val F1 ~0.36 is (1)+(2) with an **easier dense target**.
- Raw is **harder**, not disproven; fair test is same event head + same metric, swap frontend only.

**Implication:** EXP-20260606-07 (ordered train) and EXP-20260606-08 (Hungarian train) show pre-processing helps; conv1d 0% F1 in EXP-07 was ordered-assignment collapse (NOTE-13), not raw-audio failure.

**Open:** Mel-in-graph vs cache-only — engineering vs learnability tradeoff.

---

## Session 2026-06-06 — Research documentation

---

### NOTE-20260606-07: `num_queries` vs `n_max_onsets`

| Field         | Value                                                      |
| ------------- | ---------------------------------------------------------- |
| **Timestamp** | 2026-06-06 09:18:00                                        |
| **Tags**      | architecture, config                                       |
| **Related**   | EXP-20260606-04, `configs/event/audio_baseline.json` |

**Context:** Whether K must equal tide’s 634 onsets for overfit to succeed.

**Discovery:**

- Need **K ≥ max onsets in batch**, not **K = N** per song.
- With GT refs + frozen deltas, K=1024 also reached F1=1.0; extra slots stayed quiet.
- Setting K=N for one song is a convenience, not a requirement for the metric pipeline.

**Implication:** Baseline config using 1024/1024 is fine; enforce `num_queries >= max_steps_per_chart`.

---

---

### NOTE-20260606-06: Overfit shortcuts (GT refs and frozen deltas)

| Field         | Value                                       |
| ------------- | ------------------------------------------- |
| **Timestamp** | 2026-06-06 09:15:00                         |
| **Tags**      | overfit, design-decision                    |
| **Related**   | EXP-20260606-03, `trainers.py`, `models.py` |

**Context:** What `overfit_one_song` mode with GT-aligned refs and frozen deltas is for.

**Discovery:**

- **`_query_ref_normalized_from_batch`:** initializes query time logits from sorted GT (overfit only).
- **`learn_time_delta=False`:** times are `sigmoid(ref)` only — model learns **confidence**, not timing from audio.
- Reaching F1 = 1.0 under this setup validates **loss + metrics + training loop**, not audio→timing.

**Implication:** Do not cite tide F1=1.0 as evidence the raw frontend works. Normal training uses uniform grid + learnable deltas.

---

---

### NOTE-20260606-05: Count from times, not a separate head

| Field         | Value                          |
| ------------- | ------------------------------ |
| **Timestamp** | 2026-06-06 09:12:00            |
| **Tags**      | design-decision, output-format |
| **Related**   | planning § problem reframed    |

**Context:** Whether to predict onset count separately from times.

**Discovery:**

- Ground truth count is `N = len(times)`; times are the primary object.
- Model should emit K slots; **count = number of slots with confidence above threshold** (after matching/dedup if needed).
- A separate count head adds redundancy and another failure mode.

**Implication:** Design reviews should treat confidence + time as the only outputs; count is derived at inference.

---

---

### NOTE-20260606-04: Gap and cluster charts break index alignment

| Field         | Value                          |
| ------------- | ------------------------------ |
| **Timestamp** | 2026-06-06 09:09:00            |
| **Tags**      | failure-modes, charts          |
| **Related**   | planning § gap/cluster example |

**Context:** Why strict slot-i → i-th-GT assignment is fragile for StepMania charts.

**Discovery:**

- Charts have **clusters** (many steps close together) and **gaps** (long silent spans).
- A uniform query grid spaced across the song does not align with “onset index” in time order when local density varies.
- Hungarian eval can still match by time, but **ordered training** forces wrong pairings when the grid doesn’t match GT density.

**Implication:** Prefer **time-based matching** for training, not index-based, for general charts. Tide is unusually regular on beats but still irregular in exact spacing.

---

---

### NOTE-20260606-03: Seq2seq goal vs DETR-style K slots

| Field         | Value                                               |
| ------------- | --------------------------------------------------- |
| **Timestamp** | 2026-06-06 09:06:00                                 |
| **Tags**      | architecture, product                               |
| **Related**   | planning § “Mental model: seq2seq vs what we built” |

**Context:** How the natural output (variable-length sorted times) relates to the current head.

**Discovery:**

- **Product framing:** audio → sorted list of onset times in seconds (variable N).
- **Implementation:** DETR-like — K learned queries each predict `(time, confidence)`; N inferred post-hoc from survivors above threshold.
- Alternative mental model: autoregressive seq2seq emitting one time per step until EOS — not what we built.

**Implication:** K must be ≥ max onsets per chart; matching strategy (ordered vs Hungarian) matters more for seq2seq-like correctness than for dense frames.

**Open:** Whether seq2seq is worth a parallel prototype vs improving query + matching.

---

---

### NOTE-20260606-02: Train ordered vs eval Hungarian

| Field         | Value                                         |
| ------------- | --------------------------------------------- |
| **Timestamp** | 2026-06-06 09:03:00                           |
| **Tags**      | training, evaluation, mismatch                |
| **Related**   | `losses.py`, EXP-20260606-02, EXP-20260606-03 |

**Context:** Why tide overfit with learnable deltas plateaued ~28% F1 despite partial learning.

**Discovery:**

- **Training loss** assigns query slot _i_ to the _i_-th sorted GT onset (ordered).
- **Eval** assigns queries to GT via **Hungarian** on times, then thresholds confidence.
- With a **uniform query time grid**, initial mean ordered L1 to GT was very large (~8.7 s) — slots start far from their ordered partners.
- High confidence on wrong slots hurts eval F1 even if some times move toward GT.

**Implication:** Train/eval mismatch **was** a major issue for conv1d (NOTE-20260606-13). Hungarian L1 training loss is now default (EXP-20260606-08).

**Open:** ~~Measure whether Hungarian training closes the gap on tide without GT refs.~~ Rerun logged in EXP-20260606-08.

---

---

### NOTE-20260606-01: How event eval works

| Field         | Value                                                          |
| ------------- | -------------------------------------------------------------- |
| **Timestamp** | 2026-06-06 09:00:00                                            |
| **Tags**      | evaluation, metrics                                            |
| **Related**   | `metrics.py`, `matching.py`, planning § evaluation walkthrough |

**Context:** Walkthrough of how validation/eval F1 is computed for the event onset model.

**Discovery:**

- Model outputs **K fixed query slots** `(time, confidence)`, not a variable-length list.
- GT is padded to `n_max_onsets`; mask marks real vs pad positions.
- **Hungarian matching** pairs predicted times to GT times (minimize total L1), then confidence thresholding yields TP/FP/FN.
- K can exceed GT count N — extra slots should stay low-confidence (FP if they fire above threshold).

**Implication:** Eval is set-matching in time, not “slot i must equal onset i.” Good for irregular spacing; training now uses Hungarian L1 assignment (see NOTE-20260606-12).

**Open:** ~~Should training use the same Hungarian matching as eval?~~ Resolved — Hungarian L1 in training (EXP-20260606-08).
