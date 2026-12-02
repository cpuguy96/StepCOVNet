# Discussion notes

**Hot index** (`< 15 KB`). Full notes live one per file in `docs/research/notes/NOTE-YYYYMMDD-NN.md`; complete history (159 notes) is in [notes/INDEX_ARCHIVE.md](notes/INDEX_ARCHIVE.md).

**Related:** [experiment log](EXPERIMENT_LOG.md) · [paper ledger](PAPER_LEDGER.md) · [paper outline](PAPER_OUTLINE.md) · [pipeline architecture](PIPELINE_ARCHITECTURE.md) · [AR onset design (archived)](archive/AR_ONSET_DESIGN.md) · [decisions checklist (archived)](archive/DECISIONS_CHECKLIST.md)

## Recent notes (20)

| ID | Timestamp | Topic |
| -- | --------- | ----- |
| [NOTE-20261202-01](notes/NOTE-20261202-01.md) | 2026-12-02 14:17:24 | **`KDv7` 15-Donor 7-Family Teacher Bundle Minted + `1.74×` L4 Caching Speedup:** **`loss=0.642999` (`-0.0204` vs `KDv6`), `ppl=1.902177`, `top1=0.749574` (`+0.77 pp`), `top2=0.931113`, `hold=0.730309` (`+1.69 pp`)** (`920c / 403,852` steps, Drive `allpad_kd_teacher_v7.tar`); `audio_radius` grouping + CUDA batching cuts L4 mint **`48.4m -> 27.8m`** (`mean_prob_diff=4.03e-6`) |
| [NOTE-20261201-14](notes/NOTE-20261201-14.md) | 2026-12-02 04:38:16 | **Final `158m` (`81` Runs) 7-Family Grand OOF (`K4-DDCL` `33.3%` #1 Family + `KDv7` Recipe):** **ALL-TIME Oracle (`0.442644 / 85.52%`), Stage-0 (`0.856793`, `+cal 0.854334`), Stage-1 (`0.852711 / 0.410385 J`), & `45v` Macro (`0.715249`)**, plus `act62` vs `act44` Stage-2 `197`-col richness finding (`PASS #1318`) |
| [NOTE-20261201-13](notes/NOTE-20261201-13.md) | 2026-12-02 03:23:28 | **Mid-Ext `146m` (`62` Active) 7-Family Grand OOF (`PR #28+30` + `PR #37` Causal GRU):** **ALL-TIME `0.842310` NLL / `2.3217` PPL / `69.07%` Top-1 / `69.40%` Macro / `0.5999` Hold / `49v 0.9049` / `45v 0.7575 (71.06%)`**, `k4_ddcl` `25.25%` + `k4_itgpt` `25.99%` SLSQP (`PASS #1301`) |
| [NOTE-20261201-12](notes/NOTE-20261201-12.md) | 2026-12-01 22:22:26 | **Wave-10/10b `106m` 6-Family OOF + PR #28 (`CandV4w`):** `k4_itgpt` jumps straight to #2 family (`14.93%` SLSQP / `18.54%` `hier6`); Stage-1 `0.860055` (`+cal 0.405779 Jump`), `candv4w+h=64` `0.853329` (`Jump 0.404523`); active-set dedup fix for Wave-11/12 `KDv6` |
| [NOTE-20261201-11](notes/NOTE-20261201-11.md) | 2026-12-01 19:33:57 | **Wave-9 `86m` 5-Family OOF + PR #28 (`CandV4w`) Shatters `0.852967` NLL (`49v 0.9151`, `45v 0.7688`) & `0.690123` Macro (`68.73%` Top-1):** `candv4w` + `h=64` lowers NLL across every head; `k4_gla` `14.4–15.1%` supersedes `gla_hybrid` (`0.0000`) |
| [NOTE-20261201-10](notes/NOTE-20261201-10.md) | 2026-12-01 17:18:07 | **Wave-6b `61m` 5-Family OOF + PR #20 (`hier5`) + PR #17 + PR #16 Crushes ALL-TIME `0.854718` NLL (`49v 0.9180`, `45v 0.7688`) & `68.53%` Top-1 (`0.6894` Macro, `0.4003` Jump):** All 5 families carry non-zero SLSQP weights (`ddcl .4805, itgpt .2144, ddc .1926, k4_gla .0845, gla .0280`), `oracle=0.5073 / 0.8284` |
| [NOTE-20261201-09](notes/NOTE-20261201-09.md) | 2026-12-01 15:17:08 | Wave-6a `48m` OOF (`PR #16 + #17 + #20`) Breaks `0.8601` NLL (`49v 0.9233`, `45v 0.7746`) & `68.41%` Top-1 (`0.6881` Macro, `0.0059` ECE) |
| [NOTE-20261201-08](notes/NOTE-20261201-08.md) | 2026-12-01 12:24:35 | Wave-5b `34m` PR #14b + PR #16 Breaks `0.8662` NLL (`49v 0.9289`) & `68.21%` Top-1 (`45v 0.7025`, `HGB ECE` Signal for PR #17) |
| [NOTE-20261201-07](notes/NOTE-20261201-07.md) | 2026-12-01 11:19:46 | Wave-5b `29`-Model 4-Family OOF + PR #16 Shatters `0.8673` NLL (`49v 0.9297`, `G1` `0.1733` wt) & Q1 Oracle Audit (`81.2%` Ora29) |
| [NOTE-20261201-06](notes/NOTE-20261201-06.md) | 2026-12-01 10:16:35 | Wave-5 `23`-Model PR #13 OOF Shatters `68.0%` / `70.0%` (`0.8725 / 2.3930 PPL / 0.6809`, `45v 0.7005`) & `lin_cal_prob_Tm` Finding |
| [NOTE-20261201-05](notes/NOTE-20261201-05.md) | 2026-12-01 09:56:00 | Wave-4 `19`-Model PR #13 OOF Shatters Sub-`2.40` PPL (`0.8751 / 2.3991 / 0.6793`, `45v 0.7914 / 0.6992`) |
| [NOTE-20261201-04](notes/NOTE-20261201-04.md) | 2026-12-01 09:07:00 | Wave-3 15-Model OOF Hits `0.8856 / 0.6750` (`0.6917` `45v`), Probe 11 (`0.7909` Oracle), & Wave-4 Records (`C9` `0.6714`, `I7` `0.9502`) |
| [NOTE-20261201-03](notes/NOTE-20261201-03.md) | 2026-12-01 07:01:00 | Wave-2 11-Model Grand Ensemble Breaks `0.890` NLL (`0.8883` / `0.6780` Macro, `0` FR Viol) & RSI Speedups PR #1–#2 on `master` |
| [NOTE-20261201-02](notes/NOTE-20261201-02.md) | 2026-12-01 04:24:00 | Wave-2 Synthesis — `D8` Shatters `0.9143 / 0.6663` Solo, `C6v3-KD` (`0.9371 / 0.6649`), `I5` (`−0.0576` NLL / `+2.08 pp`), Hybrid Meta-Router (`0.8968`), & Wave-3 Speed/EMA Upgrades |
| [NOTE-20261201-01](notes/NOTE-20261201-01.md) | 2026-12-01 01:46:00 | Wave 1 / 1.5 Synthesis — `C6` Scaling, `K4-TTA` (`−0.008` NLL) + Linear Meta-Router (`0.9212`), `7.3×` / `5.33×` Speedups, & `C6-MotifV3` Shattering `0.6611` `94v` / `0.6812` `45v` Solo |
| [NOTE-20261130-07](notes/NOTE-20261130-07.md) | 2026-11-30 23:57:00 | Post-Motif-v2 Stage-2 Error Audit (`Ora4 = 0.7541`, `77%` Non-Temp NLL Gap, Hold/Jump & Top-5 Collapse) & Ranked Next Experiments |
| [NOTE-20261130-06](notes/NOTE-20261130-06.md) | 2026-11-30 15:45:00 | 3-Family Motif-v2 Completion (`DDC-512u` `C5v2`, `3.65M`) Shatters `0.6610` `94v` / `0.6502` `PAD 49v` / `0.6760` `Fraxtil 45v` / `0.9318` Loss |
| [NOTE-20261130-05](notes/NOTE-20261130-05.md) | 2026-11-30 15:00:00 | R-Drop `DDCL-XL Motif v2` (`D7`, `0.6520` Solo) & Sub-`0.94` / `0.6596` Multi-Family Ensemble + Human-Calibrated 3-Model Free-Run |
| [NOTE-20261130-04](notes/NOTE-20261130-04.md) | 2026-11-30 12:00:00 | ITGPT-MERT Motif v2 (`+10.06 pp`), True Motif-Native 2-Family Synergy (`0.9445` Loss / `0.6573` `94v` / `0.6707` `Fraxtil 45v`), & Local Ext4 `mmap_mode="r"` `10×` I/O Speedup |
| [NOTE-20261130-03](notes/NOTE-20261130-03.md) | 2026-11-30 09:45:00 | Motif v2 Breaks Sub-`0.99` Loss Solo (`0.9863 / 0.6480` `94v`, `0.6608` `Fraxtil 45v`) & Per-Mirror Aux Caching Cuts DDCL Training `2.87×` |
