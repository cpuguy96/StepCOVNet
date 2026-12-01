# Discussion notes

**Hot index** (`< 15 KB`). Full notes live one per file in `docs/research/notes/NOTE-YYYYMMDD-NN.md`; complete history (140 notes) is in [notes/INDEX_ARCHIVE.md](notes/INDEX_ARCHIVE.md).

**Related:** [experiment log](EXPERIMENT_LOG.md) · [paper ledger](PAPER_LEDGER.md) · [paper outline](PAPER_OUTLINE.md) · [pipeline architecture](PIPELINE_ARCHITECTURE.md) · [AR onset design (archived)](archive/AR_ONSET_DESIGN.md) · [decisions checklist (archived)](archive/DECISIONS_CHECKLIST.md)

## Recent notes (20)

| ID | Timestamp | Topic |
| -- | --------- | ----- |
| [NOTE-20261130-06](notes/NOTE-20261130-06.md) | 2026-11-30 15:45:00 | 3-Family Motif-v2 Completion (`DDC-512u` `C5v2`, `3.65M`) Shatters `0.6610` `94v` / `0.6502` `PAD 49v` / `0.6760` `Fraxtil 45v` / `0.9318` Loss |
| [NOTE-20261130-05](notes/NOTE-20261130-05.md) | 2026-11-30 15:00:00 | R-Drop `DDCL-XL Motif v2` (`D7`, `0.6520` Solo) & Sub-`0.94` / `0.6596` Multi-Family Ensemble + Human-Calibrated 3-Model Free-Run |
| [NOTE-20261130-04](notes/NOTE-20261130-04.md) | 2026-11-30 12:00:00 | ITGPT-MERT Motif v2 (`+10.06 pp`), True Motif-Native 2-Family Synergy (`0.9445` Loss / `0.6573` `94v` / `0.6707` `Fraxtil 45v`), & Local Ext4 `mmap_mode="r"` `10×` I/O Speedup |
| [NOTE-20261130-03](notes/NOTE-20261130-03.md) | 2026-11-30 09:45:00 | Motif v2 Breaks Sub-`0.99` Loss Solo (`0.9863 / 0.6480` `94v`, `0.6608` `Fraxtil 45v`) & Per-Mirror Aux Caching Cuts DDCL Training `2.87×` |
| [NOTE-20261130-02](notes/NOTE-20261130-02.md) | 2026-11-30 02:01:04 | Why Motif v2 (Causal Prev-Aligned Top-K Reranking + Full Klein-4 Symmetry + Prev-2 Alignment) Is the Next High-Leverage Stage-2 Leap, Plus Sub-1.00 Cached Ensemble & `T=0.90` Free-Run Calibration |
| [NOTE-20261130-01](notes/NOTE-20261130-01.md) | 2026-11-30 01:36:47 | Causal Phrase-MERT Motif Retrieval + MERT-Native Accent Cues Shatter the Stage-2 Ceiling (`+7.64 pp` Top-1, `2×` JumpAcc, `0.6345` Single Model > `0.5760` 8-Model Ensemble) |
| [NOTE-20261129-08](notes/NOTE-20261129-08.md) | 2026-11-29 21:02:42 | Unweighted vs. `1.5×` Note-Kind Aux, Live `2.25×` Speedups, & Final Stage-2 All-PAD Ensemble Frontier |
| [NOTE-20261129-07](notes/NOTE-20261129-07.md) | 2026-11-29 19:22:24 | Fix #1 + Fix #2 Verification — `context_len=128` + Marginal Note-Kind Aux Lifts `HoldAcc` (`+1.37 pp`), `challenge` Hold (`+2.26 pp`), & `itl_online_2026` (`+0.40 pp`), Plus Stage-2 I/O Speedups |
| [NOTE-20261129-06](notes/NOTE-20261129-06.md) | 2026-11-29 17:00:00 | Real-World Joint All-PAD `94v` Error Audit — Why `itl_online_2026` (`40.2%` of errors) & `challenge` `0.26–1.01` beat-gap holds/jumps drive the remaining headroom |
| [NOTE-20261129-05](notes/NOTE-20261129-05.md) | 2026-11-29 16:13:00 | Real-World Joint All-PAD (`925t/94v`) beats Dataset-A specialization outright (`0.5714 / 0.5883`, `0` viol across all 94 charts); 3-Family Grand Ensemble hits `0.5750 / 0.5967` (`94v`), `0.5681` (`49v`), `0.5843` (`45v`); Native Colab `torch_tpu` speedups & HBM fixes |
| [NOTE-20261129-04](notes/NOTE-20261129-04.md) | 2026-11-29 11:13:00 | Pure 2-foot PAD-pack pretraining + `--init_weights` transfer shatters single-model Stage-2 Loss (`1.1578 / PPL 3.183`) & HoldAcc (`0.4205`); `DDC-256u` hits `1.2069` (2-seed); ensembles reach `0.5716 / 0.5925 / 1.1298` with `0` doublesteps |
| [NOTE-20261129-03](notes/NOTE-20261129-03.md) | 2026-11-29 10:08:00 | Wave-1/2 causal synthesis — `84.4%` parity gap, `rdrop + panel_aux` strict win (`+0.79 pp`), `attack_sustain + no_abs` breaks `0.5013` on `ITGPT`, and full `DDCL-MERT` hits `0.5615 / 0.5860` |
| [NOTE-20261129-02](notes/NOTE-20261129-02.md) | 2026-11-29 08:10:00 | Stage-2 StepCOVNet ablations shatter `HoldAcc > 0.40`, cure ITGPT's audio blindness (`+0.09 pp → −8.19 pp`), lift `DDCL-MERT` to `0.5607/0.5823` (`−13.33 pp` hold grounding), and eliminate `100%` of unconstrained free-run violations |
| [NOTE-20261129-01](notes/NOTE-20261129-01.md) | 2026-11-29 04:45:30 | Dataset A 3-way Stage-2 step selection recreation reveals **DDCL ConvLSTM** leads (`0.5538/0.5766`, `−8.79 pp` hold grounding) while reference-faithful **ITGPT** (`13.11M`) is audio-blind (`+0.09 pp` hold) and overfits on 81 songs |
| [NOTE-20261126-03](notes/NOTE-20261126-03.md) | 2026-11-26 07:19:40 | Mild binary label smoothing (`label_smoothing = 0.01`) breaks **0.7711** F1@0.5 / **0.7722** max-F1 / **+0.6904** ±20 ms skill on Dataset A (parallel Colab `L4` + `T4`) |
| [NOTE-20261126-02](notes/NOTE-20261126-02.md) | 2026-11-26 02:35:28 | Random bar-aligned beat-shift (`max_bar_shift = 15`) breaks song-start phrase alignment (**−1.42 pp**, `intro` **−13.7 pp**) — 13-ablation synthesis |
| [NOTE-20261126-01](notes/NOTE-20261126-01.md) | 2026-11-26 00:55:14 | Appending 100 Hz spectral flux/energy to MERT regresses **−0.78 pp** — pure MERT `2,6,10,16` wins cleanly |
| [NOTE-20261125-10](notes/NOTE-20261125-10.md) | 2026-11-25 23:01:26 | Static 2D MERT `layers 2,6,10,16` + EMA sets new Dataset A highs (**0.7680** F1@0.5 / **8,182** errors / **0.7709** `last` max-F1) — promoted |
| [NOTE-20261125-09](notes/NOTE-20261125-09.md) | 2026-11-25 20:19:51 | `AdamW` EMA (`0.995`) sets new Dataset A single-checkpoint record (**0.7679** F1 / **+0.6871** ±20 ms skill / `last` **0.7638**) — promoted |
| [NOTE-20261125-08](notes/NOTE-20261125-08.md) | 2026-11-25 18:30:05 | `gradient_accumulation_steps = 4` cuts optimizer updates 4× and under-trains recall (**−1.73 pp**) |
| [NOTE-20261125-07](notes/NOTE-20261125-07.md) | 2026-11-25 16:57:15 | Learnable 5-layer MERT mixer reveals `L10 > L6 > L16 > L2 > L0` and pushes `16th` F1 **+4.8 pp** (`0.680`) and `last` **+0.35 pp** (`0.7633`) |
| [NOTE-20261125-06](notes/NOTE-20261125-06.md) | 2026-11-25 14:27:33 | Per-beat `Conv1D` zero-padding acts as a downbeat anchor (`continuous_beat_conv = true` loses **−1.17 pp**) |
| [NOTE-20261125-05](notes/NOTE-20261125-05.md) | 2026-11-25 10:52:03 | Cyclic measure position (**−0.52 pp**) closes the 6-ablation pre-scaling sweep — locked recipe for full `final_data` |
| [NOTE-20261125-04](notes/NOTE-20261125-04.md) | 2026-11-25 08:20:14 | `grid_weight_24th = 2.0` overfits triplets (**−1.18 pp**), confirming representation > loss reweighting |
