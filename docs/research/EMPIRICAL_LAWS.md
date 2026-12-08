# Empirical Laws, Falsified Dead-Ends & Hardware Quirks

Compact, git-tracked living sheet of verified architectural laws, falsified hypotheses, and hardware/infra quirks across StepCOVNet research waves.

- **Ownership:** Maintained by the coordinator / lead session on `master` (never stored in gitignored `_tmp/`).
- **Usage:** Fresh swarm workers (`researcher`, `analyst`, `coder`, `lane-*`) and new sessions read this sheet before proposing or launching new experiments so institutional memory survives rotations, `workspace: "share"` worktrees, and context compactions.
- **Related:** [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) (authoritative run ledger) · [DISCUSSION_NOTES.md](DISCUSSION_NOTES.md) (detailed design notes) · [README.md](README.md).

## 1. Proven Architectural & Hyperparameter Laws

- **Stage-2 `polyloss_eps` split (critical):**
  - **DDCLs** (`ddcl_convlstm`, `k4_ddcl`, `k4_ddcl_attn2`) **must use `polyloss_eps = 0.0`**. (`polyloss_eps = 0.5` caused a `+92 bps` solo NLL regression on `k4_ddcl_attn2`, while `0.0` delivered `-104 bps` on MERT XXL and `-142 bps` on MERT 3072u.)
  - **Transformers / GLA / DeltaNet** (`k4_itgpt`, `k4_gla`, `k4_deltanet`) **must use `polyloss_eps = 0.5`**. (`0.0` on `k4_gla_cross4` ctx=512 lost `-49 bps` Top1 and `-1.51 pp` Jump vs `0.5`.)
- **Stage-2 context / batch scaling:**
  - `k4_itgpt` 512d 10L cross3 prefers `context_len = 256, batch_size = 24, polyloss_eps = 0.5` over `context_len = 512, batch_size = 8, polyloss_eps = 0.0` (`+64 bps` Top1).
  - `k4_gla` cross4 prefers `context_len = 512, polyloss_eps = 0.5, use_ema = true, history_dropout_max = 0.12`.
- **Stage-2 MetaStacker free-run transfer:**
  - Always train `scripts/train_selection_meta_stacker.py` with scheduled sampling and regularization (`--rollout_ss_prob 0.15 --rollout_chart_frac 0.25 --epochs 10 --weight_decay 5e-2 --dropout 0.40`). Pure teacher-forced training (`rollout_ss_prob = 0.0`) overfits to ep 12–14, flattens `alpha <= 0.95`, and degrades free-run `HoldF1` and `Style`.
- **Stage-2 decoding & Stage-1 hold prior:**
  - One-sided `hold_max` relaxation (`--selection_rate_control_bands cp0_hihold2`: `0.04/0.14/0.25/0.28/0.28`) recovers hold-heavy charts (`+43 to +81 bps` on `butterflies`, `egyptian_rule`, `loop`) without breaking tap-heavy charts; do not push `hold_max` higher (false holds start eroding `KindAcc`).
  - `score_step_logits` applies `s1_hold_prior_bias` **before** `note_kind_temperature` (`0.30`), amplifying `s1_hold_prior_alpha` by `3.33×` in logit space.
- **Stage-1 SSL diversity:**
  - Adding a 3rd SSL backbone (`OMAR-RQ` + `MuQ` at 48f) adds genuine ensemble diversity (`13.6%` SLSQP weight, `-3.90 bps` 5-fold active-slot BCE).

## 2. Falsified Dead-Ends (Do Not Repeat)

- **Stage-2 `OMAR-RQ` features:** Severe NLL regression (`1.1591`); keep `OMAR-RQ` in Stage-1 only.
- **Stage-2 MERT Transformers/GLA:** Trail MERT DDCLs by `+31–48 bps` NLL; use MERT for DDCLs and MuQ for Transformers/GLA/DeltaNet/DDCL-Attn2.
- **MetaStacker `--hs_target_weight > 1.0` / `--dpo_weight > 0`:** Both hurt 5-fold OOF NLL and trigger early epoch-1 selection.
- **Post-hoc Stage-1 density clamping / density-quartile thresholds:** Hurts pooled `evF1@20ms` (`-1.4 to -17.4 bps`) because high-confidence false positives overlap true positives in score distribution.
- **Decoupled `--onset_hold_weights` (BCE-optimal hold blend) under `alpha = 1.0`:** Increases false-positive `hold_prior` on 4/5 regressed tap-heavy songs and drops pooled `HoldF1` (`0.3508 -> 0.3321`).
- **Raw `Beat This!` midpoint activation for half-time tracks:** `Beat This!` suppresses half-beat activations (`mid_w1 = 0.0003` on `right_osiris`, `0.0000` on `loop`). Multi-section half-time doubling must use the acoustic onset-envelope comb in `src/stepcovnet/beat_tracking/lattice.py`.

## 3. Hardware & Infra Quirks

- **TPU (`V5E1` only, never `V6E1`):** Fast on `k4_itgpt` and `k4_gla`; avoid `k4_deltanet` on TPU XLA (`>26m` compile) — run `k4_deltanet` on CUDA `L4` (with factored chunk scan + `solve_triangular`, `-71.5%` VRAM).
- **T4 High-Mem (`15 GB` VRAM, `52 GB` RAM):** `stage1_axial_2d` 48f dual-SSL OOM-thrashes at `batch_size = 2`; always use `batch_size = 1, gradient_accumulation_steps = 4`. Lazy CUDA runs disable `pin_memory` automatically across all RAM tiers.
- **Local WSL (`<= 20 GiB` host RAM):** Stage-1 teacher caching (`src/stepcovnet/itgpt/teacher_cache.py`) auto-enables `lazy_mert_cache_size = 24` when a config requests eager RAM (`0`) to avoid OOM (`exit 137`).
- **Mixed-feature Stage-2 KD minting (`scripts/colab_mint_teacher_sharded.sh`):** Split MERT-only (`--lanes T4 --top-k 256`) and MuQ-only (`--lanes L4 --top-k 256`) manifests (`21.5 GB` vs `43 GB` per VM), then merge locally via `scripts/cache_selection_teacher_logits.py --merge_shards`.
- **Remote Colab wrapper (`scripts/colab_run_remote.sh`):** Always pass `--state-config /tmp/colab_e2e_<tier>.json --keep --idle-timeout 25` (plus `--reuse-session` on warm VMs), never `--config-file` or `--keep-vm`.
