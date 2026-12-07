# Profile: step-selection

Autonomous hill-climbing loop for **PyTorch Stage-2 step selection** (`DDC` LSTM, `DDCL` ConvLSTM / MERT, and `ITGPT` Transformer in `src/stepcovnet/selection/`) across Colab GPUs/TPUs (`L4`, `T4`, `V5E1` only — never `V6E1`, `A100` standard-mem only — never `A100 --high-mem`) and local WSL GPU.

Use when improving 4-panel StepMania arrow sequence modeling (placement-conditioned pattern choice, hold-note starts/ends, jump/step coherence, MERT audio conditioning, causal hold validity, `final_data` scaling, or Stage-1 + Stage-2 `generator.py` wiring) via config tweaks (Tier A), schema/architecture changes (Tier B), or new code/losses/decoding (Tier C).

## Quick-Card (Flash / Worker Reference)

- **Default Colab GPU:** `--gpu L4 --idle-timeout 25` (never `A100 --high-mem`); **TPU lane (`itgpt_transformer` only):** `--tpu V5E1 --extra-args "--device tpu" --idle-timeout 25`.
- **Mandatory eval flags (`best.pt` + `best_acc.pt`):** `--diagnose_grounding --diagnose_freerun`.
- **Pre-GPU Tier-C gate:** targeted `tests/selection/selection_test.py` + `python pre_submit.py --fast` inside an isolated worktree.
- **Blocking free-run stop gates:** require `hard_validity == 1.0000`, `pred_fast_jack_rate <= 2.5x` GT, and `arrow_dist_match >= 0.98`; on collapse, diff `freerun_cache_mode="exact"` vs `"auto"` before shipping or blaming weights.
- **Finish:** run `scripts/audit_train_log_perf.py --strict`, confirm `0` active VMs (`colab --auth=oauth2 sessions`), and report metrics + `experiments/colab/<run_name>/` + commit hash.

## Success criteria & pinned gates

**Primary metrics (report on both `best.pt` and `best_acc.pt` on Dataset A `D-frax-orig` `45v`, `17,868` GT steps; also on `final_data` scaling splits):**
`Micro Top-1`, `Macro Top-1`, `Micro Loss / PPL`, `HoldAcc` (`HoldStart` / `HoldEnd`), and `JumpAcc`.

**Mandatory guardrails (every promoted run must pass all four):**

| Gate | Requirement | Why |
| ---- | ----------- | --- |
| **Audio grounding (`--diagnose_grounding`)** | `hold_acc_drop_shuffle >= 0.05` and positive `top1_drop_shuffle` on audio-conditioned models | Blocks audio-blind symbolic shortcuts |
| **Free-run validity & pattern fidelity (`--diagnose_freerun`)** | Constrained `hard_validity == 1.0000` (`0` viol); track unconstrained validity (target `>= 0.999` / `0` viol with `use_hold_state_input`), plus `arrow_dist_match >= 0.98` (on `94v` / matching healthy peers), `note_kind_dist_match`, `pred_hold_start_rate`, `pred_jump_rate`, `pred_fast_jack_rate <= 2.5x` GT (no jack-loop streaks), and balanced `pred_panel_entropy` | Catches hold grammar bugs, free-run jack loops, and expressive-pattern collapse hidden behind strong teacher-forced NLL |
| **Causal integrity & baseline reproducibility (Tier C)** | Keep new flags `default=False`; `tests/selection/selection_test.py` (including strict `1e-6` autoregressive causality & `pre_audio_ctx` parity) + `python pre_submit.py --fast` green before GPU launch | Prevents future hold/step leakage and preserves paper baselines |
| **`final_data` play-style hygiene** | `Fraxtil-Orig` (`463`), `itl_online_2026` (`245`), and `vocaloid_project_pad_pack_4th` (`386`) are 2-foot PAD packs (`~93%` singles, `~5%` jumps, `0.01–0.03%` hands), whereas `mizuki_s_simfiles` (`1,310`) is 4K keyboard (`31.4%` jumps, `19.43%` hands) — filter to pad packs or explicitly condition on play style/pack | Prevents keyboard chord/hand statistics from corrupting 2-foot pad pattern priors |

Do **not** change evaluation splits, causal hold rules, or grounding criteria mid-session.

- **Blocking free-run anomaly & cache-parity triage:** Never promote or ensemble a Stage-2 checkpoint whose `pred_fast_jack_rate > 2.5x` GT or `arrow_dist_match < 0.98` (even with strong teacher-forced NLL and `FRc 0` viol). Whenever free-run `jack`, `dist`, or `entropy` collapses despite healthy teacher-forced metrics, immediately diff `freerun_cache_mode="exact"` (or `"off"`) vs `"auto"` before blaming or shipping weights to isolate incremental-cache or padding mismatches.
- **Generated `.sm` handoff playability gate:** Before handing any `scripts/generate.py` `.sm` chart to the user, audit every difficulty for `0` hold violations, panel balance (`L/D/U/R`), hold/jump rates, fast-jack rate (`<= 0.5`-beat same-panel repeats), and max consecutive same-panel streak — and compare against human GT when the song exists under `data/` — flagging and fixing anomalies proactively rather than reporting them passively.

## Preflight & Orient

1. Read [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) § Current phase and recent Stage-2 `EXP-…` entries for live Stage-2 champions and rejected knobs.
2. Inspect local Stage-2 evaluation JSONs in `experiments/colab/*/eval_val_{best,best_acc,last}.json` (and `config.json` / `run_meta.json`) to diagnose whether errors stem from hold start/end, jumps, calibration/overfitting, or free-run collapse.
3. Check active GPUs (`colab --auth=oauth2 sessions` and local `nvidia-smi`). Never run two training jobs on the same GPU.

## Plan artifact

- **Tier A / B (config-only):** New JSON config under `configs/selection/<name>.json` derived from the current Stage-2 champion config; state one-sentence diagnosis + falsifiable prediction before launch.
- **Tier C (code change):** Branch `exp/<idea>` inside `../StepCOVNet-exp-<idea>` (`bash scripts/colab_worktree.sh create <idea>`) + targeted tests in `tests/selection/selection_test.py` (including strict causality/parity checks) + `python pre_submit.py --fast` green **before** launching on GPU.

## Run

### Colab GPU (`L4` / `T4` — preferred)

Run from inside the hypothesis worktree (or main repo for Tier A config-only runs):

```bash
bash scripts/colab_run_remote.sh \
  --gpu L4 \
  --session exp-<idea> \
  --state-config /tmp/colab_exp_<idea>.json \
  --run-name <run_name> \
  --script scripts/train_selection.py \
  --config configs/selection/<config>.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16 \
  --eval-cmd "python scripts/eval_selection.py --checkpoint {RUN_DIR}/best.pt --diagnose_grounding --diagnose_freerun --output_json {RUN_DIR}/eval_val_best.json && python scripts/eval_selection.py --checkpoint {RUN_DIR}/best_acc.pt --diagnose_grounding --diagnose_freerun --output_json {RUN_DIR}/eval_val_best_acc.json" \
  --max-poll-seconds 420 \
  --idle-timeout 25
```

- Pass `--extra-args "--compile"` for `itgpt_transformer` runs (`L4` `bf16` + `torch.compile`).
- Scale-up datasets: `--datasets final_data__meta,final_data__mert_l2_6_10_16` (apply pad-pack filtering or explicit style/pack conditioning per the play-style hygiene gate above).
- Pass `--checkpoint {RUN_DIR}/last.pt` eval when tracking late-epoch convergence/overfitting; re-attach with `--attach` when exit code `75` fires.
- Live TensorBoard: off by default; pass `--live-tb` only if requested.

### Colab TPU (`V5E1` only — `ITGPT` Transformer lane)

Use `--tpu V5E1` only (never `V6E1`) with `--extra-args "--device tpu"` for `itgpt_transformer` runs (`torch_tpu` `bfloat16`, BF16-safe LayerNorm, `torch.compile(backend="tpu")`, static-shape losses, and CPU free-run fallback apply automatically; keep `ddc_lstm` and `ddcl_convlstm` on GPUs):

```bash
bash scripts/colab_run_remote.sh \
  --tpu V5E1 \
  --session exp-<idea> \
  --state-config /tmp/colab_exp_<idea>.json \
  --run-name <run_name> \
  --script scripts/train_selection.py \
  --config configs/selection/<itgpt_config>.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16 \
  --extra-args "--device tpu" \
  --eval-cmd "python scripts/eval_selection.py --checkpoint {RUN_DIR}/best.pt --device tpu --diagnose_grounding --diagnose_freerun --output_json {RUN_DIR}/eval_val_best.json" \
  --max-poll-seconds 420 \
  --idle-timeout 25
```

### Local WSL GPU (third parallel lane)

```bash
source scripts/wsl_gpu_env.sh
python scripts/train_selection.py --config configs/selection/<config>.json
python scripts/eval_selection.py \
  --checkpoint models/selection/<run_name>/best.pt \
  --diagnose_grounding \
  --diagnose_freerun \
  --output_json models/selection/<run_name>/eval_val_best.json
```

## Swarm mode (`step-selection`)

Follow the shared multi-agent protocol and all 5 hard invariants in [SKILL.md § Swarm mode](../SKILL.md#swarm-mode-multi-agent-autoresearch).

- **Coordinator role (`step-selection`):** Tracks Dataset A vs `final_data` Stage-2 champions in [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md), enforces `tests/selection/selection_test.py` causality checks and play-style hygiene before merges, and synthesizes wave beliefs in [DISCUSSION_NOTES.md](../../../../docs/research/DISCUSSION_NOTES.md).
- **Mandatory board report fields per finished run:** Checkpoint (`best` / `best_acc` / `last`), `Micro Top-1`, `Macro Top-1`, `Loss / PPL`, `HoldAcc` (`Start / End`), `JumpAcc`, `Δshuf (Top-1 / HoldAcc / Loss)`, unconstrained free-run `viol` + `dist / kind`, artifact dir (`experiments/colab/<run_name>/`), and branch/commit hash.

## Keep / Discard git discipline (Tier C)

Keep `master` permanently clean — **never accumulate dead feature flags in `src/`**:

- **Keep (promoted):**
  1. Cherry-pick or merge `exp/<idea>` into `master`.
  2. Run `tests/selection/selection_test.py` and `python pre_submit.py --fast` on `master`.
  3. Log `EXP-…` (status: **promoted**) in [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md).
  4. Remove the worktree: `bash scripts/colab_worktree.sh remove <idea> --delete-branch`.
- **Discard (rejected, regressed, or guardrail-failed):**
  1. Log `EXP-…` (status: **rejected**) in [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) with exact diff summary, `Micro/Macro Top-1`, `Loss/PPL`, `HoldAcc`, grounding deltas, and free-run breakdown so future loops never retry it.
  2. Delete the worktree and branch: `bash scripts/colab_worktree.sh remove <idea> --delete-branch`.

## Log

Follow [research-session-workflow](../../research-session-workflow/SKILL.md): prepend `EXP-…` to [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) with teacher-forced (`best`, `best_acc`, `last`), `M-grounding` (`shuffle` / `zeros`), and free-run unconstrained/constrained tables plus **promoted / rejected** verdict.

## Gotchas

| Gotcha | What to do |
| ------ | ---------- |
| **Causal future leakage through auxiliary step features** | Strip any future-derived feature (e.g. `hold_states`) via `audio_aux_indices` before bidirectional `audio_aux_enc`, and cover with `1e-6` causality unit tests in `tests/selection/selection_test.py` |
| **Host RAM / Drive I/O bottleneck on full `final_data` MERT** | Set `audio_cache_dtype="float16"` and sized `lazy_audio_cache_size` alongside `--high-mem` (`colab_run_remote.sh` default) |
| **Mixing `mizuki` keyboard hands with 2-foot PAD charts** | Filter `final_data` to pad packs (`itl_online_2026`, `vocaloid_project_pad_pack_4th`, `Fraxtil-Orig`) or condition explicitly on play style/pack |
| **Leaked Colab VMs after warm reuse** | Rely on `--idle-timeout 25` for auto-stop between queued runs, drop `--keep` on the final run (or run `colab --auth=oauth2 --config /tmp/colab_<lane>.json stop -s exp-<lane>`), and verify `colab --auth=oauth2 sessions` shows 0 active VMs |
| **Blind argmax chasing without free-run check** | Always pass `--diagnose_grounding --diagnose_freerun` on both `best.pt` and `best_acc.pt` |
| **Outer meta-loop neglected** | Every 3–5 runs, update causal beliefs in [DISCUSSION_NOTES.md](../../../../docs/research/DISCUSSION_NOTES.md) / [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) and promote workflow fixes via [agent-maintenance](../../agent-maintenance/SKILL.md) |
