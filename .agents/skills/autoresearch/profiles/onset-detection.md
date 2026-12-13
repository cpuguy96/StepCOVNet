# Profile: onset-detection

Autonomous hill-climbing loop for **Stage-1 onset detection & beat-slot placement** across model families (`UNet-DeltaNet`, `Conformer`/`BiGLA`, `Conv-BiLSTM`, `Transformer`, `SSM`) and audio backbones (`MuQ`, `MERT`, `OMAR-RQ`).

Use when optimizing beat-slot placement or E2E onset timing via config/architecture edits or new features/losses across Colab GPUs/TPUs and local WSL GPU.

## Success criteria & pinned gates

**Primary metric:** Pooled `M-slot48` **`f1_at_05`** on `best.pt` (also report `f1_max` and decoded ±20 ms `micro_event_f1`).

**Mandatory guardrails (every promoted run must pass all four):**

| Gate | Requirement | Why |
| --- | --- | --- |
| **Audio grounding (shuffle)** | `slot_f1_drop_shuffle >= 0.08` (healthy: `~0.14+`) | Blocks audio-blind rhythmic shortcuts |
| **Audio grounding (zeros)** | `slot_f1_drop_zeros >= 0.10` | Confirms active audio conditioning |
| **Silence hallucinations (`zeros`)** | `zeros_n_pred == 0` on pure-PAD runs | Blocks silence FPs on raw audio |
| **Slice & head audit (`eval_val_breakdown.json`)** | Track `16th_off`, `12th`/`24th` triplets, `intro`, total errors, & `hs_F1`/`he_F1` (`intro` drop `<= 3 pp`, `16th_off` drop `<= 1.5 pp`) | Prevents burst/slice collapse |

Do **not** change evaluation splits, thresholds, or grounding criteria mid-session.

## Promotion funnel (Screen → Multi-Seed / Soup → Full-Corpus Raw-Audio Gate)

Orient on the live Stage-1 champion in [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) § Current phase:

1. **Fast screen & fine-tuning:** Run from scratch or fine-tune via `--init_weights` against the active benchmark split. Note that single Dataset A seed gains `<= ~0.34 pp` (e.g. `+0.21 pp`) are within seed variance — require `f1_at_05 > champion + 0.0020` (`+0.20 pp`) OR a clear error-slice win with lower total errors and all 4 guardrails green, backed by **2-seed confirmation** (or paired per-song wins `>= 6/9` with paired error reduction) plus zero-cost **model soup across top seeds/arms** (and intra-trajectory checkpoints) before Stage-2 transfer.
2. **Full-corpus transfer & Raw-Audio E2E Gate (`AllPAD 94v` = `45v + 49v`):**
   - Validate confirmed winners across the full active `AllPAD` target splits.
   - Before crowning a champion or closing an `onset-detection` campaign, run timestamp-matched `scripts/eval_raw_audio_onset.py` (`beat_this_full` vs `oracle`) across **both** validation splits (`45v` and `49v`) — never rely on single-split checks alone. Route `> 3 pp` per-song grid/octave gaps to `src/stepcovnet/beat_tracking/` ([raw-audio-onset](raw-audio-onset.md)).

## High-EV Stage-1 levers

- **Orthogonal families & Run-1 `.npz` val prob caching:** Cache val onset probs from Wave 1 onward so 30s CPU OOF / SLSQP blends measure true ensemble headroom across distinct architectures (`UNet-DeltaNet`, `Conformer`/`BiGLA`, `Conv-BiLSTM`, `Transformer`, `SSM`) and cross-backbone SSL representations (`MuQ`, `MERT`, `OMAR-RQ`).
- **Full-song phrasing, self-similarity & transient features:** Target flattened `16th` bursts, `12th`/`24th` triplets, and section transitions (`intro` / Chorus 1 -> Chorus 2) with bidirectional long-context audio + self-similarity / acoustic novelty features.
- **CPU calibration, multi-family KD & Stage-2 handoff:** Test 30s CPU per-subdivision calibration on cached logits before GPU runs, distill multi-family OOF teachers (`R-Drop` + `EMA`), and calibrate auxiliary hold-event heads (`hs_F1` / `he_F1`) without hurting `any_event` `F1@0.50`.

## Preflight, Orient & Swarm Roles

1. Check scoreboard & logs:
   ```bash
   python scripts/itgpt_scoreboard.py
   ```
   Read [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) § Current phase and inspect the champion's `eval_val_breakdown.json` (`--diagnose_grounding --error_breakdown`) to target the #1 error bucket.
2. Check active GPUs (`colab --auth=oauth2 sessions`, `nvidia-smi`). Max one heavy job per target accelerator.
3. **Plan artifact:** Tier A/B uses a new config under `configs/stage1/*.json` with measured diagnosis; Tier C isolates code changes in a worktree (`bash scripts/colab_worktree.sh create <idea>`) and passes `pytest tests/stage1/` + `python pre_submit.py --fast` before GPU launch.
4. **Portfolio & swarm discipline:** Follow [SKILL.md § Swarm mode](../SKILL.md#swarm-mode-multi-agent-autoresearch), [swarm-coordinator.md](../references/swarm-coordinator.md), [worker-protocol.md](../references/worker-protocol.md), and [rsi-roofline.md](../references/rsi-roofline.md) (`L4` exploit, `T4` orthogonal explore, `TPU` Transformer scaling, continuous CPU OOF/raw-audio checks, `0` leaked VMs).
   - **Mandatory board fields per finished run:** `F1@0.5`, `F1_max`, `±20ms`, `Δshuf`, `Δzero`, slice summary (`16th_off`, `24th`, `intro`, `errors`), artifact dir, and commit hash.

## Run

### Colab GPU / TPU (`L4` / `T4` / `V5E1` — preferred)

```bash
bash scripts/colab_run_remote.sh \
  --gpu L4 \
  --session exp-<idea> \
  --state-config /tmp/colab_exp_<idea>.json \
  --run-name <run_name> \
  --script scripts/train_itgpt_placement.py \
  --config configs/stage1/<config>.json \
  --datasets <comma_separated_archives> \
  --eval-cmd "python scripts/eval_itgpt_placement.py --config {CONFIG} --model_path {RUN_DIR}/best.pt --output {RUN_DIR}/eval_val_grounding_best.json --diagnose_grounding --error_breakdown" \
  --max-poll-seconds 420 \
  --idle-timeout 25
```

- Single `--eval-cmd` with `--diagnose_grounding --error_breakdown` avoids redundant forward passes and downloads both JSONs automatically; pass `--tpu V5E1 --extra-args "--device tpu"` for Transformer lanes, `--reuse-session --idle-timeout 25` on chained runs, and `--attach` after exit code `75`. Pass the matching SSL/meta archives (`AllPAD`, `MuQ`, `MERT`, `spectral48`) in `--datasets`.

### Local WSL GPU

```bash
source scripts/wsl_gpu_env.sh
python scripts/train_itgpt_placement.py --config configs/stage1/<config>.json
python scripts/eval_itgpt_placement.py \
  --config configs/stage1/<config>.json \
  --model_path models_wsl/ddc/<run_name>/best.pt \
  --diagnose_grounding \
  --error_breakdown
```

## Keep / Discard, Log & Anti-spam

- **Keep (Tier-C promoted):** merge/cherry-pick to `master`, verify `pytest tests/stage1/` + `python pre_submit.py --fast`, log `EXP-…` (**promoted**) via [research-session-workflow](../../research-session-workflow/SKILL.md), and remove the worktree (`bash scripts/colab_worktree.sh remove <idea> --delete-branch`).
- **Discard:** log `EXP-…` (**rejected**) with metrics, grounding drops, and error breakdown, then delete the worktree/branch so `master` accumulates zero dead flags.
- **Plateau (`>=5` runs without `> +0.20 pp` `f1_at_05`):** stop single-knob nudges and escalate to Tier B/C targeting `eval_val_breakdown.json`. Run the outer 4-question meta-loop every 3–5 runs ([rsi-roofline.md](../references/rsi-roofline.md)).

## Gotchas

| Gotcha | What to do |
| --- | --- |
| **Editing main repo during parallel Colab runs** | Isolate Tier-C edits in `colab_worktree.sh create <idea>` so `colab_run_remote.sh` uploads the right tree. |
| **Single-split overfitting or missing breakdown** | Gate promotions on full `AllPAD` splits (`eval_raw_audio_onset.py`) and always pass `--diagnose_grounding --error_breakdown`. |
| **Pre-averaged vs. stacked SSL caches** | Pre-averaged `*.mert_l2_6_10_16.npy` has `1` layer; per-layer mixing requires stacked `*.mert_stack_*.npy` caches. |
| **Leaked Colab VMs after `--keep` / `--idle-timeout`** | Explicitly `stop` finished sessions and verify `colab --auth=oauth2 sessions` shows `0` active VMs. |
