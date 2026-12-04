# Profile: itgpt-onset

Autonomous hill-climbing loop for **PyTorch ITGPT-MERT onset placement** (`M-slot48` + decoded ±20 ms event F1 + audio grounding + error-breakdown diagnostics).

Use when optimizing onset detection via config tweaks (Tier A), architecture/data-view changes (Tier B), or new model/loss/feature code (Tier C) across Colab GPUs (`L4`, `T4`, `A100` standard-mem only) and local WSL GPU.

## Success criteria & pinned gates

**Primary metric:** Pooled `M-slot48` **`f1_at_05`** on `best.pt` (also report `f1_max` and decoded ±20 ms `micro_event_f1`).

**Mandatory guardrails (every promoted run must pass all three):**

| Gate | Requirement | Why |
| ---- | ----------- | --- |
| **Audio grounding (shuffle)** | `slot_f1_drop_shuffle >= 0.08` (healthy: `~0.14+`) | Blocks audio-blind rhythmic-prior shortcuts |
| **Audio grounding (zeros)** | `slot_f1_drop_zeros >= 0.10` (healthy: `~0.15–0.73`) | Confirms audio conditioning is active |
| **Silence hallucinations (`zeros`)** | `zeros_n_pred == 0` on pure-pad `AllPAD 94v` runs | Blocks silence FPs on raw audio |
| **Slice & head audit (`eval_val_breakdown.json`)** | Track `16th_off`, `12th`/`24th` triplets, `intro`, total errors, and calibrated auxiliary hold heads (`hs_F1` / `he_F1`) with no slice collapse (`intro` drop `<= 3 pp`, `16th_off` drop `<= 1.5 pp`) | Catches flattened bursts/triplets and hidden slice regressions without hurting `any_event` `F1@0.5` |

Do **not** change evaluation splits, thresholds, or grounding criteria mid-session.

## Two-stage promotion funnel (Screen → 2-Seed / Soup → Transfer)

Check [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) § Current phase for the live champion on the active **AllPAD `94v`** pure-pad track (or legacy Dataset A `81/9` → `300t/50v` literature tracks). Never crown a new champion solely from a single Dataset A seed: Dataset A (`81/9`) has `~±0.34 pp` seed variance, so a `+0.20 pp` single-run delta is within noise.

1. **Stage 1 — Fast Screen & Fine-Tuning (`literature_fraxtil_orig`, `81/9`):**
   - **From-scratch mode:** 64-epoch run on Colab `L4` (`~13.5 s/ep`, ~16 min) or `T4` (~20 min); optional **32-epoch early screen** (`~8 min` on `L4`) discarding runs clearly behind by `> 1.5 pp`.
   - **Fine-tuning mode (`--init_weights`, `Cosine-16`):** ~4 min/run on `L4` from a converged `1,713t` checkpoint (`EXP-20261127-05`); evaluate calibration (`pw=1.0` vs `1.25`) without forgetting.
   - **Single-seed screen bar:** `f1_at_05 > champion + 0.0020` (`+0.20 pp`) OR a targeted error-slice win with lower total errors and clean guardrails (`Δshuf >= 0.08`, `Δzero >= 0.10`, no slice collapse).
   - **Multi-seed & Zero-Cost Model Soup gate:** Before spending Stage-2 compute (or crowning a Dataset A champion), require **2-seed confirmation** (e.g. `seed=42` + `seed=123`) OR paired per-song wins on **≥6/9 songs** with lower total errors, AND test zero-cost uniform weight averaging (**Model Soup**, e.g. `Soup_F_H_I`) plus an end-to-end **raw-audio cross-check** (`scripts/eval_raw_audio_onset.py`) alongside [onset-evaluation](../../onset-evaluation/SKILL.md).
2. **Stage 2 — Transfer Promotion Gate (`final_data` `300t/50v` or `AllPAD 94v`):**
   - Run the confirmed Stage-1 winner against the live target-track champion using `final_data__meta,final_data_300t_50v__mert_l2_6_10_16` or pure-pad `AllPAD` datasets (~20–25 min on Colab `L4`).
   - **Mandatory Full-Corpus E2E Raw-Audio Promotion Gate:** Before crowning a champion or closing an `itgpt-onset` campaign, run timestamp-matched `scripts/eval_raw_audio_onset.py` (`beat_this_full` vs `oracle`) across **both** `literature_fraxtil_orig` (`45v`) **and** the active `final_data` pure-PAD split (`49v`, combined `94v`) — never rely on `45v`-only checks or structural `.sm` violation lints alone. If any song trails `oracle` by `> 3 pp` due to beat-grid BPM drift, offbeat phase, or half-time octave errors, immediately dispatch a zero-Colab local fix in `beat_tracking.py` ([raw-audio-onset](raw-audio-onset.md) profile) alongside/before model waves.
   - Only after Stage 2 beats (or matches with clear diagnostic improvement) the target champion does the recipe/code replace the champion on `master`.

## Stage-2 → Stage-1 Carryover Playbook (High-EV Levers)

Lessons transferred from the Stage-2 multi-family campaign and real-song GT audits:

- **Orthogonal Stage-1 families + Run-1 val probability caching (`.npz`):** Cache val onset probabilities from Wave 1 onward so 30s CPU OOF blends / SLSQP oracle checks quantify ensemble headroom and prune `0%`-weight directions early. Pair distinct inductive biases alongside `ITGPT-MERT` Transformer (e.g., multi-scale **Conv-BiLSTM** for sharp `16th_off`/`12th` bursts + **Linear-Attention / GLA or Conformer** for full-song phrasing).
- **Full-song phrasing & audio self-similarity (motif) features:** Stage-1 real-song errors center on flattened `16th` bursts / `12th` triplets and flat section contrast. Prioritize song-level bidirectional audio context and cross-phrase audio self-similarity so repeated sections (Chorus 1 → Chorus 2) preserve burst texture and energy drops.
- **30s CPU per-subdivision calibration:** Test separate temperature/threshold calibration per subdivision (`4th`, `8th`, `16th_off`, `12th`/`24th`) on cached val logits before launching GPU training.
- **Multi-family Stage-1 KD + verified recipes:** Human onset agreement on 16ths/triplets has label ambiguity; once 2–3 orthogonal Stage-1 families exist, mint an OOF soft-target Stage-1 KD teacher to distill back into a fast student. Carry over `R-Drop` + `EMA` and soup only mode-connected checkpoints from the same trajectory (never blindly soup independent random initializations).
- **Stage-1 → Stage-2 handoff & real-song `.sm` audits:** Track calibrated hold-event heads (`hs_F1` / `he_F1`) without hurting `any_event` `F1@0.50` to unlock downstream Stage-2 conditioning, and periodically audit generated `.sm` subdivision/burst structure alongside teacher-forced slot F1.

## Preflight

1. **Scoreboard & phase check:**
   ```bash
   python scripts/itgpt_scoreboard.py --filter fraxtil_orig
   python scripts/itgpt_scoreboard.py --filter 300t_50v
   ```
2. Read [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) § Current phase and check recent `EXP-…` entries so you never repeat a rejected knob.
3. Open the current champion's `eval_val_breakdown.json` (if missing, generate it once with `--diagnose_grounding --error_breakdown`) to identify the #1 error bucket (`16th_off`, `24th`, near-miss timing offsets, `intro`, calibration, worst charts).
4. Check active GPUs (`colab --auth=oauth2 sessions` and local `nvidia-smi`). Never run two training jobs on the same GPU.

## Multi-GPU portfolio lanes & parallel coding

GPU/TPU priority: **`L4 → T4 → TPU (V5E1/V6E1 for Transformers) → local GPU → A100 (standard-mem only, never --high-mem)`**.

Assign concurrent compute as an **Explore / Exploit / CPU portfolio** so accelerators never run redundant tweaks or sit idle:

- **`L4` (Exploit / Verify):** highest-EV refinement on champion, Conv-BiLSTM / GLA runs, or transfer gates.
- **`T4` (Orthogonal Explore):** distinct Tier-B/C hypothesis class attacking the #1 remaining error slice (`16th_off`, `12th`/`24th`, `intro`, worst songs).
- **`TPU` (`V5E1` / `V6E1`, Colab Transformer lane):** Transformer Stage-1 scaling (`--tpu V5E1 --extra-args "--device tpu"`, `bf16` + compile); keep Conv/BiLSTM families on GPUs.
- **`CPU` / Zero-GPU (continuous while GPUs train):** run `scripts/eval_raw_audio_onset.py`, `--diagnose_decoding`, model soups, cached-logit OOF / per-subdivision calibration checks, worst-song audits, pre-GPU headroom/mechanism checks, and Wave N+1 Tier-C coding/tests (`local WSL GPU` via `lane-local` as optional parallel lane).
- **Fail-fast mid-run abort:** check early val epochs (Ep 8–10 for `Cosine-16` fine-tuning, Ep 16–24 for 64-ep scratch); abort clearly dominated runs instead of waiting to epoch 64.

### Isolation rules (mandatory for parallel lanes & parallel coding)

1. **One worktree per coding/experiment lane:**
   ```bash
   bash scripts/colab_worktree.sh create <idea>
   ```
   Creates `../StepCOVNet-exp-<idea>` on branch `exp/<idea>` without touching the main working tree (`scripts/colab_run_remote.sh` tars `src/ scripts/ configs/` from its own worktree).
2. **Parallel coding via subagents:**
   - Spawn one coding subagent per orthogonal Tier-C hypothesis in its own isolated worktree (`Workspace="share"` or `../StepCOVNet-exp-<idea>`).
   - Each coding subagent owns: implementing the feature, adding/updating unit tests, running `pytest tests/itgpt/` + `python pre_submit.py --fast` inside its worktree, and reporting exact diff + test results.
   - **Never** let two parallel coding subagents edit the same working tree or `docs/research/EXPERIMENT_LOG.md` concurrently.
3. **Unique Colab session & state per lane:**
   - Pass unique `--session exp-<idea> --state-config /tmp/colab_exp_<idea>.json --run-name <run_name>` per lane.
   - Within a sequential lane on the same accelerator type, pass `--idle-timeout 25` on run 1 and `--reuse-session --idle-timeout 25` on runs `2..N` to keep the streamed MERT archive warm on Colab SSD.
   - Drop `--keep` / stop every lane explicitly (`colab --auth=oauth2 --config /tmp/colab_<lane>.json stop -s exp-<lane>`) and verify `colab --auth=oauth2 sessions` reports **0 active VMs** before ending the session.
4. **Serialized integration onto `master` (coordinator only):**
   - The coordinator collects results into `scripts/itgpt_scoreboard.py`, picks winners, and merges/cherry-picks **one** promoted branch onto `master` at a time, re-running `pre_submit.py --fast` + unit tests + updating `EXPERIMENT_LOG.md`.

### Swarm mode (`itgpt-onset`)

Follow the shared multi-agent protocol and all 5 hard invariants in [SKILL.md § Swarm mode](../SKILL.md#swarm-mode-multi-agent-autoresearch).

- **Coordinator role (`itgpt-onset`):** Owns `scripts/itgpt_scoreboard.py`, cherry-picks/merges onto `master`, and updates `EXPERIMENT_LOG.md`.
- **Mandatory board report fields per finished run:** `F1@0.5`, `F1_max`, `±20ms`, `Δshuf`, `Δzero`, key breakdown slices (`16th_off`, `24th`, `intro`, `errors`), artifact dir, and branch/commit hash so other lanes cross-pollinate immediately.

## Orient

Run at the start of every iteration (takes ~1 second):

1. `python scripts/itgpt_scoreboard.py --filter fraxtil_orig` (note `Δpp`, `Δshuf`, `Δzero`, `16th`, `24th`, `Intro`, `Errs`, `Flags`, and plateau warning).
2. Inspect champion `eval_val_breakdown.json` — pick a hypothesis that directly attacks a measured bottleneck (e.g., `16th_off` F1, `24th` F1, `2-3 slot` near-miss FPs, `other_beat` FPs, or calibration bias).

## Plan artifact

- **Tier A / B (config-only):** New JSON config under `configs/ddc/itgpt_mert_*.json` derived from the current champion config; state one-sentence diagnosis + falsifiable prediction before launch.
- **Tier C (code change):** Branch `exp/<idea>` inside `../StepCOVNet-exp-<idea>` + targeted unit tests + `python pre_submit.py --fast` green **before** launching on GPU.

## Run

### Colab GPU / TPU (`L4` / `T4` / `V5E1` — preferred)

Run from inside the hypothesis worktree (or main repo for Tier A config-only runs):

```bash
bash scripts/colab_run_remote.sh \
  --gpu L4 \
  --session exp-<idea> \
  --state-config /tmp/colab_exp_<idea>.json \
  --run-name <run_name> \
  --script scripts/train_itgpt_placement.py \
  --config configs/ddc/<config>.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16 \
  --eval-cmd "python scripts/eval_itgpt_placement.py --config {CONFIG} --model_path {RUN_DIR}/best.pt --output {RUN_DIR}/eval_val_grounding_best.json --diagnose_grounding --error_breakdown" \
  --max-poll-seconds 420 \
  --idle-timeout 25
```

- Single `--eval-cmd` with `--diagnose_grounding --error_breakdown` reuses the uncorrupted forward pass for both grounding and `eval_val_breakdown.json` (zero redundant inference) and auto-downloads both JSONs to `experiments/colab/<run_name>/`.
- For Transformer scaling on Colab TPU, pass `--tpu V5E1 --extra-args "--device tpu"` (runs `2..N` pass `--reuse-session --idle-timeout 25`).
- Re-attach with `--attach` when exit code `75` fires.
- Stage-2 transfer datasets: `--datasets final_data__meta,final_data_300t_50v__mert_l2_6_10_16` (or live AllPAD datasets).
- Live TensorBoard: off by default; pass `--live-tb` (or serve `experiments/colab/` locally) only if requested.

### Local WSL GPU (third parallel lane)

```bash
source scripts/wsl_gpu_env.sh
python scripts/train_itgpt_placement.py --config configs/ddc/<config>.json
python scripts/eval_itgpt_placement.py \
  --config configs/ddc/<config>.json \
  --model_path models_wsl/ddc/<run_name>/best.pt \
  --diagnose_grounding \
  --error_breakdown
```

## Keep / Discard git discipline (Tier C)

Keep `master` permanently clean — **never accumulate dead feature flags in `src/`**:

- **Keep (Stage 1 + Stage 2 promoted):**
  1. Cherry-pick or merge `exp/<idea>` into `master`.
  2. Run `pytest tests/itgpt/` and `python pre_submit.py --fast` on `master`.
  3. Log `EXP-…` (status: **promoted**) in `docs/research/EXPERIMENT_LOG.md`.
  4. Remove the worktree: `bash scripts/colab_worktree.sh remove <idea> --delete-branch`.
- **Discard (rejected, regressed, or grounding-failed):**
  1. Log `EXP-…` (status: **rejected**) in `docs/research/EXPERIMENT_LOG.md` with exact diff summary, `F1@0.5`, grounding drops, and `eval_val_breakdown.json` cause so future loops never retry it.
  2. Delete the worktree and branch: `bash scripts/colab_worktree.sh remove <idea> --delete-branch`.

## Log

Follow [research-session-workflow](../../research-session-workflow/SKILL.md): prepend `EXP-…` to [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) with `F1@0.5`, `F1_max`, `±20 ms micro_event_f1`, `Δshuf`, `Δzero`, key breakdown slices (`16th_off`, `24th`, `intro`, `errors`), and **promoted / rejected** verdict.

## Anti-spam & Live Rejection Ledger

- **Plateau rule:** `scripts/itgpt_scoreboard.py` raises a plateau warning after **5 consecutive timestamped runs** without `> +0.20 pp` `f1_at_05`. When plateaued, **forbid** single-knob hyperparameter nudges; upgrade to Tier B/C with a pre-GPU Headroom & Mechanism Proof targeting the largest error bucket in `eval_val_breakdown.json`.
- **Live rejection ledger (no hardcoded stale list):** Always orient from [EXPERIMENT_LOG.md](../../../../docs/research/EXPERIMENT_LOG.md) § Current phase, recent `EXP-…` entries, and `scripts/itgpt_scoreboard.py` before proposing an iteration so you never repeat a previously falsified knob or architecture without a new mechanism.
- **Outer meta-loop:** Every 3–5 runs, update causal beliefs in `DISCUSSION_NOTES.md`/`EXPERIMENT_LOG.md`, check if diagnostic tooling needs an upgrade, and promote repeated process lessons via [agent-maintenance](../../agent-maintenance/SKILL.md).

## Gotchas

| Gotcha | What to do |
| ------ | ---------- |
| **Editing main repo during parallel Colab runs** | Always isolate Tier-C code edits in `scripts/colab_worktree.sh create <idea>` so `colab_run_remote.sh` tars the right code. |
| **Overfitting to Dataset A's 9 val songs** | Require Stage-2 `300t/50v` transfer pass before promoting any winner to champion. |
| **Leaked Colab VMs after `--keep`** | Drop `--keep` on the last run and verify `colab --auth=oauth2 sessions` shows 0 active VMs. |
| **Missing `eval_val_breakdown.json`** | Always include `--diagnose_grounding --error_breakdown` in `--eval-cmd`. |
| **Pre-averaged MERT cache (`n_mert_layers=1`)** | `*.mert_l2_6_10_16.npy` is already pre-averaged `(T, 1024)`; per-layer mixing ideas require stacked caches (`*.mert_stack_*.npy`). |
| **Dead flags piling up on `master`** | Discard rejected Tier-C branches via `colab_worktree.sh remove <idea> --delete-branch` after logging `EXP-…`. |
