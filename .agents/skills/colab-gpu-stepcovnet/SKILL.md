---
name: colab-gpu-stepcovnet
description: Launches and manages StepCOVNet accelerated training runs on Google Colab GPUs and TPUs (GPUs L4 → T4 → local GPU → A100 standard-mem only, never A100 --high-mem, plus TPU V5E1/V6E1 for static-shape dense-matmul workloads, routed by general workload properties & perf-audit feedback) via google-colab-cli and private Google Drive (rclone), including fresh cloud-VM bootstrap, autonomous launch without pushing WIP code, optional Drive TensorBoard sync (off by default, never localhost on remote VMs), VM cleanup, and parallel worktrees.
---

# Colab GPU / TPU (StepCOVNet)

Run StepCOVNet training and eval directly on Google Colab GPUs (`L4`, `T4`, `A100` standard-mem) and TPUs (`V5E1`, `V6E1` via `torch_tpu` / `torch_xla`) from WSL via `google-colab-cli` (`~/.local/bin/colab`) + private Google Drive (`~/.local/bin/rclone`, remote `gdrive:StepCOVNet`).

## Policies

- **Accelerator selection & generalized workload routing:**
  - **GPU priority (default):** **`L4 → T4 → local GPU → A100 (standard-mem only)`**. Prefer Colab `L4` first (then `T4`) so the user's local GPU stays free for other work. **`A100` is fine when needed, but NEVER request `A100 --high-mem`** — high-memory `A100` is overkill (`scripts/colab_run_remote.sh` automatically disables `--high-mem` for `A100`, and direct `colab new --gpu A100` calls must omit `--high-mem`).
  - **Generalized routing by workload properties (never hardcode arch names for future models):**
    | Workload Profile (measurable properties) | Target Accelerator | Why & Routing Rule |
    | --- | --- | --- |
    | **Static-shape, uniform control flow, large-chunk (`>=64`) dense matmuls** (no cuDNN RNNs, no dynamic shape branching per batch) | **`TPU V5E1` / `V6E1`** (`--extra-args "--device tpu"`) | `torch_tpu` `bfloat16` + `torch.compile(backend="tpu")` (`47 GiB` RAM) excels when XLA compiles once (`recompile=0, eager_fallback=0`). Keep cuDNN/short-step sequential recurrences off TPU. |
    | **Compute-dense or medium-VRAM graphs (`<=20 GiB`), dynamic control flow, multi-pass, or cuDNN RNNs** | **`Colab L4`** (`24 GiB`, `bf16`, default) | Highest accuracy-per-CU ROI; keeps dataset features cached in RAM (`max_data=0%`). Default home for steady-state compute-bound architectures & seeds. |
    | **Compact `fp16`-safe graphs (`<=12 GiB` peak VRAM)** | **`Colab T4`** (`--high-mem` default) | Lowest CU/hr (`1.24 CU/hr`) with high host RAM; ideal for compact `<=10–15M` `fp16` models without overflow. |
    | **`>20 GiB` VRAM scaling OR latency-critical exploratory first tests** | **`Colab A100`** (`--standard-mem` only) | Use for large-batch/wide scaling or fastest turnaround on brand-new hypotheses; once steady-state `med_gpu` on `A100` is within `~1.15×` of `L4`, reroute follow-up seeds to `L4`/`T4`. |
    | **Short (`<5m`) eval/soup/inference OR compute-dense `<=6.5 GiB` runs (`data <= 15%`, `0` WDDM spill)** | **Local WSL GPU** | Keep light, low-FLOP I/O-bound models (which hit `data > 15%` waiting on `/mnt/c` NTFS reads) and `>7 GiB` VRAM models (WDDM shared-memory spill) off local WSL onto RAM-cached Colab `L4`/`T4`. |
  - **Closed-loop rerouting (`audit_train_log_perf.py --strict`):** After the first run of any new architecture/shape, inspect `audit_train_log_perf.py --strict`: reroute immediately if `data > 15%` (move off `/mnt/c` to Colab RAM or increase FLOP/IO density), `recompile > 0` / `eager_fallback > 0` (move off TPU or pad/static-shape), or `A100` is under-saturated (`med_gpu` within `~1.15×` of `L4` -> shift follow-up seeds to `L4`/`T4`).
  - **Exclusive TPU device lock:** Never run interactive PyTorch TPU code in the Jupyter kernel on a Colab TPU session if reusing that session for detached training — `colab_run_remote.sh` spawns a detached worker process that fails with `/dev/accel0` busy if Jupyter holds PJRT open.
- **High-RAM default (`--high-mem`):** `scripts/colab_run_remote.sh` requests `--high-mem` by default for `T4` (pass `--standard-mem` only to opt out; `colab-cli` safely ignores `--high-mem` on single-shape accelerators like `L4`, and `colab_run_remote.sh` **automatically turns off `--high-mem` on `A100`**). Always keep high-RAM enabled on `T4` for >12 GB datasets (such as `300t/50v` at 16.5 GB) so features stay in RAM (~`21.5–22.0 s/ep` vs ~`71–75 s/ep` with lazy disk caching — ~3.3× faster) instead of adding `lazy_mert_cache_size` workarounds.
- **Launch autonomously (do not hand commands back):** Whenever `colab` (`~/.local/bin/colab`) and `rclone` (`~/.local/bin/rclone`) are present in the environment, sync datasets/code and launch Colab jobs directly yourself via `scripts/colab_run_remote.sh` without waiting to be asked or asking the user to run the command.
- **Colab CLI upgrades:** Following [command-log-hygiene.md](../../rules/command-log-hygiene.md), act on `[colab] A new version of Colab CLI is available` banners by running `~/.local/bin/colab update --install && ~/.local/bin/colab version` in place between polls or runs (`colab_run_remote.sh` retries transient poll hiccups so upgrades are safe without interrupting active jobs; never set `enable_update_check: false`).
- **Never push WIP code to GitHub for Colab.** Code is uploaded directly from the local working tree via `colab upload` (or mirrored privately to `gdrive:StepCOVNet/code/code.tar.gz`).
- **Keep credentials local:** `rclone`'s `client_secret` and `refresh_token` stay in `~/.config/rclone/rclone.conf` (`chmod 600`); `colab_run_remote.sh` only passes a short-lived `access_token` in memory during dataset streaming and immediately drops it.
- **Keep active sessions warm (`--idle-timeout 25`), stop idle VMs, & use `--max-poll-seconds 420`:** During active research or multi-run chains, pass `--idle-timeout 25` (recommended **20–30 min** auto-close window; implies `--keep` and auto-cancels whenever reused via `--reuse-session`) to avoid `~5–7 min` cold reboots and Colab `503` re-provisioning droughts (~`0.4–1.9 CU` max idle cost). For long runs, pass `--max-poll-seconds 420` and re-attach with `--attach`. At final session end / handoff (when no more runs are queued), verify `0 active VMs` with `~/.local/bin/colab --auth=oauth2 sessions` and check quota with `~/.local/bin/colab usage`.
- **Transient `503` provisioning persistence:** Never abandon a transiently congested accelerator tier (such as `A100` standard-mem or `L4`) after only 1–2 `HTTP 503` provisioning failures while parallel lanes are still busy training. Failed `503` provisioning costs `0 CU` — keep retrying cleanly on a `~2–3 min` cooldown (using the scheduler/event timer, never shell `sleep`, and actually invoking the timer/retry rather than only stating it in text) while other lanes run, and only fall back to chaining onto another warm session (`--reuse-session`) if capacity still has not opened when that session frees up.
- **MERT cache dtype:** Keep MERT caches saved as `float32` (never `float16`).
- **Low-verbosity logs; TensorBoard off by default:** `colab_run_remote.sh` filters per-step progress-bar spam (keeping only epoch summaries, checkpoint/eval lines, and errors) — report progress from those epoch lines and the final `eval_val_*.json` files. Final `events.out.tfevents.*` are pulled once at completion into `experiments/colab/<run_name>/tb/`. Pass `--live-tb` only when the user explicitly asks for live curves (syncs every ~60 s to `experiments/colab/<run_name>/tb/` and `MyDrive/StepCOVNet/live_tb/<run_name>/`). Do not start local TensorBoard daemons unless asked. On remote cloud VMs, never link `http://localhost:6006`/`6008`, never use `cloudflared`, and never tell the user to run Colab cells.

## Prerequisites (already installed in WSL)

| Tool | Path | Verify |
| ---- | ---- | ------ |
| `colab` (`google-colab-cli`) | `~/.local/bin/colab` (venv `~/.local/share/colab-cli-venv`, includes `keyrings.alt`) | `~/.local/bin/colab whoami` · `~/.local/bin/colab usage` |
| `rclone` | `~/.local/bin/rclone` (remote `gdrive:StepCOVNet`) | `bash scripts/colab_sync.sh check` |

If `rclone` fails with `invalid_grant` (expired or revoked OAuth token), refresh it from WSL with:

```bash
bash scripts/colab_sync.sh reconnect
```

### Cloud VM / Fresh Linux Bootstrap (when `~/.local/bin/colab` or `rclone` is missing)

Never claim you cannot launch Colab from a fresh cloud VM — run the one-command bootstrap script:

```bash
bash scripts/colab_cloud_bootstrap.sh
# Installs google-colab-cli (Python 3.13) + rclone + ~/.ssh/id_ed25519,
# configures rclone from --rclone-conf / ${STEPCOVNET_UPLOAD_DIR:-$HOME/upload}/rclone.conf /
# --rclone-token '<JSON>' (or auto-pulls MyDrive/StepCOVNet/.secrets/rclone.conf when `gdrive` CLI is available;
# pass --save-to-drive once to seed MyDrive/StepCOVNet/.secrets/rclone.conf).
```

If `colab` is not yet signed in, start the remote copy-paste OAuth flow (`PYTHONUNBUFFERED=1 PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring ~/.local/bin/colab --auth=oauth2 whoami`), hand the user the printed URL, and pipe their code to stdin. Once `rclone` is configured, `scripts/colab_run_remote.sh` streams directly from Drive → Colab at ~75–100 MB/s. Otherwise push via `--rclone-conf` / `--rclone-token` (or, where an optional `gdrive` CLI is installed, `gdrive readonly download` + `colab --auth=oauth2 ssh -s <name> -- 'tar -xf - -C /content/StepCOVNet/data' < archive.tar` — never `colab upload` on >100 MB archives).

## Dataset archives on Google Drive

Store base datasets and MERT feature caches as separate `.tar` archives under `gdrive:StepCOVNet/data_archives/` so Colab only streams and unpacks what a run needs (at ~75–100 MiB/s inside Google's network):

```bash
# Check what is already uploaded
bash scripts/colab_sync.sh status

# Upload base dataset once (use --meta-only for MERT-only runs: <15 MB, skips audio & mel)
bash scripts/colab_sync.sh push-data literature_fraxtil_orig --meta-only
# Or full base including audio/mel (for log-mel baselines):
bash scripts/colab_sync.sh push-data literature_fraxtil_orig --exclude-mert

# Upload a specific MERT feature cache once
bash scripts/colab_sync.sh push-data-glob \
  literature_fraxtil_orig \
  literature_fraxtil_orig__mert_l2_6_10_16 \
  '*.mert_l2_6_10_16.npy'
```

- **Stage-2 All-PAD fast stream (`15.29 GiB` vs `59 GB`):** For pure 2-foot dance-pad runs that exclude `mizuki_s_simfiles`, use `--datasets final_data__meta,final_data_pad__mert_l2_6_10_16,literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16` (`316` ITL + Vocaloid `.mert_l2_6_10_16.npy` files, `0` Mizuki — ~3× faster VM boot).

## Launching a Colab GPU / TPU run (automated, no browser needed)

```bash
bash scripts/colab_run_remote.sh \
  --session exp1 \
  --gpu L4 \
  --run-name itgpt_mert_fraxtil_orig_cosine64_l2_6_10_16_ema \
  --script scripts/train_itgpt_placement.py \
  --config configs/ddc/itgpt_mert_placement_fraxtil_orig_cosine64_l2_6_10_16_ema.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16 \
  --eval-cmd "python scripts/eval_itgpt_placement.py --config={CONFIG} --model_path={RUN_DIR}/best.pt --diagnose_grounding --output={RUN_DIR}/eval_val_grounding_best.json"

# Or target Colab TPU (Transformers / itgpt_transformer):
bash scripts/colab_run_remote.sh \
  --session exp-tpu \
  --tpu V5E1 \
  --run-name itgpt_mert_tpu \
  --script scripts/train_selection.py \
  --config configs/selection/itgpt_mert_pad_ft_fraxtil_orig.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16 \
  --extra-args "--device tpu"
```

Useful flags:
- `--gpu <L4|T4|A100>` — GPU accelerator tier (default `L4`; follow `L4 → T4 → local → A100` standard-mem priority; never pass `--high-mem` with `A100`).
- `--tpu <V5E1|V6E1>` — TPU accelerator tier for Transformer runs (overrides `--gpu`, omits `--high-mem`, pair with `--extra-args "--device tpu"`).
- `--standard-mem` — opt out of the default `--high-mem` VM shape (never use for `T4` >12 GB datasets; `--high-mem` is enabled by default and ignored on `L4`).
- `--provision-timeout <SEC>` — timeout for `colab new` provisioning (default `240`; prints redacted `colab.log` diagnostics on failure).
- `--live-tb` — opt-in live TensorBoard sync to `MyDrive/StepCOVNet/live_tb/<run_name>/` (off by default).
- `--extra-args "..."` — forwarded verbatim to the training script (e.g. `"--epochs=2 --steps_per_epoch=10"`).
- `--archive-models <best|all|none>` — archives outputs directly from Colab to `MyDrive/StepCOVNet/runs/<run_name>/` before VM shutdown (default: `best`, saving `best*.pt` + all logs/JSONs; pull any good model down to `experiments/colab/<run_name>/` later via `bash scripts/colab_sync.sh pull-runs <run_name>`).
- `--download-all` — also download model checkpoints directly to `experiments/colab/<run_name>/` immediately (default downloads only lightweight `*.log`, `*.txt`, `*.json`, `*.csv`, `*.md` locally while keeping checkpoints in Drive).
- `--keep` / `--idle-timeout <MIN>` / `--reuse-session` — keep a VM alive across back-to-back runs on the same unpacked dataset (`--datasets`, plus `/content/xla_cache` `XLA_PERSISTENT_CACHE_PATH` on TPU). Prefer `--idle-timeout 25` (`20–30 min`, which implies `--keep` and arms a detached auto-stop timer that cancels automatically on the next `--reuse-session` launch); `colab_run_remote.sh` also auto-reuses an already-active session with the same `--session` name, while stopping on exit unless `--keep` or `--idle-timeout > 0` is set. Always stop manually with `~/.local/bin/colab stop -s <session>` once no further runs are planned.
- **Pre-launch CUDA batching/cache check:** Before launching multi-model or long GPU inference, evaluation, or teacher-caching runs on Colab, inspect the CUDA dispatch path (cross-chart window/anchor batching for long charts and keeping CPU/host feature caches warm on `>=24 GiB` VMs) rather than stopping at the first surface symptom and burning cloud GPU time on single-chart loops.

## Parallel multi-accelerator code chains (L4, T4, TPU, Local, A100)

- **Verified concurrency limits on this account:** Colab caps at **1 concurrent session per accelerator type** (a 2nd `T4` or 2nd `L4` is refused with `precondition failed`), **but different accelerator types stack concurrently**:
  - **Priority 1 (Colab GPU):** `--gpu L4` (24 GiB, `2.33 CU/hr`, native `bf16`)
  - **Priority 2 (Colab GPU):** `--gpu T4` (15 GiB, `1.24 CU/hr`, `fp16`)
  - **Priority 3 (Colab TPU — Transformers):** `--tpu V5E1` (`47 GiB` host RAM, `bf16` + `compile`) / `--tpu V6E1`
  - **Priority 4 (local GPU):** local WSL GPU (check `nvidia-smi` for VRAM, free — leave free for user unless Colab lanes are busy or local is requested)
  - **Priority 5 (Colab GPU):** `--gpu A100 --standard-mem` (standard-mem ONLY, never `--high-mem`; `H100` is not entitled on this account).
  - Separate accelerator types stack cleanly across isolated `--session`, `--run-name`, and `--state-config /tmp/colab_exp_<name>.json` paths.
- For **parallel code-changing chains**, isolate each branch in its own `git worktree` (never let two sessions edit the same working directory):
  ```bash
  bash scripts/colab_worktree.sh create <name>        # creates ../StepCOVNet-exp-<name> on exp/<name>
  bash scripts/colab_worktree.sh list                 # shows worktrees + active Colab sessions
  bash scripts/colab_worktree.sh remove <name> --delete-branch
  ```
- Isolate each concurrent Colab session with a unique `--session`, `--run-name`, and `--state-config /tmp/colab_exp_<name>.json`. Pass `--idle-timeout 25` (recommended **20–30 min** warm-keep) on iteration 1 and `--reuse-session --idle-timeout 25` on follow-up iterations to reuse the unpacked dataset (and TPU `/content/xla_cache`) while automatically closing the VM if idle >25 min; explicitly stop all VMs at handoff (`0 active VMs`).
- `colab_run_remote.sh` uploads each worktree's own code directly via `colab upload`, so parallel branches never overwrite each other's code.

## Optional Drive code sync & notebook fallback

- `bash scripts/colab_sync.sh push-code` mirrors `pyproject.toml`, `src/`, `scripts/`, `configs/` to `gdrive:StepCOVNet/code/code.tar.gz` and updates `gdrive:StepCOVNet/notebooks/colab_runner.ipynb`.
- `bash scripts/colab_sync.sh pull-runs --logs-only` pulls notebook-based Drive runs into `experiments/colab/`.
