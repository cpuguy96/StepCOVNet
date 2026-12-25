---
name: wsl-gpu-stepcovnet
description: Runs StepCOVNet local WSL CUDA workloads (training, eval, generation, MERT/stems48/SSL extraction, and ad-hoc GPU probes) with single-tenant GPU scheduling and PyTorch CUDA libraries, or troubleshoots PyTorch seeing zero GPUs in WSL.
---

# WSL GPU (StepCOVNet)

## Windows development model

On Windows, **CPU work stays in the clone's Windows venv**; **CUDA work runs in WSL**. The repo clone can live on any drive or folder — dispatch code derives WSL paths from the current checkout, not from a fixed username or drive-mount path. See [python-env.md](../../rules/python-env.md) for Python executable overrides (`WSL_VENV`, `STEPCOVNET_WSL_PYTHON`, `STEPCOVNET_IN_WSL`, `STEPCOVNET_NO_WSL`).

- **Hardware-agnostic local GPU:** Never hardcode a specific local GPU model name or fixed VRAM/architecture assumptions in code, configs, tests, rules, or skills (the repo runs across different desktop and travel GPUs). Always detect VRAM and compute capability dynamically at runtime (`torch.cuda.get_device_properties`, `torch.cuda.get_device_capability`, `runtime.resolve_amp_dtype`); displaying the dynamically queried live GPU name (`torch.cuda.get_device_name`) in runtime logs/telemetry and historical experiment records is encouraged.

| Setting | Default | Override |
| ------- | ------- | -------- |
| WSL venv root | `$HOME/stepcovnet-venv-wsl` | `WSL_VENV` |
| WSL Python | `$WSL_VENV/bin/python` | `STEPCOVNET_WSL_PYTHON` |
| Repo root | cwd / script location | — |

Shell helpers share these via `scripts/wsl_common.sh`.

## Rule

On native Windows, **never** run CUDA/GPU training in the Windows venv. From **repo root** (project venv activated):

```text
python scripts/<script>.py <args>
```

when the script calls `wsl_gpu.maybe_dispatch_for_training` (or MERT `--device=cuda` dispatch).

Opt out (CPU-only/debug only — never for training, eval, or MERT): `STEPCOVNET_NO_WSL=1`.

## GPU scheduling (one job at a time)

The WSL GPU is **single-tenant** for the agent:

| Rule | Detail |
| ---- | ------ |
| **One GPU process at a time** | Do not start any second WSL CUDA process (training, `eval_*`, `generate.py`, `stems48`/SSL extraction, or ad-hoc GPU probes) while another GPU process is active — concurrent CUDA processes spill VRAM into WSL2 host RAM/swap. |
| **Busy-GPU fallback** | Never launch a second CUDA process while a GPU job is active — queue follow-up GPU work until `nvidia-smi` (both active compute PIDs and VRAM used, since `logs/gpu_wsl.lock` is per-clone) and `logs/gpu_wsl.lock` clear. Isolate lightweight WSL probes to CPU (`CUDA_VISIBLE_DEVICES=""` in the WSL shell or `--device=cpu`; native Windows `CUDA_VISIBLE_DEVICES=""` does not forward across `wsl.exe`) under [python-env.md](../../rules/python-env.md) RAM caps. |
| **Proactive non-GPU overlap** | While a multi-minute local GPU run (training, multi-suite eval, generation) is active in the background, **do not sit idle waiting** when safe non-GPU critical-path work remains. Automatically overlap: (1) CPU-only inspection of already-completed suite JSONs/logs (`[PERF WARNING]`, regressions, early fail-fast triage); (2) launching the read-only zero-context blind `pro` code audit on finished WIP diffs (`invoke_subagent`, `TypeName="research"`, `Model="pro"`); (3) RAM-bounded `CUDA_VISIBLE_DEVICES=""` static gates (`pre_submit.py --fast`) or `STEPCOVNET_PYTEST_WORKERS=2` CPU tests under [python-env.md](../../rules/python-env.md) (`>= 4 GiB` `MemAvailable` headroom); and (4) non-colliding docs/experiment prep. Park for reactive task completion only after safe non-GPU critical-path work is exhausted. |
| **GPU utilization & duty-cycle check** | On first telemetry of any multi-minute local CUDA train/eval/decode/harvest run, sample a SIGPIPE-safe multi-second series with active compute PIDs (`nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; for _ in 1 2 3 4 5 6; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader; sleep 1; done`; monitored by `tools/rsi_nvidia_smi.py` / `tools/rsi_hook_helpers.py` `LOW_GPU_UTIL`) and inspect stdout/JSON `perf_profile["warnings"]` (`[PERF WARNING] overhead>30pct`) — single snapshots miss sawtooths and inter-batch 0% flatlines. Never accept `< 75%` mean GPU util or a `0% <-> peak%` sawtooth/flatline with free VRAM as "steady" — cancel resumable runs (preserving atomic checkpoints), micro-profile CPU prep vs. GPU step vs. post-step CPU work, and fix mechanically before resuming: disk-cache and pre-warm cold audio/feature caches (`precompute_selection_aux`, `musicality_audio` disk cache, sequential reads over 9P instead of per-chart `mmap_mode="r"`), batch small Stage-2A forwards, scale length-bucketed batch size dynamically to live VRAM (`torch.cuda.get_device_properties(device).total_memory`, never hardcoding GPU models/GB), and overlap I/O prefetching asynchronously without Python GIL contention. |
| **Mid-loop mutation guard** | While a background GPU bash loop or multi-suite job is still spawning Python subprocesses (e.g., `eval_e2e_charts.py` across Suites 1–5), **do not edit `src/`, `scripts/`, or `configs/`** that subsequent subprocesses will import/read (treat code/config files as read-only until the loop exits or is cancelled to avoid mixed-version races). |
| **Before launching** | `assert_wsl_gpu_free_for_training()` checks `nvidia-smi` **and** `logs/gpu_wsl.lock` (`stepcovnet.core.wsl_gpu_lock`). Acquire the lock for ad-hoc GPU runs too so concurrent launches cannot race before CUDA init. Override: `STEPCOVNET_FORCE_GPU=1` (bypasses both `nvidia-smi` and lock; emergency only). |
| **Manual check** | `"${STEPCOVNET_WSL_PYTHON:-$HOME/stepcovnet-venv-wsl/bin/python}" -c "from stepcovnet.core import wsl_gpu; wsl_gpu.assert_wsl_gpu_free_for_training()"` |
| **After active GPU job exits** | Sequential offline decode/eval/probes on GPU (and deferred `src/`/`scripts/`/`configs/` edits) are fine once the active GPU job has exited. |

## Manual WSL (debugging or already inside WSL)

```bash
cd /path/to/your/clone   # any mount, e.g. /mnt/d/dev/stepcovnet
bash scripts/wsl_ensure_env.sh
source scripts/wsl_gpu_env.sh
export STEPCOVNET_IN_WSL=1
python scripts/<script>.py <args>
```

Without `source wsl_gpu_env.sh`, PyTorch may silently fall back to CPU.

## Fast native ext4 workspace (recommended on WSL2)

For maximum `git`, `pytest`, and I/O speed on WSL2, keep the repo on native ext4 (`$HOME/StepCOVNet`) instead of running tools directly on a `/mnt/*` Windows drive mount:

```bash
# Option 1 — migrate an existing Windows checkout and symlink heavy assets:
bash scripts/wsl_setup_ext4_workspace.sh

# Option 2 — fresh machine directly inside WSL ext4:
git clone https://github.com/cpuguy96/StepCOVNet.git "$HOME/StepCOVNet"
cd "$HOME/StepCOVNet" && bash scripts/wsl_setup_ext4_workspace.sh
```

`scripts/wsl_setup_ext4_workspace.sh` links any existing `data/`, `models/`, `models_wsl/`, `experiments/`, `output/`, `callbacks/`, `trained_models/`, and `training_data/` dirs (keeping them hidden via `.git/info/exclude`), configures `core.hookspath` and bidirectional local `stepcovnet.mirrorRepo` on both clones (so WSL `git commit` / `git merge` hooks `scripts/git_hooks/post-commit` and `post-merge` auto-fast-forward the clean peer clone without clobbering WIP), sets up the WSL venv, and prints the UNC path (`\\wsl.localhost\<Distro>\home\<user>\StepCOVNet`) for your Windows IDE.

### Reclaiming WSL2 `ext4.vhdx` space on Windows `C:\`

Deleting files inside WSL frees space in ext4 (`df -h /`) without shrinking `ext4.vhdx` on `C:\`. Before advising Windows compaction, measure live host state (`GetCompressedFileSize` for actual allocated bytes, root block device `dev=$(basename "$(findmnt -no SOURCE /)") && cat /sys/block/$dev/queue/discard_zeroes_data`, `wsl.exe --version`, `wsl.exe -l -v` for exact distro name, and `wsl.exe --help` for exact `--set-sparse` flags — some WSL versions require `--allow-unsafe`, others reject it). When `discard_zeroes_data=0`, never advise `diskpart compact vdisk` (it only compacts literal zero blocks and silently frees 0 GB on ext4); instead use the verified rebuild flow: confirm `C:` has enough free space for `backup.tar` (clear `pip`/`uv` caches if needed), ensure `[user]\ndefault=<user>` is in `/etc/wsl.conf`, `wsl --shutdown`, `wsl --export <Distro> <abs_backup.tar>`, verify exit 0 + `tar -tf <abs_backup.tar> >/dev/null` + expected size relative to `df -h /`, `wsl --unregister <Distro>`, `wsl --import <Distro> <new_dir> <abs_backup.tar> --version 2`, enable sparse per `wsl.exe --help`, verify `whoami` plus home/repo/venv intact, then delete `<abs_backup.tar>`.

## Placement & onset scripts

| Script | Track |
| ------ | ----- |
| `scripts/train_itgpt_placement.py` | ITGPT hierarchical transformer placement on Dataset B |
| `scripts/eval_itgpt_placement.py` | `M-slot48` F1 @ 0.5, max-F1, grounding & error breakdown |
| `scripts/train_ddcl_placement.py` | DDCL ConvLSTM 48-slot placement on Dataset A. Full split: on-demand `window_at_beat` in `stepcovnet.slot48.datasets`. |
| `scripts/eval_ddcl_placement.py` | `M-slot48` F1 @ 0.5 and max-F1 |
| `scripts/train_ddc_placement.py` | DDC C-LSTM placement on Dataset A |
| `scripts/eval_ddc_placement.py` | Hamming ±20 ms F-score_c / F-score_m |
| `scripts/train_selection.py` | Stage-2 step selection |
| `scripts/extract_mert_features.py --device=cuda` | MERT feature cache |

## Already inside WSL

`cd` to repo root, `bash scripts/wsl_ensure_env.sh` if needed, `source scripts/wsl_gpu_env.sh`, `export STEPCOVNET_IN_WSL=1`, use `python` — do not nest another `wsl` call.

## Console, TensorBoard, and rerun hygiene

- **Visible console + tee:** Stream train/eval/long jobs to a **visible terminal**; log-only redirect (`> logs/... 2>&1` or `*> logs/...`) is not OK. Capture via PowerShell or bash tee:

```powershell
& venv\Scripts\python.exe scripts/<script>.py <args> 2>&1 | Tee-Object -FilePath logs/<topic>_<run>.log
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

```bash
set -o pipefail
python scripts/<script>.py <args> 2>&1 | tee logs/<topic>_<run>.log
```

  Always enable `set -o pipefail` before `| tee` in bash so `SIGKILL` (`137`) / Python crashes are never masked by `tee`'s exit code `0`. In PowerShell, never combine `1> logs/out.json 2>&1 | Tee-Object ...` (file binds stdout before Tee and starves the terminal). If a tool backgrounds a job after timeout, keep the tee pipeline attached. Note that `exit_code: 1` from WSL stderr warnings is not failure by itself — read terminal or `logs/` output.
- **TensorBoard (launch when requested; off by default):** When the user asks for TensorBoard curves, launch `tensorboard --logdir <stage_tree>` (pointed at the **stage** tree below, never a single run folder) in a separate terminal **before/with training** and share the local URL (`http://localhost:6006/`). Otherwise skip TensorBoard by default and report progress from the tee'd console/log epoch lines:

| Stage | `callback_root_dir` | `--logdir` |
| ----- | ------------------- | ---------- |
| DDC placement | `callbacks/ddc/placement` | `callbacks/ddc/placement/logs` |
| DDCL placement | `callbacks/ddc/ddcl_placement` | `callbacks/ddc/ddcl_placement/logs` |
| ITGPT placement | `callbacks/ddc/itgpt_placement` | `callbacks/ddc/itgpt_placement/logs` |

  Log runs to timestamped `logs/{YYYYMMDD-HHMMSS}-{run}/` folders (never overwrite a shared `logs/train` root). On remote cloud VMs or Colab runs, use [colab-gpu-stepcovnet](../colab-gpu-stepcovnet/SKILL.md) live Drive sync instead of linking `localhost`.
- **Rerun path hygiene:** When rerunning or increasing epochs on an existing config, reuse the same `model_output_dir`, `callback_root_dir`, and log basename — do not invent `_epN` / `_run2` suffixes unless preserving a prior checkpoint is requested.
