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
| **Busy-GPU fallback** | When a GPU job is active, wait sequentially until `nvidia-smi` (both active compute PIDs and VRAM used, since `logs/gpu_wsl.lock` is per-clone) and `logs/gpu_wsl.lock` clear, or isolate lightweight probes to CPU inside WSL (`CUDA_VISIBLE_DEVICES=""` in the WSL shell or `--device=cpu`; native Windows `CUDA_VISIBLE_DEVICES=""` does not forward across `wsl.exe`) under [python-env.md](../../rules/python-env.md) RAM caps. |
| **Before launching** | `assert_wsl_gpu_free_for_training()` checks `nvidia-smi` **and** `logs/gpu_wsl.lock` (`stepcovnet.core.wsl_gpu_lock`). Acquire the lock for ad-hoc GPU runs too so concurrent launches cannot race before CUDA init. Override: `STEPCOVNET_FORCE_GPU=1` (bypasses both `nvidia-smi` and lock; emergency only). |
| **Manual check** | `"${STEPCOVNET_WSL_PYTHON:-$HOME/stepcovnet-venv-wsl/bin/python}" -c "from stepcovnet.core import wsl_gpu; wsl_gpu.assert_wsl_gpu_free_for_training()"` |
| **After active GPU job exits** | Sequential offline decode/eval/probes on GPU are fine once the active GPU job has exited. |

CPU-only scripts (lint, config edits, native Windows non-torch pytest) may run while a GPU job is active; inside WSL (`stepcovnet-venv-wsl` has CUDA `torch`), run concurrent `pytest`/`pre_submit.py` with `CUDA_VISIBLE_DEVICES=""` and [python-env.md](../../rules/python-env.md) RAM headroom + `STEPCOVNET_PYTEST_WORKERS=2` caps.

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
