---
description: Local Python executable selection (Windows venv vs local WSL CUDA), portable repo-relative paths, WSL2 /mnt/* 9P EIO autonomous ext4 recovery, local host RAM headroom & offline-only execution (no external APIs), multi-worker pytest RAM caps, and _tmp/logs scratch hygiene. Apply when running local Python, pytest, lint, local ML/audio probes, creating local temp/log files, or hitting WSL /mnt/* EIO / OOMs; skip for remote Colab launches (colab-gpu-stepcovnet).
trigger: model_decision
---

# Python environment and portable paths

## Python & GPU executables

| Environment | Executable & usage | Notes |
| ----------- | ------------------ | ----- |
| **Native Windows CPU** (`pytest` non-torch, docs, lint, CPU scripts) | `venv\Scripts\python.exe` from **repo root** | Never use bare `python`, `pytest`, or `pip` from PATH. Has no `torch` (`pre_submit.py` blocks `--skip-tests`-off runs without `torch`). |
| **Windows → WSL CUDA** | `venv\Scripts\python.exe scripts/<script>.py` | Scripts with `wsl_gpu` auto-dispatch to WSL and translate the current clone path. Never set `STEPCOVNET_NO_WSL=1` for training, eval, or MERT (silently forces CPU). |
| **Direct WSL CUDA & Full CI Mirror** | `"${STEPCOVNET_WSL_PYTHON:-$HOME/stepcovnet-venv-wsl/bin/python}"` | Has both CUDA `torch` AND `[dev]` (`pytest`, `pytest-xdist`, `ruff`, `pyright`, `nbmake`); run `bash scripts/wsl_ensure_env.sh` + `source scripts/wsl_gpu_env.sh` and `export STEPCOVNET_IN_WSL=1`. Use this for `pre_submit.py` full-suite CI parity. |
| **Linux / Cloud VM** | Activated project venv (or bootstrapped Python) | Run from repo root. |

## Portable paths & scratch hygiene

- **Never commit machine-specific paths** (absolute Windows or WSL user-home / drive-mount paths) in tracked files; use repo-relative paths (`data/final_data`, `models_wsl/`, `callbacks/`).
- **WSL2 fast native ext4 workspace:** On WSL2, clone/migrate the repo to native ext4 (`$HOME/StepCOVNet`) via `bash scripts/wsl_setup_ext4_workspace.sh` (avoids `/mnt/*` 9P overhead and auto-symlinks shared heavy asset dirs).
- **WSL2 `/mnt/*` 9P `EIO` autonomous recovery & `pytest` RAM caps:** When `/mnt/*` `git` or `git-credential-manager.exe` returns `Input/output error` (`EIO`), NEVER stop to tell the user to run `wsl --shutdown` — immediately re-test `timeout 10 "/mnt/c/Program Files/Git/mingw64/bin/git-credential-manager.exe" --version` and `GIT_TERMINAL_PROMPT=0 git -C "$HOME/StepCOVNet" ls-remote origin`, then pivot integration, commits, and pushes autonomously onto a clean native-ext4 clone (`dest="$HOME/StepCOVNet-<topic>"; git clone --shared "$HOME/StepCOVNet" "$dest" && git -C "$dest" remote set-url origin "$(git -C "$HOME/StepCOVNet" remote get-url origin)" && git -C "$dest" fetch origin`). In multi-agent / `/swarm` WSL2 runs — or whenever `MemAvailable` is tight or another GPU job is active — ban `pytest -n auto` in targeted runs (single-process only) and cap full-suite `pre_submit.py` with `STEPCOVNET_PYTEST_WORKERS=2` (plus `CUDA_VISIBLE_DEVICES=""` inside WSL if a GPU job is running) so concurrent PyTorch workers never trigger WSL2 OOM kills.
- **Local host RAM headroom & offline-only execution (zero external APIs):** Never assume local RAM or CUDA is idle from `torch.cuda.is_available()` alone. Before any heavy local PyTorch/ML/audio run or ad-hoc probe, check `free -h` / `/proc/meminfo` `MemAvailable` (abort preflight if `< 4 GiB`) and check single-tenant GPU state per [wsl-gpu-stepcovnet](../skills/wsl-gpu-stepcovnet/SKILL.md). Keep total process+worker RSS `<= min(0.5 * MemAvailable, MemAvailable - 4 GiB)` (`>= 4 GiB` free headroom): use `num_workers=0`, `pin_memory=False`, bounded threads, fixed-duration window chunking (`batch_size=1` on CPU/RAM-tight/`eager`-attention probes), sequential subprocesses for multi-model probes so OS arenas reclaim (`del` + `gc.collect()` + `torch.cuda.empty_cache()`), and an in-script `MemAvailable`/RSS abort guard. Keep local generation, training, eval, extraction, and probes 100% offline (**no external inference/model/lyrics APIs**): set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1`, `local_files_only=True`, and resolve all non-HF loaders (`torch.hub` local/direct checkpoint paths or `skip_validation=True`, `HDemucs`, `Beat This!`, `timm`) strictly from local cache with zero outbound API/network calls.
- **Temp & capture paths:** Put disposable scratch under `_tmp/<topic>/` (delete when done) and command captures under `logs/<topic>_<run>.log`. Never create `tmp_*` or `_tmp_*` files at repo root or commit scratch artifacts.
