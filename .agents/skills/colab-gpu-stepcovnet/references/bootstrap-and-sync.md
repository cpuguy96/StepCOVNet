# Colab Bootstrap, Drive Dataset Sync & Worktrees

Companion reference to [SKILL.md](../SKILL.md) for environment setup, Google Drive dataset streaming, and parallel git worktrees.

## Prerequisites (already installed in WSL)

| Tool | Path | Verify |
| --- | --- | --- |
| `colab` (`google-colab-cli`) | `~/.local/bin/colab` (venv `~/.local/share/colab-cli-venv`) | `~/.local/bin/colab whoami` · `~/.local/bin/colab usage` |
| `rclone` | `~/.local/bin/rclone` (remote `gdrive:StepCOVNet`) | `bash scripts/colab_sync.sh check` |

If `rclone` fails with `invalid_grant`, refresh from WSL: `bash scripts/colab_sync.sh reconnect`.

## New Machine / Travel Laptop Bootstrap (Autonomous)

When the user asks to set up a new computer or sync their StepCOVNet workspace/evals/models from Drive, **execute the bootstrap autonomously** (never hand the user setup commands to run themselves; only pause for interactive OAuth sign-in if Drive or Colab credentials are not yet configured):

```bash
bash scripts/colab_cloud_bootstrap.sh
python3 scripts/workspace_drive_sync.py --init
```

- Runs cleanly on plain system `python3` with **zero PyTorch/venv required** (`sync_generation_models.py` is pure stdlib).
- Two-way syncs `gdrive:StepCOVNet/workspace_sync/` for `.agents/` evals (`/rules/evals/**.json`, `/skills/*/evals/**.json`), `experiments/meta/`, and `logs/agent_evals/` — **explicitly excluding `output/`, `data/`, and `.git/`**.
- Pulls and SHA-256-verifies released checkpoints into `models/release/` (`scripts/sync_generation_models.py --pull`), activates tracked git hooks (`core.hooksPath = scripts/git_hooks`) + repo-local `stepcovnet.driveSync = true` (detached background sync on commits/merges + preset weight auto-pull when `configs/generation/*.json` changes), and installs the 10-minute `systemd --user` timer (`--skip-timer` on non-systemd hosts such as macOS or native Windows).
- Verify with `python3 scripts/workspace_drive_sync.py --status` and `python3 scripts/sync_generation_models.py --verify`; upload any local-only `experiments/colab/` runs append-only via `python3 scripts/workspace_drive_sync.py --push-local-runs`.

## Fresh Cloud VM / Linux Bootstrap

When `~/.local/bin/colab` or `rclone` is missing, bootstrap directly instead of claiming Colab is unavailable:

```bash
bash scripts/colab_cloud_bootstrap.sh
```

Supports `--rclone-conf`, `${STEPCOVNET_UPLOAD_DIR:-$HOME/upload}/rclone.conf`, `--rclone-token '<JSON>'`, or auto-pulling `MyDrive/StepCOVNet/.secrets/rclone.conf` (`--save-to-drive` seeds it). If `colab` needs OAuth, run `PYTHONUNBUFFERED=1 PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring ~/.local/bin/colab --auth=oauth2 whoami` and pipe the user's code to stdin. Never use `colab upload` on `>100 MB` archives — stream via Drive (`rclone`, ~75–100 MB/s) or `ssh` tar pipe.

## Dataset archives on Google Drive

Store base datasets and MERT caches separately under `gdrive:StepCOVNet/data_archives/`:

```bash
bash scripts/colab_sync.sh status
bash scripts/colab_sync.sh push-data literature_fraxtil_orig --meta-only
bash scripts/colab_sync.sh push-data-glob \
  literature_fraxtil_orig \
  literature_fraxtil_orig__mert_l2_6_10_16 \
  '*.mert_l2_6_10_16.npy'
```

- **Stage-2 All-PAD fast stream (`15.29 GiB` vs `59 GB`):** Pass `--datasets final_data__meta,final_data_pad__mert_l2_6_10_16,literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16` (`316` pure-PAD files, ~3x faster boot).
- **Feature-homogeneous split sharded KD minting (`21.5 GB` vs `43 GB` per VM):** When minting mixed MERT+MuQ Stage-2 KD teachers via `scripts/colab_mint_teacher_sharded.sh`, split into two feature-homogeneous manifests (MERT-only on `--lanes T4 --top-k 256 --session-prefix kdmert`, MuQ-only on `--lanes L4 --top-k 256 --session-prefix kdmuq`) so each VM streams only its own feature family, then merge locally in ~3s with `scripts/cache_selection_teacher_logits.py --merge_shards ... --shard_weights <w_mert> <w_muq> --top_k 64 --dataset_config <cfg>` before `bash scripts/colab_sync.sh push-data <teacher_dir>`.

## Parallel multi-accelerator chains & git worktrees

Colab gates **`variant=GPU`** (`L4`, `T4`, `A100` standard-mem) and **`variant=TPU`** (`V5E1` TPU only — never `V6E1`) in **separate concurrent pools**, so **`1` active GPU session + `1` active `TPU V5E1` session stack concurrently**. Probing a 2nd GPU tier (`L4`/`T4`/`A100`) while one GPU VM is active typically returns `HTTP 412` on standard accounts and does **not** confirm a single-session cap or block provisioning a concurrent `TPU V5E1` VM (always inspect `colab --auth=oauth2 sessions` / `usage` for orphaned `[?]` endpoints too).

- Give each concurrent run a unique `--session`, `--run-name`, and `--state-config "$HOME/.cache/stepcovnet/colab_sessions/<name>.json"`.
- Isolate parallel code-changing chains in separate worktrees (`colab_run_remote.sh` uploads the calling worktree):

```bash
bash scripts/colab_worktree.sh create <name>
bash scripts/colab_worktree.sh list
bash scripts/colab_worktree.sh remove <name> --delete-branch
```

## Optional Drive code sync & notebook fallback

- `bash scripts/colab_sync.sh push-code` mirrors `pyproject.toml`, `src/`, `scripts/`, `configs/` to `gdrive:StepCOVNet/code/code.tar.gz`.
- `bash scripts/colab_sync.sh pull-runs --logs-only` pulls notebook-based Drive runs into `experiments/colab/`.
