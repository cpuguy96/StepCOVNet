---
name: colab-gpu-stepcovnet
description: Launches and manages StepCOVNet accelerated training runs on Google Colab GPUs and TPUs (GPUs L4 → T4 → local GPU → A100 standard-mem only, never A100 --high-mem, plus TPU V5E1 only — never V6E1 — for static-shape dense-matmul workloads, routed by general workload properties & perf-audit feedback) via google-colab-cli and private Google Drive (rclone), including fresh cloud-VM bootstrap, autonomous launch without pushing WIP code, optional Drive TensorBoard sync (off by default, never localhost on remote VMs), VM cleanup, and parallel worktrees.
---

# Colab GPU / TPU (StepCOVNet)

Run StepCOVNet training and eval on Google Colab GPUs (`L4`, `T4`, `A100` standard-mem) and TPU (`V5E1` only, never `V6E1`) via `google-colab-cli` (`~/.local/bin/colab`) + Drive (`~/.local/bin/rclone`, remote `gdrive:StepCOVNet`).  
For WSL/cloud bootstrap, expired-token refresh (`bash scripts/colab_sync.sh reconnect`), Drive dataset sync (`colab_sync.sh`), and parallel git worktrees (`colab_worktree.sh`), see [references/bootstrap-and-sync.md](references/bootstrap-and-sync.md).

## Policies

- **Accelerator priority:** **`L4 -> T4 -> local GPU -> A100 (standard-mem only)`**. **NEVER request `A100 --high-mem`** (`colab_run_remote.sh` disables it automatically; direct `colab new --gpu A100` calls must omit `--high-mem`).
- **Generalized workload routing (route by workload properties, never hardcode future arch names):**

| Workload profile | Target | Why & rule |
| --- | --- | --- |
| Static-shape, uniform control flow, large-chunk (`>=64`) dense matmuls (no cuDNN RNNs) | **`TPU V5E1` only** (`--tpu V5E1 --extra-args "--device tpu"`, never `V6E1`) | `torch_tpu` `bf16` + `torch.compile(backend="tpu")` (`47 GiB` RAM) when `recompile=0, eager_fallback=0`. Never hold PJRT open in interactive Jupyter kernels when reusing the session for detached runs. |
| Compute-dense or `<=20 GiB` VRAM, dynamic branching, multi-pass, or cuDNN RNNs | **`Colab L4`** (`24 GiB`, default) | Best accuracy/CU ROI; RAM-caches features (`max_data=0%`). |
| Compact `fp16`-safe graphs (`<=12 GiB` VRAM) | **`Colab T4`** (`--high-mem` default) | Lowest CU/hr (`1.24`); **keep `--high-mem` for T4** (omit `--high-mem` on A100) on `>12 GB` datasets (`16.5 GB` `300t/50v`, ~3.3x faster per epoch in RAM — never fall back to standard-RAM T4 + `lazy_mert_cache_size` disk workarounds). |
| `>20 GiB` scaling or fastest exploratory check | **`Colab A100`** (`--standard-mem` only) | Reroute follow-up seeds to `L4`/`T4` once `A100` `med_gpu` is within `~1.15x` of `L4`. |
| `<5m` eval/soup or compute-dense `<=6.5 GiB` (`data <= 15%`, `0` WDDM spill) | **Local WSL GPU** | Move I/O-bound (`/mnt/c`) or `>7 GiB` jobs to Colab RAM. |

- **Closed-loop rerouting, resilient monitoring & Ep 2–3 perf triage:** Follow [rsi-roofline.md](../autoresearch/references/rsi-roofline.md) (silicon MFU `<15%`, H2D `GB/ep`, R-Drop dedup, `<15s` unit-test `-k` / `flock` rules). Always launch `python3 scripts/watch_run_perf.py <task_log> --stall-seconds 600` in the background alongside long runs so any new `[PERF WARNING]` / `data>15%` / `gpu_util<75%` / `LOG_STALL` / OOM wakes you within 15s, and **immediately re-attach strict unmuted `watch_run_perf.py` whenever a prior watcher exits 1 on an anomaly and training continues** (or relaunch on the resumed run) so no active run ever goes unwatched — **never add or pass tag-suppression/ignore flags (e.g. `--ignore-tags`) to `watch_run_perf.py` to mute live `[PERF WARNING]` or anomaly alerts** (silencing hides worsening stalls or new subsystem warnings before OOM; either patch and resume cleanly from `last.pt` or keep strict unmuted monitoring active). Wrap every `colab exec` diagnostic probe in an explicit OS `timeout --kill-after=5 <sec>` with `-f <tmp_py>` (or `bash scripts/colab_probe.sh`, never bare `colab exec` or invalid `-c` / unbounded heredocs — `google-colab-cli` zombie-hangs indefinitely after `RuntimeError: Connection was lost.`), and set `NotificationTimeoutSeconds` on async diagnostic commands. Run `scripts/audit_train_log_perf.py --strict` immediately at **Epoch 2–3** (never wait for run end) whenever `[PERF WARNING]`, `steady_gpu > 60s`, `ep1_gpu > 600s`, `low_gpu_util < 75%`, `data > 15%`, `recompile > 0` / `eager_fallback > 0`, or an under-saturated `A100`/`L4` appears — **never report an epoch as "clean" or healthy from improving `val_loss`, decent `gpu_util`, or beating a slow legacy baseline while any `[PERF WARNING]` is present, and never dismiss low GPU util as a sampling glitch**. Diagnose root causes immediately before burning remaining epochs or launching follow-ups: for `data > 15%` (especially on `--reuse-session` VMs), inspect live free disk vs the `15 GiB` `MIN_BEAT_CACHE_FREE_BYTES` floor, `mert_beats_cache` SSD hit state, and multi-threaded song prefetching; for `steady_gpu > 60s` or `ep1_gpu > 600s`, profile per-submodule ms/step on the live GPU (checking uncompiled blocks/loops such as eager `BiDelta` chunk loops, `dynamic=None` Ep-1 double-compilation on variable-length sequences, and `conv`/`ffn` compile coverage) and scale 8 GiB-cloned `batch_size=2, gradient_accumulation_steps=2, steps_per_epoch=1000` configs to math-equivalent `batch_size=4, gradient_accumulation_steps=1, steps_per_epoch=500` on 24–40 GiB `L4`/`A100` when VRAM allows. When a high-ROI fix eliminates a `>15%` data stall or multi-tens-of-seconds GPU bottleneck early in a long run, patch and resume cleanly from `last.pt` with before/after verification instead of letting 20+ stalled epochs burn CU.
- **Launch autonomously:** Run `scripts/colab_run_remote.sh` directly when tools exist — never ask the user to run Colab cells or push WIP code to GitHub (upload goes via `colab upload`; `rclone` secrets stay local with short-lived in-memory tokens).
- **Keep sessions warm & clean up:** Pass `--idle-timeout 25` (`20–30 min`, implies `--keep` and auto-cancels on `--reuse-session`) on `colab_run_remote.sh` and `--keep` / `--reuse-session` on `colab_mint_teacher_sharded.sh` (which shares `.unpacked_<stem>` SSD markers with `colab_run_remote.sh`) to avoid `~5–14 min` cold boots and reuse unpacked `--datasets` + TPU `/content/xla_cache`. Before launching or retrying any large (`>= 10 GB`) Colab dataset/mint job, audit Drive archive sizes and dtypes (`rclone ls gdrive:StepCOVNet/data_archives/`), shrink legacy `float32` non-MERT archives (e.g. MuQ) to `float16` when models load `float16` (keep MERT `float32`), and stream disjoint Drive archives concurrently (`COLAB_ARCHIVE_WORKERS=3`) to bypass per-file-ID throttling. Pass `--max-poll-seconds 420` and `--attach` for long runs. Stop VMs explicitly (`~/.local/bin/colab stop -s <session>`) at handoff so `colab --auth=oauth2 sessions` reports `0`.
- **No-idle parallel pipelining:** Never sit idle waiting passively on a single background Colab run when independent work exists — proactively pipeline non-conflicting work without waiting for the user to ask. While a remote VM trains, immediately put idle resources to work in parallel: local GPU tasks (pulling/evaluating/caching already-completed checkpoints, pre-flight MetaStacker/ensemble previews, sample generation, `audit_train_log_perf.py --strict`), other free Colab tiers (`TPU V5E1` / `T4` / `A100 --standard-mem` for orthogonal families or follow-up seeds), and local code/test/config/hygiene prep for the next wave.
- **Transient `503` retries, TPU re-probing & CLI updates:** Failed `503` provisioning costs `0 CU` — keep retrying on a `~2–3 min` scheduler/timer cooldown (never shell `sleep`) while parallel lanes run, and **only fall back to chaining onto another warm session (`--reuse-session`) if capacity still has not opened when that session frees up**. Falling back to `A100`/`L4`/`T4` due to transient `503`s, timeouts, or temporary Drive/auth blockers **never permanently retires `TPU V5E1`**: always check `~/.local/bin/colab --auth=oauth2 sessions` and stop any orphaned `[?]` TPU endpoint (`~/.local/bin/colab --auth=oauth2 stop -s <endpoint>`) left by prior timeouts, re-probe `--tpu V5E1 --extra-args "--device tpu"` on subsequent static-shape dense-matmul waves/seeds (and immediately after blockers clear) rather than leaving follow-ups pinned to a warm `A100 --reuse-session`, and stop the idle `A100` fallback (`stop -s <a100_session>`) once `V5E1`/`L4` takes over. Upgrade safely in-place between polls (without killing active jobs) on `Colab CLI is available` banners per [command-log-hygiene.md](../../rules/command-log-hygiene.md) (`~/.local/bin/colab update --install` and verify with `~/.local/bin/colab version`, never `enable_update_check=false`).
- **CUDA compilation (`torch.compile`):** Enable `"jit_compile": true` (Stage-1) / `"compile_model": true` (Stage-2) or `--compile` on Linux CUDA training runs (Colab `L4`/`T4`/`A100` & WSL CUDA) — Stage-1 selective compilation (`compile_placement_blocks`) and persistent TorchInductor caches are safe across Stage-1/Stage-2 families, and `scripts/colab_run_remote.sh` auto-enables `--compile` on Colab GPU unless `--no-compile` is explicitly passed for debugging. Never clone stale `"jit_compile": false` templates onto GPU runs, and triage `[PERF WARNING] CUDA training running uncompiled eager` (`cuda_uncompiled`) before launching follow-ups.
- **MERT & TensorBoard:** Keep MERT caches `float32` (never `float16`). **Report progress from epoch lines / eval JSONs**; TensorBoard is off by default (`--live-tb` only if asked); pull final `tfevents` into `experiments/colab/<run_name>/tb/` and never link `localhost:6006`/`6008` or `cloudflared` on remote VMs.

## Launching a run

```bash
bash scripts/colab_run_remote.sh \
  --session exp1 \
  --gpu L4 \
  --run-name itgpt_mert_fraxtil_orig_cosine64_l2_6_10_16_ema \
  --script scripts/train_itgpt_placement.py \
  --config configs/stage1/itgpt_mert_placement_fraxtil_orig_cosine64_l2_6_10_16_ema.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16 \
  --eval-cmd "python scripts/eval_itgpt_placement.py --config={CONFIG} --model_path={RUN_DIR}/best.pt --diagnose_grounding --output={RUN_DIR}/eval_val_grounding_best.json"
```

```bash
# TPU Transformer example:
bash scripts/colab_run_remote.sh \
  --session exp-tpu \
  --tpu V5E1 \
  --run-name itgpt_mert_tpu \
  --script scripts/train_selection.py \
  --config configs/baselines/itgpt_mert_pad_ft_fraxtil_orig.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16 \
  --extra-args "--device tpu"
```

Key flags: `--gpu <L4|T4|A100>`, `--tpu V5E1` (`V5E1` only; `V6E1` rejected), `--standard-mem`, `--no-compile` (Colab GPU training scripts auto-enable `--compile` by default), `--provision-timeout <SEC>` (default `240`), `--live-tb`, `--extra-args "..."`, `--archive-models <best|all|none>` (default `best` -> `MyDrive/StepCOVNet/runs/<run_name>/`; pull with `bash scripts/colab_sync.sh pull-runs <run_name>`), `--download-all`, `--keep`, `--idle-timeout <MIN>`, `--reuse-session`. Before long GPU inference/eval/teacher runs, inspect the CUDA dispatch path before provisioning (ensuring cross-chart window/anchor batching for long charts — never single-chart loops — and keeping CPU/host caches warm on `>=24 GiB` cloud VMs).
