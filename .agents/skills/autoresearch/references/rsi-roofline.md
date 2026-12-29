# Autoresearch RSI & Roofline Discipline

Applies to every accelerator lane (**GPU and TPU**), evaluation script, and outer-loop launcher (`scripts/colab_run_remote.sh`, `eval_*.py`, CPU tests). Treat launcher flags, dataset bundles, compile caches, and synthetic test budgets as optimizable levers, never fixed constraints.

## End-to-end `dispatch -> next dispatch` speedups

- **Optimize any `>5 min` bottleneck in parallel:** Profile outer infra (`--idle-timeout 25` + `--reuse-session` warm VM reuse, minimal `--datasets` streaming, persistent `/content/xla_cache`, Inductor cache) and inner loops (epoch time, free-run decoding, teacher caching, ensemble sweeps).
- **Offline multi-model caching / prep jobs (`>5 min`, e.g., `scripts/cache_*.py`, `scripts/extract_*.py`):** Apply the same upfront roofline & scheduling audit as training loops — never treat them as throwaway helpers: (1) persist content-keyed per-model shards (`--shard_dir`) instead of `TemporaryDirectory()` and pre-cache frozen/unchanged release inputs ahead of time in parallel with upstream training so only newly trained models run later, and (2) overlap CPU/disk `selection_aux` warmup of item `i+1` on a background thread (`--prefetch_next_aux`) whenever feature suffix/radius changes while the GPU scores item `i`.
- **Keep unit tests `<15s` per module & filter with `-k` during OOF sweeps:** Wrap CPU-only runs (`pre_submit.py --fast`, `pyright`, multi-module `pytest`, CPU OOF sweeps) in `flock /tmp/stepcovnet_cpu_tests.lock env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ...`, and keep local CUDA GPU evals/benchmarks behind `flock /tmp/stepcovnet_gpu.lock ...` so long GPU evals never block fast CPU tests. **CPU mutex `-k` rule during OOF sweeps:** while a CPU OOF sweep holds `/tmp/stepcovnet_cpu_tests.lock` (or runs alongside tests), always pass targeted `pytest -k <test>` (never full-suite runs) and keep each single-module test `<15s`.

## Hardware roofline audit (never stop at high `train %`)

Inside `train %`, benchmark every run against peak hardware capability:

1. **`data_wait_s` vs `gpu_compute_s`:** `>30%` CPU data-wait is P0 (`>15%` triggers perf-audit `WARN`).
2. **Silicon MFU & H2D PCIe `GB/ep`:** Grade epoch time against `<15%` silicon MFU vs peak device TFLOPS and H2D `GB/ep` (never stop at `data_wait_s < 30%` or prior-run deltas); pre-pool redundant audio frames and use **R-Drop encoder deduplication** (sharing the frozen/deterministic encoder forward pass once across both R-Drop views rather than running the encoder twice, plus `fuse_rdrop_batch` for decoder heads).
3. **Supervised-token ratio, compilation & fused-kernel libraries:** Fix `1/ctx` wasted passes (multi-target windows over single-step passes), verify `compile_model=True` / `bf16` tensor-core readiness on GPU/TPU, and check established fused-kernel libraries (`SDPA`, `fla-core` / `flash-linear-attention`, fused `AdamW`) upfront as optional CUDA fast-paths with exact pure-PyTorch CPU/TPU fallbacks — implementing and verifying safe wins immediately rather than offering/suggesting them.
4. **Cross-tier scaling & speedup-flag propagation:** Check `A100` vs `L4` vs `T4` epoch scaling (`<1.8x` signals a host/H2D bottleneck) and verify cloned configs preserve `fuse_rdrop_batch`, `ddcl_steps_per_chart`, `ddcl_target_steps`, `tpu_sync_every_steps`, and `early_stopping_patience`.

## Dynamic performance ratchet (thresholds are backstops, never "fast enough")

- Static bounds (`60s`, `50% util`, `>5m`) only catch gross bottlenecks — on *every* run inspect `ms/step`, `samples/s`, `gpu_util`, and `vs_best` to see if hot paths can be pushed even lower, even when passing all static checks.
- Once optimized to a new floor, `scripts/audit_train_log_perf.py` automatically scans comparable sibling runs (`same stage + device + gpu_name + ~params`, or `--baseline`) and flags `perf_regression(+XX%_vs_<best>)` on any `>20%` slowdown vs that fastest floor — fix tick-ups immediately even far below `60s`.

## Live watchdog & Blocking Perf-Audit Auto-Fix Gate

- **No passive waiting:** Never park blindly until long runs finish. `scripts/colab_run_remote.sh` now runs `scripts/audit_train_log_perf.py` automatically after Ep 2 and at run completion, and Stage-1/Stage-2 trainers emit `[perf-meta]` + Ep-2 `[perf-steady]` (`ms/step`, `samples/s`, `gpu_util_pct`). Still abort clearly dominated/overfitting runs early, hot-resume (`resume: true` / `init_weights_path`) slow runs onto landed perf patches when savings exceed `~10 min`, and dispatch `coder-perf` immediately on roofline gaps.
- **Blocking Perf-Audit Auto-Fix Gate:** Treat every `scripts/audit_train_log_perf.py` `WARN` (`steady_gpu>60s`, `cuda_fp32`, `cuda_uncompiled`, `low_gpu_util<50%`, `val>gpu`, `data>15%`, `recompile_limit`, `eager_fallback`, `ep1_val>180s`, `ep1_gpu>600s`, `TPU steady-state>110s`) or live Ep 1 stall `>180s` as a blocking auto-fix trigger — isolate CPU/H2D vs GPU compute (e.g. raw vs raw+EMA val) and land a fix patch before launching the next wave on that model family.
