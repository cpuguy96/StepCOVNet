---
description: Proactively detect and fix actionable warnings, CLI update banners, deprecations, silent fallbacks, and runtime anomalies in command, training, test, or CI logs—even on exit code 0. Apply whenever inspecting shell/command output, background task logs, training logs, or CI runs.
trigger: model_decision
---

# Command and log hygiene

- **Never ignore actionable signals on `exit 0`:** When reading any command stdout/stderr, background task log, training log, test output, or CI run, scan beyond exit code and target metrics for:
  - **Tool/CLI/CI notices:** available CLI upgrades (`new version ... available`), outdated hooks, or GitHub Actions / runtime deprecation notices.
  - **Silent perf or config regressions:**
    - *Training (`GPU`/`TPU`):* run `scripts/audit_train_log_perf.py --strict`; flag `compile=False`, `recompil*`, eager/CPU fallback, `data_wait > 15%`, steady GPU `>60s` (`data_wait ~0` — profile bottleneck and sweep sibling model modules), or `>20%` slowdown vs prior best.
    - *Inference / E2E generation:* inspect `perf_profile` (`[PERF WARNING]`); flag `gen_sec_per_song > 30s`, `>15 ms/step`, serial `B=1` pack loops, `fp32` CUDA eval, or uncached `supports_freerun_cache=False` fallbacks. Sanity-check per-song stage rates (`beat_track_s`, `stage1_s`, `stage2_s` vs clean single-song baselines) and check GPU VRAM pressure / WDDM shared-RAM spillover (unbounded CUDA Graph caches or interleaved multi-stage residency) on any `[PERF WARNING]` or multi-minute run instead of treating slow totals as expected.
    - *Tests & runtime noise:* flag slow tests (`>15s`) and repeated transient retry/poll spam.
  - **Code warnings & leaks:** `DeprecationWarning` / `FutureWarning` / `UserWarning` originating in repo code (`src/`, `scripts/`, `tests/`), stale locks, or orphaned background processes/cloud VMs.
- **Keep large-log triage token-efficient (never dump full logs into context):** For short outputs already in context, inspect what is shown with zero extra commands. For large or truncated logs (`train.log`, background task logs, CI logs), run one bounded, deduped shell filter (e.g., `grep -iE 'warning|deprecated|available|fallback|compile=False|PERF WARNING|hiccup|slow|traceback' <log> | sort | uniq -c | head -n 25`) or structured auditor (`scripts/audit_train_log_perf.py --strict`, `scripts/check_github_ci.py`) instead of reading the whole file.
- **Act vs. defer safely (never disrupt live work):**
  - **Low-risk, non-disruptive fixes** (e.g., in-place CLI upgrade between polls/runs, fixing a local warning or config typo, stopping an orphaned idle VM): apply and verify proactively in the **same turn**—do not wait for the user to flag repeated banners, and never silence checks (e.g., `enable_update_check: false` or `-W ignore`) or redefine perf denominators / relax thresholds to clear `[PERF WARNING]` (`eval_total`, `gen_sec_per_song`) without first profiling and fixing the underlying hot path.
  - **Disruptive or trade-off fixes** (e.g., restarting a converging long-running training job to toggle `compile_model`, or modifying `src/` mid-run): leave the live job undisturbed, but **surface the anomaly immediately in the same turn** with root cause, impact, and a concrete fix ready for the next safe boundary (or ask before restarting).
  - **Instrument `src/` first, not throwaway probes:** When diagnosing a live perf, VRAM, or numerical anomaly that lacks visibility, add reusable in-code telemetry/guards (per-song timing, VRAM headroom, graph state, non-finite/collapse checks) to `src/` first instead of running repeated ad-hoc `python -c` monkey-patch probes.
- **Separate genuine external noise:** Only ignore confirmed harmless third-party startup lines (e.g., unused TensorFlow `oneDNN`/`cudart_stub` info messages); if external noise chronically obscures logs, note a clean upstream fix (such as lazy imports).
