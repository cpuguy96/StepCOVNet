---
description: Proactively detect and fix actionable warnings, CLI update banners, deprecations, silent fallbacks, and runtime anomalies in command, training, test, or CI logs—even on exit code 0. Apply whenever inspecting shell/command output, background task logs, training logs, or CI runs.
trigger: model_decision
---

# Command and log hygiene

- **Never ignore actionable signals on `exit 0`:** When reading any command stdout/stderr, background task log, training log, test output, or CI run, scan beyond exit code and target metrics for:
  - **Tool/CLI/CI notices:** available CLI upgrades (`new version ... available`), outdated hooks, or GitHub Actions / runtime deprecation notices.
  - **Silent perf or config regressions:** unexpected `compile=False` on CUDA, eager/CPU fallbacks, `recompil*`, `[PERF WARNING]`, `data_wait > 15%`, GPU-bound steady training epochs `>60s` with near-zero `data_wait` (e.g. `68.6s GPU / 0.1s data` — profile the GPU bottleneck and sweep sibling model modules instead of passively reporting as "steady"), slow GPU inference / generation (`>30s/song` pack generation or `>15 ms/step` decoding on CUDA — diagnose serial `B=1` pack loops, `fp32` CUDA eval, uncached `supports_freerun_cache=False` fallbacks, or launch/sync overhead instead of passively reporting ETA), slow tests (`>15s`), or repeated transient retry/poll spam.
  - **Code warnings & leaks:** `DeprecationWarning` / `FutureWarning` / `UserWarning` originating in repo code (`src/`, `scripts/`, `tests/`), stale locks, or orphaned background processes/cloud VMs.
- **Keep large-log triage token-efficient (never dump full logs into context):** For short outputs already in context, inspect what is shown with zero extra commands. For large or truncated logs (`train.log`, background task logs, CI logs), run one bounded, deduped shell filter (e.g., `grep -iE 'warning|deprecated|available|fallback|compile=False|PERF WARNING|hiccup|slow|traceback' <log> | sort | uniq -c | head -n 25`) or structured auditor (`scripts/audit_train_log_perf.py --strict`, `scripts/check_github_ci.py`) instead of reading the whole file.
- **Act vs. defer safely (never disrupt live work):**
  - **Low-risk, non-disruptive fixes** (e.g., in-place CLI upgrade between polls/runs, fixing a local warning or config typo, stopping an orphaned idle VM): apply and verify proactively in the **same turn**—do not wait for the user to flag repeated banners, and never silence checks (e.g., `enable_update_check: false` or `-W ignore`) instead of fixing root cause.
  - **Disruptive or trade-off fixes** (e.g., restarting a converging long-running training job to toggle `compile_model`, or modifying `src/` mid-run): leave the live job undisturbed, but **surface the anomaly immediately in the same turn** with root cause, impact, and a concrete fix ready for the next safe boundary (or ask before restarting).
- **Separate genuine external noise:** Only ignore confirmed harmless third-party startup lines (e.g., unused TensorFlow `oneDNN`/`cudart_stub` info messages); if external noise chronically obscures logs, note a clean upstream fix (such as lazy imports).
