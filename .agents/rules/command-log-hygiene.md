---
description: Proactively detect and fix actionable warnings, CLI update banners, deprecations, silent fallbacks, silent skips/exclusions, data/ETL anomalies, and runtime anomalies in command, training, test, or CI logs—even on exit code 0. Apply whenever inspecting shell/command output, background task logs, training logs, or CI runs.
trigger: model_decision
---

# Command and log hygiene

- **Never ignore actionable signals on `exit 0`:** When reading any command stdout/stderr, background task log, training log, test output, or CI run, scan beyond exit code and target metrics for:
  - **Tool/CLI/CI notices:** available CLI upgrades (`new version ... available`), outdated hooks, or GitHub Actions / runtime deprecation notices.
  - **Silent perf or config regressions:**
    - *Training (`GPU`/`TPU`):* run `scripts/audit_train_log_perf.py --strict`; flag `compile=False`, `recompil*`, eager/CPU fallback, `data_wait > 15%`, steady GPU `>60s` (`data_wait ~0` — profile bottleneck and sweep sibling model modules), or `>20%` slowdown vs prior best.
    - *Inference / E2E generation:* inspect `perf_profile` (`[PERF WARNING]`); flag `gen_sec_per_song > 30s`, `>15 ms/step`, serial `B=1`/small-`B` sweep loops (`>100 ms/step` even on `graph=HIT` — hoist `per_chart_decoding` + `B=32` super-batching), `fp32` CUDA eval, uncached `supports_freerun_cache=False` fallbacks, or training-corpus/dataset loads (`loaded train …`, even `<30s` and `exit 0` — checkpoints must be self-contained/portable for external users without the training corpus; embed tables + disk cache/fallback). Check per-song stage rates and bounded VRAM/WDDM spillover (LRU/evict) on `[PERF WARNING]`/multi-minute runs; before multi-minute GPU sweeps, audit sibling batching parity, enforce warm-path watchdog ceilings, and wake early (`60–90s`) to check first-unit timing.
    - *Tests & runtime noise:* flag slow tests (`>15s`) and repeated transient retry/poll spam.
  - **Code warnings & leaks:** `DeprecationWarning`/`FutureWarning`/`UserWarning` triggered during repo runs — **even when the reported path is inside `site-packages/`** (never dismiss by path; trace the stack to the repo caller/test fixture, e.g. corrupt stub audio -> `soundfile` failure -> deprecated `librosa.__audioread_load`, and fix the root cause in `src/`/`scripts/`/`tests/` rather than `-W ignore`) — plus stale locks or orphaned processes/VMs.
  - **Silent drops, exclusions & data/ETL anomalies:** Never normalize skipped/excluded records (`skip` guards, filtered rows) or extreme per-sample outliers as corpus quirks, or stop at a val-only fix. Sweep **all splits & sibling packs** for loud and adjacent **silent** failures sharing the same lossy boundary (e.g. timing/label/audio drift), fix the upstream export cleanly, and enforce a code-level **roundtrip ETL invariant** in `src/`/`scripts/`/tests.
  - **Telemetry live-truth reconciliation:** Reconcile scoreboard/ratchet/meta-harness outputs (`campaign_ratchet.py`, `e2e_scoreboard.py`, `audit_swarm_burn.py`) against the newest completed live run — never treat `exit 0` as fresh coverage; enforce `[META-WARN: train_log_stale]` in code.
- **Token-efficient triage:** Inspect short logs directly; for large logs run one bounded filter (`grep -iE 'warning|deprecated|fallback|compile=False|PERF WARNING|slow|traceback' <log> | sort | uniq -c | head -n 25`) or structured auditor (`scripts/audit_train_log_perf.py --strict`, `scripts/check_github_ci.py`).
- **Act vs. defer safely:**
  - **Low-risk fixes** (CLI upgrade, local warning/fixture fix, orphaned idle VM): apply & verify proactively **same turn** — never silence checks (`enable_update_check: false` / `-W ignore`) or relax `[PERF WARNING]` thresholds without fixing the hot path.
  - **Disruptive fixes** (restarting converging training or editing `src/` mid-run): leave live jobs undisturbed, **except** cancel slow short-lived sweeps/evals once a verified multi-× sibling speedup is ready; otherwise surface root cause, impact, and fix **same turn**.
  - **Instrument `src/` first:** Add reusable telemetry/guards to `src/` rather than throwaway `python -c` monkey-patch probes.
- **External noise:** Ignore only *verified* benign 3rd-party startup noise (e.g. TF `oneDNN`/`cudart_stub`) **after** confirming it is not a repo-triggered deprecation/fallback.
