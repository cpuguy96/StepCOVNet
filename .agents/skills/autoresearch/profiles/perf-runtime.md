# Profile: perf-runtime

Non-model autoresearch loop for **frontend bundle sizes**, **cold-start / import latency**, **canvas/audio frame pacing**, **CI & local pre-push runtime**, and **Python/desktop runtime memory & throughput** (outside ML training kernels). Skips GPU/Colab training obligations.

## Success criteria

- Measurable, repeatable improvement on a pinned benchmark metric (e.g., main JS chunk bytes, initial homepage network bytes, Vite `>500 kB` warnings eliminated, Python import ms, CI job wall-clock below budget, or `.sm`/ZIP export latency) with **zero functional or test regressions**.
- Every bundle/import/CI win is locked with a structural guard or automated test so regressions cannot silently creep back.

## Preflight

- No GPU/Colab session required. Record exact baseline measurements before editing.

## Orient

Measure baseline targets directly:
- **Web & Desktop bundles:** `(cd web && npm run build && npm run build:desktop)` (`web/dist/_astro/*.js`, `src/stepcovnet/desktop/ui_dist/assets/*.js`, Vite chunk warnings).
- **Mobile bundles:** `(cd mobile && npm run build)` (`mobile/dist/assets/*.js`).
- **Desktop/CLI startup latency:** `python -X importtime -c "import stepcovnet.desktop.launch"` (wall-clock median of 5 runs).
- **CI / test speed:** `python scripts/check_github_ci.py --all-workflows` (`[WARN] slow CI job` budgets) and `pytest --durations=10`.

## Iteration loop

1. **Profile:** Identify the single largest contributor (largest eager JS module, duplicate Gradle/npm cold start, slowest unit test, hot canvas allocation).
2. **Hypothesize & implement:** Apply clean structural speedup (retryable `React.lazy` + `LazyChunkBoundary`, dynamic `import()` on export, combined Gradle tasks, targeted hook triggers, cached geometry).
3. **Verify:** Re-measure before vs. after on identical commands + run full test suites (`web`, `mobile`, `pre_submit.py --fast` / affected `pytest`) + live browser chunk check for frontend splits.
4. **Ratchet:** Keep only verified wins; commit, blind-audit, push, and monitor GitHub CI (`check_github_ci.py --all-workflows --wait --logs`).

## Anti-spam

- Never split micro-chunks (`< 2 kB`) that add waterfall latency without reducing initial parse size.
- Never cache or skip correctness checks to game wall-clock speed; preserve full CI parity.
