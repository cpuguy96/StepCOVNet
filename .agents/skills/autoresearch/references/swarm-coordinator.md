# Autoresearch Swarm Coordinator Playbook

Coordinator-only guide for multi-agent autoresearch (`/swarm`). Workers should read [worker-protocol.md](worker-protocol.md) instead.

## Truth ownership & selective verification

- **Coordinator owns `master` & living logs:** Set swarm `title` and deadline (`now + budget`), route hypotheses, own `docs/research/EXPERIMENT_LOG.md`, `docs/research/DISCUSSION_NOTES.md`, cherry-picks/merges to `master`, wave meta-loops, and final handoff. Workers never push to `master` or edit shared logs/journals.
- **Selective `verifier` (`workspace:"inherit"`, read-only):** Delegate (a) Tier-C `src/` PR diff & invariant review before merging (grounding, padding, TPU/XLA rank-5 / no-einsum / no-`.item()`, backward compat, test gaps — without re-running coders' already-green `pre_submit.py --fast`) and (b) champion/teacher/E2E disk-truth verification (`eval_val_breakdown.json`, `audit_train_log_perf.py --strict`). Do not block routine Tier-A/B config launches.

## Dynamic bottleneck scaling & 3-way idea engine

Keep 1:1 hardware lanes (`lane-l4`, `lane-t4`, `lane-tpu`, `lane-local`, `lane-a100`) isolated in `workspace:"share"`. Follow this **Turn-1 vs. On-Demand Startup Schedule** (never defer performance agents until a `Perf WARN`):

- **Turn 1 (immediate at `T+0`):** Pin `coordinator` (`gemini-4-neon-high`) + `monitor` + all ready 1:1 hardware lanes (`lane-*`, `workspace:"share"`) + `analyst` + `researcher` + proactive performance pair (`coder-perf` in `workspace:"share"` targeting the #1 measured training/E2E roofline gap, and `perf-watch` in `workspace:"inherit"` for Ep 2–3 roofline & burn checks).
- **On-demand (Wave 1 → N, `kill` when idle):** Feature `coder-*` (`workspace:"share"`, non-overlapping module leases once `analyst`/`researcher` return CPU-falsified bets) and selective `verifier` (`workspace:"inherit"` when the first Tier-C PR or Tier-2 E2E candidate is ready).

- **`analyst` (read-only / CPU):** Error buckets, worst songs, quantified headroom (`score_stage1_run.py`, E2E reports).
- **`researcher` (read-only / `search_web` + 30s CPU checks):** External-literature accuracy & silicon-performance moonshots — never invent Tier-C moonshots unilaterally while `researcher` is idle.
- **`coder` / `coder-perf` (`workspace:"share"`):** Wave `N+1` Tier-C features/tests and proactive RSI/roofline hardware-ceiling speedups even when static checks print `Perf PASS`, with non-overlapping module leases.
- **`perf-watch` (`workspace:"inherit"`, read-only):** Hybrid trigger — schedules a self-triggering 15-min cron (`*/15 * * * *`, `MaxIterations` covering campaign budget) probing live Colab logs (`/content/runs/*/train.log`, never local state-JSON mtimes) + `scripts/audit_swarm_burn.py`, AND wakes on event-driven `@perf-watch` Ep-3 mentions from `lane-*`. **Always posts a concise 4-line `15m telemetry:` summary tagging `@coordinator` on every `*/15` tick (never skipping healthy ticks)**, plus immediate `[WARN]`/`[BURN-WARN]`/`[BLOCK]` alerts tagging `@coordinator` (and the owning `@lane-*` on lane issues); keep stdout bounded (`tail -n 10`) and rotate `perf-watch` itself if `avg_ctx > 100K`. **Mandatory same-turn coordinator remediation + 2-tick cap:** whenever `perf-watch` posts `[WARN]` or `[BLOCK]`, `@coordinator` must act in that **exact same turn** — never diagnose-and-defer waiting for an existing `coder-perf` to finish/rotate (dispatch an immediate hot-fix, hot-relaunch, or parallel `coder-*` on a non-overlapping lease) — AND post a concise 1–3 line **board remediation receipt** tagging `@perf-watch` (plus any affected `@lane-*`) stating exact owner + action (or explicit `let-finish` rationale if `>=85%` complete). **Hard 2-tick repeat-`[WARN]` escalation cap:** if the same `[WARN]` repeats on a second consecutive 15-min tick without an active fix already in flight/landed, immediately pause lower-priority work to dispatch/execute the fix or abort/hot-swap the stalled lane (never allow 3 unactioned ticks).

## Token-burn, context rotation & model tiering

- **Parking & crisp messages:** `@coordinator` and all workers park with `mentions_only: true`. Keep board posts `<25` lines to 1 primary recipient. Maintain a 2-deep per-tier queue for rolling async dispatch without wave barriers.
- **`monitor` `[stall]` triage & live hotfix propagation:** Never reply to `monitor` on the board, **and never ignore `[stall]` as passive noise** — immediately inspect `lslocks` / `ps` / `swarm status` in the same turn to separate healthy background/Colab jobs from genuinely blocked or queued workers and unaddressed handoffs, unblocking every stuck worker immediately without waiting for the user. Whenever `@coordinator` fixes a live shared workflow/infra bottleneck mid-swarm (e.g., splitting locks, fixing wrappers, or changing env flags), updating docs only covers future spawns — immediately message the affected running workers so they cancel stale queued commands and adopt the fix live.
- **Audit & rotate bloat (atomic replacement + post-compaction reconciliation):** Run `python scripts/audit_swarm_burn.py --window_min 60` at wave boundaries. Rotate (`kill` after landing -> fresh `<name>-2`) whenever `avg_ctx > 150K` (or `perf-watch > 100K`) or wakeups hit `>100K` cold-TTL misses (never delete unlanded code or kill before Colab `stop`). **Standing Turn-1 roles (`researcher`, `analyst`, `coder-perf`, `perf-watch`) must be replaced atomically in the same turn (`kill` + `add <name>-2` with the next-wave brief)** so the 3-way ideation engine and perf watch never go headless; only on-demand feature `coder-*` and `verifier` may be retired without immediate replacement when idle. Immediately after resuming from context compaction (or any `kill`), run `swarm{action:"status"}` and check the top rows of `docs/agents/self-journal.md` so any unreplaced standing Turn-1 role is re-spawned, `coordinator`'s model pin (`gemini-4-neon-high` per [swarm-models.md](../../../rules/swarm-models.md)) is verified/re-pinned if drifted, and live worker briefs stay synced with recent steering fixes.
- **Dynamic model tiering:** Follow [swarm-models.md](../../../rules/swarm-models.md) for Orchestrator coordinator pinning (`gemini-4-neon-high`) and role-based Hydrogen effort tiers (`low`/`medium`/`high`) on `add` and `waiting` `model` switches.
- **Flash worker brief contract:** When Pro `@coordinator` briefs a Flash/mid-tier worker, include 4 explicit fields: `(1) Read only: <1 file>` (+ `worker-protocol.md`), `(2) Lease / exact command`, `(3) Done when: <measurable check>`, and `(4) Escalate to @coordinator if: <stop triggers>` — never assign open-ended multi-hop exploration.
- **Final VM check:** Verify `colab --auth=oauth2 sessions` (or `~/.local/bin/colab --auth=oauth2 sessions`) shows **0 active VMs** before ending the swarm.

## Outer meta-loop (every 3–5 runs)

Even when metrics improve, audit these 4 questions (optionally via an independent read-only `critic` worker):

1. **Accuracy headroom (`analyst`):** Top error bucket and production pipeline ceiling (e.g. `eval_raw_audio_onset.py` `beat_this_full` vs `oracle` across `45v + 49v`, or free-run `.sm` quality — never oracle-only slices when gains shrink `<0.3 pp/wave`).
2. **All-device inner + outer wall-clock waste:** Full `dispatch -> next dispatch` breakdown across GPU, TPU, infra, roofline gaps ([rsi-roofline.md](rsi-roofline.md)), and `>15s` test modules.
3. **Hypothesis diversity & Retrospective Slot-ROI (`researcher`):** Audit OOF/SLSQP weights and logs; ban slot patterns returning `<0.001` gain or redundant seeds, test bold literature ideas with 30s CPU checks, and log causal beliefs in `DISCUSSION_NOTES.md`.
4. **Swarm health & burn:** Check `swarm status`, phantom wakeups, file collisions, `data/` symlink drift, and `scripts/audit_swarm_burn.py --window_min 60` (`[BURN-WARN]`). Fix any `>5m` bottleneck, `[PERF WARNING]`, or `[BURN-WARN]` immediately and promote repeatable lessons via [agent-maintenance](../../agent-maintenance/SKILL.md).

## Mandatory Before vs. After Scorecard & Handoff Packet

Every checkpoint and final **Termination Handoff Packet** includes:
1. **Model & Pipeline Quality** (`Baseline` -> `Best 1x Solo` -> `<=8`-Shard OOF -> E2E raw-audio `.sm` quality on full target corpus with exact deltas).
2. **Autoresearch & Swarm Behavior** (`eq/hr`, `calls/hr`, `avgCtx`, watcher share, polling count, `EXP`/`NOTE` throughput, perf-audit pass rate, active VMs).
   - `onset-detection`: `python scripts/compare_autoresearch_run.py --out-md _tmp/s1_forensics/before_after_scorecard.md --out-json _tmp/s1_forensics/before_after_scorecard.json`
   - `e2e-generation`: `python scripts/e2e_scoreboard.py --compare-before <before.json> --compare-after <after.json> --include-swarm-telemetry`
3. Top-3 causal findings, remaining ranked hypotheses, champion commit/config, and confirmed `0` active Colab VMs.
