# Agent self-journal

Iterative improvements to agent behavior, process, and conventions on this project. **Not** a substitute for [EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md) or [DISCUSSION_NOTES.md](../research/DISCUSSION_NOTES.md) — those hold research findings; this holds **how we work better**.

**Order:** newest entries first (hot index `< 15 KB`, newest 20 rows below; detailed receipts live one per file in `docs/agents/journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md`; older rows archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md)).

**Same-turn promotion:** The journal is a receipt, not the fix. Every entry must cite an **Artifact** path (rule, skill, or code) created or updated **in the same turn** before the JRN is written. See [agent-maintenance skill](../../.agents/skills/agent-maintenance/SKILL.md).

## When to prepend

**Immediately** when the user makes a **steering correction** — how you decide, prioritize, run commands, log output, route docs, commit, etc. Do not wait for a long or “substantive” session to end.

**Also** when you discover:

- A mistake that wasted time or produced wrong conclusions
- A fix or workaround that should become default
- A user-established convention worth preserving
- A repeated workflow missing from `.agents/skills/`

**Periodically** during work: after discrete tasks with process lessons, when the same friction recurs, or before switching task areas — journal in the same session; do not defer everything to session end.

Maintenance rule: **artifact first, journal second** in the same turn; link `EXP-…` / `NOTE-…` when relevant.

## Entry format

Create `docs/agents/journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md` (title `# JRN-YYYYMMDD-NN: Short title` + field table) and prepend 1 summary row linking `[JRN-YYYYMMDD-NN](journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md)` to [Recent entries](#recent-entries-20) below (roll rows beyond 20 into `docs/agents/journal/INDEX_ARCHIVE.md`).

```markdown
# JRN-YYYYMMDD-NN: Short title

| Field            | Value                                            |
| ---------------- | ------------------------------------------------ |
| **Timestamp**    | YYYY-MM-DD HH:MM:SS (system clock at write time) |
| **Category**     | mistake \| fix \| convention \| skill-gap        |
| **Summary**      | What happened                                    |
| **Artifact**     | Path(s) created or updated (required)            |
| **Action taken** | One line: what the artifact enforces             |
| **Related**      | EXP-…, NOTE-…, skill name                        |
```

---

## Recent entries (20)

| ID | Timestamp | Category | Title |
| -- | --------- | -------- | ----- |
| [JRN-20261209-01](journal/2026-12-09/JRN-20261209-01.md) | 2026-12-09 00:26:30 | mistake | Automatically copy sibling artwork/video and emit synced `#BGCHANGES` in `generator` |
| [JRN-20261208-06](journal/2026-12-08/JRN-20261208-06.md) | 2026-12-08 15:53:00 | mistake | Zero-ignore per-warning `[META-WARN]` triage, `_tmp/axis_owners.json`, and watcher burn caps |
| [JRN-20261208-05](journal/2026-12-08/JRN-20261208-05.md) | 2026-12-08 10:40:30 | mistake | Mechanical `[META-WARN: plateau_auto_pivot]` alarm, full `perf-watch` ratchet telemetry, and autonomous `>=3`-run paradigm pivot |
| [JRN-20261208-04](journal/2026-12-08/JRN-20261208-04.md) | 2026-12-08 03:24:00 | mistake | Reconcile telemetry outputs against newest live runs and enforce `train_log_stale` invariant |
| [JRN-20261208-03](journal/2026-12-08/JRN-20261208-03.md) | 2026-12-08 02:44:30 | convention | Enforce Hydrogen-only swarm workers (never Neon or Claude/Sonnet) |
| [JRN-20261208-02](journal/2026-12-08/JRN-20261208-02.md) | 2026-12-08 01:44:00 | mistake | Resolve 3-way git push conflict with coordinator periodic push cadence |
| [JRN-20261208-01](journal/2026-12-08/JRN-20261208-01.md) | 2026-12-08 01:21:00 | convention | Enforce downward-ratcheting perf gates and concise 4-table mid-swarm status check-in |
| [JRN-20261207-13](journal/2026-12-07/JRN-20261207-13.md) | 2026-12-07 21:49:30 | mistake | Close `perf-watch` sub-ceiling and local E2E `[PERF WARNING]` blind spot and fix in-process SSL reload thrashing |
| [JRN-20261207-12](journal/2026-12-07/JRN-20261207-12.md) | 2026-12-07 21:36:00 | mistake | Enforce read-only blind OOD holdout audit and ban scalar val decode micro-tuning in `e2e-generation.md` |
| [JRN-20261207-11](journal/2026-12-07/JRN-20261207-11.md) | 2026-12-07 19:52:00 | mistake | Consolidate empirical ML findings into `EXPERIMENT_LOG.md` and prefer code/consolidation over parallel docs/prose |
| [JRN-20261207-10](journal/2026-12-07/JRN-20261207-10.md) | 2026-12-07 19:09:40 | fix | Bound `perf-watch` `colab exec` probes with OS `timeout --kill-after=5 25` and `-c` |
| [JRN-20261207-09](journal/2026-12-07/JRN-20261207-09.md) | 2026-12-07 18:57:30 | mistake | Promote loop-audit and pre-ship invariant check into always-on `continuous-rsi.md` |
| [JRN-20261207-08](journal/2026-12-07/JRN-20261207-08.md) | 2026-12-07 18:53:20 | mistake | Promote living empirical findings out of gitignored `_tmp/` into tracked `docs/research/EXPERIMENT_LOG.md` |
| [JRN-20261207-07](journal/2026-12-07/JRN-20261207-07.md) | 2026-12-07 18:46:15 | mistake | Switch burn thresholds to role-tiered policy and add Meta-RSI Loop Audit |
| [JRN-20261207-06](journal/2026-12-07/JRN-20261207-06.md) | 2026-12-07 18:03:35 | mistake | Enforce proactive Self-Initiated Friction-to-Fix Gate and promote 3 self-discovered fixes |
| [JRN-20261207-05](journal/2026-12-07/JRN-20261207-05.md) | 2026-12-07 16:34:06 | mistake | Enforce proactive Worst-Song Coverage Gate at every wave boundary |
| [JRN-20261207-04](journal/2026-12-07/JRN-20261207-04.md) | 2026-12-07 08:35:15 | mistake | Enforce same-turn `[WARN]` board receipts, 2-tick escalation cap, and post-compaction coordinator model audit |
| [JRN-20261207-03](journal/2026-12-07/JRN-20261207-03.md) | 2026-12-07 07:49:30 | mistake | Capture question-form steering pushbacks and reconcile standing swarm roles post-compaction |
| [JRN-20261207-02](journal/2026-12-07/JRN-20261207-02.md) | 2026-12-07 07:49:30 | mistake | Always post 15m telemetry tagging `@coordinator` instead of staying silent when healthy |
| [JRN-20261207-01](journal/2026-12-07/JRN-20261207-01.md) | 2026-12-07 00:40:30 | convention | Switch perf-watch to 15-min cron and mandate immediate coordinator action |
| [JRN-20261206-23](journal/2026-12-06/JRN-20261206-23.md) | 2026-12-06 23:11:30 | mistake | Enforce atomic same-turn replacement for standing Turn-1 swarm roles |
| [JRN-20261206-22](journal/2026-12-06/JRN-20261206-22.md) | 2026-12-06 22:57:56 | mistake | Enforce immediate monitor [stall] triage and live mid-swarm hotfix propagation |
| [JRN-20261206-21](journal/2026-12-06/JRN-20261206-21.md) | 2026-12-06 22:48:50 | mistake | Execute clear low-risk RSI fixes without asking and split GPU vs CPU locks |
| [JRN-20261206-20](journal/2026-12-06/JRN-20261206-20.md) | 2026-12-06 22:40:40 | convention | Run perf-watch on hybrid 30-min silent-on-PASS cron plus Ep-3 event pings |
| [JRN-20261206-19](journal/2026-12-06/JRN-20261206-19.md) | 2026-12-06 22:15:38 | convention | Enforce TPU `V5E1`-only policy and mechanically disable `V6E1` |
*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
