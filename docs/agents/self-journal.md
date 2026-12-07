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
| [JRN-20261207-01](journal/2026-12-07/JRN-20261207-01.md) | 2026-12-07 00:40:30 | convention | Switch perf-watch to 15-min cron and mandate immediate coordinator action |
| [JRN-20261206-23](journal/2026-12-06/JRN-20261206-23.md) | 2026-12-06 23:11:30 | mistake | Enforce atomic same-turn replacement for standing Turn-1 swarm roles |
| [JRN-20261206-22](journal/2026-12-06/JRN-20261206-22.md) | 2026-12-06 22:57:56 | mistake | Enforce immediate monitor [stall] triage and live mid-swarm hotfix propagation |
| [JRN-20261206-21](journal/2026-12-06/JRN-20261206-21.md) | 2026-12-06 22:48:50 | mistake | Execute clear low-risk RSI fixes without asking and split GPU vs CPU locks |
| [JRN-20261206-20](journal/2026-12-06/JRN-20261206-20.md) | 2026-12-06 22:40:40 | convention | Run perf-watch on hybrid 30-min silent-on-PASS cron plus Ep-3 event pings |
| [JRN-20261206-19](journal/2026-12-06/JRN-20261206-19.md) | 2026-12-06 22:15:38 | convention | Enforce TPU `V5E1`-only policy and mechanically disable `V6E1` |
| [JRN-20261206-18](journal/2026-12-06/JRN-20261206-18.md) | 2026-12-06 22:15:38 | mistake | Mandate pre-GREEN cold-start contradiction and adjacent-role audit in `agent-maintenance` |
| [JRN-20261206-17](journal/2026-12-06/JRN-20261206-17.md) | 2026-12-06 22:05:27 | mistake | Codify Turn-1 vs. On-Demand swarm startup schedule including immediate perf agents |
| [JRN-20261206-16](journal/2026-12-06/JRN-20261206-16.md) | 2026-12-06 21:47:24 | convention | Enforce proactive `perf-watch` and `coder-perf` performance agents in swarm setup and tiering |
| [JRN-20261206-15](journal/2026-12-06/JRN-20261206-15.md) | 2026-12-06 21:41:06 | convention | Pin Orchestrator coordinator to top model and assign role-based Hydrogen worker effort tiers |
| [JRN-20261206-14](journal/2026-12-06/JRN-20261206-14.md) | 2026-12-06 15:43:50 | mistake | Parallelize directory and multi-file targeted pytest runs via xdist |
| [JRN-20261206-13](journal/2026-12-06/JRN-20261206-13.md) | 2026-12-06 15:12:53 | mistake | Enforce pre-launch sibling audit, early wake-up, CUDA warm-path watchdog, and B=32 sweep batching |
| [JRN-20261206-12](journal/2026-12-06/JRN-20261206-12.md) | 2026-12-06 12:42:40 | convention | Enforce corpus-wide data-integrity, skip-audit, and ETL roundtrip invariants |
| [JRN-20261206-11](journal/2026-12-06/JRN-20261206-11.md) | 2026-12-06 12:41:56 | mistake | Ban useless `X as X` import aliases (`PLC0414`) and stdlib facade re-exports |
| [JRN-20261206-10](journal/2026-12-06/JRN-20261206-10.md) | 2026-12-06 06:05:33 | mistake | Promote public module APIs and public-only `__all__` on splits |
| [JRN-20261206-09](journal/2026-12-06/JRN-20261206-09.md) | 2026-12-06 04:58:03 | mistake | Mirror per-submodule tests in same change and default to flat sibling splits |
| [JRN-20261206-08](journal/2026-12-06/JRN-20261206-08.md) | 2026-12-06 04:04:50 | mistake | Refactor `src/` module boundaries first so `tests/` follow and mirror them |
| [JRN-20261206-07](journal/2026-12-06/JRN-20261206-07.md) | 2026-12-06 03:04:55 | convention | Escalate skill/rule eval difficulty and variety on every iteration to prevent regressions |
| [JRN-20261206-06](journal/2026-12-06/JRN-20261206-06.md) | 2026-12-06 02:59:09 | mistake | Switch file-size guard to soft hints with reduction playbook and enforce 100% RED→GREEN skill/rule evals |
| [JRN-20261206-05](journal/2026-12-06/JRN-20261206-05.md) | 2026-12-06 02:49:07 | convention | Enforce right-sized Python modules via downward-only file-size ratchet |
| [JRN-20261206-04](journal/2026-12-06/JRN-20261206-04.md) | 2026-12-06 02:43:52 | convention | Proactively drive both training and inference toward hardware ceilings for faster RSI |
*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
