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
| [JRN-20261206-07](journal/2026-12-06/JRN-20261206-07.md) | 2026-12-06 03:04:55 | convention | Escalate skill/rule eval difficulty and variety on every iteration to prevent regressions |
| [JRN-20261206-06](journal/2026-12-06/JRN-20261206-06.md) | 2026-12-06 02:59:09 | mistake | Switch file-size guard to soft hints with reduction playbook and enforce 100% RED→GREEN skill/rule evals |
| [JRN-20261206-05](journal/2026-12-06/JRN-20261206-05.md) | 2026-12-06 02:49:07 | convention | Enforce right-sized Python modules via downward-only file-size ratchet |
| [JRN-20261205-12](journal/2026-12-05/JRN-20261205-12.md) | 2026-12-05 22:17:37 | mistake | Enforce atomic sliced commits in `git-and-ci` rule instead of bundling unrelated work |
| [JRN-20261205-11](journal/2026-12-05/JRN-20261205-11.md) | 2026-12-05 21:59:39 | mistake | Ban hardcoded `EXP`/`NOTE`/`JRN` IDs in rules & skills (enforced in CI) |
| [JRN-20261205-10](journal/2026-12-05/JRN-20261205-10.md) | 2026-12-05 18:30:04 | convention | Replace static-threshold complacency with dynamic performance ratchet |
| [JRN-20261205-09](journal/2026-12-05/JRN-20261205-09.md) | 2026-12-05 18:07:40 | mistake | Enforce CI context-budget caps, tighten `continuous-rsi.md`, and split coordinator/worker playbooks |
| [JRN-20261205-08](journal/2026-12-05/JRN-20261205-08.md) | 2026-12-05 17:56:23 | convention | Enforce continuous RSI and proactive self-improvement across all tasks (`always_on`) |
| [JRN-20261205-07](journal/2026-12-05/JRN-20261205-07.md) | 2026-12-05 17:50:33 | mistake | Enforce first-build outer-loop RSI parity on new autoresearch profiles & eval harnesses |
| [JRN-20261205-06](journal/2026-12-05/JRN-20261205-06.md) | 2026-12-05 19:02:02 | mistake | Flag slow GPU inference & chart generation (>30s/song or >15 ms/step) instead of passively reporting ETA |
| [JRN-20261205-05](journal/2026-12-05/JRN-20261205-05.md) | 2026-12-05 17:49:08 | mistake | Flag >60s GPU-bound steady epochs, sweep sibling model families, and cut K4-GLA bottlenecks |
| [JRN-20261205-04](journal/2026-12-05/JRN-20261205-04.md) | 2026-12-05 17:14:32 | mistake | Fix missed automatic steering capture on terse pushback & Plan-Execute hand-offs |
| [JRN-20261205-03](journal/2026-12-05/JRN-20261205-03.md) | 2026-12-05 17:07:35 | mistake | Persist 0-CU Colab 503 provisioning retries & always schedule real timers |
| [JRN-20261205-02](journal/2026-12-05/JRN-20261205-02.md) | 2026-12-05 15:30:12 | convention | Generalize proactive command-log warning and anomaly triage into `model_decision` rule |
| [JRN-20261205-01](journal/2026-12-05/JRN-20261205-01.md) | 2026-12-05 15:10:28 | mistake | Act proactively on `google-colab-cli` version update banners |
| [JRN-20261204-05](journal/2026-12-04/JRN-20261204-05.md) | 2026-12-04 22:27:28 | skill-gap | Enforce Stage-2 free-run jack/dist ceiling, `freerun_cache_mode` parity triage, and `.sm` handoff playability gate |
| [JRN-20261204-04](journal/2026-12-04/JRN-20261204-04.md) | 2026-12-04 15:18:46 | skill-gap | Enforce cross-stage accelerator hot-path parity, Stage-2 TPU clip+eager-opt fix, and `[PERF WARNING]` perf-audit gate |
| [JRN-20261204-03](journal/2026-12-04/JRN-20261204-03.md) | 2026-12-04 12:32:01 | skill-gap | Gate autoresearch on full-corpus timestamp-matched E2E raw-audio outlier audits (`45v + 49v`) |
| [JRN-20261204-02](journal/2026-12-04/JRN-20261204-02.md) | 2026-12-04 11:40:15 | fix | Surface CI durations, slow local tests, and green-run action warnings; upgrade workflow actions to Node 24 |
| [JRN-20261204-01](journal/2026-12-04/JRN-20261204-01.md) | 2026-12-04 00:12:10 | fix | Gate live audit_agent_brain in CI, tighten hot-log cap to 25 KB, and block inline/flat log drift |
*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
