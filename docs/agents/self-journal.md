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
| [JRN-20261204-01](journal/2026-12-04/JRN-20261204-01.md) | 2026-12-04 00:12:10 | fix | Gate live audit_agent_brain in CI, tighten hot-log cap to 25 KB, and block inline/flat log drift |
| [JRN-20261202-04](journal/2026-12-02/JRN-20261202-04.md) | 2026-12-02 21:38:05 | skill-gap | Persist Stage-2 → Stage-1 carryover playbook in `itgpt-onset.md` |
| [JRN-20261202-03](journal/2026-12-02/JRN-20261202-03.md) | 2026-12-02 16:17:47 | fix | Hoist shared speedups into `src/` and sweep all sibling call sites |
| [JRN-20261202-02](journal/2026-12-02/JRN-20261202-02.md) | 2026-12-02 12:23:30 | fix | Enforce pre-launch CUDA batching/cache check & immediate pushback promotion |
| [JRN-20261202-01](journal/2026-12-02/JRN-20261202-01.md) | 2026-12-02 01:59:23 | fix | Treat perf-audit WARN & Ep 1 >180s stalls as blocking auto-fix triggers |
| [JRN-20261201-12](journal/2026-12-01/JRN-20261201-12.md) | 2026-12-01 16:47:39 | fix | Enforce universal pre-launch Evidence-ROI gate across all tiers (ban habit/filler runs and unverified folklore) |
| [JRN-20261201-11](journal/2026-12-01/JRN-20261201-11.md) | 2026-12-01 15:03:00 | fix | Audit training speed against hardware rooflines (MFU, H2D GB/ep, compile, supervised-token ratio) |
| [JRN-20261201-10](journal/2026-12-01/JRN-20261201-10.md) | 2026-12-01 14:23:00 | fix | Flag >15s single-module unit tests and enforce host CPU mutex during OOF sweeps |
| [JRN-20261201-09](journal/2026-12-01/JRN-20261201-09.md) | 2026-12-01 13:08:00 | fix | Audit inner `data_wait_s` vs `gpu_compute_s`, cross-tier GPU scaling, and speedup-flag propagation on cloned configs |
| [JRN-20261201-08](journal/2026-12-01/JRN-20261201-08.md) | 2026-12-01 08:23:55 | convention | Enforce hard wave-boundary adversarial process interrogation even when metrics improve |
| [JRN-20261201-07](journal/2026-12-01/JRN-20261201-07.md) | 2026-12-01 08:20:58 | convention | Codify 3-way idea engine (analyst + researcher + coordinator) in swarm autoresearch |
| [JRN-20261201-06](journal/2026-12-01/JRN-20261201-06.md) | 2026-12-01 08:09:02 | skill-gap | Mandate per-wave end-to-end wall-clock utilization audit across inner loops and outer infra |
| [JRN-20261201-05](journal/2026-12-01/JRN-20261201-05.md) | 2026-12-01 08:06:11 | convention | Keep Colab sessions warm via --idle-timeout 25 and persist TPU XLA cache |
| [JRN-20261201-04](journal/2026-12-01/JRN-20261201-04.md) | 2026-12-01 07:49:16 | fix | Apply RSI speedup-first profiling equally to both GPU and TPU lanes |
| [JRN-20261201-03](journal/2026-12-01/JRN-20261201-03.md) | 2026-12-01 06:55:06 | convention | Lock each swarm worker to a fixed accelerator matching its roster name (`lane-local` for local GPU) |
| [JRN-20261201-02](journal/2026-12-01/JRN-20261201-02.md) | 2026-12-01 06:42:56 | convention | Enforce RSI speedup-first continuous profiling for >5 min bottlenecks |
| [JRN-20261201-01](journal/2026-12-01/JRN-20261201-01.md) | 2026-12-01 06:08:00 | mistake | Never request A100 --high-mem (auto-disable in colab_run_remote.sh + skill policy) |
| [JRN-20261130-01](journal/2026-11-30/JRN-20261130-01.md) | 2026-11-30 16:48:54 | fix | Make GitHub Actions CI status polling deterministic |
| [JRN-20261129-04](journal/2026-11-29/JRN-20261129-04.md) | 2026-11-29 21:33:19 | convention | Permanently hold out zombie_maker from all train and val data |
| [JRN-20261129-03](journal/2026-11-29/JRN-20261129-03.md) | 2026-11-29 19:57:09 | fix | Shard monolithic log files into hot indexes + per-entry files with size guardrails |

*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
