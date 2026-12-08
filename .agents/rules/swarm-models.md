---
description: Swarm coordinator and worker model tiering under Orchestrator / Plan-Execute mode. Apply whenever starting, adding workers to, or switching models in any /swarm session.
trigger: model_decision
---

# Swarm model tiering (Orchestrator & effort levels)

## 1. Orchestrator / Plan-Execute coordinator pin

- Under Plan-Execute / Orchestrator mode, planning turns run on the user's selected top model (for example `Gemini 4 Neon (High)` / `gemini-4-neon-high`) while execution turns run on a faster execution model (such as `gemini-4-hydrogen-high`).
- Creating a swarm during an execution turn registers `coordinator` on the execution model by default if `model` is left unset.
- **Always pin `coordinator` immediately** right after creating the swarm via `swarm{action:"model", name:"coordinator", model:"<planner-model>"}` (e.g., `"gemini-4-neon-high"`) so coordination runs on the user's selected top model.
- **Post-compaction & `exit_plan_mode` drift audit:** In Orchestrator / Plan-Execute mode, an `exit_plan_mode` handoff followed by context compaction can leave `coordinator` stuck on the execution model (`gemini-4-hydrogen-high`) if it was not pinned. Immediately upon resuming after context compaction, check `coordinator`'s live model via `swarm{action:"status"}` and re-pin it with `swarm{action:"model", name:"coordinator", model:"gemini-4-neon-high"}` whenever drifted.

## 2. Role-based Hydrogen effort tiering (user-authorized)

Inspect live model IDs with `swarm{action:"models"}` and pass explicit `model` on every `swarm{action:"add"}` call (or switch existing members with `swarm{action:"model"}` only while `waiting` — never mid-turn while `working`):

| Effort tier | Model ID | Assigned roles |
| --- | --- | --- |
| **Low** | `gemini-4-hydrogen-low` | `monitor*`, `perf-watch*` (`workspace:"inherit"`, read-only), and `lane-*` GPU/TPU launcher workers |
| **Medium** | `gemini-4-hydrogen-medium` | Routine `analyst` diagnostics/sweeps, routine CLI `verifier` checks, and boilerplate PRs |
| **High** | `gemini-4-hydrogen-high` | `researcher`, core `src/` `coder-*` / `coder-perf*` (`workspace:"share"` roofline work), and subtle Tier-C `verifier` PR diff audits (down-tier to `medium`/`low` after audit) |

- **Performance coverage:** Never omit or defer `perf-watch` or `coder-perf` in multi-hour autoresearch swarms merely because static checks print `Perf PASS` — launch them on Turn 1 (have `perf-watch` always post a concise 4-line `15m telemetry:` summary tagging `@coordinator` every 15 min plus `[WARN]`/`[BLOCK]` alerts and rotate `<100K` ctx; keep `coder-perf` in `workspace:"share"` on hardware-ceiling gaps).
- **Hydrogen-only workers & fallback (never Neon or Claude/Sonnet):** Workers stay strictly on `gemini-4-hydrogen-{low,medium,high}` (`gemini-4-neon-high` is reserved for `coordinator` only). On transient 503 capacity or quota exhaustion on `gemini-4-hydrogen-high`, switch the affected worker with `swarm{action:"model"}` to `gemini-4-hydrogen-medium` rather than `kill`ing and re-`add`ing it, and report the switch. Never spawn or switch workers onto `gemini-4-neon-*` or `claude-*` unless the user explicitly asks.
