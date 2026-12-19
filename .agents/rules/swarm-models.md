---
description: Swarm coordinator and worker model tiering under Orchestrator / Plan-Execute mode. Apply whenever starting, adding workers to, or switching models in any /swarm session.
trigger: model_decision
---

# Swarm model tiering (Orchestrator & effort levels)

## 1. Orchestrator / Plan-Execute coordinator pin

- Under Plan-Execute / Orchestrator mode, planning turns run on the user's selected top model (for example `Gemini 4 Neon (High)` / `gemini-4-neon-high`) while execution turns run on a faster execution model (such as `gemini-4-helium-high`).
- Creating a swarm during an execution turn registers `coordinator` on the execution model by default if `model` is left unset.
- **Turn-1 & post-compaction drift audit:** Check `coordinator`'s live model via `swarm{action:"status"}` **both on Turn 1** right after creating the swarm **and immediately after resuming from `exit_plan_mode` / context compaction** (where `coordinator` can drift back to `gemini-4-helium-high`), and immediately call `swarm{action:"model", name:"coordinator", model:"gemini-4-neon-high"}` whenever drifted.

## 2. Role-based Helium effort tiering (user-authorized)

Inspect live model IDs with `swarm{action:"models"}` and pass explicit `model` on every `swarm{action:"add"}` call (or switch existing members with `swarm{action:"model"}` only while `waiting` — never mid-turn while `working`):

| Effort tier | Model ID | Assigned roles |
| --- | --- | --- |
| **Low** | `gemini-4-helium-low` | `monitor*`, `perf-watch*` (`workspace:"inherit"`, read-only), and `lane-*` GPU/TPU launcher workers |
| **Medium** | `gemini-4-helium-medium` | Routine `analyst` diagnostics/sweeps, routine CLI `verifier` checks, and boilerplate PRs |
| **High** | `gemini-4-helium-high` | `researcher`, core `src/` `coder-*` / `coder-perf*` (`workspace:"share"` roofline work), and subtle Tier-C `verifier` PR diff audits (down-tier to `medium`/`low` after audit) |

- **Performance coverage:** Never omit or defer `perf-watch` or `coder-perf` in multi-hour autoresearch swarms merely because static checks print `Perf PASS` — launch them on Turn 1 (have `perf-watch` always post a concise 4-line `15m telemetry:` summary tagging `@coordinator` every 15 min plus `[WARN]`/`[BLOCK]` alerts and rotate `<100K` ctx; keep `coder-perf` in `workspace:"share"` on hardware-ceiling gaps).
- **Helium-only workers & tiered blind auditors (user-authorized):** Swarm workers stay strictly on `gemini-4-helium-{low,medium,high}` (`gemini-4-neon-high` is reserved for `coordinator`). On transient 503 capacity or quota exhaustion on `gemini-4-helium-high`, switch the affected worker with `swarm{action:"model"}` to `gemini-4-helium-medium` rather than `kill`ing and re-`add`ing it, and report the switch. Never spawn or switch swarm workers onto `claude-*` unless explicitly asked.
- **Tiered zero-context blind auditors (`invoke_subagent`, `TypeName="research"`):**
  - **Routine per-push blind audits:** `Model="pro"` (`Gemini Helium (High)`) — fast, low-quota, enforced mechanically before `git push` by `[RSI-HOOK:BLIND-AUDIT-REQUIRED]`.
  - **High-stakes / milestone blind audits:** `Model="Gemini Neon (High)"` — cross-family adversarial diversity against Helium coders for Phase promotions, `champion.json`/`fast.json` releases, OOD firewall or `rsi_hook.py` security-gate changes, and deep ML math (distillation, losses, causal state).
