---
description: Swarm coordinator/worker model tiering and mandatory perf-watch telemetry under Orchestrator / Plan-Execute mode. Apply whenever starting, adding workers to, or switching models in any /swarm session.
trigger: model_decision
---

# Swarm model tiering (Orchestrator, Helium & surgical Neon)

## 1. Orchestrator / Plan-Execute coordinator pin

- Under Plan-Execute / Orchestrator mode, planning turns run on `gemini-4-neon-high` (or `gemini-4-neon-xhigh`) while execution turns run on `gemini-helium-high`, leaving `coordinator` on Helium if `model` is unset.
- **Turn-1 & post-compaction drift audit:** Check `coordinator` via `swarm{action:"status"}` **on Turn 1** and **after `exit_plan_mode` / compaction**; re-pin via `swarm{action:"model", name:"coordinator", model:"gemini-4-neon-high"}` (or `xhigh` if selected) whenever drifted.

## 2. Need-based Helium + surgical Neon tiering (pre-authorized)

Inspect live IDs via `swarm{action:"models"}` and pass explicit `model` on every `swarm{action:"add"}` (omitting `model` inherits `@coordinator`'s Neon model). Switch existing members via `swarm{action:"model"}` only while `waiting`. **Permanently ban Gemini Carbon and all third-party/Claude models** (zero exceptions, enforced by `PreToolUse` on `swarm`/`invoke_subagent`).

| Tier | Model ID (live / alias) | Assigned roles & surgical triggers |
| --- | --- | --- |
| **Helium Low** | `gemini-helium-low` (`gemini-4-helium-low`) | **Locked:** `monitor*`, `perf-watch*` (`workspace:"inherit"`, read-only), `lane-*` launchers (NEVER Neon) |
| **Helium Med** | `gemini-helium-medium` (`gemini-4-helium-medium`) | Routine `analyst`, routine CLI `verifier`, boilerplate/config/README patches |
| **Helium High** | `gemini-helium-high` (`gemini-4-helium-high`) | Default `researcher`, standard `src/` `coder-*` / `coder-perf*` (`workspace:"share"`), routine Tier-C diffs |
| **Neon Med** | `gemini-4-neon-medium` | **Surgical:** coupled Tier-C `coder`/`coder-perf`, or stall-escalation after 2 failed Helium rounds / subtle blocker |
| **Neon High** | `gemini-4-neon-high` | **Surgical:** high-stakes pre-merge `verifier` (ML math, losses, KD, augmentations, causal state, OOD firewall, presets, `rsi_hook.py`), deeply mathematical Tier-C `coder`, or Plateau Auto-Pivot (`>=3` runs `< +10 bps`) / Outer Meta-Loop `critic`/`researcher`/`analyst` burst |

- **Optimal assignment & single-deliverable lease (no concurrency cap):** Default to Helium and lift to Neon only when a trigger above applies (pre-authorized autonomously; no worker-count cap when multiple tasks qualify). **Never** assign `gemini-4-neon-xhigh` to workers (coordinator only) or switch `name="all"` to Neon. Require a 1-line `Neon need: <reason>` in `brief` on Neon `add` (and on the board for Neon `model` switches), and immediately `kill` (ephemeral `verifier`/`critic`/`coder`) or down-tier to Helium via `swarm{action:"model"}` (standing `researcher`/`analyst`/`coder-perf`) once that single deliverable lands.
- **Downward-only 503 fallback & adaptive telemetry:** On transient 503/quota, step **downward** in place while `waiting` (`neon-high → neon-medium → helium-high`; `helium-high → helium-medium`), report the switch, never `kill`+re-`add`, and never step upward from Helium to Neon. Burn telemetry (`python scripts/audit_swarm_burn.py --window_min 60`) enforces tunable Neon-worker ctx (`150K`/`100K`) and share (`35%`, `1.5M eq/h` floor) guards — recalibrate them over time as telemetry clarifies optimal values.
- **Performance & anomaly coverage (ALL GPU/TPU/eval swarms):** Never omit `perf-watch` (`gemini-helium-low`, `workspace:"inherit"`, read-only) on Turn 1 in **any** `/swarm` running multi-minute GPU/TPU training, E2E sweeps, or generation, even on `Perf PASS` (add `coder-perf` in `workspace:"share"` for autoresearch/roofline gaps): run (1) an **early `60–90s` first-unit wake check** scanning `[PERF WARNING]`, `[QUALITY WARNING]`, `ms/step`, VRAM, and host RAM/swap, and (2) recurring **`15m telemetry:`** 4-line summaries tagging `@coordinator` + `[WARN]`/`[BLOCK]` alerts (`<100K` ctx). Size local CUDA `champion` superbatch sweep arms dynamically from live VRAM (`torch.cuda.get_device_properties(device).total_memory`) and live `ms/step` to stay `<80 ms/step`.
- **Independent zero-context pre-push blind auditors (`invoke_subagent`, `TypeName="research"`):** A swarm Neon `verifier` catches pre-merge bugs before GPU runs but **never replaces** the zero-context pre-push blind audit (swarm verifiers share the board). Routine per-push: `Model="pro"` (`Gemini Helium (High)`, enforced by `[RSI-HOOK:BLIND-AUDIT-REQUIRED]`). High-stakes / milestone: `Model="Gemini Neon (High)"` (Phase promotions, `champion.json`/`fast.json`, OOD firewall, `rsi_hook.py`, deep ML math). Cap fix-recheck loops at `<= 2` rounds (`[RSI-HOOK:AUDIT-THRASH]` at `>= 3`), realistic scope only.
