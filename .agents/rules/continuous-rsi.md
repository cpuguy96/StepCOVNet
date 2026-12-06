---
description: Always-on continuous RSI speedup-first engineering and proactive self-improvement across all tasks.
trigger: always_on
---

# Continuous RSI

- **Hardware-ceiling ratchet:** Push training & inference toward hardware ceilings (`O(1)` streaming, compile/graph caches, fused batching, optimal accelerators, `[PERF WARNING]` telemetry) — never settle at "passing"; hoist wins into `src/` + siblings.
- **Proactive self-improvement:** Autonomously upgrade speed, agent behavior, and workflows without waiting for critique; promote the smallest durable fix (code/test > skill > rule) + `JRN-…` via [agent-maintenance](../skills/agent-maintenance/SKILL.md) (**workers** → `@coordinator`).
- **Real E2E checks:** Verify E2E behavior, triage warnings per [command-log-hygiene.md](command-log-hygiene.md), avoid polling loops.
- **Right-sized files:** Keep modules cohesive per [python-style.md](python-style.md) soft hints; split early by responsibility.
