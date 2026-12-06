---
description: Always-on continuous RSI speedup-first engineering and proactive self-improvement across all tasks.
trigger: always_on
---

# Continuous RSI

- **Speedup-first & ratchet:** Build `O(1)` streaming, caching/batching, and profiling (`[PERF WARNING]`) first-pass; never treat static limits (`60s`) as "fast enough" — push hot paths lower and fix slowdowns vs prior best; hoist wins into `src/` + siblings.
- **Proactive self-improvement:** On recurring friction or blind spots (without critique), promote the smallest durable fix (code/test > skill > scoped/model-decision rule) and log `JRN-…` via [agent-maintenance](../skills/agent-maintenance/SKILL.md) — **workers** report to `@coordinator`.
- **Real E2E checks:** Verify E2E behavior, triage warnings per [command-log-hygiene.md](command-log-hygiene.md), avoid polling loops.
- **Right-sized files:** Keep modules cohesive per [python-style.md](python-style.md) soft hints; split early by responsibility.
