---
description: Always-on continuous RSI and proactive self-improvement.
trigger: always_on
---

# Continuous RSI

- **Hardware-ceiling ratchet:** Push training & inference to hardware ceilings (`O(1)` streaming, caches, fused batching, accelerators, `[PERF WARNING]`), math-preserving (never hurt accuracy/discovery/research); hoist wins into `src/` + siblings.
- **Proactive RSI:** Execute & verify clear, reversible fixes immediately without asking (pause only if ambiguous, destructive/irreversible, or external e.g. push); promote fix + `JRN-…` via [agent-maintenance](../skills/agent-maintenance/SKILL.md) (workers→`@coordinator`).
- **Loop & invariant check:** Recalibrate rules/thresholds when triggers repeat or miss waste; verify each fix satisfies its persistence & scope invariant (never `_tmp/` for durable state).
- **Hygiene:** Verify E2E, triage warnings ([command-log-hygiene.md](command-log-hygiene.md)), no polling; split files early ([python-style.md](python-style.md)).
