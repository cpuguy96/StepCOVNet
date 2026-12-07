---
description: Always-on continuous RSI and proactive self-improvement.
trigger: always_on
---

# Continuous RSI

- **Hardware-ceiling ratchet:** Push training & inference to hardware ceilings (`O(1)` streaming, compile/graph caches, fused batching, accelerators, `[PERF WARNING]` telemetry), strictly math-preserving (never hurt accuracy, discovery, or research depth) — never settle at "passing"; hoist wins into `src/` + siblings.
- **Proactive RSI:** Execute & verify clear, low-risk, reversible speed/workflow/agent fixes immediately without asking — pause to ask only when intent is ambiguous or actions are destructive/irreversible or external (e.g. remote pushes); promote durable fix + `JRN-…` via [agent-maintenance](../skills/agent-maintenance/SKILL.md) (workers→`@coordinator`).
- **E2E & modularity:** Verify E2E, triage warnings ([command-log-hygiene.md](command-log-hygiene.md)), avoid polling; split files early ([python-style.md](python-style.md)).
