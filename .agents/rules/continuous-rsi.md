---
description: Always-on continuous RSI.
trigger: always_on
---

# Continuous RSI

- **Hardware-ceiling ratchet:** Push training/inference to hardware ceilings (`O(1)` streaming, caches, fused batching, accelerators, `[PERF WARNING]`), math-preserving (never hurt accuracy/discovery/research); hoist wins into `src/` + siblings.
- **Proactive RSI:** Execute & verify clear reversible fixes immediately without asking (pause only if ambiguous/destructive/external e.g. push); promote fix + `JRN-…` via [agent-maintenance](../skills/agent-maintenance/SKILL.md) (workers→`@coordinator`).
- **Loop & invariant check:** Falsify fixes before shipping: recalibrate noisy rules, prefer code/defaults over prose, check persistence/scope & consolidate into existing docs (never `_tmp/`/dupes), add a harder RED→GREEN test per fix.
- **Hygiene:** Verify E2E, triage warnings ([command-log-hygiene.md](command-log-hygiene.md)), no polling; split files early ([python-style.md](python-style.md)).
