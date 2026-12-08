---
description: Always-on continuous RSI.
trigger: always_on
---

# Continuous RSI

- **Hardware-ceiling ratchet:** Static gates (`60s` GPU/`110s` TPU/`2s/ch`/`85%`) are **floors only** — downward-ratchet targets after every win toward hardware ceilings (`O(1)` streaming, caches, batching, compile), math-preserving (never hurt accuracy); hoist into `src/` + siblings.
- **Proactive RSI:** Execute & verify clear reversible fixes immediately without asking (pause only if ambiguous/destructive/push); promote fix + `JRN-…` via [agent-maintenance](../skills/agent-maintenance/SKILL.md) (workers→`@coordinator`).
- **Loop & invariant check:** Falsify fixes before shipping: recalibrate noisy rules, prefer code/defaults over prose, consolidate into existing docs (never `_tmp/`/dupes), add a harder RED→GREEN test per fix.
- **Hygiene:** Verify E2E, triage warnings ([command-log-hygiene.md](command-log-hygiene.md)), no polling; split files early ([python-style.md](python-style.md)).
