---
description: Always-on continuous RSI.
trigger: always_on
---

# Continuous RSI

- **Hardware-ceiling ratchet:** Static gates (`60s` GPU/`110s` TPU/`2s/ch`/`85%`) are **floors** — ratchet toward ceilings (`O(1)`/caches/batching/compile), math-preserving; hoist `src/`+siblings.
- **Proactive RSI:** Execute/verify fixes immediately without asking (pause only if ambiguous/destructive; push [git-and-ci.md](git-and-ci.md)); promote in same wave+`JRN-…` ([agent-maintenance](../skills/agent-maintenance/SKILL.md), `@coordinator`).
- **Loop check:** Falsify before shipping: recalibrate noisy rules, code/defaults > prose, check invariants (consolidate docs, never `_tmp/`/dupes), add harder RED→GREEN test.
- **Hygiene:** Run unmocked user-facing CLI entrypoint + before/after timing/logs before claiming works/done (no mock/spy/grep/offering later); triage ([command-log-hygiene.md](command-log-hygiene.md)), no polling; split early ([python-style.md](python-style.md)).
