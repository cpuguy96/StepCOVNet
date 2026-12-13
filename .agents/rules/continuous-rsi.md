---
description: Always-on RSI.
trigger: always_on
---

# Continuous RSI

- **Hardware-ceiling ratchet:** Gates (`60s`/`110s`/`2s/ch`/`85%`) are **floors**, **upfront at authoring** (not post-hoc): audit prod shapes (no toy) for byte/PCIe/gather/cast, compile, train+**val/eval** batch/prefix; ratchet to ceiling (`O(1)`/caches/batch/compile), math-preserving; hoist `src/`+siblings.
- **Proactive RSI:** Act/verify without asking (pause only if ambiguous/destructive; [git-and-ci.md](git-and-ci.md)); promote same wave+`JRN-…` ([agent-maintenance](../skills/agent-maintenance/SKILL.md), `@coordinator`).
- **Loop check:** Falsify pre-ship: recalibrate noisy rules, code>prose, no `_tmp/`/dupes, ratchet eval suite+harness (harder RED→GREEN, telemetry, Pro-med grader).
- **Hygiene:** Unmocked user-facing CLI + before/after timing/logs before done (no mock/spy/grep/offering later); [command-log-hygiene.md](command-log-hygiene.md), no polling; split ([python-style.md](python-style.md)).
