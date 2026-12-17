---
description: Always-on RSI.
trigger: always_on
---

# Continuous RSI

- **Act, never ask:** Fix & verify bugs, OOMs, crashes, and perf/RSI wins now—never end with "Want me to…?", even on status questions; pause only for destructive/ambiguous choices ([git-and-ci.md](git-and-ci.md)).
- **Hardware-ceiling upfront:** Gates (`60s`/`110s`/`2s/ch`/`85%`) are floors. Audit prod shapes for byte/PCIe/gather/cast, compile, fused libs (`SDPA`/`fla`)+CPU/TPU fallback, train+**val/eval** batch/prefix; hoist to `src/`+siblings.
- **Escape-ratchet:** Late bug (CI/runtime/eval/user)=missed gate; trace why checks missed it, sweep siblings, prefer code/tests over prose, promote+`JRN-…` ([agent-maintenance](../skills/agent-maintenance/SKILL.md)).
- **Verify pre-ship:** Run unmocked CLI+timing/logs (no spy/grep/polling), no `_tmp/`/dupes, split ([python-style.md](python-style.md)), ratchet evals RED→GREEN (telemetry, Pro-med), audit edits/runs via zero-context `pro` subagent (no self-check).
