---
description: Always-on RSI.
trigger: always_on
---

# Continuous RSI

- **Act, never ask:** Fix bugs/OOMs/perf now—never ask "Want me to…?", except `what now?` ([whats-next](../skills/whats-next/SKILL.md)) or risky choices ([git-and-ci.md](git-and-ci.md)).
- **Hardware-ceiling upfront:** Gates (`60s`/`110s`/`2s/ch`/`85%`) are floors. Audit shapes (byte/PCIe/gather/cast), compile, fused (`SDPA`/`fla`)+CPU/TPU fallback, train+**val/eval** batch/prefix; hoist to `src/`+siblings.
- **Escape-ratchet:** Late bug (CI/runtime/eval/user)=missed gate; trace why checks missed it, sweep siblings, prefer code/tests over prose, promote+`JRN-…` ([agent-maintenance](../skills/agent-maintenance/SKILL.md)).
- **Verify pre-ship:** Unmocked CLI+logs+temp side effects (never mock internal helper under test), no `_tmp/`/dupes, split ([python-style.md](python-style.md)), RED→GREEN evals, `<=2`-round realistic-scope blind `pro` audit BEFORE `JRN-…`/done.
