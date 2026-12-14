---
description: Always-on RSI.
trigger: always_on
---

# Continuous RSI

- **Hardware-ceiling:** Gates (`60s`/`110s`/`2s/ch`/`85%`)=**floors**, **upfront**: audit prod shapes (no toy) byte/PCIe/gather/cast, compile, fused libs (`SDPA`/`fla`)+CPU/TPU fallback, train+**val/eval** batch/prefix; ratchet (`O(1)`/cache/batch), math-preserving; hoist `src/`+siblings.
- **Proactive & escape-ratchet:** Fix/verify now—never suggest/offer wins ([git-and-ci.md](git-and-ci.md)); late bug (CI/runtime/eval/user)=gate miss→trace *why* earlier checks missed it, sweep siblings & harden earliest cheap check same change; promote+`JRN-…` ([agent-maintenance](../skills/agent-maintenance/SKILL.md)).
- **Loop & hygiene:** Falsify pre-ship: code>prose, no `_tmp/`/dupes, ratchet evals+harness (RED→GREEN, telemetry, Pro-med); unmocked CLI+timing/logs pre-done (no mock/spy/grep); [command-log-hygiene.md](command-log-hygiene.md), no polling; split ([python-style.md](python-style.md)).
