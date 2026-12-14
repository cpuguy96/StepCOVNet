# Agent self-journal

Iterative improvements to agent behavior, process, and conventions on this project. **Not** a substitute for [EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md) or [DISCUSSION_NOTES.md](../research/DISCUSSION_NOTES.md) — those hold research findings; this holds **how we work better**.

**Order:** newest entries first (hot index `< 15 KB`, newest 20 rows below; detailed receipts live one per file in `docs/agents/journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md`; older rows archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md)).

**Same-turn promotion:** The journal is a receipt, not the fix. Every entry must cite an **Artifact** path (rule, skill, or code) created or updated **in the same turn** before the JRN is written. See [agent-maintenance skill](../../.agents/skills/agent-maintenance/SKILL.md).

## When to prepend

**Immediately** when the user makes a **steering correction** — how you decide, prioritize, run commands, log output, route docs, commit, etc. Do not wait for a long or “substantive” session to end.

**Also** when you discover:

- A mistake that wasted time or produced wrong conclusions
- A fix or workaround that should become default
- A user-established convention worth preserving
- A repeated workflow missing from `.agents/skills/`

**Periodically** during work: after discrete tasks with process lessons, when the same friction recurs, or before switching task areas — journal in the same session; do not defer everything to session end.

Maintenance rule: **artifact first, journal second** in the same turn; link `EXP-…` / `NOTE-…` when relevant.

## Entry format

Create `docs/agents/journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md` (with frontmatter or `# JRN-YYYYMMDD-NN: Short title` + field table) and run `python scripts/sync_doc_indexes.py` to update [Recent entries](#recent-entries) and roll rows beyond 20 into `docs/agents/journal/INDEX_ARCHIVE.md`.

```markdown
# JRN-YYYYMMDD-NN: Short title

| Field            | Value                                            |
| ---------------- | ------------------------------------------------ |
| **Timestamp**    | YYYY-MM-DD HH:MM:SS (system clock at write time) |
| **Category**     | mistake \| fix \| convention \| skill-gap        |
| **Summary**      | What happened                                    |
| **Artifact**     | Path(s) created or updated (required)            |
| **Action taken** | One line: what the artifact enforces             |
| **Related**      | EXP-…, NOTE-…, skill name                        |
```

---

## Recent entries

| ID | Timestamp | Category | Title |
| -- | --------- | -------- | ----- |
| [JRN-20261214-05](journal/2026-12-14/JRN-20261214-05.md) | 2026-12-14 14:25 CST | steering | Block indirect menu-permission fishing in Stop hook instead of asking user to pick non-destructive follow-ups |
| [JRN-20261214-04](journal/2026-12-14/JRN-20261214-04.md) | 2026-12-14 02:40 CST | steering | Lock perf thresholds across modules, auto-warn on fp32 non-MERT SSL archives, auto-prompt watch_run_perf, and guard peak RAM allocations in CI |
| [JRN-20261214-03](journal/2026-12-14/JRN-20261214-03.md) | 2026-12-14 02:32 CST | steering | Add mid-run watch_run_perf.py anomaly wakeup, block prose perf deferrals in rsi_hook.py, and chunk fp32->fp16 SSL gather |
| [JRN-20261214-02](journal/2026-12-14/JRN-20261214-02.md) | 2026-12-14 01:32 CST | steering | Align live CPU data stall (>15%) and GPU util (<75%) alarms across perf.py and rsi_hook.py (incl. user-pasted logs) |
| [JRN-20261214-01](journal/2026-12-14/JRN-20261214-01.md) | 2026-12-14 00:47:00 | steering | Block schedule-timer bypass of [RSI-HOOK:UNRESOLVED-ANOMALY] and eliminate 15x-37x fp16->fp32->fp16 Tri-SSL loader bottleneck |
| [JRN-20261213-12](journal/2026-12-13/JRN-20261213-12.md) | 2026-12-13 19:05:00 | steering | Add mechanical CUDA peak-VRAM telemetry and >=88% WDDM spillover warning across all trainers after rationalizing Ep 3 [PERF WARNING] |
| [JRN-20261213-11](journal/2026-12-13/JRN-20261213-11.md) | 2026-12-13 18:46:00 | steering | Fix val Tri-SSL <=20 GiB OOM & sibling split cap, de-compress continuous-rsi.md to plain English, and document Control-leakage eval confound |
| [JRN-20261213-10](journal/2026-12-13/JRN-20261213-10.md) | 2026-12-13 17:58:00 | steering | Generalize late-bug escape-ratchet across continuous-rsi.md and close local-vs-CI notebook/pre-push parity gap mechanically |
| [JRN-20261213-09](journal/2026-12-13/JRN-20261213-09.md) | 2026-12-13 17:27:00 | improvement | Add unprimed blind_pressure eval mode (Layer 3b) with anti-leakage validation and empirical 0/3 -> 3/3 A/B verification |
| [JRN-20261213-08](journal/2026-12-13/JRN-20261213-08.md) | 2026-12-13 17:19:00 | steering | Prevent retry-and-dismiss on worker crashes and tactical-fix-only closure via mechanical pre_submit guard + rule/trigger updates |
| [JRN-20261213-07](journal/2026-12-13/JRN-20261213-07.md) | 2026-12-13 16:31:00 | steering | Enforce upfront fused-kernel library checks (SDPA/fla)+CPU/TPU fallback and fix-not-suggest discipline |
| [JRN-20261213-06](journal/2026-12-13/JRN-20261213-06.md) | 2026-12-13 16:01:00 | steering | Add per-case agent-eval telemetry, Pro-tier grader policy (configs/agent_eval.json), eval-harness RSI, and drive all 15 suites to 100% pass |
| [JRN-20261213-05](journal/2026-12-13/JRN-20261213-05.md) | 2026-12-13 15:35:00 | steering | Generic Pro-medium grader policy in configs/agent_eval.json, mechanical resolved-model verification, and eval-harness RSI |
| [JRN-20261213-04](journal/2026-12-13/JRN-20261213-04.md) | 2026-12-13 15:16:00 | fix | Enforce hardware-floor audit upfront at feature-authoring time + fix GPU/val loops |
| [JRN-20261213-03](journal/2026-12-13/JRN-20261213-03.md) | 2026-12-13 14:43:00 | mistake | Never report Ep 2-3 as clean while [PERF WARNING] banners fire; fix --reuse-session SSD cache bypass, parallel song prefetch, and DeltaNet O(log N) scan |
| [JRN-20261213-02](journal/2026-12-13/JRN-20261213-02.md) | 2026-12-13 14:00:00 | mistake | Require config-diff audit before cloning training waves so proven knobs like `beat_grid_jitter_max_frames` are never silently dropped |
| [JRN-20261213-01](journal/2026-12-13/JRN-20261213-01.md) | 2026-12-13 13:14:00 | mistake | Replace manual hot/archive rolling with Option B single-source-of-truth `scripts/sync_doc_indexes.py` + CI parity check |
| [JRN-20261212-01](journal/2026-12-12/JRN-20261212-01.md) | 2026-12-12 18:27:00 | mistake | Enforce Epoch 2–3 perf-audit triage, `BiDelta` conv/ffn compilation, and L4/A100 batch scaling |
| [JRN-20261211-04](journal/2026-12-11/JRN-20261211-04.md) | 2026-12-11 23:08:10 | mistake | Proactively pipeline independent parallel work instead of waiting passively on one Colab run |
| [JRN-20261211-03](journal/2026-12-11/JRN-20261211-03.md) | 2026-12-11 18:12:18 | mistake | Pre-flight Drive payload/dtype audit, concurrent archive streaming (`COLAB_ARCHIVE_WORKERS=3`), and `--keep`/`--reuse-session` on Colab mint/train runs |
*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
