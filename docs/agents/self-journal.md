# Agent self-journal

Iterative improvements to agent behavior, process, and conventions on this project. **Not** a substitute for [EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md) or [DISCUSSION_NOTES.md](../research/DISCUSSION_NOTES.md) — those hold research findings; this holds **how we work better**.

**Order:** newest entries first (hot index `< 25 KB`, newest 20 rows below; detailed receipts live one per file in `docs/agents/journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md`; older rows archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md)).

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
| **Root cause**   | Why the agent and existing gates missed this in the first place (required; CI-enforced) |
| **Artifact**     | Path(s) created or updated (required)            |
| **Action taken** | One line: what the artifact enforces             |
| **Related**      | EXP-…, NOTE-…, skill name                        |
```

---

## Recent entries

| ID | Timestamp | Category | Title |
| -- | --------- | -------- | ----- |
| [JRN-20261222-05](journal/2026-12-22/JRN-20261222-05.md) | 2026-12-22 11:32:14 | fix | Scrub inherited GIT_DIR and repo-locator env vars across pre-push hook, pre_submit, and temp-repo tests |
| [JRN-20261222-04](journal/2026-12-22/JRN-20261222-04.md) | 2026-12-22 09:58:44 | steering | Enforce local host RAM headroom, single-tenant GPU across all workloads, and offline-only execution |
| [JRN-20261222-03](journal/2026-12-22/JRN-20261222-03.md) | 2026-12-22 01:40:23 | steering | Add catalog-independent magic-float AST gate in pre_submit/CI and deduplicate CPU/GPU MetaStacker constants |
| [JRN-20261222-02](journal/2026-12-22/JRN-20261222-02.md) | 2026-12-22 01:18:00 | steering | Bound StepCOVNet SSD caches, isolate pytest XDG cache, auto-sync ext4 clone, and codify verified WSL2 VHDX reclaim |
| [JRN-20261222-01](journal/2026-12-22/JRN-20261222-01.md) | 2026-12-22 02:05:30 | steering | Auto-authenticate check_github_ci via git credential fill, strip cross-host redirect auth, and skip green-job annotation storms on failed runs |
| [JRN-20261221-03](journal/2026-12-21/JRN-20261221-03.md) | 2026-12-21 23:35:00 | steering | Autonomous WSL2 /mnt/* 9P EIO ext4 recovery and multi-worker pytest RAM cap |
| [JRN-20261221-02](journal/2026-12-21/JRN-20261221-02.md) | 2026-12-21 22:50:00 | steering | Auto-mirror WSL /mnt/* pre_submit runs to isolated native ext4 shadow workspace |
| [JRN-20261221-01](journal/2026-12-21/JRN-20261221-01.md) | 2026-12-21 22:05:00 | steering | Detect slow CI/unit-test budget warnings mechanically in RSI hook and cut CI shard runtimes under budget |
| [JRN-20261220-01](journal/2026-12-20/JRN-20261220-01.md) | 2026-12-20 09:10:24 | steering | Enforce same-turn auto-fix on verified bugs found during diagnostic Do-it turns and harden Stop hook + beat_tracking micro-drift snap |
| [JRN-20261219-07](journal/2026-12-19/JRN-20261219-07.md) | 2026-12-19 23:59:00 | steering | Close multi-warning blind spot, TPU steady-state alarm fatigue, and TPU mmap/page-cache OOM+stall gaps |
| [JRN-20261219-06](journal/2026-12-19/JRN-20261219-06.md) | 2026-12-19 22:10:00 | steering | Add SLOW_AUX_WARMUP and aux_warmup>600s mechanical RSI gates after 79-min TPU V5E1 warmup blind spot |
| [JRN-20261219-05](journal/2026-12-19/JRN-20261219-05.md) | 2026-12-19 16:34:00 | steering | Enforce [RSI-HOOK:STEERING-UNPROMOTED] on Stop and verified-read integrity after unpromoted false-audit critique |
| [JRN-20261219-04](journal/2026-12-19/JRN-20261219-04.md) | 2026-12-19 10:49:00 | steering | Enforce blind pro/Neon PreToolUse push gate, mock-hygiene AST ratchet in CI, and 37.5x Phase 3 blend vectorization |
| [JRN-20261219-03](journal/2026-12-19/JRN-20261219-03.md) | 2026-12-19 09:26:00 | fix | Close blind-audit RSI/CI gate loopholes, mocked-helper anti-pattern, and leaky eval cases |
| [JRN-20261219-02](journal/2026-12-19/JRN-20261219-02.md) | 2026-12-19 09:08:00 | steering | Enforce mandatory Root cause (why missed) in JRN entries via CI gate |
| [JRN-20261219-01](journal/2026-12-19/JRN-20261219-01.md) | 2026-12-19 09:03:00 | fix | Persistent Phase 3 teacher shards + background-thread aux prefetch |
| [JRN-20261218-03](journal/2026-12-18/JRN-20261218-03.md) | 2026-12-18 11:28:00 | steering | Probe concurrent Colab provisioning first for independent post-canary models before serializing onto --reuse-session |
| [JRN-20261218-02](journal/2026-12-18/JRN-20261218-02.md) | 2026-12-18 10:42:00 | steering | Canary-to-scale warm-VM continuity on target slots & Hydrogen→Helium model-tier migration |
| [JRN-20261218-01](journal/2026-12-18/JRN-20261218-01.md) | 2026-12-18T00:18:07-06:00 | steering | Suppress >60s CUDA steady_gpu false positives on compiled AMP GPU-saturated long epochs (<=300 ms/step) |
| [JRN-20261217-01](journal/2026-12-17/JRN-20261217-01.md) | 2026-12-17T14:52:00-06:00 | steering | Keep pure "what now?"/"what's next?" orientation turns read-only until "do it" (exempt in rsi_hook.py + continuous-rsi.md + whats-next) |
*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
