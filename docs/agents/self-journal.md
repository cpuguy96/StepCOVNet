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
| [JRN-20261225-05](journal/2026-12-25/JRN-20261225-05.md) | 2026-12-25 03:02:00 | steering | Prune hand-rolled workflow shell-lexer bloat into strict single-command allowlist and codify structural guardrail policy |
| [JRN-20261225-04](journal/2026-12-25/JRN-20261225-04.md) | 2026-12-25 02:10:00 | steering | Close GitHub Dependabot and CodeQL Actions parity gap with mechanical workflow/npm security gates, pre-push enforcement, and git-and-ci rule ratchet |
| [JRN-20261225-03](journal/2026-12-25/JRN-20261225-03.md) | 2026-12-25 09:15:00 | steering | Hoist generation bucket-aligned chunking, persistent XDG feature caches, batched Stage-2A, and high-util throughput guard |
| [JRN-20261225-02](journal/2026-12-25/JRN-20261225-02.md) | 2026-12-25 01:51:00 | steering | Live GPU duty-cycle guard, E2E GPU-flatline elimination, and bounded realistic-scope blind-audit cap |
| [JRN-20261225-01](journal/2026-12-25/JRN-20261225-01.md) | 2026-12-25 00:45:35 | skill-gap | Enforce full-pack multi-difficulty musical feel audits (pack_feel_audit.py), promote 2026.12.24-s2a-stems48-drumsim, and close blind-pro audit gaps |
| [JRN-20261224-06](journal/2026-12-24/JRN-20261224-06.md) | 2026-12-24 23:23:00 | steering | Distill brand-identity-iconography skill, deepen web-ui-design foundations, and ship StepPulse Arcade mark + zero-clipping guards |
| [JRN-20261224-05](journal/2026-12-24/JRN-20261224-05.md) | 2026-12-24 20:41:00 | steering | Enforce spatial signposting, Watch/Play Along mute symmetry, and quiet canvas restraint in web-ui-design |
| [JRN-20261224-04](journal/2026-12-24/JRN-20261224-04.md) | 2026-12-24 19:53:00 | steering | Enforce customer-facing public Research/UI hygiene, narrow PII consent scoping, and distilled web-ui-design skill |
| [JRN-20261224-03](journal/2026-12-24/JRN-20261224-03.md) | 2026-12-24 14:35:00 | steering | Enforce zero-PII newcomer UX sibling sweeps, question-form steering detection, and sentence-scoped ACT-DONT-ASK hook guards |
| [JRN-20261224-02](journal/2026-12-24/JRN-20261224-02.md) | 2026-12-24 12:12:00 | steering | Promote reference-free 5-dimension musicality & choreography metrics across audit_generated_charts and eval_e2e_charts with playtest-to-metric skill rule |
| [JRN-20261224-01](journal/2026-12-24/JRN-20261224-01.md) | 2026-12-24 06:30:00 | escape-ratchet | Cap Stage-2 _aux_cache RAM via lock-free SimpleQueue weakref LRU, fix resumed steady_epoch & Phase-1 watchdog floor, and promote 2026.12.24-jump-unlock |
| [JRN-20261223-05](journal/2026-12-23/JRN-20261223-05.md) | 2026-12-23 23:14:00 | ci-parity | Isolate per-worker NUMBA_CACHE_DIR in pytest conftest and fix dead librosa mock in regularize_test |
| [JRN-20261223-04](journal/2026-12-23/JRN-20261223-04.md) | 2026-12-23 22:38:00 | steering | Enforce proactive non-GPU overlap and mid-loop mutation guard in wsl-gpu-stepcovnet plus playtest fix stack and cross-suite VRAM eviction |
| [JRN-20261223-03](journal/2026-12-23/JRN-20261223-03.md) | 2026-12-23 16:41:22 | fix | Ship 3-part E2E eval speedup stack (per-row fast-transition sweep fusion, per-member Stage-1 float32 cache, and single-process multi-suite runner) with blind-audit hardening |
| [JRN-20261223-02](journal/2026-12-23/JRN-20261223-02.md) | 2026-12-23 14:38:22 | fix | Close eval_e2e vs generate.py fast-transition parity skew, widen compiled CUDA solo decoding, and harden preset/sweep/scoring guard boundaries |
| [JRN-20261223-01](journal/2026-12-23/JRN-20261223-01.md) | 2026-12-23 09:33:15 | ci-parity | Expand pre_submit --no-cov coverage gate to tools/ and reverse importers, fix intro_holds boundary test, and cap CI concurrency at 18 |
| [JRN-20261222-11](journal/2026-12-22/JRN-20261222-11.md) | 2026-12-22 22:03:00 | steering | Replace sequential GPU E2E loops for Stage-1 decode knobs with 100x+ faster pure-CPU Stage-1 decode sweep CLI |
| [JRN-20261222-10](journal/2026-12-22/JRN-20261222-10.md) | 2026-12-22 17:16:00 | steering | Enforce separate variant=GPU vs variant=TPU V5E1 concurrent Colab pools, GPU 412 diagnostic hint, and k4_itgpt train_ss_prob ratchet |
| [JRN-20261222-09](journal/2026-12-22/JRN-20261222-09.md) | 2026-12-22 13:45:00 | steering | Enforce human-made StepMania pack export hygiene (sibling media/lyrics, clean #TITLE prefix stripping, and zero stray files in output/) |
| [JRN-20261222-08](journal/2026-12-22/JRN-20261222-08.md) | 2026-12-22 13:12:00 | steering | Enforce Turn-1 perf-watch telemetry, early 60-90s log scan, and champion superbatch arm cap on all GPU/eval swarms plus 8.15x vectorized Stage-2A scoring |
*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
