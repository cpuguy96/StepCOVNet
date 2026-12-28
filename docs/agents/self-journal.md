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
| [JRN-20261227-13](journal/2026-12-27/JRN-20261227-13.md) | 2026-12-27 23:59:00 | steering | Overhaul all 7 publication figures (F1–F7) with print palette restraint, inline schematics, and unmocked 7-figure Agg bbox/glyph guards |
| [JRN-20261227-12](journal/2026-12-27/JRN-20261227-12.md) | 2026-12-27 23:39:00 | steering | Sync README, PIPELINE_ARCHITECTURE, web walkthrough, and paper F2_pipeline with mechanical cross-repo CI parity guards |
| [JRN-20261227-11](journal/2026-12-27/JRN-20261227-11.md) | 2026-12-27 22:26:00 | steering | Make new-machine Drive workspace & preset bootstrap autonomous and torch-free in AGENTS.md and colab-gpu-stepcovnet |
| [JRN-20261227-10](journal/2026-12-27/JRN-20261227-10.md) | 2026-12-27 21:20:00 | steering | Surface Champion-to-Fast distillation lineage visually & accurately in architecture SVG footer with config-backed KD guards |
| [JRN-20261227-09](journal/2026-12-27/JRN-20261227-09.md) | 2026-12-27 21:04:00 | steering | Make architecture SVG self-contained with 3-role distinction, enlarged schematics, live-accurate Stage 2A priors, and zero-math preset counts |
| [JRN-20261227-08](journal/2026-12-27/JRN-20261227-08.md) | 2026-12-27 20:21:00 | steering | Enforce restrained monochrome palette, structural-only scope, README-scale legibility, and plain difficulty copy on architecture SVGs |
| [JRN-20261227-07](journal/2026-12-27/JRN-20261227-07.md) | 2026-12-27 23:22:00 | steering | Ban opposing absolute canvas overlays, enforce 4-viewport pairwise non-overlap across modals/views, and eliminate Tooltip click-focus flicker |
| [JRN-20261227-06](journal/2026-12-27/JRN-20261227-06.md) | 2026-12-27 21:21:00 | steering | Unify Desktop Studio generation progress, Best/Ready parity, option lockout, Console Logs drawer, Edit Chart Info modal, unified chart dock, and Beat This! VRAM Unload |
| [JRN-20261227-05](journal/2026-12-27/JRN-20261227-05.md) | 2026-12-27 15:52:00 | steering | Fix Desktop Studio walkthrough state awareness, Models false affordances, plain-English copy, header version/update check, and web-ui-design preview gate |
| [JRN-20261227-04](journal/2026-12-27/JRN-20261227-04.md) | 2026-12-27 13:31:00 | steering | Audit and close Modal GPU image, OTA sync, and backbone preloading gaps with mechanical pyproject desktop-dep parity test |
| [JRN-20261227-03](journal/2026-12-27/JRN-20261227-03.md) | 2026-12-27 13:06:04 | steering | Block vacuous 0-activation and noise-sculpted post-processing heuristics via candidate_gate.py --postproc-heuristic and research-session-workflow anti-rule-creep ban |
| [JRN-20261227-02](journal/2026-12-27/JRN-20261227-02.md) | 2026-12-27 12:17:00 | steering | Auto-publish public GitHub weights on preset promotion, auto-pull verified presets/weights in Desktop & CLI, and fix WHATS_NEXT_QUERY_RE stop-hook double response |
| [JRN-20261227-01](journal/2026-12-27/JRN-20261227-01.md) | 2026-12-27 10:20:45 | steering | Enforce automatic same-wave fast.json parity on champion promotions (promote_champion/preset_staging parity guard + research-session-workflow checklist) and upgrade fast.json to 2026.12.27-fast-drumsim |
| [JRN-20261226-04](journal/2026-12-26/JRN-20261226-04.md) | 2026-12-26 16:12:55 | steering | Enforce generalization-first pre-OOD candidate selection gate (tools/research/candidate_gate.py) to prevent user-reported song overfitting and adaptive Blind OOD fallback |
| [JRN-20261226-03](journal/2026-12-26/JRN-20261226-03.md) | 2026-12-26 13:39:54 | steering | Eliminate Stage1Axial2DNet 28.6% conv1D_NCHW_wgrad_general bottleneck (1.50x speedup) and enforce automatic op-level CUDA profiling on saturated-util slow epochs |
| [JRN-20261226-02](journal/2026-12-26/JRN-20261226-02.md) | 2026-12-26 07:13:35 | bugfix | Fix multi-suite Phase-2 -> Phase-1 CUDA OOM via Stage-2A planner release, pre-STFT SSL offload, and cuFFT/cuDNN CUDA->CPU OOM fallback |
| [JRN-20261226-01](journal/2026-12-26/JRN-20261226-01.md) | 2026-12-26 15:37:30 | steering | Fix Windows MSIX WindowsApps uv.exe Access Denied in v2.1.1 and promote branded Microsoft Store download button rule |
| [JRN-20261225-09](journal/2026-12-25/JRN-20261225-09.md) | 2026-12-25 22:33:42 | bugfix | Fix Stage-1 opening-beat downbeat drops, <65ms triplet-vs-8th collisions / 16th-stream holes, Stage-2 legal-mask fast jump-overlap avoidance, and Best-of-N perf budget scaling |
| [JRN-20261225-08](journal/2026-12-25/JRN-20261225-08.md) | 2026-12-25 19:00:00 | bugfix | Fix Stage-2 hold-jack / drum-repeat / 3-panel-hand bugs and Stage-B Best-of-8 jack-spam selection exposed by Cinderella Romance |
| [JRN-20261225-07](journal/2026-12-25/JRN-20261225-07.md) | 2026-12-25 11:39:00 | steering | Close three clean-checkout CI parity gaps (gitignored web/worker/lib, undeclared simfile import, and gitignored ui_dist doc check) |
*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
