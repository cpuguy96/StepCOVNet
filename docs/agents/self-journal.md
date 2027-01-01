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
| [JRN-20270101-01](journal/2027-01-01/JRN-20270101-01.md) | 2027-01-01 14:15:00 | fix | Prevent stuck pressed arrows on website Before Play / Paused screens and unpressed-lane flashes on release |
| [JRN-20261231-05](journal/2026-12-31/JRN-20261231-05.md) | 2026-12-31 21:55:00 | fix | Centralize Android swipe-back navigation across all mobile screens, sheets, modals, and root tabs |
| [JRN-20261231-04](journal/2026-12-31/JRN-20261231-04.md) | 2026-12-31 11:51:03 | steering | Block first-person declarative self-deferrals at Stop and surface Stage-2 decode time, [CACHE-ASYMMETRY], and [DECODE-COUNT-MISMATCH] in E2E before/after scoreboards |
| [JRN-20261231-03](journal/2026-12-31/JRN-20261231-03.md) | 2026-12-31 11:45:10 | steering | Enforce workspace=share clean reset hook, ban 0.00 CU local filler micro-sweeps, and forbid stripping campaign_ratchet.py on perf-watch rotation |
| [JRN-20261231-02](journal/2026-12-31/JRN-20261231-02.md) | 2026-12-31 11:41:30 | fix | Align GameEngine and mobile playfield to canonical StepMania/ITG per-lane rules (zero empty-column misses, symmetric ±180 ms deadzone, active-roll protection, mobile lead-in & song-end hold parity) |
| [JRN-20261231-01](journal/2026-12-31/JRN-20261231-01.md) | 2026-12-31 01:15:30 | steering | Enforce tactile mobile back buttons, silent file-picker cancels, minimalist player-first copy, HTMLAudioElement Bluetooth Audio Sync calibrator, true-mobile auto-Downscroll, crisp touch/hold feel, and honest Autoplay completion |
| [JRN-20261230-03](journal/2026-12-30/JRN-20261230-03.md) | 2026-12-30 15:40:00 | perf | Batched Stage-1 grounding, DeltaNet FLA prewarm/CUDAGraph guard, and Stage-2 CUDA cpp_wrapper + uniform valid_mask |
| [JRN-20261230-02](journal/2026-12-30/JRN-20261230-02.md) | 2026-12-30 11:31:00 | fix | Stage-2 non-finite train/val fail-fast guard and NAN_OR_INF_LOSS live watcher ratchet |
| [JRN-20261230-01](journal/2026-12-30/JRN-20261230-01.md) | 2026-12-30 21:36:30 | steering | Simplify mobile (<640px) homepage preview card to 1 header row + single options/export popover + calm canvas + sole 48px bottom Play CTA |
| [JRN-20261229-18](journal/2026-12-29/JRN-20261229-18.md) | 2026-12-29 13:34:45 | escape-ratchet | Preserve SelectionChart sidecar fields in roll_predict via dataclasses.replace and sweep stems48/chroma forwarding across generator and joint_rerank_scorer |
| [JRN-20261229-17](journal/2026-12-29/JRN-20261229-17.md) | 2026-12-30 00:25:00 | steering | Flatten inline ChartControlsBar to 2 balanced <640px rows with >=44px touch targets and zero orphan wrapped controls |
| [JRN-20261229-16](journal/2026-12-29/JRN-20261229-16.md) | 2026-12-29 23:41:00 | steering | Enforce Results Notes Hit totalNotes denominator parity and 3-part Early/On beat/Late timing conservation across Web, Desktop Studio, and Mobile |
| [JRN-20261229-15](journal/2026-12-29/JRN-20261229-15.md) | 2026-12-29 22:55:30 | steering | Enforce Pause shortcut-badge restraint, centered 3-tier Pause stack, zero raw native <select> in dark chart UI, and Cloudflare KV/edge caching |
| [JRN-20261229-14](journal/2026-12-29/JRN-20261229-14.md) | 2026-12-29 21:13:54 | steering | Enforce hands-on-keys Space Resume with 1.8s countdown, hugged song pill, calm inline Results, Full-Screen Next song continuity, honest Watch CTA, and plain-English restart copy |
| [JRN-20261229-13](journal/2026-12-29/JRN-20261229-13.md) | 2026-12-29 19:14:00 | steering | Enforce Spatial Continuity across Inline Desktop Pause vs Full-Screen 2-Column Pause with zero control duplication |
| [JRN-20261229-12](journal/2026-12-29/JRN-20261229-12.md) | 2026-12-29 18:49:00 | steering | Enforce borderless-first desktop chrome, 2-pane Studio sidebar, Spatial Continuity Results, Gestalt Common Region restart box, and online difficulty selection |
| [JRN-20261229-11](journal/2026-12-29/JRN-20261229-11.md) | 2026-12-29 18:15:00 | steering | Remove orphan modal sub-headers, enforce 60-30-10 neutral chrome & WCAG >= 6:1 tonal difficulty text, and lock symmetric Space/Esc/Enter desktop shortcuts |
| [JRN-20261229-10](journal/2026-12-29/JRN-20261229-10.md) | 2026-12-29 18:04:00 | steering | Ban echoed section headers & cross-modal Options duplication, keep Mobile App Settings a frameless tab, and align Web Upload with live LiveGenerator |
| [JRN-20261229-09](journal/2026-12-29/JRN-20261229-09.md) | 2026-12-29 17:50:00 | steering | Enforce device-native Desktop mouse+keyboard ergonomics vs Mobile thumb ergonomics, Top-Right Pause, monochrome SVG Export icon, and zero instructional filler |
| [JRN-20261229-08](journal/2026-12-29/JRN-20261229-08.md) | 2026-12-29 17:12:00 | steering | Enforce holistic 4-edge ergonomics, both-direction playfield symmetry, concise sentence-case verbs, unified Results stepper parity, and pre-presentation sweep gate |
| [JRN-20261229-07](journal/2026-12-29/JRN-20261229-07.md) | 2026-12-29 16:34:00 | steering | Enforce unified cross-platform UI design system, clean Pause-to-Options separation, direct-tap lanes, zero-shift rails, and player-focused copy |
*(Older entries archived in [journal/INDEX_ARCHIVE.md](journal/INDEX_ARCHIVE.md).)*
