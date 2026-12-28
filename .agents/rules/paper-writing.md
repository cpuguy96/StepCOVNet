---
description: Publication-ready manuscript writing, self-contained pedagogy, figure visual craft & verification, author header policy, and downstream bib/ledger/web synchronization for paper/ and figure builders.
globs: "{paper/**,docs/research/PAPER_*.md,tools/research/generate_paper_figures.py,tools/research/paper_figures_*.py}"
trigger: glob
---

# Paper manuscript and figure standards

## Self-contained prose and terminology (`paper/sections/01..07`)

- **Explain on first mention:** Write for ML/MIR readers outside DDR/ITG. Define cited systems (DDC, DDCL, ITGPT, MERT, MuQ, Beat This!, Gated DeltaNet, GLA, LoRA, DPO), metrics (bipartite `±20 ms` event F1, skill, 11-guardrail E2E, 5 reference-free musicality metrics), and pad terms (taps, jumps, holds, rolls, crossovers, candles, jacks, `$V_4$` symmetry) in prose, backed by equations in `02_background.tex` / `04_methods.tex`.
- **Ban internal lab slugs & `bps` in main body:** Never leak `D-frax-*`, `D-allpad`, `D-padexp`, `D-mg-train`, `D-ood-*`, `M-slot48`, `M-event-20ms`, `M-grounding`, `M-e2e-11g`, `M-null`, `Arm K`, `s1jit*`, `Grand3F`, `KDv*`, `K4-TTA`, `Track A/B/C`, `EXP-*`, `NOTE-*`, `JRN-*`, or `bps` into `01_intro.tex`..`07_conclusion.tex`. Use clean academic names and `%` / `\pp`; map slugs only in Appendix A (`08_appendices.tex`). Never leave raw Markdown backticks (use `\code{...}`).

## Author header, figure visual craft, and verification (`paper/main.tex`, `paper/figures/`)

- **Author header & date policy:** Keep `PREPRINT`, author `Chimezie Iwuanyanwu`, and `stepcov.net`/GitHub links clean. Never add `(Independent Researcher)`, affiliation labels, or hard-coded/synthetic dates (`\today`, `December 2026`). Keep the title identical across `paper/main.tex` (`pdftitle`, `\fancyhead[L]`, title block), `docs/research/PAPER_OUTLINE.md`, and `web/src/pages/paper.astro` (`const bibtex`).
- **Print palette restraint:** Use `#FFFFFF` canvas/cards, neutral slate hierarchy, and **≤ 3 functional hue roles** (Cyan-Teal perception/bus, Cobalt-Indigo choreography/primary series, Emerald verified outputs/gains), reserving Crimson strictly for failures, penalties, or 4th-beat rhythm arrows. Never use per-stage rainbow pastel card fills (`F2`), nor arbitrary rainbow colors for the same trajectory across small multiples (`F5` a–d) or identical shift directions (`F5` e).
- **Visual schematics & pedagogy over text walls:** In `F1`/`F2`, replace bullet-only boxes with embedded inline vector schematics inside cards, explicit data-contract labels on connectors, zero-crossing routing (2×2 Tier-2 + outer Tier-1 raw Audio/Beats/Art bypass to export), explicit `Champion → Distilled (Stage 1 & 2B) → Fast` lineage, and concrete pedagogical visual cues (reflection axes + tracked footwork sequence across `$V_4$`, all 48-slot subdivisions including 32nd notes, explicit `L`/`R` foot badges) while preserving full method/parameter depth and dynamically syncing `F7` excerpts to live `.sm` samples.
- **Unicode typography & mechanical guards:** Use Unicode `→`, `±`, `≤`, `×`, `−`, `···` and prefer Unicode-complete sans fonts (`DejaVu Sans` ahead of `Ubuntu`)—ban raw ASCII `->`, `+/-`, `<=`, `(2...3)` in rendered figure text. Enforce unmocked Matplotlib renderer bbox clearance/overlap tests, zero `UserWarning` (missing glyph) checks, and raw-ASCII bans in `tests/tools/research/paper_hygiene_test.py`.
- **Mandatory visual inspection (never trust exit code 0 alone):** After regenerating figures or recompiling `paper/main.pdf` via `tectonic main.tex`, visually inspect EVERY regenerated PNG and affected PDF page for overlap, clipping, missing glyphs, table shading collisions, or orphan headings, and check TeX logs for `Overfull \hbox` / undefined citations. Remove `paper/main.{blg,log}`.

## Downstream sync and verification (same commit)

Whenever adding/renaming figures, changing the title, or adding citations/claims:

1. **Bib & ledger:** Keep `paper/references.bib` identical to `docs/research/paper.bib`, register every citation/claim/figure in `docs/research/PAPER_LEDGER.md`, and sync `docs/research/PAPER_OUTLINE.md`.
2. **Website sync (`web/`):** Update `web/scripts/sync-repo-assets.mjs`, `web/src/pages/paper.astro` (`const bibtex` title and `const figures` exact PNG `width`/`height`), and `web/src/components/BenchmarkCharts.tsx` (`data-lightbox-index == figures.length` and metrics). Run `npm --prefix web run check`, `npm --prefix web test`, and `npm --prefix web run build` (plus `build:desktop` for shared web code).
3. **Mechanical guards:** Run `pytest tests/tools/research/generate_paper_figures_test.py tests/tools/research/paper_hygiene_test.py tests/docs_integrity_test.py` and `pre_submit.py --fast` (maintaining 100% branch coverage on changed `tools/` files).
