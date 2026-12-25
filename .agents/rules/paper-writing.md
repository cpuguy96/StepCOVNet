---
description: Publication-ready manuscript writing, self-contained pedagogy, figure visual verification, author header policy, and downstream bib/ledger/web synchronization for paper/ and figure builders.
globs: "{paper/**,docs/research/PAPER_*.md,tools/research/generate_paper_figures.py,tools/research/paper_figures_*.py}"
trigger: glob
---

# Paper manuscript and figure standards

## Self-contained prose and terminology (`paper/sections/01..07`)

- **Explain on first mention:** Write for general ML/MIR readers unfamiliar with DDR/ITG. Define every cited prior system/model (e.g., DDC, DDCL, ITGPT, MERT, MuQ, Beat This!, Gated DeltaNet, GLA, LoRA, DPO), every evaluation metric (bipartite `+/-20 ms` event F1, skill, 11-guardrail E2E composite, 5-dimension reference-free musicality metrics), and every dance-pad domain term (taps, jumps, holds, rolls, crossovers, candles, jacks, Klein-4 `$V_4$` symmetry) in plain prose—backed by formal equations in `02_background.tex` or `04_methods.tex`.
- **Ban internal lab slugs & finance shorthand in the main body:** Never leak raw dataset/metric/run slugs (`D-frax-orig`, `D-frax-exp`, `D-allpad`, `D-padexp`, `D-mg-train`, `D-ood-*`, `M-slot48`, `M-event-20ms`, `M-grounding`, `M-e2e-11g`, `M-null`, `Arm K`, `s1jit*`, `Grand3F`, `KDv*`, `K4-TTA`, `Track A/B/C`, `EXP-*`, `NOTE-*`, `JRN-*`) or basis-point shorthand (`bps`) into `paper/sections/01_intro.tex`..`07_conclusion.tex`. Use clean academic names and `%` / `\pp` in the main text; map clean names to repo slugs strictly in Appendix A (`08_appendices.tex`). Never leave raw Markdown backticks (use `\code{...}`).

## Title header, typography, and visual verification (`paper/main.tex`, `paper/figures/`)

- **Author header & date policy:** Keep the title header clean (`PREPRINT`, author `Chimezie Iwuanyanwu`, links to `stepcov.net` and GitHub). Never add `(Independent Researcher)` or any affiliation label, and never add a hard-coded or synthetic date (`\today`, `December 2026`, etc.). Keep the paper title identical across `paper/main.tex` (`pdftitle`, `\fancyhead[L]`, title block), `docs/research/PAPER_OUTLINE.md`, and `web/src/pages/paper.astro` (`const bibtex`).
- **Mandatory visual inspection (never trust exit code 0 alone):** After regenerating any figure in `tools/research/paper_figures_*.py` or recompiling `paper/main.pdf` via `tectonic main.tex` (XeTeX for `libertinus`/`FiraSans`), visually inspect EVERY regenerated PNG and affected compiled PDF page for text overlap, clipping, missing font glyphs, table shading collisions, or orphan headings, and check the TeX log for `Overfull \hbox` / undefined citations before declaring ready. Remove untracked build artifacts (`paper/main.blg`, `paper/main.log`).

## Downstream sync and verification (same commit)

Whenever adding/renaming figures, changing the title, or adding citations/claims:

1. **Bibliography & ledger:** Keep `paper/references.bib` byte-identical to `docs/research/paper.bib`, register every citation/claim/figure in `docs/research/PAPER_LEDGER.md`, and sync both the header and body of `docs/research/PAPER_OUTLINE.md`.
2. **Website sync (`web/`):** Update `web/scripts/sync-repo-assets.mjs` (`figureFiles` and highlight metrics), `web/src/pages/paper.astro` (`const bibtex` title and `const figures` entries with exact PNG `width`/`height` and jargon-free captions), AND `web/src/components/BenchmarkCharts.tsx` (both hardcoded architecture diagram `data-lightbox-index == figures.length` AND any table/figure numbers or benchmark metrics). Run `npm --prefix web run check`, `npm --prefix web test`, and `npm --prefix web run build` (plus `build:desktop` when touching shared web code).
3. **Mechanical guards:** Run `pytest tests/tools/research/generate_paper_figures_test.py tests/tools/research/paper_hygiene_test.py tests/docs_integrity_test.py` and `pre_submit.py --fast` (or `--skip-install --no-cov` when changing `tools/**/*.py`, maintaining 100% branch coverage on changed `tools/` files).
