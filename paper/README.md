# StepCOVNet Manuscript (`paper/`)

LaTeX source, generated publication figures, bibliography, and compiled preprint PDF for **StepCOVNet: End-to-End Rhythm-Game Choreography from Raw Audio**.

## Layout

| Path | Contents |
| --- | --- |
| [`main.tex`](main.tex) | XeTeX master document (`tectonic` build target, Libertinus + Fira Sans typography) |
| [`sections/`](sections/) | Manuscript chapters `01_intro.tex` through `08_appendices.tex` |
| [`references.bib`](references.bib) | Paper bibliography (enforced byte-identical to [`docs/research/paper.bib`](../docs/research/paper.bib)) |
| [`figures/`](figures/) | Generated 7-figure publication suite (`F1_domain_primer` through `F7_qualitative_charts`, both `.pdf` and `.png`) |
| [`main.pdf`](main.pdf) | Compiled preprint served on GitHub and mirrored to [stepcov.net/paper.pdf](https://stepcov.net/paper.pdf) |

## Rebuilding Figures & PDF

Run from the repository root:

```bash
# Regenerate all 7 figures (PDF + PNG) under paper/figures/
python scripts/generate_paper_figures.py

# Compile paper/main.pdf with Tectonic (XeTeX)
cd paper && tectonic main.tex
```

Verify bibliography parity, LaTeX references, clean main-body terminology, and website figure-dimension alignment:

```bash
pytest tests/tools/research/paper_hygiene_test.py tests/tools/research/generate_paper_figures_test.py
```

## Website Synchronization

- **Automatic build-time sync:** [`web/scripts/sync-repo-assets.mjs`](../web/scripts/sync-repo-assets.mjs) copies `paper/main_public.pdf` (falling back to `paper/main.pdf`) → `web/public/paper.pdf` and `paper/figures/F1..F7_*.png` → `web/public/paper/` on every website build.
- **Auto-deploy & CI:** Pushing an updated `paper/main.pdf` or `paper/figures/*.png` to `master` triggers both GitHub Actions [`.github/workflows/web-check.yml`](../.github/workflows/web-check.yml) and the Cloudflare Workers build for [stepcov.net/paper](https://stepcov.net/paper).
- **Manual web updates:** When adding/renaming figures, changing the paper title, or updating benchmark numbers, also update `web/scripts/sync-repo-assets.mjs`, [`web/src/pages/paper.astro`](../web/src/pages/paper.astro), [`web/src/components/BenchmarkCharts.tsx`](../web/src/components/BenchmarkCharts.tsx), and [`docs/research/PAPER_LEDGER.md`](../docs/research/PAPER_LEDGER.md) (`tests/tools/research/paper_hygiene_test.py` guards title, figure list, PNG dimensions, and lightbox index parity).
