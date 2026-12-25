"""Generate reproducible publication-ready figures for the StepCOVNet manuscript.

Produces seven editorial vector PDF + 300-DPI PNG figures backed strictly by
verified numbers in ``docs/research/PAPER_LEDGER.md``, ``EXPERIMENT_LOG.md``,
and real committed charts:

- ``F1_domain_primer``: DDR/ITG 4-panel pad, Klein-4 symmetry, 48-slot beat
  grid, note vocabulary, and two-foot ergonomic concepts.
- ``F2_pipeline``: End-to-end raw-audio StepCOVNet architecture diagram
  (``2026.12.25-drumsim-best-of-8``).
- ``F3_grounding_2x2``: Stage-1 2x2 representation-vs-architecture dumbbell
  chart and Stage-2 split-axis audio-grounding analysis.
- ``F4_scaling_and_raw_audio``: Faceted multi-pack data scaling curves and
  raw-audio Beat This! vs. oracle ``.sm`` beat-grid robustness.
- ``F5_e2e_ood_and_musicality``: Four-suite E2E Blind OOD progression,
  Stage-B Best-of-8 reference-free musicality gap closure, and Stage-C
  self-distillation Pareto frontier.
- ``F6_bayes_anatomy``: Stage-1 difficulty-level empirical Bayes ceiling,
  same-bar multi-modal swap share, and 8/8 model unanimity.
- ``F7_qualitative_charts``: Real audio-to-step-chart qualitative case study
  on CC0-1.0 *Fight for Better Future* and *Everyday (Remix)* Hard.
"""

from __future__ import annotations

import argparse
import pathlib

from tools.research import (
    paper_figures_diagrams,
    paper_figures_e2e,
    paper_figures_plots,
    paper_figures_primer,
    paper_figures_qualitative,
    paper_figures_style,
)

PALETTE = paper_figures_style.PALETTE
build_f1_domain_primer = paper_figures_primer.build_f1_domain_primer
build_f2_pipeline = paper_figures_diagrams.build_f2_pipeline
build_f3_grounding_2x2 = paper_figures_plots.build_f3_grounding_2x2
build_f4_scaling_and_raw_audio = paper_figures_plots.build_f4_scaling_and_raw_audio
build_f5_e2e_ood_and_musicality = paper_figures_e2e.build_f5_e2e_ood_and_musicality
build_f6_bayes_anatomy = paper_figures_e2e.build_f6_bayes_anatomy
build_f7_qualitative_charts = paper_figures_qualitative.build_f7_qualitative_charts

CHAMPION_VERSION = "2026.12.25-drumsim-best-of-8"

FIGURE_STEMS = (
    "F1_domain_primer",
    "F2_pipeline",
    "F3_grounding_2x2",
    "F4_scaling_and_raw_audio",
    "F5_e2e_ood_and_musicality",
    "F6_bayes_anatomy",
    "F7_qualitative_charts",
)


def generate_all_figures(out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Generate all seven publication figures into ``out_dir``."""
    paper_figures_style.apply_pub_style()
    outputs: list[pathlib.Path] = []
    for builder in (
        build_f1_domain_primer,
        build_f2_pipeline,
        build_f3_grounding_2x2,
        build_f4_scaling_and_raw_audio,
        build_f5_e2e_ood_and_musicality,
        build_f6_bayes_anatomy,
        build_f7_qualitative_charts,
    ):
        pdf_p, png_p = builder(out_dir)
        outputs.extend([pdf_p, png_p])
    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate StepCOVNet publication figures (PDF + 300-DPI PNG)."
    )
    parser.add_argument(
        "--out_dir",
        type=pathlib.Path,
        default=pathlib.Path("paper/figures"),
        help="Destination directory for rendered figures (default: paper/figures).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    paths = generate_all_figures(args.out_dir)
    for p in paths:
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")
    return 0


__all__ = [
    "CHAMPION_VERSION",
    "FIGURE_STEMS",
    "PALETTE",
    "build_f1_domain_primer",
    "build_f2_pipeline",
    "build_f3_grounding_2x2",
    "build_f4_scaling_and_raw_audio",
    "build_f5_e2e_ood_and_musicality",
    "build_f6_bayes_anatomy",
    "build_f7_qualitative_charts",
    "generate_all_figures",
    "main",
    "parse_args",
]


if __name__ == "__main__":
    raise SystemExit(main())
