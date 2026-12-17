from __future__ import annotations

import pathlib

from stepcovnet.generator import presets
from tools import generate_paper_figures


def test_generate_all_figures_writes_nonempty_pdf_and_png(
    tmp_path: pathlib.Path,
) -> None:
    """Render all four publication figures and verify PDF + PNG artifacts exist."""
    assert (
        presets.load_preset("champion").version
        == generate_paper_figures.CHAMPION_VERSION
    )
    rc = generate_paper_figures.main(["--out_dir", str(tmp_path)])
    assert rc == 0
    for stem in generate_paper_figures.FIGURE_STEMS:
        pdf_path = tmp_path / f"{stem}.pdf"
        png_path = tmp_path / f"{stem}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 2_000
        assert png_path.is_file() and png_path.stat().st_size > 10_000
