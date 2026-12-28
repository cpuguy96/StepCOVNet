from __future__ import annotations

import pathlib

from stepcovnet.generator import presets
from tools.research import generate_paper_figures, paper_figures_qualitative


def test_generate_all_figures_writes_nonempty_pdf_and_png(
    tmp_path: pathlib.Path,
) -> None:
    """Render all seven publication figures and verify PDF + PNG artifacts exist."""
    methods_tex = (
        pathlib.Path(__file__).resolve().parents[3]
        / "paper"
        / "sections"
        / "04_methods.tex"
    ).read_text(encoding="utf-8")
    assert generate_paper_figures.CHAMPION_VERSION in methods_tex
    assert presets.load_preset("champion").version
    rc = generate_paper_figures.main(["--out_dir", str(tmp_path)])
    assert rc == 0
    for stem in generate_paper_figures.FIGURE_STEMS:
        pdf_path = tmp_path / f"{stem}.pdf"
        png_path = tmp_path / f"{stem}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 2_000
        assert png_path.is_file() and png_path.stat().st_size > 10_000


def test_qualitative_loader_falls_back_on_missing_file_or_difficulty(
    tmp_path: pathlib.Path,
) -> None:
    """Verify F7 chart loader falls back cleanly when .sm file or difficulty is absent."""
    missing_rows = paper_figures_qualitative._load_fff_rows(tmp_path / "missing.sm")
    assert set(missing_rows) == {"Easy", "Medium", "Challenge"}
    assert all(len(rows) > 0 for rows in missing_rows.values())

    partial_sm = tmp_path / "partial.sm"
    partial_sm.write_text(
        "#TITLE:Partial;\n#BPMS:0.000=120.000;\n"
        "#NOTES:\n     dance-single:\n     :\n     Easy:\n     3:\n     0,0,0,0,0:\n"
        + ("0000\n0000\n0000\n0000\n,\n" * 12)
        + "1000\n0000\n0100\n0000\n;\n",
        encoding="utf-8",
    )
    partial_rows = paper_figures_qualitative._load_fff_rows(partial_sm)
    assert (48.0, "1000") in partial_rows["Easy"]
    assert (50.0, "0100") in partial_rows["Easy"]
    assert partial_rows["Medium"] == list(
        paper_figures_qualitative._FFF_FALLBACK["Medium"]
    )
    assert partial_rows["Challenge"] == list(
        paper_figures_qualitative._FFF_FALLBACK["Challenge"]
    )


def test_draw_step_lane_renders_holds_and_jumps_independently_of_live_sample() -> None:
    """Exercise hold-bar and jump rendering explicitly so coverage never depends on sample .sm edits."""
    fig, ax = paper_figures_qualitative.plt.subplots(figsize=(6.0, 2.0))
    try:
        paper_figures_qualitative._draw_step_lane(
            ax,
            list(paper_figures_qualitative._FFF_FALLBACK["Challenge"]),
            b0=48.0,
            b1=64.0,
            label="Challenge",
            label_color=paper_figures_qualitative.PALETTE["plum"],
            show_xlabel=True,
        )
        hold_boxes = [
            p
            for p in ax.patches
            if isinstance(p, paper_figures_qualitative.mpatches.FancyBboxPatch)
        ]
        assert len(hold_boxes) >= 1
    finally:
        paper_figures_qualitative.plt.close(fig)


def test_f7_renders_hold_annotation_branch_from_real_sm_file(
    tmp_path: pathlib.Path,
) -> None:
    """Verify F7 dynamic hold-span annotation branch by parsing a real temp .sm file."""
    hold_sm = tmp_path / "hold_sample.sm"
    blank_bar = "0000\n0000\n0000\n0000\n,\n"
    hold_bar = "1001\n0000\n0000\n0000\n0000\n0000\n0200\n0000\n,\n0000\n0301\n0000\n0000\n0000\n0000\n0000\n0000\n;\n"
    hold_sm.write_text(
        "#TITLE:HoldSample;\n#BPMS:0.000=155.000;\n"
        "#NOTES:\n     dance-single:\n     :\n     Challenge:\n     10:\n     0,0,0,0,0:\n"
        + (blank_bar * 14)
        + hold_bar,
        encoding="utf-8",
    )
    pdf_p, png_p = paper_figures_qualitative.build_f7_qualitative_charts(
        tmp_path,
        sm_path=hold_sm,
    )
    assert pdf_p.is_file() and png_p.is_file()
