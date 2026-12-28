from __future__ import annotations

import pathlib
import re

from PIL import Image

from tools.research import generate_paper_figures

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_PAPER_DIR = _REPO_ROOT / "paper"
_SECTIONS_DIR = _PAPER_DIR / "sections"

_MAIN_BODY_SECTIONS = (
    "01_intro.tex",
    "02_background.tex",
    "03_related.tex",
    "04_methods.tex",
    "05_results.tex",
    "06_discussion.tex",
    "07_conclusion.tex",
)

_FORBIDDEN_MAIN_BODY_RE = re.compile(
    r"\b(?:"
    r"D-frax-orig|D-frax-exp|D-final|D-allpad|D-padexp|D-mg-train|"
    r"D-ood-cute|D-ood-sweet3|D-ood-mg|"
    r"M-slot48|M-event-20ms|M-grounding|M-e2e-11g|M-null|M-musicality|"
    r"Arm\s+K|s1jit\d+\w*|Grand3F|KDv\d+|K4-TTA|Track\s+[ABC]|"
    r"(?:EXP|NOTE|JRN)-\d{8}-\w+|bps"
    r")\b"
)

# Matches single backtick-delimited markdown code like `foo` while ignoring
# LaTeX opening double quotes ``like this''.
_MARKDOWN_BACKTICK_RE = re.compile(r"(?<!`)`[^`\n]+`(?!`)")


def test_paper_bib_citations_and_refs_are_synced() -> None:
    """Verify bib parity, citation resolution, and LaTeX label/ref resolution."""
    paper_bib = (_PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    docs_bib = (_REPO_ROOT / "docs" / "research" / "paper.bib").read_text(
        encoding="utf-8"
    )
    assert paper_bib == docs_bib, (
        "paper/references.bib drifted from docs/research/paper.bib"
    )

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", paper_bib))
    assert bib_keys

    tex_files = [_PAPER_DIR / "main.tex", *sorted(_SECTIONS_DIR.glob("*.tex"))]
    labels: set[str] = set()
    missing_cites: list[str] = []
    refs: list[tuple[str, str]] = []
    for tex_path in tex_files:
        text = tex_path.read_text(encoding="utf-8")
        labels.update(re.findall(r"\\label\{([^}]+)\}", text))
        for cite_group in re.findall(r"\\cite[a-z]*\{([^}]+)\}", text):
            for key in cite_group.split(","):
                clean = key.strip()
                if clean and clean not in bib_keys:
                    missing_cites.append(f"{tex_path.name}:{clean}")
        for ref_key in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text):
            refs.append((tex_path.name, ref_key.strip()))

    assert not missing_cites, f"Undefined LaTeX citations: {missing_cites}"
    missing_refs = [f"{fn}:{k}" for fn, k in refs if k not in labels]
    assert not missing_refs, f"Undefined LaTeX refs: {missing_refs}"


def test_main_body_has_no_internal_slugs_or_markdown_backticks() -> None:
    """Block internal lab slugs, bps shorthand, and raw backticks in main sections."""
    for name in _MAIN_BODY_SECTIONS:
        text = (_SECTIONS_DIR / name).read_text(encoding="utf-8")
        slug_hits = _FORBIDDEN_MAIN_BODY_RE.findall(text)
        assert not slug_hits, f"Internal slug/bps leaked into {name}: {slug_hits}"
        bt_hits = _MARKDOWN_BACKTICK_RE.findall(text)
        assert not bt_hits, f"Raw Markdown backtick leaked into {name}: {bt_hits}"


def test_paper_header_policy_and_title_parity() -> None:
    """Enforce author/date policy and identical title across LaTeX and web BibTeX."""
    main_tex = (_PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    assert "Independent Researcher" not in main_tex
    assert r"\today" not in main_tex
    assert not re.search(r"\bDecember\s+2026\b", main_tex)

    pdf_title_match = re.search(r"pdftitle=\{([^}]+)\}", main_tex)
    assert pdf_title_match is not None
    title = pdf_title_match.group(1).strip()
    assert (
        f"\\fancyhead[L]{{\\sffamily\\footnotesize\\color{{scMuted}} {title}}}"
        in main_tex
    )

    paper_astro = (_REPO_ROOT / "web" / "src" / "pages" / "paper.astro").read_text(
        encoding="utf-8"
    )
    assert f"title        = {{{title}}}" in paper_astro

    outline_md = (_REPO_ROOT / "docs" / "research" / "PAPER_OUTLINE.md").read_text(
        encoding="utf-8"
    )
    assert f"**{title}**" in outline_md


def test_paper_figures_and_web_consumers_are_in_sync() -> None:
    """Verify FIGURE_STEMS matches figures, PNG dimensions, sync script, and lightbox."""
    stems = list(generate_paper_figures.FIGURE_STEMS)
    expected_pngs = [f"{s}.png" for s in stems]

    dims_by_png: dict[str, tuple[int, int]] = {}
    for stem in stems:
        pdf_path = _PAPER_DIR / "figures" / f"{stem}.pdf"
        png_path = _PAPER_DIR / "figures" / f"{stem}.png"
        assert pdf_path.is_file()
        assert png_path.is_file()
        with Image.open(png_path) as im:
            dims_by_png[f"{stem}.png"] = (im.width, im.height)

    sync_js = (_REPO_ROOT / "web" / "scripts" / "sync-repo-assets.mjs").read_text(
        encoding="utf-8"
    )
    synced_pngs = re.findall(r'"(F\d+_[^"]+\.png)"', sync_js)
    assert synced_pngs == expected_pngs

    paper_astro = (_REPO_ROOT / "web" / "src" / "pages" / "paper.astro").read_text(
        encoding="utf-8"
    )
    astro_entries = re.findall(
        r'src:\s*"/paper/(F\d+_[^"]+\.png)",\s*width:\s*(\d+),\s*height:\s*(\d+)',
        paper_astro,
    )
    assert [name for name, _, _ in astro_entries] == expected_pngs
    for name, w_str, h_str in astro_entries:
        assert (int(w_str), int(h_str)) == dims_by_png[name], (
            f"Dimension mismatch in paper.astro for {name}: "
            f"{(int(w_str), int(h_str))} vs {dims_by_png[name]}"
        )
        public_png = _REPO_ROOT / "web" / "public" / "paper" / name
        assert public_png.is_file(), f"Missing synced web PNG: {public_png}"
        assert (
            public_png.read_bytes() == (_PAPER_DIR / "figures" / name).read_bytes()
        ), (
            f"web/public/paper/{name} drifted from paper/figures/{name} (run npm run sync)"
        )

    bench_tsx = (
        _REPO_ROOT / "web" / "src" / "components" / "BenchmarkCharts.tsx"
    ).read_text(encoding="utf-8")
    assert f'data-lightbox-index="{len(stems)}"' in bench_tsx


def test_f2_pipeline_matches_live_inference_and_tier_scoping() -> None:
    """Prevent F2_pipeline figure drift against live configs, Stage-2A inference, and badge geometry."""
    import json

    import matplotlib.pyplot as plt

    from tools.research import paper_figures_diagrams

    champ = json.loads(
        (_REPO_ROOT / "configs" / "generation" / "champion.json").read_text(
            encoding="utf-8"
        )
    )
    fast = json.loads(
        (_REPO_ROOT / "configs" / "generation" / "fast.json").read_text(
            encoding="utf-8"
        )
    )
    champ_models = (
        len(champ["stage1"]["models"])
        + len(champ["stage2"]["models"])
        + int(bool(champ["stage2"].get("meta_stacker_path")))
        + int(bool(champ["stage2"]["decoding"].get("selection_kind_planner_path")))
    )
    fast_models = (
        len(fast["stage1"]["models"])
        + len(fast["stage2"]["models"])
        + int(bool(fast["stage2"].get("meta_stacker_path")))
        + int(bool(fast["stage2"]["decoding"].get("selection_kind_planner_path")))
    )
    src = (
        (_REPO_ROOT / "tools" / "research" / "paper_figures_diagrams.py").read_text(
            encoding="utf-8"
        )
        + "\n"
        + (
            _REPO_ROOT / "tools" / "research" / "paper_figures_diagrams_schematics.py"
        ).read_text(encoding="utf-8")
    )

    # Config-derived counts & factual accuracy (no offline Viterbi, no Motif Bank in Tier 1, Motif v3)
    assert f"{len(champ['stage1']['models'])} models" in src
    assert f"Klein-4 ({len(champ['stage2']['models'])}m)" in src
    assert f"Best-of-{champ['stage2']['decoding']['selection_best_of_n']}" in src
    assert f"{champ_models} choreography models" in src
    assert f"{fast_models} choreography models" in src
    assert "Distilled" in src and "Stage 1 & 2B" in src
    for banned in (
        "SHARED ACROSS ALL 5 DIFFICULTIES",
        "Motif Bank",
        "Motif v2",
        "Viterbi",
        "Jump-only log-odds fusion",
    ):
        assert banned not in src, f"Stale/inaccurate phrase {banned!r} in F2_pipeline"
    assert "RUNS PER DIFFICULTY" in src
    assert "Soft Tap / Jump / Hold priors" in src
    assert "Causal Motif v3" in src

    # Unmocked matplotlib renderer bbox & zero-warning check on F2_pipeline
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        fig = paper_figures_diagrams.render_f2_pipeline()
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            ax = fig.axes[0]
            titles = [
                t
                for t in ax.texts
                if t.get_ha() == "left"
                and t.get_fontweight() == "bold"
                and re.match(r"^[1-7]\s+", t.get_text())
            ]
            badges = [
                t
                for t in ax.texts
                if t.get_ha() == "right" and t.get_bbox_patch() is not None
            ]
            assert len(titles) == 7
            assert len(badges) >= 5
            for title_obj in titles:
                tb = title_obj.get_window_extent(renderer)
                for badge_obj in badges:
                    bb = badge_obj.get_bbox_patch().get_window_extent(renderer)
                    if (
                        abs(tb.y1 - bb.y1) < 12.0
                        and bb.x0 > tb.x0
                        and bb.x0 - tb.x1 < 120.0
                    ):
                        gap = bb.x0 - tb.x1
                        assert gap >= 6.0, (
                            f"F2_pipeline title {title_obj.get_text()!r} collides/crowds badge "
                            f"{badge_obj.get_text()!r} (gap={gap:.1f}px < 6px)"
                        )
            rendered_texts = [t.get_text() for t in ax.texts]
            _assert_no_raw_ascii_shorthands("F2_pipeline", rendered_texts)
        finally:
            plt.close(fig)
    assert not caught, (
        f"Unexpected Matplotlib UserWarnings in F2_pipeline: {[str(w.message) for w in caught]}"
    )


_RAW_ASCII_SHORTHAND_RE = re.compile(r"->|\+/-|<=|>=|\(2\.\.\.3\)|\(4\.\.\.3\)")


def _assert_no_raw_ascii_shorthands(fig_name: str, texts: list[str]) -> None:
    """Ban raw ASCII math/arrow shorthands in rendered publication figure text."""
    for txt in texts:
        hit = _RAW_ASCII_SHORTHAND_RE.search(txt)
        assert hit is None, (
            f"Raw ASCII shorthand {hit.group(0)!r} leaked into rendered {fig_name} text: {txt!r}"
        )


def test_f1_domain_primer_pedagogy_unicode_and_zero_warnings() -> None:
    """Verify F1 renders 32nd-note slots, V_4 symmetry cues, L/R foot badges, and zero glyph warnings."""
    import warnings

    import matplotlib.pyplot as plt

    from tools.research import paper_figures_primer, paper_figures_style

    paper_figures_style.apply_pub_style()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        fig = paper_figures_primer.render_f1_domain_primer()
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            all_texts = [t.get_text() for ax in fig.axes for t in ax.texts]
            _assert_no_raw_ascii_shorthands("F1_domain_primer", all_texts)
            # 32nd-note subdivisions & V_4 symmetry + L/R foot badges
            joined = "\n".join(all_texts)
            for required in ("32nd", "180°", "Hold (2···3)", "Roll (4···3)", "L+R"):
                assert required in joined, f"Missing pedagogical cue {required!r} in F1"
            for slot32 in ("6", "18", "30", "42"):
                assert slot32 in all_texts, f"Missing 32nd-note slot {slot32!r} in F1"
            # Verify panel titles and subtitles never overlap vertically
            for ax in fig.axes:
                top_texts = [
                    t
                    for t in ax.texts
                    if t.get_position()[1] > 0.90 and t.get_ha() == "left"
                ]
                assert len(top_texts) == 2
                b0 = top_texts[0].get_window_extent(renderer)
                b1 = top_texts[1].get_window_extent(renderer)
                assert b0.y0 >= b1.y1 + 2.0, (
                    f"F1 panel title overlaps subtitle: {b0.y0:.1f} vs {b1.y1:.1f}"
                )
        finally:
            plt.close(fig)
    assert not caught, (
        f"Unexpected Matplotlib UserWarnings in F1_domain_primer: {[str(w.message) for w in caught]}"
    )


def test_all_seven_figures_render_zero_warnings_clean_bboxes_and_unicode() -> None:
    """Unmocked Agg renderer sweep across F1–F7 guarding glyphs, Unicode, and key bbox clearances."""
    import warnings

    import matplotlib.pyplot as plt

    from tools.research import (
        paper_figures_diagrams,
        paper_figures_e2e,
        paper_figures_plots,
        paper_figures_primer,
        paper_figures_qualitative,
        paper_figures_style,
    )

    paper_figures_style.apply_pub_style()
    renderers = [
        ("F1_domain_primer", paper_figures_primer.render_f1_domain_primer),
        ("F2_pipeline", paper_figures_diagrams.render_f2_pipeline),
        ("F3_grounding_2x2", paper_figures_plots.render_f3_grounding_2x2),
        (
            "F4_scaling_and_raw_audio",
            paper_figures_plots.render_f4_scaling_and_raw_audio,
        ),
        (
            "F5_e2e_ood_and_musicality",
            paper_figures_e2e.render_f5_e2e_ood_and_musicality,
        ),
        ("F6_bayes_anatomy", paper_figures_e2e.render_f6_bayes_anatomy),
        (
            "F7_qualitative_charts",
            paper_figures_qualitative.render_f7_qualitative_charts,
        ),
    ]
    for fig_name, render_fn in renderers:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            fig = render_fn()
            try:
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                all_texts = [t.get_text() for t in fig.texts] + [
                    t.get_text() for ax in fig.axes for t in ax.texts
                ]
                _assert_no_raw_ascii_shorthands(fig_name, all_texts)
                if fig_name == "F4_scaling_and_raw_audio":
                    ax2 = fig.axes[2]
                    oracle_y = ax2.transData.transform((0.0, 0.8021))[1]
                    lbl_759 = next(t for t in ax2.texts if t.get_text() == "0.759")
                    b759 = lbl_759.get_window_extent(renderer)
                    assert oracle_y - b759.y1 >= 1.0, (
                        f"F4(b) 0.759 label touches 0.8021 oracle line: {oracle_y - b759.y1:.2f}px"
                    )
                elif fig_name == "F5_e2e_ood_and_musicality":
                    sub_e = next(t for t in fig.texts if "5-suite mean" in t.get_text())
                    leg_e = fig.axes[4].get_legend()
                    assert leg_e is not None
                    sub_bb = sub_e.get_window_extent(renderer)
                    leg_bb = leg_e.get_window_extent(renderer)
                    assert sub_bb.y0 - leg_bb.y1 >= 4.0, (
                        f"F5(e) subtitle overlaps legend: gap={sub_bb.y0 - leg_bb.y1:.2f}px"
                    )
                    ax_c_f5 = fig.axes[2]
                    lbl_9115 = next(
                        t for t in ax_c_f5.texts if t.get_text() == "0.9115"
                    )
                    pill_c = next(
                        t for t in ax_c_f5.texts if t.get_bbox_patch() is not None
                    )
                    b_9115 = lbl_9115.get_window_extent(renderer)
                    b_pill = pill_c.get_bbox_patch().get_window_extent(renderer)
                    assert b_9115.y0 - b_pill.y1 >= 2.0, (
                        f"F5(c) 0.9115 label crowds bottom pill: gap={b_9115.y0 - b_pill.y1:.2f}px"
                    )
                elif fig_name == "F6_bayes_anatomy":
                    ax_top = fig.axes[0]
                    callout = next(
                        t for t in ax_top.texts if "Meets Bayes ceiling" in t.get_text()
                    )
                    leg_top = ax_top.get_legend()
                    assert leg_top is not None
                    cb = callout.get_bbox_patch().get_window_extent(renderer)
                    lb = leg_top.get_window_extent(renderer)
                    assert lb.x0 - cb.x1 >= 4.0 or lb.y0 - cb.y1 >= 4.0, (
                        f"F6 Bayes callout overlaps legend: dx={lb.x0 - cb.x1:.1f}px, dy={lb.y0 - cb.y1:.1f}px"
                    )
                elif fig_name == "F7_qualitative_charts":
                    import matplotlib.patches as mpatches

                    for lane_idx in (3, 5, 6):
                        lane_ax = fig.axes[lane_idx]
                        note_polys = [
                            p
                            for p in lane_ax.patches
                            if isinstance(p, mpatches.Polygon)
                        ]
                        assert note_polys
                        note_boxes = [p.get_window_extent(renderer) for p in note_polys]
                        for txt_obj in lane_ax.texts:
                            if txt_obj.get_bbox_patch() is None:
                                continue
                            tb = txt_obj.get_bbox_patch().get_window_extent(renderer)
                            for nb in note_boxes:
                                overlap_x = min(tb.x1, nb.x1) - max(tb.x0, nb.x0)
                                overlap_y = min(tb.y1, nb.y1) - max(tb.y0, nb.y0)
                                assert not (overlap_x > 0.0 and overlap_y > 0.0), (
                                    f"F7 lane {lane_idx} callout {txt_obj.get_text()!r} "
                                    f"occludes a step arrow ({overlap_x:.1f}x{overlap_y:.1f}px)"
                                )
            finally:
                plt.close(fig)
        assert not caught, (
            f"Unexpected Matplotlib UserWarnings in {fig_name}: {[str(w.message) for w in caught]}"
        )


def test_all_figure_builders_ban_raw_ascii_shorthands() -> None:
    """Ensure no figure builder emits raw ASCII ->, +/-, <=, or >= in rendered labels."""
    builder_dir = _REPO_ROOT / "tools" / "research"
    builder_files = sorted(builder_dir.glob("paper_figures_*.py"))
    assert len(builder_files) >= 6
    allowed_arrow_lits = {
        '"->"',
        "'->'",
        '"-|>"',
        '"<->"',
        '"-|>,head_length=5.0,head_width=2.8"',
    }
    for path in builder_files:
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r'(["\'])(?:\\.|[^\\\n])*?\1', text):
            lit = m.group(0)
            if lit in allowed_arrow_lits:
                continue
            hit = _RAW_ASCII_SHORTHAND_RE.search(lit)
            assert hit is None, (
                f"Raw ASCII shorthand {hit.group(0)!r} in {path.name} string literal: {lit}"
            )
