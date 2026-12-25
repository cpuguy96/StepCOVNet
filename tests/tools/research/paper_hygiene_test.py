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

    bench_tsx = (
        _REPO_ROOT / "web" / "src" / "components" / "BenchmarkCharts.tsx"
    ).read_text(encoding="utf-8")
    assert f'data-lightbox-index="{len(stems)}"' in bench_tsx
