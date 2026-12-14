from __future__ import annotations

import pathlib

from stepcovnet.e2e_eval import chart_musical_audit


def _write_sm(
    path: pathlib.Path,
    *,
    bpms: str,
    charts: list[tuple[str, int, list[list[str]]]],
) -> pathlib.Path:
    lines = [
        "#TITLE:Synthetic;",
        "#ARTIST:Test;",
        "#MUSIC:none.ogg;",
        "#OFFSET:0.000;",
        f"#BPMS:{bpms};",
        "#STOPS:;",
        "",
    ]
    for diff, meter, measures in charts:
        lines.extend(
            [
                "#NOTES:",
                "     dance-single:",
                "     :",
                f"     {diff}:",
                f"     {meter}:",
                "     0,0,0,0,0:",
            ]
        )
        for m_idx, rows in enumerate(measures):
            lines.extend(rows)
            lines.append("," if m_idx < len(measures) - 1 else ";")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_clean_simfile_produces_zero_flags(tmp_path: pathlib.Path) -> None:
    measures = [["1000", "0100", "0010", "0001"] for _ in range(4)]
    sm = _write_sm(
        tmp_path / "clean.sm",
        bpms="0.000=140.000",
        charts=[
            ("Beginner", 2, measures),
            ("Challenge", 10, measures),
        ],
    )
    rep = chart_musical_audit.audit_simfile_path(sm, with_audio=False)
    assert rep.flags == ()
    assert rep.fast_single_jacks == 0
    assert rep.fast_jump_overlaps == 0


def test_detects_bridge_bpm_duplicate_meters_and_fast_jacks(
    tmp_path: pathlib.Path,
) -> None:
    # 180 BPM 8th notes => 166.7ms spacing; repeated 0010 -> 0010 triggers fast_single_jacks,
    # and 1000 -> 1001 triggers fast_jump_overlaps.
    jack_measure = ["0010", "0010", "0100", "0100", "1000", "1001", "0001", "0101"]
    sm = _write_sm(
        tmp_path / "broken.sm",
        bpms="0.000=180.000,129.000=77.539,130.000=205.000",
        charts=[
            ("Hard", 8, [jack_measure]),
            ("Challenge", 8, [jack_measure]),
        ],
    )
    rep = chart_musical_audit.audit_simfile_path(sm, with_audio=False)
    joined = " ".join(rep.flags)
    assert "short_bpm_seg" in joined
    assert "non_strict_meters" in joined
    assert "fast_single_jacks" in joined
    assert "fast_jump_overlaps" in joined
    text = chart_musical_audit.format_audit_report([rep])
    assert "FLAGS:" in text
