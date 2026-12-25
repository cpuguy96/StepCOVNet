from __future__ import annotations

import pathlib

import pytest

from tools.research import check_chart_validity


def _write_pair(
    root: pathlib.Path, stem: str, chart_body: str
) -> tuple[pathlib.Path, pathlib.Path]:
    audio = root / f"{stem}.ogg"
    chart = root / f"{stem}.txt"
    audio.write_bytes(b"")
    chart.write_text(chart_body, encoding="utf-8")
    return audio, chart


def test_check_chart_validity_empty_pass_violation_and_parse_error(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_empty = check_chart_validity.main(["--data_dir", str(tmp_path)])
    assert rc_empty == 2
    assert "No audio-chart pairs" in capsys.readouterr().err

    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    _write_pair(
        valid_dir,
        "good",
        "TITLE good\nBPM 120\nNOTES 2\nDIFFICULTY Challenge\n1000 0.0\n0001 0.5\n",
    )
    rc_ok = check_chart_validity.main(["--data_dir", str(valid_dir)])
    assert rc_ok == 0
    assert "All charts passed" in capsys.readouterr().out

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    _write_pair(
        bad_dir,
        "bad_hold",
        "TITLE bad\nBPM 120\nNOTES 2\nDIFFICULTY Challenge\n3000 0.0\n2000 0.5\n",
    )
    _write_pair(
        bad_dir,
        "broken",
        "not a valid chart file\n",
    )
    rc_bad = check_chart_validity.main(["--data_dir", str(bad_dir), "--show_examples"])
    assert rc_bad == 1
    captured = capsys.readouterr()
    assert "bad_hold" in captured.out
    assert "hold end (3)" in captured.out
    assert "broken (parse error)" in captured.out
    assert "Failed to parse" in captured.err

    # Violation without --show_examples skips example lines.
    rc_no_ex = check_chart_validity.main(["--data_dir", str(bad_dir)])
    assert rc_no_ex == 1
    assert "Example:" not in capsys.readouterr().out
