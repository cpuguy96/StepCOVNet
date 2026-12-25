from __future__ import annotations

import json
import pathlib
from unittest import mock

import pytest

from stepcovnet.e2e_eval.audits import chart_musical_audit, chart_musical_audit_cli


def _fake_report(name: str = "song_a") -> chart_musical_audit.ChartMusicalAuditReport:
    return chart_musical_audit.ChartMusicalAuditReport(
        sm_path=f"/tmp/{name}.sm",
        song_name=name,
        audio_path=f"/tmp/{name}.ogg",
        bpms=[(0.0, 120.0)],
        meters=[10],
        audited_difficulty="Challenge",
        n_rows=4,
        jump_pct=0.0,
        hold_pct=0.0,
        triplet_count=0,
        fast_single_jacks=0,
        fast_single_jack_pct=0.0,
        fast_jump_overlaps=0,
        fast_jump_overlap_pct=0.0,
        max_mid_gap_sec=0.5,
    )


def test_chart_musical_audit_cli_file_dir_json_and_missing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sm_file = tmp_path / "song.sm"
    sm_file.write_text("#TITLE:Demo;\n", encoding="utf-8")
    fake = _fake_report("song")

    with mock.patch.object(
        chart_musical_audit,
        "audit_simfile_path",
        return_value=fake,
        autospec=True,
    ) as mock_file:
        rc = chart_musical_audit_cli.main([str(sm_file), "--no_audio", "--json"])
    assert rc == 0
    mock_file.assert_called_once_with(sm_file, difficulty="Challenge", with_audio=False)
    parsed = json.loads(capsys.readouterr().out)
    assert parsed[0]["song_name"] == "song"

    with mock.patch.object(
        chart_musical_audit,
        "audit_output_dir",
        return_value=[fake],
        autospec=True,
    ) as mock_dir:
        rc = chart_musical_audit_cli.main([str(tmp_path), "--difficulty", "Hard"])
    assert rc == 0
    mock_dir.assert_called_once_with(tmp_path, difficulty="Hard", with_audio=True)
    assert "song" in capsys.readouterr().out

    missing = tmp_path / "does_not_exist.sm"
    rc = chart_musical_audit_cli.main([str(missing)])
    assert rc == 2
    assert "Target not found" in capsys.readouterr().err
