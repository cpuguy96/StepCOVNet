from __future__ import annotations

import pathlib
from unittest import mock

import pytest

from stepcovnet.e2e_eval.forensics import forensic_miner, forensic_miner_cli


def test_forensic_miner_cli_writes_outputs(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_path = tmp_path / "eval_e2e_id.json"
    eval_path.write_text("{}", encoding="utf-8")
    json_out = tmp_path / "out.json"
    md_out = tmp_path / "out.md"
    fake_report = {"schema_version": 1, "clusters": []}

    with (
        mock.patch.object(
            forensic_miner,
            "mine_e2e_forensics",
            return_value=fake_report,
            autospec=True,
        ) as mock_mine,
        mock.patch.object(
            forensic_miner,
            "write_forensic_outputs",
            return_value=(json_out, md_out),
            autospec=True,
        ) as mock_write,
        mock.patch.object(
            forensic_miner,
            "format_forensic_markdown",
            return_value="# Forensic Report\n",
            autospec=True,
        ),
    ):
        rc = forensic_miner_cli.main(
            [
                str(eval_path),
                "--mode",
                "e2e",
                "--bottom-k",
                "10",
                "--ceiling-quantile",
                "0.85",
                "--top-n",
                "5",
                "--json-out",
                str(json_out),
                "--md-out",
                str(md_out),
            ]
        )

    assert rc == 0
    mock_mine.assert_called_once_with(
        [eval_path],
        s1_cache_dir=None,
        data_root=None,
        mode="e2e",
        bottom_k=10,
        ceiling_quantile=0.85,
        onset_fingerprint="",
        allow_outer_promotion_gate=False,
    )
    mock_write.assert_called_once_with(
        fake_report, json_out=json_out, md_out=md_out, top_n=5
    )
    out = capsys.readouterr().out
    assert "# Forensic Report" in out
    assert str(json_out) in out
    assert str(md_out) in out
