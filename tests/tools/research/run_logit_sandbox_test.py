from __future__ import annotations

import json
import pathlib
from unittest import mock

import pytest

from tools.research import logit_sandbox, run_logit_sandbox


def test_run_logit_sandbox_bundle_and_cache_dir_modes(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    champ = tmp_path / "champion.json"
    champ.write_text("{}", encoding="utf-8")
    out_json = tmp_path / "out" / "report.json"
    out_md = tmp_path / "out" / "report.md"
    fake_cache = object()
    fake_report = {"schema_version": 1, "summary": "ok"}

    with (
        mock.patch.object(
            logit_sandbox,
            "load_stage2_bundle_npz",
            return_value=fake_cache,
            autospec=True,
        ) as mock_bundle,
        mock.patch.object(
            logit_sandbox,
            "load_stage1_member_caches",
            return_value=object(),
            autospec=True,
        ) as mock_s1,
        mock.patch.object(
            logit_sandbox,
            "inspect_stage1_dir",
            return_value={"n_files": 0},
            autospec=True,
        ) as mock_s1_dir,
        mock.patch.object(
            logit_sandbox,
            "build_sandbox_report",
            return_value=dict(fake_report),
            autospec=True,
        ),
        mock.patch.object(
            logit_sandbox,
            "render_markdown_report",
            return_value="# Sandbox\n",
            autospec=True,
        ),
    ):
        rc = run_logit_sandbox.main(
            [
                "--bundle-npz",
                "bundle.npz",
                "--repo-root",
                str(tmp_path),
                "--stage1-member-npz",
                str(tmp_path / "s1.npz"),
                "--stage1-dir",
                "s1_dir",
                "--champion-json",
                "champion.json",
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
            ]
        )
    assert rc == 0
    mock_bundle.assert_called_once_with(
        tmp_path / "bundle.npz", allow_outer_promotion_gate=False
    )
    mock_s1.assert_called_once()
    mock_s1_dir.assert_called_once_with(
        tmp_path / "s1_dir", allow_outer_promotion_gate=False
    )
    assert json.loads(out_json.read_text(encoding="utf-8"))["summary"] == "ok"
    assert out_md.read_text(encoding="utf-8") == "# Sandbox\n"
    assert "Elapsed:" in capsys.readouterr().out

    with (
        mock.patch.object(
            logit_sandbox,
            "load_stage2_manifest_charts",
            return_value=[],
            autospec=True,
        ) as mock_charts,
        mock.patch.object(
            logit_sandbox,
            "load_stage2_cache_dir",
            return_value=fake_cache,
            autospec=True,
        ) as mock_cdir,
        mock.patch.object(
            logit_sandbox,
            "build_sandbox_report",
            return_value=dict(fake_report),
            autospec=True,
        ) as mock_build,
        mock.patch.object(
            logit_sandbox,
            "render_markdown_report",
            return_value="# Cache\n",
            autospec=True,
        ),
    ):
        rc2 = run_logit_sandbox.main(
            [
                "--cache-dir",
                str(tmp_path / "cache"),
                "--repo-root",
                str(tmp_path),
                "--stage1-dir",
                "",
                "--champion-json",
                str(tmp_path / "missing_champ.json"),
            ]
        )
    assert rc2 == 0
    mock_charts.assert_called_once()
    mock_cdir.assert_called_once()
    assert mock_build.call_args.kwargs["champion_path"] is None
    assert mock_build.call_args.kwargs["stage1_dir_summary"] is None
    assert mock_build.call_args.kwargs["stage1_cache"] is None
