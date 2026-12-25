from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tarfile
from unittest import mock

import pytest

from tools.research import colab_extract_job


def test_pack_archive_and_errors(tmp_path: pathlib.Path) -> None:
    data_root = tmp_path / "data"
    with pytest.raises(FileNotFoundError):
        colab_extract_job.pack_archive(
            data_root, "missing", "*.npy", tmp_path / "a.tar"
        )

    ds = data_root / "ds"
    ds.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="No files matching"):
        colab_extract_job.pack_archive(data_root, "ds", "*.npy", tmp_path / "a.tar")

    (ds / "s1").mkdir()
    (ds / "s1" / "a.npy").write_bytes(b"1234")
    (ds / "s1" / "b.txt").write_text("skip", encoding="utf-8")
    out_tar = tmp_path / "out.tar"
    count = colab_extract_job.pack_archive(data_root, "ds", "*.npy", out_tar)
    assert count == 1
    with tarfile.open(out_tar, "r") as tf:
        assert tf.getnames() == ["ds/s1/a.npy"]


def test_colab_extract_job_main_runs_steps_cleanup_pip_and_archives(
    tmp_path: pathlib.Path,
) -> None:
    data_root = tmp_path / "data"
    song_dir = data_root / "ds" / "song_a"
    song_dir.mkdir(parents=True)
    (song_dir / "x.npy").write_bytes(b"abc")

    stale_dir = tmp_path / "stale_dir"
    stale_dir.mkdir()
    (stale_dir / "old.txt").write_text("old", encoding="utf-8")
    stale_file = tmp_path / "stale_file.txt"
    stale_file.write_text("old", encoding="utf-8")
    missing_path = tmp_path / "already_gone"

    cfg_path = tmp_path / "spec.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_root": str(data_root),
                "cleanup_paths": [str(stale_dir), str(stale_file), str(missing_path)],
                "pip_install": ["dummy-pkg", "  "],
                "steps": [
                    {
                        "name": "extract_x",
                        "cmd": ["{PYTHON}", "-c", "pass"],
                        "archive_name": "x_bundle",
                        "tar_dataset": "ds",
                        "tar_glob": "*.npy",
                    },
                    {
                        "name": "noop",
                        "cmd": ["{PYTHON}", "-c", "pass"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    with mock.patch.object(subprocess, "run", autospec=True) as mock_run:
        rc = colab_extract_job.main(
            ["--config", str(cfg_path), "--model_output_dir", str(out_dir)]
        )
    assert rc == 0
    assert not stale_dir.exists()
    assert not stale_file.exists()
    assert mock_run.call_count == 3
    assert mock_run.call_args_list[0].args[0] == [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "dummy-pkg",
    ]
    assert (out_dir / "x_bundle.tar").is_file()
    summary = json.loads((out_dir / "extract_summary.json").read_text(encoding="utf-8"))
    assert [s["files_packed"] for s in summary["steps"]] == [1, 0]

    # Empty pip_install list skips pip call.
    cfg_path.write_text(
        json.dumps({"data_root": str(data_root), "steps": []}), encoding="utf-8"
    )
    with mock.patch.object(subprocess, "run", autospec=True) as mock_run2:
        assert (
            colab_extract_job.main(
                ["--config", str(cfg_path), "--model_output_dir", str(out_dir)]
            )
            == 0
        )
    mock_run2.assert_not_called()
