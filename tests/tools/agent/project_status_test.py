from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
from unittest import mock

from tools.agent import project_status


def _run_fake_git(*_args, **_kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], 0, "main\n", "")


def test_project_status_collect_and_format_full_and_missing(capsys) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        exp_log = root / "docs" / "research" / "EXPERIMENT_LOG.md"
        exp_log.parent.mkdir(parents=True)
        exp_log.write_text(
            "## Current phase\n"
            "**Updated:** 2026-12-21\n"
            "**Primary track:** stage2\n"
            "**Next action:** eval\n"
            "**Blockers:** none\n"
            "**Defer until GPU:** item\n"
            "### Sub\n"
            "\n---\n"
            "| [EXP-20261221-01](x.md) | summary |\n",
            encoding="utf-8",
        )
        logs_dir = root / "logs"
        logs_dir.mkdir()
        (logs_dir / "run1.log").write_text("ok", encoding="utf-8")
        lock = logs_dir / "gpu_wsl.lock"
        lock.write_text(
            json.dumps({"job": "train", "pid": 123, "started_at": "now"}),
            encoding="utf-8",
        )
        idx_path = root / "data" / "final_data" / "training_index.json"
        idx_path.parent.mkdir(parents=True)
        idx_path.write_text(
            json.dumps(
                {
                    "counts": {
                        "songs": {"train": 10, "val": 2},
                        "rows": {"train": 100, "val": 20},
                    },
                    "created_at": "2026-12-21",
                }
            ),
            encoding="utf-8",
        )
        cfg_rel = "configs/stage1/dummy.json"
        cfg_path = root / cfg_rel
        cfg_path.parent.mkdir(parents=True)
        cfg_path.write_text(
            json.dumps(
                {
                    "dataset": {
                        "training_index_path": "data/final_data/training_index.json"
                    }
                }
            ),
            encoding="utf-8",
        )
        bad_cfg_rel = "configs/stage1/bad.json"
        bad_cfg = root / bad_cfg_rel
        bad_cfg.write_text("{bad json", encoding="utf-8")

        with (
            mock.patch.object(project_status, "REPO", root),
            mock.patch.object(project_status, "EXPERIMENT_LOG", exp_log),
            mock.patch.object(project_status, "LOGS_DIR", logs_dir),
            mock.patch.object(
                project_status,
                "LADDER_CONFIGS",
                (cfg_rel, cfg_rel, bad_cfg_rel, "configs/stage1/missing.json"),
            ),
            mock.patch.object(
                project_status.subprocess,
                "run",
                side_effect=_run_fake_git,
                autospec=True,
            ),
        ):
            assert project_status.main([]) == 0
            out = capsys.readouterr().out
            assert "# Project status" in out
            assert "GPU lock:** held" in out
            assert "100/20 rows" in out
            assert "EXP-20261221-01" in out
            assert "Defer Until Gpu" in out

            assert project_status.main(["--json"]) == 0
            payload = json.loads(capsys.readouterr().out)
            assert payload["latest_exp"] == "EXP-20261221-01"

            # Unreadable lock + unreadable manifest + missing phase section + no logs dir.
            lock.write_text("{bad", encoding="utf-8")
            idx_path.write_text("{bad", encoding="utf-8")
            exp_log.write_text("no phase header here\n", encoding="utf-8")
            assert project_status.main([]) == 0
            out2 = capsys.readouterr().out
            assert "unreadable" in out2

            # Phase header with no trailing --- or ### subsection.
            assert project_status._parse_current_phase(
                "## Current phase\n**Updated:** now\n"
            ) == {"updated": "now"}

        # Missing lock, missing manifest, missing logs dir, all prereqs present (none missing).
        empty_root = root / "empty"
        empty_root.mkdir()
        present_rel = "cfg.json"
        (empty_root / present_rel).write_text("{}", encoding="utf-8")
        present_idx = empty_root / "data" / "final_data" / "training_index.json"
        present_idx.parent.mkdir(parents=True)
        present_idx.write_text("{}", encoding="utf-8")
        empty_log = empty_root / "missing.md"
        with (
            mock.patch.object(project_status, "REPO", empty_root),
            mock.patch.object(project_status, "EXPERIMENT_LOG", empty_log),
            mock.patch.object(project_status, "LOGS_DIR", empty_root / "no_logs"),
            mock.patch.object(project_status, "LADDER_CONFIGS", (present_rel,)),
            mock.patch.object(
                project_status.subprocess,
                "run",
                side_effect=_run_fake_git,
                autospec=True,
            ),
        ):
            assert project_status.main([]) == 0
            out3 = capsys.readouterr().out
            assert "GPU lock:** free" in out3
            assert "Missing prerequisites:** none checked" in out3
            present_idx.unlink()
            assert project_status.main([]) == 0
            out4 = capsys.readouterr().out
            assert "Manifest:" not in out4
