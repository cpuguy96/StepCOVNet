from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import types
from unittest import mock

import pytest

from stepcovnet.core import ood_firewall
from tools.campaign import worktree_evolve_helpers


def test_normalize_cmd_and_tail_output() -> None:
    assert worktree_evolve_helpers.normalize_cmd(None) is None
    assert worktree_evolve_helpers.normalize_cmd("   ") is None
    assert worktree_evolve_helpers.normalize_cmd("python -m pytest -q") == [
        "python",
        "-m",
        "pytest",
        "-q",
    ]
    assert worktree_evolve_helpers.normalize_cmd(["echo", "hi"]) == ["echo", "hi"]
    assert worktree_evolve_helpers.tail_output("abcdef", limit=3) == "def"


def test_expand_command_preserves_json_braces_and_expands_lists() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wt = pathlib.Path(tmp) / "wt"
        m_out = pathlib.Path(tmp) / "m.json"
        expanded = worktree_evolve_helpers.expand_command(
            [
                "{python}",
                "-c",
                "print({'id_allpad': 0.7})",
                "{changed_py}",
                "--out={metrics_out}",
            ],
            wt=wt,
            changed=["tools/a.py", "README.md", "tools/b.py"],
            metrics_out=m_out,
        )
        assert expanded == [
            sys.executable,
            "-c",
            "print({'id_allpad': 0.7})",
            "tools/a.py",
            "tools/b.py",
            f"--out={m_out}",
        ]


def test_find_matching_tests_and_default_stage0_cmds() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wt = pathlib.Path(tmp)
        (wt / "src" / "stepcovnet" / "pkg").mkdir(parents=True)
        (wt / "tests" / "pkg").mkdir(parents=True)
        (wt / "tools").mkdir()
        (wt / "tests" / "tools").mkdir(parents=True)
        (wt / "src" / "stepcovnet" / "pkg" / "mod.py").write_text(
            "x = 1\n", encoding="utf-8"
        )
        (wt / "tests" / "pkg" / "mod_test.py").write_text(
            "def test_ok(): pass\n", encoding="utf-8"
        )
        (wt / "tools" / "foo.py").write_text("y = 2\n", encoding="utf-8")
        (wt / "tests" / "tools" / "foo_test.py").write_text(
            "def test_f(): pass\n", encoding="utf-8"
        )

        tests = worktree_evolve_helpers.find_matching_tests(
            wt,
            [
                "src/stepcovnet/pkg/mod.py",
                "tools/foo.py",
                "docs/notes.md",
                "other/bar.py",
            ],
        )
        assert tests == ["tests/pkg/mod_test.py", "tests/tools/foo_test.py"]
        cmds = worktree_evolve_helpers.default_stage0_cmds(wt, ["tools/foo.py"])
        assert any(
            "pytest" in " ".join(c) and "tests/tools/foo_test.py" in c for c in cmds
        )


def test_validate_and_parse_metrics_and_ood_rejections() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        m_out = pathlib.Path(tmp) / "m.json"
        m_out.write_text(
            json.dumps({"metrics": {"id_allpad": 0.72, "note": "ok", "flag": True}}),
            encoding="utf-8",
        )
        assert worktree_evolve_helpers.parse_metrics(m_out, "", stage="stage1") == {
            "id_allpad": 0.72
        }
        empty_out = pathlib.Path(tmp) / "missing.json"
        assert worktree_evolve_helpers.parse_metrics(
            empty_out,
            'log\nMETRICS_JSON:{"id_mg134": 0.66}\n',
            stage="stage2",
        ) == {"id_mg134": 0.66}

        with pytest.raises(ood_firewall.BlindOODFirewallError):
            worktree_evolve_helpers.validate_metrics({"cute_f1": 0.9}, source="stage1")
        with pytest.raises(ValueError, match="JSON object"):
            worktree_evolve_helpers.validate_metrics([1, 2], source="stage1")


def test_load_cascade_spec_validation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        spec = pathlib.Path(tmp) / "spec.json"
        spec.write_text(
            json.dumps(
                {
                    "eval_args": ["data/id_allpad/index.json"],
                    "stage1_cmd": ["python", "canary.py"],
                }
            ),
            encoding="utf-8",
        )
        loaded = worktree_evolve_helpers.load_cascade_spec(spec)
        assert loaded["eval_args"] == ["data/id_allpad/index.json"]

        spec.write_text(json.dumps(["bad"]), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            worktree_evolve_helpers.load_cascade_spec(spec)

        spec.write_text(
            json.dumps(
                {"stage2_cmd": "python eval.py --manifest=data/ood_multigenre/idx.json"}
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            worktree_evolve_helpers.load_cascade_spec(spec)


def test_execute_stage_commands_skip_and_missing_exe() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wt = pathlib.Path(tmp)
        skip = worktree_evolve_helpers.execute_stage_commands(
            "stage1", [], wt=wt, changed=[], timeout_s=5.0
        )
        assert skip["status"] == "skipped"

        bad = worktree_evolve_helpers.execute_stage_commands(
            "stage1",
            [["__nonexistent_binary_worktree_evolve__"]],
            wt=wt,
            changed=[],
            timeout_s=5.0,
        )
        assert bad["status"] == "failed"
        assert bad["returncode"] == -1
        assert "failed to launch" in bad["failure_reason"]

        # find_matching_tests: test file changed directly + missing source test file.
        t_file = wt / "tests" / "foo_test.py"
        t_file.parent.mkdir(parents=True)
        t_file.write_text("", encoding="utf-8")
        assert worktree_evolve_helpers.find_matching_tests(
            wt, ["tests/foo_test.py", "tools/missing_mod.py"]
        ) == ["tests/foo_test.py"]
        # default_stage0_cmds includes ruff check when .py file exists and ruff is present.
        py_f = wt / "a.py"
        py_f.write_text("x = 1\n", encoding="utf-8")
        with mock.patch.object(
            worktree_evolve_helpers.shutil,
            "which",
            return_value="/usr/bin/ruff",
            autospec=True,
        ):
            cmds0 = worktree_evolve_helpers.default_stage0_cmds(wt, ["a.py"])
        assert any("ruff" in c[0] for c in cmds0)
        # validate_metrics skips blank keys and blocks blind OOD metric.
        assert worktree_evolve_helpers.validate_metrics(
            {"  ": 1.0, "id_allpad": 0.9}, source="s"
        ) == {"id_allpad": 0.9}
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            worktree_evolve_helpers.validate_metrics({"cute_f1": 0.9}, source="s")
        with (
            mock.patch.object(
                ood_firewall,
                "assert_inner_search_allowed_payload",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                ood_firewall,
                "assert_inner_search_allowed",
                return_value=None,
                autospec=True,
            ),
            pytest.raises(
                ood_firewall.BlindOODFirewallError,
                match=r"\[s\] Blind OOD metric 'cute_f1' is forbidden",
            ),
        ):
            worktree_evolve_helpers.validate_metrics({"cute_f1": 0.9}, source="s")
        # execute_stage_commands deadline already exhausted on second command.
        with mock.patch.object(
            worktree_evolve_helpers.time,
            "monotonic",
            side_effect=[0.0, 100.0, 100.0],
            autospec=True,
        ):
            t_out = worktree_evolve_helpers.execute_stage_commands(
                "s1",
                [[sys.executable, "-c", "print('ok')"]],
                wt=wt,
                changed=[],
                timeout_s=1.0,
            )
            assert t_out["timed_out"] is True
        # format_markdown_summary with kept worktree and failure_reason and no metrics.
        res_obj = types.SimpleNamespace(
            run_id="r1",
            status="kept",
            stage_reached="s1",
            parent_id=None,
            hypothesis="h",
            base_commit_sha="abcdef123456",
            changed_files=[],
            total_duration_s=1.2,
            delta_vs_parent=None,
            primary_metric="id_allpad",
            worktree_kept=True,
            worktree_path=str(wt),
            failure_reason="warn",
            metrics={},
            stages=[],
        )
        md = worktree_evolve_helpers.format_markdown_summary(res_obj)
        assert "Kept worktree" in md and "Failure reason" in md
