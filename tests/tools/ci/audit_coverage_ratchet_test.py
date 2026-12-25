from __future__ import annotations

import json
import os
import pathlib
import tempfile
from unittest import mock

from tools.ci import audit_coverage_ratchet


def _write_xml(path: pathlib.Path, classes_xml: str) -> pathlib.Path:
    path.write_text(
        f'<?xml version="1.0" ?><coverage><packages><package name="pkg">'
        f"<classes>{classes_xml}</classes></package></packages></coverage>",
        encoding="utf-8",
    )
    return path


def _write_config(
    path: pathlib.Path,
    *,
    global_min_pct: float,
    locked_100_prefixes: list[str],
    excluded_files: list[str],
) -> pathlib.Path:
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "global_min_pct": global_min_pct,
                "locked_100_prefixes": locked_100_prefixes,
                "excluded_files": excluded_files,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_parse_and_evaluate_combined_line_and_branch_ratchet() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        xml = _write_xml(
            root / "coverage.xml",
            (
                '<class name="a.py" filename="./src/pkg/a.py">'
                "<lines>"
                '<line number="1" hits="1"/>'
                '<line number="2" hits="1" branch="true" '
                'condition-coverage="100% (2/2)"/>'
                "</lines></class>"
                '<class name="b.py" filename="src\\pkg\\b.py">'
                "<lines>"
                '<line number="10" hits="0"/>'
                '<line number="11" hits="1" branch="true" '
                'condition-coverage="50% (1/2)" missing-branches="12"/>'
                '<line number="12" hits="1" branch="true" '
                'condition-coverage="50% (1/2)"/>'
                '<line number="13" hits="1" branch="true" '
                'condition-coverage="unknown"/>'
                "</lines></class>"
                '<class name="empty.py" filename="src/empty/e.py"><lines/></class>'
            ),
        )
        files = audit_coverage_ratchet.parse_coverage_xml(xml)
        assert sorted(files) == ["src/empty/e.py", "src/pkg/a.py", "src/pkg/b.py"]
        assert files["src/pkg/a.py"].total_valid == 4
        assert files["src/pkg/a.py"].total_covered == 4
        assert files["src/pkg/a.py"].combined_pct == 100.0
        assert files["src/empty/e.py"].combined_pct == 100.0
        assert files["src/pkg/b.py"].missed_lines == (10,)
        assert files["src/pkg/b.py"].missed_branches == ("11:12", "12")

        # Global: lines 5/6, branches 4/6 -> 9/12 = 75.0%
        cfg_pass = audit_coverage_ratchet.RatchetConfig(
            global_min_pct=72.0,
            locked_100_prefixes=("src/pkg", "src/empty/e.py"),
            excluded_files=frozenset({"src/pkg/b.py"}),
        )
        report_pass = audit_coverage_ratchet.evaluate_ratchet(files, cfg_pass)
        assert report_pass.failures == []
        assert report_pass.locked_checked == 2
        assert abs(report_pass.global_pct - 75.0) < 1e-9

        cfg_fail = audit_coverage_ratchet.RatchetConfig(
            global_min_pct=80.0,
            locked_100_prefixes=("src/pkg", "src/missing"),
            excluded_files=frozenset(),
        )
        report_fail = audit_coverage_ratchet.evaluate_ratchet(files, cfg_fail)
        assert len(report_fail.failures) == 3
        assert (
            "Global combined coverage 75.00% < floor 80.00%" in report_fail.failures[0]
        )
        assert "matched 0 files" in report_fail.failures[1]
        assert "missed lines [10]" in report_fail.failures[2]
        assert "missed branches [11:12, 12]" in report_fail.failures[2]


def test_evaluate_ratchet_reports_branch_only_or_line_only_gaps() -> None:
    files = {
        "src/only_lines.py": audit_coverage_ratchet.FileCoverage(
            filename="src/only_lines.py",
            lines_valid=2,
            lines_covered=1,
            branches_valid=0,
            branches_covered=0,
            missed_lines=(5,),
            missed_branches=(),
        ),
        "src/only_branches.py": audit_coverage_ratchet.FileCoverage(
            filename="src/only_branches.py",
            lines_valid=2,
            lines_covered=2,
            branches_valid=2,
            branches_covered=1,
            missed_lines=(),
            missed_branches=("9:10",),
        ),
    }
    cfg = audit_coverage_ratchet.RatchetConfig(
        global_min_pct=0.0,
        locked_100_prefixes=("src/only_lines.py", "src/only_branches.py"),
        excluded_files=frozenset(),
    )
    report = audit_coverage_ratchet.evaluate_ratchet(files, cfg)
    assert len(report.failures) == 2
    assert "missed branches [9:10]" in report.failures[0]
    assert "missed lines" not in report.failures[0]
    assert "missed lines [5]" in report.failures[1]
    assert "missed branches" not in report.failures[1]


def test_cli_missing_xml_pass_and_fail(capsys) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfg_path = _write_config(
            root / "ratchet.json",
            global_min_pct=90.0,
            locked_100_prefixes=["src/core"],
            excluded_files=[],
        )
        missing_xml = root / "missing.xml"
        assert (
            audit_coverage_ratchet.main(
                ["--coverage-xml", str(missing_xml), "--config", str(cfg_path)]
            )
            == 1
        )
        assert "Missing coverage XML" in capsys.readouterr().err

        good_xml = _write_xml(
            root / "good.xml",
            (
                '<class name="mod.py" filename="src/core/mod.py"><lines>'
                '<line number="1" hits="1"/>'
                "</lines></class>"
            ),
        )
        assert (
            audit_coverage_ratchet.main(
                ["--coverage-xml", str(good_xml), "--config", str(cfg_path)]
            )
            == 0
        )
        assert "Combined coverage: 100.00%" in capsys.readouterr().out

        bad_xml = _write_xml(
            root / "bad.xml",
            (
                '<class name="mod.py" filename="src/core/mod.py"><lines>'
                '<line number="1" hits="1"/>'
                '<line number="2" hits="0"/>'
                "</lines></class>"
            ),
        )
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "false"}):
            assert (
                audit_coverage_ratchet.main(
                    ["--coverage-xml", str(bad_xml), "--config", str(cfg_path)]
                )
                == 1
            )
        captured_no_gha = capsys.readouterr()
        assert "::error title=Coverage ratchet::" not in captured_no_gha.out

        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            assert (
                audit_coverage_ratchet.main(
                    ["--coverage-xml", str(bad_xml), "--config", str(cfg_path)]
                )
                == 1
            )
        captured = capsys.readouterr()
        assert "::error title=Coverage ratchet::" in captured.out
        assert "50.00%25" in captured.out
        assert "[COVERAGE-RATCHET FAILURE]" in captured.err
        assert "missed lines [2]" in captured.err

        empty_xml = _write_xml(root / "empty.xml", "")
        assert (
            audit_coverage_ratchet.main(
                ["--coverage-xml", str(empty_xml), "--config", str(cfg_path)]
            )
            == 1
        )
        assert "0 class entries" in capsys.readouterr().err
