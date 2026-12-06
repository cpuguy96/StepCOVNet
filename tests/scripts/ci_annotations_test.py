from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from scripts import ci_annotations


class CiAnnotationsTest(unittest.TestCase):
    def test_junit_annotations_emits_capped_errors_with_repro_hint(self) -> None:
        xml_body = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="4" failures="2" errors="1">
    <testcase classname="tests.selection.motif_test.MotifTest" name="test_ok" time="0.01"/>
    <testcase classname="tests.pre_submit_test.PreSubmitTest" name="test_one" file="tests/pre_submit_test.py">
      <failure message="AssertionError: 1 != 2">trace
AssertionError: 1 != 2</failure>
    </testcase>
    <testcase classname="tests.selection.selection_test.ParityTest" name="test_two[sub]">
      <failure message="AssertionError: bad">AssertionError: bad</failure>
    </testcase>
    <testcase classname="tests.selection.playability_test.PlayTest" name="test_err">
      <error message="TypeError: boom%10">TypeError: boom%10</error>
    </testcase>
  </testsuite>
</testsuites>
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            xml_p = root / "junit.xml"
            xml_p.write_text(xml_body, encoding="utf-8")
            lines = ci_annotations.emit_junit_annotations(
                xml_p,
                max_annotations=2,
                repo_root=pathlib.Path(__file__).resolve().parents[2],
            )
        self.assertEqual(len(lines), 2)
        self.assertIn("::error file=tests/pre_submit_test.py", lines[0])
        self.assertIn(
            "--tests tests/pre_submit_test.py -k test_one",
            lines[0],
        )
        self.assertIn("2 additional test failures", lines[1])

    def test_junit_prefers_element_text_when_message_is_subtest_stub(self) -> None:
        xml_body = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="1" failures="1">
    <testcase classname="tests.selection.freerun_cache_e2e_test.FreerunTest" name="test_short">
      <failure message="[+1 more line; full report in element text]">tests/selection/freerun_cache_e2e_test.py:279: AssertionError
E   AssertionError: k4_gla short auto!=off chart 1</failure>
    </testcase>
  </testsuite>
</testsuites>
"""
        with tempfile.TemporaryDirectory() as tmp:
            xml_p = pathlib.Path(tmp) / "sub.xml"
            xml_p.write_text(xml_body, encoding="utf-8")
            lines = ci_annotations.emit_junit_annotations(
                xml_p, repo_root=pathlib.Path(__file__).resolve().parents[2]
            )
        self.assertEqual(len(lines), 1)
        self.assertIn("AssertionError: k4_gla short auto!=off chart 1", lines[0])
        self.assertNotIn("full report in element text", lines[0])

    def test_junit_missing_file_returns_single_annotation(self) -> None:
        lines = ci_annotations.emit_junit_annotations(
            pathlib.Path("/nonexistent/junit.xml"),
            repo_root=pathlib.Path(),
        )
        self.assertEqual(len(lines), 1)
        self.assertIn("missing JUnit XML", lines[0])

    def test_pyright_annotations_reports_errors_and_clean_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            err_json = root / "err.json"
            err_json.write_text(
                json.dumps(
                    {
                        "generalDiagnostics": [
                            {
                                "file": str(root / "src" / "a.py"),
                                "severity": "error",
                                "message": "Bad arg\nline2",
                                "rule": "reportArgumentType",
                                "range": {"start": {"line": 4, "character": 7}},
                            }
                        ],
                        "summary": {"errorCount": 1, "warningCount": 0},
                    }
                ),
                encoding="utf-8",
            )
            lines, rc = ci_annotations.emit_pyright_annotations(
                err_json, repo_root=root
            )
            self.assertEqual(rc, 1)
            self.assertTrue(any("src/a.py:5:8 - error" in ln for ln in lines))
            self.assertTrue(
                any(
                    "::error file=src/a.py,line=5,col=8,title=pyright (reportArgumentType)::Bad arg line2"
                    in ln
                    for ln in lines
                )
            )

            ok_json = root / "ok.json"
            ok_json.write_text(
                json.dumps(
                    {
                        "generalDiagnostics": [],
                        "summary": {"errorCount": 0, "warningCount": 0},
                    }
                ),
                encoding="utf-8",
            )
            ok_lines, ok_rc = ci_annotations.emit_pyright_annotations(
                ok_json, repo_root=root
            )
            self.assertEqual(ok_rc, 0)
            self.assertEqual(ok_lines[-1], "pyright summary: 0 error(s), 0 warning(s)")


if __name__ == "__main__":
    unittest.main()
