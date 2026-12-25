from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from tools.ci import ci_annotations


class CiAnnotationsTest(unittest.TestCase):
    def test_junit_annotations_emits_capped_errors_with_repro_hint(self) -> None:
        xml_body = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="4" failures="2" errors="1">
    <testcase classname="tests.stage2.motif_test.MotifTest" name="test_ok" time="0.01"/>
    <testcase classname="tests.pre_submit_test.PreSubmitTest" name="test_one" file="tests/pre_submit_test.py">
      <failure message="AssertionError: 1 != 2">trace
AssertionError: 1 != 2</failure>
    </testcase>
    <testcase classname="tests.stage2.selection_test.ParityTest" name="test_two[sub]">
      <failure message="AssertionError: bad">AssertionError: bad</failure>
    </testcase>
    <testcase classname="tests.stage2.playability_test.PlayTest" name="test_err">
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
                repo_root=pathlib.Path(__file__).resolve().parents[3],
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
    <testcase classname="tests.stage2.freerun_cache_e2e_test.FreerunTest" name="test_short">
      <failure message="[+1 more line; full report in element text]">tests/stage2/freerun_cache_e2e_test.py:279: AssertionError
E   AssertionError: k4_gla short auto!=off chart 1</failure>
    </testcase>
  </testsuite>
</testsuites>
"""
        with tempfile.TemporaryDirectory() as tmp:
            xml_p = pathlib.Path(tmp) / "sub.xml"
            xml_p.write_text(xml_body, encoding="utf-8")
            lines = ci_annotations.emit_junit_annotations(
                xml_p, repo_root=pathlib.Path(__file__).resolve().parents[3]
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

    def test_ci_annotations_edge_cases_and_main_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # External absolute path, blank file, classname fallback, empty text.
            self.assertIsNone(
                ci_annotations.resolve_junit_test_file("", "NoTests", repo_root=root)
            )
            self.assertEqual(
                ci_annotations.resolve_junit_test_file(
                    "", "tests.pkg.mod.Test", repo_root=root
                ),
                "tests/pkg/mod.py",
            )
            outside = root.parent / "outside_file.py"
            bad_xml = root / "bad.xml"
            bad_xml.write_text("<broken", encoding="utf-8")
            self.assertIn(
                "unreadable JUnit XML",
                ci_annotations.emit_junit_annotations(bad_xml, repo_root=root)[0],
            )
            ok_xml = root / "ok.xml"
            ok_xml.write_text("<testsuites/>", encoding="utf-8")
            self.assertEqual(
                ci_annotations.emit_junit_annotations(ok_xml, repo_root=root), []
            )
            long_msg = "x" * 260
            edge_xml = root / "edge.xml"
            edge_xml.write_text(
                f"<testsuites><testsuite>"
                f'<testcase classname="a" name="t1" file="{outside}"><failure message=""/></testcase>'
                f'<testcase classname="b" name="t2" file="  "><failure message="{long_msg}"/></testcase>'
                f'<testcase classname="c" name="" file=""><failure message="m"/></testcase>'
                f'<testcase classname="d" name="{"n" * 310}" file=""><failure message="m"/></testcase>'
                f"</testsuite></testsuites>",
                encoding="utf-8",
            )
            assert (
                ci_annotations.main(
                    [
                        "junit",
                        str(edge_xml),
                        "--max-annotations",
                        "2",
                        "--repo-root",
                        str(root),
                    ]
                )
                == 0
            )
            assert ci_annotations._to_repo_relative("   ", root) == ""
            assert (
                ci_annotations.resolve_junit_test_file("   ", "NoTests", repo_root=root)
                is None
            )
            assert "-k t2" in ci_annotations._build_repro_hint("", "t2")
            assert "-k" not in ci_annotations._build_repro_hint("", "")

            missing_py = root / "missing.json"
            assert (
                ci_annotations.emit_pyright_annotations(missing_py, repo_root=root)[1]
                == 1
            )
            bad_py = root / "bad.json"
            bad_py.write_text("{bad", encoding="utf-8")
            assert (
                ci_annotations.main(["pyright", str(bad_py), "--repo-root", str(root)])
                == 1
            )
            assert ci_annotations.parse_junit_failures(missing_py, repo_root=root) == []


if __name__ == "__main__":
    unittest.main()
