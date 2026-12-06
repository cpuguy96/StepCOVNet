from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import audit_file_sizes as afs  # noqa: E402


def _write_lines(path: pathlib.Path, n_lines: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"x_{i} = {i}" for i in range(n_lines)) + ("\n" if n_lines else "")
    path.write_text(body, encoding="utf-8")


class SoftLimitAndDiscoveryTest(unittest.TestCase):
    def test_soft_limit_and_reduction_hint_for_path(self) -> None:
        self.assertEqual(
            afs.soft_limit_for_path("src/stepcovnet/a.py"), afs.SOFT_CODE_LINES
        )
        self.assertEqual(
            afs.soft_limit_for_path("scripts/tool.py"), afs.SOFT_CODE_LINES
        )
        self.assertEqual(afs.soft_limit_for_path("pre_submit.py"), afs.SOFT_CODE_LINES)
        self.assertEqual(
            afs.soft_limit_for_path("tests/a_test.py"), afs.SOFT_TEST_LINES
        )

        self.assertIn(
            "tests/<pkg>/<topic>_test.py",
            afs.reduction_hint_for_path("tests/a_test.py"),
        )
        self.assertIn("src/stepcovnet/", afs.reduction_hint_for_path("scripts/tool.py"))
        self.assertIn(
            "public re-exports", afs.reduction_hint_for_path("src/stepcovnet/a.py")
        )

    def test_iter_python_files_skips_cache_and_non_target_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write_lines(root / "pre_submit.py", 1)
            _write_lines(root / "src" / "pkg" / "mod.py", 1)
            _write_lines(root / "scripts" / "run.py", 1)
            _write_lines(root / "tests" / "mod_test.py", 1)
            _write_lines(root / "src" / "__pycache__" / "cached.py", 1)
            _write_lines(root / "docs" / "snippet.py", 1)
            _write_lines(root / "venv" / "lib.py", 1)

            rels = [p.relative_to(root).as_posix() for p in afs.iter_python_files(root)]
            self.assertEqual(
                rels,
                [
                    "pre_submit.py",
                    "scripts/run.py",
                    "src/pkg/mod.py",
                    "tests/mod_test.py",
                ],
            )


class SoftHintsAndCliTest(unittest.TestCase):
    def test_evaluate_files_non_blocking_by_default_and_strict_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write_lines(root / "src" / "stepcovnet" / "sel" / "big.py", 750)
            _write_lines(root / "scripts" / "cli.py", 650)
            _write_lines(root / "tests" / "sel" / "big_test.py", 820)
            _write_lines(root / "src" / "stepcovnet" / "sel" / "ok.py", 120)

            out_soft = io.StringIO()
            with contextlib.redirect_stdout(out_soft):
                rc_soft = afs.main(["--repo-root", str(root)])
            self.assertEqual(rc_soft, 0, out_soft.getvalue())
            self.assertIn("3 over soft hint 600/800", out_soft.getvalue())
            self.assertIn("[SIZE HINT]", out_soft.getvalue())

            out_strict = io.StringIO()
            with contextlib.redirect_stdout(out_strict):
                rc_strict = afs.main(["--repo-root", str(root), "--strict"])
            self.assertEqual(rc_strict, 1)

    def test_changed_mode_shows_head_delta_and_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            changed = root / "src" / "stepcovnet" / "e2e_eval.py"
            _write_lines(changed, 640)

            out = io.StringIO()
            with (
                mock.patch.object(
                    afs,
                    "git_changed_python_files",
                    autospec=True,
                    return_value=[changed],
                ),
                mock.patch.object(
                    afs, "git_head_line_count", autospec=True, return_value=600
                ),
                contextlib.redirect_stdout(out),
            ):
                rc = afs.main(["--repo-root", str(root), "--changed"])
            self.assertEqual(rc, 0, out.getvalue())
            text = out.getvalue()
            self.assertIn("Checked 1 changed Python files", text)
            self.assertIn(
                "[SIZE HINT] src/stepcovnet/e2e_eval.py: 640 lines (+40 vs HEAD)", text
            )

    def test_report_mode_prints_package_backlog_and_top_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write_lines(root / "src" / "stepcovnet" / "selection" / "a.py", 900)
            _write_lines(root / "scripts" / "tool.py", 720)
            _write_lines(root / "tests" / "selection" / "a_test.py", 850)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = afs.main(["--repo-root", str(root), "--report", "--top", "2"])
            self.assertEqual(rc, 0, out.getvalue())
            text = out.getvalue()
            self.assertIn("Package backlog (over soft hint):", text)
            self.assertIn("src/stepcovnet/selection/", text)
            self.assertIn("src/stepcovnet/selection/a.py", text)
            self.assertIn("tests/selection/a_test.py", text)
            self.assertNotIn("scripts/tool.py", text)

    def test_live_repo_passes_default_and_changed_soft_hints(self) -> None:
        for argv in ([], ["--changed"]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = afs.main(argv)
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("Checked ", out.getvalue())


if __name__ == "__main__":
    unittest.main()
