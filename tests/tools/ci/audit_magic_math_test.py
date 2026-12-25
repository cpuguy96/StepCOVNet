from __future__ import annotations

import contextlib
import io
import pathlib
import subprocess
import sys
import tempfile
import unittest

from tools.ci import audit_magic_math

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


class AuditMagicMathTest(unittest.TestCase):
    def test_scan_file_enforces_symbolic_math_and_named_constants_with_no_bypass(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sample = pathlib.Path(tmpdir) / "bad.py"
            sample.write_text(
                "import math\n"
                "LOG4 = 1.3862943611198906\n"
                "PI_APPROX = 3.14159\n"
                "EMPIRICAL_PRIOR: tuple[float, ...] = (0.831654, 0.12345678)\n"
                "EMPIRICAL_SCI = 1.6180339e0\n"
                "GOOD_LOG4 = math.log(4.0)\n"
                "METRIC_4D = 0.9189\n"
                "lower_var = 0.831654\n"
                "a, b = 1.0, 2.0\n"
                "def fn(x: float) -> float:\n"
                "    a_ln2 = -0.693147\n"
                "    b_sqrt2 = 1.41421356\n"
                "    c_inline = x / 3.1780538303479458\n"
                "    d_trunc_log4 = 1.3862943\n"
                "    e_trunc_e = 2.718281\n"
                "    f_sci_ln2 = 6.93147e-1\n"
                "    g_sci_inline = 1.6180339e0\n"
                "    h_under_pi = 3.14_159\n"
                "    i_lead_dot = .693147\n"
                "    j_no_bypass = 1.38629436  # magic-math: ok (cannot bypass)\n"
                "    k_eps = 1e-9\n"
                "    m_short = 3.14\n"
                "    return a_ln2 + b_sqrt2 + c_inline + d_trunc_log4 + e_trunc_e + f_sci_ln2 + g_sci_inline + h_under_pi + i_lead_dot + j_no_bypass + k_eps + m_short\n",
                encoding="utf-8",
            )
            findings = audit_magic_math.scan_file(sample, "src/bad.py")
            by_line = {f.lineno: f.reason for f in findings}
            self.assertEqual(
                set(by_line.keys()),
                {2, 3, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
            )
            self.assertIn("math.log(4)", by_line[2])
            self.assertIn("math.pi", by_line[3])
            self.assertIn("UPPER_CASE constant", by_line[8])
            self.assertIn("math.log(2)", by_line[11])
            self.assertIn("math.sqrt(2)", by_line[12])
            self.assertIn("UPPER_CASE constant", by_line[13])
            self.assertIn("math.log(4)", by_line[14])
            self.assertIn("math.e", by_line[15])
            self.assertIn("math.log(2)", by_line[16])
            self.assertIn("UPPER_CASE constant", by_line[17])
            self.assertIn("math.pi", by_line[18])
            self.assertIn("math.log(2)", by_line[19])
            self.assertIn("math.log(4)", by_line[20])

    def test_audit_repo_covers_src_scripts_tools_and_unmocked_cli_launcher(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            for sub in ("src", "scripts", "tools"):
                (root / sub).mkdir()
            bad_src = root / "src" / "mod.py"
            bad_script = root / "scripts" / "run.py"
            bad_tool = root / "tools" / "util.py"
            bad_src.write_text("X = 1.3862943611198906\n", encoding="utf-8")
            bad_script.write_text("Y = 3.14159\n", encoding="utf-8")
            bad_tool.write_text(
                "def f() -> float:\n    return 3.1780538303479458\n",
                encoding="utf-8",
            )

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with (
                contextlib.redirect_stdout(out_buf),
                contextlib.redirect_stderr(err_buf),
            ):
                rc_bad = audit_magic_math.main(["--repo-root", str(root)])
            self.assertEqual(rc_bad, 1)
            self.assertIn("[MAGIC-MATH VIOLATION]", err_buf.getvalue())
            self.assertIn("src/mod.py:1", err_buf.getvalue())
            self.assertIn("scripts/run.py:1", err_buf.getvalue())
            self.assertIn("tools/util.py:2", err_buf.getvalue())

            launcher = _REPO_ROOT / "scripts" / "audit_magic_math.py"
            proc_bad = subprocess.run(
                [sys.executable, str(launcher), "--repo-root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 1)
            self.assertIn("[MAGIC-MATH VIOLATION]", proc_bad.stderr)

            bad_src.write_text("import math\nX = math.log(4.0)\n", encoding="utf-8")
            bad_script.write_text("import math\nY = math.pi\n", encoding="utf-8")
            bad_tool.write_text(
                "MEASURED_WEIGHT = 3.1780538303479458\n"
                "def f() -> float:\n    return MEASURED_WEIGHT\n",
                encoding="utf-8",
            )

            proc_ok = subprocess.run(
                [sys.executable, str(launcher), "--repo-root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0)
            self.assertEqual(proc_ok.stderr, "")
            self.assertIn("0 disallowed magic float literal(s)", proc_ok.stdout)

            # In-process clean CLI check and missing scan directory branch.
            (root / "tools" / "util.py").unlink()
            (root / "tools").rmdir()
            out_ok = io.StringIO()
            with contextlib.redirect_stdout(out_ok):
                rc_ok = audit_magic_math.main(["--repo-root", str(root)])
            self.assertEqual(rc_ok, 0)
            self.assertIn("0 disallowed magic float literal(s)", out_ok.getvalue())

    def test_real_repo_has_zero_disallowed_magic_float_literals(self) -> None:
        result = audit_magic_math.audit_repo(_REPO_ROOT)
        self.assertGreater(result.total_files, 100)
        self.assertEqual(result.findings, [])


if __name__ == "__main__":
    unittest.main()
