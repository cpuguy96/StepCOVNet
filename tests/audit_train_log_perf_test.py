"""Unit tests for ``scripts/audit_train_log_perf.py`` perf-warning and regression gates."""

from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
import unittest

from scripts import audit_train_log_perf


class AuditTrainLogPerfTest(unittest.TestCase):
    """Verify clean logs pass and [PERF WARNING] / regressions fail --strict."""

    def test_clean_log_passes_and_zero_perf_warning(self) -> None:
        """Clean training log passes with perf_warning=0 and strict exit code 0."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "clean" / "train.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "\n".join(
                    [
                        "[ep 001/003] tr_ce=1.8000 val_loss=1.4000 (110.0s data=2.0s gpu=85.0s val=23.0s)",
                        "[ep 002/003] tr_ce=1.2000 val_loss=1.1000 (32.0s data=0.1s gpu=26.0s val=5.9s)",
                        "[ep 003/003] tr_loss=1.3500 tr_ce=1.0200 (26.2s data=0.1s gpu=26.1s val=0.0s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report = audit_train_log_perf.audit_train_log_perf(log_path)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["perf_warning_count"], 0)
            self.assertEqual(report["reasons"], [])
            summary = audit_train_log_perf.format_perf_audit_line(report)
            self.assertIn("[perf-audit] PASS", summary)
            self.assertIn("perf_warning=0", summary)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = audit_train_log_perf.main([str(log_path), "--strict"])
            self.assertEqual(rc, 0)

    def test_perf_warning_triggers_warn_and_strict_failure(self) -> None:
        """Any emitted [PERF WARNING] line must mark status WARN and fail --strict."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "tpu_slow" / "train.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "\n".join(
                    [
                        "[ep 001/003] tr_ce=1.8000 val_loss=1.4000 (268.7s data=0.0s gpu=240.3s val=28.3s)",
                        "[ep 002/003] tr_ce=1.2400 val_loss=1.1500 (121.9s data=0.1s gpu=118.7s val=3.1s)",
                        "[PERF WARNING] epoch 2: TPU steady-state step time 118.7s > 110.0s (possible HBM remat cliff; consider smaller batch_size/d_model/num_layers or CUDA lane).",
                        "[ep 003/003] tr_loss=1.4800 tr_ce=1.0800 (116.9s data=0.0s gpu=116.8s val=0.0s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report = audit_train_log_perf.audit_train_log_perf(log_path)
            self.assertEqual(report["status"], "WARN")
            self.assertEqual(report["perf_warning_count"], 1)
            self.assertIn("perf_warning=1", report["reasons"])
            summary = audit_train_log_perf.format_perf_audit_line(report)
            self.assertIn("[perf-audit] WARN", summary)
            self.assertIn("perf_warning=1", summary)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = audit_train_log_perf.main([str(log_path), "--strict"])
            self.assertEqual(rc, 1)

    def test_other_regressions_still_warn(self) -> None:
        """Recompile, eager_fallback, val>gpu, and data_stall continue to flag WARN."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "regress" / "train.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "\n".join(
                    [
                        "[WARN] torch.compile failed; falling back to eager",
                        "recompile_limit reached",
                        "[ep 001/003] tr_ce=1.8000 val_loss=1.4000 (80.0s data=1.0s gpu=60.0s val=19.0s)",
                        "[ep 002/003] tr_ce=1.2000 val_loss=1.1000 (30.0s data=6.0s gpu=20.0s val=4.0s)",
                        "[ep 003/003] tr_ce=1.0000 val_loss=1.0500 (50.0s data=0.2s gpu=20.0s val=29.8s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report = audit_train_log_perf.audit_train_log_perf(log_path)
            self.assertEqual(report["status"], "WARN")
            self.assertEqual(report["recompile_limit_count"], 1)
            self.assertEqual(report["eager_fallback_count"], 1)
            self.assertEqual(report["data_stall_epochs"], [2])
            self.assertEqual(report["val_gt_gpu_epochs"], [3])


if __name__ == "__main__":
    unittest.main()
