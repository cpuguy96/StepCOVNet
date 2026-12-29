from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.ci import audit_train_log_perf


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

    def test_subsecond_val_jitter_does_not_trigger_val_gt_gpu(self) -> None:
        """Tiny CPU smoke tests with sub-second save jitter (<1.0s) must not WARN."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "smoke" / "train.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "\n".join(
                    [
                        "[ep 001/003] loss=1.0 val_loss=1.0 lr=1e-4 (0.41s data=0.01s gpu=0.37s val=0.03s)",
                        "[ep 002/003] loss=0.9 val_loss=0.9 lr=1e-4 (0.14s data=0.01s gpu=0.05s val=0.08s)",
                        "[ep 003/003] loss=0.8 val_loss=0.8 lr=1e-4 (0.13s data=0.01s gpu=0.05s val=0.07s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report = audit_train_log_perf.audit_train_log_perf(log_path)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["val_gt_gpu_epochs"], [])

    def test_steady_cuda_gpu_over_60s_warns_and_fails_strict(self) -> None:
        """Steady CUDA gpu>60s must warn even without [PERF WARNING] or val>gpu."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "slow_cuda" / "train.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=itgpt device=cuda gpu_name=T4 amp=fp16 compile=true batch_size=8 steps_per_epoch=50 params=1000",
                        "[ep 001/003] loss=1.50 val_loss=1.30 (90.0s data=0.1s gpu=75.0s val=14.9s)",
                        "[ep 002/003] loss=1.20 val_loss=1.10 (78.2s data=0.1s gpu=68.0s val=10.1s)",
                        "[ep 003/003] loss=1.00 val_loss=0.95 (78.0s data=0.1s gpu=67.5s val=10.4s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report = audit_train_log_perf.audit_train_log_perf(log_path)
            self.assertEqual(report["status"], "WARN")
            self.assertTrue(
                any(r.startswith("steady_gpu>60s(") for r in report["reasons"]),
                report["reasons"],
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    audit_train_log_perf.main([str(log_path), "--strict"]), 1
                )

    def test_saturated_long_epoch_cuda_over_60s_passes_without_false_positive(
        self,
    ) -> None:
        """Compiled AMP CUDA runs with >=75% util and <=300 ms/step skip >60s noise."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "healthy_800step" / "train.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=itgpt device=cuda gpu_name=NVIDIA_L4 amp=bf16 compile=true batch_size=4 steps_per_epoch=800 params=11280980",
                        "[ep 001/030] loss=2.70 val_loss=0.18 (396.0s data=4.8s gpu=385.0s val=6.2s)",
                        "[ep 002/030] loss=1.08 val_loss=0.15 (202.6s data=0.5s gpu=122.6s val=79.4s)",
                        "[perf-steady] ep=2 gpu_s=122.64 steps=800 ms_per_step=153.3 samples_per_s=26.1 gpu_util_pct=100 gpu_mem_pct=94 vram=14.05/22.03GiB(64%)",
                        "[ep 003/030] loss=0.86 val_loss=0.14 (138.8s data=0.9s gpu=134.3s val=3.5s)",
                        "[perf-steady] ep=3 gpu_s=134.33 steps=800 ms_per_step=167.9 samples_per_s=23.8 gpu_util_pct=87 gpu_mem_pct=88 vram=14.05/22.03GiB(64%)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report = audit_train_log_perf.audit_train_log_perf(
                log_path, auto_ratchet=False
            )
            self.assertEqual(report["status"], "PASS", report["reasons"])
            self.assertFalse(
                any(r.startswith("steady_gpu>") for r in report["reasons"])
            )

    def test_sub60_cuda_roofline_checks_warn_only_on_cuda(self) -> None:
        """Flag sub-60s CUDA fp32/uncompiled/low_gpu_util while ignoring CPU or clean CUDA."""
        with tempfile.TemporaryDirectory() as tmp:
            bad_cuda = pathlib.Path(tmp) / "sub60_bad" / "train.log"
            bad_cuda.parent.mkdir(parents=True, exist_ok=True)
            bad_cuda.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=selection device=cuda gpu_name=L4 amp=fp32 compile=false batch_size=8 steps_per_epoch=100 params=2000",
                        "[ep 001/003] tr_ce=1.4 val_loss=1.2 (40.0s data=0.1s gpu=35.0s val=4.9s)",
                        "[ep 002/003] tr_ce=1.2 val_loss=1.1 (26.0s data=0.1s gpu=22.0s val=3.9s)",
                        "[perf-steady] ep=2 gpu_s=22.00 steps=100 ms_per_step=220.0 samples_per_s=36.4 gpu_util_pct=28 gpu_mem_pct=15",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            bad_report = audit_train_log_perf.audit_train_log_perf(bad_cuda)
            self.assertEqual(bad_report["status"], "WARN")
            self.assertIn("cuda_fp32", bad_report["reasons"])
            self.assertIn("cuda_uncompiled", bad_report["reasons"])
            self.assertTrue(
                any(
                    r.startswith("low_gpu_util<50%(28%)") for r in bad_report["reasons"]
                ),
                bad_report["reasons"],
            )
            line = audit_train_log_perf.format_perf_audit_line(bad_report)
            self.assertIn("ms/step=220.0", line)
            self.assertIn("gpu_util=28%", line)

            good_cuda = pathlib.Path(tmp) / "sub60_good" / "train.log"
            good_cuda.parent.mkdir(parents=True, exist_ok=True)
            good_cuda.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=selection device=cuda gpu_name=L4 amp=bf16 compile=true batch_size=16 steps_per_epoch=100 params=2000",
                        "[ep 001/003] tr_ce=1.4 val_loss=1.2 (40.0s data=0.1s gpu=35.0s val=4.9s)",
                        "[ep 002/003] tr_ce=1.2 val_loss=1.1 (26.0s data=0.1s gpu=22.0s val=3.9s)",
                        "[perf-steady] ep=2 gpu_s=22.00 steps=100 ms_per_step=220.0 samples_per_s=72.7 gpu_util_pct=86 gpu_mem_pct=44",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                audit_train_log_perf.audit_train_log_perf(good_cuda)["status"], "PASS"
            )

            cpu_log = pathlib.Path(tmp) / "cpu_ok" / "train.log"
            cpu_log.parent.mkdir(parents=True, exist_ok=True)
            cpu_log.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=itgpt device=cpu gpu_name=cpu amp=fp32 compile=false batch_size=4 steps_per_epoch=50 params=2000",
                        "[ep 001/002] loss=1.4 val_loss=1.2 (25.0s data=0.1s gpu=22.0s val=2.9s)",
                        "[ep 002/002] loss=1.2 val_loss=1.1 (25.0s data=0.1s gpu=22.0s val=2.9s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                audit_train_log_perf.audit_train_log_perf(cpu_log)["status"], "PASS"
            )

    def test_dynamic_ratchet_catches_sub60_tick_up_and_allows_faster_runs(
        self,
    ) -> None:
        """Catch >20% sub-60s tick-up vs comparable floor while letting faster runs pass."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fast_log = root / "run_fast" / "train.log"
            regressed_log = root / "run_regressed" / "train.log"
            faster_log = root / "run_faster" / "train.log"
            other_gpu_log = root / "run_a100_big" / "train.log"
            for p in (fast_log, regressed_log, faster_log, other_gpu_log):
                p.parent.mkdir(parents=True, exist_ok=True)

            fast_log.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=itgpt device=cuda gpu_name=L4 amp=bf16 compile=true batch_size=8 steps_per_epoch=50 params=2000",
                        "[ep 001/002] loss=1.5 val_loss=1.3 (20.0s data=0.1s gpu=15.0s val=4.9s)",
                        "[ep 002/002] loss=1.2 val_loss=1.1 (14.0s data=0.1s gpu=10.0s val=3.9s)",
                        "[perf-steady] ep=2 gpu_s=10.00 steps=50 ms_per_step=200.0 samples_per_s=40.0 gpu_util_pct=85 gpu_mem_pct=40",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            regressed_log.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=itgpt device=cuda gpu_name=L4 amp=bf16 compile=true batch_size=8 steps_per_epoch=50 params=2200",
                        "[ep 001/002] loss=1.5 val_loss=1.3 (28.0s data=0.1s gpu=22.0s val=5.9s)",
                        "[ep 002/002] loss=1.2 val_loss=1.1 (23.0s data=0.1s gpu=18.0s val=4.9s)",
                        "[perf-steady] ep=2 gpu_s=18.00 steps=50 ms_per_step=360.0 samples_per_s=22.2222 gpu_util_pct=78 gpu_mem_pct=38",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            faster_log.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=itgpt device=cuda gpu_name=L4 amp=bf16 compile=true batch_size=8 steps_per_epoch=50 params=2000",
                        "[ep 001/002] loss=1.5 val_loss=1.3 (16.0s data=0.1s gpu=12.0s val=3.9s)",
                        "[ep 002/002] loss=1.2 val_loss=1.1 (11.5s data=0.1s gpu=8.0s val=3.4s)",
                        "[perf-steady] ep=2 gpu_s=8.00 steps=50 ms_per_step=160.0 samples_per_s=50.0 gpu_util_pct=90 gpu_mem_pct=45",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # Incomparable fast A100/tiny sibling should NOT create false floor against L4
            other_gpu_log.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=itgpt device=cuda gpu_name=A100 amp=bf16 compile=true batch_size=32 steps_per_epoch=50 params=200",
                        "[ep 001/002] loss=1.5 val_loss=1.3 (5.0s data=0.1s gpu=3.0s val=1.9s)",
                        "[ep 002/002] loss=1.2 val_loss=1.1 (5.0s data=0.1s gpu=3.0s val=1.9s)",
                        "[perf-steady] ep=2 gpu_s=3.00 steps=50 ms_per_step=60.0 samples_per_s=533.3 gpu_util_pct=95 gpu_mem_pct=60",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # New faster floor beats run_fast cleanly and updates the best floor to 8.0s
            fast_only_dir = root / "isolated_pair"
            fast_only_dir.mkdir()
            sub_fast = fast_only_dir / "run_fast" / "train.log"
            sub_faster = fast_only_dir / "run_faster" / "train.log"
            sub_fast.parent.mkdir()
            sub_faster.parent.mkdir()
            sub_fast.write_text(fast_log.read_text(encoding="utf-8"), encoding="utf-8")
            sub_faster.write_text(
                faster_log.read_text(encoding="utf-8"), encoding="utf-8"
            )

            faster_rep = audit_train_log_perf.audit_train_log_perf(sub_faster)
            self.assertEqual(faster_rep["status"], "PASS")
            self.assertEqual(faster_rep["ratchet_best_run"], "run_fast")
            self.assertAlmostEqual(float(faster_rep["ratchet_ratio"]), 0.80, places=2)
            self.assertIn(
                "vs_best=0.80x(run_fast)",
                audit_train_log_perf.format_perf_audit_line(faster_rep),
            )

            # Sub-60s tick-up (18s vs 10s fast floor when only run_fast exists alongside) fails --strict
            reg_dir = root / "isolated_reg"
            reg_dir.mkdir()
            (reg_dir / "run_fast").mkdir()
            (reg_dir / "run_regressed").mkdir()
            (reg_dir / "run_a100_big").mkdir()
            (reg_dir / "run_fast" / "train.log").write_text(
                fast_log.read_text(encoding="utf-8"), encoding="utf-8"
            )
            r_log = reg_dir / "run_regressed" / "train.log"
            r_log.write_text(
                regressed_log.read_text(encoding="utf-8"), encoding="utf-8"
            )
            (reg_dir / "run_a100_big" / "train.log").write_text(
                other_gpu_log.read_text(encoding="utf-8"), encoding="utf-8"
            )

            reg_rep = audit_train_log_perf.audit_train_log_perf(r_log)
            self.assertEqual(reg_rep["status"], "WARN")
            self.assertEqual(reg_rep["ratchet_best_run"], "run_fast")
            self.assertIn("perf_regression(+80%_vs_run_fast)", reg_rep["reasons"])
            self.assertIn(
                "vs_best=1.80x(run_fast)",
                audit_train_log_perf.format_perf_audit_line(reg_rep),
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(audit_train_log_perf.main([str(r_log), "--strict"]), 1)

    def test_explicit_baseline_works_on_legacy_logs(self) -> None:
        """Explicit --baseline catches regressions even without [perf-meta] lines."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base_log = root / "legacy_fast" / "train.log"
            slow_log = root / "legacy_slow" / "train.log"
            base_log.parent.mkdir(parents=True, exist_ok=True)
            slow_log.parent.mkdir(parents=True, exist_ok=True)
            base_log.write_text(
                "[ep 001/002] loss=1.4 (15.0s data=0.1s gpu=12.0s val=2.9s)\n"
                "[ep 002/002] loss=1.1 (13.0s data=0.1s gpu=10.0s val=2.9s)\n",
                encoding="utf-8",
            )
            slow_log.write_text(
                "[ep 001/002] loss=1.4 (22.0s data=0.1s gpu=18.0s val=3.9s)\n"
                "[ep 002/002] loss=1.1 (20.0s data=0.1s gpu=16.0s val=3.9s)\n",
                encoding="utf-8",
            )
            rep = audit_train_log_perf.audit_train_log_perf(
                slow_log, baseline_log_path=base_log
            )
            self.assertEqual(rep["status"], "WARN")
            self.assertIn("perf_regression(+60%_vs_legacy_fast)", rep["reasons"])

    def test_ratchet_headroom_fields_and_summary_on_pass_runs(self) -> None:
        """PASS runs expose ratchet_target_s and util_gap_pct headroom for GPU and TPU."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            r1 = root / "gpu_96s" / "train.log"
            r2 = root / "gpu_48s" / "train.log"
            tpu = root / "tpu_90s" / "train.log"
            for p in (r1, r2, tpu):
                p.parent.mkdir(parents=True, exist_ok=True)

            r1.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=selection device=cuda gpu_name=NVIDIA_L4 amp=bf16 compile=true batch_size=16 steps_per_epoch=100 params=2000",
                        "[ep 001/003] loss=1.5 val_loss=1.3 (110.0s data=0.1s gpu=100.0s val=9.9s)",
                        "[ep 002/003] loss=1.2 val_loss=1.1 (98.0s data=0.1s gpu=96.0s val=1.9s)",
                        "[perf-steady] ep=2 gpu_s=96.00 steps=100 ms_per_step=960.0 samples_per_s=16.7 gpu_util_pct=84 gpu_mem_pct=40",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            r2.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=selection device=cuda gpu_name=NVIDIA_L4 amp=bf16 compile=true batch_size=16 steps_per_epoch=100 params=2000",
                        "[ep 001/003] loss=1.5 val_loss=1.3 (60.0s data=0.1s gpu=55.0s val=4.9s)",
                        "[ep 002/003] loss=1.2 val_loss=1.1 (50.0s data=0.1s gpu=48.0s val=1.9s)",
                        "[perf-steady] ep=2 gpu_s=48.00 steps=100 ms_per_step=480.0 samples_per_s=33.3 gpu_util_pct=86 gpu_mem_pct=44",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            tpu.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=selection device=tpu gpu_name=tpu amp=bf16 compile=true batch_size=16 steps_per_epoch=100 params=2000",
                        "[ep 001/003] loss=1.5 val_loss=1.3 (130.0s data=0.1s gpu=120.0s val=9.9s)",
                        "[ep 002/003] loss=1.2 val_loss=1.1 (92.0s data=0.1s gpu=90.0s val=1.9s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            rep_gpu = audit_train_log_perf.audit_train_log_perf(r2)
            self.assertEqual(rep_gpu["status"], "PASS")
            self.assertEqual(rep_gpu["roofline_floor_s"], 25.0)
            self.assertAlmostEqual(float(rep_gpu["ratchet_target_s"]), 40.8, places=1)
            self.assertAlmostEqual(float(rep_gpu["ratchet_headroom_s"]), 23.0, places=1)
            self.assertAlmostEqual(float(rep_gpu["util_target_pct"]), 89.0, places=1)
            self.assertAlmostEqual(float(rep_gpu["util_gap_pct"]), 9.0, places=1)
            gpu_line = audit_train_log_perf.format_perf_audit_line(rep_gpu)
            self.assertIn("ratchet<=40.8s(floor=25s,+23.0s)", gpu_line)
            self.assertIn("util_gap=9.0%<95%", gpu_line)

            rep_tpu = audit_train_log_perf.audit_train_log_perf(tpu)
            self.assertEqual(rep_tpu["status"], "PASS")
            self.assertEqual(rep_tpu["roofline_floor_s"], 45.0)
            self.assertAlmostEqual(float(rep_tpu["ratchet_target_s"]), 76.5, places=1)
            self.assertAlmostEqual(float(rep_tpu["ratchet_headroom_s"]), 45.0, places=1)
            self.assertIsNone(rep_tpu["util_gap_pct"])
            tpu_line = audit_train_log_perf.format_perf_audit_line(rep_tpu)
            self.assertIn("ratchet<=76.5s(floor=45s,+45.0s)", tpu_line)

    def test_slow_aux_warmup_and_projected_warmup_warn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            slow_miss = root / "slow_miss.log"
            slow_miss.write_text(
                "[selection_aux] warmed 2243/2243 songs (4269.5s)\n"
                "[selection_aux] cache MISS (key=b04275acdd54, charts=8182, "
                "steps=3490861, core_saved=True, pooled_saved=True, 4794.81s)\n",
                encoding="utf-8",
            )
            rep_miss = audit_train_log_perf.audit_train_log_perf(
                slow_miss, auto_ratchet=False
            )
            self.assertEqual(rep_miss["status"], "WARN")
            self.assertAlmostEqual(float(rep_miss["aux_warmup_s"]), 4794.81, places=2)
            self.assertTrue(
                any(r.startswith("aux_warmup>600s") for r in rep_miss["reasons"])
            )
            self.assertIn(
                "aux_warmup=4794.8s",
                audit_train_log_perf.format_perf_audit_line(rep_miss),
            )

            slow_proj = root / "slow_proj.log"
            slow_proj.write_text(
                "[selection_aux] warmed 149/2243 songs (244.6s)\n",
                encoding="utf-8",
            )
            rep_proj = audit_train_log_perf.audit_train_log_perf(
                slow_proj, auto_ratchet=False
            )
            self.assertEqual(rep_proj["status"], "WARN")
            self.assertTrue(
                any(
                    r.startswith("aux_warmup_projected>900s")
                    for r in rep_proj["reasons"]
                )
            )

            fast_l4 = root / "fast_l4.log"
            fast_l4.write_text(
                "[selection_aux] warmed 2243/2243 songs (163.9s)\n"
                "[selection_aux] cache MISS (key=b04275acdd54, charts=8182, "
                "steps=3490861, core_saved=True, pooled_saved=True, 207.52s)\n",
                encoding="utf-8",
            )
            rep_fast = audit_train_log_perf.audit_train_log_perf(
                fast_l4, auto_ratchet=False
            )
            self.assertEqual(rep_fast["status"], "PASS")

            # Multi-block log: fast block-1 MISS must not mask slow block-2 warmup.
            multi = root / "multi_block.log"
            multi.write_text(
                "[selection_aux] cache MISS (key=val, charts=228, 15.00s)\n"
                "[selection_aux] warmed 149/2243 songs (244.6s)\n",
                encoding="utf-8",
            )
            rep_multi = audit_train_log_perf.audit_train_log_perf(
                multi, auto_ratchet=False
            )
            self.assertEqual(rep_multi["status"], "WARN")
            self.assertTrue(
                any(
                    r.startswith("aux_warmup_projected>900s")
                    for r in rep_multi["reasons"]
                )
            )

            # Done==total without cache MISS (disk cache disabled) still warns >600s.
            no_disk = root / "no_disk.log"
            no_disk.write_text(
                "[selection_aux] warmed 2243/2243 songs (4269.5s)\n",
                encoding="utf-8",
            )
            rep_no_disk = audit_train_log_perf.audit_train_log_perf(
                no_disk, auto_ratchet=False
            )
            self.assertEqual(rep_no_disk["status"], "WARN")
            self.assertTrue(
                any(r.startswith("aux_warmup>600s") for r in rep_no_disk["reasons"])
            )

    def test_tpu_saturated_long_epoch_passes_while_real_remat_cliff_warns(self) -> None:
        """Compiled bf16 800-step TPU <=300ms/step passes; real remat >300ms/step warns."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ok_log = root / "tpu_800_ok" / "train.log"
            remat_log = root / "tpu_180_remat" / "train.log"
            ok_log.parent.mkdir(parents=True, exist_ok=True)
            remat_log.parent.mkdir(parents=True, exist_ok=True)

            ok_log.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=selection device=tpu gpu_name=tpu amp=bf16 compile=true batch_size=16 steps_per_epoch=800 params=15125286",
                        "[ep 001/003] tr_ce=1.8 val_loss=1.2 (320.0s data=0.3s gpu=300.0s val=19.7s)",
                        "[ep 002/003] tr_ce=1.4 val_loss=1.0 (196.0s data=0.3s gpu=183.0s val=12.7s)",
                        "[perf-steady] ep=2 gpu_s=183.00 steps=800 ms_per_step=228.8 samples_per_s=69.9 gpu_util_pct=na gpu_mem_pct=na",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            remat_log.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=selection device=tpu gpu_name=tpu amp=bf16 compile=true batch_size=24 steps_per_epoch=180 params=15125286",
                        "[ep 001/003] tr_ce=1.8 val_loss=1.2 (220.0s data=0.3s gpu=200.0s val=19.7s)",
                        "[ep 002/003] tr_ce=1.4 val_loss=1.0 (126.0s data=0.3s gpu=118.7s val=7.0s)",
                        "[perf-steady] ep=2 gpu_s=118.70 steps=180 ms_per_step=659.4 samples_per_s=36.4 gpu_util_pct=na gpu_mem_pct=na",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep_ok = audit_train_log_perf.audit_train_log_perf(
                ok_log, auto_ratchet=False
            )
            self.assertEqual(rep_ok["status"], "PASS", rep_ok)

            rep_remat = audit_train_log_perf.audit_train_log_perf(
                remat_log, auto_ratchet=False
            )
            self.assertEqual(rep_remat["status"], "WARN", rep_remat)
            self.assertTrue(
                any(r.startswith("steady_gpu>110s") for r in rep_remat["reasons"]),
                rep_remat["reasons"],
            )

            # Healthy Ep 2 followed by Ep 3-6 degradation (>300ms/step median)
            # must NOT be masked by Ep 2's [perf-steady] ms_per_step.
            degraded_log = root / "tpu_800_degraded" / "train.log"
            degraded_log.parent.mkdir(parents=True, exist_ok=True)
            degraded_log.write_text(
                "\n".join(
                    [
                        "[perf-meta] stage=selection device=tpu gpu_name=tpu amp=bf16 compile=true batch_size=16 steps_per_epoch=800 params=15125286",
                        "[ep 001/006] tr_ce=1.8 val_loss=1.2 (320.0s data=0.3s gpu=300.0s val=19.7s)",
                        "[ep 002/006] tr_ce=1.4 val_loss=1.0 (196.0s data=0.3s gpu=183.0s val=12.7s)",
                        "[perf-steady] ep=2 gpu_s=183.00 steps=800 ms_per_step=228.8 samples_per_s=69.9 gpu_util_pct=na gpu_mem_pct=na",
                        "[ep 003/006] tr_ce=1.3 val_loss=0.9 (345.0s data=0.3s gpu=340.0s val=4.7s)",
                        "[ep 004/006] tr_ce=1.2 val_loss=0.9 (345.0s data=0.3s gpu=340.0s val=4.7s)",
                        "[ep 005/006] tr_ce=1.1 val_loss=0.8 (345.0s data=0.3s gpu=340.0s val=4.7s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep_deg = audit_train_log_perf.audit_train_log_perf(
                degraded_log, auto_ratchet=False
            )
            self.assertEqual(rep_deg["status"], "WARN", rep_deg)
            self.assertTrue(
                any(r.startswith("steady_gpu>110s") for r in rep_deg["reasons"]),
                rep_deg["reasons"],
            )

            # Disk-cache-disabled slow-start followed by fast completion (<=600s)
            # resets aux_warmup_projected_s on done>=total and passes cleanly.
            recovered_log = root / "no_disk_recovered.log"
            recovered_log.write_text(
                "[selection_aux] warmed 100/2243 songs (180.0s)\n"
                "[selection_aux] warmed 2243/2243 songs (450.0s)\n",
                encoding="utf-8",
            )
            rep_rec = audit_train_log_perf.audit_train_log_perf(
                recovered_log, auto_ratchet=False
            )
            self.assertEqual(rep_rec["status"], "PASS", rep_rec)

    def test_audit_train_log_perf_edge_cases_and_json_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(FileNotFoundError):
                audit_train_log_perf.audit_train_log_perf(root / "missing.log")

            # Parsing edge cases.
            self.assertEqual(
                audit_train_log_perf._parse_kv_tokens("noeq a=1"), {"a": "1"}
            )
            self.assertIsNone(audit_train_log_perf._parse_optional_float("bad"))
            self.assertIsNone(audit_train_log_perf._parse_optional_int("bad"))
            self.assertAlmostEqual(
                audit_train_log_perf._compute_ms_per_sample(
                    med_gpu_s=10.0,
                    ms_per_step=100.0,
                    samples_per_s=None,
                    batch_size=10,
                    steps_per_epoch=None,
                )
                or 0.0,
                10.0,
            )

            # Ep2 compile settle + gpu_spike + >6 val_gt_gpu & data_stall + first_slot_f1_val + explicit baseline edge cases + --json.
            many_log = root / "many" / "train.log"
            many_log.parent.mkdir(parents=True)
            lines = [
                "[perf-meta] stage=itgpt device=cuda gpu_name=L4 amp=bf16 compile=true batch_size=8 steps_per_epoch=10 params=1000",
                "[ep 001/012] loss=2.0 val_loss=1.5 (800.0s data=1.0s gpu=601.0s val=198.0s)",
                "[ep 002/012] loss=1.5 val_loss=1.2 val_slot_f1=0.5(0.5) (265.0s data=50.0s gpu=65.0s val=190.0s)",
                "[ep 003/012] loss=1.4 val_loss=1.1 val_slot_f1=0.6(0.6) (60.0s data=20.0s gpu=10.0s val=30.0s)",
                "[ep 004/012] loss=1.3 val_loss=1.0 (60.0s data=20.0s gpu=10.0s val=30.0s)",
                "[ep 005/012] loss=1.2 val_loss=0.9 (60.0s data=20.0s gpu=10.0s val=30.0s)",
                "[ep 006/012] loss=1.1 val_loss=0.9 (60.0s data=20.0s gpu=10.0s val=30.0s)",
                "[ep 007/012] loss=1.0 val_loss=0.9 (60.0s data=20.0s gpu=10.0s val=30.0s)",
                "[ep 008/012] loss=0.9 val_loss=0.9 (60.0s data=20.0s gpu=10.0s val=30.0s)",
                "[ep 009/012] loss=0.9 val_loss=0.9 (60.0s data=20.0s gpu=10.0s val=30.0s)",
                "[ep 010/012] loss=0.9 val_loss=0.9 val_slot_f1=0.7(0.7) (60.0s data=0.0s gpu=50.0s val=10.0s)",
            ]
            many_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = audit_train_log_perf.main(
                    [str(many_log), "--json", "--baseline", str(many_log)]
                )
            self.assertEqual(rc, 0)
            rep = audit_train_log_perf.audit_train_log_perf(
                many_log, baseline_log_path=root / "missing_base.log"
            )
            self.assertTrue(any(r.startswith("ep1_val>") for r in rep["reasons"]))
            self.assertTrue(any(r.startswith("ep1_gpu>") for r in rep["reasons"]))
            self.assertTrue(
                any(r.startswith("first_slot_f1_val>") for r in rep["reasons"])
            )
            self.assertTrue(any(",..." in r for r in rep["reasons"]))
            self.assertTrue(any(r.startswith("gpu_spike(") for r in rep["reasons"]))

            # Baseline with zero steady epochs and sibling scan edge cases.
            empty_base = root / "empty_base" / "train.log"
            empty_base.parent.mkdir(parents=True)
            empty_base.write_text("", encoding="utf-8")
            self.assertIsNone(
                audit_train_log_perf.audit_train_log_perf(
                    many_log, baseline_log_path=empty_base
                )["ratchet_best_run"]
            )
            # Comparable sibling dir with non-steady, tiny gpu_s, missing ms_per_sample, and 10x params.
            sib_root = root / "sibs"
            for name, body in (
                (
                    "s_nosteady",
                    "[perf-meta] stage=itgpt device=cuda gpu_name=L4 batch_size=8 steps_per_epoch=10 params=1000\n[ep 001/002] (5.0s data=0.1s gpu=4.0s val=0.9s)\n",
                ),
                (
                    "s_tiny",
                    "[perf-meta] stage=itgpt device=cuda gpu_name=L4 batch_size=8 steps_per_epoch=10 params=1000\n[ep 002/002] (2.0s data=0.1s gpu=1.0s val=0.9s)\n",
                ),
                (
                    "s_noms",
                    "[perf-meta] stage=itgpt device=cuda gpu_name=L4 params=1000\n[ep 002/002] (12.0s data=0.1s gpu=10.0s val=1.9s)\n",
                ),
                (
                    "s_ok1",
                    "[perf-meta] stage=itgpt device=cuda gpu_name=L4 batch_size=8 steps_per_epoch=10 params=1000\n[ep 002/002] (12.0s data=0.1s gpu=10.0s val=1.9s)\n",
                ),
                (
                    "s_ok2",
                    "[perf-meta] stage=itgpt device=cuda gpu_name=L4 batch_size=8 steps_per_epoch=10 params=1000\n[ep 002/002] (22.0s data=0.1s gpu=20.0s val=1.9s)\n",
                ),
            ):
                p = sib_root / name / "train.log"
                p.parent.mkdir(parents=True)
                p.write_text(body, encoding="utf-8")
            self.assertEqual(
                audit_train_log_perf.audit_train_log_perf(
                    many_log, compare_dir=sib_root
                )["ratchet_best_run"],
                "s_ok1",
            )
            self.assertIsNone(
                audit_train_log_perf.audit_train_log_perf(
                    many_log, compare_dir=root / "no_sib_dir"
                )["ratchet_best_run"]
            )
            # Explicit baseline with ms_per_sample triggers ms_per_sample ratio path.
            fast_ms_base = root / "fast_ms" / "train.log"
            fast_ms_base.parent.mkdir()
            fast_ms_base.write_text(
                "[perf-meta] stage=itgpt device=cuda gpu_name=L4 batch_size=8 steps_per_epoch=10 params=1000\n"
                "[ep 002/002] (12.0s data=0.1s gpu=10.0s val=1.9s)\n",
                encoding="utf-8",
            )
            self.assertIsNotNone(
                audit_train_log_perf.audit_train_log_perf(
                    many_log, baseline_log_path=fast_ms_base
                )["ratchet_ratio"]
            )
            # Sibling with 10x params skipped & OSError while reading sibling skipped.
            big_sib = sib_root / "s_big" / "train.log"
            big_sib.parent.mkdir()
            big_sib.write_text(
                "[perf-meta] stage=itgpt device=cuda gpu_name=L4 batch_size=8 steps_per_epoch=10 params=999999\n"
                "[ep 002/002] (12.0s data=0.1s gpu=10.0s val=1.9s)\n",
                encoding="utf-8",
            )
            real_audit = audit_train_log_perf.audit_train_log_perf

            def _flaky_audit(lp: pathlib.Path, **kw: object) -> dict[str, object]:
                if lp.parent.name == "s_tiny":
                    raise OSError("unreadable")
                return real_audit(lp, **kw)  # type: ignore[arg-type]

            with mock.patch.object(
                audit_train_log_perf,
                "audit_train_log_perf",
                side_effect=_flaky_audit,
                autospec=True,
            ):
                self.assertEqual(
                    real_audit(many_log, compare_dir=sib_root)["ratchet_best_run"],
                    "s_ok1",
                )
            # Aux warmup progress with done < 50 (no projection) & ep2 val_s > gpu_s with recovery.
            aux_log = root / "aux_short" / "train.log"
            aux_log.parent.mkdir()
            aux_log.write_text(
                "[selection_aux] warmed 10/100 songs (200.0s)\n"
                "[ep 002/003] loss=1.0 val_slot_f1=0.1 (10.0s data=0.1s gpu=5.0s val=4.9s)\n"
                "[ep 003/003] loss=0.9 val_slot_f1=0.2 (0.0s data=0.1s gpu=5.0s val=0.5s)\n",
                encoding="utf-8",
            )
            aux_rep = real_audit(aux_log, auto_ratchet=False)
            self.assertEqual(aux_rep["steady_epochs"], 2)

    def test_live_logs_dir_fallback_ratchet_and_ms_per_step_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = pathlib.Path(tmpdir)
            colab_sib = repo / "experiments" / "colab" / "fast_sib" / "train.log"
            colab_sib.parent.mkdir(parents=True)
            colab_sib.write_text(
                "[perf-meta] stage=itgpt device=cuda gpu_name=Tesla_T4 amp=fp16 compile=true batch_size=4 steps_per_epoch=800 params=15000000\n"
                "[ep 002/030] loss=1.0 val_loss=0.1 (210.0s data=0.5s gpu=200.0s val=9.5s)\n"
                "[perf-steady] ep=2 gpu_s=200.0 steps=800 ms_per_step=250.0 samples_per_s=16.0 gpu_util_pct=100\n",
                encoding="utf-8",
            )
            live_log = repo / "logs" / "slow_run_colab.log"
            live_log.parent.mkdir(parents=True)
            live_log.write_text(
                "[perf-meta] stage=itgpt device=cuda gpu_name=Tesla_T4 amp=fp16 compile=true batch_size=2 steps_per_epoch=800 params=14000000\n"
                "[ep 002/030] loss=1.0 val_loss=0.1 (305.0s data=0.5s gpu=294.4s val=10.1s)\n"
                "[perf-steady] ep=2 gpu_s=294.4 steps=800 ms_per_step=368.0 samples_per_s=5.4 gpu_util_pct=100\n",
                encoding="utf-8",
            )
            rep = audit_train_log_perf.audit_train_log_perf(live_log)
            self.assertEqual(rep["status"], "WARN")
            self.assertEqual(rep["ratchet_best_run"], "fast_sib")
            self.assertTrue(
                any(r.startswith("ms_per_step>300ms(") for r in rep["reasons"]),
                msg=f"Expected ms_per_step>300ms reason, got {rep['reasons']}",
            )
            self.assertTrue(
                any(r.startswith("perf_regression(") for r in rep["reasons"]),
                msg=f"Expected perf_regression reason from experiments/colab fallback, got {rep['reasons']}",
            )
            # Explicit empty compare_dir must suppress the experiments/colab fallback.
            empty_cmp = repo / "empty_cmp"
            empty_cmp.mkdir()
            rep_no_fb = audit_train_log_perf.audit_train_log_perf(
                live_log, compare_dir=empty_cmp
            )
            self.assertIsNone(rep_no_fb["ratchet_best_run"])

        # Isolated logs/ with no experiments/colab directory skips fallback cleanly.
        with tempfile.TemporaryDirectory() as solo_tmp:
            solo_log = pathlib.Path(solo_tmp) / "logs" / "solo_colab.log"
            solo_log.parent.mkdir(parents=True)
            solo_log.write_text(
                "[perf-meta] stage=itgpt device=cuda gpu_name=Tesla_T4 amp=fp16 compile=true batch_size=4 steps_per_epoch=800 params=15000000\n"
                "[ep 002/030] loss=1.0 val_loss=0.1 (210.0s data=0.5s gpu=200.0s val=9.5s)\n"
                "[perf-steady] ep=2 gpu_s=200.0 steps=800 ms_per_step=250.0 samples_per_s=16.0 gpu_util_pct=100\n",
                encoding="utf-8",
            )
            solo_rep = audit_train_log_perf.audit_train_log_perf(solo_log)
            self.assertIsNone(solo_rep["ratchet_best_run"])

    def test_overtrain_live_post_run_and_healthy_no_false_positives(self) -> None:
        """Catch live divergence and post-run tail waste; pass healthy cosine/EMA runs."""
        # Empty / metric-free logs return detected=False.
        self.assertFalse(audit_train_log_perf.detect_overtrain_in_text("")["detected"])
        self.assertFalse(
            audit_train_log_perf.detect_overtrain_in_text(
                "[ep 001/010] lr=1e-4 (10.0s data=0.1s gpu=9.0s val=0.9s)\n"
            )["detected"]
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)

            # (i) Live divergence: ep 6 -> ep 11 (+7.1% rel, +0.0264 abs, gap=5).
            live_log = root / "s2a_live" / "train.log"
            live_log.parent.mkdir(parents=True)
            live_vals = [
                0.4900,
                0.4112,
                0.3917,
                0.3823,
                0.3744,
                0.3737,
                0.3767,
                0.3828,
                0.3893,
                0.3948,
                0.4001,
            ]
            live_log.write_text(
                "\n".join(
                    f"[ep {i:03d}/020] tr_ce=0.30 val_nll={v:.4f} (10.0s data=0.1s gpu=9.0s val=0.9s)"
                    for i, v in enumerate(live_vals, start=1)
                )
                + "\n",
                encoding="utf-8",
            )
            rep_live = audit_train_log_perf.audit_train_log_perf(
                live_log, auto_ratchet=False
            )
            self.assertEqual(rep_live["status"], "WARN")
            self.assertTrue(rep_live["overtrain_detected"])
            self.assertEqual(rep_live["overtrain_mode"], "live")
            self.assertEqual(rep_live["overtrain_metric"], "val_nll")
            self.assertEqual(rep_live["overtrain_best_epoch"], 6)
            self.assertEqual(rep_live["overtrain_latest_epoch"], 11)
            self.assertIn("[OVERTRAIN-WARN]", str(rep_live["overtrain_message"]))
            self.assertTrue(
                any(r.startswith("overtrain_tail(live:") for r in rep_live["reasons"])
            )
            formatted_live = audit_train_log_perf.format_perf_audit_line(rep_live)
            self.assertIn("[OVERTRAIN-WARN]", formatted_live)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    audit_train_log_perf.main([str(live_log), "--strict"]), 1
                )

            # (ii) Post-run tail waste (Stage-2A best@6/20 0.3737 -> 0.4717).
            post_log = root / "s2a_post" / "train.log"
            post_log.parent.mkdir(parents=True)
            post_vals = live_vals + [
                0.4116,
                0.4218,
                0.4363,
                0.4438,
                0.4513,
                0.4592,
                0.4647,
                0.4705,
                0.4717,
            ]
            post_log.write_text(
                "\n".join(
                    f"[ep {i:03d}/020] tr_ce=0.20 val_nll={v:.4f} (10.0s data=0.1s gpu=9.0s val=0.9s)"
                    for i, v in enumerate(post_vals, start=1)
                )
                + "\n[stage2a DONE] best_ep=6\n",
                encoding="utf-8",
            )
            rep_post = audit_train_log_perf.audit_train_log_perf(
                post_log, auto_ratchet=False
            )
            self.assertEqual(rep_post["status"], "WARN")
            self.assertEqual(rep_post["overtrain_mode"], "post_run")
            self.assertIn("tail=70%", str(rep_post["overtrain_message"]))

            # Post-run-only trigger: rel +2.49% (< 3% live threshold) & abs +0.0093 (>= 0.008).
            post_only_vals = [0.40] * 5 + [0.3737] + [0.3830] * 14
            post_only_text = "\n".join(
                f"[ep {i:03d}/020] val_nll={v:.4f}"
                for i, v in enumerate(post_only_vals, start=1)
            )
            po = audit_train_log_perf.detect_overtrain_in_text(post_only_text)
            self.assertTrue(po["detected"])
            self.assertEqual(po["mode"], "post_run")

            # Healthy cosine run best@28/30 (0.7769 -> 0.7774) MUST PASS.
            cosine_lines = [
                f"[ep {i:03d}/030] tr_ce=0.90 val_loss={0.95 - 0.006 * i:.4f} (10.0s data=0.1s gpu=9.0s val=0.9s)"
                for i in range(1, 28)
            ] + [
                "[ep 028/030] tr_ce=0.80 val_loss=0.7769 (10.0s data=0.1s gpu=9.0s val=0.9s)",
                "[ep 029/030] tr_ce=0.80 val_loss=0.7772 (10.0s data=0.1s gpu=9.0s val=0.9s)",
                "[ep 030/030] tr_ce=0.80 val_loss=0.7774 (10.0s data=0.1s gpu=9.0s val=0.9s)",
            ]
            cosine_log = root / "healthy_cos" / "train.log"
            cosine_log.parent.mkdir(parents=True)
            cosine_log.write_text("\n".join(cosine_lines) + "\n", encoding="utf-8")
            rep_cos = audit_train_log_perf.audit_train_log_perf(
                cosine_log, auto_ratchet=False
            )
            self.assertEqual(rep_cos["status"], "PASS", rep_cos["reasons"])
            self.assertFalse(rep_cos["overtrain_detected"])

            # Healthy best@20/20 MUST PASS.
            mono_text = "\n".join(
                f"[ep {i:03d}/020] val_loss={1.0 - 0.01 * i:.4f}" for i in range(1, 21)
            )
            self.assertFalse(
                audit_train_log_perf.detect_overtrain_in_text(mono_text)["detected"]
            )

            # Prefers ema_val_loss over raw val_loss so noisy raw spikes do not false-positive.
            ema_lines = [
                "[ep 001/020] val_loss=0.9000",
                "[ep 002/020] val_loss=0.6000",
            ] + [
                f"[ep {i:03d}/020] val_loss=0.8500 ema_val_loss={0.80 - 0.005 * i:.4f}"
                for i in range(4, 21, 2)
            ]
            ema_rep = audit_train_log_perf.detect_overtrain_in_text(
                "\n".join(ema_lines)
            )
            self.assertFalse(ema_rep["detected"])
            self.assertEqual(ema_rep["metric"], "ema_val_loss")

            # Concatenated multi-run MetaStacker log resets segment cleanly.
            concat_text = "\n".join(
                [
                    "  epoch  1/20: OOF NLL=0.300000",
                    "  epoch 12/20: OOF NLL=0.500000",
                    "  epoch 20/20: OOF NLL=0.550000",
                    "Saved meta-stacker checkpoint to x.pt",
                    "  epoch  1/24: OOF NLL=0.728000",
                    "  epoch 12/24: OOF NLL=0.726400",
                    "  epoch 24/24: OOF NLL=0.726600",
                ]
            )
            concat_rep = audit_train_log_perf.detect_overtrain_in_text(concat_text)
            self.assertFalse(concat_rep["detected"])
            self.assertEqual(concat_rep["metric"], "OOF NLL")
            self.assertEqual(concat_rep["best_epoch"], 12)

            # Noisy mid-schedule dip/spike (not strictly monotonically rising)
            # must NOT trigger live [OVERTRAIN-WARN] even when +7.1% above best.
            noisy_vals = [
                0.4900,
                0.4112,
                0.3917,
                0.3823,
                0.3744,
                0.3737,
                0.3900,
                0.3850,
                0.3920,
                0.3950,
                0.4001,
            ]
            noisy_text = "\n".join(
                f"[ep {i:03d}/030] val_loss={v:.4f}"
                for i, v in enumerate(noisy_vals, start=1)
            )
            noisy_rep = audit_train_log_perf.detect_overtrain_in_text(noisy_text)
            self.assertFalse(noisy_rep["detected"])
            self.assertEqual(noisy_rep["consec_rising"], 3)

            # Primary metric (ema_acc / val_slot_f1 / kind / KindAcc) improving in tail exempts WARN.
            prim_live_text = "\n".join(
                f"[ep {i:03d}/020] val_nll={v:.4f} kind={0.80 + 0.01 * i:.4f}"
                for i, v in enumerate(live_vals, start=1)
            )
            self.assertFalse(
                audit_train_log_perf.detect_overtrain_in_text(prim_live_text)[
                    "detected"
                ]
            )
            prim_post_text = "\n".join(
                f"[ep {i:03d}/020] val_nll={v:.4f} kind={0.80 + 0.01 * i:.4f}"
                for i, v in enumerate(post_vals, start=1)
            )
            self.assertFalse(
                audit_train_log_perf.detect_overtrain_in_text(prim_post_text)[
                    "detected"
                ]
            )
            # Primary metric peaking at best_ep (ep 6) MUST still trigger live [OVERTRAIN-WARN] at ep 11.
            prim_same_ep_text = "\n".join(
                f"[ep {i:03d}/020] val_nll={v:.4f} kind={0.8683 if i == 6 else 0.8600 - 0.001 * abs(i - 6):.4f}"
                for i, v in enumerate(live_vals, start=1)
            )
            prim_same_ep_rep = audit_train_log_perf.detect_overtrain_in_text(
                prim_same_ep_text
            )
            self.assertTrue(prim_same_ep_rep["detected"])
            self.assertEqual(prim_same_ep_rep["mode"], "live")

            # Primary metric peaking at best_ep + 1 (ep 7) exempts live [OVERTRAIN-WARN] at ep 11.
            prim_next_ep_text = "\n".join(
                f"[ep {i:03d}/020] val_nll={v:.4f} kind={0.8690 if i == 7 else 0.8600 - 0.001 * abs(i - 7):.4f}"
                for i, v in enumerate(live_vals, start=1)
            )
            self.assertFalse(
                audit_train_log_perf.detect_overtrain_in_text(prim_next_ep_text)[
                    "detected"
                ]
            )

            # Primary metric peaking early (before tail) still triggers WARN.
            prim_early_text = "\n".join(
                f"[ep {i:03d}/020] val_nll={v:.4f} kind={0.88 if i == 5 else 0.85 - 0.001 * i:.4f}"
                for i, v in enumerate(post_vals, start=1)
            )
            self.assertTrue(
                audit_train_log_perf.detect_overtrain_in_text(prim_early_text)[
                    "detected"
                ]
            )

            # Non-empty completion-marker-triggered post-run detection with last_ep < total_ep.
            early_done_text = "\n".join(
                [f"[ep {i:03d}/020] val_nll=0.3737" for i in range(1, 7)]
                + [f"[ep {i:03d}/020] val_nll=0.3830" for i in range(7, 15)]
                + ["[stage2a DONE] best_ep=6"]
            )
            early_done_rep = audit_train_log_perf.detect_overtrain_in_text(
                early_done_text
            )
            self.assertTrue(early_done_rep["detected"])
            self.assertEqual(early_done_rep["mode"], "post_run")


if __name__ == "__main__":
    unittest.main()
