from __future__ import annotations

import contextlib
import importlib.util
import io
import pathlib
import tempfile
import unittest

from tools.ci import audit_train_log_perf

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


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

    def test_scripts_launcher_importlib_contract_matches_colab_remote(self) -> None:
        """Loading scripts/audit_train_log_perf.py via spec_from_file_location works."""
        script_path = _REPO_ROOT / "scripts" / "audit_train_log_perf.py"
        spec = importlib.util.spec_from_file_location(
            "_test_audit_perf_launcher", str(script_path)
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "colab_run" / "train.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "\n".join(
                    [
                        "[ep 001/003] tr_ce=1.8000 val_loss=1.4000 (90.0s data=1.0s gpu=75.0s val=14.0s)",
                        "[ep 002/003] tr_ce=1.2000 val_loss=1.1000 (30.0s data=0.1s gpu=25.0s val=4.9s)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep = mod.audit_train_log_perf(log_path)
            line = mod.format_perf_audit_line(rep)
            self.assertEqual(rep["status"], "PASS")
            self.assertIn("[perf-audit] PASS", line)
            self.assertIn("| colab_run", line)
            self.assertTrue(callable(mod.detect_overtrain_in_text))
            self.assertTrue(callable(mod.compute_ratchet_headroom))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(mod.main([str(log_path), "--strict"]), 0)
            self.assertIn("[perf-audit] PASS", out.getvalue())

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


if __name__ == "__main__":
    unittest.main()
