from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.ci import (
    audit_train_log_overtrain,
    audit_train_log_perf,
    audit_train_log_ratchet,
)


class AuditTrainLogRatchetAndOvertrainTest(unittest.TestCase):
    """Verify dynamic throughput ratchets, sibling edge cases, and overtrain checks."""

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

    def test_audit_train_log_perf_edge_cases_and_json_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(FileNotFoundError):
                audit_train_log_perf.audit_train_log_perf(root / "missing.log")

            # Parsing edge cases and public/compat ratchet helper parity.
            self.assertEqual(
                audit_train_log_perf._parse_kv_tokens("noeq a=1"), {"a": "1"}
            )
            self.assertIsNone(audit_train_log_perf._parse_optional_float("bad"))
            self.assertIsNone(audit_train_log_perf._parse_optional_int("bad"))
            self.assertAlmostEqual(
                audit_train_log_ratchet.compute_ms_per_sample(
                    med_gpu_s=10.0,
                    ms_per_step=100.0,
                    samples_per_s=None,
                    batch_size=10,
                    steps_per_epoch=None,
                )
                or 0.0,
                10.0,
            )
            self.assertIs(
                audit_train_log_perf._compute_ms_per_sample,
                audit_train_log_ratchet.compute_ms_per_sample,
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
        self.assertFalse(
            audit_train_log_overtrain.detect_overtrain_in_text("")["detected"]
        )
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
            self.assertFalse(
                audit_train_log_overtrain.detect_overtrain_in_text(
                    early_done_text, include_post_run=False
                )["detected"]
            )
            self.assertTrue(
                audit_train_log_overtrain.detect_overtrain_in_text(
                    post_only_text, include_post_run=True
                )["detected"]
            )


if __name__ == "__main__":
    unittest.main()
