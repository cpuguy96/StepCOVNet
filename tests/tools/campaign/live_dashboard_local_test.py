from __future__ import annotations

import os
import pathlib
import tempfile
import time
import unittest
from unittest import mock

from tools.campaign import live_dashboard_local as ldl


class LiveDashboardLocalTest(unittest.TestCase):
    def test_collect_local_runs_all_sources_and_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertEqual(ldl.collect_local_runs(root), [])

            # runs/*/train.log (RUNNING)
            r_dir = root / "runs" / "s1_axial_run"
            r_dir.mkdir(parents=True)
            (r_dir / "train.log").write_text(
                "[ep 001/010] tr_ce=0.5 val_loss=0.4 gpu=25.0s\n[perf-steady] ep=1\n",
                encoding="utf-8",
            )
            (r_dir / "val_metrics.json").write_text(
                '{"best_val_loss": 0.4}', encoding="utf-8"
            )

            # _tmp/*.log (DONE + STOPPED + non-epoch + malformed ep + bad json)
            tmp_dir = root / "_tmp"
            tmp_dir.mkdir(parents=True)
            (tmp_dir / "done_run.log").write_text(
                "[ep 002/002] tr_ce=0.3 val_nll=0.35 gpu=12.0s\n[stage2a DONE]\n",
                encoding="utf-8",
            )
            stopped = tmp_dir / "old_run.log"
            stopped.write_text(
                "[ep 001/010] tr_ce=0.6 val_loss=0.5 gpu=15.0s\n", encoding="utf-8"
            )
            old_ts = time.time() - 1200
            os.utime(stopped, (old_ts, old_ts))
            (tmp_dir / "no_ep.log").write_text("just hello\n", encoding="utf-8")
            (tmp_dir / "fake_ep.log").write_text("[ep bad]\n", encoding="utf-8")

            # experiments/colab/*/train.log (PULLED) with bad val_metrics.json
            c_dir = root / "experiments" / "colab" / "k4_itgpt_pulled"
            c_dir.mkdir(parents=True)
            (c_dir / "train.log").write_text(
                "[ep 005/020] tr_ce=0.4 val_loss=0.38 gpu=42.0s\n", encoding="utf-8"
            )
            (c_dir / "val_metrics.json").write_text("{bad", encoding="utf-8")

            runs = ldl.collect_local_runs(root, gpu_name="RTX 2080")
            by_id = {r["id"]: r for r in runs}
            self.assertEqual(by_id["runs:s1_axial_run"]["status"], "RUNNING")
            self.assertEqual(by_id["tmp:done_run"]["status"], "DONE")
            self.assertEqual(by_id["tmp:old_run"]["status"], "STOPPED")
            self.assertEqual(by_id["colab:k4_itgpt_pulled"]["status"], "PULLED")
            self.assertIsNone(by_id["colab:k4_itgpt_pulled"]["val_metrics"])

            # Cover OSError when reading a log file
            with mock.patch.object(
                pathlib.Path, "read_text", side_effect=OSError("io"), autospec=True
            ):
                self.assertEqual(ldl.collect_local_runs(root), [])

    def test_detect_local_active_job_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Idle when empty OR when only raw nvidia-smi util / non-GPU python tools run
            idle = ldl.detect_local_active_job(
                root,
                gpu_info={"util_pct": 42.0},
                active_procs=[
                    "201 10 2 00:10 python -m pytest tests/foo_test.py",
                    "202 5 1 00:05 python scripts/audit_train_log_perf.py",
                    "203 2 1 00:05 python tools/campaign/watch_run_perf.py",
                ],
            )
            self.assertFalse(idle["active"])
            self.assertEqual(idle["kind"], "idle")

            gpu_lock = ["python 123 /tmp/stepcovnet_gpu.lock"]

            # Active E2E log (with GPU lock held)
            tmp_dir = root / "_tmp"
            tmp_dir.mkdir()
            e2e_log = tmp_dir / "e2e_live.log"
            e2e_log.write_text(
                "[e2e phase2 14/28] pack/song_a charts=4 s2=15.0s\n"
                "[e2e phase2 15/28] pack/song_b charts=4 s2=17.0s\n",
                encoding="utf-8",
            )
            act = ldl.detect_local_active_job(root, locks=gpu_lock)
            self.assertTrue(act["active"])
            self.assertEqual(act["kind"], "e2e")
            self.assertEqual(act["title"], "E2E Eval · phase2 15/28")
            self.assertEqual(act["log_id"], "tmp:e2e_live")
            self.assertIsNotNone(act["eta_min"])

            # Active E2E phase1 without s2=... timing (eta_min is None)
            e2e_log.write_text(
                "[e2e phase1 5/29] pack/song_p1 cache=HIT\n", encoding="utf-8"
            )
            act_p1 = ldl.detect_local_active_job(
                root, active_procs=["101 80 12 01:00 python scripts/eval_e2e_charts.py"]
            )
            self.assertTrue(act_p1["active"])
            self.assertIsNone(act_p1["eta_min"])

            # Completed E2E log without lock/proc is NOT active
            e2e_log.write_text(
                "[e2e phase2 28/28] pack/song_z s2=10.0s\n"
                "E2E Eval (e2e_live): 28 songs / 56 charts\n",
                encoding="utf-8",
            )
            self.assertFalse(ldl.detect_local_active_job(root)["active"])

            # Empty log and stale log skipped, active _tmp train log detected when lock held
            (tmp_dir / "blank.log").write_text("\n\n", encoding="utf-8")
            stale = tmp_dir / "stale.log"
            stale.write_text("[e2e phase1 1/10] x\n", encoding="utf-8")
            os.utime(stale, (time.time() - 999, time.time() - 999))
            train_log = tmp_dir / "s2a_live.log"
            train_log.write_text(
                "[ep 003/020] tr_ce=0.4 val_nll=0.39 gpu=30.0s\n", encoding="utf-8"
            )
            act_tr = ldl.detect_local_active_job(root, locks=gpu_lock)
            self.assertTrue(act_tr["active"])
            self.assertEqual(act_tr["kind"], "train")
            self.assertEqual(act_tr["progress_done"], 3)
            # Finished _tmp training log ([ep 10/10] / DONE]) falls through
            train_log.write_text(
                "[ep 010/010] tr_ce=0.2000 val_nll=0.3800 lr=1e-5 (10.0s data=0.1s gpu=9.0s val=0.9s)\n[stage2a DONE]\n",
                encoding="utf-8",
            )
            act_done_fallthrough = ldl.detect_local_active_job(root, locks=gpu_lock)
            self.assertEqual(act_done_fallthrough["kind"], "gpu_job")
            train_log.unlink()

            # Fallback to local_runs RUNNING (skipping non-running / Pulled Colab) when ML process active
            act_run = ldl.detect_local_active_job(
                root,
                active_procs=["102 90 15 02:00 python scripts/train_kind_planner.py"],
                local_runs=[
                    {
                        "id": "colab:c1",
                        "run_name": "c1",
                        "source": "Pulled Colab",
                        "status": "RUNNING",
                        "epochs": [{"ep": 2, "total": 10}],
                    },
                    {
                        "id": "runs:r1",
                        "run_name": "r1",
                        "source": "Local GPU",
                        "status": "RUNNING",
                        "epochs": [{"ep": 4, "total": 10}],
                        "eta_min": 5.0,
                        "age_s": 2.0,
                    },
                ],
            )
            self.assertTrue(act_run["active"])
            self.assertEqual(act_run["log_id"], "runs:r1")

            # Fallback to GPU lock / active ML proc when no _tmp/ dir exists
            act_no_tmp = ldl.detect_local_active_job(root / "no_tmp", locks=gpu_lock)
            self.assertTrue(act_no_tmp["active"])
            self.assertEqual(act_no_tmp["kind"], "gpu_job")

            # Fallback to GPU lock / active ML proc when no matching log exists
            act_lk = ldl.detect_local_active_job(
                root,
                gpu_info={"util_pct": 85.0},
                locks=gpu_lock,
            )
            self.assertTrue(act_lk["active"])
            self.assertEqual(act_lk["kind"], "gpu_job")

            # OSError during log read gracefully falls back to gpu_job when lock held
            e2e_log.write_text("[e2e phase1 1/5] s\n", encoding="utf-8")
            with mock.patch.object(
                pathlib.Path, "read_text", side_effect=OSError("io"), autospec=True
            ):
                fb = ldl.detect_local_active_job(root, locks=gpu_lock)
                self.assertTrue(fb["active"])
                self.assertEqual(fb["kind"], "gpu_job")

    def test_resolve_run_log_path_and_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            p_tmp = root / "_tmp" / "job1.log"
            p_tmp.parent.mkdir(parents=True)
            p_tmp.write_text("l1\nl2\nl3\n", encoding="utf-8")

            p_run = root / "runs" / "r1" / "train.log"
            p_run.parent.mkdir(parents=True)
            p_run.write_text("r1\n", encoding="utf-8")

            p_col = root / "experiments" / "colab" / "c1" / "train.log"
            p_col.parent.mkdir(parents=True)
            p_col.write_text("c1\n", encoding="utf-8")

            self.assertEqual(
                ldl.resolve_run_log_path(root, "tmp:job1"), p_tmp.resolve()
            )
            self.assertEqual(ldl.resolve_run_log_path(root, "runs:r1"), p_run.resolve())
            self.assertEqual(
                ldl.resolve_run_log_path(root, "colab:c1"), p_col.resolve()
            )
            self.assertIsNone(ldl.resolve_run_log_path(root, "nocolon"))
            self.assertIsNone(ldl.resolve_run_log_path(root, "tmp:../etc"))
            self.assertIsNone(ldl.resolve_run_log_path(root, "unknown:job1"))
            self.assertIsNone(ldl.resolve_run_log_path(root, "tmp:missing"))

            # Symlink escaping repo_root rejected
            outside = (
                pathlib.Path(tempfile.gettempdir()) / "outside_stepcovnet_test.log"
            )
            outside.write_text("secret\n", encoding="utf-8")
            try:
                link = root / "_tmp" / "escape.log"
                link.symlink_to(outside)
                self.assertIsNone(ldl.resolve_run_log_path(root, "tmp:escape"))
            finally:
                outside.unlink(missing_ok=True)

            self.assertEqual(ldl.tail_log_lines(p_tmp, lines=2), ["l2", "l3"])
            self.assertEqual(ldl.tail_log_lines(root / "missing.log", lines=5), [])
            self.assertEqual(ldl._safe_mtime(root / "missing.log"), 0.0)
            self.assertFalse(
                ldl.is_active_gpu_proc(
                    "python scripts/extract_beat_sync_48slot_features.py"
                )
            )
            self.assertTrue(ldl.is_active_gpu_proc("python scripts/extract_mert.py"))
            self.assertFalse(
                ldl.is_active_gpu_proc("pytest tests/eval_e2e_charts_test.py")
            )


if __name__ == "__main__":
    unittest.main()
