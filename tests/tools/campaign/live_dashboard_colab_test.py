from __future__ import annotations

import json
import os
import pathlib
import stat
import tempfile
import unittest

from tools.campaign import live_dashboard_colab as ldc


class LiveDashboardColabTest(unittest.TestCase):
    def test_human_title_and_parse_colab_probe(self) -> None:
        self.assertEqual(ldc.human_run_title("idle"), "Idle")
        self.assertEqual(ldc.human_run_title("s1_axial_run"), "s1 axial run")
        self.assertTrue(ldc.human_run_title("a" * 80).endswith("..."))

        sample = (
            "ignored header\n"
            "=== l4 ===\n"
            "LOG: /content/runs/k4_ddcl_run/train.log (age=12s, eps=10)\n"
            "[ep 010/010] val_loss=0.81 val_slot_f1=0.85 gpu=41.2s\n"
            "Training exit code: 0\n"
            "=== t4 ===\n"
            "LOG: /content/runs/s1_run/train.log (age=900s, eps=3) [STALE-LOG-WARN]\n"
            "=== tpu ===\n"
            "LOG: x.log\n"
        )
        lanes = ldc.parse_colab_probe(sample)
        self.assertEqual(len(lanes), 3)
        self.assertEqual(lanes[0]["status"], "done")
        self.assertEqual(lanes[0]["summary"], "Completed")
        self.assertEqual(lanes[1]["status"], "stale")
        self.assertEqual(lanes[2]["status"], "idle")

        self.assertEqual(ldc.parse_colab_probe("no sections here\n"), [])

        # Running lane with metrics summary
        running = ldc.parse_colab_probe(
            "=== l4 ===\n"
            "LOG: /c/r/s1_run/train.log (age=5s, eps=2)\n"
            "[ep 003/010] val_loss=0.12 val_slot_f1=0.84 gpu=30.0s\n"
        )
        self.assertEqual(running[0]["status"], "running")
        self.assertIn("val_loss 0.12", running[0]["summary"])
        self.assertIn("F1 0.84", running[0]["summary"])
        self.assertIn("30s/ep", running[0]["summary"])

    def test_discover_and_probe_colab_sessions_unmocked_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = pathlib.Path(tmp)
            repo = tmp_root / "repo"
            repo.mkdir()
            self.assertEqual(ldc.discover_colab_sessions(tmp_root / "missing"), [])

            # Top-level, nested, duplicate endpoint, bad json, empty json, non-dict entries
            (tmp_root / "colab_exp_a.json").write_text(
                json.dumps(
                    {
                        "gpu_t4": {
                            "endpoint": "ep1",
                            "variant": "GPU",
                            "accelerator": "T4",
                        },
                        "dup": {"endpoint": "ep1"},
                        "no_ep": {"variant": "GPU"},
                        "bad_val": "x",
                    }
                ),
                encoding="utf-8",
            )
            (tmp_root / "colab_e2e_b.json").write_text(
                json.dumps(
                    {
                        "sessions": {
                            "tpu_v5": {"kernel_id": "ep2", "accelerator": "V5E1"}
                        }
                    }
                ),
                encoding="utf-8",
            )
            (tmp_root / "colab_exp_bad.json").write_text("{bad", encoding="utf-8")
            (tmp_root / "colab_exp_empty.json").write_text("{}", encoding="utf-8")

            found = ldc.discover_colab_sessions(tmp_root)
            self.assertEqual(len(found), 2)

            # Real fake colab executable script handling usage + exec for gpu_t4 (ok) & tpu_v5 (bad json)
            fake_bin = tmp_root / "fake_colab"
            fake_bin.write_text(
                "#!/bin/sh\n"
                'for arg in "$@"; do\n'
                '  if [ "$arg" = "usage" ]; then\n'
                '    echo "Current balance: 245.5"\n'
                '    echo "Usage rate: 2.4"\n'
                '    echo "Active assignments: 2"\n'
                "    exit 0\n"
                "  fi\n"
                '  if [ "$arg" = "gpu_t4" ]; then\n'
                '    echo "banner"\n'
                '    echo "JSON_BEGIN"\n'
                '    echo \'{"runs":[{"run_name":"s1_axial_t4","age_s":10.0,"epoch_lines":["[ep 005/020] tr_ce=0.2 val_loss=0.14 gpu=30.0s"],"perf_lines":[],"raw_tail":["ok"],"val_metrics":{"best_val_loss":0.14}}]}\'\n'
                "    exit 0\n"
                "  fi\n"
                '  if [ "$arg" = "tpu_v5" ]; then\n'
                '    echo "JSON_BEGIN"\n'
                '    echo "non_json_prefix"\n'
                '    echo "{not_json"\n'
                "    exit 0\n"
                "  fi\n"
                '  if [ "$arg" = "no_brace" ]; then\n'
                '    echo "JSON_BEGIN"\n'
                '    echo "just_text"\n'
                "    exit 0\n"
                "  fi\n"
                "done\n"
                "echo 'exec failed' >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

            snap = ldc.probe_colab_sessions(repo, colab_bin=fake_bin, tmp_root=tmp_root)
            self.assertEqual(snap["cu_balance"], 245.5)
            self.assertEqual(snap["cu_rate"], 2.4)
            self.assertEqual(snap["active_assignments"], 2)
            by_sess = {s["session"]: s for s in snap["sessions"]}
            self.assertTrue(by_sess["gpu_t4"]["ok"])
            self.assertEqual(by_sess["gpu_t4"]["runs"][0]["status"], "RUNNING")
            self.assertFalse(by_sess["tpu_v5"]["ok"])
            self.assertIn("parse error", by_sess["tpu_v5"]["error"])

            # Fallback to scripts/colab_probe.sh when no colab CLI or sessions exist
            probe_sh = repo / "scripts" / "colab_probe.sh"
            probe_sh.parent.mkdir(parents=True)
            probe_sh.write_text(
                "#!/bin/sh\necho '=== l4 ==='\necho 'LOG: /c/r/run1/train.log (age=2s, eps=1)'\n",
                encoding="utf-8",
            )
            empty_tmp = tmp_root / "no_sessions"
            empty_tmp.mkdir()
            snap_fb = ldc.probe_colab_sessions(
                repo, colab_bin=tmp_root / "missing_bin", tmp_root=empty_tmp
            )
            self.assertEqual(len(snap_fb["probe_lanes"]), 1)

            # Exec error branch + no_brace branch + failing usage + failing/missing probe.sh
            (empty_tmp / "colab_exp_err.json").write_text(
                json.dumps(
                    {
                        "err_sess": {"endpoint": "ep_err"},
                        "no_brace": {"endpoint": "ep_nb"},
                    }
                ),
                encoding="utf-8",
            )
            snap_err = ldc.probe_colab_sessions(
                repo, colab_bin=fake_bin, tmp_root=empty_tmp
            )
            self.assertFalse(snap_err["sessions"][0]["ok"])

            # Fake colab returning empty usage + non-zero usage + failing probe.sh + missing probe.sh
            quiet_bin = tmp_root / "quiet_colab"
            quiet_bin.write_text(
                "#!/bin/sh\necho 'nothing'\nexit 0\n", encoding="utf-8"
            )
            quiet_bin.chmod(quiet_bin.stat().st_mode | stat.S_IEXEC)
            no_cfg_tmp = tmp_root / "no_cfg"
            no_cfg_tmp.mkdir()
            probe_sh.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            snap_q = ldc.probe_colab_sessions(
                repo, colab_bin=quiet_bin, tmp_root=no_cfg_tmp
            )
            self.assertIsNone(snap_q["cu_balance"])
            self.assertEqual(snap_q["probe_lanes"], [])

            fail_bin = tmp_root / "fail_colab"
            fail_bin.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            fail_bin.chmod(fail_bin.stat().st_mode | stat.S_IEXEC)
            probe_sh.unlink()
            snap_f = ldc.probe_colab_sessions(
                repo, colab_bin=fail_bin, tmp_root=no_cfg_tmp
            )
            self.assertEqual(snap_f["sessions"], [])

            rc, _ = ldc._run_cmd(["/nonexistent/binary/path"])
            self.assertEqual(rc, 1)

    def test_discover_and_probe_dual_dir_dedup_newest_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            repo = root / "repo"
            pers = root / "pers"
            legacy = root / "legacy"
            for d in (repo, pers, legacy):
                d.mkdir()

            # Same session name in both dirs with different outer keys & endpoints:
            # newer legacy wins over older persistent.
            p_old = pers / "exp-s2-t4.json"
            p_old.write_text(
                json.dumps(
                    {
                        "old_key": {
                            "name": "exp-s2-t4",
                            "endpoint": "ep_old",
                            "variant": "GPU",
                            "accelerator": "T4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(p_old, (1000, 1000))

            l_new = legacy / "colab_exp_s2_t4.json"
            l_new.write_text(
                json.dumps(
                    {
                        "exp-s2-t4": {
                            "name": "exp-s2-t4",
                            "endpoint": "ep_new",
                            "variant": "GPU",
                            "accelerator": "T4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(l_new, (2000, 2000))

            # Persistent-only TPU session (survives /tmp wipe).
            p_tpu = pers / "exp-tpu.json"
            p_tpu.write_text(
                json.dumps(
                    {
                        "exp-tpu": {
                            "name": "exp-tpu",
                            "endpoint": "ep_tpu",
                            "variant": "TPU",
                            "accelerator": "V5E1",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(p_tpu, (3000, 3000))

            # Symlink alias in legacy dir pointing to persistent TPU config.
            (legacy / "colab_exp_tpu.json").symlink_to(p_tpu)

            # Newer cleared/whitespace endpoint for a session masks older valid legacy copy.
            l_stale_masked = legacy / "colab_exp_cleared.json"
            l_stale_masked.write_text(
                json.dumps(
                    {
                        "exp-cleared": {
                            "name": "exp-cleared",
                            "endpoint": "ep_stale",
                            "variant": "GPU",
                            "accelerator": "L4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(l_stale_masked, (1000, 1000))
            p_cleared = pers / "exp-cleared.json"
            p_cleared.write_text(
                json.dumps(
                    {
                        " ": {"endpoint": "ep_ignored_blank_name"},
                        "exp-cleared": {
                            "name": "exp-cleared",
                            "endpoint": "   ",
                            "variant": "GPU",
                            "accelerator": "L4",
                        },
                    }
                ),
                encoding="utf-8",
            )
            os.utime(p_cleared, (4000, 4000))

            # Different session name sharing an already-seen endpoint is skipped.
            l_dup_ep = legacy / "colab_exp_alias_ep.json"
            l_dup_ep.write_text(
                json.dumps(
                    {
                        "exp-alias-ep": {
                            "name": "exp-alias-ep",
                            "endpoint": "ep_tpu",
                            "variant": "TPU",
                            "accelerator": "V5E1",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(l_dup_ep, (1500, 1500))

            found = ldc.discover_colab_sessions(tmp_root=legacy, persistent_root=pers)
            self.assertEqual(len(found), 2)
            by_name = {sess: (path, data["endpoint"]) for path, sess, data in found}
            self.assertEqual(by_name["exp-tpu"], (p_tpu, "ep_tpu"))
            self.assertEqual(by_name["exp-s2-t4"], (l_new, "ep_new"))

            fake_bin = root / "fake_colab"
            fake_bin.write_text(
                '#!/bin/sh\necho "JSON_BEGIN"\necho \'{"runs":[]}\'\nexit 0\n',
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
            snap = ldc.probe_colab_sessions(
                repo,
                colab_bin=fake_bin,
                tmp_root=legacy,
                persistent_root=pers,
            )
            self.assertEqual(len(snap["sessions"]), 2)

    def test_build_compute_lanes_active_and_idle(self) -> None:
        colab = {
            "sessions": [
                {
                    "session": "gpu_t4",
                    "variant": "GPU",
                    "accelerator": "T4",
                    "ok": True,
                    "runs": [
                        {
                            "id": "remote:gpu_t4:s1",
                            "run_name": "s1",
                            "stage": "stage1",
                            "status": "RUNNING",
                            "epochs": [{"ep": 4, "total": 10}],
                            "eta_min": 6.0,
                            "sparkline": [],
                        }
                    ],
                },
                {
                    "session": "tpu_v5",
                    "variant": "TPU",
                    "accelerator": "V5E1",
                    "ok": False,
                    "error": "timeout",
                    "runs": [],
                },
            ]
        }
        lanes_act, active_kinds = ldc.build_compute_lanes(
            colab=colab,
            local_runs=[],
            local_activity={
                "active": True,
                "kind": "e2e",
                "title": "E2E Eval · phase2 14/28",
                "detail": "song_a",
                "progress_done": 14,
                "progress_total": 28,
                "eta_min": 3.5,
                "age_s": 4.0,
                "log_id": "tmp:e2e",
            },
            system={"gpu": {"name": "RTX 2080"}},
        )
        self.assertEqual(active_kinds, {"gpu", "local"})
        self.assertEqual(len(lanes_act), 3)
        self.assertEqual(lanes_act[1]["status"], "ERROR")
        self.assertEqual(lanes_act[2]["run_name"], "E2E Eval · phase2 14/28")

        lanes_idle, idle_kinds = ldc.build_compute_lanes(
            colab={"sessions": []},
            local_runs=[
                {
                    "id": "tmp:last",
                    "run_name": "last_run",
                    "source": "RTX 2080",
                    "stage": "stage2a",
                    "epochs": [{"ep": 20, "total": 20}],
                    "sparkline": [],
                }
            ],
            local_activity={"active": False},
            system={"gpu": None},
        )
        self.assertEqual(idle_kinds, set())
        self.assertEqual(lanes_idle[0]["status"], "IDLE")
        self.assertIn("last_run", lanes_idle[0]["run_name"])


if __name__ == "__main__":
    unittest.main()
