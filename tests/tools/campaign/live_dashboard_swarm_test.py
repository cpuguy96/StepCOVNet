from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time
import unittest

from tools.campaign import live_dashboard_swarm as lds


class LiveDashboardSwarmTest(unittest.TestCase):
    def test_discover_swarm_dir_explicit_none_and_auto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "MyRepo"
            root.mkdir()
            brain = pathlib.Path(tmp) / "brain"

            self.assertIsNone(lds.discover_swarm_dir(root, "none", brain_root=brain))
            self.assertIsNone(lds.discover_swarm_dir(root, "auto", brain_root=brain))
            self.assertIsNone(
                lds.discover_swarm_dir(root, str(root / "missing"), brain_root=brain)
            )

            # Create two swarm dirs: one older matching repo title+workspace, one newer non-matching
            s1 = brain / "conv1" / ".system_generated" / "swarm"
            s2 = brain / "conv2" / ".system_generated" / "swarm"
            s1.mkdir(parents=True)
            s2.mkdir(parents=True)
            (s1 / "board.jsonl").write_text('{"seq":1}\n', encoding="utf-8")
            (s1 / "members.json").write_text(
                json.dumps(
                    {
                        "title": "MyRepo Mission",
                        "members": {"c": {"workspace": str(root)}},
                    }
                ),
                encoding="utf-8",
            )
            os.utime(s1 / "board.jsonl", (time.time() - 60, time.time() - 60))
            (s2 / "board.jsonl").write_text('{"seq":1}\n', encoding="utf-8")
            (s2 / "members.json").write_text("{bad", encoding="utf-8")

            # Also include non-matching members.json shapes + missing members.json
            s3 = brain / "conv3" / ".system_generated" / "swarm"
            s3.mkdir(parents=True)
            (s3 / "board.jsonl").write_text('{"seq":1}\n', encoding="utf-8")
            (s3 / "members.json").write_text(
                json.dumps(
                    {
                        "title": "Other",
                        "members": {"bad": "x", "m1": {"workspace": "/other"}},
                    }
                ),
                encoding="utf-8",
            )
            s4 = brain / "conv4" / ".system_generated" / "swarm"
            s4.mkdir(parents=True)
            (s4 / "board.jsonl").write_text('{"seq":1}\n', encoding="utf-8")
            (s4 / "members.json").write_text(
                json.dumps({"title": "NoMembers", "members": []}), encoding="utf-8"
            )
            s5 = brain / "conv5" / ".system_generated" / "swarm"
            s5.mkdir(parents=True)
            (s5 / "board.jsonl").write_text('{"seq":1}\n', encoding="utf-8")

            self.assertEqual(lds.discover_swarm_dir(root, "auto", brain_root=brain), s1)
            self.assertEqual(lds.discover_swarm_dir(root, str(s2)), s2)

            # Swarm dir without board.jsonl + board line without agent + vanished mtime
            empty_sw = pathlib.Path(tmp) / "empty_sw"
            empty_sw.mkdir()
            self.assertEqual(lds.collect_swarm_state(empty_sw)["messages"], [])
            self.assertEqual(lds._safe_mtime(empty_sw / "missing"), 0.0)

            # Empty brain dir with no board.jsonl
            empty_brain = pathlib.Path(tmp) / "empty_brain"
            empty_brain.mkdir()
            self.assertIsNone(
                lds.discover_swarm_dir(root, "auto", brain_root=empty_brain)
            )

    def test_classify_board_message_and_collect_swarm_state(self) -> None:
        # Standalone fallback
        st_none = lds.collect_swarm_state(None)
        self.assertEqual(st_none["mode"], "standalone")
        self.assertEqual(st_none["counts"]["active"], 0)

        m_assign = lds.classify_board_message(
            {
                "seq": 1,
                "agent": "coordinator",
                "kind": "assignment",
                "text": "Assign:\n- Do X",
            }
        )
        self.assertEqual(m_assign["category"], "assignment")
        self.assertIn("Assign: Do X", m_assign["summary"])

        m_alert = lds.classify_board_message(
            {
                "seq": 2,
                "agent": "analyst",
                "text": "@coordinator [blocked] P0 zero drum bug\nLine 2: details",
            }
        )
        self.assertEqual(m_alert["category"], "alert")
        self.assertTrue(m_alert["is_ml_milestone"])

        m_warn = lds.classify_board_message(
            {
                "seq": 3,
                "agent": "perf-watch-1",
                "text": "[WARN] CU approaching floor " + "x" * 200,
            }
        )
        self.assertEqual(m_warn["category"], "warn")
        self.assertTrue(m_warn["summary"].endswith("..."))

        m_dash = lds.classify_board_message(
            {
                "seq": 4,
                "agent": "coder-dashboard-v2",
                "text": "[done] Fixed 3 P0 defects in dashboard",
            }
        )
        self.assertEqual(m_dash["category"], "done")
        self.assertFalse(m_dash["is_alert"])
        self.assertTrue(m_dash["is_meta_chatter"])
        self.assertFalse(m_dash["is_ml_milestone"])

        m_mon = lds.classify_board_message(
            {"seq": 41, "agent": "monitor-3", "text": "[done] Liveness check green"}
        )
        self.assertTrue(m_mon["is_meta_chatter"])
        self.assertFalse(m_mon["is_ml_milestone"])

        m_to_dash = lds.classify_board_message(
            {
                "seq": 43,
                "agent": "coordinator",
                "text": "@coder-dashboard-v2 Fixed P0 failing check in audit",
            }
        )
        self.assertTrue(m_to_dash["is_meta_chatter"])
        self.assertFalse(m_to_dash["is_ml_milestone"])

        m_done_oom = lds.classify_board_message(
            {
                "seq": 42,
                "agent": "lane-local-2",
                "text": "[done] Job C1 ok; C2 OOM killed",
            }
        )
        self.assertEqual(m_done_oom["category"], "alert")
        self.assertTrue(m_done_oom["is_alert"])
        self.assertTrue(m_done_oom["is_ml_milestone"])

        m_tel = lds.classify_board_message(
            {"seq": 5, "agent": "perf-watch-2", "text": "\n\n15m telemetry ok\n"}
        )
        self.assertEqual(m_tel["category"], "telemetry")
        self.assertTrue(m_tel["is_ml_milestone"])

        m_plain = lds.classify_board_message({"seq": 6, "agent": "coder-1", "text": ""})
        self.assertEqual(m_plain["category"], "update")
        self.assertEqual(m_plain["summary"], "")

        with tempfile.TemporaryDirectory() as tmp:
            sdir = pathlib.Path(tmp)
            (sdir / "plan.json").write_text(
                json.dumps(
                    {
                        "goal": {"title": "Campaign Alpha"},
                        "tasks": {"lane-tpu-1": "Train Stage-2"},
                    }
                ),
                encoding="utf-8",
            )
            (sdir / "members.json").write_text(
                json.dumps(
                    {
                        "title": "Alpha Swarm",
                        "members": {
                            "coordinator": {
                                "role": "coordinator",
                                "wake_mode": "working",
                                "applied_model": "gemini-4-neon-high",
                            },
                            "lane-tpu-1": {
                                "role": "worker",
                                "wake_mode": "mentions",
                                "model": "gemini-helium-medium",
                            },
                            "lane-gpu-1": {
                                "role": "worker",
                                "wake_mode": "mentions",
                            },
                            "coder-1": {
                                "role": "worker",
                                "wake_mode": "mentions",
                            },
                            "analyst-1": {
                                "role": "worker",
                                "wake_mode": "mentions",
                            },
                            "helper-misc": {
                                "role": "worker",
                                "wake_mode": "mentions",
                                "killed": True,
                            },
                            "bad_member": "skip",
                        },
                    }
                ),
                encoding="utf-8",
            )
            (sdir / "board.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "seq": 10,
                                "agent": "lane-tpu-1",
                                "text": "[done] Ep 20 ok",
                                "time": "10:00",
                            }
                        ),
                        json.dumps({"seq": 11, "agent": "", "text": "anon"}),
                        "{bad_json",
                        '"not_a_dict"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            burn = {
                "by_agent": {
                    "coordinator": {
                        "ctx_tokens": 50000,
                        "calls_per_hr": 12,
                        "eq_per_hr": 2e6,
                    }
                }
            }
            st = lds.collect_swarm_state(sdir, burn, active_lane_kinds={"tpu"})
            self.assertEqual(st["mode"], "swarm")
            self.assertEqual(st["title"], "Alpha Swarm")
            self.assertEqual(st["head_seq"], 11)
            self.assertEqual(st["members"]["lane-tpu-1"]["state"], "running")
            self.assertEqual(st["members"]["coordinator"]["state"], "working")
            self.assertEqual(st["members"]["lane-gpu-1"]["state"], "waiting")
            self.assertEqual(st["members"]["helper-misc"]["state"], "killed")
            self.assertEqual(st["counts"]["active"], 2)
            self.assertEqual(st["counts"]["working"], 1)
            self.assertEqual(st["counts"]["lane_running"], 1)
            self.assertEqual(st["counts"]["killed"], 1)
            self.assertEqual(st["members"]["coder-1"]["group"], "coder")
            self.assertEqual(st["members"]["analyst-1"]["group"], "research")
            self.assertEqual(st["members"]["helper-misc"]["group"], "watcher")


if __name__ == "__main__":
    unittest.main()
