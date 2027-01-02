from __future__ import annotations

import datetime
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.agent import audit_swarm_burn


class AuditSwarmBurnEdgesTest(unittest.TestCase):
    """Tests for Neon worker thresholds, chat/subagent isolation, and atomic I/O."""

    def test_neon_worker_ctx_cap_share_floor_downtier_and_disallowed_models(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
            neon_coder = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
            downtiered = "cccccccc-cccc-cccc-cccc-cccccccccccc"
            bad_lane = "dddddddd-dddd-dddd-dddd-dddddddddddd"
            ts = "2026-12-07T23:50:00Z"

            coord_log = brain / coord / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True)
            coord_log.write_text(
                "\n".join(
                    json.dumps(e)
                    for e in [
                        {
                            "created_at": ts,
                            "input_tokens": 500_000,
                            "cache_read_tokens": 500_000,
                            "output_tokens": 20_000,
                            "model": "gemini-4-neon-high",
                            "tool_calls": [
                                {
                                    "name": "swarm",
                                    "arguments": {
                                        "action": "add",
                                        "name": "coder-math",
                                    },
                                },
                                {
                                    "name": "swarm",
                                    "arguments": {
                                        "action": "add",
                                        "name": "researcher",
                                    },
                                },
                                {
                                    "name": "swarm",
                                    "arguments": {"action": "add", "name": "lane-l4"},
                                },
                            ],
                        },
                        {
                            "content": json.dumps(
                                {
                                    "name": "coder-math",
                                    "conversation_id": neon_coder,
                                }
                            )
                        },
                        {
                            "content": json.dumps(
                                {
                                    "name": "researcher",
                                    "conversation_id": downtiered,
                                }
                            )
                        },
                        {
                            "content": json.dumps(
                                {"name": "lane-l4", "conversation_id": bad_lane}
                            )
                        },
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Active Neon coder exceeding 150K avg_ctx / 100K cold_miss (below Helium 220K/150K).
            nc_log = brain / neon_coder / ".system_generated/logs/transcript.jsonl"
            nc_log.parent.mkdir(parents=True)
            nc_log.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "created_at": ts,
                            "input_tokens": 115_000,
                            "cache_read_tokens": 60_000,
                            "output_tokens": 10_000,
                            "model": "gemini-4-neon-medium",
                        }
                    )
                    for _ in range(10)
                )
                + "\n",
                encoding="utf-8",
            )

            # Researcher used Neon once then down-tiered to Helium (avg_ctx=180K ok for Helium).
            dt_log = brain / downtiered / ".system_generated/logs/transcript.jsonl"
            dt_log.parent.mkdir(parents=True)
            dt_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 20_000,
                                "cache_read_tokens": 160_000,
                                "output_tokens": 500,
                                "model": "gemini-4-neon-high",
                            }
                        ),
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 20_000,
                                "cache_read_tokens": 160_000,
                                "output_tokens": 500,
                                "model": "gemini-helium-high",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Locked lane using Carbon and Neon (should emit disallowed model warning).
            bl_log = brain / bad_lane / ".system_generated/logs/transcript.jsonl"
            bl_log.parent.mkdir(parents=True)
            bl_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 1_000,
                                "cache_read_tokens": 5_000,
                                "output_tokens": 100,
                                "model": "gemini-4-carbon-high",
                            }
                        ),
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 1_000,
                                "cache_read_tokens": 5_000,
                                "output_tokens": 100,
                                "model": "gemini-4-neon-high",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            rep = audit_swarm_burn.audit_window(
                brain,
                coord,
                datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 12, 8, 0, 0, tzinfo=datetime.UTC),
            )
            warns = rep["warnings"]
            self.assertEqual(
                rep["totals"]["active_neon_workers"], ["coder-math", "lane-l4"]
            )
            self.assertGreater(rep["totals"]["neon_worker_eq_per_hr"], 1_500_000)
            self.assertGreater(rep["totals"]["neon_worker_share_pct"], 35.0)
            self.assertTrue(any("coder-math avg_ctx=175K > 150K" in w for w in warns))
            self.assertTrue(any("coder-math cold_miss=115K > 100K" in w for w in warns))
            self.assertFalse(any("researcher avg_ctx" in w for w in warns))
            self.assertTrue(any("neon_workers share=" in w for w in warns))
            self.assertTrue(any("lane-l4 used disallowed model(s)" in w for w in warns))

            # Cruise floor suppression when min_neon_worker_eq_per_hr is raised above burn.
            rep_suppressed = audit_swarm_burn.audit_window(
                brain,
                coord,
                datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 12, 8, 0, 0, tzinfo=datetime.UTC),
                min_neon_worker_eq_per_hr=10_000_000.0,
                max_neon_worker_avg_ctx=200_000,
                max_neon_worker_cold_miss=150_000,
                max_neon_worker_share_pct=35.0,
            )
            self.assertFalse(
                any("neon_workers share=" in w for w in rep_suppressed["warnings"])
            )

            # Fallback when harness path is missing/corrupt or omits neon keys.
            missing_thr = audit_swarm_burn._neon_worker_burn_thresholds(
                brain / "missing.json"
            )
            empty_harness = brain / "empty_harness.json"
            empty_harness.write_text('{"meta_invariants": {}}\n', encoding="utf-8")
            empty_thr = audit_swarm_burn._neon_worker_burn_thresholds(empty_harness)
            expected_defaults = (
                audit_swarm_burn.DEFAULT_MAX_NEON_WORKER_SHARE_PCT,
                audit_swarm_burn.DEFAULT_MIN_NEON_WORKER_EQ_PER_HR,
                audit_swarm_burn.DEFAULT_MAX_NEON_WORKER_AVG_CTX,
                audit_swarm_burn.DEFAULT_MAX_NEON_WORKER_COLD_MISS,
            )
            self.assertEqual(missing_thr, expected_defaults)
            self.assertEqual(empty_thr, expected_defaults)

            # CLI print path exercises the [neon-workers] summary line.
            with mock.patch(
                "sys.argv",
                [
                    "audit_swarm_burn.py",
                    "--brain-root",
                    str(brain),
                    "--coordinator-id",
                    coord,
                    "--since_iso",
                    "2026-12-07T23:00:00Z",
                    "--until_iso",
                    "2026-12-08T00:00:00Z",
                ],
            ):
                self.assertEqual(audit_swarm_burn.main(), 0)

    def test_discover_swarm_cids_excludes_unrelated_user_chats_and_foreign_subagents(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
            other_chat = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"
            foreign_sub = "ffffffff-ffff-ffff-ffff-ffffffffffff"
            own_sub = "12121212-1212-1212-1212-121212121212"
            ts = "2026-12-07T23:50:00Z"
            fresh_epoch = datetime.datetime(
                2026, 12, 7, 23, 50, tzinfo=datetime.UTC
            ).timestamp()

            coord_log = brain / coord / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True)
            coord_log.write_text(
                json.dumps(
                    {
                        "created_at": ts,
                        "input_tokens": 1000,
                        "cache_read_tokens": 5000,
                        "output_tokens": 100,
                        "model": "gemini-4-neon-xhigh",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            # Unrelated top-level user chat mentioning StepCOVNet/swarm on neon-xhigh.
            other_log = brain / other_chat / ".system_generated/logs/transcript.jsonl"
            other_log.parent.mkdir(parents=True)
            other_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "USER_INPUT",
                                "content": "StepCOVNet swarm question",
                            }
                        ),
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 200_000,
                                "cache_read_tokens": 200_000,
                                "output_tokens": 5_000,
                                "model": "gemini-4-neon-xhigh",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            os.utime(other_log, (fresh_epoch, fresh_epoch))

            # Subagent spawned by other_chat (foreign sender).
            fsub_log = brain / foreign_sub / ".system_generated/logs/transcript.jsonl"
            fsub_log.parent.mkdir(parents=True)
            fsub_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "SYSTEM_MESSAGE",
                                "content": f"sender={other_chat} StepCOVNet audit",
                            }
                        ),
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 100_000,
                                "cache_read_tokens": 100_000,
                                "output_tokens": 2_000,
                                "model": "gemini-4-neon-high",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            os.utime(fsub_log, (fresh_epoch, fresh_epoch))

            # Direct subagent spawned by coord itself (should be discovered).
            osub_log = brain / own_sub / ".system_generated/logs/transcript.jsonl"
            osub_log.parent.mkdir(parents=True)
            osub_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "SYSTEM_MESSAGE",
                                "content": f"sender={coord} StepCOVNet task",
                            }
                        ),
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 5_000,
                                "cache_read_tokens": 10_000,
                                "output_tokens": 200,
                                "model": "gemini-helium-high",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            os.utime(osub_log, (fresh_epoch, fresh_epoch))

            rep = audit_swarm_burn.audit_window(
                brain,
                coord,
                datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 12, 8, 0, 0, tzinfo=datetime.UTC),
            )
            self.assertNotIn(f"worker-{other_chat[:8]}", rep["by_agent"])
            self.assertNotIn(f"worker-{foreign_sub[:8]}", rep["by_agent"])
            self.assertIn(f"worker-{own_sub[:8]}", rep["by_agent"])
            self.assertEqual(rep["totals"]["neon_worker_eq_per_hr"], 0)
            self.assertEqual(rep["warnings"], [])

    def test_discover_swarm_cids_rejects_bogus_regex_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
            bogus_sub = "13131313-1313-1313-1313-131313131313"
            bogus_json = "14141414-1414-1414-1414-141414141414"
            bogus_snake = "15151515-1515-1515-1515-151515151515"
            valid_sub = "16161616-1616-1616-1616-161616161616"
            ts = "2026-12-07T23:50:00Z"
            fresh_epoch = datetime.datetime(
                2026, 12, 7, 23, 50, tzinfo=datetime.UTC
            ).timestamp()

            coord_log = brain / coord / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True)
            coord_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 1000,
                                "cache_read_tokens": 5000,
                                "output_tokens": 100,
                                "model": "gemini-4-neon-xhigh",
                                "tool_calls": [
                                    {
                                        "name": "swarm",
                                        "arguments": {"action": "add", "name": "([^"},
                                    },
                                    {
                                        "name": "swarm",
                                        "arguments": {"action": "kill", "name": "([^"},
                                    },
                                ],
                            }
                        ),
                        json.dumps(
                            {"content": json.dumps({"status": "killed", "name": "([^"})}
                        ),
                        json.dumps(
                            {
                                "content": json.dumps(
                                    {
                                        "name": "([^",
                                        "conversationId": bogus_json,
                                    }
                                )
                            }
                        ),
                        json.dumps(
                            {
                                "content": json.dumps(
                                    {
                                        "name": "BadName!",
                                        "conversation_id": bogus_snake,
                                    }
                                )
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Subagent whose prompt quotes the regex pattern itself.
            sub_log = brain / bogus_sub / ".system_generated/logs/transcript.jsonl"
            sub_log.parent.mkdir(parents=True)
            sub_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "SYSTEM_MESSAGE",
                                "content": (
                                    f"sender={coord} audit regex "
                                    r"You are `([^`]+)`|roster name `([^`]+)`"
                                ),
                            }
                        ),
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 1000,
                                "cache_read_tokens": 2000,
                                "output_tokens": 50,
                                "model": "gemini-helium-high",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            os.utime(sub_log, (fresh_epoch, fresh_epoch))

            # Valid lowercase roster name is still accepted.
            vsub_log = brain / valid_sub / ".system_generated/logs/transcript.jsonl"
            vsub_log.parent.mkdir(parents=True)
            vsub_log.write_text(
                json.dumps(
                    {
                        "type": "SYSTEM_MESSAGE",
                        "content": f"sender={coord} You are `coder-clean-1`",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            os.utime(vsub_log, (fresh_epoch, fresh_epoch))

            cids, killed = audit_swarm_burn._discover_swarm_cids(
                brain,
                coord,
                datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC),
            )
            self.assertEqual(cids[bogus_sub], f"worker-{bogus_sub[:8]}")
            self.assertEqual(cids[valid_sub], "coder-clean-1")
            self.assertEqual(cids[bogus_json], f"worker-{bogus_json[:8]}")
            self.assertEqual(cids[bogus_snake], f"worker-{bogus_snake[:8]}")
            self.assertNotIn("([^", cids.values())
            self.assertEqual(killed, set())

    def test_audit_swarm_burn_default_campaign_state_atomic_io(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            brain = root / "brain"
            state_dir = root / "campaign_state"
            coord = "00000000-0000-0000-0000-000000000099"
            ts = "2026-12-07T23:50:00Z"
            log = brain / coord / ".system_generated/logs/transcript.jsonl"
            log.parent.mkdir(parents=True)
            log.write_text(
                json.dumps(
                    {
                        "created_at": ts,
                        "input_tokens": 100,
                        "cache_read_tokens": 900,
                        "output_tokens": 10,
                        "model": "gemini-4-neon-high",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {"STEPCOVNET_CAMPAIGN_STATE_DIR": str(state_dir)},
                    clear=False,
                ),
                mock.patch(
                    "sys.argv",
                    [
                        "audit_swarm_burn.py",
                        "--brain-root",
                        str(brain),
                        "--coordinator-id",
                        coord,
                        "--since_iso",
                        "2026-12-07T23:00:00Z",
                        "--until_iso",
                        "2026-12-08T00:00:00Z",
                        "--out_json",
                        "default",
                    ],
                ),
            ):
                self.assertEqual(audit_swarm_burn.main(), 0)
            pers_burn = state_dir / "swarm_burn_latest.json"
            self.assertTrue(pers_burn.is_file())
            self.assertEqual(list(state_dir.glob("*.tmp")), [])
            with (
                mock.patch.dict(
                    os.environ,
                    {"STEPCOVNET_CAMPAIGN_STATE_DIR": str(state_dir)},
                    clear=False,
                ),
                mock.patch(
                    "sys.argv",
                    [
                        "audit_swarm_burn.py",
                        "--brain-root",
                        str(brain),
                        "--coordinator-id",
                        coord,
                        "--since_iso",
                        "2026-12-07T23:00:00Z",
                        "--until_iso",
                        "2026-12-08T00:00:00Z",
                        "--compare_json",
                        "default",
                    ],
                ),
            ):
                self.assertEqual(audit_swarm_burn.main(), 0)


if __name__ == "__main__":
    unittest.main()
