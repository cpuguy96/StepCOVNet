from __future__ import annotations

import datetime
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.agent import audit_swarm_burn


class AuditSwarmBurnTest(unittest.TestCase):
    """Tests for swarm burn discovery and killed-worker warning suppression."""

    def test_killed_workers_counted_in_totals_but_excluded_from_burn_warnings(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord_cid = "00000000-0000-0000-0000-000000000001"
            killed_cid = "11111111-1111-1111-1111-111111111111"
            active_cid = "22222222-2222-2222-2222-222222222222"

            ts = "2026-12-07T23:50:00Z"
            coord_log = brain / coord_cid / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True, exist_ok=True)
            coord_entries = [
                {
                    "created_at": ts,
                    "input_tokens": 1000,
                    "cache_read_tokens": 10000,
                    "output_tokens": 100,
                    "model": "gemini-4-neon-high",
                    "tool_calls": [
                        {
                            "name": "swarm",
                            "arguments": {"action": "add", "name": "coder-old"},
                        },
                        {
                            "name": "swarm",
                            "arguments": {"action": "add", "name": "coder-live"},
                        },
                    ],
                },
                {
                    "content": json.dumps(
                        {
                            "status": "added",
                            "name": "coder-old",
                            "conversation_id": killed_cid,
                        }
                    )
                },
                {
                    "content": json.dumps(
                        {
                            "status": "added",
                            "name": "coder-live",
                            "conversation_id": active_cid,
                        }
                    )
                },
                {
                    "tool_calls": [
                        {
                            "name": "swarm",
                            "arguments": {"action": "kill", "name": "coder-old"},
                        }
                    ]
                },
                {"content": json.dumps({"status": "killed", "name": "coder-old"})},
            ]
            coord_log.write_text(
                "\n".join(json.dumps(e) for e in coord_entries) + "\n", encoding="utf-8"
            )

            for cid in (killed_cid, active_cid):
                wlog = brain / cid / ".system_generated/logs/transcript.jsonl"
                wlog.parent.mkdir(parents=True, exist_ok=True)
                wlog.write_text(
                    json.dumps(
                        {
                            "created_at": ts,
                            "input_tokens": 10000,
                            "cache_read_tokens": 220000,
                            "output_tokens": 500,
                            "model": "gemini-4-helium-high",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

            since_dt = datetime.datetime(2026, 12, 7, 23, 0, 0, tzinfo=datetime.UTC)
            until_dt = datetime.datetime(2026, 12, 8, 0, 0, 0, tzinfo=datetime.UTC)
            rep = audit_swarm_burn.audit_window(brain, coord_cid, since_dt, until_dt)

            self.assertEqual(rep["totals"]["calls"], 3)
            self.assertTrue(rep["by_agent"]["coder-old"]["killed"])
            self.assertFalse(rep["by_agent"]["coder-live"]["killed"])
            warn_text = "\n".join(rep["warnings"])
            self.assertNotIn("coder-old", warn_text)
            self.assertIn("coder-live avg_ctx=230K > 220K", warn_text)

    def test_role_tiered_thresholds_and_churn_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord_cid = "00000000-0000-0000-0000-000000000001"
            mon_cid = "11111111-1111-1111-1111-111111111111"
            lane_cid = "22222222-2222-2222-2222-222222222222"
            res_cid = "33333333-3333-3333-3333-333333333333"
            cod_cid = "44444444-4444-4444-4444-444444444444"
            k_cids = [
                "55555555-5555-5555-5555-555555555551",
                "55555555-5555-5555-5555-555555555552",
                "55555555-5555-5555-5555-555555555553",
            ]
            ts = "2026-12-07T23:50:00Z"
            coord_log = brain / coord_cid / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True, exist_ok=True)
            entries: list[dict[str, object]] = [
                {
                    "created_at": ts,
                    "input_tokens": 1000,
                    "cache_read_tokens": 10000,
                    "output_tokens": 100,
                    "model": "gemini-4-neon-high",
                }
            ]
            roster = [
                ("monitor-3", mon_cid, False),
                ("lane-l4-8", lane_cid, False),
                ("researcher-12", res_cid, False),
                ("coder-perf-13", cod_cid, False),
                ("researcher-9", k_cids[0], True),
                ("researcher-10", k_cids[1], True),
                ("researcher-11", k_cids[2], True),
            ]
            for name, cid, is_killed in roster:
                entries.append(
                    {
                        "tool_calls": [
                            {
                                "name": "swarm",
                                "arguments": {"action": "add", "name": name},
                            }
                        ]
                    }
                )
                entries.append(
                    {
                        "content": json.dumps(
                            {"status": "added", "name": name, "conversation_id": cid}
                        )
                    }
                )
                if is_killed:
                    entries.append(
                        {
                            "tool_calls": [
                                {
                                    "name": "swarm",
                                    "arguments": {"action": "kill", "name": name},
                                }
                            ]
                        }
                    )
                    entries.append(
                        {"content": json.dumps({"status": "killed", "name": name})}
                    )
            coord_log.write_text(
                "\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8"
            )

            ctxs = {
                mon_cid: (5000, 105000),
                lane_cid: (5000, 125000),
                cod_cid: (5000, 175000),
                res_cid: (5000, 195000),
                k_cids[0]: (5000, 160000),
                k_cids[1]: (5000, 160000),
                k_cids[2]: (5000, 160000),
            }
            for cid, (fi, cr) in ctxs.items():
                wlog = brain / cid / ".system_generated/logs/transcript.jsonl"
                wlog.parent.mkdir(parents=True, exist_ok=True)
                wlog.write_text(
                    json.dumps(
                        {
                            "created_at": ts,
                            "input_tokens": fi,
                            "cache_read_tokens": cr,
                            "output_tokens": 200,
                            "model": "gemini-4-helium-high",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

            since_dt = datetime.datetime(2026, 12, 7, 23, 0, 0, tzinfo=datetime.UTC)
            until_dt = datetime.datetime(2026, 12, 8, 0, 0, 0, tzinfo=datetime.UTC)
            rep = audit_swarm_burn.audit_window(brain, coord_cid, since_dt, until_dt)
            warn_text = "\n".join(rep["warnings"])

            self.assertIn("monitor-3 avg_ctx=110K > 90K", warn_text)
            self.assertIn("lane-l4-8 avg_ctx=130K > 120K", warn_text)
            self.assertNotIn("coder-perf-13 avg_ctx", warn_text)
            self.assertNotIn("researcher-12 avg_ctx", warn_text)
            self.assertIn("role 'researcher' rotated 3x in window", warn_text)

    def test_watcher_share_cruise_mode_floor_suppresses_low_eq_false_positives(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord_cid = "00000000-0000-0000-0000-000000000001"
            quiet_mon = "11111111-1111-1111-1111-111111111111"
            loud_pw = "22222222-2222-2222-2222-222222222222"
            ts = "2026-12-07T23:50:00Z"

            coord_log = brain / coord_cid / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True, exist_ok=True)
            entries: list[dict[str, object]] = [
                {
                    "created_at": ts,
                    "input_tokens": 500_000,
                    "cache_read_tokens": 5_000_000,
                    "output_tokens": 5_000,
                    "model": "gemini-4-neon-high",
                }
            ]
            for name, cid in (("monitor-9", quiet_mon), ("perf-watch-13", loud_pw)):
                entries.append(
                    {
                        "tool_calls": [
                            {
                                "name": "swarm",
                                "arguments": {"action": "add", "name": name},
                            }
                        ]
                    }
                )
                entries.append(
                    {
                        "content": json.dumps(
                            {"status": "added", "name": name, "conversation_id": cid}
                        )
                    }
                )
            coord_log.write_text(
                "\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8"
            )

            # monitor-9: eq = 100K + 0.1*200K + 5*2K = 130K/h (< 500K floor) but >3.5% share
            for cid, fi, cr, out in (
                (quiet_mon, 100_000, 200_000, 2_000),
                # perf-watch-13: eq = 400K + 0.1*1M + 5*20K = 600K/h (>= 500K floor) and >3.5% share
                (loud_pw, 400_000, 1_000_000, 20_000),
            ):
                wlog = brain / cid / ".system_generated/logs/transcript.jsonl"
                wlog.parent.mkdir(parents=True, exist_ok=True)
                wlog.write_text(
                    json.dumps(
                        {
                            "created_at": ts,
                            "input_tokens": fi,
                            "cache_read_tokens": cr,
                            "output_tokens": out,
                            "model": "gemini-4-helium-low",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

            since_dt = datetime.datetime(2026, 12, 7, 23, 0, 0, tzinfo=datetime.UTC)
            until_dt = datetime.datetime(2026, 12, 8, 0, 0, 0, tzinfo=datetime.UTC)
            rep = audit_swarm_burn.audit_window(
                brain,
                coord_cid,
                since_dt,
                until_dt,
                max_watcher_share_pct=3.5,
                min_watcher_eq_per_hr=500_000.0,
            )
            warn_text = "\n".join(rep["warnings"])
            self.assertNotIn("monitor-9 watcher share", warn_text)
            self.assertIn("perf-watch-13 watcher share=", warn_text)

    def test_audit_swarm_burn_cli_discovery_and_warnings(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord_cid = "00000000-0000-0000-0000-000000000001"
            stray_cid = "99999999-9999-9999-9999-999999999999"
            ts = "2026-12-07T23:50:00Z"
            coord_log = brain / coord_cid / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True)
            entries = [
                "not-json",
                json.dumps(
                    {
                        "created_at": "bad-ts",
                        "input_tokens": 10,
                        "output_tokens": 5,
                    }
                ),
                json.dumps(
                    {
                        "created_at": ts,
                        "input_tokens": 30000,
                        "cache_read_tokens": 1000,
                        "output_tokens": 100,
                        "tool_calls": [
                            {
                                "name": "swarm",
                                "arguments": '{"action":"add","name":"lane-a"}',
                            },
                            {"name": "swarm", "arguments": "{bad"},
                            {"name": "swarm", "arguments": 123},
                        ],
                    }
                ),
                json.dumps(
                    {
                        "content": f"added member {stray_cid}",
                    }
                ),
            ]
            coord_log.write_text("\n".join(entries) + "\n", encoding="utf-8")
            stray_log = brain / stray_cid / ".system_generated/logs/transcript.jsonl"
            stray_log.parent.mkdir(parents=True)
            stray_log.write_text(
                "\n".join(
                    [
                        json.dumps({"content": "Swarm You are `lane-a`"}),
                        "bad-json",
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 100,
                                "cache_read_tokens": 1000,
                                "output_tokens": 10,
                                "tool_calls": [
                                    {"name": "schedule"},
                                    {"name": "read_file"},
                                ],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # Also an untracked recent worker dir discovered by scan fallback.
            auto_cid = "88888888-8888-8888-8888-888888888888"
            auto_log = brain / auto_cid / ".system_generated/logs/transcript.jsonl"
            auto_log.parent.mkdir(parents=True)
            auto_log.write_text(
                json.dumps({"content": "StepCOVNet roster name `coder-auto`"}) + "\n",
                encoding="utf-8",
            )

            out_json = brain / "out.json"
            prev_json = brain / "prev.json"
            prev_json.write_text(
                json.dumps(
                    {
                        "totals": {
                            "calls_per_hr": 1,
                            "fresh_in_per_hr": 1,
                            "cache_read_per_hr": 1,
                            "output_per_hr": 1,
                            "eq_per_hr": 1,
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch(
                "sys.argv",
                [
                    "audit_swarm_burn.py",
                    "--brain-root",
                    str(brain),
                    "--since_iso",
                    "2026-12-07T23:00:00Z",
                    "--until_iso",
                    "2026-12-08T00:00:00Z",
                    "--out_json",
                    str(out_json),
                    "--compare_json",
                    str(prev_json),
                ],
            ):
                self.assertEqual(audit_swarm_burn.main(), 0)
            self.assertTrue(out_json.is_file())
            self.assertIsNone(audit_swarm_burn._parse_iso(None))
            self.assertIsNone(audit_swarm_burn._parse_iso("not-a-date"))
            with self.assertRaises(FileNotFoundError):
                audit_swarm_burn._detect_coordinator_id(brain / "missing", "")
            empty_brain = brain / "empty"
            empty_brain.mkdir()
            with self.assertRaises(FileNotFoundError):
                audit_swarm_burn._detect_coordinator_id(empty_brain, "")

            # Cover _watcher_burn_thresholds fallback/missing keys, _agent_ctx_limits fallback,
            # naive ISO ts, non-transcript subdir, conversationId camelCase, coordinator calls>80,
            # missing worker transcript, and main() without compare/out flags.
            bad_h = brain / "bad_h.json"
            bad_h.write_text("{bad", encoding="utf-8")
            self.assertEqual(
                audit_swarm_burn._watcher_burn_thresholds(bad_h),
                (
                    audit_swarm_burn.DEFAULT_MAX_WATCHER_SHARE_PCT,
                    audit_swarm_burn.DEFAULT_MIN_WATCHER_EQ_PER_HR,
                ),
            )
            empty_h = brain / "empty_h.json"
            empty_h.write_text('{"meta_invariants":{}}', encoding="utf-8")
            self.assertEqual(
                audit_swarm_burn._watcher_burn_thresholds(empty_h),
                (
                    audit_swarm_burn.DEFAULT_MAX_WATCHER_SHARE_PCT,
                    audit_swarm_burn.DEFAULT_MIN_WATCHER_EQ_PER_HR,
                ),
            )
            self.assertIsNotNone(audit_swarm_burn._parse_iso("2026-12-07T23:50:00"))
            self.assertEqual(
                audit_swarm_burn._role_thresholds("custom-worker")[0], 150_000
            )

            no_tp = brain / "77777777-7777-7777-7777-777777777777"
            no_tp.mkdir()
            # Add camelCase conversationId + missing transcript + high coordinator calls (>80/h).
            coord2 = "66666666-6666-6666-6666-666666666666"
            c2_log = brain / coord2 / ".system_generated/logs/transcript.jsonl"
            c2_log.parent.mkdir(parents=True)
            c2_rows = [
                json.dumps(
                    {
                        "created_at": ts,
                        "input_tokens": 100,
                        "cache_read_tokens": 100,
                        "output_tokens": 10,
                        "tool_calls": [
                            {
                                "name": "swarm",
                                "arguments": {"action": "add", "name": "ghost"},
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "content": json.dumps(
                            {
                                "name": "ghost",
                                "conversationId": "44444444-4444-4444-4444-444444444444",
                            }
                        )
                    }
                ),
            ]
            c2_rows.extend(
                json.dumps(
                    {
                        "created_at": ts,
                        "input_tokens": 10,
                        "cache_read_tokens": 10,
                        "output_tokens": 1,
                    }
                )
                for _ in range(90)
            )
            c2_log.write_text("\n".join(c2_rows) + "\n", encoding="utf-8")
            with mock.patch(
                "sys.argv",
                [
                    "audit_swarm_burn.py",
                    "--brain-root",
                    str(brain),
                    "--coordinator-id",
                    coord2,
                    "--since_iso",
                    "2026-12-07T23:00:00Z",
                    "--until_iso",
                    "2026-12-08T00:00:00Z",
                ],
            ):
                self.assertEqual(audit_swarm_burn.main(), 0)
            rep_c2 = audit_swarm_burn.audit_window(
                brain,
                coord2,
                datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 12, 8, 0, 0, tzinfo=datetime.UTC),
            )
            self.assertTrue(any("coordinator calls=" in w for w in rep_c2["warnings"]))
            # Edge branches in _detect_coordinator_id & _discover_swarm_cids.
            no_tp = brain / "22222222-2222-2222-2222-222222222222"
            no_tp.mkdir()
            with self.assertRaises(FileNotFoundError):
                audit_swarm_burn._detect_coordinator_id(brain / "empty_brain", "")
            em = brain / "empty_b"
            (em / "22222222-2222-2222-2222-222222222222").mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                audit_swarm_burn._detect_coordinator_id(em, "")
            # Old dir skipped by mtime & worker dir without name regex.
            c3 = "33333333-3333-3333-3333-333333333333"
            old_d = brain / "44444444-4444-4444-4444-444444444444"
            old_tp = old_d / ".system_generated/logs/transcript.jsonl"
            old_tp.parent.mkdir(parents=True)
            old_tp.write_text("swarm\n", encoding="utf-8")
            os.utime(old_tp, (1_000_000_000, 1_000_000_000))
            other_d = brain / "55555555-5555-5555-5555-555555555555"
            other_tp = other_d / ".system_generated/logs/transcript.jsonl"
            other_tp.parent.mkdir(parents=True)
            other_tp.write_text('{"content": "unrelated session"}\n', encoding="utf-8")
            fresh_ts = datetime.datetime(
                2026, 12, 7, 23, 50, tzinfo=datetime.UTC
            ).timestamp()
            os.utime(other_tp, (fresh_ts, fresh_ts))
            c3_tp = brain / c3 / ".system_generated/logs/transcript.jsonl"
            c3_tp.parent.mkdir(parents=True)
            c3_tp.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "tool_calls": [
                                    "not-dict",
                                    {
                                        "name": "swarm",
                                        "arguments": {
                                            "action": "add",
                                            "name": "lane-x",
                                        },
                                    },
                                ]
                            }
                        ),
                        json.dumps({"content": f'"{{"status":"killed"}}" {c3}'}),
                        json.dumps(
                            {"content": f'"{{"name":"x","conversation_id":"{c3}"}}"'}
                        ),
                        json.dumps({"content": f"status ok {old_d.name}"}),
                        json.dumps(
                            {
                                "created_at": "2026-12-07T23:50:00Z",
                                "input_tokens": 10,
                                "tool_calls": ["bad", {"name": "read_file"}],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            cids, _ = audit_swarm_burn._discover_swarm_cids(
                brain, c3, datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC)
            )
            self.assertIn(c3, cids)
            audit_swarm_burn.audit_window(
                brain,
                c3,
                datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 12, 8, 0, 0, tzinfo=datetime.UTC),
            )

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
