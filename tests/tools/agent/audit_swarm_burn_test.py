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
            custom_thr = audit_swarm_burn._role_thresholds("custom-worker")
            assert custom_thr is not None
            self.assertEqual(custom_thr[0], 150_000)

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


if __name__ == "__main__":
    unittest.main()
