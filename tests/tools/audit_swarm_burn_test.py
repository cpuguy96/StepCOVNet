"""Unit tests for ``tools.audit_swarm_burn``."""

from __future__ import annotations

import datetime
import json
import pathlib
import tempfile
import unittest

from tools import audit_swarm_burn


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
                            "model": "gemini-4-hydrogen-high",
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
                            "model": "gemini-4-hydrogen-high",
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


if __name__ == "__main__":
    unittest.main()
