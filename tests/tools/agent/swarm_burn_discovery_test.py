from __future__ import annotations

import datetime
import json
import os
import pathlib
import tempfile
import unittest

from tools.agent import audit_swarm_burn, swarm_burn_discovery


class SwarmBurnDiscoveryTest(unittest.TestCase):
    """Verify strict CID discovery, pending queue consumption, and isolation."""

    def test_explicit_add_consumes_pending_and_subagent_cannot_steal_name(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord = "00000000-0000-0000-0000-000000000001"
            pw_cid = "f9be36a7-0000-0000-0000-000000000001"
            auditor_cid = "b73a0251-0000-0000-0000-000000000002"
            legacy_cid = "c84b1362-0000-0000-0000-000000000003"
            ts = "2026-12-07T23:50:00Z"
            fresh_epoch = datetime.datetime(
                2026, 12, 7, 23, 50, tzinfo=datetime.UTC
            ).timestamp()

            coord_log = brain / coord / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True)
            entries: list[dict[str, object]] = [
                {
                    "created_at": ts,
                    "input_tokens": 1_000,
                    "cache_read_tokens": 5_000,
                    "output_tokens": 100,
                    "model": "gemini-4-neon-high",
                    "tool_calls": [
                        {
                            "name": "swarm",
                            "arguments": {"action": "add", "name": "perf-watch-13"},
                        }
                    ],
                },
                {
                    "content": json.dumps(
                        {
                            "status": "added",
                            "name": "perf-watch-13",
                            "conversation_id": pw_cid,
                        }
                    )
                },
                {
                    "content": (
                        "Created the following subagent: "
                        + json.dumps(
                            {
                                "conversationId": auditor_cid,
                                "state": "added",
                                "name": "perf-watch-13",
                            }
                        )
                    )
                },
                {
                    "type": "SYSTEM_MESSAGE",
                    "content": f"sender={auditor_cid} audit done; member state added",
                },
                {
                    "type": "SYSTEM_MESSAGE",
                    "content": "system note without sender uuid",
                },
                {
                    "tool_calls": [
                        {
                            "name": "send_message",
                            "arguments": {"Recipient": auditor_cid},
                        },
                        {
                            "name": "send_message",
                            "arguments": {"Recipient": "unknown-cid"},
                        },
                    ]
                },
                {
                    "tool_calls": [
                        {
                            "name": "swarm",
                            "arguments": {"action": "add", "name": "coder-legacy"},
                        }
                    ]
                },
                {
                    "type": "SYSTEM_MESSAGE",
                    "content": f"sender={auditor_cid} state added member",
                },
                {"content": f"note mentioning existing member {auditor_cid}"},
                {"content": f"added member {legacy_cid}"},
            ]
            coord_log.write_text(
                "\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8"
            )

            for cid, fi, cr, model in (
                (pw_cid, 6_800, 30_000, "gemini-helium-low"),
                (auditor_cid, 16_000, 70_000, "gemini-3-pro-high"),
                (legacy_cid, 2_000, 8_000, "gemini-helium-high"),
            ):
                wlog = brain / cid / ".system_generated/logs/transcript.jsonl"
                wlog.parent.mkdir(parents=True)
                rows = [
                    {"type": "SYSTEM_MESSAGE", "content": f"sender={coord} task"},
                    {
                        "created_at": ts,
                        "input_tokens": fi,
                        "cache_read_tokens": cr,
                        "output_tokens": 200,
                        "model": model,
                        "tool_calls": ["not-a-dict"] if cid == legacy_cid else [],
                    },
                ]
                wlog.write_text(
                    "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
                )
                os.utime(wlog, (fresh_epoch, fresh_epoch))

            since_dt = datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC)
            until_dt = datetime.datetime(2026, 12, 8, 0, 0, tzinfo=datetime.UTC)
            cids, killed = audit_swarm_burn._discover_swarm_cids(brain, coord, since_dt)
            self.assertEqual(cids[pw_cid], "perf-watch-13")
            self.assertEqual(cids[auditor_cid], f"worker-{auditor_cid[:8]}")
            self.assertEqual(cids[legacy_cid], "coder-legacy")
            self.assertIn(auditor_cid, killed)
            self.assertNotIn(pw_cid, killed)
            self.assertNotIn(legacy_cid, killed)

            rep = audit_swarm_burn.audit_window(brain, coord, since_dt, until_dt)
            self.assertEqual(rep["by_agent"]["perf-watch-13"]["avg_ctx"], 36_800)
            self.assertEqual(rep["by_agent"]["perf-watch-13"]["disallowed_models"], [])
            self.assertEqual(
                rep["by_agent"][f"worker-{auditor_cid[:8]}"]["avg_ctx"], 86_000
            )
            self.assertEqual(rep["by_agent"]["coder-legacy"]["avg_ctx"], 10_000)

    def test_ignores_read_file_read_board_system_kill_and_handles_batch_double_quoted_args(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord = "00000000-0000-0000-0000-000000000001"
            phantom_cid = "44444444-4444-4444-4444-444444444444"
            req_cid = "55555555-5555-5555-5555-555555555555"
            quoted_sub_cid = "66666666-6666-6666-6666-666666666666"
            rev_cid = "77777777-7777-7777-7777-777777777777"
            extra_same_line_cid = "88888888-8888-8888-8888-888888888888"
            task1_cid = "99999999-0000-0000-0000-000000000001"
            task2_cid = "99999999-0000-0000-0000-000000000002"
            n1_cid = "aaaaaaaa-0000-0000-0000-000000000001"
            n2_cid = "aaaaaaaa-0000-0000-0000-000000000002"
            invalid_cid = "bbbbbbbb-0000-0000-0000-000000000001"
            after_invalid_cid = "bbbbbbbb-0000-0000-0000-000000000002"

            coord_log = brain / coord / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True)
            entries: list[dict[str, object]] = [
                # Double-JSON-encoded args + batch tasks / n>1 / invalid n.
                {
                    "tool_calls": [
                        {
                            "name": "swarm",
                            "arguments": {
                                "action": '"add"',
                                "name": '"perf-watch-9"',
                            },
                        },
                        {
                            "name": "swarm",
                            "arguments": {
                                "action": '"add"',
                                "name": '"shard"',
                                "tasks": '["a", "b"]',
                            },
                        },
                        {
                            "name": "swarm",
                            "arguments": {
                                "action": "add",
                                "name": "copy",
                                "n": 2,
                            },
                        },
                        {
                            "name": "swarm",
                            "arguments": {
                                "action": "add",
                                "name": "solo",
                                "n": "bad",
                            },
                        },
                        {
                            "name": "swarm",
                            "arguments": {
                                "action": "add",
                                "name": "badtasks",
                                "tasks": "{not-json",
                            },
                        },
                    ]
                },
                # Non-swarm read_file / run_command outputs with UUIDs & JSON text.
                {
                    "content": (
                        "Showing lines 1-50 of 100\n"
                        f'{{"status": "added", "name": "ghost", "conversationId": "{phantom_cid}"}}'
                    )
                },
                {
                    "content": (
                        "Command exited with code 0.\n\nCommand output:\n"
                        f"added member {phantom_cid}"
                    )
                },
                # SYSTEM_MESSAGE quoting kill JSON & Created the following subagent.
                {
                    "type": "SYSTEM_MESSAGE",
                    "content": (
                        "sender=00000000-0000-0000-0000-000000000099 "
                        '{"status": "killed", "name": "perf-watch-9"} '
                        f'Created the following subagent: {{"conversationId": "{quoted_sub_cid}"}}'
                    ),
                },
                # Created subagent message without conversationId field.
                {"content": "Created the following subagent: pending"},
                # read_board JSON with "board" + "request_id" + "messages" UUID.
                {
                    "content": json.dumps(
                        {
                            "board": "head",
                            "messages": [{"text": "added member note"}],
                            "request_id": req_cid,
                        }
                    )
                },
                # Reversed key order with Created At header + extra UUID on same line.
                {
                    "content": (
                        "Created At: 2026-12-07T23:50:00Z\n"
                        + json.dumps(
                            {
                                "conversation_id": rev_cid,
                                "status": "added",
                                "name": "perf-watch-9",
                                "peer": extra_same_line_cid,
                            }
                        )
                    )
                },
                # Batch tasks fallback mapping.
                {"content": f"added members {task1_cid} {task2_cid}"},
                # Batch n=2 fallback mapping.
                {"content": f"added members {n1_cid} {n2_cid}"},
                # Invalid explicit name consumes one pending entry ("solo").
                {
                    "content": json.dumps(
                        {
                            "status": "added",
                            "name": "BadName!",
                            "conversation_id": invalid_cid,
                        }
                    )
                },
                # Remaining pending entry ("badtasks") maps via fallback.
                {"content": f"added member {after_invalid_cid}"},
                # Explicit kill JSON without SYSTEM_MESSAGE kills copy-2.
                {"content": json.dumps({"status": "killed", "name": "copy-2"})},
            ]
            coord_log.write_text(
                "\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8"
            )

            since_dt = datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC)
            cids, killed = swarm_burn_discovery.discover_swarm_cids(
                brain, coord, since_dt
            )
            self.assertNotIn(phantom_cid, cids)
            self.assertNotIn(req_cid, cids)
            self.assertNotIn(quoted_sub_cid, cids)
            self.assertNotIn(extra_same_line_cid, cids)
            self.assertEqual(cids[rev_cid], "perf-watch-9")
            self.assertEqual(cids[task1_cid], "shard-1")
            self.assertEqual(cids[task2_cid], "shard-2")
            self.assertEqual(cids[n1_cid], "copy-1")
            self.assertEqual(cids[n2_cid], "copy-2")
            self.assertEqual(cids[invalid_cid], f"worker-{invalid_cid[:8]}")
            self.assertEqual(cids[after_invalid_cid], "badtasks")
            self.assertNotIn(rev_cid, killed)
            self.assertIn(n2_cid, killed)

    def test_json_and_payload_helper_edge_branches(self) -> None:
        self.assertIsNone(swarm_burn_discovery._parse_json_object(""))
        self.assertIsNone(swarm_burn_discovery._parse_json_object("plain text"))
        self.assertIsNone(swarm_burn_discovery._parse_json_object("{bad"))
        self.assertIsNone(swarm_burn_discovery._parse_json_object('"plain"'))
        self.assertIsNone(swarm_burn_discovery._parse_json_object('"{bad"'))
        self.assertIsNone(swarm_burn_discovery._parse_json_object("[1, 2]"))
        self.assertIsNone(swarm_burn_discovery._explicit_add_entry({"messages": []}))
        self.assertIsNone(
            swarm_burn_discovery._explicit_add_entry({"status": "posted"})
        )
        self.assertIsNone(swarm_burn_discovery._explicit_add_entry({"status": "added"}))
        self.assertIsNone(
            swarm_burn_discovery._explicit_add_entry(
                {"status": "added", "name": "lane-1", "conversation_id": "not-a-uuid"}
            )
        )
        self.assertIsNone(
            swarm_burn_discovery._explicit_killed_name(
                {"status": "killed", "name": "Bad!"}
            )
        )
        self.assertEqual(
            swarm_burn_discovery._expand_add_names({"n": 1}, "lane"), ["lane"]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord = "00000000-0000-0000-0000-000000000001"
            cids, killed = swarm_burn_discovery.discover_swarm_cids(
                brain, coord, datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC)
            )
            self.assertEqual(cids, {coord: "coordinator"})
            self.assertEqual(killed, set())

    def test_round2_headers_user_planner_guards_markdown_board_double_tasks_and_full_log(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord = "00000000-0000-0000-0000-000000000001"
            read_sub_cid = "11111111-1111-1111-1111-111111111111"
            user_cid = "22222222-2222-2222-2222-222222222222"
            planner_cid = "33333333-3333-3333-3333-333333333333"
            table_cid = "44444444-4444-4444-4444-444444444444"
            renamed_cid = "55555555-5555-5555-5555-555555555555"
            stale_compact_cid = "66666666-6666-6666-6666-666666666666"
            t1_cid = "77777777-0000-0000-0000-000000000001"
            t2_cid = "77777777-0000-0000-0000-000000000002"
            logs_dir = brain / coord / ".system_generated/logs"
            logs_dir.mkdir(parents=True)

            # Compact transcript has stale entry; transcript_full.jsonl must win.
            (logs_dir / "transcript.jsonl").write_text(
                json.dumps(
                    {
                        "content": json.dumps(
                            {
                                "status": "added",
                                "name": "stale-compact",
                                "conversation_id": stale_compact_cid,
                            }
                        )
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            full_entries: list[dict[str, object]] = [
                {
                    "tool_calls": [
                        {
                            "name": "swarm",
                            "arguments": {"action": "add", "name": "perf-watch"},
                        },
                        {
                            "name": "swarm",
                            "arguments": {
                                "action": "add",
                                "name": "dt",
                                "tasks": json.dumps('["one", "two"]'),
                            },
                        },
                    ]
                },
                # Header-prefixed read_file/run_command quoting Created the following subagent & add JSON.
                {
                    "content": (
                        "Created At: 2026-12-07T23:50:00Z\n"
                        "Completed At: 2026-12-07T23:50:01Z\n"
                        "Showing lines 1-20 of 80\n"
                        f'Created the following subagent: {{"conversationId": "{read_sub_cid}"}}\n'
                        f'{{"status": "added", "name": "ghost", "conversation_id": "{read_sub_cid}"}}'
                    )
                },
                # USER_INPUT and PLANNER_RESPONSE quoting add/kill JSON.
                {
                    "type": "USER_INPUT",
                    "content": json.dumps(
                        {
                            "status": "added",
                            "name": "from-user",
                            "conversation_id": user_cid,
                        }
                    ),
                },
                {
                    "type": "PLANNER_RESPONSE",
                    "content": json.dumps(
                        {
                            "status": "killed",
                            "name": "perf-watch-1",
                            "conversation_id": planner_cid,
                        }
                    ),
                },
                # Markdown read_board rows with head: #... and | member | must not trigger fallback.
                {
                    "content": (
                        "Created At: 2026-12-07T23:50:02Z\n"
                        f"head: #778\n| member | state |\n| x | {table_cid} |"
                    )
                },
                {
                    "content": f"note | member | {table_cid} added",
                },
                # Host-renamed explicit add ("perf-watch" -> "perf-watch-1") pops "perf-watch".
                {
                    "content": json.dumps(
                        {
                            "status": "added",
                            "name": "perf-watch-1",
                            "conversation_id": renamed_cid,
                        }
                    )
                },
                # Remaining pending names are double-encoded tasks: dt-1, dt-2.
                {"content": f"added members {t1_cid} {t2_cid}"},
            ]
            (logs_dir / "transcript_full.jsonl").write_text(
                "\n".join(json.dumps(e) for e in full_entries) + "\n", encoding="utf-8"
            )

            since_dt = datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC)
            cids, killed = swarm_burn_discovery.discover_swarm_cids(
                brain, coord, since_dt
            )
            self.assertNotIn(stale_compact_cid, cids)
            self.assertNotIn(read_sub_cid, cids)
            self.assertNotIn(user_cid, cids)
            self.assertNotIn(planner_cid, cids)
            self.assertNotIn(table_cid, cids)
            self.assertEqual(cids[renamed_cid], "perf-watch-1")
            self.assertEqual(cids[t1_cid], "dt-1")
            self.assertEqual(cids[t2_cid], "dt-2")
            self.assertEqual(killed, set())


if __name__ == "__main__":
    unittest.main()
