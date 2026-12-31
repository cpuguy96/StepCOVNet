from __future__ import annotations

import datetime
import json
import os
import pathlib
import tempfile
import unittest

from tools.agent import audit_swarm_burn, rsi_burn_policy, rsi_hook, rsi_hook_helpers


class RsiBurnPolicyTest(unittest.TestCase):
    """Covers role thresholds, polling classification, and context-budget hook."""

    def test_role_thresholds_and_arg_extraction(self) -> None:
        self.assertIsNone(rsi_burn_policy.role_thresholds("coordinator"))
        self.assertEqual(rsi_burn_policy.role_thresholds("perf-watch-5")[0], 90_000)  # type: ignore[index]
        self.assertEqual(rsi_burn_policy.role_thresholds("monitor-4")[0], 90_000)  # type: ignore[index]
        self.assertEqual(rsi_burn_policy.role_thresholds("lane-tpu-2")[0], 120_000)  # type: ignore[index]
        self.assertEqual(rsi_burn_policy.role_thresholds("coder-perf-8")[0], 220_000)  # type: ignore[index]
        self.assertEqual(rsi_burn_policy.role_thresholds("researcher-2")[0], 250_000)  # type: ignore[index]
        self.assertEqual(rsi_burn_policy.role_thresholds("worker-abc")[0], 150_000)  # type: ignore[index]

        self.assertEqual(
            rsi_burn_policy.extract_tool_args({"args": {"Action": "kill"}}),
            {"Action": "kill"},
        )
        self.assertEqual(
            rsi_burn_policy.extract_tool_args({"arguments": '{"Action": "status"}'}),
            {"Action": "status"},
        )
        self.assertEqual(rsi_burn_policy.extract_tool_args({"arguments": "bad{"}), {})
        self.assertEqual(rsi_burn_policy.extract_tool_args({"arguments": "[1, 2]"}), {})
        self.assertEqual(rsi_burn_policy.extract_tool_args({}), {})

    def test_polling_tracker_distinguishes_watchdogs_cleanups_and_real_polling(
        self,
    ) -> None:
        tracker = rsi_burn_policy.PollingTracker()
        # Non-polling tools ignored.
        self.assertFalse(tracker.record({"name": "run_command", "args": {}}))
        # Cleanup & inventory manage_task actions are NOT polling.
        self.assertFalse(
            tracker.record({"name": "manage_task", "args": {"Action": '"kill"'}})
        )
        self.assertFalse(
            tracker.record({"name": "manage_task", "args": {"Action": "list"}})
        )
        # Status / missing Action IS polling.
        self.assertTrue(
            tracker.record({"name": "manage_task", "args": {"Action": "status"}})
        )
        self.assertTrue(tracker.record({"name": "manage_task"}))
        # Standing cron is NOT polling.
        self.assertFalse(
            tracker.record(
                {"name": "schedule", "args": {"CronExpression": "*/15 * * * *"}}
            )
        )
        # First bounded TimerCondition watchdog (300 <= dur < 600) is NOT polling.
        self.assertFalse(
            tracker.record(
                {
                    "name": "schedule",
                    "args": {
                        "DurationSeconds": "300",
                        "TimerCondition": "cid/task-1",
                    },
                }
            )
        )
        # Re-arming the SAME target at <600s IS polling.
        self.assertTrue(
            tracker.record(
                {
                    "name": "schedule",
                    "args": {
                        "DurationSeconds": 450,
                        "TimerCondition": "cid/task-1",
                    },
                }
            )
        )
        # Long bounded TimerCondition watchdogs (>=600s) allow up to 3 arms per target; 4th IS polling.
        for _ in range(rsi_burn_policy.MAX_FREE_LONG_WATCHDOG_ARMS):
            self.assertFalse(
                tracker.record(
                    {
                        "name": "schedule",
                        "args": {
                            "DurationSeconds": 600,
                            "TimerCondition": "cid/task-long",
                        },
                    }
                )
            )
        self.assertTrue(
            tracker.record(
                {
                    "name": "schedule",
                    "args": {
                        "DurationSeconds": 600,
                        "TimerCondition": "cid/task-long",
                    },
                }
            )
        )
        # Short (<300s) TimerCondition watchdog IS polling.
        self.assertTrue(
            tracker.record(
                {
                    "name": "schedule",
                    "args": {
                        "DurationSeconds": 120,
                        "TimerCondition": "cid/task-2",
                    },
                }
            )
        )
        # Long unconditioned cooldown (>=600s) allows up to 2 retries; 3rd counts as polling.
        for _ in range(2):
            self.assertFalse(
                tracker.record({"name": "schedule", "args": {"DurationSeconds": 600}})
            )
        self.assertTrue(
            tracker.record({"name": "schedule", "args": {"DurationSeconds": 600}})
        )
        # Short/invalid unconditioned schedule counts as polling.
        self.assertTrue(
            tracker.record({"name": "schedule", "args": {"DurationSeconds": ""}})
        )
        self.assertTrue(
            tracker.record(
                {"name": "schedule", "args": {"DurationSeconds": "not-an-int"}}
            )
        )
        self.assertTrue(
            tracker.record({"name": "schedule", "args": {"DurationSeconds": '"bad\\"'}})
        )
        self.assertEqual(tracker.poll_calls, 9)

    def test_detect_context_budget_warning_and_live_pre_invocation_hook(self) -> None:
        # Missing/empty path returns None cleanly.
        self.assertIsNone(rsi_burn_policy.detect_worker_role_from_transcript(""))
        self.assertIsNone(
            rsi_burn_policy.detect_worker_role_from_transcript("/no/such/file.jsonl")
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Non-swarm user chat returns None.
            user_tp = root / "user.jsonl"
            user_tp.write_text(
                json.dumps({"type": "USER_INPUT", "content": "hello"}) + "\n",
                encoding="utf-8",
            )
            self.assertIsNone(
                rsi_burn_policy.detect_context_budget_warning(str(user_tp), [])
            )

            # Coordinator spawning a worker with "You are `perf-watch`" in Turn-1
            # PLANNER_RESPONSE (plus non-dict/bad JSON/GENERIC rows) must NOT
            # misclassify coordinator as perf-watch!
            coord_spawn_tp = root / "coord_spawn.jsonl"
            coord_spawn_tp.write_text(
                "\n".join(
                    [
                        "not-json-ignored",
                        "[1, 2, 3]",
                        json.dumps({"type": "USER_INPUT", "content": "/swarm go"}),
                        json.dumps(
                            {
                                "type": "GENERIC",
                                "content": "You are `lane-gpu-2` quoted in tool output",
                            }
                        ),
                        json.dumps(
                            {
                                "type": "PLANNER_RESPONSE",
                                "content": "You are `perf-watch-1` brief text",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertIsNone(
                rsi_burn_policy.detect_worker_role_from_transcript(str(coord_spawn_tp))
            )

            # Coordinator role is exempt (returns None).
            coord_tp = root / "coord.jsonl"
            coord_tp.write_text(
                json.dumps({"type": "SYSTEM", "content": "You are `coordinator`."})
                + "\n",
                encoding="utf-8",
            )
            self.assertIsNone(
                rsi_burn_policy.detect_context_budget_warning(
                    str(coord_tp), [{"step_index": 1, "input_tokens": 999_999}]
                )
            )
            # Non-file directory returns None cleanly.
            dir_tp = root / "dir_not_file"
            dir_tp.mkdir()
            self.assertIsNone(
                rsi_burn_policy.detect_worker_role_from_transcript(str(dir_tp))
            )
            # Broken symlink triggers OSError inside open() without chmod/root issues.
            broken_tp = root / "broken.jsonl"
            broken_tp.symlink_to(root / "does_not_exist.jsonl")
            self.assertIsNone(
                rsi_burn_policy.detect_worker_role_from_transcript(str(broken_tp))
            )

            # Coder crossing 85% of 220K (187K) triggers PreInvocation hook once.
            worker_tp = root / "worker.jsonl"
            rows = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "content": "You are `coder-perf-9` on the swarm board.",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "input_tokens": 5_000,
                    "cache_read_tokens": 100_000,
                },
            ]
            worker_tp.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            self.assertIsNone(
                rsi_burn_policy.detect_context_budget_warning(str(worker_tp), rows)
            )
            # Rows without tokens return None.
            self.assertIsNone(
                rsi_burn_policy.detect_context_budget_warning(
                    str(worker_tp), [{"step_index": 0, "type": "GENERIC"}]
                )
            )

            # Now cross 85% cap (195K >= 187K) -> PreInvocation injects warning.
            rows.append(
                {
                    "step_index": 5,
                    "type": "PLANNER_RESPONSE",
                    "input_tokens": 15_000,
                    "cache_read_tokens": 180_000,
                }
            )
            worker_tp.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            payload = {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-budget-test",
                "transcriptPath": str(worker_tp),
                "artifactDirectoryPath": str(root / "art"),
            }
            out1 = rsi_hook.dispatch_hook(payload)
            steps1 = out1.get("injectSteps") or []
            self.assertEqual(len(steps1), 1)
            msg = steps1[0]["systemMessage"]["systemMessage"]
            self.assertIn("[RSI-HOOK:CONTEXT-BUDGET", msg)
            self.assertIn("role=coder-perf-9", msg)
            self.assertIn("ctx=195K/220K", msg)

            # Re-invoking at same step does not duplicate warning.
            out2 = rsi_hook.dispatch_hook(payload)
            self.assertEqual(out2, {})

    def test_completed_subagent_and_refined_poll_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            brain = pathlib.Path(tmpdir)
            coord = "00000000-0000-0000-0000-000000000001"
            done_sub = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
            lane_cid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
            ts = "2026-12-07T23:50:00Z"

            coord_log = brain / coord / ".system_generated/logs/transcript.jsonl"
            coord_log.parent.mkdir(parents=True)
            coord_entries = [
                {
                    "created_at": ts,
                    "input_tokens": 500,
                    "cache_read_tokens": 5_000,
                    "output_tokens": 100,
                    "model": "gemini-4-neon-xhigh",
                    "tool_calls": [
                        {
                            "name": "swarm",
                            "args": {"action": "add", "name": "lane-tpu-2"},
                        },
                        {"name": "invoke_subagent", "args": {"Model": "pro"}},
                    ],
                },
                {
                    "content": json.dumps(
                        {
                            "status": "added",
                            "name": "lane-tpu-2",
                            "conversation_id": lane_cid,
                        }
                    )
                },
                {
                    "content": (
                        "Created the following subagent:\n"
                        + json.dumps({"conversationId": done_sub})
                    )
                },
                {
                    "tool_calls": [
                        {
                            "name": "send_message",
                            "args": {"Recipient": done_sub, "Message": "follow-up"},
                        },
                        {
                            "name": "send_message",
                            "args": {"Recipient": "unknown-cid", "Message": "noop"},
                        },
                        "non-dict-tc-ignored",
                    ]
                },
                {
                    "type": "SYSTEM_MESSAGE",
                    "content": "notice without sender uuid",
                },
                {
                    "type": "SYSTEM_MESSAGE",
                    "content": f"[Message] sender={done_sub} content=VERDICT: CLEAN",
                },
            ]
            coord_log.write_text(
                "\n".join(json.dumps(e) for e in coord_entries) + "\n", encoding="utf-8"
            )

            sub_log = brain / done_sub / ".system_generated/logs/transcript.jsonl"
            sub_log.parent.mkdir(parents=True)
            sub_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "SYSTEM_MESSAGE",
                                "content": f"sender={coord} audit",
                            }
                        ),
                        json.dumps(
                            {
                                "created_at": ts,
                                "input_tokens": 164_000,
                                "cache_read_tokens": 0,
                                "output_tokens": 500,
                                "model": "gemini-4-neon-high",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            fresh_epoch = datetime.datetime(
                2026, 12, 7, 23, 55, tzinfo=datetime.UTC
            ).timestamp()
            os.utime(sub_log, (fresh_epoch, fresh_epoch))

            lane_full = (
                brain / lane_cid / ".system_generated/logs/transcript_full.jsonl"
            )
            lane_full.parent.mkdir(parents=True)
            lane_entries = [
                {
                    "created_at": ts,
                    "input_tokens": 2_000,
                    "cache_read_tokens": 20_000,
                    "output_tokens": 100,
                    "model": "gemini-helium-low",
                    "tool_calls": [
                        "non-dict-entry",
                        {"name": "manage_task", "args": {"Action": "kill"}},
                        {
                            "name": "schedule",
                            "args": {
                                "DurationSeconds": 600,
                                "TimerCondition": f"{lane_cid}/task-1",
                            },
                        },
                        {"name": "manage_task", "args": {"Action": "status"}},
                    ],
                }
            ]
            lane_full.write_text(
                "\n".join(json.dumps(e) for e in lane_entries) + "\n", encoding="utf-8"
            )

            rep = audit_swarm_burn.audit_window(
                brain,
                coord,
                datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 12, 8, 0, 0, tzinfo=datetime.UTC),
            )
            self.assertGreater(rep["totals"]["neon_worker_eq_per_hr"], 0)
            self.assertEqual(rep["totals"]["active_neon_workers"], [])
            self.assertEqual(rep["by_agent"]["lane-tpu-2"]["poll_calls"], 1)
            warn_text = "\n".join(rep["warnings"])
            self.assertNotIn(f"worker-{done_sub[:8]}", warn_text)
            self.assertIn("lane-tpu-2 used 1 schedule/manage_task polling", warn_text)

            # Re-engaging done_sub via double-encoded send_message Recipient (without
            # a subsequent SYSTEM_MESSAGE) reactivates it in active_neon_workers.
            with coord_log.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "tool_calls": [
                                {
                                    "name": "send_message",
                                    "args": {
                                        "Recipient": f'"{done_sub}"',
                                        "Message": "re-check",
                                    },
                                }
                            ]
                        }
                    )
                    + "\n"
                )
            rep2 = audit_swarm_burn.audit_window(
                brain,
                coord,
                datetime.datetime(2026, 12, 7, 23, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 12, 8, 0, 0, tzinfo=datetime.UTC),
            )
            self.assertEqual(
                rep2["totals"]["active_neon_workers"], [f"worker-{done_sub[:8]}"]
            )
            self.assertIn(
                f"worker-{done_sub[:8]} cold_miss=164K", "\n".join(rep2["warnings"])
            )

    def test_no_receipt_theater_blocks_swarm_wait_until_active_tool_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            coord_tp = root / "coord.jsonl"
            board_warn_payload = json.dumps(
                {
                    "messages": [
                        {
                            "seq": 355,
                            "agent": "perf-watch-5",
                            "text": (
                                "@coordinator 15m telemetry:\n"
                                "Warns: [META-WARN: git_push_overdue]; "
                                "[STALE-AXIS] train_tpu; [BURN-WARN] lane-tpu-2 24 polling; "
                                "[BURN-WARN] duplicate tag; [WARN] slow epoch"
                            ),
                        },
                        {
                            "seq": 356,
                            "agent": "coordinator",
                            "text": "Receipt quoting [BURN-WARN] ignored",
                        },
                    ],
                    "head": 356,
                }
            )
            rows = [
                {"step_index": 0, "type": "USER_INPUT", "content": "/swarm go"},
                # Orphan GENERIC row before any PLANNER_RESPONSE (empty pending_tools) -> ignored!
                {"step_index": 0, "type": "GENERIC", "content": board_warn_payload},
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "run_command", "args": {"CommandLine": "ls"}}
                    ],
                },
                {
                    "step_index": 2,
                    "type": "GENERIC",
                    "content": board_warn_payload,
                },
                {
                    "step_index": 6,
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"id": "c-rf", "name": "read_file", "args": {"Path": "f.json"}},
                        {"id": "c-rb", "name": "read_board", "args": {"since": 354}},
                        "non-dict-ignored",
                    ],
                },
                # Out-of-order read_file result containing board JSON must NOT trigger!
                {
                    "step_index": 7,
                    "type": "GENERIC",
                    "tool_call_id": "c-rf",
                    "content": board_warn_payload,
                },
                {
                    "step_index": 8,
                    "type": "GENERIC",
                    "tool_call_id": "c-rb",
                    "content": f"Created At: 2026-12-29\n{board_warn_payload}",
                },
                # Receipt theater: only post_message after warning (NO diagnostic/fix tool!)
                {
                    "step_index": 9,
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "post_message", "args": {"text": "Receipt: old polls"}}
                    ],
                },
            ]
            coord_tp.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

            # 1) PreInvocation injects SWARM-TELEMETRY-WARN once (deduplicated).
            pre_payload = {
                "hookEventName": "PreInvocation",
                "conversationId": "coord-receipt-test",
                "transcriptPath": str(coord_tp),
                "artifactDirectoryPath": str(root / "art"),
            }
            pre1 = rsi_hook.dispatch_hook(pre_payload)
            self.assertEqual(len(pre1.get("injectSteps") or []), 1)
            self.assertIn(
                "[RSI-HOOK:SWARM-TELEMETRY-WARN",
                pre1["injectSteps"][0]["systemMessage"]["systemMessage"],
            )
            self.assertEqual(rsi_hook.dispatch_hook(pre_payload), {})

            # 2) PreToolUse(swarm_wait) DENIES receipt theater!
            wait_payload = {
                "hookEventName": "PreToolUse",
                "transcriptPath": str(coord_tp),
                "toolCall": {"name": "swarm_wait", "args": {"since": 356}},
            }
            res_deny = rsi_hook.dispatch_hook(wait_payload)
            self.assertEqual(res_deny["decision"], "deny")
            self.assertIn("[RSI-HOOK:NO-RECEIPT-THEATER", res_deny["reason"])
            self.assertIn("BURN_WARN", res_deny["reason"])
            self.assertIn("STALE_AXIS", res_deny["reason"])

            # 3) Running a concrete diagnostic/fix tool clears the gate -> ALLOW!
            #    AND re-reading already-remediated seq=355 MUST NOT re-trigger!
            rows.extend(
                [
                    {
                        "step_index": 10,
                        "type": "PLANNER_RESPONSE",
                        "tool_calls": [
                            {
                                "id": "c-fix",
                                "name": "run_command",
                                "args": {
                                    "CommandLine": "python scripts/audit_swarm_burn.py"
                                },
                            },
                            {
                                "id": "c-msg",
                                "name": "post_message",
                                "args": {"text": "fixed"},
                            },
                        ],
                    },
                    {
                        "step_index": 11,
                        "type": "GENERIC",
                        "tool_call_id": "c-fix",
                        "content": "Command exited with code 0.",
                    },
                    {
                        "step_index": 12,
                        "type": "GENERIC",
                        "tool_call_id": "c-msg",
                        "content": '{"status":"posted","seq":357}',
                    },
                    {
                        "step_index": 13,
                        "type": "PLANNER_RESPONSE",
                        "tool_calls": [{"name": "read_board", "args": {"since": 350}}],
                    },
                    {
                        "step_index": 14,
                        "type": "GENERIC",
                        "content": board_warn_payload,
                    },
                ]
            )
            coord_tp.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            res_allow = rsi_hook.dispatch_hook(wait_payload)
            self.assertEqual(res_allow, {"decision": "allow"})

            # Parallel [run_command, post_message] maps step 11 -> run_command (active!)
            # and step 12 -> post_message (passive).
            name_map = rsi_hook_helpers.latest_tool_name_by_step(rows)
            self.assertEqual(name_map[11], "run_command")
            self.assertEqual(name_map[12], "post_message")
            # Out-of-order FIFO + fallback coverage on latest_tool_name_by_step.
            self.assertEqual(
                rsi_hook_helpers.latest_tool_name_by_step(
                    [
                        {
                            "step_index": 0,
                            "type": "PLANNER_RESPONSE",
                            "tool_calls": [
                                {"id": "a", "name": "read_file"},
                                {"id": "b", "name": ""},
                            ],
                        },
                        {"step_index": 1, "type": "GENERIC", "tool_call_id": "b"},
                        {"step_index": 2, "type": "GENERIC"},
                        {"step_index": 3, "type": "GENERIC"},
                        {"step_index": "bad", "type": "GENERIC"},
                    ]
                ),
                {1: "", 2: "read_file", 3: "read_file"},
            )

            # 4) Non-coordinator swarm workers are NEVER blocked on swarm_wait.
            worker_tp = root / "worker_lane.jsonl"
            worker_rows = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "content": "You are `lane-gpu-3`.",
                },
                {
                    "step_index": 1,
                    "type": "GENERIC",
                    "content": board_warn_payload,
                },
            ]
            worker_tp.write_text(
                "\n".join(json.dumps(r) for r in worker_rows) + "\n", encoding="utf-8"
            )
            self.assertEqual(
                rsi_hook.dispatch_hook(
                    {
                        "hookEventName": "PreToolUse",
                        "transcriptPath": str(worker_tp),
                        "toolCall": {"name": "swarm_wait", "args": {"since": 356}},
                    }
                ),
                {"decision": "allow"},
            )
            # Non-GENERIC, malformed, & clean perf-watch rows return empty cleanly.
            for bad_content in (
                "not json at all",
                '{"foo": 1}',
                '{"messages": "not-a-list"}',
                '["messages"]',
                '{"messages": [bad json',
                f"Showing lines 1-20 of 20\n{board_warn_payload}",
            ):
                self.assertEqual(
                    rsi_burn_policy.detect_board_telemetry_warnings(
                        {"type": "GENERIC", "content": bad_content}
                    ),
                    ([], -1),
                )
            self.assertEqual(
                rsi_burn_policy.detect_board_telemetry_warnings(
                    {"type": "PLANNER_RESPONSE", "content": board_warn_payload}
                ),
                ([], -1),
            )
            self.assertEqual(
                rsi_burn_policy.detect_board_telemetry_warnings(
                    {
                        "type": "GENERIC",
                        "content": json.dumps(
                            {
                                "messages": [
                                    {
                                        "seq": 999,
                                        "agent": "perf-watch-5",
                                        "text": "all green",
                                    },
                                    {
                                        "seq": 500,
                                        "agent": "perf-watch-5",
                                        "text": "[BURN-WARN] a",
                                    },
                                    {
                                        "seq": 400,
                                        "agent": "perf-watch-5",
                                        "text": "[BURN-WARN] b",
                                    },
                                ]
                            }
                        ),
                    }
                ),
                (["BURN_WARN"], 500),
            )

            # Regex fragment quoted in a subagent prompt must not be parsed as a role.
            regex_tp = root / "regex_role.jsonl"
            regex_tp.write_text(
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "content": "Check regex: You are `([^`]+)` in transcript.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertIsNone(
                rsi_burn_policy.detect_worker_role_from_transcript(str(regex_tp))
            )

    def test_board_telemetry_ignores_zero_count_and_negated_tags(self) -> None:
        def _detect(text: str) -> tuple[list[str], int]:
            return rsi_burn_policy.detect_board_telemetry_warnings(
                {
                    "type": "GENERIC",
                    "content": json.dumps(
                        {
                            "messages": [
                                {"seq": 878, "agent": "perf-watch-15", "text": text}
                            ]
                        }
                    ),
                }
            )

        negated_lines = (
            "Alarms: NONE (`0` `[BURN-WARN]`, `0` `[STALE-AXIS]`, Meta-Audit OK)",
            "0 [STALE-AXIS]",
            "0x [WARN]",
            "no [WARN]",
            "zero [BURN-WARN]",
            "none [OVERTRAIN-WARN]",
            "NO [BLOCK]",
            "Status: 0 [BURN-WARN]; 0 [STALE-AXIS]",
            "[BURN-WARN]=0",
            "[BURN-WARN] = 0",
            "[STALE-AXIS]: 0",
            "[STALE-AXIS]: 0, ok",
            "[STALE-AXIS]: 0)",
            "[STALE-AXIS]: 0; healthy",
            "[STALE-AXIS]: 0.",
            "[WARN]: none",
            "[WARN]: clear",
            "`[WARN]` `: none`",
            "`[STALE-AXIS]` `: 0`",
            "0 `[BURN-WARN]`",
            "0 **[BURN-WARN]**",
            "**0** **[BURN-WARN]**",
            "**[STALE-AXIS]**: 0",
            "0 [BURN-WARN] and 0 [STALE-AXIS]",
            "[BURN-WARN]=0, ok",
            "[BURN-WARN]=0)",
            "[WARN]: none, ok",
            "[WARN]: clear;",
            "[STALE-AXIS]: `0`",
            "[STALE-AXIS]: **0**",
            "[BURN-WARN]=`0`",
            "[WARN]: **clear**",
            "| 0 [WARN] |",
            "- 0 [WARN]",
            "Alarms: 0 [WARN]",
            "Warns: none [WARN]",
            "Warnings: zero [BURN-WARN]",
            "[WARN]: clear | ok",
        )
        for line in negated_lines:
            with self.subTest(negated=line):
                self.assertEqual(_detect(line), ([], -1))

        active_cases = (
            ("10 [BURN-WARN]", ["BURN_WARN"]),
            ("`10` `[BURN-WARN]`", ["BURN_WARN"]),
            ("[STALE-AXIS]: 0.00 bps", ["STALE_AXIS"]),
            ("[STALE-AXIS]: 0.5", ["STALE_AXIS"]),
            ("[BURN-WARN]=0.5", ["BURN_WARN"]),
            ("[BURN-WARN]=01", ["BURN_WARN"]),
            ("[STALE-AXIS]: 0 bps drift", ["STALE_AXIS"]),
            ("[STALE-AXIS]=0 bps", ["STALE_AXIS"]),
            ("[PERF WARNING]=0% GPU util", ["PERF_OR_BLOCK_WARN"]),
            ("[WARN]: clear stale lock", ["PERF_OR_BLOCK_WARN"]),
            ("[BLOCK]: clear hung worker", ["PERF_OR_BLOCK_WARN"]),
            ("[WARN]: none of the workers responded", ["PERF_OR_BLOCK_WARN"]),
            ("cuda:0 [PERF WARNING]", ["PERF_OR_BLOCK_WARN"]),
            ("0/0 [WARN]", ["PERF_OR_BLOCK_WARN"]),
            ("GPU 0 [PERF WARNING] stalled", ["PERF_OR_BLOCK_WARN"]),
            ("GPU 0 [PERF WARNING]", ["PERF_OR_BLOCK_WARN"]),
            ("GPU 0 [PERF WARNING], util=0%", ["PERF_OR_BLOCK_WARN"]),
            ("GPU 0 [PERF WARNING] and GPU 1 stalled", ["PERF_OR_BLOCK_WARN"]),
            ("0 [PERF WARNING], util=0%", ["PERF_OR_BLOCK_WARN"]),
            ("0 [PERF WARNING] and GPU 1 stalled", ["PERF_OR_BLOCK_WARN"]),
            ("step 0 [WARN]", ["PERF_OR_BLOCK_WARN"]),
            ("step 0 [WARN] NaN", ["PERF_OR_BLOCK_WARN"]),
            ("gpu_util: 0 [PERF WARNING]", ["PERF_OR_BLOCK_WARN"]),
            ("gpu_util: 0 [PERF WARNING] idle", ["PERF_OR_BLOCK_WARN"]),
            ("heartbeat: none [BLOCK]", ["PERF_OR_BLOCK_WARN"]),
            ("heartbeat: none [BLOCK] worker dead", ["PERF_OR_BLOCK_WARN"]),
            ("lane-0 [WARN]", ["PERF_OR_BLOCK_WARN"]),
            ("0 [STALE-AXIS], 1 [BURN-WARN]", ["BURN_WARN"]),
            ("0 [BURN-WARN] ... [BURN-WARN] coder-1", ["BURN_WARN"]),
            ("[META-WARN: git_push_overdue]", ["META_WARN"]),
            ("0\n[BURN-WARN] next line", ["BURN_WARN"]),
            ("[STALE-AXIS]\n: 0", ["STALE_AXIS"]),
            ("0.5 [WARN] slow step", ["PERF_OR_BLOCK_WARN"]),
        )
        for line, expected in active_cases:
            with self.subTest(active=line):
                self.assertEqual(_detect(line), (expected, 878))


if __name__ == "__main__":
    unittest.main()
