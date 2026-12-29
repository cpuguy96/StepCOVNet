from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

from tools.agent import rsi_hang_guard, rsi_hook

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _write_transcript(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_has_unwrapped_wsl_exe_and_pre_tool_use_guard() -> None:
    for bad_cmd in (
        '"/mnt/c/Program Files/GitHub CLI/gh.exe" auth status',
        "git status && '/mnt/c/Program Files/GitHub CLI/gh.exe' auth status",
        "FOO=1 /mnt/c/Windows/System32/cmd.exe /c dir",
        'env -u FOO "/mnt/d/tools/gh.exe" pr view',
        'env --unset=FOO "/mnt/d/tools/gh.exe" pr view',
        r"/mnt/c/Program\ Files/GitHub\ CLI/gh.exe auth status",
        "command /mnt/c/tools/git-credential-manager.exe --version",
        '"/mnt/c/Program Files/GitHub CLI/gh.exe" "unclosed',
        'FOO="a\nb" /mnt/c/tools/gh.exe',
    ):
        assert rsi_hang_guard.has_unwrapped_wsl_exe(bad_cmd) is True, bad_cmd
        out = rsi_hook.dispatch_hook(
            {
                "hookEventName": "PreToolUse",
                "toolCall": {"name": "run_command", "args": {"CommandLine": bad_cmd}},
            }
        )
        assert out["decision"] == "deny"
        assert "WSL-EXE-TIMEOUT" in out["reason"]

    for ok_cmd in (
        'timeout --kill-after=5 15 "/mnt/c/Program Files/GitHub CLI/gh.exe" auth status',
        'FOO=1 /usr/bin/timeout 10 "/mnt/c/Program Files/Git/mingw64/bin/git-credential-manager.exe" --version',
        'echo "/mnt/c/Program Files/GitHub CLI/gh.exe"',
        'command -v "/mnt/c/Program Files/GitHub CLI/gh.exe"',
        "command -V /mnt/c/tools/gh.exe",
        "python3 -c \"print('/mnt/c/foo.exe')\"",
        "\"'/mnt/c/tools/gh.exe'\"",
        "FOO=1 ",
        "   ",
    ):
        assert rsi_hang_guard.has_unwrapped_wsl_exe(ok_cmd) is False, ok_cmd
        out = rsi_hook.dispatch_hook(
            {
                "hookEventName": "PreToolUse",
                "toolCall": {"name": "run_command", "args": {"CommandLine": ok_cmd}},
            }
        )
        assert out["decision"] == "allow"

    # ReDoS regression guard (CodeQL py/redos alert #51): adversarial repeated '\\!'
    # input must finish in linear time (<0.5s even under coverage tracing; old regex
    # already took ~4s at N=25).
    t0 = time.monotonic()
    assert (
        rsi_hang_guard.has_unwrapped_wsl_exe("/mnt/c/" + r"\!" * 2000 + ".x") is False
    )
    assert (time.monotonic() - t0) < 0.5


def test_parse_helpers_handle_raw_json_and_malformed_values() -> None:
    assert rsi_hang_guard._unquote(None) == ""
    assert rsi_hang_guard._unquote('"hello"') == "hello"
    assert rsi_hang_guard._unquote('"bad\\x"') == "bad\\x"
    assert rsi_hang_guard._unquote("plain") == "plain"
    assert rsi_hang_guard._parse_int(None) is None
    assert rsi_hang_guard._parse_int("not-an-int") is None
    assert rsi_hang_guard._parse_int('"120"') == 120
    assert rsi_hang_guard._parse_bool(True) is True
    assert rsi_hang_guard._parse_bool('"true"') is True
    assert rsi_hang_guard._parse_bool("false") is False
    assert rsi_hang_guard._parse_str_list(["a", " ", "b"]) == ["a", "b"]
    assert rsi_hang_guard._parse_str_list('["sub-1", "sub-2"]') == ["sub-1", "sub-2"]
    assert rsi_hang_guard._parse_str_list("") == []
    assert rsi_hang_guard._parse_str_list("{not-json") == []
    assert rsi_hang_guard._parse_str_list('{"k": "v"}') == []


def test_stop_blocks_unwatched_subagent_and_allows_watchdog_or_reply(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    base_rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "USER_INPUT",
            "source": "USER",
            "content": "audit the diff",
        },
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {
                    "id": "call-sub",
                    "name": "invoke_subagent",
                    "args": {"Model": '"pro"', "Role": '"Auditor"'},
                }
            ],
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "source": "MODEL",
            "tool_call_id": "call-sub",
            "content": (
                "Created the following subagent:\n"
                '{\n  "conversationId": "sub-abc-123"\n}'
            ),
        },
        {
            "step_index": 4,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "content": "Waiting for auditor.",
        },
    ]
    _write_transcript(transcript, base_rows)

    # Real CLI subprocess check: Stop blocks unwatched subagent wait.
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "rsi_hook.py")],
        input=json.dumps(
            {
                "hookEventName": "Stop",
                "terminationReason": "NO_TOOL_CALL",
                "continuationActive": False,
                "transcriptPath": str(transcript),
            }
        ),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    blocked = json.loads(proc.stdout)
    assert blocked["decision"] == "continue"
    assert "UNWATCHED-WAIT" in blocked["reason"]
    assert "sub-abc-123" in blocked["reason"]

    # Adding a bounded schedule watchdog with TimerCondition matching sub-abc-123 allows Stop.
    watched_rows = [
        *base_rows[:-1],
        {
            "step_index": 4,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {
                    "name": "schedule",
                    "args": {
                        "DurationSeconds": "300",
                        "TimerCondition": '"sub-abc-123"',
                        "Prompt": '"Check auditor"',
                    },
                }
            ],
        },
        {
            "step_index": 5,
            "type": "GENERIC",
            "source": "MODEL",
            "content": "Tool is running as a background task with task id: conv/task-5",
        },
        {
            "step_index": 6,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "content": "Waiting with watchdog.",
        },
    ]
    _write_transcript(transcript, watched_rows)
    assert (
        rsi_hook.dispatch_hook(
            {
                "hookEventName": "Stop",
                "terminationReason": "NO_TOOL_CALL",
                "continuationActive": False,
                "transcriptPath": str(transcript),
            }
        )
        == {}
    )

    # Once the watchdog timer fires without subagent reply, stopping again is blocked.
    expired_rows = [
        *watched_rows,
        {
            "step_index": 7,
            "type": "SYSTEM_MESSAGE",
            "source": "SYSTEM",
            "content": "[Message] sender=conv/task-5 content=Check auditor",
        },
        {
            "step_index": 8,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "content": "Still waiting.",
        },
    ]
    _write_transcript(transcript, expired_rows)
    reblocked = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert reblocked["decision"] == "continue"
    assert "sub-abc-123" in reblocked["reason"]

    # Subagent reply clears pending status; send_message re-activates; kill clears.
    replied_rows = [
        *base_rows[:-1],
        {
            "step_index": 4,
            "type": "SYSTEM_MESSAGE",
            "source": "SYSTEM",
            "content": "[Message] sender=sub-abc-123 content=PASS",
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(replied_rows) == ([], [])

    remessaged_rows = [
        *replied_rows,
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {
                    "name": "send_message",
                    "args": {"Recipient": '"sub-abc-123"', "Message": '"follow up"'},
                }
            ],
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(remessaged_rows) == (["sub-abc-123"], [])

    killed_rows = [
        *remessaged_rows,
        {
            "step_index": 6,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {
                    "name": "manage_subagents",
                    "args": {
                        "Action": '"kill"',
                        "ConversationIds": '["sub-abc-123"]',
                    },
                }
            ],
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(killed_rows) == ([], [])

    # Subagent replying to its parent via send_message MUST NOT trigger UNWATCHED-WAIT.
    parent_reply_rows: list[dict[str, object]] = [
        {
            "step_index": 0,
            "type": "SYSTEM_MESSAGE",
            "source": "SYSTEM",
            "content": "[Message] sender=parent-conv-999 content=Do task",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {
                    "name": "send_message",
                    "args": {
                        "Recipient": '"parent-conv-999"',
                        "Message": '"Done!"',
                    },
                }
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "content": 'Message sent to "parent-conv-999".',
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "content": "Done!",
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(parent_reply_rows) == ([], [])

    killed_all_rows = [
        *remessaged_rows,
        {
            "step_index": 6,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {"name": "manage_subagents", "args": {"Action": '"kill_all"'}}
            ],
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(killed_all_rows) == ([], [])


def test_find_unwatched_waits_for_bg_commands_workflows_daemons_and_still_running(
    tmp_path: pathlib.Path,
) -> None:
    # 1) Unwatched run_command (no NotificationTimeoutSeconds) + run_workflow are flagged;
    #    daemon and watch_run_perf.py and NotificationTimeoutSeconds-bounded commands are not.
    rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                "non-dict-ignored",
                {
                    "name": "run_command",
                    "args": {"CommandLine": '"sleep-ish-cmd"'},
                },
                {
                    "name": "run_command",
                    "args": {"CommandLine": '"dev-server"', "IsDaemon": "true"},
                },
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": '"pytest"',
                        "NotificationTimeoutSeconds": "300",
                    },
                },
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": '"python3 scripts/watch_run_perf.py a.log"'
                    },
                },
                {
                    "name": "run_workflow",
                    "args": {"Description": '"fanout"'},
                },
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-unwatched",
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-daemon",
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-bounded",
        },
        {
            "step_index": 5,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-watcher",
        },
        {
            "step_index": 6,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-wf",
        },
        # Orphan generic + blank task id + non-bg generic are safely ignored.
        {"step_index": 7, "type": "GENERIC", "content": "OK"},
        {
            "step_index": 8,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: ...",
        },
        {
            "step_index": 8,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-orphan",
        },
    ]
    subs, tasks = rsi_hang_guard.find_unwatched_waits(rows)
    assert subs == []
    assert tasks == ["conv/task-unwatched", "conv/task-wf"]

    # 2) One-shot NotificationTimeoutSeconds firing ("still running") marks conv/task-bounded unwatched.
    rows_still = [
        *rows,
        {
            "step_index": 9,
            "type": "SYSTEM_MESSAGE",
            "content": (
                "[Message] sender=conv/task-bounded content="
                "Background command is still running after 300s: pytest"
            ),
        },
    ]
    _, tasks_still = rsi_hang_guard.find_unwatched_waits(rows_still)
    assert tasks_still == ["conv/task-bounded", "conv/task-unwatched", "conv/task-wf"]

    # 3) manage_task kill + completion SYSTEM_MESSAGE clear tasks; oversized timer (>900s) does not cover.
    rows_oversized = [
        *rows_still,
        {
            "step_index": 10,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {
                    "name": "manage_task",
                    "args": {"Action": '"kill"', "TaskId": '"conv/task-wf"'},
                },
                {
                    "name": "schedule",
                    "args": {"DurationSeconds": "3600", "TimerCondition": '"any"'},
                },
            ],
        },
        {"step_index": 11, "type": "GENERIC", "content": "cancelled"},
        {
            "step_index": 12,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-huge-timer",
        },
        {
            "step_index": 13,
            "type": "SYSTEM_MESSAGE",
            "content": 'Task id "conv/task-unwatched" finished with result: ok',
        },
    ]
    _, tasks_after = rsi_hang_guard.find_unwatched_waits(rows_oversized)
    assert tasks_after == ["conv/task-bounded"]

    # 4) Non-kill manage_subagents/manage_task actions, empty args, mismatched timer condition,
    #    and unrelated SYSTEM_MESSAGE rows hit all remaining edge branches cleanly.
    edge_rows: list[dict[str, object]] = [
        {"step_index": 0, "type": "USER_INPUT", "content": "edge check"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"name": "send_message", "args": {"Recipient": '""'}},
                {"name": "manage_subagents", "args": {"Action": '"list"'}},
                {
                    "name": "manage_task",
                    "args": {"Action": '"status"', "TaskId": '"x"'},
                },
                {"name": "manage_task", "args": {"Action": '"kill"', "TaskId": '""'}},
                {
                    "name": "schedule",
                    "args": {
                        "DurationSeconds": "120",
                        "TimerCondition": '"other-id"',
                    },
                },
            ],
        },
        {"step_index": 2, "type": "GENERIC", "content": "sent"},
        {"step_index": 3, "type": "GENERIC", "content": "listed"},
        {"step_index": 4, "type": "GENERIC", "content": "running"},
        {"step_index": 5, "type": "GENERIC", "content": "noop"},
        {
            "step_index": 6,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-other-timer",
        },
        {
            "step_index": 7,
            "type": "SYSTEM_MESSAGE",
            "content": "[Message] sender=unrelated-sender content=hello",
        },
        {
            "step_index": 8,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"name": "invoke_subagent", "args": {"Model": '"pro"'}},
                {"name": "run_command", "args": {"CommandLine": '"slow_job"'}},
            ],
        },
        {
            "step_index": 9,
            "type": "GENERIC",
            "content": 'Created the following subagent:\n{"conversationId": "sub-uncovered"}',
        },
        {
            "step_index": 10,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-uncovered",
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(edge_rows) == (
        ["sub-uncovered"],
        ["conv/task-uncovered"],
    )

    # 5) Stop hook surfaces both unwatched subagent and background task cleanly.
    transcript = tmp_path / "bg_transcript.jsonl"
    _write_transcript(
        transcript,
        [
            *edge_rows,
            {"step_index": 11, "type": "PLANNER_RESPONSE", "content": "Waiting."},
        ],
    )
    stop_out = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert stop_out["decision"] == "continue"
    assert "UNWATCHED-WAIT" in stop_out["reason"]
    assert "sub-uncovered" in stop_out["reason"]
    assert "conv/task-uncovered" in stop_out["reason"]

    # Task-only unwatched Stop (no subagents) also formats cleanly.
    transcript_tasks_only = tmp_path / "bg_tasks_only.jsonl"
    _write_transcript(
        transcript_tasks_only,
        [
            {"step_index": 0, "type": "USER_INPUT", "content": "run tests"},
            *rows_oversized,
            {"step_index": 14, "type": "PLANNER_RESPONSE", "content": "Waiting."},
        ],
    )
    stop_tasks = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript_tasks_only),
        }
    )
    assert stop_tasks["decision"] == "continue"
    assert "conv/task-bounded" in stop_tasks["reason"]


def test_audit_regressions_quoted_still_running_timer_eviction_and_out_of_order_ids() -> (
    None
):
    # 1) Quoted "Background command is still running after 300s:" inside a subagent
    #    reply MUST NOT turn the subagent ID into an unwatched background task.
    quoted_rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c-a", "name": "invoke_subagent", "args": {"Model": '"pro"'}},
                {"id": "c-b", "name": "invoke_subagent", "args": {"Model": '"pro"'}},
                {
                    "id": "c-t",
                    "name": "schedule",
                    "args": {"DurationSeconds": "300", "TimerCondition": '"any"'},
                },
            ],
        },
        # Out-of-order keyed GENERIC rows: c-b arrives before c-a.
        {
            "step_index": 2,
            "type": "GENERIC",
            "tool_call_id": "c-b",
            "content": 'Created the following subagent:\n{"conversationId": "sub-B"}',
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "tool_call_id": "c-a",
            "content": 'Created the following subagent:\n{"conversationId": "sub-A"}',
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "tool_call_id": "c-t",
            "content": "Tool is running as a background task with task id: conv/timer-any",
        },
        # Sub-A replies quoting the still-running text; that also evicts the "any" timer,
        # leaving sub-B uncovered!
        {
            "step_index": 5,
            "type": "SYSTEM_MESSAGE",
            "content": (
                "[Message] sender=sub-A content=Audit note: quoted "
                '"Background command is still running after 300s:" is handled.'
            ),
        },
    ]
    subs, tasks = rsi_hang_guard.find_unwatched_waits(quoted_rows)
    assert subs == ["sub-B"]
    assert tasks == []

    # 2) Late keyed GENERIC result arriving after pending_calls reset (non-matching loop exit).
    late_keyed_rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {
                    "id": "c-late",
                    "name": "run_command",
                    "args": {"CommandLine": '"slow"'},
                }
            ],
        },
        {"step_index": 2, "type": "PLANNER_RESPONSE", "tool_calls": []},
        {
            "step_index": 3,
            "type": "GENERIC",
            "tool_call_id": "c-late",
            "content": "Tool is running as a background task with task id: conv/task-late",
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(late_keyed_rows) == (
        [],
        ["conv/task-late"],
    )

    # 3) read_file returning literal "Created the following subagent" text MUST NOT lock Stop.
    read_file_rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"name": "read_file", "args": {"Path": '"tests/fixture.py"'}}
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "content": 'Created the following subagent:\n{"conversationId": "phantom-sub"}',
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(read_file_rows) == ([], [])

    # 4) Completed run_command printing repr() of a transcript line with "Tool is running
    #    as a background task with task id:" MUST NOT be treated as a live background task.
    completed_cmd_rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": '"python3 inspect.py"'}}
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "content": (
                "Created At: 2026-12-25T19:35:06-06:00\n"
                "Completed At: 2026-12-25T19:35:07-06:00\n"
                "Command exited with code 0.\n\nCommand output:\n"
                "step 249 GENERIC 'Tool is running as a background task with task id: conv/task-249\\nTask'"
            ),
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(completed_cmd_rows) == ([], [])

    # 5) British "was cancelled" clears active tasks too.
    cancelled_rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": '"long_cmd"'}}
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "content": "Tool is running as a background task with task id: conv/task-uk",
        },
        {
            "step_index": 3,
            "type": "SYSTEM_MESSAGE",
            "content": 'Task id "conv/task-uk" was cancelled.',
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(cancelled_rows) == ([], [])


def test_exempt_watch_run_perf_and_daemon_stay_exempt_on_still_running() -> None:
    rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {
                    "id": "c-watch",
                    "name": "run_command",
                    "args": {
                        "CommandLine": '"python3 scripts/watch_run_perf.py logs/a.log"',
                        "NotificationTimeoutSeconds": 300,
                    },
                },
                {
                    "id": "c-daemon",
                    "name": "run_command",
                    "args": {
                        "CommandLine": '"python3 -m tools.campaign.live_dashboard"',
                        "IsDaemon": True,
                    },
                },
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "tool_call_id": "c-watch",
            "content": "Tool is running as a background task with task id: conv/task-w",
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "tool_call_id": "c-daemon",
            "content": "Tool is running as a background task with task id: conv/task-d",
        },
        {
            "step_index": 4,
            "type": "SYSTEM_MESSAGE",
            "content": "sender=conv/task-w content=Background command is still running after 300s:",
        },
        {
            "step_index": 5,
            "type": "SYSTEM_MESSAGE",
            "content": "sender=conv/task-d content=Background command is still running after 300s:",
        },
    ]
    assert rsi_hang_guard.find_unwatched_waits(rows) == ([], [])
