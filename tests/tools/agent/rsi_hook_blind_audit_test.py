from __future__ import annotations

import json
import pathlib
import time

from tools.agent import rsi_hook, rsi_shell_parse


def _write_transcript(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def _pre_tool_push_payload(
    transcript: pathlib.Path, cmd: str = "git push origin HEAD"
) -> dict[str, object]:
    return {
        "hookEventName": "PreToolUse",
        "transcriptPath": str(transcript),
        "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
    }


def test_blind_audit_gate_denies_unaudited_code_edit_and_cherry_pick(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "t_deny.jsonl"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "args": {"Path": "/repo/src/stepcovnet/foo.py"},
                    }
                ],
            }
        ],
    )
    out = rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript))
    assert out["decision"] == "deny"
    assert "[RSI-HOOK:BLIND-AUDIT-REQUIRED]" in out["reason"]

    # Non-pro subagent call does NOT satisfy the blind-audit gate.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {"CommandLine": "git cherry-pick abc1234"},
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "invoke_subagent", "args": {"Model": "flash"}}],
            },
        ],
    )
    out_cp = rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript))
    assert out_cp["decision"] == "deny"
    assert "[RSI-HOOK:BLIND-AUDIT-REQUIRED]" in out_cp["reason"]


def test_blind_audit_gate_allows_after_pro_audit_and_denies_after_new_edit(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "t_audit.jsonl"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "write_file",
                        "args": {"Path": "configs/stage1/new.json"},
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "invoke_subagent", "args": {"Model": "pro"}}],
            },
        ],
    )
    assert rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript)) == {
        "decision": "allow"
    }

    # Post-audit edit invalidates the earlier pro audit until re-audited.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "write_file",
                        "args": {"Path": "tools/agent/rsi_hook.py"},
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "invoke_subagent", "args": {"Model": "gemini-2.5-pro"}}
                ],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "pre_submit.py"}}
                ],
            },
        ],
    )
    out = rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript))
    assert out["decision"] == "deny"
    assert "[RSI-HOOK:BLIND-AUDIT-REQUIRED]" in out["reason"]


def test_blind_audit_gate_allows_doc_only_dry_run_and_skip_env(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "t_docs.jsonl"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}}
                ],
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "args": {"Path": "/repo/tests/tools/agent/rsi_hook_test.py"},
                    }
                ],
            },
        ],
    )
    assert rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript)) == {
        "decision": "allow"
    }

    # Even with an unaudited code edit, explicit skip env / --dry-run / --help allow.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "src/stepcovnet/x.py"}}
                ],
            }
        ],
    )
    for cmd in (
        "STEPCOVNET_SKIP_BLIND_AUDIT_HOOK=1 git push origin HEAD",
        "git push --dry-run origin HEAD",
        "git push --help",
    ):
        assert rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript, cmd)) == {
            "decision": "allow"
        }


def test_blind_audit_gate_decodes_double_quoted_antigravity_transcript_args(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "t_quoted.jsonl"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 10,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "args": {"Path": '"/home/dev/repo/tools/agent/rsi_hook.py"'},
                    }
                ],
            }
        ],
    )
    out = rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript))
    assert out["decision"] == "deny"
    assert "[RSI-HOOK:BLIND-AUDIT-REQUIRED]" in out["reason"]

    _write_transcript(
        transcript,
        [
            {
                "step_index": 11,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {"CommandLine": '"git commit -m fix"'},
                    }
                ],
            }
        ],
    )
    out_commit = rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript))
    assert out_commit["decision"] == "deny"
    assert "[RSI-HOOK:BLIND-AUDIT-REQUIRED]" in out_commit["reason"]

    _write_transcript(
        transcript,
        [
            {
                "step_index": 11,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {"CommandLine": '"git commit -m fix"'},
                    }
                ],
            },
            {
                "step_index": 12,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "invoke_subagent", "args": {"Model": '"pro"'}}],
            },
        ],
    )
    assert rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript)) == {
        "decision": "allow"
    }


def test_blind_audit_shell_parsing_wrappers_quotes_and_comment_bypass(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "t_shell.jsonl"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "src/stepcovnet/x.py"}}
                ],
            }
        ],
    )
    # Quoted push/commit strings and heredoc bodies are never executed commands.
    for safe_cmd in (
        'echo "a; git push"',
        "python3 -c \"print('a; git commit -m x')\"",
        "cat <<'EOF'\ngit push origin HEAD\nEOF",
        "cat <<\\EOF\ngit push\nEOF",
        "cat <<E\\OF\ngit push\nEOF",
        'cat <<"E"OF\ngit push\nEOF',
        "cat <<'E'OF\ngit push\nEOF",
        "(git push --dry-run) 2>&1",
        "{ git push --dry-run; } 2>&1",
    ):
        assert rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript, safe_cmd)) == {
            "decision": "allow"
        }

    # Wrappers, full paths, global options, and comment-embedded skip env must ALL deny.
    for real_push in (
        "/usr/bin/git push origin HEAD",
        "command git push origin HEAD",
        "env FOO=1 git push origin HEAD",
        "git --no-pager push origin HEAD",
        "git -C /tmp -c core.autocrlf=false --git-dir=/tmp/.git push origin HEAD",
        "git push origin HEAD # STEPCOVNET_SKIP_BLIND_AUDIT_HOOK=1",
        "echo STEPCOVNET_SKIP_BLIND_AUDIT_HOOK=1 && git push origin HEAD",
        "cat <<'EOF'\nhi\nEOF\ngit push origin HEAD",
        "cat <<< foo\ngit push",
        "x=$((1 << 4))\ngit push",
        "true & git push",
        "(git push)",
        "(git push) 2>&1",
        "(git push) >/dev/null",
        "(cd repo && git push) 2>&1",
        "{ git push; } 2>&1",
        "(( 1 << 4 ))\ngit push",
        "cat <<\\EOF\nhi\nEOF\ngit push",
        "cat <<E\\OF\nhi\nEOF\ngit push",
        'cat <<"E"OF\nhi\nEOF\ngit push',
        "cat <<'E'OF\nhi\nEOF\ngit push",
    ):
        out = rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript, real_push))
        assert out["decision"] == "deny", real_push
        assert "[RSI-HOOK:BLIND-AUDIT-REQUIRED]" in out["reason"], real_push

    # Leading env assignment on the push segment itself IS allowed.
    assert rsi_hook.dispatch_hook(
        _pre_tool_push_payload(
            transcript, "env STEPCOVNET_SKIP_BLIND_AUDIT_HOOK=1 git push origin HEAD"
        )
    ) == {"decision": "allow"}

    # Quoted commit inside echo/python3 -c must NOT trigger blind audit; real wrappers and -n must.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {
                            "CommandLine": "python3 -c \"print('a; git commit -m x')\""
                        },
                    }
                ],
            }
        ],
    )
    assert rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript)) == {
        "decision": "allow"
    }

    _write_transcript(
        transcript,
        [
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {
                            "CommandLine": '/usr/bin/git commit -n -m "--dry-run"'
                        },
                    }
                ],
            }
        ],
    )
    assert (
        rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript))["decision"] == "deny"
    )


def test_shell_parse_subshell_arith_and_heredoc_edge_cases() -> None:
    assert rsi_shell_parse.split_shell_segments("(git push) 2>&1") == [
        "git push",
        "2>&1",
    ]
    assert rsi_shell_parse.split_shell_segments("(git push --dry-run) 2>&1") == [
        "git push --dry-run",
        "2>&1",
    ]
    assert rsi_shell_parse.split_shell_segments("echo $(git status)") == [
        "echo $(git status)"
    ]
    assert rsi_shell_parse.split_shell_segments("arr=(a b) && git push") == [
        "arr=(a b)",
        "git push",
    ]
    assert rsi_shell_parse.split_shell_segments("case $x in a) echo 1 ;; esac") == [
        "case $x in a) echo 1",
        "esac",
    ]
    assert rsi_shell_parse.split_shell_segments("foo() { git push; }") == [
        "foo() { git push"
    ]
    assert rsi_shell_parse.split_shell_segments("( (git push) ) 2>&1") == [
        "git push",
        "2>&1",
    ]
    assert rsi_shell_parse.needs_blind_audit_for_push("(git push) 2>&1") is True
    assert rsi_shell_parse.needs_blind_audit_for_push("(git push) >/dev/null") is True
    assert (
        rsi_shell_parse.needs_blind_audit_for_push("(cd repo && git push) 2>&1") is True
    )
    assert rsi_shell_parse.is_git_commit_like_command("(git commit) 2>&1") is True
    assert (
        rsi_shell_parse.needs_blind_audit_for_push("(git push --dry-run) 2>&1") is False
    )
    assert rsi_shell_parse.needs_blind_audit_for_push("(( 1 << 4 ))\ngit push") is True
    assert rsi_shell_parse.needs_blind_audit_for_push("((1<<4))\ngit push") is True
    assert (
        rsi_shell_parse.needs_blind_audit_for_push("cat <<E\\OF\nhi\nEOF\ngit push")
        is True
    )
    assert (
        rsi_shell_parse.needs_blind_audit_for_push('cat <<"E"OF\nhi\nEOF\ngit push')
        is True
    )
    assert (
        rsi_shell_parse.needs_blind_audit_for_push("cat <<'E'OF\nhi\nEOF\ngit push")
        is True
    )
    assert (
        rsi_shell_parse.needs_blind_audit_for_push("cat <<E\\OF\ngit push\nEOF")
        is False
    )
    assert (
        rsi_shell_parse.needs_blind_audit_for_push('cat <<"E"OF\ngit push\nEOF')
        is False
    )
    assert (
        rsi_shell_parse.needs_blind_audit_for_push("cat <<'E'OF\ngit push\nEOF")
        is False
    )


def test_blind_audit_ignores_tests_fixtures_and_repro_flash_model(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "t_paths.jsonl"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "args": {"Path": "tests/fixtures/configs/sample.json"},
                    },
                    {
                        "name": "edit_file",
                        "args": {"Path": "/repo/tests/fixtures/src/helper.py"},
                    },
                ],
            }
        ],
    )
    assert rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript)) == {
        "decision": "allow"
    }

    # Model name containing substring "pro" (like "repro-flash") must NOT count as pro audit.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "src/stepcovnet/foo.py"}}
                ],
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "invoke_subagent", "args": {"Model": "repro-flash"}}
                ],
            },
        ],
    )
    out = rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript))
    assert out["decision"] == "deny"
    assert "[RSI-HOOK:BLIND-AUDIT-REQUIRED]" in out["reason"]

    # Tiered high-stakes auditor model ("Gemini Neon (High)") satisfies the gate.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "src/stepcovnet/foo.py"}}
                ],
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "invoke_subagent",
                        "args": {"Model": "Gemini Neon (High)"},
                    }
                ],
            },
        ],
    )
    assert rsi_hook.dispatch_hook(_pre_tool_push_payload(transcript)) == {
        "decision": "allow"
    }


def test_blind_audit_tail_scan_under_10ms_on_2mb_transcript(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "t_large.jsonl"
    pad_row = (
        json.dumps({"step_index": 1, "type": "GENERIC", "content": "x" * 900}) + "\n"
    )
    edit_row = (
        json.dumps(
            {
                "step_index": 9999,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "src/stepcovnet/mod.py"}}
                ],
            }
        )
        + "\n"
    )
    transcript.write_text(pad_row * 2300 + edit_row, encoding="utf-8")
    assert transcript.stat().st_size > 2_000_000

    t0 = time.perf_counter()
    ok, step, desc = rsi_hook._h.check_blind_audit_status(str(transcript))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert not ok
    assert step == 9999
    assert "src/stepcovnet/mod.py" in desc
    assert elapsed_ms < 10.0, f"tail scan took {elapsed_ms:.2f}ms"


def test_nested_subshell_double_paren_and_for_arith_prefix() -> None:
    for push_cmd in (
        "((git push); true)",
        "((git push) && true)",
        "((true); git push)",
        "((true) && git push)",
        "((git push) | cat)",
        "((git push) 2>&1)",
        "((cd repo && git push) 2>&1)",
        "for((i=0;i<1<<2;i++)); do true; done\ngit push",
        "if true; then((1<<2)); fi\ngit push",
        "if true; then for((i=0;i<1<<2;i++)); do true; done; fi\ngit push",
        "if !((1<<2)); then true; fi\ngit push",
        "time((1<<2))\ngit push",
        "if true; then((git push); true); fi",
        "!((git push); true)",
        "for((i=0;i<1;i++)); do((git push); true); done",
    ):
        assert rsi_hook._h.needs_blind_audit_for_push(push_cmd), push_cmd

    for commit_cmd in (
        "((git commit); true)",
        "((true); git commit -m x)",
    ):
        assert rsi_hook._h.is_git_commit_like_command(commit_cmd), commit_cmd
