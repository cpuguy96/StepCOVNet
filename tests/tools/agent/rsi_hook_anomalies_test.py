from __future__ import annotations

import io
import json
import pathlib
import subprocess
import sys
from unittest import mock

import pytest

from tools.agent import rsi_hook

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _write_transcript(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_cli_script_runs_with_system_python3_under_500ms() -> None:
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "rsi_hook.py")],
        input=json.dumps(
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": "python a.py | tee logs/a.log"},
                },
            }
        ),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    out = json.loads(proc.stdout)
    assert out["decision"] == "allow"
    assert out["overwrite"]["CommandLine"].startswith("set -o pipefail\n")


def test_pre_tool_use_blocks_bare_colab_exec_without_os_timeout() -> None:
    blocked = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "run_command",
                "args": {
                    "CommandLine": "~/.local/bin/colab --auth=oauth2 exec -s s1-mg-l4 --timeout 15 -f /tmp/p.py"
                },
            },
        }
    )
    assert blocked["decision"] == "deny"
    assert "COLAB-EXEC-TIMEOUT" in blocked["reason"]

    allowed = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "run_command",
                "args": {
                    "CommandLine": "timeout --kill-after=5 30 ~/.local/bin/colab --auth=oauth2 exec -s s1-mg-l4 --timeout 15 -f /tmp/p.py"
                },
            },
        }
    )
    assert allowed == {"decision": "allow"}


def test_pre_invocation_reminds_rewatch_after_watcher_anomaly_exit(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript_rewatch.jsonl"
    art_dir = tmp_path / "art_rewatch"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "monitor",
            },
            {
                "step_index": 5,
                "type": "SYSTEM_MESSAGE",
                "source": "SYSTEM",
                "content": (
                    'Task id "x/task-9" finished with result:\n'
                    "Command exited with code 1.\n\nCommand output:\n"
                    "[watch-run-perf] ANOMALY (LOG_STALL) in /tmp/task-3969.log:\n"
                    "  no new log bytes for 600s\n"
                ),
            },
        ],
    )
    out = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-rewatch",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
        }
    )
    msgs = [s["systemMessage"]["systemMessage"] for s in out["injectSteps"]]
    assert any("REWATCH-TRAINING" in m and "/tmp/task-3969.log" in m for m in msgs)
    assert any("LOG_STALL" in m for m in msgs)


def test_detect_anomalies_catches_log_stall_and_colab_connection_lost() -> None:
    assert "LOG_STALL" in rsi_hook.detect_anomalies_in_text(
        "[watch-run-perf] ANOMALY (LOG_STALL) in /tmp/a.log"
    )
    assert "COLAB_CONN_LOST" in rsi_hook.detect_anomalies_in_text(
        "RuntimeError: Connection was lost."
    )


def test_detect_anomalies_ignores_git_diff_lines() -> None:
    diff_out = (
        "diff --git a/tools/campaign/watch_run_perf.py b/tools/campaign/watch_run_perf.py\n"
        '+    print("[PERF WARNING] synthetic test string")\n'
        "-    print('RuntimeError: Connection was lost.')\n"
        "  42 | print('[PERF WARNING] ruff preview line')\n"
    )
    assert rsi_hook.detect_anomalies_in_text(diff_out, command_hint="git diff") == []


def test_strip_diff_lines_only_strips_plus_minus_or_pipe_markers() -> None:
    # Regression test for CodeQL py/overly-large-range (`[+-|]` matched ASCII 43..124).
    mixed_out = (
        "diff --git a/foo.py b/foo.py\n"
        '+    print("[PERF WARNING] diff addition")\n'
        "-    print('RuntimeError: Connection was lost.')\n"
        "  12 | print('[PERF WARNING] code listing')\n"
        "E [PERF WARNING] non-diff error line starting with letter\n"
        "1 x RuntimeError: Connection was lost.\n"
    )
    hits = rsi_hook.detect_anomalies_in_text(mixed_out, command_hint="git diff")
    assert "PERF_WARNING" in hits
    assert "COLAB_CONN_LOST" in hits


def test_detect_anomalies_ignores_pre_submit_advisory_banner() -> None:
    out = (
        "FAILED tests/x_test.py::test_y - AssertionError\n"
        "[PRE-SUBMIT FAILURE] pytest -n 4 exited 1 (MemAvailable=12.98 GiB).\n"
        "  If any xdist worker crashed ('worker gwN crashed' / SIGKILL / OOM), "
        "do NOT dismiss as transient/flaky.\n"
    )
    assert "OOM_OR_SIGKILL" not in rsi_hook.detect_anomalies_in_text(out)
    real = out + "Killed process 1234 (python) total-vm:9GB\n"
    assert "OOM_OR_SIGKILL" in rsi_hook.detect_anomalies_in_text(real)


def test_detect_anomalies_ignores_grep_source_listings_only_for_grep() -> None:
    listing = (
        'tools/agent/rsi_hook.py:76:            r"WDDM/VRAM spillover risk|OOM SIGKILL risk"\n'
        '692:    assert "LOG_STALL" in rsi_hook.detect_anomalies_in_text(\n'
    )
    assert (
        rsi_hook.detect_anomalies_in_text(listing, command_hint="grep -n LOG_STALL x")
        == []
    )
    assert "LOG_STALL" in rsi_hook.detect_anomalies_in_text(
        listing, command_hint="python run.py"
    )


def test_main_logs_unexpected_error_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("STEPCOVNET_DISABLE_RSI_HOOKS", raising=False)
    monkeypatch.setattr(rsi_hook.sys, "stdin", io.StringIO('{"hookEventName": "Stop"}'))

    def _boom(_payload: dict[str, object]) -> dict[str, object]:
        raise RuntimeError("synthetic-hook-boom")

    monkeypatch.setattr(rsi_hook, "dispatch_hook", _boom)
    assert rsi_hook.main() == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "{}"
    assert "synthetic-hook-boom" in captured.err


def test_pre_invocation_detects_slow_ci_and_unit_test_budget_warnings(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    art_dir = tmp_path / "art"
    # Clean CI output must NOT trigger SLOW_CI_OR_TEST_BUDGET.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "push",
            },
            {
                "step_index": 2,
                "type": "SYSTEM_MESSAGE",
                "source": "SYSTEM",
                "content": (
                    'Task id "t-0" finished with result:\n'
                    "Command exited with code 0.\n\n"
                    "[github ci] repo=o/r sha=abc1234 state=success (exit=0)\n"
                    "  run 1 (Pre-Submit Checks): completed/success [2m 10s]\n"
                    "    - unit-tests (3.14, 1): completed/success (1m 35s)\n"
                ),
            },
        ],
    )
    clean_out = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-ci-clean",
            "transcriptPath": str(transcript),
            "artifactDirectoryPath": str(art_dir),
        }
    )
    assert clean_out == {}

    # Actionable slow-CI and slow-unit-test warnings on exit 0 MUST fire on both
    # background task SYSTEM_MESSAGE rows and synchronous GENERIC command rows.
    for idx, (row_type, sample) in enumerate(
        (
            ("SYSTEM_MESSAGE", "[WARN] slow CI run: 4m 8s > 3m 0s budget"),
            (
                "SYSTEM_MESSAGE",
                "[WARN] slow CI job unit-tests (3.14, 3): 3m 15s > 2m 30s budget",
            ),
            (
                "GENERIC",
                "[WARN] Unit tests took 264.4s (> 60s budget); inspect slowest tests above.",
            ),
        ),
        start=1,
    ):
        prefix = (
            'Task id "t-1" finished with result:\nCommand exited with code 0.\n\n'
            if row_type == "SYSTEM_MESSAGE"
            else "Command exited with code 0.\n\n"
        )
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER",
                    "content": "push",
                },
                {
                    "step_index": idx + 10,
                    "type": row_type,
                    "source": "SYSTEM" if row_type == "SYSTEM_MESSAGE" else "MODEL",
                    "content": f"{prefix}{sample}\n",
                },
            ],
        )
        out = rsi_hook.dispatch_hook(
            {
                "hookEventName": "PreInvocation",
                "conversationId": f"conv-ci-slow-{idx}",
                "transcriptPath": str(transcript),
                "artifactDirectoryPath": str(art_dir),
            }
        )
        injected = out.get("injectSteps", [])
        assert len(injected) == 1, out
        msg = str(injected[0]["systemMessage"]["systemMessage"])
        assert "[RSI-HOOK:LIVE-ANOMALY" in msg, sample
        assert "SLOW_CI_OR_TEST_BUDGET" in msg, sample

    # Background task echo of Task Description (e.g. git commit -m mentioning
    # "Log output:" and "[WARN] slow CI run/job") must NOT fire, with or without
    # a leading "Created At:" transcript line.
    bg_echo = (
        "Created At: 2026-12-21T22:06:44-06:00\n"
        "Tool is running as a background task with task id: conv/task-1\n"
        'Task Description: git commit -m "slice after Log output: for [WARN] slow CI run/job"\n'
        "Log output:\n"
        "=== Ruff check ===\nAll checks passed!\n"
    )
    assert rsi_hook.detect_anomalies_in_text(bg_echo) == []
    bg_real = f"{bg_echo}[WARN] slow CI run: 3m 16s > 3m 0s budget\n"
    assert rsi_hook.detect_anomalies_in_text(bg_real) == ["SLOW_CI_OR_TEST_BUDGET"]

    # Non-background failing command output quoting both markers must still fire.
    quoted_fail = (
        "Command exited with code 1.\n\n"
        "E   bg_echo = 'Tool is running as a background task...\\nLog output:\\n'\n"
    )
    assert rsi_hook.detect_anomalies_in_text(
        quoted_fail, command_hint="pytest tests/tools/agent/rsi_hook_test.py"
    ) == ["EXIT_1"]


def test_rsi_hook_remaining_dispatch_and_edge_branches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # PreToolUse early allows.
    assert rsi_hook.handle_pre_tool_use({}) == {"decision": "allow"}
    assert rsi_hook.handle_pre_tool_use(
        {"toolCall": {"name": "run_command", "args": "bad"}}
    ) == {"decision": "allow"}
    assert rsi_hook.handle_pre_tool_use(
        {"toolCall": {"name": "run_command", "args": {"CommandLine": ""}}}
    ) == {"decision": "allow"}
    # Unknown event dispatch.
    assert rsi_hook.dispatch_hook({"hookEventName": "Unknown"}) == {}
    # PreInvocation empty transcript.
    assert rsi_hook.handle_pre_invocation({"transcriptPath": ""}) == {}
    # PreInvocation watcher command containing .log + unwatched non-log + rewatch already covered.
    tr = tmp_path / "tr_pi.jsonl"
    _write_transcript(
        tr,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "go"},
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {
                            "CommandLine": "python scripts/watch_run_perf.py /tmp/a.log"
                        },
                    }
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "Tool is running as a background task",
            },
            {
                "step_index": 4,
                "type": "SYSTEM_MESSAGE",
                "source": "SYSTEM",
                "content": "watch_run_perf exited for /tmp/a.log",
            },
            {
                "step_index": "not-int",  # type: ignore[dict-item]
                "type": "GENERIC",
                "content": "x",
            },
        ],
    )
    assert (
        rsi_hook.handle_pre_invocation(
            {"transcriptPath": str(tr), "conversationId": "c-pi"}
        )
        == {}
    )
    # 236->239: background train command without watcher & without task log URL.
    # 243->246: watch_run_perf exited for /tmp/b.log then restarted at a later step.
    tr2 = tmp_path / "tr_pi2.jsonl"
    _write_transcript(
        tr2,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "go"},
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {"CommandLine": "python scripts/train_selection.py"},
                    }
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "started without log url",
            },
        ],
    )
    assert (
        rsi_hook.handle_pre_invocation(
            {"transcriptPath": str(tr2), "conversationId": "c-pi2"}
        )
        == {}
    )
    tr3 = tmp_path / "tr_pi3.jsonl"
    _write_transcript(
        tr3,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "go"},
            {
                "step_index": 2,
                "type": "SYSTEM_MESSAGE",
                "source": "SYSTEM",
                "content": "[watch-run-perf] ANOMALY (OOM) in /tmp/b.log: boom",
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {
                        "name": "run_command",
                        "args": {
                            "CommandLine": "python scripts/watch_run_perf.py /tmp/b.log"
                        },
                    }
                ],
            },
            {
                "step_index": 4,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "watching again",
            },
        ],
    )
    assert (
        rsi_hook.handle_pre_invocation(
            {"transcriptPath": str(tr3), "conversationId": "c-pi3"}
        )
        == {}
    )
    # Stop early returns: wrong reason, empty transcript, non-PLANNER_RESPONSE rows, non-int step_index.
    assert rsi_hook.handle_stop({"terminationReason": "OTHER"}) == {}
    assert (
        rsi_hook.handle_stop(
            {"terminationReason": "NO_TOOL_CALL", "transcriptPath": ""}
        )
        == {}
    )
    tr_stop = tmp_path / "tr_stop.jsonl"
    _write_transcript(
        tr_stop,
        [
            {"step_index": 1, "type": "USER_INPUT", "source": "USER", "content": "hi"},
            {
                "step_index": "bad",
                "type": "GENERIC",
                "source": "MODEL",
                "content": "ok",
            },
        ],
    )
    assert (
        rsi_hook.handle_stop(
            {"terminationReason": "NO_TOOL_CALL", "transcriptPath": str(tr_stop)}
        )
        == {}
    )
    # main(): disabled via env var, and non-dict JSON on stdin.
    monkeypatch.setenv("STEPCOVNET_DISABLE_RSI_HOOKS", "1")
    buf = io.StringIO()
    with mock.patch.object(rsi_hook.sys, "stdout", buf):
        assert rsi_hook.main() == 0
    assert buf.getvalue().strip() == "{}"
    monkeypatch.delenv("STEPCOVNET_DISABLE_RSI_HOOKS", raising=False)
    buf2 = io.StringIO()
    with (
        mock.patch.object(rsi_hook.sys, "stdin", io.StringIO("[]")),
        mock.patch.object(rsi_hook.sys, "stdout", buf2),
    ):
        assert rsi_hook.main() == 0
    assert buf2.getvalue().strip() == "{}"
    # PreToolUse delegates invoke_subagent and allows non-gated tools (e.g. read_file).
    sub_res = rsi_hook.handle_pre_tool_use(
        {"toolCall": {"name": "invoke_subagent", "args": {"Model": "pro"}}}
    )
    assert sub_res["decision"] == "allow"
    read_res = rsi_hook.handle_pre_tool_use(
        {"toolCall": {"name": "read_file", "args": {"Path": "README.md"}}}
    )
    assert read_res["decision"] == "allow"


def test_pre_tool_use_blocks_fake_pr_and_bare_hash_commit_messages() -> None:
    blocked = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "run_command",
                "args": {
                    "CommandLine": (
                        'git add a.py && git commit -m "feat(stage2): PR #16 lookahead"'
                    )
                },
            },
        }
    )
    assert blocked["decision"] == "deny"
    assert "[RSI-HOOK:COMMIT-NO-FAKE-GH-REF]" in blocked["reason"]

    allowed = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "run_command",
                "args": {
                    "CommandLine": (
                        'git commit -m "feat(stage2): patch-16 lookahead (Closes #16)"'
                    )
                },
            },
        }
    )
    assert allowed == {"decision": "allow"}
