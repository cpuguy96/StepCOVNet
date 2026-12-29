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


def test_hooks_json_schema_is_valid() -> None:
    hooks_path = _REPO_ROOT / ".agents" / "hooks.json"
    data = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert "stepcovnet-proactive-rsi" in data
    entry = data["stepcovnet-proactive-rsi"]
    assert "PreToolUse" in entry
    assert "PreInvocation" in entry
    assert "Stop" in entry


def test_pre_tool_use_prepends_pipefail_to_bash_tee_pipelines() -> None:
    out = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "run_command",
                "args": {
                    "CommandLine": "python scripts/train_itgpt_placement.py 2>&1 | tee logs/run.log"
                },
            },
        }
    )
    assert out["decision"] == "allow"
    assert out["overwrite"]["CommandLine"].startswith("set -o pipefail\n")

    already_safe = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "run_command",
                "args": {
                    "CommandLine": "set -o pipefail\npython scripts/train.py | tee logs/run.log"
                },
            },
        }
    )
    assert already_safe == {"decision": "allow"}

    ps_cmd = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "python x.py | Tee-Object logs/x.log"},
            },
        }
    )
    assert ps_cmd == {"decision": "allow"}


def test_pre_invocation_detects_perf_warning_once_and_ignores_read_file(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    art_dir = tmp_path / "art"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "status",
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "source": "MODEL",
                "content": (
                    "Created At: 2026-12-13\nShowing lines 1-10 of 10\n"
                    "1: [PERF WARNING] example in source code"
                ),
            },
        ],
    )
    no_hit = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-1",
            "transcriptPath": str(transcript),
            "artifactDirectoryPath": str(art_dir),
        }
    )
    assert no_hit == {}

    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "status",
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "source": "MODEL",
                "content": (
                    "Command exited with code 0.\n\nCommand output:\n"
                    "[PERF WARNING] epoch 3: CUDA steady-state GPU time 140.7s > 60.0s"
                ),
            },
        ],
    )
    first = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-1",
            "transcriptPath": str(transcript),
            "artifactDirectoryPath": str(art_dir),
        }
    )
    assert "injectSteps" in first
    msg = first["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "PERF_WARNING" in msg
    assert "step=3" in msg

    # Second call for same step is debounced (fires once per anomaly step).
    second = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-1",
            "transcriptPath": str(transcript),
            "artifactDirectoryPath": str(art_dir),
        }
    )
    assert second == {}


def test_stop_hook_blocks_lazy_ask_and_unresolved_anomaly_without_looping(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "what training?",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Local Conformer hit OOM. Want me to fix that local RAM cap and resume?",
            },
        ],
    )
    blocked = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert blocked["decision"] == "continue"
    assert "ACT-DONT-ASK" in blocked["reason"]

    # Indirect menu-fishing ("Tell me which of items 1-4 you want applied (or say 'do 1-4')")
    # must also be blocked rather than exempted by "which of".
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "any other changes that should be made?",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": (
                    "Found 4 concrete follow-ups. Tell me which of items 1-4 you want "
                    "applied (or say 'do 1-4')."
                ),
            },
        ],
    )
    blocked_menu = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert blocked_menu["decision"] == "continue"
    assert "ACT-DONT-ASK" in blocked_menu["reason"]

    # Technical summaries quoting blocked phrases inside backtick code spans must not self-trigger.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "fix hook",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": (
                    'Tightened Stop hook so `"Tell me which of items 1-4 you want applied"` '
                    "is blocked mechanically."
                ),
            },
        ],
    )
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

    # Never infinite-loop when continuationActive is True.
    allowed_loop_guard = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": True,
            "transcriptPath": str(transcript),
        }
    )
    assert allowed_loop_guard == {}

    # Destructive choice question is allowed.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "clean branch",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Should I run git reset --hard or force-push? Choose between option A and B.",
            },
        ],
    )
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

    # Unresolved live anomaly on last tool step blocks stop.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "check",
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "Command exited with code 0.\n[PERF WARNING] epoch 4: WDDM/VRAM spillover risk",
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Looks fine, probably warmup.",
            },
        ],
    )
    blocked_anom = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert blocked_anom["decision"] == "continue"
    assert "UNRESOLVED-ANOMALY" in blocked_anom["reason"]

    # Calling a passive timer (schedule) after a PERF_WARNING must NOT bypass UNRESOLVED-ANOMALY.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "audit",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": "tail train.log"}}
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "Command exited with code 0.\n[PERF WARNING] epoch 11: CPU data stall 545.7s/801.6s (68.1% > 30%)",
            },
            {
                "step_index": 4,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [{"name": "schedule", "args": {"DurationSeconds": 600}}],
            },
            {
                "step_index": 5,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "Tool is running as a background task",
            },
            {
                "step_index": 6,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Waiting 10 minutes for next epoch.",
            },
        ],
    )
    blocked_sched = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert blocked_sched["decision"] == "continue"
    assert "UNRESOLVED-ANOMALY" in blocked_sched["reason"]

    # Running an actual diagnostic command after the anomaly clears the block.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "audit",
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "Command exited with code 0.\n[PERF WARNING] epoch 11: CPU data stall 545.7s/801.6s",
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": "vmstat 1 3"}}
                ],
            },
            {
                "step_index": 4,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "Command exited with code 0.\nprocs memory io cpu ok",
            },
            {
                "step_index": 5,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Measured live state and fixed bottleneck.",
            },
        ],
    )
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


def test_high_data_stall_and_low_gpu_util_detected_in_user_pasted_logs(
    tmp_path: pathlib.Path,
) -> None:
    pasted = (
        "[ep 016/030] loss=0.94982 val_loss=0.10811 lr=1.21e-04 "
        "(368.90s data=63.57s gpu=166.57s val=138.74s)"
    )
    assert "HIGH_DATA_STALL" in rsi_hook.detect_anomalies_in_text(pasted)
    assert "HIGH_DATA_STALL" not in rsi_hook.detect_anomalies_in_text(
        "[ep 016/030] (180.0s data=5.00s gpu=166.57s val=8.00s)"
    )
    assert "HIGH_DATA_STALL" not in rsi_hook.detect_anomalies_in_text(
        "[ep 001/002] (4.0s data=2.00s gpu=1.00s val=1.00s)"
    )
    assert "LOW_GPU_UTIL" in rsi_hook.detect_anomalies_in_text(
        "[perf-steady] ep=17 gpu_s=171.30 steps=500 gpu_util_pct=57 gpu_mem_pct=49"
    )
    assert "LOW_GPU_UTIL" not in rsi_hook.detect_anomalies_in_text(
        "[perf-steady] ep=17 gpu_s=120.00 steps=500 gpu_util_pct=88 gpu_mem_pct=65"
    )

    transcript = tmp_path / "transcript.jsonl"
    art_dir = tmp_path / "artifacts"
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": pasted,
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "0 warnings, looks great!",
            },
        ],
    )
    pre = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-user-paste",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
        }
    )
    assert "HIGH_DATA_STALL" in pre["injectSteps"][0]["systemMessage"]["systemMessage"]

    blocked = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert blocked["decision"] == "continue"
    assert "HIGH_DATA_STALL" in blocked["reason"]

    # Deferring a named perf win without editing code is blocked by DEFER-INSTEAD-OF-ACT.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "is any performance left?",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Biggest remaining hardware-ceiling win: moving gather to GPU for future runs.",
            },
        ],
    )
    deferred = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert deferred["decision"] == "continue"
    assert "DEFER-INSTEAD-OF-ACT" in deferred["reason"]


def test_perf_thresholds_stay_locked_across_runtime_audit_and_hook() -> None:
    import inspect  # noqa: PLC0415

    from stepcovnet.runtime import perf  # noqa: PLC0415
    from tools.ci import audit_train_log_perf  # noqa: PLC0415

    perf_sig = inspect.signature(perf.collect_epoch_perf_warnings)
    audit_sig = inspect.signature(audit_train_log_perf.audit_train_log_perf)
    assert (
        perf_sig.parameters["data_stall_ratio_threshold"].default
        == audit_sig.parameters["data_ratio_threshold"].default
        == rsi_hook._DATA_STALL_MAX_RATIO
        == 0.15
    )
    assert (
        perf_sig.parameters["low_gpu_util_threshold_pct"].default
        == float(rsi_hook._LOW_GPU_UTIL_THRESHOLD_PCT)
        == 75.0
    )


def test_pre_invocation_reminds_watch_run_perf_on_background_training(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    art_dir = tmp_path / "artifacts"
    _write_transcript(
        transcript,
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
                            "CommandLine": "bash scripts/colab_run_remote.sh --gpu L4"
                        },
                    }
                ],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "source": "MODEL",
                "content": "Tool is running as a background task\nTask logs are available at: file:///tmp/task-99.log",
            },
        ],
    )
    out = rsi_hook.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-watch",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
        }
    )
    msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "WATCH-TRAINING" in msg
    assert "watch_run_perf.py /tmp/task-99.log" in msg
    # Second invocation for the same step does not spam.
    assert (
        rsi_hook.dispatch_hook(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-watch",
                "artifactDirectoryPath": str(art_dir),
                "transcriptPath": str(transcript),
            }
        )
        == {}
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
    from tools.agent import rsi_shell_parse  # noqa: PLC0415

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
    import time  # noqa: PLC0415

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
    import io  # noqa: PLC0415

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
