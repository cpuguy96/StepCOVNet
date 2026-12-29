from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from tools.agent import rsi_hang_guard, rsi_hook

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _write_transcript(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def _run_cmd(cmd: str) -> list[str]:
    found: set[str] = set()
    rsi_hang_guard._apply_command_workflow_events(cmd, found)
    return sorted(found)


def test_workflow_dispatch_detection_and_chronological_clearing() -> None:
    # Blank/read-only commands and help invocations are ignored.
    assert _run_cmd("  ; FOO=1 ") == []
    assert (
        _run_cmd('grep "/actions/workflows/release-desktop.yml/dispatches" foo.py')
        == []
    )
    assert _run_cmd("gh workflow run --help") == []
    assert _run_cmd("gh --help") == []
    assert _run_cmd("gh") == []
    assert _run_cmd("timeout --help") == []
    assert _run_cmd('python3 -c "1+1"') == []

    # Direct gh workflow run, global flags, timeout-wrapped gh/gh.exe, REST API dispatches.
    assert _run_cmd(
        "gh workflow run release-desktop.yml --ref master -f channel=nightly"
    ) == ["release-desktop.yml"]
    assert _run_cmd("gh workflow run --ref master --json") == ["workflow_dispatch"]
    assert _run_cmd(
        "gh -R owner/repo --verbose workflow run release-desktop.yml --ref master"
    ) == ["release-desktop.yml"]
    assert _run_cmd(
        "gh api repos/o/r/actions/workflows/release-desktop.yml/dispatches -f ref=master"
    ) == ["release-desktop.yml"]
    assert _run_cmd(
        'timeout --kill-after=5 30 "/mnt/c/Program Files/GitHub CLI/gh.exe" workflow run release-desktop.yml --ref master'
    ) == ["release-desktop.yml"]
    assert _run_cmd("timeout -k 5 30 gh workflow run release-desktop.yml") == [
        "release-desktop.yml"
    ]
    assert _run_cmd("timeout -- 30 gh workflow run release-desktop.yml") == [
        "release-desktop.yml"
    ]
    assert _run_cmd(
        "python3 -c \"url = 'https://api.github.com/repos/o/r/actions/workflows/release-desktop.yml/dispatches'\""
    ) == ["release-desktop.yml"]

    # Heredoc Python dispatches (including spaced/tab-stripped/unclosed/preceded by <<< or quoted <<EOF).
    heredoc_dispatch = (
        "python3 - <<'PY'\n"
        "import urllib.request\n"
        'url = "https://api.github.com/repos/o/r/actions/workflows/release-desktop.yml/dispatches"\n'
        "PY\n"
    )
    assert _run_cmd(heredoc_dispatch) == ["release-desktop.yml"]
    spaced_heredoc = (
        "grep -q foo <<< 'bar'\n"
        'echo "use <<EOF syntax"\n'
        "python3 -c 'print(\"<<EOF\")'\n"
        "python3 - << 'PY'\n"
        'url = "https://api.github.com/repos/o/r/actions/workflows/real.yml/dispatches"\n'
        "PY\n"
    )
    assert _run_cmd(spaced_heredoc) == ["real.yml"]
    tab_heredoc = (
        "python3 - <<-'PY'\n"
        '\turl = "https://api.github.com/repos/o/r/actions/workflows/nightly.yml/dispatches"\n'
        "\tPY\n"
    )
    assert _run_cmd(tab_heredoc) == ["nightly.yml"]
    unclosed_heredoc = (
        "python3 - <<'PY'\n"
        'url = "https://api.github.com/repos/o/r/actions/workflows/unclosed.yml/dispatches"'
    )
    assert _run_cmd(unclosed_heredoc) == ["unclosed.yml"]
    assert _run_cmd("python3 - <<'PY'") == []
    assert _run_cmd("python3 - <<") == []
    assert rsi_hang_guard._extract_heredoc_body(
        "echo hi", "missing", 0, "EOF", strip_tabs=False
    ) == ("", 0)
    assert (
        _run_cmd(
            "cat <<'EOF'\n/actions/workflows/release-desktop.yml/dispatches\nEOF\n"
        )
        == []
    )

    # Same-command chronological ordering: wait BEFORE dispatch stays flagged; wait AFTER clears.
    assert _run_cmd(
        "python scripts/check_github_ci.py --wait && gh workflow run release-desktop.yml"
    ) == ["release-desktop.yml"]
    assert (
        _run_cmd(
            "gh workflow run release-desktop.yml && "
            'timeout 1800 python scripts/check_github_ci.py --sha 39568e69 --workflow "Build Portable Desktop Bundles" --wait --logs'
        )
        == []
    )
    assert (
        _run_cmd(
            "gh workflow run release-desktop.yml && "
            "python3 -m tools.ci.check_github_ci --wait"
        )
        == []
    )
    # Non-monitoring python -c / echo mentioning check_github_ci.py --wait does NOT clear dispatch.
    assert _run_cmd(
        "gh workflow run release-desktop.yml && "
        "python3 -c \"assert 'check_github_ci.py --wait' in 'check_github_ci.py --wait'\""
    ) == ["release-desktop.yml"]
    assert _run_cmd(
        'gh workflow run release-desktop.yml && echo "check_github_ci.py --wait"'
    ) == ["release-desktop.yml"]


def test_stop_hook_unmonitored_workflow_cli_and_in_process(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "wf_transcript.jsonl"
    unmonitored_rows: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "USER_INPUT",
            "source": "USER",
            "content": "trigger nightly",
        },
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                "non-dict-ignored",
                {"name": "read_file", "args": {"Path": '"README.md"'}},
                {"name": "run_command", "args": "not-a-dict"},
                {"name": "run_command", "args": {"CommandLine": '""'}},
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": json.dumps(
                            "python3 - <<'PY'\n"
                            'url = "https://api.github.com/repos/o/r/actions/workflows/release-desktop.yml/dispatches"\n'
                            "PY\n"
                        )
                    },
                },
            ],
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "source": "MODEL",
            "content": "Command exited with code 0.\ndispatch status: 204",
        },
        {
            "step_index": 4,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "content": "Triggered nightly build.",
        },
    ]
    _write_transcript(transcript, unmonitored_rows)
    payload = {
        "hookEventName": "Stop",
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": False,
        "transcriptPath": str(transcript),
    }
    in_proc = rsi_hook.dispatch_hook(payload)
    assert in_proc["decision"] == "continue"
    assert "[RSI-HOOK:UNMONITORED-WORKFLOW]" in in_proc["reason"]
    assert "release-desktop.yml" in in_proc["reason"]

    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "rsi_hook.py")],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    blocked = json.loads(proc.stdout)
    assert blocked["decision"] == "continue"
    assert "[RSI-HOOK:UNMONITORED-WORKFLOW]" in blocked["reason"]
    assert "release-desktop.yml" in blocked["reason"]

    monitored_rows = [
        *unmonitored_rows[:-1],
        {
            "step_index": 4,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": (
                            '"python scripts/check_github_ci.py --sha 39568e69 '
                            '--workflow \\"Build Portable Desktop Bundles\\" --wait --logs"'
                        )
                    },
                }
            ],
        },
        {
            "step_index": 5,
            "type": "GENERIC",
            "source": "MODEL",
            "content": "Command exited with code 0.\n[github ci] state=success (exit=0)",
        },
        {
            "step_index": 6,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "content": "Nightly build finished cleanly.",
        },
    ]
    _write_transcript(transcript, monitored_rows)
    assert rsi_hook.dispatch_hook(payload) == {}


def test_stop_hook_blocks_asking_to_monitor_or_verify_build(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "monitor_ask.jsonl"
    for lazy_reply in (
        "Triggered the nightly build. Let me know if you want me to monitor the build to completion.",
        "Build finished. Want me to verify the uploaded installers?",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER",
                    "content": "trigger nightly",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": lazy_reply,
                },
            ],
        )
        res = rsi_hook.dispatch_hook(
            {
                "hookEventName": "Stop",
                "terminationReason": "NO_TOOL_CALL",
                "continuationActive": False,
                "transcriptPath": str(transcript),
            }
        )
        assert res["decision"] == "continue", lazy_reply
        assert "ACT-DONT-ASK" in res["reason"]
