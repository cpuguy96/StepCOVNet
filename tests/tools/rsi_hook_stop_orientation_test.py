from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from tools import rsi_hook

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _write_transcript(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_stop_hook_allows_read_only_whats_next_orientation_reply(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    for prompt in (
        "what now?",
        "What's next?",
        "What\u2019s next?",
        "what is next?",
        "what do we do next?",
        "where are we?",
        "where are we now?",
        "status",
        "orientation",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER",
                    "content": prompt,
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": (
                        "## Now\nFinalize release packaging. Deferred cleanup "
                        "can wait for a follow-up.\n\n"
                        '## If you say "do it"\nI will:\n1. Rebuild main.pdf.\n'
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

    # Real CLI subprocess check on Stop hook for an orientation turn.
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
    assert json.loads(proc.stdout) == {}

    # Compound prompt ("what now? also fix ...") must remain blocked.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "what now? also fix the failing test",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": 'Say "do it" and I will patch it.',
            },
        ],
    )
    compound = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert compound["decision"] == "continue"
    assert "ACT-DONT-ASK" in compound["reason"]

    # Orientation turn that already edited files loses the read-only exemption.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "what now?",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [{"name": "edit_file", "arguments": {"Path": "a.py"}}],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Want me to run the tests now?",
            },
        ],
    )
    edited_orientation = rsi_hook.dispatch_hook(
        {
            "hookEventName": "Stop",
            "terminationReason": "NO_TOOL_CALL",
            "continuationActive": False,
            "transcriptPath": str(transcript),
        }
    )
    assert edited_orientation["decision"] == "continue"
    assert "ACT-DONT-ASK" in edited_orientation["reason"]

    # Multi-turn transcript: prior "what now?" must not exempt a later action turn.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "what now?",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": '## If you say "do it"\n1. Fix the test.',
            },
            {
                "step_index": 3,
                "type": "USER_INPUT",
                "source": "USER",
                "content": "fix the failing test",
            },
            {
                "step_index": 4,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": 'Say "do it" and I will patch it.',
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
