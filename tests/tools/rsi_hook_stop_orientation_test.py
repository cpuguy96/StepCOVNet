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


def test_stop_hook_unwraps_antigravity_user_request_xml_envelope(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    wrapped_orientation = (
        "<USER_REQUEST>\nwhat now?\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\n"
        "The current local time is: 2026-12-17T15:35:36-06:00.\n"
        "</ADDITIONAL_METADATA>"
    )
    _write_transcript(
        transcript,
        [
            {
                "step_index": 659,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": wrapped_orientation,
            },
            {
                "step_index": 663,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": (
                    "## Now\nInspect rendered PDF pages.\n\n"
                    '## If you say "do it"\nI will:\n1. Render pages.\n'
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

    wrapped_compound = (
        "<USER_REQUEST>\nwhat now? also fix bug X\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\n"
        "The current local time is: 2026-12-17T15:35:36-06:00.\n"
        "</ADDITIONAL_METADATA>"
    )
    _write_transcript(
        transcript,
        [
            {
                "step_index": 659,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": wrapped_compound,
            },
            {
                "step_index": 663,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": 'Say "do it" and I will fix bug X.',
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


def test_stop_hook_blocks_unpromoted_steering_critique_until_durable_and_jrn(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "steering_stop.jsonl"
    stop_payload = {
        "hookEventName": "Stop",
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": False,
        "transcriptPath": str(transcript),
    }

    # 1. Terse behavioral critique + apology-only reply -> BLOCKED.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "<USER_REQUEST>\nyou just said you audited it and said it was clean\n</USER_REQUEST>",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "You're right, that was sloppy.",
            },
        ],
    )
    out = rsi_hook.dispatch_hook(stop_payload)
    assert out["decision"] == "continue"
    assert "[RSI-HOOK:STEERING-UNPROMOTED]" in out["reason"]

    # 2. Tactical README.md fix only (no durable rule/hook + no JRN) -> BLOCKED.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "you just said you audited it and said it was clean",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "edit_file", "args": {"Path": "README.md"}}],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Fixed README.md.",
            },
        ],
    )
    out2 = rsi_hook.dispatch_hook(stop_payload)
    assert out2["decision"] == "continue"
    assert "[RSI-HOOK:STEERING-UNPROMOTED]" in out2["reason"]

    # 3. Full Workflow A (durable artifact + JRN receipt) -> ALLOWED.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "you just were corrected and did nothing about it",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "tools/rsi_hook.py"}}
                ],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "write_file",
                        "args": {
                            "Path": "docs/agents/journal/2026-12-19/JRN-20261219-05.md"
                        },
                    }
                ],
            },
            {
                "step_index": 4,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Promoted mechanical Stop hook + logged JRN-20261219-05.",
            },
        ],
    )
    assert rsi_hook.dispatch_hook(stop_payload) == {}

    # 4. Normal non-critique task prompt -> ALLOWED (no false positive).
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "fix the bug in README.md",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "edit_file", "args": {"Path": "README.md"}}],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Fixed README.md.",
            },
        ],
    )
    assert rsi_hook.dispatch_hook(stop_payload) == {}

    # 5. "why didn't rsi catch this?" without durable artifact + JRN -> BLOCKED.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "<USER_REQUEST>\nwhy didn't rsi catch this?\n</USER_REQUEST>",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Because it only watched epoch lines.",
            },
        ],
    )
    blocked_rsi = rsi_hook.dispatch_hook(stop_payload)
    assert blocked_rsi["decision"] == "continue"
    assert "STEERING-UNPROMOTED" in blocked_rsi["reason"]

    # 6. Non-steering system/test/model-gate questions must NOT false-positive on Stop.
    for benign in (
        "<USER_REQUEST>\nwhy didn't the test pass?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy didn't the system use the disk cache?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy didn't the gate trigger on slot_prob?\n</USER_REQUEST>",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": benign,
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": "Explained the technical cause.",
                },
            ],
        )
        assert rsi_hook.dispatch_hook(stop_payload) == {}

    # 7. "you once again didn't catch this" and sibling critiques must trigger Stop.
    for critique in (
        "<USER_REQUEST>\nyou once again didn't catch this\n</USER_REQUEST>",
        "<USER_REQUEST>\nyou still didn't spot the second warning\n</USER_REQUEST>",
        "<USER_REQUEST>\nyou did not catch this\n</USER_REQUEST>",
        "<USER_REQUEST>\nyou ignored the second warning\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy did rsi miss this?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy didn't the rsi gate catch it?\n</USER_REQUEST>",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": critique,
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": "Sorry, I will look at it now.",
                },
            ],
        )
        res = rsi_hook.dispatch_hook(stop_payload)
        assert res["decision"] == "continue"
        assert "STEERING-UNPROMOTED" in res["reason"]
