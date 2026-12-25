from __future__ import annotations

import json
import pathlib

from tools.agent import rsi_hook


def _write_transcript(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def _stop_payload(transcript: pathlib.Path) -> dict[str, object]:
    return {
        "hookEventName": "Stop",
        "terminationReason": "NO_TOOL_CALL",
        "continuationActive": False,
        "transcriptPath": str(transcript),
    }


def test_stop_hook_blocks_doc_only_turn_reporting_unfixed_code_bug(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    payload = _stop_payload(transcript)

    # 1. Doc-only edit while reporting an unfixed concrete/0-CU bug -> BLOCKED.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "<USER_REQUEST>\nDo it\n</USER_REQUEST>",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "write_file",
                        "args": {
                            "Path": "docs/research/notes/2026-12-20/NOTE-20261220-01.md"
                        },
                    },
                    {
                        "name": "edit_file",
                        "args": {"Path": "docs/research/EXPERIMENT_LOG.md"},
                    },
                ],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": (
                    "Completed all 3 steps.\n"
                    "1. Concrete Mechanical Bug (0 CU fix) in lattice.py:206-212.\n"
                    "Routing updated to the lattice.py micro-drift integer-BPM lock."
                ),
            },
        ],
    )
    blocked = rsi_hook.dispatch_hook(payload)
    assert blocked["decision"] == "continue"
    assert "DEFER-INSTEAD-OF-ACT" in blocked["reason"]

    # 2. Same reply AFTER editing a real code file in src/ -> ALLOWED.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "<USER_REQUEST>\nDo it\n</USER_REQUEST>",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "args": {"Path": "src/stepcovnet/beat_tracking/lattice.py"},
                    },
                    {
                        "name": "write_file",
                        "args": {
                            "Path": "docs/research/notes/2026-12-20/NOTE-20261220-01.md"
                        },
                    },
                ],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": (
                    "Fixed the concrete mechanical bug (0 CU fix) in lattice.py "
                    "and verified with unit tests."
                ),
            },
        ],
    )
    assert rsi_hook.dispatch_hook(payload) == {}

    # 3. Editing a Python file under docs/ (e.g. docs/build.py) counts as real code edit.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "<USER_REQUEST>\nDo it\n</USER_REQUEST>",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "edit_file", "args": {"Path": "docs/build.py"}}
                ],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Fixed the concrete bug in `docs/build.py`.",
            },
        ],
    )
    assert rsi_hook.dispatch_hook(payload) == {}


def test_stop_hook_triggers_steering_unpromoted_on_failing_and_failed_critiques(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    payload = _stop_payload(transcript)
    for prompt in (
        "<USER_REQUEST>\nYou are failing to auto fix issues again.\n</USER_REQUEST>",
        "<USER_REQUEST>\nYou're failing to auto fix issues again.\n</USER_REQUEST>",
        "<USER_REQUEST>\nYou\u2019re failing to auto fix issues again.\n</USER_REQUEST>",
        "<USER_REQUEST>\nYou keep failing to auto fix issues.\n</USER_REQUEST>",
        "<USER_REQUEST>\nYou are again failing to auto fix issues.\n</USER_REQUEST>",
        "<USER_REQUEST>\nYou are once again failing to auto fix issues.\n</USER_REQUEST>",
        "<USER_REQUEST>\nYou kept failing to auto fix issues.\n</USER_REQUEST>",
        "<USER_REQUEST>\nYou failed to auto fix the bug.\n</USER_REQUEST>",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": prompt,
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": "Fixed lattice.py.",
                },
            ],
        )
        crit = rsi_hook.dispatch_hook(payload)
        assert crit["decision"] == "continue", prompt
        assert "STEERING-UNPROMOTED" in crit["reason"], prompt


def test_stop_hook_blocks_unfixed_bug_bypass_variants_and_non_code_edits(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    payload = _stop_payload(transcript)
    cases = (
        (
            "Do it",
            {"name": "edit_file", "args": {"TargetFile": "docs/research/NOTE.md"}},
            "Found a concrete bug in `lattice.py`. Logged NOTE.md.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "src/stepcovnet/README.md"}},
            "Found a bug in `lattice.py:206-212`. Logged NOTE.md.",
        ),
        (
            "Do it",
            {"name": "write_file", "args": {"Path": "experiments/note.json"}},
            "Found a bug in `lattice.py#L206`. Logged NOTE.md.",
        ),
        (
            "Do it",
            {"name": "write_file", "arguments": {"file_path": "docs/research/NOTE.md"}},
            "Found a concrete mechanical bug in `lattice.py` with zero false positives (0 CU fix).",
        ),
        (
            "Do it",
            {"name": "write_file", "args": {"Path": "_tmp/scratch.txt"}},
            "Isolated a concrete bug in `lattice.py` — no GPU needed.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Found a bug in `lattice.py` without running a GPU job; logged NOTE.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Concrete mechanical bug in `lattice.py` (0 CU fix, zero risk, no regression).",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Found a concrete bug in `lattice.py`, no code edited yet.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "I have not fixed the concrete bug in lattice.py yet.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Still haven't patched the concrete bug in lattice.py.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "We never landed the 0 CU fix.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Haven't resolved a concrete bug in lattice.py.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "The 0 CU fix on master is still unapplied.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Found a concrete bug in lattice.py, and fixed it? No, left it untouched.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Found a concrete bug in lattice.py, and shipped the fix for foo.py earlier.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Fixed the concrete bug in `lattice.py`? No, left it broken.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "I have not yet fixed the concrete bug in lattice.py.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "We haven't really fixed the concrete bug in lattice.py.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Not yet fixed: concrete bug in lattice.py.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "This PR has not yet landed a 0 CU fix.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Fixed the 0 CU fix in lattice.py? No, still broken.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "Fixed the concrete bug in config.yaml? No, left it broken.",
        ),
        (
            "Do it",
            {"name": "edit_file", "args": {"Path": "docs/research/NOTE.md"}},
            "We haven't fixed foo.py and the 0 CU fix is already on main.",
        ),
        (
            "Read-only check first, then do it.",
            {"name": "edit_file", "args": {"Path": "docs/NOTE.md"}},
            "Found a concrete bug in lattice.py (0 CU fix).",
        ),
        (
            "Do it — keep Blind OOD read-only and fix any bug you find.",
            {"name": "edit_file", "args": {"Path": "docs/NOTE.md"}},
            "Found a concrete mechanical bug in `lattice.py` (0 CU fix).",
        ),
        (
            "Fix the bug; don't touch champion.json.",
            {"name": "edit_file", "args": {"Path": "docs/NOTE.md"}},
            "Found a concrete mechanical bug in `lattice.py` (0 CU fix).",
        ),
        (
            "Do it without changing eval thresholds.",
            {"name": "edit_file", "args": {"Path": "docs/NOTE.md"}},
            "Found a concrete mechanical bug in `lattice.py` (0 CU fix).",
        ),
        (
            "Investigate the read-only cache bug and fix it.",
            {"name": "edit_file", "args": {"Path": "docs/NOTE.md"}},
            "Found a concrete mechanical bug in `lattice.py` (0 CU fix).",
        ),
        (
            "Fix the bug; report only summary metrics.",
            {"name": "edit_file", "args": {"Path": "docs/NOTE.md"}},
            "Found a concrete mechanical bug in `lattice.py` (0 CU fix).",
        ),
    )
    for user_prompt, tool_call, reply in cases:
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": f"<USER_REQUEST>\n{user_prompt}\n</USER_REQUEST>",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [tool_call],
                },
                {
                    "step_index": 3,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": reply,
                },
            ],
        )
        res = rsi_hook.dispatch_hook(payload)
        assert res["decision"] == "continue", (user_prompt, reply)
        assert "DEFER-INSTEAD-OF-ACT" in res["reason"], (user_prompt, reply)


def test_stop_hook_allows_negated_historical_quoted_and_read_only_diagnostic_turns(
    tmp_path: pathlib.Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    payload = _stop_payload(transcript)

    for benign_reply in (
        "No concrete bug in lattice.py.",
        "Commit abc1234 shipped a 0 CU fix for drift.",
        "This resolved the concrete bug in train.py.",
        "The PR fixed that concrete bug in lattice.py.",
        "Does not have a concrete bug in lattice.py.",
        "PR #42 isolated a bug in train.py and merged the fix yesterday.",
        "The 0 CU fix is already on main.",
        "The concrete bug in lattice.py is already fixed.",
        "The concrete bug in lattice.py was fixed yesterday.",
        "The concrete bug in lattice.py has been resolved.",
        "The concrete bug in lattice.py is already on main.",
        "A concrete mechanical bug in lattice.py was already patched.",
        "That is not a concrete bug in lattice.py.",
        "This isn't a concrete bug.",
        "That is not a 0 CU fix.",
        "We didn't reproduce any concrete bug in lattice.py.",
        "Not a single concrete bug in lattice.py.",
        "Zero evidence of a concrete bug in lattice.py.",
        "Already fixed: concrete bug in lattice.py.",
        "Previously routing updated to fix NaN loss in stage1.",
        "The 0 CU fix already landed on main last week.",
        "The concrete bug in lattice.py is already fixed. What's next?",
        "The 0 CU fix is already on main. Ready to proceed?",
        "The concrete bug in lattice.py:206-212 is already fixed.",
        "The concrete bug in lattice.py#L206 was fixed yesterday.",
        "The concrete bug in lattice.py:206-212 is already on main.",
        "Committed and pushed the 0 CU fix for lattice.py to origin/main.",
        "Verified the 0 CU fix in lattice.py; 105/105 tests pass.",
        "Yes, the 0 CU fix is on main.",
        "All tests pass for the concrete bug fix in lattice.py.",
        "Not a 0 CU fix; requires GPU retraining.",
        "It requires retraining, not a 0 CU fix.",
        "Updated NOTE.md documenting the concrete bug in lattice.py (already fixed in dc4008cd).",
        "Concrete bug in lattice.py: already fixed in dc4008cd.",
        "Added `_UNFIXED_BUG_REPORT_RE` to block `found a bug in foo.py` reports.",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": "<USER_REQUEST>\nCheck the history\n</USER_REQUEST>",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": benign_reply,
                },
            ],
        )
        assert rsi_hook.dispatch_hook(payload) == {}, benign_reply

    # Explicit user read-only diagnostic requests (including negated fix verbs) exempt reporting.
    for ro_prompt in (
        "Diagnose the failure (read-only, do not edit src/).",
        "Read-only audit — do not fix the bug.",
        "Diagnose only; don't fix this yet.",
        "Read-only diagnostic: do not fix the code.",
        "Do not edit src/ or fix the bug; diagnose only.",
        "Diagnose why eval dropped; don't fix it yet.",
        "Read-only: diagnose why training stalled.",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": f"<USER_REQUEST>\n{ro_prompt}\n</USER_REQUEST>",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {
                            "name": "write_file",
                            "args": {"Path": "docs/research/NOTE.md"},
                        }
                    ],
                },
                {
                    "step_index": 3,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": "Found a concrete mechanical bug in `lattice.py` (0 CU fix). Left src/ untouched as requested.",
                },
            ],
        )
        assert rsi_hook.dispatch_hook(payload) == {}, ro_prompt
