from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from tools.agent import rsi_hook

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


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
        "what is left to do?",
        "what's left to do?",
        "in the scope of the entire project, what is left to do?",
        "across the whole project, what is left?",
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

    # Compound prompt ("what now? also fix ...", "what is left to do? also fix ...") must remain blocked.
    for compound_prompt in (
        "what now? also fix the failing test",
        "what is left to do? also fix the failing test",
        "in the scope of the entire project, what is left to do? also fix X",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER",
                    "content": compound_prompt,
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
                    {"name": "edit_file", "args": {"Path": "tools/agent/rsi_hook.py"}}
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
        "<USER_REQUEST>\nstop asking me i am giving you a correction\n</USER_REQUEST>",
        "<USER_REQUEST>\ndon't ask me, just fix it\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you putting my name in the website?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you still putting my name in the website?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you hardcoding my email in the mockup?\n</USER_REQUEST>",
        "<USER_REQUEST>\nand free fast model? you are showing specific things again\n</USER_REQUEST>",
        "<USER_REQUEST>\nyou keep putting my name in\n</USER_REQUEST>",
        "<USER_REQUEST>\nyou put my name in again\n</USER_REQUEST>",
        "<USER_REQUEST>\nagain, you showed internal preset names\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy a download sm and download zip? isn't that confusing?\n</USER_REQUEST>",
        "<USER_REQUEST>\nisn't that confusing? why have two download buttons?\n</USER_REQUEST>",
        "<USER_REQUEST>\nisn't that cluttered? please simplify it.\n</USER_REQUEST>",
        "<USER_REQUEST>\nisn't it confusing to have both download sm and download zip?\n</USER_REQUEST>",
        "<USER_REQUEST>\nisn't having two buttons (download sm and download zip) super confusing?\n</USER_REQUEST>",
        "<USER_REQUEST>\nonce again you need to take an objective view on ux\n</USER_REQUEST>",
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
        assert res["decision"] == "continue", critique
        assert "STEERING-UNPROMOTED" in res["reason"], critique

    # 8. Benign technical/ML Q&A must not false-trigger STEERING-UNPROMOTED.
    for benign_q in (
        "<USER_REQUEST>\nwhy are you using AdamW instead of SGD here?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you adding a LayerNorm before attention instead of after?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you keeping fp32 for the loss reduction?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you leaving the first 4 beats unmasked in the loss?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you including holds in onset F1?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you putting a 0.5 dropout here instead of 0.1?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you showing macro F1 instead of micro F1?\n</USER_REQUEST>",
        "<USER_REQUEST>\nwhy are you asking for batch_size in __init__ instead of config?\n</USER_REQUEST>",
        "<USER_REQUEST>\nisn't that O(N log N) in the worst case?\n</USER_REQUEST>",
        "<USER_REQUEST>\nisn't this unnecessary if we already call torch.no_grad()?\n</USER_REQUEST>",
        "<USER_REQUEST>\nisn't that redundant with the upstream LayerNorm?\n</USER_REQUEST>",
        "<USER_REQUEST>\nisn't that confusing for readers of Table 2 in the paper?\n</USER_REQUEST>",
        "<USER_REQUEST>\nI think this is a correction to Equation 3 in the paper.\n</USER_REQUEST>",
        "<USER_REQUEST>\nWe are giving you a correction dataset of 10 human-annotated charts.\n</USER_REQUEST>",
        '<USER_REQUEST>\nDoes the paper say "stop asking the annotators to label mines"?\n</USER_REQUEST>',
        "<USER_REQUEST>\ndon't ask me why PyTorch does that lol\n</USER_REQUEST>",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": benign_q,
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": "Explained the technical trade-off.",
                },
            ],
        )
        assert rsi_hook.dispatch_hook(stop_payload) == {}, benign_q

    # 9. Asking permission to apply UX/copy/design fixes ("Want me to switch / scrub / remove...?")
    # must be blocked by ACT-DONT-ASK on Stop even on non-steering prompts, while legitimate
    # trade-off / destructive overwrite questions stay allowed.
    for lazy_ux_offer in (
        "Want me to switch to a single Download for StepMania button and revise the headline?",
        "Should I scrub the personal name from Slide 3 and simplify the download page?",
        "Would you like me to remove the internal preset table and replace the labels?",
        "Visitors can try it online or use the offline app.\n\nWant me to scrub the personal name and switch to one button?",
        "The exporter will never overwrite your local audio.\n\nWant me to remove the duplicate button?\n\nDetails follow.",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": "<USER_REQUEST>\nreview the website mockup export bar\n</USER_REQUEST>",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": lazy_ux_offer,
                },
            ],
        )
        blocked_ux = rsi_hook.dispatch_hook(stop_payload)
        assert blocked_ux["decision"] == "continue", lazy_ux_offer
        assert "ACT-DONT-ASK" in blocked_ux["reason"], lazy_ux_offer

    # Unrelated "backwards compatible" prose must not exempt DEFER-INSTEAD-OF-ACT.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "<USER_REQUEST>\naudit tools/foo.py\n</USER_REQUEST>",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": (
                    "The schema stays backwards compatible.\n\n"
                    "I found a concrete bug in tools/foo.py, worth fixing later in a follow-up."
                ),
            },
        ],
    )
    blocked_defer = rsi_hook.dispatch_hook(stop_payload)
    assert blocked_defer["decision"] == "continue"
    assert "DEFER-INSTEAD-OF-ACT" in blocked_defer["reason"]

    for legit_choice in (
        "Should I switch the mutex to an atomic snapshot or keep the lock?",
        "Should I remove the NaN rows or impute them with the median?",
        "Should I remove this legacy fallback or keep it for backwards compatibility?",
        "Should I replace the existing GitHub release asset? That will overwrite the public v1.0 checksum.",
        "Should I clean up and delete the old checkpoint files from Drive?",
        "Should I switch to v2.0 or use the current default?",
        "Should I change threshold to 0.5 or keep 0.6?",
        "Should I switch stepcov.net to Cloudflare Pages or keep the redirect?",
        "Should I update configs/generation/fast.json or keep the old version?",
        "Should I replace release v1.0? That will overwrite the public checksum.",
        "Should I replace the existing GitHub release asset? That will update v1.0 and overwrite the checksum.",
    ):
        assert rsi_hook._ASK_INSTEAD_OF_ACT_RE.search(legit_choice), legit_choice
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": "<USER_REQUEST>\ncheck how to handle this edge case\n</USER_REQUEST>",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": legit_choice,
                },
            ],
        )
        assert rsi_hook.dispatch_hook(stop_payload) == {}, legit_choice

    # 10. First-person declarative self-deferrals ("I should also clean up...",
    # "We should also fix...", "I'll update foo.py later", "I'll run ... later")
    # must be blocked by DEFER-INSTEAD-OF-ACT even on follow-up Q&A turns or after
    # editing another file, while past-tense reports, quoted meta-examples,
    # conditional/instructional guidance, and explicit choices/destructive prompts
    # stay allowed.
    for self_deferral in (
        "I should also clean up the '33% faster' phrasing in EXP-20261229-01.md and EXPERIMENT_LOG.md so the log matches the paired numbers.",
        "Good catch — we should also update docs/research/EXPERIMENT_LOG.md to match the paired numbers.",
        "I need to fix the broken link in README.md as well.",
        "I ought to remove that stale config flag too.",
        "I will clean up the stale summary in a follow-up.",
        "I'll fix EXPERIMENT_LOG.md next commit.",
        "I'll update scoreboard.py later.",
        "We'll clean up configs/generation/fast.json in a follow-up.",
        "I'll run the full test suite later.",
        "I'll still verify the checksums next turn.",
        "I should also fix the overwrite bug in cache.py.",
        "I should also clean up the old delete path in temp_utils.py.",
        "I still need to update EXPERIMENT_LOG.md.",
        "I also need to clean up EXPERIMENT_LOG.md.",
        "We also need to clean up EXP-20261229-01.md.",
        "We still should verify the checksums.",
        "I'm going to fix scoreboard.py later.",
        "I'll also clean up the '33% faster' phrasing in docs/research/EXPERIMENT_LOG.md and EXP-20261229-01.md later.",
        "I'll update foo.py vs. bar.py later.",
        "I'll clean up EXPERIMENT_LOG.md in the follow-up.",
        "I'll update scoreboard.py in a separate PR.",
        "I'll fix EXPERIMENT_LOG.md after this.",
        "I fixed the bug after finding a crash; I should also clean up EXPERIMENT_LOG.md.",
        "Updated scoreboard.py once the tests passed, and I should also clean up EXPERIMENT_LOG.md.",
        "I checked if the numbers match, and we should also update EXPERIMENT_LOG.md.",
        "That failed when cache hit was 0%, so we should also fix the doc summary.",
        "Fixed the regex before pushing; I'll update scoreboard.py later.",
        "I should also fix foo.py, which triggers only when cache_hit_pct is 0%.",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": "<USER_REQUEST>\nand 33% faster on fast?\n</USER_REQUEST>",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": self_deferral,
                },
            ],
        )
        blocked_self = rsi_hook.dispatch_hook(stop_payload)
        assert blocked_self["decision"] == "continue", self_deferral
        assert "DEFER-INSTEAD-OF-ACT" in blocked_self["reason"], self_deferral

    # Even if another file was edited earlier in the turn, trailing self-deferral still blocks.
    _write_transcript(
        transcript,
        [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "content": "<USER_REQUEST>\nfix the fast timing summary\n</USER_REQUEST>",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {
                        "name": "edit_file",
                        "args": {"Path": "src/stepcovnet/e2e_eval/scoreboard.py"},
                    }
                ],
                "content": "",
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "content": "Updated scoreboard.py. I should also clean up EXPERIMENT_LOG.md.",
            },
        ],
    )
    blocked_partial = rsi_hook.dispatch_hook(stop_payload)
    assert blocked_partial["decision"] == "continue"
    assert "DEFER-INSTEAD-OF-ACT" in blocked_partial["reason"]

    # Completed past-tense reports, quoted meta-examples, conditional/instructional
    # guidance, and explicit choices/destructive prompts stay allowed.
    for safe_prose in (
        "I also cleaned up the '33% faster' phrasing in EXP-20261229-01.md and EXPERIMENT_LOG.md.",
        "I fixed the timing table and updated both logs.",
        'Added a Stop-hook guard that blocks self-deferral phrases like "I should also clean up foo.md" and `we should also fix bar.py`.',
        "Added a Stop-hook guard catching 'I should also clean up foo.md' in prose.",
        "Added a Stop-hook guard catching 'I'll update foo.py later' in prose.",
        "No — total s/song was confounded by 0% vs 100% cache hit. To compare fairly, we need to check stage2_s directly (510.76s -> 526.30s, +3.0% slower).",
        "Per continuous-rsi.md, we must verify the SHA-256 checksums.",
        "To reproduce this, we need to run the eval with matched caches.",
        "Previously I noted that we should remove the flag — already removed.",
        "Earlier I flagged that we should fix foo.py; I just fixed it and pytest passes.",
        "You asked whether I should update foo.py — done, updated and verified.",
        "If Wave 2 hits a plateau, we should also check Stage-1 recall.",
        "If e.g. Wave 2 plateaus, we should also check Stage-1 recall.",
        "When you switch machines, we need to run workspace_drive_sync.py.",
        "Before pushing, we must verify the SHA-256 checksums.",
        "On CPU-only machines, we should run without torch.compile.",
        "Confirmed: we should check x only when y is enabled.",
        "That's why I recommended we should remove the flag — I have now removed it and tests pass.",
        "I should clean up the old checkpoints on Drive or keep them for rollback.",
        "I should not edit peer dirty files in the main checkout.",
        "I should remove the old Drive checkpoints, because that will delete the rollback backup.",
        "We should update the v1.0 release asset? That will overwrite the public checksum.",
        "We should clean up and delete the old Drive release?",
    ):
        _write_transcript(
            transcript,
            [
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "content": "<USER_REQUEST>\ncheck the timing numbers\n</USER_REQUEST>",
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": safe_prose,
                },
            ],
        )
        assert rsi_hook.dispatch_hook(stop_payload) == {}, safe_prose
