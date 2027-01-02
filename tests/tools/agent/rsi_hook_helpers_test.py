from __future__ import annotations

import json
import pathlib
import tempfile
from unittest import mock

from tools.agent import rsi_hook_helpers as rh


def test_tail_transcript_rows_and_state_io_edge_branches() -> None:
    assert rh.tail_transcript_rows("") == []
    assert rh.tail_transcript_rows("/nonexistent/transcript.jsonl") == []
    assert rh.load_hook_state(None) == {}
    rh.save_hook_state(None, {"a": 1})
    assert rh.state_file({}) is None
    assert rh.state_file({"artifactDirectoryPath": "/tmp/art"}) == pathlib.Path(
        "/tmp/art/scratch/.rsi_hook_state.json"
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        tp = root / "big.jsonl"
        filler = '{"type":"GENERIC","content":"' + ("x" * 200) + '"}\n'
        tp.write_text(
            filler * 1500
            + "\n"
            + "not-json\n"
            + "[]\n"
            + json.dumps({"type": "USER_INPUT", "content": "hi"})
            + "\n",
            encoding="utf-8",
        )
        rows = rh.tail_transcript_rows(str(tp))
        assert rows[-1]["type"] == "USER_INPUT"

        bad_state = root / "bad.json"
        bad_state.write_text("{bad", encoding="utf-8")
        assert rh.load_hook_state(bad_state) == {}

        with mock.patch.object(
            rh.pathlib.Path, "open", side_effect=OSError("no read"), autospec=True
        ):
            assert rh.tail_transcript_rows(str(tp)) == []
        with mock.patch.object(
            rh.pathlib.Path,
            "write_text",
            side_effect=OSError("no write"),
            autospec=True,
        ):
            rh.save_hook_state(root / "out.json", {"a": 1})


def test_turn_helpers_anomaly_detection_and_audit_status() -> None:
    assert rh._extract_turn_user_text([{"type": "PLANNER_RESPONSE"}]) == ""
    assert (
        rh.turn_promoted_steering_jrn(
            [
                {"type": "GENERIC"},
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "read_file", "args": {}},
                        {"name": "edit_file", "args": "not-a-dict"},
                        {"name": "edit_file", "args": {"Path": "./tools/foo.py"}},
                    ],
                },
            ]
        )
        is False
    )
    assert (
        rh.turn_had_non_doc_code_edit(
            [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "edit_file", "args": "bad"}],
                }
            ]
        )
        is True
    )
    assert (
        rh.turn_had_non_doc_code_edit(
            [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "edit_file", "args": {"Path": "./"}}],
                }
            ]
        )
        is True
    )
    assert (
        rh.turn_had_non_doc_code_edit(
            [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "edit_file", "args": {"Path": "./_tmp/a.py"}}
                    ],
                }
            ]
        )
        is False
    )
    assert (
        rh.turn_had_non_doc_code_edit(
            [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "edit_file", "args": {"Path": "./README.md"}}
                    ],
                }
            ]
        )
        is False
    )
    assert (
        rh.turn_had_non_doc_code_edit(
            [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "edit_file", "args": {"Path": "src/a.py"}}],
                }
            ]
        )
        is True
    )
    assert (
        rh.turn_had_non_doc_code_edit(
            [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "edit_file", "args": {"Path": "docs/notes.txt"}}
                    ],
                }
            ]
        )
        is False
    )

    # Anomaly detection: bg task header without/with Log output, exit 137.
    assert "OOM_OR_SIGKILL" in rh.detect_anomalies_in_text(
        "Command exited with code 137.", command_hint="pytest"
    )
    assert "OVERTRAIN_WARN" in rh.detect_anomalies_in_text(
        "[OVERTRAIN-WARN] live divergence: val_nll peaked at ep 6/20"
    )
    assert "OOM_OR_SIGKILL" in rh.detect_anomalies_in_text(
        "Tool is running as a background task\nLog output:\nOut of memory"
    )
    assert (
        rh.detect_anomalies_in_text("Tool is running as a background task\nno marker")
        == []
    )

    # Step tool name/command mapping with missing step_index or non-dict args.
    rows = [
        {
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"name": "run_command", "args": "not-dict"}],
        },
        {"type": "GENERIC", "step_index": "not-int"},
        {"type": "GENERIC", "step_index": 5},
    ]
    assert rh.latest_tool_name_by_step(rows) == {5: "run_command"}
    assert rh.latest_tool_command_by_step(rows) == {5: ""}

    assert rh.is_code_edit_path("./src/a.py") is True
    assert rh.is_code_edit_path("tests/a_test.py") is False
    assert rh.detect_anomalies_in_text("Command exited with code 137.") == [
        "OOM_OR_SIGKILL"
    ]
    assert (
        rh.turn_had_non_doc_code_edit(
            [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"name": "edit_file", "args": {"Path": "notes.bin"}}
                    ],
                }
            ]
        )
        is False
    )
    assert rh._unquote_arg('"{bad"') == "{bad"
    assert rh._unquote_arg('"a"b"') == 'a"b'
    assert rh._unquote_arg("123") == "123"
    assert rh._unquote_arg('"123"') == "123"
    assert rh._classify_audit_call({"name": "edit_file", "args": "bad"}) is None
    assert rh._classify_audit_call({"name": "read_file", "args": {}}) is None

    assert rh.check_blind_audit_status("") == (True, None, "")
    with tempfile.TemporaryDirectory() as tmp:
        tp = pathlib.Path(tmp) / "audit.jsonl"
        tp.write_text(
            "\n".join(
                [
                    json.dumps({"type": "GENERIC", "content": "x"}),
                    "not-json-edit_file",
                    json.dumps(
                        {
                            "type": "PLANNER_RESPONSE",
                            "step_index": 7,
                            "tool_calls": [
                                {"name": "edit_file", "args": {"Path": "src/foo.py"}}
                            ],
                        }
                    ),
                    json.dumps({"type": "GENERIC", "content": "edit_file"}),
                    json.dumps({"type": "GENERIC", "content": "x"}),
                    json.dumps(
                        {"type": "PLANNER_RESPONSE", "content": "no audit hints here"}
                    ),
                    json.dumps({"type": "PLANNER_RESPONSE", "content": "edit_file"})
                    + " {broken",
                    json.dumps("PLANNER_RESPONSE edit_file"),
                    json.dumps(
                        {
                            "type": "PLANNER_RESPONSE",
                            "content": "edit_file",
                            "tool_calls": ["bad", {"name": "read_file"}],
                        }
                    ),
                    json.dumps(
                        {
                            "type": "PLANNER_RESPONSE",
                            "step_index": "bad",
                            "tool_calls": [],
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        ok, step, desc = rh.check_blind_audit_status(str(tp))
        assert ok is False and step == 7 and "edit_file" in desc
        # Multi-chunk (>262KB) transcript scan hits carry branch.
        big_tp = pathlib.Path(tmp) / "big_audit.jsonl"
        pad = json.dumps({"type": "GENERIC", "content": "a" * 500}) + "\n"
        big_tp.write_text(pad * 600, encoding="utf-8")
        assert rh.check_blind_audit_status(str(big_tp)) == (True, None, "")
        with mock.patch.object(
            rh.pathlib.Path, "open", side_effect=OSError("boom"), autospec=True
        ):
            assert rh.check_blind_audit_status(str(tp)) == (True, None, "")


def test_rsi_hook_long_train_hints_include_stage2a(tmp_path: pathlib.Path) -> None:
    from tools.agent import rsi_hook

    tp = tmp_path / "t.jsonl"
    rows = [
        {"type": "USER_INPUT", "content": "launch stage2a"},
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 1,
            "tool_calls": [
                {
                    "name": "run_command",
                    "id": "c1",
                    "args": {"CommandLine": "python scripts/train_kind_planner.py"},
                }
            ],
        },
        {
            "type": "GENERIC",
            "step_index": 2,
            "tool_call_id": "c1",
            "content": (
                "Tool is running as a background task with task id: t1\n"
                "Task logs are available at: file:///tmp/s2a.log"
            ),
        },
    ]
    tp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = rsi_hook.handle_pre_invocation(
        {
            "transcriptPath": str(tp),
            "conversationId": "c_s2a",
            "artifactDirectoryPath": str(tmp_path),
        }
    )
    assert any(
        "RSI-HOOK:WATCH-TRAINING" in str(step) for step in res.get("injectSteps", [])
    )


def test_detect_anomalies_flags_nan_or_inf_loss_and_ignores_benign_tokens() -> None:
    for line in (
        "[ep 001/030] tr_ce=nan val_loss=nan ppl=nan acc=0.0000",
        "[ep 003/030] tr_loss=inf tr_ce=0.8123 lr=1.0e-4",
        "[ep 004/030] ema_val_loss=-inf acc=0.5000",
        "[ep 002/010] train_loss=NaN val_loss=0.1400",
        "[ep 002/010] loss=+Inf",
        "[ep 005/020] val_nll=nan kind=0.9000",
        "[ep 005/020] train_nll=-inf, val_nll=0.3100",
        "[eval] bce=inf total_loss=1.20",
        "[ep 002/010] ema_loss=NaN)",
        "[ep 002/010] val_ce=-nan val_bce=+inf ema_ppl=+nan.",
        "ce=nan",
        "{loss=inf}",
    ):
        assert "NAN_OR_INF_LOSS" in rh.detect_anomalies_in_text(line), line

    for clean in (
        "[ep 001/030] tr_ce=0.8123 val_loss=0.7653 ppl=2.150 acc=0.7212",
        "loss=info nan_count=0 inf_time=1.2s device=nan",
        "loss=nan-safe loss=inf/s val_loss=infinite",
    ):
        assert "NAN_OR_INF_LOSS" not in rh.detect_anomalies_in_text(clean), clean


def test_rsi_hook_helpers_submodule_facade_parity() -> None:
    from tools.agent import rsi_hook_anomalies, rsi_hook_turns

    assert rh.detect_anomalies_in_text is rsi_hook_anomalies.detect_anomalies_in_text
    assert rh.is_anomaly_scannable_row is rsi_hook_anomalies.is_anomaly_scannable_row
    assert rh.is_command_or_task_output is rsi_hook_anomalies.is_command_or_task_output
    assert rh.is_user_input_row is rsi_hook_anomalies.is_user_input_row
    assert rh.current_turn_rows is rsi_hook_turns.current_turn_rows
    assert rh.extract_turn_user_text is rsi_hook_turns.extract_turn_user_text
    assert (
        rh.is_whats_next_orientation_turn
        is rsi_hook_turns.is_whats_next_orientation_turn
    )
    assert (
        rh.is_read_only_diagnostic_turn is rsi_hook_turns.is_read_only_diagnostic_turn
    )
    assert rh.turn_has_steering_critique is rsi_hook_turns.turn_has_steering_critique
    assert rh.turn_promoted_steering_jrn is rsi_hook_turns.turn_promoted_steering_jrn
    assert rh.turn_had_code_edit is rsi_hook_turns.turn_had_code_edit
    assert rh.turn_had_non_doc_code_edit is rsi_hook_turns.turn_had_non_doc_code_edit
    assert rh.unquote_arg is rsi_hook_turns.unquote_arg
    assert rh.unquote_cmd_arg is rsi_hook_turns.unquote_cmd_arg


def test_rsi_hook_prose_submodule_facade_parity() -> None:
    from tools.agent import rsi_hook, rsi_hook_prose

    assert rsi_hook._ASK_INSTEAD_OF_ACT_RE is rsi_hook_prose.ASK_INSTEAD_OF_ACT_RE
    assert rsi_hook._DEFER_INSTEAD_OF_ACT_RE is rsi_hook_prose.DEFER_INSTEAD_OF_ACT_RE
    assert rsi_hook._DESTRUCTIVE_ONLY_RE is rsi_hook_prose.DESTRUCTIVE_ONLY_RE
    assert rsi_hook._INLINE_CODE_SPAN_RE is rsi_hook_prose.INLINE_CODE_SPAN_RE
    assert rsi_hook._has_unfixed_bug_report is rsi_hook_prose.has_unfixed_bug_report
    assert (
        rsi_hook._has_unexempt_ask_instead_of_act
        is rsi_hook_prose.has_unexempt_ask_instead_of_act
    )
    assert (
        rsi_hook._has_unexempt_self_deferral
        is rsi_hook_prose.has_unexempt_self_deferral
    )
