from __future__ import annotations

import argparse
import json
import pathlib
from unittest import mock

import pytest
import torch

from stepcovnet import e2e_eval
from stepcovnet.e2e_eval import eval_cli_helpers


def test_checkpoint_struct_bar_and_fingerprint_branches(
    tmp_path: pathlib.Path,
) -> None:
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"pt")

    # TypeError fallback (no mmap kwarg) -> RuntimeError -> warning -> companion JSON.
    calls = 0

    def _load_typeerr(*_a: object, **kw: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if "mmap" in kw:
            raise TypeError("no mmap")
        raise RuntimeError("corrupt")

    with mock.patch.object(torch, "load", side_effect=_load_typeerr, autospec=True):
        assert eval_cli_helpers._checkpoint_uses_struct_bar(ckpt) is False
    assert calls == 2

    # Non-TypeError exception path.
    with mock.patch.object(
        torch, "load", side_effect=RuntimeError("boom"), autospec=True
    ):
        assert eval_cli_helpers._checkpoint_uses_struct_bar(ckpt) is False

    # Top-level use_struct_bar key in checkpoint payload.
    with mock.patch.object(
        torch, "load", return_value={"use_struct_bar": True}, autospec=True
    ):
        assert eval_cli_helpers._checkpoint_uses_struct_bar(ckpt) is True

    # Payload without model_config or use_struct_bar falls through to companion JSON.
    bad_json = tmp_path / "m_config.json"
    bad_json.write_text("{bad", encoding="utf-8")
    with (
        mock.patch.object(torch, "load", return_value={"other": 1}, autospec=True),
        mock.patch.object(
            eval_cli_helpers.stage1_inference,
            "iter_checkpoint_config_candidates",
            return_value=[bad_json],
            autospec=True,
        ),
    ):
        assert eval_cli_helpers._checkpoint_uses_struct_bar(ckpt) is False

    # Companion JSON non-dict, nested model.use_struct_bar, and top-level use_struct_bar.
    arr_json = tmp_path / "arr.json"
    arr_json.write_text("[]", encoding="utf-8")
    nested_json = tmp_path / "nested.json"
    nested_json.write_text(
        json.dumps({"model": {"use_struct_bar": True}}), encoding="utf-8"
    )
    top_json = tmp_path / "top.json"
    top_json.write_text(json.dumps({"use_struct_bar": True}), encoding="utf-8")
    with mock.patch.object(
        eval_cli_helpers.stage1_inference,
        "iter_checkpoint_config_candidates",
        return_value=[arr_json, nested_json],
        autospec=True,
    ):
        assert (
            eval_cli_helpers._checkpoint_uses_struct_bar(tmp_path / "missing.pt")
            is True
        )
    with mock.patch.object(
        eval_cli_helpers.stage1_inference,
        "iter_checkpoint_config_candidates",
        return_value=[top_json],
        autospec=True,
    ):
        assert (
            eval_cli_helpers._checkpoint_uses_struct_bar(tmp_path / "missing.pt")
            is True
        )

    # compute_onset_fingerprint with struct_bar_flags + jump weights.
    fp = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(ckpt)],
        onset_weights=[1.0],
        onset_jump_weights=[1.0],
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_beat_card_weight=0.1,
        struct_bar_flags=[True],
    )
    assert len(fp) == 16


def test_validate_decoding_knobs_and_cli_args_errors() -> None:
    base = {
        "alpha": 0.0,
        "center": 0.25,
        "nk_temp": 1.0,
        "slot_gate": 0.0,
        "slot_gate_width": 0.1,
        "rate_control_bands": "v4",
    }
    for override, match in [
        ({"alpha": -1.0}, "hold_prior_alpha"),
        ({"center": 1.5}, "hold_prior_center"),
        ({"slot_gate": 1.5}, "slot_prob_gate"),
        ({"slot_gate_width": 0.0}, "slot_prob_gate_width"),
        ({"crossover_penalty": float("nan")}, "crossover_penalty"),
    ]:
        with pytest.raises(ValueError, match=match):
            eval_cli_helpers.validate_decoding_knobs(**{**base, **override})

    parser = argparse.ArgumentParser()
    args = argparse.Namespace(
        onset_model_path="",
        onset_model_paths=[],
        onset_weights=None,
        onset_hold_weights=None,
        onset_jump_weights=[1.0],
        arrow_model_path="",
        arrow_model_paths=[],
        arrow_meta_stacker_path="",
    )
    with pytest.raises(SystemExit):
        eval_cli_helpers.validate_cli_args(parser, args)

    args.onset_model_paths = ["a.pt", "b.pt"]
    args.onset_jump_weights = [1.0]  # length mismatch -> ValueError -> parser.error
    with pytest.raises(SystemExit):
        eval_cli_helpers.validate_cli_args(parser, args)

    args.onset_jump_weights = [0.5, 0.5]
    eval_cli_helpers.validate_cli_args(parser, args)


def test_print_summary_and_load_sweep_configs_errors(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_cli_helpers.print_summary(
        {
            "run_name": "demo",
            "n_songs": 1,
            "n_charts": 1,
            "modes": {
                "e2e": {
                    "guardrails_pass": False,
                    "guardrail_failures": ["violations"],
                    "e2e_score": 0.7,
                    "ev_f1_20ms": 0.7,
                    "ev_f1_50ms": 0.8,
                    "matched_note_kind_acc": 0.8,
                    "matched_k4_arrow_acc": 0.6,
                    "arrow_dist_match": 0.9,
                    "style_match": 0.9,
                    "density_ratio": 1.0,
                    "n_violations": 1,
                    "pack_monotonicity_rate": 1.0,
                    "sec_per_song": 2.0,
                    "worst_songs": [
                        {
                            "song_key": "p/s",
                            "ev_f1_20ms": 0.7,
                            "matched_note_kind_acc": 0.8,
                        }
                    ],
                }
            },
            "perf_profile": {
                "status": "WARN",
                "n_chart_decodes": 1,
                "sec_per_chart_decode": 0.5,
                "warnings": ["slow warn"],
                "notes": ["info note"],
            },
        }
    )
    out = capsys.readouterr().out
    assert "FAIL(violations)" in out
    assert "slow warn" in out
    assert "info note" in out
    assert "Worst songs (e2e)" in out

    base_cfg = e2e_eval.E2eDecodingConfig()
    bad_top = tmp_path / "bad_top.json"
    bad_top.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty JSON list"):
        eval_cli_helpers.load_sweep_configs(str(bad_top), base_cfg)

    bad_item = tmp_path / "bad_item.json"
    bad_item.write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        eval_cli_helpers.load_sweep_configs(str(bad_item), base_cfg)

    bad_field = tmp_path / "bad_field.json"
    bad_field.write_text(json.dumps([{"unknown_key": 1}]), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown decoding config"):
        eval_cli_helpers.load_sweep_configs(str(bad_field), base_cfg)

    bad_lv_mode = tmp_path / "bad_lv_mode.json"
    bad_lv_mode.write_text(
        json.dumps([{"selection_learned_verifier_mode": "invalid"}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="learned_verifier_mode"):
        eval_cli_helpers.load_sweep_configs(str(bad_lv_mode), base_cfg)

    bad_lv_blend = tmp_path / "bad_lv_blend.json"
    bad_lv_blend.write_text(
        json.dumps([{"selection_learned_verifier_blend": 1.5}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="learned_verifier_blend"):
        eval_cli_helpers.load_sweep_configs(str(bad_lv_blend), base_cfg)
