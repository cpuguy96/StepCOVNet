from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking, e2e_eval, generator, runtime
from stepcovnet.core import pretrained, wsl_gpu
from stepcovnet.e2e_eval import (
    cli as eval_cli_mod,
)
from stepcovnet.e2e_eval import (
    multi_suite,
    stage1_cache,
    stage_helpers,
    types,
    watchdog,
)
from stepcovnet.stage1 import inference as stage1_inference


def _fake_report(
    run_name: str,
    *,
    e2e_score: float = 0.80,
    ev_f1_20ms: float = 0.78,
    guardrails_pass: bool = True,
    n_songs: int = 4,
    n_charts: int = 12,
    modes: tuple[str, ...] = ("e2e",),
) -> dict[str, Any]:
    return {
        "schema_version": types.SCHEMA_VERSION,
        "run_name": run_name,
        "n_songs": n_songs,
        "n_charts": n_charts,
        "modes": {
            mode: {
                "e2e_score": e2e_score,
                "ev_f1_20ms": ev_f1_20ms,
                "ev_f1_50ms": ev_f1_20ms + 0.05,
                "matched_note_kind_acc": 0.90,
                "matched_k4_arrow_acc": 0.75,
                "arrow_dist_match": 0.92,
                "style_match": 0.88,
                "density_ratio": 1.0,
                "n_violations": 0 if guardrails_pass else 2,
                "sm_tick_collisions": 0,
                "pack_monotonicity_rate": 1.0,
                "sec_per_song": 1.2,
                "guardrails_pass": guardrails_pass,
                "guardrail_failures": [] if guardrails_pass else ["violations"],
            }
            for mode in modes
        },
        "attribution": {
            "attribution_scope": "e2e_only",
            "primary_bottleneck": "none",
            "recommended_action": "keep",
        },
    }


def _make_song(tmp_path: pathlib.Path, key: str = "bundle/song1") -> types.E2eSongGroup:
    beat_times = np.arange(8, dtype=np.float64) * 0.5
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=beat_times[::4],
        bpm=120.0,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key=key,
        normalized_id="song1",
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0, 1.5], dtype=np.float64),
        gt_arrow_codes=np.array([1, 2, 4], dtype=np.int64),
        n_gt_beats=8,
        target_density=1.5,
        gt_beats=np.array([1.0, 2.0, 3.0], dtype=np.float64),
    )
    return types.E2eSongGroup(
        song_key=key,
        normalized_id="song1",
        audio_path=str(tmp_path / "song1.ogg"),
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )


def test_parse_suite_specs_and_existing_report_loaders(tmp_path: pathlib.Path) -> None:
    specs = multi_suite.parse_suite_specs(["allpad=a.json,b.json", "id_mg=c.json"])
    assert specs == [
        multi_suite.SuiteSpec(name="allpad", training_index_paths=("a.json", "b.json")),
        multi_suite.SuiteSpec(name="id_mg", training_index_paths=("c.json",)),
    ]

    with pytest.raises(ValueError, match="at least one"):
        multi_suite.parse_suite_specs([])
    with pytest.raises(ValueError, match="expected NAME=PATH"):
        multi_suite.parse_suite_specs(["missing_equals"])
    with pytest.raises(ValueError, match="Invalid suite name"):
        multi_suite.parse_suite_specs(["../evil=a.json"])
    with pytest.raises(ValueError, match="Duplicate suite name"):
        multi_suite.parse_suite_specs(["Fraxtil=a.json", "fraxtil=b.json"])
    with pytest.raises(ValueError, match="Reserved suite name"):
        multi_suite.parse_suite_specs(["multi_suite_summary=a.json"])
    with pytest.raises(ValueError, match="no manifest paths"):
        multi_suite.parse_suite_specs(["fraxtil= , "])

    # Atomic JSON cleanup on failure + empty aggregate guard.
    with (
        mock.patch.object(
            pathlib.Path, "replace", side_effect=OSError("fail"), autospec=True
        ),
        pytest.raises(OSError, match="fail"),
    ):
        multi_suite.atomic_write_json(tmp_path / "atomic_fail.json", {"ok": True})
    assert not list(tmp_path.glob(".atomic_fail.*.tmp.json"))
    with pytest.raises(ValueError, match="empty"):
        multi_suite.build_multi_suite_summary({}, modes=("e2e",))

    # Single-eval existing report loader edge cases.
    missing = tmp_path / "missing.json"
    assert multi_suite.load_existing_suite_report(missing, modes=("e2e",)) is None
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert multi_suite.load_existing_suite_report(bad_json, modes=("e2e",)) is None
    non_dict = tmp_path / "list.json"
    non_dict.write_text("[]", encoding="utf-8")
    assert multi_suite.load_existing_suite_report(non_dict, modes=("e2e",)) is None
    no_modes = tmp_path / "nomodes.json"
    no_modes.write_text('{"modes": "bad"}', encoding="utf-8")
    assert multi_suite.load_existing_suite_report(no_modes, modes=("e2e",)) is None
    missing_mode = tmp_path / "missing_mode.json"
    missing_mode.write_text(
        json.dumps(_fake_report("r1", modes=("oracle_grid",))), encoding="utf-8"
    )
    assert multi_suite.load_existing_suite_report(missing_mode, modes=("e2e",)) is None
    valid_path = tmp_path / "valid.json"
    rep_with_sig = {**_fake_report("r1"), "metadata": {"multi_suite_signature": "sigA"}}
    valid_path.write_text(json.dumps(rep_with_sig), encoding="utf-8")
    loaded_no_sig = multi_suite.load_existing_suite_report(valid_path, modes=("e2e",))
    assert loaded_no_sig is not None and loaded_no_sig["run_name"] == "r1"
    loaded = multi_suite.load_existing_suite_report(
        valid_path, modes=("e2e",), expected_signature="sigA"
    )
    assert loaded is not None and loaded["run_name"] == "r1"
    # Reject mismatched signature, bool e2e_score, and NaN e2e_score.
    assert (
        multi_suite.load_existing_suite_report(
            valid_path, modes=("e2e",), expected_signature="sigB"
        )
        is None
    )
    bool_score = tmp_path / "bool_score.json"
    bool_score.write_text(
        json.dumps({"modes": {"e2e": {"e2e_score": True}}}), encoding="utf-8"
    )
    assert multi_suite.load_existing_suite_report(bool_score, modes=("e2e",)) is None
    nan_score = tmp_path / "nan_score.json"
    nan_score.write_text('{"modes": {"e2e": {"e2e_score": NaN}}}', encoding="utf-8")
    assert multi_suite.load_existing_suite_report(nan_score, modes=("e2e",)) is None
    bad_mode_entry = tmp_path / "bad_mode_entry.json"
    bad_mode_entry.write_text('{"modes": {"e2e": "bad"}}', encoding="utf-8")
    assert (
        multi_suite.load_existing_suite_report(bad_mode_entry, modes=("e2e",)) is None
    )

    # Sweep existing report loader edge cases.
    assert (
        multi_suite.load_existing_sweep_reports(
            missing, modes=("e2e",), expected_count=2
        )
        is None
    )
    assert (
        multi_suite.load_existing_sweep_reports(
            bad_json, modes=("e2e",), expected_count=2
        )
        is None
    )
    assert (
        multi_suite.load_existing_sweep_reports(
            non_dict, modes=("e2e",), expected_count=2
        )
        is None
    )
    wrong_cnt = tmp_path / "wrong_cnt.json"
    wrong_cnt.write_text(
        json.dumps({"candidates": [_fake_report("c0")]}), encoding="utf-8"
    )
    assert (
        multi_suite.load_existing_sweep_reports(
            wrong_cnt, modes=("e2e",), expected_count=2
        )
        is None
    )
    bad_cand = tmp_path / "bad_cand.json"
    bad_cand.write_text(
        json.dumps({"candidates": [_fake_report("c0"), {"modes": {}}]}),
        encoding="utf-8",
    )
    assert (
        multi_suite.load_existing_sweep_reports(
            bad_cand, modes=("e2e",), expected_count=2
        )
        is None
    )
    ok_sweep = tmp_path / "ok_sweep.json"
    ok_sweep.write_text(
        json.dumps(
            {
                "multi_suite_signature": "swSig1",
                "candidates": [_fake_report("c0"), _fake_report("c1")],
            }
        ),
        encoding="utf-8",
    )
    loaded_sw = multi_suite.load_existing_sweep_reports(
        ok_sweep, modes=("e2e",), expected_count=2, expected_signature="swSig1"
    )
    assert loaded_sw is not None and len(loaded_sw) == 2
    assert (
        multi_suite.load_existing_sweep_reports(
            ok_sweep, modes=("e2e",), expected_count=2, expected_signature="swSig2"
        )
        is None
    )


def test_multi_suite_summary_tables_and_canonical_aggregates() -> None:
    reports = {
        "fraxtil": _fake_report("fraxtil", e2e_score=0.84, ev_f1_20ms=0.80),
        "f2": _fake_report("f2", e2e_score=0.82, ev_f1_20ms=0.79),
        "b1": _fake_report("b1", e2e_score=0.80, ev_f1_20ms=0.77),
        "b2": _fake_report("b2", e2e_score=0.78, ev_f1_20ms=0.76),
        "b3": _fake_report(
            "b3", e2e_score=0.76, ev_f1_20ms=0.74, guardrails_pass=False
        ),
    }
    summary = multi_suite.build_multi_suite_summary(
        reports,
        modes=("e2e",),
        reused_suites={"fraxtil"},
        output_paths={k: f"/tmp/{k}.json" for k in reports},
    )
    assert set(summary["aggregates"].keys()) == {"mean_all", "canon_4", "suite_5"}
    assert summary["aggregates"]["canon_4"]["e2e_score"] == pytest.approx(0.81)
    assert summary["aggregates"]["suite_5"]["e2e_score"] == pytest.approx(0.80)
    assert summary["aggregates"]["suite_5"]["guardrails_pass_count"] == 4
    table = multi_suite.format_multi_suite_table(summary)
    assert "fraxtil (cached)" in table
    assert "**4-Canon**" in table
    assert "**5-Suite**" in table

    # Non-canonical 2-suite table omits 4-Canon and 5-Suite.
    small = multi_suite.build_multi_suite_summary(
        {"allpad": reports["fraxtil"], "id_mg": reports["f2"]},
        modes=("e2e",),
    )
    assert set(small["aggregates"].keys()) == {"mean_all"}
    small_table = multi_suite.format_multi_suite_table(small)
    assert "4-Canon" not in small_table
    assert "5-Suite" not in small_table

    # Sweep cross-suite aggregation strips suite prefix and ranks descending.
    sweep_summary = multi_suite.build_multi_suite_sweep_summary(
        {
            "s1": [
                _fake_report("s1_arm_a", e2e_score=0.70),
                _fake_report("s1_arm_b", e2e_score=0.85),
            ],
            "s2": [
                _fake_report("s2_arm_a", e2e_score=0.72),
                _fake_report("s2_arm_b", e2e_score=0.87),
            ],
        },
        modes=("e2e",),
    )
    assert [c["candidate"] for c in sweep_summary["candidates"]] == ["arm_b", "arm_a"]
    sw_table = multi_suite.format_multi_suite_sweep_table(sweep_summary)
    assert "| 1 | arm_b |" in sw_table
    assert "| 2 | arm_a |" in sw_table

    # Fallback to sweep_index when prefix is absent, plus duplicate/empty/mismatch rejection.
    idx_summary = multi_suite.build_multi_suite_sweep_summary(
        {
            "s1": [
                {**_fake_report("s1_ "), "metadata": {"sweep_index": 0}},
                {**_fake_report("other_lbl"), "metadata": {"sweep_index": True}},
            ],
            "s2": [
                {**_fake_report("other_b"), "metadata": {"sweep_index": 0}},
                {**_fake_report("other_lbl"), "metadata": {"sweep_index": False}},
            ],
        },
        modes=("e2e",),
    )
    assert {c["candidate"] for c in idx_summary["candidates"]} == {"idx_0", "other_lbl"}
    with pytest.raises(ValueError, match="Empty sweep candidate label"):
        multi_suite.build_multi_suite_sweep_summary(
            {"s1": [_fake_report("")]}, modes=("e2e",)
        )
    with pytest.raises(ValueError, match="Duplicate sweep candidate label"):
        multi_suite.build_multi_suite_sweep_summary(
            {"s1": [_fake_report("s1_dup"), _fake_report("s1_dup")]}, modes=("e2e",)
        )
    with pytest.raises(ValueError, match="missing suites"):
        multi_suite.build_multi_suite_sweep_summary(
            {
                "s1": [_fake_report("s1_only_a")],
                "s2": [_fake_report("s2_only_b")],
            },
            modes=("e2e",),
        )


def test_cli_multi_suite_validation_single_load_resume_and_sweep(
    tmp_path: pathlib.Path,
) -> None:
    # CLI validation errors.
    for bad_argv in (
        [],
        ["--training_index_paths", "a.json", "--suite_specs", "s1=a.json"],
        ["--suite_specs", "s1=a.json"],
        [
            "--suite_specs",
            "s1=a.json",
            "--suite_output_dir",
            str(tmp_path),
            "--output",
            str(tmp_path / "x.json"),
        ],
        ["--suite_specs", "bad_spec", "--suite_output_dir", str(tmp_path)],
        ["--training_index_paths", "a.json", "--suite_output_dir", str(tmp_path)],
        ["--training_index_paths", "a.json", "--skip_existing_outputs"],
    ):
        with pytest.raises(SystemExit):
            eval_cli_mod.main(bad_argv)

    song = _make_song(tmp_path)
    out_dir = tmp_path / "multi_out"
    onset_stub = object()
    arrow_stub = object()

    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            runtime, "resolve_device", return_value=torch.device("cpu"), autospec=True
        ),
        mock.patch.object(
            pretrained, "resolve_onset_model_path", return_value="o.pt", autospec=True
        ),
        mock.patch.object(
            pretrained, "resolve_arrow_model_path", return_value="a.pt", autospec=True
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_model_auto",
            return_value=onset_stub,
            autospec=True,
        ) as mock_load_s1,
        mock.patch.object(
            generator,
            "load_arrow_model_auto",
            return_value=arrow_stub,
            autospec=True,
        ) as mock_load_s2,
        mock.patch.object(
            e2e_eval,
            "load_e2e_song_groups",
            return_value=[song],
            autospec=True,
        ),
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_pipeline",
            side_effect=lambda *a, **kw: {
                **_fake_report(
                    str(kw.get("run_name", "r")),
                    e2e_score=0.81 if "s1" in str(kw.get("run_name", "")) else 0.79,
                ),
                "metadata": dict(kw.get("metadata") or {}),
            },
            autospec=True,
        ) as mock_eval,
    ):
        rc = eval_cli_mod.main(
            [
                "--suite_specs",
                "s1=idx1.json",
                "s2=idx2.json",
                "--suite_output_dir",
                str(out_dir),
                "--modes",
                "e2e",
                "--cache_dir",
                "none",
                "--run_name",
                "exp",
            ]
        )
        assert rc == 0
        # Models loaded ONCE across both suites!
        assert mock_load_s1.call_count == 1
        assert mock_load_s2.call_count == 1
        assert mock_eval.call_count == 2
        assert (out_dir / "s1.json").is_file()
        assert (out_dir / "s2.json").is_file()
        summary = json.loads(
            (out_dir / "multi_suite_summary.json").read_text(encoding="utf-8")
        )
        assert summary["suite_order"] == ["s1", "s2"]
        assert summary["suites"]["s1"]["reused_existing"] is False
        assert summary["aggregates"]["mean_all"]["e2e_score"] == pytest.approx(0.80)

        # Re-run with --skip_existing_outputs + identical config: ZERO model loads!
        mock_load_s1.reset_mock()
        mock_load_s2.reset_mock()
        mock_eval.reset_mock()
        rc2 = eval_cli_mod.main(
            [
                "--suite_specs",
                "s1=idx1.json",
                "s2=idx2.json",
                "--suite_output_dir",
                str(out_dir),
                "--skip_existing_outputs",
                "--modes",
                "e2e",
                "--cache_dir",
                "none",
                "--run_name",
                "exp",
            ]
        )
        assert rc2 == 0
        assert mock_load_s1.call_count == 0
        assert mock_load_s2.call_count == 0
        assert mock_eval.call_count == 0
        summary2 = json.loads(
            (out_dir / "multi_suite_summary.json").read_text(encoding="utf-8")
        )
        assert summary2["suites"]["s1"]["reused_existing"] is True
        assert summary2["suites"]["s2"]["reused_existing"] is True

        # Re-run with --skip_existing_outputs + CHANGED --threshold: signature mismatch re-evaluates!
        rc3 = eval_cli_mod.main(
            [
                "--suite_specs",
                "s1=idx1.json",
                "s2=idx2.json",
                "--suite_output_dir",
                str(out_dir),
                "--skip_existing_outputs",
                "--threshold",
                "0.48",
                "--modes",
                "e2e",
                "--cache_dir",
                "none",
                "--run_name",
                "exp",
            ]
        )
        assert rc3 == 0
        assert mock_load_s1.call_count == 1
        assert mock_eval.call_count == 2
        # Multi-suite passes restore_onset_device=False so Stage-1 doesn't reload over warm Stage-2.
        assert all(
            call.kwargs.get("restore_onset_device") is False
            for call in mock_eval.call_args_list
        )

    # Multi-suite sweep mode + --skip_existing_outputs resume.
    sweep_file = tmp_path / "sweep.json"
    sweep_file.write_text(
        json.dumps([{"selection_temperature": 0.9}, {"selection_temperature": 1.0}]),
        encoding="utf-8",
    )
    sweep_out = tmp_path / "sweep_multi"
    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            runtime, "resolve_device", return_value=torch.device("cpu"), autospec=True
        ),
        mock.patch.object(
            pretrained, "resolve_onset_model_path", return_value="o.pt", autospec=True
        ),
        mock.patch.object(
            pretrained, "resolve_arrow_model_path", return_value="a.pt", autospec=True
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_model_auto",
            return_value=onset_stub,
            autospec=True,
        ) as mock_load_s1_sw,
        mock.patch.object(
            generator,
            "load_arrow_model_auto",
            return_value=arrow_stub,
            autospec=True,
        ) as mock_load_s2_sw,
        mock.patch.object(
            e2e_eval, "load_e2e_song_groups", return_value=[song], autospec=True
        ),
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_decoding_sweep",
            side_effect=lambda *a, **kw: [
                _fake_report(f"{kw['run_name_prefix']}_c0", e2e_score=0.75),
                _fake_report(f"{kw['run_name_prefix']}_c1", e2e_score=0.85),
            ],
            autospec=True,
        ) as mock_sw,
    ):
        rc_sw = eval_cli_mod.main(
            [
                "--suite_specs",
                "s1=idx1.json",
                "s2=idx2.json",
                "--suite_output_dir",
                str(sweep_out),
                "--sweep_config",
                str(sweep_file),
                "--modes",
                "e2e",
                "--cache_dir",
                "none",
            ]
        )
        assert rc_sw == 0
        assert mock_load_s1_sw.call_count == 1
        assert mock_load_s2_sw.call_count == 1
        assert mock_sw.call_count == 2
        sw_summary = json.loads(
            (sweep_out / "multi_suite_summary.json").read_text(encoding="utf-8")
        )
        assert sw_summary["kind"] == "sweep"
        assert sw_summary["candidates"][0]["candidate"] == "c1"

        # Resume skips both completed sweep suites with zero model loads.
        mock_load_s1_sw.reset_mock()
        mock_sw.reset_mock()
        rc_sw2 = eval_cli_mod.main(
            [
                "--suite_specs",
                "s1=idx1.json",
                "s2=idx2.json",
                "--suite_output_dir",
                str(sweep_out),
                "--sweep_config",
                str(sweep_file),
                "--skip_existing_outputs",
                "--modes",
                "e2e",
                "--cache_dir",
                "none",
            ]
        )
        assert rc_sw2 == 0
        assert mock_load_s1_sw.call_count == 0
        assert mock_sw.call_count == 0

        # Changed sweep config triggers signature mismatch & re-evaluation.
        sweep_file2 = tmp_path / "sweep2.json"
        sweep_file2.write_text(
            json.dumps(
                [{"selection_temperature": 0.7}, {"selection_temperature": 0.8}]
            ),
            encoding="utf-8",
        )
        rc_sw3 = eval_cli_mod.main(
            [
                "--suite_specs",
                "s1=idx1.json",
                "s2=idx2.json",
                "--suite_output_dir",
                str(sweep_out),
                "--sweep_config",
                str(sweep_file2),
                "--skip_existing_outputs",
                "--modes",
                "e2e",
                "--cache_dir",
                "none",
            ]
        )
        assert rc_sw3 == 0
        assert mock_load_s1_sw.call_count == 1
        assert mock_sw.call_count == 2
        assert all(
            call.kwargs.get("restore_onset_device") is False
            for call in mock_sw.call_args_list
        )


def test_phase1_is_fully_cached_and_runner_skips_stage2_offload(
    tmp_path: pathlib.Path,
) -> None:
    song = _make_song(tmp_path)
    grid = song.oracle_grid
    chart = song.charts[0]
    decoding = types.E2eDecodingConfig(
        selection_s1_hold_prior_alpha=0.5,
        s1_hold_end_alpha=0.25,
        selection_s1_jump_prior_alpha=0.3,
    )

    class _AuxModel:
        pass

    model = _AuxModel()
    disabled_cache = stage1_cache.E2eStage1Cache(None, onset_fingerprint="fp")
    assert not stage_helpers.phase1_is_fully_cached(
        [song],
        modes=(types.MODE_E2E,),
        decoding=decoding,
        onset_model=model,
        cache=disabled_cache,
    )

    cache = stage1_cache.E2eStage1Cache(tmp_path / "s1c", onset_fingerprint="fp")
    assert not stage_helpers.phase1_is_fully_cached(
        [song],
        modes=(types.MODE_E2E,),
        decoding=decoding,
        onset_model=model,
        cache=cache,
        check_silence_fp=True,
    )

    with (
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_hold_probs",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_hold_end_probs",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_jump_probs",
            return_value=True,
            autospec=True,
        ),
    ):
        # Missing grid -> False.
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
        )
        cache.save_grid(
            grid,
            song_key=song.song_key,
            beat_mode=types.MODE_E2E,
            beat_tracker=decoding.beat_tracker,
            snap_beats=decoding.snap_beats,
        )
        # Missing stems48_44k when requested -> False.
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
            want_stems48_44k=True,
        )
        cache.save_stems48_44k(
            np.zeros((8, 48, 36), dtype=np.float16),
            song_key=song.song_key,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        # Missing onsets -> False.
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
            want_stems48_44k=True,
        )
        onsets = np.array([0.5, 1.0, 1.5], dtype=np.float64)
        cache.save_onsets(
            onsets,
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        # Missing hold_probs -> False.
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
        )
        cache.save_hold_probs(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        # Missing hold_end_probs -> False.
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
        )
        cache.save_hold_end_probs(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        # Missing jump_probs -> False.
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
        )
        cache.save_jump_probs(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        # Missing slot_prob_grid when requested -> False.
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
            want_slot_grids=True,
        )
        cache.save_slot_prob_grid(
            np.zeros((8, 48), dtype=np.float32),
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        hits_before, misses_before = cache.cache_hits, cache.cache_misses
        assert stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
            want_slot_grids=True,
            want_stems48_44k=True,
        )
        assert (cache.cache_hits, cache.cache_misses) == (hits_before, misses_before)

        # MODE_ORACLE_ONSETS with no aux heads -> True immediately.
        plain_dec = types.E2eDecodingConfig(
            selection_s1_hold_prior_alpha=0.0,
            s1_hold_end_alpha=0.0,
            selection_s1_jump_prior_alpha=0.0,
        )
        assert stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=plain_dec,
            onset_model=model,
            cache=cache,
        )

    # Verify runner.evaluate_e2e_pipeline & evaluate_e2e_decoding_sweep do NOT offload
    # arrow_model to CPU on CUDA when phase1_is_fully_cached returns True.
    fake_cuda = torch.device("cuda:0")
    plain_dec = types.E2eDecodingConfig()
    with (
        mock.patch.object(
            runtime, "resolve_device", return_value=fake_cuda, autospec=True
        ),
        mock.patch.object(
            stage_helpers, "phase1_is_fully_cached", return_value=True, autospec=True
        ),
        mock.patch.object(
            stage_helpers, "set_arrow_model_device", return_value=False, autospec=True
        ) as mock_set_arrow,
        mock.patch.object(
            stage_helpers, "set_onset_model_device", autospec=True
        ) as mock_set_onset,
        mock.patch.object(stage_helpers, "release_beat_this_cuda_cache", autospec=True),
        mock.patch.object(stage_helpers, "release_hdemucs_cuda_cache", autospec=True),
        mock.patch.object(watchdog, "release_cuda_stage_cache", autospec=True),
        mock.patch.object(
            stage_helpers,
            "resolve_phase1_for_songs",
            return_value=[(song, {types.MODE_E2E: grid}, {types.MODE_E2E: [onsets]})],
            autospec=True,
        ),
        mock.patch.object(
            stage_helpers, "group_phase2_superbatches", return_value=[], autospec=True
        ),
    ):
        e2e_eval.evaluate_e2e_pipeline(
            [song],
            model,
            model,
            modes=(types.MODE_E2E,),
            decoding=plain_dec,
            device=fake_cuda,
            cache_dir=tmp_path / "s1c",
            restore_onset_device=False,
        )
        cpu_calls = [c for c in mock_set_arrow.call_args_list if c.args[1] == "cpu"]
        assert cpu_calls == []
        # With restore_onset_device=False, Stage-1 is NOT moved back onto CUDA over warm Stage-2!
        cuda_onset_calls = [
            c for c in mock_set_onset.call_args_list if c.args[1] == fake_cuda
        ]
        assert cuda_onset_calls == []

        mock_set_arrow.reset_mock()
        mock_set_onset.reset_mock()
        e2e_eval.evaluate_e2e_decoding_sweep(
            [song],
            model,
            model,
            [plain_dec],
            modes=(types.MODE_E2E,),
            device=fake_cuda,
            cache_dir=tmp_path / "s1c",
            restore_onset_device=False,
        )
        cpu_calls_sw = [c for c in mock_set_arrow.call_args_list if c.args[1] == "cpu"]
        assert cpu_calls_sw == []
        cuda_onset_calls_sw = [
            c for c in mock_set_onset.call_args_list if c.args[1] == fake_cuda
        ]
        assert cuda_onset_calls_sw == []

    # Check _path_stat_tag with real file on disk in compute_suite_run_signature.
    real_idx = tmp_path / "real_idx.json"
    real_idx.write_text("{}", encoding="utf-8")
    sig1 = multi_suite.compute_suite_run_signature(
        suite=multi_suite.SuiteSpec(name="s1", training_index_paths=(str(real_idx),)),
        split="val",
        exclude_normalized_ids=(),
        exclude_bundles=(),
        exclude_difficulties=(),
        max_songs=0,
        difficulties=None,
        modes=("e2e",),
        seeds=None,
        check_silence_fp=False,
        onset_paths=(str(real_idx),),
        onset_weights=(1.0,),
        onset_hold_weights=(1.0,),
        onset_jump_weights=(1.0,),
        onset_intro_weights=(1.0,),
        arrow_paths=(str(real_idx),),
        arrow_weights=(1.0,),
        arrow_blend_mode="probs",
        arrow_meta_stacker_path=None,
        selection_weight_int8=False,
        decoding=plain_dec,
        sweep_cfgs=None,
        run_name="s1",
    )
    assert len(sig1) == 32

    # Verify multi-suite CUDA + selection_s1_slot_prob_gate > 0 moves onset_model back to CUDA
    # after offloading arrow_model (and back to CPU in finally before restoring arrow_model).
    slot_dir = tmp_path / "slot_gate_multi"
    slot_sw_file = tmp_path / "slot_sw.json"
    slot_sw_file.write_text(
        json.dumps([{"selection_s1_slot_prob_gate": 0.4}]), encoding="utf-8"
    )
    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            runtime, "resolve_device", return_value=fake_cuda, autospec=True
        ),
        mock.patch.object(
            pretrained, "resolve_onset_model_path", return_value="o.pt", autospec=True
        ),
        mock.patch.object(
            pretrained, "resolve_arrow_model_path", return_value="a.pt", autospec=True
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_model_auto",
            return_value=model,
            autospec=True,
        ),
        mock.patch.object(
            generator, "load_arrow_model_auto", return_value=model, autospec=True
        ),
        mock.patch.object(
            e2e_eval, "load_e2e_song_groups", return_value=[song], autospec=True
        ),
        mock.patch.object(
            stage_helpers, "set_arrow_model_device", return_value=True, autospec=True
        ),
        mock.patch.object(
            stage_helpers, "set_onset_model_device", autospec=True
        ) as mock_slot_onset,
        mock.patch.object(watchdog, "release_cuda_stage_cache", autospec=True),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=lambda *a, **kw: (
                {p.name: np.array([0.5, 1.0, 1.5]) for p in kw["difficulties"]},
                song.oracle_grid,
            ),
            autospec=True,
        ),
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_pipeline",
            return_value=_fake_report("s1", modes=("oracle_onsets",)),
            autospec=True,
        ),
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_decoding_sweep",
            return_value=[_fake_report("s1_0", modes=("oracle_onsets",))],
            autospec=True,
        ),
    ):
        assert (
            eval_cli_mod.main(
                [
                    "--suite_specs",
                    "s1=idx1.json",
                    "--suite_output_dir",
                    str(slot_dir),
                    "--modes",
                    "oracle_onsets",
                    "--cache_dir",
                    "none",
                    "--selection_s1_slot_prob_gate",
                    "0.4",
                ]
            )
            == 0
        )
        assert [c.args[1] for c in mock_slot_onset.call_args_list] == [fake_cuda, "cpu"]
        mock_slot_onset.reset_mock()
        assert (
            eval_cli_mod.main(
                [
                    "--suite_specs",
                    "s1=idx1.json",
                    "--suite_output_dir",
                    str(tmp_path / "slot_gate_sw"),
                    "--sweep_config",
                    str(slot_sw_file),
                    "--modes",
                    "oracle_onsets",
                    "--cache_dir",
                    "none",
                ]
            )
            == 0
        )
        assert [c.args[1] for c in mock_slot_onset.call_args_list] == [fake_cuda, "cpu"]
