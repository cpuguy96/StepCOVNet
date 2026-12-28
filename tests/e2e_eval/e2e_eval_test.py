import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, e2e_eval, generator
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import constants as sel_constants
from tests.e2e_eval import _e2e_eval_helpers
from tests.e2e_eval._e2e_eval_helpers import _healthy_summary

# Re-exported via submodule attributes for sibling tests (e.g. eval_e2e_charts_test.py).
_tiny_arrow_wrapper = _e2e_eval_helpers._tiny_arrow_wrapper
_write_temp_manifest = _e2e_eval_helpers._write_temp_manifest


def test_max_same_panel_streak_cases() -> None:
    assert e2e_eval.max_same_panel_streak(np.zeros((0,), dtype=np.int64)) == 0
    # Alternating L, D, U, R -> codes 64, 16, 4, 1
    alt = np.array([64, 16, 4, 1], dtype=np.int64)
    assert e2e_eval.max_same_panel_streak(alt) == 1
    # 3 consecutive Left presses then Jump (L+R = 65) then 7 consecutive Right presses
    seq = np.array([64, 64, 64, 65, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    assert e2e_eval.max_same_panel_streak(seq) == 7


def test_jsd_similarity_from_counts() -> None:
    a = np.array([10.0, 20.0, 30.0])
    assert e2e_eval.jsd_similarity_from_counts(a, a) == pytest.approx(1.0)
    b = np.array([60.0, 0.0, 0.0])
    c = np.array([0.0, 60.0, 0.0])
    assert e2e_eval.jsd_similarity_from_counts(b, c) < 0.35
    assert e2e_eval.jsd_similarity_from_counts(np.zeros(3), np.zeros(3)) == 1.0
    assert e2e_eval.jsd_similarity_from_counts(np.zeros(3), a) == 0.0


def test_score_generated_chart_exact_mirrored_jitter_and_empty() -> None:
    gt_times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    gt_beats = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    # L tap (64), D hold start (32), D hold end (48), R tap (1)
    gt_codes = np.array([64, 32, 48, 1], dtype=np.int64)

    exact = e2e_eval.score_generated_chart(
        gt_times, gt_codes, gt_times, gt_codes, pred_beats=gt_beats, gt_beats=gt_beats
    )
    assert exact["ev_f1_20ms"] == pytest.approx(1.0)
    assert exact["matched_note_kind_acc"] == pytest.approx(1.0)
    assert exact["matched_exact_arrow_acc"] == pytest.approx(1.0)
    assert exact["matched_k4_arrow_acc"] == pytest.approx(1.0)
    assert exact["matched_hold_f1"] == pytest.approx(1.0)
    assert exact["n_violations"] == 0

    # Mirror L<->R (mode 1): R tap (1), D hold start (32), D hold end (48), L tap (64)
    # Use L/R hold start/end so every element differs from GT under L<->R mirror
    gt_lr = np.array([64, 128, 192, 1], dtype=np.int64)
    mirrored_lr = sel_constants.MIRROR_TABLES[1, gt_lr]
    mirrored = e2e_eval.score_generated_chart(
        gt_times,
        mirrored_lr,
        gt_times,
        gt_lr,
        pred_beats=gt_beats,
        gt_beats=gt_beats,
    )
    assert mirrored["matched_exact_arrow_acc"] == pytest.approx(0.0)
    assert mirrored["matched_k4_arrow_acc"] == pytest.approx(1.0)
    assert mirrored["matched_note_kind_acc"] == pytest.approx(1.0)

    # 35ms timing offset -> misses 20ms, matches 50ms
    jittered = e2e_eval.score_generated_chart(
        gt_times + 0.035, gt_codes, gt_times, gt_codes
    )
    assert jittered["ev_f1_20ms"] == pytest.approx(0.0)
    assert jittered["ev_f1_50ms"] == pytest.approx(1.0)

    # Empty prediction safety
    empty = e2e_eval.score_generated_chart(
        np.zeros((0,)), np.zeros((0,), dtype=np.int64), gt_times, gt_codes
    )
    assert empty["ev_f1_20ms"] == 0.0
    assert empty["n_pred_steps"] == 0

    # Violation + fast jack detection: orphaned hold end (3) and rapid same-panel taps
    bad_codes = np.array([192, 64, 64, 64], dtype=np.int64)
    bad_beats = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)
    bad = e2e_eval.score_generated_chart(
        gt_times, bad_codes, gt_times, gt_codes, pred_beats=bad_beats, gt_beats=gt_beats
    )
    assert bad["n_violations"] > 0
    assert bad["fast_jack_rate"] > 0.0


def test_compute_pack_monotonicity() -> None:
    mono_ok = e2e_eval.compute_pack_monotonicity(
        {
            "song_a": [(3, 0.5, 40), (6, 1.2, 95), (10, 2.5, 200)],
            "song_b": [(10, 2.0, 150)],
        }
    )
    assert mono_ok == {"n_pairs": 2, "n_monotonic": 2, "pack_monotonicity_rate": 1.0}

    mono_bad = e2e_eval.compute_pack_monotonicity(
        {"song_a": [(3, 0.5, 120), (6, 1.2, 80), (10, 2.5, 200)]}
    )
    assert mono_bad["n_pairs"] == 2
    assert mono_bad["n_monotonic"] == 1
    assert mono_bad["pack_monotonicity_rate"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("overrides", "expected_failure"),
    [
        ({"n_violations": 2}, "violations"),
        ({"doublestep_rate": 0.05, "gt_doublestep_rate": 0.002}, "doublestep"),
        ({"fast_jack_rate": 0.12, "gt_fast_jack_rate": 0.01}, "fast_jack"),
        ({"crossover_rate": 0.28, "gt_crossover_rate": 0.18}, "crossover"),
        ({"candle_rate": 0.025, "gt_candle_rate": 0.010}, "candle"),
        ({"arrow_dist_match": 0.80}, "arrow_dist"),
        ({"panel_entropy": 0.60}, "panel_entropy"),
        ({"max_same_panel_streak": 8}, "streak"),
        ({"pack_monotonicity_rate": 0.50, "n_monotonicity_pairs": 4}, "monotonicity"),
    ],
)
def test_compute_e2e_score_guardrails(
    overrides: dict[str, object], expected_failure: str
) -> None:
    healthy = _healthy_summary()
    ok = e2e_eval.compute_e2e_score(healthy)
    assert ok["guardrails_pass"] is True
    assert ok["guardrail_failures"] == []
    assert 0.0 <= ok["e2e_score"] <= 1.0

    broken = dict(healthy)
    broken.update(overrides)
    res = e2e_eval.compute_e2e_score(broken)
    assert res["guardrails_pass"] is False
    assert expected_failure in res["guardrail_failures"]


def test_compute_e2e_score_streak_respects_gt_anchor() -> None:
    anchored = dict(_healthy_summary())
    anchored["gt_max_same_panel_streak"] = 8
    anchored["max_same_panel_streak"] = 7
    ok = e2e_eval.compute_e2e_score(anchored)
    assert ok["guardrails_pass"] is True

    anchored["max_same_panel_streak"] = 9
    bad = e2e_eval.compute_e2e_score(anchored)
    assert bad["guardrails_pass"] is False
    assert "streak" in bad["guardrail_failures"]


def test_compute_e2e_score_crossover_and_candle_gt_anchors() -> None:
    anchored = dict(_healthy_summary())
    anchored["gt_crossover_rate"] = 0.183
    anchored["crossover_rate"] = 0.210  # 1.15x GT <= 1.45x
    anchored["gt_candle_rate"] = 0.0107
    anchored["candle_rate"] = 0.0180  # 1.68x GT <= 2.0x
    ok = e2e_eval.compute_e2e_score(anchored)
    assert ok["guardrails_pass"] is True

    bad_xo = dict(anchored, crossover_rate=0.275)  # 1.50x GT > 1.45x
    res_xo = e2e_eval.compute_e2e_score(bad_xo)
    assert res_xo["guardrails_pass"] is False
    assert "crossover" in res_xo["guardrail_failures"]

    bad_candle = dict(anchored, candle_rate=0.0234)  # 2.19x GT > 2.0x
    res_c = e2e_eval.compute_e2e_score(bad_candle)
    assert res_c["guardrails_pass"] is False
    assert "candle" in res_c["guardrail_failures"]


@pytest.mark.parametrize(
    ("mode_summaries", "expected_bottleneck"),
    [
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.55,
                    "alignment_quality": 0.92,
                    "playability_quality": 0.95,
                    "density_abs_err": 0.02,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.90,
                    "alignment_quality": 0.93,
                    "playability_quality": 0.95,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.94,
                    "playability_quality": 0.96,
                },
            },
            "beat_tracking",
        ),
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.65,
                    "alignment_quality": 0.92,
                    "playability_quality": 0.95,
                    "density_abs_err": 0.02,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.66,
                    "alignment_quality": 0.93,
                    "playability_quality": 0.95,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.94,
                    "playability_quality": 0.96,
                },
            },
            "stage1_placement",
        ),
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.95,
                    "alignment_quality": 0.95,
                    "playability_quality": 0.95,
                    "density_abs_err": 0.80,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.96,
                    "alignment_quality": 0.95,
                    "playability_quality": 0.95,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.96,
                    "playability_quality": 0.96,
                },
            },
            "density_calibration",
        ),
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.94,
                    "alignment_quality": 0.60,
                    "playability_quality": 0.65,
                    "density_abs_err": 0.01,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.95,
                    "alignment_quality": 0.62,
                    "playability_quality": 0.68,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.96,
                    "playability_quality": 0.96,
                },
            },
            "stage1_to_stage2_handoff",
        ),
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.94,
                    "alignment_quality": 0.60,
                    "playability_quality": 0.65,
                    "density_abs_err": 0.01,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.95,
                    "alignment_quality": 0.62,
                    "playability_quality": 0.66,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.64,
                    "playability_quality": 0.67,
                },
            },
            "stage2_or_post_decoding",
        ),
    ],
)
def test_compute_stage_attribution_routing(
    mode_summaries: dict[str, dict[str, float]], expected_bottleneck: str
) -> None:
    attr = e2e_eval.compute_stage_attribution(mode_summaries)
    assert attr["attribution_scope"] == "full_3mode"
    assert attr["primary_bottleneck"] == expected_bottleneck
    assert len(attr["ranked_bottlenecks"]) == 5

    e2e_only = e2e_eval.compute_stage_attribution({"e2e": mode_summaries["e2e"]})
    assert e2e_only["attribution_scope"] == "e2e_only"
    assert len(e2e_only["ranked_bottlenecks"]) == 3


def test_load_e2e_song_groups_dedup_and_filters() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx1 = _write_temp_manifest(
            root,
            manifest_name="idx1.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        ),
                        ("easy", 3, [0.5, 1.5], ["1000", "0001"]),
                    ],
                ),
                (
                    "pack_a",
                    "song_beta",
                    [("hard", 8, [0.5, 1.0, 1.5], ["1000", "0010", "0001"])],
                ),
            ],
        )
        # Second manifest duplicates song_alpha and adds song_gamma
        idx2 = _write_temp_manifest(
            root,
            manifest_name="idx2.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        ),
                        ("easy", 3, [0.5, 1.5], ["1000", "0001"]),
                    ],
                ),
                (
                    "pack_b",
                    "song_gamma",
                    [("medium", 6, [0.5, 1.0], ["1000", "0001"])],
                ),
            ],
        )

        groups = e2e_eval.load_e2e_song_groups([idx1, idx2], split="val")
        assert [g.song_key for g in groups] == [
            "pack_a/song_alpha",
            "pack_a/song_beta",
            "pack_b/song_gamma",
        ]
        # song_alpha charts sorted ascending by meter (easy=3, challenge=10) and deduped
        assert [c.difficulty for c in groups[0].charts] == ["easy", "challenge"]

        filtered = e2e_eval.load_e2e_song_groups(
            [idx1, idx2],
            split="val",
            exclude_normalized_ids={"song_beta"},
            difficulties={"challenge"},
            max_songs=1,
        )
        assert len(filtered) == 1
        assert filtered[0].song_key == "pack_a/song_alpha"
        assert [c.difficulty for c in filtered[0].charts] == ["challenge"]


def test_load_e2e_song_groups_excludes_bundles_diffs_and_negative_bpm() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx = _write_temp_manifest(
            root,
            manifest_name="idx.json",
            songs=[
                (
                    "pad_pack",
                    "song_ok",
                    [
                        ("challenge", 10, [0.5, 1.0], ["1000", "0001"]),
                        ("edit", 12, [0.5, 1.0], ["1000", "0001"]),
                    ],
                ),
                (
                    "mizuki_s_simfiles",
                    "song_kb",
                    [("challenge", 11, [0.5, 1.0], ["1000", "0001"])],
                ),
                (
                    "pad_pack",
                    "song_neg_bpm",
                    [("hard", 8, [0.5, 1.0], ["1000", "0001"])],
                ),
            ],
        )
        # Inject a negative later BPM segment into song_neg_bpm
        neg_chart_path = root / "pad_pack" / "song_neg_bpm" / "song_neg_bpm.chart.json"
        neg_doc = json.loads(neg_chart_path.read_text(encoding="utf-8"))
        neg_doc["metadata"]["bpm_segments"].append({"start_beat": 4.0, "bpm": -132.0})
        neg_chart_path.write_text(json.dumps(neg_doc, indent=2), encoding="utf-8")

        groups = e2e_eval.load_e2e_song_groups(
            [idx],
            split="val",
            exclude_bundles={"mizuki_s_simfiles"},
            exclude_difficulties={"edit"},
        )
        assert [g.song_key for g in groups] == ["pad_pack/song_ok"]
        assert [c.difficulty for c in groups[0].charts] == ["challenge"]


def test_evaluate_e2e_pipeline_3mode_and_stage1_cache() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx = _write_temp_manifest(
            root,
            manifest_name="idx.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        ("easy", 3, [0.5, 1.5], ["1000", "0001"]),
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        ),
                    ],
                )
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()
        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        cache_dir = root / "e2e_cache"

        def _fake_predict_pack(
            _audio_path: str,
            _onset_model: object,
            *,
            difficulties: tuple[stage1_inference.DifficultyPreset, ...] = (),
            beat_grid: beat_tracking.BeatGrid | None = None,
            **_kwargs: object,
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            out: dict[str, np.ndarray] = {}
            for preset in difficulties:
                out[preset.name] = (
                    np.array([0.5, 1.5], dtype=np.float64)
                    if preset.meter <= 4
                    else np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
                )
            return out, (beat_grid or fake_grid)

        def _fake_decode_pack(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for onsets, *_ in chart_specs:
                times = np.asarray(onsets, dtype=np.float64)
                codes = np.resize(np.array([64, 16, 4, 1], dtype=np.int64), times.size)
                out.append((times, codes))
            return out

        with (
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ) as mock_est,
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_predict_pack,
                autospec=True,
            ) as mock_pack,
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_decode_pack,
                autospec=True,
            ) as mock_decode,
        ):
            # Warm one-time librosa/Numba JIT outside evaluate_e2e_pipeline's
            # wall-clock timer so a cold worker's 14s JIT compile cannot trip
            # the 10s overhead_pct > 30% perf-profile WARN threshold.
            import librosa

            _warm_y = np.zeros(2048, dtype=np.float32)
            librosa.onset.onset_strength(y=_warm_y, sr=22050)
            librosa.piptrack(y=_warm_y, sr=22050)

            report1 = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e", "oracle_grid", "oracle_onsets"),
                cache_dir=cache_dir,
                onset_fingerprint="fp_v1",
                run_name="run_one",
            )
            assert report1["schema_version"] == e2e_eval.SCHEMA_VERSION
            assert report1["run_name"] == "run_one"
            assert set(report1["modes"].keys()) == {
                "e2e",
                "oracle_grid",
                "oracle_onsets",
            }
            e2e_m = report1["modes"]["e2e"]
            assert e2e_m["ev_f1_20ms"] == pytest.approx(1.0)
            assert e2e_m["pack_monotonicity_rate"] == pytest.approx(1.0)
            assert e2e_m["sm_tick_collisions"] == 0
            assert "pack_a/song_alpha" in e2e_m["per_song"]
            assert set(e2e_m["by_difficulty"].keys()) == {"easy", "challenge"}
            assert "pack_a" in e2e_m["by_bundle"]
            assert report1["perf_profile"]["status"] == "PASS"
            assert report1["attribution"]["attribution_scope"] == "full_3mode"
            assert len(e2e_m["worst_songs"]) == 1
            # 1 estimate_beats call + 1 batched predict_itgpt_pack_from_audio per Stage-1 mode (e2e, oracle_grid)
            # + 1 flattened decode_pack_arrows_for_onsets call covering all 3 modes (2 charts * 3 modes = 6 specs)
            assert mock_est.call_count == 1
            assert mock_pack.call_count == 2
            assert mock_decode.call_count == 1
            assert len(mock_decode.call_args.args[0]) == 6

            mock_est.reset_mock()
            mock_pack.reset_mock()
            mock_decode.reset_mock()

            # Second run with same cache_dir + onset_fingerprint must skip BeatGrid & Stage-1
            report2 = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e", "oracle_grid", "oracle_onsets"),
                cache_dir=cache_dir,
                onset_fingerprint="fp_v1",
                run_name="run_two",
            )
            assert mock_est.call_count == 0
            assert mock_pack.call_count == 0
            assert mock_decode.call_count == 1
            assert report2["cache_stats"]["hits"] == 5
            assert report2["cache_stats"]["misses"] == 0
            assert report2["perf_profile"]["cache_hit_pct"] == pytest.approx(100.0)


def test_selection_note_kind_temperature_plumbing_in_e2e_cli_and_sweep() -> None:
    from stepcovnet.e2e_eval import eval_cli as e2e_eval_cli

    parser = e2e_eval_cli.build_parser()
    defaults = parser.parse_args(["--training_index_paths", "idx.json"])
    assert defaults.selection_note_kind_temperature == pytest.approx(1.0)
    custom = parser.parse_args(
        [
            "--training_index_paths",
            "idx.json",
            "--selection_note_kind_temperature",
            "0.55",
        ]
    )
    assert custom.selection_note_kind_temperature == pytest.approx(0.55)
    e2e_eval_cli.validate_cli_args(parser, custom)

    for bad_nk in ("0.0", "-0.1", "nan", "inf", "-inf"):
        with pytest.raises(SystemExit):
            bad = parser.parse_args(
                [
                    "--training_index_paths",
                    "idx.json",
                    "--selection_note_kind_temperature",
                    bad_nk,
                ]
            )
            e2e_eval_cli.validate_cli_args(parser, bad)

    cfg = e2e_eval.E2eDecodingConfig(selection_note_kind_temperature=0.5)
    assert cfg.selection_note_kind_temperature == pytest.approx(0.5)
    assert cfg.selection_rate_control_bands == "v4"
    assert cfg.selection_s1_hold_prior_per_diff is False
    assert cfg.selection_s1_hold_prior_jump_guard == "none"
    assert cfg.selection_s1_slot_prob_gate == pytest.approx(0.0)

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        sweep_json = root / "sweep.json"
        sweep_json.write_text(
            json.dumps(
                [
                    {
                        "selection_note_kind_temperature": 0.55,
                        "selection_rate_control_bands": "cp0",
                        "selection_s1_hold_prior_per_diff": True,
                        "selection_s1_hold_prior_jump_guard": "preserve_jump_odds",
                        "selection_s1_slot_prob_gate": 0.78,
                    },
                    {
                        "selection_rate_control_bands": "cp0_hihold",
                    },
                    {
                        "selection_rate_control_bands": "cp0_hihold2",
                    },
                ]
            ),
            encoding="utf-8",
        )
        loaded_cfgs = e2e_eval_cli.load_sweep_configs(str(sweep_json), cfg)
        assert len(loaded_cfgs) == 3
        assert loaded_cfgs[0].selection_note_kind_temperature == pytest.approx(0.55)
        assert loaded_cfgs[0].selection_rate_control_bands == "cp0"
        assert loaded_cfgs[0].selection_s1_hold_prior_per_diff is True
        assert loaded_cfgs[0].selection_s1_hold_prior_jump_guard == "preserve_jump_odds"
        assert loaded_cfgs[0].selection_s1_slot_prob_gate == pytest.approx(0.78)
        assert loaded_cfgs[1].selection_rate_control_bands == "cp0_hihold"
        assert loaded_cfgs[2].selection_rate_control_bands == "cp0_hihold2"

        bad_band_json = root / "bad_band_sweep.json"
        bad_band_json.write_text(
            json.dumps([{"selection_rate_control_bands": "cp0_invalid"}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            e2e_eval_cli.load_sweep_configs(str(bad_band_json), cfg)

        bad_guard_json = root / "bad_guard_sweep.json"
        bad_guard_json.write_text(
            json.dumps([{"selection_s1_hold_prior_jump_guard": "invalid_guard"}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            e2e_eval_cli.load_sweep_configs(str(bad_guard_json), cfg)

        for bad_val in (0.0, -0.2, float("nan"), float("inf")):
            bad_json = root / "bad_sweep.json"
            bad_json.write_text(
                json.dumps([{"selection_note_kind_temperature": bad_val}]),
                encoding="utf-8",
            )
            with pytest.raises(ValueError):
                e2e_eval_cli.load_sweep_configs(str(bad_json), cfg)
        idx = _write_temp_manifest(
            root,
            manifest_name="idx.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [("challenge", 10, [0.5, 1.0], ["1000", "0100"])],
                )
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()
        captured_kwargs: dict[str, object] = {}

        def _fake_decode_pack(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            **kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            captured_kwargs.update(kwargs)
            return [
                (
                    np.asarray(onsets, dtype=np.float64),
                    np.array([64, 16], dtype=np.int64),
                )
                for onsets, *_ in chart_specs
            ]

        with mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            side_effect=_fake_decode_pack,
            autospec=True,
        ):
            reports = e2e_eval.evaluate_e2e_decoding_sweep(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                decoding_configs=[
                    e2e_eval.E2eDecodingConfig(selection_note_kind_temperature=1.0),
                    e2e_eval.E2eDecodingConfig(selection_note_kind_temperature=0.55),
                ],
                modes=("oracle_onsets",),
            )
        assert len(reports) == 2
        assert reports[1]["decoding"][
            "selection_note_kind_temperature"
        ] == pytest.approx(0.55)
        per_chart = captured_kwargs["per_chart_decoding"]
        assert isinstance(per_chart, list) and len(per_chart) == 2
        assert per_chart[0]["note_kind_temperature"] == pytest.approx(1.0)
        assert per_chart[1]["note_kind_temperature"] == pytest.approx(0.55)
