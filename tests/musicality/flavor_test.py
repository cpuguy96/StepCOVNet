import contextlib
import dataclasses
from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import (
    aggregation,
    eval_cli,
    eval_cli_helpers,
    runner,
    scoring,
    superbatch,
    types,
)
from stepcovnet.e2e_eval.sweeps import superbatch_sweep
from stepcovnet.musicality import flavor as flavor_metrics
from stepcovnet.stage2 import constants as s2_const
from stepcovnet.stage2.evaluation import sampling


def _code(pattern: str) -> int:
    digits = np.array([int(ch) for ch in pattern], dtype=s2_const.ARROW_TO_DIGITS.dtype)
    matches = np.flatnonzero(np.all(digits == s2_const.ARROW_TO_DIGITS, axis=-1))
    assert matches.size == 1
    return int(matches[0])


def test_fourgram_uniqueness_cases() -> None:
    assert flavor_metrics.fourgram_uniqueness(np.array([], dtype=np.int64)) == 0.0
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    # Fewer than 4 non-empty steps even with zeros
    assert flavor_metrics.fourgram_uniqueness(np.array([0, l_c, 0, d_c, r_c])) == 0.0
    # 5 distinct steps -> 2 unique / 2 total = 1.0
    assert (
        flavor_metrics.fourgram_uniqueness(np.array([l_c, d_c, u_c, r_c, l_c])) == 1.0
    )
    # 5 identical steps -> 1 unique / 2 total = 0.5
    assert (
        flavor_metrics.fourgram_uniqueness(np.array([l_c, 0, l_c, l_c, l_c, l_c]))
        == 0.5
    )


def test_count_spins_cases() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    j_c = _code("1001")
    assert flavor_metrics.count_spins(np.array([l_c, d_c, r_c])) == 0

    with pytest.raises(ValueError, match="length mismatch"):
        flavor_metrics.count_spins(
            np.array([l_c, d_c, r_c, u_c]), np.array([0.0, 0.1, 0.2])
        )

    # CCW L-D-R-U (4 steps) at fast dt -> 1 spin (also hits trailing count)
    ccw = np.array([l_c, d_c, r_c, u_c], dtype=np.int64)
    fast_t = np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64)
    assert flavor_metrics.count_spins(ccw, fast_t) == 1
    assert flavor_metrics.count_spins(ccw, None) == 1

    # CW L-U-R-D followed by jump, short spin, slow gap, reversal, and opposite jump
    seq = np.array(
        [
            l_c,
            u_c,
            r_c,
            d_c,  # CW spin #1 (ended by jump)
            j_c,  # non-single breaks completed spin
            l_c,
            d_c,  # short (length 2)
            j_c,  # non-single breaks incomplete run
            l_c,
            u_c,
            r_c,
            d_c,  # CW spin #2 (ended by slow dt)
            l_c,  # slow dt completes spin #2
            u_c,  # short
            r_c,  # slow dt breaks incomplete run
            l_c,
            d_c,
            r_c,
            u_c,  # CCW spin #3 (ended by direction reversal)
            r_c,  # reversal completes spin #3 and starts run_len=2
            d_c,  # continues reversed run (3)
            r_c,  # reversal breaks incomplete run
            l_c,  # opposite step (L->R is dir 2)
            r_c,  # dir 2 breaks incomplete run
            u_c,
            r_c,
            d_c,
            l_c,  # CW spin #4 (ended by opposite jump)
            r_c,  # dir 2 completes spin #4
        ],
        dtype=np.int64,
    )
    times = np.array(
        [
            0.0,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            1.1,
            2.0,  # slow gap after spin #2
            2.1,
            3.0,  # slow gap after incomplete run
            3.1,
            3.2,
            3.3,
            3.4,
            3.5,
            3.6,
            3.7,
            3.8,
            3.9,
            4.0,
            4.1,
            4.2,
            4.3,
            4.4,
        ],
        dtype=np.float64,
    )
    assert flavor_metrics.count_spins(seq, times) == 4


def test_scoring_and_aggregation_emit_flavor_telemetry() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    j_c = _code("1001")
    pred_codes = np.array([l_c, d_c, r_c, u_c, l_c, j_c], dtype=np.int64)
    gt_codes = np.array([l_c, d_c, u_c, r_c, l_c, d_c], dtype=np.int64)
    times = np.arange(6, dtype=np.float64) * 0.1
    beats = np.arange(6, dtype=np.float64) * 0.5

    gt_stats = scoring.precompute_gt_chart_stats(times, gt_codes, gt_beats=beats)
    rec_a = scoring.score_generated_chart(
        times,
        pred_codes,
        times,
        gt_codes,
        pred_beats=beats,
        gt_beats=beats,
        gt_stats=gt_stats,
    )
    assert "extreme_twist_rate" in rec_a
    assert "gt_extreme_twist_rate" in rec_a
    assert "footswitch_rate" in rec_a
    assert "gt_footswitch_rate" in rec_a
    assert rec_a["fourgram_uniqueness"] == pytest.approx(1.0)
    assert rec_a["spin_count"] == 1
    assert rec_a["gt_spin_count"] == 0

    rec_a.update(song_key="pack/song_a", difficulty="Challenge", seed_value=42)
    rec_b = dict(rec_a)
    rec_b["song_key"] = "pack/song_b"
    rec_b["jump_rate"] = 0.0
    rec_b["spin_count"] = 2

    empty = aggregation.aggregate_mode_results(
        [], song_chart_counts={}, elapsed_sec=1.0, n_songs=0
    )
    assert empty["jump_rate_p10"] == 0.0
    assert empty["jump_rate_median"] == 0.0
    assert empty["spin_count"] == 0

    rec_nan = dict(rec_a)
    rec_nan["song_key"] = "pack/song_nan"
    rec_nan["jump_rate"] = float("nan")
    nan_summary = aggregation.aggregate_mode_results(
        [rec_nan], song_chart_counts={}, elapsed_sec=1.0, n_songs=1
    )
    assert nan_summary["jump_rate_p10"] == 0.0
    assert nan_summary["jump_rate_median"] == 0.0

    summary = aggregation.aggregate_mode_results(
        [rec_a, rec_b],
        song_chart_counts={},
        elapsed_sec=2.0,
        n_songs=2,
    )
    assert summary["spin_count"] == 3
    assert summary["gt_spin_count"] == 0
    assert summary["fourgram_uniqueness"] == pytest.approx(1.0)
    assert "extreme_twist_rate" in summary
    assert "footswitch_rate" in summary
    assert summary["jump_rate_median"] == pytest.approx(0.5 * rec_a["jump_rate"])
    assert summary["jump_rate_p10"] == pytest.approx(0.1 * rec_a["jump_rate"])
    assert summary["per_song"]["pack/song_a"]["jump_rate_median"] == pytest.approx(
        rec_a["jump_rate"]
    )
    assert summary["per_song"]["pack/song_b"]["jump_rate_p10"] == 0.0


def test_cli_and_sweep_config_wire_fast_jack_ms_and_fourgram_penalty(
    tmp_path,
) -> None:
    parser = eval_cli.build_parser()
    args = parser.parse_args(["--training_index_paths", "dummy.json"])
    assert args.selection_fast_jack_max_ms == pytest.approx(180.0)
    assert args.selection_fourgram_rep_penalty == 0.0

    args_custom = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--selection_fast_jack_max_ms",
            "135.0",
            "--selection_fourgram_rep_penalty",
            "1.25",
        ]
    )
    eval_cli_helpers.validate_cli_args(parser, args_custom)
    assert args_custom.selection_fast_jack_max_ms == pytest.approx(135.0)
    assert args_custom.selection_fourgram_rep_penalty == pytest.approx(1.25)

    with pytest.raises(ValueError, match="selection_fast_jack_max_ms"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.25,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.1,
            rate_control_bands="v4",
            fast_jack_max_ms=0.0,
        )
    with pytest.raises(ValueError, match="fourgram_rep_penalty"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.25,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.1,
            rate_control_bands="v4",
            fourgram_rep_penalty=-0.5,
        )

    sw_path = tmp_path / "sweep.json"
    sw_path.write_text(
        '[{"selection_fast_jack_max_ms": 140.0, "selection_fourgram_rep_penalty": 0.75}]',
        encoding="utf-8",
    )
    cfgs = eval_cli_helpers.load_sweep_configs(sw_path, types.E2eDecodingConfig())
    assert len(cfgs) == 1
    assert cfgs[0].selection_fast_jack_max_ms == pytest.approx(140.0)
    assert cfgs[0].selection_fourgram_rep_penalty == pytest.approx(0.75)

    ov = superbatch_sweep.cand_decoding_overrides(cfgs[0])
    assert ov["fast_jack_max_ms"] == pytest.approx(140.0)
    assert ov["fourgram_rep_penalty"] == pytest.approx(0.75)
    assert dataclasses.asdict(types.E2eDecodingConfig())[
        "selection_fast_jack_max_ms"
    ] == pytest.approx(180.0)


def test_superbatch_activates_fast_jack_max_ms_and_fourgram_scopes() -> None:
    observed: list[tuple[float, float, float]] = []
    sweep_per_chart: list[tuple[float, float]] = []

    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key="pack/s1",
        normalized_id="s1",
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
        gt_arrow_codes=np.array([_code("1000"), _code("0001")], dtype=np.int64),
        n_gt_beats=5,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    song = types.E2eSongGroup(
        song_key="pack/s1",
        normalized_id="s1",
        audio_path="a.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    preloaded = generator.PreloadedSelectionAudio(
        sel_pair=None,
        sel_ens=None,
        song_audio=None,
        song_audio_map=None,
    )
    cfg = types.E2eDecodingConfig(
        selection_fast_jack_max_ms=130.0,
        selection_fourgram_rep_penalty=1.5,
    )
    timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
    records: dict[str, list[dict[str, object]]] = {"e2e": []}
    counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
        "e2e": {"pack/s1": []}
    }
    item: types.Phase2Item = (
        song,
        {"e2e": grid},
        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
    )
    song2 = types.E2eSongGroup(
        song_key="pack/s2",
        normalized_id="s2",
        audio_path="b.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(
            types.E2eChartGroundTruth(
                song_key="pack/s2",
                normalized_id="s2",
                difficulty="challenge",
                meter=10,
                gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
                gt_arrow_codes=np.array([_code("1000"), _code("0001")], dtype=np.int64),
                n_gt_beats=5,
                target_density=0.5,
                gt_beats=np.array([1.0, 2.0], dtype=np.float64),
            ),
        ),
    )
    item2: types.Phase2Item = (
        song2,
        {"e2e": grid},
        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
    )
    counts_2: dict[str, dict[str, list[tuple[int, float, int]]]] = {
        "e2e": {"pack/s1": [], "pack/s2": []}
    }

    def _fake_decode_many(*args, **kwargs):
        del args
        n_specs = len(kwargs.get("audio_paths") or ()) or 1
        ft = sampling.get_active_fast_transition_guard()
        fg = sampling.get_active_fourgram_rep_guard()
        observed.append((ft.fast_jack_penalty, ft.max_dt_sec, fg.penalty))
        if kwargs.get("per_chart_decoding") is not None:
            for rd in kwargs["per_chart_decoding"]:
                sweep_per_chart.append(
                    (
                        float(rd["fast_jack_max_ms"]),
                        float(rd["fourgram_rep_penalty"]),
                    )
                )
        return [
            (
                np.array([0.5, 1.0], dtype=np.float64),
                np.array([_code("1000"), _code("0001")], dtype=np.int64),
            )
            for _ in range(n_specs)
        ]

    with (
        sampling.fast_transition_guard_scope(fast_jack_penalty=2.0, max_dt_sec=0.18),
        mock.patch.object(
            superbatch.generator,
            "decode_pack_arrows_for_onsets",
            side_effect=_fake_decode_many,
            autospec=True,
        ),
        mock.patch.object(
            superbatch.generator,
            "preload_selection_audio_for_song",
            return_value=preloaded,
            autospec=True,
        ),
        contextlib.nullcontext(),
    ):
        superbatch.evaluate_song_with_decoding(
            song,
            modes=("e2e",),
            grids_by_mode={"e2e": grid},
            onsets_by_mode=item[2],
            cfg=cfg,
            arrow_model=object(),
            preloaded=preloaded,
            seed_list=(42,),
            timings=timings,
            records_by_mode=records,
            counts_by_mode=counts,
        )
        superbatch.evaluate_superbatch_with_decoding(
            [item, item2],
            modes=("e2e",),
            cfg=cfg,
            arrow_model=object(),
            preloaded_per_song=(preloaded, preloaded),
            seed_list=(42,),
            max_batch_size=8,
            timings=timings,
            records_by_mode=records,
            counts_by_mode=counts_2,
        )
        cfg_arm2 = types.E2eDecodingConfig(
            selection_fast_jack_max_ms=180.0,
            selection_fourgram_rep_penalty=0.0,
        )
        superbatch_sweep.evaluate_sweep_superbatch_impl(
            [item],
            modes=("e2e",),
            decoding_configs=(cfg, cfg_arm2),
            seeds_per_cand=((42,), (42,)),
            preloaded_per_song=(preloaded,),
            arrow_model=object(),
            max_batch_size=8,
            timings_list=[dict(timings), dict(timings)],
            records_list=[{"e2e": []}, {"e2e": []}],
            counts_list=[{"e2e": {"pack/s1": []}}, {"e2e": {"pack/s1": []}}],
            score_fn=superbatch.score_decoded_chart_batch,
        )
    assert observed == [
        (2.0, pytest.approx(0.13), pytest.approx(1.5)),
        (2.0, pytest.approx(0.13), pytest.approx(1.5)),
        (2.0, pytest.approx(0.18), pytest.approx(0.0)),
    ]
    assert sweep_per_chart == [(130.0, 1.5), (180.0, 0.0)]

    # Default 180.0ms must override an outer 130ms scope (no silent inheritance)
    nested_seen: list[float] = []
    with (
        sampling.fast_transition_guard_scope(fast_jack_penalty=2.0, max_dt_sec=0.13),
        mock.patch.object(
            superbatch.generator,
            "decode_pack_arrows_for_onsets",
            side_effect=lambda *a, **kw: (
                nested_seen.append(
                    sampling.get_active_fast_transition_guard().max_dt_sec
                )
                or [
                    (
                        np.array([0.5, 1.0], dtype=np.float64),
                        np.array([_code("1000"), _code("0001")], dtype=np.int64),
                    )
                ]
            ),
            autospec=True,
        ),
    ):
        superbatch.evaluate_song_with_decoding(
            song,
            modes=("e2e",),
            grids_by_mode={"e2e": grid},
            onsets_by_mode=item[2],
            cfg=types.E2eDecodingConfig(selection_fast_jack_max_ms=180.0),
            arrow_model=object(),
            preloaded=preloaded,
            seed_list=(42,),
            timings=timings,
            records_by_mode=records,
            counts_by_mode=counts,
        )
    assert nested_seen == [pytest.approx(0.18)]


def test_two_panel_trill_rate_and_intro_f1_telemetry() -> None:
    l_c, d_c, u_c, r_c = _code("1000"), _code("0100"), _code("0010"), _code("0001")
    j_c = _code("1001")
    with pytest.raises(ValueError, match="min_steps"):
        flavor_metrics.two_panel_trill_rate(np.array([l_c, r_c]), min_steps=3)
    assert flavor_metrics.two_panel_trill_rate(np.array([], dtype=np.int64)) == 0.0
    assert (
        flavor_metrics.two_panel_trill_rate(
            np.array([l_c, r_c, l_c, r_c, l_c], dtype=np.int64)
        )
        == 0.0
    )
    # 6-step L-R trill + 2 non-trill singles + 1 jump -> 6 / 8 = 0.75
    seq = np.array([l_c, r_c, l_c, r_c, l_c, r_c, j_c, d_c, u_c], dtype=np.int64)
    assert flavor_metrics.two_panel_trill_rate(seq) == pytest.approx(6.0 / 8.0)
    # Overlapping boundary: L-D followed by 6-step D-U-D-U-D-U trill
    overlap = np.array([l_c, d_c, u_c, d_c, u_c, d_c, u_c], dtype=np.int64)
    assert flavor_metrics.two_panel_trill_rate(overlap) == pytest.approx(6.0 / 7.0)
    # Same-panel jack breaks trill
    jack_seq = np.array([l_c, l_c, r_c, l_c, r_c, l_c, r_c, l_c], dtype=np.int64)
    assert flavor_metrics.two_panel_trill_rate(jack_seq) == pytest.approx(7.0 / 8.0)

    # Intro F1 (b < 16) on charted-intro vs countdown charts in scoring & aggregation.
    times = np.array([1.0, 2.0, 10.0, 11.0], dtype=np.float64)
    gt_beats_charted = np.array([2.0, 4.0, 20.0, 22.0], dtype=np.float64)
    gt_beats_countdown = np.array([16.0, 18.0, 20.0, 22.0], dtype=np.float64)
    codes4 = np.array([l_c, d_c, u_c, r_c], dtype=np.int64)
    rec_charted = scoring.score_generated_chart(
        times[2:],
        codes4[2:],
        times,
        codes4,
        pred_beats=gt_beats_charted[2:],
        gt_beats=gt_beats_charted,
    )
    assert rec_charted["has_charted_intro"] is True
    assert rec_charted["intro_ev_f1_20ms"] == pytest.approx(0.0)
    assert rec_charted["intro_fn_20ms"] == 2
    rec_cd = scoring.score_generated_chart(
        times,
        codes4,
        times,
        codes4,
        pred_beats=gt_beats_countdown,
        gt_beats=gt_beats_countdown,
    )
    assert rec_cd["has_charted_intro"] is False
    rec_charted.update(song_key="p/a", difficulty="Challenge", seed_value=42)
    rec_cd.update(song_key="p/b", difficulty="Challenge", seed_value=42)
    agg = aggregation.aggregate_mode_results(
        [rec_charted, rec_cd],
        song_chart_counts={"p/a": [(10, 1.0, 2)], "p/b": [(10, 1.0, 4)]},
        elapsed_sec=1.0,
        n_songs=2,
    )
    assert agg["n_charted_intro_charts"] == 1
    assert agg["intro_ev_f1_20ms"] == pytest.approx(0.0)
    assert agg["max_two_panel_trill_rate"] == pytest.approx(0.0)


def test_fast_transition_penalties_wired_in_cli_and_sweep() -> None:
    parser = eval_cli.build_parser()
    args = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--selection_fast_jack_penalty",
            "0.75",
            "--selection_fast_jump_overlap_penalty",
            "1.25",
        ]
    )
    assert args.selection_fast_jack_penalty == pytest.approx(0.75)
    assert args.selection_fast_jump_overlap_penalty == pytest.approx(1.25)

    with pytest.raises(ValueError, match="selection_fast_jack_penalty"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.5,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.15,
            rate_control_bands="v4",
            fast_jack_penalty=-0.5,
        )
    with pytest.raises(ValueError, match="selection_fast_jump_overlap_penalty"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.5,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.15,
            rate_control_bands="v4",
            fast_jump_overlap_penalty=-1.0,
        )

    # Distinct (fast_jack_penalty, fast_jump_overlap_penalty) arms partition cleanly.
    onsets = np.array([0.5, 1.0], dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key="pack/s1",
        normalized_id="s1",
        difficulty="Challenge",
        meter=10,
        gt_times_sec=onsets,
        gt_arrow_codes=np.array([_code("1000"), _code("0001")], dtype=np.int64),
        n_gt_beats=4,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    song = types.E2eSongGroup(
        song_key="pack/s1",
        normalized_id="s1",
        audio_path="s1.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    preloaded = generator.PreloadedSelectionAudio(
        sel_pair=None, sel_ens=None, song_audio=None, song_audio_map={}
    )
    seen_per_chart: list[list[dict[str, object]]] = []

    def _fake_decode(specs, **kw):
        seen_per_chart.append(list(kw["per_chart_decoding"]))
        return [
            (onsets, np.array([_code("1000"), _code("0001")], dtype=np.int64))
            for _ in specs
        ]

    cfg_a = types.E2eDecodingConfig(
        selection_fast_jack_penalty=1.5,
        selection_fast_jump_overlap_penalty=2.0,
    )
    cfg_b = types.E2eDecodingConfig(
        selection_fast_jack_penalty=0.5,
        selection_fast_jump_overlap_penalty=1.0,
    )
    cfg_c = types.E2eDecodingConfig()  # None -> omits keys to inherit outer guard
    with mock.patch.object(
        superbatch.generator,
        "decode_pack_arrows_for_onsets",
        side_effect=_fake_decode,
        autospec=True,
    ):
        superbatch_sweep.evaluate_sweep_superbatch_impl(
            [(song, {"e2e": grid}, {"e2e": [onsets]})],
            modes=("e2e",),
            decoding_configs=(cfg_a, cfg_b, cfg_c),
            seeds_per_cand=((42,), (42,), (42,)),
            preloaded_per_song=(preloaded,),
            arrow_model=object(),
            max_batch_size=8,
            timings_list=[
                {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
                {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
                {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
            ],
            records_list=[{"e2e": []}, {"e2e": []}, {"e2e": []}],
            counts_list=[
                {"e2e": {"pack/s1": []}},
                {"e2e": {"pack/s1": []}},
                {"e2e": {"pack/s1": []}},
            ],
            score_fn=superbatch.score_decoded_chart_batch,
        )
    # All three heterogeneous (fj, fjo) candidates fuse into ONE decode call.
    assert len(seen_per_chart) == 1
    assert len(seen_per_chart[0]) == 3
    assert seen_per_chart[0][0]["fast_jack_penalty"] == pytest.approx(1.5)
    assert seen_per_chart[0][0]["fast_jump_overlap_penalty"] == pytest.approx(2.0)
    assert seen_per_chart[0][1]["fast_jack_penalty"] == pytest.approx(0.5)
    assert seen_per_chart[0][1]["fast_jump_overlap_penalty"] == pytest.approx(1.0)
    assert "fast_jack_penalty" not in seen_per_chart[0][2]
    assert "fast_jump_overlap_penalty" not in seen_per_chart[0][2]


def test_runner_sweep_fuses_fast_transition_groups_inside_superbatches(
    tmp_path,
) -> None:
    onsets = np.array([0.5, 1.0], dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key="pack/s1",
        normalized_id="s1",
        difficulty="Challenge",
        meter=10,
        gt_times_sec=onsets,
        gt_arrow_codes=np.array([_code("1000"), _code("0001")], dtype=np.int64),
        n_gt_beats=4,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    song = types.E2eSongGroup(
        song_key="pack/s1",
        normalized_id="s1",
        audio_path="s1.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    preloaded = generator.PreloadedSelectionAudio(
        sel_pair=None, sel_ens=None, song_audio=None, song_audio_map={}
    )
    seen_group_variants: list[int] = []
    seen_eval_groups: list[list[tuple[float | None, float | None]]] = []

    def _fake_group(items, **_kw):
        seen_group_variants.append(int(_kw["n_variants"]))
        return [(8, 2, list(items))]

    def _fake_eval_sweep(items, **kw):
        cfgs = kw["decoding_configs"]
        seen_eval_groups.append(
            [
                (c.selection_fast_jack_penalty, c.selection_fast_jump_overlap_penalty)
                for c in cfgs
            ]
        )
        return (0.01, len(cfgs), 2, 0, 0.0)

    cfgs = [
        types.E2eDecodingConfig(
            selection_fast_jack_penalty=0.0, selection_fast_jump_overlap_penalty=0.0
        ),
        types.E2eDecodingConfig(
            selection_fast_jack_penalty=0.75, selection_fast_jump_overlap_penalty=1.0
        ),
        types.E2eDecodingConfig(
            selection_fast_jack_penalty=0.75,
            selection_fast_jump_overlap_penalty=1.0,
            selection_rep_penalty=1.25,
        ),
        types.E2eDecodingConfig(),  # None -> inherits outer active guard (0.0, 0.0)
    ]
    with (
        mock.patch.object(
            runner.stage_helpers,
            "resolve_phase1_for_songs",
            return_value=[(song, {"e2e": grid}, {"e2e": [onsets]})],
            autospec=True,
        ),
        mock.patch.object(
            runner.stage_helpers,
            "group_phase2_superbatches",
            side_effect=_fake_group,
            autospec=True,
        ),
        mock.patch.object(
            generator,
            "preload_selection_audio_for_song",
            return_value=preloaded,
            autospec=True,
        ),
        mock.patch.object(
            runner.superbatch,
            "evaluate_sweep_superbatch",
            side_effect=_fake_eval_sweep,
            autospec=True,
        ),
    ):
        reports = runner.evaluate_e2e_decoding_sweep(
            [song],
            onset_model=object(),
            arrow_model=object(),
            decoding_configs=cfgs,
            modes=("e2e",),
            seeds=(42,),
            device="cpu",
            cache_dir=tmp_path / "cache",
            progress=False,
        )
    assert len(reports) == 4
    # All 4 heterogeneous (fj, fjo) candidates fuse into ONE super-batch sweep pass.
    assert seen_group_variants == [4]
    assert seen_eval_groups == [[(0.0, 0.0), (0.75, 1.0), (0.75, 1.0), (None, None)]]


def test_superbatch_fourgram_guard_zero_overrides_outer_scope() -> None:
    onsets = np.array([0.5, 1.0], dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key="pack/s1",
        normalized_id="s1",
        difficulty="Challenge",
        meter=10,
        gt_times_sec=onsets,
        gt_arrow_codes=np.array([_code("1000"), _code("0001")], dtype=np.int64),
        n_gt_beats=4,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    song = types.E2eSongGroup(
        song_key="pack/s1",
        normalized_id="s1",
        audio_path="s1.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    preloaded = generator.PreloadedSelectionAudio(
        sel_pair=None, sel_ens=None, song_audio=None, song_audio_map={}
    )
    seen_fg: list[float] = []

    def _fake_decode(specs, **_kw):
        seen_fg.append(sampling.get_active_fourgram_rep_guard().penalty)
        return [
            (onsets, np.array([_code("1000"), _code("0001")], dtype=np.int64))
            for _ in specs
        ]

    cfg_zero = types.E2eDecodingConfig(selection_fourgram_rep_penalty=0.0)
    with (
        sampling.fourgram_rep_guard_scope(penalty=0.9),
        mock.patch.object(
            superbatch.generator,
            "decode_pack_arrows_for_onsets",
            side_effect=_fake_decode,
            autospec=True,
        ),
    ):
        superbatch.evaluate_superbatch_with_decoding(
            [(song, {"e2e": grid}, {"e2e": [onsets]})],
            modes=("e2e",),
            cfg=cfg_zero,
            seed_list=(42,),
            preloaded_per_song=(preloaded,),
            arrow_model=object(),
            max_batch_size=8,
            timings={"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
            records_by_mode={"e2e": []},
            counts_by_mode={"e2e": {"pack/s1": []}},
        )
        superbatch.evaluate_song_with_decoding(
            song,
            modes=("e2e",),
            cfg=cfg_zero,
            seed_list=(42,),
            grids_by_mode={"e2e": grid},
            onsets_by_mode={"e2e": [onsets]},
            preloaded=preloaded,
            arrow_model=object(),
            timings={"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
            records_by_mode={"e2e": []},
            counts_by_mode={"e2e": {"pack/s1": []}},
        )
    assert seen_fg == [0.0, 0.0]


def test_scoring_beats_validation_nan_and_missing_pred_beats_fns() -> None:
    l_c, r_c = _code("1000"), _code("0001")
    gt_t = np.array([0.5, 1.0, 10.0], dtype=np.float64)
    gt_c = np.array([l_c, r_c, l_c], dtype=np.int64)
    gt_b = np.array([1.0, 2.0, 20.0], dtype=np.float64)

    with pytest.raises(ValueError, match="gt_beats"):
        scoring.precompute_gt_chart_stats(gt_t, gt_c, gt_beats=np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="pred_beats"):
        scoring.score_generated_chart(
            gt_t, gt_c, gt_t, gt_c, pred_beats=np.array([1.0]), gt_beats=gt_b
        )

    # All-NaN gt_beats -> gt_first_beat is None, no crash
    nan_stats = scoring.precompute_gt_chart_stats(
        gt_t, gt_c, gt_beats=np.array([np.nan, np.nan, np.nan])
    )
    assert nan_stats.gt_first_beat is None
    assert nan_stats.gt_intro_times_sec is None

    # Charted intro + pred_beats=None -> counts 2 GT intro FNs (not 0)
    res_no_pb = scoring.score_generated_chart(
        np.array([10.0], dtype=np.float64),
        np.array([l_c], dtype=np.int64),
        gt_t,
        gt_c,
        pred_beats=None,
        gt_beats=gt_b,
    )
    assert res_no_pb["has_charted_intro"] is True
    assert res_no_pb["intro_tp_20ms"] == 0
    assert res_no_pb["intro_fp_20ms"] == 0
    assert res_no_pb["intro_fn_20ms"] == 2

    # Unsorted pred_times with matching pred_beats sorts both cleanly
    res_unsorted = scoring.score_generated_chart(
        np.array([10.0, 0.5, 1.0], dtype=np.float64),
        np.array([l_c, l_c, r_c], dtype=np.int64),
        gt_t,
        gt_c,
        pred_beats=np.array([20.0, 1.0, 2.0], dtype=np.float64),
        gt_beats=gt_b,
    )
    assert res_unsorted["intro_tp_20ms"] == 2
    assert res_unsorted["intro_fn_20ms"] == 0
