from __future__ import annotations

import pathlib
import types as py_types
from unittest import mock

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import scoring, types
from stepcovnet.e2e_eval.sweeps import superbatch_sweep
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import kind_planner


def test_evaluate_sweep_superbatch_empty_and_all_priors() -> None:
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    preloaded = generator.PreloadedSelectionAudio(
        sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
    )
    empty_song = types.E2eSongGroup(
        song_key="pack/empty",
        normalized_id="empty",
        audio_path="empty.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(),
    )
    timings = [{"stage2_s": 0.0, "mode_elapsed:e2e": 0.0}]
    records: list[dict[str, list[dict[str, object]]]] = [{"e2e": []}]
    counts: list[dict[str, dict[str, list[tuple[int, float, int]]]]] = [{"e2e": {}}]
    cfg = types.E2eDecodingConfig(
        selection_kind_planner_path="fake_planner.pt",
        selection_kind_planner_logodds_beta=0.3,
        selection_kind_planner_pool_weight=0.4,
    )

    with mock.patch.object(
        stage1_inference,
        "load_or_extract_mert_for_audio",
        return_value=np.zeros((10, 4), dtype=np.float16),
        autospec=True,
    ):
        res_empty = superbatch_sweep.evaluate_sweep_superbatch_impl(
            [(empty_song, {"e2e": grid}, {"e2e": []})],
            modes=("e2e",),
            decoding_configs=(cfg,),
            seeds_per_cand=((42,),),
            preloaded_per_song=(preloaded,),
            arrow_model=object(),
            max_batch_size=8,
            timings_list=timings,
            records_list=records,  # type: ignore[arg-type]
            counts_list=counts,
            score_fn=lambda *_a, **_kw: (0, 0.0),
        )
    assert res_empty == (0.0, 0, 0, 0, 0.0)

    chart = types.E2eChartGroundTruth(
        song_key="pack/s",
        normalized_id="s",
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
        gt_arrow_codes=np.array([1, 4], dtype=np.int64),
        n_gt_beats=5,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    song = types.E2eSongGroup(
        song_key="pack/s",
        normalized_id="s",
        audio_path="s.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    p2 = np.array([0.5, 0.5], dtype=np.float32)
    s2a_p = np.array([0.8, 0.2], dtype=np.float32)
    s2a_post = np.full((2, 5), 0.2, dtype=np.float32)
    onsets = np.array([0.5, 1.0], dtype=np.float64)
    cfg_legacy = types.E2eDecodingConfig(selection_kind_planner_path="fake_planner.pt")
    timings2 = [
        {"stage2_s": 0.0, "mode_elapsed:e2e": 0.0},
        {"stage2_s": 0.0, "mode_elapsed:e2e": 0.0},
        {"stage2_s": 0.0, "mode_elapsed:e2e": 0.0},
    ]
    records2: list[dict[str, list[dict[str, object]]]] = [
        {"e2e": []},
        {"e2e": []},
        {"e2e": []},
    ]
    counts2: list[dict[str, dict[str, list[tuple[int, float, int]]]]] = [
        {"e2e": {}},
        {"e2e": {}},
        {"e2e": {}},
    ]
    with (
        mock.patch.object(
            stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=np.zeros((10, 4), dtype=np.float16),
            autospec=True,
        ),
        mock.patch.object(
            kind_planner,
            "kind_planner_requires_accomp_hpss48",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            kind_planner,
            "kind_planner_requires_spectral48_44k",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            kind_planner,
            "predict_chart_kind_priors_and_posteriors",
            return_value=(s2a_p, s2a_p, s2a_p, s2a_post),
            autospec=True,
        ) as mock_kp,
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            return_value=[
                (onsets, np.array([1, 4], dtype=np.int64)),
                (onsets, np.array([1, 4], dtype=np.int64)),
            ],
            autospec=True,
        ) as mock_decode,
    ):
        res = superbatch_sweep.evaluate_sweep_superbatch_impl(
            [(song, {"e2e": grid}, {"e2e": [onsets]})],
            modes=("e2e",),
            decoding_configs=(cfg, cfg_legacy, cfg),
            seeds_per_cand=((42,), (42,), ()),
            preloaded_per_song=(preloaded,),
            arrow_model=object(),
            max_batch_size=8,
            timings_list=timings2,
            records_list=records2,  # type: ignore[arg-type]
            counts_list=counts2,
            hold_probs_by_song={"pack/s": {"e2e": [p2]}},
            hold_end_probs_by_song={"pack/s": {"e2e": [p2]}},
            jump_probs_by_song={"pack/s": {"e2e": [p2]}},
            slot_probs_by_song={"pack/s": {"e2e": [p2]}},
            accomp_hpss48_by_song={
                "pack/s": {"e2e": np.zeros((2, 4), dtype=np.float32)}
            },
            spectral48_44k_by_song={
                "pack/s": {"e2e": np.zeros((2, 4), dtype=np.float32)}
            },
            score_fn=lambda *_a, **_kw: (2, 0.1),
        )
    assert "accomp_hpss48" in mock_kp.call_args.kwargs
    assert "spectral48_44k" in mock_kp.call_args.kwargs
    assert res[1:] == (2, 2, 2, 0.1)
    # Empty candidate arm (index 2) gets zero share of Stage-2 wall time.
    assert timings2[2]["stage2_s"] == 0.0
    assert timings2[2]["mode_elapsed:e2e"] == 0.0
    assert timings2[0]["stage2_s"] >= 0.0
    assert timings2[0]["stage2_s"] == timings2[1]["stage2_s"]
    # Candidate 0 (pool_weight=0.4) keeps Stage-1 priors; candidate 1 (legacy) uses Stage-2A priors.
    np.testing.assert_allclose(
        mock_decode.call_args.kwargs["s1_hold_start_probs"][0], p2
    )
    np.testing.assert_allclose(
        mock_decode.call_args.kwargs["s1_hold_start_probs"][1], s2a_p
    )
    np.testing.assert_allclose(mock_decode.call_args.kwargs["s1_hold_end_probs"][0], p2)
    np.testing.assert_allclose(
        mock_decode.call_args.kwargs["s1_hold_end_probs"][1], s2a_p
    )
    np.testing.assert_allclose(mock_decode.call_args.kwargs["s1_jump_probs"][0], p2)
    np.testing.assert_allclose(mock_decode.call_args.kwargs["s1_jump_probs"][1], s2a_p)
    np.testing.assert_allclose(
        mock_decode.call_args.kwargs["stage2a_posteriors"][0], s2a_post
    )
    np.testing.assert_allclose(
        mock_decode.call_args.kwargs["stage2a_posteriors"][1], s2a_post
    )
    assert "s1_slot_probs" in mock_decode.call_args.kwargs
    assert (
        mock_decode.call_args.kwargs["selection_s1_hold_prior_alpha"]
        == cfg.selection_s1_hold_prior_alpha
    )
    assert (
        mock_decode.call_args.kwargs["selection_s1_hold_prior_center"]
        == cfg.selection_s1_hold_prior_center
    )
    assert "selection_kind_planner_logodds_beta" in mock_decode.call_args.kwargs
    assert "selection_kind_planner_pool_weight" in mock_decode.call_args.kwargs

    # Also cover plain E2eDecodingConfig (no planner, beta==0, pool_weight==0),
    # plus non-default pool_mode, extreme_twist_penalty, stems48, oracle mode,
    # planner kwargs when requires_* is False, and pre-active scoring caches.
    cfg_plain = types.E2eDecodingConfig()
    cfg_extras = types.E2eDecodingConfig(
        selection_kind_planner_path="fake_planner_no_aux.pt",
        selection_kind_planner_pool_mode="override",
        selection_extreme_twist_penalty=0.5,
    )
    with (
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            return_value=[(onsets, np.array([1, 4], dtype=np.int64))],
            autospec=True,
        ) as mock_plain,
        scoring.gt_stats_cache_scope(),
        scoring.musicality_audio_cache_scope(),
    ):
        superbatch_sweep.evaluate_sweep_superbatch_impl(
            [(song, {"oracle_onsets": grid}, {"oracle_onsets": [onsets]})],
            modes=("oracle_onsets",),
            decoding_configs=(cfg_plain,),
            seeds_per_cand=((42,),),
            preloaded_per_song=(preloaded,),
            arrow_model=object(),
            max_batch_size=8,
            timings_list=[{"stage2_s": 0.0, "mode_elapsed:oracle_onsets": 0.0}],
            records_list=[{"oracle_onsets": []}],  # type: ignore[arg-type]
            counts_list=[{"oracle_onsets": {}}],
            score_fn=lambda *_a, **_kw: (2, 0.1),
        )
    assert "selection_kind_planner_logodds_beta" not in mock_plain.call_args.kwargs
    assert "selection_kind_planner_pool_weight" not in mock_plain.call_args.kwargs
    assert "disallow_sibling_stems48_list" not in mock_plain.call_args.kwargs

    stems_arr = np.zeros((2, 4), dtype=np.float32)
    with (
        mock.patch.object(
            stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=np.zeros((10, 4), dtype=np.float16),
            autospec=True,
        ),
        mock.patch.object(
            kind_planner,
            "kind_planner_requires_accomp_hpss48",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            kind_planner,
            "kind_planner_requires_spectral48_44k",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            kind_planner,
            "predict_chart_kind_priors_and_posteriors",
            return_value=(s2a_p, s2a_p, s2a_p, s2a_post),
            autospec=True,
        ) as mock_kp_no_aux,
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            return_value=[(onsets, np.array([1, 4], dtype=np.int64))],
            autospec=True,
        ) as mock_extras,
    ):
        superbatch_sweep.evaluate_sweep_superbatch_impl(
            [(song, {"e2e": grid}, {"e2e": [onsets]})],
            modes=("e2e",),
            decoding_configs=(cfg_extras,),
            seeds_per_cand=((42,),),
            preloaded_per_song=(preloaded,),
            arrow_model=object(),
            max_batch_size=8,
            timings_list=[{"stage2_s": 0.0, "mode_elapsed:e2e": 0.0}],
            records_list=[{"e2e": []}],  # type: ignore[arg-type]
            counts_list=[{"e2e": {}}],
            stems48_44k_by_song={"pack/s": {"e2e": stems_arr}},
            accomp_hpss48_by_song={
                "pack/s": {"e2e": np.zeros((2, 4), dtype=np.float32)}
            },
            spectral48_44k_by_song={
                "pack/s": {"e2e": np.zeros((2, 4), dtype=np.float32)}
            },
            score_fn=lambda *_a, **_kw: (2, 0.1),
        )
    assert "accomp_hpss48" not in mock_kp_no_aux.call_args.kwargs
    assert "spectral48_44k" not in mock_kp_no_aux.call_args.kwargs
    assert "stems48_44k_list" in mock_extras.call_args.kwargs
    assert "disallow_sibling_stems48_list" in mock_extras.call_args.kwargs
    assert (
        mock_extras.call_args.kwargs["selection_kind_planner_pool_mode"] == "override"
    )
    assert mock_extras.call_args.kwargs["selection_extreme_twist_penalty"] == 0.5


def test_resolve_song_muq_for_kind_planner_all_paths(tmp_path: pathlib.Path) -> None:
    audio = tmp_path / "track.ogg"
    audio.write_bytes(b"")
    arr_map = np.ones((8, 4), dtype=np.float32)
    arr_pair = np.full((8, 4), 2.0, dtype=np.float32)
    arr_ext = np.full((8, 4), 3.0, dtype=np.float16)

    # 1) Preloaded song_audio_map hit.
    pre_map = generator.PreloadedSelectionAudio(
        sel_pair=None,
        sel_ens=None,
        song_audio=None,
        song_audio_map={("mert", ".muq.npy"): arr_map},
    )
    assert (
        superbatch_sweep.resolve_song_muq_for_kind_planner(
            pre_map, str(audio), use_mert_cache=True
        )
        is arr_map
    )

    # 2) Preloaded song_audio_map miss + matching sel_pair hit.
    ds_ok = py_types.SimpleNamespace(
        audio_feature_type="mert",
        mert_file_suffix=".muq.npy",
        secondary_mert_file_suffix="",
    )
    pre_pair = generator.PreloadedSelectionAudio(
        sel_pair=(None, py_types.SimpleNamespace(dataset=ds_ok)),  # type: ignore[arg-type]
        sel_ens=None,
        song_audio=arr_pair,
        song_audio_map={},
    )
    assert (
        superbatch_sweep.resolve_song_muq_for_kind_planner(
            pre_pair, str(audio), use_mert_cache=True
        )
        is arr_pair
    )

    # 3) Non-matching sel_pair + missing sidecar falls back to SSL extraction.
    ds_other = py_types.SimpleNamespace(
        audio_feature_type="mert",
        mert_file_suffix=".mert.npy",
        secondary_mert_file_suffix="",
    )
    pre_miss = generator.PreloadedSelectionAudio(
        sel_pair=(None, py_types.SimpleNamespace(dataset=ds_other)),  # type: ignore[arg-type]
        sel_ens=None,
        song_audio=arr_pair,
        song_audio_map=None,
    )
    with mock.patch.object(
        stage1_inference,
        "load_or_extract_mert_for_audio",
        return_value=arr_ext,
        autospec=True,
    ):
        out = superbatch_sweep.resolve_song_muq_for_kind_planner(
            pre_miss, str(audio), use_mert_cache=False
        )
    assert out is not None and out.dtype == np.float32
    np.testing.assert_allclose(out, 3.0)

    # 4) Preloaded is None + existing .muq.npy sidecar loads sequentially once per song (native fp16).
    np.save(tmp_path / "track.muq.npy", arr_ext)
    out_disk = superbatch_sweep.resolve_song_muq_for_kind_planner(
        None, str(audio), use_mert_cache=True
    )
    assert out_disk is not None and out_disk.dtype == np.float16
    np.testing.assert_allclose(out_disk, 3.0)
