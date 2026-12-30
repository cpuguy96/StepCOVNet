from __future__ import annotations

import pathlib
from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import superbatch, types
from stepcovnet.e2e_eval.sweeps import superbatch_sweep_rerank
from stepcovnet.generator import best_of_n_rerank as musicality_rerank
from stepcovnet.musicality import bt_verifier
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2.evaluation import sampling
from tests.e2e_eval import _e2e_eval_helpers


def _make_grid() -> beat_tracking.BeatGrid:
    return beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 5.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0, 4.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )


def _make_song(
    audio_path: pathlib.Path, grid: beat_tracking.BeatGrid
) -> types.E2eSongGroup:
    times = np.array([0.5, 0.65, 0.80, 0.95, 1.10, 1.25, 1.40, 1.55], dtype=np.float64)
    codes = np.array([1, 4, 16, 64, 1, 4, 16, 64], dtype=np.int64)
    chart = types.E2eChartGroundTruth(
        song_key="pack/bon",
        normalized_id="bon",
        difficulty="challenge",
        meter=10,
        gt_times_sec=times,
        gt_arrow_codes=codes,
        n_gt_beats=10,
        target_density=1.0,
        gt_beats=grid.times_to_beats(times),
    )
    return types.E2eSongGroup(
        song_key="pack/bon",
        normalized_id="bon",
        audio_path=str(audio_path),
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )


def _make_bt_checkpoint(path: pathlib.Path) -> pathlib.Path:
    ens = bt_verifier.BTVerifierEnsemble(n_members=2, hidden_dim=8, dropout=0.0)
    bt_verifier.save_bt_verifier(ens, path)
    return path


def _assert_records_equal(
    actual: dict[str, object], expected: dict[str, object]
) -> None:
    assert set(actual.keys()) == set(expected.keys())
    for key in expected:
        av = actual[key]
        ev = expected[key]
        if isinstance(ev, np.ndarray):
            assert isinstance(av, np.ndarray)
            np.testing.assert_array_equal(av, ev)
        else:
            assert av == ev, f"Mismatch for {key}: {av!r} != {ev!r}"


def test_effective_best_of_n_and_resolve_verifier(tmp_path: pathlib.Path) -> None:
    bt_verifier.clear_bt_verifier_cache()
    ckpt = _make_bt_checkpoint(tmp_path / "bt.pt")

    assert superbatch_sweep_rerank.effective_best_of_n(types.E2eDecodingConfig()) == 1
    assert (
        superbatch_sweep_rerank.effective_best_of_n(
            types.E2eDecodingConfig(selection_best_of_n=8)
        )
        == 8
    )
    assert (
        superbatch_sweep_rerank.effective_best_of_n(
            types.E2eDecodingConfig(selection_best_of_n=8, selection_greedy=True)
        )
        == 1
    )

    cfg = types.E2eDecodingConfig(
        selection_best_of_n=4,
        selection_best_of_n_logp_weight=0.55,
        selection_learned_verifier_path=str(ckpt),
        selection_learned_verifier_mode="wco",
        selection_learned_verifier_blend=0.5,
    )
    vcfg, active_bt = superbatch_sweep_rerank.resolve_best_of_n_verifier(cfg)
    assert vcfg.best_of_n == 4
    assert vcfg.w_logp == 0.55
    assert vcfg.learned_verifier_mode == "wco"
    assert vcfg.learned_verifier_blend == 0.5
    assert active_bt is not None

    for skip_cfg in (
        types.E2eDecodingConfig(
            selection_best_of_n=4,
            selection_greedy=True,
            selection_learned_verifier_path=str(ckpt),
        ),
        types.E2eDecodingConfig(
            selection_best_of_n=4,
            selection_learned_verifier_path=str(ckpt),
            selection_learned_verifier_blend=0.0,
        ),
    ):
        _, skipped_bt = superbatch_sweep_rerank.resolve_best_of_n_verifier(skip_cfg)
        assert skipped_bt is None
    bt_verifier.clear_bt_verifier_cache()


def test_decode_sweep_pack_empty_and_all_n1_and_homogeneous_bon() -> None:
    grid = _make_grid()
    onsets = np.array([0.5, 1.0], dtype=np.float64)
    specs = [(onsets, "challenge", 10, 1.0)]
    cfg_n1 = types.E2eDecodingConfig(selection_best_of_n=1)
    cfg_bon = types.E2eDecodingConfig(
        selection_best_of_n=4, selection_best_of_n_logp_weight=0.4
    )

    # Validation guards reject mismatched lengths and out-of-range candidate indices.
    with pytest.raises(ValueError, match="flat_cand_idx length"):
        superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            specs,
            flat_cand_idx=[],
            decoding_configs=(cfg_n1,),
            arrow_model=object(),
            audio_path="a.ogg",
            bpm=120,
            beat_grid=grid,
        )
    for bad_ci in (-1, 1):
        with pytest.raises(ValueError, match="out of range"):
            superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
                specs,
                flat_cand_idx=[bad_ci],
                decoding_configs=(cfg_n1,),
                arrow_model=object(),
                audio_path="a.ogg",
                bpm=120,
                beat_grid=grid,
            )
    with pytest.raises(ValueError, match="seeds length"):
        superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            specs,
            flat_cand_idx=[0],
            decoding_configs=(cfg_n1,),
            arrow_model=object(),
            audio_path="a.ogg",
            bpm=120,
            beat_grid=grid,
            seeds=[1, 2],
        )
    with pytest.raises(ValueError, match="beat_grids length"):
        superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            specs,
            flat_cand_idx=[0],
            decoding_configs=(cfg_n1,),
            arrow_model=object(),
            audio_path="a.ogg",
            bpm=120,
            beat_grid=grid,
            beat_grids=[grid, grid],
        )

    # Empty input returns [] immediately without touching decode or unreferenced BT paths.
    cfg_unreferenced_bad_bt = types.E2eDecodingConfig(
        selection_best_of_n=4,
        selection_learned_verifier_path="/nonexistent/unreferenced_bt.pt",
        selection_learned_verifier_blend=1.0,
    )
    with mock.patch.object(
        generator,
        "decode_pack_arrows_for_onsets",
        return_value=[(onsets, np.array([1, 4], dtype=np.int64))],
        autospec=True,
    ) as mock_dec:
        out_empty = superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            [],
            flat_cand_idx=[],
            decoding_configs=(cfg_bon, cfg_unreferenced_bad_bt),
            arrow_model=object(),
            audio_path="a.ogg",
            bpm=120,
            beat_grid=grid,
        )
        assert out_empty == []
        assert mock_dec.call_count == 0

        out_n1 = superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            specs,
            flat_cand_idx=[0],
            decoding_configs=(cfg_n1, cfg_unreferenced_bad_bt),
            arrow_model=object(),
            audio_path="a.ogg",
            bpm=120,
            beat_grid=grid,
        )
        assert len(out_n1) == 1
        np.testing.assert_array_equal(out_n1[0][0], onsets)
        np.testing.assert_array_equal(out_n1[0][1], np.array([1, 4], dtype=np.int64))
        assert mock_dec.call_count == 1

    # Homogeneous N=4 across 2 arms delegates straight to best_of_n_rerank.
    with mock.patch.object(
        musicality_rerank,
        "decode_pack_with_best_of_n",
        return_value=[
            (onsets, np.array([1, 4], dtype=np.int64)),
            (onsets, np.array([4, 1], dtype=np.int64)),
        ],
        autospec=True,
    ) as mock_bon:
        out_hom = superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            [specs[0], specs[0]],
            flat_cand_idx=[0, 1],
            decoding_configs=(cfg_bon, cfg_bon),
            arrow_model=object(),
            audio_path="a.ogg",
            bpm=120,
            beat_grid=grid,
        )
        assert len(out_hom) == 2
        assert mock_bon.call_count == 1
        assert mock_bon.call_args.kwargs["verifier_config"].best_of_n == 4
        assert mock_bon.call_args.kwargs["verifier_config"].w_logp == 0.4


def test_decode_sweep_pack_mixed_bon_expands_and_records_diagnostics(
    tmp_path: pathlib.Path,
) -> None:
    audio_path = tmp_path / "song.ogg"
    audio_path.write_bytes(_e2e_eval_helpers._tiny_valid_ogg_bytes())
    grid = _make_grid()
    onsets_short = np.array([0.5, 1.0], dtype=np.float64)
    onsets_long = np.array([0.5, 0.75, 1.0, 1.25], dtype=np.float64)
    empty_onsets = np.zeros((0,), dtype=np.float64)

    cfg_n1 = types.E2eDecodingConfig(selection_best_of_n=1)
    cfg_n3 = types.E2eDecodingConfig(
        selection_best_of_n=3, selection_best_of_n_logp_weight=0.2
    )
    cfg_greedy = types.E2eDecodingConfig(selection_best_of_n=4, selection_greedy=True)
    # Row 0: empty (N=3, skipped)
    # Row 1: long (N=3, expands to 3)
    # Row 2: short (N=1, expands to 1)
    # Row 3: short (greedy N=4 -> effective N=1, expands to 1)
    # Row 4: long (N=3, expands to 3) with audio_path=None (covers empty aud_key branch)
    flat_specs = [
        (empty_onsets, "challenge", 10, 1.0),
        (onsets_long, "challenge", 10, 1.0),
        (onsets_short, "challenge", 10, 1.0),
        (onsets_short, "challenge", 10, 1.0),
        (onsets_long, "challenge", 10, 1.0),
    ]
    flat_cand_idx = [1, 1, 0, 2, 1]

    # Case A: all specs empty in mixed sweep returns empty tuples and clears outer_logp.
    with sampling.pack_logp_collector_scope() as empty_logps:
        out_all_empty = superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            [
                (empty_onsets, "challenge", 10, 1.0),
                (empty_onsets, "challenge", 10, 1.0),
            ],
            flat_cand_idx=[0, 1],
            decoding_configs=(cfg_n1, cfg_n3),
            arrow_model=object(),
            audio_path=str(audio_path),
            bpm=120,
            beat_grid=grid,
        )
    assert all(t.size == 0 and c.size == 0 for t, c in out_all_empty)
    assert empty_logps == [None, None]

    # Case B: mixed active + empty + greedy + beat_grids=None/bpm=0/no-audio + diagnostics.
    seen_seeds: list[int] = []

    def _fake_decode(
        exp_specs: list[tuple[np.ndarray, str, int, float]], **kw: object
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        seeds = kw["seeds"]
        assert isinstance(seeds, list)
        seen_seeds.extend(seeds)
        lp_buf = sampling.get_active_pack_logp_collector()
        # Return valid varied arrow sequences (single taps, holds, jumps)
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for idx, (ons, _d, _m, _td) in enumerate(exp_specs):
            if ons.size == 2:
                out.append((ons, np.array([1, 4], dtype=np.int64)))
            elif idx == 7:
                out.append(
                    (
                        np.zeros((0,), dtype=np.float64),
                        np.zeros((0,), dtype=np.int64),
                    )
                )
            else:
                seq = (
                    np.array([1, 1, 1, 1], dtype=np.int64)
                    if idx % 3 == 0
                    else np.array([1, 4, 16, 64], dtype=np.int64)
                )
                out.append((ons, seq))
            if lp_buf is not None:
                lp_buf.append(
                    sampling.CandidateLogpStats(
                        mean_step_logp=-0.1 * (idx + 1),
                        mean_kind_logp=0.0,
                        mean_excess_logp=0.0,
                        kind_cal_l1=0.0,
                    )
                )
        return out

    with (
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            side_effect=_fake_decode,
            autospec=True,
        ) as mock_dec,
        mock.patch.object(
            musicality_verifier,
            "resolve_cached_musicality_audio",
            return_value=None,
            autospec=True,
        ) as mock_aud,
        musicality_rerank.best_of_n_diagnostics_scope() as diag_buf,
        sampling.pack_logp_collector_scope() as outer_logps,
    ):
        out = superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            flat_specs,
            flat_cand_idx=flat_cand_idx,
            decoding_configs=(cfg_n1, cfg_n3, cfg_greedy),
            arrow_model=object(),
            audio_path="",
            audio_paths=[
                str(audio_path),
                str(audio_path),
                str(audio_path),
                str(audio_path),
                "",
            ],
            bpm=0,
            beat_grid=None,
            beat_grids=[grid, grid, None, grid, None],
            per_chart_decoding=[{"r": i} for i in range(5)],
            seeds=[10, 20, 30, 40, 50],
        )
    # Only ONE fused GPU decode call across all mixed candidates.
    assert mock_dec.call_count == 1
    # Audio extracted only once for audio_path (skipped empty path).
    assert mock_aud.call_count == 1
    assert len(out) == 5
    assert out[0][0].size == 0
    # Short rows (idx 2, 3) precede long rows (idx 1, 4) in ascending step-count order.
    stride = musicality_verifier.MusicalityVerifierConfig().seed_stride
    assert seen_seeds == [
        30,
        40,
        20,
        20 + stride,
        20 + 2 * stride,
        50,
        50 + stride,
        50 + 2 * stride,
    ]
    # Expanded per_chart_decoding follows sorted_active and counts.
    assert mock_dec.call_args.kwargs["per_chart_decoding"] == [
        {"r": 2},
        {"r": 3},
        {"r": 1},
        {"r": 1},
        {"r": 1},
        {"r": 4},
        {"r": 4},
        {"r": 4},
    ]
    # Diagnostics recorded only for the 2 reranked N=3 rows (indices 1 and 4).
    assert len(diag_buf) == 2
    assert all(d.n_candidates == 3 for d in diag_buf)
    # Winner for row 1 avoids the 4-jack candidate (index 0 in its group -> idx 1 wins).
    np.testing.assert_array_equal(out[1][1], np.array([1, 4, 16, 64], dtype=np.int64))
    # outer_logp mirrors empty (None), N=1 rows (row 2 -> exp idx 0, row 3 -> exp idx 1), and winners.
    assert len(outer_logps) == 5
    assert outer_logps[0] is None
    assert outer_logps[2] is not None and outer_logps[
        2
    ].mean_step_logp == pytest.approx(-0.1)
    assert outer_logps[3] is not None and outer_logps[
        3
    ].mean_step_logp == pytest.approx(-0.2)
    assert outer_logps[1] is not None
    assert outer_logps[4] is not None

    # Also cover beat_grids=None with positive bpm fallback, no diagnostics scope,
    # and no outer_logp collector (with inner exp_logps length mismatch skipped cleanly).
    with (
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            side_effect=lambda es, **_kw: [
                (
                    ons,
                    np.array(
                        [1, 4] if ons.size == 2 else [1, 4, 16, 64], dtype=np.int64
                    ),
                )
                for ons, _d, _m, _td in es
            ],
            autospec=True,
        ),
        mock.patch.object(
            musicality_verifier,
            "resolve_cached_musicality_audio",
            return_value=None,
            autospec=True,
        ),
    ):
        out_bpm = superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            [
                (onsets_long, "challenge", 10, 1.0),
                (onsets_short, "challenge", 10, 1.0),
            ],
            flat_cand_idx=[1, 0],
            decoding_configs=(cfg_n1, cfg_n3),
            arrow_model=object(),
            audio_path=str(audio_path),
            bpm=120,
            beat_grid=None,
        )
    assert len(out_bpm) == 2
    assert out_bpm[0][1].shape == (4,)

    # Also cover outer_logp active when inner decoder returns no logp entries.
    with (
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            side_effect=lambda es, **_kw: [
                (
                    ons,
                    np.array(
                        [1, 4] if ons.size == 2 else [1, 4, 16, 64], dtype=np.int64
                    ),
                )
                for ons, _d, _m, _td in es
            ],
            autospec=True,
        ),
        mock.patch.object(
            musicality_verifier,
            "resolve_cached_musicality_audio",
            return_value=None,
            autospec=True,
        ),
        sampling.pack_logp_collector_scope() as mismatch_logps,
    ):
        superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            [
                (onsets_long, "challenge", 10, 1.0),
                (onsets_short, "challenge", 10, 1.0),
            ],
            flat_cand_idx=[1, 0],
            decoding_configs=(cfg_n1, cfg_n3),
            arrow_model=object(),
            audio_path=str(audio_path),
            bpm=120,
            beat_grid=None,
        )
    assert mismatch_logps == [None, None]

    # Two arms both N=2 with distinct w_logp take the fused mixed rerank path.
    cfg_n2_a = types.E2eDecodingConfig(
        selection_best_of_n=2, selection_best_of_n_logp_weight=0.1
    )
    cfg_n2_b = types.E2eDecodingConfig(
        selection_best_of_n=2, selection_best_of_n_logp_weight=0.6
    )
    with (
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            side_effect=_fake_decode,
            autospec=True,
        ) as mock_diff_vcfg,
        mock.patch.object(
            musicality_verifier,
            "resolve_cached_musicality_audio",
            return_value=None,
            autospec=True,
        ),
    ):
        out_diff_vcfg = superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            [
                (onsets_long, "challenge", 10, 1.0),
                (onsets_long, "challenge", 10, 1.0),
            ],
            flat_cand_idx=[0, 1],
            decoding_configs=(cfg_n2_a, cfg_n2_b),
            arrow_model=object(),
            audio_path=str(audio_path),
            bpm=120,
            beat_grid=grid,
        )
    assert mock_diff_vcfg.call_count == 1
    assert len(out_diff_vcfg) == 2


def test_unmocked_single_vs_sweep_parity_with_best_of_n(
    tmp_path: pathlib.Path,
) -> None:
    audio_path = tmp_path / "parity.ogg"
    audio_path.write_bytes(_e2e_eval_helpers._tiny_valid_ogg_bytes())
    grid = _make_grid()
    song = _make_song(audio_path, grid)
    song2 = types.E2eSongGroup(
        song_key="pack/bon2",
        normalized_id="bon2",
        audio_path=str(audio_path),
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(
            types.E2eChartGroundTruth(
                song_key="pack/bon2",
                normalized_id="bon2",
                difficulty="hard",
                meter=8,
                gt_times_sec=song.charts[0].gt_times_sec,
                gt_arrow_codes=song.charts[0].gt_arrow_codes,
                n_gt_beats=10,
                target_density=1.0,
                gt_beats=song.charts[0].gt_beats,
            ),
        ),
    )
    wrapper = _e2e_eval_helpers._tiny_arrow_wrapper()
    preloaded = generator.preload_selection_audio_for_song(
        str(audio_path), wrapper, use_mert_cache=False
    )
    onsets = song.charts[0].gt_times_sec
    items = [
        (song, {"e2e": grid}, {"e2e": [onsets]}),
        (song2, {"e2e": grid}, {"e2e": [onsets]}),
    ]

    cfg_bon = types.E2eDecodingConfig(
        selection_greedy=False,
        selection_temperature=1.1,
        selection_note_kind_temperature=0.95,
        selection_top_p=0.95,
        selection_crossover_penalty=0.3,
        selection_doublestep_penalty=2.5,
        selection_fast_jack_penalty=0.8,
        selection_fast_jump_overlap_penalty=0.6,
        selection_fast_jack_max_ms=175.0,
        selection_fourgram_rep_penalty=0.4,
        selection_trill_penalty=0.5,
        selection_cycle_penalty=0.4,
        selection_stream_jump_damping=0.2,
        selection_drum_repeat_guard=False,
        selection_drum_repeat_jack_bonus=0.0,
        selection_best_of_n=4,
        selection_best_of_n_logp_weight=0.25,
        selection_precision=None,
        compile_selection_step=False,
        seed=42,
    )

    rec_single: dict[str, list[dict[str, object]]] = {"e2e": []}
    superbatch.evaluate_superbatch_with_decoding(
        items,
        modes=("e2e",),
        cfg=cfg_bon,
        seed_list=(42,),
        preloaded_per_song=(preloaded, preloaded),
        arrow_model=wrapper,
        max_batch_size=8,
        timings={"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
        records_by_mode=rec_single,  # type: ignore[arg-type]
        counts_by_mode={"e2e": {"pack/bon": [], "pack/bon2": []}},
    )

    rec_sweep: list[dict[str, list[dict[str, object]]]] = [{"e2e": []}]
    superbatch.evaluate_sweep_superbatch(
        items,
        modes=("e2e",),
        decoding_configs=(cfg_bon,),
        seeds_per_cand=((42,),),
        preloaded_per_song=(preloaded, preloaded),
        arrow_model=wrapper,
        max_batch_size=8,
        timings_list=[{"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}],
        records_list=rec_sweep,  # type: ignore[arg-type]
        counts_list=[{"e2e": {"pack/bon": [], "pack/bon2": []}}],
    )

    assert len(rec_single["e2e"]) == 2
    assert len(rec_sweep[0]["e2e"]) == 2
    for rs, rw in zip(rec_single["e2e"], rec_sweep[0]["e2e"], strict=True):
        _assert_records_equal(rw, rs)

    # Also verify mixed sweep (N=1 vs N=4) matches single-run N=1 AND N=4 baselines.
    cfg_n1 = types.E2eDecodingConfig(**{**cfg_bon.__dict__, "selection_best_of_n": 1})
    rec_single_n1: dict[str, list[dict[str, object]]] = {"e2e": []}
    superbatch.evaluate_superbatch_with_decoding(
        items,
        modes=("e2e",),
        cfg=cfg_n1,
        seed_list=(42,),
        preloaded_per_song=(preloaded, preloaded),
        arrow_model=wrapper,
        max_batch_size=8,
        timings={"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
        records_by_mode=rec_single_n1,  # type: ignore[arg-type]
        counts_by_mode={"e2e": {"pack/bon": [], "pack/bon2": []}},
    )
    rec_mixed: list[dict[str, list[dict[str, object]]]] = [{"e2e": []}, {"e2e": []}]
    with musicality_rerank.best_of_n_diagnostics_scope() as diag_mixed:
        superbatch.evaluate_sweep_superbatch(
            items,
            modes=("e2e",),
            decoding_configs=(cfg_n1, cfg_bon),
            seeds_per_cand=((42,), (42,)),
            preloaded_per_song=(preloaded, preloaded),
            arrow_model=wrapper,
            max_batch_size=8,
            timings_list=[
                {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
                {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
            ],
            records_list=rec_mixed,  # type: ignore[arg-type]
            counts_list=[
                {"e2e": {"pack/bon": [], "pack/bon2": []}},
                {"e2e": {"pack/bon": [], "pack/bon2": []}},
            ],
        )
    assert len(diag_mixed) == 2
    assert all(d.n_candidates == 4 for d in diag_mixed)
    for rs1, rw1 in zip(rec_single_n1["e2e"], rec_mixed[0]["e2e"], strict=True):
        _assert_records_equal(rw1, rs1)
    for rs, rw in zip(rec_single["e2e"], rec_mixed[1]["e2e"], strict=True):
        _assert_records_equal(rw, rs)
