from __future__ import annotations

import dataclasses
import pathlib
import wave
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking, generator
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.e2e_eval import runner, stage1_cache, stage_helpers, superbatch, types
from stepcovnet.generator import kind_planner_runtime
from stepcovnet.slot48 import spectral48
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import audio_cache
from stepcovnet.stage2 import kind_planner
from stepcovnet.stage2.kind_planner import features as kp_feat


def _write_silent_wav(
    path: pathlib.Path, *, sr: int = 44100, frames: int = 4410
) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * frames)


def _make_grid(
    n_beats: int = 6, *, tracker: str = "beat_this"
) -> beat_tracking.BeatGrid:
    beat_times = np.arange(n_beats, dtype=np.float64) * 0.5
    downbeat_times = (
        beat_times[::4] if len(beat_times) else np.zeros(0, dtype=np.float64)
    )
    return beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        bpm=120.0,
        tracker=tracker,
    )


def _save_kp_ckpt(
    path: pathlib.Path,
    *,
    use_stems48: bool,
    use_accomp_hpss48: bool,
    use_spectral48_44k: bool,
) -> pathlib.Path:
    cfg = kind_planner.KindPlannerConfig(
        d_model=16,
        n_heads=2,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=use_stems48,
        use_accomp_hpss48=use_accomp_hpss48,
        use_spectral48_44k=use_spectral48_44k,
        muq_dim=32,
    )
    model = kind_planner.BidirectionalNoteKindPlanner(cfg)
    torch.save(
        {
            "model_cfg": dataclasses.asdict(cfg),
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


def _make_song(
    audio_path: pathlib.Path,
    song_key: str,
    normalized_id: str,
    grid: beat_tracking.BeatGrid,
) -> tuple[types.E2eSongGroup, np.ndarray]:
    gt_times = np.array([0.25, 0.75, 1.25, 1.75], dtype=np.float64)
    chart = types.E2eChartGroundTruth(
        song_key=song_key,
        normalized_id=normalized_id,
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        n_gt_beats=int(grid.n_beats),
        gt_times_sec=gt_times,
        gt_beats=np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64),
        gt_arrow_codes=np.array([1, 2, 4, 8], dtype=np.int64),
    )
    song = types.E2eSongGroup(
        song_key=song_key,
        normalized_id=normalized_id,
        audio_path=str(audio_path),
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    return song, gt_times


def _make_fake_decode(
    seen_priors: list[list[np.ndarray | None]],
):
    def _decode(specs, **_kw):
        seen_priors.append(list(_kw.get("s1_hold_start_probs", [])))
        return [
            (
                np.asarray(s[0], dtype=np.float64),
                np.ones(len(s[0]), dtype=np.int64),
            )
            for s in specs
        ]

    return _decode


def test_resolve_beat_synced_spectral48_44k_guards_sidecar_and_reuses_phase1_cache(
    tmp_path: pathlib.Path,
) -> None:
    audio_p = tmp_path / "song.wav"
    _write_silent_wav(audio_p)
    oracle_grid = _make_grid(n_beats=6, tracker="oracle")
    pred_grid = _make_grid(n_beats=6, tracker="beat_this")
    gt_sidecar = np.full(
        (6, 48, spectral48.SPECTRAL48_44K_FEATURE_DIM), 9.0, dtype=np.float16
    )
    np.save(audio_p.with_suffix(spectral48.SPECTRAL48_44K_CACHE_SUFFIX), gt_sidecar)

    fake_y = np.zeros(44100, dtype=np.float32)
    fake_frames = (
        np.full((12, spectral48.SPECTRAL48_44K_FEATURE_DIM), 1.5, dtype=np.float32),
        np.linspace(0.0, 3.0, 12, dtype=np.float64),
    )
    fake_aligned = np.full(
        (6, 48, spectral48.SPECTRAL48_44K_FEATURE_DIM), 2.0, dtype=np.float32
    )

    with (
        mock.patch.object(
            beat_grid_mod,
            "load_mono_audio_cached",
            return_value=(fake_y, 44100),
            autospec=True,
        ) as m_load,
        mock.patch.object(
            spectral48,
            "extract_spectral48_44k_frame_features",
            return_value=fake_frames,
            autospec=True,
        ) as m_ext,
        mock.patch.object(
            spectral48,
            "align_spectral48_features_to_beats",
            return_value=fake_aligned,
            autospec=True,
        ) as m_align,
    ):
        with audio_cache.song_phase1_cache_scope():
            # Live predicted grid must NEVER read sibling GT-grid .spectral48_44k.npy.
            live_1 = stage1_inference.resolve_beat_synced_spectral48_44k(
                str(audio_p),
                pred_grid,
                use_mert_cache=True,
                is_oracle_grid=False,
            )
            live_2 = stage1_inference.resolve_beat_synced_spectral48_44k(
                str(audio_p),
                pred_grid,
                use_mert_cache=True,
                is_oracle_grid=False,
            )
        assert live_1.dtype == np.float16
        assert np.allclose(live_1, 2.0)
        assert np.allclose(live_2, 2.0)
        assert m_load.call_count == 1
        assert m_ext.call_count == 1
        assert m_align.call_count == 2

    # Verified Oracle grid with matching shape reuses sibling sidecar.
    oracle_reused = stage1_inference.resolve_beat_synced_spectral48_44k(
        str(audio_p),
        oracle_grid,
        use_mert_cache=True,
        is_oracle_grid=True,
    )
    assert oracle_reused.dtype == np.float16
    assert np.allclose(oracle_reused, 9.0)

    # Shape-mismatched sidecar on oracle grid recomputes live.
    bad_sidecar = np.full(
        (3, 48, spectral48.SPECTRAL48_44K_FEATURE_DIM), 7.0, dtype=np.float16
    )
    np.save(audio_p.with_suffix(spectral48.SPECTRAL48_44K_CACHE_SUFFIX), bad_sidecar)
    with (
        mock.patch.object(
            beat_grid_mod,
            "load_mono_audio_cached",
            return_value=(fake_y, 44100),
            autospec=True,
        ),
        mock.patch.object(
            spectral48,
            "compute_beat_synced_spectral48_44k_features",
            return_value=fake_aligned,
            autospec=True,
        ) as m_live_no_scope,
    ):
        recomputed = stage1_inference.resolve_beat_synced_spectral48_44k(
            str(audio_p),
            oracle_grid,
            use_mert_cache=True,
            is_oracle_grid=True,
        )
    assert np.allclose(recomputed, 2.0)
    assert m_live_no_scope.call_count == 1

    # Missing file falls back to compute_beat_synced_spectral48_44k_features directly.
    with mock.patch.object(
        spectral48,
        "compute_beat_synced_spectral48_44k_features",
        return_value=fake_aligned,
        autospec=True,
    ) as m_missing:
        missing_res = stage1_inference.resolve_beat_synced_spectral48_44k(
            str(tmp_path / "does_not_exist.wav"),
            pred_grid,
            use_mert_cache=False,
            is_oracle_grid=False,
        )
    assert np.allclose(missing_res, 2.0)
    assert m_missing.call_count == 1

    # Oracle grid with no sibling sidecar on disk computes live (covers missing-sidecar branch).
    no_sidecar_audio = tmp_path / "no_sidecar.wav"
    _write_silent_wav(no_sidecar_audio)
    with (
        mock.patch.object(
            beat_grid_mod,
            "load_mono_audio_cached",
            return_value=(fake_y, 44100),
            autospec=True,
        ),
        mock.patch.object(
            spectral48,
            "compute_beat_synced_spectral48_44k_features",
            return_value=fake_aligned,
            autospec=True,
        ) as m_no_sidecar,
    ):
        no_sc_res = stage1_inference.resolve_beat_synced_spectral48_44k(
            str(no_sidecar_audio),
            oracle_grid,
            use_mert_cache=True,
            is_oracle_grid=True,
        )
    assert np.allclose(no_sc_res, 2.0)
    assert m_no_sidecar.call_count == 1


def test_phase1_is_fully_cached_returns_false_for_hpss_and_spectral48(
    tmp_path: pathlib.Path,
) -> None:
    cache = stage1_cache.E2eStage1Cache(tmp_path / "cache")
    decoding = types.E2eDecodingConfig()
    assert not stage_helpers.phase1_is_fully_cached(
        [],
        modes=(types.MODE_E2E,),
        decoding=decoding,
        onset_model=None,
        cache=cache,
        want_accomp_hpss48=True,
    )
    assert not stage_helpers.phase1_is_fully_cached(
        [],
        modes=(types.MODE_E2E,),
        decoding=decoding,
        onset_model=None,
        cache=cache,
        want_spectral48_44k=True,
    )


def test_runner_and_superbatch_wire_hpss48_and_spectral48_end_to_end(
    tmp_path: pathlib.Path,
) -> None:
    audio_1 = tmp_path / "s1.wav"
    audio_2 = tmp_path / "s2.wav"
    _write_silent_wav(audio_1)
    _write_silent_wav(audio_2)
    muq = np.full((250, 16), 0.25, dtype=np.float32)
    np.save(audio_1.with_suffix(".muq.npy"), muq)
    np.save(audio_2.with_suffix(".muq.npy"), muq)

    # Plant distinct GT-grid sidecars to ensure live E2E never touches them.
    gt_hpss = np.full((6, 48, kp_feat.ACCOMP_HPSS48_DIM), 99.0, dtype=np.float16)
    gt_spec = np.full((6, 48, kp_feat.SPECTRAL48_44K_DIM), 99.0, dtype=np.float16)
    np.save(audio_1.with_suffix(".accomp_hpss48.npy"), gt_hpss)
    np.save(audio_1.with_suffix(".spectral48_44k.npy"), gt_spec)

    live_stems = np.full((6, 48, kp_feat.STEMS48_44K_DIM), 0.1, dtype=np.float16)
    live_hpss = np.full((6, 48, kp_feat.ACCOMP_HPSS48_DIM), 0.2, dtype=np.float16)
    live_spec = np.full((6, 48, kp_feat.SPECTRAL48_44K_DIM), 0.3, dtype=np.float16)

    ckpt_hpss88 = _save_kp_ckpt(
        tmp_path / "hpss88.pt",
        use_stems48=True,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
    )
    ckpt_muq = _save_kp_ckpt(
        tmp_path / "muq_only.pt",
        use_stems48=False,
        use_accomp_hpss48=False,
        use_spectral48_44k=False,
    )
    pred_grid = _make_grid(n_beats=6, tracker="beat_this")
    song1, gt_times = _make_song(audio_1, "pack/s1", "s1", pred_grid)
    song2, _ = _make_song(audio_2, "pack/s2", "s2", pred_grid)
    preloaded = generator.PreloadedSelectionAudio(
        sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
    )

    seen_priors: list[list[np.ndarray | None]] = []
    cache_dir = tmp_path / "e2e_cache"
    with (
        mock.patch.object(
            stage_helpers,
            "resolve_grid_for_mode",
            return_value=pred_grid,
            autospec=True,
        ),
        mock.patch.object(
            stage_helpers,
            "resolve_song_onsets_for_mode",
            return_value=[gt_times],
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "resolve_beat_synced_stems48_44k",
            return_value=live_stems,
            autospec=True,
        ) as m_stems,
        mock.patch.object(
            stage1_inference,
            "resolve_beat_synced_accomp_hpss48",
            return_value=live_hpss,
            autospec=True,
        ) as m_hpss,
        mock.patch.object(
            stage1_inference,
            "resolve_beat_synced_spectral48_44k",
            return_value=live_spec,
            autospec=True,
        ) as m_spec,
        mock.patch.object(
            generator,
            "preload_selection_audio_for_song",
            return_value=preloaded,
            autospec=True,
        ),
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            side_effect=_make_fake_decode(seen_priors),
            autospec=True,
        ),
    ):
        # 1) Legacy MuQ-only checkpoint skips stems48, accomp_hpss48, spectral48_44k.
        rep_muq = runner.evaluate_e2e_pipeline(
            [song1],
            onset_model=object(),
            arrow_model=object(),
            modes=(types.MODE_E2E,),
            decoding=types.E2eDecodingConfig(selection_kind_planner_path=str(ckpt_muq)),
            cache_dir=cache_dir,
            device="cpu",
        )
        assert rep_muq["n_songs"] == 1
        assert m_stems.call_count == 0
        assert m_hpss.call_count == 0
        assert m_spec.call_count == 0

        # 2) Full hpss88 checkpoint (1 song) computes live with is_oracle_grid=False.
        rep_1 = runner.evaluate_e2e_pipeline(
            [song1],
            onset_model=object(),
            arrow_model=object(),
            modes=(types.MODE_E2E,),
            decoding=types.E2eDecodingConfig(
                selection_kind_planner_path=str(ckpt_hpss88)
            ),
            cache_dir=cache_dir,
            device="cpu",
        )
        assert rep_1["n_songs"] == 1
        assert m_stems.call_count == 1
        assert m_hpss.call_count == 1
        assert m_spec.call_count == 1
        assert m_hpss.call_args.kwargs["is_oracle_grid"] is False
        assert m_spec.call_args.kwargs["is_oracle_grid"] is False

        # 3) Oracle grid mode forwards is_oracle_grid=True cleanly.
        m_hpss.reset_mock()
        m_spec.reset_mock()
        runner.evaluate_e2e_pipeline(
            [song1],
            onset_model=object(),
            arrow_model=object(),
            modes=(types.MODE_ORACLE_GRID,),
            decoding=types.E2eDecodingConfig(
                selection_kind_planner_path=str(ckpt_hpss88)
            ),
            cache_dir=cache_dir,
            device="cpu",
        )
        assert m_hpss.call_args.kwargs["is_oracle_grid"] is True
        assert m_spec.call_args.kwargs["is_oracle_grid"] is True

        # 4) Multi-song batched pipeline (2 songs -> avoids single-song fast path).
        m_hpss.reset_mock()
        m_spec.reset_mock()
        rep_2 = runner.evaluate_e2e_pipeline(
            [song1, song2],
            onset_model=object(),
            arrow_model=object(),
            modes=(types.MODE_E2E,),
            decoding=types.E2eDecodingConfig(
                selection_kind_planner_path=str(ckpt_hpss88)
            ),
            cache_dir=cache_dir,
            device="cpu",
        )
        assert rep_2["n_songs"] == 2
        assert m_hpss.call_count == 2
        assert m_spec.call_count == 2

        # 5) Mixed sweep (MuQ-only arm + hpss88 arm) extracts once per song & feeds distinct priors.
        seen_priors.clear()
        m_hpss.reset_mock()
        m_spec.reset_mock()
        reps = runner.evaluate_e2e_decoding_sweep(
            [song1],
            onset_model=object(),
            arrow_model=object(),
            decoding_configs=[
                types.E2eDecodingConfig(selection_kind_planner_path=str(ckpt_muq)),
                types.E2eDecodingConfig(selection_kind_planner_path=str(ckpt_hpss88)),
            ],
            modes=(types.MODE_E2E,),
            cache_dir=cache_dir,
            device="cpu",
        )
        assert len(reps) == 2
        assert m_hpss.call_count == 1
        assert m_spec.call_count == 1
        assert len(seen_priors) == 1 and len(seen_priors[0]) == 2
        p0, p1 = seen_priors[0]
        assert p0 is not None and p1 is not None
        assert not np.allclose(p0, p1)

    # 6) Non-batched custom predict_chart_kind_priors_and_posteriors fallback in
    #    superbatch.evaluate_superbatch_with_decoding (2 songs) and evaluate_song_with_decoding (1 song).
    seen_kw_calls: list[dict[str, object]] = []

    def _custom_pred(*_a: object, **kw: object) -> tuple[np.ndarray, ...]:
        seen_kw_calls.append(dict(kw))
        z = np.zeros(len(gt_times), dtype=np.float32)
        return (
            z,
            z,
            z,
            np.zeros(
                (len(gt_times), kind_planner.STAGE2A_POSTERIOR_DIM), dtype=np.float32
            ),
        )

    items = [
        (song1, {types.MODE_E2E: pred_grid}, {types.MODE_E2E: [gt_times]}),
        (song2, {types.MODE_E2E: pred_grid}, {types.MODE_E2E: [gt_times]}),
    ]
    hpss_by_song = {
        "pack/s1": {types.MODE_E2E: live_hpss},
        "pack/s2": {types.MODE_E2E: live_hpss},
    }
    spec_by_song = {
        "pack/s1": {types.MODE_E2E: live_spec},
        "pack/s2": {types.MODE_E2E: live_spec},
    }
    stems_by_song = {
        "pack/s1": {types.MODE_E2E: live_stems},
        "pack/s2": {types.MODE_E2E: live_stems},
    }
    with (
        mock.patch.object(
            kind_planner,
            "predict_chart_kind_priors_and_posteriors",
            side_effect=_custom_pred,
            autospec=True,
        ),
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            side_effect=_make_fake_decode([]),
            autospec=True,
        ),
    ):
        superbatch.evaluate_superbatch_with_decoding(
            items,
            modes=(types.MODE_E2E,),
            cfg=types.E2eDecodingConfig(selection_kind_planner_path=str(ckpt_hpss88)),
            seed_list=(42,),
            preloaded_per_song=[preloaded, preloaded],
            arrow_model=object(),
            max_batch_size=16,
            timings={"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
            records_by_mode={"e2e": []},
            counts_by_mode={"e2e": {"pack/s1": [], "pack/s2": []}},
            stems48_44k_by_song=stems_by_song,
            accomp_hpss48_by_song=hpss_by_song,
            spectral48_44k_by_song=spec_by_song,
        )
    assert len(seen_kw_calls) == 2
    assert all(
        c["accomp_hpss48"] is live_hpss and c["spectral48_44k"] is live_spec
        for c in seen_kw_calls
    )

    # 7) Direct superbatch missing-sidecar guard raises loudly (never reads GT disk cache).
    with pytest.raises(ValueError, match="accomp_hpss48"):
        superbatch.evaluate_song_with_decoding(
            song1,
            modes=(types.MODE_E2E,),
            cfg=types.E2eDecodingConfig(selection_kind_planner_path=str(ckpt_hpss88)),
            seed_list=(42,),
            grids_by_mode={types.MODE_E2E: pred_grid},
            onsets_by_mode={types.MODE_E2E: [gt_times]},
            preloaded=preloaded,
            arrow_model=object(),
            timings={"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
            records_by_mode={"e2e": []},
            counts_by_mode={"e2e": {"pack/s1": []}},
            stems48_44k_by_mode={types.MODE_E2E: live_stems},
        )


def test_generator_kind_planner_runtime_live_hpss88_and_muq_skip(
    tmp_path: pathlib.Path,
) -> None:
    audio_p = tmp_path / "gen.wav"
    _write_silent_wav(audio_p)
    muq = np.full((250, 16), 0.25, dtype=np.float32)
    np.save(audio_p.with_suffix(".muq.npy"), muq)
    # Plant GT-grid sidecars that live generation must never load.
    np.save(
        audio_p.with_suffix(".accomp_hpss48.npy"),
        np.full((6, 48, kp_feat.ACCOMP_HPSS48_DIM), 99.0, dtype=np.float16),
    )
    np.save(
        audio_p.with_suffix(".spectral48_44k.npy"),
        np.full((6, 48, kp_feat.SPECTRAL48_44K_DIM), 99.0, dtype=np.float16),
    )
    live_stems = np.full((6, 48, kp_feat.STEMS48_44K_DIM), 0.1, dtype=np.float16)
    live_hpss = np.full((6, 48, kp_feat.ACCOMP_HPSS48_DIM), 0.2, dtype=np.float16)
    live_spec = np.full((6, 48, kp_feat.SPECTRAL48_44K_DIM), 0.3, dtype=np.float16)

    ckpt_hpss88 = _save_kp_ckpt(
        tmp_path / "gen_hpss88.pt",
        use_stems48=True,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
    )
    ckpt_muq = _save_kp_ckpt(
        tmp_path / "gen_muq.pt",
        use_stems48=False,
        use_accomp_hpss48=False,
        use_spectral48_44k=False,
    )
    grid = _make_grid(n_beats=6, tracker="beat_this")
    onsets = np.array([0.25, 0.75, 1.25, 1.75], dtype=np.float64)

    with (
        mock.patch.object(
            stage1_inference,
            "resolve_beat_synced_stems48_44k",
            return_value=live_stems,
            autospec=True,
        ) as m_stems,
        mock.patch.object(
            stage1_inference,
            "resolve_beat_synced_accomp_hpss48",
            return_value=live_hpss,
            autospec=True,
        ) as m_hpss,
        mock.patch.object(
            kind_planner_runtime,
            "resolve_beat_synced_spectral48_44k",
            return_value=live_spec,
            autospec=True,
        ) as m_spec,
    ):
        # MuQ-only skips all three extractors.
        out_muq = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
            ckpt_muq,
            chart_specs=[("Easy", onsets, 4, 1.0), ("Hard", onsets, 9, 2.0)],
            beat_grid=grid,
            audio_path=str(audio_p),
            device="cpu",
            use_mert_cache=True,
        )
        assert out_muq.accomp_hpss48 is None and out_muq.spectral48_44k is None
        assert m_stems.call_count == 0
        assert m_hpss.call_count == 0
        assert m_spec.call_count == 0

        # Full hpss88 extracts once on predicted grid (is_oracle_grid=False).
        out_full = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
            ckpt_hpss88,
            chart_specs=[("Easy", onsets, 4, 1.0), ("Hard", onsets, 9, 2.0)],
            beat_grid=grid,
            audio_path=str(audio_p),
            device="cpu",
            use_mert_cache=True,
        )
        assert out_full.accomp_hpss48 is live_hpss
        assert out_full.spectral48_44k is live_spec
        assert m_stems.call_count == 1
        assert m_hpss.call_count == 1
        assert m_spec.call_count == 1
        assert m_stems.call_args.kwargs["is_oracle_grid"] is False
        assert m_hpss.call_args.kwargs["is_oracle_grid"] is False
        assert set(out_full.posteriors_by_diff.keys()) == {"Easy", "Hard"}
        assert out_full.posteriors_by_diff["Easy"].shape == (
            4,
            kind_planner.STAGE2A_POSTERIOR_DIM,
        )
