from __future__ import annotations

import inspect

from stepcovnet.stage1.inference import predict_audio


def test_predict_audio_pack_signature_supports_difficulty_pack() -> None:
    sig = inspect.signature(predict_audio.predict_itgpt_pack_from_audio)
    assert "difficulties" in sig.parameters
    assert "s1_riff_boost" in sig.parameters
    assert "s1_vocal_boost" in sig.parameters


def test_predict_itgpt_onsets_from_audio_forwards_out_jump_probs() -> None:
    from unittest import mock

    import numpy as np

    from stepcovnet.beat_tracking import beat_grid
    from stepcovnet.stage1.models.families import conformer_families

    grid = beat_grid.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.arange(0.0, 4.0, 2.0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    model = conformer_families.Stage1BiGLAConformer(
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_skip=8,
        conformer_interval=2,
        gla_chunk_size=4,
        n_frames_per_beat=24,
        feature_dim=8,
        hold_event_head=True,
        jump_event_head=True,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    fake_mert = np.zeros((1000, 8), dtype=np.float32)
    out_jump: dict[str, np.ndarray] = {}

    def _fake_slots(_model, synth_chart, **_kwargs) -> np.ndarray:
        probs = np.zeros((synth_chart.n_beats, 48), dtype=np.float32)
        probs[0, 0] = 0.9
        probs[2, 0] = 0.9
        return probs

    with (
        mock.patch.object(
            predict_audio.audio_cache,
            "load_or_extract_mert_for_audio",
            return_value=fake_mert,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.load_or_extract_mert_for_audio",
            return_value=fake_mert,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.predict_mert.ensemble.itgpt_eval,
            "predict_chart_slots",
            side_effect=_fake_slots,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.predict_mert.ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            autospec=True,
        ) as mock_pred,
    ):

        def _side_effect(_m, charts, **kwargs):
            out_aux = kwargs.get("out_aux")
            if out_aux is not None:
                out_aux["jump_probs"] = [
                    np.full((c.n_beats, 48), 0.77, dtype=np.float32) for c in charts
                ]
            return ([_fake_slots(_m, c) for c in charts], None, None)

        mock_pred.side_effect = _side_effect
        onsets, _ = predict_audio.predict_itgpt_onsets_from_audio(
            "nonexistent.wav",
            model,
            beat_grid=grid,
            device="cpu",
            filter_silence=False,
            out_jump_probs=out_jump,
        )
    assert onsets.size == 2
    assert "jump_probs" in out_jump
    np.testing.assert_allclose(
        out_jump["jump_probs"], np.array([0.77, 0.77], dtype=np.float32)
    )


def test_predict_audio_and_pack_ensemble_full_option_paths(tmp_path) -> None:
    import types
    from unittest import mock

    import numpy as np
    import pytest
    import torch

    from stepcovnet.beat_tracking import beat_grid
    from stepcovnet.stage1.inference import loaders

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    grid = beat_grid.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.5, 2.5], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    hmm_sample = (
        np.zeros((2, 48), dtype=np.float64),
        np.zeros((2,), dtype=np.float64),
        np.zeros((2, 2), dtype=np.float64),
    )

    class _MemberMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_frames_per_beat = 24
            self.use_struct_bar = True
            self.use_transient_stream = True
            self.transient_stem = types.SimpleNamespace(transient_dim=84)
            self.hold_event_head = True
            self.hold_event_end_active_loss_weight = 1.0
            self.jump_event_head = True
            self.subslot_offset_head = True
            self.subslot_offset_loss_weight = 1.0
            self.beat_cardinality_head = True
            self.beat_transition_head = True
            self.beat_hmm_params = hmm_sample

    m1, m2 = _MemberMod(), _MemberMod()
    ens = loaders.OnsetEnsembleModelWrapper(
        models=(m1, m2),
        weights=(0.6, 0.4),
        hold_weights=(0.5, 0.5),
        jump_weights=(0.5, 0.5),
        beat_hmm_params=hmm_sample,
    )
    ens_zero = loaders.OnsetEnsembleModelWrapper(
        models=(m1,), weights=(0.0,), hold_weights=(0.0,), jump_weights=(0.0,)
    )
    beat_mert = np.ones((8, 24, 4), dtype=np.float32)
    tr32 = np.ones((8, 48, 32), dtype=np.float32)
    st24 = np.ones((8, 48, 24), dtype=np.float32)
    tr48 = np.ones((8, 48, 48), dtype=np.float32)
    st36 = np.ones((8, 48, 36), dtype=np.float32)
    sb = np.ones((8, 14), dtype=np.float16)
    rms_env = (np.ones((200,), dtype=np.float64), np.linspace(0, 4, 200), 1.0)

    def _fake_pred(_m, charts, **kwargs):
        aux = kwargs.get("out_aux")
        if aux is not None:
            aux["beat_card_logits"] = [
                np.zeros((c.n_beats, 4), dtype=np.float32) for c in charts
            ]
            aux["beat_transition_probs"] = [
                np.zeros((c.n_beats,), dtype=np.float32) for c in charts
            ]
            aux["jump_probs"] = [
                np.full((c.n_beats, 48), 0.6, dtype=np.float32) for c in charts
            ]
            aux["subslot_offset"] = [
                np.zeros((c.n_beats, 48), dtype=np.float32) for c in charts
            ]
        return (
            [np.full((c.n_beats, 48), 0.8, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.3, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.2, dtype=np.float32) for c in charts],
        )

    with pytest.raises(ValueError, match="target_density"):
        predict_audio.predict_itgpt_onsets_from_audio(
            str(audio), m1, target_density=0.0, beat_grid=grid, device="cpu"
        )

    with (
        mock.patch(
            "stepcovnet.stage1.inference.prepare_beat_ssl_for_onset_model",
            return_value=(beat_mert, {24: beat_mert}, {(".m", 24): beat_mert}),
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_spectral48",
            return_value=tr32,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_stems48",
            return_value=st24,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_spectral48_44k",
            return_value=tr48,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_stems48_44k",
            return_value=st36,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_struct_bar",
            return_value=sb,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_beat_this_act",
            return_value={24: np.ones((8, 24, 2), dtype=np.float32)},
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.onset_envelope,
            "load_audio_rms_envelope",
            return_value=rms_env,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.predict_mert.ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            side_effect=_fake_pred,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.beat_hmm,
            "blend_prob_array",
            side_effect=lambda p, *_a, **_kw: p,
            autospec=True,
        ),
    ):
        # Single-chart from_audio with all flags enabled
        oh: dict[str, np.ndarray] = {}
        ohe: dict[str, np.ndarray] = {}
        oj: dict[str, np.ndarray] = {}
        oslot: dict[str, np.ndarray] = {}
        onsets, _ = predict_audio.predict_itgpt_onsets_from_audio(
            str(audio),
            ens,
            beat_grid=grid,
            device="cpu",
            out_hold_probs=oh,
            out_hold_end_probs=ohe,
            out_jump_probs=oj,
            out_slot_probs=oslot,
            s1_shift_tta=True,
            subslot_offset_scale=0.5,
            s1_bar_phase_tta=True,
            s1_intro_preroll_beats=16,
            s1_intro_threshold=0.7,
            s1_beat_vocab_blend_weight=0.2,
            s1_beat_hmm_alpha=0.2,
            beat_hmm_params=hmm_sample,
            s1_beat_card_weight=0.1,
            s1_density_clamp_band=0.1,
            s1_gap4_nms_prob_cap=0.5,
            s1_quiet_rel_db=-20.0,
            s1_riff_boost=0.2,
            s1_vocal_boost=0.2,
        )
        assert onsets.size >= 0
        # Also run pack with ensemble, query_times_by_difficulty, out_slot_prob_grids, phase1 cache
        out_p_h: dict[str, np.ndarray] = {}
        out_p_he: dict[str, np.ndarray] = {}
        out_p_j: dict[str, np.ndarray] = {}
        out_p_s: dict[str, np.ndarray] = {}
        out_p_g: dict[str, np.ndarray] = {}
        out_td: dict[str, float] = {}
        with predict_audio.audio_cache.song_phase1_cache_scope():
            pack, _ = predict_audio.predict_itgpt_pack_from_audio(
                str(audio),
                ens,
                difficulties=loaders.DEFAULT_DIFFICULTY_PACK,
                beat_grid=grid,
                device="cpu",
                use_audio_density_prior=True,
                out_target_densities=out_td,
                out_hold_probs=out_p_h,
                out_hold_end_probs=out_p_he,
                out_jump_probs=out_p_j,
                out_slot_probs=out_p_s,
                out_slot_prob_grids=out_p_g,
                s1_intro_preroll_beats=16,
                s1_intro_threshold=0.7,
                s1_beat_hmm_alpha=0.2,
                beat_hmm_params=hmm_sample,
                s1_beat_card_weight=0.1,
                s1_riff_boost=0.2,
                s1_vocal_boost=0.2,
                query_times_by_difficulty={"Beginner": np.array([0.5, 1.0])},
            )
        assert "Beginner" in pack and "Beginner" in out_p_g
        # Single-model pack with out_jump_probs
        predict_audio.predict_itgpt_pack_from_audio(
            str(audio),
            m1,
            difficulties=loaders.DEFAULT_DIFFICULTY_PACK[:1],
            beat_grid=grid,
            device="cpu",
            out_jump_probs={},
            out_slot_prob_grids={},
            s1_vocal_boost=0.2,
        )
        # s1_beat_hmm_alpha=0.0 with explicit beat_hmm_params covers 271; db0_idx=5 -> left_pad=3 covers 1087
        grid_lp = beat_grid.BeatGrid(
            beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([2.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        predict_audio.predict_itgpt_onsets_from_audio(
            str(audio),
            m1,
            beat_grid=grid_lp,
            device="cpu",
            out_hold_probs={},
            s1_beat_hmm_alpha=0.0,
            beat_hmm_params=hmm_sample,
        )
        predict_audio.predict_itgpt_pack_from_audio(
            str(audio),
            m1,
            difficulties=loaders.DEFAULT_DIFFICULTY_PACK[:1],
            beat_grid=grid_lp,
            device="cpu",
            out_slot_prob_grids={},
        )
        # All-zero ensemble raises ValueError
        with pytest.raises(ValueError, match="positive weight"):
            predict_audio.predict_itgpt_pack_from_audio(
                str(audio),
                ens_zero,
                difficulties=loaders.DEFAULT_DIFFICULTY_PACK[:1],
                beat_grid=grid,
                device="cpu",
            )

    # Extra predict_audio.py edge branches:
    # 189 (stems48 fallback in single), 268->272 (hmm_alpha>0 w/o params),
    # 432->436 (phase1 rms_env hit), 476 (spectral48 fallback in pack),
    # 489 (stems48 fallback in pack), 529->536 (empty aligned_by_nf),
    # 896->760 (member_jump_list is None), 909->911 (probs_acc_list None, no shared cache)
    def _fake_pred_no_jump(_m, charts, **kwargs):
        return (
            [np.full((c.n_beats, 48), 0.2, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.1, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.1, dtype=np.float32) for c in charts],
        )

    with (
        mock.patch(
            "stepcovnet.stage1.inference.prepare_beat_ssl_for_onset_model",
            return_value=(beat_mert, {}, {}),
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_spectral48",
            return_value=None,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_stems48",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_spectral48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_stems48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "needs_spectral48_44k_transient",
            return_value=True,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_struct_bar",
            return_value=None,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_beat_this_act",
            return_value={},
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.onset_envelope,
            "load_audio_rms_envelope",
            return_value=rms_env,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.stems48_mod,
            "compute_beat_synced_stems48_features",
            return_value=st24,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.spectral48_mod,
            "compute_beat_synced_spectral48_features",
            return_value=tr32,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.predict_mert.ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            side_effect=_fake_pred_no_jump,
            autospec=True,
        ),
    ):
        m_no_hmm = types.SimpleNamespace(
            n_frames_per_beat=24,
            max_beats=16,
            beat_hmm_params=None,
        )
        predict_audio.predict_itgpt_onsets_from_audio(
            str(audio),
            m_no_hmm,
            beat_grid=grid,
            device="cpu",
            s1_vocal_boost=0.2,
            s1_beat_hmm_alpha=0.2,
        )
        with predict_audio.audio_cache.song_phase1_cache_scope():
            # First call populates rms_env cache, second call hits cache (432->436)
            predict_audio.predict_itgpt_pack_from_audio(
                str(audio),
                ens,
                difficulties=loaders.DEFAULT_DIFFICULTY_PACK,
                beat_grid=grid,
                device="cpu",
                use_audio_density_prior=True,
                s1_vocal_boost=0.2,
                out_jump_probs={},
            )
            predict_audio.predict_itgpt_pack_from_audio(
                str(audio),
                ens,
                difficulties=loaders.DEFAULT_DIFFICULTY_PACK,
                beat_grid=grid,
                device="cpu",
                use_audio_density_prior=True,
                s1_vocal_boost=0.2,
                out_jump_probs={},
            )
        # probs_acc_list None with shared_inputs_cache=None (909->911)
        with pytest.raises(ValueError, match="positive weight"):
            predict_audio.predict_itgpt_pack_from_audio(
                str(audio),
                ens_zero,
                difficulties=loaders.DEFAULT_DIFFICULTY_PACK[:1],
                beat_grid=grid,
                device="cpu",
                s1_shift_tta=True,
            )


def test_predict_itgpt_pack_skips_spectral48_when_audio_scaler_succeeds(
    tmp_path,
) -> None:
    from unittest import mock

    import numpy as np

    from stepcovnet.beat_tracking import beat_grid
    from stepcovnet.stage1.inference import loaders
    from stepcovnet.stage1.models.families import conformer_families

    audio = tmp_path / "track.wav"
    audio.write_bytes(b"RIFF")
    grid = beat_grid.BeatGrid(
        beat_times=np.arange(8, dtype=np.float64) * 0.5,
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="fake",
    )
    model = conformer_families.Stage1BiGLAConformer(
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_skip=8,
        conformer_interval=2,
        gla_chunk_size=4,
        n_frames_per_beat=24,
        feature_dim=8,
        hold_event_head=True,
        jump_event_head=True,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    fake_mert = np.zeros((1000, 8), dtype=np.float32)

    def _fake_pred(_m, charts, **_kwargs):
        return (
            [np.zeros((c.n_beats, 48), dtype=np.float32) for c in charts],
            None,
            None,
        )

    with (
        mock.patch(
            "stepcovnet.stage1.inference.load_or_extract_mert_for_audio",
            return_value=fake_mert,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_spectral48",
            return_value=None,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_stems48",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_spectral48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_stems48_44k",
            return_value=None,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_struct_bar",
            return_value=None,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.extract_optional_beat_this_act",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "needs_spectral48_44k_transient",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.predict_mert.ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            side_effect=_fake_pred,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.spectral48_mod,
            "compute_beat_synced_spectral48_features",
            return_value=np.ones((8, 48, 32), dtype=np.float32),
            autospec=True,
        ) as mock_spec,
        mock.patch.object(
            predict_audio.density_prior,
            "predict_density_multiplier",
            return_value=0.92,
            autospec=True,
        ) as mock_mult,
    ):
        predict_audio.predict_itgpt_pack_from_audio(
            str(audio),
            model,
            difficulties=loaders.DEFAULT_DIFFICULTY_PACK,
            beat_grid=grid,
            device="cpu",
            use_audio_density_prior=True,
        )
        assert mock_mult.call_count == 1
        assert mock_spec.call_count == 0

        # When primary audio scaler returns None, spectral48 is computed lazily.
        mock_mult.return_value = None
        predict_audio.predict_itgpt_pack_from_audio(
            str(audio),
            model,
            difficulties=loaders.DEFAULT_DIFFICULTY_PACK,
            beat_grid=grid,
            device="cpu",
            use_audio_density_prior=True,
        )
        assert mock_mult.call_count == 2
        assert mock_spec.call_count == 1
