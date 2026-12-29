from __future__ import annotations

import os
import types
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet import beat_tracking, generator
from stepcovnet.generator import (
    arrow_models,
    pack_decode,
    pack_decode_solo,
    pipeline,
    selection_audio,
)
from stepcovnet.stage2 import (
    config,
    constants,
    hold_state,
    motif_local_sim,
    teacher_cache,
)
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_features,
)
from stepcovnet.stage2.datasets import (
    chart as chart_mod,
)
from stepcovnet.stage2.evaluation import (
    ensemble_generate_single,
    hold_lookahead_core,
    hold_lookahead_state,
    sampling,
    sampling_batch_scoring,
    sampling_batch_state,
)


def test_pack_decode_pipeline_and_serial_fallback_stems48_and_drum_scopes() -> None:
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(8, dtype=np.float64) * 0.5,
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    onsets = np.array([0.5, 1.0], dtype=np.float64)
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json", audio_feature_type="none"
        ),
        model=config.SelectionModelConfig(),
        run=config.SelectionRunConfig(),
    )
    wrap = arrow_models.SelectionArrowModelWrapper(
        model=nn.Linear(4, 4), experiment=exp
    )
    preloaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=(wrap.model, wrap.experiment),
        sel_ens=None,
        song_audio=None,
        song_audio_map={},
    )
    with pytest.raises(ValueError, match="stems48_44k_list length"):
        pack_decode.decode_pack_arrows_for_onsets(
            [(onsets, "Challenge", 10, 1.0)],
            arrow_model=wrap,
            audio_path="song.ogg",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=preloaded,
            stems48_44k_list=[None, None],
        )
    with pytest.raises(ValueError, match="disallow_sibling_stems48_list length"):
        pack_decode.decode_pack_arrows_for_onsets(
            [(onsets, "Challenge", 10, 1.0)],
            arrow_model=wrap,
            audio_path="song.ogg",
            bpm=120,
            beat_grid=grid,
            preloaded_audio=preloaded,
            disallow_sibling_stems48_list=[False, True],
        )

    fake_stems = np.ones((7, 48, 36), dtype=np.float32)

    class _FakeOnset(nn.Module):
        audio_feature_type = "mert"
        n_enc_layers = 1

        def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
            return x

    meta_stub = pipeline.audio_metadata.AudioMetadata(title="Song", artist="Artist")
    sib_stub = pipeline.media.SiblingMedia()
    seen_stems_single: list[np.ndarray | None] = []
    seen_stems_pack: list[object] = []
    seen_scopes_single: list[tuple[float, bool, float]] = []
    seen_scopes_pack: list[tuple[float, bool, float]] = []

    def _fake_predict_single(*_a: object, **kw: object) -> list[tuple[str, str]]:
        seen_stems_single.append(cast(np.ndarray | None, kw.get("stems48_44k")))
        dr = sampling.get_active_drum_repeat_guard()
        seen_scopes_single.append(
            (sampling.get_active_s2a_jump_logodds_beta(), dr.enabled, dr.jack_bonus)
        )
        return [("0.5", "1000"), ("1.0", "0001")]

    def _fake_batched_gen(
        _m: object, charts: list[Any], *_a: object, **_kw: object
    ) -> list[np.ndarray]:
        seen_stems_pack.append([c.stems48_44k for c in charts])
        dr = sampling.get_active_drum_repeat_guard()
        seen_scopes_pack.append(
            (sampling.get_active_s2a_jump_logodds_beta(), dr.enabled, dr.jack_bonus)
        )
        return [np.array([1, 4], dtype=np.int64) for _ in charts]

    pack_onsets = {
        p.name: onsets for p in generator.stage1_inference.DEFAULT_DIFFICULTY_PACK
    }
    with (
        mock.patch.object(
            pipeline.audio_metadata,
            "read_audio_metadata",
            return_value=meta_stub,
            autospec=True,
        ),
        mock.patch.object(
            pipeline.media,
            "discover_sibling_media",
            return_value=sib_stub,
            autospec=True,
        ),
        mock.patch.object(
            generator.stage1_inference,
            "predict_itgpt_onsets_from_audio",
            return_value=(onsets, grid),
            autospec=True,
        ),
        mock.patch.object(
            generator.stage1_inference,
            "predict_itgpt_pack_from_audio",
            return_value=(pack_onsets, grid),
            autospec=True,
        ),
        mock.patch.object(
            generator.stage1_inference,
            "resolve_beat_synced_stems48_44k",
            return_value=fake_stems,
            autospec=True,
        ) as mock_resolve_stems,
        mock.patch.object(
            generator,
            "preload_selection_audio_for_song",
            return_value=preloaded,
            autospec=True,
        ),
        mock.patch.object(
            pipeline,
            "predict_notes_for_onsets",
            side_effect=_fake_predict_single,
            autospec=True,
        ),
        mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            side_effect=_fake_batched_gen,
            autospec=True,
        ),
        mock.patch.object(
            pipeline,
            "safe_estimate_sample_preview",
            return_value=(0.0, 10.0),
            autospec=True,
        ),
    ):
        pipeline.generate_output_data(
            audio_path="song.ogg",
            song_title="Song",
            bpm=120,
            onset_model=_FakeOnset(),
            arrow_model=wrap,
            all_difficulties=False,
            selection_kind_planner_jump_logodds_beta=0.4,
            selection_drum_repeat_guard=True,
            selection_drum_repeat_jack_bonus=0.75,
        )
        pipeline.generate_output_data(
            audio_path="song.ogg",
            song_title="Song",
            bpm=120,
            onset_model=_FakeOnset(),
            arrow_model=wrap,
            all_difficulties=True,
            selection_kind_planner_jump_logodds_beta=0.4,
            selection_drum_repeat_guard=True,
            selection_drum_repeat_jack_bonus=0.75,
        )
    assert mock_resolve_stems.call_count == 2
    assert seen_stems_single == [fake_stems]
    assert seen_stems_pack == [[fake_stems] * len(pack_onsets)]
    assert seen_scopes_single == [(0.4, True, 0.75)]
    assert seen_scopes_pack == [(0.4, True, 0.75)]

    seen_fb: list[tuple[float, bool, float]] = []

    def _fake_ens_gen(*_a: object, **_kw: object) -> np.ndarray:
        dr = sampling.get_active_drum_repeat_guard()
        seen_fb.append(
            (sampling.get_active_s2a_jump_logodds_beta(), dr.enabled, dr.jack_bonus)
        )
        return np.array([1], dtype=np.int64)

    prep = types.SimpleNamespace(
        real_nonempty=[0, 1],
        chart_variants_per_chart=[[], []],
        results=[np.array([], dtype=np.int64), np.array([], dtype=np.int64)],
        resolved_seeds=[42, 42],
        real_n_total=2,
    )
    with mock.patch.object(
        ensemble_generate_single,
        "generate_chart_ensemble_autoregressive",
        side_effect=_fake_ens_gen,
        autospec=True,
    ):
        ensemble_generate_single.run_serial_fallback(
            cast(Any, prep),
            loaded_models=[],
            weights=[],
            blend_mode="logit",
            device=torch.device("cpu"),
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            crossover_penalty=0.0,
            cd_default=0.0,
            doublestep_penalty=0.0,
            s1_hold_prior_alpha=0.0,
            s1_hold_prior_center=0.25,
            jump_guard_default="none",
            he_alpha_default=0.0,
            he_center_default=0.68,
            s1_rc_default=0.0,
            s1_rc_gate_default=0.0,
            precision=None,
            cache_mode="off",
            note_kind_rate_control=False,
            note_kind_temperature=1.0,
            meta_stacker=None,
            weight_int8=False,
            h_la=0,
            k_la=1,
            mbr_use_marginal=False,
            margin_la=0.0,
            diverse_hold_states=False,
            top_m_la=0,
            per_chart_decoding=[
                {
                    "s2a_jump_logodds_beta": 0.75,
                    "drum_repeat_guard": True,
                    "drum_repeat_jack_bonus": 0.6,
                },
                None,
            ],
        )
    assert seen_fb == [
        (pytest.approx(0.75), True, pytest.approx(0.6)),
        (0.0, False, 0.0),
    ]


def test_audit_fixes_override_disable_solo_beam_aux_cache_and_overflow() -> None:
    # 1. resolve_row_drum_repeat_override cleanly disables active jack_bonus scope.
    with sampling.drum_repeat_guard_scope(enabled=True, jack_bonus=0.9):
        assert sampling.resolve_row_drum_repeat_override(None) is None
        assert sampling.resolve_row_drum_repeat_override({"trill_penalty": 1.0}) is None
        assert sampling.resolve_row_drum_repeat_override(
            {"drum_repeat_guard": False}
        ) == (False, 0.0)
        assert sampling.resolve_row_drum_repeat_override(
            {"drum_repeat_guard": False, "drum_repeat_jack_bonus": 0.4}
        ) == (True, pytest.approx(0.4))
        assert sampling.resolve_row_drum_repeat_override(
            {"drum_repeat_guard": True}
        ) == (True, pytest.approx(0.9))

    # 2. pack_decode_solo per_chart_decoding activates s2a_jump + drum_repeat scopes.
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(8, dtype=np.float64) * 0.5,
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    onsets = np.array([0.5, 1.0], dtype=np.float64)
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json", audio_feature_type="none"
        ),
        model=config.SelectionModelConfig(),
        run=config.SelectionRunConfig(),
    )
    wrap = arrow_models.SelectionArrowModelWrapper(
        model=nn.Linear(4, 4), experiment=exp
    )
    preloaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=(wrap.model, wrap.experiment),
        sel_ens=None,
        song_audio=None,
        song_audio_map={},
    )
    solo_seen: list[tuple[float, bool, float]] = []

    def _fake_solo_batched(
        _m: object, charts: list[Any], *_a: object, **_kw: object
    ) -> list[np.ndarray]:
        dr = sampling.get_active_drum_repeat_guard()
        solo_seen.append(
            (sampling.get_active_s2a_jump_logodds_beta(), dr.enabled, dr.jack_bonus)
        )
        return [np.array([1, 4], dtype=np.int64) for _ in charts]

    with mock.patch.object(
        pack_decode_solo.selection_eval,
        "generate_charts_autoregressive_batched",
        side_effect=_fake_solo_batched,
        autospec=True,
    ):
        for ovr in (
            {
                "s2a_jump_logodds_beta": 0.9,
                "drum_repeat_guard": True,
                "drum_repeat_jack_bonus": 0.7,
            },
            {},
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [(onsets, "Challenge", 10, 1.0)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=preloaded,
                per_chart_decoding=[ovr],
                compile_selection_step=False,
                selection_greedy=True,
                seed=42,
            )
    assert solo_seen == [
        (pytest.approx(0.9), True, pytest.approx(0.7)),
        (0.0, False, 0.0),
    ]

    # 3. hold_lookahead_state beam overrides + hold_lookahead_core s2a/motif wiring.
    assert hold_lookahead_state.beam_row_s2a_jump_logodds_override(None) is None
    assert hold_lookahead_state.beam_row_s2a_jump_logodds_override({}) is None
    assert hold_lookahead_state.beam_row_s2a_jump_logodds_override(
        {"s2a_jump_logodds_beta": 0.8}
    ) == pytest.approx(0.8)
    assert hold_lookahead_state.beam_row_drum_repeat_override(
        {"drum_repeat_guard": True, "drum_repeat_jack_bonus": 0.5}
    ) == (True, pytest.approx(0.5))

    stems = np.zeros((10, 48, 36), dtype=np.float32)
    for bi in range(1, 7):
        stems[bi, :, 0] = 2.0
    s2a_probs = np.array([[0.60, 0.25, 0.05, 0.05, 0.05]], dtype=np.float32)
    s2a_p = np.tile(np.log(s2a_probs), (4, 1)).astype(np.float32)
    ch = chart_mod.SelectionChart(
        song_key="s",
        audio_path="song.ogg",
        difficulty="challenge",
        meter=10,
        bpm=120.0,
        density=2.0,
        times_sec=np.array([0.5, 0.75, 1.0, 1.25], dtype=np.float64),
        beats=np.array([1.0, 1.5, 2.0, 2.5], dtype=np.float64),
        beat_phase=np.zeros((4,), dtype=np.float32),
        hold_states=np.zeros((4, 4), dtype=np.float32),
        delta_beat_prev=np.array([0.0, 0.5, 0.5, 0.5], dtype=np.float32),
        delta_beat_next=np.array([0.5, 0.5, 0.5, 0.0], dtype=np.float32),
        arrow_codes=np.zeros((4,), dtype=np.int64),
        stems48_44k=stems,
        stage2a_posteriors=s2a_p,
        disallow_sibling_stems48=True,
    )
    raw = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    lp_base, _ = hold_lookahead_state.score_chart_step_logprobs(
        raw,
        chart=ch,
        t_idx=2,
        n_steps=4,
        generated=[64, 64],
        holding=np.zeros((4,), dtype=np.float32),
        foot_state=hold_state.FootStanceState(),
        rate_ctrl=None,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.25,
        note_kind_temperature=1.0,
        s1_hold_prior_jump_guard="none",
        s1_hold_end_alpha=0.0,
        s1_hold_end_center=0.68,
        s1_jump_prior_alpha=0.0,
        s1_jump_prior_center=0.25,
        streak_penalty=0.0,
    )
    lp_ovr, _ = hold_lookahead_state.score_chart_step_logprobs(
        raw,
        chart=ch,
        t_idx=2,
        n_steps=4,
        generated=[64, 64],
        holding=np.zeros((4,), dtype=np.float32),
        foot_state=hold_state.FootStanceState(),
        rate_ctrl=None,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.25,
        note_kind_temperature=1.0,
        s1_hold_prior_jump_guard="none",
        s1_hold_end_alpha=0.0,
        s1_hold_end_center=0.68,
        s1_jump_prior_alpha=0.0,
        s1_jump_prior_center=0.25,
        streak_penalty=0.0,
        s2a_jump_logodds_beta=1.2,
        drum_repeat_override=(True, 1.5),
    )
    expected_jump_delta = sampling.compute_s2a_jump_logodds_delta(
        s2a_p, 2, beta=1.2, difficulty="challenge"
    )
    assert expected_jump_delta > 0.5
    assert (lp_ovr[64] - lp_ovr[1]) == pytest.approx(
        (lp_base[64] - lp_base[1]) + 1.5, abs=1e-4
    )
    assert (lp_ovr[65] - lp_ovr[1]) == pytest.approx(
        (lp_base[65] - lp_base[1]) + expected_jump_delta, abs=1e-4
    )

    # Direct score_step_logits_batched caller: per-row False with jack_bonus=None
    # must disable ambient jack_bonus scope rather than inheriting it.
    tracker = sampling_batch_state.BatchStepTracker(b_cnt=2)
    tracker.streak_panel[:] = 0
    tracker.streak_len[:] = 2
    tracker.synced_steps[:] = 2
    legal_np = np.ones((2, constants.N_ARROW_CLASSES), dtype=np.bool_)
    legal_np[:, 0] = False
    base_kw: dict[str, Any] = {
        "row_indices": np.array([0, 1], dtype=np.int64),
        "ref_charts": [ch, ch],
        "t": 2,
        "rate_ctrls": [None, None],
        "generated_lists": [[64, 64], [64, 64]],
        "holding_mat": np.zeros((2, 4), dtype=np.float32),
        "is_last_arr": np.zeros((2,), dtype=np.bool_),
        "foot_states": [hold_state.FootStanceState(), hold_state.FootStanceState()],
        "legal_np": legal_np,
        "crossed_full_np": None,
        "hold_start_bias": np.zeros((2,), dtype=np.float64),
        "enforce_validity": True,
        "repetition_penalty_base": np.ones((2,), dtype=np.float64),
        "hold_chain_penalty": np.zeros((2,), dtype=np.float64),
        "crossover_penalty": np.zeros((2,), dtype=np.float64),
        "doublestep_penalty": np.zeros((2,), dtype=np.float64),
        "s1_hold_prior_alpha": np.zeros((2,), dtype=np.float64),
        "s1_hold_prior_center": np.full((2,), 0.25, dtype=np.float64),
        "s1_hold_prior_jump_guard": ["none", "none"],
        "s1_hold_end_alpha": np.zeros((2,), dtype=np.float64),
        "s1_hold_end_center": np.full((2,), 0.68, dtype=np.float64),
        "tracker": tracker,
        "streak_penalty": np.zeros((2,), dtype=np.float64),
    }
    with sampling.drum_repeat_guard_scope(enabled=True, jack_bonus=0.6):
        out_dir = sampling_batch_scoring.score_step_logits_batched(
            np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
            drum_repeat_guard=np.array([True, False], dtype=np.bool_),
            drum_repeat_jack_bonus=None,
            **base_kw,
        )
        assert float(out_dir[0, 64] - out_dir[0, 1]) == pytest.approx(0.6, abs=1e-5)
        assert float(out_dir[1, 64] - out_dir[1, 1]) == pytest.approx(0.0, abs=1e-5)
        # Also verify drum_repeat_guard=None, drum_repeat_jack_bonus=None inherits scope.
        out_inh = sampling_batch_scoring.score_step_logits_batched(
            np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
            **base_kw,
        )
        assert float(out_inh[0, 64] - out_inh[0, 1]) == pytest.approx(0.6, abs=1e-5)
        assert float(out_inh[1, 64] - out_inh[1, 1]) == pytest.approx(0.6, abs=1e-5)

    with sampling.s2a_jump_logodds_scope(1.5):
        out_core = hold_lookahead_core.decode_logits_constrained_hold_mbr(
            np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32),
            horizon=1,
            beam_width=2,
            beats=ch.beats,
            times_sec=ch.times_sec,
            s2a_posteriors=s2a_p,
            motif_chart=ch,
        )
    assert out_core.shape == (4,)

    # 4. aux_disk_cache returns None for in-memory stems48_44k; preloaded_stems48
    # does not pollute _drum_local_sim_cache; _clear_charts_aux_cache clears mask cache;
    # cross-chart isolation keeps distinct stems48/disallow flags separate; huge beats safe.
    ds_drum = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        use_drum_local_sim_input=True,
    )
    assert aux_disk_cache.build_cache_key([ch], ds_drum, motif_k=1) is None

    alt_stems = np.zeros((10, 48, 36), dtype=np.float32)
    prev_cached = ch._drum_local_sim_cache
    assert prev_cached is not None
    f_pre = ch.get_drum_local_sim_features(preloaded_stems48=alt_stems)
    assert ch._drum_local_sim_cache is prev_cached
    assert np.all(f_pre == 0.0)
    f_own = ch.get_drum_local_sim_features()
    assert f_own is prev_cached
    with sampling.drum_repeat_guard_scope(enabled=True):
        _ = sampling.is_drum_repeat_step(ch, 2)
    assert getattr(ch, "_drum_repeat_mask_cache", None) is not None
    teacher_cache._clear_charts_aux_cache([ch])
    assert ch._drum_local_sim_cache is None
    assert getattr(ch, "_drum_repeat_mask_cache", None) is None

    ch_none = chart_mod.SelectionChart(
        song_key="s",
        audio_path="song.ogg",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=ch.times_sec,
        beats=ch.beats,
        beat_phase=ch.beat_phase,
        hold_states=ch.hold_states,
        delta_beat_prev=ch.delta_beat_prev,
        delta_beat_next=ch.delta_beat_next,
        arrow_codes=ch.arrow_codes,
        stems48_44k=None,
        disallow_sibling_stems48=True,
    )
    ch_same = chart_mod.SelectionChart(
        song_key="s",
        audio_path="song.ogg",
        difficulty="medium",
        meter=6,
        bpm=120.0,
        density=2.0,
        times_sec=ch.times_sec,
        beats=ch.beats,
        beat_phase=ch.beat_phase,
        hold_states=ch.hold_states,
        delta_beat_prev=ch.delta_beat_prev,
        delta_beat_next=ch.delta_beat_next,
        arrow_codes=ch.arrow_codes,
        stems48_44k=stems,
        disallow_sibling_stems48=True,
    )
    with mock.patch.dict(os.environ, {"STEPCOVNET_ALLOW_MISSING_DRUM_STEMS": "1"}):
        aux_features.precompute_selection_aux(
            [ch, ch_same, ch_none],
            ds_drum,
            include_ddcl_mert_pooled=False,
            num_workers=1,
        )
    assert ch._drum_local_sim_cache is not None
    assert ch_same._drum_local_sim_cache is not None
    assert ch_none._drum_local_sim_cache is not None
    np.testing.assert_allclose(
        ch_same._drum_local_sim_cache, ch._drum_local_sim_cache, atol=1e-6
    )
    assert np.any(ch._drum_local_sim_cache != 0.0)
    assert np.all(ch_none._drum_local_sim_cache == 0.0)

    huge_out = motif_local_sim.compute_drum_local_sim_features(
        stems, np.array([0.0, 1e20, -1e20], dtype=np.float64)
    )
    assert huge_out.shape == (3, constants.DRUM_LOCAL_SIM_DIM)
    assert np.all(np.isfinite(huge_out))
