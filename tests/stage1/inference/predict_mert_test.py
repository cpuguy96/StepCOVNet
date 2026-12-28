from __future__ import annotations

import inspect
import types
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.beat_tracking import beat_grid
from stepcovnet.stage1.inference import loaders, predict_audio, predict_mert


def test_predict_mert_and_audio_entrypoints_exposed() -> None:
    assert callable(predict_mert.predict_itgpt_onsets_for_mert)
    assert callable(predict_audio.predict_itgpt_onsets_from_audio)
    assert callable(predict_audio.predict_itgpt_pack_from_audio)
    sig = inspect.signature(predict_mert.predict_itgpt_onsets_for_mert)
    assert "beat_mert" in sig.parameters
    assert "out_jump_probs" in sig.parameters


def test_predict_mert_ensemble_trim_pad_and_all_aux_heads() -> None:
    grid = beat_grid.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.5, 2.5], dtype=np.float64),  # forces trim_start=1
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    hmm_sample = (
        np.zeros((2, 48), dtype=np.float64),
        np.zeros((2,), dtype=np.float64),
        np.zeros((2, 2), dtype=np.float64),
    )

    class _M(torch.nn.Module):
        def __init__(self, tr_dim: int = 84) -> None:
            super().__init__()
            self.n_frames_per_beat = 24
            self.use_struct_bar = True
            self.use_beat_this_activations = True
            self.use_transient_stream = True
            self.transient_stem = types.SimpleNamespace(transient_dim=tr_dim)
            self.hold_event_head = True
            self.hold_event_end_active_loss_weight = 1.0
            self.jump_event_head = True
            self.subslot_offset_head = True
            self.subslot_offset_loss_weight = 1.0
            self.beat_cardinality_head = True
            self.beat_transition_head = True
            self.beat_hmm_params = hmm_sample

    m1, m2, m3 = _M(84), _M(88), _M(92)
    ens = loaders.OnsetEnsembleModelWrapper(
        models=(m1, m2, m3),
        weights=(0.4, 0.3, 0.3),
        hold_weights=(0.4, 0.3, 0.3),
        jump_weights=(0.4, 0.3, 0.3),
        beat_hmm_params=hmm_sample,
    )
    mert = np.ones((8, 24, 4), dtype=np.float32)
    tr32 = np.ones((8, 48, 32), dtype=np.float32)
    tr56 = np.ones((8, 48, 56), dtype=np.float32)
    tr48 = np.ones((8, 48, 48), dtype=np.float32)
    tr84 = np.ones((8, 48, 84), dtype=np.float32)
    tr88 = np.arange(8, dtype=np.float32)[:, None, None] * np.ones(
        (1, 48, 88), dtype=np.float32
    )
    tr92 = np.arange(8, dtype=np.float32)[:, None, None] * np.ones(
        (1, 48, 92), dtype=np.float32
    )
    stems = np.ones((8, 48, 24), dtype=np.float32)
    act = np.ones((8, 24, 2), dtype=np.float32)
    sb = np.ones((8, 14), dtype=np.float16)
    rms_env = (np.ones((200,), dtype=np.float64), np.linspace(0, 4, 200), 1.0)
    seen_tr_by_dim: dict[int, np.ndarray] = {}

    def _fake_pred(member, charts, **kwargs):
        tr_dim = int(member.transient_stem.transient_dim)
        if charts[0].transient_features is not None:
            seen_tr_by_dim[tr_dim] = charts[0].transient_features.copy()
        aux = kwargs.get("out_aux")
        if aux is not None:
            aux["beat_card_logits"] = [
                np.zeros((c.n_beats, 4), dtype=np.float32) for c in charts
            ]
            aux["beat_transition_probs"] = [
                np.zeros((c.n_beats,), dtype=np.float32) for c in charts
            ]
            aux["jump_probs"] = [
                np.full((c.n_beats, 48), 0.7, dtype=np.float32) for c in charts
            ]
            aux["subslot_offset"] = [
                np.zeros((c.n_beats, 48), dtype=np.float32) for c in charts
            ]
        return (
            [np.full((c.n_beats, 48), 0.8, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.4, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.3, dtype=np.float32) for c in charts],
        )

    with (
        mock.patch.object(
            predict_mert.ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            side_effect=_fake_pred,
            autospec=True,
        ),
        mock.patch.object(
            predict_mert.beat_hmm,
            "blend_prob_array",
            side_effect=lambda p, *_a, **_kw: p,
            autospec=True,
        ),
    ):
        oh: dict[str, np.ndarray] = {}
        ohe: dict[str, np.ndarray] = {}
        oj: dict[str, np.ndarray] = {}
        oslot: dict[str, np.ndarray] = {}
        out = predict_mert.predict_itgpt_onsets_for_mert(
            "s",
            mert,
            grid,
            ens,
            difficulty="hard",
            target_density=1.5,
            meter=8,
            threshold=0.5,
            max_beats=16,
            device=torch.device("cpu"),
            beat_transient=tr32,
            beat_transient_56=tr56,
            beat_transient_48=tr48,
            beat_transient_84=tr84,
            beat_transient_88=tr88,
            beat_transient_92=tr92,
            beat_act=act,
            beat_act_by_n_frames={24: act},
            beat_struct_bar=sb,
            beat_mert_by_n_frames={24: mert},
            beat_mert_by_suffix_n_frames={(".m", 24): mert},
            out_hold_probs=oh,
            out_hold_end_probs=ohe,
            out_jump_probs=oj,
            out_slot_probs=oslot,
            subslot_offset_scale=0.5,
            s1_beat_hmm_alpha=0.2,
            beat_hmm_params=hmm_sample,
            s1_beat_card_weight=0.1,
            s1_quiet_rel_db=-20.0,
            rms_env=rms_env,
            s1_riff_boost=0.2,
            s1_vocal_boost=0.2,
            beat_stems48=stems,
        )
        assert out.size >= 0
        assert seen_tr_by_dim[84].shape == (7, 48, 84)
        np.testing.assert_allclose(seen_tr_by_dim[88], tr88[1:])
        np.testing.assert_allclose(seen_tr_by_dim[92], tr92[1:])
        assert "hold_start_probs" in oh and "hold_end_probs" in ohe
        assert "jump_probs" in oj and "slot_probs" in oslot

        # Single model with hold_end_active_loss_weight == 0 clears he_grid
        m_no_he = _M()
        m_no_he.hold_event_end_active_loss_weight = 0.0
        ohe2: dict[str, np.ndarray] = {}
        predict_mert.predict_itgpt_onsets_for_mert(
            "s",
            mert,
            grid,
            m_no_he,
            difficulty="hard",
            target_density=1.5,
            meter=8,
            threshold=0.5,
            max_beats=16,
            device=torch.device("cpu"),
            out_hold_end_probs=ohe2,
            s1_riff_boost=0.2,
        )
        assert "hold_end_probs" not in ohe2

        # Zero-weight ensemble raises
        ens_z = loaders.OnsetEnsembleModelWrapper(
            models=(m1,), weights=(0.0,), hold_weights=(0.0,), jump_weights=(0.0,)
        )
        with pytest.raises(ValueError, match="positive weight"):
            predict_mert.predict_itgpt_onsets_for_mert(
                "s",
                mert,
                grid,
                ens_z,
                difficulty="hard",
                target_density=1.5,
                meter=8,
                threshold=0.5,
                max_beats=16,
                device=torch.device("cpu"),
            )

    # Empty jump_probs list covers predict_mert.py:495->367 (ensemble) and 584->586 (single)
    def _fake_pred_empty_jump(_m, charts, **kwargs):
        aux = kwargs.get("out_aux")
        if aux is not None:
            aux["jump_probs"] = []
        return (
            [np.full((c.n_beats, 48), 0.2, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.1, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.1, dtype=np.float32) for c in charts],
        )

    with mock.patch.object(
        predict_mert.ensemble.itgpt_eval,
        "predict_charts_slots_and_holds",
        side_effect=_fake_pred_empty_jump,
        autospec=True,
    ):
        ens_ej = loaders.OnsetEnsembleModelWrapper(
            models=(m1,), weights=(1.0,), hold_weights=(1.0,), jump_weights=(1.0,)
        )
        predict_mert.predict_itgpt_onsets_for_mert(
            "s",
            mert,
            grid,
            ens_ej,
            difficulty="hard",
            target_density=1.5,
            meter=8,
            threshold=0.5,
            max_beats=16,
            device=torch.device("cpu"),
            out_jump_probs={},
        )
        predict_mert.predict_itgpt_onsets_for_mert(
            "s",
            mert,
            grid,
            m1,
            difficulty="hard",
            target_density=1.5,
            meter=8,
            threshold=0.5,
            max_beats=16,
            device=torch.device("cpu"),
            out_jump_probs={},
        )
