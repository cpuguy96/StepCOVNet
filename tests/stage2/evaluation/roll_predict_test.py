from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import roll_predict


def test_predict_single_model_roll_probs_empty_and_no_roll_head() -> None:
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            use_roll_head=False,
        ),
        run=config.SelectionRunConfig(),
    )
    mdl = models.build_selection_model(exp).eval()
    ch = datasets.SelectionChart(
        song_key="s/rp",
        difficulty="Hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.array([0.0, 0.5], dtype=np.float64),
        beats=np.array([0.0, 1.0], dtype=np.float64),
        arrow_codes=np.array([128, 192], dtype=np.int64),
        delta_beat_prev=np.full((2,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((2,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((2,), dtype=np.float32),
        hold_states=np.zeros((2, 4), dtype=np.float32),
        audio_path="",
    )
    assert (
        roll_predict._predict_single_model_roll_probs(
            mdl,
            ch,
            exp,
            np.zeros(0, dtype=np.int64),
            device=torch.device("cpu"),
            amp_dtype=None,
        )
        is None
    )
    assert (
        roll_predict._predict_single_model_roll_probs(
            mdl,
            ch,
            exp,
            np.array([128, 192], dtype=np.int64),
            device=torch.device("cpu"),
            amp_dtype=None,
        )
        is None
    )


def test_predict_chart_roll_probs_preserves_stems48_chroma_and_sidecar_fields() -> None:
    torch.manual_seed(7)
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            use_drum_local_sim_input=True,
            use_chroma_contour_sim_input=True,
            use_foot_stance_input=True,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            dropout_rate=0.0,
            use_roll_head=True,
        ),
        run=config.SelectionRunConfig(),
    )
    mdl = models.build_selection_model(exp).eval()
    # FiLM projections are zero-initialized at step 0; populate them as in a trained model.
    with torch.no_grad():
        for name, param in mdl.named_parameters():
            if "film" in name:
                param.normal_(std=0.25)
    rng = np.random.default_rng(123)
    stems_a = rng.uniform(0.1, 1.0, size=(6, 48, 36)).astype(np.float16)
    stems_b = np.zeros_like(stems_a)
    chroma_a = rng.uniform(0.1, 1.0, size=(12, 300)).astype(np.float32)
    chroma_b = np.zeros_like(chroma_a)
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
    beats = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    init_codes = np.array([64, 16, 4, 1, 64, 16], dtype=np.int64)
    # Decoded sequence starts a hold on panel 0 ('2000'=128) and releases ('3000'=192).
    decoded_codes = np.array([128, 16, 192, 128, 4, 192], dtype=np.int64)
    jump_p = np.full((6,), 0.25, dtype=np.float32)
    s2a_post = np.zeros((6, 5), dtype=np.float32)

    def _make_chart(stems: np.ndarray, chroma: np.ndarray) -> datasets.SelectionChart:
        return datasets.SelectionChart(
            song_key="s/drum_roll",
            difficulty="challenge",
            meter=10,
            bpm=120.0,
            density=1.0,
            times_sec=times,
            beats=beats,
            arrow_codes=init_codes,
            delta_beat_prev=np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            delta_beat_next=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32),
            beat_phase=np.zeros((6,), dtype=np.float32),
            hold_states=np.zeros((6, 4), dtype=np.float32),
            audio_path="/nonexistent/unseen_audio.mp3",
            s1_jump_probs=jump_p,
            stage2a_posteriors=s2a_post,
            hold_dur_targets=np.ones((6,), dtype=np.float32),
            roll_targets=np.zeros((6, 4), dtype=np.float32),
            stems48_44k=stems,
            disallow_sibling_stems48=True,
            chroma=chroma,
            disallow_sibling_chroma=True,
        )

    ch_a = _make_chart(stems_a, chroma_a)
    # Populate code-dependent caches on ch_a before rebuilding to verify cache reset.
    _ = ch_a.get_mirrored_arrow_codes(0)
    _ = ch_a.get_mirrored_prev_tokens(0)
    rebuilt = roll_predict._rebuild_decoded_chart(ch_a, decoded_codes, exp.dataset)
    assert rebuilt.stems48_44k is stems_a
    assert rebuilt.disallow_sibling_stems48 is True
    assert rebuilt.chroma is chroma_a
    assert rebuilt.disallow_sibling_chroma is True
    assert rebuilt.s1_jump_probs is jump_p
    assert rebuilt.stage2a_posteriors is s2a_post
    assert rebuilt.hold_dur_targets is None
    assert rebuilt.roll_targets is None
    assert rebuilt._aux_cache == {}
    assert rebuilt._mirrored_codes_cache == {}
    assert rebuilt._mirrored_prev_cache == {}
    np.testing.assert_array_equal(rebuilt.get_mirrored_arrow_codes(0), decoded_codes)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        probs_a = roll_predict.predict_chart_roll_probs(
            [(mdl, exp)],
            [ch_a],
            [1.0],
            decoded_codes,
            device=torch.device("cpu"),
            precision="fp32",
        )
        probs_zero_stems = roll_predict.predict_chart_roll_probs(
            [(mdl, exp)],
            [_make_chart(stems_b, chroma_a)],
            [1.0],
            decoded_codes,
            device=torch.device("cpu"),
            precision="fp32",
        )
        probs_zero_chroma = roll_predict.predict_chart_roll_probs(
            [(mdl, exp)],
            [_make_chart(stems_a, chroma_b)],
            [1.0],
            decoded_codes,
            device=torch.device("cpu"),
            precision="fp32",
        )

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert probs_a is not None and probs_a.shape == (6, 4)
    assert probs_zero_stems is not None and probs_zero_chroma is not None
    assert bool(np.all(np.isfinite(probs_a)))
    # Non-zero stems48_44k and chroma must actively affect roll_head outputs.
    assert not np.allclose(probs_a, probs_zero_stems, atol=1e-6)
    assert not np.allclose(probs_a, probs_zero_chroma, atol=1e-6)

    # Length mismatch between decoded codes and chart timestamps raises ValueError.
    with pytest.raises(ValueError, match="codes length"):
        roll_predict.predict_chart_roll_probs(
            [(mdl, exp)],
            [ch_a],
            [1.0],
            decoded_codes[:3],
            device=torch.device("cpu"),
            precision="fp32",
        )
