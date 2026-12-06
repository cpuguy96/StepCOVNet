"""Shared model/chart builders and parity helpers for free-run cache E2E tests."""

from __future__ import annotations

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    models,
)

_ALL_SEVEN_FAMILIES = (
    constants.MODEL_TYPE_DDC,
    constants.MODEL_TYPE_DDCL,
    constants.MODEL_TYPE_K4_DDCL,
    constants.MODEL_TYPE_ITGPT,
    constants.MODEL_TYPE_K4_ITGPT,
    constants.MODEL_TYPE_GLA,
    constants.MODEL_TYPE_K4_GLA,
)

_EXACT_AUTO_MATCH_FAMILIES = (
    constants.MODEL_TYPE_DDC,
    constants.MODEL_TYPE_ITGPT,
    constants.MODEL_TYPE_K4_ITGPT,
    constants.MODEL_TYPE_GLA,
    constants.MODEL_TYPE_K4_GLA,
)

_K4_EQUIVARIANT_FAMILIES = frozenset(
    {
        constants.MODEL_TYPE_K4_DDCL,
        constants.MODEL_TYPE_K4_ITGPT,
        constants.MODEL_TYPE_K4_GLA,
    }
)


def _assert_freerun_parity(
    actual: np.ndarray,
    desired: np.ndarray,
    *,
    model_type: str,
    err_msg: str,
) -> None:
    if model_type in _K4_EQUIVARIANT_FAMILIES and any(
        np.array_equal(actual, constants.MIRROR_TABLES[m, desired])
        for m in constants.MIRROR_MODES
    ):
        return
    np.testing.assert_array_equal(actual, desired, err_msg=err_msg)


_SHORT_TEST_SEEDS = {
    constants.MODEL_TYPE_DDC: 200,
    constants.MODEL_TYPE_DDCL: 201,
    constants.MODEL_TYPE_K4_DDCL: 202,
    constants.MODEL_TYPE_ITGPT: 203,
    constants.MODEL_TYPE_K4_ITGPT: 204,
    constants.MODEL_TYPE_GLA: 205,
    # Seed 220 avoids step-0 K4 mirror logit ties (< 5e-7) so argmax is unique.
    constants.MODEL_TYPE_K4_GLA: 220,
}

_LONG_TEST_SEEDS = {
    constants.MODEL_TYPE_DDC: 400,
    constants.MODEL_TYPE_DDCL: 401,
    # Deterministic seeds avoiding step-0 K4 mirror logit/argsort ties across batch sizes.
    constants.MODEL_TYPE_K4_DDCL: 408,
    constants.MODEL_TYPE_ITGPT: 403,
    constants.MODEL_TYPE_K4_ITGPT: 400,
    constants.MODEL_TYPE_GLA: 405,
    constants.MODEL_TYPE_K4_GLA: 402,
}


def _make_ds_cfg(context_len: int) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=2,
        context_len=context_len,
        ddcl_audio_steps=4,
        ddcl_target_steps=4,
        mirror_augment=True,
        mirror_modes=(0,),
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_density_input=True,
        use_difficulty_input=True,
        use_mert_accent_input=True,
        use_motif_input=True,
        motif_version=3,
        use_motif_v3_prev_cont=True,
        use_motif_v3_rhythm_context=True,
        use_future_rhythm_lookahead=True,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
    )


def _make_model_cfg(model_type: str) -> config.SelectionModelConfig:
    if model_type == constants.MODEL_TYPE_DDC:
        return config.SelectionModelConfig(
            model_type=model_type,
            mert_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=32,
            dropout_rate=0.0,
            audio_dropout=0.0,
            lstm_units=32,
            lstm_layers=1,
            use_ddc_step_mert=True,
            ddc_step_mert_dim=16,
        )
    if model_type in constants.DDCL_MODEL_TYPES:
        return config.SelectionModelConfig(
            model_type=model_type,
            mert_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=32,
            dropout_rate=0.0,
            audio_dropout=0.0,
            lstm_units=32,
            lstm_layers=1,
            use_ddcl_future_rhythm=True,
            ddcl_attn_layers=2 if model_type == constants.MODEL_TYPE_K4_DDCL else 0,
            ddcl_attn_heads=2,
            use_k4_equivariant_head=(model_type == constants.MODEL_TYPE_K4_DDCL),
        )
    return config.SelectionModelConfig(
        model_type=model_type,
        mert_dim=16,
        use_motif_v3_attention=True,
        use_motif_v3_pointer_copy=True,
        use_biaudio_encoder=True,
        biaudio_layers=1,
        use_causal_song_memory=True,
        causal_song_memory_dim=32,
        dropout_rate=0.0,
        audio_dropout=0.0,
        d_model=64,
        n_heads=4,
        n_audio_layers=1,
        n_layers=3,
        gla_chunk_size=4,
        gla_local_window=4,
        gla_local_every=3,
        k4_gla_cross_every=1 if model_type == constants.MODEL_TYPE_K4_GLA else 0,
        n_pre_cross_layers=2,
        n_cross_layers=1,
        n_post_cross_layers=1,
        use_rvq=False,
        use_aligned_audio_fusion=True,
        use_factored_step_input=True,
        use_itgpt_aux_head_skip=True,
        itgpt_aux_head_skip_dim=32,
        use_mert_attack_sustain=True,
        use_abs_pos=False,
        prophetnet_horizons=1,
        use_k4_equivariant_head=(model_type != constants.MODEL_TYPE_GLA),
    )


def _make_synthetic_chart(
    n_steps: int, *, seed: int, song_key: str
) -> datasets.SelectionChart:
    rng = np.random.default_rng(seed)
    times_sec = (np.arange(n_steps, dtype=np.float32) + 1.0) * 0.25
    beats = (np.arange(n_steps, dtype=np.float32) + 1.0) * 0.5
    arrow_codes = rng.integers(
        0, constants.N_ARROW_CLASSES, size=n_steps, dtype=np.int64
    )
    delta_prev = np.full(n_steps, 0.5, dtype=np.float32)
    delta_next = np.full(n_steps, 0.5, dtype=np.float32)
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    hold_states = np.zeros((n_steps, 4), dtype=np.float32)
    n_frames = max(64, int(np.ceil(float(times_sec[-1]) * 75.0)) + 16)
    song_mert = rng.standard_normal((n_frames, 16)).astype(np.float32)
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=times_sec,
        beats=beats,
        arrow_codes=arrow_codes,
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        hold_states=hold_states,
        audio_path="",
        _song_audio_loader=lambda frames=song_mert: frames,
    )


def _build_model_and_exp(
    model_type: str, context_len: int, *, seed: int
) -> tuple[torch.nn.Module, config.SelectionExperimentConfig]:
    torch.manual_seed(seed)
    ds_cfg = _make_ds_cfg(context_len=context_len)
    mc = _make_model_cfg(model_type)
    exp = config.SelectionExperimentConfig(
        dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
    )
    model = models.build_selection_model(exp).eval()
    return model, exp
