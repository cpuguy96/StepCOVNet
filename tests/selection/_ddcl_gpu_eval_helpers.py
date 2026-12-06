"""Shared chart, experiment, and dispatch capture helpers for DDCL GPU eval tests."""

from __future__ import annotations

from unittest import mock

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
)


def _make_chart(
    song_key: str,
    n_steps: int,
    seed: int,
    *,
    song_audio: np.ndarray | None = None,
    difficulty: str = "hard",
) -> datasets.SelectionChart:
    """Create a synthetic SelectionChart with causal states & optional audio."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0.2, 0.2 * n_steps, n_steps, dtype=np.float64)
    beats = times * 2.0
    taps = np.array([1, 4, 16, 64, 5, 17], dtype=np.int64)
    codes = rng.choice(taps, size=n_steps).astype(np.int64)
    dp = np.full((n_steps,), 0.5, dtype=np.float32)
    dp[0] = 0.0
    dn = np.full((n_steps,), 0.5, dtype=np.float32)
    dn[-1] = 0.0
    bp = np.mod(beats, 1.0).astype(np.float32)
    hs = hold_state.compute_causal_hold_states(codes)
    pr = hold_state.compute_causal_panel_recency(codes, beats)
    fs = hold_state.compute_causal_foot_stance(codes, beats, times)
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=8,
        bpm=120.0,
        density=2.5,
        times_sec=times,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=dp,
        delta_beat_next=dn,
        beat_phase=bp,
        hold_states=hs,
        audio_path="",
        panel_recency=pr,
        foot_stance=fs,
        _song_audio_loader=(
            (lambda a=song_audio: a) if song_audio is not None else None
        ),
    )


def _make_ddcl_exp(
    *,
    model_type: str = constants.MODEL_TYPE_DDCL,
    audio_feature_type: str = constants.AUDIO_TYPE_MERT,
    audio_radius: int = 3,
    context_len: int = 8,
    ddcl_audio_steps: int = 4,
    mert_dim: int = 16,
    use_cnn_audio: bool = False,
    use_future_rhythm: bool = True,
    use_biaudio: bool = True,
    use_motif_v3: bool = True,
    use_causal_song_memory: bool = True,
    ddcl_attn_layers: int = 0,
    ddcl_attn_heads: int = 8,
) -> config.SelectionExperimentConfig:
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=audio_feature_type,
        audio_radius=audio_radius,
        context_len=context_len,
        ddcl_audio_steps=ddcl_audio_steps,
        ddcl_target_steps=1,
        mirror_augment=True,
        mirror_modes=(0,),
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_density_input=True,
        use_difficulty_input=True,
        use_mert_accent_input=(audio_feature_type == constants.AUDIO_TYPE_MERT),
        use_motif_input=use_motif_v3,
        motif_version=3 if use_motif_v3 else 1,
        use_motif_v3_prev_cont=use_motif_v3,
        use_motif_v3_rhythm_context=use_motif_v3,
        use_future_rhythm_lookahead=use_future_rhythm,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
    )
    lstm_units = 128 if model_type == constants.MODEL_TYPE_K4_DDCL else 32
    fc_dims = (64, 32) if model_type == constants.MODEL_TYPE_K4_DDCL else (32, 16)
    mc = config.SelectionModelConfig(
        model_type=model_type,
        lstm_units=lstm_units,
        lstm_layers=2,
        lstm_dropout=0.0,
        fc_dims=fc_dims,
        fc_dropout=0.0,
        use_cnn_audio=use_cnn_audio,
        use_ddcl_future_rhythm=use_future_rhythm,
        use_ddcl_target_aux_skip=True,
        ddcl_target_aux_skip_dim=8,
        mert_dim=mert_dim,
        ddcl_mert_hidden_dim=16,
        use_biaudio_encoder=use_biaudio,
        biaudio_layers=1,
        use_motif_v3_attention=use_motif_v3,
        use_motif_v3_pointer_copy=use_motif_v3,
        motif_v3_dim=16,
        use_causal_song_memory=use_causal_song_memory,
        causal_song_memory_dim=16,
        ddcl_attn_layers=ddcl_attn_layers,
        ddcl_attn_heads=ddcl_attn_heads,
        dropout_rate=0.0,
    )
    return config.SelectionExperimentConfig(
        dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
    )


def _run_dispatch_with_capture(
    model: torch.nn.Module,
    charts: list[datasets.SelectionChart],
    exp: config.SelectionExperimentConfig,
    *,
    use_unfold: bool,
    k4_tta: bool,
    audio_corruption: str = constants.GROUNDING_NONE,
    ddcl_batch_size: int = 16,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, list[torch.Tensor]]]:
    """Run _dispatch_ddcl_charts_flattened while capturing input mini-batches."""
    final_out: list[np.ndarray | None] = [None] * len(charts)
    m0_out: list[np.ndarray | None] = [None] * len(charts)
    captured: dict[str, list[torch.Tensor]] = {}
    orig_eval_batch = evaluation._eval_ddcl_device_batch

    def _wrapped_eval_batch(
        eval_m: torch.nn.Module,
        prev_t: torch.Tensor,
        aux_t: torch.Tensor,
        kwargs: dict[str, object],
        dev: torch.device,
        eval_amp: torch.dtype | None,
    ) -> np.ndarray:
        captured.setdefault("prev_tokens", []).append(prev_t.detach().cpu().clone())
        captured.setdefault("aux", []).append(aux_t.detach().cpu().clone())
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                captured.setdefault(k, []).append(v.detach().cpu().clone())
        return orig_eval_batch(eval_m, prev_t, aux_t, kwargs, dev, eval_amp)

    def _on_chart(
        c_idx: int,
        _ch: datasets.SelectionChart,
        final_lg: np.ndarray,
        m0_lg: np.ndarray,
    ) -> None:
        final_out[c_idx] = final_lg
        m0_out[c_idx] = m0_lg

    non_empty = [(i, ch) for i, ch in enumerate(charts) if ch.n_steps > 0]
    with mock.patch.object(
        evaluation, "_eval_ddcl_device_batch", side_effect=_wrapped_eval_batch
    ):
        evaluation._dispatch_ddcl_charts_flattened(
            model,
            non_empty,
            exp,
            device=torch.device("cpu"),
            audio_corruption=audio_corruption,
            seed=42,
            k4_tta=k4_tta,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=True,
            eval_amp=None,
            use_tpu=False,
            ddcl_batch_size=ddcl_batch_size,
            on_chart_logits=_on_chart,
            _use_unfold_path=use_unfold,
        )
    return (
        [a for a in final_out if a is not None],
        [a for a in m0_out if a is not None],
        captured,
    )
