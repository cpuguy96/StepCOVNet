"""Shared model kwargs and synthetic input helpers for ITGPT arch family tests."""

from __future__ import annotations

import torch

from stepcovnet.stage1 import audio_context, constants
from stepcovnet.stage1.models import families as arch_families


def _forbid_tensor_item(self_t: torch.Tensor) -> float:
    """Fail if Dynamo tracing or forward execution calls ``Tensor.item()``."""
    del self_t
    raise AssertionError("unexpected Tensor.item()")


def _small_model_kwargs(arch: str, **overrides: object) -> dict[str, object]:
    base: dict[str, object]
    if arch == arch_families.ARCH_SUBBEAT_UNET_BIGRU:
        base = {
            "d_sub24": 16,
            "d_sub6": 24,
            "d_beat": 32,
            "gru_layers": 2,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "cond_dim": 8,
            "feature_dim": 16,
        }
    elif arch in (arch_families.ARCH_UNET_BIGLA, arch_families.ARCH_UNET_DELTANET):
        base = {
            "d_sub24": 16,
            "d_sub6": 24,
            "d_beat": 32,
            "n_heads": 4,
            "n_layers": 3,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "drop_path_rate": 0.1,
            "cond_dim": 8,
            "conformer_interval": 3,
            "gla_chunk_size": 8,
            "feature_dim": 16,
        }
    elif arch == arch_families.ARCH_ITGPT_V2:
        base = {
            "d_model": 32,
            "n_heads": 4,
            "n_enc_layers": 2,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "drop_path_rate": 0.1,
            "cond_dim": 8,
            "d_skip": 8,
            "max_beats": 128,
            "feature_dim": 16,
        }
    else:
        base = {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 3,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "drop_path_rate": 0.1,
            "cond_dim": 8,
            "d_skip": 8,
            "feature_dim": 16,
        }
        if arch in (
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_DELTANET_CONFORMER,
        ):
            base["gla_chunk_size"] = 8
    base.update(overrides)
    return base


def _make_inputs(
    batch_size: int = 1,
    n_beats: int = 32,
    feature_dim: int = 16,
    *,
    n_mert_layers: int = 1,
    audio_feature_type: str = "mert",
    seed: int = 0,
    include_beat_act: bool = False,
    beat_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    if audio_feature_type == "logmel":
        audio = torch.randn(
            batch_size,
            n_beats,
            constants.N_FRAMES_PER_BEAT,
            constants.N_MELS,
            constants.N_CHANNELS,
            generator=gen,
        )
    elif n_mert_layers > 1:
        audio = torch.randn(
            batch_size,
            n_beats,
            constants.CNN_FRAMES_OUT,
            n_mert_layers,
            feature_dim,
            generator=gen,
        )
    else:
        audio = torch.randn(
            batch_size, n_beats, constants.CNN_FRAMES_OUT, feature_dim, generator=gen
        )
    out: dict[str, torch.Tensor] = {
        "audio": audio,
        "bpm": torch.full((batch_size, 1), 145.0, dtype=torch.float32),
        "difficulty": torch.full((batch_size, 1), 9.0, dtype=torch.float32),
    }
    if include_beat_act:
        out["beat_act"] = torch.rand(
            batch_size, n_beats, constants.CNN_FRAMES_OUT, 2, generator=gen
        )
    if beat_mask is not None:
        out["song_progress"] = audio_context.masked_song_progress(beat_mask)
    return out
