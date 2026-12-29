# Adapted from Beat This! (https://github.com/CPJKU/beat_this)
# Original work: Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria
# Licensed under the MIT License (full text in THIRD_PARTY_LICENSES.md).
# Modifications: Copyright 2026 Chimezie Iwuanyanwu (cpuguy96), Apache-2.0.
"""Self-contained pure-PyTorch inference implementation of Beat This! (ISMIR 2024).

Implements the Beat This! neural beat and downbeat tracker architecture,
log-mel spectrogram frontend, chunked sliding-window inference, and minimal
peak-picking postprocessor using only PyTorch, NumPy, and librosa (no external
``beat_this``, ``einops``, ``rotary-embedding-torch``, ``soxr``, or
``torchaudio`` dependencies).

Pretrained weights (e.g. ``final0.ckpt``) are downloaded on demand via
:func:`torch.hub.load_state_dict_from_url` and cached in the standard PyTorch
hub cache directory.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import inspect
import pathlib
import warnings
from typing import Any

import librosa
import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.beat_tracking.beat_this import layers as beat_this_layers
from stepcovnet.beat_tracking.beat_this import postproc as beat_this_postproc

CHECKPOINT_BASE_URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp"
DEFAULT_CHECKPOINT = "final0"

# Re-exported constants and building blocks for cohesive public API.
BEAT_THIS_SR = beat_this_postproc.BEAT_THIS_SR
BEAT_THIS_FPS = beat_this_postproc.BEAT_THIS_FPS
DEFAULT_CHUNK_SIZE = beat_this_postproc.DEFAULT_CHUNK_SIZE
DEFAULT_BORDER_SIZE = beat_this_postproc.DEFAULT_BORDER_SIZE

rotate_half = beat_this_layers.rotate_half
RotaryEmbedding = beat_this_layers.RotaryEmbedding
Permute = beat_this_layers.Permute
Unsqueeze = beat_this_layers.Unsqueeze
ConcatFreqChannels = beat_this_layers.ConcatFreqChannels
RMSNorm = beat_this_layers.RMSNorm
FeedForward = beat_this_layers.FeedForward
Attention = beat_this_layers.Attention
Transformer = beat_this_layers.Transformer
PartialFTTransformer = beat_this_layers.PartialFTTransformer
SumHead = beat_this_layers.SumHead
Head = beat_this_layers.Head

LogMelSpectrogram = beat_this_postproc.LogMelSpectrogram
zeropad_time = beat_this_postproc.zeropad_time
split_piece = beat_this_postproc.split_piece
aggregate_prediction = beat_this_postproc.aggregate_prediction
split_predict_aggregate = beat_this_postproc.split_predict_aggregate
deduplicate_peaks = beat_this_postproc.deduplicate_peaks
refine_peak_frames_parabolic = beat_this_postproc.refine_peak_frames_parabolic
postprocess_minimal = beat_this_postproc.postprocess_minimal

# Non-__all__ compatibility aliases for legacy private symbols.
_rotate_half = rotate_half
_RotaryEmbedding = RotaryEmbedding
_Permute = Permute
_Unsqueeze = Unsqueeze
_ConcatFreqChannels = ConcatFreqChannels
_zeropad_time = zeropad_time
_refine_peak_frames_parabolic = refine_peak_frames_parabolic


class BeatThis(nn.Module):
    """Beat This! neural beat and downbeat tracker (Foscarin et al., 2024)."""

    def __init__(
        self,
        spect_dim: int = 128,
        transformer_dim: int = 512,
        ff_mult: int = 4,
        n_layers: int = 6,
        head_dim: int = 32,
        stem_dim: int = 32,
        dropout: dict[str, float] | None = None,
        sum_head: bool = True,
        partial_transformers: bool = True,
    ) -> None:
        super().__init__()
        dropout_cfg = (
            {"frontend": 0.1, "transformer": 0.2} if dropout is None else dict(dropout)
        )
        if transformer_dim % head_dim != 0:
            raise ValueError(
                f"transformer_dim ({transformer_dim}) must be divisible by "
                f"head_dim ({head_dim})"
            )
        rotary_embed = RotaryEmbedding(head_dim)

        stem = self.make_stem(spect_dim, stem_dim)
        freq_dim = spect_dim // 4

        frontend_blocks_list: list[nn.Module] = []
        dim = stem_dim
        for _ in range(3):
            frontend_blocks_list.append(
                self.make_frontend_block(
                    dim,
                    dim * 2,
                    partial_transformers=partial_transformers,
                    head_dim=head_dim,
                    rotary_embed=rotary_embed,
                    dropout=float(dropout_cfg.get("frontend", 0.1)),
                )
            )
            dim *= 2
            freq_dim //= 2
        frontend_blocks = nn.Sequential(*frontend_blocks_list)
        concat = ConcatFreqChannels()
        linear = nn.Linear(dim * freq_dim, transformer_dim)
        self.frontend = nn.Sequential(
            collections.OrderedDict(
                stem=stem,
                blocks=frontend_blocks,
                concat=concat,
                linear=linear,
            )
        )

        tf_dropout = float(dropout_cfg.get("transformer", 0.2))
        self.transformer_blocks = Transformer(
            dim=transformer_dim,
            depth=n_layers,
            heads=transformer_dim // head_dim,
            attn_dropout=tf_dropout,
            ff_dropout=tf_dropout,
            rotary_embed=rotary_embed,
            ff_mult=ff_mult,
            dim_head=head_dim,
            norm_output=True,
        )
        self.task_heads: nn.Module = (
            SumHead(transformer_dim) if sum_head else Head(transformer_dim)
        )

    @staticmethod
    def make_stem(spect_dim: int, stem_dim: int) -> nn.Sequential:
        """Construct the spectrogram stem (BatchNorm1d + stride-4 Conv2d)."""
        return nn.Sequential(
            collections.OrderedDict(
                rearrange_tf=Permute(0, 2, 1),
                bn1d=nn.BatchNorm1d(spect_dim),
                add_channel=Unsqueeze(1),
                conv2d=nn.Conv2d(
                    in_channels=1,
                    out_channels=stem_dim,
                    kernel_size=(4, 3),
                    stride=(4, 1),
                    padding=(0, 1),
                    bias=False,
                ),
                bn2d=nn.BatchNorm2d(stem_dim),
                activation=nn.GELU(),
            )
        )

    @staticmethod
    def make_frontend_block(
        in_dim: int,
        out_dim: int,
        partial_transformers: bool = True,
        head_dim: int | None = 32,
        rotary_embed: RotaryEmbedding | None = None,
        dropout: float = 0.1,
    ) -> nn.Sequential:
        """Construct one frontend partial-transformer + stride-2 conv block."""
        if partial_transformers and (head_dim is None or rotary_embed is None):
            raise ValueError(
                "Must specify head_dim and rotary_embed when partial_transformers=True"
            )
        partial_mod: nn.Module = (
            PartialFTTransformer(
                dim=in_dim,
                dim_head=int(head_dim),  # type: ignore[arg-type]
                n_head=in_dim // int(head_dim),  # type: ignore[arg-type]
                rotary_embed=rotary_embed,  # type: ignore[arg-type]
                dropout=dropout,
            )
            if partial_transformers
            else nn.Identity()
        )
        return nn.Sequential(
            collections.OrderedDict(
                partial=partial_mod,
                conv2d=nn.Conv2d(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    kernel_size=(2, 3),
                    stride=(2, 1),
                    padding=(0, 1),
                    bias=False,
                ),
                norm=nn.BatchNorm2d(out_dim),
                activation=nn.GELU(),
            )
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the full Beat This! model on a batch of log-mel spectrograms."""
        x = self.frontend(x)
        x = self.transformer_blocks(x)
        return self.task_heads(x)


class BeatThisCheckpointError(RuntimeError, ValueError):
    """Raised when a Beat This! checkpoint cannot be loaded or downloaded."""


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip Lightning ``model.`` and ``torch.compile`` ``_orig_mod.`` prefixes."""
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key.replace("model.", "").replace("_orig_mod.", "")
        cleaned[new_key] = value
    return cleaned


_clean_state_dict = clean_state_dict


def load_checkpoint(
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a Beat This! checkpoint from a local path, URL, or CPJKU shortname."""
    local_path = pathlib.Path(checkpoint_path)
    if local_path.is_file():
        try:
            return torch.load(local_path, map_location=device, weights_only=True)
        except Exception as exc:
            raise BeatThisCheckpointError(
                f"Could not load local Beat This! checkpoint {checkpoint_path!r}"
            ) from exc

    if checkpoint_path.startswith(("https://", "http://")):
        url = checkpoint_path
        file_name = None
    else:
        url = f"{CHECKPOINT_BASE_URL}/{checkpoint_path}.ckpt"
        file_name = f"beat_this-{checkpoint_path}.ckpt"

    try:
        return torch.hub.load_state_dict_from_url(
            url,
            file_name=file_name,
            map_location=device,
            weights_only=True,
        )
    except Exception as exc:
        raise BeatThisCheckpointError(
            f"Could not load Beat This! checkpoint {checkpoint_path!r} from {url}"
        ) from exc


@functools.lru_cache(maxsize=4)
def load_cached_bundle(
    checkpoint_path: str,
    device_str: str,
) -> tuple[BeatThis, LogMelSpectrogram]:
    """Load and cache a ``(BeatThis, LogMelSpectrogram)`` pair on ``device_str``."""
    target = torch.device(device_str)
    checkpoint = load_checkpoint(checkpoint_path, device=target)
    raw_hparams = checkpoint.get("hyper_parameters", {})
    valid_params = set(inspect.signature(BeatThis).parameters)
    hparams = {k: v for k, v in raw_hparams.items() if k in valid_params}
    model = BeatThis(**hparams)
    state_dict = clean_state_dict(checkpoint["state_dict"])
    model.load_state_dict(state_dict, strict=True)
    model = model.to(target).eval()
    spect = LogMelSpectrogram().to(target).eval()
    return model, spect


_ORIG_LOAD_CACHED_BUNDLE = load_cached_bundle
_load_cached_bundle = load_cached_bundle


def clear_cached_bundles() -> None:
    """Evict cached Beat This! models from GPU/CPU memory."""
    load_cached_bundle.cache_clear()


def _resolve_bundle_loader() -> Any:
    """Honor monkeypatches on either ``load_cached_bundle`` or ``_load_cached_bundle``."""
    if load_cached_bundle is not _ORIG_LOAD_CACHED_BUNDLE:
        return load_cached_bundle
    if _load_cached_bundle is not _ORIG_LOAD_CACHED_BUNDLE:
        return _load_cached_bundle
    return load_cached_bundle


def load_beat_this_model(
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
) -> BeatThis:
    """Load a pretrained :class:`BeatThis` model in eval mode."""
    model, _ = _resolve_bundle_loader()(str(checkpoint_path), str(torch.device(device)))
    return model


def predict_logits_from_waveform(
    waveform: np.ndarray,
    sr: int,
    *,
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
    float16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Beat This! chunked inference on an audio waveform and return 50 Hz logits."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")
    if int(sr) != BEAT_THIS_SR:
        arr = librosa.resample(arr, orig_sr=int(sr), target_sr=BEAT_THIS_SR)

    target = torch.device(device)
    model, spect_fn = _resolve_bundle_loader()(str(checkpoint_path), str(target))
    wav_tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(
        target
    )

    with torch.inference_mode():
        spect = spect_fn(wav_tensor)
        use_autocast = bool(float16) and (
            not hasattr(torch.amp, "is_autocast_available")
            or torch.amp.is_autocast_available(target.type)
        )
        ctx: contextlib.AbstractContextManager[Any] = (
            torch.autocast(device_type=target.type, enabled=True)
            if use_autocast
            else contextlib.nullcontext()
        )
        with ctx:
            beat_logits, downbeat_logits = split_predict_aggregate(
                spect,
                model,
                chunk_size=DEFAULT_CHUNK_SIZE,
                border_size=DEFAULT_BORDER_SIZE,
                overlap_mode="keep_first",
            )
        if use_autocast:
            logits_finite = bool(
                (
                    torch.isfinite(beat_logits).all()
                    & torch.isfinite(downbeat_logits).all()
                ).item()
            )
            if not logits_finite and bool(torch.isfinite(spect).all().item()):
                warnings.warn(
                    "Beat This! autocast inference produced non-finite logits; "
                    "retrying in float32.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                with torch.autocast(device_type=target.type, enabled=False):
                    beat_logits, downbeat_logits = split_predict_aggregate(
                        spect,
                        model,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                        border_size=DEFAULT_BORDER_SIZE,
                        overlap_mode="keep_first",
                    )
        return beat_logits, downbeat_logits


_predict_logits_from_waveform = predict_logits_from_waveform


def predict_beats_from_waveform(
    waveform: np.ndarray,
    sr: int,
    *,
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
    float16: bool = False,
    sub_frame: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict beat and downbeat timestamps from an in-memory audio waveform."""
    beat_logits, downbeat_logits = predict_logits_from_waveform(
        waveform,
        sr,
        checkpoint_path=checkpoint_path,
        device=device,
        float16=float16,
    )
    return postprocess_minimal(
        beat_logits, downbeat_logits, fps=BEAT_THIS_FPS, sub_frame=sub_frame
    )


def predict_frame_activations_from_waveform(
    waveform: np.ndarray,
    sr: int,
    *,
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
    float16: bool = False,
) -> np.ndarray:
    """Predict 50 Hz ``[beat_prob, downbeat_prob]`` frame activations from waveform."""
    beat_logits, downbeat_logits = predict_logits_from_waveform(
        waveform,
        sr,
        checkpoint_path=checkpoint_path,
        device=device,
        float16=float16,
    )
    probs = torch.sigmoid(
        torch.stack([beat_logits.float(), downbeat_logits.float()], dim=-1)
    )
    return probs.detach().cpu().numpy().astype(np.float32)


def predict_frame_activations_from_audio(
    audio_path: str,
    *,
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
    float16: bool = False,
) -> np.ndarray:
    """Load an audio file and predict 50 Hz ``[beat_prob, downbeat_prob]`` activations."""
    waveform, sr = runtime.load_mono_audio_cached(
        audio_path, sr=BEAT_THIS_SR, load_fn=librosa.load
    )
    return predict_frame_activations_from_waveform(
        waveform,
        int(sr),
        checkpoint_path=checkpoint_path,
        device=device,
        float16=float16,
    )


def predict_beats_from_audio(
    audio_path: str,
    *,
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
    float16: bool = False,
    sub_frame: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load an audio file and predict beat and downbeat timestamps in seconds."""
    waveform, sr = runtime.load_mono_audio_cached(
        audio_path, sr=BEAT_THIS_SR, load_fn=librosa.load
    )
    return predict_beats_from_waveform(
        waveform,
        int(sr),
        checkpoint_path=checkpoint_path,
        device=device,
        float16=float16,
        sub_frame=sub_frame,
    )


__all__ = [
    "Attention",
    "BEAT_THIS_FPS",
    "BEAT_THIS_SR",
    "BeatThis",
    "BeatThisCheckpointError",
    "CHECKPOINT_BASE_URL",
    "ConcatFreqChannels",
    "DEFAULT_BORDER_SIZE",
    "DEFAULT_CHECKPOINT",
    "DEFAULT_CHUNK_SIZE",
    "FeedForward",
    "Head",
    "LogMelSpectrogram",
    "PartialFTTransformer",
    "Permute",
    "RMSNorm",
    "RotaryEmbedding",
    "SumHead",
    "Transformer",
    "Unsqueeze",
    "aggregate_prediction",
    "clean_state_dict",
    "clear_cached_bundles",
    "deduplicate_peaks",
    "load_beat_this_model",
    "load_cached_bundle",
    "load_checkpoint",
    "postprocess_minimal",
    "predict_beats_from_audio",
    "predict_beats_from_waveform",
    "predict_frame_activations_from_audio",
    "predict_frame_activations_from_waveform",
    "predict_logits_from_waveform",
    "refine_peak_frames_parabolic",
    "rotate_half",
    "split_piece",
    "split_predict_aggregate",
    "zeropad_time",
]
