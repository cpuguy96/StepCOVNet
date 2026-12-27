"""Beat-phase-synced 48-slot vocal-free accompaniment HPSS percussive features.

Extracts 4-channel ``(n_beats, 48, 4)`` ``float16`` ``*.accomp_hpss48.npy``
tensors from the HDemucs accompaniment sum (``drums + bass + other``, excluding
``vocals``) at ``sr=44100``, ``hop_length=128`` (~2.9 ms) using chunked
pure-PyTorch 2D median HPSS (``kernel_size=17``, ``margin=2.0``):

* ``ch 0`` (impulse): mid-band ``500-2500 Hz`` positive log-percussive flux.
* ``ch 1`` (impulse): high-band ``2500-12000 Hz`` positive log-percussive flux.
* ``ch 2`` (impulse): narrowband top-5 ``2500-12000 Hz`` positive log-percussive
  peak flux (isolates pitched percussive attacks such as glockenspiel/bells
  under sustained vocals and synth pads).
* ``ch 3`` (energy): high-band ``2500-12000 Hz`` song-normalized log-percussive
  energy.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.slot48 import spectral48, stems48

_LOGGER = logging.getLogger(__name__)

ACCOMP_HPSS48_SR = stems48.STEMS48_44K_SR
ACCOMP_HPSS48_HOP_LENGTH = stems48.STEMS48_44K_HOP_LENGTH
ACCOMP_HPSS48_N_FFT = stems48.STEMS48_44K_N_FFT_SHARP
ACCOMP_HPSS48_N_SLOTS = stems48.STEMS48_N_SLOTS
ACCOMP_HPSS48_FEATURE_DIM = 4
ACCOMP_HPSS48_CACHE_SUFFIX = ".accomp_hpss48.npy"
ACCOMP_HPSS48_IMPULSE_CHANNEL_INDICES: tuple[int, ...] = (0, 1, 2)
ACCOMP_HPSS48_MID_BAND_HZ: tuple[float, float] = (500.0, 2500.0)
ACCOMP_HPSS48_HI_BAND_HZ: tuple[float, float] = (2500.0, 12000.0)
ACCOMP_HPSS48_KERNEL_SIZE = 17
ACCOMP_HPSS48_MARGIN = 2.0
ACCOMP_HPSS48_TOP_K = 5
_HPSS_TIME_CHUNK_FRAMES = 4096
_HPSS_WIENER_EPS = 1e-12
_SILENCE_MAG_FLOOR = 1e-6
_ACTIVE_FRAME_RATIO = 0.05
_MEDIAN_SCALE_FLOOR = 1e-6


def _median_filter_1d_reflect(
    x: torch.Tensor,
    *,
    kernel_size: int,
    dim: int,
) -> torch.Tensor:
    """Apply an odd-length 1D median filter with reflect padding along ``dim``."""
    k = int(kernel_size)
    if k <= 1 or int(x.shape[dim]) <= 1:
        return x
    pad = k // 2
    axis = dim if dim >= 0 else x.ndim + dim
    length = int(x.shape[axis])
    # Reflect padding requires pad < length; fall back to replicate on tiny edges.
    pad_mode = "reflect" if pad < length else "replicate"
    if axis == 1:
        x_pad = nn_func.pad(x.unsqueeze(0), (pad, pad), mode=pad_mode).squeeze(0)
        return x_pad.unfold(1, k, 1).median(dim=-1).values
    x_t = x.transpose(0, 1)
    x_pad = nn_func.pad(x_t.unsqueeze(0), (pad, pad), mode=pad_mode).squeeze(0)
    return x_pad.unfold(1, k, 1).median(dim=-1).values.transpose(0, 1)


def _hpss_percussive_magnitude(
    mag: torch.Tensor,
    *,
    kernel_size: int = ACCOMP_HPSS48_KERNEL_SIZE,
    margin: float = ACCOMP_HPSS48_MARGIN,
    chunk_frames: int = _HPSS_TIME_CHUNK_FRAMES,
) -> torch.Tensor:
    """Extract percussive magnitude spectrogram via chunked 2D median Wiener HPSS."""
    n_bins, n_frames = int(mag.shape[0]), int(mag.shape[1])
    if n_bins == 0 or n_frames == 0:
        return torch.zeros_like(mag)
    k = int(kernel_size)
    halo = k // 2
    step = max(k, int(chunk_frames))
    margin_val = float(margin)
    out = torch.empty_like(mag)
    for start in range(0, n_frames, step):
        end = min(n_frames, start + step)
        ctx_lo = max(0, start - halo)
        ctx_hi = min(n_frames, end + halo)
        tile = mag[:, ctx_lo:ctx_hi]
        harm_tile = _median_filter_1d_reflect(tile, kernel_size=k, dim=1)
        perc_tile = _median_filter_1d_reflect(tile, kernel_size=k, dim=0)
        rel_lo = start - ctx_lo
        rel_hi = rel_lo + (end - start)
        h_slice = harm_tile[:, rel_lo:rel_hi]
        p_slice = perc_tile[:, rel_lo:rel_hi]
        p_sq = p_slice.square()
        h_sq = (margin_val * h_slice).square()
        mask_p = p_sq / (p_sq + h_sq + _HPSS_WIENER_EPS)
        out[:, start:end] = mag[:, start:end] * mask_p
    return out


def compute_accomp_hpss48_frame_features_from_stems(
    stems_44k: torch.Tensor,
    *,
    sr: int = ACCOMP_HPSS48_SR,
    hop_length: int = ACCOMP_HPSS48_HOP_LENGTH,
    n_fft: int = ACCOMP_HPSS48_N_FFT,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4-ch vocal-free accompaniment HPSS frame features from 4 stems.

    Args:
        stems_44k: Separated stems ``(4, N)`` in ``(drums, bass, other, vocals)``
            order at ``sr`` Hz.
        sr: Sample rate in Hz (default 44100).
        hop_length: STFT hop length in samples (default 128).
        n_fft: STFT FFT size (default 1024).

    Returns:
        Tuple ``(features, frame_times)`` with ``features`` shape
        ``(n_frames, 4)`` (float32) and ``frame_times`` shape ``(n_frames,)``
        (float64 seconds). Strictly ``0.0`` on silent audio.
    """
    if stems_44k.ndim != 2 or int(stems_44k.shape[0]) < 3:
        raise ValueError(
            f"stems_44k must have shape (4, N), got {tuple(stems_44k.shape)}"
        )
    accomp = stems_44k[:3].to(dtype=torch.float32).sum(dim=0)
    n_samples = int(accomp.shape[0])
    if n_samples == 0 or float(accomp.abs().max().item()) < _SILENCE_MAG_FLOOR:
        return (
            np.zeros((1, ACCOMP_HPSS48_FEATURE_DIM), dtype=np.float32),
            np.zeros(1, dtype=np.float64),
        )

    dev = accomp.device
    win = torch.hann_window(int(n_fft), device=dev, dtype=torch.float32)
    stft = torch.stft(
        accomp,
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        win_length=int(n_fft),
        window=win,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = stft.abs()
    del stft

    n_frames = int(mag.shape[1])
    frame_times = (np.arange(n_frames, dtype=np.float64) * float(hop_length)) / float(
        sr
    )
    if float(mag.max().item()) < _SILENCE_MAG_FLOOR:
        return (
            np.zeros((n_frames, ACCOMP_HPSS48_FEATURE_DIM), dtype=np.float32),
            frame_times,
        )

    freqs = torch.fft.rfftfreq(int(n_fft), d=1.0 / float(sr), device=dev)
    mid_mask = (freqs >= ACCOMP_HPSS48_MID_BAND_HZ[0]) & (
        freqs < ACCOMP_HPSS48_MID_BAND_HZ[1]
    )
    hi_mask = (freqs >= ACCOMP_HPSS48_HI_BAND_HZ[0]) & (
        freqs <= ACCOMP_HPSS48_HI_BAND_HZ[1]
    )
    used_bins = torch.nonzero(mid_mask | hi_mask, as_tuple=False).flatten()
    if int(used_bins.numel()) == 0:
        return (
            np.zeros((n_frames, ACCOMP_HPSS48_FEATURE_DIM), dtype=np.float32),
            frame_times,
        )
    halo = ACCOMP_HPSS48_KERNEL_SIZE // 2
    f_ctx_lo = max(0, int(used_bins[0].item()) - halo)
    f_ctx_hi = min(int(mag.shape[0]), int(used_bins[-1].item()) + 1 + halo)

    # Song-relative scale from full-band active frames keeps range mastering-invariant.
    frame_mean = mag.mean(dim=0)
    peak_frame = float(frame_mean.max().item())
    active = frame_mean >= (_ACTIVE_FRAME_RATIO * peak_frame)
    active_vals = frame_mean[active] if bool(active.any().item()) else frame_mean
    med_scale = max(float(active_vals.median().item()), _MEDIAN_SCALE_FLOOR)

    # Restrict 2D median HPSS to [f_ctx_lo, f_ctx_hi) for bit-exact outputs at ~2x speed.
    mag_p_band = _hpss_percussive_magnitude(mag[f_ctx_lo:f_ctx_hi])
    log_p = torch.log1p(torch.clamp(mag_p_band / med_scale, min=0.0))
    log_p_prev = torch.cat([log_p[:, :1], log_p[:, :-1]], dim=1)
    diff_p = torch.clamp(log_p - log_p_prev, min=0.0)

    mid_sub = mid_mask[f_ctx_lo:f_ctx_hi]
    hi_sub = hi_mask[f_ctx_lo:f_ctx_hi]
    mid_flux = diff_p[mid_sub].mean(dim=0)
    hi_diff = diff_p[hi_sub]
    hi_flux = hi_diff.mean(dim=0)
    top_k = min(int(ACCOMP_HPSS48_TOP_K), int(hi_diff.shape[0]))
    hi_top5_flux = torch.topk(hi_diff, k=top_k, dim=0).values.mean(dim=0)
    hi_log_energy = log_p[hi_sub].mean(dim=0)

    stacked = torch.stack([mid_flux, hi_flux, hi_top5_flux, hi_log_energy], dim=1)
    feats_np = stacked.detach().cpu().numpy().astype(np.float32, copy=False)
    feats_np = np.nan_to_num(feats_np, nan=0.0, posinf=0.0, neginf=0.0)
    return feats_np, frame_times


def extract_accomp_hpss48_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = ACCOMP_HPSS48_SR,
    hop_length: int = ACCOMP_HPSS48_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 4-ch accompaniment HPSS frame features, reusing cached HDemucs stems."""
    loaded = stems48.load_or_separate_four_stems(
        audio_path,
        sr=int(sr),
        y=y,
        y_sr=y_sr,
        device=device,
        batch_chunks=int(batch_chunks),
    )
    if loaded is None:
        return (
            np.zeros((1, ACCOMP_HPSS48_FEATURE_DIM), dtype=np.float32),
            np.zeros(1, dtype=np.float64),
        )
    _mix_44k_t, stems_44k, target_dev = loaded
    del _mix_44k_t
    fallback_to_cpu = False
    try:
        return compute_accomp_hpss48_frame_features_from_stems(
            stems_44k,
            sr=int(sr),
            hop_length=int(hop_length),
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if target_dev.type != "cuda" or not spectral48.is_cuda_oom_error(exc):
            raise
        fallback_to_cpu = True
    if fallback_to_cpu:
        _LOGGER.warning(
            "CUDA OOM during accomp_hpss48 extraction on %s; falling back to CPU",
            target_dev,
        )
        stems_cpu = stems_44k.detach().cpu()
        del stems_44k
        spectral48.clear_cuda_cache_for_device(target_dev)
        return compute_accomp_hpss48_frame_features_from_stems(
            stems_cpu,
            sr=int(sr),
            hop_length=int(hop_length),
        )
    raise AssertionError("unreachable")


def align_accomp_hpss48_features_to_beats(
    frame_features: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = ACCOMP_HPSS48_N_SLOTS,
) -> np.ndarray:
    """Align 4-ch accompaniment HPSS frame features to exact 48-slot beat timestamps."""
    return spectral48.align_spectral48_features_to_beats(
        frame_features,
        frame_times,
        beat_times,
        n_slots_per_beat=int(n_slots_per_beat),
        impulse_channels=ACCOMP_HPSS48_IMPULSE_CHANNEL_INDICES,
    )


def compute_beat_synced_accomp_hpss48_features(
    audio_path: str | os.PathLike[str],
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = ACCOMP_HPSS48_N_SLOTS,
    sr: int = ACCOMP_HPSS48_SR,
    hop_length: int = ACCOMP_HPSS48_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, 48, 4)`` float16 ``accomp_hpss48`` array."""
    feats, frame_times = extract_accomp_hpss48_frame_features(
        audio_path,
        sr=int(sr),
        hop_length=int(hop_length),
        y=y,
        y_sr=y_sr,
        device=device,
        batch_chunks=int(batch_chunks),
    )
    return align_accomp_hpss48_features_to_beats(
        feats,
        frame_times,
        beat_times,
        n_slots_per_beat=int(n_slots_per_beat),
    )


__all__ = [
    "ACCOMP_HPSS48_CACHE_SUFFIX",
    "ACCOMP_HPSS48_FEATURE_DIM",
    "ACCOMP_HPSS48_HI_BAND_HZ",
    "ACCOMP_HPSS48_HOP_LENGTH",
    "ACCOMP_HPSS48_IMPULSE_CHANNEL_INDICES",
    "ACCOMP_HPSS48_KERNEL_SIZE",
    "ACCOMP_HPSS48_MARGIN",
    "ACCOMP_HPSS48_MID_BAND_HZ",
    "ACCOMP_HPSS48_N_FFT",
    "ACCOMP_HPSS48_N_SLOTS",
    "ACCOMP_HPSS48_SR",
    "ACCOMP_HPSS48_TOP_K",
    "align_accomp_hpss48_features_to_beats",
    "compute_accomp_hpss48_frame_features_from_stems",
    "compute_beat_synced_accomp_hpss48_features",
    "extract_accomp_hpss48_frame_features",
]
