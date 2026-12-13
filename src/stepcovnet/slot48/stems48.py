"""Beat-phase-synced 48-slot 4-stem (HDemucs) onset, sustain, and decay features.

Extracts 24-channel ``(n_beats, 48, 24)`` ``float16`` ``*.stems48.npy``
tensors from ``torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS`` separated stems
(``drums``, ``bass``, ``other``, ``vocals``) at ``sr=22050``, ``hop_length=64``
(~2.9 ms).
"""

from __future__ import annotations

import math
import os
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as nn_func

from stepcovnet.slot48 import spectral48

STEMS48_SR = 22050
STEMS48_SEP_SR = 44100
STEMS48_HOP_LENGTH = 64
STEMS48_N_FFT_SHARP = 512
STEMS48_N_FFT_HARM = 2048
STEMS48_N_MELS = 8
STEMS48_N_SLOTS = 48
STEMS48_N_STEMS = 4
STEMS48_CHANNELS_PER_STEM = 6
STEMS48_FEATURE_DIM = STEMS48_N_STEMS * STEMS48_CHANNELS_PER_STEM
STEMS48_CACHE_SUFFIX = ".stems48.npy"
STEMS48_NAMES = ("drums", "bass", "other", "vocals")
_IMPULSE_CHANNEL_INDICES = tuple(
    s * STEMS48_CHANNELS_PER_STEM + ch
    for s in range(STEMS48_N_STEMS)
    for ch in (1, 2, 3, 4)
)

_HDEMUCS_CACHE: dict[str, torch.nn.Module] = {}
_TORCHAUDIO_MAX_RESAMPLE_RATIO = 512


def _optional_torchaudio() -> Any | None:
    """Import optional ``torchaudio`` lazily so CI environments without it stay green."""
    try:
        import torchaudio  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    except ImportError:
        return None
    return torchaudio


def _resample_tensor(wav_t: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """Resample ``(..., N)`` waveform tensor via torchaudio or librosa fallback."""
    src_sr = int(orig_sr)
    dst_sr = int(target_sr)
    if src_sr == dst_sr or int(wav_t.shape[-1]) == 0:
        return wav_t
    ta = _optional_torchaudio()
    # Coprime / high-ratio sample rates (e.g., 44099 -> 44100 Hz, gcd=1) make
    # torchaudio.functional.resample allocate a huge polyphase filterbank (>12 GiB).
    max_ratio = max(src_sr, dst_sr) // math.gcd(src_sr, dst_sr)
    if ta is not None and max_ratio <= _TORCHAUDIO_MAX_RESAMPLE_RATIO:
        return ta.functional.resample(wav_t, src_sr, dst_sr)
    arr = wav_t.detach().cpu().numpy().astype(np.float32, copy=False)
    res = librosa.resample(arr, orig_sr=src_sr, target_sr=dst_sr, axis=-1)
    return torch.from_numpy(np.ascontiguousarray(res, dtype=np.float32)).to(
        device=wav_t.device, dtype=wav_t.dtype
    )


def _load_hdemucs(device: torch.device) -> torch.nn.Module:
    """Return cached ``HDEMUCS_HIGH_MUSDB_PLUS`` model on ``device``."""
    key = str(device)
    model = _HDEMUCS_CACHE.get(key)
    if model is None:
        ta = _optional_torchaudio()
        if ta is None:
            raise ImportError(
                "torchaudio is required for HDemucs 4-stem separation; "
                "install torchaudio to extract or infer stems48 features."
            )
        bundle = ta.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
        model = bundle.get_model().to(device=device).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        _HDEMUCS_CACHE[key] = model
    return model


def _load_stereo_44k(audio_path: str | os.PathLike[str]) -> np.ndarray:
    """Load audio file as ``(2, N)`` float32 waveform at 44.1 kHz."""
    path_str = os.fspath(audio_path)
    try:
        data, loaded_sr = sf.read(path_str, dtype="float32", always_2d=True)
        stereo = data.T  # (C, N)
        src_sr = int(loaded_sr)
    except (OSError, RuntimeError, ValueError):
        y_arr, loaded_sr = librosa.load(path_str, sr=STEMS48_SEP_SR, mono=False)
        stereo = np.asarray(y_arr, dtype=np.float32)
        if stereo.ndim == 1:
            stereo = stereo[None, :]
        src_sr = int(loaded_sr)
    if stereo.shape[0] == 1:
        stereo = np.repeat(stereo, 2, axis=0)
    elif stereo.shape[0] > 2:
        stereo = stereo[:2]
    if src_sr != STEMS48_SEP_SR and stereo.shape[1] > 0:
        wav_t = torch.from_numpy(np.ascontiguousarray(stereo))
        wav_t = _resample_tensor(wav_t, src_sr, STEMS48_SEP_SR)
        stereo = wav_t.numpy()
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _to_stereo_44k(y: np.ndarray, sr: int) -> np.ndarray:
    """Normalize arbitrary mono/stereo waveform ``y`` at ``sr`` to ``(2, N_44k)``."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2:
        if arr.shape[0] not in (1, 2) and arr.shape[1] in (1, 2):
            arr = arr.T
        if arr.shape[0] == 1:
            arr = np.repeat(arr, 2, axis=0)
        elif arr.shape[0] > 2:
            arr = arr[:2]
    else:
        raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")
    if int(sr) != STEMS48_SEP_SR and arr.shape[1] > 0:
        wav_t = torch.from_numpy(np.ascontiguousarray(arr))
        wav_t = _resample_tensor(wav_t, int(sr), STEMS48_SEP_SR)
        arr = wav_t.numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def separate_four_stems(
    wav_44k: torch.Tensor,
    device: torch.device,
    *,
    segment_sec: float = 10.0,
    overlap: float = 0.1,
    batch_size: int = 8,
) -> torch.Tensor:
    """Separate stereo 44.1 kHz audio into 4 mono stems ``(4, N)`` via HDemucs.

    Args:
        wav_44k: Stereo tensor of shape ``(2, N)`` at 44.1 kHz.
        device: Torch compute device (CUDA or CPU).
        segment_sec: Chunk length in seconds for overlap-add inference.
        overlap: Fractional overlap between adjacent chunks in ``[0, 0.5)``.
        batch_size: Maximum number of chunks per batched forward pass.

    Returns:
        Mono stem waveforms tensor of shape ``(4, N)`` on ``device`` in order
        ``(drums, bass, other, vocals)``. Returns exact zeros on silent input.
    """
    n_samples = int(wav_44k.shape[-1])
    if n_samples == 0 or float(wav_44k.abs().max().item()) < 1e-6:
        return torch.zeros(
            (STEMS48_N_STEMS, n_samples), device=device, dtype=torch.float32
        )

    model = _load_hdemucs(device)
    wav_dev = wav_44k.to(device=device, dtype=torch.float32)
    seg_samples = max(STEMS48_SEP_SR, int(round(float(segment_sec) * STEMS48_SEP_SR)))
    stride = max(1, int(round(seg_samples * (1.0 - float(overlap)))))

    def _run_batch(chunks_t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_t = model(chunks_t)
            else:
                out_t = model(chunks_t)
        return out_t.to(dtype=torch.float32).mean(dim=2)  # (B, 4, seg)

    if n_samples <= seg_samples:
        pad_len = max(0, STEMS48_SEP_SR - n_samples)
        chunk = nn_func.pad(wav_dev, (0, pad_len)) if pad_len > 0 else wav_dev
        stems = _run_batch(chunk.unsqueeze(0)).squeeze(0)[:, :n_samples]
        return stems

    starts = list(range(0, max(1, n_samples - seg_samples + 1), stride))
    if starts[-1] + seg_samples < n_samples:
        starts.append(n_samples - seg_samples)

    out_acc = torch.zeros(
        (STEMS48_N_STEMS, n_samples), device=device, dtype=torch.float32
    )
    weight_acc = torch.zeros((n_samples,), device=device, dtype=torch.float32)
    # Linear triangular fade window preserves exact unity sum on overlapped seams.
    fade_len = max(1, seg_samples // 10)
    win = torch.ones((seg_samples,), device=device, dtype=torch.float32)
    ramp = torch.linspace(0.0, 1.0, steps=fade_len + 2, device=device)[1:-1]
    win[:fade_len] = ramp
    win[-fade_len:] = ramp.flip(0)

    bs = max(1, int(batch_size))
    for i in range(0, len(starts), bs):
        batch_starts = starts[i : i + bs]
        chunks = torch.stack(
            [wav_dev[:, st : st + seg_samples] for st in batch_starts], dim=0
        )
        preds = _run_batch(chunks)  # (B, 4, seg_samples)
        for j, st in enumerate(batch_starts):
            w_cur = win.clone()
            if st == 0:
                w_cur[:fade_len] = 1.0
            if st + seg_samples >= n_samples:
                w_cur[-fade_len:] = 1.0
            out_acc[:, st : st + seg_samples] += preds[j] * w_cur.unsqueeze(0)
            weight_acc[st : st + seg_samples] += w_cur

    return out_acc / weight_acc.clamp_min(1e-8).unsqueeze(0)


def _compute_stem_6ch_features(
    stem_mono: torch.Tensor,
    *,
    sr: int,
    hop_length: int,
    n_fft_sharp: int,
    n_fft_harm: int,
    med_mix_rms: float,
    med_mix_flux_sharp: float,
    med_mix_flux_harm: float,
    mel_fb_sharp: torch.Tensor,
    mel_fb_harm: torch.Tensor,
    win_sharp: torch.Tensor,
    win_harm: torch.Tensor,
    n_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 6 normalized channels plus raw RMS for one stem at 22.05 kHz."""
    pad = n_fft_sharp // 2
    y_sq_pad = nn_func.pad(stem_mono * stem_mono, (pad, pad)).view(1, 1, -1)
    rms_raw = torch.sqrt(
        nn_func.avg_pool1d(
            y_sq_pad, kernel_size=n_fft_sharp, stride=hop_length
        ).clamp_min(0.0)
    ).view(-1)
    if int(rms_raw.shape[0]) < n_frames:
        rms_raw = nn_func.pad(rms_raw, (0, n_frames - int(rms_raw.shape[0])))
    else:
        rms_raw = rms_raw[:n_frames]
    log_rms = torch.log1p(torch.clamp(rms_raw / max(med_mix_rms, 1e-8), min=0.0))

    stft_s = torch.stft(
        stem_mono,
        n_fft=n_fft_sharp,
        hop_length=hop_length,
        win_length=n_fft_sharp,
        window=win_sharp,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    pow_s = stft_s.abs().square()
    mel_s = torch.matmul(mel_fb_sharp, pow_s).transpose(0, 1)[:n_frames]
    if int(mel_s.shape[0]) < n_frames:
        mel_s = nn_func.pad(mel_s, (0, 0, 0, n_frames - int(mel_s.shape[0])))
    lm_s = torch.log1p(
        torch.clamp(mel_s, min=0.0)
        * (float(STEMS48_N_MELS) / max(med_mix_flux_sharp, 1e-12))
    )
    lm_s_prev = torch.cat([lm_s[:1], lm_s[:-1]], dim=0)
    flux_sharp = torch.clamp(lm_s - lm_s_prev, min=0.0).mean(dim=1)

    stft_h = torch.stft(
        stem_mono,
        n_fft=n_fft_harm,
        hop_length=hop_length,
        win_length=n_fft_harm,
        window=win_harm,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    pow_h = stft_h.abs().square()
    mel_h = torch.matmul(mel_fb_harm, pow_h).transpose(0, 1)[:n_frames]
    if int(mel_h.shape[0]) < n_frames:
        mel_h = nn_func.pad(mel_h, (0, 0, 0, n_frames - int(mel_h.shape[0])))
    lm_h = torch.log1p(
        torch.clamp(mel_h, min=0.0)
        * (float(STEMS48_N_MELS) / max(med_mix_flux_harm, 1e-12))
    )
    lm_h_prev = torch.cat([lm_h[:1], lm_h[:-1]], dim=0)
    flux_harm = torch.clamp(lm_h - lm_h_prev, min=0.0).mean(dim=1)

    rms_prev = torch.cat([log_rms[:1], log_rms[:-1]], dim=0)
    rms_pos_diff = torch.clamp(log_rms - rms_prev, min=0.0)
    rms_neg_diff = torch.clamp(rms_prev - log_rms, min=0.0)
    stacked = torch.stack(
        [log_rms, flux_sharp, flux_harm, rms_pos_diff, rms_neg_diff], dim=1
    )
    return stacked, rms_raw


def extract_stems48_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = STEMS48_SR,
    hop_length: int = STEMS48_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 24-channel 4-stem frame features at ``sr / hop_length`` Hz.

    Channels per stem (``drums``, ``bass``, ``other``, ``vocals``; 6 each):
        * ``0``: Mix-median-normalized ``log1p`` RMS (sustain energy).
        * ``1``: Sharp positive spectral flux (``n_fft=512``, 8-mel mean).
        * ``2``: Harmonic positive spectral flux (``n_fft=2048``, 8-mel mean).
        * ``3``: Positive log-RMS temporal diff (attack transient).
        * ``4``: Negative log-RMS temporal diff (decay / hold-release cue).
        * ``5``: Instantaneous stem RMS ratio ``rms_s / (sum_k rms_k + 1e-6)``.

    All 24 channels are strictly ``0.0`` on silent audio.

    Args:
        audio_path: Input audio file path.
        sr: Target analysis sample rate in Hz (default 22050).
        hop_length: STFT hop length in samples (default 64).
        y: Optional preloaded waveform array (mono or stereo).
        y_sr: Sample rate of ``y`` when provided (defaults to ``sr``).
        device: Optional torch compute device (defaults to CUDA if available).
        batch_chunks: Chunk batch size for HDemucs overlap-add separation.

    Returns:
        Tuple ``(features, frame_times)`` with ``features`` shape
        ``(n_frames, 24)`` (float32) and ``frame_times`` shape ``(n_frames,)``
        (float64 seconds).
    """
    actual_sr = int(sr)
    if y is None:
        stereo_44k = _load_stereo_44k(audio_path)
    else:
        stereo_44k = _to_stereo_44k(y, actual_sr if y_sr is None else int(y_sr))

    if stereo_44k.size == 0 or float(np.max(np.abs(stereo_44k))) < 1e-6:
        empty_t = np.zeros(1, dtype=np.float64)
        empty_f = np.zeros((1, STEMS48_FEATURE_DIM), dtype=np.float32)
        return empty_f, empty_t

    if device is None:
        target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_dev = torch.device(device)
    if target_dev.type not in ("cuda", "cpu"):
        target_dev = torch.device("cpu")

    wav_44k_t = torch.from_numpy(stereo_44k).to(device=target_dev, dtype=torch.float32)
    stems_44k = separate_four_stems(wav_44k_t, target_dev, batch_size=int(batch_chunks))
    if actual_sr != STEMS48_SEP_SR:
        stems_sr = _resample_tensor(stems_44k, STEMS48_SEP_SR, actual_sr)
        mix_sr = _resample_tensor(
            wav_44k_t.mean(dim=0, keepdim=True), STEMS48_SEP_SR, actual_sr
        ).squeeze(0)
    else:
        stems_sr = stems_44k
        mix_sr = wav_44k_t.mean(dim=0)

    hop = int(hop_length)
    n_sharp = STEMS48_N_FFT_SHARP
    n_harm = STEMS48_N_FFT_HARM
    win_sharp = torch.hann_window(n_sharp, periodic=True, device=target_dev)
    win_harm = torch.hann_window(n_harm, periodic=True, device=target_dev)
    mel_fb_sharp = torch.from_numpy(
        spectral48._cached_mel_filterbank(actual_sr, n_sharp, STEMS48_N_MELS)
    ).to(device=target_dev, dtype=torch.float32)
    mel_fb_harm = torch.from_numpy(
        spectral48._cached_mel_filterbank(actual_sr, n_harm, STEMS48_N_MELS)
    ).to(device=target_dev, dtype=torch.float32)

    mix_stft_s = torch.stft(
        mix_sr,
        n_fft=n_sharp,
        hop_length=hop,
        win_length=n_sharp,
        window=win_sharp,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    n_frames = int(mix_stft_s.shape[1])
    frame_times = (np.arange(n_frames, dtype=np.float64) * float(hop)) / float(
        actual_sr
    )

    mix_mel_s = torch.matmul(mel_fb_sharp, mix_stft_s.abs().square()).sum(dim=0)
    pos_ms = mix_mel_s > 1e-12
    med_flux_s = (
        float(torch.median(mix_mel_s[pos_ms]).item())
        if bool(pos_ms.any().item())
        else 1.0
    )

    mix_stft_h = torch.stft(
        mix_sr,
        n_fft=n_harm,
        hop_length=hop,
        win_length=n_harm,
        window=win_harm,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mix_mel_h = torch.matmul(mel_fb_harm, mix_stft_h.abs().square()).sum(dim=0)
    pos_mh = mix_mel_h > 1e-12
    med_flux_h = (
        float(torch.median(mix_mel_h[pos_mh]).item())
        if bool(pos_mh.any().item())
        else 1.0
    )

    pad = n_sharp // 2
    mix_rms = torch.sqrt(
        nn_func.avg_pool1d(
            nn_func.pad(mix_sr * mix_sr, (pad, pad)).view(1, 1, -1),
            kernel_size=n_sharp,
            stride=hop,
        ).clamp_min(0.0)
    ).view(-1)[:n_frames]
    pos_r = mix_rms > 1e-6
    med_mix_rms = (
        float(torch.median(mix_rms[pos_r]).item()) if bool(pos_r.any().item()) else 1.0
    )

    stem_feats_list: list[torch.Tensor] = []
    stem_rms_list: list[torch.Tensor] = []
    for s_idx in range(STEMS48_N_STEMS):
        f5, rms_s = _compute_stem_6ch_features(
            stems_sr[s_idx],
            sr=actual_sr,
            hop_length=hop,
            n_fft_sharp=n_sharp,
            n_fft_harm=n_harm,
            med_mix_rms=med_mix_rms,
            med_mix_flux_sharp=med_flux_s,
            med_mix_flux_harm=med_flux_h,
            mel_fb_sharp=mel_fb_sharp,
            mel_fb_harm=mel_fb_harm,
            win_sharp=win_sharp,
            win_harm=win_harm,
            n_frames=n_frames,
        )
        stem_feats_list.append(f5)
        stem_rms_list.append(rms_s)

    rms_sum = torch.stack(stem_rms_list, dim=0).sum(dim=0).clamp_min(1e-6)
    out_blocks: list[torch.Tensor] = []
    for s_idx in range(STEMS48_N_STEMS):
        ratio = (stem_rms_list[s_idx] / rms_sum).unsqueeze(1)
        out_blocks.append(torch.cat([stem_feats_list[s_idx], ratio], dim=1))

    feats_t = torch.cat(out_blocks, dim=1)
    feats_t = torch.nan_to_num(feats_t, nan=0.0, posinf=64.0, neginf=0.0).to(
        torch.float32
    )
    return feats_t.detach().cpu().numpy(), frame_times


def align_stems48_features_to_beats(
    frame_features: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = STEMS48_N_SLOTS,
) -> np.ndarray:
    """Align 24-channel stem frame features to exact 48-slot beat timestamps.

    Args:
        frame_features: Frame features ``(T_stft, 24)``.
        frame_times: Frame center timestamps ``(T_stft,)`` in seconds.
        beat_times: Beat start times ``(n_beats + 1,)`` including final end.
        n_slots_per_beat: Sub-beat slots per beat (default 48).

    Returns:
        Float16 array of shape ``(n_beats, n_slots_per_beat, 24)``.
    """
    return spectral48.align_spectral48_features_to_beats(
        frame_features,
        frame_times,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
        impulse_channels=_IMPULSE_CHANNEL_INDICES,
    )


def compute_beat_synced_stems48_features(
    audio_path: str | os.PathLike[str],
    beat_times: np.ndarray,
    *,
    n_slots_per_beat: int = STEMS48_N_SLOTS,
    sr: int = STEMS48_SR,
    hop_length: int = STEMS48_HOP_LENGTH,
    y: np.ndarray | None = None,
    y_sr: int | None = None,
    device: torch.device | str | None = None,
    batch_chunks: int = 8,
) -> np.ndarray:
    """Extract and beat-sync ``(n_beats, n_slots_per_beat, 24)`` stems48 array.

    Args:
        audio_path: Input audio file path.
        beat_times: Beat start times ``(n_beats + 1,)`` including final end.
        n_slots_per_beat: Sub-beat slots per beat (default 48).
        sr: Target analysis sample rate in Hz.
        hop_length: STFT hop length in samples.
        y: Optional preloaded waveform array.
        y_sr: Sample rate of ``y`` when provided.
        device: Optional torch compute device.
        batch_chunks: Chunk batch size for HDemucs inference.

    Returns:
        Float16 array of shape ``(n_beats, n_slots_per_beat, 24)``.
    """
    feats, f_times = extract_stems48_frame_features(
        audio_path,
        sr=sr,
        hop_length=hop_length,
        y=y,
        y_sr=y_sr,
        device=device,
        batch_chunks=batch_chunks,
    )
    return align_stems48_features_to_beats(
        feats,
        f_times,
        beat_times,
        n_slots_per_beat=n_slots_per_beat,
    )


__all__ = [
    "STEMS48_CACHE_SUFFIX",
    "STEMS48_CHANNELS_PER_STEM",
    "STEMS48_FEATURE_DIM",
    "STEMS48_HOP_LENGTH",
    "STEMS48_NAMES",
    "STEMS48_N_SLOTS",
    "STEMS48_N_STEMS",
    "STEMS48_SEP_SR",
    "STEMS48_SR",
    "align_stems48_features_to_beats",
    "compute_beat_synced_stems48_features",
    "extract_stems48_frame_features",
    "separate_four_stems",
]
