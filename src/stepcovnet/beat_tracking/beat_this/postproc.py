# Adapted from Beat This! (https://github.com/CPJKU/beat_this)
# Original work: Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria
# Licensed under the MIT License (full text in THIRD_PARTY_LICENSES.md).
# Modifications: Copyright 2026 Chimezie Iwuanyanwu (cpuguy96), Apache-2.0.
"""Log-mel spectrogram frontend, sliding-window chunking, and minimal peak picking."""

from __future__ import annotations

import librosa
import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

BEAT_THIS_SR = 22050
BEAT_THIS_FPS = 50
DEFAULT_CHUNK_SIZE = 1500
DEFAULT_BORDER_SIZE = 6


class LogMelSpectrogram(nn.Module):
    """Pure-PyTorch equivalent of Beat This!'s ``LogMelSpect`` frontend."""

    window: torch.Tensor
    mel_fb: torch.Tensor

    def __init__(
        self,
        sample_rate: int = BEAT_THIS_SR,
        n_fft: int = 1024,
        hop_length: int = 441,
        f_min: float = 30.0,
        f_max: float = 11000.0,
        n_mels: int = 128,
        log_multiplier: float = 1000.0,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.log_multiplier = float(log_multiplier)
        self.register_buffer("window", torch.hann_window(self.n_fft))
        fb = librosa.filters.mel(
            sr=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=int(n_mels),
            fmin=float(f_min),
            fmax=float(f_max),
            htk=False,
            norm=None,
        ).astype(np.float32)
        self.register_buffer("mel_fb", torch.from_numpy(fb))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert a 1D waveform tensor to a ``(time, n_mels)`` log-mel tensor."""
        spec_complex = torch.stft(
            waveform.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="reflect",
            normalized=True,
            onesided=True,
            return_complex=True,
        )
        mag = spec_complex.abs()
        mel = self.mel_fb @ mag
        return torch.log1p(self.log_multiplier * mel.T)


def zeropad_time(spect: torch.Tensor, left: int = 0, right: int = 0) -> torch.Tensor:
    """Zero-pad a ``(time, bins)`` spectrogram along the time dimension."""
    if left == 0 and right == 0:
        return spect
    return nn_func.pad(spect, (0, 0, left, right), mode="constant", value=0.0)


def split_piece(
    spect: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    border_size: int = DEFAULT_BORDER_SIZE,
    avoid_short_end: bool = True,
) -> tuple[list[torch.Tensor], np.ndarray]:
    """Split a ``(time, bins)`` spectrogram into overlapping model chunks."""
    n_frames = int(spect.shape[0])
    step = chunk_size - 2 * border_size
    starts = np.arange(-border_size, n_frames - border_size, step, dtype=np.int64)
    if avoid_short_end and n_frames > step and starts.size > 0:
        starts[-1] = n_frames - (chunk_size - border_size)
    chunks = [
        zeropad_time(
            spect[max(int(start), 0) : min(int(start) + chunk_size, n_frames)],
            left=max(0, -int(start)),
            right=max(0, min(border_size, int(start) + chunk_size - n_frames)),
        )
        for start in starts
    ]
    return chunks, starts


def aggregate_prediction(
    pred_chunks: list[dict[str, torch.Tensor]],
    starts: np.ndarray,
    full_size: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    border_size: int = DEFAULT_BORDER_SIZE,
    overlap_mode: str = "keep_first",
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stitch chunked beat/downbeat logit predictions back to full piece length."""
    trimmed = (
        [
            {
                "beat": chunk["beat"][border_size:-border_size],
                "downbeat": chunk["downbeat"][border_size:-border_size],
            }
            for chunk in pred_chunks
        ]
        if border_size > 0
        else pred_chunks
    )
    beat_full = torch.full((full_size,), -1000.0, device=device)
    downbeat_full = torch.full((full_size,), -1000.0, device=device)

    pairs: list[tuple[int, dict[str, torch.Tensor]]] = [
        (int(s), c) for s, c in zip(starts, trimmed, strict=True)
    ]
    if overlap_mode == "keep_first":
        pairs.reverse()

    for start, chunk in pairs:
        s_idx = start + border_size
        e_idx = start + chunk_size - border_size
        beat_full[s_idx:e_idx] = chunk["beat"]
        downbeat_full[s_idx:e_idx] = chunk["downbeat"]
    return beat_full, downbeat_full


def split_predict_aggregate(
    spect: torch.Tensor,
    model: nn.Module,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    border_size: int = DEFAULT_BORDER_SIZE,
    overlap_mode: str = "keep_first",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``model`` on an arbitrarily long ``(time, bins)`` spectrogram."""
    chunks, starts = split_piece(
        spect, chunk_size=chunk_size, border_size=border_size, avoid_short_end=True
    )
    pred_chunks: list[dict[str, torch.Tensor]] = []
    if len(chunks) > 1 and all(c.shape == chunks[0].shape for c in chunks):
        out = model(torch.stack(chunks, dim=0))
        pred_chunks = [
            {"beat": out["beat"][i], "downbeat": out["downbeat"][i]}
            for i in range(len(chunks))
        ]
    else:
        for chunk in chunks:
            out = model(chunk.unsqueeze(0))
            pred_chunks.append({"beat": out["beat"][0], "downbeat": out["downbeat"][0]})
    beat_logits, downbeat_logits = aggregate_prediction(
        pred_chunks,
        starts,
        int(spect.shape[0]),
        chunk_size=chunk_size,
        border_size=border_size,
        overlap_mode=overlap_mode,
        device=spect.device,
    )
    return beat_logits.float(), downbeat_logits.float()


def deduplicate_peaks(peaks: np.ndarray, width: int = 1) -> np.ndarray:
    """Replace adjacent peak frame clusters within ``width`` frames by their mean."""
    result: list[float] = []
    it = iter(int(p) for p in peaks)
    try:
        current = float(next(it))
    except StopIteration:
        return np.zeros(0, dtype=np.float64)
    count = 1
    for nxt in it:
        if nxt - current <= width:
            count += 1
            current += (nxt - current) / count
        else:
            result.append(current)
            current = float(nxt)
            count = 1
    result.append(current)
    return np.asarray(result, dtype=np.float64)


def refine_peak_frames_parabolic(
    frames: np.ndarray,
    logits: np.ndarray,
) -> np.ndarray:
    """Refine integer peak frame indices via 3-point quadratic interpolation."""
    n_frames = int(logits.shape[0])
    if frames.size == 0 or n_frames < 3:
        return frames
    refined = frames.astype(np.float64, copy=True)
    for idx, pos in enumerate(refined):
        nearest = round(float(pos))
        if abs(float(pos) - float(nearest)) > 1e-6:
            continue
        if nearest <= 0 or nearest >= n_frames - 1:
            continue
        y_m1 = float(logits[nearest - 1])
        y_0 = float(logits[nearest])
        y_p1 = float(logits[nearest + 1])
        denom = y_m1 - 2.0 * y_0 + y_p1
        if denom < -1e-6:
            delta = 0.5 * (y_m1 - y_p1) / denom
            refined[idx] = float(nearest) + float(np.clip(delta, -0.5, 0.5))
    return refined


def postprocess_minimal(
    beat_logits: torch.Tensor,
    downbeat_logits: torch.Tensor,
    *,
    fps: int = BEAT_THIS_FPS,
    sub_frame: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Beat This! minimal peak-picking postprocessor (no DBN required)."""
    packed = torch.stack([beat_logits.float(), downbeat_logits.float()], dim=0)
    pooled = nn_func.max_pool1d(packed, kernel_size=7, stride=1, padding=3)
    peaks = (packed == pooled) & (packed > 0.0)

    beat_frames = deduplicate_peaks(
        torch.nonzero(peaks[0], as_tuple=False).cpu().numpy().reshape(-1),
        width=1,
    )
    downbeat_frames = deduplicate_peaks(
        torch.nonzero(peaks[1], as_tuple=False).cpu().numpy().reshape(-1),
        width=1,
    )

    if sub_frame:
        beat_frames = refine_peak_frames_parabolic(
            beat_frames, packed[0].detach().cpu().numpy()
        )
        downbeat_frames = refine_peak_frames_parabolic(
            downbeat_frames, packed[1].detach().cpu().numpy()
        )

    beat_times = np.maximum(0.0, beat_frames / float(fps))
    downbeat_times = np.maximum(0.0, downbeat_frames / float(fps))

    if beat_times.size > 0 and downbeat_times.size > 0:
        snapped = np.empty_like(downbeat_times)
        for idx, db_time in enumerate(downbeat_times):
            snapped[idx] = beat_times[int(np.argmin(np.abs(beat_times - db_time)))]
        downbeat_times = np.unique(snapped)
    elif downbeat_times.size > 0:
        downbeat_times = np.unique(downbeat_times)

    return beat_times, downbeat_times


__all__ = [
    "BEAT_THIS_FPS",
    "BEAT_THIS_SR",
    "DEFAULT_BORDER_SIZE",
    "DEFAULT_CHUNK_SIZE",
    "LogMelSpectrogram",
    "aggregate_prediction",
    "deduplicate_peaks",
    "postprocess_minimal",
    "refine_peak_frames_parabolic",
    "split_piece",
    "split_predict_aggregate",
    "zeropad_time",
]
