"""CLI module for beat-aligned sub-5.8ms percussive/HPSS transient extraction."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import time
from collections.abc import Sequence

import librosa
import numpy as np

from stepcovnet.core import audio_io
from stepcovnet.core import serde as _serde
from stepcovnet.dataset_prep import feature_extract, training_index
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import slots

__all__ = [
    "TRANSIENT_CACHE_SUFFIX",
    "TRANSIENT_FEATURE_DIM",
    "TRANSIENT_HOP_LENGTH",
    "TRANSIENT_N_FFT",
    "TRANSIENT_N_FRAMES_PER_BEAT",
    "TRANSIENT_N_MELS",
    "TRANSIENT_SR",
    "align_transient_features_to_beats",
    "compute_beat_aligned_transient_features",
    "extract_transient_frame_features",
    "main",
]

TRANSIENT_SR = 22050
TRANSIENT_N_FFT = 512
TRANSIENT_HOP_LENGTH = 128
TRANSIENT_N_MELS = 8
TRANSIENT_N_FRAMES_PER_BEAT = 24
TRANSIENT_FEATURE_DIM = 32
TRANSIENT_CACHE_SUFFIX = ".transient_24f.npy"
_IMPULSE_CHANNEL_INDICES = tuple(range(8, 20)) + (24, 25)
_AUDIO_EXTENSIONS = (".ogg", ".wav", ".mp3", ".flac")


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for transient sidecar extraction."""
    parser = argparse.ArgumentParser(
        description="Extract beat-aligned (n_beats, 24, 32) float16 transient features."
    )
    parser.add_argument(
        "--training_index_path",
        type=str,
        default="",
        help="Path to training_index.json or prepared final_data root.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="",
        help="Directory to recursively scan for .chart.json + audio pairs.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("all", "train", "val"),
        default="all",
        help="Manifest split filter when --training_index_path is used (default: all).",
    )
    parser.add_argument(
        "--cache_suffix",
        type=str,
        default=TRANSIENT_CACHE_SUFFIX,
        help="Output sibling file suffix (default: .transient_24f.npy).",
    )
    parser.add_argument(
        "--n_frames_per_beat",
        type=int,
        default=TRANSIENT_N_FRAMES_PER_BEAT,
        help="Sub-beat frames per beat (default: 24).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=TRANSIENT_SR,
        help="Target sample rate in Hz (default: 22050).",
    )
    parser.add_argument(
        "--hop_length",
        type=int,
        default=TRANSIENT_HOP_LENGTH,
        help="STFT hop length in samples (default: 128, ~5.8ms @ 22050Hz).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Multiprocessing worker count (default: min(4, cpu_count)).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip songs whose transient sidecar file already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of pending songs to process (0 disables).",
    )
    return parser


def _output_path(audio_path: str, *, cache_suffix: str) -> pathlib.Path:
    """Return sibling transient output path for ``audio_path``."""
    _serde.require_npy_suffix("cache_suffix", cache_suffix)
    return pathlib.Path(audio_path).with_suffix(cache_suffix)


_save_npy_atomic = feature_extract.save_npy_atomic
_load_parsed_chart_json = feature_extract.load_parsed_chart_json


def _resolve_song_beat_times(pack: prep_models.ParsedSongPack) -> np.ndarray | None:
    """Compute song beat-grid timestamps covering the longest chart in ``pack``."""
    song_segments = prep_models.resolve_timing_segments(pack.metadata)
    max_n_beats = 0
    for chart in pack.charts:
        times = np.asarray(chart.times_sec, dtype=np.float64)
        if times.size <= 0:
            continue
        chart_segments = prep_models.resolve_timing_segments(pack.metadata, chart)
        n_beats = slots.times_to_slot_matrix(
            times,
            pack.metadata.offset_sec,
            chart_segments,
        ).shape[0]
        if n_beats > max_n_beats:
            max_n_beats = n_beats
    if max_n_beats <= 0:
        return None
    return slots.beat_times_sec(
        max_n_beats,
        pack.metadata.offset_sec,
        song_segments,
    )


def _find_sibling_audio(
    chart_path: pathlib.Path,
    audio_filename: str,
    music_filename: str = "",
) -> pathlib.Path | None:
    """Locate sibling audio file for ``chart_path``."""
    return feature_extract.find_sibling_audio(
        chart_path, audio_filename, music_filename, audio_extensions=_AUDIO_EXTENSIONS
    )


def _collect_song_jobs(
    *,
    training_index_path: str,
    data_dir: str,
    split: str,
) -> tuple[list[tuple[str, str]], str]:
    """Collect unique ``(audio_path, chart_json_path)`` pairs across songs."""
    idx_ref = str(training_index_path).strip()
    dir_ref = str(data_dir).strip()
    jobs_by_audio: dict[str, str] = {}
    if idx_ref:
        index_path, _ = training_index.locate_training_index(idx_ref)
        if index_path is None:
            raise ValueError(f"training_index.json not found under {idx_ref!r}")
        index = training_index.load_training_index(index_path)
        data_root = training_index.resolve_output_dir(index, index_path)
        split_filter = None if split == "all" else split
        for entry in index.entries:
            if split_filter is not None and entry.split != split_filter:
                continue
            audio_p = str(data_root / entry.audio_relpath)
            chart_p = str(
                prep_models.chart_json_path(
                    data_root, entry.normalized_bundle, entry.normalized_id
                )
            )
            jobs_by_audio.setdefault(audio_p, chart_p)
        jobs = sorted(jobs_by_audio.items(), key=lambda item: item[0])
        return jobs, str(data_root)

    if not dir_ref:
        raise ValueError("Provide --training_index_path or --data_dir.")

    scan_root = pathlib.Path(dir_ref)
    for chart_path in sorted(scan_root.rglob("*.chart.json")):
        pack = _load_parsed_chart_json(chart_path)
        audio_p = _find_sibling_audio(
            chart_path,
            pack.audio_filename,
            pack.metadata.music_filename,
        )
        if audio_p is None:
            continue
        jobs_by_audio.setdefault(str(audio_p), str(chart_path))
    if not jobs_by_audio:
        raise ValueError(f"No .chart.json + audio song pairs found under {dir_ref!r}")
    return sorted(jobs_by_audio.items(), key=lambda item: item[0]), str(scan_root)


def extract_transient_frame_features(
    audio_path: str | os.PathLike[str],
    *,
    sr: int = TRANSIENT_SR,
    hop_length: int = TRANSIENT_HOP_LENGTH,
    n_fft: int = TRANSIENT_N_FFT,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 32-channel frame-level transient features at ``sr / hop_length`` Hz.

    Channels (32 total):
        * ``0..7``: 8-band song-normalized log-mel energy.
        * ``8..15``: 8-band positive half-wave onset flux ``Delta+``.
        * ``16..19``: 4-band second-order positive flux ``Delta^2``.
        * ``20..25``: HPSS percussive low/high energy, harmonic energy, percussive
          energy ratio, and low/high percussive flux.
        * ``26..31``: Normalized RMS, song-relative RMS (log-median, p95 ratio),
          spectral flatness, zero-crossing rate, and silence/activity indicator.

    All 32 channels are strictly ``0.0`` on pure silence.

    Args:
        audio_path: Input audio file path (``.ogg``, ``.wav``, etc.).
        sr: Target sample rate in Hz.
        hop_length: STFT hop length in samples.
        n_fft: STFT FFT window size.

    Returns:
        Tuple ``(features, frame_times)`` where ``features`` has shape
        ``(n_stft_frames, 32)`` (float32) and ``frame_times`` has shape
        ``(n_stft_frames,)`` (float64 seconds).
    """
    y, actual_sr = audio_io.load_audio(os.fspath(audio_path), sr=int(sr), mono=True)
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or float(np.max(np.abs(y))) <= 1e-9:
        empty_t = np.zeros(1, dtype=np.float64)
        empty_f = np.zeros((1, TRANSIENT_FEATURE_DIM), dtype=np.float32)
        return empty_f, empty_t

    stft = librosa.stft(y, n_fft=int(n_fft), hop_length=int(hop_length), center=True)
    s_mag = np.abs(stft).astype(np.float32)
    s_pow = s_mag * s_mag
    n_frames = int(s_mag.shape[1])
    frame_times = librosa.frames_to_time(
        np.arange(n_frames), sr=int(actual_sr), hop_length=int(hop_length)
    ).astype(np.float64)

    mel_fb = librosa.filters.mel(
        sr=int(actual_sr),
        n_fft=int(n_fft),
        n_mels=TRANSIENT_N_MELS,
        fmin=30.0,
        fmax=float(actual_sr) * 0.5,
    ).astype(np.float32)
    mel_8 = (mel_fb @ s_pow).T
    mel_sum = np.sum(mel_8, axis=1)
    pos_mel = mel_sum > 1e-12
    med_mel = float(np.median(mel_sum[pos_mel])) if np.any(pos_mel) else 1.0
    mel_scale = float(TRANSIENT_N_MELS) / max(med_mel, 1e-12)
    log_mel_8 = np.log1p(np.maximum(mel_8, 0.0) * mel_scale)

    flux_8 = np.maximum(0.0, np.diff(log_mel_8, axis=0, prepend=log_mel_8[:1]))
    flux_4 = 0.5 * (flux_8[:, 0::2] + flux_8[:, 1::2])
    flux2_4 = np.maximum(0.0, np.diff(flux_4, axis=0, prepend=flux_4[:1]))

    mel_fb_32 = librosa.filters.mel(
        sr=int(actual_sr),
        n_fft=int(n_fft),
        n_mels=32,
        fmin=30.0,
        fmax=float(actual_sr) * 0.5,
    ).astype(np.float32)
    mel_32_mag = np.sqrt(np.maximum(mel_fb_32 @ s_pow, 0.0))
    h_mag, p_mag = librosa.decompose.hpss(mel_32_mag, kernel_size=(7, 17), power=2.0)
    p_pow = (p_mag * p_mag).astype(np.float32)
    h_pow = (h_mag * h_mag).astype(np.float32)
    hpss_sum = np.sum(p_pow + h_pow, axis=0)
    pos_h = hpss_sum > 1e-12
    med_h = float(np.median(hpss_sum[pos_h])) if np.any(pos_h) else 1.0
    hpss_scale = 1.0 / max(med_h, 1e-12)

    perc_low = np.log1p(np.maximum(np.sum(p_pow[:16], axis=0), 0.0) * hpss_scale * 2.0)
    perc_high = np.log1p(np.maximum(np.sum(p_pow[16:], axis=0), 0.0) * hpss_scale * 2.0)
    harm_total = np.log1p(np.maximum(np.sum(h_pow, axis=0), 0.0) * hpss_scale)
    p_sum = np.sum(p_pow, axis=0)
    h_sum = np.sum(h_pow, axis=0)
    perc_ratio = p_sum / np.maximum(p_sum + h_sum, 1e-12)
    perc_flux_low = np.maximum(0.0, np.diff(perc_low, prepend=perc_low[:1]))
    perc_flux_high = np.maximum(0.0, np.diff(perc_high, prepend=perc_high[:1]))
    hpss_6 = np.stack(
        [perc_low, perc_high, harm_total, perc_ratio, perc_flux_low, perc_flux_high],
        axis=1,
    )

    rms_raw = librosa.feature.rms(
        y=y, frame_length=int(n_fft), hop_length=int(hop_length), center=True
    )[0].astype(np.float32)
    if rms_raw.shape[0] < n_frames:
        rms_raw = np.pad(rms_raw, (0, n_frames - rms_raw.shape[0]))
    else:
        rms_raw = rms_raw[:n_frames]

    rms_pos = rms_raw > 1e-6
    med_rms = float(np.median(rms_raw[rms_pos])) if np.any(rms_pos) else 1.0
    p95_rms = float(np.percentile(rms_raw[rms_pos], 95.0)) if np.any(rms_pos) else 1.0
    rms_norm = rms_raw / max(med_rms, 1e-8)
    rel_rms_med = np.log1p(np.maximum(rms_norm, 0.0))
    rel_rms_p95 = rms_raw / max(p95_rms, 1e-8)

    active_mask = rms_raw > max(1e-6, 1e-4 * p95_rms)
    active_f = active_mask.astype(np.float32)
    flatness = (
        librosa.feature.spectral_flatness(S=s_mag)[0].astype(np.float32) * active_f
    )
    zcr_raw = librosa.feature.zero_crossing_rate(
        y=y, frame_length=int(n_fft), hop_length=int(hop_length), center=True
    )[0].astype(np.float32)
    if zcr_raw.shape[0] < n_frames:
        zcr_raw = np.pad(zcr_raw, (0, n_frames - zcr_raw.shape[0]))
    else:
        zcr_raw = zcr_raw[:n_frames]
    zcr = zcr_raw * active_f
    sil_thr = max(0.02 * med_rms, 1e-5)
    silence_activity = np.clip((rms_raw - sil_thr) / max(sil_thr, 1e-6), 0.0, 1.0)

    stats_6 = np.stack(
        [rms_norm, rel_rms_med, rel_rms_p95, flatness, zcr, silence_activity],
        axis=1,
    )
    feats = np.concatenate([log_mel_8, flux_8, flux2_4, hpss_6, stats_6], axis=1)
    feats = np.nan_to_num(feats, nan=0.0, posinf=64.0, neginf=0.0).astype(np.float32)
    return feats, frame_times


def align_transient_features_to_beats(
    frame_features: np.ndarray,
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    *,
    n_frames_per_beat: int = TRANSIENT_N_FRAMES_PER_BEAT,
) -> np.ndarray:
    """Resample STFT transient features onto ``(n_beats, n_frames_per_beat, 32)``.

    Uses interval max-pooling for impulsive flux channels and interval
    mean-pooling (with linear interpolation fallback for sub-hop bins) for
    energy/statistical channels so sharp transients are preserved.

    Args:
        frame_features: STFT transient features ``(T_stft, 32)``.
        frame_times: STFT frame center timestamps ``(T_stft,)`` in seconds.
        beat_times: Beat start times ``(n_beats + 1,)`` including final end.
        n_frames_per_beat: Sub-beat frames per beat (default 24).

    Returns:
        Float16 array of shape ``(n_beats, n_frames_per_beat, 32)``.
    """
    bt = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    if bt.size < 2:
        raise ValueError("beat_times must include an exclusive end time")
    n_beats = int(bt.size - 1)
    n_sub = int(n_frames_per_beat)
    n_feat = int(frame_features.shape[1])
    if frame_features.shape[0] <= 0 or float(np.max(np.abs(frame_features))) == 0.0:
        return np.zeros((n_beats, n_sub, n_feat), dtype=np.float16)

    t_start = bt[:-1, None]
    t_end = np.maximum(bt[1:, None], t_start + 1e-4)
    frac0 = np.arange(n_sub, dtype=np.float64)[None, :] / float(n_sub)
    frac1 = np.arange(1, n_sub + 1, dtype=np.float64)[None, :] / float(n_sub)
    bin_starts = (t_start + (t_end - t_start) * frac0).reshape(-1)
    bin_ends = (t_start + (t_end - t_start) * frac1).reshape(-1)
    bin_mids = 0.5 * (bin_starts + bin_ends)

    left = np.searchsorted(frame_times, bin_starts, side="left")
    right = np.searchsorted(frame_times, bin_ends, side="left")
    n_bins = bin_starts.shape[0]

    nonempty = right > left
    aligned = np.zeros((n_bins, n_feat), dtype=np.float32)
    src64 = frame_features.astype(np.float64, copy=False)

    empty_mask = ~nonempty
    if np.any(empty_mask):
        em_idx = np.flatnonzero(empty_mask)
        em_mids = bin_mids[em_idx]
        n_f = int(src64.shape[0])
        if n_f == 1:
            t0 = float(frame_times[0])
            in_b = (em_mids >= t0) & (em_mids <= t0)
            aligned[em_idx] = np.where(in_b[:, None], src64[0:1], 0.0).astype(
                np.float32
            )
        else:
            r_idx = np.searchsorted(frame_times, em_mids, side="right")
            in_b = (em_mids >= frame_times[0]) & (em_mids <= frame_times[-1])
            i0 = np.clip(r_idx - 1, 0, n_f - 2)
            i1 = i0 + 1
            dt = np.maximum(frame_times[i1] - frame_times[i0], 1e-12)
            alpha = np.clip((em_mids - frame_times[i0]) / dt, 0.0, 1.0)[:, None]
            vals = ((1.0 - alpha) * src64[i0] + alpha * src64[i1]).astype(np.float32)
            vals[~in_b] = 0.0
            aligned[em_idx] = vals

    if np.any(nonempty):
        ne_idx = np.flatnonzero(nonempty)
        l_ne = left[ne_idx]
        r_ne = right[ne_idx]
        counts = (r_ne - l_ne).astype(np.float64)[:, None]
        cumsum = np.vstack(
            [np.zeros((1, n_feat), dtype=np.float64), np.cumsum(src64, axis=0)]
        )
        mean_vals = ((cumsum[r_ne] - cumsum[l_ne]) / counts).astype(np.float32)
        aligned[ne_idx] = mean_vals

        max_w = int(np.max(r_ne - l_ne))
        imp_idx = np.asarray(_IMPULSE_CHANNEL_INDICES, dtype=np.int64)
        if max_w <= 64:
            offs = np.arange(max_w, dtype=np.int64)[None, :]
            g_idx = np.minimum(l_ne[:, None] + offs, r_ne[:, None] - 1)
            aligned[np.ix_(ne_idx, imp_idx)] = np.max(
                frame_features[:, imp_idx][g_idx], axis=1
            ).astype(np.float32, copy=False)
        else:
            for ch in _IMPULSE_CHANNEL_INDICES:
                col = frame_features[:, ch]
                peaks = aligned[ne_idx, ch]
                for pos, (lo, hi) in enumerate(
                    zip(l_ne.tolist(), r_ne.tolist(), strict=True)
                ):
                    peaks[pos] = float(np.max(col[lo:hi]))
                aligned[ne_idx, ch] = peaks

    out = aligned.reshape(n_beats, n_sub, n_feat)
    out = np.clip(out, -65000.0, 65000.0)
    return out.astype(np.float16)


def compute_beat_aligned_transient_features(
    audio_path: str | os.PathLike[str],
    beat_times: np.ndarray,
    *,
    n_frames_per_beat: int = TRANSIENT_N_FRAMES_PER_BEAT,
    sr: int = TRANSIENT_SR,
    hop_length: int = TRANSIENT_HOP_LENGTH,
) -> np.ndarray:
    """Extract and beat-align ``(n_beats, n_frames_per_beat, 32)`` transient array."""
    feats, f_times = extract_transient_frame_features(
        audio_path, sr=sr, hop_length=hop_length
    )
    return align_transient_features_to_beats(
        feats,
        f_times,
        beat_times,
        n_frames_per_beat=n_frames_per_beat,
    )


def _process_one_song(
    job: tuple[str, str, str, int, int, int],
) -> tuple[str, tuple[int, ...] | None, float, str | None]:
    """Worker entrypoint for one song extraction."""
    audio_path, chart_path, out_path_str, n_frames, sr, hop_length = job
    t0 = time.perf_counter()
    try:
        pack = _load_parsed_chart_json(pathlib.Path(chart_path))
        beat_times = _resolve_song_beat_times(pack)
        if beat_times is None:
            arr = np.zeros((1, int(n_frames), TRANSIENT_FEATURE_DIM), dtype=np.float16)
        else:
            arr = compute_beat_aligned_transient_features(
                audio_path,
                beat_times,
                n_frames_per_beat=int(n_frames),
                sr=int(sr),
                hop_length=int(hop_length),
            )
        _save_npy_atomic(arr, pathlib.Path(out_path_str))
        return (
            audio_path,
            tuple(int(d) for d in arr.shape),
            time.perf_counter() - t0,
            None,
        )
    except Exception as exc:
        return audio_path, None, time.perf_counter() - t0, str(exc)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for batch transient sidecar extraction."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        song_jobs, data_root = _collect_song_jobs(
            training_index_path=args.training_index_path,
            data_dir=args.data_dir,
            split=args.split,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    pending: list[tuple[str, str, str, int, int, int]] = []
    skipped = 0
    for audio_path, chart_path in song_jobs:
        out_path = _output_path(audio_path, cache_suffix=args.cache_suffix)
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        pending.append(
            (
                audio_path,
                chart_path,
                str(out_path),
                int(args.n_frames_per_beat),
                int(args.sr),
                int(args.hop_length),
            )
        )
        if args.limit > 0 and len(pending) >= int(args.limit):
            break

    print(
        f"Transient extraction: {len(song_jobs)} songs total, "
        f"{len(pending)} pending, {skipped} skipped "
        f"(sr={args.sr}, hop={args.hop_length}, suffix={args.cache_suffix}, "
        f"workers={args.workers})",
        flush=True,
    )
    if not pending:
        return 0

    started = time.perf_counter()
    failures: list[tuple[str, str]] = []
    workers = max(1, int(args.workers))
    if workers > 1 and len(pending) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = pool.map(_process_one_song, pending)
            for idx, (audio_path, shape, dt, err) in enumerate(results, start=1):
                try:
                    label = os.path.relpath(audio_path, data_root)
                except ValueError:
                    label = pathlib.Path(audio_path).name
                if err is not None:
                    failures.append((label, err))
                    print(f"[{idx}/{len(pending)}] FAIL {label}: {err}", flush=True)
                else:
                    print(
                        f"[{idx}/{len(pending)}] ok {label} shape={shape} ({dt:.2f}s)",
                        flush=True,
                    )
    else:
        for idx, job in enumerate(pending, start=1):
            audio_path, shape, dt, err = _process_one_song(job)
            try:
                label = os.path.relpath(audio_path, data_root)
            except ValueError:
                label = pathlib.Path(audio_path).name
            if err is not None:
                failures.append((label, err))
                print(f"[{idx}/{len(pending)}] FAIL {label}: {err}", flush=True)
            else:
                print(
                    f"[{idx}/{len(pending)}] ok {label} shape={shape} ({dt:.2f}s)",
                    flush=True,
                )

    elapsed = time.perf_counter() - started
    print(
        f"Done in {elapsed:.1f}s: {len(pending) - len(failures)}/{len(pending)} extracted, "
        f"{skipped} skipped, {len(failures)} failed.",
        flush=True,
    )
    if failures:
        raise RuntimeError(f"Transient extraction failed on {len(failures)} songs")
    return 0
