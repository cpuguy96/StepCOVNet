"""CLI module for beat-phase-synced 48-slot multi-resolution spectral extraction."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import pathlib
import time
from collections.abc import Sequence

import numpy as np

from stepcovnet.core import serde as _serde
from stepcovnet.dataset_prep import feature_extract, training_index
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import slots, spectral48

SPECTRAL48_CACHE_SUFFIX = spectral48.SPECTRAL48_CACHE_SUFFIX
SPECTRAL48_FEATURE_DIM = spectral48.SPECTRAL48_FEATURE_DIM
SPECTRAL48_HOP_LENGTH = spectral48.SPECTRAL48_HOP_LENGTH
SPECTRAL48_N_COMPLEX_BANDS = spectral48.SPECTRAL48_N_COMPLEX_BANDS
SPECTRAL48_N_FFT_HARM = spectral48.SPECTRAL48_N_FFT_HARM
SPECTRAL48_N_FFT_SHARP = spectral48.SPECTRAL48_N_FFT_SHARP
SPECTRAL48_N_MELS = spectral48.SPECTRAL48_N_MELS
SPECTRAL48_N_SLOTS = spectral48.SPECTRAL48_N_SLOTS
SPECTRAL48_SR = spectral48.SPECTRAL48_SR
align_spectral48_features_to_beats = spectral48.align_spectral48_features_to_beats
compute_beat_synced_spectral48_features = (
    spectral48.compute_beat_synced_spectral48_features
)
extract_spectral48_frame_features = spectral48.extract_spectral48_frame_features

# Private compat aliases preserved outside __all__ for existing callers.
_IMPULSE_CHANNEL_INDICES = spectral48._IMPULSE_CHANNEL_INDICES
_moving_average_1d = spectral48._moving_average_1d
_song_median_log_mel = spectral48._song_median_log_mel

__all__ = [
    "SPECTRAL48_CACHE_SUFFIX",
    "SPECTRAL48_FEATURE_DIM",
    "SPECTRAL48_HOP_LENGTH",
    "SPECTRAL48_N_COMPLEX_BANDS",
    "SPECTRAL48_N_FFT_HARM",
    "SPECTRAL48_N_FFT_SHARP",
    "SPECTRAL48_N_MELS",
    "SPECTRAL48_N_SLOTS",
    "SPECTRAL48_SR",
    "align_spectral48_features_to_beats",
    "compute_beat_synced_spectral48_features",
    "extract_spectral48_frame_features",
    "main",
]

_AUDIO_EXTENSIONS = (".ogg", ".wav", ".mp3", ".flac")


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for 48-slot spectral sidecar extraction."""
    parser = argparse.ArgumentParser(
        description="Extract beat-synced (n_beats, 48, 32) float16 spectral features."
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
        default="",
        help=(
            "Output sibling file suffix (default: .spectral48.npy, or "
            ".spectral48_44k.npy when --fullband_44k is set)."
        ),
    )
    parser.add_argument(
        "--n_slots_per_beat",
        type=int,
        default=SPECTRAL48_N_SLOTS,
        help="Sub-beat slots per beat (default: 48).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=0,
        help="Target sample rate in Hz (default: 22050, or 44100 with --fullband_44k).",
    )
    parser.add_argument(
        "--hop_length",
        type=int,
        default=0,
        help=(
            "STFT hop length in samples (default: 64 @ 22.05 kHz, or "
            "128 @ 44.1 kHz with --fullband_44k)."
        ),
    )
    parser.add_argument(
        "--fullband_44k",
        action="store_true",
        help=(
            "Extract 48-channel 44.1 kHz full-bandwidth features with dedicated "
            "6-16 kHz hi-hat/air bands (.spectral48_44k.npy)."
        ),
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
        help="Skip songs whose spectral48 sidecar file already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of pending songs to process (0 disables).",
    )
    return parser


def _output_path(audio_path: str, *, cache_suffix: str) -> pathlib.Path:
    """Return sibling spectral48 output path for ``audio_path``."""
    _serde.require_npy_suffix("cache_suffix", cache_suffix)
    return pathlib.Path(audio_path).with_suffix(cache_suffix)


_save_npy_atomic = feature_extract.save_npy_atomic
_load_parsed_chart_json = feature_extract.load_parsed_chart_json


def _has_valid_bpm_segments(pack: prep_models.ParsedSongPack) -> bool:
    """Return True when ``pack`` has non-empty finite positive BPM segments."""
    segments = prep_models.resolve_timing_segments(pack.metadata)
    if not segments:
        return False
    return all(np.isfinite(float(seg.bpm)) and float(seg.bpm) > 0.0 for seg in segments)


def _resolve_song_beat_times(
    pack: prep_models.ParsedSongPack,
) -> tuple[np.ndarray | None, str | None]:
    """Compute song beat-grid timestamps covering the longest chart in ``pack``.

    Returns:
        Tuple ``(beat_times, skip_reason)`` where ``skip_reason`` is non-None
        when the chart pack has invalid/negative BPMs or corrupt timing.
    """
    if not _has_valid_bpm_segments(pack):
        return None, "invalid or non-positive BPM segments"
    song_segments = prep_models.resolve_timing_segments(pack.metadata)
    max_n_beats = 0
    try:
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
            return None, None
        beat_times = slots.beat_times_sec(
            max_n_beats,
            pack.metadata.offset_sec,
            song_segments,
        )
    except (ValueError, ZeroDivisionError) as exc:
        return None, f"invalid beat timing: {exc}"
    if not np.all(np.isfinite(beat_times)):
        return None, "non-finite beat timestamps"
    return beat_times, None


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
        try:
            pack = _load_parsed_chart_json(chart_path)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"SKIP corrupt chart {chart_path}: {exc}", flush=True)
            continue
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


def _process_one_song(
    job: tuple[str, str, str, int, int, int, bool],
) -> tuple[str, tuple[int, ...] | None, float, str | None, bool]:
    """Worker entrypoint for one song extraction."""
    audio_path, chart_path, out_path_str, n_slots, sr, hop_length, fullband = job
    feat_dim = (
        spectral48.SPECTRAL48_44K_FEATURE_DIM if fullband else SPECTRAL48_FEATURE_DIM
    )
    t0 = time.perf_counter()
    try:
        pack = _load_parsed_chart_json(pathlib.Path(chart_path))
        beat_times, skip_reason = _resolve_song_beat_times(pack)
        if skip_reason is not None:
            return audio_path, None, time.perf_counter() - t0, skip_reason, True
        if not pathlib.Path(audio_path).is_file():
            return (
                audio_path,
                None,
                time.perf_counter() - t0,
                "missing audio file",
                True,
            )
        if beat_times is None:
            arr = np.zeros((1, int(n_slots), feat_dim), dtype=np.float16)
        elif fullband:
            arr = spectral48.compute_beat_synced_spectral48_44k_features(
                audio_path,
                beat_times,
                n_slots_per_beat=int(n_slots),
                sr=int(sr),
                hop_length=int(hop_length),
            )
        else:
            arr = compute_beat_synced_spectral48_features(
                audio_path,
                beat_times,
                n_slots_per_beat=int(n_slots),
                sr=int(sr),
                hop_length=int(hop_length),
            )
        _save_npy_atomic(arr, pathlib.Path(out_path_str))
        return (
            audio_path,
            tuple(int(d) for d in arr.shape),
            time.perf_counter() - t0,
            None,
            False,
        )
    except (OSError, ValueError, RuntimeError, EOFError, json.JSONDecodeError) as exc:
        return audio_path, None, time.perf_counter() - t0, str(exc), True


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for batch 48-slot spectral sidecar extraction."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    fullband = bool(args.fullband_44k)
    cache_suffix = (
        str(args.cache_suffix)
        if str(args.cache_suffix)
        else (
            spectral48.SPECTRAL48_44K_CACHE_SUFFIX
            if fullband
            else SPECTRAL48_CACHE_SUFFIX
        )
    )
    sr = (
        int(args.sr)
        if int(args.sr) > 0
        else (spectral48.SPECTRAL48_44K_SR if fullband else SPECTRAL48_SR)
    )
    hop_length = (
        int(args.hop_length)
        if int(args.hop_length) > 0
        else (
            spectral48.SPECTRAL48_44K_HOP_LENGTH if fullband else SPECTRAL48_HOP_LENGTH
        )
    )
    try:
        song_jobs, data_root = _collect_song_jobs(
            training_index_path=args.training_index_path,
            data_dir=args.data_dir,
            split=args.split,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    pending: list[tuple[str, str, str, int, int, int, bool]] = []
    skipped = 0
    for audio_path, chart_path in song_jobs:
        out_path = _output_path(audio_path, cache_suffix=cache_suffix)
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        pending.append(
            (
                audio_path,
                chart_path,
                str(out_path),
                int(args.n_slots_per_beat),
                sr,
                hop_length,
                fullband,
            )
        )
        if args.limit > 0 and len(pending) >= int(args.limit):
            break

    print(
        f"Spectral48 extraction: {len(song_jobs)} songs total, "
        f"{len(pending)} pending, {skipped} skipped "
        f"(sr={sr}, hop={hop_length}, fullband_44k={fullband}, "
        f"suffix={cache_suffix}, workers={args.workers})",
        flush=True,
    )
    if not pending:
        return 0

    started = time.perf_counter()
    skipped_corrupt = 0
    extracted = 0
    workers = max(1, int(args.workers))

    def _log_result(
        idx: int,
        audio_path: str,
        shape: tuple[int, ...] | None,
        dt: float,
        err: str | None,
        was_skipped: bool,
    ) -> None:
        nonlocal skipped_corrupt, extracted
        try:
            label = os.path.relpath(audio_path, data_root)
        except ValueError:
            label = pathlib.Path(audio_path).name
        if was_skipped or err is not None:
            skipped_corrupt += 1
            print(f"[{idx}/{len(pending)}] SKIP {label}: {err}", flush=True)
        else:
            extracted += 1
            print(
                f"[{idx}/{len(pending)}] ok {label} shape={shape} ({dt:.2f}s)",
                flush=True,
            )

    if workers > 1 and len(pending) > 1:
        # Use spawn so native audio/math libraries are never forked across threads.
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=mp_ctx
        ) as pool:
            futures = {pool.submit(_process_one_song, job): job[0] for job in pending}
            for idx, fut in enumerate(
                concurrent.futures.as_completed(futures), start=1
            ):
                audio_path, shape, dt, err, was_skipped = fut.result()
                _log_result(idx, audio_path, shape, dt, err, was_skipped)
    else:
        for idx, job in enumerate(pending, start=1):
            audio_path, shape, dt, err, was_skipped = _process_one_song(job)
            _log_result(idx, audio_path, shape, dt, err, was_skipped)

    elapsed = time.perf_counter() - started
    print(
        f"Done in {elapsed:.1f}s: {extracted}/{len(pending)} extracted, "
        f"{skipped} existing skipped, {skipped_corrupt} invalid/corrupt skipped.",
        flush=True,
    )
    return 0
