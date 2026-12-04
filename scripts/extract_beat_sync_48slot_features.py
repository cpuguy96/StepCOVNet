"""Precompute beat-phase-synced 48-slot multi-resolution spectral sidecar features.

Extracts 32-channel ``(n_beats, 48, 32)`` ``float16`` ``*.spectral48.npy``
tensors sampled at exact beat-synchronous 48-slot timestamps from
``sr=22050``, ``hop_length=64`` (~2.9 ms) multi-resolution STFTs
(``n_fft=512`` transient/phase + ``n_fft=2048`` harmonic).

Usage:
    python scripts/extract_beat_sync_48slot_features.py \\
        --training_index_path=data/final_data/training_index.json \\
        --skip_existing --workers=4
    python scripts/extract_beat_sync_48slot_features.py \\
        --data_dir=data/literature_fraxtil_orig --skip_existing
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from stepcovnet import _serde
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddcl import slots
from stepcovnet.ddcl.spectral48 import (
    _IMPULSE_CHANNEL_INDICES as _IMPULSE_CHANNEL_INDICES,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_CACHE_SUFFIX as SPECTRAL48_CACHE_SUFFIX,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_FEATURE_DIM as SPECTRAL48_FEATURE_DIM,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_HOP_LENGTH as SPECTRAL48_HOP_LENGTH,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_N_COMPLEX_BANDS as SPECTRAL48_N_COMPLEX_BANDS,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_N_FFT_HARM as SPECTRAL48_N_FFT_HARM,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_N_FFT_SHARP as SPECTRAL48_N_FFT_SHARP,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_N_MELS as SPECTRAL48_N_MELS,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_N_SLOTS as SPECTRAL48_N_SLOTS,
)
from stepcovnet.ddcl.spectral48 import (
    SPECTRAL48_SR as SPECTRAL48_SR,
)
from stepcovnet.ddcl.spectral48 import (
    _moving_average_1d as _moving_average_1d,
)
from stepcovnet.ddcl.spectral48 import (
    _song_median_log_mel as _song_median_log_mel,
)
from stepcovnet.ddcl.spectral48 import (
    align_spectral48_features_to_beats as align_spectral48_features_to_beats,
)
from stepcovnet.ddcl.spectral48 import (
    compute_beat_synced_spectral48_features as compute_beat_synced_spectral48_features,
)
from stepcovnet.ddcl.spectral48 import (
    extract_spectral48_frame_features as extract_spectral48_frame_features,
)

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
        default=SPECTRAL48_CACHE_SUFFIX,
        help="Output sibling file suffix (default: .spectral48.npy).",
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
        default=SPECTRAL48_SR,
        help="Target sample rate in Hz (default: 22050).",
    )
    parser.add_argument(
        "--hop_length",
        type=int,
        default=SPECTRAL48_HOP_LENGTH,
        help="STFT hop length in samples (default: 64, ~2.9ms @ 22050Hz).",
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


def _save_npy_atomic(array: np.ndarray, out_path: pathlib.Path) -> None:
    """Write ``array`` atomically to ``out_path`` in ``.npy`` format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp.npy",
        dir=str(out_path.parent),
    )
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        np.save(tmp_path, array)
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_parsed_chart_json(chart_path: pathlib.Path) -> prep_models.ParsedSongPack:
    """Load one ``*.chart.json`` pack."""
    data = _serde.load_versioned_json(chart_path, prep_constants.SCHEMA_VERSION)
    return prep_models.ParsedSongPack.from_dict(data)


def _has_valid_bpm_segments(pack: prep_models.ParsedSongPack) -> bool:
    """Return True when ``pack`` has non-empty finite positive BPM segments."""
    segments = pack.metadata.bpm_segments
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
    max_n_beats = 0
    try:
        for chart in pack.charts:
            times = np.asarray(chart.times_sec, dtype=np.float64)
            if times.size <= 0:
                continue
            n_beats = slots.times_to_slot_matrix(
                times,
                pack.metadata.offset_sec,
                pack.metadata.bpm_segments,
            ).shape[0]
            if n_beats > max_n_beats:
                max_n_beats = n_beats
        if max_n_beats <= 0:
            return None, None
        beat_times = slots.beat_times_sec(
            max_n_beats,
            pack.metadata.offset_sec,
            pack.metadata.bpm_segments,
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
    for name in (audio_filename, music_filename):
        if name:
            cand = chart_path.parent / pathlib.Path(name).name
            if cand.is_file():
                return cand
    stem = chart_path.name.removesuffix(".chart.json")
    for ext in _AUDIO_EXTENSIONS:
        cand = chart_path.parent / f"{stem}{ext}"
        if cand.is_file():
            return cand
    for ext in _AUDIO_EXTENSIONS:
        matches = sorted(chart_path.parent.glob(f"*{ext}"))
        if matches:
            return matches[0]
    return None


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
    job: tuple[str, str, str, int, int, int],
) -> tuple[str, tuple[int, ...] | None, float, str | None, bool]:
    """Worker entrypoint for one song extraction."""
    audio_path, chart_path, out_path_str, n_slots, sr, hop_length = job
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
            arr = np.zeros((1, int(n_slots), SPECTRAL48_FEATURE_DIM), dtype=np.float16)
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


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for batch 48-slot spectral sidecar extraction."""
    args = _build_parser().parse_args(argv)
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
                int(args.n_slots_per_beat),
                int(args.sr),
                int(args.hop_length),
            )
        )
        if args.limit > 0 and len(pending) >= int(args.limit):
            break

    print(
        f"Spectral48 extraction: {len(song_jobs)} songs total, "
        f"{len(pending)} pending, {skipped} skipped "
        f"(sr={args.sr}, hop={args.hop_length}, suffix={args.cache_suffix}, "
        f"workers={args.workers})",
        flush=True,
    )
    if not pending:
        return 0

    started = time.perf_counter()
    skipped_corrupt = 0
    extracted = 0
    workers = max(1, int(args.workers))
    if workers > 1 and len(pending) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_process_one_song, pending))
    else:
        results = [_process_one_song(job) for job in pending]

    for idx, (audio_path, shape, dt, err, was_skipped) in enumerate(results, start=1):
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

    elapsed = time.perf_counter() - started
    print(
        f"Done in {elapsed:.1f}s: {extracted}/{len(pending)} extracted, "
        f"{skipped} existing skipped, {skipped_corrupt} invalid/corrupt skipped.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
