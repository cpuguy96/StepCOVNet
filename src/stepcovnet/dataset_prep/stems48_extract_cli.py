"""CLI module for beat-phase-synced 48-slot 4-stem (HDemucs) extraction."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from collections.abc import Sequence

import numpy as np
import torch

from stepcovnet.core import serde as _serde
from stepcovnet.dataset_prep import (
    feature_extract,
    spectral48_extract_cli,
    training_index,
)
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import stems48

_AUDIO_EXTENSIONS = (".ogg", ".wav", ".mp3", ".flac")


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for 48-slot 4-stem sidecar extraction."""
    parser = argparse.ArgumentParser(
        description="Extract beat-synced (n_beats, 48, 24) float16 4-stem features."
    )
    parser.add_argument(
        "--training_index_paths",
        nargs="+",
        default=[],
        help="One or more training_index.json paths or prepared data roots.",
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
        help="Manifest split filter (default: all).",
    )
    parser.add_argument(
        "--include_bundles",
        nargs="*",
        default=[],
        help="Optional normalized_bundle whitelist.",
    )
    parser.add_argument(
        "--exclude_bundles",
        nargs="*",
        default=[],
        help="Optional normalized_bundle blacklist.",
    )
    parser.add_argument(
        "--cache_suffix",
        type=str,
        default="",
        help=(
            "Output sibling file suffix (default: .stems48.npy, or "
            ".stems48_44k.npy when --fullband_44k is set)."
        ),
    )
    parser.add_argument(
        "--n_slots_per_beat",
        type=int,
        default=stems48.STEMS48_N_SLOTS,
        help="Sub-beat slots per beat (default: 48).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=0,
        help="Target analysis sample rate in Hz (default: 22050, or 44100 with --fullband_44k).",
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
            "Keep HDemucs stems at native 44.1 kHz and append 12 kick/snare/hi-hat "
            "drum-subband channels (36 ch total, .stems48_44k.npy)."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--batch_chunks",
        type=int,
        default=8,
        help="Chunk batch size for HDemucs overlap-add separation (default: 8).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip songs whose stems48 sidecar file already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of pending songs to process (0 disables).",
    )
    return parser


def _resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI ``--device`` string into a torch.device."""
    raw = str(device_arg).strip().lower()
    if raw in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def _collect_song_jobs(
    *,
    training_index_paths: Sequence[str],
    data_dir: str,
    split: str,
    include_bundles: Sequence[str],
    exclude_bundles: Sequence[str],
) -> tuple[list[tuple[str, str]], str]:
    """Collect unique ``(audio_path, chart_json_path)`` pairs across manifests."""
    inc_set = {str(b).strip() for b in include_bundles if str(b).strip()}
    exc_set = {str(b).strip() for b in exclude_bundles if str(b).strip()}
    jobs_by_audio: dict[str, str] = {}
    first_root = ""

    for idx_ref in training_index_paths:
        ref = str(idx_ref).strip()
        if not ref:
            continue
        index_path, _ = training_index.locate_training_index(ref)
        if index_path is None:
            raise ValueError(f"training_index.json not found under {ref!r}")
        index = training_index.load_training_index(index_path)
        data_root = training_index.resolve_output_dir(index, index_path)
        if not first_root:
            first_root = str(data_root)
        split_filter = None if split == "all" else split
        for entry in index.entries:
            if split_filter is not None and entry.split != split_filter:
                continue
            bundle = str(entry.normalized_bundle)
            if inc_set and bundle not in inc_set:
                continue
            if bundle in exc_set:
                continue
            audio_p = str(data_root / entry.audio_relpath)
            chart_p = str(
                prep_models.chart_json_path(
                    data_root, entry.normalized_bundle, entry.normalized_id
                )
            )
            jobs_by_audio.setdefault(audio_p, chart_p)

    if jobs_by_audio:
        return sorted(jobs_by_audio.items(), key=lambda item: item[0]), first_root

    dir_ref = str(data_dir).strip()
    if training_index_paths and not dir_ref:
        return [], first_root or "."
    if not dir_ref:
        raise ValueError("Provide --training_index_paths or --data_dir.")

    return spectral48_extract_cli._collect_song_jobs(
        training_index_path="",
        data_dir=dir_ref,
        split=split,
    )


def _process_one_song(
    *,
    audio_path: str,
    chart_path: str,
    out_path: pathlib.Path,
    n_slots: int,
    sr: int,
    hop_length: int,
    device: torch.device,
    batch_chunks: int,
    fullband: bool = False,
) -> tuple[tuple[int, ...] | None, float, str | None]:
    """Run stems48 extraction for one song and write sidecar atomically."""
    feat_dim = (
        stems48.STEMS48_44K_FEATURE_DIM if fullband else stems48.STEMS48_FEATURE_DIM
    )
    t0 = time.perf_counter()
    try:
        pack = feature_extract.load_parsed_chart_json(pathlib.Path(chart_path))
        beat_times, skip_reason = spectral48_extract_cli._resolve_song_beat_times(pack)
        if skip_reason is not None:
            return None, time.perf_counter() - t0, skip_reason
        if not pathlib.Path(audio_path).is_file():
            return None, time.perf_counter() - t0, "missing audio file"
        if beat_times is None:
            arr = np.zeros((1, int(n_slots), feat_dim), dtype=np.float16)
        elif fullband:
            arr = stems48.compute_beat_synced_stems48_44k_features(
                audio_path,
                beat_times,
                n_slots_per_beat=int(n_slots),
                sr=int(sr),
                hop_length=int(hop_length),
                device=device,
                batch_chunks=int(batch_chunks),
            )
        else:
            arr = stems48.compute_beat_synced_stems48_features(
                audio_path,
                beat_times,
                n_slots_per_beat=int(n_slots),
                sr=int(sr),
                hop_length=int(hop_length),
                device=device,
                batch_chunks=int(batch_chunks),
            )
        feature_extract.save_npy_atomic(arr, out_path)
        return tuple(int(d) for d in arr.shape), time.perf_counter() - t0, None
    except (OSError, ValueError, RuntimeError, EOFError, json.JSONDecodeError) as exc:
        return None, time.perf_counter() - t0, str(exc)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for batch 48-slot 4-stem sidecar extraction."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    fullband = bool(args.fullband_44k)
    cache_suffix = (
        str(args.cache_suffix)
        if str(args.cache_suffix)
        else (
            stems48.STEMS48_44K_CACHE_SUFFIX
            if fullband
            else stems48.STEMS48_CACHE_SUFFIX
        )
    )
    sr = (
        int(args.sr)
        if int(args.sr) > 0
        else (stems48.STEMS48_44K_SR if fullband else stems48.STEMS48_SR)
    )
    hop_length = (
        int(args.hop_length)
        if int(args.hop_length) > 0
        else (
            stems48.STEMS48_44K_HOP_LENGTH if fullband else stems48.STEMS48_HOP_LENGTH
        )
    )
    _serde.require_npy_suffix("cache_suffix", cache_suffix)
    device = _resolve_device(args.device)
    try:
        song_jobs, data_root = _collect_song_jobs(
            training_index_paths=args.training_index_paths,
            data_dir=args.data_dir,
            split=args.split,
            include_bundles=args.include_bundles,
            exclude_bundles=args.exclude_bundles,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    pending: list[tuple[str, str, pathlib.Path]] = []
    skipped = 0
    for audio_path, chart_path in song_jobs:
        out_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        pending.append((audio_path, chart_path, out_path))
        if args.limit > 0 and len(pending) >= int(args.limit):
            break

    print(
        f"Stems48 extraction: {len(song_jobs)} songs total, "
        f"{len(pending)} pending, {skipped} skipped "
        f"(device={device}, sr={sr}, hop={hop_length}, fullband_44k={fullband}, "
        f"suffix={cache_suffix}, batch_chunks={args.batch_chunks})",
        flush=True,
    )
    if not pending:
        return 0

    started = time.perf_counter()
    extracted = 0
    skipped_corrupt = 0
    for idx, (audio_path, chart_path, out_path) in enumerate(pending, start=1):
        shape, dt, err = _process_one_song(
            audio_path=audio_path,
            chart_path=chart_path,
            out_path=out_path,
            n_slots=int(args.n_slots_per_beat),
            sr=sr,
            hop_length=hop_length,
            device=device,
            batch_chunks=int(args.batch_chunks),
            fullband=fullband,
        )
        try:
            label = os.path.relpath(audio_path, data_root)
        except ValueError:
            label = pathlib.Path(audio_path).name
        if err is not None:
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


__all__ = ["main"]
