"""CLI module for beat-phase-synced 48-slot vocal-free accompaniment HPSS extraction."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import time
from collections.abc import Sequence

import numpy as np
import torch

from stepcovnet.core import serde as _serde
from stepcovnet.dataset_prep import feature_extract
from stepcovnet.slot48 import (
    accomp_hpss48,
    spectral48_extract_cli,
    stems48,
    stems48_extract_cli,
)


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for 48-slot ``accomp_hpss48`` sidecar extraction."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract beat-synced (n_beats, 48, 4) float16 vocal-free "
            "accompaniment HPSS percussive features."
        )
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
        default=accomp_hpss48.ACCOMP_HPSS48_CACHE_SUFFIX,
        help="Output sibling file suffix (default: .accomp_hpss48.npy).",
    )
    parser.add_argument(
        "--n_slots_per_beat",
        type=int,
        default=accomp_hpss48.ACCOMP_HPSS48_N_SLOTS,
        help="Sub-beat slots per beat (default: 48).",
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
        help="Skip songs whose accomp_hpss48 sidecar file already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of pending songs to process (0 disables).",
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=0,
        help="Zero-based shard index when splitting songs across workers (default: 0).",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Total number of deterministic song shards (default: 1).",
    )
    return parser


def _resolve_device(raw_device: str) -> torch.device:
    req = str(raw_device).strip().lower()
    if req in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _prefetch_song_inputs(
    audio_path: str,
    chart_path: str,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Decode chart beat times and 44.1 kHz stereo audio on a CPU worker thread."""
    try:
        pack = feature_extract.load_parsed_chart_json(pathlib.Path(chart_path))
        beat_times, skip_reason = spectral48_extract_cli._resolve_song_beat_times(pack)
        if skip_reason is not None:
            return None, None, skip_reason
        if not pathlib.Path(audio_path).is_file():
            return None, None, "missing audio file"
        if beat_times is None:
            return None, None, None
        stereo_44k = stems48._load_stereo_44k(audio_path)
        return beat_times, stereo_44k, None
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        EOFError,
        json.JSONDecodeError,
    ) as exc:
        return None, None, str(exc)


def _process_one_song(
    *,
    audio_path: str,
    chart_path: str,
    out_path: pathlib.Path,
    n_slots: int,
    device: torch.device,
    batch_chunks: int,
    prefetched: tuple[np.ndarray | None, np.ndarray | None, str | None] | None = None,
) -> tuple[tuple[int, ...] | None, float, str | None]:
    """Run ``accomp_hpss48`` extraction for one song and write sidecar atomically."""
    t0 = time.perf_counter()
    try:
        if prefetched is None:
            beat_times, stereo_44k, skip_reason = _prefetch_song_inputs(
                audio_path, chart_path
            )
        else:
            beat_times, stereo_44k, skip_reason = prefetched
        if skip_reason is not None:
            return None, time.perf_counter() - t0, skip_reason
        if beat_times is None:
            arr = np.zeros(
                (1, int(n_slots), accomp_hpss48.ACCOMP_HPSS48_FEATURE_DIM),
                dtype=np.float16,
            )
        else:
            arr = accomp_hpss48.compute_beat_synced_accomp_hpss48_features(
                audio_path,
                beat_times,
                n_slots_per_beat=int(n_slots),
                y=stereo_44k,
                y_sr=stems48.STEMS48_SEP_SR,
                device=device,
                batch_chunks=int(batch_chunks),
            )
        feature_extract.save_npy_atomic(arr, out_path)
        return tuple(int(d) for d in arr.shape), time.perf_counter() - t0, None
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        EOFError,
        json.JSONDecodeError,
    ) as exc:
        return None, time.perf_counter() - t0, str(exc)


def main(argv: Sequence[str] | None = None) -> int:
    """Run batch beat-synced ``accomp_hpss48`` sidecar extraction."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    cache_suffix = str(args.cache_suffix)
    _serde.require_npy_suffix("cache_suffix", cache_suffix)
    device = _resolve_device(str(args.device))
    try:
        song_jobs, data_root = stems48_extract_cli._collect_song_jobs(
            training_index_paths=args.training_index_paths,
            data_dir=str(args.data_dir),
            split=str(args.split),
            include_bundles=args.include_bundles,
            exclude_bundles=args.exclude_bundles,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    num_shards = int(args.num_shards)
    shard_index = int(args.shard_index)
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise SystemExit(
            f"Invalid shard configuration: shard_index={shard_index}, num_shards={num_shards}"
        )
    if num_shards > 1:
        song_jobs = [
            job
            for j_idx, job in enumerate(song_jobs)
            if j_idx % num_shards == shard_index
        ]

    pending: list[tuple[str, str, pathlib.Path]] = []
    skipped = 0
    for audio_path, chart_path in song_jobs:
        out_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        pending.append((audio_path, chart_path, out_path))
        if int(args.limit) > 0 and len(pending) >= int(args.limit):
            break

    print(
        f"[accomp_hpss48] total={len(song_jobs)} skipped={skipped} "
        f"pending={len(pending)} device={device} suffix={cache_suffix} "
        f"batch_chunks={args.batch_chunks}",
        flush=True,
    )
    if not pending:
        return 0

    t_all = time.perf_counter()
    extracted = 0
    skipped_corrupt = 0
    prefetch_depth = 2
    with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_depth) as pool:
        inflight: list[
            tuple[
                str,
                str,
                pathlib.Path,
                concurrent.futures.Future[
                    tuple[np.ndarray | None, np.ndarray | None, str | None]
                ],
            ]
        ] = []
        next_submit = 0
        while next_submit < min(prefetch_depth, len(pending)):
            a_p, c_p, o_p = pending[next_submit]
            inflight.append(
                (a_p, c_p, o_p, pool.submit(_prefetch_song_inputs, a_p, c_p))
            )
            next_submit += 1

        idx = 0
        while inflight:
            audio_path, chart_path, out_path, fut = inflight.pop(0)
            if next_submit < len(pending):
                a_p, c_p, o_p = pending[next_submit]
                inflight.append(
                    (a_p, c_p, o_p, pool.submit(_prefetch_song_inputs, a_p, c_p))
                )
                next_submit += 1
            idx += 1
            prefetched = fut.result()
            shape, dt, err = _process_one_song(
                audio_path=audio_path,
                chart_path=chart_path,
                out_path=out_path,
                n_slots=int(args.n_slots_per_beat),
                device=device,
                batch_chunks=int(args.batch_chunks),
                prefetched=prefetched,
            )
            try:
                label = os.path.relpath(audio_path, data_root)
            except ValueError:
                label = pathlib.Path(audio_path).name
            if err is not None:
                skipped_corrupt += 1
                print(
                    f"[accomp_hpss48 {idx}/{len(pending)}] SKIP {label}: {err}",
                    flush=True,
                )
            else:
                extracted += 1
                if idx % 25 == 0 or idx == len(pending) or idx <= 5:
                    elapsed = time.perf_counter() - t_all
                    rate = elapsed / max(extracted + skipped_corrupt, 1)
                    eta = rate * (len(pending) - idx)
                    print(
                        f"[accomp_hpss48 {idx:4d}/{len(pending)}] ok {label} "
                        f"shape={shape} ({dt:.2f}s, avg={rate:.2f}s/song, eta={eta:.0f}s)",
                        flush=True,
                    )
    elapsed = time.perf_counter() - t_all
    print(
        f"[accomp_hpss48] DONE in {elapsed:.1f}s: {extracted}/{len(pending)} extracted, "
        f"{skipped} existing skipped, {skipped_corrupt} invalid/corrupt skipped.",
        flush=True,
    )
    return 0


__all__ = ["main"]
