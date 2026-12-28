"""CLI module for beat-phase-synced 48-slot SuperFlux sidecar extraction."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import time
from collections.abc import Sequence

import numpy as np

from stepcovnet.core import serde as _serde
from stepcovnet.dataset_prep import feature_extract
from stepcovnet.slot48 import (
    spectral48_extract_cli,
    stems48_extract_cli,
    superflux48,
)


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for 48-slot ``superflux48`` sidecar extraction."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract beat-synced (n_beats, 48, 4) float16 vibrato-immune "
            "SuperFlux onset features."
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
        default=superflux48.SUPERFLUX48_CACHE_SUFFIX,
        help="Output sibling file suffix (default: .superflux48.npy).",
    )
    parser.add_argument(
        "--n_slots_per_beat",
        type=int,
        default=superflux48.SUPERFLUX48_N_SLOTS,
        help="Sub-beat slots per beat (default: 48).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel CPU worker processes (default: min(8, cpu_count)).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip songs whose superflux48 sidecar file already exists.",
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


def _process_one_song_worker(
    task: tuple[str, str, str, int],
) -> tuple[str, tuple[int, ...] | None, float, str | None]:
    """Extract and atomically write ``superflux48`` for one song."""
    audio_path, chart_path, out_path_str, n_slots = task
    out_path = pathlib.Path(out_path_str)
    t0 = time.perf_counter()
    try:
        pack = feature_extract.load_parsed_chart_json(pathlib.Path(chart_path))
        beat_times, skip_reason = spectral48_extract_cli._resolve_song_beat_times(pack)
        if skip_reason is not None:
            return audio_path, None, time.perf_counter() - t0, skip_reason
        if not pathlib.Path(audio_path).is_file():
            return audio_path, None, time.perf_counter() - t0, "missing audio file"
        if beat_times is None:
            arr = np.zeros(
                (1, int(n_slots), superflux48.SUPERFLUX48_FEATURE_DIM),
                dtype=np.float16,
            )
        else:
            arr = superflux48.compute_beat_synced_superflux48_features(
                audio_path,
                beat_times,
                n_slots_per_beat=int(n_slots),
                device="cpu",
            )
        feature_extract.save_npy_atomic(arr, out_path)
        return (
            audio_path,
            tuple(int(d) for d in arr.shape),
            time.perf_counter() - t0,
            None,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        EOFError,
        json.JSONDecodeError,
    ) as exc:
        return audio_path, None, time.perf_counter() - t0, str(exc)


def main(argv: Sequence[str] | None = None) -> int:
    """Run batch beat-synced ``superflux48`` sidecar extraction."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    cache_suffix = str(args.cache_suffix)
    _serde.require_npy_suffix("cache_suffix", cache_suffix)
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

    pending: list[tuple[str, str, str, int]] = []
    skipped = 0
    n_slots = int(args.n_slots_per_beat)
    for audio_path, chart_path in song_jobs:
        out_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        pending.append((audio_path, chart_path, str(out_path), n_slots))
        if int(args.limit) > 0 and len(pending) >= int(args.limit):
            break

    workers = max(1, int(args.workers))
    print(
        f"[superflux48] total={len(song_jobs)} skipped={skipped} "
        f"pending={len(pending)} workers={workers} suffix={cache_suffix}",
        flush=True,
    )
    if not pending:
        return 0

    t_all = time.perf_counter()
    extracted = 0
    skipped_corrupt = 0

    def _report(
        idx: int,
        audio_path: str,
        shape: tuple[int, ...] | None,
        dt: float,
        err: str | None,
    ) -> None:
        nonlocal extracted, skipped_corrupt
        try:
            label = os.path.relpath(audio_path, data_root)
        except ValueError:
            label = pathlib.Path(audio_path).name
        if err is not None:
            skipped_corrupt += 1
            print(
                f"[superflux48 {idx}/{len(pending)}] SKIP {label}: {err}",
                flush=True,
            )
            return
        extracted += 1
        if idx % 100 == 0 or idx == len(pending) or idx <= 3:
            elapsed = time.perf_counter() - t_all
            rate = elapsed / max(extracted + skipped_corrupt, 1)
            eta = rate * (len(pending) - idx)
            print(
                f"[superflux48 {idx:4d}/{len(pending)}] ok {label} "
                f"shape={shape} ({dt:.2f}s, avg={rate:.2f}s/song, eta={eta:.0f}s)",
                flush=True,
            )

    if workers == 1:
        for idx, task in enumerate(pending, start=1):
            a_p, shape, dt, err = _process_one_song_worker(task)
            _report(idx, a_p, shape, dt, err)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for idx, (a_p, shape, dt, err) in enumerate(
                pool.map(_process_one_song_worker, pending, chunksize=4), start=1
            ):
                _report(idx, a_p, shape, dt, err)

    elapsed = time.perf_counter() - t_all
    print(
        f"[superflux48] DONE in {elapsed:.1f}s: {extracted}/{len(pending)} extracted, "
        f"{skipped} existing skipped, {skipped_corrupt} invalid/corrupt skipped.",
        flush=True,
    )
    return 0


__all__ = ["main"]
