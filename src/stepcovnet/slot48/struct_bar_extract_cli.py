"""Precompute ``*.struct_bar.npy`` ``(n_beats, 14)`` float16 sidecars from MuQ + stems48_44k."""

from __future__ import annotations

import argparse
import collections.abc as cabc
import concurrent.futures
import os
import pathlib
import sys
import time

import numpy as np

from stepcovnet.dataset_prep import (
    feature_extract,
)
from stepcovnet.slot48 import (
    spectral48_extract_cli,
    stems48_extract_cli,
    structure,
)

_DEFAULT_MAX_WORKERS = 8


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``extract_struct_bar_features``."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract beat-aligned (n_beats, 14) float16 whole-song structural "
            "sidecars from .muq.npy and .stems48_44k.npy (never .mert.npy)."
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
        "--audio_paths",
        nargs="+",
        default=[],
        help="Direct audio file paths (must match --chart_paths length).",
    )
    parser.add_argument(
        "--chart_paths",
        nargs="+",
        default=[],
        help="Direct .chart.json file paths (must match --audio_paths length).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="",
        help="Optional output directory override (default: sibling of audio file).",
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
        "--muq_suffix",
        type=str,
        default=structure.STRUCT_MUQ_CACHE_SUFFIX,
        help="Input MuQ frame-level SSL suffix (default: .muq.npy).",
    )
    parser.add_argument(
        "--stems_suffix",
        type=str,
        default=structure.STRUCT_STEMS_CACHE_SUFFIX,
        help="Input HDemucs stems sidecar suffix (default: .stems48_44k.npy).",
    )
    parser.add_argument(
        "--cache_suffix",
        type=str,
        default=structure.STRUCT_BAR_CACHE_SUFFIX,
        help="Output structural sidecar suffix (default: .struct_bar.npy).",
    )
    parser.add_argument(
        "--muq_fps",
        type=float,
        default=structure.STRUCT_MUQ_FPS,
        help="Frame rate of MuQ sidecar in Hz (default: 100.0).",
    )
    parser.add_argument(
        "--causal",
        action="store_true",
        help="Compute causal self-similarity and energy percentiles.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip songs whose output sidecar already exists.",
    )
    parser.add_argument(
        "--skip_missing_inputs",
        action="store_true",
        help="Skip songs missing required .muq.npy or .stems48_44k.npy sidecars.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help=(
            "Parallel worker processes (0 = auto up to 8 CPU cores, "
            "1 = sequential in-process)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on songs processed (0 = all).",
    )
    return parser


def resolve_output_path(
    audio_path: str, cache_suffix: str, out_dir: str
) -> pathlib.Path:
    """Resolve output sidecar path for ``audio_path``."""
    base = pathlib.Path(audio_path)
    if out_dir:
        return pathlib.Path(out_dir) / base.with_suffix(cache_suffix).name
    return base.with_suffix(cache_suffix)


def resolve_num_workers(requested: int, n_jobs: int) -> int:
    """Resolve effective worker process count from CLI flag and pending job count."""
    if n_jobs <= 1:
        return 1
    req = int(requested)
    if req < 0:
        raise ValueError(f"--workers must be >= 0, got {requested}")
    if req == 0:
        return min(max(1, os.cpu_count() or 1), _DEFAULT_MAX_WORKERS, n_jobs)
    return min(req, n_jobs)


def _init_worker() -> None:
    """Clamp per-worker BLAS threading to prevent CPU oversubscription."""
    for env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(env_key, "1")


def _process_one_song(
    audio_path: str,
    chart_path: str,
    out_path_str: str,
    muq_suffix: str,
    stems_suffix: str,
    muq_fps: float,
    causal: bool,
    skip_missing_inputs: bool,
) -> tuple[str, str]:
    """Extract and atomically write one song's ``.struct_bar.npy`` sidecar."""
    out_path = pathlib.Path(out_path_str)
    t0 = time.perf_counter()
    try:
        if skip_missing_inputs:
            base = pathlib.Path(audio_path)
            if (
                not base.with_suffix(muq_suffix).is_file()
                or not base.with_suffix(stems_suffix).is_file()
            ):
                return "skipped", f"[SKIP] {audio_path}: missing muq or stems48 input"
        pack = feature_extract.load_parsed_chart_json(pathlib.Path(chart_path))
        beat_times, skip_reason = spectral48_extract_cli._resolve_song_beat_times(  # noqa: SLF001
            pack
        )
        if skip_reason is not None:
            return "skipped", f"[SKIP] {audio_path}: {skip_reason}"
        if beat_times is None:
            arr = np.zeros((1, structure.STRUCT_BAR_DIM), dtype=np.float16)
        else:
            arr = structure.extract_song_struct_bar_sidecar(
                audio_path,
                beat_times,
                muq_suffix=muq_suffix,
                stems_suffix=stems_suffix,
                muq_fps=muq_fps,
                causal=causal,
            )
        feature_extract.save_npy_atomic(arr, out_path)
        dt = time.perf_counter() - t0
        return (
            "written",
            f"[OK] {out_path.name} shape={tuple(int(d) for d in arr.shape)} "
            f"dtype={arr.dtype} ({dt:.3f}s)",
        )
    except Exception as exc:  # noqa: BLE001
        return "failed", f"[ERR] {audio_path}: {exc}"


def _collect_jobs(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.audio_paths or args.chart_paths:
        if len(args.audio_paths) != len(args.chart_paths):
            raise ValueError("--audio_paths and --chart_paths must have equal length.")
        return list(zip(args.audio_paths, args.chart_paths, strict=True))
    jobs, _ = stems48_extract_cli._collect_song_jobs(  # noqa: SLF001
        training_index_paths=args.training_index_paths,
        data_dir=args.data_dir,
        split=args.split,
        include_bundles=args.include_bundles,
        exclude_bundles=args.exclude_bundles,
    )
    return list(jobs)


def main(argv: cabc.Sequence[str] | None = None) -> int:
    """Run ``.struct_bar.npy`` sidecar extraction CLI."""
    args = build_parser().parse_args(argv)
    if "mert" in str(args.muq_suffix).lower():
        raise ValueError(
            f"struct_bar must use .muq.npy (not MERT); got {args.muq_suffix!r}"
        )
    jobs = _collect_jobs(args)
    if args.limit > 0:
        jobs = jobs[: int(args.limit)]
    if args.out_dir:
        pathlib.Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    written = 0
    skipped = 0
    failed = 0
    pending: list[tuple[str, str, str]] = []
    for audio_path, chart_path in jobs:
        out_path = resolve_output_path(audio_path, args.cache_suffix, args.out_dir)
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        pending.append((audio_path, chart_path, str(out_path)))

    num_workers = resolve_num_workers(int(args.workers), len(pending))
    muq_fps = float(args.muq_fps)
    causal = bool(args.causal)
    skip_missing = bool(args.skip_missing_inputs)

    def _record(status: str, message: str) -> None:
        nonlocal written, skipped, failed
        if status == "written":
            written += 1
            print(message, flush=True)
        elif status == "skipped":
            skipped += 1
            print(message, flush=True)
        else:
            failed += 1
            print(message, file=sys.stderr, flush=True)

    if num_workers <= 1:
        for audio_path, chart_path, out_path_str in pending:
            status, message = _process_one_song(
                audio_path,
                chart_path,
                out_path_str,
                args.muq_suffix,
                args.stems_suffix,
                muq_fps,
                causal,
                skip_missing,
            )
            _record(status, message)
    else:
        print(
            f"Processing {len(pending)} songs with workers={num_workers}...",
            flush=True,
        )
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
        ) as pool:
            futures = [
                pool.submit(
                    _process_one_song,
                    audio_path,
                    chart_path,
                    out_path_str,
                    args.muq_suffix,
                    args.stems_suffix,
                    muq_fps,
                    causal,
                    skip_missing,
                )
                for audio_path, chart_path, out_path_str in pending
            ]
            for fut in concurrent.futures.as_completed(futures):
                status, message = fut.result()
                _record(status, message)

    total_s = time.perf_counter() - t_start
    print(
        f"Done: written={written} skipped={skipped} failed={failed} "
        f"workers={num_workers} total={total_s:.3f}s",
        flush=True,
    )
    return 1 if failed > 0 else 0


__all__ = ["build_parser", "main", "resolve_num_workers", "resolve_output_path"]
