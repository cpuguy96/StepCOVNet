#!/usr/bin/env python3
"""Precompute ``*.struct_bar.npy`` ``(n_beats, 14)`` float16 sidecars from MuQ + stems48_44k."""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from collections.abc import Sequence

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stepcovnet.dataset_prep import (  # noqa: E402
    feature_extract,
    spectral48_extract_cli,
    stems48_extract_cli,
)
from stepcovnet.slot48 import structure  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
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
        "--limit",
        type=int,
        default=0,
        help="Optional cap on songs processed (0 = all).",
    )
    return parser


def _resolve_output_path(
    audio_path: str, cache_suffix: str, out_dir: str
) -> pathlib.Path:
    base = pathlib.Path(audio_path)
    if out_dir:
        return pathlib.Path(out_dir) / base.with_suffix(cache_suffix).name
    return base.with_suffix(cache_suffix)


def _collect_jobs(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.audio_paths or args.chart_paths:
        if len(args.audio_paths) != len(args.chart_paths):
            raise ValueError("--audio_paths and --chart_paths must have equal length.")
        return list(zip(args.audio_paths, args.chart_paths, strict=True))
    jobs, _ = stems48_extract_cli._collect_song_jobs(
        training_index_paths=args.training_index_paths,
        data_dir=args.data_dir,
        split=args.split,
        include_bundles=args.include_bundles,
        exclude_bundles=args.exclude_bundles,
    )
    return list(jobs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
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
    for audio_path, chart_path in jobs:
        out_path = _resolve_output_path(audio_path, args.cache_suffix, args.out_dir)
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        t0 = time.perf_counter()
        try:
            pack = feature_extract.load_parsed_chart_json(pathlib.Path(chart_path))
            beat_times, skip_reason = spectral48_extract_cli._resolve_song_beat_times(
                pack
            )
            if skip_reason is not None:
                skipped += 1
                print(f"[SKIP] {audio_path}: {skip_reason}", flush=True)
                continue
            if beat_times is None:
                arr = np.zeros((1, structure.STRUCT_BAR_DIM), dtype=np.float16)
            else:
                arr = structure.extract_song_struct_bar_sidecar(
                    audio_path,
                    beat_times,
                    muq_suffix=args.muq_suffix,
                    stems_suffix=args.stems_suffix,
                    muq_fps=float(args.muq_fps),
                    causal=bool(args.causal),
                )
            feature_extract.save_npy_atomic(arr, out_path)
            dt = time.perf_counter() - t0
            written += 1
            print(
                f"[OK] {out_path.name} shape={tuple(int(d) for d in arr.shape)} "
                f"dtype={arr.dtype} ({dt:.3f}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[ERR] {audio_path}: {exc}", file=sys.stderr, flush=True)

    total_s = time.perf_counter() - t_start
    print(
        f"Done: written={written} skipped={skipped} failed={failed} total={total_s:.3f}s",
        flush=True,
    )
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
