"""Precompute 50 Hz Beat This! frame activations beside song audio files.

Extracts ``[beat_prob, downbeat_prob]`` trajectories from Beat This! (ISMIR
2024) and saves ``<audio>.beat_this_act.npy`` as float32 ``(time_50hz, 2)``
arrays for optional ITGPT beat-frame conditioning.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import numpy as np

from stepcovnet import beat_this_model, pairing, ssl_features, wsl_gpu
from stepcovnet.ddcl import constants as ddcl_constants

SCRIPT_REL = "scripts/extract_beat_this_features.py"


def _build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Beat This! activation extraction.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Extract 50 Hz Beat This! frame activations for StepCOVNet."
    )
    parser.add_argument(
        "--training_index",
        "--training_index_path",
        dest="training_index_path",
        required=True,
        help="Path to training_index*.json or prepared dataset root.",
    )
    parser.add_argument(
        "--data_root",
        default="",
        help="Optional data root override (used only for relative log display).",
    )
    parser.add_argument(
        "--split",
        choices=("all", "train", "val"),
        default="all",
        help="Manifest split filter (default: all).",
    )
    parser.add_argument(
        "--cache_suffix",
        default=ddcl_constants.BEAT_THIS_ACT_CACHE_SUFFIX,
        help="Sibling filename suffix for saved .npy activations.",
    )
    parser.add_argument(
        "--checkpoint",
        default=beat_this_model.DEFAULT_CHECKPOINT,
        help="Beat This! checkpoint shortname, URL, or local path.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device for inference (cuda or cpu).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip audio files whose activation cache already exists.",
    )
    parser.add_argument(
        "--no_float16",
        action="store_true",
        help="Disable fp16 autocast during Beat This! inference.",
    )
    return parser


def _full_argv(argv: list[str] | None) -> list[str]:
    """Build full argv with absolute script path for WSL dispatch.

    Args:
        argv: Optional CLI argument list excluding script name.

    Returns:
        Full argv including resolved script path at index 0.
    """
    cli_argv = argv if argv is not None else sys.argv[1:]
    return [str(pathlib.Path(__file__).resolve()), *cli_argv]


def _output_path(audio_path: str, *, cache_suffix: str) -> pathlib.Path:
    """Resolve sibling activation cache path for ``audio_path``.

    Args:
        audio_path: Source audio file path.
        cache_suffix: Suffix beginning with ``'.'`` and ending with ``'.npy'``.

    Returns:
        Destination ``.npy`` file path alongside ``audio_path``.

    Raises:
        ValueError: If ``cache_suffix`` does not start with ``'.'`` and end with
            ``'.npy'``.
    """
    if not cache_suffix.startswith(".") or not cache_suffix.endswith(".npy"):
        raise ValueError(
            f"cache_suffix must start with '.' and end with '.npy', got {cache_suffix!r}"
        )
    return pathlib.Path(audio_path).with_suffix(cache_suffix)


def _display_path(path: str, root: str) -> str:
    """Return short display path relative to ``root`` when possible.

    Args:
        path: File path to format.
        root: Base directory for relative display.

    Returns:
        Relative path string or file basename.
    """
    try:
        return os.path.relpath(path, root)
    except ValueError:
        return pathlib.Path(path).name


def main(argv: list[str] | None = None) -> int:
    """Extract and save Beat This! 50 Hz frame activations for manifest songs.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Exit code (``0`` on success).

    Raises:
        RuntimeError: If any song fails activation extraction.
    """
    wsl_gpu.bootstrap_gpu_script(SCRIPT_REL, _full_argv(argv), dispatch="mert")
    args = _build_parser().parse_args(argv)
    split = None if args.split == "all" else args.split
    audio_paths, resolved_root = pairing.list_unique_audio_paths(
        args.training_index_path, split=split
    )
    display_root = str(args.data_root).strip() or resolved_root

    pending: list[tuple[str, pathlib.Path, str]] = []
    skipped = 0
    for audio_path in audio_paths:
        out_path = _output_path(audio_path, cache_suffix=args.cache_suffix)
        label = _display_path(audio_path, display_root)
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        pending.append((audio_path, out_path, label))

    print(
        f"Beat This! activation extraction: {len(audio_paths)} songs "
        f"({len(pending)} pending, {skipped} skipped) on device={args.device}",
        flush=True,
    )
    if not pending:
        return 0

    if wsl_gpu.device_requests_gpu(args.device):
        wsl_gpu.guard_gpu_device_job(args.device, __file__)

    use_fp16 = not bool(args.no_float16)
    started_all = time.perf_counter()
    # Warm up model once before the song loop.
    beat_this_model.load_beat_this_model(args.checkpoint, device=args.device)
    failed: list[tuple[str, str]] = []
    for idx, (audio_path, out_path, label) in enumerate(pending, start=1):
        t0 = time.perf_counter()
        try:
            acts = beat_this_model.predict_frame_activations_from_audio(
                audio_path,
                checkpoint_path=args.checkpoint,
                device=args.device,
                float16=use_fp16,
            )
            ssl_features.save_mert_features_atomic(acts.astype(np.float32), out_path)
            dt = time.perf_counter() - t0
            print(
                f"[{idx}/{len(pending)}] ok {label} shape={acts.shape} ({dt:.2f}s)",
                flush=True,
            )
        except Exception as exc:
            failed.append((label, str(exc)))
            print(
                f"[{idx}/{len(pending)}] FAIL {label}: {exc}",
                flush=True,
            )

    elapsed = time.perf_counter() - started_all
    print(
        f"Done in {elapsed:.1f}s: {len(pending) - len(failed)}/{len(pending)} extracted, "
        f"{skipped} skipped, {len(failed)} failed.",
        flush=True,
    )
    if failed:
        raise RuntimeError(f"Failed Beat This! extraction on {len(failed)} songs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
