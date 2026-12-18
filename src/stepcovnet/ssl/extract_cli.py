"""CLI module for precomputing MERT / OMAR-RQ / MuQ SSL audio features."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

from stepcovnet.core import wsl_gpu
from stepcovnet.dataset_prep import pairing
from stepcovnet.ssl import features as ssl_features

__all__ = ["PARSER", "SCRIPT_REL", "main"]

SCRIPT_REL = "scripts/extract_mert_features.py"

PARSER = argparse.ArgumentParser(
    description="Extract MERT features for StepCOVNet onset training."
)
PARSER.add_argument(
    "--data_dir",
    type=str,
    default="",
    help="Directory containing audio and chart files (legacy .txt layout).",
)
PARSER.add_argument(
    "--training_index_path",
    type=str,
    default="",
    help="Path to training_index.json or prepared final_data root (multi-chart JSON).",
)
PARSER.add_argument(
    "--split",
    type=str,
    choices=("all", "train", "val"),
    default="all",
    help="Manifest split filter when using --training_index_path (default: all).",
)
PARSER.add_argument(
    "--output_dir",
    type=str,
    default="",
    help="Directory where .mert.npy files are written (mirrors relative paths).",
)
PARSER.add_argument(
    "--beside_audio",
    action="store_true",
    help="Write each .mert.npy beside its audio file (ignores --output_dir).",
)
PARSER.add_argument(
    "--backbone",
    type=str,
    choices=ssl_features.SUPPORTED_SSL_BACKBONES,
    default=ssl_features.SSL_BACKBONE_MERT,
    help="SSL audio backbone to extract (mert, omar_rq, or muq).",
)
PARSER.add_argument(
    "--exclude_bundles",
    type=str,
    default="",
    help="Optional comma-separated bundle folder names to exclude from extraction.",
)
PARSER.add_argument(
    "--model_name",
    type=str,
    default="",
    help="Hugging Face model id (defaults automatically per --backbone).",
)
PARSER.add_argument(
    "--layer",
    type=int,
    default=ssl_features.DEFAULT_MERT_LAYER,
    help="Hidden-state layer index for MERT extraction (ignored when --layers is set).",
)
PARSER.add_argument(
    "--layers",
    type=str,
    default="",
    help="Optional comma-separated layer indices to layer-normalize and average.",
)
PARSER.add_argument(
    "--stack_layers",
    action="store_true",
    help="Keep the layer axis (time, n_layers, dim) instead of averaging --layers (for learnable layer mixing).",
)
PARSER.add_argument(
    "--fp16",
    action="store_true",
    help="Store cached MERT arrays as float16 on disk to halve cache size and RAM.",
)
PARSER.add_argument(
    "--suffix",
    type=str,
    default="",
    help="Output cache suffix (default '.mert.npy', '.mert_l<layers>.npy', or '.mert_stack_l<layers>.npy').",
)
PARSER.add_argument(
    "--device",
    type=str,
    default="cpu",
    help="Torch device for inference (cpu or cuda).",
)
PARSER.add_argument(
    "--chunk_seconds",
    type=float,
    default=ssl_features.MERT_CHUNK_SECONDS,
    help="Chunk length in seconds for long audio files.",
)
PARSER.add_argument(
    "--skip_existing",
    action="store_true",
    help="Skip audio files whose output .mert.npy already exists.",
)
PARSER.add_argument(
    "--align_endpoint",
    action="store_true",
    help="Align SSL resampling endpoint to the final target frame without extrapolation.",
)


def _full_argv(argv: list[str] | None) -> list[str]:
    """Build a full argv list with the script path for WSL dispatch.

    Args:
        argv: Optional CLI args without the script name (defaults to ``sys.argv[1:]``).

    Returns:
        Full argv including absolute script path at index 0.
    """
    cli_argv = argv if argv is not None else sys.argv[1:]
    script_path = str(pathlib.Path(__file__).resolve().parents[3] / SCRIPT_REL)
    return [script_path, *cli_argv]


def _resolve_audio_paths(args: argparse.Namespace) -> tuple[list[str], str]:
    """Return unique audio paths and data root from CLI args."""
    index_ref = str(args.training_index_path).strip()
    data_dir = str(args.data_dir).strip()
    if index_ref:
        split = None if args.split == "all" else args.split
        paths, root = pairing.list_unique_audio_paths(index_ref, split=split)
    elif data_dir:
        paths, root = pairing.list_unique_audio_paths(data_dir)
    else:
        raise SystemExit(
            "Provide --training_index_path or --data_dir.",
        )
    excluded = {
        b.strip().lower()
        for b in str(getattr(args, "exclude_bundles", "")).split(",")
        if b.strip()
    }
    if excluded:
        root_path = pathlib.Path(root).resolve()
        filtered: list[str] = []
        for audio_path in paths:
            try:
                rel_parts = (
                    pathlib.Path(audio_path).resolve().relative_to(root_path).parts
                )
            except ValueError:
                rel_parts = pathlib.Path(audio_path).parts
            if rel_parts and rel_parts[0].lower() in excluded:
                continue
            filtered.append(audio_path)
        paths = filtered
    return paths, root


def _parse_layers(layers_arg: str) -> tuple[int, ...] | None:
    """Parse comma-separated layer indices if provided."""
    raw = str(layers_arg).strip()
    if not raw:
        return None
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise SystemExit("--layers must contain at least one integer index.")
    return tuple(int(part) for part in parts)


def _resolve_model_name(args: argparse.Namespace) -> str:
    """Resolve default Hugging Face repository ID for the selected SSL backbone.

    Args:
        args: Parsed CLI namespace containing ``backbone`` and ``model_name``.

    Returns:
        Hugging Face repository ID string.
    """
    explicit = str(args.model_name).strip()
    if explicit:
        return explicit
    backbone = str(getattr(args, "backbone", ssl_features.SSL_BACKBONE_MERT))
    if backbone == ssl_features.SSL_BACKBONE_OMAR_RQ:
        return ssl_features.OMAR_RQ_MODEL_ID
    if backbone == ssl_features.SSL_BACKBONE_MUQ:
        return ssl_features.MUQ_MODEL_ID
    return ssl_features.DEFAULT_MERT_MODEL


def _resolve_layers(args: argparse.Namespace) -> tuple[int, ...] | None:
    """Resolve layer indices, applying backbone defaults when ``--layers`` is omitted.

    Args:
        args: Parsed CLI namespace containing ``layers`` and ``backbone``.

    Returns:
        Tuple of layer indices, or ``None`` for MERT single-layer default.
    """
    parsed = _parse_layers(args.layers)
    if parsed is not None:
        return parsed
    backbone = str(getattr(args, "backbone", ssl_features.SSL_BACKBONE_MERT))
    if backbone == ssl_features.SSL_BACKBONE_OMAR_RQ:
        return ssl_features.DEFAULT_OMAR_RQ_LAYERS
    if backbone == ssl_features.SSL_BACKBONE_MUQ:
        return ssl_features.DEFAULT_MUQ_LAYERS
    return None


def _resolve_suffix(args: argparse.Namespace, layers: tuple[int, ...] | None) -> str:
    """Resolve output cache filename suffix."""
    explicit = str(args.suffix).strip()
    if explicit:
        return explicit
    backbone = str(getattr(args, "backbone", ssl_features.SSL_BACKBONE_MERT))
    if backbone == ssl_features.SSL_BACKBONE_OMAR_RQ:
        return ssl_features.OMAR_RQ_CACHE_SUFFIX
    if backbone == ssl_features.SSL_BACKBONE_MUQ:
        return ssl_features.MUQ_CACHE_SUFFIX
    if layers is not None:
        tag = "_".join(str(idx) for idx in layers)
        prefix = ".mert_stack_l" if args.stack_layers else ".mert_l"
        return f"{prefix}{tag}.npy"
    return ssl_features.MERT_FILE_SUFFIX


def _output_path(
    audio_path: str,
    *,
    beside_audio: bool,
    output_dir: str,
    data_root: str,
    suffix: str,
) -> str:
    if beside_audio:
        return ssl_features.mert_npy_path(audio_path, "", data_root, suffix=suffix)
    if not output_dir:
        raise SystemExit("--output_dir is required unless --beside_audio is set.")
    return ssl_features.mert_npy_path(
        audio_path,
        output_dir,
        data_root,
        suffix=suffix,
    )


def _configure_quiet_hf_logs() -> None:
    """Reduce Hugging Face / hub progress noise during batch extraction."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    try:
        from transformers.utils import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            logging as hf_logging,
        )

        hf_logging.set_verbosity_error()
    except ImportError:
        pass


def _display_path(path: str, root: str) -> str:
    """Return a short, human-readable path for log lines."""
    try:
        return os.path.relpath(path, root)
    except ValueError:
        return pathlib.Path(path).name


def _format_bytes(size: int) -> str:
    """Format a byte count for log output."""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size / (1024 * 1024):.1f} MiB"


def _format_duration(seconds: float) -> str:
    """Format elapsed seconds for log output."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m {remainder}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {remainder}s"


def _log(message: str) -> None:
    print(message, flush=True)


def _log_plan(
    *,
    total: int,
    pending: int,
    skipped: int,
    args: argparse.Namespace,
    data_root: str,
) -> None:
    if args.training_index_path:
        source = f"manifest {_display_path(args.training_index_path, str(pathlib.Path.cwd()))}"
        if args.split != "all":
            source += f" ({args.split} split)"
    else:
        source = f"data dir {_display_path(args.data_dir, str(pathlib.Path.cwd()))}"
    if args.beside_audio:
        output = (
            f"beside audio under {_display_path(data_root, str(pathlib.Path.cwd()))}"
        )
    else:
        output = _display_path(args.output_dir, str(pathlib.Path.cwd()))

    _log(f"SSL extraction ({getattr(args, 'backbone', 'mert')})")
    _log(f"  source:  {source}")
    _log(f"  audios:  {total} total ({pending} to extract, {skipped} cached)")
    layer_desc = (
        f"layers {args.layers}"
        if str(args.layers).strip()
        else (
            f"default layers ({args.backbone})"
            if getattr(args, "backbone", ssl_features.SSL_BACKBONE_MERT)
            != ssl_features.SSL_BACKBONE_MERT
            else f"layer {args.layer}"
        )
    )
    _log(f"  model:   {_resolve_model_name(args)} ({layer_desc})")
    _log(f"  device:  {args.device}")
    _log(f"  output:  {output}")
    if pending:
        _log("")


def _log_extract_result(
    *,
    index: int,
    total: int,
    label: str,
    elapsed_sec: float,
    output_path: str,
) -> None:
    out_path = pathlib.Path(output_path)
    if out_path.is_file():
        size_text = _format_bytes(out_path.stat().st_size)
    else:
        size_text = "saved"
    _log(f"[{index}/{total}] ok  {label}  {_format_duration(elapsed_sec)}  {size_text}")


def main(argv: list[str] | None = None) -> int:
    """Extract and save SSL audio features for manifest or directory songs.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code (``0`` on success).

    Raises:
        SystemExit: On invalid arguments or per-song extraction failures.
    """
    wsl_gpu.bootstrap_gpu_script(SCRIPT_REL, _full_argv(argv), dispatch="mert")
    _configure_quiet_hf_logs()
    args = PARSER.parse_args(argv)
    try:
        audio_paths, data_root = _resolve_audio_paths(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if not args.beside_audio:
        pathlib.Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    layers = _resolve_layers(args)
    suffix = _resolve_suffix(args, layers)
    pending_jobs: list[tuple[str, str, str]] = []
    skipped = 0
    for audio_path in audio_paths:
        output_path = _output_path(
            audio_path,
            beside_audio=args.beside_audio,
            output_dir=args.output_dir,
            data_root=data_root,
            suffix=suffix,
        )
        label = _display_path(audio_path, data_root)
        if args.skip_existing and pathlib.Path(output_path).is_file():
            skipped += 1
            continue
        pending_jobs.append((audio_path, output_path, label))

    _log_plan(
        total=len(audio_paths),
        pending=len(pending_jobs),
        skipped=skipped,
        args=args,
        data_root=data_root,
    )

    if not pending_jobs:
        _log("Nothing to do — all MERT caches already present.")
        return 0

    if wsl_gpu.device_requests_gpu(args.device):
        wsl_gpu.assert_wsl_gpu_free_for_training()
        wsl_gpu.guard_gpu_device_job(args.device, __file__)
        _extract_pending_jobs(pending_jobs, args, skipped=skipped, layers=layers)
        return 0
    _extract_pending_jobs(pending_jobs, args, skipped=skipped, layers=layers)
    return 0


def _extract_pending_jobs(
    pending_jobs: list[tuple[str, str, str]],
    args: argparse.Namespace,
    *,
    skipped: int,
    layers: tuple[int, ...] | None = None,
) -> None:
    batch_started = time.perf_counter()
    backbone = str(getattr(args, "backbone", ssl_features.SSL_BACKBONE_MERT))
    model_name = _resolve_model_name(args)
    _log(f"Loading {backbone} model ({model_name}) on {args.device}...")
    model_load_started = time.perf_counter()
    if backbone == ssl_features.SSL_BACKBONE_OMAR_RQ:
        model = ssl_features._load_omar_rq_model(model_name, args.device)
        processor = None
    elif backbone == ssl_features.SSL_BACKBONE_MUQ:
        model = ssl_features._load_muq_model(model_name, args.device)
        processor = None
    else:
        model, processor = ssl_features._load_mert_model(model_name, args.device)
    _log(f"Model ready ({_format_duration(time.perf_counter() - model_load_started)}).")
    _log("")

    extracted = 0
    failed: list[tuple[str, str]] = []
    pending_total = len(pending_jobs)
    align_kwargs = (
        {"align_endpoint": True} if getattr(args, "align_endpoint", False) else {}
    )
    for index, (audio_path, output_path, label) in enumerate(pending_jobs, start=1):
        started = time.perf_counter()
        try:
            if backbone == ssl_features.SSL_BACKBONE_OMAR_RQ:
                saved_path = ssl_features.extract_and_save_omar_rq_features(
                    audio_path,
                    output_path,
                    model_name=model_name,
                    layers=layers or ssl_features.DEFAULT_OMAR_RQ_LAYERS,
                    save_fp16=bool(args.fp16),
                    device=args.device,
                    chunk_seconds=args.chunk_seconds,
                    model=model,
                    **align_kwargs,
                )
            elif backbone == ssl_features.SSL_BACKBONE_MUQ:
                saved_path = ssl_features.extract_and_save_muq_features(
                    audio_path,
                    output_path,
                    model_name=model_name,
                    layers=layers or ssl_features.DEFAULT_MUQ_LAYERS,
                    save_fp16=bool(args.fp16),
                    device=args.device,
                    chunk_seconds=args.chunk_seconds,
                    model=model,
                    **align_kwargs,
                )
            else:
                saved_path = ssl_features.extract_and_save_mert_features(
                    audio_path,
                    output_path,
                    model_name=model_name,
                    layer=args.layer,
                    layers=layers,
                    stack_layers=bool(args.stack_layers),
                    save_fp16=bool(args.fp16),
                    device=args.device,
                    chunk_seconds=args.chunk_seconds,
                    model=model,
                    processor=processor,
                    **align_kwargs,
                )
        except Exception as exc:
            _log(f"[{index}/{pending_total}] FAIL  {label}  {exc}")
            failed.append((label, str(exc)))
            continue
        extracted += 1
        _log_extract_result(
            index=index,
            total=pending_total,
            label=label,
            elapsed_sec=time.perf_counter() - started,
            output_path=saved_path,
        )

    elapsed = time.perf_counter() - batch_started
    _log("")
    _log("Summary")
    _log(f"  extracted: {extracted}")
    if skipped:
        _log(f"  skipped:   {skipped} (already cached)")
    if failed:
        _log(f"  failed:    {len(failed)}")
        for label, reason in failed[:5]:
            _log(f"    - {label}: {reason}")
        if len(failed) > 5:
            _log(f"    ... and {len(failed) - 5} more")
    _log(f"  elapsed:   {_format_duration(elapsed)}")
    if failed:
        raise SystemExit(1)
