"""CLI module for offline Stage-2 multi-teacher K4-TTA distribution caching."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import pathlib
import tempfile
import zipfile
from typing import Any

import numpy as np

from stepcovnet.stage2 import (
    aleatoric_kd_cache_guards as _guards,
)
from stepcovnet.stage2 import constants, evaluation, teacher_cache

__all__ = [
    "build_parser",
    "cache_selection_teacher_logits",
    "is_low_ram_host",
    "main",
    "merge_teacher_bundles",
    "resolve_lazy_audio_cache_size",
]

merge_teacher_bundles = teacher_cache.merge_teacher_bundles


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Stage-2 teacher distribution caching.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one or more Stage-2 selection checkpoints (with optional "
            "4-way Klein-4 TTA) and save a compact float16 teacher distribution "
            "bundle (.npz or .pt) for offline knowledge distillation."
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=False,
        default=None,
        help="One or more Stage-2 selection .pt checkpoints.",
    )
    parser.add_argument(
        "--merge_shards",
        nargs="+",
        default=None,
        help=(
            "Merge 2+ pre-computed shard teacher .npz bundles (ideally "
            "--top_k 256) into one final bundle."
        ),
    )
    parser.add_argument(
        "--shard_weights",
        nargs="+",
        type=float,
        default=None,
        help="Non-negative shard total weights matching --merge_shards.",
    )
    parser.add_argument(
        "--shard_summaries",
        nargs="+",
        default=None,
        help=(
            "Optional summary.json paths matching --merge_shards to preserve "
            "combined checkpoints/weights metadata."
        ),
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative ensemble weights matching --checkpoints.",
    )
    parser.add_argument(
        "--blend_mode",
        default="probs",
        choices=evaluation.VALID_ENSEMBLE_BLEND_MODES,
        help="Combine per-model / TTA predictions via 'probs' (default) or 'logits'.",
    )
    parser.add_argument(
        "--k4_tta",
        action="store_true",
        default=False,
        help="Average predictions across all 4 Klein-4 mirror symmetries per model.",
    )
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument(
        "--dataset_config",
        default="",
        help=(
            "Optional selection JSON config whose dataset corpus/filter fields "
            "override the split loaded for caching."
        ),
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=32,
        help=(
            "Top-K probabilities saved per step as uint8 indices + float16 probs "
            "(1..256; 256 saves full (N, 256) float16 probabilities)."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Softmax temperature applied when converting teacher logits to probs.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help=(
            "Maximum chart/view sequences batched per forward pass for DDC and "
            "ITGPT inference (1 disables multi-chart batching)."
        ),
    )
    parser.add_argument(
        "--ddcl_batch_size",
        type=int,
        default=512,
        help="Step-row batch size for flattened DDCL inference (default 512).",
    )
    parser.add_argument(
        "--ddcl_target_steps",
        type=int,
        default=0,
        help=(
            "DDCL multi-target steps per window (0 = auto: min(64, max(trained_t, "
            "ctx//4)) on pure-LSTM DDCL non-TPU, trained_t when ddcl_attn_layers > 0, "
            "1 = single-step)."
        ),
    )
    parser.add_argument(
        "--lazy_audio_cache_size",
        type=int,
        default=0,
        help=(
            "Cap per-split in-RAM song audio cache (0 = auto-cap to 48 on "
            "hosts with <24 GiB RAM to prevent OOM)."
        ),
    )
    parser.add_argument(
        "--prewarm_workers",
        type=int,
        default=0,
        help=(
            "Worker threads for parallel song MERT/motif pre-warming "
            "(0 = auto up to 8)."
        ),
    )
    parser.add_argument(
        "--no_amp",
        action="store_true",
        default=False,
        help="Disable CUDA autocast (bf16/fp16) and evaluate in full fp32.",
    )
    parser.add_argument(
        "--max_charts",
        type=int,
        default=None,
        help="Optional cap on evaluated charts for smoke tests.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output bundle path (.npz or .pt).",
    )
    parser.add_argument(
        "--shard_output_dir",
        default="",
        help=(
            "Optional directory for resumable per-model shard_*.npz caching "
            "(skips already-valid shards, then merges into --output)."
        ),
    )
    parser.add_argument(
        "--output_json",
        default="",
        help="Optional path to write caching summary metrics JSON.",
    )
    return parser


def is_low_ram_host() -> bool:
    """Return True when total host RAM is below ``teacher_cache.LOW_RAM_BYTES``."""
    return teacher_cache.is_low_ram_host(os_mod=os)


def resolve_lazy_audio_cache_size(requested: int, base_size: int) -> int:
    """Resolve effective lazy audio cache size given host RAM limits.

    Args:
        requested: Explicit cache size from CLI (``0`` selects automatic sizing).
        base_size: Default split cache capacity.

    Returns:
        Effective positive cache size limit.
    """
    return teacher_cache.resolve_lazy_audio_cache_size(requested, base_size, os_mod=os)


def cache_selection_teacher_logits(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Evaluate teacher checkpoints one at a time and write a KD bundle.

    Args:
        *args: Positional arguments forwarded to
            :func:`stepcovnet.stage2.teacher_cache.cache_selection_teacher_logits`.
        **kwargs: Keyword arguments forwarded to
            :func:`stepcovnet.stage2.teacher_cache.cache_selection_teacher_logits`.

    Returns:
        Summary metrics dictionary describing the saved teacher bundle.
    """
    kwargs.setdefault("os_mod", os)
    kwargs.setdefault("is_low_ram_fn", is_low_ram_host)
    return teacher_cache.cache_selection_teacher_logits(*args, **kwargs)


def _keys_sha256(keys: Any) -> str:
    """Return sha256 hex digest of canonical JSON encoding of shard ``keys``."""
    return hashlib.sha256(
        json.dumps(keys, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _read_npz_keys_sha256(shard_p: pathlib.Path) -> str:
    """Read ``meta['keys']`` from ``shard_p`` and return its canonical sha256."""
    with np.load(shard_p, allow_pickle=False) as arc:
        meta = json.loads(str(arc["__meta__"].item()))
    return _keys_sha256(meta["keys"])


def _compute_shard_provenance(
    ckpt_path: str | pathlib.Path, args: argparse.Namespace
) -> dict[str, Any]:
    """Capture checkpoint and caching arguments that uniquely identify a shard."""
    ckpt_p = pathlib.Path(ckpt_path).resolve()
    st = ckpt_p.stat()
    cfg_text = str(args.dataset_config).strip()
    if cfg_text:
        cfg_p = pathlib.Path(cfg_text).resolve()
        cfg_resolved = str(cfg_p)
        cfg_sha256 = hashlib.sha256(cfg_p.read_bytes()).hexdigest()
    else:
        cfg_resolved = ""
        cfg_sha256 = ""
    return {
        "checkpoint_path": str(ckpt_p),
        "checkpoint_size": int(st.st_size),
        "checkpoint_mtime_ns": int(st.st_mtime_ns),
        "split": str(args.split),
        "k4_tta": bool(args.k4_tta),
        "blend_mode": "probs",
        "top_k": constants.N_ARROW_CLASSES,
        "temperature": 1.0,
        "dataset_config_path": cfg_resolved,
        "dataset_config_sha256": cfg_sha256,
        "max_charts": None if args.max_charts is None else int(args.max_charts),
        "use_amp": not bool(args.no_amp),
        "device": str(args.device),
        "ddcl_target_steps": int(args.ddcl_target_steps),
    }


def _is_resumable_teacher_shard(
    shard_p: pathlib.Path,
    sidecar_p: pathlib.Path,
    expected_prov: dict[str, Any],
) -> bool:
    """Verify zip CRC, full-res metadata, and provenance sidecar before reuse."""
    if not sidecar_p.is_file() or not _guards._is_valid_teacher_shard(shard_p):
        return False
    try:
        sidecar = json.loads(sidecar_p.read_text(encoding="utf-8"))
        if (
            not isinstance(sidecar, dict)
            or sidecar.get("provenance") != expected_prov
            or not isinstance(sidecar.get("checkpoints"), list)
            or len(sidecar["checkpoints"]) != 1
            or not isinstance(sidecar.get("weights"), list)
            or len(sidecar["weights"]) != 1
            or sidecar.get("split") != expected_prov["split"]
            or bool(sidecar.get("k4_tta", False)) != bool(expected_prov["k4_tta"])
            or sidecar.get("blend_mode") != "probs"
            or sidecar.get("top_k") != constants.N_ARROW_CLASSES
            or not math.isclose(
                float(sidecar.get("temperature", 0.0)),
                1.0,
                rel_tol=1e-6,
                abs_tol=1e-9,
            )
            or sidecar.get("bytes") != shard_p.stat().st_size
        ):
            return False
        with zipfile.ZipFile(shard_p, "r") as zf:
            if zf.testzip() is not None:
                return False
        with np.load(shard_p, allow_pickle=False) as arc:
            meta = json.loads(str(arc["__meta__"].item()))
        keys = meta.get("keys")
        return (
            isinstance(keys, list)
            and len(keys) > 0
            and sidecar.get("n_charts") == len(keys)
            and sidecar.get("keys_sha256") == _keys_sha256(keys)
            and int(meta.get("n_classes", -1)) == constants.N_ARROW_CLASSES
            and int(meta.get("top_k", -1)) == constants.N_ARROW_CLASSES
            and math.isclose(
                float(meta.get("temperature", 0.0)), 1.0, rel_tol=1e-6, abs_tol=1e-9
            )
            and str(meta.get("blend_mode", "")) == "probs"
            and bool(meta.get("k4_tta", False)) == bool(expected_prov["k4_tta"])
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        zipfile.BadZipFile,
        json.JSONDecodeError,
    ):
        return False


def _write_json_atomic(path: pathlib.Path, payload: dict[str, Any]) -> None:
    """Atomically write ``payload`` as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".tmp.json",
        delete=False,
    ) as handle:
        tmp_p = pathlib.Path(handle.name)
    try:
        with tmp_p.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
        tmp_p.replace(path)
    finally:
        with contextlib.suppress(OSError):
            tmp_p.unlink(missing_ok=True)


def _cache_resumable_sharded(args: argparse.Namespace) -> dict[str, Any]:
    """Cache one full-res ``shard_<i>.npz`` per checkpoint with resume, then merge."""
    k_val = int(args.top_k)
    if not 1 <= k_val <= constants.N_ARROW_CLASSES:
        raise ValueError(
            f"top_k must be in [1, {constants.N_ARROW_CLASSES}], got {args.top_k}"
        )
    temp = float(args.temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {args.temperature}")
    ckpts = list(args.checkpoints)
    evaluation.normalize_ensemble_weights(len(ckpts), args.weights)

    shard_dir = pathlib.Path(args.shard_output_dir)
    shard_paths = [shard_dir / f"shard_{idx}.npz" for idx in range(len(ckpts))]
    sidecar_paths = [shard_dir / f"shard_{idx}.json" for idx in range(len(ckpts))]
    reserved = {p.resolve() for p in (*shard_paths, *sidecar_paths)}
    if pathlib.Path(args.output).resolve() in reserved or (
        str(args.output_json).strip()
        and pathlib.Path(args.output_json).resolve() in reserved
    ):
        raise ValueError(
            "--output and --output_json must not collide with any shard_*.npz or shard_*.json path"
        )
    expected_provs = [_compute_shard_provenance(ckpt, args) for ckpt in ckpts]
    shard_dir.mkdir(parents=True, exist_ok=True)

    missing: list[tuple[int, str, pathlib.Path, pathlib.Path, dict[str, Any]]] = []
    for idx, (ckpt, shard_p, sidecar_p, expected_prov) in enumerate(
        zip(ckpts, shard_paths, sidecar_paths, expected_provs, strict=True)
    ):
        if _is_resumable_teacher_shard(shard_p, sidecar_p, expected_prov):
            print(
                f"[cache teacher KD] resume skip valid shard {idx}/{len(ckpts)}: "
                f"{shard_p}",
                flush=True,
            )
            continue
        missing.append((idx, ckpt, shard_p, sidecar_p, expected_prov))

    if missing:

        def _on_shard_written(
            local_idx: int,
            written_path: pathlib.Path,
            shard_summary: dict[str, Any],
        ) -> None:
            _orig_idx, _ckpt, _shard_p, sidecar_p, expected_prov = missing[local_idx]
            _write_json_atomic(
                sidecar_p,
                {
                    **shard_summary,
                    "provenance": expected_prov,
                    "keys_sha256": _read_npz_keys_sha256(written_path),
                },
            )

        cache_selection_teacher_logits(
            [item[1] for item in missing],
            args.output,
            blend_mode="probs",
            k4_tta=bool(args.k4_tta),
            split=args.split,
            dataset_config_path=args.dataset_config,
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            device=args.device,
            max_charts=args.max_charts,
            use_amp=not bool(args.no_amp),
            batch_size=args.batch_size,
            ddcl_batch_size=args.ddcl_batch_size,
            ddcl_target_steps=args.ddcl_target_steps,
            lazy_audio_cache_size=args.lazy_audio_cache_size,
            prewarm_workers=args.prewarm_workers,
            shard_output_paths=[item[2] for item in missing],
            on_shard_written=_on_shard_written,
        )
    report = merge_teacher_bundles(
        shard_paths,
        args.output,
        shard_weights=args.weights,
        shard_summaries=sidecar_paths,
        dataset_config_path=args.dataset_config,
        split=args.split,
        top_k=k_val,
        temperature=temp,
        max_charts=args.max_charts,
    )
    report["shard_paths"] = [str(p) for p in shard_paths]
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline Stage-2 teacher distribution caching.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    has_ckpts = bool(args.checkpoints)
    has_merge = bool(args.merge_shards)
    if has_ckpts == has_merge:
        parser.error("Provide exactly one of --checkpoints or --merge_shards.")
    if args.shard_output_dir:
        if has_merge:
            parser.error("--shard_output_dir cannot be combined with --merge_shards.")
        if args.blend_mode != "probs":
            parser.error("--shard_output_dir only supports --blend_mode probs.")

    if has_merge:
        report = merge_teacher_bundles(
            args.merge_shards,
            args.output,
            shard_weights=args.shard_weights,
            shard_summaries=args.shard_summaries,
            dataset_config_path=args.dataset_config,
            split=args.split,
            top_k=args.top_k,
            temperature=args.temperature,
            max_charts=args.max_charts,
        )
    elif args.shard_output_dir:
        report = _cache_resumable_sharded(args)
    else:
        report = cache_selection_teacher_logits(
            args.checkpoints,
            args.output,
            weights=args.weights,
            blend_mode=args.blend_mode,
            k4_tta=bool(args.k4_tta),
            split=args.split,
            dataset_config_path=args.dataset_config,
            top_k=args.top_k,
            temperature=args.temperature,
            device=args.device,
            max_charts=args.max_charts,
            use_amp=not bool(args.no_amp),
            batch_size=args.batch_size,
            ddcl_batch_size=args.ddcl_batch_size,
            ddcl_target_steps=args.ddcl_target_steps,
            lazy_audio_cache_size=args.lazy_audio_cache_size,
            prewarm_workers=args.prewarm_workers,
        )
    tm = report["teacher_micro"]
    mb = report["bytes"] / (1024.0 * 1024.0)
    print(
        f"[cache teacher KD] split={report['split']} charts={report['n_charts']} "
        f"steps={report['n_steps']} k4_tta={report['k4_tta']} "
        f"top_k={report['top_k']} size={mb:.2f}MiB -> {report['output_path']}\n"
        f"  TEACHER MICRO: loss={tm['loss']:.4f} ppl={tm['ppl']:.3f} "
        f"top1={tm['top1_acc']:.4f} top2={tm['top2_acc']:.4f} hold={tm['hold_acc']:.4f}",
        flush=True,
    )
    if args.output_json:
        _write_json_atomic(pathlib.Path(args.output_json), report)
    return 0
