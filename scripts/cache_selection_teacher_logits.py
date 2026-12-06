#!/usr/bin/env python3
"""Cache offline Stage-2 multi-teacher K4-TTA distributions for knowledge distillation.

Evaluates one or more Stage-2 selection checkpoints (homogeneous or
heterogeneous, e.g. DDCL + ITGPT + DDC) with optional 4-way Klein-4 equivariant
test-time augmentation (``--k4_tta``) across split charts and writes a compact
float16 top-K (or full float16) probability bundle keyed by
``(song_key, difficulty)`` in ``.npz`` or ``.pt`` format.

Usage:
    python scripts/cache_selection_teacher_logits.py \\
        --checkpoints ckpt_a.pt ckpt_b.pt --weights 0.5 0.5 --k4_tta \\
        --top_k 32 --output _tmp/kd/teacher_k4_top32.npz
"""

from __future__ import annotations

import argparse
import json
import os as os
import pathlib
from typing import Any

from stepcovnet import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/cache_selection_teacher_logits.py")

from stepcovnet.selection import evaluation, teacher_cache  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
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
        "--output_json",
        default="",
        help="Optional path to write caching summary metrics JSON.",
    )
    return parser


_LOW_RAM_BYTES = teacher_cache.LOW_RAM_BYTES
_LOW_RAM_LAZY_CACHE_CAP = teacher_cache.LOW_RAM_LAZY_CACHE_CAP
_peek_checkpoint_audio_radius = teacher_cache.peek_checkpoint_audio_radius
_override_corpus_fields = teacher_cache.override_corpus_fields
_dataset_cache_key = teacher_cache.dataset_cache_key
_validate_aligned_charts = teacher_cache._validate_aligned_charts
_logits_to_probs = teacher_cache.logits_to_probs
_pack_chart_distribution = teacher_cache.pack_chart_distribution
_write_teacher_bundle = teacher_cache.write_teacher_bundle
_teacher_micro_from_totals = teacher_cache._teacher_micro_from_totals
merge_teacher_bundles = teacher_cache.merge_teacher_bundles
_resolve_effective_ddcl_target_steps = evaluation.resolve_effective_ddcl_target_steps


def _is_low_ram_host() -> bool:
    return teacher_cache.is_low_ram_host(os_mod=os)


def _resolve_lazy_audio_cache_size(requested: int, base_size: int) -> int:
    return teacher_cache.resolve_lazy_audio_cache_size(requested, base_size, os_mod=os)


def cache_selection_teacher_logits(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Evaluate teacher checkpoints one at a time and write KD bundle."""
    kwargs.setdefault("os_mod", os)
    kwargs.setdefault("is_low_ram_fn", _is_low_ram_host)
    return teacher_cache.cache_selection_teacher_logits(*args, **kwargs)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline Stage-2 teacher distribution caching.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    has_ckpts = bool(args.checkpoints)
    has_merge = bool(args.merge_shards)
    if has_ckpts == has_merge:
        parser.error("Provide exactly one of --checkpoints or --merge_shards.")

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
        json_p = pathlib.Path(args.output_json)
        json_p.parent.mkdir(parents=True, exist_ok=True)
        with json_p.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
