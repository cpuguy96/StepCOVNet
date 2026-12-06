#!/usr/bin/env python3
"""Average weights of same-trajectory Stage-1 ITGPT checkpoints (model souping).

Supports uniform and weighted float32 averaging across 2+ compatible Stage-1
``trainers.save_checkpoint`` ``.pt`` checkpoints (all architectures: ``itgpt``,
``itgpt_v2``, ``subbeat_unet_bigru``, ``conformer``, ``bigla_conformer``),
preserving ``model_config`` and checkpoint metadata (including ``extra_state``),
with optional Stage-1 slot48 / grounding / error-breakdown / val-probs eval.

Usage:
    python scripts/soup_itgpt_checkpoints.py \\
        --config configs/ddc/exp.json \\
        --checkpoints best_slot_f1.pt best.pt last.pt \\
        --output soup.pt --eval --report_json soup_report.json
"""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Sequence
from typing import Any

from stepcovnet import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/soup_itgpt_checkpoints.py")

from stepcovnet.dataset_prep import training_index  # noqa: E402
from stepcovnet.itgpt import constants, datasets, soup  # noqa: E402

_load_raw_itgpt_payload = soup.load_raw_itgpt_payload
_validate_soup_compatibility = soup.validate_soup_compatibility
resolve_soup_weights = soup.resolve_soup_weights
average_state_dicts = soup.average_state_dicts


def soup_itgpt_checkpoints(
    checkpoint_paths: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Average 2+ compatible Stage-1 checkpoints and optionally evaluate the soup."""
    kwargs.setdefault("datasets_mod", datasets)
    return soup.soup_itgpt_checkpoints(checkpoint_paths, output_path, **kwargs)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Average weights of same-trajectory Stage-1 ITGPT checkpoints "
            "(uniform or weighted float32 soup)."
        ),
    )
    parser.add_argument(
        "--config",
        default="",
        help=(
            "Path to Stage-1 ITGPT JSON config (optional for weight-only souping; "
            "required when --eval or diagnostic flags are enabled)."
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Two or more compatible Stage-1 .pt checkpoints from the same run.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative weights matching --checkpoints (default: uniform).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination .pt path for the souped checkpoint.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Evaluate the souped checkpoint on --split via evaluate_slot48.",
    )
    parser.add_argument(
        "--split",
        default=training_index.SPLIT_VAL,
        help="Manifest split for evaluation (default: val).",
    )
    parser.add_argument(
        "--diagnose_grounding",
        action="store_true",
        help="Also compute audio grounding ablation report when evaluating.",
    )
    parser.add_argument(
        "--error_breakdown",
        action="store_true",
        help="Also compute structured error breakdown report when evaluating.",
    )
    parser.add_argument(
        "--save_val_probs",
        default="",
        help="Optional .npz path to save compact float16 val probabilities.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=constants.THRESHOLD_05,
        help="Slot occupancy cutoff for grounding / error breakdown (default: 0.5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device ('auto', 'cuda', 'tpu', 'xla', 'mps', 'cpu').",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Length-bucketed evaluation batch size (default: 4).",
    )
    parser.add_argument(
        "--report_json",
        default="",
        help="Optional JSON path to write soup summary and evaluation metrics.",
    )
    parser.add_argument(
        "--self_cond_passes",
        type=int,
        default=1,
        help="Iterative eval MaskGIT refinement passes (>= 1; default: 1).",
    )
    parser.add_argument(
        "--self_cond_mask_ratio",
        type=float,
        default=0.0,
        help="Fraction in [0, 1) of uncertain beats masked between passes.",
    )
    parser.add_argument(
        "--self_cond_blend",
        type=float,
        default=1.0,
        help="Logit blend weight in [0, 1] between Pass-1 and Pass-K logits.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Stage-1 checkpoint weight souping.

    Args:
        argv: Optional command-line argument sequence.

    Returns:
        Process exit code (``0`` on success).
    """
    args = _build_parser().parse_args(argv)
    need_eval = bool(
        args.eval
        or args.diagnose_grounding
        or args.error_breakdown
        or str(args.save_val_probs).strip()
    )
    dev_norm = str(args.device).strip().lower()
    if need_eval and (dev_norm in ("", "auto", "cuda") or dev_norm.startswith("cuda:")):
        wsl_gpu.guard_pytorch_gpu_job(__file__)

    summary = soup_itgpt_checkpoints(
        args.checkpoints,
        args.output,
        config_path=args.config or None,
        weights=args.weights,
        run_eval=bool(args.eval),
        split=str(args.split),
        diagnose_grounding=bool(args.diagnose_grounding),
        error_breakdown=bool(args.error_breakdown),
        save_val_probs=args.save_val_probs or None,
        threshold=float(args.threshold),
        device=str(args.device),
        batch_size=int(args.batch_size),
        report_json=args.report_json or None,
        self_cond_passes=int(args.self_cond_passes),
        self_cond_mask_ratio=float(args.self_cond_mask_ratio),
        self_cond_blend=float(args.self_cond_blend),
    )
    print(
        f"[soup-itgpt] arch={summary['model_arch']} mode={summary['soup_mode']} "
        f"n={len(summary['soup_sources'])} "
        f"weights={[round(w, 4) for w in summary['soup_weights']]} "
        f"-> {summary['output_path']}",
        flush=True,
    )
    if "eval" in summary:
        ev = summary["eval"]
        print(
            f"[soup-itgpt] eval slot48: F1@0.5={ev['f1_at_05']:.4f} "
            f"F1_max={ev['f1_max']:.4f}@{ev['best_threshold']:.2f}",
            flush=True,
        )
    if "grounding" in summary:
        gr = summary["grounding"]
        print(
            f"[soup-itgpt] grounding: drop_shuffle={gr['slot_f1_drop_shuffle']:.4f} "
            f"drop_zeros={gr['slot_f1_drop_zeros']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
