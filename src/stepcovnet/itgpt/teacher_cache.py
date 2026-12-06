"""Cache blended Stage-1 multi-family teacher slot probabilities for KD."""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import time
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from stepcovnet import _placement_common as pc
from stepcovnet import runtime
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import arch_families, config, datasets, evaluation, trainers

VALID_BLEND_MODES = ("probs", "logits")
_LOGIT_EPS = 1e-5

__all__ = [
    "VALID_BLEND_MODES",
    "blend_per_chart_probs",
    "build_parser",
    "load_stage1_model",
    "main",
    "resolve_blend_weights",
    "run_cache_teacher_probs",
    "verify_cached_bundle_parity",
]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Stage-1 teacher probability caching.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one or more Stage-1 placement checkpoints across split charts "
            "and write a compact float16 teacher probability bundle (.npz) for KD."
        ),
    )
    parser.add_argument("--config", required=True, help="Path to ITGPT JSON config.")
    parser.add_argument(
        "--split",
        default=training_index.SPLIT_TRAIN,
        choices=(training_index.SPLIT_TRAIN, training_index.SPLIT_VAL),
        help="Dataset split to cache (default: train).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more Stage-1 placement .pt checkpoints.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative blend weights matching --checkpoints.",
    )
    parser.add_argument(
        "--blend_mode",
        default="probs",
        choices=VALID_BLEND_MODES,
        help="Blend per-model predictions in 'probs' (default) or 'logits' space.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Length-bucketed charts per forward pass (default: 8).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, cuda, cuda:0, mps, tpu.",
    )
    parser.add_argument(
        "--precision",
        default="auto",
        help="Autocast precision: auto (default), fp32, bf16, or fp16.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .npz path compatible with load_teacher_probs_bundle.",
    )
    parser.add_argument(
        "--val_verify_npz",
        default="",
        help=(
            "Optional reference .npz bundle (e.g. val_probs_best_slot_f1.npz) to "
            "compare per-chart parity stats against cached predictions."
        ),
    )
    parser.add_argument(
        "--summary_json",
        default="",
        help="Optional path to write JSON caching summary and parity metrics.",
    )
    return parser


def resolve_blend_weights(
    n_models: int,
    raw_weights: Sequence[float] | None,
) -> list[float]:
    """Validate and normalize non-negative ensemble blend weights.

    Args:
        n_models: Number of checkpoints.
        raw_weights: Optional sequence of non-negative weights (defaults to
            uniform ``1 / n_models``).

    Returns:
        Normalized weights summing to ``1.0``.

    Raises:
        ValueError: If ``n_models < 1``, length mismatches, any weight is
            negative, or the weight sum is not positive.
    """
    if n_models < 1:
        raise ValueError(f"n_models must be >= 1, got {n_models}")
    if raw_weights is None:
        return [1.0 / float(n_models)] * n_models
    weights = [float(w) for w in raw_weights]
    if len(weights) != n_models:
        raise ValueError(
            f"--weights count ({len(weights)}) must match --checkpoints ({n_models})"
        )
    if any(w < 0.0 or not np.isfinite(w) for w in weights):
        raise ValueError(f"Weights must be finite and non-negative, got {weights}")
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError(f"Weight sum must be positive, got {total}")
    return [w / total for w in weights]


def blend_per_chart_probs(
    per_model_probs: Sequence[Sequence[np.ndarray]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
) -> list[np.ndarray]:
    """Blend per-chart slot probabilities across models in prob or logit space.

    Args:
        per_model_probs: Outer sequence over models; each element is a list of
            per-chart ``(n_beats, 48)`` probability arrays.
        weights: Normalized positive/non-negative model weights summing to 1.
        blend_mode: ``"probs"`` or ``"logits"``.

    Returns:
        List of blended ``float32`` per-chart probability arrays ``(n_beats, 48)``.

    Raises:
        ValueError: If inputs are empty, lengths mismatch, or ``blend_mode``
            is invalid.
    """
    if not per_model_probs:
        raise ValueError("per_model_probs must be non-empty")
    if len(per_model_probs) != len(weights):
        raise ValueError(
            f"per_model_probs ({len(per_model_probs)}) and weights ({len(weights)}) "
            "must have matching lengths"
        )
    if blend_mode not in VALID_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}"
        )
    n_charts = len(per_model_probs[0])
    for idx, probs_list in enumerate(per_model_probs[1:], start=1):
        if len(probs_list) != n_charts:
            raise ValueError(
                f"Model {idx} chart count ({len(probs_list)}) != {n_charts}"
            )

    blended: list[np.ndarray] = []
    for chart_idx in range(n_charts):
        if blend_mode == "probs":
            acc = np.zeros_like(
                np.asarray(per_model_probs[0][chart_idx], dtype=np.float64)
            )
            for probs_list, w in zip(per_model_probs, weights, strict=True):
                if w > 0.0:
                    acc += float(w) * np.asarray(
                        probs_list[chart_idx], dtype=np.float64
                    )
            blended.append(np.clip(acc, 0.0, 1.0).astype(np.float32))
        else:
            acc_logits = np.zeros_like(
                np.asarray(per_model_probs[0][chart_idx], dtype=np.float64)
            )
            for probs_list, w in zip(per_model_probs, weights, strict=True):
                if w > 0.0:
                    p = np.clip(
                        np.asarray(probs_list[chart_idx], dtype=np.float64),
                        _LOGIT_EPS,
                        1.0 - _LOGIT_EPS,
                    )
                    acc_logits += float(w) * np.log(p / (1.0 - p))
            clipped = np.clip(acc_logits, -60.0, 60.0)
            probs = 1.0 / (1.0 + np.exp(-clipped))
            blended.append(probs.astype(np.float32))
    return blended


def load_stage1_model(
    path: str | pathlib.Path,
    *,
    device: torch.device,
) -> nn.Module:
    """Load any Stage-1 checkpoint (``ItgptPlacementModel`` or ``arch_families``).

    Args:
        path: Checkpoint ``.pt`` path.
        device: Target inference device.

    Returns:
        Loaded PyTorch model in eval mode on ``device``.
    """
    payload = pc.load_state_payload(path)
    model_cfg = dict(payload.get("model_config", {}))
    arch = str(model_cfg.get("arch", ""))
    if arch in arch_families.ARCH_REGISTRY:
        cfg_kwargs = {k: v for k, v in model_cfg.items() if k != "arch"}
        model = arch_families.build_arch_model(arch, **cfg_kwargs)
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model
    return trainers.load_placement_model(path, device=device)


def verify_cached_bundle_parity(
    bundle_path: str | pathlib.Path,
    charts: Sequence[ddcl_datasets.DdclChart],
    expected_probs: Sequence[np.ndarray],
    *,
    reference_npz_path: str | pathlib.Path | None = None,
) -> dict[str, object]:
    """Verify round-trip bundle alignment and optional reference parity stats.

    Args:
        bundle_path: Saved teacher ``.npz`` path.
        charts: Split charts aligned with ``expected_probs``.
        expected_probs: Blended ``float32`` predictions before fp16 save.
        reference_npz_path: Optional reference ``.npz`` bundle (e.g.
            ``val_probs_best_slot_f1.npz``) to measure per-chart parity against.

    Returns:
        Dictionary of round-trip alignment, slot-F1, and optional reference
        parity metrics.

    Raises:
        ValueError: If any chart fails round-trip alignment or shape parity.
    """
    bundle = trainers.load_teacher_probs_bundle(bundle_path)
    aligned, matched = trainers.align_teacher_probs_to_charts(charts, bundle)
    if matched != len(charts):
        raise ValueError(
            f"Saved bundle matched {matched}/{len(charts)} charts; duplicate or "
            "missing (song_key, difficulty, meter) keys detected."
        )

    max_quant_err = 0.0
    pred_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    total_beats = 0
    for chart, cached_arr, raw_arr in zip(charts, aligned, expected_probs, strict=True):
        if cached_arr is None:
            raise ValueError(f"Missing aligned chart {chart.song_key}")
        n_b = int(min(chart.n_beats, raw_arr.shape[0]))
        if cached_arr.shape != (n_b, raw_arr.shape[1]):
            raise ValueError(
                f"Shape mismatch for {chart.song_key}: "
                f"cached={cached_arr.shape} vs expected={(n_b, raw_arr.shape[1])}"
            )
        diff = float(np.max(np.abs(cached_arr.astype(np.float32) - raw_arr[:n_b])))
        if diff > max_quant_err:
            max_quant_err = diff
        pred_parts.append(cached_arr.astype(np.float32))
        tgt_parts.append(np.asarray(chart.slots[:n_b], dtype=np.float32))
        total_beats += n_b

    pred_flat = np.concatenate(pred_parts, axis=0)
    tgt_flat = np.concatenate(tgt_parts, axis=0)
    counts = evaluation.counts_at_threshold(pred_flat, tgt_flat, 0.5)
    tp = int(counts.true_positives)
    fp = int(counts.false_positives)
    fn = int(counts.false_negatives)
    precision = float(tp / max(1, tp + fp))
    recall = float(tp / max(1, tp + fn))
    summary: dict[str, object] = {
        "n_charts": len(charts),
        "matched_charts": matched,
        "total_beats": total_beats,
        "fp16_roundtrip_max_abs_diff": max_quant_err,
        "mean_pred_prob": float(np.mean(pred_flat)),
        "mean_target_density": float(np.sum(tgt_flat) / max(1, total_beats)),
        "slot_f1_at_05": float(counts.f_score),
        "slot_precision_at_05": precision,
        "slot_recall_at_05": recall,
    }

    if reference_npz_path is not None and str(reference_npz_path).strip():
        ref_bundle = trainers.load_teacher_probs_bundle(reference_npz_path)
        ref_aligned, ref_matched = trainers.align_teacher_probs_to_charts(
            charts, ref_bundle
        )
        per_chart_mae: list[float] = []
        per_chart_max: list[float] = []
        for pred_arr, ref_arr in zip(aligned, ref_aligned, strict=True):
            if pred_arr is None or ref_arr is None:
                continue
            n_b = int(min(pred_arr.shape[0], ref_arr.shape[0]))
            delta = np.abs(
                pred_arr[:n_b].astype(np.float32) - ref_arr[:n_b].astype(np.float32)
            )
            per_chart_mae.append(float(np.mean(delta)))
            per_chart_max.append(float(np.max(delta)))
        summary["reference_verify"] = {
            "path": str(reference_npz_path),
            "matched_charts": ref_matched,
            "mean_chart_mae": float(np.mean(per_chart_mae)) if per_chart_mae else None,
            "max_chart_mae": float(np.max(per_chart_mae)) if per_chart_mae else None,
            "max_abs_diff": float(np.max(per_chart_max)) if per_chart_max else None,
        }
    return summary


def run_cache_teacher_probs(
    *,
    config_path: str | pathlib.Path,
    checkpoints: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    split: str = training_index.SPLIT_TRAIN,
    weights: Sequence[float] | None = None,
    blend_mode: str = "probs",
    batch_size: int = 8,
    device: str = "auto",
    precision: str = "auto",
    val_verify_npz: str = "",
    summary_json: str = "",
) -> dict[str, object]:
    """Load split charts, score Stage-1 checkpoints, blend, and save ``.npz``.

    Args:
        config_path: ITGPT JSON config path.
        checkpoints: Non-empty sequence of Stage-1 ``.pt`` checkpoints.
        output_path: Destination ``.npz`` file path.
        split: Dataset split (``"train"`` or ``"val"``).
        weights: Optional blend weights matching ``checkpoints``.
        blend_mode: ``"probs"`` or ``"logits"``.
        batch_size: Length-bucketed inference batch size.
        device: Inference device selector.
        precision: Autocast precision selector.
        val_verify_npz: Optional reference ``.npz`` path for parity comparison.
        summary_json: Optional output JSON path for summary report.

    Returns:
        Summary dictionary including blend metadata and verification stats.

    Raises:
        ValueError: If ``batch_size < 1`` or no charts are loaded.
    """
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    norm_weights = resolve_blend_weights(len(checkpoints), weights)
    if blend_mode not in VALID_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}"
        )

    t0 = time.perf_counter()
    experiment = config.ItgptExperimentConfig.from_json(config_path)
    target_device = runtime.resolve_device(device)
    amp_dtype = runtime.resolve_amp_dtype(precision, target_device)
    charts = datasets.load_split_charts(experiment.dataset, split)
    if not charts:
        raise ValueError(f"No charts loaded for split={split!r} from {config_path}")

    per_model_probs: list[list[np.ndarray]] = []
    for ckpt_path in checkpoints:
        model = load_stage1_model(ckpt_path, device=target_device)
        preds, _, _ = evaluation.predict_charts_slots_and_holds(
            model,
            charts,
            max_beats=experiment.dataset.max_beats,
            difficulty_source=experiment.dataset.difficulty_source,
            device=target_device,
            amp_dtype=amp_dtype,
            batch_size=int(batch_size),
            include_hold_probs=False,
        )
        per_model_probs.append(preds)
        del model
        if target_device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    blended_probs = blend_per_chart_probs(
        per_model_probs, norm_weights, blend_mode=blend_mode
    )
    saved_path = evaluation.save_val_probs_npz(output_path, charts, blended_probs)
    verify_stats = verify_cached_bundle_parity(
        saved_path,
        charts,
        blended_probs,
        reference_npz_path=val_verify_npz or None,
    )
    elapsed_sec = time.perf_counter() - t0
    report: dict[str, object] = {
        "output": str(saved_path),
        "split": split,
        "blend_mode": blend_mode,
        "checkpoints": [str(p) for p in checkpoints],
        "weights": norm_weights,
        "batch_size": int(batch_size),
        "device": str(target_device),
        "precision": precision,
        "elapsed_sec": round(elapsed_sec, 3),
        "size_mb": round(saved_path.stat().st_size / (1024.0 * 1024.0), 3),
        **verify_stats,
    }
    if summary_json.strip():
        out_json = pathlib.Path(summary_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for caching Stage-1 teacher slot probabilities.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code (``0`` on success).
    """
    args = build_parser().parse_args(argv)
    report = run_cache_teacher_probs(
        config_path=args.config,
        checkpoints=args.checkpoints,
        output_path=args.output,
        split=args.split,
        weights=args.weights,
        blend_mode=args.blend_mode,
        batch_size=args.batch_size,
        device=args.device,
        precision=args.precision,
        val_verify_npz=args.val_verify_npz,
        summary_json=args.summary_json,
    )
    print(json.dumps(report, indent=2))
    return 0
