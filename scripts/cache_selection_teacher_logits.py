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
import dataclasses
import gc
import json
import math
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime, wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/cache_selection_teacher_logits.py")

from stepcovnet.selection import (  # noqa: E402
    config,
    constants,
    datasets,
    evaluation,
    models,
)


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
        required=True,
        help="One or more Stage-2 selection .pt checkpoints.",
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


def _override_corpus_fields(
    base_ds: config.SelectionDatasetConfig,
    override_ds: config.SelectionDatasetConfig | None,
) -> config.SelectionDatasetConfig:
    """Apply corpus/split source overrides while keeping model feature settings."""
    if override_ds is None:
        return base_ds
    return dataclasses.replace(
        base_ds,
        training_index_path=override_ds.training_index_path,
        data_root=override_ds.data_root,
        extra_sources=override_ds.extra_sources,
        include_bundles=override_ds.include_bundles,
        exclude_bundles=override_ds.exclude_bundles,
        exclude_difficulties=override_ds.exclude_difficulties,
        exclude_normalized_ids=override_ds.exclude_normalized_ids,
        max_train_songs=override_ds.max_train_songs,
        max_val_songs=override_ds.max_val_songs,
    )


def _dataset_cache_key(
    ds_cfg: config.SelectionDatasetConfig, split: str
) -> tuple[Any, ...]:
    """Build hashable key identifying identical split-loading configurations."""
    return (
        split,
        ds_cfg.training_index_path,
        ds_cfg.data_root,
        ds_cfg.extra_sources,
        ds_cfg.audio_feature_type,
        ds_cfg.mert_features_dir,
        ds_cfg.mert_file_suffix,
        ds_cfg.include_bundles,
        ds_cfg.exclude_bundles,
        ds_cfg.exclude_difficulties,
        ds_cfg.exclude_normalized_ids,
        ds_cfg.max_train_songs,
        ds_cfg.max_val_songs,
        # Omit lazy_audio_cache_size so mixed Colab (420) vs local (160) configs
        # share one loaded chart split instead of duplicating MERT caches in RAM.
        ds_cfg.audio_cache_dtype,
    )


def _validate_aligned_charts(
    ref_charts: Sequence[datasets.SelectionChart],
    cur_charts: Sequence[datasets.SelectionChart],
    model_idx: int,
) -> None:
    """Ensure ``cur_charts`` matches ``ref_charts`` in count, steps, and targets."""
    if len(cur_charts) != len(ref_charts):
        raise ValueError(
            f"Checkpoint {model_idx} loaded {len(cur_charts)} charts vs "
            f"checkpoint 0's {len(ref_charts)}"
        )
    for c_idx, (c_ref, c_cur) in enumerate(zip(ref_charts, cur_charts, strict=True)):
        if c_ref.n_steps != c_cur.n_steps or not np.array_equal(
            c_ref.arrow_codes, c_cur.arrow_codes
        ):
            raise ValueError(
                f"Chart mismatch at index {c_idx} between checkpoint 0 "
                f"({c_ref.song_key}) and checkpoint {model_idx} ({c_cur.song_key})"
            )


def _logits_to_probs(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Convert ``(N, 256)`` logits into normalized float32 probabilities."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    exp_x = np.exp(scaled)
    probs = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    return probs.astype(np.float32)


def _pack_chart_distribution(
    probs: np.ndarray,
    *,
    top_k: int,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Pack ``(N, 256)`` float32 probabilities into compact float16 storage."""
    if top_k >= constants.N_ARROW_CLASSES:
        return None, probs.astype(np.float16)
    order = np.argpartition(-probs, kth=top_k - 1, axis=-1)[:, :top_k]
    part_probs = np.take_along_axis(probs, order, axis=-1)
    sort_perm = np.argsort(-part_probs, axis=-1)
    top_idx = np.take_along_axis(order, sort_perm, axis=-1).astype(np.uint8)
    top_probs = np.take_along_axis(part_probs, sort_perm, axis=-1).astype(np.float16)
    return top_idx, top_probs


def _write_teacher_bundle(
    output_path: pathlib.Path,
    entries: list[tuple[str, str, np.ndarray | None, np.ndarray]],
    *,
    top_k: int,
    temperature: float,
    k4_tta: bool,
    blend_mode: str,
) -> None:
    """Serialize packed teacher chart entries to ``.npz`` or ``.pt``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".npz":
        meta = {
            "format": "stepcovnet_teacher_kd_v1",
            "top_k": int(top_k),
            "n_classes": constants.N_ARROW_CLASSES,
            "temperature": float(temperature),
            "k4_tta": bool(k4_tta),
            "blend_mode": str(blend_mode),
            "keys": [[sk, diff] for sk, diff, _, _ in entries],
        }
        arrays: dict[str, Any] = {"__meta__": np.array(json.dumps(meta))}
        for idx, (_sk, _diff, top_idx, top_probs) in enumerate(entries):
            if top_idx is not None:
                arrays[f"idx_{idx}"] = top_idx
            arrays[f"prob_{idx}"] = top_probs
        np.savez_compressed(output_path, **arrays)
        return

    charts_map: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for sk, diff, top_idx, top_probs in entries:
        if top_idx is not None:
            charts_map[(sk, diff)] = {
                "top_k_indices": torch.from_numpy(top_idx),
                "top_k_probs": torch.from_numpy(top_probs),
            }
        else:
            charts_map[(sk, diff)] = {
                "probs": torch.from_numpy(top_probs),
            }
    payload = {
        "format": "stepcovnet_teacher_kd_v1",
        "top_k": int(top_k),
        "n_classes": constants.N_ARROW_CLASSES,
        "temperature": float(temperature),
        "k4_tta": bool(k4_tta),
        "blend_mode": str(blend_mode),
        "charts": charts_map,
    }
    torch.save(payload, output_path)


def cache_selection_teacher_logits(
    checkpoint_paths: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    *,
    weights: Sequence[float] | None = None,
    blend_mode: str = "probs",
    k4_tta: bool = False,
    split: str = "train",
    dataset_config_path: str | pathlib.Path = "",
    top_k: int = 32,
    temperature: float = 1.0,
    device: str | torch.device = "auto",
    max_charts: int | None = None,
    use_amp: bool = True,
    batch_size: int = 16,
    ddcl_batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate teacher checkpoints one at a time (model-major) and write KD bundle.

    Streams one checkpoint onto ``device`` at a time, accumulates weighted
    float32 probabilities (or logits) across charts using batched multi-chart /
    step-row inference, and frees model memory before loading the next
    checkpoint to avoid multi-model OOM.

    Args:
        checkpoint_paths: One or more Stage-2 selection ``.pt`` checkpoints.
        output_path: Destination ``.npz`` or ``.pt`` bundle path.
        weights: Optional non-negative weights matching ``checkpoint_paths``.
        blend_mode: ``"probs"`` or ``"logits"``.
        k4_tta: Enable 4-way Klein-4 equivariant TTA averaging per model.
        split: Split name (``"train"`` or ``"val"``).
        dataset_config_path: Optional JSON config overriding split/corpus source.
        top_k: Number of top classes saved per step (``1..256``).
        temperature: Positive temperature applied to teacher logits.
        device: Target device (``"auto"``, ``"cuda"``, ``"cpu"``).
        max_charts: Optional cap on evaluated charts.
        use_amp: Enable CUDA autocast (``bf16``/``fp16``) during inference;
            set False for exact fp32 parity.
        batch_size: Chart/view batch budget for batched DDC/ITGPT inference
            (default ``16``; ``1`` disables multi-chart batching).
        ddcl_batch_size: Step-row batch budget for flattened DDCL inference
            (default ``512``).

    Returns:
        Summary dictionary with bundle path, size, chart/step counts, and
        teacher evaluation metrics.

    Raises:
        ValueError: If ``top_k``, ``temperature``, ``blend_mode``, or duplicate
            chart keys are invalid.
    """
    k_val = int(top_k)
    if not 1 <= k_val <= constants.N_ARROW_CLASSES:
        raise ValueError(
            f"top_k must be in [1, {constants.N_ARROW_CLASSES}], got {top_k}"
        )
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if blend_mode not in evaluation.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {evaluation.VALID_ENSEMBLE_BLEND_MODES}, "
            f"got {blend_mode!r}"
        )

    norm_weights = evaluation.normalize_ensemble_weights(len(checkpoint_paths), weights)
    target_device = (
        runtime.resolve_device(device) if isinstance(device, str) else device
    )
    amp_dtype = (
        runtime.resolve_amp_dtype("auto", target_device)
        if (use_amp and target_device.type == "cuda")
        else None
    )
    eval_precision = (
        "fp32" if not use_amp else ("auto" if target_device.type == "cuda" else None)
    )
    override_ds: config.SelectionDatasetConfig | None = None
    if str(dataset_config_path).strip():
        override_ds = config.SelectionExperimentConfig.from_json(
            dataset_config_path
        ).dataset

    chart_cache: dict[tuple[Any, ...], list[datasets.SelectionChart]] = {}
    ref_charts: list[datasets.SelectionChart] = []
    accum: list[np.ndarray] = []

    for m_idx, ckpt_path in enumerate(checkpoint_paths):
        mdl, exp, _ = models.load_selection_checkpoint(ckpt_path, device=target_device)
        eff_ds = _override_corpus_fields(exp.dataset, override_ds)
        cache_key = _dataset_cache_key(eff_ds, split)
        if cache_key not in chart_cache:
            loaded_charts = datasets.load_selection_split(eff_ds, split=split)
            if max_charts is not None and max_charts > 0:
                loaded_charts = loaded_charts[: int(max_charts)]
            chart_cache[cache_key] = loaded_charts
        m_charts = chart_cache[cache_key]

        if m_idx == 0:
            ref_charts = m_charts
            seen_keys: set[tuple[str, str]] = set()
            for ch in ref_charts:
                if ch.n_steps == 0:
                    accum.append(
                        np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
                    )
                    continue
                key = (ch.song_key, ch.difficulty)
                if key in seen_keys:
                    raise ValueError(
                        f"Duplicate chart key {key!r} encountered when caching KD bundle"
                    )
                seen_keys.add(key)
                accum.append(
                    np.zeros((ch.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                )
        else:
            _validate_aligned_charts(ref_charts, m_charts, m_idx)

        weight_m = float(norm_weights[m_idx])
        per_chart_logits = evaluation.predict_charts_logits_batched(
            mdl,
            m_charts,
            exp,
            device=target_device,
            k4_tta=k4_tta,
            blend_mode=blend_mode,
            eval_chart_batch_size=max(1, int(batch_size)),
            ddcl_batch_size=max(1, int(ddcl_batch_size)),
            precision=eval_precision,
        )
        for c_idx, (ch, logits_m) in enumerate(
            zip(m_charts, per_chart_logits, strict=True)
        ):
            if ch.n_steps == 0:
                continue
            if blend_mode == "probs":
                accum[c_idx] += weight_m * _logits_to_probs(logits_m, temperature=1.0)
            else:
                accum[c_idx] += weight_m * logits_m.astype(np.float32, copy=False)

        del per_chart_logits, mdl
        gc.collect()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    entries: list[tuple[str, str, np.ndarray | None, np.ndarray]] = []
    total_steps = 0.0
    total_loss_sum = 0.0
    total_top1_hits = 0.0
    total_top2_hits = 0.0
    total_hold = 0.0
    total_hold_hits = 0.0

    for c_idx, ref_chart in enumerate(ref_charts):
        if ref_chart.n_steps == 0:
            continue
        blended_logits = (
            np.log(np.clip(accum[c_idx], 1e-12, None)).astype(np.float32)
            if blend_mode == "probs"
            else accum[c_idx]
        )
        scores = evaluation.score_chart_logits(blended_logits, ref_chart.arrow_codes)
        total_steps += scores["n_steps"]
        total_loss_sum += scores["loss_sum"]
        total_top1_hits += scores["top1_hits"]
        total_top2_hits += scores["top2_hits"]
        total_hold += scores["n_hold"]
        total_hold_hits += scores["hold_hits"]

        probs = _logits_to_probs(blended_logits, temperature=temp)
        top_idx, top_probs = _pack_chart_distribution(probs, top_k=k_val)
        entries.append((ref_chart.song_key, ref_chart.difficulty, top_idx, top_probs))

    out_p = pathlib.Path(output_path)
    _write_teacher_bundle(
        out_p,
        entries,
        top_k=k_val,
        temperature=temp,
        k4_tta=k4_tta,
        blend_mode=blend_mode,
    )
    micro_loss = total_loss_sum / total_steps if total_steps > 0.0 else 0.0
    return {
        "output_path": str(out_p),
        "bytes": int(out_p.stat().st_size),
        "checkpoints": [str(p) for p in checkpoint_paths],
        "weights": list(norm_weights),
        "blend_mode": blend_mode,
        "k4_tta": bool(k4_tta),
        "amp": str(amp_dtype) if amp_dtype is not None else "fp32",
        "batch_size": max(1, int(batch_size)),
        "ddcl_batch_size": max(1, int(ddcl_batch_size)),
        "split": split,
        "top_k": k_val,
        "temperature": temp,
        "n_charts": len(entries),
        "n_steps": int(total_steps),
        "teacher_micro": {
            "loss": micro_loss,
            "ppl": float(math.exp(min(micro_loss, 20.0))),
            "top1_acc": total_top1_hits / total_steps if total_steps > 0.0 else 0.0,
            "top2_acc": total_top2_hits / total_steps if total_steps > 0.0 else 0.0,
            "hold_acc": total_hold_hits / total_hold if total_hold > 0.0 else 0.0,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline Stage-2 teacher distribution caching.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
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
