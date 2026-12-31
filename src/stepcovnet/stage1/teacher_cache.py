"""Cache blended Stage-1 multi-family and multi-group teacher slot probabilities."""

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

from stepcovnet import runtime
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import (
    config,
    datasets,
    evaluation,
    teacher_cache_blend,
    teacher_cache_guard,
    teacher_cache_io,
    trainers,
)

VALID_BLEND_MODES = teacher_cache_blend.VALID_BLEND_MODES
ActiveSlotCalibrationResult = teacher_cache_blend.ActiveSlotCalibrationResult
blend_per_chart_probs = teacher_cache_blend.blend_per_chart_probs
calibrate_active_slots_probs = teacher_cache_blend.calibrate_active_slots_probs
resolve_blend_weights = teacher_cache_blend.resolve_blend_weights
verify_cached_bundle_parity = teacher_cache_blend.verify_cached_bundle_parity

TeacherGroupSpec = teacher_cache_io.TeacherGroupSpec
load_groups_manifest = teacher_cache_io.load_groups_manifest
parse_group_spec = teacher_cache_io.parse_group_spec
resolve_group_specs = teacher_cache_io.resolve_group_specs

__all__ = [
    "ActiveSlotCalibrationResult",
    "TeacherGroupSpec",
    "VALID_BLEND_MODES",
    "blend_per_chart_probs",
    "build_parser",
    "calibrate_active_slots_probs",
    "load_groups_manifest",
    "load_stage1_model",
    "main",
    "parse_group_spec",
    "resolve_blend_weights",
    "resolve_group_specs",
    "run_cache_teacher_probs",
    "verify_cached_bundle_parity",
]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Stage-1 teacher probability caching."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate homogeneous or heterogeneous Stage-1 placement checkpoints, "
            "or blend pre-cached .npz teacher bundles, and write a compact float16 "
            "teacher probability bundle (.npz) for KD."
        ),
    )
    parser.add_argument(
        "--config",
        default="",
        help=(
            "Path to ITGPT JSON config (required for --checkpoints; optional for "
            "--input_bundles to load ground-truth split slots)."
        ),
    )
    parser.add_argument(
        "--split",
        default=training_index.SPLIT_TRAIN,
        choices=(training_index.SPLIT_TRAIN, training_index.SPLIT_VAL),
        help="Dataset split to cache (default: train).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="One or more Stage-1 placement .pt checkpoints sharing --config.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Optional non-negative blend weights matching --checkpoints, "
            "groups, or --input_bundles."
        ),
    )
    parser.add_argument(
        "--group",
        action="append",
        default=None,
        help=(
            "Repeatable homogeneous teacher group spec: "
            "'<config>::<ckpt1>,<ckpt2>[::<weight>]' or JSON object string."
        ),
    )
    parser.add_argument(
        "--groups_json",
        default="",
        help="Optional JSON manifest describing heterogeneous teacher groups.",
    )
    parser.add_argument(
        "--input_bundles",
        nargs="+",
        default=None,
        help=(
            "Pre-cached Stage-1 teacher .npz bundles to align and blend on CPU "
            "with zero GPU forward passes."
        ),
    )
    parser.add_argument(
        "--blend_mode",
        default="probs",
        choices=VALID_BLEND_MODES,
        help="Blend per-model/bundle predictions in 'probs' (default) or 'logits'.",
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
    parser.add_argument(
        "--calibrate_active_slots",
        action="store_true",
        default=False,
        help=(
            "Apply train-only active-slot (p > --active_slot_threshold) logit "
            "shift so P ≈ R at 0.5 while leaving inactive slots untouched."
        ),
    )
    parser.add_argument(
        "--active_slot_threshold",
        type=float,
        default=1e-4,
        help="Active-slot probability cutoff for calibration (default: 1e-4).",
    )
    return parser


def load_stage1_model(
    path: str | pathlib.Path,
    *,
    device: torch.device,
) -> nn.Module:
    """Load any Stage-1 checkpoint (``ItgptPlacementModel`` or ``arch_families``)."""
    return trainers.load_placement_model(path, device=device)


_CONSTRAINED_RAM_TEACHER_LAZY_SONGS = 24


def _apply_constrained_ram_lazy_guard(dataset_cfg: config.ItgptDatasetConfig) -> None:
    """Force lazy MERT LRU loading on <=20 GiB hosts when a config requests eager RAM."""
    if (
        dataset_cfg.audio_feature_type != "mert"
        or int(dataset_cfg.lazy_mert_cache_size or 0) > 0
    ):
        return
    mem_gib = dataset_cache.read_system_ram_gib()
    if mem_gib is not None and mem_gib <= dataset_cache.CONSTRAINED_RAM_GIB:
        dataset_cfg.lazy_mert_cache_size = _CONSTRAINED_RAM_TEACHER_LAZY_SONGS
        print(
            f"[teacher_cache] Auto-enabling lazy_mert_cache_size="
            f"{_CONSTRAINED_RAM_TEACHER_LAZY_SONGS} on {mem_gib:.1f} GiB host.",
            flush=True,
        )


def _score_and_accumulate_checkpoints(
    checkpoints: Sequence[str | pathlib.Path],
    ckpt_weights: Sequence[float],
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    accum: list[np.ndarray] | None,
    blend_mode: str,
    dataset_cfg: config.ItgptDatasetConfig,
    target_device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int,
    ref_charts: Sequence[ddcl_datasets.DdclChart] | None = None,
    group_label: str = "",
) -> list[np.ndarray]:
    """Score checkpoints one at a time, streaming each directly into ``accum``."""
    teacher_cache_guard.validate_chart_song_keys(
        charts, context="stage1_teacher_cache.charts"
    )
    total_ckpts = len(checkpoints)
    for idx, (ckpt_path, eff_w) in enumerate(
        zip(checkpoints, ckpt_weights, strict=True), start=1
    ):
        t0 = time.monotonic()
        print(
            f"[teacher_cache] Scoring {idx}/{total_ckpts}: {ckpt_path} "
            f"(charts={len(charts)}, batch_size={int(batch_size)})...",
            flush=True,
        )
        model = load_stage1_model(ckpt_path, device=target_device)
        preds, _, _ = evaluation.predict_charts_slots_and_holds(
            model,
            charts,
            max_beats=dataset_cfg.max_beats,
            difficulty_source=dataset_cfg.difficulty_source,
            device=target_device,
            amp_dtype=amp_dtype,
            batch_size=int(batch_size),
            include_hold_probs=False,
        )
        print(
            f"[teacher_cache] Scored {idx}/{total_ckpts} in "
            f"{time.monotonic() - t0:.1f}s: {ckpt_path}",
            flush=True,
        )
        del model
        if target_device.type == "cuda":
            torch.cuda.empty_cache()
        if ref_charts is not None:
            aligned_preds = teacher_cache_io.align_charts_and_predictions(
                ref_charts,
                charts,
                [preds],
                group_label=group_label,
            )[0]
            del preds
        else:
            aligned_preds = preds
            del preds
        accum = teacher_cache_blend.accumulate_weighted_probs(
            accum, aligned_preds, float(eff_w), blend_mode=blend_mode
        )
        del aligned_preds
        gc.collect()
    assert accum is not None
    return accum


def _run_multi_group_mode(
    *,
    group_specs: Sequence[TeacherGroupSpec],
    split: str,
    weights: Sequence[float] | None,
    blend_mode: str,
    batch_size: int,
    device: str,
    precision: str,
) -> tuple[list[ddcl_datasets.DdclChart], list[np.ndarray], dict[str, object]]:
    raw_group_weights = (
        weights if weights is not None else [g.weight for g in group_specs]
    )
    norm_group_weights = resolve_blend_weights(
        len(group_specs), raw_group_weights, label="groups"
    )
    target_device = runtime.resolve_device(device)
    amp_dtype = runtime.resolve_amp_dtype(precision, target_device)

    ref_charts: list[ddcl_datasets.DdclChart] | None = None
    accum: list[np.ndarray] | None = None
    group_summaries: list[dict[str, object]] = []
    flat_checkpoints: list[str] = []
    flat_weights: list[float] = []

    for g_idx, (group, group_w) in enumerate(
        zip(group_specs, norm_group_weights, strict=True)
    ):
        norm_ckpt_weights = resolve_blend_weights(
            len(group.checkpoints),
            group.checkpoint_weights,
            label=f"group[{g_idx}] checkpoints",
        )
        eff_weights = [float(group_w) * float(ckpt_w) for ckpt_w in norm_ckpt_weights]
        experiment = config.ItgptExperimentConfig.from_json(group.config_path)
        _apply_constrained_ram_lazy_guard(experiment.dataset)
        group_charts = datasets.load_split_charts(
            experiment.dataset, split, load_aux_targets=False
        )
        group_charts = teacher_cache_guard.deduplicate_identical_stage1_charts(
            group_charts, label=f"group[{g_idx}]"
        )
        if not group_charts:
            raise ValueError(
                f"No charts loaded for split={split!r} from group[{g_idx}] "
                f"({group.config_path})"
            )
        if ref_charts is None:
            teacher_cache_io.build_reference_chart_index(group_charts, label="group[0]")
        else:
            teacher_cache_io.align_charts_and_predictions(
                ref_charts, group_charts, (), group_label=f"group[{g_idx}]"
            )

        accum = _score_and_accumulate_checkpoints(
            group.checkpoints,
            eff_weights,
            group_charts,
            accum=accum,
            blend_mode=blend_mode,
            dataset_cfg=experiment.dataset,
            target_device=target_device,
            amp_dtype=amp_dtype,
            batch_size=batch_size,
            ref_charts=ref_charts,
            group_label=f"group[{g_idx}]",
        )
        if ref_charts is None:
            ref_charts = teacher_cache_io.strip_chart_audio_payload(group_charts)
        del group_charts
        gc.collect()

        flat_checkpoints.extend(str(p) for p in group.checkpoints)
        flat_weights.extend(eff_weights)

        group_summaries.append(
            {
                "name": group.name or f"group_{g_idx}",
                "config": str(group.config_path),
                "weight": float(group_w),
                "checkpoints": [str(p) for p in group.checkpoints],
                "checkpoint_weights": norm_ckpt_weights,
            }
        )

    assert ref_charts is not None and accum is not None
    blended_probs = teacher_cache_blend.finalize_blended_probs(
        accum, blend_mode=blend_mode
    )
    meta: dict[str, object] = {
        "mode": "multi_group",
        "groups": group_summaries,
        "checkpoints": flat_checkpoints,
        "weights": flat_weights,
        "batch_size": int(batch_size),
        "device": str(target_device),
        "precision": precision,
    }
    return ref_charts, blended_probs, meta


def run_cache_teacher_probs(
    *,
    output_path: str | pathlib.Path,
    config_path: str | pathlib.Path = "",
    checkpoints: Sequence[str | pathlib.Path] | None = None,
    split: str = training_index.SPLIT_TRAIN,
    weights: Sequence[float] | None = None,
    groups: Sequence[TeacherGroupSpec | str] | None = None,
    groups_json: str | pathlib.Path = "",
    input_bundles: Sequence[str | pathlib.Path] | None = None,
    blend_mode: str = "probs",
    batch_size: int = 8,
    device: str = "auto",
    precision: str = "auto",
    val_verify_npz: str = "",
    summary_json: str = "",
    calibrate_active_slots: bool = False,
    active_slot_threshold: float = 1e-4,
) -> dict[str, object]:
    """Load split charts, score Stage-1 checkpoints or blend bundles, and save ``.npz``.

    Args:
        output_path: Destination ``.npz`` file path.
        config_path: ITGPT JSON config path (required for single-config
            ``checkpoints``; optional for ``input_bundles``).
        checkpoints: Stage-1 ``.pt`` checkpoints for single-config mode.
        split: Dataset split (``"train"`` or ``"val"``).
        weights: Optional blend weights matching ``checkpoints``, groups, or
            ``input_bundles``.
        groups: Optional heterogeneous group specs (``--group``).
        groups_json: Optional JSON manifest of heterogeneous teacher groups.
        input_bundles: Optional pre-cached teacher ``.npz`` bundles to blend on
            CPU without running model forward passes.
        blend_mode: ``"probs"`` or ``"logits"``.
        batch_size: Length-bucketed inference batch size.
        device: Inference device selector.
        precision: Autocast precision selector.
        val_verify_npz: Optional reference ``.npz`` path for parity comparison.
        summary_json: Optional output JSON path for summary report.
        calibrate_active_slots: If True (train split only), shift active-slot
            logits (``p > active_slot_threshold``) so ``P ≈ R`` at ``0.5``
            while leaving inactive slots unchanged.
        active_slot_threshold: Cutoff probability separating active from
            untouched inactive slots during calibration (default ``1e-4``).

    Returns:
        Summary dictionary including blend metadata and verification stats.

    Raises:
        ValueError: If arguments are mutually inconsistent, ``batch_size < 1``,
            ``calibrate_active_slots`` is requested on non-train split, or no
            charts are loaded.
    """
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if blend_mode not in VALID_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}"
        )
    if calibrate_active_slots and split != training_index.SPLIT_TRAIN:
        raise ValueError(
            "Active-slot calibration is train-only (requires split='train', "
            f"got split={split!r})"
        )

    has_bundles = bool(input_bundles)
    has_groups = bool(groups) or bool(str(groups_json).strip())
    has_single = bool(checkpoints)
    if sum((has_bundles, has_groups, has_single)) != 1:
        raise ValueError(
            "Specify exactly one source mode: (--config + --checkpoints), "
            "(--group / --groups_json), or (--input_bundles)."
        )
    if has_groups and str(config_path).strip():
        raise ValueError(
            "--config cannot be combined with --group/--groups_json; "
            "each group specifies its own config."
        )
    if has_single and not str(config_path).strip():
        raise ValueError("--config is required when using --checkpoints")
    teacher_cache_guard.validate_stage1_teacher_inputs(
        config_path=config_path,
        checkpoints=checkpoints,
        groups=groups,
        groups_json=groups_json,
        input_bundles=input_bundles,
        val_verify_npz=val_verify_npz,
    )

    t0 = time.perf_counter()
    if has_bundles:
        assert input_bundles is not None
        charts, blended_probs, mode_meta = teacher_cache_io.run_input_bundles_blend(
            input_bundles=input_bundles,
            config_path=config_path,
            split=split,
            weights=weights,
            blend_mode=blend_mode,
            chart_deduplicator=teacher_cache_guard.deduplicate_identical_stage1_charts,
        )
    elif has_groups:
        group_specs = resolve_group_specs(groups=groups, groups_json=groups_json)
        charts, blended_probs, mode_meta = _run_multi_group_mode(
            group_specs=group_specs,
            split=split,
            weights=weights,
            blend_mode=blend_mode,
            batch_size=int(batch_size),
            device=device,
            precision=precision,
        )
    else:
        assert checkpoints is not None
        norm_weights = resolve_blend_weights(len(checkpoints), weights)
        experiment = config.ItgptExperimentConfig.from_json(config_path)
        _apply_constrained_ram_lazy_guard(experiment.dataset)
        target_device = runtime.resolve_device(device)
        amp_dtype = runtime.resolve_amp_dtype(precision, target_device)
        charts = datasets.load_split_charts(
            experiment.dataset, split, load_aux_targets=False
        )
        charts = teacher_cache_guard.deduplicate_identical_stage1_charts(charts)
        if not charts:
            raise ValueError(f"No charts loaded for split={split!r} from {config_path}")
        accum = _score_and_accumulate_checkpoints(
            checkpoints,
            norm_weights,
            charts,
            accum=None,
            blend_mode=blend_mode,
            dataset_cfg=experiment.dataset,
            target_device=target_device,
            amp_dtype=amp_dtype,
            batch_size=int(batch_size),
        )
        charts = teacher_cache_io.strip_chart_audio_payload(charts)
        blended_probs = teacher_cache_blend.finalize_blended_probs(
            accum, blend_mode=blend_mode
        )
        del accum
        gc.collect()
        mode_meta = {
            "checkpoints": [str(p) for p in checkpoints],
            "weights": norm_weights,
            "batch_size": int(batch_size),
            "device": str(target_device),
            "precision": precision,
        }

    teacher_cache_guard.validate_chart_song_keys(
        charts, context="stage1_teacher_cache.charts"
    )
    pre_calibration_probs: list[np.ndarray] | None = None
    cal_meta: dict[str, object] = {}
    final_probs = blended_probs
    if calibrate_active_slots:
        pre_calibration_probs = blended_probs
        cal_result = calibrate_active_slots_probs(
            blended_probs,
            charts,
            active_threshold=float(active_slot_threshold),
        )
        final_probs = cal_result.calibrated_probs
        cal_meta = {
            "calibration_split": "train_only",
            "calibration_logit_bias_active_p_gt_1e4": cal_result.logit_bias,
            "calibration_active_threshold": cal_result.active_threshold,
            "n_active_slots": cal_result.n_active_slots,
            "n_inactive_slots": cal_result.n_inactive_slots,
            "uncalibrated_slot_f1_at_05": cal_result.uncalibrated_f1,
            "uncalibrated_slot_precision_at_05": cal_result.uncalibrated_precision,
            "uncalibrated_slot_recall_at_05": cal_result.uncalibrated_recall,
        }

    saved_path = evaluation.save_val_probs_npz(output_path, charts, final_probs)
    verify_stats = verify_cached_bundle_parity(
        saved_path,
        charts,
        final_probs,
        reference_npz_path=val_verify_npz or None,
        pre_calibration_probs=pre_calibration_probs,
        active_threshold=float(active_slot_threshold),
    )
    inactive_diff = verify_stats.get("inactive_slot_max_abs_diff", 0.0)
    if (
        calibrate_active_slots
        and isinstance(inactive_diff, int | float)
        and float(inactive_diff) != 0.0
    ):
        raise AssertionError(
            f"Active-slot calibration modified inactive slots: {inactive_diff}"
        )

    elapsed_sec = time.perf_counter() - t0
    report: dict[str, object] = {
        "output": str(saved_path),
        "split": split,
        "blend_mode": blend_mode,
        **mode_meta,
        "elapsed_sec": round(elapsed_sec, 3),
        "size_mb": round(saved_path.stat().st_size / (1024.0 * 1024.0), 3),
        **verify_stats,
        **cal_meta,
    }
    if summary_json.strip():
        teacher_cache_guard.write_json_atomic(summary_json, report)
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
        groups=args.group,
        groups_json=args.groups_json,
        input_bundles=args.input_bundles,
        blend_mode=args.blend_mode,
        batch_size=args.batch_size,
        device=args.device,
        precision=args.precision,
        val_verify_npz=args.val_verify_npz,
        summary_json=args.summary_json,
        calibrate_active_slots=bool(args.calibrate_active_slots),
        active_slot_threshold=float(args.active_slot_threshold),
    )
    print(json.dumps(report, indent=2))
    return 0
