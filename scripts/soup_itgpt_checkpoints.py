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
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime, wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/soup_itgpt_checkpoints.py")

from stepcovnet.dataset_prep import training_index  # noqa: E402
from stepcovnet.itgpt import (  # noqa: E402
    arch_families,
    config,
    constants,
    datasets,
    diagnostics,
    evaluation,
    models,
    trainers,
)

_SKIP_EXTRA_KEYS = frozenset(
    {
        "model_config",
        "state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
    }
)


def _normalize_model_config(raw_cfg: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return canonical ``(arch, constructor_kwargs)`` for a checkpoint config.

    Args:
        raw_cfg: Raw ``model_config`` dictionary stored in a ``.pt`` checkpoint.

    Returns:
        Tuple ``(arch, normalized_kwargs)`` with retired false ablation flags
        stripped.

    Raises:
        ValueError: If a retired ablation flag is enabled.
    """
    cfg = dict(raw_cfg)
    for retired_key in trainers._RETIRED_MODEL_CONFIG_KEYS:
        if bool(cfg.pop(retired_key, False)):
            raise ValueError(
                f"Checkpoint uses retired ablation flag {retired_key}=True "
                "which is no longer supported"
            )
    arch = str(cfg.pop("arch", constants.MODEL_ARCH_ITGPT))
    return arch, cfg


def _build_model_from_normalized(
    arch: str,
    model_kwargs: Mapping[str, Any],
) -> nn.Module:
    """Instantiate a Stage-1 placement model from normalized checkpoint config.

    Args:
        arch: Stage-1 architecture name (e.g. ``"itgpt"``, ``"itgpt_v2"``).
        model_kwargs: Constructor keyword arguments without ``"arch"``.

    Returns:
        Freshly constructed Stage-1 ``nn.Module``.
    """
    if arch == constants.MODEL_ARCH_ITGPT:
        return models.build_itgpt_placement_model(**model_kwargs)
    return arch_families.build_arch_model(arch, **model_kwargs)


def _load_raw_itgpt_payload(
    path: pathlib.Path,
) -> tuple[str, dict[str, Any], dict[str, torch.Tensor], dict[str, Any]]:
    """Load and validate a Stage-1 placement checkpoint payload on CPU.

    Args:
        path: Path to a Stage-1 ``.pt`` checkpoint saved by
            :func:`stepcovnet.itgpt.trainers.save_checkpoint`.

    Returns:
        Tuple ``(arch, model_kwargs, state_dict, extra_metadata)``.

    Raises:
        ValueError: If ``path`` does not contain a valid ``model_config`` and
            non-empty ``state_dict``.
    """
    payload = trainers.pc.load_state_payload(path)
    if (
        not isinstance(payload, dict)
        or "model_config" not in payload
        or not isinstance(payload["model_config"], Mapping)
        or "state_dict" not in payload
        or not isinstance(payload["state_dict"], Mapping)
        or not payload["state_dict"]
    ):
        raise ValueError(
            f"Checkpoint {path} is not a valid Stage-1 placement checkpoint "
            "(expected non-empty 'model_config' and 'state_dict')"
        )
    arch, model_kwargs = _normalize_model_config(payload["model_config"])
    state_dict = {
        str(k): v
        for k, v in payload["state_dict"].items()
        if isinstance(v, torch.Tensor)
    }
    if len(state_dict) != len(payload["state_dict"]):
        raise ValueError(f"Checkpoint {path} contains non-tensor entries in state_dict")
    extra_meta = {
        str(k): v for k, v in payload.items() if str(k) not in _SKIP_EXTRA_KEYS
    }
    return arch, model_kwargs, state_dict, extra_meta


def _validate_soup_compatibility(
    ref_arch: str,
    ref_kwargs: Mapping[str, Any],
    ref_state: Mapping[str, torch.Tensor],
    other_arch: str,
    other_kwargs: Mapping[str, Any],
    other_state: Mapping[str, torch.Tensor],
    *,
    ref_path: pathlib.Path,
    other_path: pathlib.Path,
) -> None:
    """Validate strict architecture, config, key, dtype-kind, and shape match.

    Args:
        ref_arch: Reference checkpoint ``model_arch``.
        ref_kwargs: Reference normalized ``model_config`` kwargs.
        ref_state: Reference ``state_dict``.
        other_arch: Candidate checkpoint ``model_arch``.
        other_kwargs: Candidate normalized ``model_config`` kwargs.
        other_state: Candidate ``state_dict``.
        ref_path: Reference checkpoint path (for error context).
        other_path: Candidate checkpoint path (for error context).

    Raises:
        ValueError: If architecture, ``model_config``, tensor keys, shapes, or
            floating/non-floating tensor kinds differ.
    """
    if ref_arch != other_arch:
        raise ValueError(
            f"model_arch mismatch between {ref_path} ({ref_arch!r}) and "
            f"{other_path} ({other_arch!r})"
        )
    if dict(ref_kwargs) != dict(other_kwargs):
        raise ValueError(
            f"model_config mismatch between {ref_path} and {other_path} "
            f"for model_arch={ref_arch!r}: {dict(ref_kwargs)!r} vs {dict(other_kwargs)!r}"
        )
    ref_keys = list(ref_state.keys())
    other_keys = list(other_state.keys())
    if ref_keys != other_keys:
        raise ValueError(f"state_dict keys differ between {ref_path} and {other_path}")
    for key in ref_keys:
        ref_t = ref_state[key]
        other_t = other_state[key]
        if ref_t.shape != other_t.shape:
            raise ValueError(
                f"Tensor shape mismatch on {key!r} between {ref_path} and "
                f"{other_path}: {tuple(ref_t.shape)} vs {tuple(other_t.shape)}"
            )
        if ref_t.is_floating_point() != other_t.is_floating_point():
            raise ValueError(
                f"Tensor floating/non-floating mismatch on {key!r} between "
                f"{ref_path} and {other_path}: {ref_t.dtype} vs {other_t.dtype}"
            )
        if not ref_t.is_floating_point() and ref_t.dtype != other_t.dtype:
            raise ValueError(
                f"Non-floating tensor dtype mismatch on {key!r} between "
                f"{ref_path} and {other_path}: {ref_t.dtype} vs {other_t.dtype}"
            )


def resolve_soup_weights(
    n_checkpoints: int,
    raw_weights: Sequence[float] | None,
) -> list[float]:
    """Validate and normalize non-negative checkpoint soup weights to sum to 1.

    Args:
        n_checkpoints: Number of checkpoints being averaged.
        raw_weights: Optional sequence of non-negative finite weights; defaults
            to uniform ``1 / n_checkpoints`` when ``None``.

    Returns:
        Normalized weights of length ``n_checkpoints`` summing to ``1.0``.

    Raises:
        ValueError: If ``n_checkpoints < 1``, length mismatches, any weight is
            negative/non-finite, or the sum is non-positive.
    """
    if n_checkpoints < 1:
        raise ValueError(f"n_checkpoints must be >= 1, got {n_checkpoints}")
    if raw_weights is None:
        return [1.0 / float(n_checkpoints)] * n_checkpoints
    weights = [float(w) for w in raw_weights]
    if len(weights) != n_checkpoints:
        raise ValueError(
            f"--weights count ({len(weights)}) must match --checkpoints "
            f"({n_checkpoints})"
        )
    if any(w < 0.0 or not np.isfinite(w) for w in weights):
        raise ValueError(f"Weights must be finite and non-negative, got {weights}")
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError(f"Weight sum must be positive, got {total}")
    return [w / total for w in weights]


def average_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute weighted average of compatible PyTorch ``state_dict`` mappings.

    Floating-point tensors are accumulated in ``torch.float32`` and cast back to
    the reference tensor's dtype. Non-floating buffers are copied from the first
    state dict after validating matching keys, shapes, and tensor kinds.

    Args:
        state_dicts: One or more compatible ``state_dict`` mappings.
        weights: Optional non-negative weights normalized to sum to ``1.0``.
            When ``None``, averages uniformly.

    Returns:
        Averaged ``state_dict`` on CPU.

    Raises:
        ValueError: If ``state_dicts`` is empty or keys/shapes/kinds differ.
    """
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    norm_w = resolve_soup_weights(len(state_dicts), weights)
    ref = state_dicts[0]
    ref_keys = list(ref.keys())
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if list(sd.keys()) != ref_keys:
            raise ValueError(f"state_dict[{idx}] keys differ from state_dict[0]")
        for key in ref_keys:
            ref_t = ref[key]
            cur_t = sd[key]
            if cur_t.shape != ref_t.shape:
                raise ValueError(
                    f"Tensor shape mismatch on {key!r} at index {idx}: "
                    f"{tuple(cur_t.shape)} vs {tuple(ref_t.shape)}"
                )
            if cur_t.is_floating_point() != ref_t.is_floating_point():
                raise ValueError(
                    f"Tensor floating/non-floating mismatch on {key!r} at index "
                    f"{idx}: {cur_t.dtype} vs {ref_t.dtype}"
                )

    out: dict[str, torch.Tensor] = {}
    for key, ref_t in ref.items():
        if ref_t.is_floating_point():
            acc = torch.zeros(ref_t.shape, dtype=torch.float32)
            for w, sd in zip(norm_w, state_dicts, strict=True):
                if w > 0.0:
                    acc.add_(sd[key].detach().cpu().to(torch.float32), alpha=float(w))
            out[key] = acc.to(dtype=ref_t.dtype)
        else:
            out[key] = ref_t.detach().cpu().clone()
    return out


def soup_itgpt_checkpoints(
    checkpoint_paths: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    *,
    config_path: str | pathlib.Path | None = None,
    weights: Sequence[float] | None = None,
    run_eval: bool = False,
    split: str = training_index.SPLIT_VAL,
    diagnose_grounding: bool = False,
    error_breakdown: bool = False,
    save_val_probs: str | pathlib.Path | None = None,
    threshold: float = constants.THRESHOLD_05,
    device: str = "auto",
    batch_size: int = 4,
    report_json: str | pathlib.Path | None = None,
    self_cond_passes: int = 1,
    self_cond_mask_ratio: float = 0.0,
    self_cond_blend: float = 1.0,
) -> dict[str, Any]:
    """Average 2+ compatible Stage-1 checkpoints and optionally evaluate the soup.

    Args:
        checkpoint_paths: Two or more compatible Stage-1 ``.pt`` paths from a
            same-trajectory run (e.g. ``best_slot_f1.pt``, ``best.pt``,
            ``last.pt``).
        output_path: Destination ``.pt`` path for the souped model checkpoint.
        config_path: Optional Stage-1 experiment JSON config (required when
            running evaluation or saving val probs).
        weights: Optional non-negative checkpoint weights (default: uniform).
        run_eval: Run Stage-1 slot48 evaluation on the souped checkpoint.
        split: Dataset split to evaluate (default: ``"val"``).
        diagnose_grounding: Include audio-grounding ablation report in eval.
        error_breakdown: Include structured error breakdown in eval.
        save_val_probs: Optional ``.npz`` path for saving compact val probs.
        threshold: Slot occupancy cutoff for grounding / error breakdown.
        device: Inference device (``"auto"``, ``"cpu"``, ``"cuda"``, ``"tpu"``).
        batch_size: Length-bucketed evaluation batch size.
        report_json: Optional JSON path to write summary and evaluation report.
        self_cond_passes: Number of eval refinement passes (``1`` = baseline).
        self_cond_mask_ratio: Fraction in ``[0, 1)`` of highest-entropy beats
            masked between iterative refinement passes.
        self_cond_blend: Logit blend weight in ``[0, 1]`` between Pass-1 and
            Pass-K logits.

    Returns:
        Summary dictionary containing ``output_path``, ``model_arch``,
        ``soup_sources``, ``soup_weights``, ``soup_mode``, and optional
        evaluation payloads.

    Raises:
        ValueError: If fewer than 2 checkpoints are provided, checkpoints are
            incompatible, or evaluation is requested without ``--config``.
    """
    if len(checkpoint_paths) < 2:
        raise ValueError(
            f"--checkpoints requires at least 2 paths, got {len(checkpoint_paths)}"
        )
    need_eval = bool(
        run_eval or diagnose_grounding or error_breakdown or bool(save_val_probs)
    )
    cfg_str = str(config_path).strip() if config_path is not None else ""
    if need_eval and not cfg_str:
        raise ValueError(
            "--config is required when --eval, --diagnose_grounding, "
            "--error_breakdown, or --save_val_probs is enabled"
        )

    paths = [pathlib.Path(p) for p in checkpoint_paths]
    ref_arch, ref_kwargs, ref_state, ref_extra = _load_raw_itgpt_payload(paths[0])
    loaded_states: list[dict[str, torch.Tensor]] = [ref_state]
    source_extras: list[dict[str, Any]] = [ref_extra]
    for path_i in paths[1:]:
        arch_i, kwargs_i, state_i, extra_i = _load_raw_itgpt_payload(path_i)
        _validate_soup_compatibility(
            ref_arch,
            ref_kwargs,
            ref_state,
            arch_i,
            kwargs_i,
            state_i,
            ref_path=paths[0],
            other_path=path_i,
        )
        loaded_states.append(state_i)
        source_extras.append(extra_i)

    experiment: config.ItgptExperimentConfig | None = None
    if cfg_str:
        experiment = config.ItgptExperimentConfig.from_json(cfg_str)
        if experiment.model.model_arch != ref_arch:
            raise ValueError(
                f"Config model_arch {experiment.model.model_arch!r} does not match "
                f"checkpoint model_arch {ref_arch!r}"
            )

    soup_weights = resolve_soup_weights(len(loaded_states), weights)
    soup_mode = "weighted" if weights is not None else "uniform"
    soup_sources = [str(p) for p in paths]
    soup_state = average_state_dicts(loaded_states, soup_weights)

    soup_model = _build_model_from_normalized(ref_arch, ref_kwargs)
    soup_model.load_state_dict(soup_state, strict=True)
    soup_model.eval()

    extra_meta: dict[str, Any] = dict(ref_extra)
    if "epoch" in ref_extra:
        extra_meta["ref_epoch"] = ref_extra["epoch"]
    source_epochs = [extra_i.get("epoch") for extra_i in source_extras]
    if any(ep is not None for ep in source_extras if "epoch" in ep):
        extra_meta["source_epochs"] = source_epochs
    extra_meta.update(
        {
            "soup_sources": soup_sources,
            "soup_weights": soup_weights,
            "soup_mode": soup_mode,
            "soup_arch": ref_arch,
        }
    )

    out_pt = pathlib.Path(output_path)
    trainers.save_checkpoint(soup_model, out_pt, extra=extra_meta)

    summary: dict[str, Any] = {
        "output_path": str(out_pt),
        "model_arch": ref_arch,
        "model_config": soup_model.model_config()  # type: ignore[operator]
        if hasattr(soup_model, "model_config")
        else {"arch": ref_arch, **ref_kwargs},
        "soup_sources": soup_sources,
        "soup_weights": soup_weights,
        "soup_mode": soup_mode,
    }
    if "extra_state" in extra_meta:
        summary["preserved_extra_state"] = True
    if "source_epochs" in extra_meta:
        summary["source_epochs"] = extra_meta["source_epochs"]

    if need_eval:
        assert experiment is not None
        target_device = runtime.resolve_device(device)
        soup_model.to(target_device)
        charts = datasets.load_split_charts(experiment.dataset, split)
        eval_batch_size = max(1, int(batch_size))
        save_probs_str = (
            str(save_val_probs).strip() if save_val_probs is not None else ""
        )
        none_preds, hs_preds, he_preds = evaluation.predict_charts_slots_and_holds(
            soup_model,
            charts,
            max_beats=experiment.dataset.max_beats,
            batch_size=eval_batch_size,
            include_hold_probs=bool(save_probs_str),
            self_cond_passes=int(self_cond_passes),
            self_cond_mask_ratio=float(self_cond_mask_ratio),
            self_cond_blend=float(self_cond_blend),
        )
        if save_probs_str:
            npz_path = evaluation.save_val_probs_npz(
                save_probs_str,
                charts,
                none_preds,
                hold_start_probs=hs_preds,
                hold_end_probs=he_preds,
            )
            summary["val_probs_path"] = str(npz_path)

        slot_report = evaluation.evaluate_slot48(
            soup_model,
            charts,
            seed=experiment.run.seed,
            max_beats=experiment.dataset.max_beats,
            none_predictions=none_preds,
            batch_size=eval_batch_size,
        )
        summary["eval"] = evaluation.report_as_dict(slot_report, weights="soup")

        if diagnose_grounding:
            grounding_report = evaluation.evaluate_audio_grounding(
                soup_model,
                charts,
                threshold=threshold,
                max_beats=experiment.dataset.max_beats,
                seed=experiment.run.seed,
                none_predictions=none_preds,
                self_cond_passes=int(self_cond_passes),
                self_cond_mask_ratio=float(self_cond_mask_ratio),
                self_cond_blend=float(self_cond_blend),
            )
            summary["grounding"] = grounding_report.as_dict()

        if error_breakdown:
            breakdown_report = diagnostics.error_breakdown_from_predictions(
                charts,
                none_preds,
                threshold=threshold,
            )
            summary["error_breakdown"] = breakdown_report.as_dict()

    if report_json is not None and str(report_json).strip():
        report_path = pathlib.Path(report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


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
