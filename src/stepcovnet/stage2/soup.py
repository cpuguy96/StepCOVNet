"""Average weights of same-architecture Stage-2 selection checkpoints."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from collections.abc import Sequence
from typing import Any

import torch

from stepcovnet import runtime
from stepcovnet.stage2 import config, datasets, evaluation, models

__all__ = [
    "average_state_dicts",
    "build_parser",
    "main",
    "soup_selection_checkpoints",
]


def _load_raw_selection_payload(
    path: pathlib.Path,
) -> tuple[config.SelectionExperimentConfig, dict[str, torch.Tensor], dict[str, Any]]:
    """Load and validate a raw ``stepcovnet_selection_v1`` checkpoint payload."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "stepcovnet_selection_v1"
        or "experiment" not in payload
        or "state_dict" not in payload
    ):
        raise ValueError(
            f"Checkpoint {path} is not a valid stepcovnet_selection_v1 model checkpoint"
        )
    exp = config.SelectionExperimentConfig.from_dict(payload["experiment"])
    state_dict = payload["state_dict"]
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"Checkpoint {path} contains an empty state_dict")
    return exp, state_dict, dict(payload.get("extra", {}))


def _validate_soup_compatibility(
    ref_exp: config.SelectionExperimentConfig,
    ref_state: dict[str, torch.Tensor],
    other_exp: config.SelectionExperimentConfig,
    other_state: dict[str, torch.Tensor],
    *,
    ref_path: pathlib.Path,
    other_path: pathlib.Path,
) -> None:
    """Ensure two checkpoints share identical architecture and ``state_dict`` layout."""
    if ref_exp.model.as_dict() != other_exp.model.as_dict():
        raise ValueError(
            f"Model config mismatch between {ref_path} and {other_path}: "
            f"{ref_exp.model.model_type} != {other_exp.model.model_type} "
            "or architecture fields differ"
        )
    ds_keys = (
        "aux_dim",
        "audio_feature_type",
        "mert_file_suffix",
        "secondary_mert_file_suffix",
        "audio_radius",
        "motif_version",
        "motif_top_k",
        "use_motif_v3_rhythm_context",
        "use_future_rhythm_lookahead",
        "use_local_audio_sim_input",
        "use_drum_local_sim_input",
        "use_chroma_contour_sim_input",
    )
    for attr in ds_keys:
        if getattr(ref_exp.dataset, attr) != getattr(other_exp.dataset, attr):
            raise ValueError(
                f"Dataset feature mismatch on {attr!r} between {ref_path} and "
                f"{other_path}: {getattr(ref_exp.dataset, attr)!r} vs "
                f"{getattr(other_exp.dataset, attr)!r}"
            )
    if list(ref_state.keys()) != list(other_state.keys()):
        raise ValueError(f"state_dict keys differ between {ref_path} and {other_path}")
    for key, ref_t in ref_state.items():
        other_t = other_state[key]
        if ref_t.shape != other_t.shape:
            raise ValueError(
                f"Tensor shape mismatch on {key!r} between {ref_path} and "
                f"{other_path}: {tuple(ref_t.shape)} vs {tuple(other_t.shape)}"
            )


def average_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute weighted average of compatible PyTorch ``state_dict`` mappings.

    Floating-point tensors are accumulated in ``torch.float64`` for numerical
    accuracy and cast back to the reference tensor's dtype. Non-floating buffers
    are copied from the first state dict after validating matching shapes/keys.

    Args:
        state_dicts: One or more compatible ``state_dict`` mappings.
        weights: Optional non-negative weights normalized to sum to ``1.0``.
            When ``None``, averages uniformly.

    Returns:
        Averaged ``state_dict`` on CPU.

    Raises:
        ValueError: If ``state_dicts`` is empty or keys/shapes differ.
    """
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    norm_w = evaluation.normalize_ensemble_weights(len(state_dicts), weights)
    ref = state_dicts[0]
    ref_keys = list(ref.keys())
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if list(sd.keys()) != ref_keys:
            raise ValueError(f"state_dict[{idx}] keys differ from state_dict[0]")
        for k in ref_keys:
            if sd[k].shape != ref[k].shape:
                raise ValueError(
                    f"Tensor shape mismatch on {k!r} at index {idx}: "
                    f"{tuple(sd[k].shape)} vs {tuple(ref[k].shape)}"
                )

    out: dict[str, torch.Tensor] = {}
    for k, ref_t in ref.items():
        if ref_t.is_floating_point():
            acc = torch.zeros(ref_t.shape, dtype=torch.float64)
            for w, sd in zip(norm_w, state_dicts, strict=True):
                acc.add_(sd[k].detach().cpu().to(torch.float64), alpha=float(w))
            out[k] = acc.to(dtype=ref_t.dtype)
        else:
            out[k] = ref_t.detach().cpu().clone()
    return out


def _resolve_eval_dataset_config(
    ref_exp: config.SelectionExperimentConfig,
    *,
    data_index: str | None,
    data_root: str | None,
) -> config.SelectionExperimentConfig:
    ds = ref_exp.dataset
    ds_updates: dict[str, Any] = {
        "mirror_augment": False,
        "mirror_modes": (0,),
        "motif_dropout_prob": 0.0,
    }
    if data_index is not None:
        ds_updates["training_index_path"] = str(data_index)
    if data_root is not None:
        ds_updates["data_root"] = str(data_root)
    eval_ds = dataclasses.replace(ds, **ds_updates)
    return dataclasses.replace(ref_exp, dataset=eval_ds)


def soup_selection_checkpoints(
    checkpoint_paths: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    *,
    weights: Sequence[float] | None = None,
    greedy_val: bool = False,
    split: str = "val",
    k4_tta: bool = False,
    k4_tta_blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    device: str = "auto",
    precision: str | None = "auto",
    run_eval: bool = False,
    data_index: str | None = None,
    data_root: str | None = None,
    max_charts: int | None = None,
    output_json: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Average compatible selection checkpoints and write a souped ``.pt`` file.

    Args:
        checkpoint_paths: Two or more (or one+) compatible checkpoint paths.
        output_path: Destination ``.pt`` file for the averaged model checkpoint.
        weights: Optional positive weights matching ``checkpoint_paths`` (mutually
            exclusive with ``greedy_val=True``).
        greedy_val: When True, rank candidates by validation NLL and greedily
            retain each subsequent checkpoint only if uniform averaging improves
            validation NLL by ``> 1e-6``.
        split: Dataset split (``"val"`` or ``"train"``) used for ``greedy_val``
            and ``run_eval``.
        k4_tta: When True, score ``greedy_val`` using 4-way K4-TTA NLL instead
            of single-view NLL.
        k4_tta_blend_mode: Blend mode (``"probs"`` or ``"logits"``) for K4-TTA.
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at ``t=0`` when
            K4-TTA is active.
        device: Target compute device string (``"auto"``, ``"cpu"``, ``"cuda"``).
        precision: Inference precision string (``"auto"``, ``"fp32"``, ``"bf16"``,
            ``"fp16"``) passed to :func:`evaluation.evaluate_selection_charts`.
        run_eval: When True, evaluate the final saved soup checkpoint (single-view
            and K4-TTA) and include reports in the returned summary.
        data_index: Optional override for dataset index JSON path.
        data_root: Optional override for dataset root directory.
        max_charts: Optional cap on evaluated charts.
        output_json: Optional JSON path to write summary/evaluation results.

    Returns:
        Summary dictionary containing ``output_path``, ``soup_sources``,
        ``soup_weights``, ``soup_mode``, and optional evaluation metrics.

    Raises:
        ValueError: If inputs are empty, incompatible, or invalidly combined.
    """
    if not checkpoint_paths:
        raise ValueError("checkpoint_paths must be non-empty")
    if greedy_val and weights is not None:
        raise ValueError("--weights cannot be combined with --greedy_val")

    paths = [pathlib.Path(p) for p in checkpoint_paths]
    ref_exp, ref_state, ref_extra = _load_raw_selection_payload(paths[0])
    loaded_states: list[dict[str, torch.Tensor]] = [ref_state]
    for p in paths[1:]:
        exp_i, state_i, _ = _load_raw_selection_payload(p)
        _validate_soup_compatibility(
            ref_exp,
            ref_state,
            exp_i,
            state_i,
            ref_path=paths[0],
            other_path=p,
        )
        loaded_states.append(state_i)

    eval_exp: config.SelectionExperimentConfig | None = None
    eval_charts: list[datasets.SelectionChart] | None = None
    target_device: torch.device | None = None
    if greedy_val or run_eval:
        target_device = runtime.resolve_device(device)
        eval_exp = _resolve_eval_dataset_config(
            ref_exp, data_index=data_index, data_root=data_root
        )
        eval_charts = datasets.load_selection_split(eval_exp.dataset, split=split)
        if max_charts is not None:
            eval_charts = eval_charts[: max(1, int(max_charts))]
        datasets.precompute_selection_aux(
            eval_charts,
            dataclasses.replace(eval_exp.dataset, mirror_augment=False),
            include_motif_v3=config.uses_motif_v3(eval_exp.dataset, eval_exp.model),
            motif_v3_top_k=config.effective_motif_top_k(
                eval_exp.dataset, eval_exp.model
            ),
            include_ddcl_mert_pooled=eval_exp.model.use_ddc_step_mert,
        )

    candidate_losses: dict[str, float] = {}
    eff_ddcl_target_steps = (
        evaluation.resolve_effective_ddcl_target_steps(0, eval_exp, target_device)
        if eval_exp is not None and target_device is not None
        else 1
    )
    if greedy_val:
        assert (
            eval_exp is not None
            and eval_charts is not None
            and target_device is not None
        )
        probe_model = models.build_selection_model(ref_exp).to(target_device)
        probe_model.eval()
        scored: list[tuple[float, int]] = []
        for idx, sd in enumerate(loaded_states):
            probe_model.load_state_dict(sd, strict=True)
            rep = evaluation.evaluate_selection_charts(
                probe_model,
                eval_charts,
                eval_exp,
                device=target_device,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                precision=precision,
                eval_chart_batch_size=16,
                ddcl_target_steps=eff_ddcl_target_steps,
            )
            loss_val = float(rep["micro"]["loss"])
            candidate_losses[str(paths[idx])] = loss_val
            scored.append((loss_val, idx))
        scored.sort(key=lambda item: (item[0], item[1]))

        selected_indices = [scored[0][1]]
        best_loss = scored[0][0]
        for _cand_loss, cand_idx in scored[1:]:
            trial_indices = [*selected_indices, cand_idx]
            trial_sd = average_state_dicts([loaded_states[i] for i in trial_indices])
            probe_model.load_state_dict(trial_sd, strict=True)
            rep_trial = evaluation.evaluate_selection_charts(
                probe_model,
                eval_charts,
                eval_exp,
                device=target_device,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                precision=precision,
                eval_chart_batch_size=16,
                ddcl_target_steps=eff_ddcl_target_steps,
            )
            trial_loss = float(rep_trial["micro"]["loss"])
            if trial_loss < best_loss - 1e-6:
                selected_indices = trial_indices
                best_loss = trial_loss

        soup_sources = [str(paths[i]) for i in selected_indices]
        soup_weights = evaluation.normalize_ensemble_weights(
            len(selected_indices), None
        )
        soup_state = average_state_dicts([loaded_states[i] for i in selected_indices])
        soup_mode = "greedy_val"
    else:
        soup_weights = evaluation.normalize_ensemble_weights(
            len(loaded_states), weights
        )
        soup_sources = [str(p) for p in paths]
        soup_state = average_state_dicts(loaded_states, soup_weights)
        soup_mode = "weighted" if weights is not None else "uniform"
        best_loss = float("nan")

    soup_model = models.build_selection_model(ref_exp)
    soup_model.load_state_dict(soup_state, strict=True)
    soup_model.eval()

    extra_meta: dict[str, Any] = {
        "soup_sources": soup_sources,
        "soup_weights": soup_weights,
        "soup_mode": soup_mode,
    }
    if candidate_losses:
        extra_meta["candidate_val_losses"] = candidate_losses
        extra_meta["greedy_val_best_loss"] = best_loss
    if "epoch" in ref_extra:
        extra_meta["ref_epoch"] = ref_extra["epoch"]

    out_pt = pathlib.Path(output_path)
    models.save_selection_checkpoint(soup_model, ref_exp, out_pt, extra=extra_meta)

    summary: dict[str, Any] = {
        "output_path": str(out_pt),
        "model_type": ref_exp.model.model_type,
        "soup_sources": soup_sources,
        "soup_weights": soup_weights,
        "soup_mode": soup_mode,
    }
    if candidate_losses:
        summary["candidate_val_losses"] = candidate_losses
        summary["greedy_val_best_loss"] = best_loss

    if run_eval:
        assert (
            eval_exp is not None
            and eval_charts is not None
            and target_device is not None
        )
        soup_model.to(target_device)
        eval_single = evaluation.evaluate_selection_charts(
            soup_model,
            eval_charts,
            eval_exp,
            device=target_device,
            k4_tta=False,
            precision=precision,
            eval_chart_batch_size=16,
            ddcl_target_steps=eff_ddcl_target_steps,
        )
        eval_k4 = evaluation.evaluate_selection_charts(
            soup_model,
            eval_charts,
            eval_exp,
            device=target_device,
            k4_tta=True,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            precision=precision,
            eval_chart_batch_size=16,
            ddcl_target_steps=eff_ddcl_target_steps,
        )
        summary["eval"] = eval_single
        summary["k4_tta"] = eval_k4

    if output_json is not None:
        json_path = pathlib.Path(output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Stage-2 selection checkpoint souping.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Average weights of same-architecture Stage-2 selection checkpoints."
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Input Stage-2 selection .pt checkpoints sharing model architecture.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination .pt checkpoint path for the souped model.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative checkpoint weights (default: uniform 1/N).",
    )
    parser.add_argument(
        "--greedy_val",
        action="store_true",
        help="Greedily retain checkpoints that improve validation NLL.",
    )
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument(
        "--k4_tta",
        action="store_true",
        help="Use 4-way K4-TTA validation NLL during --greedy_val scoring.",
    )
    parser.add_argument(
        "--k4_tta_blend_mode",
        default="probs",
        choices=("probs", "logits"),
    )
    parser.add_argument("--k4_tta_keep_step0", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--precision",
        default="auto",
        choices=("auto", "fp32", "bf16", "fp16"),
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Evaluate final saved soup checkpoint (single + K4-TTA).",
    )
    parser.add_argument("--data_index", default=None)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--max_charts", type=int, default=None)
    parser.add_argument("--output_json", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Stage-2 selection checkpoint weight souping.

    Args:
        argv: Optional command-line argument sequence.

    Returns:
        Process exit code (``0`` on success).
    """
    args = build_parser().parse_args(argv)
    summary = soup_selection_checkpoints(
        args.checkpoints,
        args.output,
        weights=args.weights,
        greedy_val=bool(args.greedy_val),
        split=str(args.split),
        k4_tta=bool(args.k4_tta),
        k4_tta_blend_mode=str(args.k4_tta_blend_mode),
        k4_tta_keep_step0=bool(args.k4_tta_keep_step0),
        device=str(args.device),
        precision=str(args.precision) if args.precision else None,
        run_eval=bool(args.eval),
        data_index=args.data_index,
        data_root=args.data_root,
        max_charts=args.max_charts,
        output_json=args.output_json,
    )
    print(
        f"[soup] mode={summary['soup_mode']} kept={len(summary['soup_sources'])} "
        f"weights={[round(w, 4) for w in summary['soup_weights']]} "
        f"-> {summary['output_path']}"
    )
    if "eval" in summary:
        m_s = summary["eval"]["micro"]
        m_k = summary["k4_tta"]["micro"]
        print(
            f"  SINGLE: loss={m_s['loss']:.4f} top1={m_s['top1_acc']:.4f} "
            f"hold={m_s['hold_acc']:.4f}"
        )
        print(
            f"  K4-TTA: loss={m_k['loss']:.4f} top1={m_k['top1_acc']:.4f} "
            f"hold={m_k['hold_acc']:.4f}"
        )
    return 0
