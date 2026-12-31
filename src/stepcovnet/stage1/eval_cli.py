"""CLI module for ITGPT hierarchical transformer placement evaluation."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from stepcovnet.core import wsl_gpu
from stepcovnet.dataset_prep import training_index
from stepcovnet.stage1 import (
    beat_hmm,
    config,
    datasets,
    diagnostics,
    evaluation,
    trainers,
)

__all__ = ["build_parser", "main", "resolve_model_path"]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ITGPT placement evaluation.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate ITGPT placement: M-slot48 F1, grounding, and error breakdown.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--model_path", default="")
    parser.add_argument("--output", default="")
    parser.add_argument(
        "--split",
        default=training_index.SPLIT_VAL,
        help="Manifest split to score (default: val)",
    )
    parser.add_argument(
        "--diagnose_grounding",
        action="store_true",
        help=(
            "Run none/shuffle/zeros beat-audio corruption grounding ablation "
            "while keeping scalar bpm/difficulty intact."
        ),
    )
    parser.add_argument(
        "--slice_breakdown",
        action="store_true",
        help=(
            "Compute M-slot48 F1/P/R breakdowns by subdivision, song position, "
            "meter bucket, and pack."
        ),
    )
    parser.add_argument(
        "--error_breakdown",
        action="store_true",
        help=(
            "Compute structured error breakdown (subdivisions, timing offsets, "
            "packs, meters, beat phase, song sections, calibration, worst charts)."
        ),
    )
    parser.add_argument(
        "--breakdown_output",
        default="",
        help=(
            "Optional JSON path for --error_breakdown (defaults to "
            "eval_val_breakdown.json next to --output or in model_output_dir)."
        ),
    )
    parser.add_argument(
        "--diagnose_decoding",
        action="store_true",
        help=(
            "Compare zero-training decoding strategies (fixed 0.5, top-K density "
            "matching, clamped top-K, LOSO subdivision thresholds, and combined)."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Slot occupancy cutoff for diagnostic mode (default: 0.5).",
    )
    parser.add_argument(
        "--save_val_probs",
        default="",
        help=(
            "Optional .npz path to save compact float16 per-chart onset (and "
            "optional hold) probabilities, targets, and chart metadata."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device ('auto', 'cuda', 'tpu', 'xla', 'mps', 'cpu').",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Length-bucketed evaluation batch size for nn.Module (default: 4).",
    )
    parser.add_argument(
        "--beat_vocab_blend_weight",
        type=float,
        default=0.0,
        help=(
            "Decode-time blend weight toward canonical beat-vocab log-odds "
            "(default: 0.0, disabled)."
        ),
    )
    parser.add_argument(
        "--beat_vocab_temp",
        type=float,
        default=1.0,
        help="Softmax temperature for beat-vocab decode blending (default: 1.0).",
    )
    parser.add_argument(
        "--beat_hmm_alpha",
        type=float,
        default=0.0,
        help=(
            "Opt-in Soft Forward-Backward HMM marginal blend weight in [0, 1] "
            "(default: 0.0, disabled; mines transitions strictly from train split)."
        ),
    )
    parser.add_argument(
        "--beat_hmm_gamma",
        type=float,
        default=0.15,
        help="Transition prior weight gamma >= 0 for HMM decode (default: 0.15).",
    )
    parser.add_argument(
        "--beat_hmm_gamma_min",
        type=float,
        default=None,
        help=(
            "Optional lower transition exponent bound gamma_min >= 0 used when "
            "modulating HMM transitions via beat_transition_logits (default: None)."
        ),
    )
    parser.add_argument(
        "--beat_hmm_gamma_max",
        type=float,
        default=None,
        help=(
            "Optional upper transition exponent bound gamma_max >= 0 used when "
            "modulating HMM transitions via beat_transition_logits (default: None)."
        ),
    )
    parser.add_argument(
        "--beat_card_weight",
        type=float,
        default=0.0,
        help=(
            "Non-negative log-emission weight on log_softmax(beat_card_logits) "
            "during HMM decoding (default: 0.0, disabled)."
        ),
    )
    parser.add_argument(
        "--self_cond_passes",
        type=int,
        default=1,
        help=(
            "Iterative eval MaskGIT refinement passes (>= 1; default 1 keeps exact "
            "baseline behavior, >= 2 runs iterative draft_probs passes)."
        ),
    )
    parser.add_argument(
        "--self_cond_mask_ratio",
        type=float,
        default=0.0,
        help=(
            "Fraction in [0, 1) of highest-entropy active beats masked out between "
            "iterative self-conditioning passes (default: 0.0)."
        ),
    )
    parser.add_argument(
        "--self_cond_blend",
        type=float,
        default=1.0,
        help=(
            "Logit blend weight in [0, 1] between Pass-1 logits and final Pass-K "
            "logits when --self_cond_passes >= 2 (default: 1.0)."
        ),
    )
    return parser


def resolve_model_path(
    experiment: config.ItgptExperimentConfig, model_path: str
) -> str:
    """Return an explicit checkpoint path or the saved PyTorch artifact.

    Args:
        experiment: Placement experiment config.
        model_path: Optional override path.

    Returns:
        Path to a ``.pt`` file.

    Raises:
        FileNotFoundError: If no unique checkpoint exists.
    """
    if model_path:
        return model_path
    model_dir = pathlib.Path(experiment.run.model_output_dir)
    named = model_dir / f"{experiment.run.model_name}.pt"
    preferred = (
        model_dir / trainers.BEST_SLOT_F1_CHECKPOINT_FILENAME,
        model_dir / trainers.BEST_CHECKPOINT_FILENAME,
        named,
        model_dir / trainers.LAST_CHECKPOINT_FILENAME,
    )
    for candidate in preferred:
        if candidate.is_file():
            return str(candidate)
    pt_files = sorted(path.name for path in model_dir.glob("*.pt"))
    if len(pt_files) != 1:
        raise FileNotFoundError(
            f"expected best_slot_f1.pt, best.pt, {named.name}, last.pt, or one .pt in "
            f"{model_dir}, found {pt_files!r}"
        )
    return str(model_dir / pt_files[0])


def main(argv: list[str] | None = None) -> int:
    """Run ITGPT placement evaluation.

    Args:
        argv: Optional argument list.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    dev_norm = str(args.device).strip().lower()
    if dev_norm in ("", "auto", "cuda") or dev_norm.startswith("cuda:"):
        wsl_gpu.guard_pytorch_gpu_job(__file__)
    experiment = config.ItgptExperimentConfig.from_json(args.config)
    model_path = resolve_model_path(experiment, args.model_path)
    model = trainers.load_placement_model(model_path, device=args.device)
    charts = datasets.load_split_charts(experiment.dataset, args.split)
    eval_batch_size = max(1, int(args.batch_size))
    blend_weight = float(args.beat_vocab_blend_weight)
    vocab_temp = float(args.beat_vocab_temp)
    hmm_alpha = float(args.beat_hmm_alpha)
    hmm_gamma = float(args.beat_hmm_gamma)
    hmm_gamma_min = (
        float(args.beat_hmm_gamma_min) if args.beat_hmm_gamma_min is not None else None
    )
    hmm_gamma_max = (
        float(args.beat_hmm_gamma_max) if args.beat_hmm_gamma_max is not None else None
    )
    card_weight = float(args.beat_card_weight)
    self_cond_passes = int(args.self_cond_passes)
    self_cond_mask_ratio = float(args.self_cond_mask_ratio)
    self_cond_blend = float(args.self_cond_blend)
    hmm_params = (
        beat_hmm.mine_transitions_for_split(
            experiment.dataset,
            split=training_index.SPLIT_TRAIN,
            vocab_patterns=getattr(model, "beat_vocab_patterns", None),
        )
        if hmm_alpha > 0.0
        else None
    )
    unwrapped_model = getattr(model, "_orig_mod", model)
    has_hold_head = bool(getattr(unwrapped_model, "hold_event_head", False))
    has_hdur_head = bool(
        getattr(unwrapped_model, "use_hold_duration_head", False)
        or getattr(unwrapped_model, "hold_dur_head", None) is not None
    )
    has_jump_head = bool(getattr(unwrapped_model, "jump_event_head", False))
    pred_aux: dict[str, list[np.ndarray]] | None = (
        {} if (args.save_val_probs or has_hdur_head or has_jump_head) else None
    )
    none_preds, hs_preds, he_preds = evaluation.predict_charts_slots_and_holds(
        model,
        charts,
        max_beats=experiment.dataset.max_beats,
        batch_size=eval_batch_size,
        include_hold_probs=bool(args.save_val_probs or has_hold_head),
        beat_vocab_blend_weight=blend_weight,
        beat_vocab_temp=vocab_temp,
        beat_hmm_alpha=hmm_alpha,
        beat_hmm_gamma=hmm_gamma,
        beat_hmm_params=hmm_params,
        beat_hmm_gamma_min=hmm_gamma_min,
        beat_hmm_gamma_max=hmm_gamma_max,
        beat_card_weight=card_weight,
        self_cond_passes=self_cond_passes,
        self_cond_mask_ratio=self_cond_mask_ratio,
        self_cond_blend=self_cond_blend,
        out_aux=pred_aux,
    )
    hdur_preds = pred_aux.get("hold_dur_logits") if pred_aux is not None else None
    jump_preds = pred_aux.get("jump_probs") if pred_aux is not None else None
    hold_metrics = (
        evaluation.score_hold_event_predictions(
            hs_preds,
            he_preds,
            charts,
            threshold=args.threshold,
            hold_dur_preds=hdur_preds,
            jump_preds=jump_preds,
        )
        if hs_preds is not None and he_preds is not None
        else {}
    )
    if args.save_val_probs:
        trans_preds = (
            pred_aux.get("beat_transition_probs") if pred_aux is not None else None
        )
        npz_path = evaluation.save_val_probs_npz(
            args.save_val_probs,
            charts,
            none_preds,
            hold_start_probs=hs_preds,
            hold_end_probs=he_preds,
            beat_transition_probs=trans_preds,
            jump_probs=jump_preds,
        )
        print(f"Saved cached val probabilities to {npz_path}", flush=True)

    if args.diagnose_grounding:
        grounding_report = evaluation.evaluate_audio_grounding(
            model,
            charts,
            threshold=args.threshold,
            max_beats=experiment.dataset.max_beats,
            seed=experiment.run.seed,
            batch_size=eval_batch_size,
            none_predictions=none_preds,
            beat_vocab_blend_weight=blend_weight,
            beat_vocab_temp=vocab_temp,
            beat_hmm_alpha=hmm_alpha,
            beat_hmm_gamma=hmm_gamma,
            beat_hmm_params=hmm_params,
            beat_hmm_gamma_min=hmm_gamma_min,
            beat_hmm_gamma_max=hmm_gamma_max,
            beat_card_weight=card_weight,
            self_cond_passes=self_cond_passes,
            self_cond_mask_ratio=self_cond_mask_ratio,
            self_cond_blend=self_cond_blend,
        )
        payload = grounding_report.as_dict()
        payload["model_path"] = model_path
        payload["config_path"] = args.config
        payload["framework"] = "pytorch"
        if hold_metrics:
            payload["hold_metrics"] = hold_metrics
        default_filename = "eval_val_grounding.json"
        output = args.output or str(
            pathlib.Path(experiment.run.model_output_dir) / default_filename
        )
        output_file = pathlib.Path(output)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
    elif args.slice_breakdown:
        payload = evaluation.evaluate_slot48_slices(
            model,
            charts,
            threshold=args.threshold,
            max_beats=experiment.dataset.max_beats,
            none_predictions=none_preds,
            batch_size=eval_batch_size,
        )
        payload["model_path"] = model_path
        payload["config_path"] = args.config
        default_filename = "eval_val_slices.json"
        output = args.output or str(
            pathlib.Path(experiment.run.model_output_dir) / default_filename
        )
        output_file = pathlib.Path(output)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
    elif args.diagnose_decoding:
        payload = evaluation.evaluate_decoding_strategies(
            model,
            charts,
            max_beats=experiment.dataset.max_beats,
            none_predictions=none_preds,
            batch_size=eval_batch_size,
        )
        payload["model_path"] = model_path
        payload["config_path"] = args.config
        default_filename = "eval_val_decoding.json"
        output = args.output or str(
            pathlib.Path(experiment.run.model_output_dir) / default_filename
        )
        output_file = pathlib.Path(output)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
    elif not args.error_breakdown:
        report = evaluation.evaluate_slot48(
            model,
            charts,
            seed=experiment.run.seed,
            max_beats=experiment.dataset.max_beats,
            none_predictions=none_preds,
            batch_size=eval_batch_size,
        )
        payload = evaluation.report_as_dict(report, weights="eval")
        if hold_metrics:
            payload["hold_metrics"] = hold_metrics
        default_filename = "eval_val_slot48.json"
        output = args.output or str(
            pathlib.Path(experiment.run.model_output_dir) / default_filename
        )
        output_file = pathlib.Path(output)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))

    if args.error_breakdown:
        assert none_preds is not None
        breakdown_report = diagnostics.error_breakdown_from_predictions(
            charts,
            none_preds,
            threshold=args.threshold,
        )
        b_payload = breakdown_report.as_dict()
        b_payload["model_path"] = model_path
        b_payload["config_path"] = args.config
        b_payload["framework"] = "pytorch"
        if args.breakdown_output:
            breakdown_path = pathlib.Path(args.breakdown_output)
        elif args.output and not args.diagnose_grounding:
            breakdown_path = pathlib.Path(args.output)
        elif args.output and args.diagnose_grounding:
            breakdown_path = (
                pathlib.Path(args.output).parent / "eval_val_breakdown.json"
            )
        else:
            breakdown_path = (
                pathlib.Path(experiment.run.model_output_dir)
                / "eval_val_breakdown.json"
            )
        breakdown_path.parent.mkdir(parents=True, exist_ok=True)
        breakdown_path.write_text(
            json.dumps(b_payload, indent=2) + "\n", encoding="utf-8"
        )
        print(breakdown_report.format_text())
    return 0
