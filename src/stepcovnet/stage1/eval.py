"""CLI entrypoint: ``python -m stepcovnet.stage1.eval``."""

from __future__ import annotations

import argparse
import pathlib

from stepcovnet import runtime
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import config, datasets, diagnostics, evaluation, trainers


def _build_parser() -> argparse.ArgumentParser:
    parser = pc.build_base_eval_parser(
        "Evaluate PyTorch ITGPT placement: M-slot48 F1, grounding, and error breakdown.",
        split_default=training_index.SPLIT_VAL,
        split_help="Manifest split to score (default: val)",
        device_help="Target device ('auto', 'cuda', 'mps', 'cpu').",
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
        "--threshold",
        type=float,
        default=0.5,
        help="Slot occupancy cutoff for diagnostic mode (default: 0.5).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Length-bucketed evaluation batch size for nn.Module (default: 4).",
    )
    return parser


def _resolve_model_path(
    experiment: config.ItgptExperimentConfig,
    model_path: str,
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
    return pc.resolve_preferred_checkpoint(
        experiment.run.model_output_dir,
        experiment.run.model_name,
        model_path,
        require_exists=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Run PyTorch ITGPT placement evaluation.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    target_device = runtime.resolve_device(args.device)
    experiment = config.ItgptExperimentConfig.from_json(args.config)
    model_path = _resolve_model_path(experiment, args.model_path)
    model = trainers.load_placement_model(model_path, device=target_device)
    charts = datasets.load_split_charts(experiment.dataset, args.split)
    eval_batch_size = max(1, int(args.batch_size))
    if args.diagnose_grounding or args.error_breakdown:
        none_preds, _, _ = evaluation.predict_charts_slots_and_holds(
            model,
            charts,
            max_beats=experiment.dataset.max_beats,
            device=target_device,
            batch_size=eval_batch_size,
        )
    else:
        none_preds = None

    if args.diagnose_grounding:
        grounding_report = evaluation.evaluate_audio_grounding(
            model,
            charts,
            threshold=args.threshold,
            max_beats=experiment.dataset.max_beats,
            seed=experiment.run.seed,
            device=target_device,
            batch_size=eval_batch_size,
            none_predictions=none_preds,
        )
        payload = grounding_report.as_dict()
        payload["model_path"] = model_path
        payload["config_path"] = args.config
        payload["framework"] = "pytorch"
        default_filename = "eval_val_grounding.json"
        output = args.output or str(
            pathlib.Path(experiment.run.model_output_dir) / default_filename
        )
        pc.write_eval_report(output, payload, echo=True)
    elif not args.error_breakdown:
        report = evaluation.evaluate_slot48(
            model,
            charts,
            seed=experiment.run.seed,
            max_beats=experiment.dataset.max_beats,
            device=target_device,
            batch_size=eval_batch_size,
        )
        payload = evaluation.report_as_dict(report, weights="eval")
        default_filename = "eval_val_slot48.json"
        output = args.output or str(
            pathlib.Path(experiment.run.model_output_dir) / default_filename
        )
        pc.write_eval_report(output, payload, echo=True)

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
        pc.write_eval_report(breakdown_path, b_payload)
        print(breakdown_report.format_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
