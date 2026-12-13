"""CLI module for DDC placement evaluation."""

from __future__ import annotations

import argparse
import json
import pathlib

from stepcovnet import runtime
from stepcovnet.baselines.ddc import config, datasets, evaluation, slot48, trainers
from stepcovnet.core import wsl_gpu
from stepcovnet.dataset_prep import training_index

__all__ = ["build_parser", "main", "resolve_model_path"]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for DDC placement evaluation.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate DDC C-LSTM placement: Hamming ±20 ms F1 and timing_match."
        ),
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
        "--slot48",
        action="store_true",
        help="Also snap Hamming peaks onto M-slot48 (POST conversion).",
    )
    parser.add_argument("--device", default="auto")
    return parser


def resolve_model_path(
    experiment: config.PlacementExperimentConfig, model_path: str
) -> str:
    """Return an explicit checkpoint path or the saved PyTorch artifact.

    Args:
        experiment: DDC placement experiment configuration.
        model_path: Optional explicit checkpoint path override.

    Returns:
        Resolved checkpoint file path string.

    Raises:
        FileNotFoundError: If no unique ``.pt`` checkpoint exists in the run dir.
    """
    if model_path:
        return model_path
    model_dir = pathlib.Path(experiment.run.model_output_dir)
    preferred = (
        model_dir / trainers.BEST_CHECKPOINT_FILENAME,
        model_dir / f"{experiment.run.model_name}.pt",
        model_dir / "last.pt",
    )
    for candidate in preferred:
        if candidate.is_file():
            return str(candidate)
    pt_files = sorted(path.name for path in model_dir.glob("*.pt"))
    if len(pt_files) != 1:
        raise FileNotFoundError(f"expected one .pt in {model_dir}, found {pt_files!r}")
    return str(model_dir / pt_files[0])


def main(argv: list[str] | None = None) -> int:
    """Run DDC placement evaluation.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code (``0`` on success).
    """
    args = build_parser().parse_args(argv)
    wsl_gpu.guard_pytorch_gpu_job(__file__)
    device = runtime.resolve_device(args.device)
    experiment = config.PlacementExperimentConfig.from_json(args.config)
    model_path = resolve_model_path(experiment, args.model_path)
    output_path = args.output or str(
        pathlib.Path(experiment.run.model_output_dir) / "eval_val_ddc.json"
    )
    model = trainers.load_placement_model(model_path, device=device)
    charts = datasets.load_split_charts(experiment.dataset, args.split)
    report = evaluation.evaluate_placement(
        model, charts, seed=experiment.run.seed, device=device
    )
    pathlib.Path(output_path).write_text(
        json.dumps(report.as_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report.as_dict(), indent=2))
    if args.slot48:
        slot_report = slot48.evaluate_peak_times_as_slot48(
            charts,
            [row.pred_times for row in report.charts],
            seed=experiment.run.seed,
        )
        slot_payload = slot48.report_as_dict(slot_report)
        slot_path = str(
            pathlib.Path(experiment.run.model_output_dir) / "eval_val_slot48.json"
        )
        pathlib.Path(slot_path).write_text(
            json.dumps(slot_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(slot_payload, indent=2))
    return 0
