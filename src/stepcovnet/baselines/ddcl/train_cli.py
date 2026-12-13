"""CLI module for DDCL ConvLSTM step placement training."""

from __future__ import annotations

import argparse

from stepcovnet.baselines.ddcl import config, trainers
from stepcovnet.core import wsl_gpu

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for DDCL placement training.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Train DDCL-faithful ConvLSTM step placement (48-slot).",
    )
    parser.add_argument("--config", required=True, help="Path to placement JSON config")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--steps_per_epoch", type=int, default=None)
    parser.add_argument("--model_output_dir", type=str, default=None)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore BackupAndRestore state and start from epoch 0.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run DDCL placement training.

    Args:
        argv: Optional argument list.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    wsl_gpu.guard_pytorch_gpu_job(__file__)
    experiment = config.DdclExperimentConfig.from_json(args.config)
    if args.epochs is not None:
        experiment.run.epoch = args.epochs
    if args.batch_size is not None:
        experiment.dataset.batch_size = args.batch_size
    if args.steps_per_epoch is not None:
        experiment.run.steps_per_epoch = args.steps_per_epoch
    if args.model_output_dir:
        experiment.run.model_output_dir = args.model_output_dir
    if args.fresh:
        experiment.run.resume = False
    trainers.train_placement(experiment)
    return 0
