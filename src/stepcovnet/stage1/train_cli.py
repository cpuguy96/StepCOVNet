"""CLI module for ITGPT hierarchical step placement training."""

from __future__ import annotations

import argparse

from stepcovnet.core import wsl_gpu
from stepcovnet.stage1 import config, trainers

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ITGPT placement training.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Train ITGPT-faithful hierarchical transformer placement (48-slot).",
    )
    parser.add_argument("--config", required=True, help="Path to placement JSON config")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps_per_epoch", type=int, default=None)
    parser.add_argument("--model_output_dir", type=str, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device ('auto', 'cuda', 'tpu', 'xla', 'mps', 'cpu').",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=("fp32", "bf16", "fp16", "auto"),
        help="Precision policy override.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile on the training model.",
    )
    parser.add_argument(
        "--init_weights",
        type=str,
        default=None,
        help=(
            "Optional .pt checkpoint path to initialize model weights for "
            "fine-tuning (optimizer/EMA start fresh)."
        ),
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore BackupAndRestore state and start from epoch 0.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from BackupAndRestore state when present (overrides config).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run ITGPT placement training.

    Args:
        argv: Optional argument list.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    dev_norm = str(args.device).strip().lower()
    if dev_norm in ("", "auto", "cuda") or dev_norm.startswith("cuda:"):
        wsl_gpu.guard_pytorch_gpu_job(__file__)
    from stepcovnet import runtime as step_runtime  # noqa: PLC0415

    step_runtime.configure_inductor_cache_env()
    experiment = config.ItgptExperimentConfig.from_json(args.config)
    if args.epochs is not None:
        experiment.run.epoch = args.epochs
    if args.steps_per_epoch is not None:
        experiment.run.steps_per_epoch = args.steps_per_epoch
    if args.model_output_dir:
        experiment.run.model_output_dir = args.model_output_dir
    if args.init_weights:
        experiment.run.init_weights_path = args.init_weights
    if args.fresh:
        experiment.run.resume = False
    elif args.resume:
        experiment.run.resume = True
    trainers.train_placement(
        experiment,
        device=args.device,
        precision=args.precision,
        compile_model=bool(args.compile),
    )
    return 0
