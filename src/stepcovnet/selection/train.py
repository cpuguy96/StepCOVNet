"""CLI entrypoint: ``python -m stepcovnet.selection.train``."""

from __future__ import annotations

import argparse

from stepcovnet.selection import config, trainers


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train PyTorch Stage-2 step selection (DDC LSTM, DDCL ConvLSTM, ITGPT)."
        ),
    )
    parser.add_argument("--config", required=True, help="Path to selection JSON config")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps_per_epoch", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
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
        help="Enable torch.compile on the training forward pass.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore resume_state.pt and start from epoch 0.",
    )
    parser.add_argument(
        "--init_weights",
        type=str,
        default=None,
        help="Optional pretrained checkpoint path for transfer initialization.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run PyTorch Stage-2 step selection training.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    experiment = config.SelectionExperimentConfig.from_json(args.config)
    if args.epochs is not None:
        experiment.run.epoch = args.epochs
    if args.steps_per_epoch is not None:
        experiment.run.steps_per_epoch = args.steps_per_epoch
    if args.batch_size is not None:
        experiment.dataset.batch_size = args.batch_size
    if args.model_output_dir:
        experiment.run.model_output_dir = args.model_output_dir
    if args.fresh:
        experiment.run.resume = False
    if args.init_weights:
        experiment.run.init_weights_path = args.init_weights
    trainers.train_selection(
        experiment,
        device=args.device,
        precision=args.precision,
        compile_model=bool(args.compile),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
