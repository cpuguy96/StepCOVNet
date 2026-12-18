"""CLI entrypoint: ``python -m stepcovnet.baselines.ddc.train``."""

from __future__ import annotations

import argparse

from stepcovnet.baselines.ddc import config, trainers
from stepcovnet.slot48 import placement_common as pc


def _build_parser() -> argparse.ArgumentParser:
    parser = pc.build_base_train_parser(
        "Train PyTorch DDC C-LSTM placement (M-ddc-20ms).",
        config_help="Path to DDC JSON config",
        precision_default="fp32",
        include_fresh=False,
    )
    parser.add_argument(
        "--paper_faithful",
        action="store_true",
        help="Disable rnn_proj and set batch_size=256 (paper settings)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run PyTorch DDC placement training.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    experiment = config.PlacementExperimentConfig.from_json(args.config)
    if args.paper_faithful:
        experiment.apply_paper_faithful()
    pc.apply_train_cli_overrides(experiment.run, args, apply_fresh=False)
    trainers.train_placement(
        experiment,
        device=args.device,
        precision=args.precision,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
