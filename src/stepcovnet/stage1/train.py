"""CLI entrypoint: ``python -m stepcovnet.stage1.train``."""

from __future__ import annotations

import argparse

from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import config, trainers


def _build_parser() -> argparse.ArgumentParser:
    parser = pc.build_base_train_parser(
        "Train PyTorch ITGPT-faithful hierarchical transformer placement (48-slot).",
        precision_default=None,
        precision_help=(
            "Override precision (defaults to 'auto' when config mixed_precision=True)."
        ),
        device_help="Target device ('auto', 'cuda', 'cuda:0', 'mps', 'cpu').",
        include_fresh=True,
        fresh_help="Ignore resume backup checkpoint and start from epoch 0.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile on the forward logits graph.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run PyTorch ITGPT placement training.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    experiment = config.ItgptExperimentConfig.from_json(args.config)
    pc.apply_train_cli_overrides(experiment.run, args)
    trainers.train_placement(
        experiment,
        device=args.device,
        precision=args.precision,
        compile_model=bool(args.compile),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
