"""CLI entrypoint: ``python -m stepcovnet.baselines.ddc.eval``."""

from __future__ import annotations

import argparse
import pathlib

from stepcovnet import runtime
from stepcovnet.baselines.ddc import config, datasets, evaluation, trainers
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import placement_common as pc


def _build_parser() -> argparse.ArgumentParser:
    return pc.build_base_eval_parser(
        "Evaluate PyTorch DDC C-LSTM placement (M-ddc-20ms).",
        split_default=training_index.SPLIT_VAL,
    )


def main(argv: list[str] | None = None) -> int:
    """Run PyTorch DDC placement evaluation.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    target_device = runtime.resolve_device(args.device)
    experiment = config.PlacementExperimentConfig.from_json(args.config)
    model_dir = pathlib.Path(experiment.run.model_output_dir)
    model_path = pc.resolve_preferred_checkpoint(
        model_dir,
        experiment.run.model_name,
        args.model_path,
        include_slot_f1=False,
        include_last=False,
    )
    model = trainers.load_placement_model(model_path, device=target_device)
    charts = datasets.load_split_charts(experiment.dataset, args.split)
    report = evaluation.evaluate_placement(
        model, charts, seed=experiment.run.seed, device=target_device
    )
    payload = report.as_dict()
    payload["weights"] = "eval"
    output = args.output or str(model_dir / trainers.LAST_EVAL_FILENAME)
    pc.write_eval_report(output, payload, echo=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
