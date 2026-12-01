"""CLI entrypoint: ``python -m stepcovnet.selection.eval``."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from stepcovnet import runtime
from stepcovnet.selection import config, constants, datasets, evaluation, models


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a Stage-2 step selection checkpoint on M-sel-acc, "
            "audio grounding (shuffle/zeros), and free-run validity."
        ),
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Path to selection .pt file"
    )
    parser.add_argument(
        "--config",
        default="",
        help="Optional JSON config override (defaults to config embedded in checkpoint).",
    )
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--precision",
        default=None,
        choices=("auto", "fp32", "bf16", "fp16"),
        help="Optional eval inference precision ('auto' enables bf16/fp16 on CUDA).",
    )
    parser.add_argument(
        "--freerun_batch_size",
        type=int,
        default=32,
        help="Mini-batch size for multi-chart autoregressive free-run evaluation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--diagnose_grounding",
        action="store_true",
        help="Run none/shuffle/zeros audio-grounding diagnostics.",
    )
    parser.add_argument(
        "--diagnose_freerun",
        action="store_true",
        help="Run free-running autoregressive generation validity/ergonomics eval.",
    )
    parser.add_argument(
        "--freerun_greedy",
        action="store_true",
        default=False,
        help="Use greedy argmax in free-run eval instead of nucleus p=0.9.",
    )
    parser.add_argument(
        "--freerun_rep_penalty",
        type=float,
        default=1.07,
        help="ITGPT n-gram repetition penalty base for free-run (1.0 disables).",
    )
    parser.add_argument(
        "--k4_tta",
        action="store_true",
        default=False,
        help="Also evaluate 4-way Klein-4 equivariant TTA averaging on teacher-forced predictions.",
    )
    parser.add_argument(
        "--k4_tta_blend_mode",
        default="probs",
        choices=evaluation.VALID_ENSEMBLE_BLEND_MODES,
        help="Blend mode across the 4 Klein-4 views when --k4_tta is set.",
    )
    parser.add_argument(
        "--k4_tta_keep_step0",
        action="store_true",
        default=False,
        help="Preserve canonical m=0 logits at step t=0 when --k4_tta is set.",
    )
    parser.add_argument(
        "--output_json", default="", help="Optional path to save report."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Stage-2 step selection evaluation and print a structured report.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    device = runtime.resolve_device(args.device)
    model, ckpt_exp, extra = models.load_selection_checkpoint(
        args.checkpoint, device=device
    )
    experiment = (
        config.SelectionExperimentConfig.from_json(args.config)
        if args.config
        else ckpt_exp
    )
    charts = datasets.load_selection_split(experiment.dataset, split=args.split)

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "model_type": experiment.model.model_type,
        "audio_feature_type": experiment.dataset.audio_feature_type,
        "split": args.split,
        "checkpoint_extra": extra,
    }

    if args.diagnose_grounding:
        grounding = evaluation.diagnose_selection_grounding(
            model,
            charts,
            experiment,
            device=device,
            seed=args.seed,
            precision=args.precision,
        )
        report["eval"] = grounding["modes"][constants.GROUNDING_NONE]
        report["grounding"] = grounding
    else:
        report["eval"] = evaluation.evaluate_selection_charts(
            model,
            charts,
            experiment,
            device=device,
            seed=args.seed,
            precision=args.precision,
        )

    if args.k4_tta:
        report["k4_tta"] = evaluation.evaluate_selection_charts(
            model,
            charts,
            experiment,
            device=device,
            seed=args.seed,
            k4_tta=True,
            k4_tta_blend_mode=args.k4_tta_blend_mode,
            k4_tta_keep_step0=bool(args.k4_tta_keep_step0),
            precision=args.precision,
        )

    if args.diagnose_freerun:
        report["freerun_unconstrained"] = evaluation.evaluate_freerun_charts(
            model,
            charts,
            experiment,
            device=device,
            batch_size=args.freerun_batch_size,
            greedy=args.freerun_greedy,
            enforce_validity=False,
            repetition_penalty_base=args.freerun_rep_penalty,
            seed=args.seed,
            precision=args.precision,
        )
        report["freerun_constrained"] = evaluation.evaluate_freerun_charts(
            model,
            charts,
            experiment,
            device=device,
            batch_size=args.freerun_batch_size,
            greedy=args.freerun_greedy,
            enforce_validity=True,
            repetition_penalty_base=args.freerun_rep_penalty,
            seed=args.seed,
            precision=args.precision,
        )

    micro = report["eval"]["micro"]
    macro = report["eval"]["macro"]
    print(
        f"[selection eval] {experiment.model.model_type} ({experiment.dataset.audio_feature_type}) "
        f"split={args.split} charts={micro['n_charts']} steps={micro['n_steps']}\n"
        f"  MICRO: loss={micro['loss']:.4f} ppl={micro['ppl']:.3f} "
        f"top1={micro['top1_acc']:.4f} top2={micro['top2_acc']:.4f} "
        f"top3={micro['top3_acc']:.4f} top5={micro['top5_acc']:.4f} "
        f"step={micro['step_acc']:.4f} hold={micro['hold_acc']:.4f} "
        f"(start={micro['hold_start_acc']:.4f} end={micro['hold_end_acc']:.4f}) "
        f"single={micro['single_acc']:.4f} jump={micro['jump_acc']:.4f} "
        f"tf_val={micro['tf_hard_validity']:.4f} ({micro['tf_violations']} viol)\n"
        f"  MACRO: loss={macro['loss']:.4f} ppl={macro['ppl']:.3f} "
        f"top1={macro['top1_acc']:.4f} top2={macro['top2_acc']:.4f} "
        f"top3={macro['top3_acc']:.4f} step={macro['step_acc']:.4f} "
        f"hold={macro['hold_acc']:.4f}",
        flush=True,
    )
    if "k4_tta" in report:
        km = report["k4_tta"]["micro"]
        kM = report["k4_tta"]["macro"]
        print(
            f"[selection eval K4-TTA] blend={args.k4_tta_blend_mode} "
            f"MICRO: loss={km['loss']:.4f} ({km['loss'] - micro['loss']:+.4f}) "
            f"ppl={km['ppl']:.3f} top1={km['top1_acc']:.4f} "
            f"({km['top1_acc'] - micro['top1_acc']:+.4f}) "
            f"hold={km['hold_acc']:.4f} jump={km['jump_acc']:.4f} | "
            f"MACRO: loss={kM['loss']:.4f} top1={kM['top1_acc']:.4f} hold={kM['hold_acc']:.4f}",
            flush=True,
        )
    if "grounding" in report:
        d = report["grounding"]["deltas"]
        print(
            f"  GROUNDING: shuffle top1={d['top1_drop_shuffle']:+.4f} "
            f"hold={d['hold_acc_drop_shuffle']:+.4f} loss={d['loss_delta_shuffle']:+.4f} | "
            f"zeros top1={d['top1_drop_zeros']:+.4f} "
            f"hold={d['hold_acc_drop_zeros']:+.4f} loss={d['loss_delta_zeros']:+.4f}",
            flush=True,
        )
    if "freerun_unconstrained" in report:
        fu = report["freerun_unconstrained"]
        fc = report["freerun_constrained"]
        print(
            f"  FREERUN unconstrained: val={fu['hard_validity']:.4f} "
            f"({int(fu['n_violations'])} viol) dist={fu['arrow_dist_match']:.4f} "
            f"kind={fu['note_kind_dist_match']:.4f} "
            f"jack={fu['pred_fast_jack_rate']:.4f} (gt {fu['gt_fast_jack_rate']:.4f})\n"
            f"  FREERUN constrained:   val={fc['hard_validity']:.4f} "
            f"({int(fc['n_violations'])} viol) dist={fc['arrow_dist_match']:.4f} "
            f"kind={fc['note_kind_dist_match']:.4f} "
            f"jack={fc['pred_fast_jack_rate']:.4f} (gt {fc['gt_fast_jack_rate']:.4f})",
            flush=True,
        )

    if args.output_json:
        out_path = pathlib.Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
