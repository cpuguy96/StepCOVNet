"""CLI entrypoint: ``python -m stepcovnet.stage2.eval``."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import pathlib
from typing import Any

import torch

from stepcovnet import runtime
from stepcovnet.stage2 import (
    config,
    datasets,
    eval_runner,
    eval_scoring,
    evaluation,
    models,
)

# Public re-exports from sibling modules.
build_corpus_breakdown = eval_scoring.build_corpus_breakdown
corpus_label_for_root = eval_scoring.corpus_label_for_root
resolve_chart_corpora = eval_scoring.resolve_chart_corpora
run_and_capture_freerun_codes = eval_scoring.run_and_capture_freerun_codes
run_and_capture_teacher_logits = eval_scoring.run_and_capture_teacher_logits
safe_ratio = eval_scoring.safe_ratio
score_freerun_subset = eval_scoring.score_freerun_subset
score_teacher_forced_subset = eval_scoring.score_teacher_forced_subset

evaluate_loaded_model = eval_runner.evaluate_loaded_model
maybe_compile_eval_model = eval_runner.maybe_compile_eval_model
output_json_paths_for_checkpoints = eval_runner.output_json_paths_for_checkpoints
print_eval_report = eval_runner.print_eval_report
state_dict_fingerprint = eval_runner.state_dict_fingerprint

# Non-__all__ compatibility aliases for legacy callers/tests.
_safe_ratio = safe_ratio
_corpus_label_for_root = corpus_label_for_root
_resolve_chart_corpora = resolve_chart_corpora
_score_teacher_forced_subset = score_teacher_forced_subset
_score_freerun_subset = score_freerun_subset
_run_and_capture_teacher_logits = run_and_capture_teacher_logits
_run_and_capture_freerun_codes = run_and_capture_freerun_codes
_build_corpus_breakdown = build_corpus_breakdown
_state_dict_fingerprint = state_dict_fingerprint
_maybe_compile_eval_model = maybe_compile_eval_model
_evaluate_loaded_model = evaluate_loaded_model
_print_eval_report = print_eval_report
_output_json_paths_for_checkpoints = output_json_paths_for_checkpoints


def build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a Stage-2 step selection checkpoint on M-sel-acc, "
            "audio grounding (shuffle/zeros), and free-run validity."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default="",
        help="Path to selection .pt file (required unless --checkpoints is given).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help=(
            "Optional sequence of selection .pt files to evaluate on a single "
            "dataset load (byte-identical state_dicts skip duplicate inference)."
        ),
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
        "--compile",
        action="store_true",
        default=False,
        help=(
            "Compile loaded model(s) on CUDA via torch.compile(dynamic=True) "
            "(falls back cleanly to eager on error)."
        ),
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
        "--freerun_hold_chain_penalty",
        type=float,
        default=3.0,
        help="Short hold-chain guard penalty for free-run (0.0 disables).",
    )
    parser.add_argument(
        "--freerun_streak_penalty",
        type=float,
        default=1.5,
        help="Same-panel streak guard penalty for free-run (0.0 disables).",
    )
    parser.add_argument(
        "--freerun_hold_dur_decode_weight",
        type=float,
        default=0.0,
        help="Hold-duration release log-odds weight for free-run (0.0 disables).",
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
        "--full_left_context",
        action="store_true",
        default=False,
        help=(
            "Advance ITGPT sliding windows without overwriting earlier "
            "high-context step logits."
        ),
    )
    parser.add_argument(
        "--corpus_breakdown",
        action="store_true",
        default=False,
        help=(
            "Slice single-pass results by source corpus (e.g. final_data vs "
            "fraxtil) under report['corpus_breakdown'] with zero extra inference."
        ),
    )
    parser.add_argument(
        "--output_json", default="", help="Optional path to save report."
    )
    parser.add_argument(
        "--output_dir",
        default="",
        help=(
            "Optional directory to write per-checkpoint JSON reports when using "
            "--checkpoints (or single --checkpoint)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Stage-2 step selection evaluation and print a structured report.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    parser = build_eval_parser()
    args = parser.parse_args(argv)
    if args.checkpoints:
        ckpt_list = [str(p) for p in args.checkpoints]
        if args.checkpoint and str(args.checkpoint) not in ckpt_list:
            ckpt_list.insert(0, str(args.checkpoint))
        multi_mode = True
    elif args.checkpoint:
        ckpt_list = [str(args.checkpoint)]
        multi_mode = False
    else:
        parser.error("one of --checkpoint or --checkpoints is required")
        return 2

    device = runtime.resolve_device(args.device)
    override_exp = (
        config.SelectionExperimentConfig.from_json(args.config) if args.config else None
    )

    compile_fn = runtime.facade.resolve_facade_hook(
        "stepcovnet.stage2.eval",
        "maybe_compile_eval_model",
        eval_runner.maybe_compile_eval_model,
        "_maybe_compile_eval_model",
    )
    eval_fn = runtime.facade.resolve_facade_hook(
        "stepcovnet.stage2.eval",
        "evaluate_loaded_model",
        eval_runner.evaluate_loaded_model,
        "_evaluate_loaded_model",
    )

    if not multi_mode:
        model, ckpt_exp, extra = models.load_selection_checkpoint(
            ckpt_list[0], device=device
        )
        experiment = override_exp if override_exp is not None else ckpt_exp
        charts = datasets.load_selection_split(experiment.dataset, split=args.split)
        eval_model = compile_fn(model, device, enable=bool(args.compile))
        report = eval_fn(
            eval_model,
            charts,
            experiment,
            checkpoint_label=ckpt_list[0],
            checkpoint_extra=extra,
            split=args.split,
            device=device,
            seed=args.seed,
            precision=args.precision,
            diagnose_grounding=bool(args.diagnose_grounding),
            diagnose_freerun=bool(args.diagnose_freerun),
            freerun_batch_size=args.freerun_batch_size,
            freerun_greedy=bool(args.freerun_greedy),
            freerun_rep_penalty=args.freerun_rep_penalty,
            freerun_hold_chain_penalty=float(args.freerun_hold_chain_penalty),
            freerun_streak_penalty=float(args.freerun_streak_penalty),
            freerun_hold_dur_decode_weight=float(args.freerun_hold_dur_decode_weight),
            k4_tta=bool(args.k4_tta),
            k4_tta_blend_mode=args.k4_tta_blend_mode,
            k4_tta_keep_step0=bool(args.k4_tta_keep_step0),
            corpus_breakdown=bool(args.corpus_breakdown),
            freerun_model=model,
            full_left_context=bool(args.full_left_context),
        )
        print_eval_report(report, k4_tta_blend_mode=args.k4_tta_blend_mode)
        if args.output_json:
            out_path = pathlib.Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write("\n")
        if args.output_dir:
            out_dir = pathlib.Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = output_json_paths_for_checkpoints(ckpt_list, out_dir)[0]
            with out_file.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write("\n")
        return 0

    charts: list[datasets.SelectionChart] | None = None
    cached_ds_dict: dict[str, Any] | None = None
    corpora: list[str] | None = None
    seen_reports: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    all_reports: dict[str, dict[str, Any]] = {}
    out_dir_paths: list[pathlib.Path] | None = None
    if args.output_dir:
        out_dir = pathlib.Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_dir_paths = output_json_paths_for_checkpoints(ckpt_list, out_dir)

    active_model: torch.nn.Module | None = None
    active_eval_model: torch.nn.Module | None = None
    active_exp_fp: str | None = None

    try:
        for idx, ckpt_path in enumerate(ckpt_list):
            model, ckpt_exp, extra = models.load_selection_checkpoint(
                ckpt_path, device="cpu"
            )
            experiment = override_exp if override_exp is not None else ckpt_exp
            ds_dict = experiment.dataset.as_dict()
            if charts is None or cached_ds_dict != ds_dict:
                charts = datasets.load_selection_split(
                    experiment.dataset, split=args.split
                )
                cached_ds_dict = ds_dict
                corpora = (
                    resolve_chart_corpora(charts, experiment.dataset)
                    if args.corpus_breakdown
                    else None
                )

            sd_fp = state_dict_fingerprint(model.state_dict())
            exp_fp = hashlib.sha256(
                json.dumps(experiment.as_dict(), sort_keys=True).encode()
            ).hexdigest()
            dedup_key = (sd_fp, exp_fp)
            if dedup_key in seen_reports:
                src_ckpt, src_report = seen_reports[dedup_key]
                del model
                report = copy.deepcopy(src_report)
                report["checkpoint"] = ckpt_path
                report["checkpoint_extra"] = extra
                report["aliased_from"] = src_ckpt
                print(
                    f"[selection eval] alias {ckpt_path} == {src_ckpt} "
                    f"(identical state_dict, skipped inference)",
                    flush=True,
                )
            else:
                if (
                    device.type != "tpu"
                    and active_exp_fp == exp_fp
                    and active_model is not None
                    and active_eval_model is not None
                ):
                    active_model.load_state_dict(model.state_dict(), strict=True)
                    active_model.eval()
                    del model
                else:
                    if active_eval_model is not None or active_model is not None:
                        del active_eval_model, active_model
                        active_eval_model = None
                        active_model = None
                        active_exp_fp = None
                        if device.type != "cpu" or len(ckpt_list) >= 8:
                            gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    runtime.prepare_model_for_tpu(model, device)
                    model.to(device)
                    model.eval()
                    active_eval_model = compile_fn(
                        model, device, enable=bool(args.compile)
                    )
                    active_model = model
                    active_exp_fp = exp_fp
                report = eval_fn(
                    active_eval_model,
                    charts,
                    experiment,
                    checkpoint_label=ckpt_path,
                    checkpoint_extra=extra,
                    split=args.split,
                    device=device,
                    seed=args.seed,
                    precision=args.precision,
                    diagnose_grounding=bool(args.diagnose_grounding),
                    diagnose_freerun=bool(args.diagnose_freerun),
                    freerun_batch_size=args.freerun_batch_size,
                    freerun_greedy=bool(args.freerun_greedy),
                    freerun_rep_penalty=args.freerun_rep_penalty,
                    freerun_hold_chain_penalty=float(args.freerun_hold_chain_penalty),
                    freerun_streak_penalty=float(args.freerun_streak_penalty),
                    freerun_hold_dur_decode_weight=float(
                        args.freerun_hold_dur_decode_weight
                    ),
                    k4_tta=bool(args.k4_tta),
                    k4_tta_blend_mode=args.k4_tta_blend_mode,
                    k4_tta_keep_step0=bool(args.k4_tta_keep_step0),
                    corpus_breakdown=bool(args.corpus_breakdown),
                    corpora=corpora,
                    freerun_model=active_model,
                    full_left_context=bool(args.full_left_context),
                )
                if device.type == "tpu":
                    del active_eval_model, active_model
                    active_eval_model = None
                    active_model = None
                    active_exp_fp = None
                    gc.collect()
                seen_reports[dedup_key] = (ckpt_path, report)

            print_eval_report(
                {**report, "_multi": True}, k4_tta_blend_mode=args.k4_tta_blend_mode
            )
            all_reports[ckpt_path] = report
            if out_dir_paths is not None:
                with out_dir_paths[idx].open("w", encoding="utf-8") as handle:
                    json.dump(report, handle, indent=2)
                    handle.write("\n")
    finally:
        if active_eval_model is not None or active_model is not None:
            del active_eval_model, active_model
            if device.type != "cpu" or len(ckpt_list) >= 8:
                gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.output_json:
        out_path = pathlib.Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "split": args.split,
            "checkpoints": ckpt_list,
            "reports": all_reports,
        }
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

_build_parser = build_eval_parser

__all__ = [
    "build_corpus_breakdown",
    "build_eval_parser",
    "corpus_label_for_root",
    "evaluate_loaded_model",
    "main",
    "maybe_compile_eval_model",
    "output_json_paths_for_checkpoints",
    "print_eval_report",
    "resolve_chart_corpora",
    "run_and_capture_freerun_codes",
    "run_and_capture_teacher_logits",
    "safe_ratio",
    "score_freerun_subset",
    "score_teacher_forced_subset",
    "state_dict_fingerprint",
]

if __name__ == "__main__":
    raise SystemExit(main())
