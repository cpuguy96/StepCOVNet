"""CLI module for full end-to-end audio-to-StepMania chart evaluation."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Sequence
from typing import Any

from stepcovnet import (
    beat_tracking,
    e2e_eval,
    e2e_eval_cli,
    generator,
    pretrained,
    runtime,
    wsl_gpu,
)
from stepcovnet.dataset_prep import feature_extract

__all__ = [
    "SCRIPT_REL",
    "default_inductor_cache_dir",
    "main",
]

SCRIPT_REL = "scripts/eval_e2e_charts.py"

_build_parser = e2e_eval_cli.build_parser
_compute_onset_fingerprint = e2e_eval_cli.compute_onset_fingerprint
_validate_cli_args = e2e_eval_cli.validate_cli_args
_print_summary = e2e_eval_cli.print_summary
_load_sweep_configs = e2e_eval_cli.load_sweep_configs


def default_inductor_cache_dir() -> str:
    """Return preferred native Linux ext4 TorchInductor cache directory."""
    if os.name == "posix":
        cache_home = pathlib.Path(
            os.environ.get("XDG_CACHE_HOME") or (pathlib.Path.home() / ".cache")
        )
        if not str(cache_home).startswith("/mnt/"):
            return str(cache_home / "stepcovnet" / "torchinductor_cache")
    return str(
        pathlib.Path(__file__).resolve().parents[3] / "_tmp" / "torchinductor_cache"
    )


_default_inductor_cache_dir = default_inductor_cache_dir


def _configure_inductor_env() -> None:
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", default_inductor_cache_dir())


def _write_sweep_reports(
    out_path: pathlib.Path, ranked_reports: list[dict[str, Any]]
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"candidates": ranked_reports}, indent=2) + "\n",
        encoding="utf-8",
    )
    for rep in ranked_reports:
        cand_path = out_path.parent / f"eval_e2e_{rep['run_name']}.json"
        cand_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Run end-to-end chart evaluation CLI and optionally save JSON report.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.

    Raises:
        ValueError: If no valid songs or charts match the manifest filters.
    """
    _configure_inductor_env()
    wsl_gpu.bootstrap_gpu_script(SCRIPT_REL)

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _validate_cli_args(parser, args)

    wsl_gpu.guard_pytorch_gpu_job(str(pathlib.Path(SCRIPT_REL)))
    device = runtime.resolve_device(args.device)

    if args.onset_model_paths:
        onset_paths = list(args.onset_model_paths)
        onset_model = beat_tracking.load_onset_models_auto(
            onset_paths,
            weights=args.onset_weights,
            device=device,
        )
    else:
        resolved_onset = pretrained.resolve_onset_model_path(args.onset_model_path)
        onset_paths = [resolved_onset]
        onset_model = beat_tracking.load_onset_model_auto(resolved_onset, device=device)

    if args.arrow_model_paths:
        arrow_paths = list(args.arrow_model_paths)
        arrow_model = generator.load_arrow_models_auto(
            arrow_paths,
            weights=args.arrow_weights,
            blend_mode=args.arrow_blend_mode,
            meta_stacker_path=args.arrow_meta_stacker_path,
            device=device,
        )
    else:
        resolved_arrow = pretrained.resolve_arrow_model_path(args.arrow_model_path)
        arrow_paths = [resolved_arrow]
        arrow_model = generator.load_arrow_model_auto(resolved_arrow, device=device)

    excluded = feature_extract.parse_excluded_ids(args.exclude_normalized_ids)
    excluded_bundles = feature_extract.parse_excluded_ids(args.exclude_bundles)
    excluded_difficulties = feature_extract.parse_excluded_ids(
        args.exclude_difficulties
    )
    song_groups = e2e_eval.load_e2e_song_groups(
        args.training_index_paths,
        split=args.split,
        exclude_normalized_ids=excluded,
        exclude_bundles=excluded_bundles,
        exclude_difficulties=excluded_difficulties,
        max_songs=int(args.max_songs),
        difficulties=args.difficulties,
    )
    if not song_groups:
        raise ValueError("No valid songs/charts found for evaluation.")

    decoding = e2e_eval.E2eDecodingConfig(
        beat_tracker=args.beat_tracker,
        snap_beats=bool(args.snap_beats),
        threshold=float(args.threshold),
        use_mert_cache=bool(args.mert_cache),
        selection_greedy=bool(args.selection_greedy),
        selection_temperature=float(args.selection_temperature),
        selection_note_kind_temperature=float(args.selection_note_kind_temperature),
        selection_top_p=float(args.selection_top_p),
        selection_kind_preserving_top_p=bool(args.selection_kind_preserving_top_p),
        selection_hold_bias=float(args.selection_hold_bias),
        selection_rep_penalty=float(args.selection_rep_penalty),
        selection_rate_control=bool(args.selection_rate_control),
        selection_crossover_penalty=float(args.selection_crossover_penalty),
        selection_doublestep_penalty=float(args.selection_doublestep_penalty),
        selection_s1_hold_prior_alpha=float(args.selection_s1_hold_prior_alpha),
        selection_s1_hold_prior_center=float(args.selection_s1_hold_prior_center),
        selection_precision=(
            None if args.selection_precision == "fp32" else args.selection_precision
        ),
        compile_selection_step=args.compile_selection_step,
        seed=int(args.seed),
    )
    fingerprint = _compute_onset_fingerprint(
        onset_paths=onset_paths,
        onset_weights=args.onset_weights,
        threshold=float(args.threshold),
        beat_tracker=args.beat_tracker,
        snap_beats=bool(args.snap_beats),
    )
    run_name = args.run_name.strip()
    if not run_name and args.output:
        out_p = pathlib.Path(args.output)
        run_name = out_p.parent.name if out_p.stem == "eval_e2e" else out_p.stem

    if args.sweep_config:
        sweep_cfgs = _load_sweep_configs(args.sweep_config, decoding)
        reports = e2e_eval.evaluate_e2e_decoding_sweep(
            song_groups,
            onset_model,
            arrow_model,
            sweep_cfgs,
            modes=args.modes,
            seeds=args.seeds,
            device=device,
            cache_dir=args.cache_dir if args.cache_dir else None,
            onset_fingerprint=fingerprint,
            run_name_prefix=run_name or "sweep",
            progress=bool(args.progress),
            max_sec_per_song=float(args.max_sec_per_song),
            stage2_batch_size=int(args.stage2_batch_size),
        )
        ranked_reports = sorted(
            reports,
            key=lambda r: float(
                r["modes"].get(args.modes[0], {}).get("e2e_score", 0.0)
            ),
            reverse=True,
        )
        for rep in ranked_reports:
            _print_summary(rep)
        if args.output:
            _write_sweep_reports(pathlib.Path(args.output), ranked_reports)
        return 0

    report = e2e_eval.evaluate_e2e_pipeline(
        song_groups,
        onset_model,
        arrow_model,
        modes=args.modes,
        decoding=decoding,
        seeds=args.seeds,
        check_silence_fp=bool(args.check_silence_fp),
        device=device,
        cache_dir=args.cache_dir if args.cache_dir else None,
        onset_fingerprint=fingerprint,
        run_name=run_name,
        progress=bool(args.progress),
        max_sec_per_song=float(args.max_sec_per_song),
        stage2_batch_size=int(args.stage2_batch_size),
        metadata={
            "training_index_paths": list(args.training_index_paths),
            "split": args.split,
            "exclude_normalized_ids": sorted(excluded),
            "exclude_bundles": sorted(excluded_bundles),
            "exclude_difficulties": sorted(excluded_difficulties),
            "onset_model_paths": onset_paths,
            "onset_weights": list(args.onset_weights) if args.onset_weights else None,
            "arrow_model_paths": arrow_paths,
            "arrow_weights": list(args.arrow_weights) if args.arrow_weights else None,
            "arrow_blend_mode": args.arrow_blend_mode,
            "arrow_meta_stacker_path": args.arrow_meta_stacker_path,
        },
    )

    _print_summary(report)
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0
