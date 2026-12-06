#!/usr/bin/env python3
"""Evaluate the full end-to-end audio-to-StepMania generation pipeline.

Runs Beat This! / librosa -> Stage-1 placement -> Stage-2 selection -> POST
decoding against ground-truth multi-difficulty charts, reporting timing F1,
matched-onset musical alignment, 2-foot playability ergonomics, pack
difficulty monotonicity, hard guardrails, and stage-blame attribution.

Usage::

    python scripts/eval_e2e_charts.py \
      --training_index_paths data/literature_fraxtil_orig/training_index_standard.json \
      --modes e2e oracle_grid oracle_onsets \
      --cache_dir _tmp/e2e_cache \
      --output experiments/e2e/baseline/eval_e2e.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
from typing import Any


def _default_inductor_cache_dir() -> str:
    """Prefer native Linux ext4 cache over slow WSL /mnt/c 9P mounts when available."""
    if os.name == "posix":
        cache_home = pathlib.Path(
            os.environ.get("XDG_CACHE_HOME") or (pathlib.Path.home() / ".cache")
        )
        if not str(cache_home).startswith("/mnt/"):
            return str(cache_home / "stepcovnet" / "torchinductor_cache")
    return str(
        pathlib.Path(__file__).resolve().parent.parent / "_tmp" / "torchinductor_cache"
    )


os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", _default_inductor_cache_dir())

from stepcovnet import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/eval_e2e_charts.py")

from stepcovnet import beat_tracking, e2e_eval, generator, pretrained, runtime
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import evaluation as selection_eval


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for end-to-end chart generation evaluation."""
    parser = argparse.ArgumentParser(
        description="End-to-end StepCOVNet chart generation benchmark and attribution.",
    )
    parser.add_argument(
        "--training_index_paths",
        nargs="+",
        required=True,
        help="One or more training_index*.json manifests to evaluate.",
    )
    parser.add_argument(
        "--split",
        choices=(training_index.SPLIT_TRAIN, training_index.SPLIT_VAL),
        default=training_index.SPLIT_VAL,
        help="Manifest split to evaluate (default: val).",
    )
    parser.add_argument(
        "--exclude_normalized_ids",
        nargs="*",
        default=[],
        help="Normalized song IDs to exclude (space- or comma-separated).",
    )
    parser.add_argument(
        "--exclude_bundles",
        nargs="*",
        default=[],
        help="Bundle directory names to exclude (space- or comma-separated).",
    )
    parser.add_argument(
        "--exclude_difficulties",
        nargs="*",
        default=[],
        help="Lowercase difficulty names to exclude (space- or comma-separated).",
    )
    parser.add_argument(
        "--max_songs",
        type=int,
        default=0,
        help="Optional deterministic limit on number of sorted songs (0 = all).",
    )
    parser.add_argument(
        "--difficulties",
        nargs="*",
        default=None,
        help="Optional lowercase difficulty names to evaluate (default: all).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(e2e_eval.VALID_E2E_MODES),
        default=list(e2e_eval.DEFAULT_E2E_MODES),
        help="Evaluation modes for stage-blame attribution.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="",
        help="Optional directory caching beat grids and Stage-1 onset predictions.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="",
        help="Optional run identifier recorded in the JSON report.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional output path to save the full JSON evaluation report.",
    )
    parser.add_argument(
        "--onset_model_path",
        type=str,
        default=None,
        help="Path to a Stage-1 ITGPT placement checkpoint (.pt).",
    )
    parser.add_argument(
        "--onset_model_paths",
        nargs="+",
        type=str,
        default=None,
        help="Two or more Stage-1 ITGPT placement checkpoints to ensemble.",
    )
    parser.add_argument(
        "--onset_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative ensemble weights matching --onset_model_paths.",
    )
    parser.add_argument(
        "--arrow_model_path",
        type=str,
        default=None,
        help="Path to a Stage-2 selection checkpoint (.pt).",
    )
    parser.add_argument(
        "--arrow_model_paths",
        nargs="+",
        type=str,
        default=None,
        help="Two or more Stage-2 selection checkpoints to ensemble.",
    )
    parser.add_argument(
        "--arrow_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional positive ensemble weights matching --arrow_model_paths.",
    )
    parser.add_argument(
        "--arrow_blend_mode",
        type=str,
        choices=list(selection_eval.VALID_ENSEMBLE_BLEND_MODES),
        default="probs",
        help="Blend mode for --arrow_model_paths ('probs' or 'logits').",
    )
    parser.add_argument(
        "--arrow_meta_stacker_path",
        type=str,
        default=None,
        help="Optional CausalEnsembleMetaStacker checkpoint (.pt) for --arrow_model_paths.",
    )
    parser.add_argument(
        "--beat_tracker",
        type=str,
        choices=list(beat_tracking.VALID_TRACKERS),
        default=beat_tracking.TRACKER_AUTO,
        help="Beat tracker backend ('auto', 'beat_this', 'librosa').",
    )
    parser.add_argument(
        "--snap_beats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Snap tracked beats to audio attack transients (default: enabled).",
    )
    parser.add_argument(
        "--mert_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse SHA-256 cached SSL audio features (default: enabled).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Stage-1 onset probability threshold (default: 0.5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target compute device ('auto', 'cuda', 'mps', 'cpu').",
    )
    parser.add_argument(
        "--selection_greedy",
        action="store_true",
        default=False,
        help="Use greedy argmax decoding for Stage-2 selection checkpoints.",
    )
    parser.add_argument(
        "--selection_temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for Stage-2 selection models.",
    )
    parser.add_argument(
        "--selection_top_p",
        type=float,
        default=0.95,
        help="Nucleus sampling top-p for Stage-2 selection models.",
    )
    parser.add_argument(
        "--selection_kind_preserving_top_p",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve note-kind marginals before within-kind top-p truncation.",
    )
    parser.add_argument(
        "--selection_hold_bias",
        type=float,
        default=0.0,
        help="Additive logit bias on legal hold-start classes during Stage-2 decoding.",
    )
    parser.add_argument(
        "--selection_rep_penalty",
        type=float,
        default=1.07,
        help="N-gram repetition penalty base for Stage-2 selection (1.0 disables).",
    )
    parser.add_argument(
        "--selection_rate_control",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply bounded difficulty-conditioned hold/jump rate control.",
    )
    parser.add_argument(
        "--selection_crossover_penalty",
        type=float,
        default=1.0,
        help="Additive logit penalty on crossover-completing single steps.",
    )
    parser.add_argument(
        "--selection_doublestep_penalty",
        type=float,
        default=3.0,
        help=(
            "Additive logit penalty on hold-coincident doublestep single steps "
            "(default 3.0; 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_precision",
        choices=("auto", "fp16", "bf16", "fp32"),
        default="auto",
        help="Inference autocast precision for Stage-2 selection (default: auto).",
    )
    parser.add_argument(
        "--compile_selection_step",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable static-bucket compiled stepping during Stage-2 decoding.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Stage-2 selection decoding.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional list of random seeds averaged per chart (overrides --seed).",
    )
    parser.add_argument(
        "--check_silence_fp",
        action="store_true",
        default=False,
        help="Run Stage-1 synthetic silence false-positive check and gate on 0 predictions.",
    )
    parser.add_argument(
        "--sweep_config",
        type=str,
        default="",
        help="Optional JSON file listing candidate decoding override dicts to sweep in memory.",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stream per-song phase, timing, graph, and VRAM telemetry live during evaluation.",
    )
    parser.add_argument(
        "--max_sec_per_song",
        type=float,
        default=0.0,
        help="Optional fail-fast abort threshold in seconds for warm Stage-2 songs (0 disables).",
    )
    parser.add_argument(
        "--stage2_batch_size",
        type=int,
        default=0,
        help="Stage-2 max batch size (0 = auto B=32 on >=7.5 GiB CUDA for L=1024, B=16 for L>=2048).",
    )
    return parser


def _parse_excluded_ids(raw_values: list[str] | None) -> set[str]:
    """Parse space- and comma-separated normalized ID exclusions."""
    excluded: set[str] = set()
    for item in raw_values or []:
        for part in str(item).split(","):
            slug = part.strip()
            if slug:
                excluded.add(slug)
    return excluded


def _compute_onset_fingerprint(
    *,
    onset_paths: list[str],
    onset_weights: list[float] | None,
    threshold: float,
    beat_tracker: str,
    snap_beats: bool,
) -> str:
    """Build a stable cache fingerprint for Stage-1 onset model + grid config."""
    resolved = []
    for p in onset_paths:
        path = pathlib.Path(p)
        stat_tag = (
            f"{path.stat().st_mtime_ns}:{path.stat().st_size}"
            if path.is_file()
            else "missing"
        )
        resolved.append(f"{path.as_posix()}@{stat_tag}")
    payload = {
        "onset_paths": resolved,
        "onset_weights": [float(w) for w in onset_weights] if onset_weights else [],
        "threshold": float(threshold),
        "beat_tracker": str(beat_tracker),
        "snap_beats": bool(snap_beats),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _validate_cli_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Validate mutually exclusive CLI model arguments."""
    if args.onset_model_paths and args.onset_model_path:
        parser.error("Pass either --onset_model_path or --onset_model_paths, not both.")
    if args.onset_weights and not args.onset_model_paths:
        parser.error("--onset_weights requires --onset_model_paths.")
    if args.arrow_model_paths and args.arrow_model_path:
        parser.error("Pass either --arrow_model_path or --arrow_model_paths, not both.")
    if args.arrow_meta_stacker_path and not args.arrow_model_paths:
        parser.error("--arrow_meta_stacker_path requires --arrow_model_paths.")


def _print_summary(report: dict[str, Any]) -> None:
    """Print a concise summary of E2E scores, guardrails, and stage attribution."""
    print(
        f"E2E Eval ({report.get('run_name') or 'unnamed'}): "
        f"{report['n_songs']} songs / {report['n_charts']} charts"
    )
    for mode, summary in report["modes"].items():
        guard = (
            "PASS"
            if summary["guardrails_pass"]
            else f"FAIL({','.join(summary['guardrail_failures'])})"
        )
        print(
            f"  [{mode}] e2e_score={summary['e2e_score']:.4f} "
            f"evF1@20={summary['ev_f1_20ms']:.4f} "
            f"evF1@50={summary['ev_f1_50ms']:.4f} "
            f"KindAcc={summary['matched_note_kind_acc']:.4f} "
            f"K4Acc={summary['matched_k4_arrow_acc']:.4f} "
            f"ArrowJSD={summary['arrow_dist_match']:.4f} "
            f"Style={summary['style_match']:.4f} "
            f"Dens={summary['density_ratio']:.3f} "
            f"Viol={summary['n_violations']} "
            f"SMCol={summary.get('sm_tick_collisions', 0)} "
            f"Mono={summary['pack_monotonicity_rate']:.3f} "
            f"{summary['sec_per_song']:.2f}s/song [{guard}]"
        )
    attr = report.get("attribution", {})
    print(
        f"  Attribution ({attr.get('attribution_scope', 'unknown')}): "
        f"primary_bottleneck={attr.get('primary_bottleneck')} -> "
        f"{attr.get('recommended_action')}"
    )
    perf = report.get("perf_profile", {})
    if perf:
        print(
            f"  Perf ({perf.get('status', 'PASS')}): "
            f"total={perf.get('total_eval_s', 0.0):.2f}s "
            f"(audio={perf.get('audio_load_s', 0.0):.2f}s, "
            f"beat={perf.get('beat_track_s', 0.0):.2f}s, "
            f"s1={perf.get('stage1_s', 0.0):.2f}s, "
            f"s2={perf.get('stage2_s', 0.0):.2f}s, "
            f"score={perf.get('scoring_s', 0.0):.2f}s, "
            f"cache_hit={perf.get('cache_hit_pct', 0.0):.1f}%)"
        )
        for warn in perf.get("warnings", []):
            print(f"  {warn}")
    sil = report.get("silence_grounding", {})
    if sil.get("checked"):
        print(
            f"  Silence grounding: n_pred={sil.get('silence_n_pred', 0)} "
            f"({'PASS' if sil.get('passed') else 'FAIL'})"
        )
    e2e_mode = report["modes"].get("e2e")
    if e2e_mode and e2e_mode.get("worst_songs"):
        worst_fmt = ", ".join(
            f"{w['song_key']} (evF1={w['ev_f1_20ms']:.3f}, Kind={w['matched_note_kind_acc']:.3f})"
            for w in e2e_mode["worst_songs"]
        )
        print(f"  Worst songs (e2e): {worst_fmt}")


def _load_sweep_configs(
    sweep_path: str, base_cfg: e2e_eval.E2eDecodingConfig
) -> list[e2e_eval.E2eDecodingConfig]:
    """Load candidate decoding override dicts from ``sweep_path``."""
    raw = json.loads(pathlib.Path(sweep_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "--sweep_config must point to a non-empty JSON list of objects"
        )
    valid_fields = {f.name for f in base_cfg.__dataclass_fields__.values()}
    configs: list[e2e_eval.E2eDecodingConfig] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each entry in --sweep_config must be a JSON object")
        overrides = {k: v for k, v in item.items() if k in valid_fields}
        unknown = set(item.keys()) - valid_fields
        if unknown:
            raise ValueError(
                f"Unknown decoding config field(s) in sweep: {sorted(unknown)}"
            )
        configs.append(e2e_eval.E2eDecodingConfig(**{**base_cfg.__dict__, **overrides}))
    return configs


def main(argv: list[str] | None = None) -> int:
    """Run end-to-end chart evaluation CLI and optionally save JSON report.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_cli_args(parser, args)

    wsl_gpu.guard_pytorch_gpu_job(__file__)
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

    excluded = _parse_excluded_ids(args.exclude_normalized_ids)
    excluded_bundles = _parse_excluded_ids(args.exclude_bundles)
    excluded_difficulties = _parse_excluded_ids(args.exclude_difficulties)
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
        selection_top_p=float(args.selection_top_p),
        selection_kind_preserving_top_p=bool(args.selection_kind_preserving_top_p),
        selection_hold_bias=float(args.selection_hold_bias),
        selection_rep_penalty=float(args.selection_rep_penalty),
        selection_rate_control=bool(args.selection_rate_control),
        selection_crossover_penalty=float(args.selection_crossover_penalty),
        selection_doublestep_penalty=float(args.selection_doublestep_penalty),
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
            out_path = pathlib.Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps({"candidates": ranked_reports}, indent=2) + "\n",
                encoding="utf-8",
            )
            for rep in ranked_reports:
                cand_path = out_path.parent / f"eval_e2e_{rep['run_name']}.json"
                cand_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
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


if __name__ == "__main__":
    raise SystemExit(main())
