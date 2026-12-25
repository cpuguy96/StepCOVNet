"""CLI for Zero-GPU Logit Sandbox: Song-CV blending, pruning, and calibration."""

from __future__ import annotations

import argparse
import json
import pathlib
import time

from tools.research import logit_sandbox

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``run_logit_sandbox``."""
    parser = argparse.ArgumentParser(
        description=(
            "Zero-GPU Logit Sandbox for 5-fold Song-CV ensemble blending, "
            "slot pruning Pareto fronts, and low-eff_td calibration sweeps."
        )
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="_tmp/logits_cache_228v_clean",
        help="Directory holding cached Stage-2 c0..cN .npz model logit files.",
    )
    parser.add_argument(
        "--bundle-npz",
        type=str,
        default=None,
        help="Optional self-contained Stage-2 .npz bundle instead of --cache-dir.",
    )
    parser.add_argument(
        "--manifest-source",
        type=str,
        default=(
            "models/release/stage2/"
            "k4_itgpt_muq_512d12l_cross4_hdur_clean_kd_multigenre_tpu/best_ema.pt"
        ),
        help="JSON dataset config or .pt checkpoint supplying val chart metadata.",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=str(_REPO_ROOT),
        help="Repository root containing data/, models/, and _tmp/ caches.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*_k4_probs_*.npz",
        help="Glob pattern for Stage-2 cache files inside --cache-dir.",
    )
    parser.add_argument(
        "--allow-models",
        nargs="+",
        default=None,
        help="Optional filename substring filter selecting a subset of models.",
    )
    parser.add_argument(
        "--stage1-dir",
        type=str,
        default="experiments/e2e/_s1_cache",
        help="Optional Stage-1 cache directory to inspect/summarize.",
    )
    parser.add_argument(
        "--stage1-member-npz",
        nargs="+",
        default=None,
        help="Optional per-model Stage-1 .npz caches for onset/hold Song-CV blend.",
    )
    parser.add_argument(
        "--champion-json",
        type=str,
        default="configs/generation/champion.json",
        help="Path to champion.json for weight parity comparison.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of leak-free Song-CV folds (default: 5).",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=("slsqp", "dirichlet", "nelder_mead"),
        default="slsqp",
        help="Simplex optimization algorithm (default: slsqp).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write schema_version=1 JSON report.",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=None,
        help="Optional path to write Markdown summary report.",
    )
    parser.add_argument(
        "--outer-promotion-gate",
        action="store_true",
        help=(
            "Explicitly bypass Blind OOD firewall. Forbidden during "
            "optimization/search; reserved for outer promotion gates."
        ),
    )
    return parser


def _resolve_path(repo_root: pathlib.Path, raw: str) -> pathlib.Path:
    path = pathlib.Path(raw)
    return path if path.is_absolute() else repo_root / path


def main(argv: list[str] | None = None) -> int:
    """Execute the zero-GPU logit sandbox CLI."""
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)
    repo_root = pathlib.Path(args.repo_root)
    allow_ood = bool(args.outer_promotion_gate)

    if args.bundle_npz is not None:
        cache = logit_sandbox.load_stage2_bundle_npz(
            _resolve_path(repo_root, args.bundle_npz),
            allow_outer_promotion_gate=allow_ood,
        )
    else:
        charts = logit_sandbox.load_stage2_manifest_charts(
            args.manifest_source,
            repo_root=repo_root,
            split="val",
            allow_outer_promotion_gate=allow_ood,
        )
        cache = logit_sandbox.load_stage2_cache_dir(
            _resolve_path(repo_root, args.cache_dir),
            charts,
            pattern=args.pattern,
            allow_models=args.allow_models,
            allow_outer_promotion_gate=allow_ood,
        )

    s1_cache = None
    if args.stage1_member_npz:
        s1_paths = [_resolve_path(repo_root, p) for p in args.stage1_member_npz]
        s1_cache = logit_sandbox.load_stage1_member_caches(
            s1_paths, allow_outer_promotion_gate=allow_ood
        )

    s1_dir_summary = None
    if args.stage1_dir:
        s1_dir_summary = logit_sandbox.inspect_stage1_dir(
            _resolve_path(repo_root, args.stage1_dir),
            allow_outer_promotion_gate=allow_ood,
        )

    champ_path = _resolve_path(repo_root, args.champion_json)
    report = logit_sandbox.build_sandbox_report(
        cache,
        n_folds=args.folds,
        method=args.method,
        champion_path=champ_path if champ_path.is_file() else None,
        stage1_cache=s1_cache,
        stage1_dir_summary=s1_dir_summary,
        allow_outer_promotion_gate=allow_ood,
    )
    report["elapsed_sec"] = float(time.perf_counter() - t0)
    md = logit_sandbox.render_markdown_report(report)

    if args.output_json:
        out_j = pathlib.Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.output_md:
        out_m = pathlib.Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")

    print(md)
    print(f"Elapsed: {report['elapsed_sec']:.2f}s")
    return 0


__all__ = ["build_parser", "main"]
