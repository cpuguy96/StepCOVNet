"""Thin CLI for ID-only automated E2E forensic ceiling mining."""

from __future__ import annotations

import argparse
import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from stepcovnet.e2e_eval import forensic_miner  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cluster bottom-K ID E2E songs/charts and rank oracle +bps headroom "
            "(strictly enforced by the Blind OOD firewall)."
        )
    )
    parser.add_argument(
        "eval_json",
        nargs="+",
        type=pathlib.Path,
        help="One or more ID eval_e2e*.json report paths (Blind OOD blocked).",
    )
    parser.add_argument(
        "--s1-cache-dir",
        type=pathlib.Path,
        default=None,
        help="Optional Stage-1 cache directory (for example experiments/e2e/_s1_cache).",
    )
    parser.add_argument(
        "--data-root",
        type=pathlib.Path,
        default=None,
        help="Optional repo/data root for resolving metadata.training_index_paths.",
    )
    parser.add_argument(
        "--mode",
        default="e2e",
        help="Evaluation mode key inside eval JSON (default: e2e).",
    )
    parser.add_argument(
        "--bottom-k",
        type=int,
        default=forensic_miner.DEFAULT_BOTTOM_K,
        help="Number of worst songs/charts to cluster (default: 50).",
    )
    parser.add_argument(
        "--ceiling-quantile",
        type=float,
        default=0.90,
        help="Corpus score quantile used as oracle ceiling (default: 0.90).",
    )
    parser.add_argument(
        "--onset-fingerprint",
        default="",
        help="Optional explicit Stage-1 onset cache fingerprint.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Maximum cluster rows shown in Markdown output (default: 10).",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=forensic_miner.DEFAULT_JSON_OUT,
        help="Output JSON path (default: _tmp/forensic_targets.json).",
    )
    parser.add_argument(
        "--md-out",
        type=pathlib.Path,
        default=forensic_miner.DEFAULT_MD_OUT,
        help="Output Markdown path (default: _tmp/forensic_targets.md).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    report = forensic_miner.mine_e2e_forensics(
        args.eval_json,
        s1_cache_dir=args.s1_cache_dir,
        data_root=args.data_root,
        mode=args.mode,
        bottom_k=args.bottom_k,
        ceiling_quantile=args.ceiling_quantile,
        onset_fingerprint=args.onset_fingerprint,
        allow_outer_promotion_gate=False,
    )
    json_path, md_path = forensic_miner.write_forensic_outputs(
        report,
        json_out=args.json_out,
        md_out=args.md_out,
        top_n=args.top_n,
    )
    print(forensic_miner.format_forensic_markdown(report, top_n=args.top_n))
    print(f"Wrote JSON: {json_path}")
    print(f"Wrote Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
