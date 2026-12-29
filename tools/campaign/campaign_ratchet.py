#!/usr/bin/env python3
"""Domain-agnostic RSI Meta-Harness: ratchet, Pareto diff, ROI dispatch & self-audit."""

from __future__ import annotations

import argparse
import collections.abc
import datetime
import json
import pathlib
import sys
from typing import Any

from stepcovnet import e2e_eval
from tools import common
from tools.campaign import (
    campaign_ratchet_archive,
    campaign_ratchet_engine,
    campaign_ratchet_io,
    campaign_ratchet_meta,
    campaign_ratchet_report,
    campaign_ratchet_spec,
)

ARCHIVE_SUBCOMMANDS = campaign_ratchet_archive.ARCHIVE_SUBCOMMANDS
DEFAULT_COLAB_ROOTS = campaign_ratchet_io.DEFAULT_COLAB_ROOTS
DEFAULT_E2E_ROOTS = campaign_ratchet_io.DEFAULT_E2E_ROOTS
DEFAULT_NOISE_TOL = campaign_ratchet_io.DEFAULT_NOISE_TOL
DEFAULT_STALE_WINDOW = campaign_ratchet_io.DEFAULT_STALE_WINDOW
E2E_DECODE_FLOOR_S = campaign_ratchet_io.E2E_DECODE_FLOOR_S
E2eRunRecord = campaign_ratchet_io.E2eRunRecord
HarnessSpec = campaign_ratchet_spec.HarnessSpec
MetaWarning = campaign_ratchet_meta.MetaWarning
REPO = campaign_ratchet_io.REPO
RatchetAxisSummary = campaign_ratchet_io.RatchetAxisSummary
TrainPerfRecord = campaign_ratchet_io.TrainPerfRecord
add_node = campaign_ratchet_archive.add_node
audit_meta_invariants = campaign_ratchet_meta.audit_meta_invariants
backfill_from_exp = campaign_ratchet_archive.backfill_from_exp
compare_e2e_pareto = campaign_ratchet_engine.compare_e2e_pareto
compute_axis_summary = campaign_ratchet_engine.compute_axis_summary
evaluate_meta_harness_health = campaign_ratchet_meta.evaluate_meta_harness_health
format_markdown_report = campaign_ratchet_report.format_markdown_report
load_archive = campaign_ratchet_archive.load_archive
load_e2e_run_record = campaign_ratchet_io.load_e2e_run_record
load_harness_spec = campaign_ratchet_spec.load_harness_spec
pick_parent = campaign_ratchet_archive.pick_parent
save_archive = campaign_ratchet_archive.save_archive
scan_e2e_runs = campaign_ratchet_io.scan_e2e_runs
scan_train_logs = campaign_ratchet_io.scan_train_logs
summarize_archive = campaign_ratchet_archive.summarize_archive
summarize_sibling_failures = campaign_ratchet_archive.summarize_sibling_failures
verify_harness_integrity = campaign_ratchet_meta.verify_harness_integrity

_UNSET = object()

__all__ = [
    "ARCHIVE_SUBCOMMANDS",
    "DEFAULT_COLAB_ROOTS",
    "DEFAULT_E2E_ROOTS",
    "DEFAULT_NOISE_TOL",
    "DEFAULT_STALE_WINDOW",
    "E2E_DECODE_FLOOR_S",
    "E2eRunRecord",
    "HarnessSpec",
    "MetaWarning",
    "REPO",
    "RatchetAxisSummary",
    "TrainPerfRecord",
    "add_node",
    "audit_meta_invariants",
    "backfill_from_exp",
    "build_campaign_ledger",
    "compare_e2e_pareto",
    "compute_axis_summary",
    "evaluate_meta_harness_health",
    "format_markdown_report",
    "load_archive",
    "load_e2e_run_record",
    "load_harness_spec",
    "main",
    "pick_parent",
    "save_archive",
    "scan_e2e_runs",
    "scan_train_logs",
    "summarize_archive",
    "summarize_sibling_failures",
    "verify_harness_integrity",
]


def build_campaign_ledger(
    *,
    e2e_roots: collections.abc.Sequence[str | pathlib.Path] = DEFAULT_E2E_ROOTS,
    colab_roots: collections.abc.Sequence[str | pathlib.Path] = DEFAULT_COLAB_ROOTS,
    burn_json: str | pathlib.Path = "",
    ceilings_json: str | pathlib.Path = "",
    owners_json: str | pathlib.Path = "",
    spec_path: str | pathlib.Path = "",
    spec: HarnessSpec | None = None,
    stale_window: int | None = None,
    noise_tol: float | None = None,
    since_hours: float | None = None,
    mode: str = "e2e",
    compare_before: str | pathlib.Path = "",
    compare_after: str | pathlib.Path = "",
    git_state: dict[str, Any] | None | object = _UNSET,
    now_utc: datetime.datetime | None = None,
    meta_history_jsonl: str | pathlib.Path = "",
) -> dict[str, Any]:
    """Scan disk artifacts and build the complete RSI Meta-Harness ledger.

    Args:
        e2e_roots: Directories/files containing ``eval_e2e.json`` reports.
        colab_roots: Directories/files containing ``train.log`` runs.
        burn_json: Optional JSON output from :mod:`tools.agent.audit_swarm_burn`.
        ceilings_json: Optional JSON registry mapping metric to physical wall/lever.
        owners_json: Optional JSON mapping stale metric to assigned owner worker.
        spec_path: Optional declarative harness spec JSON path.
        spec: Optional pre-loaded :class:`HarnessSpec`.
        stale_window: Consecutive non-improving runs before ``[STALE-AXIS]``.
        noise_tol: Metric noise tolerance (defaults to spec ``pareto_noise_tol``).
        since_hours: Optional freshness filter in hours (``None`` / ``0`` = all).
        mode: E2E mode key (default ``"e2e"``).
        compare_before: Optional baseline ``eval_e2e.json`` for Pareto diff.
        compare_after: Optional candidate ``eval_e2e.json`` for Pareto diff.
        git_state: Optional injected git state dict (``None`` disables git probe).
        now_utc: Optional reference UTC datetime for age checks.
        meta_history_jsonl: Optional append-only JSONL history path for Level-2 health.

    Returns:
        Full structured ledger dictionary ready for Markdown or JSON rendering.

    Raises:
        ValueError: If only one of ``compare_before`` / ``compare_after`` is set.
    """
    if bool(str(compare_before).strip()) != bool(str(compare_after).strip()):
        raise ValueError("Pass both --compare-before and --compare-after together.")

    resolved_spec = campaign_ratchet_spec.resolve_harness_spec(spec_path, spec)
    eff_stale = (
        int(stale_window) if stale_window is not None else resolved_spec.stale_tier_bc
    )
    eff_tol = (
        float(noise_tol) if noise_tol is not None else resolved_spec.pareto_noise_tol
    )
    eff_since_hours = float(since_hours) if since_hours is not None else 0.0
    ref_now = now_utc or datetime.datetime.now(datetime.UTC)

    resolved_e2e = common.resolve_repo_roots([str(r) for r in e2e_roots], REPO)
    resolved_colab = common.resolve_repo_roots([str(r) for r in colab_roots], REPO)
    e2e_grouped = scan_e2e_runs(
        resolved_e2e, mode=mode, since_hours=eff_since_hours, now_utc=ref_now
    )
    train_runs = scan_train_logs(
        resolved_colab, since_hours=eff_since_hours, now_utc=ref_now
    )
    burn = campaign_ratchet_io.extract_burn_summary(burn_json)
    ceilings = campaign_ratchet_io.load_ceilings_registry(ceilings_json)
    owners = campaign_ratchet_io.load_owners_registry(owners_json)

    axes = campaign_ratchet_engine.build_all_axes(
        e2e_grouped=e2e_grouped,
        train_runs=train_runs,
        burn=burn,
        spec=resolved_spec,
        stale_window=eff_stale,
        noise_tol=eff_tol,
        explicit_tol=(noise_tol is not None),
        ceilings=ceilings,
    )

    pareto_diff: dict[str, Any] | None = None
    if str(compare_before).strip() and str(compare_after).strip():
        pareto_diff = compare_e2e_pareto(
            compare_before,
            compare_after,
            mode=mode,
            noise_tol=noise_tol,
            spec=resolved_spec,
        )
    elif len(e2e_grouped["allpad"]) >= 2:
        prev_r, cur_r = e2e_grouped["allpad"][-2], e2e_grouped["allpad"][-1]
        pareto_diff = compare_e2e_pareto(
            prev_r.report_path,
            cur_r.report_path,
            mode=mode,
            noise_tol=noise_tol,
            spec=resolved_spec,
        )

    eff_git = (
        campaign_ratchet_io.probe_git_state(REPO, now_utc=ref_now)
        if git_state is _UNSET
        else git_state
    )
    git_dict = eff_git if isinstance(eff_git, dict) else None

    next_actions = campaign_ratchet_meta.compute_next_actions(
        axes, spec=resolved_spec, owners=owners, noise_tol=eff_tol
    )
    meta_res = audit_meta_invariants(
        spec=resolved_spec,
        axes=axes,
        e2e_grouped=e2e_grouped,
        burn=burn,
        pareto_diff=pareto_diff,
        owners=owners,
        git_state=git_dict,
        now_utc=ref_now,
        noise_tol=eff_tol,
        train_runs=train_runs,
        colab_roots=colab_roots,
    )
    allpad_metrics = resolved_spec.metrics_for_cohort("allpad")
    primary_metric = (
        "e2e_score"
        if any(m.id == "e2e_score" for m in allpad_metrics)
        else (allpad_metrics[0].field_name if allpad_metrics else "e2e_score")
    )
    loop_health = campaign_ratchet_report.compute_loop_health(
        e2e_grouped=e2e_grouped,
        train_runs=train_runs,
        axes=axes,
        burn=burn,
        pareto_diff=pareto_diff,
        noise_tol=eff_tol,
        primary_e2e_metric=primary_metric,
    )
    ledger: dict[str, Any] = {
        "generated_utc": ref_now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spec_version": resolved_spec.schema_version,
        "spec_source": resolved_spec.spec_source,
        "since_hours": eff_since_hours,
        "stale_window": eff_stale,
        "noise_tol": eff_tol,
        "counts": {
            "allpad_e2e": len(e2e_grouped["allpad"]),
            "ood_e2e": len(e2e_grouped["ood"]),
            "train_gpu": sum(1 for r in train_runs if r.accelerator == "gpu"),
            "train_tpu": sum(1 for r in train_runs if r.accelerator == "tpu"),
        },
        "axes": [ax.as_dict() for ax in axes],
        "stale_axes": [ax.as_dict() for ax in axes if ax.stale_alarm],
        "ceiling_axes": [ax.as_dict() for ax in axes if ax.ceiling_info is not None],
        "next_actions": next_actions,
        "pareto_diff": pareto_diff,
        "loop_health": loop_health,
        "meta_warnings": meta_res["meta_warnings"],
        "ceiling_broken": meta_res["ceiling_broken"],
        "meta_audit": meta_res["invariants"],
    }
    history = campaign_ratchet_io.load_meta_history(meta_history_jsonl)
    ledger["meta_self_improve"] = evaluate_meta_harness_health(history, ledger)
    return ledger


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Domain-agnostic RSI Meta-Harness: ratchet, Pareto diff & self-audit.",
        epilog=(
            "Lineage archive subcommands: "
            + ", ".join(ARCHIVE_SUBCOMMANDS)
            + " (pass as first argument, e.g. `campaign_ratchet.py summary`)."
        ),
    )
    parser.add_argument(
        "--spec", default="", help="Optional declarative harness spec JSON."
    )
    parser.add_argument(
        "--e2e-roots",
        nargs="+",
        default=list(DEFAULT_E2E_ROOTS),
        help="Directories or JSON paths for eval_e2e.json reports.",
    )
    parser.add_argument(
        "--colab-roots",
        nargs="+",
        default=list(DEFAULT_COLAB_ROOTS),
        help="Directories or paths for train.log performance audits.",
    )
    parser.add_argument(
        "--burn-json",
        default="",
        help=(
            "Optional swarm burn JSON path (defaults to persistent "
            "~/.cache/stepcovnet/campaign/swarm_burn_latest.json with /tmp fallback)."
        ),
    )
    parser.add_argument(
        "--ceilings-json",
        default="",
        help="Optional falsifiable ceiling registry JSON ({metric: {wall, break_lever}}).",
    )
    parser.add_argument(
        "--owners-json",
        default="",
        help=(
            "Optional metric-to-owner JSON (defaults to persistent "
            "~/.cache/stepcovnet/campaign/swarm_axis_owners.json with /tmp fallback)."
        ),
    )
    parser.add_argument(
        "--stale-window",
        type=int,
        default=None,
        help="Consecutive non-improving runs before [STALE-AXIS] (default from spec).",
    )
    parser.add_argument(
        "--noise-tol",
        type=float,
        default=None,
        help="Noise tolerance for Pareto & stale checks (default from spec).",
    )
    parser.add_argument(
        "--since-hours",
        type=float,
        default=None,
        help="Only include runs within the last N hours (default from spec; 0=all).",
    )
    parser.add_argument(
        "--all-history",
        action="store_true",
        help="Include all historical runs regardless of spec campaign_window_hours.",
    )
    parser.add_argument(
        "--mode",
        choices=list(e2e_eval.VALID_E2E_MODES),
        default="e2e",
        help="E2E evaluation mode key (default: e2e).",
    )
    parser.add_argument(
        "--compare-before",
        default="",
        help="Optional baseline eval_e2e.json for Pareto non-regression diff.",
    )
    parser.add_argument(
        "--compare-after",
        default="",
        help="Optional candidate eval_e2e.json for Pareto non-regression diff.",
    )
    parser.add_argument(
        "--meta-history-jsonl",
        default="",
        help="Optional append-only JSONL path for Level-2 meta-harness self-scoring.",
    )
    parser.add_argument(
        "--record-meta-history",
        action="store_true",
        help="Append current meta-harness tick snapshot to --meta-history-jsonl.",
    )
    parser.add_argument(
        "--strict-meta",
        action="store_true",
        help="Exit 2 if any [META-WARN] or [CEILING-BROKEN] fires.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output path to write rendered report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for :mod:`tools.campaign.campaign_ratchet`."""
    eff_argv = list(sys.argv[1:] if argv is None else argv)
    if eff_argv and eff_argv[0] in ARCHIVE_SUBCOMMANDS:
        return campaign_ratchet_archive.main(eff_argv)
    args = _build_parser().parse_args(eff_argv)
    spec = load_harness_spec(args.spec)
    eff_since_hours = (
        0.0
        if args.all_history
        else (
            float(args.since_hours)
            if args.since_hours is not None
            else spec.campaign_window_hours
        )
    )
    hist_path = args.meta_history_jsonl or (
        "_tmp/logs/rsi_meta_history.jsonl" if args.record_meta_history else ""
    )
    resolved_burn = common.resolve_campaign_state_read_path(
        common.DEFAULT_BURN_JSON_NAME, explicit=args.burn_json
    )
    resolved_owners = common.resolve_campaign_state_read_path(
        common.DEFAULT_OWNERS_JSON_NAME, explicit=args.owners_json
    )
    ledger = build_campaign_ledger(
        e2e_roots=args.e2e_roots,
        colab_roots=args.colab_roots,
        burn_json=resolved_burn if resolved_burn.is_file() else "",
        ceilings_json=args.ceilings_json,
        owners_json=resolved_owners if resolved_owners.is_file() else "",
        spec=spec,
        stale_window=args.stale_window,
        noise_tol=args.noise_tol,
        since_hours=eff_since_hours,
        mode=args.mode,
        compare_before=args.compare_before,
        compare_after=args.compare_after,
        meta_history_jsonl=hist_path,
    )
    if args.record_meta_history and hist_path:
        campaign_ratchet_io.append_meta_history(
            hist_path, campaign_ratchet_meta.build_meta_history_entry(ledger)
        )
    rendered = (
        json.dumps(ledger, indent=2)
        if args.format == "json"
        else format_markdown_report(ledger)
    )
    print(rendered)
    if args.output:
        common.atomic_write_text(args.output, rendered + "\n")
    if args.strict_meta and (
        ledger.get("meta_warnings") or ledger.get("ceiling_broken")
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
