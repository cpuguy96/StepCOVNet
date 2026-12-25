#!/usr/bin/env python3
"""BFTS / MAP-Elites experiment lineage archive with Blind OOD firewall."""

from __future__ import annotations

import argparse
import collections.abc
import datetime
import json
import math
import pathlib
import re
from typing import Any

from tools.campaign import campaign_ratchet_types

ARCHIVE_SCHEMA_VERSION = campaign_ratchet_types.ARCHIVE_SCHEMA_VERSION
DEFAULT_ARCHIVE_PATH = campaign_ratchet_types.DEFAULT_ARCHIVE_PATH
VALID_ARCHIVE_STATUSES = campaign_ratchet_types.VALID_ARCHIVE_STATUSES
INNER_METRIC_KEYS = campaign_ratchet_types.INNER_METRIC_KEYS
BLIND_OOD_METRIC_TOKENS = campaign_ratchet_types.BLIND_OOD_METRIC_TOKENS
ArchiveNode = campaign_ratchet_types.ArchiveNode
is_blind_ood_metric = campaign_ratchet_types.is_blind_ood_metric
validate_inner_metrics = campaign_ratchet_types.validate_inner_metrics
latency_bucket = campaign_ratchet_types.latency_bucket
cell_key_for_node = campaign_ratchet_types.cell_key_for_node
compute_map_elites = campaign_ratchet_types.compute_map_elites
format_archive_summary = campaign_ratchet_types.format_archive_summary
summarize_sibling_failures = campaign_ratchet_types.summarize_sibling_failures
_coerce_float = campaign_ratchet_types.coerce_finite_float
_safe_metrics = campaign_ratchet_types.safe_inner_metrics
_util = campaign_ratchet_types.metric_utility
_comp_score = campaign_ratchet_types.node_composite_score
_axis_bounds = campaign_ratchet_types.compute_axis_bounds
_redact_ood_clauses = campaign_ratchet_types.redact_ood_clauses
_sync_children_counts = campaign_ratchet_types.sync_children_counts
ARCHIVE_SUBCOMMANDS = ("add-node", "pick-parent", "summary", "backfill-from-exp")
DEFAULT_EXP_DIRS = (
    "docs/research/experiments/2026-12-16",
    "docs/research/experiments/2026-12-17",
    "docs/research/experiments/2026-12-18",
)

_EXP_ID_RE = re.compile(r"\b(EXP-\d{8}-\d{2})\b")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_DATE_RE = re.compile(r"^\s*-\s*\*\*Date:\*\*\s*(.+?)\s*$", re.MULTILINE)
_PARENT_RE = re.compile(r"^\s*-\s*\*\*Parent:\*\*\s*(.+?)\s*$", re.MULTILINE)
_TAGS_RE = re.compile(r"^\s*-\s*\*\*Stage tags?:\*\*\s*(.+?)\s*$", re.MULTILINE)
_CHAMP_RE = re.compile(r"^\s*-\s*\*\*Champion Status:\*\*\s*(.+?)\s*$", re.MULTILINE)
_TITLE_RE = re.compile(r"^#\s+EXP-\d{8}-\d{2}:\s*(.+?)\s*$", re.MULTILINE)
_COMMIT_RE = re.compile(r"`([0-9a-f]{7,40})`")
_ALLPAD_ARROW_RE = re.compile(
    r"AllPAD(?:\s+104)?[^.\n;|]{0,40}?(?:`|\()?\d\.\d{4,5}\s*→\s*(\d\.\d{4,5})"
)
_ALLPAD_VAL_RE = re.compile(
    r"AllPAD(?:\s+104)?(?:\s+E2E)?\s*(?:\(|`|\*\*)*\s*(?:e2e\s*)?(\d\.\d{4,5})"
)
_METRIC_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "id_mg134": (re.compile(r"MG\s*134v\D{0,18}(\d\.\d{4,5})"),),
    "hold_f1": (
        re.compile(r"\bHoldF1\s+\d\.\d{4,5}\s*→\s*(\d\.\d{4,5})"),
        re.compile(r"\*\*HoldF1\s+(\d\.\d{4,5})"),
        re.compile(r"\bHoldF1\s+`?(\d\.\d{4,5})`?"),
    ),
    "jump_f1": (
        re.compile(r"\bJumpF1\s+\d\.\d{4,5}\s*→\s*(\d\.\d{4,5})"),
        re.compile(r"\*\*JumpF1\s+(\d\.\d{4,5})"),
        re.compile(r"\bJumpF1\s+`?(\d\.\d{4,5})`?"),
    ),
}

__all__ = [
    "ARCHIVE_SCHEMA_VERSION",
    "ARCHIVE_SUBCOMMANDS",
    "ArchiveNode",
    "BLIND_OOD_METRIC_TOKENS",
    "DEFAULT_ARCHIVE_PATH",
    "DEFAULT_EXP_DIRS",
    "INNER_METRIC_KEYS",
    "VALID_ARCHIVE_STATUSES",
    "add_node",
    "backfill_from_exp",
    "cell_key_for_node",
    "compute_map_elites",
    "create_empty_archive",
    "format_archive_summary",
    "is_blind_ood_metric",
    "latency_bucket",
    "load_archive",
    "main",
    "pick_parent",
    "save_archive",
    "summarize_archive",
    "summarize_sibling_failures",
    "validate_inner_metrics",
]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_empty_archive() -> dict[str, Any]:
    """Return a fresh schema-versioned empty lineage archive dictionary."""
    return {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "updated_utc": _utc_now(),
        "nodes": [],
        "elites": {},
    }


def _check_schema(archive: collections.abc.Mapping[str, Any]) -> None:
    ver = archive.get("schema_version")
    if ver != ARCHIVE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported archive schema_version={ver!r} (expected {ARCHIVE_SCHEMA_VERSION})."
        )
    if not isinstance(archive.get("nodes"), list):
        raise ValueError("Archive 'nodes' field must be a list.")


def _index_nodes(
    archive: collections.abc.Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    return {str(n["run_id"]): n for n in archive.get("nodes", [])}


def load_archive(path: str | pathlib.Path = DEFAULT_ARCHIVE_PATH) -> dict[str, Any]:
    """Load an archive JSON file, returning an empty archive if absent."""
    target = pathlib.Path(path)
    if not target.exists():
        return create_empty_archive()
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Archive JSON at {target} must be an object.")
    _check_schema(raw)
    for n in raw["nodes"]:
        for k in n.get("metrics") or {}:
            if is_blind_ood_metric(str(k)):
                raise ValueError(
                    f"Blind OOD metric {k!r} found in inner metrics of {n.get('run_id')!r}."
                )
    _sync_children_counts(raw)
    raw["elites"] = compute_map_elites(raw)
    return raw


def save_archive(
    archive: dict[str, Any], path: str | pathlib.Path = DEFAULT_ARCHIVE_PATH
) -> pathlib.Path:
    """Refresh MAP-Elites cells and persist the lineage archive JSON."""
    _check_schema(archive)
    archive["elites"] = compute_map_elites(archive)
    archive["updated_utc"] = _utc_now()
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(archive, indent=2) + "\n", encoding="utf-8")
    return target


def add_node(
    archive: dict[str, Any],
    *,
    run_id: str,
    parent_id: str | None = None,
    hypothesis: str = "",
    axis_family: str = "general",
    phase: str = "",
    status: str = "kept",
    metrics: collections.abc.Mapping[str, Any] | None = None,
    failure_reason: str = "",
    commit_sha: str = "",
    timestamp_utc: str | None = None,
    outer_promotion_gate: bool = False,
    outer_promotion_metrics: collections.abc.Mapping[str, Any] | None = None,
    allow_external_parent: bool = False,
) -> dict[str, Any]:
    """Append an immutable experiment node with Blind OOD firewall enforcement."""
    _check_schema(archive)
    cid = str(run_id).strip()
    if not cid:
        raise ValueError("run_id must be non-empty.")
    cst = str(status).strip().lower()
    if cst not in VALID_ARCHIVE_STATUSES:
        raise ValueError(
            f"Invalid status {status!r}; expected {VALID_ARCHIVE_STATUSES}."
        )
    by_id = _index_nodes(archive)
    if cid in by_id:
        raise ValueError(f"Duplicate run_id {cid!r}; archive nodes are immutable.")
    cpid = str(parent_id).strip() if parent_id else None
    if cpid == cid:
        raise ValueError(f"Node {cid!r} cannot be its own parent.")
    if cpid and cpid not in by_id and not allow_external_parent:
        raise ValueError(
            f"Parent run_id {cpid!r} not found in archive (use allow_external_parent=True)."
        )
    if outer_promotion_metrics and not outer_promotion_gate:
        raise ValueError("outer_promotion_metrics requires outer_promotion_gate=True.")
    inner, outer = validate_inner_metrics(
        metrics, outer_promotion_gate=outer_promotion_gate
    )
    for rk, rv in (outer_promotion_metrics or {}).items():
        if (sk := str(rk).strip()) and rv is not None:
            outer[sk] = _coerce_float(sk, rv)
    node = ArchiveNode(
        run_id=cid,
        parent_id=cpid,
        hypothesis=str(hypothesis or "").strip(),
        axis_family=str(axis_family or "general").strip() or "general",
        phase=str(phase or "").strip(),
        status=cst,
        metrics=inner,
        failure_reason=str(failure_reason or "").strip(),
        children_count=0,
        commit_sha=str(commit_sha or "").strip(),
        timestamp_utc=str(timestamp_utc or _utc_now()).strip(),
        outer_promotion_gate=bool(outer_promotion_gate),
        outer_promotion_metrics=outer,
    ).as_dict()
    archive["nodes"].append(node)
    _sync_children_counts(archive)
    archive["elites"] = compute_map_elites(archive)
    archive["updated_utc"] = _utc_now()
    return node


def _minmax(vals: dict[str, float]) -> dict[str, float]:
    if not vals:
        return {}
    lo, hi = min(vals.values()), max(vals.values())
    if hi - lo <= 1e-12:
        return dict.fromkeys(vals, 1.0 if len(vals) == 1 else 0.5)
    return {k: (v - lo) / (hi - lo) for k, v in vals.items()}


def pick_parent(
    archive: collections.abc.Mapping[str, Any],
    *,
    target_axis: str = "composite",
    exploration_c: float = 1.0,
) -> dict[str, Any]:
    """Select next parent via MAP-Elites + BFTS/UCB over inner-search metrics."""
    axis = str(target_axis or "composite").strip()
    if is_blind_ood_metric(axis):
        raise ValueError(f"Blind OOD target_axis {axis!r} is forbidden in selection.")
    exp_c = _coerce_float("exploration_c", exploration_c)
    if exp_c < 0.0:
        raise ValueError(f"exploration_c must be >= 0, got {exp_c}.")
    by_id = _index_nodes(archive)
    cands = [
        by_id[rid]
        for rid in sorted(set(compute_map_elites(archive).values()))
        if rid in by_id
    ]
    if not cands:
        raise ValueError("No eligible non-falsified parent nodes in archive.")
    nodes = archive.get("nodes", [])
    known_fams = {str(n.get("axis_family", "general")) for n in nodes}
    if axis != "composite" and axis not in INNER_METRIC_KEYS and axis not in known_fams:
        raise ValueError(
            f"Unknown target_axis {axis!r}; expected 'composite', an inner metric, or a known axis_family."
        )
    fam_n: dict[str, int] = {}
    cell_n: dict[str, int] = {}
    live_children: dict[str, int] = {}
    for n in nodes:
        fam = str(n.get("axis_family", "general"))
        fam_n[fam] = fam_n.get(fam, 0) + 1
        ck = cell_key_for_node(n)
        cell_n[ck] = cell_n.get(ck, 0) + 1
        if n.get("parent_id"):
            pid = str(n["parent_id"])
            live_children[pid] = live_children.get(pid, 0) + 1
    bounds = _axis_bounds(nodes)
    comp_norm = _minmax({str(n["run_id"]): _comp_score(n, bounds) for n in cands})
    has_axis: dict[str, bool] = {}
    if axis in INNER_METRIC_KEYS:
        axis_vals = {
            str(n["run_id"]): _util(axis, m[axis])
            for n in cands
            if axis in (m := _safe_metrics(n))
        }
        axis_norm = _minmax(axis_vals)
        norms = {rid: axis_norm.get(rid, 0.0) for rid in comp_norm}
        has_axis = {rid: rid in axis_vals for rid in comp_norm}
    else:
        norms = comp_norm
        has_axis = dict.fromkeys(comp_norm, True)
    ranked: list[dict[str, Any]] = []
    for n in cands:
        rid, fam, ck = (
            str(n["run_id"]),
            str(n.get("axis_family", "general")),
            cell_key_for_node(n),
        )
        cc = live_children.get(rid, 0)
        nov = 0.5 / math.sqrt(max(1, fam_n.get(fam, 1))) + 0.5 / math.sqrt(
            max(1, cell_n.get(ck, 1))
        )
        ns = norms[rid]
        ranked.append(
            {
                "run_id": rid,
                "parent_id": n.get("parent_id"),
                "cell_key": ck,
                "status": str(n.get("status", "")),
                "axis_family": fam,
                "phase": str(n.get("phase", "")),
                "has_target_axis": has_axis[rid],
                "score": round(ns + exp_c * (nov / math.sqrt(1.0 + cc)), 6),
                "norm_score": round(ns, 6),
                "novelty": round(nov, 6),
                "children_count": cc,
                "metrics": _safe_metrics(n),
            }
        )
    ranked.sort(
        key=lambda r: (
            -r["score"],
            not r["has_target_axis"],
            -r["norm_score"],
            r["children_count"],
            r["run_id"],
        )
    )
    winner = dict(ranked[0])
    winner.update(
        target_axis=axis,
        exploration_c=exp_c,
        sibling_failures=summarize_sibling_failures(archive, winner["run_id"]),
        ranked_top5=ranked[:5],
    )
    return winner


def summarize_archive(archive: collections.abc.Mapping[str, Any]) -> dict[str, Any]:
    """Return compact structured summary of the lineage archive and MAP-Elites."""
    nodes = list(archive.get("nodes", []))
    elites, by_id = compute_map_elites(archive), _index_nodes(archive)
    status_counts = dict.fromkeys(VALID_ARCHIVE_STATUSES, 0)
    fam_counts: dict[str, int] = {}
    for n in nodes:
        st, fam = str(n.get("status", "")), str(n.get("axis_family", "general"))
        status_counts[st] = status_counts.get(st, 0) + 1
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
    axis_elites: dict[str, dict[str, Any]] = {}
    for key in INNER_METRIC_KEYS:
        best: tuple[float, str] | None = None
        for n in nodes:
            if str(n.get("status", "")) == "falsified" or key not in (
                m := _safe_metrics(n)
            ):
                continue
            util = -m[key] if key == "sec_per_chart_decode" else m[key]
            if best is None or util > best[0]:
                best = (util, str(n["run_id"]))
        if best is not None:
            rid = best[1]
            axis_elites[key] = {
                "run_id": rid,
                "value": _safe_metrics(by_id[rid])[key],
                "status": str(by_id[rid].get("status", "")),
            }
    return {
        "schema_version": archive.get("schema_version", ARCHIVE_SCHEMA_VERSION),
        "n_nodes": len(nodes),
        "n_elite_cells": len(elites),
        "status_counts": status_counts,
        "axis_family_counts": dict(sorted(fam_counts.items())),
        "axis_elites": axis_elites,
        "elites": elites,
    }


def _parse_exp_file(path: pathlib.Path) -> dict[str, Any]:
    text, run_id = path.read_text(encoding="utf-8"), path.stem
    fm_m = _FRONTMATTER_RE.match(text)
    fm = {
        k.strip().lower(): v.strip()
        for line in (fm_m.group(1).splitlines() if fm_m else [])
        if ":" in line
        for k, v in (line.split(":", 1),)
    }
    title_m, parent_m = _TITLE_RE.search(text), _PARENT_RE.search(text)
    tags_m, champ_m, date_m = (
        _TAGS_RE.search(text),
        _CHAMP_RE.search(text),
        _DATE_RE.search(text),
    )
    title = title_m.group(1).strip() if title_m else run_id
    parents = _EXP_ID_RE.findall(parent_m.group(1)) if parent_m else []
    raw_st = fm.get("status") or (champ_m.group(1) if champ_m else "")
    up = raw_st.upper()
    status = (
        "promoted"
        if "PROMOTED" in up
        else (
            "stepping_stone"
            if ("PARTIAL WIN" in up or "HELD & FROZEN" in up)
            else ("falsified" if "FALSIFIED" in up else "kept")
        )
    )
    hyp, out = fm.get("question") or title, fm.get("outcome") or ""
    low = f"{title}\n{hyp}".lower()
    rules = (
        (("jump-floor", "jump_damping", "stream_jump_damping"), "stream_jump_damping"),
        (("3-family", "kind-calibrated"), "stage1_44k_triad"),
        (("kd canary", "kd "), "stage1_kd"),
        (("tri-ssl", "mert_channel_dropout", "trissl"), "tri_ssl"),
    )
    family = next((lbl for ks, lbl in rules if any(k in low for k in ks)), "general")
    # Extract strictly from structured frontmatter (never scan baseline body tables).
    headline = f"{out}\n{fm.get('status', '')}" if fm else ""
    metrics: dict[str, float] = {}
    if headline and (
        am := _ALLPAD_ARROW_RE.search(headline) or _ALLPAD_VAL_RE.search(headline)
    ):
        metrics["id_allpad"] = float(am.group(1))
    if headline:
        for key, pats in _METRIC_PATTERNS.items():
            if m := next(
                (p.search(headline) for p in pats if p.search(headline)), None
            ):
                metrics[key] = float(m.group(1))
    ts = (
        (
            date_m.group(1).strip().replace(" ", "T")
            if date_m.group(1).strip().endswith("Z") or "+" in date_m.group(1).strip()
            else date_m.group(1).strip().replace(" ", "T") + "Z"
        )
        if date_m
        else (
            f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}T00:00:00Z"
            if (dm := re.search(r"(\d{4})(\d{2})(\d{2})", run_id))
            else _utc_now()
        )
    )
    cm = _COMMIT_RE.search(text)
    return {
        "run_id": run_id,
        "parent_id": parents[0] if parents else None,
        "hypothesis": _redact_ood_clauses(hyp) or "(outer-gate question redacted)",
        "axis_family": family,
        "phase": fm.get("stage_tag")
        or (tags_m.group(1).replace("`", "").strip() if tags_m else ""),
        "status": status,
        "metrics": metrics,
        "failure_reason": (
            _redact_ood_clauses(out or raw_st)
            if status in ("falsified", "stepping_stone")
            else ""
        ),
        "commit_sha": cm.group(1) if cm else "",
        "timestamp_utc": ts,
    }


def backfill_from_exp(
    exp_paths: collections.abc.Sequence[str | pathlib.Path] | None = None,
    archive: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read ``EXP-*.md`` notes read-only and append missing inner-search nodes."""
    target = archive if archive is not None else create_empty_archive()
    roots = list(exp_paths) if exp_paths else list(DEFAULT_EXP_DIRS)
    files = sorted(
        {
            md
            for r in roots
            for p in (pathlib.Path(r),)
            for md in (
                [p]
                if p.is_file() and p.suffix == ".md"
                else sorted(p.glob("EXP-*.md"))
                if p.is_dir()
                else []
            )
        },
        key=lambda f: f.stem,
    )
    seen = set(_index_nodes(target))
    for md in files:
        parsed = _parse_exp_file(md)
        if parsed["run_id"] not in seen:
            add_node(target, allow_external_parent=True, **parsed)
            seen.add(parsed["run_id"])
    return target


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BFTS / MAP-Elites archive CLI.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_add = sub.add_parser("add-node", help="Append an immutable experiment node.")
    p_add.add_argument("--archive", default=DEFAULT_ARCHIVE_PATH)
    p_add.add_argument("--run-id", required=True)
    for opt in ("parent-id", "timestamp-utc"):
        p_add.add_argument(f"--{opt}", default=None)
    for opt, dflt in (
        ("hypothesis", ""),
        ("axis-family", "general"),
        ("phase", ""),
        ("failure-reason", ""),
        ("commit-sha", ""),
    ):
        p_add.add_argument(f"--{opt}", default=dflt)
    p_add.add_argument("--status", choices=list(VALID_ARCHIVE_STATUSES), default="kept")
    p_add.add_argument("--metric", action="append", default=[])
    for flag in ("outer-promotion-gate", "allow-external-parent"):
        p_add.add_argument(f"--{flag}", action="store_true")
    p_pick = sub.add_parser("pick-parent", help="Select next parent via UCB.")
    p_pick.add_argument("--archive", default=DEFAULT_ARCHIVE_PATH)
    p_pick.add_argument("--target-axis", default="composite")
    p_pick.add_argument("--exploration-c", type=float, default=1.0)
    p_sum = sub.add_parser("summary", help="Print archive & MAP-Elites summary.")
    p_sum.add_argument("--archive", default=DEFAULT_ARCHIVE_PATH)
    p_sum.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_bf = sub.add_parser("backfill-from-exp", help="Backfill EXP-*.md read-only.")
    p_bf.add_argument("--archive", default=DEFAULT_ARCHIVE_PATH)
    p_bf.add_argument("--exp-paths", nargs="+", default=list(DEFAULT_EXP_DIRS))
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for :mod:`tools.campaign.campaign_ratchet_archive`."""
    args = _build_parser().parse_args(argv)
    arch = load_archive(args.archive)
    if args.command == "add-node":
        kv = {
            k.strip(): _coerce_float(k.strip(), v.strip())
            for s in args.metric
            if "=" in s
            for k, v in (s.split("=", 1),)
        }
        if len(kv) != len(args.metric):
            raise ValueError("Each --metric must be formatted as key=value.")
        out = add_node(
            arch,
            run_id=args.run_id,
            parent_id=args.parent_id,
            hypothesis=args.hypothesis,
            axis_family=args.axis_family,
            phase=args.phase,
            status=args.status,
            metrics=kv,
            failure_reason=args.failure_reason,
            commit_sha=args.commit_sha,
            timestamp_utc=args.timestamp_utc,
            outer_promotion_gate=args.outer_promotion_gate,
            allow_external_parent=args.allow_external_parent,
        )
        save_archive(arch, args.archive)
        print(json.dumps(out, indent=2))
    elif args.command == "pick-parent":
        print(
            json.dumps(
                pick_parent(
                    arch, target_axis=args.target_axis, exploration_c=args.exploration_c
                ),
                indent=2,
            )
        )
    elif args.command == "summary":
        s = summarize_archive(arch)
        print(
            json.dumps(s, indent=2)
            if args.format == "json"
            else format_archive_summary(s)
        )
    else:
        backfill_from_exp(args.exp_paths, archive=arch)
        p = save_archive(arch, args.archive)
        print(
            json.dumps(
                {
                    "archive": str(p),
                    "n_nodes": len(arch["nodes"]),
                    "n_elite_cells": len(arch["elites"]),
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
