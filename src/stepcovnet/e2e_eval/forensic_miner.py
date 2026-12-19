"""Automated ID-only forensic ceiling miner for cached E2E evaluations.

Reads cached ID ``eval_e2e*.json`` reports plus optional `training_index`
metadata and ``_s1_cache`` beat/onset caches (strictly guarded by
:mod:`stepcovnet.e2e_eval.ood_firewall`), clusters bottom-``K`` worst
songs/charts across structural slices, and computes exact oracle ``+bps``
headroom against the ID corpus median and ``p90`` ceiling.
"""

from __future__ import annotations

import collections
import collections.abc
import datetime
import json
import pathlib
from typing import Any

import numpy as np

from stepcovnet.e2e_eval import forensic_miner_io, ood_firewall

EFF_TD_BINS = forensic_miner_io.EFF_TD_BINS
bpm_regime_label = forensic_miner_io.bpm_regime_label
classify_deficit_type = forensic_miner_io.classify_deficit_type
eff_td_bin_label = forensic_miner_io.eff_td_bin_label

__all__ = [
    "EFF_TD_BINS",
    "SCHEMA_VERSION",
    "bpm_regime_label",
    "classify_deficit_type",
    "eff_td_bin_label",
    "format_forensic_markdown",
    "mine_e2e_forensics",
    "write_forensic_outputs",
]

SCHEMA_VERSION: int = 1
DEFAULT_BOTTOM_K: int = 50
DEFAULT_JSON_OUT: pathlib.Path = pathlib.Path("_tmp/forensic_targets.json")
DEFAULT_MD_OUT: pathlib.Path = pathlib.Path("_tmp/forensic_targets.md")


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute a deterministic weighted quantile in ``[0, 1]``."""
    order = np.argsort(values, kind="stable")
    sv, sw = values[order], weights[order]
    tot = float(np.sum(sw))
    if tot <= 0.0:
        return float(np.quantile(sv, q))
    idx = int(np.searchsorted(np.cumsum(sw) / tot, float(q), side="left"))
    return float(sv[min(max(idx, 0), sv.size - 1)])


def _weighted_mean(items: list[dict[str, Any]], key: str, w: np.ndarray) -> float:
    """Compute a chart-weighted mean of ``key`` over ``items``."""
    vals = np.asarray([float(r.get(key, 0.0)) for r in items], dtype=np.float64)
    return float(np.sum(w * vals) / max(1e-12, float(np.sum(w))))


def _build_clusters(
    worst: list[dict[str, Any]], *, total_w: float, med_s: float, ceil_s: float
) -> list[dict[str, Any]]:
    """Cluster bottom-``K`` records by structural slice with exact ``+bps`` headroom."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in worst:
        for axis in ("eff_td_bin", "bpm_regime", "difficulty", "deficit_type"):
            buckets[(axis, str(rec[axis]))].append(rec)
    denom = max(1.0, total_w)
    clusters: list[dict[str, Any]] = []
    for (axis, label), items in buckets.items():
        w = np.asarray([float(r["n_charts"]) for r in items], dtype=np.float64)
        s = np.asarray([float(r["e2e_score"]) for r in items], dtype=np.float64)
        ex = sorted(items, key=lambda r: (r["e2e_score"], r["item_key"]))[:3]
        clusters.append(
            {
                "cluster_id": f"{axis}:{label}",
                "axis": axis,
                "label": label,
                "n_items": len(items),
                "total_charts": int(round(float(np.sum(w)))),
                "mean_e2e_score": _weighted_mean(items, "e2e_score", w),
                "mean_ev_f1_20ms": _weighted_mean(items, "ev_f1_20ms", w),
                "mean_density_ratio": _weighted_mean(items, "density_ratio", w),
                "mean_kind_acc": _weighted_mean(items, "matched_note_kind_acc", w),
                "headroom_to_median_bps": 1e4
                * float(np.sum(w * np.maximum(0.0, med_s - s)))
                / denom,
                "headroom_to_ceiling_bps": 1e4
                * float(np.sum(w * np.maximum(0.0, ceil_s - s)))
                / denom,
                "example_keys": [str(r["item_key"]) for r in ex],
            }
        )
    return sorted(
        clusters,
        key=lambda c: (
            -float(c["headroom_to_ceiling_bps"]),
            -float(c["headroom_to_median_bps"]),
            -int(c["total_charts"]),
            str(c["cluster_id"]),
        ),
    )


def _pool_diff_slices(merged: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Pool ``by_difficulty`` maps and compute headroom to the best difficulty."""
    pooled = {
        d: {
            "n_charts": n_tot,
            **{
                k: _weighted_mean(
                    entries,
                    k,
                    np.asarray([float(e.get("n_charts", 0)) for e in entries]),
                )
                for k in (
                    "ev_f1_20ms",
                    "density_ratio",
                    "matched_note_kind_acc",
                    "fast_jack_rate",
                )
            },
        }
        for d, entries in merged.items()
        if (n_tot := sum(int(e.get("n_charts", 0)) for e in entries)) > 0
    }
    total_ch = sum(int(v["n_charts"]) for v in pooled.values())
    if not pooled or total_ch <= 0:
        return []
    ev_c = max(float(v["ev_f1_20ms"]) for v in pooled.values())
    k_c = max(float(v["matched_note_kind_acc"]) for v in pooled.values())
    return sorted(
        [
            {
                "difficulty": d,
                **st,
                "ev_f1_20ms_headroom_to_best_diff_bps": 1e4
                * st["n_charts"]
                * max(0.0, ev_c - st["ev_f1_20ms"])
                / total_ch,
                "kind_acc_headroom_to_best_diff_bps": 1e4
                * st["n_charts"]
                * max(0.0, k_c - st["matched_note_kind_acc"])
                / total_ch,
            }
            for d, st in pooled.items()
        ],
        key=lambda r: -float(r["ev_f1_20ms_headroom_to_best_diff_bps"]),
    )


def mine_e2e_forensics(
    eval_paths: collections.abc.Sequence[str | pathlib.Path],
    *,
    s1_cache_dir: str | pathlib.Path | None = None,
    data_root: str | pathlib.Path | None = None,
    mode: str | None = "e2e",
    bottom_k: int = DEFAULT_BOTTOM_K,
    ceiling_quantile: float = 0.90,
    onset_fingerprint: str = "",
    allow_outer_promotion_gate: bool = False,
) -> dict[str, Any]:
    """Mine ranked structural headroom clusters from cached ID E2E evaluations.

    Args:
        eval_paths: One or more cached ID ``eval_e2e*.json`` paths.
        s1_cache_dir: Optional Stage-1 cache directory (``_s1_cache``).
        data_root: Optional repo/data root for ID `training_index` metadata.
        mode: Preferred evaluation mode key (default ``"e2e"``).
        bottom_k: Maximum number of worst songs/charts to cluster.
        ceiling_quantile: Corpus score quantile used as oracle ceiling (``(0, 1]``).
        onset_fingerprint: Optional explicit Stage-1 onset cache fingerprint.
        allow_outer_promotion_gate: Must stay ``False`` during inner search.

    Returns:
        Schema-versioned forensic report dictionary (``schema_version == 1``).

    Raises:
        ValueError: If inputs or options are empty/invalid.
        stepcovnet.e2e_eval.ood_firewall.BlindOODFirewallError: On OOD input.
    """
    if not eval_paths:
        raise ValueError("eval_paths must contain at least one eval_e2e JSON path.")
    if bottom_k <= 0:
        raise ValueError(f"bottom_k must be positive, got {bottom_k!r}")
    if not (0.0 < ceiling_quantile <= 1.0):
        raise ValueError(
            f"ceiling_quantile must lie in (0, 1], got {ceiling_quantile!r}"
        )
    cache_p = pathlib.Path(s1_cache_dir) if s1_cache_dir is not None else None
    all_recs: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    merged_diff: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    c_stats: dict[str, Any] = {
        "enabled": False,
        "path": str(cache_p) if cache_p else None,
        "grid_hits": 0,
        "onset_hits": 0,
        "onset_misses": 0,
    }
    for raw_p in eval_paths:
        path = pathlib.Path(raw_p)
        ood_firewall.assert_inner_search_allowed(
            path,
            allow_outer_promotion_gate=allow_outer_promotion_gate,
            context="eval_path",
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        ood_firewall.assert_inner_search_allowed_payload(
            payload, source=path, allow_outer_promotion_gate=allow_outer_promotion_gate
        )
        root = (
            pathlib.Path(data_root)
            if data_root
            else forensic_miner_io.infer_data_root(path)
        )
        meta = payload.get("metadata") or {}
        groups = forensic_miner_io.load_song_groups(
            meta, data_root=root, allow_outer_promotion_gate=allow_outer_promotion_gate
        )
        cache, enabled = forensic_miner_io.maybe_build_s1_cache(
            cache_p,
            payload,
            data_root=root,
            onset_fingerprint=onset_fingerprint,
            allow_outer_promotion_gate=allow_outer_promotion_gate,
        )
        c_stats["enabled"] = bool(c_stats["enabled"] or enabled)
        chosen, recs, by_diff = forensic_miner_io.extract_mode_records(
            payload,
            eval_path=path,
            mode=mode,
            song_groups=groups,
            cache=cache,
            cache_stats=c_stats,
        )
        all_recs.extend(recs)
        for dk, dv in by_diff.items():
            if isinstance(dv, dict):
                merged_diff[str(dk)].append(dv)
        sources.append(
            {
                "path": str(path),
                "run_name": str(payload.get("run_name") or path.stem),
                "mode": chosen,
                "n_songs": int(payload.get("n_songs", len(recs))),
                "n_charts": int(
                    payload.get("n_charts", sum(r["n_charts"] for r in recs))
                ),
                "split": str(meta.get("split") or ""),
            }
        )
    if not all_recs:
        raise ValueError("No song or chart records found in provided eval reports.")
    w = np.asarray([float(r["n_charts"]) for r in all_recs], dtype=np.float64)
    s = np.asarray([float(r["e2e_score"]) for r in all_recs], dtype=np.float64)
    tot_w = float(np.sum(w))
    med_s = _weighted_quantile(s, w, 0.50)
    ceil_s = _weighted_quantile(s, w, float(ceiling_quantile))
    worst = sorted(
        all_recs,
        key=lambda r: (
            r["e2e_score"],
            r["ev_f1_20ms"],
            r["matched_note_kind_acc"],
            r["item_key"],
        ),
    )[: min(int(bottom_k), len(all_recs))]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "sources": sources,
        "s1_cache": c_stats,
        "corpus_summary": {
            "n_records": len(all_recs),
            "total_charts": int(round(tot_w)),
            "mean_e2e_score": _weighted_mean(all_recs, "e2e_score", w),
            "median_e2e_score": med_s,
            "ceiling_quantile": float(ceiling_quantile),
            "ceiling_e2e_score": ceil_s,
            "mean_ev_f1_20ms": _weighted_mean(all_recs, "ev_f1_20ms", w),
            "mean_density_ratio": _weighted_mean(all_recs, "density_ratio", w),
            "mean_kind_acc": _weighted_mean(all_recs, "matched_note_kind_acc", w),
        },
        "bottom_k": len(worst),
        "clusters": _build_clusters(worst, total_w=tot_w, med_s=med_s, ceil_s=ceil_s),
        "difficulty_slices": _pool_diff_slices(merged_diff),
        "worst_records": worst,
    }


def format_forensic_markdown(
    report: collections.abc.Mapping[str, Any], *, top_n: int = 10
) -> str:
    """Format a concise Markdown summary table of ranked ``+bps`` headroom clusters.

    Args:
        report: Output dictionary produced by :func:`mine_e2e_forensics`.
        top_n: Maximum number of cluster rows to include.
    """
    sm, sc = report["corpus_summary"], report["s1_cache"]
    lines = [
        "# ID Forensic Ceiling Report",
        "",
        f"- Records: `{sm['n_records']}` (`{sm['total_charts']}` charts) | "
        f"Bottom-K: `{report['bottom_k']}` | Mean E2E: `{sm['mean_e2e_score']:.4f}` | "
        f"Median: `{sm['median_e2e_score']:.4f}` | "
        f"p{int(round(sm['ceiling_quantile'] * 100))}: `{sm['ceiling_e2e_score']:.4f}`",
        f"- S1 cache: enabled=`{sc['enabled']}` grid_hits=`{sc['grid_hits']}` "
        f"onset_hits=`{sc['onset_hits']}`",
        "",
        "## Top Headroom Clusters",
        "",
        "| Rank | Cluster | Items | Charts | E2E | EV20 | Dens | KindAcc | +bps→Med | +bps→Ceil | Examples |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, c in enumerate(report["clusters"][: max(1, int(top_n))], start=1):
        ex = ", ".join(f"`{k}`" for k in c["example_keys"][:2])
        lines.append(
            f"| {rank} | `{c['cluster_id']}` | {c['n_items']} | {c['total_charts']} "
            f"| {c['mean_e2e_score']:.3f} | {c['mean_ev_f1_20ms']:.3f} "
            f"| {c['mean_density_ratio']:.3f} | {c['mean_kind_acc']:.3f} "
            f"| +{c['headroom_to_median_bps']:.1f} | +{c['headroom_to_ceiling_bps']:.1f} | {ex} |"
        )
    diff_slices = report.get("difficulty_slices") or []
    if diff_slices:
        lines += [
            "",
            "## Difficulty Slices (`by_difficulty`)",
            "",
            "| Difficulty | Charts | EV20 | Dens | KindAcc | FastJack | EV20 +bps→Best | Kind +bps→Best |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| `{r['difficulty']}` | {r['n_charts']} | {r['ev_f1_20ms']:.3f} "
            f"| {r['density_ratio']:.3f} | {r['matched_note_kind_acc']:.3f} "
            f"| {r['fast_jack_rate']:.3f} "
            f"| +{r['ev_f1_20ms_headroom_to_best_diff_bps']:.1f} "
            f"| +{r['kind_acc_headroom_to_best_diff_bps']:.1f} |"
            for r in diff_slices
        ]
    return "\n".join(lines) + "\n"


def write_forensic_outputs(
    report: collections.abc.Mapping[str, Any],
    *,
    json_out: str | pathlib.Path = DEFAULT_JSON_OUT,
    md_out: str | pathlib.Path = DEFAULT_MD_OUT,
    top_n: int = 10,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write forensic JSON and Markdown reports to disk.

    Args:
        report: Output dictionary produced by :func:`mine_e2e_forensics`.
        json_out: Destination path for JSON report.
        md_out: Destination path for Markdown summary report.
        top_n: Maximum number of cluster rows rendered in Markdown.
    """
    jp, mp = pathlib.Path(json_out), pathlib.Path(md_out)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    mp.write_text(format_forensic_markdown(report, top_n=top_n), encoding="utf-8")
    return jp, mp
