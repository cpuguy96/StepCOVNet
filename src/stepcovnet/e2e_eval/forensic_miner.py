"""Automated ID-only forensic ceiling miner for cached E2E evaluations.

Reads cached ID ``eval_e2e*.json`` reports plus optional `training_index`
metadata (via :func:`stepcovnet.e2e_eval.dataset.load_e2e_song_groups`) and
``_s1_cache`` beat/onset caches (strictly guarded by
:mod:`stepcovnet.e2e_eval.ood_firewall`), clusters bottom-``K`` worst
songs/charts across structural slices, and computes exact oracle ``+bps``
headroom against the ID corpus median and ``p90`` ceiling.
"""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import datetime
import json
import math
import pathlib
from typing import Any, Literal

import numpy as np

from stepcovnet.e2e_eval import (
    dataset,
    eval_cli_helpers,
    ood_firewall,
    stage1_cache,
    stage_helpers,
    types,
)
from stepcovnet.stage2 import constants as selection_constants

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
EFF_TD_BINS: tuple[tuple[float, float, str], ...] = (
    (0.0, 0.40, "<0.40"),
    (0.40, 0.80, "0.40-0.80"),
    (0.80, 1.30, "0.80-1.30"),
    (1.30, 2.00, "1.30-2.00"),
    (2.00, 2.80, "2.00-2.80"),
    (2.80, math.inf, ">=2.80"),
)
_BPM_BINS: tuple[tuple[float, str], ...] = (
    (95.0, "<95"),
    (125.0, "95-125"),
    (155.0, "125-155"),
    (185.0, "155-185"),
)


def eff_td_bin_label(eff_td: float | None) -> str:
    """Bucket effective target density (steps/beat) into structural bins."""
    if eff_td is None or not math.isfinite(eff_td) or eff_td < 0.0:
        return "unknown"
    for lo, hi, label in EFF_TD_BINS:
        if lo <= eff_td < hi:
            return label
    return ">=2.80"


def bpm_regime_label(bpm: float | None) -> str:
    """Bucket song tempo (BPM) into coarse rhythmic regimes."""
    if bpm is None or not math.isfinite(bpm) or bpm <= 0.0:
        return "unknown"
    for upper, label in _BPM_BINS:
        if bpm < upper:
            return label
    return ">=185"


def classify_deficit_type(record: collections.abc.Mapping[str, Any]) -> str:
    """Assign a primary structural failure mode to one song/chart record."""
    med_dt = record.get("s1_median_dt_ms")
    ev20 = float(record.get("ev_f1_20ms", 0.0))
    ev50 = float(record.get("ev_f1_50ms", ev20))
    if (med_dt is not None and abs(float(med_dt)) >= 25.0) or (ev50 - ev20) >= 0.08:
        return "phrase_timing_error"
    dens = float(record.get("density_ratio", 1.0))
    if dens < 0.90:
        return "density_under"
    if dens > 1.10:
        return "density_over"
    hold_f1, jump_f1 = record.get("matched_hold_f1"), record.get("matched_jump_f1")
    if (
        float(record.get("matched_note_kind_acc", 1.0)) < 0.78
        or (hold_f1 is not None and float(hold_f1) < 0.60)
        or (jump_f1 is not None and float(jump_f1) < 0.45)
    ):
        return "hold_jump_kind_deficit"
    if (
        float(record.get("fast_jack_rate", 0.0)) >= 0.05
        or float(record.get("doublestep_rate", 0.0)) >= 0.01
        or int(record.get("n_violations", 0)) > 0
    ):
        return "playability_jack"
    return "onset_recall_precision" if ev20 < 0.80 else "style_gap"


def _infer_data_root(eval_path: pathlib.Path) -> pathlib.Path | None:
    """Locate a repository root containing ``data/`` from ``eval_path`` or cwd."""
    for parent in eval_path.resolve().parents:
        if (parent / "data").is_dir():
            return parent
    cwd = pathlib.Path.cwd()
    return cwd if (cwd / "data").is_dir() else None


def _pos_float(raw: Any) -> float | None:
    """Parse ``raw`` into a positive finite float, or ``None``."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _load_song_groups(
    metadata: collections.abc.Mapping[str, Any],
    *,
    data_root: pathlib.Path | None,
    allow_outer_promotion_gate: bool,
) -> dict[str, types.E2eSongGroup]:
    """Load ID :class:`types.E2eSongGroup` metadata using existing dataset loader."""
    raw_paths = metadata.get("training_index_paths") or []
    if data_root is None or not raw_paths:
        return {}
    resolved: list[str] = []
    for raw_idx in raw_paths:
        ood_firewall.assert_inner_search_allowed(
            raw_idx,
            allow_outer_promotion_gate=allow_outer_promotion_gate,
            context="metadata.training_index_paths",
        )
        p = pathlib.Path(raw_idx)
        cand = p if p.is_absolute() else data_root / p
        if cand.is_file():
            resolved.append(str(cand))
    if not resolved:
        return {}
    raw_split = str(metadata.get("split") or "val").strip().lower()
    split: Literal["train", "val"] = "train" if raw_split == "train" else "val"
    groups = dataset.load_e2e_song_groups(
        training_index_paths=resolved,
        split=split,
        exclude_normalized_ids=metadata.get("exclude_normalized_ids") or None,
        exclude_bundles=metadata.get("exclude_bundles") or None,
        exclude_difficulties=metadata.get("exclude_difficulties") or None,
    )
    return {g.song_key: g for g in groups}


def _s1_decode_kwargs(d: collections.abc.Mapping[str, Any]) -> dict[str, Any]:
    """Extract Stage-1 cache fingerprint kwargs shared by helper calls."""
    return {
        "threshold": float(d.get("threshold", 0.5)),
        "subslot_offset_scale": float(d.get("subslot_offset_scale", 0.0)),
        "s1_bar_phase_tta": bool(d.get("s1_bar_phase_tta", False)),
        "s1_beat_vocab_blend_weight": float(d.get("s1_beat_vocab_blend_weight", 0.0)),
        "s1_beat_hmm_alpha": float(d.get("s1_beat_hmm_alpha", 0.0)),
        "s1_beat_card_weight": float(d.get("s1_beat_card_weight", 0.0)),
        "s1_density_clamp_band": float(d.get("s1_density_clamp_band", 0.0)),
        "s1_density_clamp_max_shift": float(d.get("s1_density_clamp_max_shift", 0.8)),
        "s1_gap4_nms_prob_cap": float(d.get("s1_gap4_nms_prob_cap", 0.0)),
        "s1_quiet_rel_db": d.get("s1_quiet_rel_db"),
        "s1_quiet_window_sec": float(d.get("s1_quiet_window_sec", 0.25)),
    }


def _maybe_build_s1_cache(
    s1_cache_dir: pathlib.Path | None,
    payload: collections.abc.Mapping[str, Any],
    *,
    data_root: pathlib.Path | None,
    onset_fingerprint: str = "",
    allow_outer_promotion_gate: bool = False,
) -> tuple[stage1_cache.E2eStage1Cache | None, bool]:
    """Construct an :class:`stage1_cache.E2eStage1Cache` if directory exists."""
    if s1_cache_dir is None:
        return None, False
    ood_firewall.assert_inner_search_allowed(
        s1_cache_dir,
        allow_outer_promotion_gate=allow_outer_promotion_gate,
        context="s1_cache_dir",
    )
    if not s1_cache_dir.is_dir():
        return None, False
    dec, meta = payload.get("decoding") or {}, payload.get("metadata") or {}
    s1_kw, fp = _s1_decode_kwargs(dec), onset_fingerprint
    if not fp and meta.get("onset_model_paths"):
        ctx = (
            contextlib.chdir(data_root)
            if (data_root is not None and data_root.is_dir())
            else contextlib.nullcontext()
        )
        with ctx:
            fp = eval_cli_helpers.compute_onset_fingerprint(
                onset_paths=list(meta.get("onset_model_paths") or []),
                onset_weights=list(meta.get("onset_weights") or []),
                onset_hold_weights=meta.get("onset_hold_weights"),
                onset_jump_weights=meta.get("onset_jump_weights"),
                beat_tracker=str(dec.get("beat_tracker", "auto")),
                snap_beats=bool(dec.get("snap_beats", True)),
                **s1_kw,
            )
    return stage1_cache.E2eStage1Cache(
        s1_cache_dir, onset_fingerprint=fp, **s1_kw
    ), True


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


def _group_gt_rates(
    group: types.E2eSongGroup,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(weighted_td, gt_hold_rate, gt_jump_rate)`` for a song group."""
    tot_steps = tot_holds = tot_jumps = 0
    w_td = 0.0
    for ch in group.charts:
        codes = np.asarray(ch.gt_arrow_codes, dtype=np.int64)
        n = int(codes.size)
        if n <= 0:
            continue
        tot_steps += n
        w_td += float(ch.target_density) * float(n)
        tot_holds += int(np.sum(selection_constants.IS_HOLD_START_CLASS[codes]))
        tot_jumps += int(np.sum(selection_constants.IS_JUMP_CLASS[codes]))
    if tot_steps <= 0:
        return None, None, None
    return (
        float(w_td / tot_steps),
        float(tot_holds / tot_steps),
        float(tot_jumps / tot_steps),
    )


def _lookup_s1_timing(
    cache: stage1_cache.E2eStage1Cache,
    group: types.E2eSongGroup,
    grid: Any,
    *,
    beat_mode: str,
    cache_stats: dict[str, Any],
) -> tuple[float | None, float | None]:
    """Query cached Stage-1 onsets for ``group`` and summarize timing shift."""
    dt_meds, dt_p90s = [], []
    for ch in group.charts:
        td = stage_helpers.resolve_grid_target_density(
            ch.target_density, oracle_grid=group.oracle_grid, active_grid=grid
        )
        onsets = cache.load_onsets(
            song_key=group.song_key,
            difficulty=ch.difficulty,
            meter=ch.meter,
            target_density=td,
            beat_mode=beat_mode,
            beat_times=grid.beat_times,
        )
        if onsets is None:
            cache_stats["onset_misses"] += 1
            continue
        cache_stats["onset_hits"] += 1
        pred = np.asarray(onsets, dtype=np.float64)
        gt = np.asarray(ch.gt_times_sec, dtype=np.float64)
        if pred.size and gt.size:
            idx = np.searchsorted(gt, pred)
            d_hi = pred - gt[np.clip(idx, 0, gt.size - 1)]
            d_lo = pred - gt[np.clip(idx - 1, 0, gt.size - 1)]
            s_ms = np.where(np.abs(d_lo) < np.abs(d_hi), d_lo, d_hi) * 1000.0
            dt_meds.append(float(np.median(s_ms)))
            dt_p90s.append(float(np.percentile(np.abs(s_ms), 90)))
    if not dt_meds:
        return None, None
    return float(np.median(dt_meds)), float(np.max(dt_p90s))


def _extract_mode_records(
    payload: collections.abc.Mapping[str, Any],
    *,
    eval_path: pathlib.Path,
    mode: str | None,
    song_groups: dict[str, types.E2eSongGroup],
    cache: stage1_cache.E2eStage1Cache | None,
    cache_stats: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Extract enriched forensic records from one validated eval JSON payload."""
    modes = payload.get("modes") or {}
    if not isinstance(modes, collections.abc.Mapping) or not modes:
        raise ValueError(f"No modes found in eval report {eval_path}")
    chosen_mode = mode if (mode and mode in modes) else next(iter(modes))
    md, dec = modes[chosen_mode], payload.get("decoding") or {}
    bt, snap = str(dec.get("beat_tracker", "auto")), bool(dec.get("snap_beats", True))
    run_name = str(payload.get("run_name") or eval_path.stem)
    per_chart = md.get("per_chart") or md.get("charts")
    raw_items = (
        [
            (
                str(
                    x.get("chart_key")
                    or f"{x.get('song_key', i)}:{x.get('difficulty', 'unknown')}"
                ),
                x,
                True,
            )
            for i, x in enumerate(per_chart)
            if isinstance(x, dict)
        ]
        if isinstance(per_chart, list) and per_chart
        else [
            (str(k), dict(v), False)
            for k, v in (md.get("per_song") or {}).items()
            if isinstance(v, collections.abc.Mapping)
        ]
    )
    records: list[dict[str, Any]] = []
    for item_key, stats, is_chart in raw_items:
        skey = str(stats.get("song_key") or item_key.split(":", 1)[0])
        group = song_groups.get(skey)
        bpm = _pos_float(stats.get("bpm")) or (group.gt_bpm if group else None)
        grid = None
        if cache is not None:
            for bt_cand in (bt, "auto", "beat_this"):
                grid = cache.load_grid(
                    song_key=skey,
                    beat_mode=chosen_mode,
                    beat_tracker=bt_cand,
                    snap_beats=snap,
                )
                if grid is not None:
                    cache_stats["grid_hits"] += 1
                    bpm = bpm or _pos_float(grid.bpm)
                    break
        g_td, g_hold, g_jump = _group_gt_rates(group) if group else (None, None, None)
        eff_td = _pos_float(stats.get("eff_td")) or g_td
        if grid is not None and group is not None and eff_td is not None:
            eff_td = stage_helpers.resolve_grid_target_density(
                eff_td, oracle_grid=group.oracle_grid, active_grid=grid
            )
        med_dt, p90_dt = (
            _lookup_s1_timing(
                cache, group, grid, beat_mode=chosen_mode, cache_stats=cache_stats
            )
            if (cache is not None and grid is not None and group is not None)
            else (None, None)
        )
        diffs = sorted({ch.difficulty for ch in group.charts}) if group else []
        diff = (
            str(stats.get("difficulty", "unknown")).lower()
            if (is_chart or stats.get("difficulty"))
            else ((diffs[0] if len(diffs) == 1 else "multi") if diffs else "unknown")
        )
        rec: dict[str, Any] = {
            "item_key": item_key,
            "song_key": skey,
            "run_name": run_name,
            "mode": chosen_mode,
            "n_charts": max(1, int(stats.get("n_charts", 1))),
            "e2e_score": float(stats.get("e2e_score", 0.0)),
            "ev_f1_20ms": float(stats.get("ev_f1_20ms", 0.0)),
            "ev_f1_50ms": float(stats.get("ev_f1_50ms", stats.get("ev_f1_20ms", 0.0))),
            "density_ratio": float(stats.get("density_ratio", 1.0)),
            "matched_note_kind_acc": float(stats.get("matched_note_kind_acc", 0.0)),
            "matched_hold_f1": stats.get("matched_hold_f1"),
            "matched_jump_f1": stats.get("matched_jump_f1"),
            "fast_jack_rate": float(stats.get("fast_jack_rate", 0.0)),
            "doublestep_rate": float(stats.get("doublestep_rate", 0.0)),
            "n_violations": int(stats.get("n_violations", 0)),
            "style_match": float(stats.get("style_match", 1.0)),
            "bpm": bpm,
            "bpm_regime": bpm_regime_label(bpm),
            "eff_td": eff_td,
            "eff_td_bin": eff_td_bin_label(eff_td),
            "difficulty": diff,
            "s1_median_dt_ms": med_dt,
            "s1_p90_abs_dt_ms": p90_dt,
            "gt_hold_rate": g_hold,
            "gt_jump_rate": g_jump,
        }
        rec["deficit_type"] = classify_deficit_type(rec)
        records.append(rec)
    return chosen_mode, records, dict(md.get("by_difficulty") or {})


def _build_clusters(
    worst: list[dict[str, Any]], *, total_w: float, med_s: float, ceil_s: float
) -> list[dict[str, Any]]:
    """Cluster bottom-``K`` records by structural slice with exact ``+bps`` headroom."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in worst:
        for axis in ("eff_td_bin", "bpm_regime", "difficulty", "deficit_type"):
            buckets[(axis, str(rec[axis]))].append(rec)
    denom, clusters = max(1.0, total_w), []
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
    pooled = {}
    for diff_k, entries in merged.items():
        n_tot = sum(int(e.get("n_charts", 0)) for e in entries)
        if n_tot <= 0:
            continue
        w = np.asarray([float(e.get("n_charts", 0)) for e in entries], dtype=np.float64)
        pooled[diff_k] = {
            "n_charts": n_tot,
            "ev_f1_20ms": _weighted_mean(entries, "ev_f1_20ms", w),
            "density_ratio": _weighted_mean(entries, "density_ratio", w),
            "matched_note_kind_acc": _weighted_mean(
                entries, "matched_note_kind_acc", w
            ),
            "fast_jack_rate": _weighted_mean(entries, "fast_jack_rate", w),
        }
    total_ch = sum(int(v["n_charts"]) for v in pooled.values())
    if not pooled or total_ch <= 0:
        return []
    ev_c = max(float(v["ev_f1_20ms"]) for v in pooled.values())
    k_c = max(float(v["matched_note_kind_acc"]) for v in pooled.values())
    out = [
        {
            "difficulty": d,
            **st,
            "ev_f1_20ms_headroom_to_best_diff_bps": 1e4
            * float(st["n_charts"])
            * max(0.0, ev_c - float(st["ev_f1_20ms"]))
            / float(total_ch),
            "kind_acc_headroom_to_best_diff_bps": 1e4
            * float(st["n_charts"])
            * max(0.0, k_c - float(st["matched_note_kind_acc"]))
            / float(total_ch),
        }
        for d, st in pooled.items()
    ]
    return sorted(out, key=lambda r: -float(r["ev_f1_20ms_headroom_to_best_diff_bps"]))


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
    all_recs, sources = [], []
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
        root = pathlib.Path(data_root) if data_root else _infer_data_root(path)
        meta = payload.get("metadata") or {}
        groups = _load_song_groups(
            meta, data_root=root, allow_outer_promotion_gate=allow_outer_promotion_gate
        )
        cache, enabled = _maybe_build_s1_cache(
            cache_p,
            payload,
            data_root=root,
            onset_fingerprint=onset_fingerprint,
            allow_outer_promotion_gate=allow_outer_promotion_gate,
        )
        c_stats["enabled"] = bool(c_stats["enabled"] or enabled)
        chosen_mode, recs, by_diff = _extract_mode_records(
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
                "mode": chosen_mode,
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
    med_s, ceil_s = (
        _weighted_quantile(s, w, 0.50),
        _weighted_quantile(s, w, float(ceiling_quantile)),
    )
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
    """Format a concise Markdown summary table of ranked ``+bps`` headroom clusters."""
    sm, sc = report["corpus_summary"], report["s1_cache"]
    lines = [
        "# ID Forensic Ceiling Report",
        "",
        (
            f"- Records: `{sm['n_records']}` (`{sm['total_charts']}` charts) | "
            f"Bottom-K: `{report['bottom_k']}` | Mean E2E: `{sm['mean_e2e_score']:.4f}` | "
            f"Median: `{sm['median_e2e_score']:.4f}` | "
            f"p{int(round(sm['ceiling_quantile'] * 100))}: `{sm['ceiling_e2e_score']:.4f}`"
        ),
        (
            f"- S1 cache: enabled=`{sc['enabled']}` grid_hits=`{sc['grid_hits']}` "
            f"onset_hits=`{sc['onset_hits']}`"
        ),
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
        lines.extend(
            [
                "",
                "## Difficulty Slices (`by_difficulty`)",
                "",
                "| Difficulty | Charts | EV20 | Dens | KindAcc | FastJack | EV20 +bps→Best | Kind +bps→Best |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in diff_slices:
            lines.append(
                f"| `{row['difficulty']}` | {row['n_charts']} | {row['ev_f1_20ms']:.3f} "
                f"| {row['density_ratio']:.3f} | {row['matched_note_kind_acc']:.3f} "
                f"| {row['fast_jack_rate']:.3f} "
                f"| +{row['ev_f1_20ms_headroom_to_best_diff_bps']:.1f} "
                f"| +{row['kind_acc_headroom_to_best_diff_bps']:.1f} |"
            )
    return "\n".join(lines) + "\n"


def write_forensic_outputs(
    report: collections.abc.Mapping[str, Any],
    *,
    json_out: str | pathlib.Path = DEFAULT_JSON_OUT,
    md_out: str | pathlib.Path = DEFAULT_MD_OUT,
    top_n: int = 10,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write forensic JSON and Markdown reports to disk."""
    jp, mp = pathlib.Path(json_out), pathlib.Path(md_out)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    mp.write_text(format_forensic_markdown(report, top_n=top_n), encoding="utf-8")
    return jp, mp
