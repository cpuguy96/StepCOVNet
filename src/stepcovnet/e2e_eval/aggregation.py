"""Pooled metric aggregation across seeds, songs, difficulties, and bundles."""

from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np

from stepcovnet.core import peak_pick
from stepcovnet.e2e_eval import scoring
from stepcovnet.musicality import metrics as musicality_metrics
from stepcovnet.stage2 import constants as selection_constants


def aggregate_subset_stats(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute core pooled metrics for a subset of chart records."""
    tp20 = sum(int(r["tp_20ms"]) for r in records)
    fp20 = sum(int(r["fp_20ms"]) for r in records)
    fn20 = sum(int(r["fn_20ms"]) for r in records)
    c20 = peak_pick.OnsetMatchCounts(tp20, fp20, fn20)
    tp50 = sum(int(r["tp_50ms"]) for r in records)
    fp50 = sum(int(r["fp_50ms"]) for r in records)
    fn50 = sum(int(r["fn_50ms"]) for r in records)
    c50 = peak_pick.OnsetMatchCounts(tp50, fp50, fn50)
    n_pred = sum(int(r["n_pred_steps"]) for r in records)
    n_gt = sum(int(r["n_gt_steps"]) for r in records)
    n_matched = sum(int(r["n_matched_20ms"]) for r in records)
    kind_ok = sum(int(r["matched_note_kind_correct"]) for r in records)
    return {
        "n_charts": len(records),
        "ev_f1_20ms": float(c20.f_score),
        "ev_f1_50ms": float(c50.f_score),
        "density_ratio": float(n_pred / n_gt) if n_gt > 0 else 0.0,
        "matched_note_kind_acc": float(kind_ok / n_matched) if n_matched > 0 else 0.0,
        "n_violations": sum(int(r["n_violations"]) for r in records),
        "doublestep_rate": float(
            np.mean([float(r["doublestep_rate"]) for r in records])
        )
        if records
        else 0.0,
        "fast_jack_rate": float(np.mean([float(r["fast_jack_rate"]) for r in records]))
        if records
        else 0.0,
        "sm_tick_collisions": sum(int(r.get("sm_tick_collisions", 0)) for r in records),
    }


def _finite_percentile_and_median(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if not bool(np.any(np.isfinite(arr))):
        return 0.0, 0.0
    finite = arr[np.isfinite(arr)]
    return float(np.nanpercentile(finite, 10)), float(np.nanmedian(finite))


def _mean_rate(records: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(r.get(key, 0.0)) for r in records])) if records else 0.0


def _mean_optional_metric(records: list[dict[str, Any]], key: str) -> float | None:
    """Return mean of finite non-None values for ``key``, or ``None`` if absent.

    Args:
        records: List of per-chart scoring dictionaries.
        key: Metric field name to average.

    Returns:
        Mean float across finite non-None values, or ``None``.
    """
    vals: list[float] = []
    for rec in records:
        raw = rec.get(key)
        if raw is None:
            continue
        fval = float(raw)
        if math.isfinite(fval):
            vals.append(fval)
    return float(np.mean(vals)) if vals else None


def build_subset_score_payload(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Aggregate subset stats plus distribution/ergonomic payload for scoring."""
    stats = aggregate_subset_stats(records)
    p_arr = np.sum([x["pred_arrow_hist"] for x in records], axis=0)
    g_arr = np.sum([x["gt_arrow_hist"] for x in records], axis=0)
    p_k = np.sum([x["pred_kind_hist"] for x in records], axis=0)
    g_k = np.sum([x["gt_kind_hist"] for x in records], axis=0)
    arrow_jsd = scoring.jsd_similarity_from_counts(p_arr, g_arr)
    kind_jsd = scoring.jsd_similarity_from_counts(p_k, g_k)
    payload = {
        **stats,
        "arrow_dist_match": arrow_jsd,
        "note_kind_dist_match": kind_jsd,
        "hold_start_rate": _mean_rate(records, "hold_start_rate"),
        "gt_hold_start_rate": _mean_rate(records, "gt_hold_start_rate"),
        "jump_rate": _mean_rate(records, "jump_rate"),
        "gt_jump_rate": _mean_rate(records, "gt_jump_rate"),
        "crossover_rate": _mean_rate(records, "crossover_rate"),
        "gt_crossover_rate": _mean_rate(records, "gt_crossover_rate"),
        "jack_rate": _mean_rate(records, "jack_rate"),
        "gt_jack_rate": _mean_rate(records, "gt_jack_rate"),
        "gt_doublestep_rate": _mean_rate(records, "gt_doublestep_rate"),
        "gt_fast_jack_rate": _mean_rate(records, "gt_fast_jack_rate"),
        "panel_entropy": _mean_rate(records, "panel_entropy"),
        "gt_panel_entropy": _mean_rate(records, "gt_panel_entropy"),
    }
    return stats, payload, arrow_jsd


def aggregate_mode_results(
    chart_records: list[dict[str, Any]],
    *,
    song_chart_counts: dict[str, list[tuple[int, float, int]]],
    elapsed_sec: float,
    n_songs: int,
    seeds: tuple[int, ...] = (42,),
) -> dict[str, Any]:
    """Pool chart-level records into mode summary plus song, difficulty, and bundle slices."""
    n_charts = len(chart_records)
    tp20 = sum(int(r["tp_20ms"]) for r in chart_records)
    fp20 = sum(int(r["fp_20ms"]) for r in chart_records)
    fn20 = sum(int(r["fn_20ms"]) for r in chart_records)
    c20 = peak_pick.OnsetMatchCounts(tp20, fp20, fn20)

    tp50 = sum(int(r["tp_50ms"]) for r in chart_records)
    fp50 = sum(int(r["fp_50ms"]) for r in chart_records)
    fn50 = sum(int(r["fn_50ms"]) for r in chart_records)
    c50 = peak_pick.OnsetMatchCounts(tp50, fp50, fn50)

    total_pred = sum(int(r["n_pred_steps"]) for r in chart_records)
    total_gt = sum(int(r["n_gt_steps"]) for r in chart_records)
    density_ratio = float(total_pred / total_gt) if total_gt > 0 else 0.0

    total_matched = sum(int(r["n_matched_20ms"]) for r in chart_records)
    matched_kind_ok = sum(int(r["matched_note_kind_correct"]) for r in chart_records)
    matched_exact_ok = sum(int(r["matched_exact_arrow_correct"]) for r in chart_records)
    matched_k4_ok = sum(int(r["matched_k4_arrow_correct"]) for r in chart_records)
    hold_tp = sum(int(r["matched_hold_tp"]) for r in chart_records)
    hold_fp = sum(int(r["matched_hold_fp"]) for r in chart_records)
    hold_fn = sum(int(r["matched_hold_fn"]) for r in chart_records)
    jump_tp = sum(int(r["matched_jump_tp"]) for r in chart_records)
    jump_fp = sum(int(r["matched_jump_fp"]) for r in chart_records)
    jump_fn = sum(int(r["matched_jump_fn"]) for r in chart_records)

    pred_arrow_hist = np.zeros((selection_constants.N_ARROW_CLASSES,), dtype=np.float64)
    gt_arrow_hist = np.zeros((selection_constants.N_ARROW_CLASSES,), dtype=np.float64)
    pred_kind_hist = np.zeros((selection_constants.N_NOTE_KINDS,), dtype=np.float64)
    gt_kind_hist = np.zeros((selection_constants.N_NOTE_KINDS,), dtype=np.float64)
    for r in chart_records:
        pred_arrow_hist += r["pred_arrow_hist"]
        gt_arrow_hist += r["gt_arrow_hist"]
        pred_kind_hist += r["pred_kind_hist"]
        gt_kind_hist += r["gt_kind_hist"]

    mono = scoring.compute_pack_monotonicity(song_chart_counts)
    summary: dict[str, Any] = {
        "n_songs": int(n_songs),
        "n_charts": int(n_charts),
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "n_pred_steps": int(total_pred),
        "n_gt_steps": int(total_gt),
        "density_ratio": float(density_ratio),
        "ev_prec_20ms": float(c20.precision),
        "ev_rec_20ms": float(c20.recall),
        "ev_f1_20ms": float(c20.f_score),
        "ev_prec_50ms": float(c50.precision),
        "ev_rec_50ms": float(c50.recall),
        "ev_f1_50ms": float(c50.f_score),
        "n_matched_20ms": int(total_matched),
        "matched_note_kind_acc": (
            float(matched_kind_ok / total_matched) if total_matched > 0 else 0.0
        ),
        "matched_exact_arrow_acc": (
            float(matched_exact_ok / total_matched) if total_matched > 0 else 0.0
        ),
        "matched_k4_arrow_acc": (
            float(matched_k4_ok / total_matched) if total_matched > 0 else 0.0
        ),
        "matched_hold_f1": scoring.binary_f1(hold_tp, hold_fp, hold_fn),
        "matched_jump_f1": scoring.binary_f1(jump_tp, jump_fp, jump_fn),
        "arrow_dist_match": scoring.jsd_similarity_from_counts(
            pred_arrow_hist, gt_arrow_hist
        ),
        "note_kind_dist_match": scoring.jsd_similarity_from_counts(
            pred_kind_hist, gt_kind_hist
        ),
        "n_violations": sum(int(r["n_violations"]) for r in chart_records),
        "hold_start_rate": _mean_rate(chart_records, "hold_start_rate"),
        "gt_hold_start_rate": _mean_rate(chart_records, "gt_hold_start_rate"),
        "jump_rate": _mean_rate(chart_records, "jump_rate"),
        "gt_jump_rate": _mean_rate(chart_records, "gt_jump_rate"),
        "doublestep_rate": _mean_rate(chart_records, "doublestep_rate"),
        "gt_doublestep_rate": _mean_rate(chart_records, "gt_doublestep_rate"),
        "crossover_rate": _mean_rate(chart_records, "crossover_rate"),
        "gt_crossover_rate": _mean_rate(chart_records, "gt_crossover_rate"),
        "jack_rate": _mean_rate(chart_records, "jack_rate"),
        "gt_jack_rate": _mean_rate(chart_records, "gt_jack_rate"),
        "fast_jack_rate": _mean_rate(chart_records, "fast_jack_rate"),
        "gt_fast_jack_rate": _mean_rate(chart_records, "gt_fast_jack_rate"),
        "candle_rate": _mean_rate(chart_records, "candle_rate"),
        "gt_candle_rate": _mean_rate(chart_records, "gt_candle_rate"),
        "extreme_twist_rate": _mean_rate(chart_records, "extreme_twist_rate"),
        "gt_extreme_twist_rate": _mean_rate(chart_records, "gt_extreme_twist_rate"),
        "footswitch_rate": _mean_rate(chart_records, "footswitch_rate"),
        "gt_footswitch_rate": _mean_rate(chart_records, "gt_footswitch_rate"),
        "fourgram_uniqueness": _mean_rate(chart_records, "fourgram_uniqueness"),
        "gt_fourgram_uniqueness": _mean_rate(chart_records, "gt_fourgram_uniqueness"),
        **{
            field: _mean_optional_metric(chart_records, field)
            for field in musicality_metrics.MUSICALITY_METRIC_FIELDS
        },
        **{
            f"gt_{field}": _mean_optional_metric(chart_records, f"gt_{field}")
            for field in musicality_metrics.MUSICALITY_METRIC_FIELDS
        },
        "two_panel_trill_rate": _mean_rate(chart_records, "two_panel_trill_rate"),
        "gt_two_panel_trill_rate": _mean_rate(chart_records, "gt_two_panel_trill_rate"),
        "max_two_panel_trill_rate": (
            max(float(r.get("two_panel_trill_rate", 0.0)) for r in chart_records)
            if chart_records
            else 0.0
        ),
        "n_charted_intro_charts": sum(
            1 for r in chart_records if bool(r.get("has_charted_intro", False))
        ),
        "intro_ev_f1_20ms": float(
            peak_pick.OnsetMatchCounts(
                sum(
                    int(r.get("intro_tp_20ms", 0))
                    for r in chart_records
                    if bool(r.get("has_charted_intro", False))
                ),
                sum(
                    int(r.get("intro_fp_20ms", 0))
                    for r in chart_records
                    if bool(r.get("has_charted_intro", False))
                ),
                sum(
                    int(r.get("intro_fn_20ms", 0))
                    for r in chart_records
                    if bool(r.get("has_charted_intro", False))
                ),
            ).f_score
        ),
        "spin_count": sum(int(r.get("spin_count", 0)) for r in chart_records),
        "gt_spin_count": sum(int(r.get("gt_spin_count", 0)) for r in chart_records),
        "panel_entropy": _mean_rate(chart_records, "panel_entropy"),
        "gt_panel_entropy": _mean_rate(chart_records, "gt_panel_entropy"),
        "max_same_panel_streak": (
            max(int(r["max_same_panel_streak"]) for r in chart_records)
            if chart_records
            else 0
        ),
        "gt_max_same_panel_streak": (
            max(int(r["gt_max_same_panel_streak"]) for r in chart_records)
            if chart_records
            else 0
        ),
        "sm_tick_collisions": sum(
            int(r.get("sm_tick_collisions", 0)) for r in chart_records
        ),
        "sm_quant_mae_ms": _mean_rate(chart_records, "sm_quant_mae_ms"),
        "n_monotonicity_pairs": int(mono["n_pairs"]),
        "n_monotonic_pairs": int(mono["n_monotonic"]),
        "pack_monotonicity_rate": float(mono["pack_monotonicity_rate"]),
        "elapsed_sec": float(elapsed_sec),
        "sec_per_song": float(elapsed_sec / max(1, n_songs)),
        "sec_per_chart": float(elapsed_sec / max(1, n_charts)),
    }
    summary.update(scoring.compute_e2e_score(summary))

    if len(seeds) > 1:
        by_seed: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in chart_records:
            by_seed[int(r.get("seed_value", seeds[0]))].append(r)
        seed_scores: list[float] = []
        for s_val in seeds:
            s_recs = by_seed.get(int(s_val), [])
            if not s_recs:
                continue
            _s_stats, s_payload, _ = build_subset_score_payload(s_recs)
            seed_scores.append(float(scoring.compute_e2e_score(s_payload)["e2e_score"]))
        summary["e2e_score_std"] = float(np.std(seed_scores)) if seed_scores else 0.0
    else:
        summary["e2e_score_std"] = 0.0

    by_song: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_diff: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_bundle: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    bundle_songs: dict[str, set[str]] = collections.defaultdict(set)
    for r in chart_records:
        s_key = str(r["song_key"])
        by_song[s_key].append(r)
        by_diff[str(r["difficulty"])].append(r)
        bundle_name = s_key.split("/", 1)[0]
        by_bundle[bundle_name].append(r)
        bundle_songs[bundle_name].add(s_key)

    per_song: dict[str, dict[str, Any]] = {}
    song_rows: list[dict[str, Any]] = []
    song_jump_rates: list[float] = []
    for song_key in sorted(by_song):
        items = by_song[song_key]
        stats, payload, s_arrow_jsd = build_subset_score_payload(items)
        s_score_dict = scoring.compute_e2e_score(payload)
        item_jumps = [float(r.get("jump_rate", 0.0)) for r in items]
        song_jump_rates.append(float(payload["jump_rate"]))
        item_p10, item_med = _finite_percentile_and_median(item_jumps)
        song_entry = {
            **stats,
            "arrow_dist_match": s_arrow_jsd,
            "style_match": float(s_score_dict["style_match"]),
            "e2e_score": float(s_score_dict["e2e_score"]),
            "jump_rate_p10": item_p10,
            "jump_rate_median": item_med,
        }
        per_song[song_key] = song_entry
        song_rows.append({"song_key": song_key, **song_entry})

    p10_all, med_all = _finite_percentile_and_median(song_jump_rates)
    summary["jump_rate_p10"] = p10_all
    summary["jump_rate_median"] = med_all

    song_rows.sort(
        key=lambda row: (
            row["ev_f1_20ms"],
            row["matched_note_kind_acc"],
            row["song_key"],
        )
    )
    summary["per_song"] = per_song
    summary["worst_songs"] = song_rows[:5]
    summary["by_difficulty"] = {
        diff: aggregate_subset_stats(items) for diff, items in sorted(by_diff.items())
    }
    summary["by_bundle"] = {
        bnd: {"n_songs": len(bundle_songs[bnd]), **aggregate_subset_stats(items)}
        for bnd, items in sorted(by_bundle.items())
    }
    by_gt_hs_slice: dict[str, dict[str, Any]] = {}
    for slice_name, slice_recs in (
        (
            "hi_hs_12",
            [
                r
                for r in chart_records
                if float(r.get("gt_hold_start_rate", 0.0)) >= 0.12
            ],
        ),
        (
            "lo_hs_12",
            [
                r
                for r in chart_records
                if float(r.get("gt_hold_start_rate", 0.0)) < 0.12
            ],
        ),
    ):
        if not slice_recs:
            continue
        s_stats, s_payload, s_arrow_jsd = build_subset_score_payload(slice_recs)
        s_score = scoring.compute_e2e_score(s_payload)
        s_htp = sum(int(r.get("matched_hold_tp", 0)) for r in slice_recs)
        s_hfp = sum(int(r.get("matched_hold_fp", 0)) for r in slice_recs)
        s_hfn = sum(int(r.get("matched_hold_fn", 0)) for r in slice_recs)
        s_jtp = sum(int(r.get("matched_jump_tp", 0)) for r in slice_recs)
        s_jfp = sum(int(r.get("matched_jump_fp", 0)) for r in slice_recs)
        s_jfn = sum(int(r.get("matched_jump_fn", 0)) for r in slice_recs)
        by_gt_hs_slice[slice_name] = {
            **s_stats,
            "matched_hold_f1": scoring.binary_f1(s_htp, s_hfp, s_hfn),
            "matched_jump_f1": scoring.binary_f1(s_jtp, s_jfp, s_jfn),
            "hold_start_rate": float(s_payload["hold_start_rate"]),
            "gt_hold_start_rate": float(s_payload["gt_hold_start_rate"]),
            "jump_rate": float(s_payload["jump_rate"]),
            "gt_jump_rate": float(s_payload["gt_jump_rate"]),
            "arrow_dist_match": float(s_arrow_jsd),
            "note_kind_dist_match": float(s_payload["note_kind_dist_match"]),
            "style_match": float(s_score["style_match"]),
            "e2e_score": float(s_score["e2e_score"]),
        }
    summary["by_gt_hs_slice"] = by_gt_hs_slice
    return summary


__all__ = [
    "aggregate_mode_results",
    "aggregate_subset_stats",
    "build_subset_score_payload",
]
