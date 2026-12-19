"""I/O, cache lookup, and structural slicing helpers for ID forensic mining."""

from __future__ import annotations

import collections.abc
import hashlib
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
    "bpm_regime_label",
    "classify_deficit_type",
    "compute_onset_fingerprint_at_root",
    "eff_td_bin_label",
    "extract_mode_records",
    "infer_data_root",
    "load_song_groups",
    "maybe_build_s1_cache",
]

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
    """Bucket effective target density (steps/beat) into structural bins.

    Args:
        eff_td: Effective steps-per-beat density, or ``None`` when unavailable.
    """
    if eff_td is None or not math.isfinite(eff_td) or eff_td < 0.0:
        return "unknown"
    return next((lbl for lo, hi, lbl in EFF_TD_BINS if lo <= eff_td < hi), ">=2.80")


def bpm_regime_label(bpm: float | None) -> str:
    """Bucket song tempo (BPM) into coarse rhythmic regimes.

    Args:
        bpm: Primary or grid tempo in BPM, or ``None`` when unavailable.
    """
    if bpm is None or not math.isfinite(bpm) or bpm <= 0.0:
        return "unknown"
    return next((lbl for hi, lbl in _BPM_BINS if bpm < hi), ">=185")


def classify_deficit_type(record: collections.abc.Mapping[str, Any]) -> str:
    """Assign a primary structural failure mode to one song/chart record.

    Args:
        record: Normalized forensic record dictionary.
    """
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


def infer_data_root(eval_path: pathlib.Path) -> pathlib.Path | None:
    """Locate a repository root containing ``data/`` from ``eval_path`` or cwd.

    Args:
        eval_path: Evaluation report path to walk upward from.
    """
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


def load_song_groups(
    meta: collections.abc.Mapping[str, Any],
    *,
    data_root: pathlib.Path | None,
    allow_outer_promotion_gate: bool,
) -> dict[str, types.E2eSongGroup]:
    """Load ID :class:`types.E2eSongGroup` metadata via dataset loader.

    Args:
        meta: Report ``metadata`` dictionary referencing training indices.
        data_root: Repository/data root resolving relative index paths.
        allow_outer_promotion_gate: Passed straight through to ``ood_firewall``.
    """
    raw_paths = meta.get("training_index_paths") or []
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
    raw_split = str(meta.get("split") or "val").strip().lower()
    split: Literal["train", "val"] = "train" if raw_split == "train" else "val"
    groups = dataset.load_e2e_song_groups(
        training_index_paths=resolved,
        split=split,
        exclude_normalized_ids=meta.get("exclude_normalized_ids") or None,
        exclude_bundles=meta.get("exclude_bundles") or None,
        exclude_difficulties=meta.get("exclude_difficulties") or None,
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


def _resolve_onset_paths_and_struct_bar(
    onset_paths: collections.abc.Sequence[str],
    data_root: pathlib.Path | None,
) -> tuple[list[str], list[bool]]:
    """Stat relative onset paths under ``data_root`` and check ``use_struct_bar`` once."""
    resolved: list[str] = []
    struct_bar_flags: list[bool] = []
    for raw in onset_paths:
        rel_p = pathlib.Path(raw)
        stat_p = (
            rel_p if (rel_p.is_absolute() or data_root is None) else data_root / rel_p
        )
        tag = (
            f"{stat_p.stat().st_mtime_ns}:{stat_p.stat().st_size}"
            if stat_p.is_file()
            else "missing"
        )
        resolved.append(f"{rel_p.as_posix()}@{tag}")
        struct_bar_flags.append(eval_cli_helpers._checkpoint_uses_struct_bar(stat_p))
    return resolved, struct_bar_flags


def _compute_onset_fp_and_struct_bar(
    *,
    meta: collections.abc.Mapping[str, Any],
    dec: collections.abc.Mapping[str, Any],
    data_root: pathlib.Path | None,
) -> tuple[str, bool]:
    """Return ``(onset_fingerprint, any_use_struct_bar)`` without double-loading checkpoints."""
    s1_kw = _s1_decode_kwargs(dec)
    onset_paths = list(meta.get("onset_model_paths") or [])
    onset_weights = list(meta.get("onset_weights") or [])
    beat_tracker = str(dec.get("beat_tracker", "auto"))
    snap_beats = bool(dec.get("snap_beats", True))
    if data_root is None or data_root.resolve() == pathlib.Path.cwd().resolve():
        struct_bar_flags = [
            eval_cli_helpers._checkpoint_uses_struct_bar(p) for p in onset_paths
        ]
        fp = eval_cli_helpers.compute_onset_fingerprint(
            onset_paths=onset_paths,
            onset_weights=onset_weights,
            onset_hold_weights=meta.get("onset_hold_weights"),
            onset_jump_weights=meta.get("onset_jump_weights"),
            beat_tracker=beat_tracker,
            snap_beats=snap_beats,
            struct_bar_flags=struct_bar_flags,
            **s1_kw,
        )
        return fp, any(struct_bar_flags)
    resolved, struct_bar_flags = _resolve_onset_paths_and_struct_bar(
        onset_paths, data_root
    )
    fp_payload: dict[str, Any] = {
        "onset_paths": resolved,
        "onset_weights": [float(w) for w in onset_weights],
        "threshold": float(s1_kw["threshold"]),
        "beat_tracker": beat_tracker,
        "snap_beats": snap_beats,
    }
    if any(struct_bar_flags):
        fp_payload["struct_bar_models"] = struct_bar_flags
    for key in ("onset_hold_weights", "onset_jump_weights"):
        if meta.get(key):
            fp_payload[key] = [float(w) for w in meta[key]]
    for key in (
        "subslot_offset_scale",
        "s1_beat_vocab_blend_weight",
        "s1_beat_hmm_alpha",
        "s1_beat_card_weight",
        "s1_gap4_nms_prob_cap",
    ):
        val = float(s1_kw[key])
        if val != 0.0:
            fp_payload[key] = val
    if bool(s1_kw["s1_bar_phase_tta"]):
        fp_payload["s1_bar_phase_tta"] = True
    if float(s1_kw["s1_density_clamp_band"]) != 0.0:
        fp_payload["s1_density_clamp_band"] = float(s1_kw["s1_density_clamp_band"])
        fp_payload["s1_density_clamp_max_shift"] = float(
            s1_kw["s1_density_clamp_max_shift"]
        )
    if s1_kw["s1_quiet_rel_db"] is not None:
        fp_payload["s1_quiet_rel_db"] = float(s1_kw["s1_quiet_rel_db"])
        fp_payload["s1_quiet_window_sec"] = float(s1_kw["s1_quiet_window_sec"])
    fp = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return fp, any(struct_bar_flags)


def compute_onset_fingerprint_at_root(
    *,
    meta: collections.abc.Mapping[str, Any],
    dec: collections.abc.Mapping[str, Any],
    data_root: pathlib.Path | None,
) -> str:
    """Compute a thread-safe Stage-1 onset fingerprint resolved at ``data_root``.

    Matches :func:`stepcovnet.e2e_eval.eval_cli_helpers.compute_onset_fingerprint`
    bit-for-bit without mutating the process working directory.

    Args:
        meta: Eval report ``metadata`` mapping with onset model paths/weights.
        dec: Eval report ``decoding`` mapping with Stage-1 decoding parameters.
        data_root: Optional root directory used to ``stat()`` relative paths.
    """
    fp, _uses_sb = _compute_onset_fp_and_struct_bar(
        meta=meta, dec=dec, data_root=data_root
    )
    return fp


def maybe_build_s1_cache(
    s1_cache_dir: pathlib.Path | None,
    payload: collections.abc.Mapping[str, Any],
    *,
    data_root: pathlib.Path | None,
    onset_fingerprint: str = "",
    allow_outer_promotion_gate: bool = False,
) -> tuple[stage1_cache.E2eStage1Cache | None, bool]:
    """Construct an :class:`stage1_cache.E2eStage1Cache` if directory exists.

    Args:
        s1_cache_dir: Optional Stage-1 cache directory path.
        payload: Parsed eval JSON payload providing decoding/metadata fields.
        data_root: Root directory for thread-safe onset fingerprint stat checks.
        onset_fingerprint: Optional explicit cache fingerprint override.
        allow_outer_promotion_gate: Passed straight through to ``ood_firewall``.
    """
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
    onset_paths = list(meta.get("onset_model_paths") or [])
    if onset_fingerprint:
        fp = onset_fingerprint
        use_struct_bar = any(
            eval_cli_helpers._checkpoint_uses_struct_bar(
                pathlib.Path(p)
                if (pathlib.Path(p).is_absolute() or data_root is None)
                else data_root / p
            )
            for p in onset_paths
        )
    elif onset_paths:
        fp, use_struct_bar = _compute_onset_fp_and_struct_bar(
            meta=meta, dec=dec, data_root=data_root
        )
    else:
        fp, use_struct_bar = "", False
    cache = stage1_cache.E2eStage1Cache(
        s1_cache_dir,
        onset_fingerprint=fp,
        use_struct_bar=use_struct_bar,
        **_s1_decode_kwargs(dec),
    )
    return cache, True


def _group_gt_rates(
    group: types.E2eSongGroup,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(weighted_td, gt_hold_rate, gt_jump_rate)`` for a song group."""
    tot = holds = jumps = 0
    w_td = 0.0
    for ch in group.charts:
        codes = np.asarray(ch.gt_arrow_codes, dtype=np.int64)
        if codes.size == 0:
            continue
        tot += int(codes.size)
        w_td += float(ch.target_density) * float(codes.size)
        holds += int(np.sum(selection_constants.IS_HOLD_START_CLASS[codes]))
        jumps += int(np.sum(selection_constants.IS_JUMP_CLASS[codes]))
    return (w_td / tot, holds / tot, jumps / tot) if tot > 0 else (None, None, None)


def _lookup_s1_timing(
    cache: stage1_cache.E2eStage1Cache,
    group: types.E2eSongGroup,
    grid: Any,
    *,
    beat_mode: str,
    cache_stats: dict[str, Any],
) -> tuple[float | None, float | None]:
    """Query cached Stage-1 onsets for ``group`` and summarize timing shift."""
    dt_meds: list[float] = []
    dt_p90s: list[float] = []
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
    return (
        (float(np.median(dt_meds)), float(np.max(dt_p90s))) if dt_meds else (None, None)
    )


def _iter_raw_mode_items(
    md: collections.abc.Mapping[str, Any],
) -> list[tuple[str, dict[str, Any], bool]]:
    """Extract ``(item_key, stats, is_chart)`` rows from a mode payload."""
    per_chart = md.get("per_chart") or md.get("charts")
    if isinstance(per_chart, list) and per_chart:
        return [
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
    return [
        (str(k), dict(v), False)
        for k, v in (md.get("per_song") or {}).items()
        if isinstance(v, collections.abc.Mapping)
    ]


def extract_mode_records(
    payload: collections.abc.Mapping[str, Any],
    *,
    eval_path: pathlib.Path,
    mode: str | None,
    song_groups: dict[str, types.E2eSongGroup],
    cache: stage1_cache.E2eStage1Cache | None,
    cache_stats: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Extract enriched forensic records from one validated eval JSON payload.

    Args:
        payload: Parsed eval JSON mapping.
        eval_path: Source path used for fallback run naming and errors.
        mode: Preferred mode name inside ``payload['modes']``.
        song_groups: Optional mapping from ``song_key`` to song group metadata.
        cache: Optional Stage-1 cache instance.
        cache_stats: Mutable hit/miss counter dict updated in place.

    Raises:
        ValueError: If ``payload`` contains no evaluation modes.
    """
    modes = payload.get("modes") or {}
    if not isinstance(modes, collections.abc.Mapping) or not modes:
        raise ValueError(f"No modes found in eval report {eval_path}")
    chosen = mode if (mode and mode in modes) else next(iter(modes))
    md, dec = modes[chosen], payload.get("decoding") or {}
    bt, snap = str(dec.get("beat_tracker", "auto")), bool(dec.get("snap_beats", True))
    run_name = str(payload.get("run_name") or eval_path.stem)
    records: list[dict[str, Any]] = []
    for item_key, stats, is_chart in _iter_raw_mode_items(md):
        skey = str(stats.get("song_key") or item_key.split(":", 1)[0])
        group = song_groups.get(skey)
        bpm = _pos_float(stats.get("bpm")) or (group.gt_bpm if group else None)
        grid = None
        if cache is not None:
            for cand in (bt, "auto", "beat_this"):
                grid = cache.load_grid(
                    song_key=skey, beat_mode=chosen, beat_tracker=cand, snap_beats=snap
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
                cache, group, grid, beat_mode=chosen, cache_stats=cache_stats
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
            "mode": chosen,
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
    return chosen, records, dict(md.get("by_difficulty") or {})
