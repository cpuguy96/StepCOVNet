"""Pure-CPU multi-arm Stage-1 post-processing decode sweep and reporting."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import time
from typing import Any

import numpy as np

from stepcovnet.e2e_eval import scoring
from stepcovnet.e2e_eval.sweeps import s1_cpu_sweep_io
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import decoding, loaders, phrase_consistency

ONSET_DIFF_TOL_SEC = 1e-6
RARE_32ND_SLOTS: tuple[int, ...] = (6, 18, 30, 42)
SLOTS_16TH_24TH_SET: frozenset[int] = frozenset(stage1_inference.SLOTS_16TH_24TH)
RARE_64TH_OTHER_SLOTS: tuple[int, ...] = tuple(
    s for s in range(48) if s not in SLOTS_16TH_24TH_SET and s not in RARE_32ND_SLOTS
)

__all__ = [
    "ONSET_DIFF_TOL_SEC",
    "RARE_32ND_SLOTS",
    "RARE_64TH_OTHER_SLOTS",
    "build_arms_from_grid",
    "compute_rare_slot_quantiles",
    "decode_cached_chart_cpu",
    "evaluate_s1_decode_arm_cpu",
    "format_sweep_table",
    "resolve_arm_allowed_slots",
    "sweep_s1_decode_arms_cpu",
    "validate_decode_arm",
]


def resolve_arm_allowed_slots(
    base_slots: tuple[int, ...] | None,
    mode: str,
) -> tuple[int, ...] | None:
    """Resolve slot mask for ``allowed_slots_mode`` (``'default'``, ``'32nd'``, ``'all'``).

    Args:
        base_slots: Default BPM-resolved allowed slot tuple (or ``None``).
        mode: Slot mask mode string (``"default"``, ``"32nd"``, or ``"all"``).

    Returns:
        Sorted allowed-slot tuple, or ``None`` when all 48 slots are enabled.

    Raises:
        ValueError: If ``mode`` is not one of the supported values.
    """
    norm = str(mode).strip().lower()
    if norm == "default":
        return base_slots
    if norm == "32nd":
        return tuple(sorted(stage1_inference.SLOTS_16TH_24TH_32ND))
    if norm == "all":
        return None
    raise ValueError(
        f"Unsupported allowed_slots_mode {mode!r}; expected 'default', '32nd', or 'all'"
    )


def validate_decode_arm(arm: s1_cpu_sweep_io.S1DecodeArm) -> None:
    """Validate all post-Stage-1 decode knobs on ``arm`` before CPU execution.

    Args:
        arm: Candidate :class:`s1_cpu_sweep_io.S1DecodeArm` to validate.

    Raises:
        ValueError: If any decode knob falls outside its legal domain.
    """
    thr = float(arm.threshold)
    if not math.isfinite(thr) or not (0.0 < thr < 1.0):
        raise ValueError(
            f"threshold must be finite and in (0, 1), got {arm.threshold!r}"
        )
    loaders.validate_subslot_offset_scale(arm.subslot_offset_scale)
    phrase_consistency.validate_s1_phrase_consistency(
        arm.s1_phrase_consistency_alpha,
        arm.s1_phrase_consistency_sim_threshold,
    )
    if any(int(lag) <= 0 for lag in arm.s1_phrase_consistency_lags):
        raise ValueError(
            "s1_phrase_consistency_lags must all be > 0, "
            f"got {arm.s1_phrase_consistency_lags!r}"
        )
    decoding.validate_s1_density_clamp_and_nms(
        arm.s1_density_clamp_band,
        arm.s1_density_clamp_max_shift,
        arm.s1_gap4_nms_prob_cap,
    )
    decoding.validate_s1_quiet_gate(
        arm.s1_quiet_rel_db,
        arm.s1_quiet_window_sec,
    )
    resolve_arm_allowed_slots(None, arm.allowed_slots_mode)


def decode_cached_chart_cpu(
    song: s1_cpu_sweep_io.CachedSongRawS1,
    chart: s1_cpu_sweep_io.CachedChartRawS1,
    arm: s1_cpu_sweep_io.S1DecodeArm,
) -> np.ndarray:
    """Decode one cached chart purely on CPU with exact parity to Stage-1 inference."""
    validate_decode_arm(arm)
    probs = chart.probs
    if float(arm.s1_phrase_consistency_alpha) > 0.0:
        probs = phrase_consistency.apply_phrase_consistency_from_lag_sims(
            probs,
            song.lag_sims[: probs.shape[0]],
            song.valid_row[: probs.shape[0]],
            alpha=float(arm.s1_phrase_consistency_alpha),
            sim_threshold=float(arm.s1_phrase_consistency_sim_threshold),
            lags=tuple(int(lag) for lag in arm.s1_phrase_consistency_lags),
        )
    allowed_slots = resolve_arm_allowed_slots(
        chart.eff_allowed_slots, arm.allowed_slots_mode
    )
    onset_times = decoding.decode_probs_with_fallback(
        probs,
        song.adj_grid,
        threshold=float(arm.threshold),
        allowed_slots=allowed_slots,
        min_time_sec=song.min_time_sec,
        fallback_top_k=True,
        target_n_steps=int(chart.target_n_steps),
        subslot_offsets=chart.offsets,
        subslot_offset_scale=float(arm.subslot_offset_scale),
        s1_density_clamp_band=float(arm.s1_density_clamp_band),
        s1_density_clamp_max_shift=float(arm.s1_density_clamp_max_shift),
        s1_gap4_nms_prob_cap=float(arm.s1_gap4_nms_prob_cap),
    )
    onset_times = decoding.apply_silence_and_quiet_gates(
        onset_times,
        song.audio_path,
        rms_env=song.rms_env,
        filter_silence=bool(arm.filter_silence),
        quiet_rel_db=arm.s1_quiet_rel_db,
        quiet_window_sec=float(arm.s1_quiet_window_sec),
    )
    return np.sort(np.asarray(onset_times, dtype=np.float64).reshape(-1))


def compute_rare_slot_quantiles(
    songs: collections.abc.Sequence[s1_cpu_sweep_io.CachedSongRawS1],
) -> dict[str, dict[str, float]]:
    """Return unmasked ``p50``/``p90``/``p99``/``max`` quantiles on 32nd and 64th slots."""
    grids = [
        ch.probs
        for s in songs
        for ch in s.charts
        if ch.probs.ndim == 2 and ch.probs.shape[1] == 48 and ch.probs.shape[0] > 0
    ]
    if not grids:
        return {}
    cat = np.concatenate(grids, axis=0)
    out: dict[str, dict[str, float]] = {}
    for label, cols in (
        ("32nd", RARE_32ND_SLOTS),
        ("64th_other", RARE_64TH_OTHER_SLOTS),
    ):
        vals = cat[:, cols]
        out[label] = {
            "p50": float(np.percentile(vals, 50)),
            "p90": float(np.percentile(vals, 90)),
            "p99": float(np.percentile(vals, 99)),
            "max": float(np.max(vals)),
        }
    return out


def _count_onset_diffs(a: np.ndarray, b: np.ndarray) -> int:
    """Return symmetric count of onset timestamps differing by > ``ONSET_DIFF_TOL_SEC``."""
    if a.size == 0 or b.size == 0:
        return int(a.size + b.size)
    cnt, _, _ = scoring.match_times_pair(a, b, tolerance_sec=ONSET_DIFF_TOL_SEC)
    return int(cnt.false_positives + cnt.false_negatives)


def evaluate_s1_decode_arm_cpu(
    songs: collections.abc.Sequence[s1_cpu_sweep_io.CachedSongRawS1],
    arm: s1_cpu_sweep_io.S1DecodeArm,
    *,
    baseline_onsets: dict[tuple[str, int], np.ndarray] | None = None,
    capture_onsets: dict[tuple[str, int], np.ndarray] | None = None,
    baseline_ev_f1_20ms: float | None = None,
    baseline_ev_f1_50ms: float | None = None,
) -> s1_cpu_sweep_io.S1DecodeArmResult:
    """Evaluate one :class:`s1_cpu_sweep_io.S1DecodeArm` purely on CPU across all songs."""
    validate_decode_arm(arm)
    t0 = time.perf_counter()
    tp20 = fp20 = fn20 = 0
    tp50 = fp50 = fn50 = 0
    n_pred = n_gt = 0
    n_charts = n_charts_changed = 0
    diff_events = base_events = cand_events = 0

    for song in songs:
        for idx, chart in enumerate(song.charts):
            n_charts += 1
            pred = decode_cached_chart_cpu(song, chart, arm)
            key = (song.song_key, idx)
            if capture_onsets is not None:
                capture_onsets[key] = pred
            c20, _, _ = scoring.match_times_pair(
                pred, chart.gt_times_sec, tolerance_sec=0.020
            )
            c50, _, _ = scoring.match_times_pair(
                pred, chart.gt_times_sec, tolerance_sec=0.050
            )
            tp20 += int(c20.true_positives)
            fp20 += int(c20.false_positives)
            fn20 += int(c20.false_negatives)
            tp50 += int(c50.true_positives)
            fp50 += int(c50.false_positives)
            fn50 += int(c50.false_negatives)
            n_pred += int(pred.size)
            n_gt += int(chart.gt_times_sec.size)
            if baseline_onsets is not None and key in baseline_onsets:
                ref = baseline_onsets[key]
                base_events += int(ref.size)
                cand_events += int(pred.size)
                n_diff = _count_onset_diffs(pred, ref)
                if n_diff > 0:
                    n_charts_changed += 1
                    diff_events += n_diff

    ev20 = float(scoring.binary_f1(tp20, fp20, fn20))
    ev50 = float(scoring.binary_f1(tp50, fp50, fn50))
    d20 = 0.0 if baseline_ev_f1_20ms is None else (ev20 - baseline_ev_f1_20ms) * 1e4
    d50 = 0.0 if baseline_ev_f1_50ms is None else (ev50 - baseline_ev_f1_50ms) * 1e4
    changed_pct = (
        (100.0 * diff_events / max(base_events + cand_events, 1))
        if baseline_onsets
        else 0.0
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return s1_cpu_sweep_io.S1DecodeArmResult(
        arm=arm,
        ev_f1_20ms=ev20,
        ev_f1_50ms=ev50,
        delta_20ms_bps=d20,
        delta_50ms_bps=d50,
        n_pred=n_pred,
        n_gt=n_gt,
        dens_ratio=(float(n_pred) / float(n_gt)) if n_gt > 0 else 0.0,
        onset_changed_pct=changed_pct,
        n_charts_changed=n_charts_changed,
        n_charts=n_charts,
        elapsed_ms=elapsed_ms,
    )


def sweep_s1_decode_arms_cpu(
    songs: collections.abc.Sequence[s1_cpu_sweep_io.CachedSongRawS1],
    arms: collections.abc.Sequence[s1_cpu_sweep_io.S1DecodeArm],
) -> tuple[list[s1_cpu_sweep_io.S1DecodeArmResult], dict[str, Any]]:
    """Run all :class:`s1_cpu_sweep_io.S1DecodeArm` candidates on CPU relative to ``arms[0]``."""
    if not arms:
        raise ValueError("arms must contain at least one baseline S1DecodeArm")
    for arm in arms:
        validate_decode_arm(arm)
    base_onsets: dict[tuple[str, int], np.ndarray] = {}
    base_res = evaluate_s1_decode_arm_cpu(songs, arms[0], capture_onsets=base_onsets)
    results = [base_res]
    for arm in arms[1:]:
        results.append(
            evaluate_s1_decode_arm_cpu(
                songs,
                arm,
                baseline_onsets=base_onsets,
                baseline_ev_f1_20ms=base_res.ev_f1_20ms,
                baseline_ev_f1_50ms=base_res.ev_f1_50ms,
            )
        )
    non_base = results[1:]
    best_cand = (
        max(non_base, key=lambda r: (r.delta_20ms_bps, r.delta_50ms_bps))
        if non_base
        else None
    )
    should_run_stage2 = bool(
        best_cand is not None
        and best_cand.delta_20ms_bps > 0.0
        and best_cand.onset_changed_pct > 0.0
    )
    summary = {
        "baseline_arm": base_res.arm.name,
        "baseline_ev_f1_20ms": base_res.ev_f1_20ms,
        "baseline_ev_f1_50ms": base_res.ev_f1_50ms,
        "stage2_gate": "RUN_STAGE2" if should_run_stage2 else "SKIP_STAGE2",
        "best_candidate": best_cand.arm.name if best_cand is not None else None,
        "best_delta_20ms_bps": (
            best_cand.delta_20ms_bps if best_cand is not None else 0.0
        ),
        "total_cpu_ms": float(sum(r.elapsed_ms for r in results)),
    }
    return results, summary


def build_arms_from_grid(
    *,
    base_threshold: float = 0.5,
    base_subslot_offset_scale: float = 0.0,
    base_density_clamp_band: float = 0.0,
    base_density_clamp_max_shift: float = 0.8,
    base_gap4_nms_prob_cap: float = 0.0,
    base_quiet_rel_db: float | None = None,
    base_quiet_window_sec: float = 0.25,
    phrase_alphas: collections.abc.Sequence[float] = (0.0,),
    phrase_sim_thresholds: collections.abc.Sequence[float] = (
        phrase_consistency.DEFAULT_PHRASE_SIM_THRESHOLD,
    ),
    phrase_lags_list: collections.abc.Sequence[tuple[int, ...]] = (
        phrase_consistency.DEFAULT_PHRASE_LAGS,
    ),
    thresholds: collections.abc.Sequence[float] = (),
    gap4_nms_caps: collections.abc.Sequence[float] = (),
    density_clamp_bands: collections.abc.Sequence[float] = (),
    quiet_rel_dbs: collections.abc.Sequence[float] = (),
    allowed_slots_modes: collections.abc.Sequence[str] = (),
) -> list[s1_cpu_sweep_io.S1DecodeArm]:
    """Construct deduplicated CPU sweep arms starting with the baseline arm."""
    base = s1_cpu_sweep_io.S1DecodeArm(
        name="baseline",
        threshold=float(base_threshold),
        subslot_offset_scale=float(base_subslot_offset_scale),
        s1_density_clamp_band=float(base_density_clamp_band),
        s1_density_clamp_max_shift=float(base_density_clamp_max_shift),
        s1_gap4_nms_prob_cap=float(base_gap4_nms_prob_cap),
        s1_quiet_rel_db=base_quiet_rel_db,
        s1_quiet_window_sec=float(base_quiet_window_sec),
    )

    def _sig(arm: s1_cpu_sweep_io.S1DecodeArm) -> tuple[Any, ...]:
        return (
            arm.threshold,
            arm.subslot_offset_scale,
            arm.s1_phrase_consistency_alpha,
            arm.s1_phrase_consistency_sim_threshold,
            arm.s1_phrase_consistency_lags,
            arm.s1_gap4_nms_prob_cap,
            arm.s1_density_clamp_band,
            arm.s1_density_clamp_max_shift,
            arm.s1_quiet_rel_db,
            arm.s1_quiet_window_sec,
            arm.allowed_slots_mode,
        )

    arms: list[s1_cpu_sweep_io.S1DecodeArm] = [base]
    seen: set[tuple[Any, ...]] = {_sig(base)}

    def _add(arm: s1_cpu_sweep_io.S1DecodeArm) -> None:
        sig = _sig(arm)
        if sig not in seen:
            seen.add(sig)
            arms.append(arm)

    for lags in phrase_lags_list:
        lags_tag = "_".join(str(x) for x in lags)
        for sim_thr in phrase_sim_thresholds:
            for alpha in phrase_alphas:
                if float(alpha) == 0.0:
                    continue
                _add(
                    dataclasses.replace(
                        base,
                        name=f"phrase_l{lags_tag}_a{alpha:g}_s{sim_thr:g}",
                        s1_phrase_consistency_alpha=float(alpha),
                        s1_phrase_consistency_sim_threshold=float(sim_thr),
                        s1_phrase_consistency_lags=tuple(int(x) for x in lags),
                    )
                )
    for thr in thresholds:
        _add(dataclasses.replace(base, name=f"thr_{thr:g}", threshold=float(thr)))
    for cap in gap4_nms_caps:
        _add(
            dataclasses.replace(
                base, name=f"gap4_{cap:g}", s1_gap4_nms_prob_cap=float(cap)
            )
        )
    for band in density_clamp_bands:
        _add(
            dataclasses.replace(
                base, name=f"dclamp_{band:g}", s1_density_clamp_band=float(band)
            )
        )
    for qdb in quiet_rel_dbs:
        _add(
            dataclasses.replace(
                base, name=f"quiet_{qdb:g}db", s1_quiet_rel_db=float(qdb)
            )
        )
    for slots_mode in allowed_slots_modes:
        _add(
            dataclasses.replace(
                base, name=f"slots_{slots_mode}", allowed_slots_mode=str(slots_mode)
            )
        )
    return arms


def format_sweep_table(
    results: collections.abc.Sequence[s1_cpu_sweep_io.S1DecodeArmResult],
    summary: collections.abc.Mapping[str, Any],
) -> str:
    """Format CPU Stage-1 decode sweep results as a concise Markdown table."""
    lines = [
        "| Arm | evF1@20ms (db) | evF1@50ms (db) | Dens | Changed% | ChgCh | CPU ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.arm.name} | {r.ev_f1_20ms:.4f} ({r.delta_20ms_bps:+.1f}b) "
            f"| {r.ev_f1_50ms:.4f} ({r.delta_50ms_bps:+.1f}b) "
            f"| {r.dens_ratio:.3f} | {r.onset_changed_pct:.2f}% "
            f"| {r.n_charts_changed}/{r.n_charts} | {r.elapsed_ms:.1f} |"
        )
    lines.append(
        f"STAGE2_GATE={summary['stage2_gate']} "
        f"(best={summary['best_candidate']}, "
        f"delta20={summary['best_delta_20ms_bps']:+.1f}b, "
        f"total_cpu={summary['total_cpu_ms']:.1f}ms)"
    )
    return "\n".join(lines)
