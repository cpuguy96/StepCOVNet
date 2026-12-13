"""Stage-1 timing/drop/insertion perturbation helpers for meta-stacker robustness."""

from __future__ import annotations

import collections.abc
import dataclasses

import numpy as np

from stepcovnet.selection import constants, datasets
from stepcovnet.stacking.meta_stacker_training import losses

__all__ = [
    "apply_stage1_chart_jitter",
    "apply_stage1_chart_jitter_with_map",
]


def _estimate_local_beats_per_sec(
    times_sec: np.ndarray,
    beats: np.ndarray,
    bpm: float,
) -> np.ndarray:
    """Estimate local beats-per-second tempo at each chart step."""
    n_steps = int(times_sec.shape[0])
    bps_fallback = max(float(bpm), 1.0) / 60.0
    local_bps = np.full((n_steps,), bps_fallback, dtype=np.float64)
    if n_steps >= 2:
        dt_fwd = float(times_sec[1] - times_sec[0])
        db_fwd = float(beats[1] - beats[0])
        if dt_fwd > 1e-6 and db_fwd > 0.0:
            local_bps[0] = db_fwd / dt_fwd
        dt_bwd = float(times_sec[-1] - times_sec[-2])
        db_bwd = float(beats[-1] - beats[-2])
        if dt_bwd > 1e-6 and db_bwd > 0.0:
            local_bps[-1] = db_bwd / dt_bwd
    if n_steps >= 3:
        dt_mid = times_sec[2:] - times_sec[:-2]
        db_mid = beats[2:] - beats[:-2]
        valid_mid = (dt_mid > 1e-6) & (db_mid > 0.0)
        local_bps[1:-1] = np.where(
            valid_mid, db_mid / np.maximum(dt_mid, 1e-6), bps_fallback
        )
    return local_bps


def apply_stage1_chart_jitter_with_map(
    per_model_logits: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    jitter_cfg: losses.Stage1JitterConfig | None,
    rng: np.random.Generator,
) -> tuple[
    list[np.ndarray],
    datasets.SelectionChart,
    bool,
    np.ndarray | None,
    np.ndarray,
    bool,
]:
    """Perturb chart timings/onsets and return index maps for static feature reuse.

    Args:
        per_model_logits: Sequence of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        jitter_cfg: Optional :class:`losses.Stage1JitterConfig` controlling perturbations.
        rng: NumPy random generator for deterministic sampling.

    Returns:
        Tuple ``(logits_list, eff_chart, has_structural_changes, keep_idx,
        ins_out_idx, jittered_dt)`` where ``keep_idx`` maps kept output positions
        back to original step indices (``None`` when unchanged) and ``ins_out_idx``
        lists inserted step indices in the output chart.
    """
    n_steps = int(chart.n_steps)
    if jitter_cfg is None or not jitter_cfg.is_active or n_steps == 0:
        return (
            [np.asarray(m) for m in per_model_logits],
            chart,
            False,
            None,
            np.empty((0,), dtype=np.int64),
            False,
        )

    logits_list = [np.asarray(m, dtype=np.float32) for m in per_model_logits]
    times_sec = np.asarray(chart.times_sec, dtype=np.float64).copy()
    beats = np.asarray(chart.beats, dtype=np.float64).copy()
    codes = np.asarray(chart.arrow_codes, dtype=np.int64).copy()

    dropped_any = False
    keep_idx: np.ndarray | None = None
    drop_p = float(jitter_cfg.onset_drop_prob)
    if drop_p > 0.0 and n_steps > 1:
        keep_mask = rng.random(n_steps) >= drop_p
        if not bool(np.any(keep_mask)):
            keep_mask[int(rng.integers(n_steps))] = True
        if not bool(np.all(keep_mask)):
            dropped_any = True
            keep_idx = np.flatnonzero(keep_mask)
            times_sec = times_sec[keep_idx]
            beats = beats[keep_idx]
            codes = codes[keep_idx]
            logits_list = [m[keep_idx] for m in logits_list]

    inserted_any = False
    ins_out_idx = np.empty((0,), dtype=np.int64)
    insert_p = float(jitter_cfg.onset_insert_prob)
    n_cur = int(codes.shape[0])
    if insert_p > 0.0 and n_cur >= 2:
        dt_gaps = np.diff(times_sec)
        db_gaps = np.diff(beats)
        ins_mask = (
            (rng.random(n_cur - 1) < insert_p) & (dt_gaps > 1e-4) & (db_gaps > 1e-4)
        )
        if bool(np.any(ins_mask)):
            inserted_any = True
            n_models = len(logits_list)
            noise_std = float(jitter_cfg.insert_logit_noise_std)
            ins_idx = np.flatnonzero(ins_mask)
            k_ins = int(ins_idx.shape[0])
            u = rng.uniform(0.25, 0.75, size=(k_ins,))
            ins_times = times_sec[ins_idx] + u * dt_gaps[ins_idx]
            ins_beats = beats[ins_idx] + u * db_gaps[ins_idx]
            src_idx = np.where(u < 0.5, ins_idx, ins_idx + 1)

            n_out = n_cur + k_ins
            ins_out_idx = ins_idx + 1 + np.arange(k_ins, dtype=np.int64)
            is_ins = np.zeros((n_out,), dtype=bool)
            is_ins[ins_out_idx] = True
            orig_mask = ~is_ins

            out_times = np.empty((n_out,), dtype=np.float64)
            out_times[orig_mask] = times_sec
            out_times[ins_out_idx] = ins_times
            times_sec = out_times

            out_beats = np.empty((n_out,), dtype=np.float64)
            out_beats[orig_mask] = beats
            out_beats[ins_out_idx] = ins_beats
            beats = out_beats

            out_codes = np.empty((n_out,), dtype=np.int64)
            out_codes[orig_mask] = codes
            out_codes[ins_out_idx] = -100
            codes = out_codes

            stacked = np.stack(logits_list, axis=0)
            out_logits = np.empty(
                (n_models, n_out, constants.N_ARROW_CLASSES), dtype=np.float32
            )
            out_logits[:, orig_mask, :] = stacked
            ins_vecs = stacked[:, src_idx, :]
            if noise_std > 0.0:
                ins_vecs = ins_vecs + rng.normal(
                    0.0, noise_std, size=ins_vecs.shape
                ).astype(np.float32)
            out_logits[:, ins_out_idx, :] = ins_vecs
            logits_list = [out_logits[m_i] for m_i in range(n_models)]
            if keep_idx is None:
                keep_idx = np.arange(n_cur, dtype=np.int64)

    n_eff = int(codes.shape[0])
    dt_jitter = float(jitter_cfg.dt_jitter_sec)
    jittered_dt = False
    if dt_jitter > 0.0 and n_eff >= 1:
        jittered_dt = True
        local_bps = _estimate_local_beats_per_sec(times_sec, beats, chart.bpm)
        eps_sec = np.clip(
            rng.normal(0.0, dt_jitter, size=(n_eff,)),
            -3.0 * dt_jitter,
            3.0 * dt_jitter,
        )
        times_sec = np.maximum.accumulate(np.maximum(0.0, times_sec + eps_sec))
        beats = np.maximum.accumulate(beats + eps_sec * local_bps)

    if not (dropped_any or inserted_any or jittered_dt):
        return logits_list, chart, False, None, ins_out_idx, False

    delta_prev = np.zeros((n_eff,), dtype=np.float32)
    delta_next = np.zeros((n_eff,), dtype=np.float32)
    if n_eff > 1:
        diffs = np.clip(np.diff(beats), 0.0, float(constants.MAX_DELTA_BEATS)).astype(
            np.float32
        )
        delta_prev[1:] = diffs
        delta_next[:-1] = diffs
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    eff_chart = dataclasses.replace(
        chart,
        times_sec=times_sec,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        hold_states=np.zeros((n_eff, constants.N_PANELS), dtype=np.float32),
        panel_recency=None,
        foot_stance=None,
    )
    return (
        logits_list,
        eff_chart,
        (dropped_any or inserted_any),
        keep_idx,
        ins_out_idx,
        jittered_dt,
    )


def apply_stage1_chart_jitter(
    per_model_logits: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    jitter_cfg: losses.Stage1JitterConfig | None,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], datasets.SelectionChart, bool]:
    """Perturb chart timings and simulate Stage-1 onset drops/insertions.

    When ``jitter_cfg`` is ``None`` or inactive, returns the inputs unchanged
    without drawing from ``rng``. Inserted spurious onsets receive target
    ``-100`` and neighbor-copied logits with optional Gaussian noise; all
    ``delta_beat_prev``, ``delta_beat_next``, and ``beat_phase`` fields are
    recomputed from the perturbed beat sequence.

    Args:
        per_model_logits: Sequence of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        jitter_cfg: Optional :class:`losses.Stage1JitterConfig` controlling perturbations.
        rng: NumPy random generator for deterministic sampling.

    Returns:
        Tuple ``(jittered_logits, jittered_chart, has_structural_changes)``
        where ``has_structural_changes`` is True when onsets were dropped or
        inserted.
    """
    eff_logits, eff_chart, has_struct, _, _, _ = apply_stage1_chart_jitter_with_map(
        per_model_logits,
        chart,
        jitter_cfg=jitter_cfg,
        rng=rng,
    )
    return eff_logits, eff_chart, has_struct
