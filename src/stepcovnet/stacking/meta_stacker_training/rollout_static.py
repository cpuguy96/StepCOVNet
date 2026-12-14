"""Static-feature reuse and GT dynamic-refresh helpers for meta-stacker rollout."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from stepcovnet.stacking import meta_stacker
from stepcovnet.stacking.meta_stacker_training import losses
from stepcovnet.stage2 import constants, datasets, hold_state

__all__ = [
    "_RolloutChartSpec",
    "_build_static_from_cached_item",
    "_refresh_gt_dynamic_features",
    "_refresh_timing_scalars",
    "_top_w_from_base_lp_topk",
]


@dataclasses.dataclass(frozen=True)
class _RolloutChartSpec:
    """Prepared per-chart payload for batched causal scheduled-sampling rollout."""

    static: meta_stacker.ChartStaticMetaFeatures
    chart: datasets.SelectionChart
    gt_codes: np.ndarray
    traj_w: np.ndarray
    use_pred_mask: np.ndarray


def _top_w_from_base_lp_topk(base_lp_topk: np.ndarray) -> np.ndarray:
    """Compute float32 candidate softmax weights from ``(T, K)`` base log-probs."""
    arr = np.asarray(base_lp_topk, dtype=np.float64)
    if arr.shape[0] == 0:
        return np.zeros_like(arr, dtype=np.float32)
    w = np.exp(arr - np.max(arr, axis=-1, keepdims=True))
    w /= np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)
    return w.astype(np.float32)


def _refresh_timing_scalars(
    step_xf: np.ndarray,
    eff_chart: datasets.SelectionChart,
    *,
    update_progress: bool,
) -> None:
    """Update ``progress``, ``delta_beat_prev``, and ``delta_beat_next`` columns."""
    n_eff = int(eff_chart.n_steps)
    if n_eff == 0:
        return
    if update_progress:
        step_xf[:, 0] = (
            np.arange(n_eff, dtype=np.float32) / float(max(1, n_eff - 1))
            if n_eff > 1
            else np.zeros((1,), dtype=np.float32)
        )
    step_xf[:, 10] = (
        np.log1p(
            np.clip(
                np.asarray(eff_chart.delta_beat_prev, dtype=np.float64),
                0.0,
                float(constants.MAX_DELTA_BEATS),
            )
        )
        / losses._LOG1P_MAX_BEATS
    ).astype(np.float32)
    step_xf[:, 11] = (
        np.log1p(
            np.clip(
                np.asarray(eff_chart.delta_beat_next, dtype=np.float64),
                0.0,
                float(constants.MAX_DELTA_BEATS),
            )
        )
        / losses._LOG1P_MAX_BEATS
    ).astype(np.float32)


def _build_static_from_cached_item(
    item: dict[str, Any],
    cached_top_w: np.ndarray,
    eff_logits: list[np.ndarray],
    eff_chart: datasets.SelectionChart,
    *,
    model: meta_stacker.CausalEnsembleMetaStacker,
    keep_idx: np.ndarray | None,
    ins_out_idx: np.ndarray,
    jittered_dt: bool,
) -> meta_stacker.ChartStaticMetaFeatures:
    """Reuse precomputed chart static features for kept rows across jitter draws."""
    n_eff = int(eff_chart.n_steps)
    if keep_idx is None and ins_out_idx.size == 0:
        step_xf = item["step_xf"].copy() if jittered_dt else item["step_xf"]
        if jittered_dt:
            _refresh_timing_scalars(step_xf, eff_chart, update_progress=False)
        return meta_stacker.ChartStaticMetaFeatures(
            top_idx=item["top_idx"],
            base_lp_topk=item["base_lp_topk"],
            cand_xf=item["cand_xf"],
            step_xf=step_xf,
            base_lp_full=item["base_lp_full"],
            top_w=cached_top_w,
        )

    assert keep_idx is not None
    if ins_out_idx.size == 0:
        step_xf = item["step_xf"][keep_idx].copy()
        _refresh_timing_scalars(step_xf, eff_chart, update_progress=True)
        return meta_stacker.ChartStaticMetaFeatures(
            top_idx=item["top_idx"][keep_idx],
            base_lp_topk=item["base_lp_topk"][keep_idx],
            cand_xf=item["cand_xf"][keep_idx],
            step_xf=step_xf,
            base_lp_full=item["base_lp_full"][keep_idx],
            top_w=cached_top_w[keep_idx],
        )

    ins_chart = dataclasses.replace(
        eff_chart,
        times_sec=eff_chart.times_sec[ins_out_idx],
        beats=eff_chart.beats[ins_out_idx],
        arrow_codes=eff_chart.arrow_codes[ins_out_idx],
        delta_beat_prev=eff_chart.delta_beat_prev[ins_out_idx],
        delta_beat_next=eff_chart.delta_beat_next[ins_out_idx],
        beat_phase=eff_chart.beat_phase[ins_out_idx],
        hold_states=np.zeros(
            (int(ins_out_idx.shape[0]), constants.N_PANELS), dtype=np.float32
        ),
        panel_recency=None,
        foot_stance=None,
    )
    ins_s1_aux: np.ndarray | None = None
    if model.stage1_aux_mode != "none":
        orig_aux = item.get("stage1_aux_probs")
        if orig_aux is not None and len(keep_idx) > 0:
            kept_aux = np.asarray(orig_aux, dtype=np.float32)[keep_idx]
            ins_src = np.clip(
                ins_out_idx
                - np.arange(1, int(ins_out_idx.shape[0]) + 1, dtype=np.int64),
                0,
                max(0, int(kept_aux.shape[0]) - 1),
            )
            ins_s1_aux = kept_aux[ins_src]
    ins_static = meta_stacker.build_chart_static_features(
        [m[ins_out_idx] for m in eff_logits],
        ins_chart,
        weights=model.weights,
        model_families=model.model_families,
        model_backbones=model.model_backbones,
        use_kind_calibration_features=model.use_kind_calibration_features,
        stage1_aux_mode=model.stage1_aux_mode,
        stage1_aux_probs=ins_s1_aux,
        top_k=model.top_k,
        scores_are_logits=True,
    )

    is_ins = np.zeros((n_eff,), dtype=bool)
    is_ins[ins_out_idx] = True
    orig_mask = ~is_ins

    k_val = int(ins_static.top_idx.shape[1])
    f_cand = int(ins_static.cand_xf.shape[2])
    f_step = int(ins_static.step_xf.shape[1])

    top_idx = np.empty((n_eff, k_val), dtype=np.int64)
    top_idx[orig_mask] = item["top_idx"][keep_idx]
    top_idx[ins_out_idx] = ins_static.top_idx

    base_lp_topk = np.empty((n_eff, k_val), dtype=np.float32)
    base_lp_topk[orig_mask] = item["base_lp_topk"][keep_idx]
    base_lp_topk[ins_out_idx] = ins_static.base_lp_topk

    cand_xf = np.empty((n_eff, k_val, f_cand), dtype=np.float32)
    cand_xf[orig_mask] = item["cand_xf"][keep_idx]
    cand_xf[ins_out_idx] = ins_static.cand_xf

    step_xf = np.empty((n_eff, f_step), dtype=np.float32)
    step_xf[orig_mask] = item["step_xf"][keep_idx]
    step_xf[ins_out_idx] = ins_static.step_xf
    _refresh_timing_scalars(step_xf, eff_chart, update_progress=True)

    base_lp_full = np.empty((n_eff, constants.N_ARROW_CLASSES), dtype=np.float32)
    base_lp_full[orig_mask] = item["base_lp_full"][keep_idx]
    base_lp_full[ins_out_idx] = ins_static.base_lp_full

    top_w = np.empty((n_eff, k_val), dtype=np.float32)
    top_w[orig_mask] = cached_top_w[keep_idx]
    top_w[ins_out_idx] = ins_static.top_w

    return meta_stacker.ChartStaticMetaFeatures(
        top_idx=top_idx,
        base_lp_topk=base_lp_topk,
        cand_xf=cand_xf,
        step_xf=step_xf,
        base_lp_full=base_lp_full,
        top_w=top_w,
    )


def _refresh_gt_dynamic_features(
    static: meta_stacker.ChartStaticMetaFeatures,
    eff_chart: datasets.SelectionChart,
    gt_codes: np.ndarray,
    traj_w: np.ndarray,
    *,
    n_models: int,
    use_kind_calibration_features: bool,
    stage1_aux_mode: str = "none",
) -> dict[str, np.ndarray]:
    """Refresh GT ``cand_valid``, ``crossed_k``, and ``hold_vec`` without model rollout."""
    n_steps = int(eff_chart.n_steps)
    k_val = int(static.top_idx.shape[1])
    cand_xf = static.cand_xf.copy()
    step_xf = static.step_xf.copy()
    cand_valid = np.empty((n_steps, k_val), dtype=bool)

    valid_col = 3 * n_models + 19
    crossed_col = 3 * n_models + 20
    f_cand = int(cand_xf.shape[-1])
    pool_mean_off = meta_stacker.step_pool_mean_offset(
        use_kind_calibration_features=use_kind_calibration_features,
        stage1_aux_mode=stage1_aux_mode,
    )
    pool_std_off = pool_mean_off + f_cand

    valid_lut = hold_state.valid_action_mask_table()
    hold_vec_lut = hold_state.hold_bits_vec_table()
    hold_next_lut = hold_state.hold_bits_next_table()

    hold_bits = 0
    foot_state = hold_state.FootStanceState()
    beats_arr = np.asarray(eff_chart.beats, dtype=np.float64)
    times_arr = np.asarray(eff_chart.times_sec, dtype=np.float64)

    for t in range(n_steps):
        t_idx_row = static.top_idx[t]
        is_last_i = 1 if t == n_steps - 1 else 0
        c_valid = valid_lut[hold_bits, is_last_i, 0, t_idx_row]
        cand_valid[t] = c_valid
        cand_xf[t, :, valid_col] = c_valid
        b_val = float(beats_arr[t])
        t_val = float(times_arr[t])
        cand_xf[t, :, crossed_col] = meta_stacker.step_crossed_row(
            foot_state, b_val, t_val
        )[t_idx_row]
        step_xf[t, 12:16] = hold_vec_lut[hold_bits]

        code = int(gt_codes[t])
        if 0 <= code < constants.N_ARROW_CLASSES:
            hold_bits = int(hold_next_lut[hold_bits, code])
        foot_state = hold_state.update_foot_stance_state(foot_state, code, b_val, t_val)

    top_w_f64 = static.top_w.astype(np.float64)[:, :, None]
    dyn_2 = cand_xf[:, :, valid_col : crossed_col + 1].astype(np.float64)
    dyn_mean = np.sum(top_w_f64 * dyn_2, axis=1)
    dyn_var = np.sum(top_w_f64 * (dyn_2 - dyn_mean[:, None, :]) ** 2, axis=1)
    dyn_std = np.sqrt(np.maximum(dyn_var, 0.0) + 1e-6)
    step_xf[:, pool_mean_off + valid_col : pool_mean_off + crossed_col + 1] = (
        dyn_mean.astype(np.float32)
    )
    step_xf[:, pool_std_off + valid_col : pool_std_off + crossed_col + 1] = (
        dyn_std.astype(np.float32)
    )

    return {
        "top_idx": static.top_idx,
        "base_lp_topk": static.base_lp_topk,
        "cand_xf": cand_xf,
        "step_xf": step_xf,
        "cand_valid": cand_valid,
        "base_lp_full": static.base_lp_full,
        "targets": gt_codes,
        "traj_weights": traj_w,
    }
