"""Scheduled-sampling batched rollout synthesis for meta-stacker training."""

from __future__ import annotations

import collections.abc
import dataclasses
from typing import Any

import numpy as np
import torch

from stepcovnet.selection import constants, datasets, hold_state
from stepcovnet.stacking import meta_stacker
from stepcovnet.stacking.meta_stacker_training import jitter, losses

__all__ = [
    "build_rollout_chart_item",
    "run_batched_rollout",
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
    ins_static = meta_stacker.build_chart_static_features(
        [m[ins_out_idx] for m in eff_logits],
        ins_chart,
        weights=model.weights,
        model_families=model.model_families,
        model_backbones=model.model_backbones,
        use_kind_calibration_features=model.use_kind_calibration_features,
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
    pool_mean_off = 21 + (
        losses._KIND_CAL_STEP_EXTRA_DIM if use_kind_calibration_features else 0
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


@torch.no_grad()
def run_batched_rollout(
    model: meta_stacker.CausalEnsembleMetaStacker,
    specs: collections.abc.Sequence[_RolloutChartSpec],
    *,
    sample_stochastic: bool,
    rng: np.random.Generator,
    return_cpu: bool,
) -> list[dict[str, Any]]:
    """Run batched causal scheduled-sampling rollout over ``specs`` on ``model.device``.

    Args:
        model: Meta-stacker module (switched to eval for the duration of rollout).
        specs: Prepared per-chart static features and sampling masks.
        sample_stochastic: Sample rollout actions stochastically vs argmax.
        rng: NumPy random generator used when ``sample_stochastic`` is True.
        return_cpu: Return NumPy arrays on CPU when True, or device tensors when False.

    Returns:
        List of rolled-out item dictionaries aligned with ``specs``.
    """
    b_tot = len(specs)
    if b_tot == 0:
        return []

    order = sorted(
        range(b_tot),
        key=lambda idx: int(specs[idx].gt_codes.shape[0]),
        reverse=True,
    )
    lengths = [int(specs[idx].gt_codes.shape[0]) for idx in order]
    t_max = lengths[0]
    k_val = int(specs[order[0]].static.top_idx.shape[1])
    f_cand = int(specs[order[0]].static.cand_xf.shape[2])
    f_step = int(specs[order[0]].static.step_xf.shape[1])
    device = model.alpha.device

    b_top_idx_np = np.zeros((b_tot, t_max, k_val), dtype=np.int64)
    b_base_k_np = np.zeros((b_tot, t_max, k_val), dtype=np.float32)
    b_cand_np = np.zeros((b_tot, t_max, k_val, f_cand), dtype=np.float32)
    b_step_np = np.zeros((b_tot, t_max, f_step), dtype=np.float32)
    b_base_full_np = np.zeros(
        (b_tot, t_max, constants.N_ARROW_CLASSES), dtype=np.float32
    )
    b_top_w_np = np.zeros((b_tot, t_max, k_val), dtype=np.float32)

    for r_i, orig_idx in enumerate(order):
        ln = lengths[r_i]
        if ln == 0:
            continue
        st = specs[orig_idx].static
        b_top_idx_np[r_i, :ln] = st.top_idx
        b_base_k_np[r_i, :ln] = st.base_lp_topk
        b_cand_np[r_i, :ln] = st.cand_xf
        b_step_np[r_i, :ln] = st.step_xf
        b_base_full_np[r_i, :ln] = st.base_lp_full
        b_top_w_np[r_i, :ln] = st.top_w

    b_top_idx_gpu = torch.from_numpy(b_top_idx_np).to(device)
    b_base_k_gpu = torch.from_numpy(b_base_k_np).to(device)
    b_cand_gpu = torch.from_numpy(b_cand_np).to(device)
    b_step_gpu = torch.from_numpy(b_step_np).to(device)
    b_base_full_gpu = torch.from_numpy(b_base_full_np).to(device)
    b_top_w_gpu = torch.from_numpy(b_top_w_np).to(device)
    b_cand_valid_gpu = torch.zeros(
        (b_tot, t_max, k_val), dtype=torch.bool, device=device
    )

    valid_lut_gpu, hold_vec_lut_gpu = losses.get_rollout_device_luts(device)
    valid_lut_cpu = hold_state.valid_action_mask_table()
    hold_next_lut_cpu = hold_state.hold_bits_next_table()

    hold_bits_arr = [0] * b_tot
    foot_states = [hold_state.FootStanceState() for _ in range(b_tot)]
    masked_targets = [specs[idx].gt_codes.copy() for idx in order]
    beats_list = [np.asarray(specs[idx].chart.beats, dtype=np.float64) for idx in order]
    times_list = [
        np.asarray(specs[idx].chart.times_sec, dtype=np.float64) for idx in order
    ]
    top_idx_list = [specs[idx].static.top_idx for idx in order]
    gt_list = [specs[idx].gt_codes for idx in order]
    use_pred_list = [specs[idx].use_pred_mask for idx in order]

    n_models = model.n_models
    valid_col = 3 * n_models + 19
    crossed_col = 3 * n_models + 20
    pool_mean_off = 21 + (
        losses._KIND_CAL_STEP_EXTRA_DIM if model.use_kind_calibration_features else 0
    )
    pool_std_off = pool_mean_off + f_cand

    crossed_k_buf = np.empty((b_tot, k_val), dtype=np.float32)
    hold_bits_buf = np.empty((b_tot,), dtype=np.int64)
    is_last_buf = np.empty((b_tot,), dtype=np.int64)
    gt_legal_flags = [False] * b_tot

    was_training = model.training
    model.eval()
    try:
        alpha_f = float(model.alpha.item())
        hidden: torch.Tensor | None = None
        b_act = b_tot
        prev_b_act = b_tot
        for t in range(t_max):
            while b_act > 0 and lengths[b_act - 1] <= t:
                b_act -= 1
            if b_act == 0:
                break
            if hidden is not None and b_act < prev_b_act:
                hidden = hidden[:, :b_act, :]
            prev_b_act = b_act

            for r_i in range(b_act):
                hb = hold_bits_arr[r_i]
                is_last_i = 1 if t == lengths[r_i] - 1 else 0
                hold_bits_buf[r_i] = hb
                is_last_buf[r_i] = is_last_i
                b_val = float(beats_list[r_i][t])
                t_val = float(times_list[r_i][t])
                crossed_k_buf[r_i] = meta_stacker.step_crossed_row(
                    foot_states[r_i], b_val, t_val
                )[top_idx_list[r_i][t]]
                gt_c = int(gt_list[r_i][t])
                gt_ok = 0 <= gt_c < constants.N_ARROW_CLASSES and bool(
                    valid_lut_cpu[hb, is_last_i, 0, gt_c]
                )
                gt_legal_flags[r_i] = gt_ok
                if not gt_ok:
                    masked_targets[r_i][t] = -100

            hb_t = torch.from_numpy(hold_bits_buf[:b_act]).to(device)
            il_t = torch.from_numpy(is_last_buf[:b_act]).to(device)
            crossed_k_t = torch.from_numpy(crossed_k_buf[:b_act]).to(device)

            legal_t = valid_lut_gpu[hb_t, il_t]
            top_idx_t = b_top_idx_gpu[:b_act, t]
            cand_valid_t = torch.gather(legal_t, -1, top_idx_t)
            b_cand_valid_gpu[:b_act, t] = cand_valid_t

            cand_step = b_cand_gpu[:b_act, t]
            cand_step[:, :, valid_col] = cand_valid_t.float()
            cand_step[:, :, crossed_col] = crossed_k_t

            dyn_2 = cand_step[:, :, valid_col : crossed_col + 1]
            tw_t = b_top_w_gpu[:b_act, t].unsqueeze(-1)
            p_mean = (tw_t * dyn_2).sum(dim=1)
            p_var = (tw_t * (dyn_2 - p_mean.unsqueeze(1)) ** 2).sum(dim=1)
            p_std = torch.sqrt(p_var.clamp(min=0.0) + 1e-6)

            step_step = b_step_gpu[:b_act, t]
            step_step[:, 12:16] = hold_vec_lut_gpu[hb_t]
            step_step[
                :, pool_mean_off + valid_col : pool_mean_off + crossed_col + 1
            ] = p_mean
            step_step[:, pool_std_off + valid_col : pool_std_off + crossed_col + 1] = (
                p_std
            )

            delta_z, hidden = model.forward_step(
                b_base_k_gpu[:b_act, t],
                cand_step,
                step_step,
                hidden=hidden,
                cand_valid_mask=cand_valid_t,
            )
            step_l = b_base_full_gpu[:b_act, t] * alpha_f
            step_l = step_l.scatter_add(-1, top_idx_t, delta_z)
            masked_l = step_l.masked_fill(~legal_t, -1e9)

            if sample_stochastic:
                masked_np = masked_l.float().detach().cpu().numpy()
                pred_codes: list[int] = []
                for r_i in range(b_act):
                    row_l = masked_np[r_i]
                    shifted = row_l - float(np.max(row_l))
                    probs = np.exp(shifted)
                    p_sum = float(probs.sum())
                    if p_sum > 0.0 and np.isfinite(p_sum):
                        pred_codes.append(
                            int(rng.choice(constants.N_ARROW_CLASSES, p=probs / p_sum))
                        )
                    else:
                        pred_codes.append(int(np.argmax(row_l)))
            else:
                pred_codes = [int(c) for c in masked_l.argmax(dim=-1).tolist()]

            for r_i in range(b_act):
                chosen = (
                    pred_codes[r_i]
                    if (bool(use_pred_list[r_i][t]) or not gt_legal_flags[r_i])
                    else int(gt_list[r_i][t])
                )
                if 0 <= chosen < constants.N_ARROW_CLASSES:
                    hold_bits_arr[r_i] = int(
                        hold_next_lut_cpu[hold_bits_arr[r_i], chosen]
                    )
                foot_states[r_i] = hold_state.update_foot_stance_state(
                    foot_states[r_i],
                    chosen,
                    float(beats_list[r_i][t]),
                    float(times_list[r_i][t]),
                )
    finally:
        if was_training:
            model.train()

    results: list[dict[str, Any]] = [{} for _ in range(b_tot)]
    if return_cpu:
        top_idx_out = b_top_idx_gpu.detach().cpu().numpy()
        base_k_out = b_base_k_gpu.detach().cpu().numpy()
        cand_out = b_cand_gpu.detach().cpu().numpy()
        step_out = b_step_gpu.detach().cpu().numpy()
        valid_out = b_cand_valid_gpu.detach().cpu().numpy()
        base_full_out = b_base_full_gpu.detach().cpu().numpy()
        for r_i, orig_idx in enumerate(order):
            ln = lengths[r_i]
            results[orig_idx] = {
                "top_idx": top_idx_out[r_i, :ln].copy(),
                "base_lp_topk": base_k_out[r_i, :ln].copy(),
                "cand_xf": cand_out[r_i, :ln].copy(),
                "step_xf": step_out[r_i, :ln].copy(),
                "cand_valid": valid_out[r_i, :ln].copy(),
                "base_lp_full": base_full_out[r_i, :ln].copy(),
                "targets": masked_targets[r_i],
                "traj_weights": specs[orig_idx].traj_w,
            }
    else:
        for r_i, orig_idx in enumerate(order):
            ln = lengths[r_i]
            results[orig_idx] = {
                "top_idx": b_top_idx_gpu[r_i, :ln],
                "base_lp_topk": b_base_k_gpu[r_i, :ln],
                "cand_xf": b_cand_gpu[r_i, :ln],
                "step_xf": b_step_gpu[r_i, :ln],
                "cand_valid": b_cand_valid_gpu[r_i, :ln],
                "base_lp_full": b_base_full_gpu[r_i, :ln],
                "targets": torch.from_numpy(masked_targets[r_i]).to(
                    device=device, dtype=torch.long
                ),
                "traj_weights": torch.from_numpy(
                    np.asarray(specs[orig_idx].traj_w, dtype=np.float32)
                ).to(device=device),
            }
    return results


@torch.no_grad()
def build_rollout_chart_item(
    model: meta_stacker.CausalEnsembleMetaStacker,
    per_model_logits: list[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    scheduled_sampling_prob: float,
    rng: np.random.Generator,
    sample_stochastic: bool = False,
    hold_span_bonus: float = 0.0,
    stage1_jitter_cfg: losses.Stage1JitterConfig | None = None,
) -> dict[str, np.ndarray]:
    """Generate a causal rollout-mixed training item using ``model`` predictions.

    Optionally perturbs onset timings and drops/inserts onsets via
    ``stage1_jitter_cfg``, then steps causally, advancing ``holding`` and
    ``foot_state`` from ``model``'s own legal predictions with probability
    ``scheduled_sampling_prob`` and from ground truth otherwise. Any step where
    the ground-truth arrow code is missing (``-100``) or illegal under the
    rollout hold state is masked with ``-100``.

    Args:
        model: Current :class:`CausalEnsembleMetaStacker` in eval mode.
        per_model_logits: List of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        scheduled_sampling_prob: Probability in ``[0.0, 1.0]`` of advancing state
            with the model's predicted action at each step.
        rng: NumPy random generator for jitter and scheduled-sampling draws.
        sample_stochastic: If True, sample from masked softmax probabilities;
            otherwise take masked argmax.
        hold_span_bonus: Optional hold-span trajectory bonus for target weights.
        stage1_jitter_cfg: Optional Stage-1 timing/onset perturbation config.

    Returns:
        Dictionary matching ``train_selection_meta_stacker.py`` item schema with
        rollout-perturbed ``cand_xf``, ``step_xf``, ``cand_valid``, ``targets``,
        and ``traj_weights``.
    """
    eff_logits, eff_chart, has_structural_changes = jitter.apply_stage1_chart_jitter(
        per_model_logits,
        chart,
        jitter_cfg=stage1_jitter_cfg,
        rng=rng,
    )
    n_steps = int(eff_chart.n_steps)
    gt_codes = np.asarray(eff_chart.arrow_codes, dtype=np.int64)
    traj_w = losses.compute_trajectory_step_weights(
        gt_codes, hold_span_bonus=hold_span_bonus
    )
    ss_prob = min(max(float(scheduled_sampling_prob), 0.0), 1.0)
    has_invalid_gt = bool(
        np.any((gt_codes < 0) | (gt_codes >= constants.N_ARROW_CLASSES))
    )

    if n_steps == 0 or (
        ss_prob <= 0.0 and not has_structural_changes and not has_invalid_gt
    ):
        top_idx, base_lp_k, cand_xf, step_xf, cand_valid, base_lp_full = (
            meta_stacker.build_chart_cand_features(
                eff_logits,
                eff_chart,
                weights=model.weights,
                model_families=model.model_families,
                model_backbones=model.model_backbones,
                use_kind_calibration_features=model.use_kind_calibration_features,
                top_k=model.top_k,
                scores_are_logits=True,
            )
        )
        return {
            "top_idx": top_idx,
            "base_lp_topk": base_lp_k,
            "cand_xf": cand_xf,
            "step_xf": step_xf,
            "cand_valid": cand_valid,
            "base_lp_full": base_lp_full,
            "targets": gt_codes,
            "traj_weights": traj_w,
        }

    static = meta_stacker.build_chart_static_features(
        eff_logits,
        eff_chart,
        weights=model.weights,
        model_families=model.model_families,
        model_backbones=model.model_backbones,
        use_kind_calibration_features=model.use_kind_calibration_features,
        top_k=model.top_k,
        scores_are_logits=True,
    )
    use_pred_mask = (
        rng.random(n_steps) < ss_prob
        if ss_prob > 0.0
        else np.zeros((n_steps,), dtype=bool)
    )
    return run_batched_rollout(
        model,
        [
            _RolloutChartSpec(
                static=static,
                chart=eff_chart,
                gt_codes=gt_codes,
                traj_w=traj_w,
                use_pred_mask=use_pred_mask,
            )
        ],
        sample_stochastic=sample_stochastic,
        rng=rng,
        return_cpu=True,
    )[0]
