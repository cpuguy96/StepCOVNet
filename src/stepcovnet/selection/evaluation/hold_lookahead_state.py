"""Shared cache slicing and beam-state helpers for hold-state lookahead."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet.selection import config, constants, hold_state
from stepcovnet.selection.evaluation import hold_lookahead_core, sampling

_NON_BATCH_CACHE_KEYS: frozenset[str] = frozenset(
    {
        "step_pos",
        "cross_rel_tables",
        "cross_k_arange",
        "cross_max_q",
        "max_cache_len",
        "pos_offset",
        "static_cache",
        "cross_kv_shared",
        "prefill_snapshot",
    }
)

_STREAM_CACHE_KEYS: frozenset[str] = frozenset(
    {
        "pre_states",
        "cross_interleaved_states",
        "post_states",
        "pre_cross_kv",
        "cross_self_kv",
        "post_cross_kv",
        "attn_kv_caches",
        "layer_states",
    }
)

_CROSS_SHARED_CACHE_KEYS: frozenset[str] = frozenset(
    {
        "cross_kv",
        "mem_mask_streams",
        "mem_bias_streams",
    }
)


def _gather_tensor_or_nested(
    val: Any,
    idx_t: torch.Tensor,
    *,
    batch_dim: int = 0,
) -> Any:
    """Recursively gather tensors along ``batch_dim`` without aliasing."""
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        if val.ndim <= batch_dim:
            return val
        return val.index_select(batch_dim, idx_t).contiguous()
    if isinstance(val, tuple):
        return tuple(
            _gather_tensor_or_nested(v, idx_t, batch_dim=batch_dim) for v in val
        )
    if isinstance(val, list):
        return [_gather_tensor_or_nested(v, idx_t, batch_dim=batch_dim) for v in val]
    if isinstance(val, dict):
        return {
            k: _gather_tensor_or_nested(v, idx_t, batch_dim=batch_dim)
            for k, v in val.items()
        }
    return val


def gather_freerun_cache(
    model: nn.Module,
    experiment: config.SelectionExperimentConfig,
    cache: dict[str, Any],
    row_indices: Sequence[int] | np.ndarray,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Gather batch rows ``row_indices`` from a dynamic ``freerun_cache``.

    Supports all 7 Stage-2 model families (``DDC``, ``DDCL``, ``ITGPT``, ``GLA``,
    ``K4_GLA``, ``K4_ITGPT``, ``K4_DDCL``), keeping 4-stream Klein-4 caches and
    shared cross-attention KVs aligned.

    Args:
        model: Selection model owning ``cache``.
        experiment: Matching experiment configuration.
        cache: Dynamic ``freerun_cache`` dictionary (``static_cache=False``).
        row_indices: Batch indices in ``0 .. B_src - 1`` to gather/replicate.
        device: Target compute device.

    Returns:
        New dynamic ``freerun_cache`` dictionary for the gathered beams.

    Raises:
        ValueError: If ``cache`` is a static in-place buffer cache.
    """
    if bool(cache.get("static_cache", False)):
        raise ValueError(
            "gather_freerun_cache requires dynamic freerun_cache (static_cache=False)"
        )
    _ = model
    idx_np = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    idx_b = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
    is_k4 = experiment.model.model_type in constants.EXACT_K4_MODEL_TYPES
    if is_k4:
        idx_4_np = (
            idx_np[:, None] * 4 + np.arange(4, dtype=np.int64)[None, :]
        ).reshape(-1)
        idx_stream = torch.from_numpy(idx_4_np).to(device=device, dtype=torch.long)
    else:
        idx_stream = idx_b
    cross_shared = bool(cache.get("cross_kv_shared", False))
    out: dict[str, Any] = {}
    for key, val in cache.items():
        if key in _NON_BATCH_CACHE_KEYS:
            out[key] = val
        elif key == "lstm_hidden":
            out[key] = _gather_tensor_or_nested(val, idx_stream, batch_dim=1)
        elif key in _STREAM_CACHE_KEYS:
            out[key] = _gather_tensor_or_nested(val, idx_stream, batch_dim=0)
        elif key in _CROSS_SHARED_CACHE_KEYS:
            out[key] = _gather_tensor_or_nested(
                val, idx_b if cross_shared else idx_stream, batch_dim=0
            )
        else:
            out[key] = _gather_tensor_or_nested(val, idx_b, batch_dim=0)
    return out


def beam_row_decoding_params(
    rd: dict[str, Any] | None,
    *,
    hold_start_bias: float,
    repetition_penalty_base: float,
    hold_chain_penalty: float,
    crossover_penalty: float,
    doublestep_penalty: float,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    note_kind_temperature: float,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
) -> tuple[float, float, float, float, float, float, float, float, str, float, float]:
    """Resolve per-chart decoding parameters from optional ``rd`` override."""
    if rd is None:
        return (
            hold_start_bias,
            repetition_penalty_base,
            hold_chain_penalty,
            crossover_penalty,
            doublestep_penalty,
            s1_hold_prior_alpha,
            s1_hold_prior_center,
            note_kind_temperature,
            s1_hold_prior_jump_guard,
            s1_hold_end_alpha,
            s1_hold_end_center,
        )
    return (
        float(rd.get("hold_start_bias", hold_start_bias)),
        float(rd.get("repetition_penalty_base", repetition_penalty_base)),
        float(rd.get("hold_chain_penalty", hold_chain_penalty)),
        float(rd.get("crossover_penalty", crossover_penalty)),
        float(rd.get("doublestep_penalty", doublestep_penalty)),
        float(rd.get("s1_hold_prior_alpha", s1_hold_prior_alpha)),
        float(rd.get("s1_hold_prior_center", s1_hold_prior_center)),
        float(rd.get("note_kind_temperature", note_kind_temperature)),
        str(rd.get("s1_hold_prior_jump_guard", s1_hold_prior_jump_guard)),
        float(rd.get("s1_hold_end_alpha", s1_hold_end_alpha)),
        float(rd.get("s1_hold_end_center", s1_hold_end_center)),
    )


def score_chart_step_logprobs(
    raw_logits: np.ndarray,
    *,
    chart: Any,
    t_idx: int,
    n_steps: int,
    generated: list[int],
    holding: np.ndarray,
    foot_state: hold_state.FootStanceState,
    rate_ctrl: sampling.NoteKindRateController | None,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float,
    crossover_penalty: float,
    doublestep_penalty: float,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    note_kind_temperature: float,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    precomputed_legal_mask: np.ndarray | None = None,
    precomputed_crossed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score one step's logits with rate control, guards, and legality mask."""
    is_last = t_idx == n_steps - 1
    legal = (
        precomputed_legal_mask
        if precomputed_legal_mask is not None
        else (
            hold_state.valid_action_mask(holding, is_last_step=is_last)
            if enforce_validity
            else np.ones((constants.N_ARROW_CLASSES,), dtype=bool)
        )
    )
    row_logits = raw_logits
    if rate_ctrl is not None:
        row_logits = rate_ctrl.apply(
            row_logits,
            holding=holding,
            delta_beat_next=float(chart.delta_beat_next[t_idx]),
            foot_state=foot_state,
            step_beat=float(chart.beats[t_idx]),
            step_time_sec=float(chart.times_sec[t_idx]),
            legal_mask=legal if enforce_validity else None,
            precomputed_crossed_mask=precomputed_crossed_mask
            if rate_ctrl.crossover_deadband > 0.0
            else None,
            s1_hold_prob=(
                sampling.get_s1_hold_prob_at_step(chart.s1_hold_start_probs, t_idx)
                if rate_ctrl.s1_hold_rc_gate > 0.0
                else None
            ),
        )
    s1_bias = sampling.compute_s1_hold_prior_bias(
        chart.s1_hold_start_probs,
        t_idx,
        alpha=s1_hold_prior_alpha,
        center=s1_hold_prior_center,
    )
    s1_he_bias = sampling.compute_s1_hold_end_bias(
        getattr(chart, "s1_hold_end_probs", None),
        t_idx,
        holding=holding,
        alpha=s1_hold_end_alpha,
        center=s1_hold_end_center,
    )
    lv = sampling.score_step_logits(
        row_logits,
        generated=generated,
        holding=holding,
        is_last_step=is_last,
        hold_start_bias=float(hold_start_bias),
        s1_hold_prior_bias=s1_bias,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_bias=s1_he_bias,
        enforce_validity=enforce_validity,
        repetition_penalty_base=repetition_penalty_base,
        beats=chart.beats,
        t_idx=t_idx,
        hold_chain_penalty=hold_chain_penalty,
        foot_state=foot_state,
        times_sec=chart.times_sec,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        precomputed_legal_mask=legal if enforce_validity else None,
        precomputed_crossed_mask=precomputed_crossed_mask
        if crossover_penalty != 0.0
        else None,
    )
    return (
        hold_lookahead_core.log_softmax_legal(
            lv, legal, note_kind_temperature=note_kind_temperature
        ),
        legal,
    )


def clone_rate_ctrl(
    rc: sampling.NoteKindRateController | None,
) -> sampling.NoteKindRateController | None:
    """Copy a :class:`NoteKindRateController` including its NumPy arrays."""
    if rc is None:
        return None
    return copy.deepcopy(rc)


def gather_beam_caches_and_meta(
    member_prepared: Sequence[dict[str, Any]],
    caches: Sequence[dict[str, Any]],
    meta_hidden: torch.Tensor | None,
    row_indices: Sequence[int] | np.ndarray,
    *,
    device: torch.device,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    """Gather ensemble member caches and meta hidden state for ``row_indices``."""
    next_caches = [
        gather_freerun_cache(
            mp["model"],
            mp["exp"],
            c,
            row_indices,
            device=device,
        )
        for mp, c in zip(member_prepared, caches, strict=True)
    ]
    if meta_hidden is None:
        return next_caches, None
    idx_t = torch.as_tensor(row_indices, device=device, dtype=torch.long)
    return next_caches, meta_hidden[:, idx_t, :].contiguous()


def advance_beam_step_state(
    holding: np.ndarray,
    last_active_beat: np.ndarray,
    has_active: np.ndarray,
    foot_state: hold_state.FootStanceState,
    rate_ctrl: sampling.NoteKindRateController | None,
    *,
    action: int,
    beat: float,
    time_sec: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    hold_state.FootStanceState,
    sampling.NoteKindRateController | None,
]:
    """Advance hold, panel recency, foot stance, and rate controller by ``action``."""
    nh = hold_state.update_hold_state(holding, action)
    nlb, nha = hold_state.update_panel_recency_state(
        last_active_beat, has_active, action, beat
    )
    nfs = hold_state.update_foot_stance_state(foot_state, action, beat, time_sec)
    rc_c = clone_rate_ctrl(rate_ctrl)
    if rc_c is not None:
        rc_c.update(action, is_crossover=hold_state.is_crossed_stance(nfs))
    return nh, nlb, nha, nfs, rc_c
