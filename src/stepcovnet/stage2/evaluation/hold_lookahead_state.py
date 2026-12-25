"""Shared cache slicing and beam-state helpers for hold-state lookahead."""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet.stage2 import config, constants, hold_state, playability
from stepcovnet.stage2.evaluation import hold_lookahead_core, sampling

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


def _plan_static_kv_slots(
    step_of_slot: torch.Tensor,
    max_cache_len: int | None,
    slot_plan_cache: dict[
        tuple[int, int, int | None], tuple[torch.Tensor | None, int | None, int]
    ]
    | None = None,
) -> tuple[torch.Tensor | None, int | None, int]:
    """Return ``(ordered_slots, contig_s0, n_ord)`` for one ring-buffer pointer."""
    eff_max = (
        int(max_cache_len)
        if max_cache_len is not None and int(max_cache_len) > 0
        else None
    )
    ck = (id(step_of_slot), int(step_of_slot.data_ptr()), eff_max)
    if slot_plan_cache is not None:
        cached = slot_plan_cache.get(ck)
        if cached is not None:
            return cached
    valid_idx = torch.nonzero(step_of_slot >= 0, as_tuple=False).squeeze(-1)
    if int(valid_idx.numel()) == 0:
        plan: tuple[torch.Tensor | None, int | None, int] = (None, None, 0)
    else:
        order = torch.argsort(step_of_slot.index_select(0, valid_idx))
        ordered_slots = valid_idx.index_select(0, order)
        if eff_max is not None and int(ordered_slots.numel()) > eff_max:
            ordered_slots = ordered_slots[-eff_max:]
        n_ord = int(ordered_slots.numel())
        if n_ord == 1 or bool(torch.all(ordered_slots[1:] - ordered_slots[:-1] == 1)):
            plan = (ordered_slots, int(ordered_slots[0].item()), n_ord)
        else:
            plan = (ordered_slots, None, n_ord)
    if slot_plan_cache is not None:
        slot_plan_cache[ck] = plan
    return plan


def _extract_dynamic_kv_from_static(
    entry: Any,
    idx_stream: torch.Tensor,
    *,
    max_cache_len: int | None = None,
    shared_step_of_slot: torch.Tensor | None = None,
    slot_plan_cache: dict[
        tuple[int, int, int | None], tuple[torch.Tensor | None, int | None, int]
    ]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Convert one circular static KV ring buffer into a chronological dynamic ``(k, v)``."""
    if entry is None:
        return None
    if not isinstance(entry, dict) or "step_of_slot" not in entry:
        return _gather_tensor_or_nested(entry, idx_stream, batch_dim=0)
    step_of_slot = entry["step_of_slot"]
    ordered_slots, contig_s0, n_ord = _plan_static_kv_slots(
        step_of_slot, max_cache_len, slot_plan_cache
    )
    if n_ord == 0 and shared_step_of_slot is not None:
        ordered_slots, contig_s0, n_ord = _plan_static_kv_slots(
            shared_step_of_slot, max_cache_len, slot_plan_cache
        )
    if n_ord == 0 or ordered_slots is None:
        return None
    k_key = "k_buf" if "k_buf" in entry else "k"
    v_key = "v_buf" if "v_buf" in entry else "v"
    k_buf = entry[k_key]
    v_buf = entry[v_key]
    if contig_s0 is not None:
        s_end = contig_s0 + n_ord
        k_out = k_buf[:, :, contig_s0:s_end, :].index_select(0, idx_stream).contiguous()
        v_out = v_buf[:, :, contig_s0:s_end, :].index_select(0, idx_stream).contiguous()
    elif int(idx_stream.numel()) * int(k_buf.shape[2]) <= int(k_buf.shape[0]) * n_ord:
        k_out = (
            k_buf.index_select(0, idx_stream)
            .index_select(2, ordered_slots)
            .contiguous()
        )
        v_out = (
            v_buf.index_select(0, idx_stream)
            .index_select(2, ordered_slots)
            .contiguous()
        )
    else:
        k_out = (
            k_buf.index_select(2, ordered_slots)
            .index_select(0, idx_stream)
            .contiguous()
        )
        v_out = (
            v_buf.index_select(2, ordered_slots)
            .index_select(0, idx_stream)
            .contiguous()
        )
    return (k_out, v_out)


def _extract_dynamic_layer_state(
    entry: Any,
    idx_stream: torch.Tensor,
    *,
    max_cache_len: int | None = None,
    shared_step_of_slot: torch.Tensor | None = None,
    slot_plan_cache: dict[
        tuple[int, int, int | None], tuple[torch.Tensor | None, int | None, int]
    ]
    | None = None,
) -> Any:
    """Convert one static layer state (recurrent dict or KV ring buffer) to dynamic."""
    if isinstance(entry, dict):
        if "state" in entry and isinstance(entry["state"], torch.Tensor):
            return entry["state"].index_select(0, idx_stream).contiguous()
        if "step_of_slot" in entry:
            return _extract_dynamic_kv_from_static(
                entry,
                idx_stream,
                max_cache_len=max_cache_len,
                shared_step_of_slot=shared_step_of_slot,
                slot_plan_cache=slot_plan_cache,
            )
    return _gather_tensor_or_nested(entry, idx_stream, batch_dim=0)


def _find_shared_step_of_slot(
    cache: dict[str, Any],
    *,
    max_cache_len: int | None = None,
    slot_plan_cache: dict[
        tuple[int, int, int | None], tuple[torch.Tensor | None, int | None, int]
    ]
    | None = None,
) -> torch.Tensor | None:
    """Find an active ``step_of_slot`` vector when layers share one circular pointer."""
    for key in _STREAM_CACHE_KEYS:
        val = cache.get(key)
        if not isinstance(val, list):
            continue
        for entry in val:
            if isinstance(entry, dict) and "step_of_slot" in entry:
                sos = entry["step_of_slot"]
                if isinstance(sos, torch.Tensor):
                    _, _, n_ord = _plan_static_kv_slots(
                        sos, max_cache_len, slot_plan_cache
                    )
                    if n_ord > 0:
                        return sos
    return None


def _extract_dynamic_mem_state(
    mem_s: Any,
    idx_b: torch.Tensor,
    *,
    step_idx: int | None,
) -> Any:
    """Convert a static ``CausalSongMemoryHead`` buffer dict into a dynamic 5-tuple."""
    if mem_s is None:
        return None
    if not isinstance(mem_s, dict) or not mem_s.get("static", False):
        return _gather_tensor_or_nested(mem_s, idx_b, batch_dim=0)
    if step_idx is None:
        raise ValueError(
            "step_idx is required when gathering static causal memory cache"
        )
    prev_h = mem_s["prev_h"].index_select(0, idx_b).contiguous()
    prev_aud = mem_s["prev_aud"].index_select(0, idx_b).contiguous()
    k_buf = mem_s["k_buf"]
    v_buf = mem_s["v_buf"]
    arrow_buf = mem_s["arrow_buf"]
    n_past = max(0, int(step_idx))
    if mem_s.get("has_null_slot0", False):
        n_past = min(n_past, int(arrow_buf.shape[1]), max(0, int(k_buf.shape[2]) - 1))
        k_past = k_buf[:, :, 1 : 1 + n_past, :].index_select(0, idx_b).contiguous()
        v_past = v_buf[:, :, 1 : 1 + n_past, :].index_select(0, idx_b).contiguous()
    else:
        n_past = min(n_past, int(arrow_buf.shape[1]), int(k_buf.shape[2]))
        k_past = k_buf[:, :, :n_past, :].index_select(0, idx_b).contiguous()
        v_past = v_buf[:, :, :n_past, :].index_select(0, idx_b).contiguous()
    arrow_past = arrow_buf[:, :n_past].index_select(0, idx_b).contiguous()
    return (prev_h, prev_aud, k_past, v_past, arrow_past)


def gather_freerun_cache(
    model: nn.Module,
    experiment: config.SelectionExperimentConfig,
    cache: dict[str, Any],
    row_indices: Sequence[int] | np.ndarray,
    *,
    device: torch.device,
    step_idx: int | None = None,
    precomputed_idx_b: torch.Tensor | None = None,
    precomputed_idx_stream_k4: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Gather batch rows ``row_indices`` from a dynamic or static ``freerun_cache``.

    Supports all Stage-2 model families (``DDC``, ``DDCL``, ``ITGPT``, ``GLA``,
    ``K4_GLA``, ``K4_DELTANET``, ``K4_ITGPT``, ``K4_DDCL``). When ``cache`` is
    a static CUDA Graph buffer cache (``static_cache=True``), extracts isolated
    dynamic caches (``static_cache=False``) without mutating the static buffers.

    Args:
        model: Selection model owning ``cache``.
        experiment: Matching experiment configuration.
        cache: Source ``freerun_cache`` dictionary (dynamic or static).
        row_indices: Batch indices in ``0 .. B_src - 1`` to gather/replicate.
        device: Target compute device.
        step_idx: Current main-loop step index ``t >= 0`` (required when
            converting static causal-memory caches).
        precomputed_idx_b: Optional device-resident ``int64`` batch index tensor
            shared across ensemble members.
        precomputed_idx_stream_k4: Optional device-resident ``int64`` 4-stream
            index tensor shared across K4 ensemble members.

    Returns:
        New dynamic ``freerun_cache`` dictionary (``static_cache=False``) for
        the gathered beams.
    """
    _ = model
    is_static = bool(cache.get("static_cache", False))
    idx_np = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    idx_b = (
        precomputed_idx_b
        if precomputed_idx_b is not None
        else torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
    )
    is_k4 = experiment.model.model_type in constants.EXACT_K4_MODEL_TYPES
    if is_k4:
        if precomputed_idx_stream_k4 is not None:
            idx_stream = precomputed_idx_stream_k4
        else:
            idx_4_np = (
                idx_np[:, None] * 4 + np.arange(4, dtype=np.int64)[None, :]
            ).reshape(-1)
            idx_stream = torch.from_numpy(idx_4_np).to(device=device, dtype=torch.long)
    else:
        idx_stream = idx_b
    cross_shared = bool(cache.get("cross_kv_shared", False))
    max_cache_len = cache.get("max_cache_len")
    slot_plan_cache: (
        dict[tuple[int, int, int | None], tuple[torch.Tensor | None, int | None, int]]
        | None
    ) = {} if is_static else None
    shared_step_of_slot = (
        _find_shared_step_of_slot(
            cache,
            max_cache_len=max_cache_len,
            slot_plan_cache=slot_plan_cache,
        )
        if is_static
        else None
    )
    out: dict[str, Any] = {}
    for key, val in cache.items():
        if key == "static_cache":
            out[key] = False
        elif key in _NON_BATCH_CACHE_KEYS:
            out[key] = val
        elif key == "lstm_hidden":
            out[key] = _gather_tensor_or_nested(val, idx_stream, batch_dim=1)
        elif key in _STREAM_CACHE_KEYS:
            if is_static and isinstance(val, list):
                out[key] = [
                    _extract_dynamic_layer_state(
                        entry,
                        idx_stream,
                        max_cache_len=max_cache_len,
                        shared_step_of_slot=shared_step_of_slot,
                        slot_plan_cache=slot_plan_cache,
                    )
                    for entry in val
                ]
            else:
                out[key] = _gather_tensor_or_nested(val, idx_stream, batch_dim=0)
        elif key in ("mem_state", "memory_state"):
            out[key] = (
                _extract_dynamic_mem_state(val, idx_b, step_idx=step_idx)
                if is_static
                else _gather_tensor_or_nested(val, idx_b, batch_dim=0)
            )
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
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    str,
    float,
    float,
    float,
    float,
    float,
]:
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
            s1_jump_prior_alpha,
            s1_jump_prior_center,
            streak_penalty,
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
        float(rd.get("s1_jump_prior_alpha", s1_jump_prior_alpha)),
        float(rd.get("s1_jump_prior_center", s1_jump_prior_center)),
        float(rd.get("streak_penalty", streak_penalty)),
    )


def beam_row_guard_overrides(
    rd: dict[str, Any] | None,
) -> tuple[float | None, float | None]:
    """Extract optional per-row ``(fourgram_rep_penalty, fast_jack_max_ms)`` overrides."""
    if rd is None:
        return None, None
    fg = float(rd["fourgram_rep_penalty"]) if "fourgram_rep_penalty" in rd else None
    fj_ms = (
        sampling.validate_fast_jack_max_ms(rd["fast_jack_max_ms"])
        if "fast_jack_max_ms" in rd
        else None
    )
    return fg, fj_ms


def beam_row_trill_penalty_override(
    rd: dict[str, Any] | None,
) -> float | None:
    """Extract optional per-row ``trill_penalty`` override from ``rd``."""
    if rd is None or "trill_penalty" not in rd:
        return None
    return float(rd["trill_penalty"])


def beam_row_cycle_penalty_override(
    rd: dict[str, Any] | None,
) -> float | None:
    """Extract optional per-row ``cycle_penalty`` override from ``rd``."""
    if rd is None or "cycle_penalty" not in rd:
        return None
    return float(rd["cycle_penalty"])


def beam_row_s2a_jump_logodds_override(
    rd: dict[str, Any] | None,
) -> float | None:
    """Extract optional per-row ``s2a_jump_logodds_beta`` override from ``rd``."""
    if rd is None or "s2a_jump_logodds_beta" not in rd:
        return None
    return float(rd["s2a_jump_logodds_beta"])


def beam_row_drum_repeat_override(
    rd: dict[str, Any] | None,
) -> tuple[bool, float] | None:
    """Extract optional per-row ``(enabled, jack_bonus)`` drum-repeat override."""
    return sampling.resolve_row_drum_repeat_override(rd)


def beam_row_fast_transition_overrides(
    rd: dict[str, Any] | None,
) -> tuple[float | None, float | None]:
    """Extract optional per-row ``(fast_jack_penalty, fast_jump_overlap_penalty)``."""
    if rd is None:
        return None, None
    fj = (
        sampling.validate_fast_transition_penalty(
            rd["fast_jack_penalty"], name="fast_jack_penalty"
        )
        if "fast_jack_penalty" in rd
        else None
    )
    fjo = (
        sampling.validate_fast_transition_penalty(
            rd["fast_jump_overlap_penalty"], name="fast_jump_overlap_penalty"
        )
        if "fast_jump_overlap_penalty" in rd
        else None
    )
    return fj, fjo


def _compute_chart_step_scored_logits(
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
    extreme_twist_penalty: float = 0.0,
    facing_state: sampling.TorsoFacingState | playability.BioMechState | None = None,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    s1_hold_prior_jump_guard: str,
    s1_hold_end_alpha: float,
    s1_hold_end_center: float,
    s1_jump_prior_alpha: float,
    s1_jump_prior_center: float,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE,
    streak_penalty: float,
    fourgram_rep_penalty: float | None = None,
    fast_jack_penalty: float | None = None,
    fast_jump_overlap_penalty: float | None = None,
    fast_jack_max_ms: float | None = None,
    trill_penalty: float | None = None,
    cycle_penalty: float | None = None,
    s2a_jump_logodds_beta: float | None = None,
    drum_repeat_override: tuple[bool, float] | None = None,
    precomputed_legal_mask: np.ndarray | None,
    precomputed_crossed_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pre-softmax step logits and legality mask shared by raw/beam scores."""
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
            dt_prev_sec=(
                float(chart.times_sec[t_idx] - chart.times_sec[t_idx - 1])
                if t_idx > 0
                else None
            ),
            dt_next_sec=(
                float(chart.times_sec[t_idx + 1] - chart.times_sec[t_idx])
                if t_idx + 1 < n_steps
                else None
            ),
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
    s1_jump_bias = sampling.compute_s1_jump_prior_delta(
        getattr(chart, "s1_jump_probs", None),
        t_idx,
        alpha=s1_jump_prior_alpha,
        center=s1_jump_prior_center,
    )
    with contextlib.ExitStack() as guard_stack:
        if fourgram_rep_penalty is not None:
            guard_stack.enter_context(
                sampling.fourgram_rep_guard_scope(
                    penalty=float(fourgram_rep_penalty),
                    window=sampling.get_active_fourgram_rep_guard().window,
                )
            )
        if (
            fast_jack_penalty is not None
            or fast_jump_overlap_penalty is not None
            or fast_jack_max_ms is not None
        ):
            ft_cur = sampling.get_active_fast_transition_guard()
            guard_stack.enter_context(
                sampling.fast_transition_guard_scope(
                    fast_jack_penalty=(
                        fast_jack_penalty
                        if fast_jack_penalty is not None
                        else ft_cur.fast_jack_penalty
                    ),
                    fast_jump_overlap_penalty=(
                        fast_jump_overlap_penalty
                        if fast_jump_overlap_penalty is not None
                        else ft_cur.fast_jump_overlap_penalty
                    ),
                    max_dt_sec=(
                        sampling.validate_fast_jack_max_ms(fast_jack_max_ms)
                        / sampling.fourgram_guard.MS_PER_SEC
                        if fast_jack_max_ms is not None
                        else ft_cur.max_dt_sec
                    ),
                )
            )
        if trill_penalty is not None:
            tg_cur = sampling.get_active_trill_guard()
            guard_stack.enter_context(
                sampling.trill_guard_scope(
                    penalty=float(trill_penalty),
                    min_run=tg_cur.min_run,
                    max_penalty=tg_cur.max_penalty,
                )
            )
        if cycle_penalty is not None:
            cg_cur = sampling.get_active_cycle_guard()
            guard_stack.enter_context(
                sampling.cycle_guard_scope(
                    penalty=float(cycle_penalty),
                    min_period=cg_cur.min_period,
                    max_period=cg_cur.max_period,
                    min_run=cg_cur.min_run,
                    min_extra=cg_cur.min_extra,
                    max_penalty=cg_cur.max_penalty,
                )
            )
        if s2a_jump_logodds_beta is not None:
            guard_stack.enter_context(
                sampling.s2a_jump_logodds_scope(float(s2a_jump_logodds_beta))
            )
        if drum_repeat_override is not None:
            dr_cur = sampling.get_active_drum_repeat_guard()
            guard_stack.enter_context(
                sampling.drum_repeat_guard_scope(
                    enabled=drum_repeat_override[0],
                    streak_soft_start=dr_cur.streak_soft_start,
                    streak_hard_cap=dr_cur.streak_hard_cap,
                    jack_bonus=drum_repeat_override[1],
                    min_cos_raw=dr_cur.min_cos_raw,
                    min_energy_z=dr_cur.min_energy_z,
                    min_sim_ema=dr_cur.min_sim_ema,
                    min_dt_sec=dr_cur.min_dt_sec,
                    max_dt_sec=dr_cur.max_dt_sec,
                )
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
            s1_jump_prior_bias=s1_jump_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            beats=chart.beats,
            t_idx=t_idx,
            hold_chain_penalty=hold_chain_penalty,
            foot_state=foot_state,
            times_sec=chart.times_sec,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            extreme_twist_penalty=extreme_twist_penalty,
            facing_state=facing_state,
            s2a_posteriors=getattr(chart, "stage2a_posteriors", None),
            s2a_kind_pool_weight=s2a_kind_pool_weight,
            s2a_kind_pool_mode=s2a_kind_pool_mode,
            precomputed_legal_mask=legal if enforce_validity else None,
            precomputed_crossed_mask=precomputed_crossed_mask
            if crossover_penalty != 0.0
            else None,
            streak_penalty=streak_penalty,
            motif_chart=chart,
        )
    return lv, legal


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
    extreme_twist_penalty: float = 0.0,
    facing_state: sampling.TorsoFacingState | playability.BioMechState | None = None,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    note_kind_temperature: float,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    fourgram_rep_penalty: float | None = None,
    fast_jack_penalty: float | None = None,
    fast_jump_overlap_penalty: float | None = None,
    fast_jack_max_ms: float | None = None,
    trill_penalty: float | None = None,
    cycle_penalty: float | None = None,
    s2a_jump_logodds_beta: float | None = None,
    drum_repeat_override: tuple[bool, float] | None = None,
    precomputed_legal_mask: np.ndarray | None = None,
    precomputed_crossed_mask: np.ndarray | None = None,
    raw_out: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score one step's logits with rate control, guards, and legality mask."""
    lv, legal = _compute_chart_step_scored_logits(
        raw_logits,
        chart=chart,
        t_idx=t_idx,
        n_steps=n_steps,
        generated=generated,
        holding=holding,
        foot_state=foot_state,
        rate_ctrl=rate_ctrl,
        hold_start_bias=hold_start_bias,
        enforce_validity=enforce_validity,
        repetition_penalty_base=repetition_penalty_base,
        hold_chain_penalty=hold_chain_penalty,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        extreme_twist_penalty=extreme_twist_penalty,
        facing_state=facing_state,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_jump_prior_alpha=s1_jump_prior_alpha,
        s1_jump_prior_center=s1_jump_prior_center,
        s2a_kind_pool_weight=s2a_kind_pool_weight,
        s2a_kind_pool_mode=s2a_kind_pool_mode,
        streak_penalty=streak_penalty,
        fourgram_rep_penalty=fourgram_rep_penalty,
        fast_jack_penalty=fast_jack_penalty,
        fast_jump_overlap_penalty=fast_jump_overlap_penalty,
        fast_jack_max_ms=fast_jack_max_ms,
        trill_penalty=trill_penalty,
        cycle_penalty=cycle_penalty,
        s2a_jump_logodds_beta=s2a_jump_logodds_beta,
        drum_repeat_override=drum_repeat_override,
        precomputed_legal_mask=precomputed_legal_mask,
        precomputed_crossed_mask=precomputed_crossed_mask,
    )
    beam_lp = hold_lookahead_core.log_softmax_legal(
        lv, legal, note_kind_temperature=note_kind_temperature
    )
    if raw_out is not None:
        if abs(float(note_kind_temperature) - 1.0) <= 1e-12:
            raw_out.append(beam_lp)
        else:
            raw_out.append(
                hold_lookahead_core.log_softmax_legal(
                    lv, legal, note_kind_temperature=1.0
                )
            )
    return beam_lp, legal


def clone_rate_ctrl(
    rc: sampling.NoteKindRateController | None,
) -> sampling.NoteKindRateController | None:
    """Copy a :class:`NoteKindRateController` including its NumPy arrays."""
    if rc is None:
        return None
    if type(rc) is sampling.NoteKindRateController:
        cloned = copy.copy(rc)
        cloned.active_holds = rc.active_holds.copy()
        cloned.taps_while_held = rc.taps_while_held.copy()
        return cloned
    return copy.deepcopy(rc)


def validate_hold_lookahead_top_m(hold_lookahead_top_m: int) -> int:
    """Validate surrogate member count ``M >= 0`` for lookahead rollouts."""
    if isinstance(hold_lookahead_top_m, bool) or int(hold_lookahead_top_m) < 0:
        raise ValueError(
            f"hold_lookahead_top_m must be an integer >= 0, got {hold_lookahead_top_m!r}"
        )
    return int(hold_lookahead_top_m)


def select_lookahead_surrogate_members(
    weights: Sequence[float],
    top_m: int,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Select top-``M`` highest-weight ensemble members and renormalize weights.

    When ``top_m == 0`` or ``top_m >= len(weights)``, returns all member
    indices and original weights unchanged for exact backward parity.
    """
    m_val = validate_hold_lookahead_top_m(top_m)
    m_cnt = len(weights)
    if m_cnt == 0:
        raise ValueError("weights must be non-empty")
    if m_val == 0 or m_val >= m_cnt:
        return tuple(range(m_cnt)), tuple(float(w) for w in weights)
    ranked = sorted(range(m_cnt), key=lambda i: (-float(weights[i]), i))
    chosen = tuple(sorted(ranked[:m_val]))
    w_sub = [max(0.0, float(weights[i])) for i in chosen]
    total = sum(w_sub)
    if total > 0.0:
        w_norm = tuple(w / total for w in w_sub)
    else:
        w_norm = tuple(1.0 / float(m_val) for _ in chosen)
    return chosen, w_norm


def gather_beam_caches_and_meta(
    member_prepared: Sequence[dict[str, Any]],
    caches: Sequence[dict[str, Any]],
    meta_hidden: torch.Tensor | None,
    row_indices: Sequence[int] | np.ndarray,
    *,
    device: torch.device,
    step_idx: int | None = None,
    member_indices: Sequence[int] | None = None,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    """Gather ensemble member caches and meta hidden state for ``row_indices``."""
    if member_indices is None:
        pairs = list(zip(member_prepared, caches, strict=True))
    elif len(caches) == len(member_indices):
        pairs = list(
            zip((member_prepared[mi] for mi in member_indices), caches, strict=True)
        )
    else:
        pairs = list(
            zip(
                (member_prepared[mi] for mi in member_indices),
                (caches[mi] for mi in member_indices),
                strict=True,
            )
        )
    idx_np = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    idx_b = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
    need_k4 = any(
        mp["exp"].model.model_type in constants.EXACT_K4_MODEL_TYPES for mp, _ in pairs
    )
    idx_stream_k4 = (
        torch.from_numpy(
            (idx_np[:, None] * 4 + np.arange(4, dtype=np.int64)[None, :]).reshape(-1)
        ).to(device=device, dtype=torch.long)
        if need_k4
        else None
    )
    next_caches = [
        gather_freerun_cache(
            mp["model"],
            mp["exp"],
            c,
            idx_np,
            device=device,
            step_idx=step_idx,
            precomputed_idx_b=idx_b,
            precomputed_idx_stream_k4=idx_stream_k4,
        )
        for mp, c in pairs
    ]
    if meta_hidden is None:
        return next_caches, None
    return next_caches, meta_hidden[:, idx_b, :].contiguous()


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
