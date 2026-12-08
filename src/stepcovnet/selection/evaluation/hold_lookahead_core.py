"""Core constrained hold-state lookahead DP and Minimum Bayes Risk (MBR) math."""

from __future__ import annotations

import numpy as np

from stepcovnet.selection import constants, hold_state
from stepcovnet.selection.evaluation import sampling


def _build_next_hold_bits_lut() -> np.ndarray:
    """Precompute read-only ``(16, 256)`` hold-state bitmask transitions."""
    lut = np.zeros((16, constants.N_ARROW_CLASSES), dtype=np.int64)
    digits = constants.ARROW_TO_DIGITS
    for hold_bits in range(16):
        for code in range(constants.N_ARROW_CLASSES):
            nxt = hold_bits
            for col in range(constants.N_PANELS):
                d = int(digits[code, col])
                if d == 2:
                    nxt |= 1 << col
                elif d == 3:
                    nxt &= ~(1 << col)
            lut[hold_bits, code] = nxt
    lut.setflags(write=False)
    return lut


NEXT_HOLD_BITS_LUT: np.ndarray = _build_next_hold_bits_lut()

_ALL_ARROW_CLASSES_MASK: np.ndarray = np.ones((constants.N_ARROW_CLASSES,), dtype=bool)
_ALL_ARROW_CLASSES_MASK.setflags(write=False)


def hold_bits_from_array(holding: np.ndarray) -> int:
    """Convert a length-4 hold indicator vector into a ``0..15`` bitmask."""
    return (
        (1 if float(holding[0]) > 0.5 else 0)
        | (2 if float(holding[1]) > 0.5 else 0)
        | (4 if float(holding[2]) > 0.5 else 0)
        | (8 if float(holding[3]) > 0.5 else 0)
    )


def array_from_hold_bits(hold_bits: int) -> np.ndarray:
    """Convert a ``0..15`` hold bitmask into a length-4 float32 indicator array."""
    hb = int(hold_bits)
    return np.array(
        [
            1.0 if (hb & 1) else 0.0,
            1.0 if (hb & 2) else 0.0,
            1.0 if (hb & 4) else 0.0,
            1.0 if (hb & 8) else 0.0,
        ],
        dtype=np.float32,
    )


def log_softmax_legal(
    logits: np.ndarray,
    legal_mask: np.ndarray,
    *,
    note_kind_temperature: float = 1.0,
) -> np.ndarray:
    """Compute normalized log-probabilities restricted to ``legal_mask``.

    Args:
        logits: Score array of shape ``(..., 256)``.
        legal_mask: Boolean mask of legal classes matching ``logits.shape``.
        note_kind_temperature: Optional independent note-kind temperature ``T_nk``.

    Returns:
        Float64 log-probability array of shape ``logits.shape`` with ``-1e9``
        at illegal or non-finite entries.
    """
    arr = np.asarray(logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    finite = mask & np.isfinite(arr) & (arr > -1e8)
    safe = np.where(finite, arr, -1e9)
    max_v = np.max(safe, axis=-1, keepdims=True)
    probs = np.where(finite, np.exp(safe - max_v), 0.0)
    totals = np.sum(probs, axis=-1, keepdims=True)
    valid_row = np.isfinite(totals) & (totals > 0.0)
    probs = np.where(valid_row, probs / np.maximum(totals, 1e-30), 0.0)
    t_nk = sampling.validate_note_kind_temperature(note_kind_temperature)
    if abs(t_nk - 1.0) > 1e-12:
        if probs.ndim == 1:
            probs = _apply_note_kind_temp_1d(probs, t_nk)
        else:
            for i in range(probs.shape[0]):
                probs[i] = _apply_note_kind_temp_1d(probs[i], t_nk)
    out = np.full(arr.shape, -1e9, dtype=np.float64)
    pos = finite & (probs > 0.0)
    out[pos] = np.log(np.clip(probs[pos], 1e-12, 1.0))
    return out


def _apply_note_kind_temp_1d(probs: np.ndarray, t_nk: float) -> np.ndarray:
    """Apply note-kind softmax temperature ``t_nk`` to a normalized 1D dist."""
    kind_probs = sampling._scale_kind_probs(sampling.NOTE_KIND_MASK_MAT @ probs, t_nk)
    factored = np.zeros_like(probs)
    for k_i, class_idx in enumerate(sampling._NOTE_KIND_CLASS_ARRAYS):
        k_mass = float(kind_probs[k_i])
        if k_mass <= 0.0:
            continue
        sub = probs[class_idx]
        sub_sum = float(sub.sum())
        if np.isfinite(sub_sum) and sub_sum > 0.0:
            factored[class_idx] = k_mass * (sub / sub_sum)
    total = float(factored.sum())
    if np.isfinite(total) and total > 0.0:
        return factored / total
    return probs


def select_lookahead_candidates(
    log_probs: np.ndarray,
    legal_mask: np.ndarray,
    hold_bits: int,
    *,
    beam_width: int,
    diverse_hold_states: bool = False,
) -> np.ndarray:
    """Select up to ``beam_width`` legal candidate actions ordered descending.

    Args:
        log_probs: 1D float64 log-probabilities of shape ``(256,)``.
        legal_mask: 1D boolean legality mask of shape ``(256,)``.
        hold_bits: Active 4-panel hold bitmask ``0..15``.
        beam_width: Maximum number of candidates ``K >= 1``.
        diverse_hold_states: When True, pick the top-scoring legal action per
            distinct next hold state before taking top-``K``.

    Returns:
        1D int64 array of candidate arrow class IDs ordered by score descending.
    """
    k = max(1, int(beam_width))
    legal_idx = np.flatnonzero(legal_mask)
    if legal_idx.size == 0:
        return np.array([int(np.argmax(log_probs))], dtype=np.int64)
    if legal_idx.size <= k and not diverse_hold_states:
        order = np.argsort(-log_probs[legal_idx], kind="mergesort")
        return legal_idx[order].astype(np.int64)
    if not diverse_hold_states:
        sub = log_probs[legal_idx]
        top_local = np.argpartition(-sub, k - 1)[:k]
        cand = legal_idx[top_local]
        order = np.argsort(-log_probs[cand], kind="mergesort")
        return cand[order].astype(np.int64)

    order = np.argsort(-log_probs[legal_idx], kind="mergesort")
    sorted_legal = legal_idx[order]
    next_hb_row = NEXT_HOLD_BITS_LUT[int(hold_bits)]
    seen_hb: set[int] = set()
    chosen: list[int] = []
    for code_np in sorted_legal:
        code = int(code_np)
        nh = int(next_hb_row[code])
        if nh not in seen_hb:
            seen_hb.add(nh)
            chosen.append(code)
            if len(chosen) >= k:
                break
    return np.asarray(chosen, dtype=np.int64)


def should_trigger_lookahead(
    log_probs: np.ndarray,
    candidates: np.ndarray,
    hold_bits: int,
    *,
    is_last_step: bool,
    margin_gate: float = 0.0,
) -> bool:
    """Return True when hold-state lookahead should evaluate ``candidates``.

    Args:
        log_probs: 1D log-probability vector of shape ``(256,)``.
        candidates: Candidate arrow IDs sorted descending by ``log_probs``.
        hold_bits: Active hold bitmask prior to the step.
        is_last_step: Whether this step is the final step in the chart.
        margin_gate: Finite non-negative log-prob gap gate (``0.0`` triggers
            whenever any alternative candidate alters ``next_hold_bits``).

    Returns:
        True iff multi-step lookahead should branch from ``candidates``.
    """
    if is_last_step or candidates.size < 2:
        return False
    next_hb = NEXT_HOLD_BITS_LUT[int(hold_bits), candidates]
    diff_mask = next_hb != next_hb[0]
    if not np.any(diff_mask):
        return False
    gate = float(margin_gate)
    if gate <= 0.0:
        return True
    best_sc = float(log_probs[int(candidates[0])])
    alt_sc = float(np.max(log_probs[candidates[diff_mask]]))
    return (best_sc - alt_sc) <= gate


def aggregate_mbr_or_map(
    path_scores: np.ndarray,
    first_actions: np.ndarray,
    candidates: np.ndarray,
    *,
    use_marginal: bool = True,
) -> int:
    """Aggregate lookahead trajectory scores via MBR marginalization or MAP.

    Args:
        path_scores: 1D float64 cumulative trajectory log-scores at horizon end.
        first_actions: 1D int64 root step actions aligned with ``path_scores``.
        candidates: Root candidate actions ordered descending by step-``t`` score.
        use_marginal: When True (MBR), sum ``exp(path_scores)`` grouped by root
            action; when False (MAP), pick ``first_actions[argmax(path_scores)]``.

    Returns:
        Selected root arrow class ID in ``0..255``.
    """
    if path_scores.size == 0:
        return int(candidates[0])
    if not use_marginal:
        return int(first_actions[int(np.argmax(path_scores))])
    max_sc = float(np.max(path_scores))
    weights = np.exp(np.clip(path_scores - max_sc, -80.0, 0.0))
    best_code = int(candidates[0])
    best_mass = -1.0
    for cand_np in candidates:
        cand = int(cand_np)
        mass = float(np.sum(weights[first_actions == cand]))
        if mass > best_mass:
            best_mass = mass
            best_code = cand
    return best_code


def _precompute_chart_step_logprobs(
    logits: np.ndarray,
    *,
    hold_start_bias: float,
    s1_hold_start_probs: np.ndarray | None,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    note_kind_temperature: float,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
) -> np.ndarray:
    """Vectorized static step bias + log-softmax over ``(N, 256)`` logits."""
    guard = sampling.validate_s1_hold_prior_jump_guard(s1_hold_prior_jump_guard)
    arr = np.asarray(logits, dtype=np.float64).copy()
    n = int(arr.shape[0])
    if hold_start_bias != 0.0:
        arr[:, constants.IS_HOLD_START_CLASS] += float(hold_start_bias)
    if s1_hold_start_probs is not None and float(s1_hold_prior_alpha) != 0.0:
        for t in range(min(n, int(s1_hold_start_probs.shape[0]))):
            bias = sampling.compute_s1_hold_prior_bias(
                s1_hold_start_probs,
                t,
                alpha=s1_hold_prior_alpha,
                center=s1_hold_prior_center,
            )
            if bias != 0.0:
                if guard == "none":
                    arr[t, constants.IS_HOLD_START_CLASS] += bias
                else:
                    arr[t] = sampling.apply_s1_hold_prior_with_jump_guard(
                        arr[t],
                        bias,
                        jump_guard=guard,
                    )
    finite = np.isfinite(arr) & (arr > -1e8)
    safe = np.where(finite, arr, -1e9)
    max_v = np.max(safe, axis=-1, keepdims=True)
    probs = np.where(finite, np.exp(safe - max_v), 0.0)
    totals = np.sum(probs, axis=-1, keepdims=True)
    probs = np.where(totals > 0.0, probs / np.maximum(totals, 1e-30), 0.0)
    t_nk = sampling.validate_note_kind_temperature(note_kind_temperature)
    if abs(t_nk - 1.0) > 1e-12:
        for t in range(n):
            probs[t] = _apply_note_kind_temp_1d(probs[t], t_nk)
    return np.log(np.clip(probs, 1e-12, 1.0))


def decode_logits_constrained_hold_mbr(
    logits: np.ndarray,
    *,
    horizon: int = 2,
    beam_width: int = 4,
    use_marginal: bool = True,
    margin_gate: float = 0.0,
    diverse_hold_states: bool = False,
    initial_holding: np.ndarray | None = None,
    gt_hold_states: np.ndarray | None = None,
    beats: np.ndarray | None = None,
    times_sec: np.ndarray | None = None,
    hold_start_bias: float = 0.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_probs: np.ndarray | None = None,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    repetition_penalty_base: float = 1.0,
    hold_chain_penalty: float = 0.0,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    note_kind_temperature: float = 1.0,
    enforce_validity: bool = True,
) -> np.ndarray:
    """Decode ``(N, 256)`` chart logits via constrained hold-state DP/MBR.

    Vectorizes candidate transitions across lookahead steps ``tau = t+1 .. t+H``
    while enforcing 4-panel StepMania hold-state legality (``0`` violations
    when ``gt_hold_states is None`` and ``enforce_validity=True``).

    Args:
        logits: Chart logit or log-prob array of shape ``(N, 256)``.
        horizon: Lookahead horizon ``H >= 0`` (``0`` runs greedy constrained decoding).
        beam_width: Candidate beam width ``K >= 1``.
        use_marginal: Aggregate horizon paths via MBR (True) or MAP (False).
        margin_gate: Finite non-negative log-prob gap gate (``0.0`` disables
            margin skipping whenever hold states diverge).
        diverse_hold_states: Prefer one top candidate per distinct next hold state.
        initial_holding: Optional length-4 initial active hold vector.
        gt_hold_states: Optional ``(N, 4)`` reference hold states for offline
            teacher-forced evaluation; when ``None``, tracks causal hold states.
        beats: Optional ``(N,)`` beat positions for hold-chain / stance penalties.
        times_sec: Optional ``(N,)`` timestamps in seconds for stance penalties.
        hold_start_bias: Additive logit bias on hold-start classes.
        s1_hold_start_probs: Optional ``(N,)`` Stage-1 hold-start probabilities.
        s1_hold_prior_alpha: Stage-1 hold-start prior weight.
        s1_hold_prior_center: Stage-1 hold-start prior center.
        s1_hold_prior_jump_guard: Jump-protection mode for positive Stage-1
            hold-start prior (``"none"``, ``"scale_non_jump"``, ``"gate_jump"``,
            or ``"preserve_jump_odds"``).
        repetition_penalty_base: N-gram repetition penalty base (``<= 1`` disables).
        hold_chain_penalty: Short alternating hold-chain penalty (``<= 0`` disables).
        crossover_penalty: Signed crossover logit penalty (``0.0`` disables;
            ``> 0`` penalizes, ``< 0`` boosts eligible crossed taps).
        doublestep_penalty: Hold-coincident doublestep penalty (``<= 0`` disables).
        streak_penalty: Same-panel streak penalty (``<= 0`` disables; defaults
            to ``sampling.DEFAULT_STREAK_PENALTY``).
        note_kind_temperature: Independent note-kind softmax temperature ``T_nk``.
        enforce_validity: Enforce exact 4-panel StepMania validity mask.

    Returns:
        Decoded int64 arrow codes of shape ``(N,)``.
    """
    h_val, k_val, gate_val, _ = sampling.validate_hold_lookahead_options(
        horizon,
        beam_width,
        hold_lookahead_margin=margin_gate,
        mbr_mode="mbr" if use_marginal else "map",
    )
    jump_guard = sampling.validate_s1_hold_prior_jump_guard(s1_hold_prior_jump_guard)
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim != 2 or int(arr.shape[1]) != constants.N_ARROW_CLASSES:
        raise ValueError(
            f"logits must have shape (N, {constants.N_ARROW_CLASSES}), got {arr.shape}"
        )
    n = int(arr.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int64)

    has_hist_penalties = bool(
        repetition_penalty_base > 1.0
        or hold_chain_penalty > 0.0
        or crossover_penalty != 0.0
        or doublestep_penalty > 0.0
        or streak_penalty > 0.0
        or (s1_hold_end_probs is not None and float(s1_hold_end_alpha) != 0.0)
    )
    base_lps = (
        None
        if has_hist_penalties
        else _precompute_chart_step_logprobs(
            arr,
            hold_start_bias=hold_start_bias,
            s1_hold_start_probs=s1_hold_start_probs,
            s1_hold_prior_alpha=s1_hold_prior_alpha,
            s1_hold_prior_center=s1_hold_prior_center,
            note_kind_temperature=note_kind_temperature,
            s1_hold_prior_jump_guard=jump_guard,
        )
    )
    mask_lut = hold_state._VALID_ACTION_MASK_LUT
    out = np.zeros((n,), dtype=np.int64)
    generated: list[int] = []
    cur_hb = hold_bits_from_array(initial_holding) if initial_holding is not None else 0
    cur_fs = hold_state.FootStanceState()

    def _step_score_and_mask(
        step_idx: int,
        hb_i: int,
        gen_hist: list[int],
        fs_obj: hold_state.FootStanceState,
    ) -> tuple[np.ndarray, np.ndarray]:
        is_last = step_idx == n - 1
        legal = (
            mask_lut[hb_i, 1 if is_last else 0, 0]
            if enforce_validity
            else np.ones((constants.N_ARROW_CLASSES,), dtype=bool)
        )
        if base_lps is not None:
            row_lp = np.where(legal, base_lps[step_idx], -1e9)
            return row_lp, legal
        s1_bias = sampling.compute_s1_hold_prior_bias(
            s1_hold_start_probs,
            step_idx,
            alpha=s1_hold_prior_alpha,
            center=s1_hold_prior_center,
        )
        h_arr = array_from_hold_bits(hb_i)
        s1_he_bias = sampling.compute_s1_hold_end_bias(
            s1_hold_end_probs,
            step_idx,
            holding=h_arr,
            alpha=s1_hold_end_alpha,
            center=s1_hold_end_center,
        )
        lv = sampling.score_step_logits(
            arr[step_idx],
            generated=gen_hist,
            holding=h_arr,
            is_last_step=is_last,
            hold_start_bias=float(hold_start_bias),
            s1_hold_prior_bias=s1_bias,
            s1_hold_prior_jump_guard=jump_guard,
            s1_hold_end_bias=s1_he_bias,
            enforce_validity=False,
            repetition_penalty_base=repetition_penalty_base,
            beats=beats,
            t_idx=step_idx,
            hold_chain_penalty=hold_chain_penalty,
            foot_state=fs_obj,
            times_sec=times_sec,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            precomputed_legal_mask=legal if enforce_validity else None,
            streak_penalty=streak_penalty,
        )
        full_lp = log_softmax_legal(
            lv,
            _ALL_ARROW_CLASSES_MASK,
            note_kind_temperature=note_kind_temperature,
        )
        return np.where(legal, full_lp, -1e9), legal

    for t in range(n):
        hb_t = (
            hold_bits_from_array(gt_hold_states[t])
            if gt_hold_states is not None
            else cur_hb
        )
        lp_t, legal_t = _step_score_and_mask(t, hb_t, generated, cur_fs)
        if h_val <= 0 or k_val <= 1 or t == n - 1:
            chosen = int(np.argmax(lp_t))
        else:
            cand_0 = select_lookahead_candidates(
                lp_t,
                legal_t,
                hb_t,
                beam_width=k_val,
                diverse_hold_states=diverse_hold_states,
            )
            if not should_trigger_lookahead(
                lp_t,
                cand_0,
                hb_t,
                is_last_step=(t == n - 1),
                margin_gate=gate_val,
            ):
                chosen = int(cand_0[0])
            else:
                end_t = min(n - 1, t + h_val)
                scores = lp_t[cand_0]
                beam_hb = NEXT_HOLD_BITS_LUT[hb_t, cand_0]
                first_act = cand_0.copy()
                beam_gen: list[list[int]] | None = (
                    [generated + [int(a)] for a in cand_0]
                    if has_hist_penalties
                    else None
                )
                beam_fs: list[hold_state.FootStanceState] | None = (
                    [
                        hold_state.update_foot_stance_state(
                            cur_fs,
                            int(a),
                            float(beats[t]) if beats is not None else None,
                            float(times_sec[t]) if times_sec is not None else None,
                        )
                        for a in cand_0
                    ]
                    if has_hist_penalties
                    else None
                )
                for tau in range(t + 1, end_t + 1):
                    is_last_tau = tau == n - 1
                    n_b = int(scores.shape[0])
                    if not has_hist_penalties:
                        assert base_lps is not None
                        mt = (
                            mask_lut[beam_hb, 1 if is_last_tau else 0, 0]
                            if enforce_validity
                            else np.ones((n_b, constants.N_ARROW_CLASSES), dtype=bool)
                        )
                        st = np.where(mt, base_lps[tau][None, :], -1e9)
                        top_idx = np.argpartition(-st, k_val - 1, axis=1)[:, :k_val]
                        cand_scores = scores[:, None] + np.take_along_axis(
                            st, top_idx, axis=1
                        )
                        cand_hb = NEXT_HOLD_BITS_LUT[beam_hb[:, None], top_idx]
                        cand_fa = np.broadcast_to(first_act[:, None], top_idx.shape)
                        flat_s = cand_scores.reshape(-1)
                        cap = k_val * 2 if (use_marginal and tau < end_t) else k_val
                        if flat_s.size > cap:
                            keep = np.argpartition(-flat_s, cap - 1)[:cap]
                        else:
                            keep = np.arange(flat_s.size)
                        scores = flat_s[keep]
                        beam_hb = cand_hb.reshape(-1)[keep]
                        first_act = cand_fa.reshape(-1)[keep]
                    else:
                        assert beam_gen is not None and beam_fs is not None
                        cand_s_l: list[float] = []
                        cand_hb_l: list[int] = []
                        cand_fa_l: list[int] = []
                        cand_gen_l: list[list[int]] = []
                        cand_fs_l: list[hold_state.FootStanceState] = []
                        for bi in range(n_b):
                            lp_tau, leg_tau = _step_score_and_mask(
                                tau, int(beam_hb[bi]), beam_gen[bi], beam_fs[bi]
                            )
                            c_tau = select_lookahead_candidates(
                                lp_tau,
                                leg_tau,
                                int(beam_hb[bi]),
                                beam_width=k_val,
                                diverse_hold_states=False,
                            )
                            for a2_np in c_tau:
                                a2 = int(a2_np)
                                cand_s_l.append(float(scores[bi]) + float(lp_tau[a2]))
                                cand_hb_l.append(
                                    int(NEXT_HOLD_BITS_LUT[int(beam_hb[bi]), a2])
                                )
                                cand_fa_l.append(int(first_act[bi]))
                                if tau < end_t:
                                    cand_gen_l.append(beam_gen[bi] + [a2])
                                    cand_fs_l.append(
                                        hold_state.update_foot_stance_state(
                                            beam_fs[bi],
                                            a2,
                                            float(beats[tau])
                                            if beats is not None
                                            else None,
                                            float(times_sec[tau])
                                            if times_sec is not None
                                            else None,
                                        )
                                    )
                        cand_s_arr = np.asarray(cand_s_l, dtype=np.float64)
                        cap = k_val * 2 if (use_marginal and tau < end_t) else k_val
                        if cand_s_arr.size > cap:
                            keep = np.argpartition(-cand_s_arr, cap - 1)[:cap]
                        else:
                            keep = np.arange(cand_s_arr.size)
                        scores = cand_s_arr[keep]
                        beam_hb = np.asarray(cand_hb_l, dtype=np.int64)[keep]
                        first_act = np.asarray(cand_fa_l, dtype=np.int64)[keep]
                        if tau < end_t:
                            beam_gen = [cand_gen_l[int(idx)] for idx in keep]
                            beam_fs = [cand_fs_l[int(idx)] for idx in keep]
                chosen = aggregate_mbr_or_map(
                    scores, first_act, cand_0, use_marginal=use_marginal
                )
        out[t] = chosen
        cur_hb = int(NEXT_HOLD_BITS_LUT[hb_t, chosen])
        if has_hist_penalties:
            generated.append(chosen)
            cur_fs = hold_state.update_foot_stance_state(
                cur_fs,
                chosen,
                float(beats[t]) if beats is not None else None,
                float(times_sec[t]) if times_sec is not None else None,
            )
    return out
