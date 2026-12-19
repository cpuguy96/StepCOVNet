"""Zero-training joint Stage-1 <-> Stage-2 candidate onset trajectory reranker.

Identifies active 2-bar windows with ambiguous Stage-1 slots
(``p_low < p_s1 < p_high``), builds up to ``K`` deterministic candidate onset
trajectories preserving unambiguous slots, and scores each jointly by Stage-1
Bernoulli log-odds, length-normalized Stage-2 log-prob (``gamma=0.85``), mean
negative entropy, and O(1) playability transitions from
:func:`stepcovnet.stage2.playability.step_biomech_transition`.
"""

from __future__ import annotations

import typing

import numpy as np

from stepcovnet.generator import joint_rerank_types
from stepcovnet.stage1 import constants as stage1_constants
from stepcovnet.stage2 import constants as stage2_constants
from stepcovnet.stage2 import hold_state, playability

ActiveWindow = joint_rerank_types.ActiveWindow
CandidateScoreBreakdown = joint_rerank_types.CandidateScoreBreakdown
CandidateStage2Output = joint_rerank_types.CandidateStage2Output
RerankConfig = joint_rerank_types.RerankConfig
RerankResult = joint_rerank_types.RerankResult
WindowBatchScorer = joint_rerank_types.WindowBatchScorer
WindowRerankResult = joint_rerank_types.WindowRerankResult

_SLOTS_PER_BEAT = int(stage1_constants.N_SLOTS)
_DEFAULT_CONFIG = RerankConfig()
_INDICES_32ND_MASK = np.zeros((_SLOTS_PER_BEAT,), dtype=bool)
_INDICES_32ND_MASK[list(stage1_constants.INDICES_32ND)] = True
_VALID_MASK_LUT = hold_state.valid_action_mask_table()  # (16, 2, 2, 256)
_HOLD_NEXT_LUT = hold_state.hold_bits_next_table()  # (16, 256)

__all__ = [
    "ActiveWindow",
    "CandidateScoreBreakdown",
    "CandidateStage2Output",
    "RerankConfig",
    "RerankResult",
    "WindowBatchScorer",
    "WindowRerankResult",
    "blend_surrogate_logprobs",
    "build_active_windows",
    "compute_s1_bernoulli_loglik",
    "decode_legal_window_logprobs",
    "evaluate_window_playability",
    "identify_ambiguous_slots",
    "rank_candidate_scores",
    "rerank_stage1_onsets",
    "score_candidate_joint",
    "select_top_m_surrogate_members",
]


def _flatten_probs(probs: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Validate Stage-1 probabilities and return ``(flat_float64, orig_shape)``."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] != _SLOTS_PER_BEAT:
        raise ValueError(
            f"2D probs must have {_SLOTS_PER_BEAT} slots/beat, got {arr.shape}"
        )
    if arr.ndim not in (1, 2):
        raise ValueError(f"Stage-1 probs must be 1D or 2D, got shape {arr.shape}")
    return arr.reshape(-1), arr.shape


def _validate_optional_flat(
    values: np.ndarray | None, expected_len: int, name: str, dtype: object
) -> np.ndarray | None:
    """Validate an optional 1D/2D array matching ``expected_len`` when flattened."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=dtype).reshape(-1)  # type: ignore[arg-type]
    if arr.shape[0] != expected_len:
        raise ValueError(
            f"{name} must have {expected_len} elements, got {arr.shape[0]}"
        )
    return arr


def identify_ambiguous_slots(
    probs: np.ndarray,
    *,
    config: RerankConfig = _DEFAULT_CONFIG,
    quiet_mask: np.ndarray | None = None,
    slot_db: np.ndarray | None = None,
) -> np.ndarray:
    """Return sorted global indices of eligible ambiguous Stage-1 slots.

    Args:
        probs: Stage-1 onset probabilities of shape ``(N_slots,)`` or ``(B, 48)``.
        config: Reranking configuration holding probability bounds and gates.
        quiet_mask: Optional boolean mask where ``True`` forbids toggling.
        slot_db: Optional local audio level in dB aligned with ``probs``.

    Returns:
        Sorted 1D int64 array of eligible ambiguous global slot indices.
    """
    flat, _ = _flatten_probs(probs)
    n_slots = flat.shape[0]
    eligible = np.isfinite(flat) & (flat > config.p_low) & (flat < config.p_high)
    if config.exclude_32nd and n_slots > 0:
        eligible &= ~_INDICES_32ND_MASK[
            np.arange(n_slots, dtype=np.int64) % _SLOTS_PER_BEAT
        ]
    flat_quiet = _validate_optional_flat(quiet_mask, n_slots, "quiet_mask", np.bool_)
    if flat_quiet is not None:
        eligible &= ~flat_quiet
    flat_db = _validate_optional_flat(slot_db, n_slots, "slot_db", np.float64)
    if flat_db is not None and config.quiet_gate_db is not None:
        eligible &= np.isfinite(flat_db) & (flat_db >= config.quiet_gate_db)
    return np.flatnonzero(eligible).astype(np.int64)


def _generate_window_candidates(
    base_win: np.ndarray,
    probs_win: np.ndarray,
    top_local: tuple[int, ...],
    config: RerankConfig,
) -> tuple[np.ndarray, ...]:
    """Generate unique deterministic candidate boolean masks for one window."""
    cands: list[np.ndarray] = [base_win.copy()]
    seen: set[bytes] = {base_win.tobytes()}

    def _add(mask: np.ndarray) -> None:
        if len(cands) < config.max_candidates and (key := mask.tobytes()) not in seen:
            seen.add(key)
            cands.append(mask)

    for idx in top_local:
        c = base_win.copy()
        c[idx] = not c[idx]
        _add(c)
    if config.max_candidates > 4:
        for i in range(len(top_local)):
            for j in range(i + 1, len(top_local)):
                c = base_win.copy()
                c[top_local[i]] = not c[top_local[i]]
                c[top_local[j]] = not c[top_local[j]]
                _add(c)
        all_add = base_win.copy()
        all_drop = base_win.copy()
        for idx in top_local:
            if probs_win[idx] >= config.all_add_threshold:
                all_add[idx] = True
            if probs_win[idx] < config.all_drop_threshold:
                all_drop[idx] = False
        _add(all_add)
        _add(all_drop)
        if len(cands) < config.max_candidates and len(top_local) >= 3:
            all_flip = base_win.copy()
            for idx in top_local:
                all_flip[idx] = not all_flip[idx]
            _add(all_flip)
    return tuple(cands)


def build_active_windows(
    probs: np.ndarray,
    *,
    config: RerankConfig = _DEFAULT_CONFIG,
    quiet_mask: np.ndarray | None = None,
    slot_db: np.ndarray | None = None,
) -> tuple[list[ActiveWindow], int]:
    """Partition a chart into non-overlapping 2-bar windows and build candidates.

    Args:
        probs: Stage-1 onset probabilities of shape ``(N_slots,)`` or ``(B, 48)``.
        config: Reranking configuration.
        quiet_mask: Optional boolean mask where ``True`` forbids toggling.
        slot_db: Optional local audio level in dB aligned with ``probs``.

    Returns:
        Tuple ``(active_windows, total_windows)``.
    """
    flat, _ = _flatten_probs(probs)
    n_slots = flat.shape[0]
    if n_slots == 0:
        return [], 0
    base_mask = np.isfinite(flat) & (flat >= config.threshold)
    ambig = identify_ambiguous_slots(
        flat, config=config, quiet_mask=quiet_mask, slot_db=slot_db
    )
    win_size = config.beats_per_window * _SLOTS_PER_BEAT
    total_windows = (n_slots + win_size - 1) // win_size
    if ambig.size == 0 or config.max_candidates == 1:
        return [], total_windows
    win_ids = ambig // win_size
    active: list[ActiveWindow] = []
    pos = 0
    while pos < ambig.shape[0]:
        w_idx = int(win_ids[pos])
        end = pos + 1
        while end < ambig.shape[0] and int(win_ids[end]) == w_idx:
            end += 1
        w_slots = ambig[pos:end]
        pos = end
        order = np.argsort(np.abs(flat[w_slots] - 0.5), kind="mergesort")
        top_global = w_slots[order[: config.max_ambiguous_per_window]]
        s0, s1 = w_idx * win_size, min(n_slots, (w_idx + 1) * win_size)
        top_local = tuple(int(s - s0) for s in top_global)
        cands = _generate_window_candidates(
            base_mask[s0:s1], flat[s0:s1], top_local, config
        )
        if len(cands) > 1:
            active.append(
                ActiveWindow(w_idx, s0, s1, tuple(int(s) for s in top_global), cands)
            )
    return active, total_windows


def compute_s1_bernoulli_loglik(
    probs_window: np.ndarray,
    mask_window: np.ndarray,
    *,
    eps: float = joint_rerank_types.DEFAULT_EPS,
) -> float:
    """Return exact Stage-1 Bernoulli log-likelihood over a window.

    Args:
        probs_window: 1D float probabilities aligned with the window.
        mask_window: 1D boolean candidate onset decisions for the window.
        eps: Clipping epsilon keeping probabilities strictly in ``(0, 1)``.
    """
    p = np.clip(np.asarray(probs_window, dtype=np.float64), eps, 1.0 - eps)
    return float(
        np.sum(
            np.where(np.asarray(mask_window, dtype=bool), np.log(p), np.log(1.0 - p))
        )
    )


def select_top_m_surrogate_members(
    weights: typing.Sequence[float] | np.ndarray,
    *,
    top_m: int = joint_rerank_types.DEFAULT_TOP_M_SURROGATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the top-``m`` highest-weight ensemble members deterministically.

    Args:
        weights: Non-negative ensemble member weights.
        top_m: Maximum number of surrogate members to keep.

    Returns:
        Tuple ``(member_indices, normalized_weights)`` ordered with ``mergesort``.

    Raises:
        ValueError: If ``weights`` is empty/invalid/zero-sum or ``top_m < 1``.
    """
    if top_m < 1:
        raise ValueError(f"top_m must be >= 1, got {top_m}")
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be non-empty, finite, and non-negative")
    keep = np.argsort(-w, kind="mergesort")[: min(top_m, w.size)]
    total = float(w[keep].sum())
    if total <= 0.0:
        raise ValueError("selected surrogate weights must sum > 0")
    return keep.astype(np.int64), w[keep] / total


def blend_surrogate_logprobs(
    member_logprobs: typing.Sequence[np.ndarray],
    weights: typing.Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Blend member log-probability arrays in probability space.

    Args:
        member_logprobs: Sequence of arrays with identical shape ``(..., 256)``.
        weights: Positive normalized weights matching ``member_logprobs``.

    Returns:
        Blended float64 log-probability array of the same shape.

    Raises:
        ValueError: If inputs are empty, mismatched, or invalid.
    """
    if not member_logprobs:
        raise ValueError("member_logprobs must be non-empty")
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != len(member_logprobs) or float(w.sum()) <= 0.0:
        raise ValueError("weights must match member_logprobs and sum > 0")
    w = w / float(w.sum())
    prob_sum = np.zeros_like(member_logprobs[0], dtype=np.float64)
    for lp, weight in zip(member_logprobs, w, strict=True):
        arr = np.asarray(lp, dtype=np.float64)
        if arr.shape != prob_sum.shape:
            raise ValueError(
                f"shape mismatch: expected {prob_sum.shape}, got {arr.shape}"
            )
        ex = np.exp(arr - np.max(arr, axis=-1, keepdims=True))
        prob_sum += float(weight) * (ex / np.sum(ex, axis=-1, keepdims=True))
    return np.log(np.clip(prob_sum, 1e-15, 1.0))


def decode_legal_window_logprobs(
    step_logprobs: np.ndarray,
    *,
    init_hold_bits: int = 0,
    temperature: float = 1.0,
    allow_empty: bool = False,
) -> CandidateStage2Output:
    """Greedily decode a ``(L, 256)`` log-prob array under exact hold legality.

    Args:
        step_logprobs: Stage-2 log-probabilities/logits of shape ``(L, 256)``.
        init_hold_bits: Active 4-panel hold bitmask in ``0..15`` entering window.
        temperature: Positive softmax temperature applied before normalization.
        allow_empty: Whether code ``0`` is permitted when non-empty actions exist.

    Returns:
        :class:`CandidateStage2Output` guaranteed to have ``n_illegal_holds == 0``.

    Raises:
        ValueError: If ``step_logprobs`` shape or ``temperature`` is invalid.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    arr = np.asarray(step_logprobs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != stage2_constants.N_ARROW_CLASSES:
        raise ValueError(
            f"expected shape (L, {stage2_constants.N_ARROW_CLASSES}), got {arr.shape}"
        )
    n_steps = int(arr.shape[0])
    codes = np.empty((n_steps,), dtype=np.int64)
    chosen_lps = np.empty((n_steps,), dtype=np.float64)
    entropies = np.empty((n_steps,), dtype=np.float64)
    hb, inv_t, empty_idx = (
        int(init_hold_bits) & 0xF,
        1.0 / float(temperature),
        int(allow_empty),
    )
    for t in range(n_steps):
        mask = _VALID_MASK_LUT[hb, 0, empty_idx]
        row = arr[t] * inv_t
        masked = np.where(mask, row, -np.inf)
        m_val = float(np.max(masked))
        ex = np.where(mask, np.exp(masked - m_val), 0.0)
        denom = float(np.sum(ex))
        probs = ex / denom
        lp = np.where(mask, row - (m_val + float(np.log(denom))), -np.inf)
        best = int(np.argmax(lp))
        codes[t], chosen_lps[t] = best, float(lp[best])
        vp, vlp = probs[mask], lp[mask]
        nz = vp > 0.0
        entropies[t] = max(0.0, -float(np.sum(vp[nz] * vlp[nz])))
        hb = int(_HOLD_NEXT_LUT[hb, best])
    return CandidateStage2Output(codes, chosen_lps, entropies, n_illegal_holds=0)


def evaluate_window_playability(
    arrow_codes: np.ndarray,
    *,
    init_state: playability.BioMechState,
    init_hold_bits: int,
    beats: np.ndarray | None = None,
    times: np.ndarray | None = None,
) -> tuple[playability.BioMechState, int, int, int, int]:
    """Run O(1)-per-step biomechanics and hold-legality evaluation over a window.

    Args:
        arrow_codes: Int64 arrow codes of shape ``(L,)``.
        init_state: Causal :class:`BioMechState` entering the window.
        init_hold_bits: Active 4-panel hold bitmask in ``0..15``.
        beats: Optional beat coordinates of shape ``(L,)``.
        times: Optional timestamps in seconds of shape ``(L,)``.

    Returns:
        Tuple ``(next_state, next_hold_bits, n_doublesteps, n_fast_jacks, n_illegal_holds)``.
    """
    state, hb, n_ds, n_fj, n_ill = init_state, int(init_hold_bits) & 0xF, 0, 0, 0
    codes = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    for i in range(int(codes.shape[0])):
        code = int(codes[i])
        if not 0 <= code < stage2_constants.N_ARROW_CLASSES:
            n_ill += 1
            continue
        if not bool(_VALID_MASK_LUT[hb, 0, 1, code]):
            n_ill += 1
        hb = int(_HOLD_NEXT_LUT[hb, code])
        b_val = float(beats[i]) if beats is not None else None
        t_val = float(times[i]) if times is not None else None
        state, flags = playability.step_biomech_transition(
            state, code, beat=b_val, time_sec=t_val
        )
        n_ds += int(flags.doublestep)
        n_fj += int(flags.fast_jack)
    return state, hb, n_ds, n_fj, n_ill


def score_candidate_joint(
    candidate_index: int,
    s1_log_odds: float,
    stage2_output: CandidateStage2Output,
    *,
    init_state: playability.BioMechState,
    init_hold_bits: int,
    beats: np.ndarray | None = None,
    times: np.ndarray | None = None,
    config: RerankConfig = _DEFAULT_CONFIG,
) -> tuple[CandidateScoreBreakdown, playability.BioMechState, int]:
    """Compute the joint Stage-1 + Stage-2 + entropy + playability score.

    Args:
        candidate_index: Index within ``ActiveWindow.candidates``.
        s1_log_odds: Stage-1 Bernoulli log-likelihood for this candidate.
        stage2_output: Stage-2 decoded trajectory and step statistics.
        init_state: Causal :class:`BioMechState` entering the window.
        init_hold_bits: Active 4-panel hold bitmask entering the window.
        beats: Optional beat coordinates for candidate onsets.
        times: Optional timestamps in seconds for candidate onsets.
        config: Reranking weights and normalization parameters.

    Returns:
        Tuple ``(breakdown, next_biomech_state, next_hold_bits)``.
    """
    n_steps = int(stage2_output.arrow_codes.shape[0])
    s2_norm = (
        float(np.sum(stage2_output.step_logprobs))
        / (float(n_steps) ** config.length_norm_gamma)
        if n_steps > 0
        else 0.0
    )
    neg_ent = -float(np.mean(stage2_output.step_entropies)) if n_steps > 0 else 0.0
    next_state, next_hb, n_ds, n_fj, n_ill = evaluate_window_playability(
        stage2_output.arrow_codes,
        init_state=init_state,
        init_hold_bits=init_hold_bits,
        beats=beats,
        times=times,
    )
    total_ill = max(n_ill, int(stage2_output.n_illegal_holds))
    play_reward = -float(config.play_penalty_unit) * float(n_ds + n_fj + total_ill)
    total = (
        float(s1_log_odds)
        + config.lambda_s2 * s2_norm
        + config.lambda_ent * neg_ent
        + config.lambda_play * play_reward
    )
    bd = CandidateScoreBreakdown(
        candidate_index,
        total,
        float(s1_log_odds),
        s2_norm,
        neg_ent,
        play_reward,
        n_steps,
        n_ds,
        n_fj,
        total_ill,
    )
    return bd, next_state, next_hb


def rank_candidate_scores(
    breakdowns: typing.Sequence[CandidateScoreBreakdown],
) -> np.ndarray:
    """Return candidate order via deterministic ``mergesort`` tie-breaking.

    Args:
        breakdowns: Sequence of candidate score breakdowns.

    Returns:
        Int64 order sorted by descending ``total_score``, ascending ``candidate_index``.
    """
    if not breakdowns:
        return np.zeros((0,), dtype=np.int64)
    idx_arr = np.array([b.candidate_index for b in breakdowns], dtype=np.int64)
    scores = np.array([b.total_score for b in breakdowns], dtype=np.float64)
    by_idx = np.argsort(idx_arr, kind="mergesort")
    return by_idx[np.argsort(-scores[by_idx], kind="mergesort")].astype(np.int64)


def _concat_history(
    hist_codes: list[np.ndarray],
    hist_beats: list[np.ndarray],
    hist_times: list[np.ndarray],
    *,
    include_times: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    hc = np.concatenate(hist_codes) if hist_codes else np.zeros(0, np.int64)
    hb = np.concatenate(hist_beats) if hist_beats else np.zeros(0, np.float64)
    ht = (
        (np.concatenate(hist_times) if hist_times else np.zeros(0, np.float64))
        if include_times
        else None
    )
    return hc, hb, ht


def rerank_stage1_onsets(
    probs: np.ndarray,
    scorer: WindowBatchScorer,
    *,
    config: RerankConfig = _DEFAULT_CONFIG,
    times: np.ndarray | None = None,
    slot_db: np.ndarray | None = None,
    quiet_mask: np.ndarray | None = None,
    enforce_legal: bool = True,
) -> RerankResult:
    """Rerank ambiguous Stage-1 onset windows jointly with a Stage-2 scorer.

    Args:
        probs: Stage-1 slot probabilities of shape ``(N_slots,)`` or ``(B, 48)``.
        scorer: Batched Stage-2 scorer invoked once per active 2-bar window
            and once per skipped inactive gap containing confident onsets.
        config: Reranking configuration (``max_candidates=1`` returns ``O_0``).
        times: Optional timestamps aligned with ``probs``.
        slot_db: Optional local audio level in dB aligned with ``probs``.
        quiet_mask: Optional boolean mask where ``True`` forbids toggling.
        enforce_legal: Require winner to have ``n_illegal_holds == 0``.

    Returns:
        :class:`RerankResult` preserving the input array shape.

    Raises:
        ValueError: If ``scorer`` output length mismatches or all candidates are illegal.
    """
    flat, orig_shape = _flatten_probs(probs)
    n_slots = flat.shape[0]
    flat_times = _validate_optional_flat(times, n_slots, "times", np.float64)
    base_flat = np.isfinite(flat) & (flat >= config.threshold)
    selected_flat = base_flat.copy()
    active_windows, total_windows = build_active_windows(
        flat, config=config, quiet_mask=quiet_mask, slot_db=slot_db
    )
    if not active_windows:
        base_out = base_flat.reshape(orig_shape)
        return RerankResult(
            base_out.copy(), base_out, 0, total_windows, 0, 0, 0, 1.0, 0, ()
        )

    all_beats = np.arange(n_slots, dtype=np.float64) / float(_SLOTS_PER_BEAT)
    hist_codes: list[np.ndarray] = []
    hist_beats: list[np.ndarray] = []
    hist_times: list[np.ndarray] = []
    cur_state, cur_hb, total_cands, total_illegal = playability.BioMechState(), 0, 0, 0
    win_results: list[WindowRerankResult] = []
    prev_end = 0
    has_times = flat_times is not None
    for win in active_windows:
        if win.slot_start > prev_end:
            gap_slots = prev_end + np.flatnonzero(
                base_flat[prev_end : win.slot_start]
            ).astype(np.int64)
            if gap_slots.size > 0:
                gap_beats = all_beats[gap_slots]
                gap_times = flat_times[gap_slots] if flat_times is not None else None
                hc, hb_a, ht = _concat_history(
                    hist_codes, hist_beats, hist_times, include_times=has_times
                )
                gap_outs = scorer(
                    [gap_slots],
                    [gap_beats],
                    [gap_times] if gap_times is not None else None,
                    hc,
                    hb_a,
                    ht,
                    cur_hb,
                )
                if len(gap_outs) != 1:
                    raise ValueError(
                        f"scorer returned {len(gap_outs)} for 1 gap trajectory"
                    )
                cur_state, cur_hb, _, _, gap_ill = evaluate_window_playability(
                    gap_outs[0].arrow_codes,
                    init_state=cur_state,
                    init_hold_bits=cur_hb,
                    beats=gap_beats,
                    times=gap_times,
                )
                gap_total_ill = max(gap_ill, int(gap_outs[0].n_illegal_holds))
                if enforce_legal and gap_total_ill > 0:
                    raise ValueError(
                        f"gap trajectory violated hold legality before window {win.window_index}"
                    )
                total_illegal += gap_total_ill
                hist_codes.append(gap_outs[0].arrow_codes)
                hist_beats.append(gap_beats)
                if gap_times is not None:
                    hist_times.append(gap_times)
        p_win = flat[win.slot_start : win.slot_end]
        slots_list = [
            win.slot_start + np.flatnonzero(m).astype(np.int64) for m in win.candidates
        ]
        beats_list = [all_beats[s] for s in slots_list]
        t_list = [flat_times[s] for s in slots_list] if flat_times is not None else None
        hc, hb_a, ht = _concat_history(
            hist_codes, hist_beats, hist_times, include_times=has_times
        )
        s2_outs = scorer(slots_list, beats_list, t_list, hc, hb_a, ht, cur_hb)
        if len(s2_outs) != len(win.candidates):
            raise ValueError(
                f"scorer returned {len(s2_outs)} for {len(win.candidates)} candidates"
            )
        breakdowns: list[CandidateScoreBreakdown] = []
        next_states: list[tuple[playability.BioMechState, int]] = []
        for k, (mask, out) in enumerate(zip(win.candidates, s2_outs, strict=True)):
            s1_ll = compute_s1_bernoulli_loglik(p_win, mask, eps=config.eps)
            bd, ns, nhb = score_candidate_joint(
                k,
                s1_ll,
                out,
                init_state=cur_state,
                init_hold_bits=cur_hb,
                beats=beats_list[k],
                times=t_list[k] if t_list is not None else None,
                config=config,
            )
            breakdowns.append(bd)
            next_states.append((ns, nhb))
        order = rank_candidate_scores(breakdowns)
        chosen = int(order[0])
        if enforce_legal and breakdowns[chosen].n_illegal_holds > 0:
            legal = [int(i) for i in order if breakdowns[int(i)].n_illegal_holds == 0]
            if not legal:
                raise ValueError(
                    f"all candidates violated hold legality in window {win.window_index}"
                )
            chosen = legal[0]
        selected_flat[win.slot_start : win.slot_end] = win.candidates[chosen]
        cur_state, cur_hb = next_states[chosen]
        hist_codes.append(s2_outs[chosen].arrow_codes)
        hist_beats.append(beats_list[chosen])
        if t_list is not None:
            hist_times.append(t_list[chosen])
        total_cands += len(win.candidates)
        total_illegal += breakdowns[chosen].n_illegal_holds
        win_results.append(
            WindowRerankResult(
                win.window_index,
                win.slot_start,
                win.slot_end,
                chosen,
                win.candidates[chosen].copy(),
                tuple(breakdowns),
            )
        )
        prev_end = win.slot_end
    n_added = int(np.sum(selected_flat & ~base_flat))
    n_dropped = int(np.sum(~selected_flat & base_flat))
    dens = float(np.sum(selected_flat)) / float(max(int(np.sum(base_flat)), 1))
    return RerankResult(
        selected_flat.reshape(orig_shape),
        base_flat.reshape(orig_shape),
        len(active_windows),
        total_windows,
        total_cands,
        n_added,
        n_dropped,
        dens,
        total_illegal,
        tuple(win_results),
    )
