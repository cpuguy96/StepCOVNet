"""Compile-safe scheduled sampling, vectorized cummax hold-state refresh, and history dropout."""

from __future__ import annotations

import numpy as np
import torch

from stepcovnet.stage2 import constants, hold_history_dropout

get_hold_tables = hold_history_dropout.get_hold_tables

_ARROW_DIGITS_PAD = np.zeros((constants.VOCAB_SIZE, constants.N_PANELS), dtype=np.int64)
_ARROW_DIGITS_PAD[: constants.N_ARROW_CLASSES] = constants.ARROW_TO_DIGITS
_ARROW_DIGITS_CPU = torch.from_numpy(_ARROW_DIGITS_PAD)
_ARROW_DIGITS_DEVICE_CACHE: dict[str, torch.Tensor] = {}

_PANEL_BASE4_WEIGHTS = np.array([64, 16, 4, 1], dtype=np.int64)


def _build_jump_tables_np() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build static jump indicator and constituent single-tap lookup tables.

    Returns:
        Tuple ``(is_jump_pad, constituent_taps_pad, is_jump_prob_vec)`` where:
        - ``is_jump_pad`` is ``bool`` shape ``(258,)`` for ``(n_tap >= 2) & ~has_hs``.
        - ``constituent_taps_pad`` is ``int64`` shape ``(258, 2)`` mapping jump
          codes to ``[left_tap, right_tap]`` and other tokens to ``[tok, tok]``.
        - ``is_jump_prob_vec`` is ``float32`` shape ``(256,)`` matching ``is_jump_pad``.
    """
    digits = constants.ARROW_TO_DIGITS
    n_tap = np.sum(digits == 1, axis=-1)
    has_hs = np.any(digits == 2, axis=-1)
    is_jump_256 = (n_tap >= 2) & (~has_hs)
    is_jump_pad = np.zeros((constants.VOCAB_SIZE,), dtype=np.bool_)
    is_jump_pad[: constants.N_ARROW_CLASSES] = is_jump_256

    constituent_taps = np.repeat(
        np.arange(constants.VOCAB_SIZE, dtype=np.int64)[:, np.newaxis], 2, axis=1
    )
    for code in np.flatnonzero(is_jump_256):
        tap_panels = np.flatnonzero(digits[code] == 1)
        constituent_taps[code, 0] = int(_PANEL_BASE4_WEIGHTS[tap_panels[0]])
        constituent_taps[code, 1] = int(_PANEL_BASE4_WEIGHTS[tap_panels[-1]])
    return is_jump_pad, constituent_taps, is_jump_256.astype(np.float32)


_IS_JUMP_MASK_NP, _JUMP_CONSTITUENT_TAPS_NP, _IS_JUMP_PROB_VEC_NP = (
    _build_jump_tables_np()
)
_JUMP_TABLES_CPU = (
    torch.from_numpy(_IS_JUMP_MASK_NP),
    torch.from_numpy(_JUMP_CONSTITUENT_TAPS_NP),
    torch.from_numpy(_IS_JUMP_PROB_VEC_NP),
)
_JUMP_TABLES_DEVICE_CACHE: dict[
    str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def scheduled_sampling_prob(
    epoch: int,
    target_prob: float,
    warmup_epochs: int,
) -> float:
    """Compute linearly warmed-up scheduled sampling probability for 0-based ``epoch``.

    Args:
        epoch: Zero-based epoch index.
        target_prob: Maximum replacement probability in ``[0, 1]``.
        warmup_epochs: Number of epochs for linear ramp (``0`` disables ramp).

    Returns:
        Effective scheduled sampling probability in ``[0, 1]``.
    """
    p = float(target_prob)
    if p <= 0.0:
        return 0.0
    warm = int(warmup_epochs)
    if warm <= 0:
        return p
    return p * min(1.0, float(epoch + 1) / float(warm))


def get_arrow_digits_table(device: torch.device) -> torch.Tensor:
    """Return cached ``(258, 4)`` base-4 panel-digit LUT on ``device``.

    Args:
        device: Target PyTorch device.

    Returns:
        Int64 tensor of shape ``(258, 4)`` mapping arrow codes ``0..255`` to
        panel states ``0..3`` and special tokens ``256..257`` to zeros.
    """
    if device.type == "cpu":
        return _ARROW_DIGITS_CPU
    key = str(device)
    cached = _ARROW_DIGITS_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    table = _ARROW_DIGITS_CPU.to(device)
    _ARROW_DIGITS_DEVICE_CACHE[key] = table
    _ARROW_DIGITS_DEVICE_CACHE[str(table.device)] = table
    return table


def compute_causal_hold_states_torch(
    prev_tokens: torch.Tensor,
    init_hold: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute causal 4-panel hold states ``(B, L, 4)`` via vectorized ``torch.cummax``.

    Matches :func:`stepcovnet.stage2.hold_state.compute_causal_hold_states`
    bit-exact while remaining compile-safe and XLA-safe (zero ``.item()`` calls
    and zero Python loops).

    Args:
        prev_tokens: Previous-step token IDs ``(B, L)`` where ``prev_tokens[:, 1:]``
            holds placed/predicted arrow codes for steps ``0..L-2`` (or
            ``START_TOKEN_ID`` / ``BLANK_TOKEN_ID``).
        init_hold: Optional ``(B, 4)`` binary/float initial hold state active at
            window position ``t = 0`` (e.g. ``aux_t[:, 0, h_lo:h_hi]``). Defaults
            to zeros when ``None``.

    Returns:
        Float32 tensor of shape ``(B, L, 4)`` with binary hold state prior to
        each position in the window (zeroed at ``BLANK_TOKEN_ID`` positions).
    """
    b_sz = int(prev_tokens.shape[0])
    seq_len = int(prev_tokens.shape[1])
    h0 = (
        init_hold > 0.5
        if init_hold is not None
        else torch.zeros(
            (b_sz, constants.N_PANELS), dtype=torch.bool, device=prev_tokens.device
        )
    )
    valid_tok = (prev_tokens != constants.BLANK_TOKEN_ID).unsqueeze(-1)
    if seq_len <= 1:
        return (h0.unsqueeze(1) & valid_tok).to(dtype=torch.float32)

    digits_lut = get_arrow_digits_table(prev_tokens.device)
    tail_toks = prev_tokens[:, 1:].to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
    digits = digits_lut[tail_toks]
    is_start_tail = digits == 2
    is_end_tail = digits == 3

    idx = torch.arange(1, seq_len, device=prev_tokens.device, dtype=torch.int32).view(
        1, seq_len - 1, 1
    )
    start_0 = torch.where(h0, 0, -1).to(torch.int32).unsqueeze(1)
    end_0 = torch.full_like(start_0, -1)
    start_seq = torch.cat([start_0, torch.where(is_start_tail, idx, -1)], dim=1)
    end_seq = torch.cat([end_0, torch.where(is_end_tail, idx, -1)], dim=1)

    last_start, _ = torch.cummax(start_seq, dim=1)
    last_end, _ = torch.cummax(end_seq, dim=1)
    return ((last_start > last_end) & valid_tok).to(dtype=torch.float32)


def sample_gumbel_tokens(logits: torch.Tensor) -> torch.Tensor:
    """Sample categorical arrow tokens via static Gumbel-max (compile/XLA-safe).

    Args:
        logits: Unnormalized logits ``(..., 256)``.

    Returns:
        Int64 sampled token indices matching ``logits.shape[:-1]``.
    """
    u = torch.rand(logits.shape, dtype=torch.float32, device=logits.device)
    gumbel_logits = logits.float() - torch.log(-torch.log(u.clamp(1e-6, 1.0 - 1e-6)))
    return gumbel_logits.argmax(dim=-1)


def get_jump_tables(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached jump mask, constituent-tap LUT, and probability vector on ``device``.

    Args:
        device: Target PyTorch device.

    Returns:
        Tuple ``(is_jump_mask, constituent_taps, is_jump_prob_vec)`` with shapes
        ``(258,)`` (bool), ``(258, 2)`` (int64), and ``(256,)`` (float32).
    """
    if device.type == "cpu":
        return _JUMP_TABLES_CPU
    key = str(device)
    cached = _JUMP_TABLES_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    tables = tuple(t.to(device) for t in _JUMP_TABLES_CPU)
    res = (tables[0], tables[1], tables[2])
    _JUMP_TABLES_DEVICE_CACHE[key] = res
    _JUMP_TABLES_DEVICE_CACHE[str(res[0].device)] = res
    return res


def _build_ss_prob_map(
    logits_p1: torch.Tensor,
    targets_seq: torch.Tensor,
    *,
    ss_p: float,
    jump_phrase_ss_boost: float,
    jump_prob_threshold: float,
) -> torch.Tensor:
    """Return per-position scheduled-sampling probabilities boosted on jump bursts.

    Args:
        logits_p1: Pass-1 logits ``(B, S, 256)`` aligned with ``targets_seq``.
        targets_seq: Target class IDs ``(B, S)`` (``< 0`` padding ignored safely).
        ss_p: Base replacement probability in ``[0, 1]``.
        jump_phrase_ss_boost: Additive boost ``> 0`` on jump-burst positions.
        jump_prob_threshold: Pass-1 marginal jump probability threshold.

    Returns:
        Float32 tensor of shape ``(B, S)`` with per-step replacement probabilities.
    """
    is_jump_mask, _taps, is_jump_prob_vec = get_jump_tables(logits_p1.device)
    p_jump = torch.matmul(torch.softmax(logits_p1.float(), dim=-1), is_jump_prob_vec)
    jump_burst_mask = p_jump >= float(jump_prob_threshold)
    seq_len = int(targets_seq.shape[1])
    if seq_len > 1:
        prev_tgts = targets_seq[:, :-1]
        prev_safe = prev_tgts.clamp(0, constants.VOCAB_SIZE - 1).to(torch.long)
        prev_is_jump = (prev_tgts >= 0) & is_jump_mask[prev_safe]
        pad_false = torch.zeros(
            (int(targets_seq.shape[0]), 1), dtype=torch.bool, device=logits_p1.device
        )
        tgt_prev_jump = torch.cat([pad_false, prev_is_jump], dim=1)
        jump_burst_mask = jump_burst_mask | tgt_prev_jump
    boosted_p = min(1.0, float(ss_p) + float(jump_phrase_ss_boost))
    return torch.where(jump_burst_mask, boosted_p, float(ss_p))


def apply_scheduled_sampling_and_hold_refresh(
    logits_p1: torch.Tensor,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    *,
    eff_ss_p: float,
    is_ddcl: bool,
    is_itgpt: bool,
    hold_state_slice: tuple[int, int] | None,
    jump_phrase_ss_boost: float = 0.0,
    jump_prob_threshold: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix Pass-1 Gumbel-sampled predictions into ``prev_t`` and refresh hold state.

    Args:
        logits_p1: Pass-1 logits ``(B, L, 256)`` or ``(B, K, 256)``.
        prev_t: Clean previous-token tensor ``(B, L)``.
        aux_t: Clean auxiliary feature tensor ``(B, L, A)``.
        step_aux_t: Clean decoder step-aux tensor ``(B, L, A)``.
        targets_t: Target class tensor ``(B, L)`` or ``(B, K)``.
        eff_ss_p: Base scheduled sampling replacement probability in ``[0, 1]``.
        is_ddcl: True when running a DDCL model.
        is_itgpt: True when running an ITGPT/GLA/DeltaNet sequence model.
        hold_state_slice: Optional ``(lo, hi)`` slice of hold-state aux columns.
        jump_phrase_ss_boost: Optional additive replacement probability boost in
            ``[0, 1]`` for steps where ``targets_t[t-1]`` is a jump or Pass-1
            ``P(jump) >= jump_prob_threshold`` (``0.0`` keeps legacy behavior
            bit-exact).
        jump_prob_threshold: Pass-1 marginal jump probability threshold for
            phrase-burst boosting (default ``0.15``).

    Returns:
        Tuple ``(prev_ss, aux_ss, step_aux_ss, new_hold)`` with refreshed hold
        features written into ``step_aux_ss`` (and ``aux_ss`` for non-ITGPT
        families) before K4 mirroring.
    """
    pred_toks = sample_gumbel_tokens(logits_p1)
    ss_p = float(eff_ss_p)
    j_boost = float(jump_phrase_ss_boost)
    if not is_ddcl:
        seq_len = int(prev_t.shape[1])
        pred_shifted = prev_t.clone()
        if seq_len > 1:
            pred_shifted[:, 1:] = pred_toks[:, :-1]
        prob_thresh: float | torch.Tensor = (
            _build_ss_prob_map(
                logits_p1,
                targets_t,
                ss_p=ss_p,
                jump_phrase_ss_boost=j_boost,
                jump_prob_threshold=jump_prob_threshold,
            )
            if j_boost > 0.0
            else ss_p
        )
        ss_mask = (
            (torch.rand(prev_t.shape, device=prev_t.device) < prob_thresh)
            & (prev_t != constants.START_TOKEN_ID)
            & (prev_t != constants.BLANK_TOKEN_ID)
        )
        ss_mask[:, 0] = False
        prev_ss = torch.where(ss_mask, pred_shifted, prev_t)
    elif targets_t.ndim == 2 and int(targets_t.shape[1]) > 1:
        k_tgt = int(targets_t.shape[1])
        ctx_len = int(prev_t.shape[1])
        tail_prev = prev_t[:, -k_tgt:]
        pred_tail = tail_prev.clone()
        pred_tail[:, 1:] = pred_toks[:, :-1]
        tail_thresh: float | torch.Tensor = (
            _build_ss_prob_map(
                logits_p1,
                targets_t,
                ss_p=ss_p,
                jump_phrase_ss_boost=j_boost,
                jump_prob_threshold=jump_prob_threshold,
            )
            if j_boost > 0.0
            else ss_p
        )
        tail_mask = (
            (torch.rand(tail_prev.shape, device=prev_t.device) < tail_thresh)
            & (tail_prev != constants.START_TOKEN_ID)
            & (tail_prev != constants.BLANK_TOKEN_ID)
        )
        tail_mask[:, 0] = False
        new_tail = torch.where(tail_mask, pred_tail, tail_prev)
        prev_ss = (
            torch.cat([prev_t[:, :-k_tgt], new_tail], dim=1)
            if k_tgt < ctx_len
            else new_tail
        )
    else:
        prev_ss = prev_t

    init_hold = (
        aux_t[:, 0, hold_state_slice[0] : hold_state_slice[1]]
        if hold_state_slice is not None
        else None
    )
    new_hold = compute_causal_hold_states_torch(prev_ss, init_hold=init_hold)
    if hold_state_slice is not None:
        h_lo, h_hi = hold_state_slice
        step_aux_ss = step_aux_t.clone()
        step_aux_ss[:, :, h_lo:h_hi] = new_hold.to(step_aux_ss.dtype)
        if is_ddcl or not is_itgpt:
            if step_aux_t is aux_t:
                aux_ss = step_aux_ss
            else:
                aux_ss = aux_t.clone()
                aux_ss[:, :, h_lo:h_hi] = new_hold.to(aux_ss.dtype)
        else:
            aux_ss = aux_t
    else:
        aux_ss = aux_t
        step_aux_ss = step_aux_t
    return prev_ss, aux_ss, step_aux_ss, new_hold


def resolve_hold_prior(
    *,
    hold_seq: torch.Tensor | None,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    is_ddcl: bool,
    hold_state_slice: tuple[int, int] | None,
) -> torch.Tensor:
    """Return detached causal hold-state prior aligned with ``targets_t``.

    Args:
        hold_seq: Optional precomputed ``(B, L, 4)`` hold tensor from SS refresh.
        prev_t: Previous-token tensor ``(B, L)``.
        aux_t: Auxiliary feature tensor ``(B, L, A)``.
        targets_t: Target class tensor ``(B, L)``, ``(B, K)``, or ``(B,)``.
        is_ddcl: True when training a DDCL model.
        hold_state_slice: Optional ``(lo, hi)`` slice of hold-state aux columns.

    Returns:
        Detached float tensor ``(B, L, 4)``, ``(B, K, 4)``, or ``(B, 4)``.
    """
    if hold_seq is None:
        if hold_state_slice is not None:
            h_lo, h_hi = hold_state_slice
            hold_seq = aux_t[:, :, h_lo:h_hi]
        else:
            hold_seq = compute_causal_hold_states_torch(prev_t)
    if is_ddcl:
        if targets_t.ndim == 2:
            return hold_seq[:, -int(targets_t.shape[1]) :, :].detach()
        return hold_seq[:, -1, :].detach()
    return hold_seq.detach()


def apply_itgpt_history_dropout(
    prev_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    motif_cand_kwargs: dict[str, torch.Tensor],
    *,
    history_dropout_max: float,
    history_dropout_warmup_steps: int,
    global_step: int,
    jump_history_dropout_prob: float = 0.0,
    hold_state_slice: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Apply linearly ramped step-history dropout and optional jump-history dropout.

    Args:
        prev_t: Previous-token tensor ``(B, L)``.
        step_aux_t: Decoder step-aux tensor ``(B, L, A)``.
        motif_cand_kwargs: Optional Motif v3 candidate tensors.
        history_dropout_max: Maximum drop probability in ``[0, 1]``.
        history_dropout_warmup_steps: Linear ramp optimizer steps.
        global_step: Current global optimizer step.
        jump_history_dropout_prob: Optional independent probability in ``[0, 1]``
            to corrupt jump tokens in ``prev_t`` (50% constituent single tap,
            50% ``START_TOKEN_ID`` mask; ``0.0`` keeps legacy behavior bit-exact).
        hold_state_slice: Optional ``(lo, hi)`` hold-state column slice inside
            ``step_aux_t`` refreshed after jump-history corruption.

    Returns:
        Tuple ``(prev_out, step_aux_out, motif_cand_out)``.
    """
    warm = max(1, int(history_dropout_warmup_steps))
    drop_p = float(history_dropout_max) * min(1.0, float(global_step) / float(warm))
    jdrop_p = float(jump_history_dropout_prob)
    if (drop_p <= 0.0 and jdrop_p <= 0.0) or int(prev_t.shape[1]) <= 1:
        return prev_t, step_aux_t, motif_cand_kwargs

    prev_out = prev_t
    step_aux_out = step_aux_t
    cand_out = motif_cand_kwargs
    zero_mask: torch.Tensor | None = None

    if drop_p > 0.0:
        drop_mask = torch.rand(prev_t.shape, device=prev_t.device) < drop_p
        drop_mask[:, 0] = False
        drop_mask = drop_mask & (prev_t != constants.START_TOKEN_ID)
        prev_out = prev_t.masked_fill(drop_mask, constants.START_TOKEN_ID)
        step_aux_out = step_aux_t.masked_fill(drop_mask.unsqueeze(-1), 0.0)
        zero_mask = drop_mask
        if "motif_cand_feats" in cand_out:
            cand_out = dict(cand_out)
            cand_out["motif_cand_feats"] = cand_out["motif_cand_feats"].masked_fill(
                drop_mask[:, :, None, None], 0.0
            )
            cand_out["motif_cand_valid"] = cand_out["motif_cand_valid"] & (
                ~drop_mask.unsqueeze(-1)
            )

    if jdrop_p <= 0.0:
        return prev_out, step_aux_out, cand_out

    is_jump_mask, constituent_taps, _ = get_jump_tables(prev_out.device)
    prev_safe = prev_out.clamp(0, constants.VOCAB_SIZE - 1).to(torch.long)
    jdrop_mask = is_jump_mask[prev_safe] & (
        torch.rand(prev_out.shape, device=prev_out.device) < jdrop_p
    )
    jdrop_mask[:, 0] = False
    use_tap_mask = jdrop_mask & (
        torch.rand(prev_out.shape, device=prev_out.device) < 0.5
    )
    use_zero_mask = jdrop_mask & (~use_tap_mask)

    pick_right = (torch.rand(prev_out.shape, device=prev_out.device) < 0.5).to(
        torch.long
    )
    tap_pair = constituent_taps[prev_safe]
    tap_corrupt = torch.gather(
        tap_pair, dim=-1, index=pick_right.unsqueeze(-1)
    ).squeeze(-1)
    tap_corrupt = tap_corrupt.to(dtype=prev_out.dtype)
    prev_out = torch.where(use_tap_mask, tap_corrupt, prev_out)
    prev_out = prev_out.masked_fill(use_zero_mask, constants.START_TOKEN_ID)

    all_zero_mask = use_zero_mask if zero_mask is None else (zero_mask | use_zero_mask)
    if hold_state_slice is not None:
        h_lo, h_hi = hold_state_slice
        init_hold = step_aux_out[:, 0, h_lo:h_hi]
        new_hold = compute_causal_hold_states_torch(prev_out, init_hold=init_hold)
        step_aux_out = step_aux_out.clone()
        step_aux_out[:, :, h_lo:h_hi] = new_hold.to(step_aux_out.dtype)
    step_aux_out = step_aux_out.masked_fill(all_zero_mask.unsqueeze(-1), 0.0)

    if "motif_cand_feats" in cand_out:
        if cand_out is motif_cand_kwargs:
            cand_out = dict(cand_out)
        cand_out["motif_cand_feats"] = cand_out["motif_cand_feats"].masked_fill(
            use_zero_mask[:, :, None, None], 0.0
        )
        cand_out["motif_cand_valid"] = cand_out["motif_cand_valid"] & (
            ~use_zero_mask.unsqueeze(-1)
        )
    return prev_out, step_aux_out, cand_out


def apply_hold_history_dropout(
    prev_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    motif_cand_kwargs: dict[str, torch.Tensor],
    targets_t: torch.Tensor,
    *,
    hold_history_dropout_prob: float,
    hold_state_slice: tuple[int, int] | None = None,
    hold_dur_targets_t: torch.Tensor | None = None,
    hold_prior_t: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Apply sequence-level tap-only hold-history dropout with legal target masking."""
    return hold_history_dropout.apply_hold_history_dropout(
        prev_t,
        step_aux_t,
        motif_cand_kwargs,
        targets_t,
        hold_history_dropout_prob=hold_history_dropout_prob,
        compute_hold_states_fn=compute_causal_hold_states_torch,
        hold_state_slice=hold_state_slice,
        hold_dur_targets_t=hold_dur_targets_t,
        hold_prior_t=hold_prior_t,
    )


__all__ = [
    "apply_hold_history_dropout",
    "apply_itgpt_history_dropout",
    "apply_scheduled_sampling_and_hold_refresh",
    "compute_causal_hold_states_torch",
    "get_arrow_digits_table",
    "get_hold_tables",
    "get_jump_tables",
    "resolve_hold_prior",
    "sample_gumbel_tokens",
    "scheduled_sampling_prob",
]
