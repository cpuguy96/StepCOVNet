"""Tempo-octave (0.5x / 2x) beat-grid augmentation for Stage-1 placement."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as nn_func

from stepcovnet.slot48 import stems48
from stepcovnet.stage1 import constants

__all__ = [
    "OCTAVE_MODE_DOUBLE",
    "OCTAVE_MODE_HALF",
    "OCTAVE_MODE_IDENTITY",
    "apply_tempo_octave_aug",
]

OCTAVE_MODE_HALF = -1
OCTAVE_MODE_IDENTITY = 0
OCTAVE_MODE_DOUBLE = 1


_DOUBLE_CHUNK_SRC_BEATS = 64


def _halve_beat_frames(
    row: torch.Tensor,
    n_half: int,
    *,
    impulse_indices: tuple[int, ...] = (),
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merge ``2 * n_half`` beats of ``(T, F, ...)`` into ``n_half`` beats.

    Sustained channels average adjacent frame pairs; impulse channels take the
    pair maximum so transient peaks remain sharp on the 0.5x half-time grid.

    Args:
        row: Single-sample beat-frame tensor of shape ``(T, F, ...)``.
        n_half: Number of output half-time beats (``<= T // 2``).
        impulse_indices: Last-axis channel indices that receive max-pooling.
        out: Optional preallocated output tensor matching ``row`` (zeroed in-place).

    Returns:
        Zero-padded tensor with the same shape and dtype as ``row``.
    """
    if out is None:
        out_t = torch.zeros_like(row)
    else:
        out.zero_()
        out_t = out
    f_per_beat = int(row.shape[1])
    src = row[: 2 * n_half]
    # Flatten 2 adjacent beats -> (n_half, F, 2, *rest)
    paired = src.reshape(n_half, f_per_beat, 2, *row.shape[2:])
    if row.is_floating_point():
        merged = paired.to(dtype=torch.float32).mean(dim=2).to(dtype=row.dtype)
    else:
        merged = paired.amax(dim=2)
    if impulse_indices and row.ndim == 3:
        imp_idx = torch.tensor(impulse_indices, device=row.device, dtype=torch.long)
        valid_imp = imp_idx[(imp_idx >= 0) & (imp_idx < int(row.shape[-1]))]
        if int(valid_imp.numel()) > 0:
            merged[:, :, valid_imp] = paired[:, :, :, valid_imp].amax(dim=2)
    out_t[:n_half] = merged
    return out_t


def _double_beat_frames(
    row: torch.Tensor,
    n_src: int,
    *,
    impulse_indices: tuple[int, ...] = (),
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split ``n_src`` beats of ``(T, F, ...)`` into ``2 * n_src`` beats.

    Sustained channels linearly upsample ``n_src * F -> 2 * n_src * F`` in
    bounded beat chunks (with 1-beat overlap so ``align_corners=False`` is
    exact across chunk boundaries without allocating a full-row float32 copy);
    impulse channels place each peak on its exact even slot ``2 * s`` so
    transients stay crisp without smearing onto neighboring frames.

    Args:
        row: Single-sample beat-frame tensor of shape ``(T, F, ...)``.
        n_src: Number of source beats to double (``2 * n_src <= T``).
        impulse_indices: Last-axis channel indices placed cleanly on even frames.
        out: Optional preallocated output tensor matching ``row`` (zeroed in-place).

    Returns:
        Zero-padded tensor with the same shape and dtype as ``row``.
    """
    if out is None:
        out_t = torch.zeros_like(row)
    else:
        out.zero_()
        out_t = out
    f_per_beat = int(row.shape[1])
    orig_rest = row.shape[2:]
    valid_imp: torch.Tensor | None = None
    if impulse_indices and row.ndim == 3:
        imp_idx = torch.tensor(impulse_indices, device=row.device, dtype=torch.long)
        cand = imp_idx[(imp_idx >= 0) & (imp_idx < int(row.shape[-1]))]
        if int(cand.numel()) > 0:
            valid_imp = cand
    for a in range(0, n_src, _DOUBLE_CHUNK_SRC_BEATS):
        b = min(n_src, a + _DOUBLE_CHUNK_SRC_BEATS)
        lo = max(0, a - 1)
        hi = min(n_src, b + 1)
        c_src = hi - lo
        src_flat = row[lo:hi].reshape(c_src * f_per_beat, -1)
        up_full = (
            nn_func.interpolate(
                src_flat.to(dtype=torch.float32).transpose(0, 1).unsqueeze(0),
                size=2 * c_src * f_per_beat,
                mode="linear",
                align_corners=False,
            )
            .squeeze(0)
            .transpose(0, 1)
            .to(dtype=row.dtype)
        )
        i0 = 2 * (a - lo) * f_per_beat
        i1 = 2 * (b - lo) * f_per_beat
        up_t = up_full[i0:i1]
        if valid_imp is not None:
            src_interior = row[a:b].reshape((b - a) * f_per_beat, -1)
            up_t = up_t.clone()
            up_t[:, valid_imp] = 0
            up_t[0::2, valid_imp] = src_interior[:, valid_imp]
        out_t[2 * a : 2 * b] = up_t.reshape(2 * (b - a), f_per_beat, *orig_rest)
    return out_t


def _halve_slots_row(row: torch.Tensor, n_half: int, *, noisy_or: bool) -> torch.Tensor:
    """Map ``2 * n_half`` beats of 48-slot labels onto ``n_half`` half-time beats.

    Old 16th slots ``{0, 12, 24, 36}`` across pairs of beats map directly onto
    exact 32nd slots ``{0, 6, 12, 18, 24, 30, 36, 42}``.
    """
    out = torch.zeros_like(row)
    paired = row[: 2 * n_half].reshape(n_half, constants.N_SLOTS, 2, *row.shape[2:])
    if noisy_or:
        p = paired.to(dtype=torch.float32).clamp(0.0, 1.0)
        merged = (1.0 - (1.0 - p[:, :, 0]) * (1.0 - p[:, :, 1])).to(dtype=row.dtype)
    else:
        merged = paired.amax(dim=2)
    out[:n_half] = merged
    return out


def _double_slots_row(row: torch.Tensor, n_src: int) -> torch.Tensor:
    """Map ``n_src`` beats of 48-slot labels onto ``2 * n_src`` double-time beats.

    Old 32nd slots ``{0, 6, 12, 18, 24, 30, 36, 42}`` map onto exact 16th slots
    ``{0, 12, 24, 36}`` on both halves of each split beat.
    """
    out = torch.zeros_like(row)
    n_out = 2 * n_src
    halves = row[:n_src].reshape(n_out, constants.N_SLOTS // 2, *row.shape[2:])
    out[:n_out, 0::2] = halves
    return out


def _halve_hold_slots_row(row: torch.Tensor, n_half: int) -> torch.Tensor:
    """Map ``2 * n_half`` beats of hold/context slot targets onto ``n_half`` beats.

    Channel layout: ``0=hold_start``, ``1=hold_end``, ``2=active_hold``, ``3=jump``.
    Event channels (0, 1, 3) merge by pair max; continuous ``active_hold`` (ch 2)
    is computed cleanly so a hold starting at ``2s`` or ending at ``2s+1`` never
    bleeds ``active_hold=1`` onto its own boundary slot, and degenerate 1-slot
    holds ``(hs@2s, he@2s+1)`` collapsing onto the same merged slot are cleared.
    """
    out = torch.zeros_like(row)
    paired = row[: 2 * n_half].reshape(n_half, constants.N_SLOTS, 2, *row.shape[2:])
    merged = paired.amax(dim=2)
    if row.ndim >= 3 and int(row.shape[-1]) >= 2:
        hs0 = paired[:, :, 0, 0] > 0.5
        he1 = paired[:, :, 1, 1] > 0.5
        if int(row.shape[-1]) >= 3:
            a0 = paired[:, :, 0, 2] > 0.5
            a1 = paired[:, :, 1, 2] > 0.5
            # Clear degenerate 1-slot holds collapsing onto one slot when no outer hold is open.
            collapsed = hs0 & he1 & (~a0) & (~a1)
            merged[:, :, 0] = torch.where(
                collapsed, torch.zeros_like(merged[:, :, 0]), merged[:, :, 0]
            )
            merged[:, :, 1] = torch.where(
                collapsed, torch.zeros_like(merged[:, :, 1]), merged[:, :, 1]
            )
            hs_m = merged[:, :, 0] > 0.5
            he_m = merged[:, :, 1] > 0.5
            active_m = torch.where(
                hs_m & he_m,
                a0 & a1,
                torch.where(hs_m, a0, torch.where(he_m, a1, a0 | a1)),
            )
            merged[:, :, 2] = active_m.to(dtype=row.dtype)
        else:
            collapsed = hs0 & he1
            merged[:, :, 0] = torch.where(
                collapsed, torch.zeros_like(merged[:, :, 0]), merged[:, :, 0]
            )
            merged[:, :, 1] = torch.where(
                collapsed, torch.zeros_like(merged[:, :, 1]), merged[:, :, 1]
            )
    out[:n_half] = merged
    return out


def _double_hold_slots_row(row: torch.Tensor, n_src: int) -> torch.Tensor:
    """Map ``n_src`` beats of hold/context slot targets onto ``2 * n_src`` beats.

    Event channels (``hold_start``, ``hold_end``, ``jump``) map onto exact even
    slots ``0::2``. Continuous ``active_hold`` (ch 2) also fills every odd slot
    ``2k+1`` strictly spanned by an open hold between original slots ``k`` and
    ``k+1`` (``(active[k] | hs[k]) & (active[k+1] | he[k+1])``).
    """
    out = _double_slots_row(row, n_src)
    if n_src <= 0 or row.ndim < 3 or int(row.shape[-1]) < 3:
        return out
    n_out = 2 * n_src
    flat_src = row[:n_src].reshape(n_src * constants.N_SLOTS, int(row.shape[-1]))
    hs_flat = flat_src[:, 0] > 0.5
    he_flat = flat_src[:, 1] > 0.5
    act_flat = flat_src[:, 2] > 0.5
    odd_active = torch.zeros_like(act_flat)
    odd_active[:-1] = (act_flat[:-1] | hs_flat[:-1]) & (act_flat[1:] | he_flat[1:])
    out[:n_out, 1::2, 2] = odd_active.reshape(n_out, constants.N_SLOTS // 2).to(
        dtype=row.dtype
    )
    return out


def _halve_subslot_offsets_row(
    offsets_row: torch.Tensor,
    slots_row: torch.Tensor,
    n_half: int,
) -> torch.Tensor:
    """Halve sub-slot offset targets using exact slot occupancy.

    Even slot ``2s`` with offset ``o0`` halves to ``0.5 * o0`` relative to ``s``;
    odd slot ``2s+1`` with offset ``o1`` halves to ``clip(0.5 + 0.5 * o1, -0.5, 0.5)``.
    Occupancy-weighted averaging prevents zero-padded partner slots from halving
    single-occupied offsets by ``0.25x``.
    """
    out = torch.zeros_like(offsets_row)
    off_pair = (
        offsets_row[: 2 * n_half]
        .reshape(n_half, constants.N_SLOTS, 2)
        .to(dtype=torch.float32)
    )
    occ_pair = (slots_row[: 2 * n_half].reshape(n_half, constants.N_SLOTS, 2) > 0.5).to(
        dtype=torch.float32
    )
    off0 = (0.5 * off_pair[:, :, 0]).clamp(-0.5, 0.5)
    off1 = (0.5 + 0.5 * off_pair[:, :, 1]).clamp(-0.5, 0.5)
    denom = occ_pair[:, :, 0] + occ_pair[:, :, 1]
    merged = torch.where(
        denom > 0.5,
        (off0 * occ_pair[:, :, 0] + off1 * occ_pair[:, :, 1]) / denom.clamp_min(1.0),
        torch.zeros_like(denom),
    )
    out[:n_half] = merged.to(dtype=offsets_row.dtype)
    return out


def _halve_progress_row(row: torch.Tensor, n_half: int) -> torch.Tensor:
    """Halve beat-indexed ``(T, 2)`` song progress tensor by averaging pairs."""
    out = torch.zeros_like(row)
    out[:n_half] = (
        row[: 2 * n_half]
        .reshape(n_half, 2, *row.shape[1:])
        .to(dtype=torch.float32)
        .mean(dim=1)
        .to(dtype=row.dtype)
    )
    return out


def _double_progress_row(row: torch.Tensor, n_src: int) -> torch.Tensor:
    """Double beat-indexed ``(T, 2)`` song progress tensor by repeating beats."""
    out = torch.zeros_like(row)
    out[: 2 * n_src] = row[:n_src].repeat_interleave(2, dim=0)
    return out


def _resolve_sample_bpm(bpm_row: torch.Tensor, n_valid: int) -> float:
    """Extract representative scalar BPM for one batch item."""
    flat = bpm_row.reshape(-1)
    valid = flat[: max(1, n_valid)]
    pos = valid[valid > 0.0]
    if int(pos.numel()) == 0:
        return float(valid[0].item())
    return float(torch.median(pos.to(dtype=torch.float32)).item())


def _scale_bpm_row(
    bpm_row: torch.Tensor, mode: int, n_valid: int, max_t: int
) -> torch.Tensor:
    """Scale scalar ``(1,)`` or per-beat ``(T,)`` BPM row under 0.5x or 2x."""
    if bpm_row.ndim == 0 or int(bpm_row.numel()) == 1:
        factor = 0.5 if mode == OCTAVE_MODE_HALF else 2.0
        return (bpm_row * factor).clamp(constants.MIN_BPM, constants.MAX_BPM)
    out = torch.zeros_like(bpm_row)
    if mode == OCTAVE_MODE_HALF:
        n_half = n_valid // 2
        paired = bpm_row[: 2 * n_half].reshape(n_half, 2)
        out[:n_half] = (paired.mean(dim=1) * 0.5).clamp(
            constants.MIN_BPM, constants.MAX_BPM
        )
    else:
        n_src = min(n_valid, max_t // 2)
        out[: 2 * n_src] = (bpm_row[:n_src].repeat_interleave(2, dim=0) * 2.0).clamp(
            constants.MIN_BPM, constants.MAX_BPM
        )
    return out


def _choose_sample_mode(
    *,
    bpm_val: float,
    density_val: float,
    n_valid: int,
    max_t: int,
    prob: float,
    half_min_bpm: float,
    double_max_bpm: float,
    difficulty_is_density: bool,
    rand_u: float,
    rand_tie: float,
) -> int:
    """Select an octave mode in ``{-1, 0, +1}`` respecting BPM and density bounds."""
    del prob, rand_u
    can_half = (
        bpm_val >= half_min_bpm
        and bpm_val * 0.5 >= constants.MIN_BPM
        and n_valid >= 4
        and (not difficulty_is_density or density_val * 2.0 <= constants.MAX_DENSITY)
    )
    can_double = (
        bpm_val > 0.0
        and bpm_val <= double_max_bpm
        and bpm_val * 2.0 <= constants.MAX_BPM
        and n_valid >= 2
        and max_t >= 4
    )
    if can_half and can_double:
        return OCTAVE_MODE_HALF if rand_tie < 0.5 else OCTAVE_MODE_DOUBLE
    if can_half:
        return OCTAVE_MODE_HALF
    if can_double:
        return OCTAVE_MODE_DOUBLE
    return OCTAVE_MODE_IDENTITY


def apply_tempo_octave_aug(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    mask: torch.Tensor,
    *,
    hold_slots: torch.Tensor | None = None,
    teacher_probs: torch.Tensor | None = None,
    teacher_mask: torch.Tensor | None = None,
    subslot_offsets: torch.Tensor | None = None,
    hold_dur_targets: torch.Tensor | None = None,
    prob: float = 0.0,
    half_min_bpm: float = 120.0,
    double_max_bpm: float = 125.0,
    difficulty_is_density: bool = True,
    training: bool = True,
    modes: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    valid_beat_counts: Sequence[int] | None = None,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Apply per-sample 0.5x / 2x tempo-octave beat-grid augmentation.

    Halving (``-1``) merges adjacent beats so 16th notes become genuine 32nd
    notes on a half-time grid while halving BPM and doubling beat density.
    Doubling (``+1``) splits each beat into two beats so 32nds become 16ths
    and 16ths become 8ths while doubling BPM and halving beat density. Static
    batch shapes ``(B, T, ...)`` are preserved via zero-padding and mask updates.

    Args:
        inputs: Stage-1 model input dictionary containing ``"audio"``, ``"bpm"``,
            ``"difficulty"``, optional ``"transient"``, ``"beat_act"``,
            ``"song_progress"``, and ``"beat_mask"`` / ``"mask"``.
        slots: Binary 48-slot target tensor ``(B, T, 48)``.
        mask: Beat validity mask ``(B, T)``.
        hold_slots: Optional hold/context targets ``(B, T, 48, C_h)``.
        teacher_probs: Optional KD teacher probabilities ``(B, T, 48)``.
        teacher_mask: Optional KD beat validity mask ``(B, T)``.
        subslot_offsets: Optional sub-slot offset targets ``(B, T, 48)``.
        hold_dur_targets: Optional hold-duration bucket targets ``(B, T, 48)``.
        prob: Per-sample augmentation probability in ``[0.0, 1.0]``.
        half_min_bpm: Minimum original BPM eligible for 0.5x halving.
        double_max_bpm: Maximum original BPM eligible for 2x doubling.
        difficulty_is_density: Scale ``inputs["difficulty"]`` by 2x / 0.5x when
            True (density conditioning); leave unchanged when False (meter).
        training: Only active when True; returns inputs untouched in eval.
        modes: Optional explicit per-sample modes in ``{-1, 0, +1}`` for
            deterministic unit testing (overrides ``prob`` and BPM eligibility).
        generator: Optional PyTorch RNG generator for deterministic sampling.

    Returns:
        Tuple ``(inputs, slots, mask, hold_slots, teacher_probs, teacher_mask,
        subslot_offsets, hold_dur_targets)``.

    Raises:
        ValueError: If ``prob`` is outside ``[0.0, 1.0]`` or ``modes`` has
            invalid length/values.
    """
    p = float(prob)
    if p < 0.0 or p > 1.0:
        raise ValueError(f"tempo_octave_aug_prob must be in [0.0, 1.0], got {prob}")
    if not training or (p == 0.0 and modes is None):
        return (
            inputs,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            subslot_offsets,
            hold_dur_targets,
        )

    audio = inputs["audio"]
    batch_size = int(audio.shape[0])
    max_t = int(audio.shape[1])
    if batch_size == 0 or max_t < 2:
        return (
            inputs,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            subslot_offsets,
            hold_dur_targets,
        )

    bpm_tensor = inputs.get("bpm")
    diff_tensor = inputs.get("difficulty")

    chosen_modes: list[int] = [OCTAVE_MODE_IDENTITY] * batch_size
    if modes is not None:
        if len(modes) != batch_size:
            raise ValueError(
                f"modes length {len(modes)} must match batch size {batch_size}"
            )
        for b_idx, m_val in enumerate(modes):
            mi = int(m_val)
            if mi not in (OCTAVE_MODE_HALF, OCTAVE_MODE_IDENTITY, OCTAVE_MODE_DOUBLE):
                raise ValueError(f"Invalid octave mode {m_val!r}; expected -1, 0, or 1")
            chosen_modes[b_idx] = mi
        if all(m == OCTAVE_MODE_IDENTITY for m in chosen_modes):
            return (
                inputs,
                slots,
                mask,
                hold_slots,
                teacher_probs,
                teacher_mask,
                subslot_offsets,
                hold_dur_targets,
            )
        valid_counts = (
            list(valid_beat_counts)
            if valid_beat_counts is not None and len(valid_beat_counts) == batch_size
            else (mask > 0.5).sum(dim=1).detach().cpu().tolist()
        )
    else:
        u_vals = torch.rand(
            (batch_size, 2),
            device=torch.device("cpu"),
            generator=generator,
        ).tolist()
        cand_indices = [
            b_idx for b_idx in range(batch_size) if float(u_vals[b_idx][0]) < p
        ]
        if not cand_indices:
            return (
                inputs,
                slots,
                mask,
                hold_slots,
                teacher_probs,
                teacher_mask,
                subslot_offsets,
                hold_dur_targets,
            )
        valid_counts = (
            list(valid_beat_counts)
            if valid_beat_counts is not None and len(valid_beat_counts) == batch_size
            else (mask > 0.5).sum(dim=1).detach().cpu().tolist()
        )
        if bpm_tensor is None:
            bpm_cpu = None
            bpm_scalar_vals = None
        elif (
            bpm_tensor.ndim <= 1
            or int(bpm_tensor.reshape(batch_size, -1).shape[1]) == 1
        ):
            bpm_cpu = None
            bpm_scalar_vals = (
                bpm_tensor.detach().reshape(batch_size, -1)[:, 0].cpu().tolist()
            )
        else:
            bpm_cpu = bpm_tensor.detach().cpu()
            bpm_scalar_vals = None
        diff_vals = (
            diff_tensor.detach().reshape(batch_size, -1)[:, 0].cpu().tolist()
            if diff_tensor is not None and difficulty_is_density
            else None
        )
        for b_idx in cand_indices:
            n_val = int(valid_counts[b_idx])
            if bpm_scalar_vals is not None:
                bpm_val = float(bpm_scalar_vals[b_idx])
            elif bpm_cpu is not None:
                bpm_val = _resolve_sample_bpm(bpm_cpu[b_idx], n_val)
            else:
                bpm_val = 0.0
            dens_val = float(diff_vals[b_idx]) if diff_vals is not None else 0.0
            chosen_modes[b_idx] = _choose_sample_mode(
                bpm_val=bpm_val,
                density_val=dens_val,
                n_valid=n_val,
                max_t=max_t,
                prob=p,
                half_min_bpm=float(half_min_bpm),
                double_max_bpm=float(double_max_bpm),
                difficulty_is_density=bool(difficulty_is_density),
                rand_u=float(u_vals[b_idx][0]),
                rand_tie=float(u_vals[b_idx][1]),
            )

    if all(m == OCTAVE_MODE_IDENTITY for m in chosen_modes):
        return (
            inputs,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            subslot_offsets,
            hold_dur_targets,
        )

    out_inputs: dict[str, torch.Tensor] = {}
    for k, v in inputs.items():
        if k in ("audio", "transient", "beat_act"):
            out_t = torch.empty_like(v)
            for b_idx, mode in enumerate(chosen_modes):
                if mode == OCTAVE_MODE_IDENTITY:
                    out_t[b_idx].copy_(v[b_idx])
            out_inputs[k] = out_t
        else:
            out_inputs[k] = v.clone()
    out_slots = slots.clone()
    out_mask = mask.clone()
    out_hold = hold_slots.clone() if hold_slots is not None else None
    out_tprobs = teacher_probs.clone() if teacher_probs is not None else None
    out_tmask = teacher_mask.clone() if teacher_mask is not None else None
    out_offsets = subslot_offsets.clone() if subslot_offsets is not None else None
    out_hdur = hold_dur_targets.clone() if hold_dur_targets is not None else None

    tr_tensor = out_inputs.get("transient")
    tr_imp = (
        stems48.impulse_channels_for_transient_dim(int(tr_tensor.shape[-1]))
        if tr_tensor is not None and tr_tensor.ndim == 4
        else ()
    )

    for b_idx, mode in enumerate(chosen_modes):
        if mode == OCTAVE_MODE_IDENTITY:
            continue
        n_val = int(valid_counts[b_idx])
        if mode == OCTAVE_MODE_HALF:
            n_new = n_val // 2
            if n_new <= 0:
                for k_copy in ("audio", "transient", "beat_act"):
                    if k_copy in out_inputs:
                        out_inputs[k_copy][b_idx].copy_(inputs[k_copy][b_idx])
                continue
            _halve_beat_frames(
                inputs["audio"][b_idx], n_new, out=out_inputs["audio"][b_idx]
            )
            if "transient" in out_inputs:
                _halve_beat_frames(
                    inputs["transient"][b_idx],
                    n_new,
                    impulse_indices=tr_imp,
                    out=out_inputs["transient"][b_idx],
                )
            if "beat_act" in out_inputs:
                ba_ch = (
                    tuple(range(int(inputs["beat_act"].shape[-1])))
                    if inputs["beat_act"].ndim == 4
                    else ()
                )
                _halve_beat_frames(
                    inputs["beat_act"][b_idx],
                    n_new,
                    impulse_indices=ba_ch,
                    out=out_inputs["beat_act"][b_idx],
                )
            if "song_progress" in out_inputs:
                out_inputs["song_progress"][b_idx] = _halve_progress_row(
                    inputs["song_progress"][b_idx], n_new
                )
            if "struct_bar" in out_inputs:
                sb_row = inputs["struct_bar"][b_idx]
                sb_out = torch.zeros_like(sb_row)
                sb_out[:n_new] = (
                    sb_row[: 2 * n_new]
                    .reshape(n_new, 2, int(sb_row.shape[-1]))
                    .to(dtype=torch.float32)
                    .mean(dim=1)
                    .to(dtype=sb_row.dtype)
                )
                out_inputs["struct_bar"][b_idx] = sb_out
            out_slots[b_idx] = _halve_slots_row(slots[b_idx], n_new, noisy_or=False)
            if "parent_probs" in out_inputs:
                out_inputs["parent_probs"][b_idx] = _halve_slots_row(
                    inputs["parent_probs"][b_idx], n_new, noisy_or=False
                )
            if "parent_density" in out_inputs:
                out_inputs["parent_density"][b_idx] = (
                    inputs["parent_density"][b_idx] * 2.0
                ).clamp(constants.MIN_DENSITY, constants.MAX_DENSITY)
            if out_hold is not None and hold_slots is not None:
                out_hold[b_idx] = _halve_hold_slots_row(hold_slots[b_idx], n_new)
            if out_tprobs is not None and teacher_probs is not None:
                out_tprobs[b_idx] = _halve_slots_row(
                    teacher_probs[b_idx], n_new, noisy_or=True
                )
            if out_offsets is not None and subslot_offsets is not None:
                out_offsets[b_idx] = _halve_subslot_offsets_row(
                    subslot_offsets[b_idx], slots[b_idx], n_new
                )
            if out_hdur is not None:
                out_hdur[b_idx].fill_(-100)
            if "bpm" in out_inputs:
                out_inputs["bpm"][b_idx] = _scale_bpm_row(
                    inputs["bpm"][b_idx], mode, n_val, max_t
                )
            if difficulty_is_density and "difficulty" in out_inputs:
                out_inputs["difficulty"][b_idx] = (
                    inputs["difficulty"][b_idx] * 2.0
                ).clamp(constants.MIN_DENSITY, constants.MAX_DENSITY)
            out_mask[b_idx].zero_()
            out_mask[b_idx, :n_new] = 1.0
            if out_tmask is not None and teacher_mask is not None:
                has_teacher = (
                    (teacher_mask[b_idx, : 2 * n_new] > 0.5)
                    .any()
                    .to(dtype=out_tmask.dtype)
                )
                out_tmask[b_idx].zero_()
                out_tmask[b_idx, :n_new] = has_teacher
        else:
            n_src = min(n_val, max_t // 2)
            n_new = 2 * n_src
            if n_src <= 0:
                for k_copy in ("audio", "transient", "beat_act"):
                    if k_copy in out_inputs:
                        out_inputs[k_copy][b_idx].copy_(inputs[k_copy][b_idx])
                continue
            _double_beat_frames(
                inputs["audio"][b_idx], n_src, out=out_inputs["audio"][b_idx]
            )
            if "transient" in out_inputs:
                _double_beat_frames(
                    inputs["transient"][b_idx],
                    n_src,
                    impulse_indices=tr_imp,
                    out=out_inputs["transient"][b_idx],
                )
            if "beat_act" in out_inputs:
                ba_ch = (
                    tuple(range(int(inputs["beat_act"].shape[-1])))
                    if inputs["beat_act"].ndim == 4
                    else ()
                )
                _double_beat_frames(
                    inputs["beat_act"][b_idx],
                    n_src,
                    impulse_indices=ba_ch,
                    out=out_inputs["beat_act"][b_idx],
                )
            if "song_progress" in out_inputs:
                out_inputs["song_progress"][b_idx] = _double_progress_row(
                    inputs["song_progress"][b_idx], n_src
                )
            if "struct_bar" in out_inputs:
                sb_row = inputs["struct_bar"][b_idx]
                sb_out = torch.zeros_like(sb_row)
                sb_out[:n_new] = sb_row[:n_src].repeat_interleave(2, dim=0)
                out_inputs["struct_bar"][b_idx] = sb_out
            out_slots[b_idx] = _double_slots_row(slots[b_idx], n_src)
            if "parent_probs" in out_inputs:
                out_inputs["parent_probs"][b_idx] = _double_slots_row(
                    inputs["parent_probs"][b_idx], n_src
                )
            if "parent_density" in out_inputs:
                out_inputs["parent_density"][b_idx] = (
                    inputs["parent_density"][b_idx] * 0.5
                ).clamp(constants.MIN_DENSITY, constants.MAX_DENSITY)
            if out_hold is not None and hold_slots is not None:
                out_hold[b_idx] = _double_hold_slots_row(hold_slots[b_idx], n_src)
            if out_tprobs is not None and teacher_probs is not None:
                out_tprobs[b_idx] = _double_slots_row(teacher_probs[b_idx], n_src)
            if out_offsets is not None and subslot_offsets is not None:
                out_offsets[b_idx].zero_()
                halves_off = subslot_offsets[b_idx, :n_src].reshape(
                    n_new, constants.N_SLOTS // 2
                )
                out_offsets[b_idx, :n_new, 0::2] = (halves_off * 2.0).clamp(-0.5, 0.5)
            if out_hdur is not None:
                out_hdur[b_idx].fill_(-100)
            if "bpm" in out_inputs:
                out_inputs["bpm"][b_idx] = _scale_bpm_row(
                    inputs["bpm"][b_idx], mode, n_val, max_t
                )
            if difficulty_is_density and "difficulty" in out_inputs:
                out_inputs["difficulty"][b_idx] = (
                    inputs["difficulty"][b_idx] * 0.5
                ).clamp(constants.MIN_DENSITY, constants.MAX_DENSITY)
            out_mask[b_idx].zero_()
            out_mask[b_idx, :n_new] = 1.0
            if out_tmask is not None and teacher_mask is not None:
                has_teacher = (
                    (teacher_mask[b_idx, :n_src] > 0.5).any().to(dtype=out_tmask.dtype)
                )
                out_tmask[b_idx].zero_()
                out_tmask[b_idx, :n_new] = has_teacher

        if "beat_mask" in out_inputs:
            out_inputs["beat_mask"][b_idx] = out_mask[b_idx].to(
                dtype=out_inputs["beat_mask"].dtype
            )
        if "mask" in out_inputs:
            out_inputs["mask"][b_idx] = out_mask[b_idx].to(
                dtype=out_inputs["mask"].dtype
            )

    return (
        out_inputs,
        out_slots,
        out_mask,
        out_hold,
        out_tprobs,
        out_tmask,
        out_offsets,
        out_hdur,
    )
