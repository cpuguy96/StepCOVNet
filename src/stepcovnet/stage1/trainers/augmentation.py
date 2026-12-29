"""Silence-negative batch augmentation and self-conditioning draft helpers."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

from stepcovnet.stage1 import constants
from stepcovnet.stage1.models import families as arch_families


def _shift_beat_frame_tensor(
    tensor: torch.Tensor,
    df_audio: torch.Tensor,
    *,
    f_audio: int,
    beat_mask: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Shift ``(B, T, F, ...)`` along flattened ``T * F`` frames with zero padding."""
    if tensor.ndim < 4:
        return tensor
    batch_size = int(tensor.shape[0])
    n_beats = int(tensor.shape[1])
    f_t = int(tensor.shape[2])
    total_frames = n_beats * f_t
    if batch_size == 0 or total_frames == 0:
        return tensor
    flat = tensor.reshape(batch_size, total_frames, -1)
    feat_dim = flat.shape[-1]
    pos = torch.arange(total_frames, device=tensor.device, dtype=torch.long).unsqueeze(
        0
    )
    if f_t == f_audio or f_t % f_audio == 0:
        scale = f_t // f_audio
        df_t = df_audio if scale == 1 else df_audio * scale
        if (
            not torch.compiler.is_compiling()
            and tensor.device.type in ("cuda", "cpu")
            and df_t.device.type == "cpu"
        ):
            shifts = df_t.tolist()
            if inplace and not tensor.requires_grad and flat.is_contiguous():
                chunk_frames = 4096
                for b_idx, shift in enumerate(shifts):
                    s = int(shift)
                    if s == 0:
                        continue
                    row = flat[b_idx]
                    if abs(s) >= total_frames:
                        row.zero_()
                    elif s > 0:
                        end = total_frames
                        while end > s:
                            start = max(s, end - chunk_frames)
                            row[start:end].copy_(row[start - s : end - s].clone())
                            end = start
                        row[:s].zero_()
                    else:
                        abs_s = -s
                        start = 0
                        limit = total_frames - abs_s
                        while start < limit:
                            end = min(limit, start + chunk_frames)
                            row[start:end].copy_(
                                row[start + abs_s : end + abs_s].clone()
                            )
                            start = end
                        row[limit:].zero_()
                shifted = flat.reshape(tensor.shape)
            else:
                out = torch.zeros_like(flat)
                for b_idx, shift in enumerate(shifts):
                    s = int(shift)
                    if s == 0:
                        out[b_idx].copy_(flat[b_idx])
                    elif s > 0:
                        if s < total_frames:
                            out[b_idx, s:].copy_(flat[b_idx, :-s])
                    else:
                        abs_s = -s
                        if abs_s < total_frames:
                            out[b_idx, :-abs_s].copy_(flat[b_idx, abs_s:])
                shifted = out.reshape(tensor.shape)
            if beat_mask is not None:
                mask_view = beat_mask.view(
                    batch_size, n_beats, *([1] * (tensor.ndim - 2))
                ).to(dtype=shifted.dtype)
                shifted.mul_(mask_view)
            return shifted
        df_dev = df_t.to(device=tensor.device, dtype=torch.long)
        src_idx = pos - df_dev.unsqueeze(1)
        valid = (src_idx >= 0) & (src_idx < total_frames)
        gather_idx = (
            src_idx.clamp(0, total_frames - 1).unsqueeze(-1).expand(-1, -1, feat_dim)
        )
        shifted_flat = torch.gather(flat, 1, gather_idx) * valid.unsqueeze(-1).to(
            dtype=flat.dtype
        )
    else:
        df_f = df_audio.to(device=tensor.device, dtype=torch.float32) * (
            float(f_t) / float(f_audio)
        )
        src_f = pos.to(dtype=torch.float32) - df_f.unsqueeze(1)
        idx0 = torch.floor(src_f).to(dtype=torch.long)
        idx1 = idx0 + 1
        w1 = (src_f - idx0.to(dtype=torch.float32)).unsqueeze(-1)
        w0 = 1.0 - w1
        v0 = (idx0 >= 0) & (idx0 < total_frames)
        v1 = (idx1 >= 0) & (idx1 < total_frames)
        flat_fp32 = flat.to(dtype=torch.float32)
        g0 = torch.gather(
            flat_fp32,
            1,
            idx0.clamp(0, total_frames - 1).unsqueeze(-1).expand(-1, -1, feat_dim),
        ) * v0.unsqueeze(-1).to(dtype=torch.float32)
        g1 = torch.gather(
            flat_fp32,
            1,
            idx1.clamp(0, total_frames - 1).unsqueeze(-1).expand(-1, -1, feat_dim),
        ) * v1.unsqueeze(-1).to(dtype=torch.float32)
        shifted_flat = (w0 * g0 + w1 * g1).to(dtype=flat.dtype)
    shifted = shifted_flat.reshape(tensor.shape)
    if beat_mask is not None:
        mask_view = beat_mask.view(batch_size, n_beats, *([1] * (tensor.ndim - 2))).to(
            dtype=shifted.dtype
        )
        shifted = shifted * mask_view
    return shifted


def apply_beat_grid_jitter_aug(
    inputs: dict[str, torch.Tensor],
    subslot_offsets: torch.Tensor | None = None,
    *,
    max_frames: int = 0,
    training: bool = True,
    slots: torch.Tensor | None = None,
    shift_frames: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    inplace: bool = False,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """Apply per-sample sub-beat frame jitter during training.

    Samples integer ``df ~ Uniform[-max_frames, +max_frames]`` per batch sample
    and shifts ``audio``, ``transient`` (when present), and ``beat_act`` (when
    present) along flattened ``(B, T * F, ...)`` with zero-padded edge frames,
    keeping canonical ``slots`` anchored and shifting ``subslot_offsets`` by
    ``+df * (48 / F_audio)`` clamped to ``[-0.5, +0.5]`` on active positive slots.

    Args:
        inputs: Model input dict containing ``"audio"`` and optional
            ``"transient"``, ``"beat_act"``, and ``"beat_mask"`` / ``"mask"``.
        subslot_offsets: Optional sub-slot residual targets ``(B, T, 48)``.
        max_frames: Maximum absolute shift in input audio frames (``0`` disables).
        training: Only active when ``True``; returns inputs untouched in eval.
        slots: Optional binary slot targets ``(B, T, 48)`` used to keep
            non-positive slots at ``0.0`` when shifting ``subslot_offsets``.
        shift_frames: Optional explicit per-sample integer frame shifts ``(B,)``
            for deterministic unit testing.
        generator: Optional PyTorch RNG generator for deterministic sampling.

    Returns:
        Tuple ``(updated_inputs, updated_subslot_offsets)``.

    Raises:
        ValueError: If ``max_frames`` is outside ``[0, 4]`` or ``audio`` is < 4D.
    """
    max_f = int(max_frames)
    if max_f < 0 or max_f > 4:
        raise ValueError(
            f"beat_grid_jitter_max_frames must be in [0, 4], got {max_frames}"
        )
    if not training or max_f == 0:
        return inputs, subslot_offsets
    audio = inputs["audio"]
    if audio.ndim < 4:
        raise ValueError(
            f"inputs['audio'] must have shape (B, T, F, ...), got {tuple(audio.shape)}"
        )
    batch_size = int(audio.shape[0])
    n_beats = int(audio.shape[1])
    f_audio = int(audio.shape[2])
    if batch_size == 0 or n_beats == 0 or f_audio == 0:
        return inputs, subslot_offsets

    beat_mask: torch.Tensor | None = None
    if "beat_mask" in inputs:
        beat_mask = inputs["beat_mask"][:, :n_beats].to(
            device=audio.device, dtype=torch.bool
        )
    elif "mask" in inputs:
        beat_mask = inputs["mask"][:, :n_beats].to(
            device=audio.device, dtype=torch.bool
        )

    use_cpu_shifts = not torch.compiler.is_compiling() and audio.device.type in (
        "cuda",
        "cpu",
    )
    if shift_frames is not None:
        if use_cpu_shifts and shift_frames.device.type == "cpu":
            df = shift_frames.detach().to(dtype=torch.long).reshape(batch_size)
        else:
            df = shift_frames.to(device=audio.device, dtype=torch.long).reshape(
                batch_size
            )
    elif generator is not None:
        gen_dev = (
            generator.device
            if use_cpu_shifts and generator.device.type == "cpu"
            else audio.device
        )
        df = torch.randint(
            -max_f,
            max_f + 1,
            (batch_size,),
            device=gen_dev,
            dtype=torch.long,
            generator=generator,
        )
    else:
        sample_dev = torch.device("cpu") if use_cpu_shifts else audio.device
        df = torch.randint(
            -max_f,
            max_f + 1,
            (batch_size,),
            device=sample_dev,
            dtype=torch.long,
        )

    updated = dict(inputs)
    updated["audio"] = _shift_beat_frame_tensor(
        audio, df, f_audio=f_audio, beat_mask=beat_mask, inplace=inplace
    )
    if "transient" in inputs:
        updated["transient"] = _shift_beat_frame_tensor(
            inputs["transient"],
            df,
            f_audio=f_audio,
            beat_mask=beat_mask,
            inplace=inplace,
        )
    if "beat_act" in inputs:
        updated["beat_act"] = _shift_beat_frame_tensor(
            inputs["beat_act"],
            df,
            f_audio=f_audio,
            beat_mask=beat_mask,
            inplace=inplace,
        )

    new_offsets = subslot_offsets
    if subslot_offsets is not None:
        delta_slots = df.to(device=subslot_offsets.device, dtype=torch.float32) * (
            float(constants.N_SLOTS) / float(f_audio)
        )
        shifted_off = (
            (
                subslot_offsets.to(dtype=torch.float32)
                + delta_slots.view(batch_size, 1, 1)
            )
            .clamp(-0.5, 0.5)
            .to(dtype=subslot_offsets.dtype)
        )
        if slots is not None:
            pos_mask = slots[:, :n_beats] > 0.5
            if beat_mask is not None:
                pos_mask = pos_mask & beat_mask.unsqueeze(-1)
            new_offsets = torch.where(
                pos_mask, shifted_off, torch.zeros_like(subslot_offsets)
            )
        elif beat_mask is not None:
            new_offsets = shifted_off * beat_mask.unsqueeze(-1).to(
                dtype=subslot_offsets.dtype
            )
        else:
            new_offsets = shifted_off

    return updated, new_offsets


def build_self_cond_draft_probs(
    logits: torch.Tensor,
    inputs: dict[str, torch.Tensor],
    *,
    dropout_p: float,
    mask_top_ratio: float = 0.0,
    phrase_block_prob: float = 0.0,
    hard_anchor_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Delegate Pass-1 draft probability and MaskGIT masking to ``arch_families``."""
    return arch_families.BaseStage1PlacementModel.build_self_cond_draft_probs(
        logits,
        inputs,
        dropout_p=dropout_p,
        mask_top_ratio=mask_top_ratio,
        phrase_block_prob=phrase_block_prob,
        hard_anchor_prob=hard_anchor_prob,
    )


def apply_silence_negative_aug_impl(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    hold_slots: torch.Tensor | None,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
    *,
    real_beat_counts: Sequence[int] | None = None,
    teacher_probs: torch.Tensor | None = None,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Apply silence-negative augmentation and optionally mirror to ``teacher_probs``."""
    if prob <= 0.0:
        return inputs, slots, hold_slots, teacher_probs
    batch_size = int(mask.shape[0])
    if batch_size == 1:
        if rng.random() >= prob:
            return inputs, slots, hold_slots, teacher_probs
        selected_indices = [0]
    else:
        selected_indices = [b for b in range(batch_size) if rng.random() < prob]
        if not selected_indices:
            return inputs, slots, hold_slots, teacher_probs

    audio = inputs["audio"].clone()
    new_slots = slots.clone()
    new_hold = hold_slots.clone() if hold_slots is not None else None
    new_teacher = teacher_probs.clone() if teacher_probs is not None else None
    beat_act = inputs["beat_act"].clone() if "beat_act" in inputs else None
    transient = inputs["transient"].clone() if "transient" in inputs else None
    parent_probs = inputs["parent_probs"].clone() if "parent_probs" in inputs else None
    parent_density = (
        inputs["parent_density"].clone() if "parent_density" in inputs else None
    )
    computed_counts = (
        [int(v) for v in mask.sum(dim=1).tolist()]
        if real_beat_counts is None
        else real_beat_counts
    )
    for b_idx in selected_indices:
        n_real = int(computed_counts[b_idx])
        if n_real < 4 or rng.random() < 0.5:
            audio[b_idx].zero_()
            new_slots[b_idx].zero_()
            if new_hold is not None:
                new_hold[b_idx].zero_()
            if new_teacher is not None:
                new_teacher[b_idx].zero_()
            if beat_act is not None:
                beat_act[b_idx].zero_()
            if transient is not None:
                transient[b_idx].zero_()
            if parent_probs is not None:
                parent_probs[b_idx].zero_()
            if parent_density is not None:
                parent_density[b_idx].zero_()
        else:
            max_span = min(32, max(4, n_real // 3))
            span_len = rng.randint(4, max_span)
            start = 0 if rng.random() < 0.5 else rng.randint(0, n_real - span_len)
            audio[b_idx, start : start + span_len].zero_()
            new_slots[b_idx, start : start + span_len].zero_()
            if new_hold is not None:
                new_hold[b_idx, start : start + span_len].zero_()
            if new_teacher is not None:
                new_teacher[b_idx, start : start + span_len].zero_()
            if beat_act is not None:
                beat_act[b_idx, start : start + span_len].zero_()
            if transient is not None:
                transient[b_idx, start : start + span_len].zero_()
            if parent_probs is not None:
                parent_probs[b_idx, start : start + span_len].zero_()
    updated = {**inputs, "audio": audio}
    if beat_act is not None:
        updated["beat_act"] = beat_act
    if transient is not None:
        updated["transient"] = transient
    if parent_probs is not None:
        updated["parent_probs"] = parent_probs
    if parent_density is not None:
        updated["parent_density"] = parent_density
    return updated, new_slots, new_hold, new_teacher


def apply_silence_negative_aug_with_holds(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    hold_slots: torch.Tensor | None,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
    *,
    real_beat_counts: Sequence[int] | None = None,
    teacher_probs: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
    """Apply silence-negative augmentation and mirror zeroed beats to ``hold_slots``."""
    updated, new_slots, new_hold, _ = apply_silence_negative_aug_impl(
        inputs,
        slots,
        hold_slots,
        mask,
        rng,
        prob,
        real_beat_counts=real_beat_counts,
        teacher_probs=teacher_probs,
    )
    return updated, new_slots, new_hold


def apply_silence_negative_aug(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Randomly zero audio and slot targets on a full chart or contiguous beat span.

    Preserves ``difficulty`` and ``bpm`` conditioning so the model learns that
    silent audio yields zero steps regardless of target density, without mutating
    cached input tensors in place.

    Args:
        inputs: Batch model input mapping containing ``"audio"`` tensor.
        slots: Ground-truth binary slot targets tensor.
        mask: Valid-beat mask tensor ``(B, T)``.
        rng: Random generator controlling silence sampling and span length.
        prob: Probability of applying silence-negative augmentation.

    Returns:
        Tuple of ``(inputs, slots)`` with cloned, zeroed audio and slot tensors
        when sampled, or the original inputs and slots unchanged otherwise.
    """
    updated, new_slots, _ = apply_silence_negative_aug_with_holds(
        inputs, slots, None, mask, rng, prob
    )
    return updated, new_slots


__all__ = [
    "apply_beat_grid_jitter_aug",
    "apply_silence_negative_aug",
    "apply_silence_negative_aug_impl",
    "apply_silence_negative_aug_with_holds",
    "build_self_cond_draft_probs",
]
