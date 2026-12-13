"""Two-pass self-conditioning helpers for Stage-1 placement models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage1 import audio_context, constants

__all__ = [
    "apply_draft_conditioning",
    "build_self_cond_draft_probs",
    "init_self_conditioning",
    "run_with_self_conditioning",
]


def build_self_cond_draft_probs(
    logits: torch.Tensor,
    inputs: dict[str, torch.Tensor],
    *,
    dropout_p: float = 0.0,
    mask_top_ratio: float = 0.0,
    audio_nonzero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute audio-gated Pass-1 draft probabilities and MaskGIT mask.

    When ``mask_top_ratio > 0.0``, ranks active (``beat_mask & audio_nonzero``)
    beats by summed 48-slot Bernoulli entropy without ``.item()`` calls and
    zeros the top ``ceil(mask_top_ratio * n_active)`` uncertain beats,
    leaving only confident anchor beats unmasked.

    Args:
        logits: Pass-1 48-slot logits ``(B, T, 48)``.
        inputs: Model input dict containing ``audio`` and optional ``beat_mask``.
        dropout_p: Optional dropout probability applied during Pass-2 train.
        mask_top_ratio: Fraction in ``[0, 1)`` of highest-entropy valid
            beats to mask out (``0.0`` disables MaskGIT anchor masking).

    Returns:
        Tuple ``(draft_probs, remasked_uncertain_mask)`` where
        ``draft_probs`` is ``(B, T, 48)`` zeroed on padded/zero-audio/masked
        beats and ``remasked_uncertain_mask`` is boolean ``(B, T)`` when
        ``mask_top_ratio > 0.0`` else ``None``.

    Raises:
        ValueError: If ``mask_top_ratio`` is outside ``[0, 1)``.
    """
    ratio = float(mask_top_ratio)
    if not 0.0 <= ratio < 1.0:
        raise ValueError(
            f"self_cond_mask_top_ratio must be in [0, 1), got {mask_top_ratio}"
        )
    if audio_nonzero is None:
        audio = inputs["audio"]
        beat_mask, _ = audio_context.resolve_beat_mask_with_hint(inputs, audio)
        audio_nonzero = audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
    else:
        raw_bm = inputs.get("beat_mask")
        beat_mask = (
            raw_bm.to(dtype=torch.bool)
            if raw_bm is not None
            else torch.ones_like(audio_nonzero, dtype=torch.bool)
        )
    active_bool = beat_mask.to(dtype=torch.bool) & audio_nonzero
    p_raw = torch.sigmoid(logits.float()).detach()
    remasked_uncertain: torch.Tensor | None = None
    if ratio > 0.0:
        p_clip = p_raw.clamp(1e-6, 1.0 - 1e-6)
        beat_entropy = -(
            p_clip * torch.log(p_clip) + (1.0 - p_clip) * torch.log(1.0 - p_clip)
        ).sum(dim=-1)
        score = torch.where(
            active_bool,
            beat_entropy + 1.0,
            torch.zeros_like(beat_entropy),
        )
        order = torch.argsort(score, dim=-1, descending=True, stable=True)
        rank = torch.argsort(order, dim=-1)
        n_active = active_bool.sum(dim=-1, keepdim=True).to(dtype=torch.float32)
        k_mask = torch.ceil(ratio * n_active).to(dtype=rank.dtype)
        remasked_uncertain = active_bool & (rank < k_mask)
        keep_mask = active_bool & ~remasked_uncertain
    else:
        keep_mask = active_bool
    p_draft = (p_raw * keep_mask.to(dtype=torch.float32).unsqueeze(-1)).to(
        dtype=logits.dtype
    )
    if dropout_p > 0.0:
        p_draft = nn_func.dropout(p_draft, p=dropout_p, training=True)
    return p_draft, remasked_uncertain


def init_self_conditioning(
    self: Any,
    *,
    beat_width: int,
    self_cond_prob: float = 0.0,
    self_cond_dropout: float = 0.40,
    self_cond_mask_top_ratio: float = 0.0,
) -> None:
    """Initialize zero-init 2-pass draft projection only when enabled.

    Args:
        beat_width: Beat-resolution hidden width injected before the
            beat backbone.
        self_cond_prob: Probability of 2-pass refinement during training.
            When ``0.0``, no extra parameters are registered.
        self_cond_dropout: Dropout rate on Pass-1 probabilities during
            training.
        self_cond_mask_top_ratio: Fraction in ``[0, 1)`` of highest-entropy
            valid beats zeroed out in Pass-2 ``draft_probs`` (MaskGIT).

    Raises:
        ValueError: If ``self_cond_prob`` is outside ``[0, 1]`` or
            ``self_cond_dropout`` / ``self_cond_mask_top_ratio`` is outside
            ``[0, 1)``.
    """
    prob = float(self_cond_prob)
    drop = float(self_cond_dropout)
    ratio = float(self_cond_mask_top_ratio)
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"self_cond_prob must be in [0, 1], got {self_cond_prob}")
    if not 0.0 <= drop < 1.0:
        raise ValueError(
            f"self_cond_dropout must be in [0, 1), got {self_cond_dropout}"
        )
    if not 0.0 <= ratio < 1.0:
        raise ValueError(
            f"self_cond_mask_top_ratio must be in [0, 1), got {self_cond_mask_top_ratio}"
        )
    self.self_cond_prob = prob
    self.self_cond_dropout = drop
    self.self_cond_mask_top_ratio = ratio
    if prob > 0.0:
        # 48 slot probs + [sum(p_draft), max(p_draft)] beat summary = 50 dims.
        self.draft_proj = nn.Linear(constants.N_SLOTS + 2, beat_width, bias=False)
        nn.init.zeros_(self.draft_proj.weight)
    else:
        self.draft_proj = None


def apply_draft_conditioning(
    self: Any,
    global_h: torch.Tensor,
    draft_probs: torch.Tensor | None,
    beat_mask: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    audio_nonzero: torch.Tensor | None = None,
) -> torch.Tensor:
    """Add audio-gated projected draft slot probabilities + beat summary.

    Args:
        global_h: Beat hidden states ``(B, T, beat_width)``.
        draft_probs: Optional Pass-1 slot probabilities ``(B, T, 48)``.
        beat_mask: Boolean valid-beat mask ``(B, T)``.
        audio: Input audio tensor ``(B, T, ...)`` used to zero-gate
            ``draft_probs`` on exact-zero beats so post-training ``zeros``
            grounding remains exact.
        audio_nonzero: Optional precomputed boolean ``(B, T)`` non-zero audio mask.

    Returns:
        Conditioned hidden states masked on padded beats.
    """
    if self.draft_proj is None or draft_probs is None:
        return global_h
    if audio_nonzero is None:
        assert audio is not None
        audio_nonzero = audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
    m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
    active_mask = (
        (beat_mask.to(dtype=torch.bool) & audio_nonzero)
        .to(dtype=global_h.dtype)
        .unsqueeze(-1)
    )
    p_masked = draft_probs.to(dtype=global_h.dtype) * active_mask
    p_sum = p_masked.sum(dim=-1, keepdim=True)
    p_max = p_masked.amax(dim=-1, keepdim=True)
    draft_feat = torch.cat([p_masked, p_sum, p_max], dim=-1)
    return (global_h + self.draft_proj(draft_feat)) * m_beat


def run_with_self_conditioning(
    self: Any,
    inputs: dict[str, torch.Tensor],
    forward_once: Callable[
        [torch.Tensor | None], tuple[torch.Tensor, dict[str, torch.Tensor] | None]
    ],
    *,
    draft_probs: torch.Tensor | None = None,
    audio_nonzero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Run 1-pass or deterministic eval 2-pass self-conditioned forward.

    During training, callers (such as ``trainers.train_placement``) pass
    ``draft_probs`` explicitly on Pass 2 outside ``torch.compile`` so
    Dynamo compiles single static graphs with zero RNG graph breaks. During
    eval (``not self.training``), ``draft_probs=None`` automatically executes
    deterministic Pass 1 -> Pass 2.

    Args:
        inputs: Model input dictionary containing ``audio`` and optional mask.
        forward_once: Single-pass callable taking optional ``draft_probs``.
        draft_probs: Optional explicit Pass-1 probability tensor ``(B, T, 48)``.
        audio_nonzero: Optional precomputed boolean ``(B, T)`` non-zero audio mask.

    Returns:
        Final ``(logits, aux)`` tuple from Pass 1 or Pass 2.
    """
    if self.self_cond_prob <= 0.0 or self.draft_proj is None:
        return forward_once(None)
    if draft_probs is not None:
        return forward_once(draft_probs)
    if self.training:
        return forward_once(None)
    with torch.no_grad():
        logits_1, _ = forward_once(None)
    p_draft, _ = self.build_self_cond_draft_probs(
        logits_1,
        inputs,
        dropout_p=0.0,
        mask_top_ratio=self.self_cond_mask_top_ratio,
        audio_nonzero=audio_nonzero,
    )
    return forward_once(p_draft)
