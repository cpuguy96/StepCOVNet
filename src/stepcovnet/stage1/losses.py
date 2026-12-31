"""Masked grid-weighted placement, auxiliary beat, and R-Drop losses for ITGPT."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage1 import beat_vocab_losses, constants, loss_weights, timing_losses

# Public re-exports from cohesive loss siblings.
as_3d_slot_weights = loss_weights.as_3d_slot_weights
as_fp32 = loss_weights.as_fp32
bce_with_logits_elem = loss_weights.bce_with_logits_elem
compute_beat_aux_loss = loss_weights.compute_beat_aux_loss
compute_beat_count_loss = loss_weights.compute_beat_count_loss
compute_chart_density_loss = loss_weights.compute_chart_density_loss
compute_kd_bernoulli_loss = loss_weights.compute_kd_bernoulli_loss
compute_relative_density_loss = loss_weights.compute_relative_density_loss
compute_soft_ece_loss = loss_weights.compute_soft_ece_loss
compute_subdiv_grouped_dice_loss = loss_weights.compute_subdiv_grouped_dice_loss
compute_subslot_offset_loss = loss_weights.compute_subslot_offset_loss
grid_importance_weights = loss_weights.grid_importance_weights
match_fp32_device = loss_weights.match_fp32_device
smooth_l1 = loss_weights.smooth_l1
subdivision_confusion_neg_weights = loss_weights.subdivision_confusion_neg_weights
subdivision_pos_weights = loss_weights.subdivision_pos_weights

apply_beat_vocab_decode_blend = beat_vocab_losses.apply_beat_vocab_decode_blend
compute_beat_cardinality_loss = beat_vocab_losses.compute_beat_cardinality_loss
compute_beat_transition_loss = beat_vocab_losses.compute_beat_transition_loss
compute_beat_transition_weights = beat_vocab_losses.compute_beat_transition_weights
compute_beat_vocab_loss = beat_vocab_losses.compute_beat_vocab_loss
compute_beat_vocab_targets = beat_vocab_losses.compute_beat_vocab_targets
mine_beat_vocab_patterns = beat_vocab_losses.mine_beat_vocab_patterns

blur_1d_sigma1 = timing_losses.blur_1d_sigma1
blur_1d_sigma2 = timing_losses.blur_1d_sigma2
compute_samebeat_subdiv_kl_loss = timing_losses.compute_samebeat_subdiv_kl_loss
compute_timing_emd_loss = timing_losses.compute_timing_emd_loss
compute_timing_kernel_dice_loss = timing_losses.compute_timing_kernel_dice_loss
compute_timing_local_ce_loss = timing_losses.compute_timing_local_ce_loss
compute_timing_peak_sharpness_loss = timing_losses.compute_timing_peak_sharpness_loss
soft_dice_1d = timing_losses.soft_dice_1d

# Non-__all__ compatibility aliases for pre-split private names.
_as_fp32 = as_fp32
_match_fp32_device = match_fp32_device
_as_3d_slot_weights = as_3d_slot_weights
_bce_with_logits_elem = bce_with_logits_elem
_smooth_l1 = smooth_l1
_blur_1d_sigma1 = blur_1d_sigma1
_blur_1d_sigma2 = blur_1d_sigma2
_soft_dice_1d = soft_dice_1d


class ItgptPlacementLoss(nn.Module):
    """Masked grid-weighted slot BCE-with-logits with smoothing, Dice, and calibration.

    Takes raw float32 logits for numerical stability under mixed precision.

    Args:
        label_smoothing: Binary label smoothing factor in ``[0, 1)`` mapping
            targets ``y -> y * (1 - eps) + 0.5 * eps`` (or ``y * (1 - eps)``
            when ``positive_only_smoothing=True``; default ``0.0``).
        dice_loss_weight: Non-negative weight for an additive masked soft-Dice
            term computed on ``sigmoid(logits)`` and raw binary targets over
            real beats (``0.0`` disables).
        bce_pos_weight: Positive class weight passed to
            ``binary_cross_entropy_with_logits`` (``1.0`` disables).
        dice_slot_scope: Slot subset over which soft-Dice is computed
            (``"all"`` uses all 48 slots; ``"fine_subdiv"`` restricts Dice to
            16th off-beats and 24th triplets with Laplace smoothing and
            zero-target gating; ``"subdiv_grouped"`` computes 3 independent
            zero-target-gated Soft-Dice terms for ``16th_off``, ``24th``, and
            ``swung16`` averaged equally over active groups).
        normalize_by_valid_beats: If True, divide masked beat losses by the
            number of real beats (``mask.sum()``). If False, divide by the
            total padded beat count (mean over batch and beat axes).
        positive_only_smoothing: When True and ``label_smoothing > 0``, smooth
            only positive targets (``1 -> 1 - eps``) while keeping ``0 -> 0.0``.
        chart_density_loss_weight: Weight on masked chart expected-density
            ``SmoothL1(beta=0.05)`` loss (``0.0`` disables).
        beat_count_loss_weight: Weight on masked per-beat expected step count
            ``SmoothL1(beta=0.25)`` loss (``0.0`` disables).
        soft_ece_loss_weight: Weight on differentiable Gaussian-kernel Soft-ECE
            calibration loss (``0.0`` disables).
        soft_ece_min_prob: Inclusive lower probability bound for Soft-ECE
            bins/samples (default ``0.0`` preserves legacy behavior).
        soft_ece_max_prob: Inclusive upper probability bound for Soft-ECE
            bins/samples (default ``1.0`` preserves legacy behavior).
        subdiv_quarter_pos_weight: Multiplicative ``pos_weight`` override for
            quarter slots ``[0]`` (``1.0`` disables).
        subdiv_16th_off_pos_weight: Multiplicative ``pos_weight`` override for
            16th off-beat slots ``[12, 36]`` (``1.0`` disables).
        subdiv_24th_pos_weight: Multiplicative ``pos_weight`` override for
            24th triplet slots ``[8, 16, 32, 40]`` (``1.0`` disables).
        subdiv_32nd_pos_weight: Multiplicative ``pos_weight`` override for
            32nd-note slots ``[6, 18, 30, 42]`` (``1.0`` disables).
        subdiv_swung16_pos_weight: Multiplicative ``pos_weight`` override for
            swung-16th slots ``[15, 39]`` (``1.0`` disables).
        grid_weight_24th: Optional grid importance weight override for 24th
            triplet slots ``[8, 16, 32, 40]`` (``None`` preserves
            ``GRID_WEIGHT_24TH``).
        grid_weight_swung16: Optional grid importance weight override for
            swung-16th slots ``[15, 39]`` (``None`` preserves
            ``GRID_WEIGHT_MICRO``).
        subdiv_confusion_neg_weight: Negative-class BCE multiplier ``>= 1.0``
            on half-beat confusable-neighbor slots (``1.0`` disables).
        asl_gamma_pos: Positive focusing exponent for Asymmetric Focal Loss
            (``0.0`` disables).
        asl_gamma_neg: Negative focusing exponent for Asymmetric Focal Loss
            (``0.0`` disables).
        asl_clip: Probability margin shift in ``[0.0, 1.0)`` subtracted from
            negative slot probabilities before ``asl_gamma_neg`` focusing
            (``0.0`` disables).
        hold_end_slot_pos_weight: Multiplicative ``pos_weight`` applied to
            ground-truth ``hold_end`` slots in ``hold_slots[..., 1]``
            (``1.0`` disables).
        inside_hold_fp_neg_weight: Negative-class BCE multiplier on negative
            slots strictly inside active holds in ``hold_slots[..., 2]``
            (``1.0`` disables).
        micro_neighbor_neg_weight: Negative-class BCE multiplier ``>= 1.0``
            on ``±1, ±2`` slots around positives (``1.0`` disables).
        include_32nd_in_subdiv_dice: When True, include ``INDICES_32ND`` inside
            ``subdiv_grouped`` Dice (``False`` disables).
        relative_density_loss_weight: Weight on masked chart-level relative
            expected-density ``SmoothL1(beta=0.05)`` loss (``0.0`` disables).
        low_density_pos_boost: Multiplicative positive-class BCE boost factor
            ``>= 0.0`` scaling ``pos_weight`` by
            ``1 + boost * clamp(2.0 - dens, 0.0, 1.5)`` (``0.0`` disables).

    Raises:
        ValueError: If ``label_smoothing`` is outside ``[0, 1)``, weights are
            negative, ``pos_weight`` or ``grid_weight_*`` overrides are not
            positive, ``asl_*`` parameters are out of range, hold/confusion
            weights are ``< 1.0``, or ``dice_slot_scope`` is invalid.
    """

    def __init__(
        self,
        label_smoothing: float = 0.0,
        dice_loss_weight: float = 0.0,
        bce_pos_weight: float = 1.0,
        *,
        dice_slot_scope: str = constants.DICE_SLOT_SCOPE_ALL,
        normalize_by_valid_beats: bool = False,
        positive_only_smoothing: bool = False,
        chart_density_loss_weight: float = 0.0,
        beat_count_loss_weight: float = 0.0,
        soft_ece_loss_weight: float = 0.0,
        soft_ece_min_prob: float = 0.0,
        soft_ece_max_prob: float = 1.0,
        subdiv_quarter_pos_weight: float = 1.0,
        subdiv_16th_off_pos_weight: float = 1.0,
        subdiv_24th_pos_weight: float = 1.0,
        subdiv_32nd_pos_weight: float = 1.0,
        subdiv_swung16_pos_weight: float = 1.0,
        grid_weight_24th: float | None = None,
        grid_weight_swung16: float | None = None,
        subdiv_confusion_neg_weight: float = 1.0,
        asl_gamma_pos: float = 0.0,
        asl_gamma_neg: float = 0.0,
        asl_clip: float = 0.0,
        hold_end_slot_pos_weight: float = 1.0,
        inside_hold_fp_neg_weight: float = 1.0,
        micro_neighbor_neg_weight: float = 1.0,
        include_32nd_in_subdiv_dice: bool = False,
        relative_density_loss_weight: float = 0.0,
        low_density_pos_boost: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(label_smoothing) < 1.0:
            raise ValueError(
                f"label_smoothing must be in [0, 1), got {label_smoothing}"
            )
        if float(dice_loss_weight) < 0.0:
            raise ValueError(f"dice_loss_weight must be >= 0, got {dice_loss_weight}")
        if float(bce_pos_weight) <= 0.0:
            raise ValueError(f"bce_pos_weight must be positive, got {bce_pos_weight}")
        if dice_slot_scope not in constants.DICE_SLOT_SCOPES:
            raise ValueError(
                f"dice_slot_scope must be one of {constants.DICE_SLOT_SCOPES}, "
                f"got {dice_slot_scope!r}"
            )
        for name, val in (
            ("chart_density_loss_weight", chart_density_loss_weight),
            ("beat_count_loss_weight", beat_count_loss_weight),
            ("soft_ece_loss_weight", soft_ece_loss_weight),
            ("relative_density_loss_weight", relative_density_loss_weight),
            ("low_density_pos_boost", low_density_pos_boost),
        ):
            if float(val) < 0.0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        min_ece_p = float(soft_ece_min_prob)
        max_ece_p = float(soft_ece_max_prob)
        if not (0.0 <= min_ece_p <= 1.0 and 0.0 <= max_ece_p <= 1.0) or (
            min_ece_p >= max_ece_p
        ):
            raise ValueError(
                "soft_ece_min_prob and soft_ece_max_prob must satisfy "
                "0 <= min < max <= 1, "
                f"got [{soft_ece_min_prob}, {soft_ece_max_prob}]"
            )
        for name, val in (
            ("subdiv_quarter_pos_weight", subdiv_quarter_pos_weight),
            ("subdiv_16th_off_pos_weight", subdiv_16th_off_pos_weight),
            ("subdiv_24th_pos_weight", subdiv_24th_pos_weight),
            ("subdiv_32nd_pos_weight", subdiv_32nd_pos_weight),
            ("subdiv_swung16_pos_weight", subdiv_swung16_pos_weight),
        ):
            if float(val) <= 0.0:
                raise ValueError(f"{name} must be positive, got {val}")
        if grid_weight_24th is not None and float(grid_weight_24th) <= 0.0:
            raise ValueError(
                f"grid_weight_24th must be positive, got {grid_weight_24th}"
            )
        if grid_weight_swung16 is not None and float(grid_weight_swung16) <= 0.0:
            raise ValueError(
                f"grid_weight_swung16 must be positive, got {grid_weight_swung16}"
            )
        for name, val in (
            ("asl_gamma_pos", asl_gamma_pos),
            ("asl_gamma_neg", asl_gamma_neg),
        ):
            if float(val) < 0.0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        if not 0.0 <= float(asl_clip) < 1.0:
            raise ValueError(f"asl_clip must be in [0, 1), got {asl_clip}")
        for name, val in (
            ("hold_end_slot_pos_weight", hold_end_slot_pos_weight),
            ("inside_hold_fp_neg_weight", inside_hold_fp_neg_weight),
            ("subdiv_confusion_neg_weight", subdiv_confusion_neg_weight),
            ("micro_neighbor_neg_weight", micro_neighbor_neg_weight),
        ):
            if float(val) < 1.0:
                raise ValueError(f"{name} must be >= 1.0, got {val}")

        self.label_smoothing = float(label_smoothing)
        self.dice_loss_weight = float(dice_loss_weight)
        self.bce_pos_weight = float(bce_pos_weight)
        self.dice_slot_scope = str(dice_slot_scope)
        self.normalize_by_valid_beats = bool(normalize_by_valid_beats)
        self.positive_only_smoothing = bool(positive_only_smoothing)
        self.chart_density_loss_weight = float(chart_density_loss_weight)
        self.beat_count_loss_weight = float(beat_count_loss_weight)
        self.soft_ece_loss_weight = float(soft_ece_loss_weight)
        self.soft_ece_min_prob = min_ece_p
        self.soft_ece_max_prob = max_ece_p
        self.subdiv_quarter_pos_weight = float(subdiv_quarter_pos_weight)
        self.subdiv_16th_off_pos_weight = float(subdiv_16th_off_pos_weight)
        self.subdiv_24th_pos_weight = float(subdiv_24th_pos_weight)
        self.subdiv_32nd_pos_weight = float(subdiv_32nd_pos_weight)
        self.subdiv_swung16_pos_weight = float(subdiv_swung16_pos_weight)
        self.grid_weight_24th = (
            None if grid_weight_24th is None else float(grid_weight_24th)
        )
        self.grid_weight_swung16 = (
            None if grid_weight_swung16 is None else float(grid_weight_swung16)
        )
        self.subdiv_confusion_neg_weight = float(subdiv_confusion_neg_weight)
        self.asl_gamma_pos = float(asl_gamma_pos)
        self.asl_gamma_neg = float(asl_gamma_neg)
        self.asl_clip = float(asl_clip)
        self.hold_end_slot_pos_weight = float(hold_end_slot_pos_weight)
        self.inside_hold_fp_neg_weight = float(inside_hold_fp_neg_weight)
        self.micro_neighbor_neg_weight = float(micro_neighbor_neg_weight)
        self.include_32nd_in_subdiv_dice = bool(include_32nd_in_subdiv_dice)
        self.relative_density_loss_weight = float(relative_density_loss_weight)
        self.low_density_pos_boost = float(low_density_pos_boost)
        self._use_asl = self.asl_gamma_pos > 0.0 or self.asl_gamma_neg > 0.0
        self._use_pos_weight = (
            self.bce_pos_weight != 1.0
            or self.subdiv_quarter_pos_weight != 1.0
            or self.subdiv_16th_off_pos_weight != 1.0
            or self.subdiv_24th_pos_weight != 1.0
            or self.subdiv_32nd_pos_weight != 1.0
            or self.subdiv_swung16_pos_weight != 1.0
        )

        grid_w = grid_importance_weights(
            grid_weight_24th=self.grid_weight_24th,
            grid_weight_swung16=self.grid_weight_swung16,
        )
        slot_pos_w = subdivision_pos_weights(
            self.bce_pos_weight,
            quarter_pos_weight=self.subdiv_quarter_pos_weight,
            off16_pos_weight=self.subdiv_16th_off_pos_weight,
            triplet24_pos_weight=self.subdiv_24th_pos_weight,
            subdiv_32nd_pos_weight=self.subdiv_32nd_pos_weight,
            swung16_pos_weight=self.subdiv_swung16_pos_weight,
        )
        ece_low, ece_high = (
            (self.soft_ece_min_prob, self.soft_ece_max_prob)
            if (self.soft_ece_min_prob > 0.0 or self.soft_ece_max_prob < 1.0)
            else (0.15, 0.85)
        )
        ece_centers = torch.linspace(ece_low, ece_high, 8, dtype=torch.float32)
        if self.dice_slot_scope == constants.DICE_SLOT_SCOPE_FINE_SUBDIV:
            dice_mask = torch.zeros(constants.N_SLOTS, dtype=torch.float32)
            for slot_idx in constants.INDICES_FINE_SUBDIV:
                dice_mask[slot_idx] = 1.0
        elif self.dice_slot_scope == constants.DICE_SLOT_SCOPE_SUBDIV_GROUPED:
            dice_mask = torch.zeros(constants.N_SLOTS, dtype=torch.float32)
            grouped_indices = (
                (
                    *constants.INDICES_16TH_OFF,
                    *constants.INDICES_24TH,
                    *constants.INDICES_32ND,
                    *constants.INDICES_SWUNG16,
                )
                if self.include_32nd_in_subdiv_dice
                else (
                    *constants.INDICES_16TH_OFF,
                    *constants.INDICES_24TH,
                    *constants.INDICES_SWUNG16,
                )
            )
            for slot_idx in grouped_indices:
                dice_mask[slot_idx] = 1.0
        else:
            dice_mask = torch.ones(constants.N_SLOTS, dtype=torch.float32)

        self.register_buffer("grid_weights", grid_w, persistent=False)
        self.register_buffer("slot_pos_weights", slot_pos_w, persistent=False)
        self.register_buffer("soft_ece_centers", ece_centers, persistent=False)
        self.register_buffer("dice_slot_mask", dice_mask, persistent=False)
        # Pre-shaped broadcast buffers avoid 1D get_attr constant-sinking crashes
        # in torch_tpu / XLA compiled graphs.
        self.register_buffer(
            "_grid_weights_3d", grid_w.view(1, 1, -1).clone(), persistent=False
        )
        self.register_buffer(
            "_slot_pos_weights_3d",
            slot_pos_w.view(1, 1, -1).clone(),
            persistent=False,
        )
        self.register_buffer(
            "_soft_ece_centers_2d",
            ece_centers.view(1, -1).clone(),
            persistent=False,
        )
        self.register_buffer(
            "_dice_slot_mask_3d",
            dice_mask.view(1, 1, -1).clone(),
            persistent=False,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        beat_mask: torch.Tensor,
        *,
        beat_loss_weights: torch.Tensor | None = None,
        grid_weights_3d: torch.Tensor | None = None,
        slot_pos_weights_3d: torch.Tensor | None = None,
        dice_slot_mask_3d: torch.Tensor | None = None,
        soft_ece_centers_2d: torch.Tensor | None = None,
        hold_slots: torch.Tensor | None = None,
        chart_density: torch.Tensor | None = None,
        intro_pos_weight: torch.Tensor | None = None,
        intro_neg_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute scalar masked slot-weighted BCE plus Dice and calibration terms.

        Args:
            logits: Raw logits ``(batch, beats, 48)``.
            targets: Binary slot targets ``(batch, beats, 48)``.
            beat_mask: Real-beat mask ``(batch, beats)`` with 1 on real beats.
            beat_loss_weights: Optional per-beat loss multipliers
                ``(batch, beats)`` (e.g. MaskGIT uncertain-beat upweighting).
            grid_weights_3d: Optional pre-shaped ``(1, 1, 48)`` grid weights
                buffer passed explicitly to avoid FX ``get_attr`` nodes.
            slot_pos_weights_3d: Optional pre-shaped ``(1, 1, 48)`` positive
                class weights buffer.
            dice_slot_mask_3d: Optional pre-shaped ``(1, 1, 48)`` Dice slot mask.
            soft_ece_centers_2d: Optional pre-shaped ``(1, 8)`` Soft-ECE centers.
            hold_slots: Optional hold/context targets ``(batch, beats, 48, 2|4)``
                for ``hold_end_slot_pos_weight`` and ``inside_hold_fp_neg_weight``.
            chart_density: Optional per-chart density tensor ``(batch, 1)`` or
                ``(batch,)`` (e.g. ``inputs["difficulty"]`` when
                ``difficulty_source == "density"``) for ``low_density_pos_boost``.
            intro_pos_weight: Optional multiplicative positive-class BCE weight
                ``(batch, beats, 1)`` (e.g. low-drum-energy melodic intro boost).
            intro_neg_weight: Optional multiplicative negative-class BCE weight
                ``(batch, beats, 1)`` (e.g. uncharted intro FP suppression).

        Returns:
            Scalar float32 loss tensor.

        Raises:
            ValueError: If ``inside_hold_fp_neg_weight > 1.0`` and ``hold_slots``
                has fewer than 3 channels.
        """
        logits_fp32 = as_fp32(logits)
        raw_targets_fp32 = as_fp32(targets)
        targets_fp32 = raw_targets_fp32
        if self.label_smoothing > 0.0:
            if self.positive_only_smoothing:
                targets_fp32 = raw_targets_fp32 * (1.0 - self.label_smoothing)
            else:
                targets_fp32 = (
                    raw_targets_fp32 * (1.0 - self.label_smoothing)
                    + 0.5 * self.label_smoothing
                )
        mask_fp32 = as_fp32(beat_mask)
        pos_w_buf: torch.Tensor = (
            slot_pos_weights_3d
            if slot_pos_weights_3d is not None
            else self._slot_pos_weights_3d  # type: ignore[assignment]
        )
        pos_weight = (
            as_3d_slot_weights(pos_w_buf, logits_fp32) if self._use_pos_weight else None
        )
        if self.hold_end_slot_pos_weight > 1.0 and hold_slots is not None:
            he_mult = 1.0 + (self.hold_end_slot_pos_weight - 1.0) * as_fp32(
                hold_slots[..., 1]
            )
            pos_weight = he_mult if pos_weight is None else pos_weight * he_mult
        if self.low_density_pos_boost > 0.0:
            if chart_density is not None:
                dens_3d = as_fp32(chart_density).reshape(-1, 1, 1)
            else:
                valid_beats = torch.clamp(mask_fp32.sum(dim=1), min=1.0)
                dens_3d = (
                    (raw_targets_fp32 * mask_fp32.unsqueeze(-1)).sum(dim=(1, 2))
                    / valid_beats
                ).reshape(-1, 1, 1)
            dens_mult = 1.0 + self.low_density_pos_boost * torch.clamp(
                2.0 - dens_3d, min=0.0, max=1.5
            )
            pos_weight = dens_mult if pos_weight is None else pos_weight * dens_mult
        if intro_pos_weight is not None:
            ipw = as_fp32(intro_pos_weight)
            pos_weight = ipw if pos_weight is None else pos_weight * ipw
        neg_weight: torch.Tensor | None = None
        if self.inside_hold_fp_neg_weight > 1.0 and hold_slots is not None:
            if int(hold_slots.shape[-1]) < 3:
                raise ValueError(
                    "inside_hold_fp_neg_weight > 1.0 requires hold_slots with >= 3 "
                    f"channels ([hs, he, active_hold, ...]), got {tuple(hold_slots.shape)}"
                )
            active_hold = as_fp32(hold_slots[..., 2])
            neg_weight = 1.0 + (self.inside_hold_fp_neg_weight - 1.0) * active_hold
        if (
            self.subdiv_confusion_neg_weight > 1.0
            or self.micro_neighbor_neg_weight > 1.0
        ):
            conf_neg_w = subdivision_confusion_neg_weights(
                raw_targets_fp32 * mask_fp32.unsqueeze(-1),
                neg_weight=self.subdiv_confusion_neg_weight,
                micro_neighbor_neg_weight=self.micro_neighbor_neg_weight,
            )
            neg_weight = conf_neg_w if neg_weight is None else neg_weight * conf_neg_w
        if intro_neg_weight is not None:
            inw = as_fp32(intro_neg_weight)
            neg_weight = inw if neg_weight is None else neg_weight * inw
        per_slot = bce_with_logits_elem(
            logits_fp32, targets_fp32, pos_weight=pos_weight, neg_weight=neg_weight
        )
        if self._use_asl:
            p_det = torch.sigmoid(logits_fp32).detach()
            pos_mod: torch.Tensor | float = (
                torch.pow(1.0 - p_det, self.asl_gamma_pos)
                if self.asl_gamma_pos > 0.0
                else 1.0
            )
            neg_mod: torch.Tensor | float = (
                torch.pow(
                    torch.clamp(p_det - self.asl_clip, min=0.0), self.asl_gamma_neg
                )
                if self.asl_gamma_neg > 0.0
                else 1.0
            )
            w_asl = raw_targets_fp32 * pos_mod + (1.0 - raw_targets_fp32) * neg_mod
            per_slot = per_slot * w_asl
        grid_w_buf: torch.Tensor = (
            grid_weights_3d if grid_weights_3d is not None else self._grid_weights_3d  # type: ignore[assignment]
        )
        per_beat = torch.mean(
            per_slot * as_3d_slot_weights(grid_w_buf, logits_fp32), dim=-1
        )
        masked = per_beat * mask_fp32
        if beat_loss_weights is not None:
            masked = masked * as_fp32(beat_loss_weights)
        if self.normalize_by_valid_beats:
            denom = torch.clamp(mask_fp32.sum(), min=1.0)
            total_loss = masked.sum() / denom
        else:
            total_loss = masked.mean()

        needs_probs = (
            self.dice_loss_weight > 0.0
            or self.chart_density_loss_weight > 0.0
            or self.relative_density_loss_weight > 0.0
            or self.beat_count_loss_weight > 0.0
            or self.soft_ece_loss_weight > 0.0
        )
        if not needs_probs:
            return total_loss

        probs = torch.sigmoid(logits_fp32)
        if self.dice_loss_weight > 0.0:
            dice_mask_buf: torch.Tensor = (
                dice_slot_mask_3d
                if dice_slot_mask_3d is not None
                else self._dice_slot_mask_3d  # type: ignore[assignment]
            )
            slot_mask = mask_fp32.unsqueeze(-1) * as_3d_slot_weights(
                dice_mask_buf, logits_fp32
            )
            masked_probs = probs * slot_mask
            masked_targets = raw_targets_fp32 * slot_mask
            if self.dice_slot_scope == constants.DICE_SLOT_SCOPE_SUBDIV_GROUPED:
                dice_loss = compute_subdiv_grouped_dice_loss(
                    masked_probs,
                    masked_targets,
                    mask_fp32,
                    include_32nd=self.include_32nd_in_subdiv_dice,
                )
            elif self.dice_slot_scope == constants.DICE_SLOT_SCOPE_FINE_SUBDIV:
                target_sum = torch.sum(masked_targets)
                smooth = 1.0
                intersection = torch.sum(masked_probs * masked_targets)
                dice_denom = torch.sum(masked_probs) + target_sum + smooth
                raw_dice = 1.0 - (2.0 * intersection + smooth) / dice_denom
                dice_loss = raw_dice * (target_sum > 0.0).to(dtype=raw_dice.dtype)
            else:
                eps = 1e-6
                intersection = torch.sum(masked_probs * masked_targets)
                dice_denom = torch.sum(masked_probs) + torch.sum(masked_targets) + eps
                dice_loss = 1.0 - (2.0 * intersection + eps) / dice_denom
            total_loss = total_loss + self.dice_loss_weight * dice_loss

        if self.chart_density_loss_weight > 0.0:
            total_loss = total_loss + self.chart_density_loss_weight * (
                compute_chart_density_loss(probs, raw_targets_fp32, mask_fp32)
            )
        if self.relative_density_loss_weight > 0.0:
            total_loss = total_loss + self.relative_density_loss_weight * (
                compute_relative_density_loss(probs, raw_targets_fp32, mask_fp32)
            )
        if self.beat_count_loss_weight > 0.0:
            total_loss = total_loss + self.beat_count_loss_weight * (
                compute_beat_count_loss(probs, raw_targets_fp32, mask_fp32)
            )
        if self.soft_ece_loss_weight > 0.0:
            centers_buf: torch.Tensor = (
                soft_ece_centers_2d
                if soft_ece_centers_2d is not None
                else self._soft_ece_centers_2d  # type: ignore[assignment]
            )
            total_loss = total_loss + self.soft_ece_loss_weight * (
                compute_soft_ece_loss(
                    probs,
                    raw_targets_fp32,
                    mask_fp32,
                    bin_centers=centers_buf,
                    min_prob=self.soft_ece_min_prob,
                    max_prob=self.soft_ece_max_prob,
                )
            )
        return total_loss


def compute_bernoulli_rdrop_kl(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    beat_mask: torch.Tensor,
    grid_weights: torch.Tensor | None = None,
    *,
    normalize_by_valid_beats: bool = False,
) -> torch.Tensor:
    """Compute masked grid-weighted bidirectional Bernoulli KL for R-Drop.

    Args:
        logits1: First stochastic pass logits ``(batch, beats, n_slots)``.
        logits2: Second stochastic pass logits ``(batch, beats, n_slots)``.
        beat_mask: Real-beat mask ``(batch, beats)`` with 1 on real beats.
        grid_weights: Optional per-slot importance weights ``(n_slots,)``.
            Defaults to :func:`grid_importance_weights` on ``logits1``'s device.
        normalize_by_valid_beats: If True, average over valid beats
            (``beat_mask.sum()``); otherwise average over all padded beats to
            match :class:`ItgptPlacementLoss` default scaling.

    Returns:
        Scalar float32 symmetric KL loss tensor.
    """
    z1 = as_fp32(logits1)
    z2 = as_fp32(logits2)
    p1 = torch.sigmoid(z1)
    p2 = torch.sigmoid(z2)
    log_p1 = nn_func.logsigmoid(z1)
    log_1mp1 = nn_func.logsigmoid(-z1)
    log_p2 = nn_func.logsigmoid(z2)
    log_1mp2 = nn_func.logsigmoid(-z2)
    kl_12 = p1 * (log_p1 - log_p2) + (1.0 - p1) * (log_1mp1 - log_1mp2)
    kl_21 = p2 * (log_p2 - log_p1) + (1.0 - p2) * (log_1mp2 - log_1mp1)
    sym_kl = 0.5 * (kl_12 + kl_21)
    weights = (
        grid_importance_weights(device=z1.device).view(1, 1, -1)
        if grid_weights is None
        else as_3d_slot_weights(grid_weights, z1)
    )
    per_beat = torch.mean(sym_kl * weights, dim=-1)
    mask_fp32 = as_fp32(beat_mask)
    masked = per_beat * mask_fp32
    if normalize_by_valid_beats:
        denom = torch.clamp(mask_fp32.sum(), min=1.0)
        return masked.sum() / denom
    return masked.mean()


def compute_hold_end_active_loss(
    hold_end_logits: torch.Tensor,
    hold_targets: torch.Tensor,
    slot_targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    neg_weight: float = 1.0,
) -> torch.Tensor:
    """Compute conditional BCE of ``hold_end_logits`` on occupied active-hold steps.

    Masks strictly to ``((active_hold_slots > 0.5) | (hold_end_targets > 0.5))
    & (slot_targets > 0.5)`` within valid beats so ``cont_hold`` negatives are
    not drowned out by empty slots. Returns exact ``0.0`` when no occupied
    active-hold slots exist (XLA/TPU static-shape safe).

    Args:
        hold_end_logits: Raw logits ``(B, T, 48)`` for hold-end slots (``3``).
        hold_targets: Hold targets ``(B, T, 48, 3|4)`` with channel ``1`` as
            ``hold_end`` and channel ``2`` as ``active_hold``.
        slot_targets: Binary slot occupancy targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        neg_weight: Negative-class BCE multiplier ``>= 1.0`` applied to
            ``cont_hold`` negatives (``hold_end == 0``; ``1.0`` preserves
            unweighted BCE).

    Returns:
        Scalar float32 conditional BCE loss (``0.0`` when active mask is empty).

    Raises:
        ValueError: If ``neg_weight < 1.0`` or ``hold_targets`` has fewer than
            3 channels.
    """
    neg_w = float(neg_weight)
    if neg_w < 1.0:
        raise ValueError(f"neg_weight must be >= 1.0, got {neg_weight}")
    he_z = as_fp32(hold_end_logits)
    tgt = as_fp32(hold_targets)
    if int(tgt.shape[-1]) < 3:
        raise ValueError(
            "compute_hold_end_active_loss requires hold_targets with >= 3 channels "
            "[hold_start, hold_end, active_hold, ...], "
            f"got {tuple(hold_targets.shape)}"
        )
    he_tgt = tgt[..., 1]
    active_hold = tgt[..., 2]
    slots_fp32 = as_fp32(slot_targets)
    mask_3d = as_fp32(beat_mask).unsqueeze(-1)
    cond_mask = (
        ((active_hold > 0.5) | (he_tgt > 0.5)) & (slots_fp32 > 0.5) & (mask_3d > 0.5)
    ).to(dtype=torch.float32)
    neg_w_arg = neg_w if neg_w != 1.0 else None
    per_slot = bce_with_logits_elem(he_z, he_tgt, neg_weight=neg_w_arg) * cond_mask
    denom = torch.clamp(cond_mask.sum(), min=1.0)
    return per_slot.sum() / denom


def compute_hold_event_loss(
    hold_start_logits: torch.Tensor,
    hold_end_logits: torch.Tensor,
    hold_targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    grid_weights: torch.Tensor | None = None,
    pos_weight: float = 3.0,
    dice_weight: float = 0.0,
    normalize_by_valid_beats: bool = False,
    jump_neg_weight: float = 1.0,
    end_loss_mult: float = 1.0,
    slot_targets: torch.Tensor | None = None,
    end_active_loss_weight: float = 0.0,
    end_active_neg_weight: float = 1.0,
) -> torch.Tensor:
    """Compute masked grid-weighted BCE (+ optional soft Dice) for hold heads.

    Args:
        hold_start_logits: Raw logits ``(B, T, 48)`` for hold-start slots (``2``).
        hold_end_logits: Raw logits ``(B, T, 48)`` for hold-end slots (``3``).
        hold_targets: Binary targets ``(B, T, 48, 2)`` or ``(B, T, 48, 4)``
            where channel ``0`` is ``hold_start``, ``1`` is ``hold_end``,
            optional ``2`` is ``active_hold``, and optional ``3`` is ``jump``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        grid_weights: Optional per-slot importance weights ``(48,)``. Defaults
            to :func:`grid_importance_weights` on ``hold_start_logits``'s device.
        pos_weight: Positive class weight for both hold BCE channels.
        dice_weight: Non-negative weight on an additive per-channel masked soft
            Dice term for sparse hold events (``0.0`` disables).
        normalize_by_valid_beats: If True, average over valid beats
            (``beat_mask.sum()``); otherwise average over all padded beats.
        jump_neg_weight: Negative-class BCE multiplier on pure-jump slots
            (``jump == 1`` and ``hold_start == 0``) in ``hold_start`` BCE
            (``1.0`` disables).
        end_loss_mult: Relative multiplier weighting the ``hold_end`` loss term
            relative to ``hold_start`` (``1.0`` preserves exact ``0.5 * (hs + he)``).
        slot_targets: Optional binary slot occupancy targets ``(B, T, 48)``
            required when ``end_active_loss_weight > 0.0``.
        end_active_loss_weight: Non-negative weight on conditional ``hold_end``
            BCE strictly masked to occupied active-hold steps
            (``0.0`` disables).
        end_active_neg_weight: Negative-class BCE multiplier ``>= 1.0`` passed
            to :func:`compute_hold_end_active_loss` for ``cont_hold``
            negatives (``1.0`` preserves unweighted active-hold BCE).

    Returns:
        Scalar float32 mean loss.

    Raises:
        ValueError: If ``jump_neg_weight < 1.0``, ``end_loss_mult < 1.0``,
            ``end_active_loss_weight < 0.0``, ``end_active_neg_weight < 1.0``,
            ``jump_neg_weight > 1.0`` without 4-channel ``hold_targets``, or
            ``end_active_loss_weight > 0.0`` without ``slot_targets`` and 3+
            channel ``hold_targets``.
    """
    jump_neg_w = float(jump_neg_weight)
    end_mult = float(end_loss_mult)
    end_active_w = float(end_active_loss_weight)
    end_active_neg_w = float(end_active_neg_weight)
    if jump_neg_w < 1.0:
        raise ValueError(f"jump_neg_weight must be >= 1.0, got {jump_neg_weight}")
    if end_mult < 1.0:
        raise ValueError(f"end_loss_mult must be >= 1.0, got {end_loss_mult}")
    if end_active_w < 0.0:
        raise ValueError(
            f"end_active_loss_weight must be >= 0.0, got {end_active_loss_weight}"
        )
    if end_active_neg_w < 1.0:
        raise ValueError(
            f"end_active_neg_weight must be >= 1.0, got {end_active_neg_weight}"
        )

    hs_z = as_fp32(hold_start_logits)
    he_z = as_fp32(hold_end_logits)
    tgt = as_fp32(hold_targets)
    mask_fp32 = as_fp32(beat_mask)
    weights = (
        grid_importance_weights(device=hs_z.device).view(1, 1, -1)
        if grid_weights is None
        else as_3d_slot_weights(grid_weights, hs_z)
    )
    pos_w = float(pos_weight) if float(pos_weight) != 1.0 else None

    hs_neg_weight: torch.Tensor | None = None
    if jump_neg_w > 1.0:
        if int(tgt.shape[-1]) < 4:
            raise ValueError(
                "jump_neg_weight > 1.0 requires 4-channel hold_targets "
                "[hold_start, hold_end, active_hold, jump], "
                f"got {tuple(hold_targets.shape)}"
            )
        hs_tgt = tgt[..., 0]
        jump_tgt = tgt[..., 3]
        hs_neg_weight = 1.0 + (jump_neg_w - 1.0) * jump_tgt * (1.0 - hs_tgt)

    def _masked_slot_bce(
        logits_fp32: torch.Tensor,
        target_fp32: torch.Tensor,
        neg_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        per_slot = bce_with_logits_elem(
            logits_fp32, target_fp32, pos_weight=pos_w, neg_weight=neg_weight
        )
        per_beat = torch.mean(per_slot * weights, dim=-1)
        masked = per_beat * mask_fp32
        if normalize_by_valid_beats:
            denom = torch.clamp(mask_fp32.sum(), min=1.0)
            return masked.sum() / denom
        return masked.mean()

    hs_loss = _masked_slot_bce(hs_z, tgt[..., 0], neg_weight=hs_neg_weight)
    he_loss = _masked_slot_bce(he_z, tgt[..., 1])
    total = (
        0.5 * (hs_loss + he_loss)
        if end_mult == 1.0
        else 0.5 * (hs_loss + end_mult * he_loss)
    )
    dice_w = float(dice_weight)
    if dice_w > 0.0:
        slot_mask = mask_fp32.unsqueeze(-1)

        def _masked_soft_dice(
            logits_fp32: torch.Tensor, target_fp32: torch.Tensor
        ) -> torch.Tensor:
            probs = torch.sigmoid(logits_fp32) * slot_mask
            targets = target_fp32 * slot_mask
            target_sum = torch.sum(targets)
            smooth = 1.0
            intersection = torch.sum(probs * targets)
            denom = torch.sum(probs) + target_sum + smooth
            raw_dice = 1.0 - (2.0 * intersection + smooth) / denom
            return raw_dice * (target_sum > 0.0).to(dtype=raw_dice.dtype)

        hs_dice = _masked_soft_dice(hs_z, tgt[..., 0])
        he_dice = _masked_soft_dice(he_z, tgt[..., 1])
        dice_term = (
            0.5 * (hs_dice + he_dice)
            if end_mult == 1.0
            else 0.5 * (hs_dice + end_mult * he_dice)
        )
        total = total + dice_w * dice_term
    if end_active_w > 0.0:
        if slot_targets is None:
            raise ValueError("end_active_loss_weight > 0.0 requires slot_targets")
        total = total + end_active_w * compute_hold_end_active_loss(
            he_z,
            tgt,
            slot_targets,
            mask_fp32,
            neg_weight=end_active_neg_w,
        )
    return total


def _compute_hold_channel_loss(
    logits: torch.Tensor,
    hold_targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    channel_idx: int,
    channel_name: str,
    grid_weights: torch.Tensor | None = None,
    pos_weight: float = 2.5,
    dice_weight: float = 0.2,
    normalize_by_valid_beats: bool = False,
) -> torch.Tensor:
    """Compute masked grid-weighted BCE + soft-Dice for one hold_targets channel."""
    pos_w_val = float(pos_weight)
    dice_w = float(dice_weight)
    if pos_w_val <= 0.0:
        raise ValueError(f"pos_weight must be > 0.0, got {pos_weight}")
    if dice_w < 0.0:
        raise ValueError(f"dice_weight must be >= 0.0, got {dice_weight}")
    z = as_fp32(logits)
    tgt = as_fp32(hold_targets)
    if int(tgt.shape[-1]) <= channel_idx:
        raise ValueError(
            f"{channel_name} requires hold_targets with >= {channel_idx + 1} channels, "
            f"got {tuple(hold_targets.shape)}"
        )
    ch_tgt = tgt[..., channel_idx]
    mask_fp32 = as_fp32(beat_mask)
    weights = (
        grid_importance_weights(device=z.device).view(1, 1, -1)
        if grid_weights is None
        else as_3d_slot_weights(grid_weights, z)
    )
    pos_w = pos_w_val if pos_w_val != 1.0 else None
    per_slot = bce_with_logits_elem(z, ch_tgt, pos_weight=pos_w)
    per_beat = torch.mean(per_slot * weights, dim=-1)
    masked = per_beat * mask_fp32
    if normalize_by_valid_beats:
        denom = torch.clamp(mask_fp32.sum(), min=1.0)
        total = masked.sum() / denom
    else:
        total = masked.mean()
    if dice_w > 0.0:
        slot_mask = mask_fp32.unsqueeze(-1)
        probs = torch.sigmoid(z) * slot_mask
        targets = ch_tgt * slot_mask
        target_sum = torch.sum(targets)
        smooth = 1.0
        intersection = torch.sum(probs * targets)
        denom_d = torch.sum(probs) + target_sum + smooth
        raw_dice = 1.0 - (2.0 * intersection + smooth) / denom_d
        total = total + dice_w * raw_dice * (target_sum > 0.0).to(dtype=raw_dice.dtype)
    return total


def compute_hold_active_loss(
    active_hold_logits: torch.Tensor,
    hold_targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    grid_weights: torch.Tensor | None = None,
    pos_weight: float = 2.5,
    dice_weight: float = 0.2,
    normalize_by_valid_beats: bool = False,
) -> torch.Tensor:
    """Compute masked grid-weighted BCE + soft-Dice for sustain-body occupancy."""
    return _compute_hold_channel_loss(
        active_hold_logits,
        hold_targets,
        beat_mask,
        channel_idx=2,
        channel_name="compute_hold_active_loss",
        grid_weights=grid_weights,
        pos_weight=pos_weight,
        dice_weight=dice_weight,
        normalize_by_valid_beats=normalize_by_valid_beats,
    )


def compute_jump_event_loss(
    jump_logits: torch.Tensor,
    hold_targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    grid_weights: torch.Tensor | None = None,
    pos_weight: float = 6.0,
    dice_weight: float = 0.25,
    normalize_by_valid_beats: bool = False,
) -> torch.Tensor:
    """Compute masked grid-weighted BCE + soft-Dice for jump events (channel 3)."""
    return _compute_hold_channel_loss(
        jump_logits,
        hold_targets,
        beat_mask,
        channel_idx=3,
        channel_name="compute_jump_event_loss",
        grid_weights=grid_weights,
        pos_weight=pos_weight,
        dice_weight=dice_weight,
        normalize_by_valid_beats=normalize_by_valid_beats,
    )


__all__ = [
    "ItgptPlacementLoss",
    "apply_beat_vocab_decode_blend",
    "as_3d_slot_weights",
    "as_fp32",
    "bce_with_logits_elem",
    "blur_1d_sigma1",
    "blur_1d_sigma2",
    "compute_beat_aux_loss",
    "compute_beat_cardinality_loss",
    "compute_beat_count_loss",
    "compute_beat_transition_loss",
    "compute_beat_transition_weights",
    "compute_beat_vocab_loss",
    "compute_beat_vocab_targets",
    "compute_bernoulli_rdrop_kl",
    "compute_chart_density_loss",
    "compute_hold_active_loss",
    "compute_hold_end_active_loss",
    "compute_jump_event_loss",
    "compute_hold_event_loss",
    "compute_kd_bernoulli_loss",
    "compute_relative_density_loss",
    "compute_samebeat_subdiv_kl_loss",
    "compute_soft_ece_loss",
    "compute_subdiv_grouped_dice_loss",
    "compute_subslot_offset_loss",
    "compute_timing_emd_loss",
    "compute_timing_kernel_dice_loss",
    "compute_timing_local_ce_loss",
    "compute_timing_peak_sharpness_loss",
    "grid_importance_weights",
    "match_fp32_device",
    "mine_beat_vocab_patterns",
    "smooth_l1",
    "soft_dice_1d",
    "subdivision_confusion_neg_weights",
    "subdivision_pos_weights",
]
