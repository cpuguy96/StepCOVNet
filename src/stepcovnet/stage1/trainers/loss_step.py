"""Loss configuration flags and TPU-compatible compiled forward/loss builders."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.core import hold_duration
from stepcovnet.stage1 import config, constants, losses
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import augmentation, common


@dataclasses.dataclass(frozen=True)
class LossFlags:
    """Resolved auxiliary, KD, timing, and self-conditioning loss weights."""

    beat_aux_weight: float
    use_beat_aux: bool
    hold_event_weight: float
    hold_event_pos_weight: float
    hold_event_dice_weight: float
    use_hold_event: bool
    beat_vocab_weight: float
    beat_vocab_cons_weight: float
    beat_card_weight: float
    beat_trans_weight: float
    beat_vocab_focal_gamma: float
    beat_trans_upweight: float
    beat_repeat_kl_weight: float
    timing_kernel_dice_weight: float
    timing_emd_loss_weight: float
    timing_peak_sharpness_weight: float
    use_beat_vocab: bool
    use_beat_card: bool
    use_beat_trans: bool
    draft_slot_loss_weight: float
    use_global_song_style_loss: bool
    subslot_offset_loss_weight: float
    use_subslot_offset: bool
    use_aux_forward: bool
    kd_weight: float
    kd_temperature: float
    rdrop_kl_weight: float
    self_cond_prob: float
    self_cond_dropout: float
    self_cond_mask_top_ratio: float
    self_cond_masked_loss_weight: float
    self_cond_phrase_block_prob: float = 0.0
    self_cond_hard_anchor_prob: float = 0.0
    hold_end_slot_pos_weight: float = 1.0
    inside_hold_fp_neg_weight: float = 1.0
    hold_event_jump_neg_weight: float = 1.0
    hold_event_end_loss_mult: float = 1.0
    hold_event_end_active_loss_weight: float = 0.0
    hold_event_end_active_neg_weight: float = 1.0
    needs_hold_targets: bool = False
    include_hold_context_targets: bool = False
    kd_mask_rare_fn_slots: bool = False
    kd_mask_rare_fn_threshold: float = constants.KD_MASK_RARE_FN_THRESHOLD_DEFAULT
    kd_density_gate_low: float = 0.0
    kd_density_gate_high: float = 0.0
    kd_density_gate_min_scale: float = 0.0
    use_kd_density_gate: bool = False
    difficulty_is_density: bool = False
    beat_grid_jitter_max_frames: int = 0
    tempo_octave_aug_prob: float = 0.0
    tempo_octave_half_min_bpm: float = 120.0
    tempo_octave_double_max_bpm: float = 125.0
    timing_local_ce_weight: float = 0.0
    samebeat_subdiv_kl_weight: float = 0.0
    use_low_density_pos_boost: bool = False
    hold_dur_loss_weight: float = 0.0
    use_hold_dur: bool = False
    hold_active_loss_weight: float = 0.0
    hold_active_pos_weight: float = 2.5
    use_hold_active: bool = False
    jump_event_loss_weight: float = 0.0
    jump_event_pos_weight: float = 6.0
    jump_event_dice_weight: float = 0.25
    use_jump_event: bool = False
    intro_crop_prob: float = 0.0
    intro_crop_max_beats: int = 32
    audible_intro_neg_weight: float = 1.0
    audible_intro_max_beats: int = 32
    audible_intro_rel_db: float = -18.0
    intro_drumless_pos_weight: float = 1.0
    intro_uncharted_neg_weight: float = 1.0
    intro_max_beats: int = 16
    drumless_beat_loss_weight: float = 1.0
    drumless_max_drum_ratio: float = 0.15
    drumless_rel_db: float = -18.0
    stems_drum_dropout_prob: float = 0.0
    song_progress_dropout_prob: float = 0.0
    eval_neutral_song_progress: bool = False
    use_hierarchical_cascade: bool = False
    cascade_parent_mask_dropout_prob: float = 0.15
    cascade_parent_none_prob: float = 0.25
    cascade_parent_fp_noise_prob: float = 0.01
    cascade_parent_soft_jitter_prob: float = 0.50


@dataclasses.dataclass(frozen=True)
class CompiledStepCallables:
    """Forward, loss, R-Drop, and evaluation callables (compiled on TPU)."""

    eval_model: nn.Module
    forward_logits_fn: Any
    forward_aux_fn: Any
    forward_hold_fn: Any
    loss_from_outputs_fn: Any
    rdrop_tail_fn: Any
    forward_and_loss_fn: Any
    self_cond_step_fn: Any
    val_criterion_fn: Any
    prefix_encode_fn: Any = None
    forward_from_prefix_fn: Any = None
    beat_grid_jitter_fn: Any = None


def compute_loss_flags(experiment: config.ItgptExperimentConfig) -> LossFlags:
    """Validate and compute auxiliary, KD, and timing loss flags from config."""
    r_cfg = experiment.run
    m_cfg = experiment.model
    beat_vocab_weight = float(r_cfg.beat_vocab_loss_weight)
    beat_vocab_cons_weight = float(r_cfg.beat_vocab_consistency_weight)
    beat_card_weight = float(r_cfg.beat_cardinality_loss_weight)
    beat_trans_weight = float(r_cfg.beat_transition_loss_weight)
    beat_vocab_focal_gamma = float(r_cfg.beat_vocab_focal_gamma)
    beat_trans_upweight = float(r_cfg.beat_transition_upweight)
    beat_repeat_kl_weight = float(r_cfg.beat_repeat_kl_weight)

    if beat_trans_weight > 0.0 and not (
        m_cfg.beat_transition_head and int(m_cfg.beat_vocab_size) > 0
    ):
        raise ValueError(
            "beat_transition_loss_weight > 0 requires model.beat_transition_head=True "
            "and model.beat_vocab_size > 0"
        )
    if (
        beat_vocab_focal_gamma > 0.0
        or beat_trans_upweight > 0.0
        or beat_repeat_kl_weight > 0.0
    ) and int(m_cfg.beat_vocab_size) <= 0:
        raise ValueError(
            "beat_vocab_focal_gamma / beat_transition_upweight / beat_repeat_kl_weight "
            "> 0 require model.beat_vocab_size > 0"
        )

    beat_aux_weight = float(r_cfg.beat_aux_loss_weight)
    use_beat_aux = bool(m_cfg.beat_aux_head and beat_aux_weight > 0.0)
    hold_event_weight = float(r_cfg.hold_event_loss_weight)
    use_hold_event = bool(m_cfg.hold_event_head and hold_event_weight > 0.0)
    use_beat_vocab = bool(
        int(m_cfg.beat_vocab_size) > 0
        and (
            beat_vocab_weight > 0.0
            or beat_vocab_cons_weight > 0.0
            or beat_repeat_kl_weight > 0.0
        )
    )
    use_beat_card = bool(
        (int(m_cfg.beat_vocab_size) > 0 or m_cfg.beat_cardinality_head)
        and beat_card_weight > 0.0
    )
    use_beat_trans = bool(
        m_cfg.beat_transition_head
        and int(m_cfg.beat_vocab_size) > 0
        and beat_trans_weight > 0.0
    )
    draft_slot_loss_weight = float(r_cfg.draft_slot_loss_weight)
    use_global_song_style_loss = bool(
        m_cfg.use_global_song_style and draft_slot_loss_weight > 0.0
    )
    subslot_offset_loss_weight = float(r_cfg.subslot_offset_loss_weight)
    use_subslot_offset = bool(
        m_cfg.subslot_offset_head and subslot_offset_loss_weight > 0.0
    )
    hold_dur_loss_weight = float(r_cfg.hold_dur_loss_weight)
    use_hold_dur = bool(m_cfg.use_hold_duration_head and hold_dur_loss_weight > 0.0)
    hold_active_loss_weight = float(r_cfg.hold_active_loss_weight)
    hold_active_pos_weight = float(r_cfg.hold_active_pos_weight)
    if hold_active_loss_weight > 0.0 and not m_cfg.hold_active_head:
        raise ValueError(
            "hold_active_loss_weight > 0 requires model.hold_active_head=True"
        )
    use_hold_active = bool(m_cfg.hold_active_head and hold_active_loss_weight > 0.0)
    jump_event_loss_weight = float(r_cfg.jump_event_loss_weight)
    jump_event_pos_weight = float(r_cfg.jump_event_pos_weight)
    jump_event_dice_weight = float(r_cfg.jump_event_dice_weight)
    if jump_event_loss_weight > 0.0 and not m_cfg.jump_event_head:
        raise ValueError(
            "jump_event_loss_weight > 0 requires model.jump_event_head=True"
        )
    use_jump_event = bool(m_cfg.jump_event_head and jump_event_loss_weight > 0.0)
    hold_end_slot_pos_weight = float(r_cfg.hold_end_slot_pos_weight)
    inside_hold_fp_neg_weight = float(r_cfg.inside_hold_fp_neg_weight)
    hold_event_jump_neg_weight = float(r_cfg.hold_event_jump_neg_weight)
    hold_event_end_loss_mult = float(r_cfg.hold_event_end_loss_mult)
    hold_event_end_active_loss_weight = float(r_cfg.hold_event_end_active_loss_weight)
    hold_event_end_active_neg_weight = float(r_cfg.hold_event_end_active_neg_weight)
    include_hold_context_targets = bool(
        inside_hold_fp_neg_weight > 1.0
        or hold_event_jump_neg_weight > 1.0
        or hold_event_end_loss_mult > 1.0
        or hold_event_end_active_loss_weight > 0.0
        or use_hold_active
        or use_jump_event
    )
    needs_hold_targets = bool(
        use_hold_event or hold_end_slot_pos_weight > 1.0 or include_hold_context_targets
    )
    use_aux_forward = (
        use_beat_aux
        or use_hold_event
        or use_hold_active
        or use_jump_event
        or use_beat_vocab
        or use_beat_card
        or use_beat_trans
        or use_global_song_style_loss
        or use_subslot_offset
        or use_hold_dur
    )
    return LossFlags(
        beat_aux_weight=beat_aux_weight,
        use_beat_aux=use_beat_aux,
        hold_event_weight=hold_event_weight,
        hold_event_pos_weight=float(r_cfg.hold_event_pos_weight),
        hold_event_dice_weight=float(r_cfg.hold_event_dice_weight),
        use_hold_event=use_hold_event,
        beat_vocab_weight=beat_vocab_weight,
        beat_vocab_cons_weight=beat_vocab_cons_weight,
        beat_card_weight=beat_card_weight,
        beat_trans_weight=beat_trans_weight,
        beat_vocab_focal_gamma=beat_vocab_focal_gamma,
        beat_trans_upweight=beat_trans_upweight,
        beat_repeat_kl_weight=beat_repeat_kl_weight,
        timing_kernel_dice_weight=float(r_cfg.timing_kernel_dice_weight),
        timing_emd_loss_weight=float(r_cfg.timing_emd_loss_weight),
        timing_peak_sharpness_weight=float(r_cfg.timing_peak_sharpness_weight),
        use_beat_vocab=use_beat_vocab,
        use_beat_card=use_beat_card,
        use_beat_trans=use_beat_trans,
        draft_slot_loss_weight=draft_slot_loss_weight,
        use_global_song_style_loss=use_global_song_style_loss,
        subslot_offset_loss_weight=subslot_offset_loss_weight,
        use_subslot_offset=use_subslot_offset,
        use_aux_forward=use_aux_forward,
        kd_weight=float(r_cfg.kd_loss_weight),
        kd_temperature=float(r_cfg.kd_temperature),
        rdrop_kl_weight=float(r_cfg.rdrop_kl_weight),
        self_cond_prob=float(m_cfg.self_cond_prob),
        self_cond_dropout=float(m_cfg.self_cond_dropout),
        self_cond_mask_top_ratio=float(m_cfg.self_cond_mask_top_ratio),
        self_cond_masked_loss_weight=float(r_cfg.self_cond_masked_loss_weight),
        self_cond_phrase_block_prob=float(r_cfg.self_cond_phrase_block_prob),
        self_cond_hard_anchor_prob=float(r_cfg.self_cond_hard_anchor_prob),
        hold_end_slot_pos_weight=hold_end_slot_pos_weight,
        inside_hold_fp_neg_weight=inside_hold_fp_neg_weight,
        hold_event_jump_neg_weight=hold_event_jump_neg_weight,
        hold_event_end_loss_mult=hold_event_end_loss_mult,
        hold_event_end_active_loss_weight=hold_event_end_active_loss_weight,
        hold_event_end_active_neg_weight=hold_event_end_active_neg_weight,
        needs_hold_targets=needs_hold_targets,
        include_hold_context_targets=include_hold_context_targets,
        kd_mask_rare_fn_slots=bool(r_cfg.kd_mask_rare_fn_slots),
        kd_mask_rare_fn_threshold=float(r_cfg.kd_mask_rare_fn_threshold),
        kd_density_gate_low=float(r_cfg.kd_density_gate_low),
        kd_density_gate_high=float(r_cfg.kd_density_gate_high),
        kd_density_gate_min_scale=float(r_cfg.kd_density_gate_min_scale),
        use_kd_density_gate=bool(
            float(r_cfg.kd_loss_weight) > 0.0
            and float(r_cfg.kd_density_gate_high) > float(r_cfg.kd_density_gate_low)
        ),
        difficulty_is_density=bool(
            experiment.dataset.difficulty_source == constants.DIFFICULTY_SOURCE_DENSITY
        ),
        beat_grid_jitter_max_frames=int(m_cfg.beat_grid_jitter_max_frames),
        tempo_octave_aug_prob=float(m_cfg.tempo_octave_aug_prob),
        tempo_octave_half_min_bpm=float(m_cfg.tempo_octave_half_min_bpm),
        tempo_octave_double_max_bpm=float(m_cfg.tempo_octave_double_max_bpm),
        timing_local_ce_weight=float(r_cfg.timing_local_ce_weight),
        samebeat_subdiv_kl_weight=float(r_cfg.samebeat_subdiv_kl_weight),
        use_low_density_pos_boost=bool(
            float(r_cfg.low_density_pos_boost) > 0.0
            and experiment.dataset.difficulty_source
            == constants.DIFFICULTY_SOURCE_DENSITY
        ),
        hold_dur_loss_weight=hold_dur_loss_weight,
        use_hold_dur=use_hold_dur,
        hold_active_loss_weight=hold_active_loss_weight,
        hold_active_pos_weight=hold_active_pos_weight,
        use_hold_active=use_hold_active,
        jump_event_loss_weight=jump_event_loss_weight,
        jump_event_pos_weight=jump_event_pos_weight,
        jump_event_dice_weight=jump_event_dice_weight,
        use_jump_event=use_jump_event,
        intro_crop_prob=float(r_cfg.intro_crop_prob),
        intro_crop_max_beats=int(r_cfg.intro_crop_max_beats),
        audible_intro_neg_weight=float(r_cfg.audible_intro_neg_weight),
        audible_intro_max_beats=int(r_cfg.audible_intro_max_beats),
        audible_intro_rel_db=float(r_cfg.audible_intro_rel_db),
        intro_drumless_pos_weight=float(r_cfg.intro_drumless_pos_weight),
        intro_uncharted_neg_weight=float(r_cfg.intro_uncharted_neg_weight),
        intro_max_beats=int(r_cfg.intro_max_beats),
        drumless_beat_loss_weight=float(r_cfg.drumless_beat_loss_weight),
        drumless_max_drum_ratio=float(r_cfg.drumless_max_drum_ratio),
        drumless_rel_db=float(r_cfg.drumless_rel_db),
        stems_drum_dropout_prob=float(r_cfg.stems_drum_dropout_prob),
        song_progress_dropout_prob=float(r_cfg.song_progress_dropout_prob),
        eval_neutral_song_progress=bool(r_cfg.eval_neutral_song_progress),
        use_hierarchical_cascade=bool(m_cfg.use_hierarchical_cascade),
        cascade_parent_mask_dropout_prob=float(r_cfg.cascade_parent_mask_dropout_prob),
        cascade_parent_none_prob=float(r_cfg.cascade_parent_none_prob),
        cascade_parent_fp_noise_prob=float(r_cfg.cascade_parent_fp_noise_prob),
        cascade_parent_soft_jitter_prob=float(r_cfg.cascade_parent_soft_jitter_prob),
    )


def build_criterion_buffers(
    criterion: models.ItgptPlacementLoss,
    raw_model: nn.Module,
) -> dict[str, Any]:
    """Snapshot tensor buffers needed as explicit args for compiled TPU loss steps."""
    return {
        "grid_w_3d_buf": criterion._grid_weights_3d,
        "pos_w_3d_buf": criterion._slot_pos_weights_3d,
        "dice_mask_3d_buf": criterion._dice_slot_mask_3d,
        "ece_centers_2d_buf": criterion._soft_ece_centers_2d,
        "vocab_patterns_t": getattr(raw_model, "beat_vocab_patterns", None),
    }


def tpu_loss_kwargs(
    target_device: torch.device,
    buffers: dict[str, Any],
) -> dict[str, Any]:
    """Return explicit tensor buffer kwargs for TPU-compiled loss callables."""
    if target_device.type != "tpu":
        return {}
    return {
        "grid_w_3d": buffers["grid_w_3d_buf"],
        "pos_w_3d": buffers["pos_w_3d_buf"],
        "dice_mask_3d": buffers["dice_mask_3d_buf"],
        "ece_centers_2d": buffers["ece_centers_2d_buf"],
        "vocab_patterns": buffers["vocab_patterns_t"],
    }


def build_step_callables(
    raw_model: Any,
    criterion: models.ItgptPlacementLoss,
    flags: LossFlags,
    *,
    target_device: torch.device,
    eval_model: nn.Module,
    forward_logits_fn: Any,
    forward_aux_fn: Any,
    forward_hold_fn: Any,
    buffers: dict[str, Any],
    compile_cuda_loss: bool = False,
) -> CompiledStepCallables:
    """Build (and optionally compile) loss, R-Drop, and self-cond step callables.

    Args:
        raw_model: Underlying placement model (source of the audio-prefix hooks).
        criterion: Placement loss module.
        flags: Resolved loss flags.
        target_device: Training device.
        eval_model: Model used for evaluation.
        forward_logits_fn: Logits forward callable.
        forward_aux_fn: Logits + aux forward callable.
        forward_hold_fn: Optional hold-probability forward callable.
        buffers: Criterion buffer snapshot.
        compile_cuda_loss: Compile ``_loss_from_outputs`` with ``dynamic=None`` on
            CUDA (12-term aux loss tail; math-identical, removes eager launch gap).

    Returns:
        Step callables, including audio-prefix reuse hooks on non-TPU models that
        expose ``encode_audio_prefix`` / ``forward_from_audio_prefix`` and
        self-conditioning (``draft_proj``).
    """
    grid_w_3d_buf = buffers["grid_w_3d_buf"]
    pos_w_3d_buf = buffers["pos_w_3d_buf"]
    dice_mask_3d_buf = buffers["dice_mask_3d_buf"]
    ece_centers_2d_buf = buffers["ece_centers_2d_buf"]
    vocab_patterns_t = buffers["vocab_patterns_t"]

    def _loss_from_outputs(
        logits_x: torch.Tensor,
        aux_x: dict[str, torch.Tensor] | None,
        batch_slots: torch.Tensor,
        batch_mask: torch.Tensor,
        batch_hold_slots: torch.Tensor | None,
        batch_teacher_probs: torch.Tensor | None = None,
        batch_teacher_mask: torch.Tensor | None = None,
        batch_beat_loss_weights: torch.Tensor | None = None,
        *,
        grid_w_3d: torch.Tensor | None = None,
        pos_w_3d: torch.Tensor | None = None,
        dice_mask_3d: torch.Tensor | None = None,
        ece_centers_2d: torch.Tensor | None = None,
        vocab_patterns: torch.Tensor | None = None,
        batch_subslot_offsets: torch.Tensor | None = None,
        batch_hold_dur_targets: torch.Tensor | None = None,
        batch_chart_density: torch.Tensor | None = None,
        batch_intro_pos_weight: torch.Tensor | None = None,
        batch_intro_neg_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eff_grid_w = grid_w_3d if grid_w_3d is not None else grid_w_3d_buf
        eff_pos_w = pos_w_3d if pos_w_3d is not None else pos_w_3d_buf
        eff_dice_m = dice_mask_3d if dice_mask_3d is not None else dice_mask_3d_buf
        eff_ece_c = ece_centers_2d if ece_centers_2d is not None else ece_centers_2d_buf
        vocab_patterns_buf = (
            vocab_patterns if vocab_patterns is not None else vocab_patterns_t
        )
        eff_beat_weights = batch_beat_loss_weights
        if flags.beat_trans_upweight > 0.0 and isinstance(
            vocab_patterns_buf, torch.Tensor
        ):
            trans_w = losses.compute_beat_transition_weights(
                batch_slots,
                batch_mask,
                vocab_patterns_buf,
                flags.beat_trans_upweight,
            )
            eff_beat_weights = (
                trans_w if eff_beat_weights is None else eff_beat_weights * trans_w
            )
        crit_kwargs: dict[str, Any] = {
            "grid_weights_3d": eff_grid_w,
            "slot_pos_weights_3d": eff_pos_w,
            "dice_slot_mask_3d": eff_dice_m,
            "soft_ece_centers_2d": eff_ece_c,
        }
        if eff_beat_weights is not None:
            crit_kwargs["beat_loss_weights"] = eff_beat_weights
        if batch_hold_slots is not None and (
            flags.hold_end_slot_pos_weight > 1.0
            or flags.inside_hold_fp_neg_weight > 1.0
        ):
            crit_kwargs["hold_slots"] = batch_hold_slots
        if flags.use_low_density_pos_boost and batch_chart_density is not None:
            crit_kwargs["chart_density"] = batch_chart_density
        if batch_intro_pos_weight is not None:
            crit_kwargs["intro_pos_weight"] = batch_intro_pos_weight
        if batch_intro_neg_weight is not None:
            crit_kwargs["intro_neg_weight"] = batch_intro_neg_weight
        step_loss = criterion(logits_x, batch_slots, batch_mask, **crit_kwargs)
        if (
            flags.use_beat_aux
            and aux_x is not None
            and "beat_active_logit" in aux_x
            and "beat_count_pred" in aux_x
        ):
            step_loss = (
                step_loss
                + flags.beat_aux_weight
                * models.compute_beat_aux_loss(
                    aux_x["beat_active_logit"],
                    aux_x["beat_count_pred"],
                    batch_slots,
                    batch_mask,
                )
            )
        if (
            flags.use_hold_event
            and aux_x is not None
            and "hold_start_logits" in aux_x
            and "hold_end_logits" in aux_x
            and batch_hold_slots is not None
        ):
            step_loss = (
                step_loss
                + flags.hold_event_weight
                * models.compute_hold_event_loss(
                    aux_x["hold_start_logits"],
                    aux_x["hold_end_logits"],
                    batch_hold_slots,
                    batch_mask,
                    grid_weights=eff_grid_w,
                    pos_weight=flags.hold_event_pos_weight,
                    dice_weight=flags.hold_event_dice_weight,
                    normalize_by_valid_beats=criterion.normalize_by_valid_beats,
                    jump_neg_weight=flags.hold_event_jump_neg_weight,
                    end_loss_mult=flags.hold_event_end_loss_mult,
                    slot_targets=batch_slots,
                    end_active_loss_weight=flags.hold_event_end_active_loss_weight,
                    end_active_neg_weight=flags.hold_event_end_active_neg_weight,
                )
            )
        if (
            flags.use_hold_active
            and aux_x is not None
            and "active_hold_logits" in aux_x
            and batch_hold_slots is not None
        ):
            step_loss = (
                step_loss
                + flags.hold_active_loss_weight
                * losses.compute_hold_active_loss(
                    aux_x["active_hold_logits"],
                    batch_hold_slots,
                    batch_mask,
                    grid_weights=eff_grid_w,
                    pos_weight=flags.hold_active_pos_weight,
                    normalize_by_valid_beats=criterion.normalize_by_valid_beats,
                )
            )
        if (
            flags.use_jump_event
            and aux_x is not None
            and "jump_logits" in aux_x
            and batch_hold_slots is not None
        ):
            step_loss = (
                step_loss
                + flags.jump_event_loss_weight
                * losses.compute_jump_event_loss(
                    aux_x["jump_logits"],
                    batch_hold_slots,
                    batch_mask,
                    grid_weights=eff_grid_w,
                    pos_weight=flags.jump_event_pos_weight,
                    dice_weight=flags.jump_event_dice_weight,
                    normalize_by_valid_beats=criterion.normalize_by_valid_beats,
                )
            )
        if (
            flags.use_beat_vocab
            and aux_x is not None
            and "beat_vocab_logits" in aux_x
            and isinstance(vocab_patterns_buf, torch.Tensor)
        ):
            step_loss = step_loss + losses.compute_beat_vocab_loss(
                aux_x["beat_vocab_logits"],
                logits_x,
                batch_slots,
                batch_mask,
                vocab_patterns_buf,
                vocab_weight=flags.beat_vocab_weight,
                consistency_weight=flags.beat_vocab_cons_weight,
                focal_gamma=flags.beat_vocab_focal_gamma,
                transition_upweight=flags.beat_trans_upweight,
                repeat_kl_weight=flags.beat_repeat_kl_weight,
                trans_logits=aux_x.get("beat_transition_logits"),
                normalize_by_valid_beats=criterion.normalize_by_valid_beats,
            )
        if flags.use_beat_card and aux_x is not None and "beat_card_logits" in aux_x:
            step_loss = (
                step_loss
                + flags.beat_card_weight
                * losses.compute_beat_cardinality_loss(
                    aux_x["beat_card_logits"],
                    batch_slots,
                    batch_mask,
                    normalize_by_valid_beats=criterion.normalize_by_valid_beats,
                )
            )
        if (
            flags.use_beat_trans
            and aux_x is not None
            and "beat_transition_logits" in aux_x
            and isinstance(vocab_patterns_buf, torch.Tensor)
        ):
            step_loss = (
                step_loss
                + flags.beat_trans_weight
                * losses.compute_beat_transition_loss(
                    aux_x["beat_transition_logits"],
                    batch_slots,
                    batch_mask,
                    vocab_patterns_buf,
                    normalize_by_valid_beats=criterion.normalize_by_valid_beats,
                )
            )
        if (
            flags.kd_weight > 0.0
            and batch_teacher_probs is not None
            and batch_teacher_mask is not None
        ):
            chart_kd_scale: torch.Tensor | None = None
            if flags.use_kd_density_gate:
                if batch_chart_density is not None:
                    dens_1d = batch_chart_density.float().reshape(-1)
                else:
                    valid_beats = torch.clamp(batch_mask.float().sum(dim=1), min=1.0)
                    dens_1d = (
                        batch_slots.float() * batch_mask.float().unsqueeze(-1)
                    ).sum(dim=(1, 2)) / valid_beats
                span = float(flags.kd_density_gate_high - flags.kd_density_gate_low)
                ramp = torch.clamp(
                    (dens_1d - float(flags.kd_density_gate_low)) / span,
                    min=0.0,
                    max=1.0,
                )
                min_s = float(flags.kd_density_gate_min_scale)
                chart_kd_scale = min_s + (1.0 - min_s) * ramp
            step_loss = step_loss + flags.kd_weight * losses.compute_kd_bernoulli_loss(
                logits_x,
                batch_teacher_probs,
                batch_teacher_mask,
                temperature=flags.kd_temperature,
                grid_weights=eff_grid_w,
                normalize_by_valid_beats=criterion.normalize_by_valid_beats,
                targets=batch_slots if flags.kd_mask_rare_fn_slots else None,
                mask_rare_fn_slots=flags.kd_mask_rare_fn_slots,
                rare_fn_threshold=flags.kd_mask_rare_fn_threshold,
                chart_kd_scale=chart_kd_scale,
            )
        if (
            flags.use_global_song_style_loss
            and aux_x is not None
            and "draft_slot_logits" in aux_x
        ):
            draft_bce = nn_func.binary_cross_entropy_with_logits(
                aux_x["draft_slot_logits"].float(),
                batch_slots.float(),
                reduction="none",
            )
            per_beat_draft = (draft_bce * eff_grid_w).mean(dim=-1)
            mask_fp32 = batch_mask.float()
            if criterion.normalize_by_valid_beats:
                draft_loss = (per_beat_draft * mask_fp32).sum() / torch.clamp(
                    mask_fp32.sum(), min=1.0
                )
            else:
                draft_loss = (per_beat_draft * mask_fp32).mean()
            step_loss = step_loss + flags.draft_slot_loss_weight * draft_loss
        if flags.timing_kernel_dice_weight > 0.0:
            step_loss = (
                step_loss
                + flags.timing_kernel_dice_weight
                * losses.compute_timing_kernel_dice_loss(
                    logits_x, batch_slots, batch_mask
                )
            )
        if flags.timing_emd_loss_weight > 0.0:
            step_loss = (
                step_loss
                + flags.timing_emd_loss_weight
                * losses.compute_timing_emd_loss(logits_x, batch_slots, batch_mask)
            )
        if flags.timing_peak_sharpness_weight > 0.0:
            step_loss = (
                step_loss
                + flags.timing_peak_sharpness_weight
                * losses.compute_timing_peak_sharpness_loss(
                    logits_x, batch_slots, batch_mask
                )
            )
        if flags.timing_local_ce_weight > 0.0:
            step_loss = (
                step_loss
                + flags.timing_local_ce_weight
                * losses.compute_timing_local_ce_loss(logits_x, batch_slots, batch_mask)
            )
        if flags.samebeat_subdiv_kl_weight > 0.0:
            step_loss = (
                step_loss
                + flags.samebeat_subdiv_kl_weight
                * losses.compute_samebeat_subdiv_kl_loss(
                    logits_x, batch_slots, batch_mask
                )
            )
        if (
            flags.use_subslot_offset
            and aux_x is not None
            and "subslot_offset" in aux_x
            and batch_subslot_offsets is not None
        ):
            step_loss = (
                step_loss
                + flags.subslot_offset_loss_weight
                * losses.compute_subslot_offset_loss(
                    aux_x["subslot_offset"],
                    batch_subslot_offsets,
                    batch_slots,
                    batch_mask,
                )
            )
        if (
            flags.use_hold_dur
            and aux_x is not None
            and "hold_dur_logits" in aux_x
            and batch_hold_dur_targets is not None
        ):
            hd_targets = torch.where(
                batch_mask.bool().unsqueeze(-1),
                batch_hold_dur_targets,
                batch_hold_dur_targets.new_full((), -100),
            )
            step_loss = step_loss + flags.hold_dur_loss_weight * (
                hold_duration.hold_duration_ce_loss(
                    aux_x["hold_dur_logits"],
                    hd_targets,
                )
            )
        return step_loss

    def _rdrop_step_tail(
        logits1: torch.Tensor,
        logits2: torch.Tensor,
        loss1: torch.Tensor,
        loss2: torch.Tensor,
        batch_mask: torch.Tensor,
        *,
        grid_w_3d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eff_grid_w = grid_w_3d if grid_w_3d is not None else grid_w_3d_buf
        kl_loss = models.compute_bernoulli_rdrop_kl(
            logits1,
            logits2,
            batch_mask,
            grid_weights=eff_grid_w,
            normalize_by_valid_beats=criterion.normalize_by_valid_beats,
        )
        return 0.5 * (loss1 + loss2) + flags.rdrop_kl_weight * kl_loss

    def _forward_and_loss(
        step_inputs: dict[str, torch.Tensor],
        batch_slots: torch.Tensor,
        batch_mask: torch.Tensor,
        batch_hold_slots: torch.Tensor | None,
        batch_teacher_probs: torch.Tensor | None,
        batch_teacher_mask: torch.Tensor | None,
        batch_beat_loss_weights: torch.Tensor | None,
        step_draft: torch.Tensor | None,
        *,
        grid_w_3d: torch.Tensor | None = None,
        pos_w_3d: torch.Tensor | None = None,
        dice_mask_3d: torch.Tensor | None = None,
        ece_centers_2d: torch.Tensor | None = None,
        vocab_patterns: torch.Tensor | None = None,
        batch_subslot_offsets: torch.Tensor | None = None,
        batch_hold_dur_targets: torch.Tensor | None = None,
        batch_chart_density: torch.Tensor | None = None,
        batch_intro_pos_weight: torch.Tensor | None = None,
        batch_intro_neg_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if flags.use_aux_forward:
            step_logits, step_aux = (
                raw_model.forward_with_aux(step_inputs, draft_probs=step_draft)
                if step_draft is not None
                else raw_model.forward_with_aux(step_inputs)
            )
        else:
            step_logits = (
                raw_model.forward_logits(step_inputs, draft_probs=step_draft)
                if step_draft is not None
                else raw_model.forward_logits(step_inputs)
            )
            step_aux = None
        return _loss_from_outputs(
            step_logits,
            step_aux,
            batch_slots,
            batch_mask,
            batch_hold_slots,
            batch_teacher_probs,
            batch_teacher_mask,
            batch_beat_loss_weights,
            grid_w_3d=grid_w_3d,
            pos_w_3d=pos_w_3d,
            dice_mask_3d=dice_mask_3d,
            ece_centers_2d=ece_centers_2d,
            vocab_patterns=vocab_patterns,
            batch_subslot_offsets=batch_subslot_offsets,
            batch_hold_dur_targets=batch_hold_dur_targets,
            batch_chart_density=batch_chart_density,
            batch_intro_pos_weight=batch_intro_pos_weight,
            batch_intro_neg_weight=batch_intro_neg_weight,
        )

    def _build_self_cond_step(
        draft_logits: torch.Tensor,
        step_inputs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        draft_fn = common.resolve_facade_hook(
            "build_self_cond_draft_probs",
            augmentation.build_self_cond_draft_probs,
            legacy_name="_build_self_cond_draft_probs",
        )
        draft_kw: dict[str, Any] = {
            "dropout_p": flags.self_cond_dropout,
            "mask_top_ratio": flags.self_cond_mask_top_ratio,
        }
        if flags.self_cond_phrase_block_prob > 0.0:
            draft_kw["phrase_block_prob"] = flags.self_cond_phrase_block_prob
        if flags.self_cond_hard_anchor_prob > 0.0:
            draft_kw["hard_anchor_prob"] = flags.self_cond_hard_anchor_prob
        draft_probs_out, remasked_out = draft_fn(
            draft_logits,
            step_inputs,
            **draft_kw,
        )
        beat_lw_out: torch.Tensor | None = None
        if remasked_out is not None and flags.self_cond_masked_loss_weight > 1.0:
            beat_lw_out = torch.where(
                remasked_out,
                flags.self_cond_masked_loss_weight,
                1.0,
            )
        return draft_probs_out, beat_lw_out

    loss_from_outputs_fn: Any = _loss_from_outputs
    rdrop_tail_fn: Any = _rdrop_step_tail
    forward_and_loss_fn: Any = None
    self_cond_step_fn: Any = _build_self_cond_step
    val_criterion_fn: Any = criterion
    prefix_encode_fn: Any = None
    forward_from_prefix_fn: Any = None
    beat_grid_jitter_fn: Any = None
    if flags.beat_grid_jitter_max_frames > 0:
        max_jitter = int(flags.beat_grid_jitter_max_frames)
        jitter_hook = common.resolve_facade_hook(
            "apply_beat_grid_jitter_aug",
            augmentation.apply_beat_grid_jitter_aug,
        )

        def _jitter_step(
            step_inputs: dict[str, torch.Tensor],
            step_subslot_offsets: torch.Tensor | None,
            step_slots: torch.Tensor | None,
        ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
            return jitter_hook(
                step_inputs,
                step_subslot_offsets,
                max_frames=max_jitter,
                training=True,
                slots=step_slots,
                inplace=(target_device.type != "tpu"),
            )

        beat_grid_jitter_fn = _jitter_step
    if (
        target_device.type != "tpu"
        and flags.self_cond_prob > 0.0
        and getattr(raw_model, "draft_proj", None) is not None
        and callable(getattr(raw_model, "encode_audio_prefix", None))
        and callable(getattr(raw_model, "forward_from_audio_prefix", None))
    ):
        prefix_encode_fn = raw_model.encode_audio_prefix
        forward_from_prefix_fn = raw_model.forward_from_audio_prefix
    if target_device.type == "cuda" and compile_cuda_loss:
        loss_from_outputs_fn = torch.compile(_loss_from_outputs, dynamic=None)
        if flags.rdrop_kl_weight > 0.0:
            rdrop_tail_fn = torch.compile(_rdrop_step_tail, dynamic=None)
    if target_device.type == "tpu":
        compile_tpu = common.resolve_facade_hook(
            "compile_tpu_callable",
            common.compile_tpu_callable,
            legacy_name="_compile_tpu_callable",
        )
        loss_from_outputs_fn = compile_tpu(_loss_from_outputs, target_device)
        val_criterion_fn = compile_tpu(criterion, target_device)
        if flags.rdrop_kl_weight > 0.0:
            rdrop_tail_fn = compile_tpu(_rdrop_step_tail, target_device)
        else:
            forward_and_loss_fn = compile_tpu(_forward_and_loss, target_device)
        if flags.self_cond_prob > 0.0:
            self_cond_step_fn = compile_tpu(_build_self_cond_step, target_device)
        if beat_grid_jitter_fn is not None:
            beat_grid_jitter_fn = compile_tpu(beat_grid_jitter_fn, target_device)

    return CompiledStepCallables(
        eval_model=eval_model,
        forward_logits_fn=forward_logits_fn,
        forward_aux_fn=forward_aux_fn,
        forward_hold_fn=forward_hold_fn,
        loss_from_outputs_fn=loss_from_outputs_fn,
        rdrop_tail_fn=rdrop_tail_fn,
        forward_and_loss_fn=forward_and_loss_fn,
        self_cond_step_fn=self_cond_step_fn,
        val_criterion_fn=val_criterion_fn,
        prefix_encode_fn=prefix_encode_fn,
        forward_from_prefix_fn=forward_from_prefix_fn,
        beat_grid_jitter_fn=beat_grid_jitter_fn,
    )


__all__ = [
    "CompiledStepCallables",
    "LossFlags",
    "build_criterion_buffers",
    "build_step_callables",
    "compute_loss_flags",
    "tpu_loss_kwargs",
]
