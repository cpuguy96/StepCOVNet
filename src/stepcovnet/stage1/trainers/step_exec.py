"""Single-step forward/backward/optimizer execution and epoch loop."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import random
import time
from typing import Any

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage1 import config
from stepcovnet.stage1.trainers import (
    augmentation,
    cascade_training,
    common,
    drumless_aug,
    intro_aug,
    loss_step,
    model_builder,
    tempo_octave_aug,
)


def supports_zero_sync_cuda_nonfinite_step(
    optimizer: torch.optim.Optimizer,
    target_device: torch.device,
    *,
    use_grad_scaler: bool,
    is_tpu: bool,
) -> bool:
    """Return True when CUDA fused Adam/AdamW can skip non-finite steps device-side."""
    return (
        not use_grad_scaler
        and not is_tpu
        and target_device.type == "cuda"
        and bool(getattr(optimizer, "_step_supports_amp_scaling", False))
        and bool(optimizer.param_groups)
        and all(bool(g.get("fused", False)) for g in optimizer.param_groups)
    )


def _ema_accepts_step_finite(ema: Any) -> bool:
    """Return True when ``ema.update`` accepts a ``step_finite`` device scalar."""
    if ema is None or isinstance(ema, runtime.ModelEMA):
        return True
    try:
        sig = inspect.signature(ema.update)
    except (TypeError, ValueError):
        return False
    return "step_finite" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


@dataclasses.dataclass
class TrainEpochCounters:
    """Running optimizer and timing counters across training steps."""

    global_step: int = 0
    accum_count: int = 0
    data_s: float = 0.0
    gpu_s: float = 0.0


def _encode_shared_prefix(
    callables: loss_step.CompiledStepCallables,
    step_inputs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor | None] | None:
    """Encode the audio prefix once (with grad) for a self-cond draft + main pass.

    The ``no_grad`` draft pass and the grad-enabled main pass share the same
    chart-invariant prefix (``sub_frontend``, ``pool24``, ``audio_context``,
    ``transient_stem``, ``acoustic_novelty``) instead of encoding it twice.
    Returns ``None`` when the model/device does not expose the prefix hooks.
    """
    if callables.prefix_encode_fn is None or callables.forward_from_prefix_fn is None:
        return None
    return callables.prefix_encode_fn(step_inputs)


def _run_model_forward(
    callables: loss_step.CompiledStepCallables,
    use_aux_forward: bool,
    step_inputs: dict[str, torch.Tensor],
    *,
    step_draft: torch.Tensor | None = None,
    prefix: dict[str, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    if prefix is not None:
        prefix_kw: dict[str, Any] = {
            "bpm": step_inputs["bpm"],
            "difficulty": step_inputs["difficulty"],
            "draft_probs": step_draft,
        }
        if "parent_probs" in step_inputs:
            prefix_kw["parent_probs"] = step_inputs["parent_probs"]
            if "parent_density" in step_inputs:
                prefix_kw["parent_density"] = step_inputs["parent_density"]
            if "has_parent" in step_inputs:
                prefix_kw["has_parent"] = step_inputs["has_parent"]
        logits, aux = callables.forward_from_prefix_fn(prefix, **prefix_kw)
        return logits, (aux if use_aux_forward else None)
    if use_aux_forward:
        return (
            callables.forward_aux_fn(step_inputs, draft_probs=step_draft)
            if step_draft is not None
            else callables.forward_aux_fn(step_inputs)
        )
    step_logits = (
        callables.forward_logits_fn(step_inputs, draft_probs=step_draft)
        if step_draft is not None
        else callables.forward_logits_fn(step_inputs)
    )
    return step_logits, None


def compute_batch_loss(
    *,
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    mask: torch.Tensor,
    hold_slots: torch.Tensor | None,
    teacher_probs: torch.Tensor | None,
    teacher_mask: torch.Tensor | None,
    flags: loss_step.LossFlags,
    callables: loss_step.CompiledStepCallables,
    buffers: dict[str, Any],
    target_device: torch.device,
    is_tpu: bool,
    amp_dtype: torch.dtype | None,
    self_cond_rng: random.Random,
    forward_and_loss_holder: list[Any],
    subslot_offsets: torch.Tensor | None = None,
    hold_dur_targets: torch.Tensor | None = None,
    training: bool = True,
    valid_beat_counts: list[int] | tuple[int, ...] | None = None,
    mark_dynamic_inputs: bool = True,
    dynamic_dims: tuple[int, ...] = (0, 1),
) -> torch.Tensor:
    """Compute scalar step loss (supporting R-Drop, self-conditioning, and fused TPU).

    Args:
        inputs: Device-resident batch feature dict.
        slots: Target slot tensor ``(B, T, 48)``.
        mask: Valid-beat mask ``(B, T)``.
        hold_slots: Optional hold target tensor.
        teacher_probs: Optional KD teacher probabilities.
        teacher_mask: Optional KD validity mask.
        flags: Resolved auxiliary, KD, timing, and augmentation flags.
        callables: Compiled/eager forward and loss callables.
        buffers: Precomputed criterion tensor buffers.
        target_device: Training device.
        is_tpu: Whether execution targets TPU/XLA.
        amp_dtype: Active autocast dtype (``None`` for fp32).
        self_cond_rng: RNG for stochastic self-conditioning.
        forward_and_loss_holder: Mutable single-element holder for fused TPU fn.
        subslot_offsets: Optional continuous sub-slot offset targets.
        hold_dur_targets: Optional hold-duration bucket targets.
        training: Whether to apply train-only augmentations.
        valid_beat_counts: Optional precomputed valid beat counts per chart.
        mark_dynamic_inputs: Whether to call ``runtime.mark_dynamic_dims`` on
            non-TPU inputs (set ``False`` for eager runs).
        dynamic_dims: Tensor dimensions to mark dynamic (e.g. ``(0,)`` when
            ``T`` matches a fixed pad bucket, or ``(0, 1)`` otherwise).

    Returns:
        Scalar step loss tensor.
    """
    mask_before_intro = mask
    should_mark_dynamic = bool((not is_tpu) and mark_dynamic_inputs)
    if training and flags.intro_crop_prob > 0.0:
        (
            inputs,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            subslot_offsets,
            hold_dur_targets,
        ) = intro_aug.apply_intro_crop_aug(
            inputs,
            slots,
            mask,
            hold_slots=hold_slots,
            teacher_probs=teacher_probs,
            teacher_mask=teacher_mask,
            subslot_offsets=subslot_offsets,
            hold_dur_targets=hold_dur_targets,
            prob=flags.intro_crop_prob,
            max_beats=flags.intro_crop_max_beats,
            difficulty_is_density=flags.difficulty_is_density,
            training=True,
            valid_beat_counts=valid_beat_counts,
        )
        if should_mark_dynamic:
            for key in (
                "audio",
                "mask",
                "beat_mask",
                "transient",
                "beat_act",
                "struct_bar",
                "song_progress",
                "parent_probs",
            ):
                if key in inputs:
                    runtime.mark_dynamic_dims(inputs[key], dynamic_dims)
            runtime.mark_dynamic_dims(slots, dynamic_dims)
            runtime.mark_dynamic_dims(mask, dynamic_dims)
    if training and flags.tempo_octave_aug_prob > 0.0:
        octave_fn = common.resolve_facade_hook(
            "apply_tempo_octave_aug",
            tempo_octave_aug.apply_tempo_octave_aug,
        )
        (
            inputs,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            subslot_offsets,
            hold_dur_targets,
        ) = octave_fn(
            inputs,
            slots,
            mask,
            hold_slots=hold_slots,
            teacher_probs=teacher_probs,
            teacher_mask=teacher_mask,
            subslot_offsets=subslot_offsets,
            hold_dur_targets=hold_dur_targets,
            prob=flags.tempo_octave_aug_prob,
            half_min_bpm=flags.tempo_octave_half_min_bpm,
            double_max_bpm=flags.tempo_octave_double_max_bpm,
            difficulty_is_density=flags.difficulty_is_density,
            training=True,
            valid_beat_counts=(
                valid_beat_counts if mask is mask_before_intro else None
            ),
        )
        if should_mark_dynamic:
            for key in (
                "audio",
                "transient",
                "beat_act",
                "struct_bar",
                "bpm",
                "song_progress",
            ):
                if key in inputs:
                    runtime.mark_dynamic_dims(inputs[key], dynamic_dims)
            runtime.mark_dynamic_dims(slots, dynamic_dims)
            runtime.mark_dynamic_dims(mask, dynamic_dims)
    if training and flags.beat_grid_jitter_max_frames > 0:
        if callables.beat_grid_jitter_fn is not None:
            inputs, subslot_offsets = callables.beat_grid_jitter_fn(
                inputs, subslot_offsets, slots
            )
        else:
            jitter_fn = common.resolve_facade_hook(
                "apply_beat_grid_jitter_aug",
                augmentation.apply_beat_grid_jitter_aug,
            )
            inputs, subslot_offsets = jitter_fn(
                inputs,
                subslot_offsets,
                max_frames=flags.beat_grid_jitter_max_frames,
                training=True,
                slots=slots,
                inplace=(not is_tpu),
            )
        if should_mark_dynamic:
            for key in ("audio", "transient", "beat_act"):
                if key in inputs:
                    runtime.mark_dynamic_dims(inputs[key], dynamic_dims)
            runtime.mark_dynamic_dims(subslot_offsets, dynamic_dims)
    intro_beat_lw = (
        intro_aug.compute_audible_intro_beat_weights(
            inputs,
            slots,
            mask,
            neg_weight=flags.audible_intro_neg_weight,
            max_beats=flags.audible_intro_max_beats,
            rel_db=flags.audible_intro_rel_db,
        )
        if training and flags.audible_intro_neg_weight < 1.0
        else None
    )
    drumless_beat_lw = (
        drumless_aug.compute_drumless_beat_weights(
            inputs,
            mask,
            weight=flags.drumless_beat_loss_weight,
            max_drum_ratio=flags.drumless_max_drum_ratio,
            rel_db=flags.drumless_rel_db,
        )
        if training and flags.drumless_beat_loss_weight > 1.0
        else None
    )
    aux_beat_lw = intro_aug.combine_beat_loss_weights(intro_beat_lw, drumless_beat_lw)
    intro_pos_w: torch.Tensor | None = None
    intro_neg_w: torch.Tensor | None = None
    if training and (
        flags.intro_drumless_pos_weight > 1.0 or flags.intro_uncharted_neg_weight > 1.0
    ):
        intro_pos_w, intro_neg_w = drumless_aug.compute_intro_drumless_slot_weights(
            inputs,
            slots,
            mask,
            pos_weight=flags.intro_drumless_pos_weight,
            uncharted_neg_weight=flags.intro_uncharted_neg_weight,
            max_beats=flags.intro_max_beats,
        )
        if should_mark_dynamic:
            runtime.mark_dynamic_dims(intro_pos_w, dynamic_dims)
            runtime.mark_dynamic_dims(intro_neg_w, dynamic_dims)
    if training and flags.stems_drum_dropout_prob > 0.0:
        inputs = drumless_aug.apply_stems_drum_dropout_aug(
            inputs,
            mask,
            prob=flags.stems_drum_dropout_prob,
            training=True,
        )
        if should_mark_dynamic and "transient" in inputs:
            runtime.mark_dynamic_dims(inputs["transient"], dynamic_dims)
    if training and flags.use_hierarchical_cascade and "parent_probs" in inputs:
        inputs = cascade_training.prepare_cascade_batch_inputs(
            inputs,
            mask,
            mask_dropout_prob=flags.cascade_parent_mask_dropout_prob,
            none_prob=flags.cascade_parent_none_prob,
            fp_noise_prob=flags.cascade_parent_fp_noise_prob,
            soft_jitter_prob=flags.cascade_parent_soft_jitter_prob,
            training=True,
        )
        if should_mark_dynamic:
            runtime.mark_dynamic_dims(inputs["parent_probs"], dynamic_dims)
    loss_kw = dict(loss_step.tpu_loss_kwargs(target_device, buffers))
    if subslot_offsets is not None:
        loss_kw["batch_subslot_offsets"] = subslot_offsets
    if hold_dur_targets is not None:
        loss_kw["batch_hold_dur_targets"] = hold_dur_targets
    if (
        (flags.use_low_density_pos_boost or flags.use_kd_density_gate)
        and flags.difficulty_is_density
        and "difficulty" in inputs
    ):
        loss_kw["batch_chart_density"] = inputs["difficulty"]
    if intro_pos_w is not None:
        loss_kw["batch_intro_pos_weight"] = intro_pos_w
    if intro_neg_w is not None:
        loss_kw["batch_intro_neg_weight"] = intro_neg_w
    draft_fn = common.resolve_facade_hook(
        "build_self_cond_draft_probs",
        augmentation.build_self_cond_draft_probs,
        legacy_name="_build_self_cond_draft_probs",
    )

    with runtime.autocast_context(target_device, amp_dtype):
        use_self_cond = (
            flags.self_cond_prob > 0.0 and self_cond_rng.random() < flags.self_cond_prob
        )
        if flags.rdrop_kl_weight > 0.0:
            inputs_pair = {
                key: torch.cat([val, val], dim=0) for key, val in inputs.items()
            }
            draft_probs_pair: torch.Tensor | None = None
            beat_lw1: torch.Tensor | None = None
            beat_lw2: torch.Tensor | None = None
            pair_prefix = (
                _encode_shared_prefix(callables, inputs_pair) if use_self_cond else None
            )
            if use_self_cond:
                with torch.no_grad():
                    draft_logits_p, _ = _run_model_forward(
                        callables,
                        flags.use_aux_forward,
                        inputs_pair,
                        prefix=pair_prefix,
                    )
                draft_kw: dict[str, Any] = {
                    "dropout_p": flags.self_cond_dropout,
                    "mask_top_ratio": flags.self_cond_mask_top_ratio,
                }
                if flags.self_cond_phrase_block_prob > 0.0:
                    draft_kw["phrase_block_prob"] = flags.self_cond_phrase_block_prob
                if flags.self_cond_hard_anchor_prob > 0.0:
                    draft_kw["hard_anchor_prob"] = flags.self_cond_hard_anchor_prob
                draft_probs_pair, remasked_pair = draft_fn(
                    draft_logits_p,
                    inputs_pair,
                    **draft_kw,
                )
                if (
                    remasked_pair is not None
                    and flags.self_cond_masked_loss_weight > 1.0
                ):
                    beat_lw_pair = torch.where(
                        remasked_pair,
                        flags.self_cond_masked_loss_weight,
                        1.0,
                    )
                    beat_lw1, beat_lw2 = beat_lw_pair.chunk(2, dim=0)
                    if is_tpu:
                        beat_lw1 = beat_lw1.clone()
                        beat_lw2 = beat_lw2.clone()
            logits_pair, aux_pair = _run_model_forward(
                callables,
                flags.use_aux_forward,
                inputs_pair,
                step_draft=draft_probs_pair,
                prefix=pair_prefix,
            )
            logits1, logits2 = logits_pair.chunk(2, dim=0)
            if is_tpu:
                logits1, logits2 = logits1.clone(), logits2.clone()
            if aux_pair is not None:
                aux1_map: dict[str, torch.Tensor] = {}
                aux2_map: dict[str, torch.Tensor] = {}
                for k_aux, v_aux in aux_pair.items():
                    a1, a2 = v_aux.chunk(2, dim=0)
                    if is_tpu:
                        a1, a2 = a1.clone(), a2.clone()
                    aux1_map[k_aux] = a1
                    aux2_map[k_aux] = a2
                aux1_d: dict[str, torch.Tensor] | None = aux1_map
                aux2_d: dict[str, torch.Tensor] | None = aux2_map
            else:
                aux1_d = aux2_d = None
            eff_lw1 = intro_aug.combine_beat_loss_weights(beat_lw1, aux_beat_lw)
            eff_lw2 = intro_aug.combine_beat_loss_weights(beat_lw2, aux_beat_lw)
            if should_mark_dynamic:
                for dyn_t in (logits1, logits2, eff_lw1, eff_lw2):
                    runtime.mark_dynamic_dims(dyn_t, dynamic_dims)
                for aux_map_d in (aux1_d, aux2_d):
                    for aux_val in (aux_map_d or {}).values():
                        runtime.mark_dynamic_dims(aux_val, dynamic_dims)
            loss1 = callables.loss_from_outputs_fn(
                logits1,
                aux1_d,
                slots,
                mask,
                hold_slots,
                teacher_probs,
                teacher_mask,
                eff_lw1,
                **loss_kw,
            )
            loss2 = callables.loss_from_outputs_fn(
                logits2,
                aux2_d,
                slots,
                mask,
                hold_slots,
                teacher_probs,
                teacher_mask,
                eff_lw2,
                **loss_kw,
            )
            return (
                callables.rdrop_tail_fn(
                    logits1,
                    logits2,
                    loss1,
                    loss2,
                    mask,
                    grid_w_3d=buffers["grid_w_3d_buf"],
                )
                if target_device.type == "tpu"
                else callables.rdrop_tail_fn(logits1, logits2, loss1, loss2, mask)
            )

        draft_probs_step: torch.Tensor | None = None
        beat_lw_step: torch.Tensor | None = None
        step_prefix = (
            _encode_shared_prefix(callables, inputs) if use_self_cond else None
        )
        if use_self_cond:
            with torch.no_grad():
                draft_logits_s, _ = _run_model_forward(
                    callables, flags.use_aux_forward, inputs, prefix=step_prefix
                )
            draft_probs_step, beat_lw_step = callables.self_cond_step_fn(
                draft_logits_s, inputs
            )
        eff_lw_step = intro_aug.combine_beat_loss_weights(beat_lw_step, aux_beat_lw)
        fused_fn = forward_and_loss_holder[0]
        if fused_fn is not None:
            try:
                return fused_fn(
                    inputs,
                    slots,
                    mask,
                    hold_slots,
                    teacher_probs,
                    teacher_mask,
                    eff_lw_step,
                    draft_probs_step,
                    **loss_kw,
                )
            except (
                RuntimeError,
                TypeError,
                AssertionError,
                NotImplementedError,
            ) as exc:
                print(
                    f"[WARN] fused TPU forward+loss failed ({exc}); "
                    "falling back to split forward + loss",
                    flush=True,
                )
                forward_and_loss_holder[0] = None
        logits1, aux1 = _run_model_forward(
            callables,
            flags.use_aux_forward,
            inputs,
            step_draft=draft_probs_step,
            prefix=step_prefix,
        )
        if should_mark_dynamic:
            runtime.mark_dynamic_dims(logits1, dynamic_dims)
            for aux_val in (aux1 or {}).values():
                runtime.mark_dynamic_dims(aux_val, dynamic_dims)
            runtime.mark_dynamic_dims(eff_lw_step, dynamic_dims)
        return callables.loss_from_outputs_fn(
            logits1,
            aux1,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            eff_lw_step,
            **loss_kw,
        )


def run_train_epoch(
    *,
    epoch_num: int,
    steps_per_epoch: int,
    train_iter: Any,
    raw_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    ema: Any,
    experiment: config.ItgptExperimentConfig,
    flags: loss_step.LossFlags,
    callables: loss_step.CompiledStepCallables,
    buffers: dict[str, Any],
    forward_and_loss_holder: list[Any],
    target_device: torch.device,
    is_tpu: bool,
    amp_dtype: torch.dtype | None,
    audio_dtype: torch.dtype | None,
    use_grad_scaler: bool,
    silence_neg_prob: float,
    silence_rng: random.Random,
    self_cond_rng: random.Random,
    grad_accum: int,
    clipnorm: float,
    tpu_sync_every: int,
    global_step: int,
    steady_epoch: int = 2,
    global_step_stride: int = 1,
    mark_dynamic_inputs: bool = True,
    fixed_pad_bucket: int | None = None,
) -> tuple[float, int, float, float, float | None, float | None]:
    """Execute one training epoch and return mean loss, updated step, and timings.

    Args:
        epoch_num: One-based epoch index.
        steps_per_epoch: Micro-batches to execute in this epoch.
        train_iter: Infinite/cyclic batch iterator.
        raw_model: Underlying uncompiled/block-compiled Stage-1 model.
        optimizer: Active optimizer.
        scaler: CUDA ``GradScaler`` (disabled outside fp16).
        ema: Optional :class:`runtime.ModelEMA` tracker.
        experiment: Experiment config providing run/LR settings.
        flags: Resolved loss/augmentation flags.
        callables: Step forward/loss callables.
        buffers: Precomputed criterion tensor buffers.
        forward_and_loss_holder: Mutable single-element holder for fused TPU fn.
        target_device: Training device.
        is_tpu: Whether execution targets TPU/XLA.
        amp_dtype: Active autocast dtype (``None`` for fp32).
        audio_dtype: Host-to-device audio cast dtype.
        use_grad_scaler: Whether CUDA fp16 ``GradScaler`` scaling is active.
        silence_neg_prob: Probability of applying silence-negative augmentation.
        silence_rng: RNG for silence-negative augmentation.
        self_cond_rng: RNG for self-conditioning.
        grad_accum: Micro-batches accumulated per optimizer update.
        clipnorm: Gradient-norm clip threshold (``<= 0`` disables clipping).
        tpu_sync_every: TPU XLA barrier sync interval in micro-batches.
        global_step: Starting canonical micro-batch global step index.
        steady_epoch: Epoch index used for steady-state GPU util sampling.
        global_step_stride: Canonical micro-batch step increment per fused
            batch (``> 1`` when VRAM-aware micro-batch fusion is active).
        mark_dynamic_inputs: Whether to mark non-TPU inputs dynamic before
            compiled frames (set ``False`` for eager runs).
        fixed_pad_bucket: Optional fixed sequence-length bucket; when matched
            by ``mask.shape[1]``, skips marking dim ``1`` while keeping dim
            ``0`` dynamic.

    Returns:
        Tuple ``(mean_train_loss, global_step, data_s, gpu_s, peak_gpu_util_pct, peak_mem_util_pct)``.
    """
    lr_for_step_fn = common.resolve_facade_hook(
        "learning_rate_for_step", model_builder.learning_rate_for_step
    )
    set_lr_fn = common.resolve_facade_hook(
        "set_optimizer_lr",
        model_builder.set_optimizer_lr,
        legacy_name="_set_optimizer_lr",
    )
    aug_fn = common.resolve_facade_hook(
        "apply_silence_negative_aug_impl",
        augmentation.apply_silence_negative_aug_impl,
        legacy_name="_apply_silence_negative_aug_impl",
    )
    move_fn = common.resolve_facade_hook(
        "move_batch", common.move_batch, legacy_name="_move_batch"
    )
    sync_fn = common.resolve_facade_hook(
        "should_tpu_sync_step",
        common.should_tpu_sync_step,
        legacy_name="_should_tpu_sync_step",
    )

    step_stride = max(1, int(global_step_stride))
    raw_model.train()
    optimizer.zero_grad(set_to_none=True)
    train_loss_accum = torch.zeros((), device=target_device, dtype=torch.float32)
    finite_step_count = torch.zeros((), device=target_device, dtype=torch.int64)
    accum_loss_finite: torch.Tensor | None = None
    skipped_nonfinite_microsteps = 0
    use_zero_sync_nonfinite = supports_zero_sync_cuda_nonfinite_step(
        optimizer,
        target_device,
        use_grad_scaler=use_grad_scaler,
        is_tpu=is_tpu,
    ) and _ema_accepts_step_finite(ema)
    ones_scale_t = (
        torch.ones((), device=target_device, dtype=torch.float32)
        if use_zero_sync_nonfinite
        else None
    )
    skipped_nonfinite_t = (
        torch.zeros((), device=target_device, dtype=torch.int64)
        if use_zero_sync_nonfinite
        else None
    )
    counters = TrainEpochCounters(global_step=global_step)
    t_wait0 = time.perf_counter()

    sample_gpu_util = epoch_num in (2, int(steady_epoch))
    with runtime.GpuUtilSampler(target_device, enabled=sample_gpu_util) as gpu_sampler:
        for step_in_epoch in range(steps_per_epoch):
            raw_batch = next(train_iter)
            counters.data_s += time.perf_counter() - t_wait0
            t_gpu0 = time.perf_counter()

            # Align LR lookup with the canonical micro-batch index when fused.
            current_lr = lr_for_step_fn(
                experiment.run, counters.global_step + step_stride - 1
            )
            set_lr_fn(optimizer, current_lr)
            raw_inputs = dict(raw_batch[0])
            raw_slots = raw_batch[1]
            raw_mask = raw_batch[2]
            raw_hold_slots = raw_batch[3] if len(raw_batch) > 3 else None
            raw_teacher_probs = raw_inputs.pop("_teacher_probs", None)
            raw_teacher_mask = raw_inputs.pop("_teacher_mask", None)
            raw_subslot_offsets = raw_inputs.pop("_subslot_offsets", None)
            raw_hold_dur_targets = raw_inputs.pop("_hold_dur_targets", None)
            precomputed_real_counts = raw_inputs.pop("_real_beat_counts", None)
            if silence_neg_prob > 0.0:
                prev_raw_audio = raw_inputs.get("audio")
                real_beat_counts = (
                    list(precomputed_real_counts)
                    if precomputed_real_counts is not None
                    else [int(v) for v in raw_mask.sum(dim=1).tolist()]
                )
                raw_inputs, raw_slots, raw_hold_slots, raw_teacher_probs = aug_fn(
                    raw_inputs,
                    raw_slots,
                    raw_hold_slots,
                    raw_mask,
                    silence_rng,
                    silence_neg_prob,
                    real_beat_counts=real_beat_counts,
                    teacher_probs=raw_teacher_probs,
                )
                if (
                    raw_hold_dur_targets is not None
                    and raw_inputs.get("audio") is not prev_raw_audio
                ):
                    raw_audio = raw_inputs["audio"]
                    silent_beats = (
                        raw_audio.abs().amax(dim=tuple(range(2, raw_audio.ndim))) == 0
                    )
                    raw_hold_dur_targets = raw_hold_dur_targets.masked_fill(
                        silent_beats.unsqueeze(-1), -100
                    )
            preloaded_on_device = (
                target_device.type == "cuda" and raw_mask.device == target_device
            )
            if preloaded_on_device:
                inputs = raw_inputs
                slots = raw_slots
                mask = raw_mask
                hold_slots = raw_hold_slots
                teacher_probs = (
                    raw_teacher_probs.float() if raw_teacher_probs is not None else None
                )
                teacher_mask = raw_teacher_mask
                subslot_offsets = (
                    raw_subslot_offsets.float()
                    if raw_subslot_offsets is not None
                    else None
                )
                hold_dur_targets = (
                    raw_hold_dur_targets.long()
                    if raw_hold_dur_targets is not None
                    else None
                )
            else:
                aug_batch = (
                    (raw_inputs, raw_slots, raw_mask, raw_hold_slots)
                    if raw_hold_slots is not None
                    else (raw_inputs, raw_slots, raw_mask)
                )
                inputs, slots, mask, hold_slots = move_fn(
                    aug_batch, target_device, audio_dtype=audio_dtype
                )
                non_blocking_kd = target_device.type == "cuda"
                teacher_probs = (
                    raw_teacher_probs.to(
                        target_device, non_blocking=non_blocking_kd
                    ).float()
                    if raw_teacher_probs is not None
                    else None
                )
                teacher_mask = (
                    raw_teacher_mask.to(target_device, non_blocking=non_blocking_kd)
                    if raw_teacher_mask is not None
                    else None
                )
                subslot_offsets = (
                    raw_subslot_offsets.to(
                        target_device, non_blocking=non_blocking_kd
                    ).float()
                    if raw_subslot_offsets is not None
                    else None
                )
                hold_dur_targets = (
                    raw_hold_dur_targets.to(
                        target_device, non_blocking=non_blocking_kd
                    ).long()
                    if raw_hold_dur_targets is not None
                    else None
                )
            del raw_batch, raw_inputs, raw_slots, raw_mask, raw_hold_slots
            step_mark_dynamic = bool((not is_tpu) and mark_dynamic_inputs)
            step_dims: tuple[int, ...] = (
                (0,)
                if (
                    fixed_pad_bucket is not None
                    and mask.ndim >= 2
                    and int(mask.shape[1]) == int(fixed_pad_bucket)
                )
                else (0, 1)
            )
            if step_mark_dynamic:
                for key in (
                    "audio",
                    "mask",
                    "beat_mask",
                    "transient",
                    "beat_act",
                    "struct_bar",
                    "song_progress",
                ):
                    if key in inputs:
                        runtime.mark_dynamic_dims(inputs[key], step_dims)
                runtime.mark_dynamic_dims(slots, step_dims)
                runtime.mark_dynamic_dims(mask, step_dims)
                runtime.mark_dynamic_dims(hold_slots, step_dims)
                runtime.mark_dynamic_dims(teacher_probs, step_dims)
                runtime.mark_dynamic_dims(teacher_mask, step_dims)
                runtime.mark_dynamic_dims(subslot_offsets, step_dims)
                runtime.mark_dynamic_dims(hold_dur_targets, step_dims)

            loss = compute_batch_loss(
                inputs=inputs,
                slots=slots,
                mask=mask,
                hold_slots=hold_slots,
                teacher_probs=teacher_probs,
                teacher_mask=teacher_mask,
                flags=flags,
                callables=callables,
                buffers=buffers,
                target_device=target_device,
                is_tpu=is_tpu,
                amp_dtype=amp_dtype,
                self_cond_rng=self_cond_rng,
                forward_and_loss_holder=forward_and_loss_holder,
                subslot_offsets=subslot_offsets,
                hold_dur_targets=hold_dur_targets,
                training=raw_model.training,
                valid_beat_counts=(
                    list(precomputed_real_counts)
                    if precomputed_real_counts is not None
                    else None
                ),
                mark_dynamic_inputs=step_mark_dynamic,
                dynamic_dims=step_dims,
            )

            loss_det = loss.detach().float()
            loss_finite = torch.isfinite(loss_det)
            if not is_tpu:
                accum_loss_finite = (
                    loss_finite
                    if accum_loss_finite is None
                    else (accum_loss_finite & loss_finite)
                )
            train_loss_accum = train_loss_accum + torch.where(
                loss_finite, loss_det, torch.zeros_like(loss_det)
            )
            finite_step_count = finite_step_count + loss_finite.to(torch.int64)
            scaled_loss = loss if grad_accum == 1 else loss / float(grad_accum)
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            counters.accum_count += 1
            counters.global_step += step_stride

            is_last_step = step_in_epoch + 1 == steps_per_epoch
            should_sync = (
                sync_fn(step_in_epoch + 1, steps_per_epoch, tpu_sync_every)
                if is_tpu
                else True
            )
            if counters.accum_count >= grad_accum or is_last_step:
                skip_nonfinite_step = False
                step_handled_zero_sync = False
                step_finite: torch.Tensor | None = None
                if use_grad_scaler:
                    if clipnorm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), clipnorm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if clipnorm > 0.0:
                        grad_norm = runtime.clip_grad_norm(
                            raw_model.parameters(), clipnorm, target_device
                        )
                    elif not is_tpu:
                        grad_norm = runtime.clip_grad_norm(
                            raw_model.parameters(), float("inf"), target_device
                        )
                    else:
                        grad_norm = None
                    if not is_tpu:
                        step_finite = accum_loss_finite
                        if grad_norm is not None:
                            grad_ok = torch.isfinite(grad_norm)
                            step_finite = (
                                grad_ok
                                if step_finite is None
                                else (step_finite & grad_ok)
                            )
                        if (
                            use_zero_sync_nonfinite
                            and step_finite is not None
                            and skipped_nonfinite_t is not None
                        ):
                            # Device-side skip via fused Adam/AdamW found_inf avoids
                            # a per-step cudaStreamSynchronize (~14-15 ms/step on L4).
                            step_bad = ~step_finite
                            skipped_nonfinite_t = skipped_nonfinite_t + step_bad.to(
                                torch.int64
                            ) * int(counters.accum_count)
                            opt_any: Any = optimizer
                            opt_any.grad_scale = ones_scale_t
                            opt_any.found_inf = step_bad.to(torch.float32)
                            try:
                                runtime.optimizer_step(
                                    optimizer,
                                    target_device,
                                    barrier=(should_sync and ema is None),
                                )
                            finally:
                                with contextlib.suppress(AttributeError):
                                    delattr(opt_any, "grad_scale")
                                with contextlib.suppress(AttributeError):
                                    delattr(opt_any, "found_inf")
                            step_handled_zero_sync = True
                        else:
                            skip_nonfinite_step = step_finite is not None and not bool(
                                step_finite.item()
                            )
                    if step_handled_zero_sync:
                        pass
                    elif skip_nonfinite_step:
                        skipped_nonfinite_microsteps += counters.accum_count
                        print(
                            f"[PERF WARNING] epoch {epoch_num} step {step_in_epoch + 1}: "
                            "non-finite loss/grad without GradScaler; skipping optimizer step.",
                            flush=True,
                        )
                    else:
                        runtime.optimizer_step(
                            optimizer,
                            target_device,
                            barrier=(should_sync and ema is None),
                        )
                optimizer.zero_grad(set_to_none=True)
                if ema is not None and not skip_nonfinite_step:
                    if step_handled_zero_sync:
                        ema.update(raw_model, step_finite=step_finite)
                    else:
                        ema.update(raw_model)
                    if (not is_tpu) or should_sync:
                        runtime.mark_step(target_device)
                accum_loss_finite = None
                counters.accum_count = 0
            elif is_tpu and should_sync:
                runtime.mark_step(target_device)

            counters.gpu_s += time.perf_counter() - t_gpu0
            t_wait0 = time.perf_counter()

    t_sync0 = time.perf_counter()
    if is_tpu:
        runtime.synchronize(target_device)
    if skipped_nonfinite_t is not None:
        skipped_nonfinite_microsteps += int(skipped_nonfinite_t.detach().cpu().item())
    finite_steps = int(finite_step_count.detach().cpu().item())
    loss_nonfinite_steps = int(steps_per_epoch) - finite_steps
    nonfinite_steps = max(loss_nonfinite_steps, skipped_nonfinite_microsteps)
    if nonfinite_steps > 0:
        print(
            f"[PERF WARNING] epoch {epoch_num}: {nonfinite_steps}/{steps_per_epoch} "
            "non-finite training steps detected (possible fp16 overflow — prefer bf16/L4 or fp32).",
            flush=True,
        )
    if finite_steps <= 0 or nonfinite_steps * 10 > int(steps_per_epoch):
        mean_train_loss = float("nan")
    else:
        mean_train_loss = float(train_loss_accum.detach().cpu().item()) / float(
            finite_steps
        )
    counters.gpu_s += time.perf_counter() - t_sync0
    return (
        mean_train_loss,
        counters.global_step,
        counters.data_s,
        counters.gpu_s,
        gpu_sampler.peak_gpu_util_pct,
        gpu_sampler.peak_mem_util_pct,
    )


__all__ = [
    "TrainEpochCounters",
    "compute_batch_loss",
    "run_train_epoch",
]
