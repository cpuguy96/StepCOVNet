"""Per-step forward, K4 R-Drop mirroring, and loss tail helpers for trainers."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet.stage2 import config, constants, losses, scheduled_sampling
from stepcovnet.stage2.trainers_loss_tail import (
    K4BatchMirror,
    compile_step_tail_fn,
    compute_fused_rdrop_loss_tail,
    compute_loss_tail,
    compute_rdrop_tail,
)


def _slice_aux_for_targets(
    aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    *,
    is_ddcl: bool,
) -> torch.Tensor:
    """Align ``(B, T, F)`` aux tensor with DDCL single- or multi-target shapes."""
    if not is_ddcl:
        return aux_t
    if targets_t.ndim == 1:
        return aux_t[:, -1, :]
    k_len = int(targets_t.shape[1])
    return aux_t[:, -k_len:, :]


def _forward_model_outputs(
    train_model: nn.Module,
    *,
    is_ddcl: bool,
    is_itgpt: bool,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    ddcl_kwargs: dict[str, Any],
    valid_t: torch.Tensor | None,
    aud_t: torch.Tensor | None,
    motif_cand_kwargs: dict[str, torch.Tensor] | None,
    mc_cfg: config.SelectionModelConfig,
    run_cfg: config.SelectionRunConfig,
    global_step: int,
    total_opt_steps: int,
    rdrop_dedup_audio: bool,
) -> tuple[
    torch.Tensor,
    list[torch.Tensor] | None,
    list[float] | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    cand_kw = motif_cand_kwargs or {}
    fut_logits: list[torch.Tensor] | None = None
    h_weights: list[float] | None = None
    vq_loss_t: torch.Tensor | None = None
    if is_ddcl:
        ddcl_call_kw: dict[str, Any] = {**ddcl_kwargs, **cand_kw}
        if mc_cfg.mtp_horizons > 0:
            ddcl_call_kw["return_future"] = True
        if targets_t.ndim == 2:
            ddcl_call_kw["target_steps"] = int(targets_t.shape[1])
        out = train_model(prev_t, aux_t, **ddcl_call_kw)
        fut_logits = out.get("future_logits")
        h_weights = (
            [
                1.0,
                *(
                    [float(run_cfg.mtp_loss_weight) / float(len(fut_logits))]
                    * len(fut_logits)
                ),
            ]
            if (mc_cfg.mtp_horizons > 0 and fut_logits)
            else None
        )
    elif is_itgpt:
        itgpt_call_kw: dict[str, Any] = {
            "step_aux": step_aux_t,
            "step_audio": aud_t,
            "valid_mask": valid_t,
            "return_future": (mc_cfg.prophetnet_horizons > 1),
            **cand_kw,
        }
        if rdrop_dedup_audio:
            itgpt_call_kw["rdrop_dedup_audio"] = True
        out = train_model(prev_t, aux_t, **itgpt_call_kw)
        fut_logits = out.get("future_logits")
        vq_loss_t = out.get("vq_loss")
        h_weights = losses.prophetnet_horizon_weights(
            global_step,
            total_opt_steps,
            mc_cfg.prophetnet_horizons,
        )
    else:
        ddc_kw: dict[str, Any] = dict(cand_kw)
        if (
            mc_cfg.use_biaudio_encoder or mc_cfg.use_causal_song_memory
        ) and valid_t is not None:
            ddc_kw["valid_mask"] = valid_t
        if mc_cfg.use_ddc_step_mert and aud_t is not None:
            ddc_kw["step_audio"] = aud_t
        if mc_cfg.mtp_horizons > 0:
            ddc_kw["return_future"] = True
        out = train_model(prev_t, aux_t, **ddc_kw)
        fut_logits = out.get("future_logits")
        h_weights = (
            [
                1.0,
                *(
                    [float(run_cfg.mtp_loss_weight) / float(len(fut_logits))]
                    * len(fut_logits)
                ),
            ]
            if (mc_cfg.mtp_horizons > 0 and fut_logits)
            else None
        )
    return (
        out["logits"],
        fut_logits,
        h_weights,
        vq_loss_t,
        out.get("hold_dur_logits"),
        out.get("roll_logits"),
    )


def forward_step_loss(
    train_model: nn.Module,
    *,
    is_ddcl: bool,
    is_itgpt: bool,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    ddcl_kwargs: dict[str, Any],
    valid_t: torch.Tensor | None,
    aud_t: torch.Tensor | None,
    teacher_probs_t: torch.Tensor | None,
    motif_cand_kwargs: dict[str, torch.Tensor] | None = None,
    future_targets_t: torch.Tensor | None = None,
    logit_bias_t: torch.Tensor | None = None,
    mc_cfg: config.SelectionModelConfig,
    run_cfg: config.SelectionRunConfig,
    global_step: int,
    total_opt_steps: int,
    loss_tail_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] = (
        compute_loss_tail
    ),
    rdrop_dedup_audio: bool = False,
    hold_prior_t: torch.Tensor | None = None,
    hold_dur_targets_t: torch.Tensor | None = None,
    roll_targets_t: torch.Tensor | None = None,
    aleatoric_batch: dict[str, torch.Tensor] | None = None,
    aleatoric_opts: dict[str, Any] | None = None,
    use_beat_phase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one forward pass and compute selection loss + step-0 CE.

    Args:
        train_model: Active (optionally compiled) selection model.
        is_ddcl: True when training a DDCL model.
        is_itgpt: True when training an ITGPT model.
        prev_t: Previous-step token IDs on target device.
        aux_t: Auxiliary feature tensor on target device.
        step_aux_t: Decoder step-stream auxiliary tensor (with history dropout).
        targets_t: Ground-truth target class indices on target device.
        ddcl_kwargs: Optional DDCL audio/future-rhythm keyword tensors.
        valid_t: Optional validity mask on target device.
        aud_t: Optional ITGPT step audio tensor on target device.
        teacher_probs_t: Optional offline teacher class distributions on target
            device for KD KL regularization.
        motif_cand_kwargs: Optional Motif v3 candidate keyword tensors.
        future_targets_t: Optional future target tensor for DDCL MTP.
        logit_bias_t: Optional training-only logit-adjustment offset.
        mc_cfg: Model configuration.
        run_cfg: Run configuration.
        global_step: Current global optimizer step.
        total_opt_steps: Total planned optimizer steps.
        loss_tail_fn: Loss tail callable.
        rdrop_dedup_audio: Deduplicate R-Drop audio across batch halves.

    Returns:
        Tuple ``(logits, total_loss, step0_loss)``.
    """
    logits, fut_logits, h_weights, vq_loss_t, hold_dur_logits, roll_logits = (
        _forward_model_outputs(
            train_model,
            is_ddcl=is_ddcl,
            is_itgpt=is_itgpt,
            prev_t=prev_t,
            aux_t=aux_t,
            step_aux_t=step_aux_t,
            targets_t=targets_t,
            ddcl_kwargs=ddcl_kwargs,
            valid_t=valid_t,
            aud_t=aud_t,
            motif_cand_kwargs=motif_cand_kwargs,
            mc_cfg=mc_cfg,
            run_cfg=run_cfg,
            global_step=global_step,
            total_opt_steps=total_opt_steps,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )
    )
    fut_targets_arg = future_targets_t if is_ddcl else None
    extra_aleatoric: dict[str, Any] = (
        {"aleatoric_batch": aleatoric_batch, "aleatoric_opts": aleatoric_opts}
        if aleatoric_batch is not None
        else {}
    )
    if (
        float(run_cfg.stream_entry_jump_weight) > 0.0
        or float(run_cfg.downbeat_jump_weight) > 0.0
    ):
        extra_aleatoric["aux_t"] = _slice_aux_for_targets(
            aux_t, targets_t, is_ddcl=is_ddcl
        )
        extra_aleatoric["stream_entry_jump_weight"] = float(
            run_cfg.stream_entry_jump_weight
        )
        extra_aleatoric["downbeat_jump_weight"] = float(run_cfg.downbeat_jump_weight)
        extra_aleatoric["use_beat_phase"] = bool(use_beat_phase)
    t_loss, s0_loss = loss_tail_fn(
        logits,
        targets_t,
        future_logits=fut_logits,
        future_targets_t=fut_targets_arg,
        horizon_weights=h_weights,
        vq_loss=vq_loss_t,
        label_smoothing=run_cfg.label_smoothing,
        polyloss_eps=float(run_cfg.polyloss_eps),
        logit_bias_t=logit_bias_t,
        panel_aux_w=float(run_cfg.panel_aux_loss_weight),
        note_kind_aux_w=float(run_cfg.note_kind_aux_loss_weight),
        note_kind_class_weights=run_cfg.note_kind_class_weights or None,
        kd_w=float(run_cfg.kd_kl_weight),
        teacher_probs_t=teacher_probs_t,
        kd_temperature=run_cfg.kd_temperature,
        hold_prior_t=hold_prior_t,
        hold_legal_w=float(run_cfg.hold_legal_loss_weight),
        hold_end_active_w=float(run_cfg.hold_end_active_loss_weight),
        hold_end_pos_w=float(run_cfg.hold_end_pos_weight),
        hold_dur_logits=hold_dur_logits,
        hold_dur_targets_t=hold_dur_targets_t,
        hold_dur_w=float(run_cfg.hold_dur_loss_weight),
        roll_logits=roll_logits,
        roll_targets_t=roll_targets_t,
        roll_w=float(run_cfg.roll_loss_weight),
        roll_pos_w=float(run_cfg.roll_pos_weight),
        **extra_aleatoric,
    )
    return logits, t_loss, s0_loss


def resolve_train_valid_mask(
    batch: dict[str, torch.Tensor],
    *,
    need_valid: bool,
    is_tpu: bool,
    target_device: torch.device,
    keep_mask_for_compile: bool = False,
) -> torch.Tensor | None:
    """Transfer ``valid_mask`` only when needed, keeping compiled shapes uniform.

    Args:
        batch: Collated CPU batch dictionary containing ``"valid_mask"``.
        need_valid: Whether the active model uses ``valid_mask``.
        is_tpu: True when executing on TPU/XLA (keeps mask to avoid recompiles).
        target_device: Target accelerator device.
        keep_mask_for_compile: True when ``train_model`` is ``torch.compile``d so
            unpadded batches keep a tensor mask instead of toggling ``None`` vs
            ``Tensor`` (which otherwise doubles cold Inductor graph compiles).

    Returns:
        Mask tensor moved to ``target_device``, or ``None`` when unneeded or
        all tokens are valid on an uncompiled non-TPU device.
    """
    if not need_valid:
        return None
    vm = batch["valid_mask"]
    if not is_tpu and not keep_mask_for_compile and bool(vm.all()):
        return None
    return vm.to(target_device, non_blocking=True)


@contextlib.contextmanager
def eval_mode_context(model: nn.Module) -> Iterator[None]:
    """Temporarily switch ``model`` to ``.eval()`` and restore prior training mode.

    Used around Pass-1 scheduled-sampling forward passes so dropout layers and
    ``self.training``-gated attention/FFN paths emit clean, deterministic
    logits while unconditionally restoring ``model.train(...)`` on exit.
    Under ``torch.compile``, Dynamo caches the eval and train frames after
    warmup with zero graph breaks or per-step recompiles.

    Args:
        model: Active (optionally compiled) PyTorch module.

    Yields:
        None while ``model`` is in evaluation mode.
    """
    was_training = bool(model.training)
    if was_training:
        model.eval()
    try:
        yield
    finally:
        if was_training:
            model.train(True)


def compute_batch_losses(
    train_model: nn.Module,
    *,
    is_ddcl: bool,
    is_itgpt: bool,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    ddcl_kwargs: dict[str, Any],
    valid_t: torch.Tensor | None,
    aud_t: torch.Tensor | None,
    teacher_probs_t: torch.Tensor | None,
    motif_cand_kwargs: dict[str, torch.Tensor],
    future_targets_t: torch.Tensor | None,
    logit_bias_t: torch.Tensor | None,
    mc_cfg: config.SelectionModelConfig,
    run_cfg: config.SelectionRunConfig,
    global_step: int,
    total_opt_steps: int,
    loss_tail_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    rdrop_tail_fn: Callable[..., torch.Tensor],
    rdrop_w: float,
    k4_mirror: K4BatchMirror | None,
    rdrop_rng: np.random.Generator,
    fused_rdrop_tail_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] = (
        compute_fused_rdrop_loss_tail
    ),
    eff_ss_p: float = 0.0,
    eff_jump_ss_boost: float = 0.0,
    hold_state_slice: tuple[int, int] | None = None,
    apply_history_dropout: bool = False,
    hold_dur_targets_t: torch.Tensor | None = None,
    roll_targets_t: torch.Tensor | None = None,
    aleatoric_batch: dict[str, torch.Tensor] | None = None,
    aleatoric_opts: dict[str, Any] | None = None,
    use_beat_phase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scalar ``(total_loss, step0_loss)`` for a training batch with optional SS/R-Drop."""
    hold_seq: torch.Tensor | None = None
    can_ss = (float(eff_ss_p) > 0.0 or float(eff_jump_ss_boost) > 0.0) and not (
        is_ddcl and (targets_t.ndim == 1 or int(targets_t.shape[1]) <= 1)
    )
    if can_ss:
        with eval_mode_context(train_model), torch.no_grad():
            logits_p1, _, _, _, _, _ = _forward_model_outputs(
                train_model,
                is_ddcl=is_ddcl,
                is_itgpt=is_itgpt,
                prev_t=prev_t,
                aux_t=aux_t,
                step_aux_t=step_aux_t,
                targets_t=targets_t,
                ddcl_kwargs=ddcl_kwargs,
                valid_t=valid_t,
                aud_t=aud_t,
                motif_cand_kwargs=motif_cand_kwargs,
                mc_cfg=mc_cfg,
                run_cfg=run_cfg,
                global_step=global_step,
                total_opt_steps=total_opt_steps,
                rdrop_dedup_audio=False,
            )
        prev_t, aux_t, step_aux_t, hold_seq = (
            scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
                logits_p1,
                prev_t,
                aux_t,
                step_aux_t,
                targets_t,
                eff_ss_p=float(eff_ss_p),
                is_ddcl=is_ddcl,
                is_itgpt=is_itgpt,
                hold_state_slice=hold_state_slice,
                jump_phrase_ss_boost=float(eff_jump_ss_boost),
            )
        )

    hold_legal_w = float(run_cfg.hold_legal_loss_weight)
    hold_end_w = float(run_cfg.hold_end_active_loss_weight)
    hold_prior_t = (
        scheduled_sampling.resolve_hold_prior(
            hold_seq=hold_seq,
            prev_t=prev_t,
            aux_t=aux_t,
            targets_t=targets_t,
            is_ddcl=is_ddcl,
            hold_state_slice=hold_state_slice,
        )
        if (hold_legal_w > 0.0 or hold_end_w > 0.0)
        else None
    )

    if apply_history_dropout and is_itgpt and mc_cfg.hold_history_dropout_prob > 0.0:
        (
            prev_t,
            step_aux_t,
            motif_cand_kwargs,
            targets_t,
            hold_dur_targets_t,
            hold_prior_t,
        ) = scheduled_sampling.apply_hold_history_dropout(
            prev_t,
            step_aux_t,
            motif_cand_kwargs,
            targets_t,
            hold_history_dropout_prob=mc_cfg.hold_history_dropout_prob,
            hold_state_slice=hold_state_slice,
            hold_dur_targets_t=hold_dur_targets_t,
            hold_prior_t=hold_prior_t,
        )

    if (
        apply_history_dropout
        and is_itgpt
        and (mc_cfg.history_dropout_max > 0.0 or mc_cfg.jump_history_dropout_prob > 0.0)
    ):
        prev_t, step_aux_t, motif_cand_kwargs = (
            scheduled_sampling.apply_itgpt_history_dropout(
                prev_t,
                step_aux_t,
                motif_cand_kwargs,
                history_dropout_max=mc_cfg.history_dropout_max,
                history_dropout_warmup_steps=mc_cfg.history_dropout_warmup_steps,
                global_step=global_step,
                jump_history_dropout_prob=mc_cfg.jump_history_dropout_prob,
                hold_state_slice=hold_state_slice,
            )
        )

    if rdrop_w <= 0.0:
        _logits, total_loss, step0_loss = forward_step_loss(
            train_model,
            is_ddcl=is_ddcl,
            is_itgpt=is_itgpt,
            prev_t=prev_t,
            aux_t=aux_t,
            step_aux_t=step_aux_t,
            targets_t=targets_t,
            ddcl_kwargs=ddcl_kwargs,
            valid_t=valid_t,
            aud_t=aud_t,
            teacher_probs_t=teacher_probs_t,
            motif_cand_kwargs=motif_cand_kwargs,
            future_targets_t=future_targets_t,
            logit_bias_t=logit_bias_t,
            mc_cfg=mc_cfg,
            run_cfg=run_cfg,
            global_step=global_step,
            total_opt_steps=total_opt_steps,
            loss_tail_fn=loss_tail_fn,
            hold_prior_t=hold_prior_t,
            hold_dur_targets_t=hold_dur_targets_t,
            roll_targets_t=roll_targets_t,
            aleatoric_batch=aleatoric_batch,
            aleatoric_opts=aleatoric_opts,
            use_beat_phase=use_beat_phase,
        )
        return total_loss, step0_loss

    if k4_mirror is not None:
        m_rdrop = int(rdrop_rng.integers(1, 4))
        prev_t2 = k4_mirror.tok_perms[m_rdrop][
            prev_t.clamp(0, constants.VOCAB_SIZE - 1)
        ]
        aux_t2 = k4_mirror.mirror_aux(aux_t, m_rdrop)
        step_aux_t2 = (
            aux_t2 if step_aux_t is aux_t else k4_mirror.mirror_aux(step_aux_t, m_rdrop)
        )
        targets_t2 = k4_mirror.mirror_targets(targets_t, m_rdrop)
        future_targets_t2 = (
            k4_mirror.mirror_targets(future_targets_t, m_rdrop)
            if future_targets_t is not None
            else None
        )
        teacher_probs_t2 = (
            teacher_probs_t[..., k4_mirror.cls_perms[m_rdrop]]
            if teacher_probs_t is not None
            else None
        )
        aleatoric_batch2 = (
            {
                **aleatoric_batch,
                "idx": k4_mirror.cls_perms[m_rdrop][
                    aleatoric_batch["idx"].to(torch.long)
                ].to(aleatoric_batch["idx"].dtype),
            }
            if aleatoric_batch is not None
            else None
        )
        hold_prior_t2 = (
            hold_prior_t[..., k4_mirror.panel_perms[m_rdrop]]
            if hold_prior_t is not None
            else None
        )
        roll_targets_t2 = (
            roll_targets_t[..., k4_mirror.panel_perms[m_rdrop]]
            if roll_targets_t is not None
            else None
        )
        cand_kw2 = k4_mirror.mirror_motif_cands(motif_cand_kwargs, m_rdrop)
        start_mask = (
            (
                prev_t[:, -int(targets_t.shape[1]) :] == constants.START_TOKEN_ID
                if targets_t.ndim == 2
                else prev_t[:, -1] == constants.START_TOKEN_ID
            )
            if is_ddcl
            else (prev_t == constants.START_TOKEN_ID)
        )
        kl_targets = torch.where(
            start_mask, torch.full_like(targets_t, -100), targets_t
        )
    else:
        m_rdrop = 0
        prev_t2 = prev_t
        aux_t2 = aux_t
        step_aux_t2 = step_aux_t
        targets_t2 = targets_t
        future_targets_t2 = future_targets_t
        teacher_probs_t2 = teacher_probs_t
        aleatoric_batch2 = aleatoric_batch
        hold_prior_t2 = hold_prior_t
        roll_targets_t2 = roll_targets_t
        cand_kw2 = motif_cand_kwargs
        kl_targets = targets_t

    cls_perm = k4_mirror.cls_perms[m_rdrop] if k4_mirror is not None else None
    if run_cfg.fuse_rdrop_batch:
        prev_cat = torch.cat([prev_t, prev_t2], dim=0)
        aux_cat = torch.cat([aux_t, aux_t2], dim=0)
        step_aux_cat = (
            aux_cat
            if (step_aux_t is aux_t and step_aux_t2 is aux_t2)
            else torch.cat([step_aux_t, step_aux_t2], dim=0)
        )
        targets_cat = torch.cat([targets_t, targets_t2], dim=0)
        future_targets_cat = (
            torch.cat([future_targets_t, future_targets_t2], dim=0)
            if (future_targets_t is not None and future_targets_t2 is not None)
            else None
        )
        valid_cat = (
            torch.cat([valid_t, valid_t], dim=0) if valid_t is not None else None
        )
        aud_cat = (
            aud_t
            if (is_itgpt and aud_t is not None)
            else (torch.cat([aud_t, aud_t], dim=0) if aud_t is not None else None)
        )
        teacher_cat = (
            torch.cat([teacher_probs_t, teacher_probs_t2], dim=0)
            if (teacher_probs_t is not None and teacher_probs_t2 is not None)
            else None
        )
        hold_prior_cat = (
            torch.cat([hold_prior_t, hold_prior_t2], dim=0)
            if (hold_prior_t is not None and hold_prior_t2 is not None)
            else None
        )
        ddcl_kw_cat = {k: torch.cat([v, v], dim=0) for k, v in ddcl_kwargs.items()}
        cand_kw_cat = {
            k: torch.cat([motif_cand_kwargs[k], cand_kw2[k]], dim=0)
            for k in motif_cand_kwargs
        }
        (
            logits_cat,
            fut_logits,
            h_weights,
            vq_loss_t,
            hold_dur_logits_cat,
            roll_logits_cat,
        ) = _forward_model_outputs(
            train_model,
            is_ddcl=is_ddcl,
            is_itgpt=is_itgpt,
            prev_t=prev_cat,
            aux_t=aux_cat,
            step_aux_t=step_aux_cat,
            targets_t=targets_cat,
            ddcl_kwargs=ddcl_kw_cat,
            valid_t=valid_cat,
            aud_t=aud_cat,
            motif_cand_kwargs=cand_kw_cat,
            mc_cfg=mc_cfg,
            run_cfg=run_cfg,
            global_step=global_step,
            total_opt_steps=total_opt_steps,
            rdrop_dedup_audio=is_itgpt,
        )
        hold_dur_targets_cat = (
            torch.cat([hold_dur_targets_t, hold_dur_targets_t], dim=0)
            if hold_dur_targets_t is not None
            else None
        )
        roll_targets_cat = (
            torch.cat([roll_targets_t, roll_targets_t2], dim=0)
            if (roll_targets_t is not None and roll_targets_t2 is not None)
            else None
        )
        extra_aleatoric_cat: dict[str, Any] = (
            {
                "aleatoric_batch": {
                    k: torch.cat([aleatoric_batch[k], aleatoric_batch2[k]], dim=0)
                    for k in ("idx", "prob", "jsd", "ent")
                },
                "aleatoric_opts": aleatoric_opts,
            }
            if (aleatoric_batch is not None and aleatoric_batch2 is not None)
            else {}
        )
        if (
            float(run_cfg.stream_entry_jump_weight) > 0.0
            or float(run_cfg.downbeat_jump_weight) > 0.0
        ):
            extra_aleatoric_cat["aux_t"] = _slice_aux_for_targets(
                aux_cat, targets_cat, is_ddcl=is_ddcl
            )
            extra_aleatoric_cat["stream_entry_jump_weight"] = float(
                run_cfg.stream_entry_jump_weight
            )
            extra_aleatoric_cat["downbeat_jump_weight"] = float(
                run_cfg.downbeat_jump_weight
            )
            extra_aleatoric_cat["use_beat_phase"] = bool(use_beat_phase)
        return fused_rdrop_tail_fn(
            logits_cat,
            targets_cat,
            kl_targets,
            cls_perm,
            rdrop_w,
            future_logits=fut_logits,
            future_targets_t=future_targets_cat if is_ddcl else None,
            horizon_weights=h_weights,
            vq_loss=vq_loss_t,
            label_smoothing=run_cfg.label_smoothing,
            polyloss_eps=float(run_cfg.polyloss_eps),
            logit_bias_t=logit_bias_t,
            panel_aux_w=float(run_cfg.panel_aux_loss_weight),
            note_kind_aux_w=float(run_cfg.note_kind_aux_loss_weight),
            note_kind_class_weights=run_cfg.note_kind_class_weights or None,
            kd_w=float(run_cfg.kd_kl_weight),
            teacher_probs_t=teacher_cat,
            kd_temperature=run_cfg.kd_temperature,
            hold_prior_t=hold_prior_cat,
            hold_legal_w=hold_legal_w,
            hold_end_active_w=hold_end_w,
            hold_end_pos_w=float(run_cfg.hold_end_pos_weight),
            hold_dur_logits=hold_dur_logits_cat,
            hold_dur_targets_t=hold_dur_targets_cat,
            hold_dur_w=float(run_cfg.hold_dur_loss_weight),
            roll_logits=roll_logits_cat,
            roll_targets_t=roll_targets_cat,
            roll_w=float(run_cfg.roll_loss_weight),
            roll_pos_w=float(run_cfg.roll_pos_weight),
            **extra_aleatoric_cat,
        )

    logits1, loss1, ce1 = forward_step_loss(
        train_model,
        is_ddcl=is_ddcl,
        is_itgpt=is_itgpt,
        prev_t=prev_t,
        aux_t=aux_t,
        step_aux_t=step_aux_t,
        targets_t=targets_t,
        ddcl_kwargs=ddcl_kwargs,
        valid_t=valid_t,
        aud_t=aud_t,
        teacher_probs_t=teacher_probs_t,
        motif_cand_kwargs=motif_cand_kwargs,
        future_targets_t=future_targets_t,
        logit_bias_t=logit_bias_t,
        mc_cfg=mc_cfg,
        run_cfg=run_cfg,
        global_step=global_step,
        total_opt_steps=total_opt_steps,
        loss_tail_fn=loss_tail_fn,
        hold_prior_t=hold_prior_t,
        hold_dur_targets_t=hold_dur_targets_t,
        roll_targets_t=roll_targets_t,
        aleatoric_batch=aleatoric_batch,
        aleatoric_opts=aleatoric_opts,
        use_beat_phase=use_beat_phase,
    )
    logits2_raw, loss2, ce2 = forward_step_loss(
        train_model,
        is_ddcl=is_ddcl,
        is_itgpt=is_itgpt,
        prev_t=prev_t2,
        aux_t=aux_t2,
        step_aux_t=step_aux_t2,
        targets_t=targets_t2,
        ddcl_kwargs=ddcl_kwargs,
        valid_t=valid_t,
        aud_t=aud_t,
        teacher_probs_t=teacher_probs_t2,
        motif_cand_kwargs=cand_kw2,
        future_targets_t=future_targets_t2,
        logit_bias_t=logit_bias_t,
        mc_cfg=mc_cfg,
        run_cfg=run_cfg,
        global_step=global_step,
        total_opt_steps=total_opt_steps,
        loss_tail_fn=loss_tail_fn,
        hold_prior_t=hold_prior_t2,
        hold_dur_targets_t=hold_dur_targets_t,
        roll_targets_t=roll_targets_t2,
        aleatoric_batch=aleatoric_batch2,
        aleatoric_opts=aleatoric_opts,
        use_beat_phase=use_beat_phase,
    )
    kl_term = rdrop_tail_fn(logits1, logits2_raw, kl_targets, cls_perm, rdrop_w)
    return 0.5 * (loss1 + loss2) + kl_term, 0.5 * (ce1 + ce2)


__all__ = [
    "K4BatchMirror",
    "compile_step_tail_fn",
    "compute_batch_losses",
    "compute_fused_rdrop_loss_tail",
    "compute_loss_tail",
    "compute_rdrop_tail",
    "eval_mode_context",
    "forward_step_loss",
    "resolve_train_valid_mask",
]
