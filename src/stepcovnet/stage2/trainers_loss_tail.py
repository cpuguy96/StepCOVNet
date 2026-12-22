"""Loss-tail computation and Klein-4 batch mirroring helpers for selection trainers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.core import hold_duration
from stepcovnet.stage2 import (
    aleatoric_kd,
    config,
    constants,
    hold_losses,
    losses,
    losses_jump_ctx,
)


def compile_step_tail_fn(
    fn: Callable[..., Any],
    target_device: torch.device,
    *,
    enable: bool,
) -> Callable[..., Any]:
    """Compile pure-tensor training tail helpers on native TPU with eager fallback."""
    if (
        not enable
        or runtime.is_xla_device(target_device)
        or not hasattr(torch, "compile")
    ):
        return fn
    if target_device.type == "tpu":
        try:
            return torch.compile(fn, backend="tpu")
        except Exception:  # noqa: BLE001
            return fn
    return fn


def _compute_aleatoric_loss_tail(
    logits: torch.Tensor,
    targets_t: torch.Tensor,
    aleatoric_batch: dict[str, torch.Tensor],
    aleatoric_opts: dict[str, Any] | None,
    *,
    logit_bias_t: torch.Tensor | None,
    future_logits: list[torch.Tensor] | None,
    future_targets_t: torch.Tensor | None,
    horizon_weights: list[float] | None,
    vq_loss: torch.Tensor | None,
    label_smoothing: float,
    polyloss_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sparse top-K + JSD aleatoric KD loss replacing step-0 CE."""
    opts = aleatoric_opts or {}
    cfg = opts.get("config") or aleatoric_kd.AleatoricKdConfig()
    eff_logits = logits + logit_bias_t if logit_bias_t is not None else logits
    has_teacher = aleatoric_batch["prob"].float().sum(dim=-1) > 0.0
    valid = targets_t != -100
    kd_mask = valid & has_teacher
    gt_only_mask = valid & (~has_teacher)
    kd_targets = torch.where(has_teacher, targets_t, torch.full_like(targets_t, -100))
    dense_p = aleatoric_kd.unpack_sparse_teacher_probs_torch(
        aleatoric_batch["idx"],
        aleatoric_batch["prob"],
        n_classes=int(eff_logits.shape[-1]),
        mirror_mode=None,
        fill_tail=True,
    )
    kd_out = aleatoric_kd.aleatoric_kd_loss(
        eff_logits,
        dense_p,
        kd_targets,
        jsd=aleatoric_batch["jsd"],
        teacher_entropy=aleatoric_batch["ent"],
        n_teachers=int(opts.get("n_teachers", 1)),
        jsd_scale=opts.get("jsd_scale"),
        entropy_scale=opts.get("entropy_scale"),
        config=cfg,
    )
    n_kd = kd_mask.float().sum()
    denom = valid.float().sum().clamp(min=1.0)
    lp_s = nn_func.log_softmax(eff_logits.float(), dim=-1)
    safe_t = torch.where(
        gt_only_mask, targets_t.to(torch.long), torch.zeros_like(targets_t)
    )
    lp_tgt = lp_s.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    ce_gt = (
        -lp_tgt
        if cfg.label_smoothing == 0.0
        else (1.0 - cfg.label_smoothing) * (-lp_tgt)
        - cfg.label_smoothing * lp_s.mean(dim=-1)
    )
    gt_only_step = ce_gt + cfg.polyloss_eps * (1.0 - lp_tgt.exp())
    gt_only_sum = (gt_only_step * gt_only_mask.float()).sum()
    t_loss = (kd_out["loss"] * n_kd + gt_only_sum) / denom
    s0_loss = (kd_out["gt_loss"] * n_kd + gt_only_sum) / denom
    if future_logits:
        fut_t_loss, _ = losses.compute_selection_loss(
            logits,
            targets_t,
            future_logits=future_logits,
            future_targets=future_targets_t,
            horizon_weights=horizon_weights,
            vq_loss=None,
            label_smoothing=label_smoothing,
            polyloss_eps=polyloss_eps,
            logit_bias=logit_bias_t,
        )
        # Subtract horizon-0 loss so step-0 GT CE is never double-counted.
        base_h0, _ = losses.compute_selection_loss(
            logits,
            targets_t,
            future_logits=None,
            future_targets=None,
            horizon_weights=[horizon_weights[0]] if horizon_weights else None,
            vq_loss=None,
            label_smoothing=label_smoothing,
            polyloss_eps=polyloss_eps,
            logit_bias=logit_bias_t,
        )
        t_loss = t_loss + (fut_t_loss - base_h0)
    if vq_loss is not None:
        t_loss = t_loss + vq_loss.float()
    return t_loss, s0_loss


def compute_loss_tail(
    logits: torch.Tensor,
    targets_t: torch.Tensor,
    *,
    future_logits: list[torch.Tensor] | None,
    future_targets_t: torch.Tensor | None,
    horizon_weights: list[float] | None,
    vq_loss: torch.Tensor | None,
    label_smoothing: float,
    polyloss_eps: float,
    logit_bias_t: torch.Tensor | None,
    panel_aux_w: float,
    note_kind_aux_w: float,
    note_kind_class_weights: tuple[float, ...] | None,
    kd_w: float,
    teacher_probs_t: torch.Tensor | None,
    kd_temperature: float,
    hold_prior_t: torch.Tensor | None = None,
    hold_legal_w: float = 0.0,
    hold_end_active_w: float = 0.0,
    hold_end_pos_w: float = 1.0,
    hold_dur_logits: torch.Tensor | None = None,
    hold_dur_targets_t: torch.Tensor | None = None,
    hold_dur_w: float = 0.0,
    roll_logits: torch.Tensor | None = None,
    roll_targets_t: torch.Tensor | None = None,
    roll_w: float = 0.0,
    roll_pos_w: float = 4.0,
    aleatoric_batch: dict[str, torch.Tensor] | None = None,
    aleatoric_opts: dict[str, Any] | None = None,
    aux_t: torch.Tensor | None = None,
    stream_entry_jump_weight: float = 0.0,
    downbeat_jump_weight: float = 0.0,
    use_beat_phase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scalar selection loss and step-0 CE from model logits."""
    aleatoric_active = aleatoric_batch is not None
    need_hold = hold_prior_t is not None and (
        hold_legal_w > 0.0 or hold_end_active_w > 0.0
    )
    need_jmp_ctx = aux_t is not None and (
        float(stream_entry_jump_weight) > 0.0 or float(downbeat_jump_weight) > 0.0
    )
    need_log_probs_aux = (
        panel_aux_w > 0.0 or note_kind_aux_w > 0.0 or need_hold or need_jmp_ctx
    )
    ls = float(label_smoothing)
    eps = float(polyloss_eps)
    log_probs: torch.Tensor | None = None
    if need_log_probs_aux:
        n_classes = int(logits.shape[-1])
        log_probs = nn_func.log_softmax(logits.float().reshape(-1, n_classes), dim=-1)

    if aleatoric_active:
        assert aleatoric_batch is not None
        t_loss, s0_loss = _compute_aleatoric_loss_tail(
            logits,
            targets_t,
            aleatoric_batch,
            aleatoric_opts,
            logit_bias_t=logit_bias_t,
            future_logits=future_logits,
            future_targets_t=future_targets_t,
            horizon_weights=horizon_weights,
            vq_loss=vq_loss,
            label_smoothing=label_smoothing,
            polyloss_eps=polyloss_eps,
        )
    elif (
        log_probs is not None
        and logit_bias_t is None
        and not future_logits
        and 0.0 <= ls < 1.0
        and eps >= 0.0
    ):
        step0_sup, s0_loss = losses.selection_step0_losses_from_log_probs(
            log_probs,
            targets_t,
            label_smoothing=ls,
            polyloss_eps=eps,
        )
        w0 = float(horizon_weights[0]) if horizon_weights else 1.0
        t_loss = step0_sup * w0
        if vq_loss is not None:
            t_loss = t_loss + vq_loss.float()
    else:
        t_loss, s0_loss = losses.compute_selection_loss(
            logits,
            targets_t,
            future_logits=future_logits,
            future_targets=future_targets_t,
            horizon_weights=horizon_weights,
            vq_loss=vq_loss,
            label_smoothing=label_smoothing,
            polyloss_eps=polyloss_eps,
            logit_bias=logit_bias_t,
        )

    if log_probs is not None:
        t_loss = hold_losses.add_panel_aux_and_hold_losses(
            t_loss,
            log_probs,
            targets_t,
            panel_aux_w=panel_aux_w,
            hold_prior_t=hold_prior_t,
            hold_legal_w=hold_legal_w,
            hold_end_active_w=hold_end_active_w,
            hold_end_pos_w=hold_end_pos_w,
        )
        if note_kind_aux_w > 0.0:
            t_loss = (
                t_loss
                + note_kind_aux_w
                * losses.selection_note_kind_marginal_ce_from_log_probs(
                    log_probs,
                    targets_t,
                    class_weights=note_kind_class_weights,
                )
            )
        if need_jmp_ctx and aux_t is not None:
            t_loss = t_loss + losses_jump_ctx.jump_context_bonus_ce_from_log_probs(
                log_probs,
                targets_t,
                aux_t,
                stream_entry_jump_weight=float(stream_entry_jump_weight),
                downbeat_jump_weight=float(downbeat_jump_weight),
                use_beat_phase=use_beat_phase,
            )
    if (not aleatoric_active) and kd_w > 0.0 and teacher_probs_t is not None:
        if log_probs is not None and float(kd_temperature) == 1.0:
            kd_term = losses.selection_kd_kl_from_log_probs(
                log_probs, teacher_probs_t, targets_t
            )
        else:
            kd_term = losses.selection_kd_kl(
                logits,
                teacher_probs_t,
                targets_t,
                temperature=kd_temperature,
            )
        t_loss = t_loss + kd_w * kd_term
    if (
        float(hold_dur_w) > 0.0
        and hold_dur_logits is not None
        and hold_dur_targets_t is not None
    ):
        t_loss = t_loss + float(hold_dur_w) * hold_duration.hold_duration_ce_loss(
            hold_dur_logits, hold_dur_targets_t
        )
    if float(roll_w) > 0.0 and roll_logits is not None and roll_targets_t is not None:
        t_loss = t_loss + float(roll_w) * hold_losses.selection_roll_bce_loss(
            roll_logits, targets_t, roll_targets_t, pos_weight=float(roll_pos_w)
        )
    return t_loss, s0_loss


def compute_rdrop_tail(
    logits1: torch.Tensor,
    logits2_raw: torch.Tensor,
    kl_targets: torch.Tensor,
    cls_perm: torch.Tensor | None,
    rdrop_w: float,
) -> torch.Tensor:
    """Compute optionally un-mirrored K4-RDrop KL penalty."""
    logits2 = logits2_raw[..., cls_perm] if cls_perm is not None else logits2_raw
    return rdrop_w * losses.selection_rdrop_kl(logits1, logits2, kl_targets)


def compute_fused_rdrop_loss_tail(
    logits_cat: torch.Tensor,
    targets_cat: torch.Tensor,
    kl_targets: torch.Tensor,
    cls_perm: torch.Tensor | None,
    rdrop_w: float,
    *,
    future_logits: list[torch.Tensor] | None,
    future_targets_t: torch.Tensor | None,
    horizon_weights: list[float] | None,
    vq_loss: torch.Tensor | None,
    label_smoothing: float,
    polyloss_eps: float,
    logit_bias_t: torch.Tensor | None,
    panel_aux_w: float,
    note_kind_aux_w: float,
    note_kind_class_weights: tuple[float, ...] | None,
    kd_w: float,
    teacher_probs_t: torch.Tensor | None,
    kd_temperature: float,
    hold_prior_t: torch.Tensor | None = None,
    hold_legal_w: float = 0.0,
    hold_end_active_w: float = 0.0,
    hold_end_pos_w: float = 1.0,
    hold_dur_logits: torch.Tensor | None = None,
    hold_dur_targets_t: torch.Tensor | None = None,
    hold_dur_w: float = 0.0,
    roll_logits: torch.Tensor | None = None,
    roll_targets_t: torch.Tensor | None = None,
    roll_w: float = 0.0,
    roll_pos_w: float = 4.0,
    aleatoric_batch: dict[str, torch.Tensor] | None = None,
    aleatoric_opts: dict[str, Any] | None = None,
    aux_t: torch.Tensor | None = None,
    stream_entry_jump_weight: float = 0.0,
    downbeat_jump_weight: float = 0.0,
    use_beat_phase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fused R-Drop selection loss + KL penalty sharing one ``log_softmax``."""
    b_sz = int(kl_targets.shape[0])
    ls = float(label_smoothing)
    eps = float(polyloss_eps)
    need_jmp_ctx = aux_t is not None and (
        float(stream_entry_jump_weight) > 0.0 or float(downbeat_jump_weight) > 0.0
    )
    if (
        aleatoric_batch is None
        and 0.0 <= ls < 1.0
        and eps >= 0.0
        and logit_bias_t is None
        and not future_logits
    ):
        n_classes = int(logits_cat.shape[-1])
        flat_logits = logits_cat.float().reshape(-1, n_classes)
        log_probs = nn_func.log_softmax(flat_logits, dim=-1)
        step0_sup, s0_loss = losses.selection_step0_losses_from_log_probs(
            log_probs,
            targets_cat,
            label_smoothing=ls,
            polyloss_eps=eps,
        )
        w0 = float(horizon_weights[0]) if horizon_weights else 1.0
        t_loss = step0_sup * w0
        if vq_loss is not None:
            t_loss = t_loss + vq_loss.float()
        t_loss = hold_losses.add_panel_aux_and_hold_losses(
            t_loss,
            log_probs,
            targets_cat,
            panel_aux_w=panel_aux_w,
            hold_prior_t=hold_prior_t,
            hold_legal_w=hold_legal_w,
            hold_end_active_w=hold_end_active_w,
            hold_end_pos_w=hold_end_pos_w,
        )
        if note_kind_aux_w > 0.0:
            t_loss = (
                t_loss
                + note_kind_aux_w
                * losses.selection_note_kind_marginal_ce_from_log_probs(
                    log_probs,
                    targets_cat,
                    class_weights=note_kind_class_weights,
                )
            )
        if need_jmp_ctx and aux_t is not None:
            t_loss = t_loss + losses_jump_ctx.jump_context_bonus_ce_from_log_probs(
                log_probs,
                targets_cat,
                aux_t,
                stream_entry_jump_weight=float(stream_entry_jump_weight),
                downbeat_jump_weight=float(downbeat_jump_weight),
                use_beat_phase=use_beat_phase,
            )
        if kd_w > 0.0 and teacher_probs_t is not None:
            if float(kd_temperature) == 1.0:
                kd_term = losses.selection_kd_kl_from_log_probs(
                    log_probs, teacher_probs_t, targets_cat
                )
            else:
                kd_term = losses.selection_kd_kl(
                    logits_cat,
                    teacher_probs_t,
                    targets_cat,
                    temperature=kd_temperature,
                )
            t_loss = t_loss + kd_w * kd_term
        lp_2b = log_probs.reshape(2 * b_sz, -1, n_classes)
        lp1 = lp_2b[:b_sz]
        lp2_raw = lp_2b[b_sz:]
        lp2 = lp2_raw[..., cls_perm] if cls_perm is not None else lp2_raw
        kl_term = float(rdrop_w) * losses.selection_rdrop_kl_from_log_probs(
            lp1, lp2, kl_targets
        )
        if (
            float(hold_dur_w) > 0.0
            and hold_dur_logits is not None
            and hold_dur_targets_t is not None
        ):
            t_loss = t_loss + float(hold_dur_w) * hold_duration.hold_duration_ce_loss(
                hold_dur_logits, hold_dur_targets_t
            )
        if (
            float(roll_w) > 0.0
            and roll_logits is not None
            and roll_targets_t is not None
        ):
            t_loss = t_loss + float(roll_w) * hold_losses.selection_roll_bce_loss(
                roll_logits,
                targets_cat,
                roll_targets_t,
                pos_weight=float(roll_pos_w),
            )
        return t_loss + kl_term, s0_loss

    t_loss, s0_loss = compute_loss_tail(
        logits_cat,
        targets_cat,
        future_logits=future_logits,
        future_targets_t=future_targets_t,
        horizon_weights=horizon_weights,
        vq_loss=vq_loss,
        label_smoothing=label_smoothing,
        polyloss_eps=polyloss_eps,
        logit_bias_t=logit_bias_t,
        panel_aux_w=panel_aux_w,
        note_kind_aux_w=note_kind_aux_w,
        note_kind_class_weights=note_kind_class_weights,
        kd_w=kd_w,
        teacher_probs_t=teacher_probs_t,
        kd_temperature=kd_temperature,
        hold_prior_t=hold_prior_t,
        hold_legal_w=hold_legal_w,
        hold_end_active_w=hold_end_active_w,
        hold_end_pos_w=hold_end_pos_w,
        hold_dur_logits=hold_dur_logits,
        hold_dur_targets_t=hold_dur_targets_t,
        hold_dur_w=hold_dur_w,
        roll_logits=roll_logits,
        roll_targets_t=roll_targets_t,
        roll_w=roll_w,
        roll_pos_w=roll_pos_w,
        aleatoric_batch=aleatoric_batch,
        aleatoric_opts=aleatoric_opts,
        aux_t=aux_t,
        stream_entry_jump_weight=stream_entry_jump_weight,
        downbeat_jump_weight=downbeat_jump_weight,
        use_beat_phase=use_beat_phase,
    )
    kl_term = compute_rdrop_tail(
        logits_cat[:b_sz], logits_cat[b_sz:], kl_targets, cls_perm, rdrop_w
    )
    return t_loss + kl_term, s0_loss


class K4BatchMirror:
    """Device-cached Klein-4 mirror helper for K4-equivariant R-Drop."""

    def __init__(
        self,
        ds_cfg: config.SelectionDatasetConfig,
        device: torch.device,
    ) -> None:
        self.hold_sl = ds_cfg.hold_state_slice
        self.rec_sl = ds_cfg.panel_recency_slice
        self.motif_sl = ds_cfg.motif_slice
        self.fs_sl = ds_cfg.foot_stance_slice
        self.tok_perms: dict[int, torch.Tensor] = {}
        self.cls_perms: dict[int, torch.Tensor] = {}
        self.panel_perms: dict[int, torch.Tensor] = {}
        self.bag16_perms: dict[int, torch.Tensor] = {}
        self.k4_target_perms: dict[int, torch.Tensor] = {}

        for m in (1, 2, 3):
            cls_tbl = constants.MIRROR_TABLES[m]
            self.cls_perms[m] = torch.tensor(cls_tbl, dtype=torch.long, device=device)
            self.tok_perms[m] = torch.tensor(
                [*cls_tbl, constants.START_TOKEN_ID, constants.BLANK_TOKEN_ID],
                dtype=torch.long,
                device=device,
            )
            p_perm = constants.MIRROR_PANEL_PERMS[m]
            self.panel_perms[m] = torch.tensor(p_perm, dtype=torch.long, device=device)
            self.bag16_perms[m] = torch.tensor(
                [p * constants.N_PANEL_STATES + s for p in p_perm for s in range(4)],
                dtype=torch.long,
                device=device,
            )
            self.k4_target_perms[m] = torch.tensor(
                [k ^ m for k in range(4)], dtype=torch.long, device=device
            )

    def mirror_aux(self, aux_t: torch.Tensor, mode: int) -> torch.Tensor:
        """Apply Klein-4 mirror ``mode`` to ``(..., aux_dim)`` tensor on device."""
        out = aux_t.clone()
        p_perm = self.panel_perms[mode]
        b_perm = self.bag16_perms[mode]
        if self.hold_sl is not None:
            lo, hi = self.hold_sl
            out[..., lo:hi] = aux_t[..., lo:hi][..., p_perm]
        if self.rec_sl is not None:
            lo, hi = self.rec_sl
            out[..., lo:hi] = aux_t[..., lo:hi][..., p_perm]
        if self.motif_sl is not None:
            lo, hi = self.motif_sl
            out[..., lo + 3 : lo + 19] = aux_t[..., lo + 3 : lo + 19][..., b_perm]
            out[..., lo + 19 : lo + 35] = aux_t[..., lo + 19 : lo + 35][..., b_perm]
            if (hi - lo) >= constants.MOTIF_V2_FEATURE_DIM:
                out[..., lo + 48 : lo + 64] = aux_t[..., lo + 48 : lo + 64][..., b_perm]
                out[..., lo + 64 : lo + 80] = aux_t[..., lo + 64 : lo + 80][..., b_perm]
        if self.fs_sl is not None:
            lo, _ = self.fs_sl
            l_pan = aux_t[..., lo + 3 : lo + 7][..., p_perm]
            r_pan = aux_t[..., lo + 7 : lo + 11][..., p_perm]
            if mode in (1, 3):
                out[..., lo] = aux_t[..., lo + 1]
                out[..., lo + 1] = aux_t[..., lo]
                out[..., lo + 3 : lo + 7] = r_pan
                out[..., lo + 7 : lo + 11] = l_pan
            else:
                out[..., lo + 3 : lo + 7] = l_pan
                out[..., lo + 7 : lo + 11] = r_pan
        return out

    def mirror_motif_cands(
        self, cand_kw: dict[str, torch.Tensor], mode: int
    ) -> dict[str, torch.Tensor]:
        """Apply Klein-4 mirror ``mode`` to Motif v3 candidate keyword tensors."""
        if not cand_kw:
            return {}
        out: dict[str, torch.Tensor] = dict(cand_kw)
        if "motif_cand_feats" in cand_kw:
            cf = cand_kw["motif_cand_feats"].clone()
            b_perm = self.bag16_perms[mode]
            cf[..., 22:38] = cand_kw["motif_cand_feats"][..., 22:38][..., b_perm]
            cf[..., 39:55] = cand_kw["motif_cand_feats"][..., 39:55][..., b_perm]
            out["motif_cand_feats"] = cf
        if "motif_cand_targets" in cand_kw:
            out["motif_cand_targets"] = cand_kw["motif_cand_targets"][
                ..., self.k4_target_perms[mode]
            ]
        return out

    def mirror_targets(self, targets_t: torch.Tensor, mode: int) -> torch.Tensor:
        """Apply Klein-4 mirror ``mode`` to target indices, preserving ``-100`` pad."""
        cls_perm = self.cls_perms[mode]
        return torch.where(
            targets_t >= 0,
            cls_perm[targets_t.clamp(min=0, max=constants.N_ARROW_CLASSES - 1)],
            targets_t,
        )

    def unmirror_logits(self, logits: torch.Tensor, mode: int) -> torch.Tensor:
        """Map mirrored 256-class logits back to canonical orientation."""
        return logits[..., self.cls_perms[mode]]


__all__ = [
    "K4BatchMirror",
    "compile_step_tail_fn",
    "compute_fused_rdrop_loss_tail",
    "compute_loss_tail",
    "compute_rdrop_tail",
]
