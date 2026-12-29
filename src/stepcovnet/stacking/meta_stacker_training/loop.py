"""Single-fold training loop for CausalEnsembleMetaStacker."""

from __future__ import annotations

import collections.abc
import math
from typing import Any

import numpy as np
import torch
from torch.nn import functional as fn

from stepcovnet.stacking import meta_stacker
from stepcovnet.stacking.meta_stacker_training import batches, jitter, losses, rollout
from stepcovnet.stage2 import constants

__all__ = ["train_meta_stacker_fold"]


def train_meta_stacker_fold(
    train_items: collections.abc.Sequence[dict[str, Any]],
    val_items: collections.abc.Sequence[dict[str, Any]],
    *,
    n_models: int,
    top_k: int,
    seq_dim: int,
    model_families: collections.abc.Sequence[str],
    model_backbones: collections.abc.Sequence[str],
    use_kind_calibration_features: bool,
    stage1_aux_mode: str = "none",
    weights: collections.abc.Sequence[float],
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_charts: int,
    seed: int,
    device: torch.device,
    loss_cfg: losses.MetaStackerLossConfig | None = None,
    rollout_ss_prob: float = 0.0,
    rollout_chart_frac: float = 0.25,
    rollout_stochastic: bool = False,
    stage1_jitter_cfg: losses.Stage1JitterConfig | None = None,
    early_stopping_patience: int = 0,
    early_stopping_min_delta: float = 5e-4,
    early_stopping_min_epochs: int = 0,
) -> tuple[
    list[np.ndarray], list[list[np.ndarray]], meta_stacker.CausalEnsembleMetaStacker
]:
    """Train one meta-stacker fold with optional Stage-1 jittered rollout and DPO.

    Args:
        train_items: Pre-extracted training chart dictionaries.
        val_items: Pre-extracted validation chart dictionaries.
        n_models: Number of Stage-2 ensemble members.
        top_k: Candidate slate size ``K``.
        seq_dim: Hidden dimension of the causal GRU.
        model_families: Ensemble model family names.
        model_backbones: Ensemble audio backbone tags.
        use_kind_calibration_features: Whether note-kind calibration features
            are active.
        weights: Normalized base ensemble weights.
        epochs: Number of training epochs.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        dropout: Dropout rate.
        batch_charts: Target mini-batch size in charts.
        seed: Deterministic random seed for model init, jitter, and rollout.
        device: PyTorch compute device.
        loss_cfg: Optional :class:`losses.MetaStackerLossConfig`.
        rollout_ss_prob: Target scheduled-sampling probability at final epoch.
        rollout_chart_frac: Fraction of training charts augmented per epoch when
            rollout or Stage-1 jitter is active.
        rollout_stochastic: Sample rollout actions stochastically vs argmax.
        stage1_jitter_cfg: Optional :class:`losses.Stage1JitterConfig` for opt-in
            Stage-1 timing jitter and onset drop/insertion augmentation.
        early_stopping_patience: Stop after this many consecutive epochs without
            validation NLL improvement exceeding ``early_stopping_min_delta``
            (``0`` disables early stopping).
        early_stopping_min_delta: Minimum validation NLL drop required to reset
            early-stopping patience.
        early_stopping_min_epochs: Minimum completed epochs before early
            stopping may trigger.

    Returns:
        Tuple ``(final_val_logits, val_logits_by_epoch, trained_model)``.

    Raises:
        ValueError: If ``early_stopping_patience`` or
            ``early_stopping_min_epochs`` is negative, or
            ``early_stopping_min_delta`` is negative/non-finite.
    """
    es_patience = int(early_stopping_patience)
    if es_patience < 0:
        raise ValueError(
            f"early_stopping_patience must be >= 0, got {early_stopping_patience!r}"
        )
    es_min_delta = float(early_stopping_min_delta)
    if not math.isfinite(es_min_delta) or es_min_delta < 0.0:
        raise ValueError(
            "early_stopping_min_delta must be finite and >= 0.0, "
            f"got {early_stopping_min_delta!r}"
        )
    es_min_epochs = int(early_stopping_min_epochs)
    if es_min_epochs < 0:
        raise ValueError(
            f"early_stopping_min_epochs must be >= 0, got {early_stopping_min_epochs!r}"
        )
    eff_loss_cfg = loss_cfg if loss_cfg is not None else losses.MetaStackerLossConfig()
    jitter_active = stage1_jitter_cfg is not None and stage1_jitter_cfg.is_active
    cand_tr = np.concatenate([it["cand_xf"] for it in train_items], axis=0)
    step_tr = np.concatenate([it["step_xf"] for it in train_items], axis=0)
    mu_xf = cand_tr.mean(axis=(0, 1)).astype(np.float32)
    sd_xf = np.maximum(cand_tr.std(axis=(0, 1)), 1e-5).astype(np.float32)
    mu_sc = step_tr.mean(axis=0).astype(np.float32)
    sd_sc = np.maximum(step_tr.std(axis=0), 1e-5).astype(np.float32)
    f_cand = int(cand_tr.shape[-1])
    f_step = int(step_tr.shape[-1])
    eff_bs = max(1, min(int(batch_charts), max(1, len(train_items) // 4)))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=n_models,
            top_k=top_k,
            seq_dim=seq_dim,
            model_families=model_families,
            model_backbones=model_backbones,
            use_kind_calibration_features=use_kind_calibration_features,
            stage1_aux_mode=stage1_aux_mode,
            weights=weights,
            dropout=dropout,
        ).to(device)
        mdl.set_normalization(mu_xf, sd_xf, mu_sc, sd_sc)

        opt = torch.optim.AdamW(
            mdl.parameters(), lr=float(lr), weight_decay=float(weight_decay)
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.1
        )

        train_gpu_items = [
            batches.item_to_device_tensors(it, device=device) for it in train_items
        ]
        need_rollout_ever = jitter_active or float(rollout_ss_prob) > 0.0
        cached_top_w = (
            [rollout._top_w_from_base_lp_topk(it["base_lp_topk"]) for it in train_items]
            if need_rollout_ever
            else []
        )
        tf_prebuilt = batches.pack_gpu_batches(
            train_gpu_items,
            top_k=top_k,
            f_cand=f_cand,
            f_step=f_step,
            eff_bs=eff_bs,
            device=device,
        )
        val_batches = batches.pack_val_batches(
            val_items,
            top_k=top_k,
            f_cand=f_cand,
            f_step=f_step,
            device=device,
        )

        val_logits_by_epoch: list[list[np.ndarray]] = []
        best_val_nll = float("inf")
        best_ep_1idx = 0
        best_state_dict: dict[str, torch.Tensor] | None = None
        es_best_nll = float("inf")
        es_bad_epochs = 0
        rng = np.random.default_rng(int(seed))
        for ep_i in range(int(epochs)):
            use_rollout_ss = float(rollout_ss_prob) > 0.0 and ep_i >= 1
            if jitter_active or use_rollout_ss:
                cur_ss = (
                    float(rollout_ss_prob) * (float(ep_i) / float(max(1, epochs - 1)))
                    if use_rollout_ss
                    else 0.0
                )
                n_roll = max(
                    1, int(round(len(train_items) * float(rollout_chart_frac)))
                )
                roll_indices = {
                    int(idx)
                    for idx in rng.choice(
                        len(train_items),
                        size=min(n_roll, len(train_items)),
                        replace=False,
                    )
                }

                ep_gpu_items: list[dict[str, torch.Tensor] | None] = list(
                    train_gpu_items
                )
                roll_specs: list[rollout._RolloutChartSpec] = []
                roll_target_indices: list[int] = []
                for idx_it in sorted(roll_indices):
                    it = train_items[idx_it]
                    (
                        eff_logits,
                        eff_chart,
                        has_struct,
                        keep_idx,
                        ins_out_idx,
                        jittered_dt,
                    ) = jitter.apply_stage1_chart_jitter_with_map(
                        it["per_model_logits"],
                        it["chart"],
                        jitter_cfg=stage1_jitter_cfg,
                        rng=rng,
                    )
                    n_steps = int(eff_chart.n_steps)
                    gt_codes = np.asarray(eff_chart.arrow_codes, dtype=np.int64)
                    traj_w = losses.compute_trajectory_step_weights(
                        gt_codes, hold_span_bonus=float(eff_loss_cfg.hold_span_bonus)
                    )
                    has_invalid_gt = bool(
                        np.any((gt_codes < 0) | (gt_codes >= constants.N_ARROW_CLASSES))
                    )
                    static = rollout._build_static_from_cached_item(
                        it,
                        cached_top_w[idx_it],
                        eff_logits,
                        eff_chart,
                        model=mdl,
                        keep_idx=keep_idx,
                        ins_out_idx=ins_out_idx,
                        jittered_dt=jittered_dt,
                    )
                    if n_steps == 0 or (
                        cur_ss <= 0.0 and not has_struct and not has_invalid_gt
                    ):
                        if not jittered_dt and not has_struct:
                            continue
                        refreshed = rollout._refresh_gt_dynamic_features(
                            static,
                            eff_chart,
                            gt_codes,
                            traj_w,
                            n_models=n_models,
                            use_kind_calibration_features=use_kind_calibration_features,
                            stage1_aux_mode=mdl.stage1_aux_mode,
                        )
                        ep_gpu_items[idx_it] = batches.item_to_device_tensors(
                            refreshed, device=device
                        )
                    else:
                        use_pred_mask = (
                            rng.random(n_steps) < cur_ss
                            if cur_ss > 0.0
                            else np.zeros((n_steps,), dtype=bool)
                        )
                        roll_specs.append(
                            rollout._RolloutChartSpec(
                                static=static,
                                chart=eff_chart,
                                gt_codes=gt_codes,
                                traj_w=traj_w,
                                use_pred_mask=use_pred_mask,
                            )
                        )
                        roll_target_indices.append(idx_it)

                if roll_specs:
                    rolled_gpu = rollout.run_batched_rollout(
                        mdl,
                        roll_specs,
                        sample_stochastic=bool(rollout_stochastic),
                        rng=rng,
                        return_cpu=False,
                    )
                    for idx_it, rolled_dict in zip(
                        roll_target_indices, rolled_gpu, strict=True
                    ):
                        ep_gpu_items[idx_it] = rolled_dict

                prebuilt = batches.pack_gpu_batches(
                    [
                        it
                        for it in ep_gpu_items
                        if it is not None and int(it["targets"].shape[0]) > 0
                    ],
                    top_k=top_k,
                    f_cand=f_cand,
                    f_step=f_step,
                    eff_bs=eff_bs,
                    device=device,
                )
            else:
                prebuilt = tf_prebuilt

            mdl.train()
            for b_idx in rng.permutation(len(prebuilt)):
                t_bk, t_c, t_s, t_v, t_bf, t_ti, t_y, t_tw = prebuilt[int(b_idx)]
                opt.zero_grad(set_to_none=True)
                delta_z = mdl(t_bk, t_c, t_s, cand_valid_mask=t_v)
                full_logits = mdl.apply_full_logits(t_bf, t_ti, delta_z)
                loss = losses.compute_meta_stacker_loss(
                    full_logits,
                    t_bf,
                    t_y,
                    loss_cfg=eff_loss_cfg,
                    traj_weights=t_tw,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            sched.step()

            if val_batches:
                mdl.eval()
                ep_val: list[np.ndarray] = [
                    np.empty((0, constants.N_ARROW_CLASSES), dtype=np.float32)
                    for _ in range(len(val_items))
                ]
                with torch.no_grad():
                    for b_bk, b_c, b_s, b_v, b_bf, b_ti, meta in val_batches:
                        delta_z = mdl(b_bk, b_c, b_s, cand_valid_mask=b_v)
                        full_l = mdl.apply_full_logits(b_bf, b_ti, delta_z)
                        full_np = full_l.detach().cpu().numpy().astype(np.float32)
                        for r_i, (orig_idx, ln) in enumerate(meta):
                            ep_val[orig_idx] = full_np[r_i, :ln].copy()
                val_logits_by_epoch.append(ep_val)
                if es_patience > 0:
                    ce_sum = 0.0
                    n_tok = 0
                    for v_idx, v_it in enumerate(val_items):
                        tgt = np.asarray(v_it["targets"], dtype=np.int64)
                        pred = ep_val[v_idx]
                        if tgt.shape[0] == 0:
                            continue
                        ce_sum += float(
                            fn.cross_entropy(
                                torch.from_numpy(pred),
                                torch.from_numpy(tgt),
                                ignore_index=-100,
                                reduction="sum",
                            ).item()
                        )
                        n_tok += int(np.sum(tgt >= 0))
                    val_nll = ce_sum / max(n_tok, 1)
                    if val_nll < best_val_nll:
                        best_val_nll = val_nll
                        best_ep_1idx = ep_i + 1
                        best_state_dict = {
                            k: v.detach().cpu().clone()
                            for k, v in mdl.state_dict().items()
                        }
                    if val_nll < es_best_nll - es_min_delta:
                        es_best_nll = val_nll
                        es_bad_epochs = 0
                    else:
                        es_bad_epochs += 1
                        if (ep_i + 1) >= es_min_epochs and es_bad_epochs >= es_patience:
                            print(
                                f"[early-stop] fold stopping at ep {ep_i + 1}/{epochs} "
                                f"(patience={es_patience} min_delta={es_min_delta:g}) "
                                f"best_ep={best_ep_1idx} best_val_nll={best_val_nll:.6f}",
                                flush=True,
                            )
                            break

    if es_patience > 0 and best_state_dict is not None:
        mdl.load_state_dict(best_state_dict)
        final_val = val_logits_by_epoch[best_ep_1idx - 1]
    else:
        final_val = val_logits_by_epoch[-1] if val_logits_by_epoch else []
    mdl.eval()
    return final_val, val_logits_by_epoch, mdl
