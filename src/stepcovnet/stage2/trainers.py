"""PyTorch training loop for Stage-2 step selection (DDC, DDCL, ITGPT)."""

from __future__ import annotations

import dataclasses
import gc
import math
import pathlib
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    losses,
    losses_jump_ctx,
    models,
    scheduled_sampling,
)
from stepcovnet.stage2.datasets import aux_disk_cache
from stepcovnet.stage2.datasets import chart as chart_mod
from stepcovnet.stage2.trainers_eval import (
    EpochEvalState,
    run_epoch_validation_and_checkpoints,
)
from stepcovnet.stage2.trainers_setup import (
    build_adamw_optimizer,
    build_aleatoric_kd_config,
    configure_cuda_cpp_wrapper_for_compile,
    cosine_lr,
    iter_prefetched_batches,
    load_init_weights,
    load_validated_phase3_bundle,
    load_validated_teacher_bundle,
    prewarm_deltanet_fla_for_compile,
    resolve_steps_per_epoch,
    restore_inductor_cpp_wrapper,
    save_final_checkpoints_and_summary,
    save_resume_checkpoint,
    should_tpu_sync_step,
)
from stepcovnet.stage2.trainers_step import (
    K4BatchMirror,
    compile_step_tail_fn,
    compute_batch_losses,
    compute_fused_rdrop_loss_tail,
    compute_loss_tail,
    compute_rdrop_tail,
    forward_step_loss,
    resolve_train_valid_mask,
)

# Non-__all__ compatibility aliases preserved for legacy internal imports/patches.
_iter_prefetched_batches = iter_prefetched_batches
_resolve_steps_per_epoch = resolve_steps_per_epoch
_cosine_lr = cosine_lr
_load_init_weights = load_init_weights
_build_adamw_optimizer = build_adamw_optimizer
_should_tpu_sync_step = should_tpu_sync_step
_compile_step_tail_fn = compile_step_tail_fn
_compute_loss_tail_impl = compute_loss_tail
_compute_rdrop_tail_impl = compute_rdrop_tail
_K4BatchMirror = K4BatchMirror
_forward_step_loss = forward_step_loss
_resolve_train_valid_mask = resolve_train_valid_mask


_POST_EP1_REWARM_DATA_FRAC = 0.15
_POST_EP1_REWARM_MIN_TOTAL_S = 5.0


def _maybe_rewarm_post_ep1_mmap(
    epoch: int,
    data_s: float,
    gpu_s: float,
    *,
    total_epochs: int,
    stopped_early: bool = False,
) -> None:
    """Trigger one-shot mmap page-cache rewarm after a data-stalled Epoch 1.

    Args:
        epoch: Zero-based completed epoch index.
        data_s: Cumulative CPU data-wait time in seconds for the epoch.
        gpu_s: Cumulative accelerator step time in seconds for the epoch.
        total_epochs: Total configured training epochs.
        stopped_early: Whether early stopping ended training on this epoch.
    """
    if (epoch + 1) != 1 or total_epochs <= 1 or stopped_early:
        return
    if (
        not (math.isfinite(data_s) and math.isfinite(gpu_s))
        or data_s < 0.0
        or gpu_s < 0.0
    ):
        return
    total_s = data_s + gpu_s
    if (
        total_s < _POST_EP1_REWARM_MIN_TOTAL_S
        or (data_s / total_s) <= _POST_EP1_REWARM_DATA_FRAC
    ):
        return
    rewarmed = aux_disk_cache.rewarm_active_pooled_mmap_if_needed(
        min_headroom_bytes=aux_disk_cache.POOLED_MMAP_POST_EP1_REWARM_HEADROOM_BYTES,
    )
    if rewarmed:
        names = ", ".join(p.name for p in rewarmed)
        print(
            f"[selection_aux] post-ep1 mmap page-cache rewarm started ({names})",
            flush=True,
        )


def _report_precompute_aux_only(
    train_charts: list[chart_mod.SelectionChart],
    val_charts: list[chart_mod.SelectionChart],
    ds_cfg: config.SelectionDatasetConfig,
    *,
    include_motif_v3: bool,
    motif_v3_k: int,
) -> dict[str, Any]:
    """Print and return cache paths created for ``--precompute_aux_only``."""
    cache_dir = aux_disk_cache.resolve_cache_dir()
    if cache_dir is None:
        print(
            "[precompute_aux_only] cache_dir=disabled "
            "(STEPCOVNET_AUX_CACHE_DIR disabled or unwritable)",
            flush=True,
        )
    else:
        print(f"[precompute_aux_only] cache_dir={cache_dir}", flush=True)
    summary: dict[str, Any] = {
        "precompute_aux_only": True,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
    }
    for split_name, s_charts, s_cfg in (
        ("train", train_charts, ds_cfg),
        ("val", val_charts, dataclasses.replace(ds_cfg, mirror_augment=False)),
    ):
        if not s_charts:
            continue
        eff_k = (
            motif_v3_k
            if (include_motif_v3 and s_cfg.use_motif_input)
            else s_cfg.active_motif_top_k
        )
        s_key = (
            aux_disk_cache.build_cache_key(s_charts, s_cfg, motif_k=eff_k)
            if cache_dir is not None
            else None
        )
        if cache_dir is None:
            print(
                f"[precompute_aux_only] split={split_name} charts={len(s_charts)} "
                "status=disabled",
                flush=True,
            )
            summary[split_name] = {
                "charts": len(s_charts),
                "cache_key": None,
                "core_path": None,
                "pooled_path": None,
            }
            continue
        if s_key is None:
            print(
                f"[precompute_aux_only] split={split_name} charts={len(s_charts)} "
                "key=none status=offline_or_uncacheable",
                flush=True,
            )
            summary[split_name] = {
                "charts": len(s_charts),
                "cache_key": None,
                "core_path": None,
                "pooled_path": None,
            }
            continue
        core_path = cache_dir / f"{s_key}.core.npz"
        pooled_path = cache_dir / f"{s_key}.pooled.npy"
        core_ok = core_path.is_file()
        pooled_ok = pooled_path.is_file()
        print(
            f"[precompute_aux_only] split={split_name} charts={len(s_charts)} "
            f"key={s_key} "
            f"core={core_path if core_ok else 'missing'} "
            f"pooled={pooled_path if pooled_ok else 'missing'}",
            flush=True,
        )
        summary[split_name] = {
            "charts": len(s_charts),
            "cache_key": s_key,
            "core_path": str(core_path) if core_ok else None,
            "pooled_path": str(pooled_path) if pooled_ok else None,
        }
    return summary


def train_selection(
    experiment: config.SelectionExperimentConfig,
    *,
    device: str | torch.device | None = None,
    precision: str | None = None,
    compile_model: bool = False,
    precompute_aux_only: bool = False,
) -> dict[str, Any]:
    """Train a Stage-2 step selection model and save checkpoints + val metrics.

    Args:
        experiment: Full selection experiment configuration.
        device: Target device (``"auto"``, ``"cuda"``, ``"cpu"``, ...).
        precision: Optional precision override (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        compile_model: Enable ``torch.compile`` on the training model.
        precompute_aux_only: Load datasets, precompute/cache aux + pooled
            features for train & val, print cache paths, and exit without
            building a model or training.

    Returns:
        Summary dictionary with best validation metrics and checkpoint paths,
        or cache paths when ``precompute_aux_only=True``.
    """
    run_cfg = experiment.run
    ds_cfg = experiment.dataset
    mc_cfg = experiment.model

    runtime.set_seed(run_cfg.seed)
    target_device = (
        torch.device("cpu") if precompute_aux_only else runtime.resolve_device(device)
    )
    is_tpu = (not precompute_aux_only) and runtime.is_tpu_device(target_device)
    if not precompute_aux_only:
        runtime.configure_cuda_performance(target_device)

    eff_precision = (
        precision
        if precision is not None
        else ("auto" if run_cfg.mixed_precision else "fp32")
    )
    amp_dtype = runtime.resolve_amp_dtype(eff_precision, target_device)
    use_scaler = amp_dtype == torch.float16 and target_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_charts = datasets.load_selection_split(ds_cfg, split="train")
    val_charts = datasets.load_selection_split(ds_cfg, split="val")
    is_ddcl = mc_cfg.model_type in constants.DDCL_MODEL_TYPES
    if precompute_aux_only:
        train_weights = np.empty(0, dtype=np.float64)
        teacher_bundle = None
        phase3_bundle = None
        aleatoric_opts: dict[str, Any] | None = None
    else:
        train_weights = datasets.chart_sampling_weights(train_charts)
        teacher_bundle = load_validated_teacher_bundle(train_charts, run_cfg)
        phase3_bundle = load_validated_phase3_bundle(
            train_charts, run_cfg, is_ddcl=is_ddcl
        )
        aleatoric_opts = (
            {
                "config": build_aleatoric_kd_config(run_cfg),
                "n_teachers": phase3_bundle.n_teachers,
                "jsd_scale": phase3_bundle.jsd_p95,
                "entropy_scale": phase3_bundle.entropy_p95,
            }
            if phase3_bundle is not None
            else None
        )
    is_itgpt = mc_cfg.model_type in (
        constants.MODEL_TYPE_ITGPT,
        constants.MODEL_TYPE_GLA,
        constants.MODEL_TYPE_K4_GLA,
        constants.MODEL_TYPE_K4_DELTANET,
        constants.MODEL_TYPE_K4_ITGPT,
    )
    use_ddc_step_mert = bool(
        (not is_ddcl) and (not is_itgpt) and mc_cfg.use_ddc_step_mert
    )
    pool_seq_mert = bool(
        is_itgpt
        and mc_cfg.use_mert_attack_sustain
        and ds_cfg.audio_feature_type == constants.AUDIO_TYPE_MERT
    )
    include_seq_audio = bool(is_itgpt or use_ddc_step_mert)
    include_motif_v3 = config.uses_motif_v3(ds_cfg, mc_cfg)
    motif_v3_k = config.effective_motif_top_k(ds_cfg, mc_cfg)
    include_ddcl_pooled = bool(
        ds_cfg.audio_feature_type == constants.AUDIO_TYPE_MERT
        and (precompute_aux_only or is_ddcl or use_ddc_step_mert or pool_seq_mert)
    )
    datasets.precompute_selection_aux(
        train_charts,
        ds_cfg,
        include_motif_v3=include_motif_v3,
        motif_v3_top_k=motif_v3_k,
        include_ddcl_mert_pooled=include_ddcl_pooled,
        save_pooled_to_disk=True,
        force_mmap_pooled=is_tpu,
    )
    if val_charts:
        val_prewarm_cfg = dataclasses.replace(ds_cfg, mirror_augment=False)
        datasets.precompute_selection_aux(
            val_charts,
            val_prewarm_cfg,
            include_motif_v3=include_motif_v3,
            motif_v3_top_k=motif_v3_k,
            include_ddcl_mert_pooled=include_ddcl_pooled,
            save_pooled_to_disk=True,
            force_mmap_pooled=is_tpu,
        )
        # Re-warm train's active mmap pooled cache if a slow val cache MISS
        # finished after initial bg_prewarm and evicted train pages before Ep 1.
        if not precompute_aux_only:
            aux_disk_cache.rewarm_active_pooled_mmap_if_needed()

    if precompute_aux_only:
        return _report_precompute_aux_only(
            train_charts,
            val_charts,
            ds_cfg,
            include_motif_v3=include_motif_v3,
            motif_v3_k=motif_v3_k,
        )

    out_dir = (
        pathlib.Path(run_cfg.model_output_dir)
        if run_cfg.model_output_dir
        else pathlib.Path("_tmp/selection_run")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    experiment.to_json(out_dir / "config.json")
    resume_path = out_dir / "resume_state.pt"
    will_resume = bool(run_cfg.resume and resume_path.is_file())

    model = models.build_selection_model(experiment)
    if run_cfg.init_weights_path and not will_resume:
        load_init_weights(model, run_cfg.init_weights_path)
    runtime.prepare_model_for_tpu(model, target_device)
    model.to(target_device)

    eff_compile = bool(compile_model or run_cfg.compile_model)
    eff_compile_mode = run_cfg.compile_mode
    prev_cpp_wrapper: bool | None = None
    if eff_compile:
        n_fla_warmed = prewarm_deltanet_fla_for_compile(
            model, target_device, amp_dtype=amp_dtype
        )
        if n_fla_warmed > 0:
            print(
                f"[selection] pre-warmed DeltaNet FLA custom op "
                f"({n_fla_warmed} head_dim group(s), amp={amp_dtype})",
                flush=True,
            )
            norm_mode = (
                eff_compile_mode.strip().lower()
                if isinstance(eff_compile_mode, str)
                else None
            )
            downgraded_mode = {
                "reduce-overhead": "default",
                "max-autotune": "max-autotune-no-cudagraphs",
            }.get(norm_mode or "")
            if downgraded_mode is not None:
                print(
                    f"[selection] downgrading compile_mode '{norm_mode}' -> "
                    f"'{downgraded_mode}' (DeltaNet FLA custom op is "
                    "incompatible with CUDAGraphTrees capture)",
                    flush=True,
                )
                eff_compile_mode = downgraded_mode
        cppw_enabled, prev_cpp_wrapper = configure_cuda_cpp_wrapper_for_compile(
            target_device, compile_mode=eff_compile_mode
        )
        if cppw_enabled:
            print(
                "[selection] enabled TorchInductor cpp_wrapper for "
                f"non-CUDAGraph CUDA compile (mode={eff_compile_mode})",
                flush=True,
            )
    writer: Any | None = None
    try:
        try:
            train_model = runtime.compile_for_device(
                model, target_device, enable=eff_compile, mode=eff_compile_mode
            )
        except (RuntimeError, TypeError) as exc:
            print(
                f"[WARN] torch.compile failed on {target_device} "
                f"(mode={eff_compile_mode}); falling back to eager ({exc})",
                flush=True,
            )
            train_model = model
            restore_inductor_cpp_wrapper(prev_cpp_wrapper)
            prev_cpp_wrapper = None
        if is_tpu and mc_cfg.model_type in (
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_GLA,
            constants.MODEL_TYPE_K4_GLA,
            constants.MODEL_TYPE_K4_DELTANET,
            constants.MODEL_TYPE_K4_ITGPT,
            *constants.DDCL_MODEL_TYPES,
        ):
            eval_model = runtime.compile_for_device(model, target_device)
        else:
            eval_model = model

        use_dual_ema = float(run_cfg.ema_decay) > 0.0
        ema = (
            runtime.ModelEMA(model, momentum=float(run_cfg.ema_decay))
            if use_dual_ema
            else (
                runtime.ModelEMA(model, momentum=float(run_cfg.ema_momentum))
                if run_cfg.use_ema
                else None
            )
        )
        optimizer = build_adamw_optimizer(model, run_cfg, target_device)

        log_dir = pathlib.Path(run_cfg.log_dir) if run_cfg.log_dir else out_dir / "tb"
        writer = runtime.create_summary_writer(log_dir)

        steps_per_epoch = resolve_steps_per_epoch(train_charts, experiment)
        total_opt_steps = int(run_cfg.epoch) * steps_per_epoch

        start_epoch = 0
        global_step = 0
        eval_state = EpochEvalState()

        if will_resume:
            state = torch.load(
                resume_path,
                map_location="cpu" if is_tpu else target_device,
                weights_only=False,
            )
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if ema is not None and "ema" in state:
                ema.load_state_dict(state["ema"], device=target_device)
            start_epoch = int(state.get("epoch", 0))
            global_step = int(state.get("global_step", 0))
            eval_state.best_val_loss = float(state.get("best_val_loss", float("inf")))
            eval_state.best_val_acc = float(state.get("best_val_acc", -1.0))
            eval_state.best_ema_val_loss = float(
                state.get("best_ema_val_loss", float("inf"))
            )
            eval_state.best_ema_val_acc = float(state.get("best_ema_val_acc", -1.0))
            eval_state.plateau_bad_evals = int(state.get("plateau_bad_evals", 0))
            eval_state.es_bad_evals = int(state.get("es_bad_evals", 0))
            del state
            gc.collect()

        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[selection] model={mc_cfg.model_type} audio={ds_cfg.audio_feature_type} "
            f"params={n_params:,} train_charts={len(train_charts)} "
            f"val_charts={len(val_charts)} steps/ep={steps_per_epoch} "
            f"device={target_device} amp={amp_dtype} compile={train_model is not model}",
            flush=True,
        )
        print(
            runtime.format_perf_meta_line(
                stage="selection",
                device=target_device,
                amp_dtype=amp_dtype,
                compiled=(train_model is not model),
                batch_size=int(ds_cfg.batch_size),
                steps_per_epoch=steps_per_epoch,
                n_params=n_params,
            ),
            flush=True,
        )

        rng = np.random.default_rng(int(run_cfg.seed) + start_epoch * 1009)
        rdrop_rng = np.random.default_rng(int(run_cfg.seed) + start_epoch * 1009 + 7919)
        pin_mem = target_device.type == "cuda" and not chart_mod.is_low_ram_host()
        tpu_sync_every = max(1, int(run_cfg.tpu_sync_every_steps))
        compile_tail = bool(is_tpu and run_cfg.tpu_compile_step_tail)
        compile_loss_tail = bool(
            compile_tail and not (is_itgpt and int(mc_cfg.prophetnet_horizons) > 1)
        )
        if (
            float(run_cfg.note_kind_aux_loss_weight) > 0.0
            or float(run_cfg.train_ss_prob) > 0.0
            or float(run_cfg.jump_phrase_ss_boost) > 0.0
            or float(mc_cfg.jump_history_dropout_prob) > 0.0
            or float(mc_cfg.hold_history_dropout_prob) > 0.0
            or float(run_cfg.hold_legal_loss_weight) > 0.0
            or float(run_cfg.hold_end_active_loss_weight) > 0.0
            or float(run_cfg.stream_entry_jump_weight) > 0.0
            or float(run_cfg.downbeat_jump_weight) > 0.0
        ):
            first_param = next(model.parameters(), None)
            cache_dev = first_param.device if first_param is not None else target_device
            if float(run_cfg.note_kind_aux_loss_weight) > 0.0:
                losses._get_note_kind_tables(cache_dev)
            if (
                float(run_cfg.stream_entry_jump_weight) > 0.0
                or float(run_cfg.downbeat_jump_weight) > 0.0
            ):
                losses_jump_ctx._get_is_jump_lut(cache_dev)
            if (
                float(run_cfg.train_ss_prob) > 0.0
                or float(run_cfg.jump_phrase_ss_boost) > 0.0
                or float(mc_cfg.jump_history_dropout_prob) > 0.0
                or float(mc_cfg.hold_history_dropout_prob) > 0.0
                or float(run_cfg.hold_legal_loss_weight) > 0.0
                or float(run_cfg.hold_end_active_loss_weight) > 0.0
            ):
                scheduled_sampling.get_arrow_digits_table(cache_dev)
            if (
                float(run_cfg.jump_phrase_ss_boost) > 0.0
                or float(mc_cfg.jump_history_dropout_prob) > 0.0
            ):
                scheduled_sampling.get_jump_tables(cache_dev)
            if float(mc_cfg.hold_history_dropout_prob) > 0.0:
                scheduled_sampling.get_hold_tables(cache_dev)
        rdrop_w = float(run_cfg.rdrop_kl_weight)
        loss_tail_fn = _compile_step_tail_fn(
            _compute_loss_tail_impl, target_device, enable=compile_loss_tail
        )
        rdrop_tail_fn = _compile_step_tail_fn(
            _compute_rdrop_tail_impl, target_device, enable=compile_tail
        )
        fused_rdrop_tail_fn = (
            _compile_step_tail_fn(
                compute_fused_rdrop_loss_tail, target_device, enable=compile_loss_tail
            )
            if (rdrop_w > 0.0 and run_cfg.fuse_rdrop_batch)
            else compute_fused_rdrop_loss_tail
        )
        if rdrop_w > 0.0 and not run_cfg.fuse_rdrop_batch:
            print(
                "[PERF WARNING] rdrop_kl_weight > 0 with fuse_rdrop_batch=False "
                "(running 2 separate forward/backward passes per step; set "
                "run.fuse_rdrop_batch=true for faster training).",
                flush=True,
            )
        k4_mirror = (
            K4BatchMirror(ds_cfg, target_device)
            if (rdrop_w > 0.0 and run_cfg.k4_rdrop)
            else None
        )
        eff_mtp_horizons = int(mc_cfg.mtp_horizons) if not is_itgpt else 0
        logit_adjust_tau = float(run_cfg.logit_adjust_tau)
        logit_bias_t: torch.Tensor | None = None
        if logit_adjust_tau > 0.0:
            prior_modes = ds_cfg.mirror_modes if ds_cfg.mirror_augment else (0,)
            log_prior = losses.compute_selection_class_log_prior(
                train_charts, mirror_modes=prior_modes
            )
            logit_bias_t = (log_prior * logit_adjust_tau).to(target_device)

        keep_mask_for_compile = bool(
            (train_model is not model)
            and (not mc_cfg.use_abs_pos)
            and mc_cfg.model_type
            in (
                constants.MODEL_TYPE_K4_DELTANET,
                constants.MODEL_TYPE_K4_GLA,
                constants.MODEL_TYPE_GLA,
            )
        )
        last_completed_epoch = start_epoch
        steady_ep = start_epoch + 2
        perf_warned: set[str] = set()
        for epoch in range(start_epoch, int(run_cfg.epoch)):
            last_completed_epoch = epoch + 1
            t0 = time.perf_counter()
            if run_cfg.lr_schedule == constants.LR_SCHEDULE_COSINE:
                lr_now = cosine_lr(
                    epoch,
                    int(run_cfg.epoch),
                    float(run_cfg.learning_rate),
                    float(run_cfg.min_lr),
                    int(run_cfg.warmup_epochs),
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

            train_model.train()
            eff_ss_p = scheduled_sampling.scheduled_sampling_prob(
                epoch,
                run_cfg.train_ss_prob,
                run_cfg.train_ss_warmup_epochs,
            )
            eff_jump_ss_boost = scheduled_sampling.scheduled_sampling_prob(
                epoch,
                run_cfg.jump_phrase_ss_boost,
                run_cfg.train_ss_warmup_epochs,
            )
            tr_total_acc = torch.zeros((), dtype=torch.float32, device=target_device)
            tr_ce_acc = torch.zeros((), dtype=torch.float32, device=target_device)
            finite_steps_acc = torch.zeros((), dtype=torch.int64, device=target_device)

            batch_iter = _iter_prefetched_batches(
                train_charts,
                ds_cfg,
                rng,
                train_weights,
                steps_per_epoch=steps_per_epoch,
                is_ddcl=is_ddcl,
                include_future_rhythm=mc_cfg.use_ddcl_future_rhythm,
                include_step_audio=include_seq_audio,
                pool_step_mert=bool(use_ddc_step_mert or pool_seq_mert),
                teacher_bundle=teacher_bundle,
                phase3_bundle=phase3_bundle,
                include_motif_v3=include_motif_v3,
                motif_v3_top_k=motif_v3_k,
                mtp_horizons=eff_mtp_horizons,
                pin_memory=pin_mem,
                prefetch_size=6 if is_tpu else 4,
                tpu_bf16_audio=bool(is_tpu and amp_dtype == torch.bfloat16),
                tpu_bf16_cand=bool(is_tpu and amp_dtype == torch.bfloat16),
                stage1_dt_jitter_sec=float(run_cfg.stage1_dt_jitter_sec),
                stage1_grid_drop_prob=float(run_cfg.stage1_grid_drop_prob),
                include_hold_dur_targets=bool(mc_cfg.use_hold_duration_head),
                include_roll_targets=bool(
                    mc_cfg.use_roll_head and float(run_cfg.roll_loss_weight) > 0.0
                ),
            )
            data_s = 0.0
            gpu_s = 0.0
            t_wait0 = time.perf_counter()
            with runtime.GpuUtilSampler(
                target_device, enabled=((epoch + 1) == steady_ep)
            ) as gpu_sampler:
                for step_idx, batch in enumerate(batch_iter, start=1):
                    data_s += time.perf_counter() - t_wait0
                    t_gpu0 = time.perf_counter()
                    prev_t = batch["prev_tokens"].to(target_device, non_blocking=True)
                    aux_t = batch["aux"].to(target_device, non_blocking=True)
                    targets_t = batch["targets"].to(target_device, non_blocking=True)

                    motif_cand_kwargs: dict[str, torch.Tensor] = {}
                    if "motif_cand_feats" in batch:
                        motif_cand_kwargs["motif_cand_feats"] = batch[
                            "motif_cand_feats"
                        ].to(target_device, non_blocking=True)
                        motif_cand_kwargs["motif_cand_targets"] = batch[
                            "motif_cand_targets"
                        ].to(target_device, non_blocking=True)
                        motif_cand_kwargs["motif_cand_valid"] = batch[
                            "motif_cand_valid"
                        ].to(target_device, non_blocking=True)

                    motif_sl = ds_cfg.motif_slice
                    if motif_sl is not None and ds_cfg.motif_dropout_prob > 0.0:
                        m_keep = (
                            torch.rand((aux_t.shape[0], 1, 1), device=target_device)
                            >= float(ds_cfg.motif_dropout_prob)
                        ).to(aux_t.dtype)
                        aux_t = aux_t.clone()
                        aux_t[:, :, motif_sl[0] : motif_sl[1]] *= m_keep
                        if "motif_cand_feats" in motif_cand_kwargs:
                            cf = motif_cand_kwargs["motif_cand_feats"]
                            cv = motif_cand_kwargs["motif_cand_valid"]
                            if cf.ndim == 4:
                                motif_cand_kwargs["motif_cand_feats"] = (
                                    cf * m_keep.unsqueeze(-1)
                                )
                                motif_cand_kwargs["motif_cand_valid"] = (
                                    cv & m_keep.bool()
                                )
                            else:
                                m_keep_2d = m_keep.squeeze(-1)
                                motif_cand_kwargs["motif_cand_feats"] = (
                                    cf * m_keep_2d.unsqueeze(-1)
                                )
                                motif_cand_kwargs["motif_cand_valid"] = (
                                    cv & m_keep_2d.bool()
                                )
                                del m_keep_2d
                            del cf, cv
                        del m_keep

                    step_aux_t = aux_t

                    ddcl_kwargs: dict[str, Any] = {}
                    if is_ddcl:
                        if "past_audio" in batch:
                            past_t = batch["past_audio"].to(
                                target_device, non_blocking=True
                            )
                            fut_t = batch["future_audio"].to(
                                target_device, non_blocking=True
                            )
                            if amp_dtype is None:
                                past_t = past_t.float()
                                fut_t = fut_t.float()
                            ddcl_kwargs["past_audio"] = past_t
                            ddcl_kwargs["future_audio"] = fut_t
                            del past_t, fut_t
                        if "future_rhythm" in batch:
                            ddcl_kwargs["future_rhythm"] = batch["future_rhythm"].to(
                                target_device, non_blocking=True
                            )
                    need_valid = bool(
                        is_itgpt
                        or (
                            not is_ddcl
                            and (
                                mc_cfg.use_biaudio_encoder
                                or mc_cfg.use_causal_song_memory
                            )
                        )
                    )
                    valid_t = resolve_train_valid_mask(
                        batch,
                        need_valid=need_valid,
                        is_tpu=is_tpu,
                        target_device=target_device,
                        keep_mask_for_compile=keep_mask_for_compile,
                    )
                    aud_t: torch.Tensor | None = None
                    if include_seq_audio and "step_audio" in batch:
                        aud_cpu = batch["step_audio"]
                        if (
                            is_tpu
                            and amp_dtype == torch.bfloat16
                            and aud_cpu.dtype != torch.bfloat16
                        ):
                            aud_cpu = aud_cpu.to(dtype=torch.bfloat16)
                        aud_dev = aud_cpu.to(target_device, non_blocking=True)
                        if amp_dtype is None:
                            aud_dev = aud_dev.float()
                        aud_t = aud_dev
                        del aud_cpu, aud_dev
                    teacher_probs_t = (
                        batch["teacher_probs"].to(target_device, non_blocking=True)
                        if "teacher_probs" in batch
                        else None
                    )
                    aleatoric_batch: dict[str, torch.Tensor] | None = (
                        {
                            "idx": batch["teacher_top_k_indices"].to(
                                target_device, non_blocking=True
                            ),
                            "prob": batch["teacher_top_k_probs"].to(
                                target_device, non_blocking=True
                            ),
                            "jsd": batch["teacher_jsd"].to(
                                target_device, non_blocking=True
                            ),
                            "ent": batch["teacher_entropy"].to(
                                target_device, non_blocking=True
                            ),
                        }
                        if "teacher_top_k_indices" in batch
                        else None
                    )
                    future_targets_t = (
                        batch["future_targets"].to(target_device, non_blocking=True)
                        if (
                            is_ddcl
                            and eff_mtp_horizons > 0
                            and "future_targets" in batch
                        )
                        else None
                    )
                    hold_dur_targets_t = (
                        batch["hold_dur_targets"].to(target_device, non_blocking=True)
                        if "hold_dur_targets" in batch
                        else None
                    )
                    roll_targets_t = (
                        batch["roll_targets"].to(target_device, non_blocking=True)
                        if "roll_targets" in batch
                        else None
                    )

                    optimizer.zero_grad(set_to_none=True)
                    with runtime.autocast_context(target_device, amp_dtype):
                        total_loss, step0_loss = compute_batch_losses(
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
                            rdrop_tail_fn=rdrop_tail_fn,
                            rdrop_w=rdrop_w,
                            k4_mirror=k4_mirror,
                            rdrop_rng=rdrop_rng,
                            fused_rdrop_tail_fn=fused_rdrop_tail_fn,
                            eff_ss_p=eff_ss_p,
                            eff_jump_ss_boost=eff_jump_ss_boost,
                            hold_state_slice=ds_cfg.hold_state_slice,
                            apply_history_dropout=True,
                            hold_dur_targets_t=hold_dur_targets_t,
                            roll_targets_t=roll_targets_t,
                            aleatoric_batch=aleatoric_batch,
                            aleatoric_opts=aleatoric_opts,
                            use_beat_phase=bool(ds_cfg.use_beat_phase),
                        )

                    if use_scaler:
                        scaler.scale(total_loss).backward()
                        scaler.unscale_(optimizer)
                        if run_cfg.clipnorm > 0.0:
                            nn.utils.clip_grad_norm_(
                                model.parameters(), run_cfg.clipnorm
                            )
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        total_loss.backward()
                        if run_cfg.clipnorm > 0.0:
                            runtime.clip_grad_norm(
                                model.parameters(), run_cfg.clipnorm, target_device
                            )
                        should_sync = (
                            should_tpu_sync_step(
                                step_idx, steps_per_epoch, tpu_sync_every
                            )
                            if is_tpu
                            else True
                        )
                        # Mode D (EXP-20261204-06 / JRN-20261204-04): on Stage-2 TPU
                        # v5e-1, compiled 1,250-tensor AdamW is slower (376.8ms vs
                        # 359.6ms/step) and adds ~90s Ep 1 compile vs compiled
                        # clip_grad_norm + eager AdamW(foreach=True) + compiled EMA.
                        runtime.optimizer_step(
                            optimizer,
                            target_device,
                            barrier=(should_sync and ema is None),
                            compile_tpu=False,
                        )

                    tot_det = total_loss.detach().float()
                    ce_det = step0_loss.detach().float()
                    step_finite = torch.isfinite(tot_det) & torch.isfinite(ce_det)

                    if ema is not None:
                        ema.update(
                            model,
                            step_finite=step_finite if use_scaler else None,
                        )
                        if (not is_tpu) or should_tpu_sync_step(
                            step_idx, steps_per_epoch, tpu_sync_every
                        ):
                            runtime.mark_step(target_device)

                    zero_f = torch.zeros_like(tot_det)
                    tr_total_acc = tr_total_acc + torch.where(
                        step_finite, tot_det, zero_f
                    )
                    tr_ce_acc = tr_ce_acc + torch.where(step_finite, ce_det, zero_f)
                    finite_steps_acc = finite_steps_acc + step_finite.to(torch.int64)
                    global_step += 1
                    if is_tpu:
                        del (
                            batch,
                            prev_t,
                            aux_t,
                            step_aux_t,
                            targets_t,
                            ddcl_kwargs,
                            valid_t,
                            aud_t,
                            teacher_probs_t,
                            aleatoric_batch,
                            future_targets_t,
                            hold_dur_targets_t,
                            roll_targets_t,
                            motif_cand_kwargs,
                            total_loss,
                            step0_loss,
                        )
                    gpu_s += time.perf_counter() - t_gpu0
                    t_wait0 = time.perf_counter()

            t_sync0 = time.perf_counter()
            if is_tpu:
                runtime.synchronize(target_device)
            finite_steps = int(finite_steps_acc.detach().cpu().item())
            nonfinite_steps = int(steps_per_epoch) - finite_steps
            gpu_s += time.perf_counter() - t_sync0
            cur_lr = float(optimizer.param_groups[0]["lr"])
            if nonfinite_steps > 0:
                print(
                    f"[PERF WARNING] epoch {epoch + 1}: "
                    f"{nonfinite_steps}/{steps_per_epoch} non-finite training steps "
                    "detected (possible fp16 overflow — prefer bf16/L4/TPU or fp32).",
                    flush=True,
                )
            exceeds_budget = (
                (nonfinite_steps > 0)
                if not use_scaler
                else (finite_steps <= 0 or nonfinite_steps * 10 > int(steps_per_epoch))
            )
            if exceeds_budget:
                raise RuntimeError(
                    f"Non-finite Stage-2 training loss at epoch {epoch + 1}/"
                    f"{run_cfg.epoch}: {nonfinite_steps}/{steps_per_epoch} "
                    f"non-finite steps (amp={amp_dtype}, model={mc_cfg.model_type}; "
                    "aborting early — prefer bf16/L4/TPU or fp32)."
                )
            tr_total = float(tr_total_acc.detach().cpu().item()) / float(finite_steps)
            tr_ce = float(tr_ce_acc.detach().cpu().item()) / float(finite_steps)
            writer.add_scalar("train/total_loss", tr_total, epoch + 1)
            writer.add_scalar("train/step0_ce", tr_ce, epoch + 1)
            writer.add_scalar("train/lr", cur_lr, epoch + 1)

            should_eval, val_s = run_epoch_validation_and_checkpoints(
                eval_model,
                model,
                val_charts,
                experiment,
                epoch=epoch,
                epoch_t0=t0,
                data_s=data_s,
                gpu_s=gpu_s,
                tr_total=tr_total,
                tr_ce=tr_ce,
                cur_lr=cur_lr,
                target_device=target_device,
                is_tpu=is_tpu,
                out_dir=out_dir,
                optimizer=optimizer,
                writer=writer,
                ema=ema,
                use_dual_ema=use_dual_ema,
                state=eval_state,
            )
            aux_disk_cache._malloc_trim()

            if (epoch + 1) == steady_ep:
                print(
                    runtime.format_steady_perf_line(
                        epoch_num=epoch + 1,
                        gpu_s=gpu_s,
                        steps_per_epoch=steps_per_epoch,
                        batch_size=int(ds_cfg.batch_size),
                        gpu_util_pct=gpu_sampler.peak_gpu_util_pct,
                        gpu_mem_pct=gpu_sampler.peak_mem_util_pct,
                    ),
                    flush=True,
                )
            for perf_msg in runtime.collect_epoch_perf_warnings(
                epoch_num=epoch + 1,
                device=target_device,
                data_s=data_s,
                gpu_s=gpu_s,
                val_s=val_s,
                steps_per_epoch=steps_per_epoch,
                amp_dtype=amp_dtype,
                compiled=(train_model is not model),
                should_eval=should_eval,
                gpu_util_pct=gpu_sampler.peak_gpu_util_pct
                if (epoch + 1) == steady_ep
                else None,
                steady_epoch=steady_ep,
                warned_flags=perf_warned,
            ):
                print(perf_msg, flush=True)
            _maybe_rewarm_post_ep1_mmap(
                epoch,
                data_s,
                gpu_s,
                total_epochs=int(run_cfg.epoch),
                stopped_early=eval_state.stopped_early,
            )

            should_save_resume = (
                ((epoch + 1) % max(1, int(run_cfg.save_resume_every_epochs)) == 0)
                or (epoch + 1 == int(run_cfg.epoch))
                or eval_state.stopped_early
            )
            if should_save_resume:
                save_resume_checkpoint(
                    resume_path,
                    epoch_num=epoch + 1,
                    global_step=global_step,
                    model=model,
                    optimizer=optimizer,
                    target_device=target_device,
                    is_tpu=is_tpu,
                    best_val_loss=eval_state.best_val_loss,
                    best_val_acc=eval_state.best_val_acc,
                    plateau_bad_evals=eval_state.plateau_bad_evals,
                    es_bad_evals=eval_state.es_bad_evals,
                    ema=ema,
                    use_dual_ema=use_dual_ema,
                    best_ema_val_loss=eval_state.best_ema_val_loss,
                    best_ema_val_acc=eval_state.best_ema_val_acc,
                )

            if eval_state.stopped_early:
                print(
                    f"[early stop] epoch={epoch + 1}/{run_cfg.epoch} "
                    f"es_bad_evals={eval_state.es_bad_evals}/{run_cfg.early_stopping_patience} "
                    f"best_val_loss={eval_state.best_val_loss:.4f} best_val_acc={eval_state.best_val_acc:.4f}",
                    flush=True,
                )
                break

        return save_final_checkpoints_and_summary(
            out_dir,
            model=model,
            experiment=experiment,
            last_completed_epoch=last_completed_epoch,
            best_val_loss=eval_state.best_val_loss,
            best_val_acc=eval_state.best_val_acc,
            best_report=eval_state.best_report,
            stopped_early=eval_state.stopped_early,
            ema=ema,
            use_dual_ema=use_dual_ema,
            best_ema_val_loss=eval_state.best_ema_val_loss,
            best_ema_val_acc=eval_state.best_ema_val_acc,
        )
    finally:
        if writer is not None:
            writer.close()
        restore_inductor_cpp_wrapper(prev_cpp_wrapper)


__all__ = [
    "EpochEvalState",
    "K4BatchMirror",
    "build_adamw_optimizer",
    "build_aleatoric_kd_config",
    "compile_step_tail_fn",
    "compute_batch_losses",
    "compute_loss_tail",
    "compute_rdrop_tail",
    "configure_cuda_cpp_wrapper_for_compile",
    "cosine_lr",
    "forward_step_loss",
    "iter_prefetched_batches",
    "load_init_weights",
    "load_validated_phase3_bundle",
    "load_validated_teacher_bundle",
    "prewarm_deltanet_fla_for_compile",
    "resolve_steps_per_epoch",
    "resolve_train_valid_mask",
    "restore_inductor_cpp_wrapper",
    "run_epoch_validation_and_checkpoints",
    "save_final_checkpoints_and_summary",
    "save_resume_checkpoint",
    "should_tpu_sync_step",
    "train_selection",
]
