"""Top-level ITGPT placement training orchestrator."""

from __future__ import annotations

import contextlib
import pathlib
import random
import shutil
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import beat_hmm, config, constants, datasets, losses
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import (
    cascade_training,
    checkpoints,
    common,
    cuda_prefetch,
    eval_hooks,
    loss_step,
    model_builder,
    prefetch,
    step_exec,
    teacher,
)


def should_preload_val_batches(
    lazy_mert_cache_size: int,
    validation_steps: int,
    *,
    ram_gib: float | None = None,
) -> bool:
    """Return whether validation batches should be prepacked into host RAM."""
    eff_ram = runtime.get_system_ram_gib() if ram_gib is None else ram_gib
    if eff_ram is not None and eff_ram < 24.0:
        return False
    return (int(lazy_mert_cache_size) <= 0) or (int(validation_steps) <= 64)


def train_placement(
    experiment: config.ItgptExperimentConfig,
    *,
    device: str | torch.device | None = None,
    precision: str | None = None,
    compile_model: bool = False,
) -> Any:
    """Load beat-grid charts, train PyTorch ITGPT placement, and save artifacts.

    Args:
        experiment: Placement experiment config (same JSON schema as TF ITGPT).
        device: Optional device override (defaults to CUDA -> TPU -> MPS -> CPU).
        precision: Optional precision override (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``). Defaults to ``"auto"`` on TPU or when
            ``experiment.run.mixed_precision`` is True, else ``"fp32"``.
        compile_model: If True (or ``experiment.run.jit_compile`` is True),
            compile the model's transformer and beat-encoder blocks in-place
            with :func:`compile_placement_blocks` on non-TPU devices.

    Returns:
        Trained :class:`ItgptPlacementModel` (with EMA weights applied if
        ``experiment.run.use_ema`` is True).

    Raises:
        FileNotFoundError: If configured init weights are missing.
        ValueError: If the train or val split is empty.
    """
    runtime.set_seed(experiment.run.seed)
    target_device = runtime.resolve_device(device)
    is_tpu = runtime.is_tpu_device(target_device)
    tf32_enabled = runtime.configure_cuda_performance(target_device)
    effective_precision = (
        precision
        if precision is not None
        else ("auto" if (is_tpu or experiment.run.mixed_precision) else "fp32")
    )
    amp_dtype = runtime.resolve_amp_dtype(effective_precision, target_device)
    audio_dtype = amp_dtype if amp_dtype is not None else torch.float32
    use_grad_scaler = target_device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)  # type: ignore[attr-defined]
    jit_enabled = bool(compile_model or experiment.run.jit_compile)

    datasets_mod = common.resolve_facade_attr("datasets", datasets)
    tpu_pad_buckets = (
        datasets_mod.resolve_tpu_pad_buckets(experiment.dataset.max_beats)
        if is_tpu
        else None
    )
    resolve_align_fn: Any = getattr(datasets_mod, "resolve_stage1_pad_align", None)
    train_pad_align = (
        int(resolve_align_fn(experiment.model.model_arch, is_tpu=is_tpu))
        if resolve_align_fn is not None
        else constants.CHUNK_ALIGN
    )

    tpu_bucket_msg = (
        f", tpu_pad_buckets={tpu_pad_buckets}" if tpu_pad_buckets is not None else ""
    )
    print(
        f"PyTorch ITGPT training: device={target_device}, "
        f"precision={effective_precision} (amp_dtype={amp_dtype}), "
        f"tf32={tf32_enabled}, jit_compile={jit_enabled}, "
        f"batch_size={experiment.dataset.batch_size}, pad_align={train_pad_align}, "
        f"use_ema={experiment.run.use_ema}{tpu_bucket_msg}",
        flush=True,
    )

    train_charts, val_charts = pc.load_train_val_splits(
        datasets_mod, experiment.dataset
    )

    resolve_layout_fn: Any = getattr(datasets_mod, "resolve_ssl_feature_layout", None)
    if (
        experiment.dataset.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
        and resolve_layout_fn is not None
    ):
        feature_dim, n_mert_layers, secondary_feature_dim = resolve_layout_fn(
            train_charts, experiment.dataset
        )
    else:
        beat_shape = train_charts[0].beat_audio.shape
        if experiment.dataset.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT:
            feature_dim = int(beat_shape[-1])
            n_mert_layers = int(beat_shape[-2]) if len(beat_shape) == 4 else 1
        else:
            feature_dim = ddcl_constants.MERT_FEATURE_DIM
            n_mert_layers = 1
        resolve_sec_fn: Any = getattr(
            datasets_mod, "resolve_secondary_feature_dim", None
        )
        secondary_feature_dim = (
            int(resolve_sec_fn(train_charts, experiment.dataset))
            if resolve_sec_fn is not None
            else 0
        )

    resolve_tert_fn: Any = getattr(datasets_mod, "resolve_tertiary_feature_dim", None)
    tertiary_feature_dim = (
        int(resolve_tert_fn(train_charts, experiment.dataset))
        if resolve_tert_fn is not None
        else 0
    )

    output_dir = pathlib.Path(experiment.run.model_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = output_dir / common.BACKUP_DIRNAME
    backup_path = backup_dir / common.BACKUP_FILENAME
    if not experiment.run.resume and backup_dir.exists():
        shutil.rmtree(backup_dir)
    will_resume = bool(experiment.run.resume and backup_path.is_file())

    build_model_fn = common.resolve_facade_hook(
        "build_model", model_builder.build_model
    )
    build_kwargs: dict[str, Any] = {
        "feature_dim": feature_dim,
        "n_mert_layers": n_mert_layers,
    }
    if secondary_feature_dim > 0:
        build_kwargs["secondary_feature_dim"] = secondary_feature_dim
    if tertiary_feature_dim > 0:
        build_kwargs["tertiary_feature_dim"] = tertiary_feature_dim
    if experiment.dataset.preserve_primary_layers:
        build_kwargs["preserve_primary_layers"] = True
    raw_model = build_model_fn(experiment, **build_kwargs)
    runtime.prepare_model_for_tpu(raw_model, target_device)
    raw_model = raw_model.to(target_device)

    load_init_fn = common.resolve_facade_hook(
        "load_init_weights",
        checkpoints.load_init_weights,
        legacy_name="_load_init_weights",
    )
    if experiment.run.init_weights_path and not will_resume:
        init_path = pathlib.Path(experiment.run.init_weights_path)
        if not init_path.is_file():
            raise FileNotFoundError(
                f"init_weights_path checkpoint not found: {init_path}"
            )
        load_init_fn(raw_model, init_path)

    if int(experiment.model.beat_vocab_size) > 0 and not will_resume:
        vocab_buf = getattr(raw_model, "beat_vocab_patterns", None)
        if (
            isinstance(vocab_buf, torch.Tensor)
            and float(vocab_buf.abs().sum().item()) == 0.0
        ):
            mined_patterns = losses.mine_beat_vocab_patterns(
                train_charts, int(experiment.model.beat_vocab_size)
            )
            raw_model.set_beat_vocab_patterns(mined_patterns)
            print(
                f"Mined beat_vocab_patterns (K={experiment.model.beat_vocab_size}) "
                f"from {len(train_charts)} train charts",
                flush=True,
            )

    flags = loss_step.compute_loss_flags(experiment)

    eval_model: nn.Module = raw_model
    forward_logits_fn: Any = raw_model.forward_logits
    forward_aux_fn: Any = raw_model.forward_with_aux
    forward_hold_fn: Any = None
    if target_device.type == "tpu":
        compile_tpu = common.resolve_facade_hook(
            "compile_tpu_callable",
            common.compile_tpu_callable,
            legacy_name="_compile_tpu_callable",
        )
        try:
            eval_model = runtime.compile_for_device(raw_model, target_device)
        except (RuntimeError, TypeError) as exc:
            print(
                f"[WARN] eval torch.compile failed on {target_device}; "
                f"falling back to eager ({exc})",
                flush=True,
            )
            eval_model = raw_model
        forward_logits_fn = compile_tpu(raw_model.forward_logits, target_device)
        if flags.use_aux_forward:
            forward_aux_fn = compile_tpu(raw_model.forward_with_aux, target_device)
        if experiment.model.hold_event_head:
            forward_hold_fn = compile_tpu(
                raw_model.forward_with_hold_probs, target_device
            )
    elif jit_enabled and not is_tpu:
        compile_blocks_fn = common.resolve_facade_hook(
            "compile_placement_blocks", model_builder.compile_placement_blocks
        )
        compile_blocks_fn(raw_model, amp_dtype=amp_dtype)

    criterion = models.ItgptPlacementLoss(
        label_smoothing=experiment.run.label_smoothing,
        dice_loss_weight=experiment.run.dice_loss_weight,
        bce_pos_weight=experiment.run.bce_pos_weight,
        dice_slot_scope=experiment.run.dice_slot_scope,
        positive_only_smoothing=experiment.run.positive_only_smoothing,
        chart_density_loss_weight=experiment.run.chart_density_loss_weight,
        beat_count_loss_weight=experiment.run.beat_count_loss_weight,
        soft_ece_loss_weight=experiment.run.soft_ece_loss_weight,
        soft_ece_min_prob=experiment.run.soft_ece_min_prob,
        soft_ece_max_prob=experiment.run.soft_ece_max_prob,
        subdiv_quarter_pos_weight=experiment.run.subdiv_quarter_pos_weight,
        subdiv_16th_off_pos_weight=experiment.run.subdiv_16th_off_pos_weight,
        subdiv_24th_pos_weight=experiment.run.subdiv_24th_pos_weight,
        subdiv_32nd_pos_weight=experiment.run.subdiv_32nd_pos_weight,
        subdiv_swung16_pos_weight=experiment.run.subdiv_swung16_pos_weight,
        grid_weight_24th=experiment.run.grid_weight_24th,
        grid_weight_swung16=experiment.run.grid_weight_swung16,
        subdiv_confusion_neg_weight=experiment.run.subdiv_confusion_neg_weight,
        asl_gamma_pos=experiment.run.asl_gamma_pos,
        asl_gamma_neg=experiment.run.asl_gamma_neg,
        asl_clip=experiment.run.asl_clip,
        hold_end_slot_pos_weight=experiment.run.hold_end_slot_pos_weight,
        inside_hold_fp_neg_weight=experiment.run.inside_hold_fp_neg_weight,
        micro_neighbor_neg_weight=experiment.run.micro_neighbor_neg_weight,
        include_32nd_in_subdiv_dice=experiment.run.include_32nd_in_subdiv_dice,
        relative_density_loss_weight=experiment.run.relative_density_loss_weight,
        low_density_pos_boost=experiment.run.low_density_pos_boost,
    ).to(target_device)
    build_opt_fn = common.resolve_facade_hook(
        "build_optimizer", model_builder.build_optimizer
    )
    optimizer = build_opt_fn(raw_model, experiment.run)
    ema = (
        runtime.ModelEMA(raw_model, momentum=experiment.run.ema_momentum)
        if experiment.run.use_ema
        else None
    )

    best_path = output_dir / common.BEST_CHECKPOINT_FILENAME
    best_slot_f1_path = output_dir / common.BEST_SLOT_F1_CHECKPOINT_FILENAME
    last_path = output_dir / common.LAST_CHECKPOINT_FILENAME

    start_epoch = 0
    global_step = 0
    best_val_loss: float | None = None
    best_slot_f1: float | None = None
    best_slot_f1_epoch: int | None = None
    es_bad_evals = 0

    if will_resume:
        resume_state = pc.load_state_payload(backup_path)
        raw_model.load_state_dict(resume_state["state_dict"])
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        if ema is not None and "ema_state_dict" in resume_state:
            ema.load_state_dict(resume_state["ema_state_dict"], device=target_device)
        resumed_hmm = checkpoints.deserialize_beat_hmm_params(
            resume_state.get("beat_hmm_params")
        )
        if resumed_hmm is not None:
            raw_model.beat_hmm_params = resumed_hmm  # type: ignore[attr-defined]
        start_epoch = int(resume_state.get("completed_epoch", 0))
        global_step = int(resume_state.get("global_step", 0))
        best_val_loss = resume_state.get("best_val_loss")
        best_slot_f1 = resume_state.get("best_slot_f1")
        best_slot_f1_epoch = resume_state.get("best_slot_f1_epoch")
        es_bad_evals = int(resume_state.get("es_bad_evals", 0))
        print(
            f"Resumed PyTorch ITGPT training from epoch {start_epoch} "
            f"(global_step={global_step})",
            flush=True,
        )

    if getattr(raw_model, "beat_hmm_params", None) is None and any(
        getattr(c, "slots", None) is not None and len(c.slots) > 0 for c in train_charts
    ):
        vocab_buf = getattr(raw_model, "beat_vocab_patterns", None)
        vocab_arg = (
            vocab_buf
            if isinstance(vocab_buf, torch.Tensor)
            and vocab_buf.numel() > 0
            and float(vocab_buf.abs().sum().item()) > 0.0
            else None
        )
        raw_model.beat_hmm_params = beat_hmm.mine_beat_vocab_transitions(  # type: ignore[attr-defined]
            train_charts, vocab_patterns=vocab_arg
        )

    tb_log_dir_fn = common.resolve_facade_hook(
        "tensorboard_run_log_dir", checkpoints.tensorboard_run_log_dir
    )
    writer = pc.open_summary_writer(experiment.run, tb_log_dir_fn)

    orig_steps_per_epoch = max(1, int(experiment.run.steps_per_epoch))
    validation_steps = max(1, int(experiment.run.validation_steps))
    total_epochs = int(experiment.run.epoch)
    is_compiled = bool(
        (target_device.type == "tpu" and eval_model is not raw_model)
        or (jit_enabled and not is_tpu)
    )
    cuda_total_vram_gib: float | None = None
    cuda_free_vram_gib: float | None = None
    if target_device.type == "cuda" and torch.cuda.is_available():
        try:
            cuda_total_vram_gib = float(
                torch.cuda.get_device_properties(target_device).total_memory
            ) / float(1024**3)
        except (RuntimeError, AssertionError):
            cuda_total_vram_gib = None
        if cuda_total_vram_gib is not None:
            try:
                free_bytes, _ = torch.cuda.mem_get_info(target_device)
                cuda_free_vram_gib = float(free_bytes) / float(1024**3)
            except (RuntimeError, AssertionError, AttributeError):
                cuda_free_vram_gib = None
    orig_batch_size = int(experiment.dataset.batch_size)
    orig_grad_accum = max(1, int(experiment.run.gradient_accumulation_steps))
    batch_size, grad_accum, steps_per_epoch, fusion_factor = (
        model_builder.resolve_vram_microbatch_fusion(
            batch_size=orig_batch_size,
            grad_accum=orig_grad_accum,
            steps_per_epoch=orig_steps_per_epoch,
            device_type=target_device.type,
            is_tpu=is_tpu,
            total_vram_gib=cuda_total_vram_gib,
            free_vram_gib=cuda_free_vram_gib,
            rdrop_enabled=bool(flags.rdrop_kl_weight > 0.0),
            amp_dtype=amp_dtype,
            model_arch=str(experiment.model.model_arch),
            max_beats=int(experiment.dataset.max_beats),
            multi_ssl=bool(
                int(secondary_feature_dim) > 0 or int(tertiary_feature_dim) > 0
            ),
        )
    )
    if fusion_factor > 1:
        free_msg = (
            f"{cuda_free_vram_gib:.1f} GiB"
            if cuda_free_vram_gib is not None
            else "unknown"
        )
        print(
            f"[stage1-perf] fused micro-batch: bs {orig_batch_size}->{batch_size}, "
            f"grad_accum {orig_grad_accum}->{grad_accum}, "
            f"steps_per_epoch {orig_steps_per_epoch}->{steps_per_epoch} "
            f"(samples/ep={batch_size * steps_per_epoch}, "
            f"updates/ep={(steps_per_epoch + grad_accum - 1) // grad_accum}, "
            f"vram={cuda_total_vram_gib or 0.0:.1f} GiB, free={free_msg})",
            flush=True,
        )
    print(
        runtime.format_perf_meta_line(
            stage="itgpt",
            device=target_device,
            amp_dtype=amp_dtype,
            compiled=is_compiled,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            n_params=sum(p.numel() for p in raw_model.parameters()),
        ),
        flush=True,
    )
    clipnorm = float(experiment.run.clipnorm)
    resolve_pin_fn = common.resolve_facade_hook(
        "resolve_train_pin_memory", model_builder.resolve_train_pin_memory
    )
    pin_memory = bool(
        resolve_pin_fn(target_device, experiment.dataset.lazy_mert_cache_size)
    )
    resolve_workers_fn = common.resolve_facade_hook(
        "resolve_train_num_workers", model_builder.resolve_train_num_workers
    )
    train_workers = resolve_workers_fn(
        target_device,
        len(train_charts),
        experiment.dataset.lazy_mert_cache_size,
    )

    teacher_probs_per_chart: list[np.ndarray | None] | None = None
    if flags.kd_weight > 0.0:
        if not experiment.run.kd_teacher_probs_path:
            raise ValueError(
                "kd_teacher_probs_path must be non-empty when kd_loss_weight > 0"
            )
        load_teacher_fn = common.resolve_facade_hook(
            "load_teacher_probs_bundle", teacher.load_teacher_probs_bundle
        )
        align_teacher_fn = common.resolve_facade_hook(
            "align_teacher_probs_to_charts", teacher.align_teacher_probs_to_charts
        )
        teacher_bundle = load_teacher_fn(experiment.run.kd_teacher_probs_path)
        teacher_probs_per_chart, matched_kd = align_teacher_fn(
            train_charts, teacher_bundle
        )
        if matched_kd == 0:
            raise ValueError(
                "No training charts matched kd_teacher_probs_path: "
                f"{experiment.run.kd_teacher_probs_path}"
            )
        kd_gate_str = (
            f", density_gate=[{flags.kd_density_gate_low:.2f}.."
            f"{flags.kd_density_gate_high:.2f}] min={flags.kd_density_gate_min_scale:.2f}"
            if flags.use_kd_density_gate
            else ""
        )
        print(
            f"Loaded Stage-1 KD teacher bundle: matched {matched_kd}/"
            f"{len(train_charts)} train charts "
            f"(T={flags.kd_temperature}, weight={flags.kd_weight}{kd_gate_str})",
            flush=True,
        )

    total_audio_feature_dim = (
        int(feature_dim or 0) + int(secondary_feature_dim) + int(tertiary_feature_dim)
    )
    use_cuda_prefetch = cuda_prefetch.should_use_cuda_async_prefetch(
        target_device,
        is_tpu=is_tpu,
        feature_dim=total_audio_feature_dim,
    )
    resolve_locality_fn = common.resolve_facade_hook(
        "resolve_song_locality_window", model_builder.resolve_song_locality_window
    )
    train_locality_songs = int(resolve_locality_fn(experiment.dataset))
    resolve_repeats_fn = common.resolve_facade_hook(
        "resolve_song_locality_repeats", model_builder.resolve_song_locality_repeats
    )
    n_train_songs = len(
        {
            str(getattr(ch, "song_key", "") or f"__chart_{i}")
            for i, ch in enumerate(train_charts)
        }
    )
    train_locality_repeats = int(
        resolve_repeats_fn(
            experiment.dataset,
            n_train_songs,
            song_locality_songs=train_locality_songs,
        )
    )
    train_loader_kwargs: dict[str, Any] = {
        "max_beats": experiment.dataset.max_beats,
        "seed": experiment.run.seed + start_epoch,
        "batch_size": batch_size,
        "pin_memory": pin_memory,
        "num_workers": train_workers,
        "difficulty_source": experiment.dataset.difficulty_source,
        "include_hold_targets": flags.needs_hold_targets,
        "include_subslot_offsets": flags.use_subslot_offset,
        "pad_buckets": tpu_pad_buckets,
        "teacher_probs_per_chart": teacher_probs_per_chart,
    }
    if train_pad_align != constants.CHUNK_ALIGN:
        train_loader_kwargs["pad_align"] = train_pad_align
    if flags.use_hold_dur:
        train_loader_kwargs["include_hold_dur_targets"] = True
    if flags.include_hold_context_targets:
        train_loader_kwargs["include_hold_context_targets"] = True
    if train_locality_songs > 0:
        train_loader_kwargs["song_locality_songs"] = train_locality_songs
        if train_locality_repeats > 1:
            train_loader_kwargs["song_locality_repeats"] = train_locality_repeats
    chart_weights_arr: np.ndarray | None = None
    if experiment.run.density_subdiv_chart_sampling:
        chart_weights_arr = datasets_mod.compute_density_subdiv_chart_weights(
            train_charts,
            subdiv_32nd_mult=float(experiment.run.subdiv_32nd_chart_mult),
            high_density_mult=float(experiment.run.high_density_chart_mult),
        )
    if float(experiment.run.acoustic_balance_power) > 0.0:
        acoustic_w = datasets_mod.compute_acoustic_balanced_chart_weights(
            train_charts,
            power=float(experiment.run.acoustic_balance_power),
            temperature=float(experiment.run.acoustic_balance_temperature),
            max_weight_ratio=float(experiment.run.acoustic_balance_max_ratio),
        )
        chart_weights_arr = (
            acoustic_w if chart_weights_arr is None else chart_weights_arr * acoustic_w
        )
    if experiment.dataset.source_max_weight_frac:
        chart_weights_arr = datasets_mod.apply_source_max_weight_caps(
            train_charts,
            chart_weights_arr,
            experiment.dataset.source_max_weight_frac,
        )
        print(
            "Applied source_max_weight_frac caps: "
            f"{dict(experiment.dataset.source_max_weight_frac)}",
            flush=True,
        )
    if chart_weights_arr is not None:
        train_loader_kwargs["chart_weights"] = chart_weights_arr
    if use_cuda_prefetch and train_workers == 0:
        train_loader_kwargs["reuse_audio_buffers"] = True
        max_pinned_slab = cuda_prefetch.default_max_pinned_slab_bytes()
        if max_pinned_slab > 0:
            train_loader_kwargs["pin_audio_buffers"] = True
            train_loader_kwargs["max_pinned_audio_bytes"] = max_pinned_slab
    train_loader = (
        cascade_training.build_cascade_dataloader(train_charts, **train_loader_kwargs)
        if experiment.model.use_hierarchical_cascade
        else datasets_mod.build_dataloader(train_charts, **train_loader_kwargs)
    )
    train_iter: Any = iter(train_loader)
    val_loader_kwargs: dict[str, Any] = {
        "max_beats": experiment.dataset.max_beats,
        "seed": experiment.run.seed + 1,
        "batch_size": 1,
        "pin_memory": pin_memory,
        "difficulty_source": experiment.dataset.difficulty_source,
        "pad_buckets": tpu_pad_buckets,
    }
    if train_locality_songs > 0:
        val_loader_kwargs["song_locality_songs"] = 1
    val_loader = (
        cascade_training.build_cascade_dataloader(val_charts, **val_loader_kwargs)
        if experiment.model.use_hierarchical_cascade
        else datasets_mod.build_dataloader(val_charts, **val_loader_kwargs)
    )
    preload_val = should_preload_val_batches(
        experiment.dataset.lazy_mert_cache_size,
        validation_steps,
    )
    prepacked_val_batches: list[tuple[Any, ...]] | None = None
    if preload_val:
        val_init_iter = iter(val_loader)
        prepacked_val_batches = [next(val_init_iter) for _ in range(validation_steps)]

    silence_neg_prob = float(experiment.run.silence_negative_prob)
    silence_rng = random.Random(experiment.run.seed + 7919)
    self_cond_rng = random.Random(experiment.run.seed + 1337)
    es_patience = int(experiment.run.early_stopping_patience)
    backup_every = int(experiment.run.backup_every_epochs)
    tpu_sync_every = max(1, int(experiment.run.tpu_sync_every_steps))
    wide_ssl_48f = int(tertiary_feature_dim) > 0 or (
        int(secondary_feature_dim) > 0
        and int(experiment.dataset.n_frames_per_beat) >= 48
    )
    constrained_vram = cuda_total_vram_gib is not None and cuda_total_vram_gib <= 10.5
    tight_wide_ssl_vram = (
        cuda_total_vram_gib is not None and cuda_total_vram_gib <= 16.5 and wide_ssl_48f
    )
    # Eval runs under torch.no_grad() (zero backward activations), capped
    # conservatively with training state (model + AdamW) resident in VRAM.
    if is_tpu or (cuda_total_vram_gib is not None and cuda_total_vram_gib > 30.0):
        val_eval_batch_size = 8
    elif constrained_vram:
        val_eval_batch_size = 2
    elif cuda_total_vram_gib is None or cuda_total_vram_gib <= 16.5:
        val_eval_batch_size = 3 if tight_wide_ssl_vram else 4
    elif (
        wide_ssl_48f
        or str(experiment.model.model_arch) == constants.MODEL_ARCH_STAGE1_AXIAL_2D
    ):
        # 5 covers all standard DDR/ITG difficulties (Beginner..Challenge) in
        # one suffix pass on >=22 GiB L4 (where compiled beat_mert skips 256-row
        # chunking); keep 4 on 16.5-22 GiB GPUs for headroom.
        val_eval_batch_size = 5 if cuda_total_vram_gib >= 22.0 else 4
    else:
        val_eval_batch_size = 6
    last_completed_epoch = start_epoch

    buffers = loss_step.build_criterion_buffers(criterion, raw_model)
    callables = loss_step.build_step_callables(
        raw_model,
        criterion,
        flags,
        target_device=target_device,
        eval_model=eval_model,
        forward_logits_fn=forward_logits_fn,
        forward_aux_fn=forward_aux_fn,
        forward_hold_fn=forward_hold_fn,
        buffers=buffers,
        compile_cuda_loss=bool(jit_enabled and not is_tpu),
    )
    forward_and_loss_holder: list[Any] = [callables.forward_and_loss_fn]
    save_ckpt_fn = common.resolve_facade_hook(
        "save_checkpoint", checkpoints.save_checkpoint
    )
    prefetch_cls = common.resolve_facade_hook(
        "ThreadedPrefetchIter",
        prefetch.ThreadedPrefetchIter,
        legacy_name="_ThreadedPrefetchIter",
    )

    prefetch_iter: prefetch.ThreadedPrefetchIter | None = None
    cuda_prefetch_iter: cuda_prefetch.CudaAsyncBatchPrefetcher | None = None
    perf_warned: set[str] = set()
    min_steady_gpu_s: float | None = None
    steady_offset = 3 if (is_compiled and target_device.type == "cuda") else 2
    steady_epoch = min(total_epochs, start_epoch + steady_offset)
    # Keep compiled eval in eager mode only for BiGLA families (gla.py's dynamic
    # `while offset < n_prev:` chunk loop recompiles on variable val lengths).
    # Non-BiGLA compiled CUDA families share compiled no_grad eval graphs with
    # 0 late recompiles, cutting full-split validation ~2-3x.
    eager_eval_on_compiled = eval_hooks.should_use_eager_eval_on_compiled(
        str(experiment.model.model_arch),
        is_compiled=is_compiled,
        is_tpu=is_tpu,
    )
    try:
        if use_cuda_prefetch:
            # CudaAsyncBatchPrefetcher already pulls from train_iter on a background
            # thread; skip stacking ThreadedPrefetchIter underneath to avoid holding
            # 2 extra host batches (~300-900 MiB) in RAM.
            cuda_prefetch_iter = cuda_prefetch.CudaAsyncBatchPrefetcher(
                train_iter,
                target_device,
                audio_dtype=audio_dtype,
            )
            train_iter = cuda_prefetch_iter
        elif train_workers == 0:
            prefetch_iter = prefetch_cls(train_iter, max_prefetch=2)
            train_iter = prefetch_iter
        for epoch_idx in range(start_epoch, total_epochs):
            epoch_num = epoch_idx + 1
            last_completed_epoch = epoch_num
            t0 = time.perf_counter()
            (
                mean_train_loss,
                global_step,
                data_s,
                gpu_s,
                peak_gpu_util_pct,
                peak_mem_util_pct,
            ) = step_exec.run_train_epoch(
                epoch_num=epoch_num,
                steps_per_epoch=steps_per_epoch,
                train_iter=train_iter,
                raw_model=raw_model,
                optimizer=optimizer,
                scaler=scaler,
                ema=ema,
                experiment=experiment,
                flags=flags,
                callables=callables,
                buffers=buffers,
                forward_and_loss_holder=forward_and_loss_holder,
                target_device=target_device,
                is_tpu=is_tpu,
                amp_dtype=amp_dtype,
                audio_dtype=audio_dtype,
                use_grad_scaler=use_grad_scaler,
                silence_neg_prob=silence_neg_prob,
                silence_rng=silence_rng,
                self_cond_rng=self_cond_rng,
                grad_accum=grad_accum,
                clipnorm=clipnorm,
                tpu_sync_every=tpu_sync_every,
                global_step=global_step,
                steady_epoch=steady_epoch,
                global_step_stride=fusion_factor,
                mark_dynamic_inputs=bool(is_compiled and not is_tpu),
            )

            stopped_early = False
            eval_ctx = (
                ema.average_parameters(raw_model)
                if ema is not None
                else contextlib.nullcontext()
            )
            with (
                eval_ctx,
                runtime.eager_compile_scope(enabled=eager_eval_on_compiled),
            ):
                t_val0 = time.perf_counter()
                mean_val_loss = eval_hooks.run_val_loss_pass(
                    raw_model=raw_model,
                    val_loader=val_loader,
                    prepacked_val_batches=prepacked_val_batches,
                    validation_steps=validation_steps,
                    target_device=target_device,
                    is_tpu=is_tpu,
                    amp_dtype=amp_dtype,
                    audio_dtype=audio_dtype,
                    callables=callables,
                    buffers=buffers,
                )
                current_lr = float(optimizer.param_groups[0]["lr"])
                best_val_loss = eval_hooks.save_epoch_loss_checkpoints(
                    epoch_num=epoch_num,
                    raw_model=raw_model,
                    last_path=last_path,
                    best_path=best_path,
                    mean_val_loss=mean_val_loss,
                    best_val_loss=best_val_loss,
                    mert_cache_suffix=str(experiment.dataset.mert_cache_suffix),
                    secondary_mert_cache_suffix=str(
                        experiment.dataset.secondary_mert_cache_suffix
                    ),
                    tertiary_mert_cache_suffix=str(
                        experiment.dataset.tertiary_mert_cache_suffix
                    ),
                    preserve_primary_layers=bool(
                        experiment.dataset.preserve_primary_layers
                    ),
                )

                pc.log_tb_scalars(
                    writer,
                    epoch_num,
                    {
                        "loss/train": mean_train_loss,
                        "loss/val": mean_val_loss,
                        "lr": current_lr,
                    },
                )

                slot_f1_log_str = ""
                eval_every = int(experiment.run.eval_slot_f1_every)
                if eval_every > 0 and (
                    epoch_num % eval_every == 0 or epoch_num == total_epochs
                ):
                    if (
                        constrained_vram
                        or tight_wide_ssl_vram
                        or (
                            cuda_total_vram_gib is not None
                            and torch.cuda.memory_reserved(target_device)
                            > 0.70 * cuda_total_vram_gib * float(1024**3)
                        )
                    ):
                        torch.cuda.empty_cache()
                    (
                        slot_f1_log_str,
                        best_slot_f1,
                        best_slot_f1_epoch,
                        es_bad_evals,
                        stopped_early,
                    ) = eval_hooks.evaluate_and_save_slot_f1(
                        epoch_num=epoch_num,
                        total_epochs=total_epochs,
                        raw_model=raw_model,
                        eval_model=callables.eval_model,
                        forward_hold_fn=callables.forward_hold_fn,
                        val_charts=val_charts,
                        experiment=experiment,
                        target_device=target_device,
                        is_tpu=is_tpu,
                        amp_dtype=amp_dtype,
                        val_eval_batch_size=val_eval_batch_size,
                        tpu_pad_buckets=tpu_pad_buckets,
                        writer=writer,
                        best_slot_f1=best_slot_f1,
                        best_slot_f1_epoch=best_slot_f1_epoch,
                        es_bad_evals=es_bad_evals,
                        es_patience=es_patience,
                        best_slot_f1_path=best_slot_f1_path,
                    )
                    if cuda_total_vram_gib is not None:
                        torch.cuda.empty_cache()
                elif cuda_total_vram_gib is not None and (
                    epoch_num == start_epoch + 1
                    or torch.cuda.memory_reserved(target_device)
                    > 0.80 * cuda_total_vram_gib * float(1024**3)
                ):
                    torch.cuda.empty_cache()

                val_s = time.perf_counter() - t_val0
                eval_hooks.log_epoch_diagnostics(
                    epoch_num=epoch_num,
                    total_epochs=total_epochs,
                    mean_train_loss=mean_train_loss,
                    mean_val_loss=mean_val_loss,
                    slot_f1_log_str=slot_f1_log_str,
                    current_lr=current_lr,
                    elapsed=time.perf_counter() - t0,
                    data_s=data_s,
                    gpu_s=gpu_s,
                    val_s=val_s,
                    steps_per_epoch=steps_per_epoch,
                    batch_size=batch_size,
                    target_device=target_device,
                    amp_dtype=amp_dtype,
                    is_compiled=is_compiled,
                    peak_gpu_util_pct=peak_gpu_util_pct,
                    peak_mem_util_pct=peak_mem_util_pct,
                    warned_flags=perf_warned,
                    steady_epoch=steady_epoch,
                    prior_min_steady_gpu_s=min_steady_gpu_s,
                )
                if epoch_num == start_epoch + 1 and cuda_total_vram_gib is not None:
                    # Drop first-epoch TorchInductor compile spike AFTER logging
                    # diagnostics so Ep 2+ [perf-steady] reports steady-state peak.
                    torch.cuda.reset_peak_memory_stats(target_device)
                if epoch_num >= steady_epoch and float(gpu_s) > 0.0:
                    min_steady_gpu_s = (
                        float(gpu_s)
                        if min_steady_gpu_s is None
                        else min(min_steady_gpu_s, float(gpu_s))
                    )

            if backup_every > 0 and (epoch_num % backup_every == 0 or stopped_early):
                if is_tpu:
                    runtime.synchronize(target_device)
                save_ckpt_fn(
                    raw_model,
                    backup_path,
                    extra=eval_hooks.build_backup_extra(
                        epoch_num=epoch_num,
                        global_step=global_step,
                        optimizer=optimizer,
                        ema=ema,
                        is_tpu=is_tpu,
                        best_val_loss=best_val_loss,
                        best_slot_f1=best_slot_f1,
                        best_slot_f1_epoch=best_slot_f1_epoch,
                        es_bad_evals=es_bad_evals,
                    ),
                )

            if stopped_early:
                break
    finally:
        if cuda_prefetch_iter is not None:
            cuda_prefetch_iter.close()
        if prefetch_iter is not None:
            prefetch_iter.close()
        if writer is not None:
            writer.flush()
            writer.close()

    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    if ema is not None:
        ema.apply_shadow(raw_model)

    save_path = output_dir / f"{experiment.run.model_name}.pt"
    save_extra: dict[str, Any] = {
        "epoch": last_completed_epoch,
        "mert_cache_suffix": str(experiment.dataset.mert_cache_suffix),
    }
    if experiment.dataset.secondary_mert_cache_suffix:
        save_extra["secondary_mert_cache_suffix"] = str(
            experiment.dataset.secondary_mert_cache_suffix
        )
    if experiment.dataset.tertiary_mert_cache_suffix:
        save_extra["tertiary_mert_cache_suffix"] = str(
            experiment.dataset.tertiary_mert_cache_suffix
        )
    if experiment.dataset.preserve_primary_layers:
        save_extra["preserve_primary_layers"] = True
    save_ckpt_fn(raw_model, save_path, extra=save_extra)
    print(f"saved {save_path}", flush=True)

    with runtime.eager_compile_scope(enabled=eager_eval_on_compiled):
        eval_hooks.evaluate_final_checkpoints(
            raw_model=raw_model,
            eval_model=callables.eval_model,
            val_charts=val_charts,
            experiment=experiment,
            output_dir=output_dir,
            best_path=best_path,
            best_slot_f1_path=best_slot_f1_path,
            target_device=target_device,
            is_tpu=is_tpu,
            amp_dtype=amp_dtype,
            val_eval_batch_size=val_eval_batch_size,
            tpu_pad_buckets=tpu_pad_buckets,
        )
    return raw_model


__all__ = ["train_placement"]
