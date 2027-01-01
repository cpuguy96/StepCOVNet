"""Model, optimizer, learning-rate schedule, compiler, and worker selection."""

from __future__ import annotations

import os
import sys
from typing import Any

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.nn import deltanet
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import audio_context, config, constants
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models


def build_optimizer(
    model: nn.Module,
    run_config: config.ItgptRunConfig,
) -> torch.optim.Optimizer:
    """Build AdamW (when ``weight_decay > 0``) or Adam matching ITGPT defaults.

    Uses ``eps=1e-7`` for numerical stability in ``Adam`` / ``AdamW``.

    Args:
        model: Model whose parameters will be optimized.
        run_config: Optimizer settings.

    Returns:
        Configured PyTorch optimizer.
    """
    params = [param for param in model.parameters() if param.requires_grad]
    initial_lr = (
        float(run_config.min_learning_rate)
        if run_config.lr_schedule == constants.LR_SCHEDULE_COSINE
        and run_config.warmup_epochs > 0
        else float(run_config.learning_rate)
    )
    fused = runtime.supports_fused_adam(params)
    lr_mult = float(run_config.hold_event_lr_mult)
    param_groups: list[dict[str, Any]] | list[torch.nn.Parameter]
    if lr_mult != 1.0:
        hold_params: list[torch.nn.Parameter] = []
        base_params: list[torch.nn.Parameter] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "hold_event." in name:
                hold_params.append(param)
            else:
                base_params.append(param)
        if hold_params and base_params:
            param_groups = [
                {"params": base_params, "lr": initial_lr, "lr_mult": 1.0},
                {
                    "params": hold_params,
                    "lr": initial_lr * lr_mult,
                    "lr_mult": lr_mult,
                },
            ]
        else:
            param_groups = params
    else:
        param_groups = params
    return pc.build_adam_optimizer(
        param_groups,
        lr=initial_lr,
        weight_decay=float(run_config.weight_decay),
        fused=fused,
    )


def learning_rate_for_step(
    run_config: config.ItgptRunConfig,
    step: int,
) -> float:
    """Return the learning rate for optimizer step ``step``.

    Args:
        run_config: Optimizer and schedule config.
        step: Zero-based global step index.

    Returns:
        Scalar learning rate.
    """
    if run_config.lr_schedule == constants.LR_SCHEDULE_CONSTANT:
        return float(run_config.learning_rate)
    steps_per_epoch = max(1, int(run_config.steps_per_epoch))
    total_steps = int(run_config.epoch) * steps_per_epoch
    warmup_steps = int(run_config.warmup_epochs) * steps_per_epoch
    return runtime.compute_warmup_cosine_lr(
        step,
        peak_lr=float(run_config.learning_rate),
        min_lr=float(run_config.min_learning_rate),
        warmup_steps=warmup_steps,
        total_steps=total_steps,
    )


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Update learning rate across all parameter groups.

    Args:
        optimizer: PyTorch optimizer.
        lr: New base scalar learning rate.
    """
    base_lr = float(lr)
    for group in optimizer.param_groups:
        group["lr"] = base_lr * float(group.get("lr_mult", 1.0))


def _attach_song_progress_policy(
    model: Any,
    run_config: config.ItgptRunConfig,
) -> Any:
    """Attach optional song-progress dropout/eval-neutral flags to a built model."""
    drop_prob = float(run_config.song_progress_dropout_prob)
    eval_neutral = bool(run_config.eval_neutral_song_progress)
    if drop_prob > 0.0:
        model.song_progress_dropout_prob = drop_prob
    if eval_neutral:
        model.eval_neutral_song_progress = True
    return model


def build_model(
    experiment: config.ItgptExperimentConfig,
    *,
    feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
    n_mert_layers: int = 1,
    secondary_feature_dim: int = 0,
    tertiary_feature_dim: int = 0,
    preserve_primary_layers: bool | None = None,
) -> Any:
    """Construct a Stage-1 placement model from an experiment config.

    Dispatches on ``experiment.model.model_arch`` between the legacy
    :class:`ItgptPlacementModel` (``"itgpt"``) and orthogonal families from
    :mod:`stepcovnet.stage1.models.families`.

    Args:
        experiment: Placement experiment config.
        feature_dim: Per-frame feature width when ``audio_feature_type == "mert"``.
        n_mert_layers: Stacked MERT layer count (``1`` disables layer mixing).
        secondary_feature_dim: Optional trailing slice width within
            ``feature_dim`` belonging to a second SSL backbone (``0`` disables).
        tertiary_feature_dim: Optional trailing slice width within
            ``feature_dim`` belonging to a third SSL backbone (``0`` disables).
        preserve_primary_layers: Optional override for
            ``experiment.dataset.preserve_primary_layers``.

    Returns:
        Uncompiled Stage-1 placement model.

    Raises:
        ValueError: If ``model_arch`` is unsupported or incompatible options are
            enabled on legacy ``"itgpt"``.
    """
    m_cfg = experiment.model
    d_cfg = experiment.dataset
    r_cfg = experiment.run
    if (
        float(r_cfg.song_progress_dropout_prob) > 0.0
        or bool(r_cfg.eval_neutral_song_progress)
    ) and str(m_cfg.model_arch) == constants.MODEL_ARCH_ITGPT:
        raise ValueError(
            "song_progress_dropout_prob / eval_neutral_song_progress are not "
            "supported for legacy model_arch='itgpt'; use an arch_families model"
        )
    common_kwargs: dict[str, Any] = {
        "cnn_hidden": m_cfg.cnn_hidden,
        "dropout_rate": m_cfg.dropout_rate,
        "audio_feature_type": d_cfg.audio_feature_type,
        "n_frames_per_beat": d_cfg.n_frames_per_beat,
        "feature_dim": feature_dim,
        "n_mert_layers": n_mert_layers,
        "mert_time_mask_max_frames": m_cfg.mert_time_mask_max_frames,
        "mert_channel_dropout": m_cfg.mert_channel_dropout,
        "mert_time_mask_preserve_downbeat": m_cfg.mert_time_mask_preserve_downbeat,
        "beat_aux_head": m_cfg.beat_aux_head,
        "difficulty_source": d_cfg.difficulty_source,
        "use_song_progress": m_cfg.use_song_progress,
        "use_beat_this_activations": d_cfg.use_beat_this_activations,
        "beat_this_channels": d_cfg.beat_this_channels,
        "hold_event_head": m_cfg.hold_event_head,
        "hold_event_temporal_conv": m_cfg.hold_event_temporal_conv,
        "use_frame_ssl_attention": bool(m_cfg.use_frame_ssl_attention),
        "subslot_offset_head": bool(m_cfg.subslot_offset_head),
    }
    if int(secondary_feature_dim) > 0:
        common_kwargs["secondary_feature_dim"] = int(secondary_feature_dim)
    if int(tertiary_feature_dim) > 0:
        common_kwargs["tertiary_feature_dim"] = int(tertiary_feature_dim)
    resolved_preserve = (
        bool(d_cfg.preserve_primary_layers)
        if preserve_primary_layers is None
        else bool(preserve_primary_layers)
    )
    if resolved_preserve:
        common_kwargs["preserve_primary_layers"] = True
    if bool(m_cfg.fp32_autocast_heads):
        common_kwargs["fp32_autocast_heads"] = True
    if bool(m_cfg.use_struct_bar):
        common_kwargs["use_struct_bar"] = True
    arch_common_kwargs: dict[str, Any] = {
        **common_kwargs,
        "use_audio_context": m_cfg.use_audio_context,
        "use_transient_stream": m_cfg.use_transient_stream,
        "use_acoustic_novelty": m_cfg.use_acoustic_novelty,
        "beat_vocab_size": int(m_cfg.beat_vocab_size),
        "beat_cardinality_head": bool(m_cfg.beat_cardinality_head),
        "beat_transition_head": bool(m_cfg.beat_transition_head),
    }
    if int(m_cfg.transient_dim) != 32:
        arch_common_kwargs["transient_dim"] = int(m_cfg.transient_dim)
    if bool(m_cfg.use_hold_duration_head):
        arch_common_kwargs["use_hold_duration_head"] = True
    if bool(m_cfg.hold_active_head):
        arch_common_kwargs["hold_active_head"] = True
    if bool(m_cfg.jump_event_head):
        arch_common_kwargs["jump_event_head"] = True
    arch = str(m_cfg.model_arch)
    if (
        float(m_cfg.self_cond_prob) > 0.0 or float(m_cfg.self_cond_mask_top_ratio) > 0.0
    ) and arch not in (
        constants.MODEL_ARCH_ITGPT_V2,
        constants.MODEL_ARCH_BIGLA_CONFORMER,
        constants.MODEL_ARCH_DELTANET_CONFORMER,
        constants.MODEL_ARCH_UNET_BIGLA,
        constants.MODEL_ARCH_UNET_DELTANET,
        constants.MODEL_ARCH_STAGE1_AXIAL_2D,
        constants.MODEL_ARCH_STAGE1_SELECTIVE_SSM,
    ):
        raise ValueError(
            "self_cond_prob / self_cond_mask_top_ratio > 0 is only supported for "
            "'itgpt_v2', 'bigla_conformer', 'deltanet_conformer', 'unet_bigla', "
            "'unet_deltanet', 'stage1_axial_2d', and 'stage1_selective_ssm', "
            f"got {arch!r}"
        )
    if m_cfg.use_global_song_style and arch not in (
        constants.MODEL_ARCH_UNET_DELTANET,
        constants.MODEL_ARCH_DELTANET_CONFORMER,
        constants.MODEL_ARCH_STAGE1_AXIAL_2D,
        constants.MODEL_ARCH_BIGLA_CONFORMER,
        constants.MODEL_ARCH_CONFORMER,
        constants.MODEL_ARCH_STAGE1_SELECTIVE_SSM,
    ):
        raise ValueError(
            "use_global_song_style=True is only supported for "
            "'unet_deltanet', 'deltanet_conformer', 'stage1_axial_2d', "
            "'bigla_conformer', 'conformer', and 'stage1_selective_ssm', "
            f"got {arch!r}"
        )
    if m_cfg.use_hierarchical_cascade:
        if d_cfg.difficulty_source != constants.DIFFICULTY_SOURCE_DENSITY:
            raise ValueError(
                "use_hierarchical_cascade=True requires dataset.difficulty_source='density' "
                "(pack-invariant conditioning only), got "
                f"{d_cfg.difficulty_source!r}"
            )
        if arch not in (
            constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU,
            constants.MODEL_ARCH_CONFORMER,
            constants.MODEL_ARCH_BIGLA_CONFORMER,
            constants.MODEL_ARCH_DELTANET_CONFORMER,
            constants.MODEL_ARCH_UNET_BIGLA,
            constants.MODEL_ARCH_UNET_DELTANET,
            constants.MODEL_ARCH_STAGE1_AXIAL_2D,
        ):
            raise ValueError(
                "use_hierarchical_cascade=True is only supported for "
                "'subbeat_unet_bigru', 'conformer', 'bigla_conformer', "
                "'deltanet_conformer', 'unet_bigla', 'unet_deltanet', and "
                f"'stage1_axial_2d', got {arch!r}"
            )
        arch_common_kwargs["use_hierarchical_cascade"] = True
    if m_cfg.use_struct_bar and arch == constants.MODEL_ARCH_ITGPT:
        raise ValueError(
            "use_struct_bar=True is not supported for legacy model_arch='itgpt'; "
            "set model_arch to 'itgpt_v2', 'subbeat_unet_bigru', 'conformer', "
            "'bigla_conformer', 'deltanet_conformer', 'unet_bigla', "
            "'unet_deltanet', 'stage1_axial_2d', or 'stage1_selective_ssm'"
        )
    if arch == constants.MODEL_ARCH_ITGPT:
        if (
            m_cfg.use_audio_context
            or m_cfg.use_transient_stream
            or m_cfg.use_acoustic_novelty
        ):
            raise ValueError(
                "use_audio_context / use_transient_stream / use_acoustic_novelty "
                "are not supported for legacy model_arch='itgpt'; set model_arch to "
                "'itgpt_v2', 'subbeat_unet_bigru', 'conformer', 'bigla_conformer', "
                "'deltanet_conformer', 'unet_bigla', 'unet_deltanet', "
                "'stage1_axial_2d', or 'stage1_selective_ssm'"
            )
        if (
            int(m_cfg.beat_vocab_size) > 0
            or m_cfg.beat_cardinality_head
            or m_cfg.beat_transition_head
        ):
            raise ValueError(
                "beat_vocab_size / beat_cardinality_head / beat_transition_head are not "
                "supported for legacy model_arch='itgpt'"
            )
        return models.build_itgpt_placement_model(
            d_model=m_cfg.d_model,
            n_heads=m_cfg.n_heads,
            n_enc_layers=m_cfg.n_enc_layers,
            max_beats=d_cfg.max_beats,
            **common_kwargs,
        )
    if arch == constants.MODEL_ARCH_ITGPT_V2:
        return _attach_song_progress_policy(
            arch_families.build_arch_model(
                arch,
                d_model=m_cfg.d_model,
                n_heads=m_cfg.n_heads,
                n_enc_layers=m_cfg.n_enc_layers,
                max_beats=d_cfg.max_beats,
                drop_path_rate=m_cfg.drop_path_rate,
                d_skip=int(m_cfg.subbeat_skip_dim),
                use_subbeat_skip=m_cfg.use_subbeat_skip,
                subbeat_skip_multiscale=m_cfg.subbeat_skip_multiscale,
                subbeat_skip_film=m_cfg.subbeat_skip_film,
                chunk_phase_aug_max_shift=int(m_cfg.chunk_phase_aug_max_shift),
                use_rope=m_cfg.use_rope,
                use_abs_pos=m_cfg.use_abs_pos,
                self_cond_prob=float(m_cfg.self_cond_prob),
                self_cond_dropout=float(m_cfg.self_cond_dropout),
                self_cond_mask_top_ratio=float(m_cfg.self_cond_mask_top_ratio),
                **arch_common_kwargs,
            ),
            r_cfg,
        )
    if arch == constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU:
        return _attach_song_progress_policy(
            arch_families.build_arch_model(
                arch,
                d_beat=2 * int(m_cfg.gru_hidden),
                gru_layers=int(m_cfg.n_bigru_layers),
                **arch_common_kwargs,
            ),
            r_cfg,
        )
    if arch == constants.MODEL_ARCH_CONFORMER:
        return _attach_song_progress_policy(
            arch_families.build_arch_model(
                arch,
                d_model=m_cfg.d_model,
                n_heads=m_cfg.n_heads,
                n_layers=m_cfg.n_enc_layers,
                drop_path_rate=m_cfg.drop_path_rate,
                d_skip=int(m_cfg.subbeat_skip_dim),
                use_subbeat_skip=m_cfg.use_subbeat_skip,
                subbeat_skip_multiscale=m_cfg.subbeat_skip_multiscale,
                subbeat_skip_film=m_cfg.subbeat_skip_film,
                use_global_song_style=bool(m_cfg.use_global_song_style),
                **arch_common_kwargs,
            ),
            r_cfg,
        )
    if arch in (
        constants.MODEL_ARCH_BIGLA_CONFORMER,
        constants.MODEL_ARCH_DELTANET_CONFORMER,
    ):
        return _attach_song_progress_policy(
            arch_families.build_arch_model(
                arch,
                d_model=m_cfg.d_model,
                n_heads=m_cfg.n_heads,
                n_layers=m_cfg.n_enc_layers,
                drop_path_rate=m_cfg.drop_path_rate,
                d_skip=int(m_cfg.subbeat_skip_dim),
                conformer_interval=m_cfg.conformer_interval,
                gla_chunk_size=int(m_cfg.gla_chunk_size),
                use_subbeat_skip=m_cfg.use_subbeat_skip,
                subbeat_skip_multiscale=m_cfg.subbeat_skip_multiscale,
                subbeat_skip_film=m_cfg.subbeat_skip_film,
                self_cond_prob=float(m_cfg.self_cond_prob),
                self_cond_dropout=float(m_cfg.self_cond_dropout),
                self_cond_mask_top_ratio=float(m_cfg.self_cond_mask_top_ratio),
                use_global_song_style=bool(m_cfg.use_global_song_style),
                **arch_common_kwargs,
            ),
            r_cfg,
        )
    if arch in (
        constants.MODEL_ARCH_UNET_BIGLA,
        constants.MODEL_ARCH_UNET_DELTANET,
    ):
        unet_extra = (
            {"use_global_song_style": bool(m_cfg.use_global_song_style)}
            if arch == constants.MODEL_ARCH_UNET_DELTANET
            else {}
        )
        return _attach_song_progress_policy(
            arch_families.build_arch_model(
                arch,
                d_beat=m_cfg.d_model,
                n_heads=m_cfg.n_heads,
                n_layers=m_cfg.n_enc_layers,
                drop_path_rate=m_cfg.drop_path_rate,
                conformer_interval=m_cfg.conformer_interval,
                gla_chunk_size=int(m_cfg.gla_chunk_size),
                self_cond_prob=float(m_cfg.self_cond_prob),
                self_cond_dropout=float(m_cfg.self_cond_dropout),
                self_cond_mask_top_ratio=float(m_cfg.self_cond_mask_top_ratio),
                **unet_extra,
                **arch_common_kwargs,
            ),
            r_cfg,
        )
    if arch == constants.MODEL_ARCH_STAGE1_AXIAL_2D:
        return _attach_song_progress_policy(
            arch_families.build_arch_model(
                arch,
                d_model=m_cfg.d_model,
                n_heads=m_cfg.n_heads,
                n_layers=m_cfg.n_enc_layers,
                drop_path_rate=m_cfg.drop_path_rate,
                d_skip=int(m_cfg.subbeat_skip_dim),
                conformer_interval=m_cfg.conformer_interval,
                gla_chunk_size=int(m_cfg.gla_chunk_size),
                use_subbeat_skip=m_cfg.use_subbeat_skip,
                subbeat_skip_multiscale=m_cfg.subbeat_skip_multiscale,
                subbeat_skip_film=m_cfg.subbeat_skip_film,
                self_cond_prob=float(m_cfg.self_cond_prob),
                self_cond_dropout=float(m_cfg.self_cond_dropout),
                self_cond_mask_top_ratio=float(m_cfg.self_cond_mask_top_ratio),
                use_global_song_style=bool(m_cfg.use_global_song_style),
                **arch_common_kwargs,
            ),
            r_cfg,
        )
    if arch == constants.MODEL_ARCH_STAGE1_SELECTIVE_SSM:
        return _attach_song_progress_policy(
            arch_families.build_arch_model(
                arch,
                d_model=m_cfg.d_model,
                n_heads=m_cfg.n_heads,
                n_layers=m_cfg.n_enc_layers,
                drop_path_rate=m_cfg.drop_path_rate,
                d_skip=int(m_cfg.subbeat_skip_dim),
                ssm_d_state=int(m_cfg.ssm_d_state),
                ssm_expand=int(m_cfg.ssm_expand),
                ssm_chunk_size=int(m_cfg.ssm_chunk_size),
                use_subbeat_skip=m_cfg.use_subbeat_skip,
                subbeat_skip_multiscale=m_cfg.subbeat_skip_multiscale,
                subbeat_skip_film=m_cfg.subbeat_skip_film,
                self_cond_prob=float(m_cfg.self_cond_prob),
                self_cond_dropout=float(m_cfg.self_cond_dropout),
                self_cond_mask_top_ratio=float(m_cfg.self_cond_mask_top_ratio),
                use_global_song_style=bool(m_cfg.use_global_song_style),
                **arch_common_kwargs,
            ),
            r_cfg,
        )
    raise ValueError(
        f"Unsupported model_arch {arch!r}; expected one of {constants.MODEL_ARCHES}"
    )


MIN_VRAM_FOR_MICROBATCH_FUSION_GIB = 20.0
MIN_FREE_VRAM_FOR_MICROBATCH_FUSION_GIB = 16.0
MID_VRAM_FUSION_CAP_GIB = 36.0
MAX_MID_VRAM_FUSED_BATCH_SIZE = 4
AXIAL2D_FUSION_LONG_BEATS = 1024
ENV_DISABLE_MICROBATCH_FUSION = "STEPCOVNET_DISABLE_STAGE1_MICROBATCH_FUSION"
ENV_FORCE_AXIAL2D_24G_FUSION = "STEPCOVNET_STAGE1_FUSE_AXIAL2D_24G"


def _is_truthy_env(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def resolve_vram_microbatch_fusion(
    *,
    batch_size: int,
    grad_accum: int,
    steps_per_epoch: int,
    device_type: str,
    is_tpu: bool,
    total_vram_gib: float | None,
    free_vram_gib: float | None = None,
    rdrop_enabled: bool = False,
    amp_dtype: torch.dtype | None = None,
    model_arch: str = "",
    max_beats: int = 0,
    multi_ssl: bool = False,
    disable_env: str | None = None,
    force_axial2d_24g_env: str | None = None,
) -> tuple[int, int, int, int]:
    """Fuse even ``grad_accum`` micro-batches on high-VRAM CUDA GPUs.

    Doubles ``batch_size`` while halving ``gradient_accumulation_steps`` and
    ``steps_per_epoch`` so total samples/epoch and optimizer updates/epoch stay
    exact. Never triggers on CPU/TPU, GPUs with ``< 20 GiB`` total VRAM (e.g.
    T4 / RTX 2080), ``< 16 GiB`` free VRAM, odd ``grad_accum`` /
    ``steps_per_epoch``, R-Drop runs, pure ``fp32`` runs, or when opted out via
    :data:`ENV_DISABLE_MICROBATCH_FUSION`. On mid-VRAM (``< 36 GiB``) GPUs such
    as 22 GiB L4, also fails closed when ``free_vram_gib`` is unknown, caps
    fused ``batch_size`` at ``4``, and skips long multi-SSL ``stage1_axial_2d``
    runs (``max_beats >= 1024``) unless :data:`ENV_FORCE_AXIAL2D_24G_FUSION` is
    enabled.

    Args:
        batch_size: Configured micro-batch size (charts per step).
        grad_accum: Configured ``gradient_accumulation_steps``.
        steps_per_epoch: Configured micro-batches per epoch.
        device_type: Target PyTorch device type string (e.g. ``"cuda"``).
        is_tpu: Whether execution targets TPU/XLA.
        total_vram_gib: Total GPU memory in GiB, or ``None`` if unavailable.
        free_vram_gib: Free GPU memory in GiB from ``mem_get_info``, or ``None``.
        rdrop_enabled: Whether R-Drop KL pairing doubles effective batch size.
        amp_dtype: Active autocast dtype (``None`` or ``torch.float32`` runs in
            pure fp32 and disables fusion).
        model_arch: Stage-1 ``model_arch`` identifier.
        max_beats: Dataset ``max_beats`` cap.
        multi_ssl: Whether secondary or tertiary SSL streams are active.
        disable_env: Optional override for :data:`ENV_DISABLE_MICROBATCH_FUSION`.
        force_axial2d_24g_env: Optional override for
            :data:`ENV_FORCE_AXIAL2D_24G_FUSION`.

    Returns:
        Tuple ``(eff_batch_size, eff_grad_accum, eff_steps_per_epoch, fusion_factor)``.
    """
    bs = max(1, int(batch_size))
    ga = max(1, int(grad_accum))
    spe = max(1, int(steps_per_epoch))
    raw_disable = (
        os.environ.get(ENV_DISABLE_MICROBATCH_FUSION, "")
        if disable_env is None
        else disable_env
    )
    if _is_truthy_env(raw_disable):
        return bs, ga, spe, 1
    if device_type != "cuda" or is_tpu:
        return bs, ga, spe, 1
    if rdrop_enabled or amp_dtype is None or amp_dtype == torch.float32:
        return bs, ga, spe, 1
    if (
        total_vram_gib is None
        or float(total_vram_gib) < MIN_VRAM_FOR_MICROBATCH_FUSION_GIB
    ):
        return bs, ga, spe, 1
    if (
        free_vram_gib is not None
        and float(free_vram_gib) < MIN_FREE_VRAM_FOR_MICROBATCH_FUSION_GIB
    ):
        return bs, ga, spe, 1
    if float(total_vram_gib) < MID_VRAM_FUSION_CAP_GIB:
        if free_vram_gib is None:
            return bs, ga, spe, 1
        if bs * 2 > MAX_MID_VRAM_FUSED_BATCH_SIZE:
            return bs, ga, spe, 1
        raw_force = (
            os.environ.get(ENV_FORCE_AXIAL2D_24G_FUSION, "")
            if force_axial2d_24g_env is None
            else force_axial2d_24g_env
        )
        if (
            str(model_arch) == constants.MODEL_ARCH_STAGE1_AXIAL_2D
            and int(max_beats) >= AXIAL2D_FUSION_LONG_BEATS
            and multi_ssl
            and not _is_truthy_env(raw_force)
        ):
            return bs, ga, spe, 1
    if ga < 2 or ga % 2 != 0 or spe < 2 or spe % 2 != 0:
        return bs, ga, spe, 1
    return bs * 2, ga // 2, spe // 2, 2


_AUTO_AMP_DTYPE: Any = object()


def compile_placement_blocks(
    model: nn.Module,
    *,
    amp_dtype: Any = _AUTO_AMP_DTYPE,
) -> None:
    """Compile repeated Stage-1 blocks in-place with automatic dynamic shapes.

    Selectively compiles ``beat_mert``, ``beat_cnn``, ``early_bpm_film``,
    ``level1``–``level6`` (ITGPT/ITGPT-v2), ``enc24_blocks`` & ``dec24_block``
    (UNet variants), ``sub_frontend``, ``conv_head`` (skipped when fused inside
    ``_compiled_pool_and_onset``), ``subbeat_skip``, ``beat_aux``,
    ``_compiled_pool_and_onset`` on :class:`Stage1Axial2DNet`,
    :class:`Axial2DBlock` sub-beat axial compute (plus ``inter_beat_block`` for
    Conformer/BiGLA, whole-block BiDelta when CUDA ``fla-core`` custom ops are
    active, or ``conv``/``ffn`` submodules when falling back to WY),
    :class:`AdaLNZeroConformerBlock`, :class:`AdaLNZeroBiGLABlock`,
    :class:`AdaLNZeroBiDeltaBlock` (whole block via ``fla-core`` custom ops on
    eligible CUDA hosts, otherwise ``conv``/``ffn``/``_prep``/``_finish`` so
    Inductor never stalls on the dynamic WY fallback loop), and
    ``audio_context`` extractors using ``dynamic=None`` (PyTorch automatic
    dynamic shapes; ``dynamic=True`` on chained ``nn.Module.compile()`` calls
    triggers ``_has_dynamo_dim_marking`` recompile storms). Preserves
    ``state_dict()`` keys for checkpointing and EMA.

    Args:
        model: Placement model whose submodules will be compiled in-place.
        amp_dtype: Optional active AMP dtype (``None`` / ``torch.float32``
            disables whole-block ``fla`` BiDelta compile; omitted auto-resolves
            for CUDA devices).
    """
    first_param = next(model.parameters(), None)
    model_device = (
        first_param.device if first_param is not None else torch.device("cpu")
    )
    if runtime.is_tpu_device(model_device):
        return
    runtime.configure_inductor_for_host()
    torch._dynamo.config.cache_size_limit = max(
        int(torch._dynamo.config.cache_size_limit),
        64,
    )
    if hasattr(torch._dynamo.config, "force_parameter_static_shapes"):
        torch._dynamo.config.force_parameter_static_shapes = False
    pool_onset_impl = getattr(model, "_forward_pool_and_onset_impl", None)
    has_fused_pool_and_onset = callable(pool_onset_impl) and hasattr(
        model, "_compiled_pool_and_onset"
    )
    for single_name in (
        "beat_mert",
        "beat_cnn",
        "early_bpm_film",
        "level1",
        "level2",
        "level3",
        "level4",
        "level5",
        "dec6_block",
        "dec24_block",
        "conv_head",
        "subbeat_skip",
        "beat_aux",
    ):
        if single_name == "conv_head" and has_fused_pool_and_onset:
            continue
        single_mod = getattr(model, single_name, None)
        if isinstance(single_mod, nn.Module):
            single_mod.compile(dynamic=None)
    if (
        has_fused_pool_and_onset
        and getattr(model, "_compiled_pool_and_onset", None) is None
    ):
        model._compiled_pool_and_onset = torch.compile(  # type: ignore[assignment]
            pool_onset_impl,
            dynamic=None,
        )
    for list_name in (
        "level6",
        "enc6_blocks",
        "enc24_blocks",
        "sub_frontend",
    ):
        block_list = getattr(model, list_name, None)
        if isinstance(block_list, nn.ModuleList):
            for block in block_list:
                block.compile(dynamic=None)

    def _compile_bidelta_submodules(
        blk: arch_families.AdaLNZeroBiDeltaBlock,
    ) -> None:
        auto_amp = amp_dtype is _AUTO_AMP_DTYPE
        if (
            blk.delta_fwd.chunk_size == blk.delta_bwd.chunk_size
            and blk.delta_fwd.n_heads == blk.delta_bwd.n_heads
            and blk.delta_fwd.head_dim == blk.delta_bwd.head_dim
            and deltanet.can_compile_bidelta_block_with_fla(
                model_device,
                blk.delta_fwd.head_dim,
                amp_dtype=None if auto_amp else amp_dtype,
                auto_resolve_amp=auto_amp,
            )
        ):
            # Whole-block compile fuses norm + QKV prep + fla custom_op scan +
            # RMSNorm + output gate + Conformer conv + FFN into 1 graph (vs 6).
            # Guard WY fallback with @torch.compiler.disable so seq_len==1 or a
            # later runtime fallback never compiles the dynamic WY while-loop.
            blk.delta_fwd._disable_compiled_wy_fallback = True
            blk.delta_bwd._disable_compiled_wy_fallback = True
            blk.compile(dynamic=None)
            return
        blk.conv.compile(dynamic=None)
        blk.ffn.compile(dynamic=None)
        for branch in (blk.delta_fwd, blk.delta_bwd):
            if getattr(branch, "_compiled_prep", None) is None:
                branch._compiled_prep = torch.compile(branch._prep_impl, dynamic=None)
            if getattr(branch, "_compiled_finish_output", None) is None:
                branch._compiled_finish_output = torch.compile(
                    branch._finish_output_impl, dynamic=None
                )
            # Keep _chunked_wy_deltanet_scan eager: on SM 8.0+ (and SM 7.5 for
            # Dh <= 32 fp16) fla-core runs before _compiled_scan anyway, and when
            # falling back to WY (e.g. SM 7.5 Dh > 32 / bf16) compiling the dynamic
            # Kogge-Stone while-loop triggers ~20x 450 KB AOT graph recompiles
            # (30+ min stall) vs 4.4 ms eager cuBLAS WY.

    blocks = getattr(model, "blocks", None)
    if isinstance(blocks, nn.ModuleList):
        for block in blocks:
            if isinstance(block, arch_families.Axial2DBlock):
                if getattr(block, "_compiled_subbeat_axial_and_pool", None) is None:
                    block._compiled_subbeat_axial_and_pool = torch.compile(
                        block._forward_subbeat_axial_and_pool,
                        dynamic=None,
                    )
                if getattr(block, "_compiled_subbeat_bcast", None) is None:
                    block._compiled_subbeat_bcast = torch.compile(
                        block._forward_subbeat_bcast,
                        dynamic=None,
                    )
                inter_beat = getattr(block, "inter_beat_block", None)
                if isinstance(
                    inter_beat,
                    (
                        arch_families.AdaLNZeroConformerBlock,
                        arch_families.AdaLNZeroBiGLABlock,
                    ),
                ):
                    inter_beat.compile(dynamic=None)
                elif isinstance(inter_beat, arch_families.AdaLNZeroBiDeltaBlock):
                    _compile_bidelta_submodules(inter_beat)
            elif isinstance(
                block,
                (
                    arch_families.AdaLNZeroConformerBlock,
                    arch_families.AdaLNZeroBiGLABlock,
                ),
            ):
                block.compile(dynamic=None)
            elif isinstance(block, arch_families.AdaLNZeroBiDeltaBlock):
                _compile_bidelta_submodules(block)
    transient_stem = getattr(model, "transient_stem", None)
    if isinstance(transient_stem, nn.Module):
        ts_any: Any = transient_stem
        enc_impl = getattr(ts_any, "_encode_with_slot48_impl", None)
        if (
            callable(enc_impl)
            and getattr(ts_any, "_compiled_encode_slot48", None) is None
        ):
            ts_any._compiled_encode_slot48 = torch.compile(enc_impl, dynamic=None)
        delta_impl = getattr(ts_any, "_slot48_logit_delta_impl", None)
        if (
            callable(delta_impl)
            and getattr(ts_any, "_compiled_slot48_logit_delta", None) is None
        ):
            ts_any._compiled_slot48_logit_delta = torch.compile(
                delta_impl, dynamic=None
            )
    hold_event = getattr(model, "hold_event", None)
    if isinstance(hold_event, nn.Module):
        he_any: Any = hold_event
        hold_impl = getattr(he_any, "_forward_full_impl", None)
        if (
            callable(hold_impl)
            and getattr(he_any, "_compiled_forward_full", None) is None
        ):
            he_any._compiled_forward_full = torch.compile(hold_impl, dynamic=None)
        hold_all_impl = getattr(he_any, "_forward_all_impl", None)
        if (
            callable(hold_all_impl)
            and getattr(he_any, "_compiled_forward_all", None) is None
        ):
            he_any._compiled_forward_all = torch.compile(hold_all_impl, dynamic=None)
    for head_name in ("cascade_head", "global_style_refiner"):
        head_mod = getattr(model, head_name, None)
        if isinstance(head_mod, nn.Module):
            h_any: Any = head_mod
            h_impl = getattr(h_any, "_forward_impl", None)
            if callable(h_impl) and getattr(h_any, "_compiled_forward", None) is None:
                h_any._compiled_forward = torch.compile(h_impl, dynamic=None)
    use_ctx = bool(getattr(model, "use_audio_context", False))
    use_nov = bool(getattr(model, "use_acoustic_novelty", False))
    if (
        use_ctx
        and use_nov
        and hasattr(model, "_compiled_extract_audio_context_and_novelty")
    ):
        if getattr(model, "_compiled_extract_audio_context_and_novelty", None) is None:
            model._compiled_extract_audio_context_and_novelty = torch.compile(  # type: ignore[assignment]
                audio_context.extract_audio_context_and_novelty,
                dynamic=None,
            )
    else:
        if (
            use_ctx
            and hasattr(model, "_compiled_extract_audio_context")
            and getattr(model, "_compiled_extract_audio_context", None) is None
        ):
            model._compiled_extract_audio_context = torch.compile(  # type: ignore[assignment]
                audio_context.extract_audio_context,
                dynamic=None,
            )
        if (
            use_nov
            and hasattr(model, "_compiled_extract_acoustic_novelty")
            and getattr(model, "_compiled_extract_acoustic_novelty", None) is None
        ):
            model._compiled_extract_acoustic_novelty = torch.compile(  # type: ignore[assignment]
                audio_context.extract_acoustic_novelty,
                dynamic=None,
            )


def resolve_train_num_workers(
    device: torch.device,
    n_train_charts: int,
    lazy_mert_cache_size: int,
    *,
    platform: str | None = None,
) -> int:
    """Return DataLoader worker count for training charts.

    Disables multiprocessing workers when lazy MERT caching is active or when
    host RAM is below ``36.0 GiB`` (e.g. Colab Standard 12.7 GiB / WSL 15 GiB)
    so forked DataLoader workers do not duplicate multi-GiB in-memory MERT
    tensors and trigger ``SIGKILL (-9)`` OOM.

    Args:
        device: Target PyTorch device.
        n_train_charts: Number of training charts in the split.
        lazy_mert_cache_size: Configured lazy MERT cache size (``0`` disables).
        platform: Optional ``sys.platform`` override (defaults to current host).

    Returns:
        ``2`` on non-Windows CUDA or TPU with ``>= 8`` charts, eager MERT
        loading (``lazy_mert_cache_size <= 0``), and ``>= 36.0 GiB`` RAM (or
        unknown non-Linux RAM); otherwise ``0``.
    """
    active_platform = sys.platform if platform is None else platform
    if (
        device.type in ("cuda", "tpu")
        and active_platform != "win32"
        and n_train_charts >= 8
        and lazy_mert_cache_size <= 0
    ):
        ram_gib = runtime.get_system_ram_gib()
        if ram_gib is not None and ram_gib < 36.0:
            return 0
        return 2
    return 0


def resolve_train_pin_memory(
    device: torch.device,
    lazy_mert_cache_size: int,
    *,
    ram_gib: float | None = None,
) -> bool:
    """Return whether DataLoader should pin CPU host tensors on CUDA.

    Variable-length ``48f`` / Dual-SSL lazy batches run with ``num_workers=0``
    inside a single Python prefetcher thread, where ``pin_memory=True`` forces
    PyTorch's ``CachingHostAllocator`` to retain multi-GiB non-reclaimable
    pinned buffers across padded buckets while adding a synchronous CPU memcpy
    per step (causing severe CPU data stalls even on 52+ GiB high-mem CUDA
    hosts). Disable ``pin_memory`` whenever lazy MERT caching is active on
    CUDA.

    Args:
        device: Target PyTorch device.
        lazy_mert_cache_size: Configured lazy MERT cache size (``0`` disables).
        ram_gib: Deprecated optional host RAM override kept for API
            compatibility.

    Returns:
        ``True`` on CUDA when lazy MERT caching is disabled; ``False``
        otherwise.
    """
    del ram_gib
    if device.type != "cuda":
        return False
    return int(lazy_mert_cache_size) <= 0


def resolve_song_locality_window(
    dataset_config: config.ItgptDatasetConfig,
) -> int:
    """Return bounded song-working-set size ``<= effective_lazy_cache_size``.

    Args:
        dataset_config: ITGPT dataset configuration.

    Returns:
        Maximum unique songs per working-set block, or ``0`` when lazy MERT
        caching is disabled.
    """
    requested = int(dataset_config.lazy_mert_cache_size)
    if requested <= 0:
        return 0
    has_ssd_cache = ddcl_datasets.resolve_beat_mert_cache_dir() is not None
    n_ssl_streams = (
        1
        + int(bool(dataset_config.secondary_mert_cache_suffix))
        + int(bool(dataset_config.tertiary_mert_cache_suffix))
    )
    effective = int(
        ddcl_datasets.effective_lazy_cache_size(
            requested,
            has_ssd_cache=has_ssd_cache,
            n_ssl_streams=n_ssl_streams,
            n_frames_per_beat=dataset_config.n_frames_per_beat,
        )
    )
    if effective <= 1:
        return max(0, effective)
    # On multi-stream lazy runs with >=32-song RAM caches, size each working-set
    # block to <=45% of cache capacity so curr_block + next_block fit together
    # in RAM for true double-buffered prefetching (zero block-boundary stalls).
    if n_ssl_streams >= 2 and effective >= 32:
        return max(1, (effective * 9) // 20)
    # Keep ~12% headroom for songs split across timing subgroups (#t0, #t1).
    return max(1, effective - (effective // 8))


def resolve_song_locality_repeats(
    dataset_config: config.ItgptDatasetConfig,
    n_train_songs: int,
    *,
    song_locality_songs: int = 0,
) -> int:
    """Return in-RAM working-set block repeat count to amortize cold SSL loads.

    When the corpus exceeds the bounded lazy-MERT RAM working set on multi-stream
    or 48-frame SSL runs, iterating each resident song-block ``K > 1`` times
    (reshuffled with fresh random phase/jitter/octave/masking augmentations)
    cuts SSD read bandwidth by ``K``x without shrinking per-batch song diversity.

    Args:
        dataset_config: ITGPT dataset configuration.
        n_train_songs: Unique songs in the training split.
        song_locality_songs: Active song-locality block size (``<= 0`` disables).

    Returns:
        Positive repeat count (``1`` when disabled or corpus fits in RAM LRU).
    """
    if (
        int(dataset_config.lazy_mert_cache_size) <= 0
        or int(song_locality_songs) <= 0
        or int(n_train_songs) <= int(song_locality_songs)
    ):
        return 1
    n_ssl_streams = (
        1
        + int(bool(dataset_config.secondary_mert_cache_suffix))
        + int(bool(dataset_config.tertiary_mert_cache_suffix))
    )
    n_frames = int(dataset_config.n_frames_per_beat)
    if n_ssl_streams >= 3 and n_frames >= 48:
        if int(n_train_songs) >= 16 * int(song_locality_songs):
            return 10
        return 6 if int(n_train_songs) >= 4 * int(song_locality_songs) else 4
    if n_ssl_streams >= 2 and n_frames >= 48:
        if int(n_train_songs) >= 16 * int(song_locality_songs):
            return 10
        return 6 if int(n_train_songs) >= 4 * int(song_locality_songs) else 3
    if n_ssl_streams >= 3:
        return 3
    if n_ssl_streams >= 2 or n_frames >= 48:
        return 2
    return 1


__all__ = [
    "AXIAL2D_FUSION_LONG_BEATS",
    "ENV_DISABLE_MICROBATCH_FUSION",
    "ENV_FORCE_AXIAL2D_24G_FUSION",
    "MAX_MID_VRAM_FUSED_BATCH_SIZE",
    "MID_VRAM_FUSION_CAP_GIB",
    "MIN_FREE_VRAM_FOR_MICROBATCH_FUSION_GIB",
    "MIN_VRAM_FOR_MICROBATCH_FUSION_GIB",
    "build_model",
    "build_optimizer",
    "compile_placement_blocks",
    "learning_rate_for_step",
    "resolve_song_locality_repeats",
    "resolve_song_locality_window",
    "resolve_train_num_workers",
    "resolve_train_pin_memory",
    "resolve_vram_microbatch_fusion",
    "set_optimizer_lr",
]
