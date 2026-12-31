"""Dataset prefetching, LR schedule, optimizer setup, and checkpoints for trainers."""

from __future__ import annotations

import contextlib
import gc
import inspect
import json
import math
import pathlib
import queue
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.core import ood_firewall
from stepcovnet.stage2 import (
    aleatoric_kd,
    config,
    constants,
    datasets,
    models,
    trainers_compile,
)
from stepcovnet.stage2.datasets import aux_pooled_q8
from stepcovnet.stage2.models import factory as model_factory

configure_cuda_cpp_wrapper_for_compile = (
    trainers_compile.configure_cuda_cpp_wrapper_for_compile
)
prewarm_deltanet_fla_for_compile = trainers_compile.prewarm_deltanet_fla_for_compile
restore_inductor_cpp_wrapper = trainers_compile.restore_inductor_cpp_wrapper


def iter_prefetched_batches(
    train_charts: list[datasets.SelectionChart],
    ds_cfg: config.SelectionDatasetConfig,
    rng: np.random.Generator,
    train_weights: np.ndarray,
    *,
    steps_per_epoch: int,
    is_ddcl: bool,
    include_future_rhythm: bool = False,
    include_step_audio: bool = True,
    pool_step_mert: bool = False,
    teacher_bundle: datasets.TeacherKdBundle | None = None,
    phase3_bundle: aleatoric_kd.Phase3DistillBundle | None = None,
    include_motif_v3: bool = False,
    motif_v3_top_k: int | None = None,
    mtp_horizons: int = 0,
    pin_memory: bool,
    prefetch_size: int = 4,
    tpu_bf16_audio: bool = False,
    tpu_bf16_cand: bool = False,
    stage1_dt_jitter_sec: float = 0.0,
    stage1_grid_drop_prob: float = 0.0,
    include_hold_dur_targets: bool = False,
    include_roll_targets: bool = False,
) -> Iterator[dict[str, torch.Tensor]]:
    """Prefetch deterministic CPU batches on a background thread.

    Uses a single producer thread driving ``rng`` sequentially so batch order
    and random draws remain 100% identical to synchronous sampling while
    overlapping CPU window extraction with GPU forward/backward compute.

    Args:
        train_charts: Training charts.
        ds_cfg: Selection dataset configuration.
        rng: NumPy random generator advanced sequentially by the producer.
        train_weights: Step-count-proportional sampling probabilities.
        steps_per_epoch: Number of batches to yield for the epoch.
        is_ddcl: Use ``sample_ddcl_batch`` when True, else ``sample_sequence_batch``.
        include_future_rhythm: Include ``future_rhythm`` features for DDCL.
        include_step_audio: Include per-step raw audio windows in sequence
            batches (disabled for ``ddc_lstm`` unless ``use_ddc_step_mert=True``).
        pool_step_mert: Pre-pool step MERT windows to ``(B, L, 2, D)`` when True.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        phase3_bundle: Optional Phase 3 sparse top-K + JSD distill bundle.
        include_motif_v3: Include Motif v3 candidate tensors when enabled.
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        pin_memory: Pin host tensors for faster async H2D copies on CUDA.
        prefetch_size: Maximum queued batches ahead of the GPU loop.
        tpu_bf16_audio: Pre-cast host audio tensors to ``torch.bfloat16`` inside
            the background worker thread before queuing (saves main-thread TPU
            copy/cast stalls).
        tpu_bf16_cand: Pre-cast host ``motif_cand_feats`` tensors to
            ``torch.bfloat16`` inside the background worker thread before queuing.
        stage1_dt_jitter_sec: Optional Stage-1 onset timestamp jitter std in
            seconds forwarded to ``sample_sequence_batch``.

    Yields:
        dict[str, torch.Tensor]: Batch dictionaries mapping tensor names to host tensors.

    Raises:
        RuntimeError: If the background prefetch thread fails.
    """
    buf: queue.Queue[dict[str, torch.Tensor] | BaseException | None] = queue.Queue(
        maxsize=max(1, int(prefetch_size))
    )
    stop_event = threading.Event()

    def _producer() -> None:
        try:
            for _ in range(int(steps_per_epoch)):
                if stop_event.is_set():
                    break
                raw = (
                    datasets.sample_ddcl_batch(
                        train_charts,
                        ds_cfg,
                        rng,
                        chart_weights=train_weights,
                        include_future_rhythm=include_future_rhythm,
                        teacher_bundle=teacher_bundle,
                        include_motif_v3=include_motif_v3,
                        motif_v3_top_k=motif_v3_top_k,
                        mtp_horizons=mtp_horizons,
                    )
                    if is_ddcl
                    else datasets.sample_sequence_batch(
                        train_charts,
                        ds_cfg,
                        rng,
                        chart_weights=train_weights,
                        include_step_audio=include_step_audio,
                        pool_step_mert=pool_step_mert,
                        teacher_bundle=teacher_bundle,
                        phase3_bundle=phase3_bundle,
                        include_motif_v3=include_motif_v3,
                        motif_v3_top_k=motif_v3_top_k,
                        stage1_dt_jitter_sec=stage1_dt_jitter_sec,
                        stage1_grid_drop_prob=stage1_grid_drop_prob,
                        include_hold_dur_targets=include_hold_dur_targets,
                        include_roll_targets=include_roll_targets,
                        defer_q8_audio=tpu_bf16_audio,
                    )
                )
                tensors: dict[str, torch.Tensor] = {}
                if "step_audio_q8" in raw:
                    q_arr = raw.pop("step_audio_q8")
                    sc_arr = raw.pop("step_audio_q8_scale")
                    blk = int(raw.pop("step_audio_q8_block").item())
                    t_aud = aux_pooled_q8.dequantize_q8_to_tensor(
                        q_arr, sc_arr, blk, dtype=torch.bfloat16
                    )
                    if pin_memory:
                        t_aud = t_aud.pin_memory()
                    tensors["step_audio"] = t_aud
                for k, v in raw.items():
                    t = torch.from_numpy(v)
                    if (
                        tpu_bf16_audio
                        and k in ("step_audio", "past_audio", "future_audio")
                    ) or (tpu_bf16_cand and k == "motif_cand_feats"):
                        t = t.to(dtype=torch.bfloat16)
                    if pin_memory:
                        t = t.pin_memory()
                    tensors[k] = t
                buf.put(tensors)
        except BaseException as exc:  # pragma: no cover - propagated to caller
            buf.put(exc)
        finally:
            buf.put(None)

    worker = threading.Thread(target=_producer, daemon=True)
    worker.start()
    try:
        while True:
            item = buf.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise RuntimeError("Batch prefetch worker failed") from item
            yield item
    finally:
        stop_event.set()
        while not buf.empty():
            with contextlib.suppress(queue.Empty):
                buf.get_nowait()
        worker.join(timeout=5.0)


def resolve_steps_per_epoch(
    train_charts: list[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
) -> int:
    """Determine optimizer steps per epoch when ``steps_per_epoch == 0``.

    Args:
        train_charts: Loaded training charts.
        experiment: Full selection experiment configuration.

    Returns:
        Positive integer number of optimizer steps per epoch.
    """
    if experiment.run.steps_per_epoch > 0:
        return int(experiment.run.steps_per_epoch)
    total_steps = sum(c.n_steps for c in train_charts)
    bs = int(experiment.dataset.batch_size)
    if experiment.model.model_type in constants.DDCL_MODEL_TYPES:
        return max(1, min(400, math.ceil(total_steps / max(1, bs))))
    ctx = int(experiment.dataset.context_len)
    est_windows = max(len(train_charts), math.ceil(total_steps / max(1, ctx)))
    return max(1, math.ceil(est_windows / max(1, bs)))


def cosine_lr(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
) -> float:
    """Compute warmup + cosine LR for 0-based ``epoch``.

    Args:
        epoch: Zero-based epoch index.
        total_epochs: Total scheduled training epochs.
        base_lr: Peak learning rate after warmup.
        min_lr: Minimum learning rate at the end of cosine decay.
        warmup_epochs: Number of linear warmup epochs.

    Returns:
        Learning rate for ``epoch``.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(warmup_epochs)
    span = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, float(epoch - warmup_epochs) / float(span)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def load_init_weights(model: nn.Module, init_weights_path: str) -> None:
    """Load pretrained checkpoint weights into ``model`` for fine-tuning/transfer.

    Loads exact weights when all keys and tensor shapes match; otherwise loads
    all shape-compatible tensors with ``strict=False`` so aux/projection
    dimension changes across transfer configs initialize cleanly.

    Args:
        model: Target selection model before device move, compile, or EMA.
        init_weights_path: Path to a saved ``stepcovnet_selection_v1`` checkpoint.

    Raises:
        FileNotFoundError: If ``init_weights_path`` does not exist.
        ValueError: If zero compatible parameters match ``model``.
    """
    init_path = pathlib.Path(init_weights_path)
    if not init_path.is_file():
        raise FileNotFoundError(f"init_weights_path checkpoint not found: {init_path}")
    loaded_m, _loaded_cfg, _extra = models.load_selection_checkpoint(
        init_path, device="cpu"
    )
    src_state = loaded_m.state_dict()
    target_state = model.state_dict()
    if src_state.keys() == target_state.keys() and all(
        src_state[k].shape == target_state[k].shape for k in target_state
    ):
        model.load_state_dict(src_state, strict=True)
        print(
            f"[selection] init_weights exact load from {init_path} "
            f"({len(src_state)} tensors)",
            flush=True,
        )
        return

    compatible: dict[str, torch.Tensor] = {}
    skipped_shape: list[str] = []
    skipped_extra: list[str] = []
    for key, val in src_state.items():
        if key not in target_state:
            skipped_extra.append(key)
        elif target_state[key].shape != val.shape:
            skipped_shape.append(key)
        else:
            compatible[key] = val
    if not compatible:
        raise ValueError(
            f"No compatible tensors found in init_weights checkpoint: {init_path}"
        )
    missing_keys = [k for k in target_state if k not in compatible]
    model.load_state_dict(compatible, strict=False)
    print(
        f"[selection] init_weights partial load from {init_path}: "
        f"loaded={len(compatible)}/{len(target_state)} "
        f"shape_mismatch={len(skipped_shape)} "
        f"extra_ckpt={len(skipped_extra)} "
        f"uninitialized={len(missing_keys)}",
        flush=True,
    )


def build_adamw_optimizer(
    model: nn.Module,
    run_cfg: config.SelectionRunConfig,
    target_device: torch.device,
) -> torch.optim.AdamW:
    """Construct ``AdamW`` using ``fused=True`` on CUDA or ``foreach=True`` on CUDA/TPU."""
    params = [p for p in model.parameters() if p.requires_grad]
    base_kwargs: dict[str, Any] = {
        "lr": float(run_cfg.learning_rate),
        "weight_decay": float(run_cfg.weight_decay),
    }
    if target_device.type in ("cuda", "tpu"):
        sig_params = inspect.signature(torch.optim.AdamW.__init__).parameters
        if target_device.type == "cuda":
            all_cuda_fp = bool(params) and all(
                p.is_cuda and p.is_floating_point() for p in params
            )
            if "fused" in sig_params and all_cuda_fp:
                try:
                    return torch.optim.AdamW(params, **base_kwargs, fused=True)
                except (RuntimeError, TypeError):
                    pass
        if "foreach" in sig_params:
            try:
                return torch.optim.AdamW(params, **base_kwargs, foreach=True)
            except (RuntimeError, TypeError):
                pass
    return torch.optim.AdamW(params, **base_kwargs)


should_tpu_sync_step = runtime.should_tpu_sync_step


def load_validated_teacher_bundle(
    train_charts: list[datasets.SelectionChart],
    run_cfg: config.SelectionRunConfig,
) -> datasets.TeacherKdBundle | None:
    """Load offline teacher KD logits when enabled and validate chart alignment.

    Args:
        train_charts: Loaded training charts.
        run_cfg: Selection run configuration.

    Returns:
        Loaded :class:`datasets.TeacherKdBundle`, or ``None`` when ``kd_kl_weight <= 0``.

    Raises:
        ValueError: If ``kd_teacher_logits_path`` is missing, zero charts match,
            or any chart step count disagrees with the cached bundle.
    """
    if float(run_cfg.kd_kl_weight) <= 0.0:
        return None
    if not run_cfg.kd_teacher_logits_path:
        raise ValueError(
            "kd_teacher_logits_path must be non-empty when kd_kl_weight > 0"
        )
    teacher_bundle = datasets.load_teacher_kd_bundle(run_cfg.kd_teacher_logits_path)
    matched_kd = 0
    for chart in train_charts:
        kd_entry = teacher_bundle.get(chart.song_key, chart.difficulty)
        if kd_entry is not None:
            if kd_entry.n_steps != chart.n_steps:
                raise ValueError(
                    f"KD step count mismatch for ({chart.song_key}, "
                    f"{chart.difficulty}): chart has {chart.n_steps}, "
                    f"teacher bundle has {kd_entry.n_steps}"
                )
            matched_kd += 1
    if matched_kd == 0:
        raise ValueError(
            "No training charts matched teacher KD bundle: "
            f"{run_cfg.kd_teacher_logits_path}"
        )
    print(
        f"[selection] teacher KD bundle: matched {matched_kd}/{len(train_charts)} "
        f"train charts (top_k={teacher_bundle.top_k}, k4_tta={teacher_bundle.k4_tta}, "
        f"T={run_cfg.kd_temperature}, weight={run_cfg.kd_kl_weight})",
        flush=True,
    )
    return teacher_bundle


def build_aleatoric_kd_config(
    run_cfg: config.SelectionRunConfig,
) -> aleatoric_kd.AleatoricKdConfig:
    """Construct :class:`aleatoric_kd.AleatoricKdConfig` from ``run_cfg``."""
    return aleatoric_kd.AleatoricKdConfig(
        w_kd_min=run_cfg.aleatoric_kd_w_min,
        w_kd_base=run_cfg.aleatoric_kd_w_base,
        w_kd_max=run_cfg.aleatoric_kd_w_max,
        w_tot_drop=run_cfg.aleatoric_kd_w_tot_drop,
        t_kd_min=run_cfg.aleatoric_kd_t_min,
        t_kd_max=run_cfg.aleatoric_kd_t_max,
        gt_anchor_min=run_cfg.aleatoric_kd_gt_anchor_min,
        polyloss_eps=run_cfg.polyloss_eps,
        label_smoothing=run_cfg.label_smoothing,
    )


def load_validated_phase3_bundle(
    train_charts: list[datasets.SelectionChart],
    run_cfg: config.SelectionRunConfig,
    *,
    is_ddcl: bool = False,
) -> aleatoric_kd.Phase3DistillBundle | None:
    """Load Phase 3 sparse distill bundle and enforce Blind OOD firewall + alignment.

    Args:
        train_charts: Loaded training charts.
        run_cfg: Selection run configuration.
        is_ddcl: True when training a DDCL model (currently unsupported).

    Returns:
        Loaded :class:`aleatoric_kd.Phase3DistillBundle`, or ``None`` when
        ``use_aleatoric_kd`` is False.

    Raises:
        ValueError: If DDCL is requested, path is empty, zero charts match, or
            any chart step count disagrees with the cached bundle.
    """
    if not run_cfg.use_aleatoric_kd:
        return None
    if is_ddcl:
        raise ValueError(
            "use_aleatoric_kd=True is currently supported for sequence models only"
        )
    if not run_cfg.kd_teacher_logits_path:
        raise ValueError(
            "kd_teacher_logits_path must be non-empty when use_aleatoric_kd=True"
        )
    ood_firewall.assert_inner_search_allowed(
        run_cfg.kd_teacher_logits_path,
        allow_outer_promotion_gate=False,
        context="phase3_aleatoric_kd",
    )
    bundle = aleatoric_kd.load_phase3_distill_bundle(run_cfg.kd_teacher_logits_path)
    if bundle.n_classes != constants.N_ARROW_CLASSES:
        raise ValueError(
            f"Phase 3 KD n_classes must be {constants.N_ARROW_CLASSES}, "
            f"got {bundle.n_classes}"
        )
    if not 1 <= bundle.top_k <= bundle.n_classes:
        raise ValueError(
            f"Phase 3 KD top_k must be in [1, {bundle.n_classes}], got {bundle.top_k}"
        )
    for manifest in bundle.source_manifests:
        ood_firewall.assert_inner_search_allowed(
            manifest,
            allow_outer_promotion_gate=False,
            context="phase3_aleatoric_kd.source_manifests",
        )
    for song_key in sorted({sk for sk, _ in bundle.charts}):
        ood_firewall.assert_inner_search_allowed_song_key(
            song_key,
            allow_outer_promotion_gate=False,
            context="phase3_aleatoric_kd.charts",
        )
    matched = 0
    for chart in train_charts:
        entry = bundle.get(chart.song_key, chart.difficulty)
        if entry is not None:
            if entry.n_steps != chart.n_steps:
                raise ValueError(
                    f"Phase 3 KD step count mismatch for ({chart.song_key}, "
                    f"{chart.difficulty}): chart has {chart.n_steps}, "
                    f"bundle has {entry.n_steps}"
                )
            exp_sparse = (entry.n_steps, bundle.top_k)
            if (
                entry.top_k_indices.shape != exp_sparse
                or entry.top_k_probs.shape != exp_sparse
                or entry.jsd.shape != (entry.n_steps,)
                or entry.entropy.shape != (entry.n_steps,)
            ):
                raise ValueError(
                    f"Phase 3 KD shape mismatch for ({chart.song_key}, "
                    f"{chart.difficulty}): expected sparse {exp_sparse} and "
                    f"jsd/entropy ({entry.n_steps},)"
                )
            matched += 1
    if matched == 0:
        raise ValueError(
            "No training charts matched Phase 3 distill bundle: "
            f"{run_cfg.kd_teacher_logits_path}"
        )
    print(
        f"[selection] phase3 aleatoric KD bundle: matched {matched}/{len(train_charts)} "
        f"train charts (top_k={bundle.top_k}, n_teachers={bundle.n_teachers}, "
        f"jsd_p95={bundle.jsd_p95:.4f}, k4_tta={bundle.k4_tta}, "
        f"meta_stacker={bundle.meta_stacker_used})",
        flush=True,
    )
    return bundle


def save_resume_checkpoint(
    resume_path: pathlib.Path,
    *,
    epoch_num: int,
    global_step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    target_device: torch.device,
    is_tpu: bool,
    best_val_loss: float,
    best_val_acc: float,
    plateau_bad_evals: int,
    es_bad_evals: int,
    ema: Any | None = None,
    use_dual_ema: bool = False,
    best_ema_val_loss: float = float("inf"),
    best_ema_val_acc: float = -1.0,
) -> None:
    """Persist resumable training state (model, optimizer, EMA, counters)."""
    if is_tpu:
        runtime.synchronize(target_device)
    resume_payload: dict[str, Any] = {
        "epoch": epoch_num,
        "global_step": global_step,
        "model": runtime.to_cpu_state(model.state_dict())
        if is_tpu
        else model.state_dict(),
        "optimizer": runtime.to_cpu_state(optimizer.state_dict())
        if is_tpu
        else optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "plateau_bad_evals": plateau_bad_evals,
        "es_bad_evals": es_bad_evals,
    }
    if ema is not None:
        resume_payload["ema"] = ema.state_dict()
        if use_dual_ema:
            resume_payload["best_ema_val_loss"] = best_ema_val_loss
            resume_payload["best_ema_val_acc"] = best_ema_val_acc
    model_factory.atomic_torch_save(resume_payload, resume_path)
    del resume_payload
    gc.collect()


def save_final_checkpoints_and_summary(
    out_dir: pathlib.Path,
    *,
    model: nn.Module,
    experiment: config.SelectionExperimentConfig,
    last_completed_epoch: int,
    best_val_loss: float,
    best_val_acc: float,
    best_report: dict[str, Any],
    stopped_early: bool,
    ema: Any | None = None,
    use_dual_ema: bool = False,
    best_ema_val_loss: float = float("inf"),
    best_ema_val_acc: float = -1.0,
) -> dict[str, Any]:
    """Save final ``last.pt`` / ``last_ema.pt`` checkpoints and ``val_metrics.json``."""
    if ema is not None and not use_dual_ema:
        ema.apply_shadow(model)
    models.save_selection_checkpoint(
        model,
        experiment,
        out_dir / "last.pt",
        extra={"epoch": last_completed_epoch},
    )
    if ema is not None and not use_dual_ema:
        ema.restore(model)
    if ema is not None and use_dual_ema:
        with ema.average_parameters(model):
            models.save_selection_checkpoint(
                model,
                experiment,
                out_dir / "last_ema.pt",
                extra={"epoch": last_completed_epoch, "ema": True},
            )

    summary: dict[str, Any] = {
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "best_report": best_report,
        "output_dir": str(out_dir),
        "epochs_completed": last_completed_epoch,
        "early_stopped": stopped_early,
    }
    if use_dual_ema:
        summary["best_ema_val_loss"] = best_ema_val_loss
        summary["best_ema_val_acc"] = best_ema_val_acc
    with (out_dir / "val_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return summary


__all__ = [
    "build_adamw_optimizer",
    "build_aleatoric_kd_config",
    "configure_cuda_cpp_wrapper_for_compile",
    "cosine_lr",
    "iter_prefetched_batches",
    "load_init_weights",
    "load_validated_phase3_bundle",
    "load_validated_teacher_bundle",
    "prewarm_deltanet_fla_for_compile",
    "resolve_steps_per_epoch",
    "restore_inductor_cpp_wrapper",
    "save_final_checkpoints_and_summary",
    "save_resume_checkpoint",
    "should_tpu_sync_step",
]
