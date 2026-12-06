"""PyTorch training loop for Stage-2 step selection (DDC, DDCL, ITGPT)."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import pathlib
import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    losses,
    models,
)


def _iter_prefetched_batches(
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
    include_motif_v3: bool = False,
    motif_v3_top_k: int | None = None,
    mtp_horizons: int = 0,
    pin_memory: bool,
    prefetch_size: int = 4,
    tpu_bf16_audio: bool = False,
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
        include_motif_v3: Include Motif v3 candidate tensors when enabled.
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        pin_memory: Pin host tensors for faster async H2D copies on CUDA.
        prefetch_size: Maximum queued batches ahead of the GPU loop.
        tpu_bf16_audio: Pre-cast host audio tensors to ``torch.bfloat16`` inside
            the background worker thread before queuing (saves main-thread TPU
            copy/cast stalls).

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
                        include_motif_v3=include_motif_v3,
                        motif_v3_top_k=motif_v3_top_k,
                    )
                )
                tensors: dict[str, torch.Tensor] = {}
                for k, v in raw.items():
                    t = torch.from_numpy(v)
                    if tpu_bf16_audio and k in (
                        "step_audio",
                        "past_audio",
                        "future_audio",
                    ):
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
            try:
                buf.get_nowait()
            except queue.Empty:
                break
        worker.join(timeout=5.0)


def _resolve_steps_per_epoch(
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


def _cosine_lr(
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


def _load_init_weights(model: nn.Module, init_weights_path: str) -> None:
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


def _build_adamw_optimizer(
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


def _should_tpu_sync_step(
    step_idx: int,
    steps_per_epoch: int,
    sync_every_steps: int,
) -> bool:
    """Return True when step ``step_idx`` (1-based) should emit a TPU sync barrier."""
    eff = max(1, int(sync_every_steps))
    return (int(step_idx) % eff == 0) or (int(step_idx) >= int(steps_per_epoch))


def _compile_step_tail_fn(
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


def _compute_loss_tail_impl(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scalar selection loss and step-0 CE from model logits."""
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
    if panel_aux_w > 0.0:
        t_loss = t_loss + panel_aux_w * losses.selection_panel_marginal_ce(
            logits, targets_t
        )
    if note_kind_aux_w > 0.0:
        t_loss = t_loss + note_kind_aux_w * losses.selection_note_kind_marginal_ce(
            logits,
            targets_t,
            class_weights=note_kind_class_weights,
        )
    if kd_w > 0.0 and teacher_probs_t is not None:
        t_loss = t_loss + kd_w * losses.selection_kd_kl(
            logits,
            teacher_probs_t,
            targets_t,
            temperature=kd_temperature,
        )
    return t_loss, s0_loss


def _compute_rdrop_tail_impl(
    logits1: torch.Tensor,
    logits2_raw: torch.Tensor,
    kl_targets: torch.Tensor,
    cls_perm: torch.Tensor | None,
    rdrop_w: float,
) -> torch.Tensor:
    """Compute optionally un-mirrored K4-RDrop KL penalty."""
    logits2 = logits2_raw[..., cls_perm] if cls_perm is not None else logits2_raw
    return rdrop_w * losses.selection_rdrop_kl(logits1, logits2, kl_targets)


class _K4BatchMirror:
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


def _forward_step_loss(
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
        _compute_loss_tail_impl
    ),
    rdrop_dedup_audio: bool = False,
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
        mc_cfg: Model configuration.
        run_cfg: Run configuration.
        global_step: Current global optimizer step.
        total_opt_steps: Total planned optimizer steps.

    Returns:
        Tuple ``(logits, total_loss, step0_loss)``.
    """
    panel_aux_w = float(run_cfg.panel_aux_loss_weight)
    cand_kw = motif_cand_kwargs or {}
    polyloss_eps = float(run_cfg.polyloss_eps)
    fut_logits: list[torch.Tensor] | None = None
    fut_targets_arg: torch.Tensor | None = None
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
        fut_targets_arg = future_targets_t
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
    t_loss, s0_loss = loss_tail_fn(
        out["logits"],
        targets_t,
        future_logits=fut_logits,
        future_targets_t=fut_targets_arg,
        horizon_weights=h_weights,
        vq_loss=vq_loss_t,
        label_smoothing=run_cfg.label_smoothing,
        polyloss_eps=polyloss_eps,
        logit_bias_t=logit_bias_t,
        panel_aux_w=panel_aux_w,
        note_kind_aux_w=float(run_cfg.note_kind_aux_loss_weight),
        note_kind_class_weights=run_cfg.note_kind_class_weights or None,
        kd_w=float(run_cfg.kd_kl_weight),
        teacher_probs_t=teacher_probs_t,
        kd_temperature=run_cfg.kd_temperature,
    )
    return out["logits"], t_loss, s0_loss


def _resolve_train_valid_mask(
    batch: dict[str, torch.Tensor],
    *,
    need_valid: bool,
    is_tpu: bool,
    target_device: torch.device,
) -> torch.Tensor | None:
    """Transfer ``valid_mask`` only when needed, skipping unpadded CUDA batches.

    Args:
        batch: Collated CPU batch dictionary containing ``"valid_mask"``.
        need_valid: Whether the active model uses ``valid_mask``.
        is_tpu: True when executing on TPU/XLA (keeps mask to avoid recompiles).
        target_device: Target accelerator device.

    Returns:
        Mask tensor moved to ``target_device``, or ``None`` when unneeded or
        all tokens are valid on a non-TPU device.
    """
    if not need_valid:
        return None
    vm = batch["valid_mask"]
    if not is_tpu and bool(vm.all()):
        return None
    return vm.to(target_device, non_blocking=True)


def train_selection(
    experiment: config.SelectionExperimentConfig,
    *,
    device: str | torch.device | None = None,
    precision: str | None = None,
    compile_model: bool = False,
) -> dict[str, Any]:
    """Train a Stage-2 step selection model and save checkpoints + val metrics.

    Args:
        experiment: Full selection experiment configuration.
        device: Target device (``"auto"``, ``"cuda"``, ``"cpu"``, ...).
        precision: Optional precision override (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        compile_model: Enable ``torch.compile`` on the training model.

    Returns:
        Summary dictionary with best validation metrics and checkpoint paths.
    """
    run_cfg = experiment.run
    ds_cfg = experiment.dataset
    mc_cfg = experiment.model

    runtime.set_seed(run_cfg.seed)
    target_device = runtime.resolve_device(device)
    is_tpu = runtime.is_tpu_device(target_device)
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
    train_weights = datasets.chart_sampling_weights(train_charts)

    teacher_bundle: datasets.TeacherKdBundle | None = None
    if float(run_cfg.kd_kl_weight) > 0.0:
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

    is_ddcl = mc_cfg.model_type in constants.DDCL_MODEL_TYPES
    is_itgpt = mc_cfg.model_type in (
        constants.MODEL_TYPE_ITGPT,
        constants.MODEL_TYPE_GLA,
        constants.MODEL_TYPE_K4_GLA,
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
        and (is_ddcl or use_ddc_step_mert or pool_seq_mert)
    )
    datasets.precompute_selection_aux(
        train_charts,
        ds_cfg,
        include_motif_v3=include_motif_v3,
        motif_v3_top_k=motif_v3_k,
        include_ddcl_mert_pooled=include_ddcl_pooled,
    )
    if val_charts:
        val_prewarm_cfg = dataclasses.replace(ds_cfg, mirror_augment=False)
        datasets.precompute_selection_aux(
            val_charts,
            val_prewarm_cfg,
            include_motif_v3=include_motif_v3,
            motif_v3_top_k=motif_v3_k,
            include_ddcl_mert_pooled=include_ddcl_pooled,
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
        _load_init_weights(model, run_cfg.init_weights_path)
    runtime.prepare_model_for_tpu(model, target_device)
    model.to(target_device)

    eff_compile = bool(compile_model or run_cfg.compile_model)
    try:
        train_model = runtime.compile_for_device(
            model,
            target_device,
            enable=eff_compile,
            mode=run_cfg.compile_mode,
        )
    except (RuntimeError, TypeError) as exc:
        print(
            f"[WARN] torch.compile failed on {target_device}; "
            f"falling back to eager ({exc})",
            flush=True,
        )
        train_model = model
    if is_tpu and mc_cfg.model_type in (
        constants.MODEL_TYPE_ITGPT,
        constants.MODEL_TYPE_GLA,
        constants.MODEL_TYPE_K4_GLA,
        constants.MODEL_TYPE_K4_ITGPT,
        *constants.DDCL_MODEL_TYPES,
    ):
        eval_model = runtime.compile_for_device(model, target_device)
    else:
        # Keep CUDA validation eager: forward-only eval runs in seconds eager,
        # whereas dynamic=True triggers up to 8x full-graph recompiles across
        # variable val lengths (up to 30m on GLA n_chunks unrolls).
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
    optimizer = _build_adamw_optimizer(model, run_cfg, target_device)

    log_dir = pathlib.Path(run_cfg.log_dir) if run_cfg.log_dir else out_dir / "tb"
    writer = runtime.create_summary_writer(log_dir)

    steps_per_epoch = _resolve_steps_per_epoch(train_charts, experiment)
    total_opt_steps = int(run_cfg.epoch) * steps_per_epoch

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_ema_val_loss = float("inf")
    best_ema_val_acc = -1.0
    plateau_bad_evals = 0
    es_bad_evals = 0
    best_report: dict[str, Any] = {}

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
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        best_val_acc = float(state.get("best_val_acc", -1.0))
        best_ema_val_loss = float(state.get("best_ema_val_loss", float("inf")))
        best_ema_val_acc = float(state.get("best_ema_val_acc", -1.0))
        plateau_bad_evals = int(state.get("plateau_bad_evals", 0))
        es_bad_evals = int(state.get("es_bad_evals", 0))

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
    pin_mem = target_device.type == "cuda"
    tpu_sync_every = max(1, int(run_cfg.tpu_sync_every_steps))
    compile_tail = bool(is_tpu and run_cfg.tpu_compile_step_tail)
    # ProphetNet horizons > 1 passes step-varying Python float weights to
    # _compute_loss_tail_impl, causing Dynamo/XLA recompiles on every step.
    compile_loss_tail = bool(
        compile_tail and not (is_itgpt and int(mc_cfg.prophetnet_horizons) > 1)
    )
    if float(run_cfg.note_kind_aux_loss_weight) > 0.0:
        first_param = next(model.parameters(), None)
        losses._get_note_kind_tables(
            first_param.device if first_param is not None else target_device
        )
    loss_tail_fn = _compile_step_tail_fn(
        _compute_loss_tail_impl, target_device, enable=compile_loss_tail
    )
    rdrop_tail_fn = _compile_step_tail_fn(
        _compute_rdrop_tail_impl, target_device, enable=compile_tail
    )
    rdrop_w = float(run_cfg.rdrop_kl_weight)
    if rdrop_w > 0.0 and not run_cfg.fuse_rdrop_batch:
        print(
            "[PERF WARNING] rdrop_kl_weight > 0 with fuse_rdrop_batch=False "
            "(running 2 separate forward/backward passes per step; set "
            "run.fuse_rdrop_batch=true for faster training).",
            flush=True,
        )
    k4_mirror = (
        _K4BatchMirror(ds_cfg, target_device)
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

    last_completed_epoch = start_epoch
    stopped_early = False
    perf_warned: set[str] = set()
    try:
        for epoch in range(start_epoch, int(run_cfg.epoch)):
            last_completed_epoch = epoch + 1
            t0 = time.perf_counter()
            if run_cfg.lr_schedule == constants.LR_SCHEDULE_COSINE:
                lr_now = _cosine_lr(
                    epoch,
                    int(run_cfg.epoch),
                    float(run_cfg.learning_rate),
                    float(run_cfg.min_lr),
                    int(run_cfg.warmup_epochs),
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

            train_model.train()
            tr_total_acc = torch.zeros((), dtype=torch.float32, device=target_device)
            tr_ce_acc = torch.zeros((), dtype=torch.float32, device=target_device)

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
                include_motif_v3=include_motif_v3,
                motif_v3_top_k=motif_v3_k,
                mtp_horizons=eff_mtp_horizons,
                pin_memory=pin_mem,
                prefetch_size=6 if is_tpu else 4,
                tpu_bf16_audio=bool(is_tpu and amp_dtype == torch.bfloat16),
            )
            data_s = 0.0
            gpu_s = 0.0
            t_wait0 = time.perf_counter()
            with runtime.GpuUtilSampler(
                target_device, enabled=((epoch + 1) == 2)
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

                    step_aux_t = aux_t
                    if is_itgpt and mc_cfg.history_dropout_max > 0.0:
                        warm = max(1, int(mc_cfg.history_dropout_warmup_steps))
                        drop_p = float(mc_cfg.history_dropout_max) * min(
                            1.0, float(global_step) / float(warm)
                        )
                        if drop_p > 0.0 and int(prev_t.shape[1]) > 1:
                            drop_mask = (
                                torch.rand(prev_t.shape, device=target_device) < drop_p
                            )
                            drop_mask[:, 0] = False
                            drop_mask = drop_mask & (prev_t != constants.START_TOKEN_ID)
                            prev_t = prev_t.masked_fill(
                                drop_mask, constants.START_TOKEN_ID
                            )
                            step_aux_t = aux_t.masked_fill(drop_mask.unsqueeze(-1), 0.0)
                            if "motif_cand_feats" in motif_cand_kwargs:
                                motif_cand_kwargs["motif_cand_feats"] = (
                                    motif_cand_kwargs["motif_cand_feats"].masked_fill(
                                        drop_mask[:, :, None, None], 0.0
                                    )
                                )
                                motif_cand_kwargs["motif_cand_valid"] = (
                                    motif_cand_kwargs["motif_cand_valid"]
                                    & (~drop_mask.unsqueeze(-1))
                                )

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
                    valid_t = _resolve_train_valid_mask(
                        batch,
                        need_valid=need_valid,
                        is_tpu=is_tpu,
                        target_device=target_device,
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
                    teacher_probs_t = (
                        batch["teacher_probs"].to(target_device, non_blocking=True)
                        if "teacher_probs" in batch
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

                    optimizer.zero_grad(set_to_none=True)
                    with runtime.autocast_context(target_device, amp_dtype):
                        if rdrop_w > 0.0:
                            if k4_mirror is not None:
                                m_rdrop = int(rdrop_rng.integers(1, 4))
                                prev_t2 = k4_mirror.tok_perms[m_rdrop][
                                    prev_t.clamp(0, constants.VOCAB_SIZE - 1)
                                ]
                                aux_t2 = k4_mirror.mirror_aux(aux_t, m_rdrop)
                                step_aux_t2 = (
                                    aux_t2
                                    if step_aux_t is aux_t
                                    else k4_mirror.mirror_aux(step_aux_t, m_rdrop)
                                )
                                targets_t2 = k4_mirror.mirror_targets(
                                    targets_t, m_rdrop
                                )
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
                                cand_kw2 = k4_mirror.mirror_motif_cands(
                                    motif_cand_kwargs, m_rdrop
                                )
                                start_mask = (
                                    (
                                        prev_t[:, -int(targets_t.shape[1]) :]
                                        == constants.START_TOKEN_ID
                                        if targets_t.ndim == 2
                                        else prev_t[:, -1] == constants.START_TOKEN_ID
                                    )
                                    if is_ddcl
                                    else (prev_t == constants.START_TOKEN_ID)
                                )
                                kl_targets = torch.where(
                                    start_mask,
                                    torch.full_like(targets_t, -100),
                                    targets_t,
                                )
                            else:
                                m_rdrop = 0
                                prev_t2 = prev_t
                                aux_t2 = aux_t
                                step_aux_t2 = step_aux_t
                                targets_t2 = targets_t
                                future_targets_t2 = future_targets_t
                                teacher_probs_t2 = teacher_probs_t
                                cand_kw2 = motif_cand_kwargs
                                kl_targets = targets_t

                            if run_cfg.fuse_rdrop_batch:
                                b_sz = int(prev_t.shape[0])
                                prev_cat = torch.cat([prev_t, prev_t2], dim=0)
                                aux_cat = torch.cat([aux_t, aux_t2], dim=0)
                                step_aux_cat = (
                                    aux_cat
                                    if (step_aux_t is aux_t and step_aux_t2 is aux_t2)
                                    else torch.cat([step_aux_t, step_aux_t2], dim=0)
                                )
                                targets_cat = torch.cat([targets_t, targets_t2], dim=0)
                                future_targets_cat = (
                                    torch.cat(
                                        [future_targets_t, future_targets_t2], dim=0
                                    )
                                    if (
                                        future_targets_t is not None
                                        and future_targets_t2 is not None
                                    )
                                    else None
                                )
                                valid_cat = (
                                    torch.cat([valid_t, valid_t], dim=0)
                                    if valid_t is not None
                                    else None
                                )
                                aud_cat = (
                                    aud_t
                                    if (is_itgpt and aud_t is not None)
                                    else (
                                        torch.cat([aud_t, aud_t], dim=0)
                                        if aud_t is not None
                                        else None
                                    )
                                )
                                teacher_cat = (
                                    torch.cat(
                                        [teacher_probs_t, teacher_probs_t2], dim=0
                                    )
                                    if (
                                        teacher_probs_t is not None
                                        and teacher_probs_t2 is not None
                                    )
                                    else None
                                )
                                ddcl_kw_cat = {
                                    k: torch.cat([v, v], dim=0)
                                    for k, v in ddcl_kwargs.items()
                                }
                                cand_kw_cat = {
                                    k: torch.cat(
                                        [motif_cand_kwargs[k], cand_kw2[k]], dim=0
                                    )
                                    for k in motif_cand_kwargs
                                }
                                logits_cat, fused_loss, fused_ce = _forward_step_loss(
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
                                    teacher_probs_t=teacher_cat,
                                    motif_cand_kwargs=cand_kw_cat,
                                    future_targets_t=future_targets_cat,
                                    logit_bias_t=logit_bias_t,
                                    mc_cfg=mc_cfg,
                                    run_cfg=run_cfg,
                                    global_step=global_step,
                                    total_opt_steps=total_opt_steps,
                                    loss_tail_fn=loss_tail_fn,
                                    rdrop_dedup_audio=is_itgpt,
                                )
                                logits1 = logits_cat[:b_sz]
                                logits2_raw = logits_cat[b_sz:]
                                cls_perm = (
                                    k4_mirror.cls_perms[m_rdrop]
                                    if k4_mirror is not None
                                    else None
                                )
                                kl_term = rdrop_tail_fn(
                                    logits1, logits2_raw, kl_targets, cls_perm, rdrop_w
                                )
                                total_loss = fused_loss + kl_term
                                step0_loss = fused_ce
                            else:
                                logits1, loss1, ce1 = _forward_step_loss(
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
                                )
                                logits2_raw, loss2, ce2 = _forward_step_loss(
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
                                )
                                cls_perm = (
                                    k4_mirror.cls_perms[m_rdrop]
                                    if k4_mirror is not None
                                    else None
                                )
                                kl_term = rdrop_tail_fn(
                                    logits1, logits2_raw, kl_targets, cls_perm, rdrop_w
                                )
                                total_loss = 0.5 * (loss1 + loss2) + kl_term
                                step0_loss = 0.5 * (ce1 + ce2)
                        else:
                            _logits, total_loss, step0_loss = _forward_step_loss(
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
                            _should_tpu_sync_step(
                                step_idx, steps_per_epoch, tpu_sync_every
                            )
                            if is_tpu
                            else True
                        )
                        # Mode D TPU v5e-1 micro-benchmark on K4-ITGPT (359.6ms/step vs
                        # 376.8ms compiled AdamW and 410.2ms eager clip) avoids the ~90s
                        # Ep 1 1,250-tensor AdamW compile while keeping compiled clip/EMA.
                        runtime.optimizer_step(
                            optimizer,
                            target_device,
                            barrier=(should_sync and ema is None),
                            compile_tpu=False,
                        )

                    if ema is not None:
                        ema.update(model)
                        if (not is_tpu) or _should_tpu_sync_step(
                            step_idx, steps_per_epoch, tpu_sync_every
                        ):
                            runtime.mark_step(target_device)

                    tr_total_acc = tr_total_acc + total_loss.detach().float()
                    tr_ce_acc = tr_ce_acc + step0_loss.detach().float()
                    global_step += 1
                    if is_tpu:
                        del (
                            prev_t,
                            aux_t,
                            step_aux_t,
                            targets_t,
                            ddcl_kwargs,
                            valid_t,
                            aud_t,
                            teacher_probs_t,
                            future_targets_t,
                        )
                    gpu_s += time.perf_counter() - t_gpu0
                    t_wait0 = time.perf_counter()

            t_sync0 = time.perf_counter()
            if is_tpu:
                runtime.synchronize(target_device)
            tr_total = float(tr_total_acc.detach().cpu().item()) / float(
                steps_per_epoch
            )
            tr_ce = float(tr_ce_acc.detach().cpu().item()) / float(steps_per_epoch)
            gpu_s += time.perf_counter() - t_sync0
            cur_lr = float(optimizer.param_groups[0]["lr"])
            writer.add_scalar("train/total_loss", tr_total, epoch + 1)
            writer.add_scalar("train/step0_ce", tr_ce, epoch + 1)
            writer.add_scalar("train/lr", cur_lr, epoch + 1)

            should_eval = (
                ((epoch + 1) % max(1, int(run_cfg.eval_every_epochs)) == 0)
                or (epoch + 1 == int(run_cfg.epoch))
                or (epoch == 0)
            )
            val_s = 0.0
            if should_eval:
                t_val0 = time.perf_counter()
                should_eval_ema = bool(
                    ema is not None
                    and use_dual_ema
                    and (
                        (epoch + 1) >= int(run_cfg.eval_ema_from_epoch)
                        or (epoch + 1 == int(run_cfg.epoch))
                    )
                )
                if is_tpu:
                    runtime.synchronize(target_device)
                ema_report: dict[str, Any] | None = None
                val_ddcl_target_steps = evaluation.resolve_effective_ddcl_target_steps(
                    0, experiment, target_device
                )
                if ema is not None and should_eval_ema:
                    val_report, ema_report = (
                        evaluation.evaluate_selection_charts_with_ema(
                            eval_model,
                            val_charts,
                            experiment,
                            ema=ema,
                            ema_target_model=model,
                            device=target_device,
                            audio_corruption=constants.GROUNDING_NONE,
                            seed=run_cfg.seed,
                            precision=run_cfg.eval_precision,
                            ddcl_target_steps=val_ddcl_target_steps,
                        )
                    )
                else:
                    if ema is not None and not use_dual_ema:
                        ema.apply_shadow(model)
                    val_report = evaluation.evaluate_selection_charts(
                        eval_model,
                        val_charts,
                        experiment,
                        device=target_device,
                        audio_corruption=constants.GROUNDING_NONE,
                        seed=run_cfg.seed,
                        precision=run_cfg.eval_precision,
                        ddcl_target_steps=val_ddcl_target_steps,
                    )
                micro = val_report["micro"]
                macro = val_report["macro"]
                v_loss = float(micro["loss"])
                v_acc = float(micro["top1_acc"])
                v_hold = float(micro["hold_acc"])

                writer.add_scalar("val/loss", v_loss, epoch + 1)
                writer.add_scalar("val/ppl", float(micro["ppl"]), epoch + 1)
                writer.add_scalar("val/top1_acc", v_acc, epoch + 1)
                writer.add_scalar("val/top2_acc", float(micro["top2_acc"]), epoch + 1)
                writer.add_scalar("val/hold_acc", v_hold, epoch + 1)
                writer.add_scalar("val/step_acc", float(micro["step_acc"]), epoch + 1)
                writer.add_scalar(
                    "val/macro_top1_acc", float(macro["top1_acc"]), epoch + 1
                )

                improved_loss = v_loss < best_val_loss - 1e-6
                if improved_loss:
                    best_val_loss = v_loss
                    models.save_selection_checkpoint(
                        model,
                        experiment,
                        out_dir / "best.pt",
                        extra={
                            "epoch": epoch + 1,
                            "val_micro": micro,
                            "val_macro": macro,
                        },
                    )
                improved_acc = v_acc > best_val_acc
                if improved_acc:
                    best_val_acc = v_acc
                    best_report = val_report
                    models.save_selection_checkpoint(
                        model,
                        experiment,
                        out_dir / "best_acc.pt",
                        extra={
                            "epoch": epoch + 1,
                            "val_micro": micro,
                            "val_macro": macro,
                        },
                    )
                if ema is not None and not use_dual_ema:
                    ema.restore(model)

                ema_log_str = ""
                if ema is not None and ema_report is not None:
                    ema_micro = ema_report["micro"]
                    ema_macro = ema_report["macro"]
                    ema_v_loss = float(ema_micro["loss"])
                    ema_v_acc = float(ema_micro["top1_acc"])
                    writer.add_scalar("val/ema_loss", ema_v_loss, epoch + 1)
                    writer.add_scalar("val/ema_top1_acc", ema_v_acc, epoch + 1)
                    ema_extra = {
                        "epoch": epoch + 1,
                        "ema": True,
                        "val_micro": ema_micro,
                        "val_macro": ema_macro,
                    }
                    save_best_ema_loss = ema_v_loss < best_ema_val_loss - 1e-6
                    save_best_ema_acc = ema_v_acc > best_ema_val_acc
                    save_best_overall_loss = ema_v_loss < best_val_loss - 1e-6
                    save_best_overall_acc = ema_v_acc > best_val_acc
                    if save_best_ema_loss:
                        best_ema_val_loss = ema_v_loss
                    if save_best_ema_acc:
                        best_ema_val_acc = ema_v_acc
                    if save_best_overall_loss:
                        best_val_loss = ema_v_loss
                        improved_loss = True
                    if save_best_overall_acc:
                        best_val_acc = ema_v_acc
                        improved_acc = True
                        best_report = ema_report
                    if (
                        save_best_ema_loss
                        or save_best_overall_loss
                        or save_best_overall_acc
                    ):
                        with ema.average_parameters(model):
                            if save_best_ema_loss:
                                models.save_selection_checkpoint(
                                    model,
                                    experiment,
                                    out_dir / "best_ema.pt",
                                    extra=ema_extra,
                                )
                            if save_best_overall_loss:
                                models.save_selection_checkpoint(
                                    model,
                                    experiment,
                                    out_dir / "best.pt",
                                    extra=ema_extra,
                                )
                            if save_best_overall_acc:
                                models.save_selection_checkpoint(
                                    model,
                                    experiment,
                                    out_dir / "best_acc.pt",
                                    extra=ema_extra,
                                )
                    ema_log_str = (
                        f" ema_val_loss={ema_v_loss:.4f} ema_acc={ema_v_acc:.4f}"
                    )

                if improved_loss:
                    plateau_bad_evals = 0
                else:
                    plateau_bad_evals += 1
                    if (
                        run_cfg.lr_schedule == constants.LR_SCHEDULE_PLATEAU
                        and plateau_bad_evals >= int(run_cfg.plateau_patience)
                    ):
                        plateau_bad_evals = 0
                        for pg in optimizer.param_groups:
                            pg["lr"] = max(
                                float(run_cfg.min_lr),
                                float(pg["lr"]) * float(run_cfg.plateau_factor),
                            )

                improved_loss_or_acc = improved_loss or improved_acc
                es_patience = int(run_cfg.early_stopping_patience)
                es_min_ep = int(run_cfg.early_stopping_min_epochs)
                if es_patience > 0 and (epoch + 1) >= es_min_ep:
                    if improved_loss_or_acc:
                        es_bad_evals = 0
                    else:
                        es_bad_evals += 1
                        if es_bad_evals >= es_patience:
                            stopped_early = True

                val_s = time.perf_counter() - t_val0
                elapsed = time.perf_counter() - t0
                print(
                    f"[ep {epoch + 1:03d}/{run_cfg.epoch:03d}] "
                    f"tr_ce={tr_ce:.4f} val_loss={v_loss:.4f} ppl={micro['ppl']:.3f} "
                    f"acc={v_acc:.4f} top2={micro['top2_acc']:.4f} "
                    f"hold={v_hold:.4f} step={micro['step_acc']:.4f} "
                    f"macro_acc={macro['top1_acc']:.4f}{ema_log_str} lr={cur_lr:.2e} "
                    f"({elapsed:.1f}s data={data_s:.1f}s gpu={gpu_s:.1f}s "
                    f"val={val_s:.1f}s)",
                    flush=True,
                )
            else:
                elapsed = time.perf_counter() - t0
                print(
                    f"[ep {epoch + 1:03d}/{run_cfg.epoch:03d}] "
                    f"tr_loss={tr_total:.4f} tr_ce={tr_ce:.4f} lr={cur_lr:.2e} "
                    f"({elapsed:.1f}s data={data_s:.1f}s gpu={gpu_s:.1f}s "
                    f"val={val_s:.1f}s)",
                    flush=True,
                )

            if (epoch + 1) == 2:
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
                if (epoch + 1) == 2
                else None,
                warned_flags=perf_warned,
            ):
                print(perf_msg, flush=True)

            should_save_resume = (
                ((epoch + 1) % max(1, int(run_cfg.save_resume_every_epochs)) == 0)
                or (epoch + 1 == int(run_cfg.epoch))
                or stopped_early
            )
            if should_save_resume:
                if is_tpu:
                    runtime.synchronize(target_device)
                resume_payload: dict[str, Any] = {
                    "epoch": epoch + 1,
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
                torch.save(resume_payload, resume_path)

            if stopped_early:
                print(
                    f"[early stop] epoch={epoch + 1}/{run_cfg.epoch} "
                    f"es_bad_evals={es_bad_evals}/{run_cfg.early_stopping_patience} "
                    f"best_val_loss={best_val_loss:.4f} best_val_acc={best_val_acc:.4f}",
                    flush=True,
                )
                break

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
    finally:
        writer.close()
