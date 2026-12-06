"""Train a PyTorch ITGPT hierarchical placement model (`omalley2026itgpt`)."""

from __future__ import annotations

import contextlib
import pathlib
import queue
import random
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import _placement_common as pc
from stepcovnet import runtime
from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import (
    arch_families,
    config,
    constants,
    datasets,
    evaluation,
    losses,
    models,
)

ItgptPlacementLoss = models.ItgptPlacementLoss

BEST_CHECKPOINT_FILENAME = pc.BEST_CHECKPOINT_FILENAME
BEST_SLOT_F1_CHECKPOINT_FILENAME = pc.BEST_SLOT_F1_CHECKPOINT_FILENAME
LAST_CHECKPOINT_FILENAME = pc.LAST_CHECKPOINT_FILENAME
BACKUP_DIRNAME = pc.BACKUP_DIRNAME
BACKUP_FILENAME = pc.BACKUP_FILENAME
LAST_EVAL_FILENAME = pc.LAST_EVAL_FILENAME
BEST_EVAL_FILENAME = pc.BEST_EVAL_FILENAME
BEST_SLOT_F1_EVAL_FILENAME = pc.BEST_SLOT_F1_EVAL_FILENAME


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module if wrapped by ``torch.compile``.

    Args:
        model: Raw or compiled model.

    Returns:
        Unwrapped ``nn.Module``.
    """
    return pc.unwrap_model(model)


class _ThreadedPrefetchIter(Iterator[Any]):
    """Zero-fork single-thread daemon prefetcher for ``num_workers == 0`` loaders.

    Overlaps host SSD reads, lazy MERT slicing, and batch collation with
    accelerator compute while bounding extra queued batches in host RAM.
    """

    _SENTINEL = object()

    def __init__(self, source: Iterator[Any], *, max_prefetch: int = 2) -> None:
        if max_prefetch < 1:
            raise ValueError(f"max_prefetch must be >= 1, got {max_prefetch}")
        self._source = source
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=int(max_prefetch))
        self._stop_event = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._producer,
            name="itgpt-batch-prefetch",
            daemon=True,
        )
        self._thread.start()

    def _put_item(self, item: Any) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _producer(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    batch = next(self._source)
                except StopIteration:
                    self._put_item((self._SENTINEL, None))
                    return
                if not self._put_item((None, batch)):
                    return
        except BaseException as exc:
            self._put_item((self._SENTINEL, exc))

    def __iter__(self) -> _ThreadedPrefetchIter:
        return self

    def __next__(self) -> Any:
        if self._closed:
            raise StopIteration
        marker, payload = self._queue.get()
        if marker is self._SENTINEL:
            self._closed = True
            if isinstance(payload, BaseException):
                raise payload
            raise StopIteration
        return payload

    def close(self) -> None:
        """Stop the background prefetcher thread and drain queued batches."""
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


def save_checkpoint(
    model: nn.Module,
    path: str | pathlib.Path,
    *,
    extra: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Save a PyTorch ITGPT checkpoint with constructor config and weights.

    Args:
        model: Trained (or partially trained) :class:`ItgptPlacementModel`.
        path: Destination ``.pt`` file path.
        extra: Optional metadata (epoch, optimizer state, EMA state, metrics).

    Returns:
        Saved :class:`pathlib.Path`.
    """
    return pc.save_checkpoint(model, path, extra=extra)


_RETIRED_MODEL_CONFIG_KEYS = frozenset(
    {
        "early_film",
        "cyclic_measure_pos",
        "continuous_beat_conv",
        "use_nps_condition",
    }
)


def load_placement_model(
    path: str | pathlib.Path,
    *,
    device: str | torch.device | None = None,
) -> Any:
    """Load a saved PyTorch Stage-1 placement model from a ``.pt`` checkpoint.

    Supports both legacy :class:`ItgptPlacementModel` checkpoints (with or
    without ``"arch": "itgpt"``) and orthogonal Stage-1 checkpoints from
    :mod:`stepcovnet.itgpt.arch_families`.

    Args:
        path: Path to a ``.pt`` checkpoint written by :func:`save_checkpoint`.
        device: Optional target device (defaults to auto-detected device).

    Returns:
        Loaded placement model in eval mode.

    Raises:
        ValueError: If the checkpoint requires a retired ablation flag or an
            unsupported ``arch``.
    """
    target_device = runtime.resolve_device(device)
    checkpoint = pc.load_state_payload(path)
    model_cfg = dict(checkpoint["model_config"])
    for retired_key in _RETIRED_MODEL_CONFIG_KEYS:
        if bool(model_cfg.pop(retired_key, False)):
            raise ValueError(
                f"Checkpoint uses retired ablation flag {retired_key}=True "
                "which is no longer supported"
            )
    arch = str(model_cfg.pop("arch", constants.MODEL_ARCH_ITGPT))
    if arch == constants.MODEL_ARCH_ITGPT:
        model: nn.Module = models.build_itgpt_placement_model(**model_cfg)
    else:
        model = arch_families.build_arch_model(arch, **model_cfg)
    model.load_state_dict(checkpoint["state_dict"])
    model.mert_cache_suffix = str(  # type: ignore[attr-defined]
        checkpoint.get("mert_cache_suffix") or ".mert_l2_6_10_16.npy"
    )
    model.to(target_device)
    model.eval()
    return model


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


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Update learning rate across all parameter groups.

    Args:
        optimizer: PyTorch optimizer.
        lr: New base scalar learning rate.
    """
    base_lr = float(lr)
    for group in optimizer.param_groups:
        group["lr"] = base_lr * float(group.get("lr_mult", 1.0))


def tensorboard_run_log_dir(callback_root_dir: str, model_name: str) -> pathlib.Path:
    """Return a per-run TensorBoard directory under the stage ``logs/`` tree.

    Args:
        callback_root_dir: Stage root shared by ITGPT placement runs.
        model_name: Run label.

    Returns:
        ``{callback_root_dir}/logs/{YYYYMMDD-HHMMSS}-{model_name}``.
    """
    return pc.tensorboard_run_log_dir(
        callback_root_dir, model_name, default_name="itgpt_placement"
    )


def load_teacher_probs_bundle(
    path: str | pathlib.Path,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Load cached Stage-1 teacher probabilities from an ``.npz`` archive.

    Supports the compact ``save_val_probs_npz`` schema (``onset_probs`` of shape
    ``(total_beats, 48)`` plus ``n_beats`` / ``chart_offsets``) as well as
    3D padded ``(n_charts, max_beats, 48)`` teacher caches, keyed by
    ``(song_key, difficulty.lower(), meter)``.

    Args:
        path: Path to the cached teacher ``.npz`` file.

    Returns:
        Mapping from ``(song_key, difficulty.lower(), meter)`` to float16
        arrays of shape ``(n_beats, 48)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If required keys or shapes are invalid.
    """
    npz_path = pathlib.Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"kd_teacher_probs_path not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        probs_key = (
            "onset_probs"
            if "onset_probs" in data
            else ("probs" if "probs" in data else "")
        )
        if not probs_key:
            raise ValueError(
                f"Teacher bundle {npz_path} must contain 'onset_probs' or 'probs'"
            )
        for req_key in ("song_keys", "difficulties", "meters", "n_beats"):
            if req_key not in data:
                raise ValueError(
                    f"Teacher bundle {npz_path} is missing required key {req_key!r}"
                )
        probs_raw = data[probs_key]
        song_keys = data["song_keys"]
        difficulties = data["difficulties"]
        meters = data["meters"]
        n_beats_arr = np.asarray(data["n_beats"], dtype=np.int64)
        n_charts = int(n_beats_arr.shape[0])
        bundle: dict[tuple[str, str, int], np.ndarray] = {}
        if probs_raw.ndim == 2:
            if "chart_offsets" in data:
                offsets = np.asarray(data["chart_offsets"], dtype=np.int64)
            else:
                offsets = np.zeros(n_charts + 1, dtype=np.int64)
                np.cumsum(n_beats_arr, out=offsets[1:])
            for idx in range(n_charts):
                start = int(offsets[idx])
                end = int(offsets[idx + 1])
                key = (
                    str(song_keys[idx]),
                    str(difficulties[idx]).strip().lower(),
                    int(meters[idx]),
                )
                bundle[key] = np.asarray(probs_raw[start:end], dtype=np.float16)
        elif probs_raw.ndim == 3:
            for idx in range(n_charts):
                n_b = int(n_beats_arr[idx])
                key = (
                    str(song_keys[idx]),
                    str(difficulties[idx]).strip().lower(),
                    int(meters[idx]),
                )
                bundle[key] = np.asarray(probs_raw[idx, :n_b], dtype=np.float16)
        else:
            raise ValueError(
                f"Expected 2D or 3D teacher probabilities in {npz_path}, "
                f"got shape {probs_raw.shape}"
            )
    return bundle


def align_teacher_probs_to_charts(
    charts: Sequence[ddcl_datasets.DdclChart],
    bundle: Mapping[tuple[str, str, int], np.ndarray],
) -> tuple[list[np.ndarray | None], int]:
    """Align cached teacher probabilities with ``charts`` by ``(song_key, diff, meter)``."""
    aligned: list[np.ndarray | None] = []
    matched = 0
    for chart in charts:
        key = (
            str(chart.song_key),
            str(chart.difficulty).strip().lower(),
            int(chart.meter),
        )
        t_arr = bundle.get(key)
        if t_arr is not None:
            matched += 1
        aligned.append(t_arr)
    return aligned, matched


def _move_batch(
    batch: tuple[Any, ...],
    device: torch.device,
    *,
    audio_dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Move a packed chart batch onto ``device``.

    Args:
        batch: ``(inputs, slots, mask[, hold_slots])`` CPU tensors.
        device: Target compute device.
        audio_dtype: Optional device-side cast dtype for ``inputs["audio"]``
            so host-cached ``float16`` MERT transfers stay compact over PCIe.

    Returns:
        ``(inputs_dev, slots_dev, mask_dev, hold_slots_dev)`` on ``device``.
    """
    non_blocking = device.type == "cuda"
    inputs = batch[0]
    slots = batch[1]
    mask = batch[2]
    hold_slots = batch[3] if len(batch) > 3 else None
    inputs_dev: dict[str, torch.Tensor] = {}
    for key, tensor in inputs.items():
        moved = tensor.to(device, non_blocking=non_blocking)
        if (
            key in ("audio", "transient")
            and audio_dtype is not None
            and moved.dtype != audio_dtype
        ):
            moved = moved.to(dtype=audio_dtype)
        inputs_dev[key] = moved
    return (
        inputs_dev,
        slots.to(device, non_blocking=non_blocking),
        mask.to(device, non_blocking=non_blocking),
        hold_slots.to(device, non_blocking=non_blocking)
        if hold_slots is not None
        else None,
    )


def _apply_silence_negative_aug_with_holds(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    hold_slots: torch.Tensor | None,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
    *,
    real_beat_counts: Sequence[int] | None = None,
    teacher_probs: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
    """Apply silence-negative augmentation and mirror zeroed beats to ``hold_slots``."""
    updated, new_slots, new_hold, _ = _apply_silence_negative_aug_impl(
        inputs,
        slots,
        hold_slots,
        mask,
        rng,
        prob,
        real_beat_counts=real_beat_counts,
        teacher_probs=teacher_probs,
    )
    return updated, new_slots, new_hold


def _apply_silence_negative_aug_impl(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    hold_slots: torch.Tensor | None,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
    *,
    real_beat_counts: Sequence[int] | None = None,
    teacher_probs: torch.Tensor | None = None,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Apply silence-negative augmentation and optionally mirror to ``teacher_probs``."""
    if prob <= 0.0:
        return inputs, slots, hold_slots, teacher_probs
    batch_size = int(mask.shape[0])
    if batch_size == 1:
        if rng.random() >= prob:
            return inputs, slots, hold_slots, teacher_probs
        selected_indices = [0]
    else:
        selected_indices = [b for b in range(batch_size) if rng.random() < prob]
        if not selected_indices:
            return inputs, slots, hold_slots, teacher_probs

    audio = inputs["audio"].clone()
    new_slots = slots.clone()
    new_hold = hold_slots.clone() if hold_slots is not None else None
    new_teacher = teacher_probs.clone() if teacher_probs is not None else None
    beat_act = inputs["beat_act"].clone() if "beat_act" in inputs else None
    transient = inputs["transient"].clone() if "transient" in inputs else None
    computed_counts = (
        [int(v) for v in mask.sum(dim=1).tolist()]
        if real_beat_counts is None
        else real_beat_counts
    )
    for b_idx in selected_indices:
        n_real = int(computed_counts[b_idx])
        if n_real < 4 or rng.random() < 0.5:
            audio[b_idx].zero_()
            new_slots[b_idx].zero_()
            if new_hold is not None:
                new_hold[b_idx].zero_()
            if new_teacher is not None:
                new_teacher[b_idx].zero_()
            if beat_act is not None:
                beat_act[b_idx].zero_()
            if transient is not None:
                transient[b_idx].zero_()
        else:
            max_span = min(32, max(4, n_real // 3))
            span_len = rng.randint(4, max_span)
            start = 0 if rng.random() < 0.5 else rng.randint(0, n_real - span_len)
            audio[b_idx, start : start + span_len].zero_()
            new_slots[b_idx, start : start + span_len].zero_()
            if new_hold is not None:
                new_hold[b_idx, start : start + span_len].zero_()
            if new_teacher is not None:
                new_teacher[b_idx, start : start + span_len].zero_()
            if beat_act is not None:
                beat_act[b_idx, start : start + span_len].zero_()
            if transient is not None:
                transient[b_idx, start : start + span_len].zero_()
    updated = {**inputs, "audio": audio}
    if beat_act is not None:
        updated["beat_act"] = beat_act
    if transient is not None:
        updated["transient"] = transient
    return updated, new_slots, new_hold, new_teacher


def _apply_silence_negative_aug(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Randomly zero audio and slot targets on a full chart or contiguous beat span.

    Preserves ``difficulty`` and ``bpm`` conditioning so the model learns that
    silent audio yields zero steps regardless of target density, without mutating
    cached input tensors in place.

    Args:
        inputs: Batch model input mapping containing ``"audio"`` tensor.
        slots: Ground-truth binary slot targets tensor.
        mask: Valid-beat mask tensor ``(B, T)``.
        rng: Random generator controlling silence sampling and span length.
        prob: Probability of applying silence-negative augmentation.

    Returns:
        Tuple of ``(inputs, slots)`` with cloned, zeroed audio and slot tensors
        when sampled, or the original inputs and slots unchanged otherwise.
    """
    updated, new_slots, _ = _apply_silence_negative_aug_with_holds(
        inputs, slots, None, mask, rng, prob
    )
    return updated, new_slots


def _write_eval_report(
    report: evaluation.Slot48EvalReport,
    path: pathlib.Path,
    *,
    weights: str,
) -> None:
    """Write ``M-slot48`` JSON report and echo it to stdout.

    Args:
        report: Pooled scores.
        path: Destination JSON file.
        weights: Checkpoint tag (``last``, ``best``, ``best_slot_f1``).
    """
    pc.write_eval_report(
        path, evaluation.report_as_dict(report, weights=weights), echo=True
    )


def build_model(
    experiment: config.ItgptExperimentConfig,
    *,
    feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
    n_mert_layers: int = 1,
) -> Any:
    """Construct a Stage-1 placement model from an experiment config.

    Dispatches on ``experiment.model.model_arch`` between the legacy
    :class:`ItgptPlacementModel` (``"itgpt"``) and orthogonal families from
    :mod:`stepcovnet.itgpt.arch_families`.

    Args:
        experiment: Placement experiment config.
        feature_dim: Per-frame feature width when ``audio_feature_type == "mert"``.
        n_mert_layers: Stacked MERT layer count (``1`` disables layer mixing).

    Returns:
        Uncompiled Stage-1 placement model.

    Raises:
        ValueError: If ``model_arch`` is unsupported or incompatible options are
            enabled on legacy ``"itgpt"``.
    """
    m_cfg = experiment.model
    d_cfg = experiment.dataset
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
    }
    arch_common_kwargs: dict[str, Any] = {
        **common_kwargs,
        "use_audio_context": m_cfg.use_audio_context,
        "use_transient_stream": m_cfg.use_transient_stream,
        "use_acoustic_novelty": m_cfg.use_acoustic_novelty,
        "beat_vocab_size": int(m_cfg.beat_vocab_size),
        "beat_cardinality_head": bool(m_cfg.beat_cardinality_head),
        "beat_transition_head": bool(m_cfg.beat_transition_head),
    }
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
        return arch_families.build_arch_model(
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
        )
    if arch == constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU:
        return arch_families.build_arch_model(
            arch,
            d_beat=2 * int(m_cfg.gru_hidden),
            gru_layers=int(m_cfg.n_bigru_layers),
            **arch_common_kwargs,
        )
    if arch == constants.MODEL_ARCH_CONFORMER:
        return arch_families.build_arch_model(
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
        )
    if arch in (
        constants.MODEL_ARCH_BIGLA_CONFORMER,
        constants.MODEL_ARCH_DELTANET_CONFORMER,
    ):
        return arch_families.build_arch_model(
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
        return arch_families.build_arch_model(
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
        )
    if arch == constants.MODEL_ARCH_STAGE1_AXIAL_2D:
        return arch_families.build_arch_model(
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
        )
    if arch == constants.MODEL_ARCH_STAGE1_SELECTIVE_SSM:
        return arch_families.build_arch_model(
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
        )
    raise ValueError(
        f"Unsupported model_arch {arch!r}; expected one of {constants.MODEL_ARCHES}"
    )


_OPTIONAL_WARMSTART_PREFIXES = (
    "hold_event.",
    "beat_aux.",
    "song_progress_proj.",
    "beat_act_proj.",
    "sub_ctx_proj.",
    "beat_ctx_proj.",
    "novelty_proj.",
    "transient_stem.",
    "transient_skip_proj.",
    "transient_skip_film.",
    "subbeat_skip.transient_proj.",
    "subbeat_skip.transient_film.",
    "draft_proj.",
    "vocab_head.",
    "card_head.",
    "trans_head.",
    "beat_vocab_patterns",
    "global_style_refiner.",
)


def _build_self_cond_draft_probs(
    logits: torch.Tensor,
    inputs: dict[str, torch.Tensor],
    *,
    dropout_p: float,
    mask_top_ratio: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Delegate Pass-1 draft probability and MaskGIT masking to ``arch_families``."""
    return arch_families._BaseStage1PlacementModel.build_self_cond_draft_probs(
        logits,
        inputs,
        dropout_p=dropout_p,
        mask_top_ratio=mask_top_ratio,
    )


def _load_init_weights(
    raw_model: nn.Module,
    init_path: pathlib.Path,
) -> int | None:
    """Load pretrained weights, allowing newly enabled optional heads to start fresh."""
    init_payload = pc.load_state_payload(init_path)
    raw_state = (
        init_payload["state_dict"]
        if isinstance(init_payload, dict) and "state_dict" in init_payload
        else init_payload
    )
    cleaned_state = {
        (key[10:] if key.startswith("_orig_mod.") else key): value
        for key, value in raw_state.items()
    }
    incompatible = raw_model.load_state_dict(cleaned_state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected keys in init_weights_path {init_path}: "
            f"{incompatible.unexpected_keys[:10]}"
        )
    disallowed_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(_OPTIONAL_WARMSTART_PREFIXES)
    ]
    if disallowed_missing:
        raise RuntimeError(
            f"Missing non-optional keys in init_weights_path {init_path}: "
            f"{disallowed_missing[:10]}"
        )
    init_epoch = init_payload.get("epoch") if isinstance(init_payload, dict) else None
    print(
        f"Initialized model weights from {init_path} "
        f"(checkpoint_epoch={init_epoch}, loaded={len(cleaned_state)}, "
        f"new_optional_keys={len(incompatible.missing_keys)})",
        flush=True,
    )
    return int(init_epoch) if init_epoch is not None else None


def compile_placement_blocks(model: nn.Module) -> None:
    """Compile repeated Stage-1 blocks in-place with dynamic shapes.

    Compiling ``beat_mert`` / ``beat_cnn`` plus repeated backbone blocks
    (``level1``–``level5`` and ``level6`` for ITGPT/ITGPT-v2; ``enc24_blocks``,
    ``enc6_blocks``, ``dec6_block``, ``dec24_block`` for SubBeatUNetBiGRU /
    HybridUNetBiGLA; ``sub_frontend`` and ``blocks`` for
    Conformer/BiGLA-Conformer/HybridUNetBiGLA) avoids
    monolithic FX graph unrolling (~4.5x faster first-step compile with zero
    beat-length recompiles) while preserving ``state_dict()`` keys for
    checkpointing and EMA.

    Args:
        model: Placement model whose submodules will be compiled in-place.
    """
    first_param = next(model.parameters(), None)
    if first_param is not None and runtime.is_tpu_device(first_param.device):
        return
    runtime.configure_inductor_for_host()
    # Hierarchical levels x {train, eval} share forward across distinct
    # ``pos_emb`` lengths; allow multiple parameter shapes and >16 specializations.
    torch._dynamo.config.cache_size_limit = max(
        int(torch._dynamo.config.cache_size_limit),
        64,
    )
    if hasattr(torch._dynamo.config, "force_parameter_static_shapes"):
        torch._dynamo.config.force_parameter_static_shapes = False
    beat_mert = getattr(model, "beat_mert", None)
    if isinstance(beat_mert, nn.Module):
        beat_mert.compile(dynamic=True)
    beat_cnn = getattr(model, "beat_cnn", None)
    if isinstance(beat_cnn, nn.Module):
        beat_cnn.compile(dynamic=True)
    for level_name in ("level1", "level2", "level3", "level4", "level5"):
        level_mod = getattr(model, level_name, None)
        if isinstance(level_mod, nn.Module):
            level_mod.compile(dynamic=True)
    for list_name in (
        "level6",
        "enc24_blocks",
        "enc6_blocks",
        "sub_frontend",
        "blocks",
    ):
        block_list = getattr(model, list_name, None)
        if isinstance(block_list, nn.ModuleList):
            for block in block_list:
                block.compile(dynamic=True)
    for single_name in ("dec6_block", "dec24_block"):
        single_mod = getattr(model, single_name, None)
        if isinstance(single_mod, nn.Module):
            single_mod.compile(dynamic=True)


def _should_tpu_sync_step(
    step_idx: int,
    steps_per_epoch: int,
    sync_every_steps: int,
) -> bool:
    """Return True when 1-based step ``step_idx`` should emit a TPU sync barrier."""
    eff = max(1, int(sync_every_steps))
    return (int(step_idx) % eff == 0) or (int(step_idx) >= int(steps_per_epoch))


def _compile_tpu_callable(
    fn: Callable[..., Any],
    target_device: torch.device,
) -> Callable[..., Any]:
    """Compile a model or loss callable for native ``tpu`` with eager fallback."""
    return runtime.compile_tpu_callable(fn, target_device)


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
    tpu_pad_buckets = (
        datasets.resolve_tpu_pad_buckets(experiment.dataset.max_beats)
        if is_tpu
        else None
    )

    tpu_bucket_msg = (
        f", tpu_pad_buckets={tpu_pad_buckets}" if tpu_pad_buckets is not None else ""
    )
    print(
        f"PyTorch ITGPT training: device={target_device}, "
        f"precision={effective_precision} (amp_dtype={amp_dtype}), "
        f"tf32={tf32_enabled}, jit_compile={jit_enabled}, "
        f"batch_size={experiment.dataset.batch_size}, "
        f"use_ema={experiment.run.use_ema}{tpu_bucket_msg}",
        flush=True,
    )

    train_charts, val_charts = pc.load_train_val_splits(datasets, experiment.dataset)

    beat_shape = train_charts[0].beat_audio.shape
    if experiment.dataset.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT:
        feature_dim = int(beat_shape[-1])
        n_mert_layers = int(beat_shape[-2]) if len(beat_shape) == 4 else 1
    else:
        feature_dim = ddcl_constants.MERT_FEATURE_DIM
        n_mert_layers = 1

    output_dir = pathlib.Path(experiment.run.model_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = output_dir / BACKUP_DIRNAME
    backup_path = backup_dir / BACKUP_FILENAME
    if not experiment.run.resume and backup_dir.exists():
        shutil.rmtree(backup_dir)
    will_resume = bool(experiment.run.resume and backup_path.is_file())

    raw_model = build_model(
        experiment,
        feature_dim=feature_dim,
        n_mert_layers=n_mert_layers,
    )
    runtime.prepare_model_for_tpu(raw_model, target_device)
    raw_model = raw_model.to(target_device)

    if experiment.run.init_weights_path and not will_resume:
        init_path = pathlib.Path(experiment.run.init_weights_path)
        if not init_path.is_file():
            raise FileNotFoundError(
                f"init_weights_path checkpoint not found: {init_path}"
            )
        _load_init_weights(raw_model, init_path)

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

    beat_aux_weight = float(experiment.run.beat_aux_loss_weight)
    use_beat_aux = bool(experiment.model.beat_aux_head and beat_aux_weight > 0.0)
    hold_event_weight = float(experiment.run.hold_event_loss_weight)
    hold_event_pos_weight = float(experiment.run.hold_event_pos_weight)
    hold_event_dice_weight = float(experiment.run.hold_event_dice_weight)
    use_hold_event = bool(experiment.model.hold_event_head and hold_event_weight > 0.0)
    beat_vocab_weight = float(experiment.run.beat_vocab_loss_weight)
    beat_vocab_cons_weight = float(experiment.run.beat_vocab_consistency_weight)
    beat_card_weight = float(experiment.run.beat_cardinality_loss_weight)
    beat_trans_weight = float(experiment.run.beat_transition_loss_weight)
    beat_vocab_focal_gamma = float(experiment.run.beat_vocab_focal_gamma)
    beat_trans_upweight = float(experiment.run.beat_transition_upweight)
    beat_repeat_kl_weight = float(experiment.run.beat_repeat_kl_weight)
    timing_kernel_dice_weight = float(experiment.run.timing_kernel_dice_weight)
    timing_emd_loss_weight = float(experiment.run.timing_emd_loss_weight)
    timing_peak_sharpness_weight = float(experiment.run.timing_peak_sharpness_weight)
    if beat_trans_weight > 0.0 and not (
        experiment.model.beat_transition_head
        and int(experiment.model.beat_vocab_size) > 0
    ):
        raise ValueError(
            "beat_transition_loss_weight > 0 requires model.beat_transition_head=True "
            "and model.beat_vocab_size > 0"
        )
    if (
        beat_vocab_focal_gamma > 0.0
        or beat_trans_upweight > 0.0
        or beat_repeat_kl_weight > 0.0
    ) and int(experiment.model.beat_vocab_size) <= 0:
        raise ValueError(
            "beat_vocab_focal_gamma / beat_transition_upweight / beat_repeat_kl_weight "
            "> 0 require model.beat_vocab_size > 0"
        )
    use_beat_vocab = bool(
        int(experiment.model.beat_vocab_size) > 0
        and (
            beat_vocab_weight > 0.0
            or beat_vocab_cons_weight > 0.0
            or beat_repeat_kl_weight > 0.0
        )
    )
    use_beat_card = bool(
        (
            int(experiment.model.beat_vocab_size) > 0
            or experiment.model.beat_cardinality_head
        )
        and beat_card_weight > 0.0
    )
    use_beat_trans = bool(
        experiment.model.beat_transition_head
        and int(experiment.model.beat_vocab_size) > 0
        and beat_trans_weight > 0.0
    )
    draft_slot_loss_weight = float(experiment.run.draft_slot_loss_weight)
    use_global_song_style_loss = bool(
        experiment.model.use_global_song_style and draft_slot_loss_weight > 0.0
    )
    use_aux_forward = (
        use_beat_aux
        or use_hold_event
        or use_beat_vocab
        or use_beat_card
        or use_beat_trans
        or use_global_song_style_loss
    )

    eval_model: nn.Module = raw_model
    forward_logits_fn: Any = raw_model.forward_logits
    forward_aux_fn: Any = raw_model.forward_with_aux
    forward_hold_fn: Any = None
    if target_device.type == "tpu":
        try:
            eval_model = runtime.compile_for_device(raw_model, target_device)
        except (RuntimeError, TypeError) as exc:
            print(
                f"[WARN] eval torch.compile failed on {target_device}; "
                f"falling back to eager ({exc})",
                flush=True,
            )
            eval_model = raw_model
        forward_logits_fn = _compile_tpu_callable(
            raw_model.forward_logits, target_device
        )
        if use_aux_forward:
            forward_aux_fn = _compile_tpu_callable(
                raw_model.forward_with_aux, target_device
            )
        if experiment.model.hold_event_head:
            forward_hold_fn = _compile_tpu_callable(
                raw_model.forward_with_hold_probs, target_device
            )
    elif jit_enabled and not is_tpu:
        compile_placement_blocks(raw_model)

    criterion = models.ItgptPlacementLoss(
        label_smoothing=experiment.run.label_smoothing,
        dice_loss_weight=experiment.run.dice_loss_weight,
        bce_pos_weight=experiment.run.bce_pos_weight,
        dice_slot_scope=experiment.run.dice_slot_scope,
        positive_only_smoothing=experiment.run.positive_only_smoothing,
        chart_density_loss_weight=experiment.run.chart_density_loss_weight,
        beat_count_loss_weight=experiment.run.beat_count_loss_weight,
        soft_ece_loss_weight=experiment.run.soft_ece_loss_weight,
        subdiv_quarter_pos_weight=experiment.run.subdiv_quarter_pos_weight,
        subdiv_16th_off_pos_weight=experiment.run.subdiv_16th_off_pos_weight,
        subdiv_24th_pos_weight=experiment.run.subdiv_24th_pos_weight,
    ).to(target_device)
    optimizer = build_optimizer(raw_model, experiment.run)
    ema = (
        runtime.ModelEMA(raw_model, momentum=experiment.run.ema_momentum)
        if experiment.run.use_ema
        else None
    )

    best_path = output_dir / BEST_CHECKPOINT_FILENAME
    best_slot_f1_path = output_dir / BEST_SLOT_F1_CHECKPOINT_FILENAME
    last_path = output_dir / LAST_CHECKPOINT_FILENAME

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

    writer = pc.open_summary_writer(experiment.run, tensorboard_run_log_dir)

    steps_per_epoch = max(1, int(experiment.run.steps_per_epoch))
    validation_steps = max(1, int(experiment.run.validation_steps))
    total_epochs = int(experiment.run.epoch)
    is_compiled = bool(
        (target_device.type == "tpu" and eval_model is not raw_model)
        or (jit_enabled and not is_tpu)
    )
    print(
        runtime.format_perf_meta_line(
            stage="itgpt",
            device=target_device,
            amp_dtype=amp_dtype,
            compiled=is_compiled,
            batch_size=int(experiment.dataset.batch_size),
            steps_per_epoch=steps_per_epoch,
            n_params=sum(p.numel() for p in raw_model.parameters()),
        ),
        flush=True,
    )
    grad_accum = max(1, int(experiment.run.gradient_accumulation_steps))
    clipnorm = float(experiment.run.clipnorm)
    pin_memory = target_device.type == "cuda"
    train_workers = resolve_train_num_workers(
        target_device,
        len(train_charts),
        experiment.dataset.lazy_mert_cache_size,
    )

    kd_weight = float(experiment.run.kd_loss_weight)
    kd_temperature = float(experiment.run.kd_temperature)
    teacher_probs_per_chart: list[np.ndarray | None] | None = None
    if kd_weight > 0.0:
        if not experiment.run.kd_teacher_probs_path:
            raise ValueError(
                "kd_teacher_probs_path must be non-empty when kd_loss_weight > 0"
            )
        teacher_bundle = load_teacher_probs_bundle(experiment.run.kd_teacher_probs_path)
        teacher_probs_per_chart, matched_kd = align_teacher_probs_to_charts(
            train_charts, teacher_bundle
        )
        if matched_kd == 0:
            raise ValueError(
                "No training charts matched kd_teacher_probs_path: "
                f"{experiment.run.kd_teacher_probs_path}"
            )
        print(
            f"Loaded Stage-1 KD teacher bundle: matched {matched_kd}/"
            f"{len(train_charts)} train charts "
            f"(T={kd_temperature}, weight={kd_weight})",
            flush=True,
        )

    train_iter = iter(
        datasets.build_dataloader(
            train_charts,
            max_beats=experiment.dataset.max_beats,
            seed=experiment.run.seed + start_epoch,
            batch_size=experiment.dataset.batch_size,
            pin_memory=pin_memory,
            num_workers=train_workers,
            difficulty_source=experiment.dataset.difficulty_source,
            include_hold_targets=use_hold_event,
            pad_buckets=tpu_pad_buckets,
            teacher_probs_per_chart=teacher_probs_per_chart,
        )
    )
    val_loader = datasets.build_dataloader(
        val_charts,
        max_beats=experiment.dataset.max_beats,
        seed=experiment.run.seed + 1,
        batch_size=1,
        pin_memory=pin_memory,
        difficulty_source=experiment.dataset.difficulty_source,
        pad_buckets=tpu_pad_buckets,
    )
    preload_val = (experiment.dataset.lazy_mert_cache_size <= 0) or (
        validation_steps <= 64
    )
    prepacked_val_batches: list[tuple[Any, ...]] | None = None
    if preload_val:
        val_init_iter = iter(val_loader)
        prepacked_val_batches = [next(val_init_iter) for _ in range(validation_steps)]

    rdrop_kl_weight = float(experiment.run.rdrop_kl_weight)
    silence_neg_prob = float(experiment.run.silence_negative_prob)
    silence_rng = random.Random(experiment.run.seed + 7919)
    self_cond_prob = float(experiment.model.self_cond_prob)
    self_cond_dropout = float(experiment.model.self_cond_dropout)
    self_cond_mask_top_ratio = float(experiment.model.self_cond_mask_top_ratio)
    self_cond_masked_loss_weight = float(experiment.run.self_cond_masked_loss_weight)
    self_cond_rng = random.Random(experiment.run.seed + 1337)
    es_patience = int(experiment.run.early_stopping_patience)
    backup_every = int(experiment.run.backup_every_epochs)
    tpu_sync_every = max(1, int(experiment.run.tpu_sync_every_steps))
    val_eval_batch_size = 8 if is_tpu else 4
    last_completed_epoch = start_epoch

    grid_w_3d_buf: torch.Tensor = criterion._grid_weights_3d  # type: ignore[assignment]
    pos_w_3d_buf: torch.Tensor = criterion._slot_pos_weights_3d  # type: ignore[assignment]
    dice_mask_3d_buf: torch.Tensor = criterion._dice_slot_mask_3d  # type: ignore[assignment]
    ece_centers_2d_buf: torch.Tensor = criterion._soft_ece_centers_2d  # type: ignore[assignment]
    vocab_patterns_t: torch.Tensor | None = getattr(
        raw_model, "beat_vocab_patterns", None
    )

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
    ) -> torch.Tensor:
        eff_grid_w = grid_w_3d if grid_w_3d is not None else grid_w_3d_buf
        eff_pos_w = pos_w_3d if pos_w_3d is not None else pos_w_3d_buf
        eff_dice_m = dice_mask_3d if dice_mask_3d is not None else dice_mask_3d_buf
        eff_ece_c = ece_centers_2d if ece_centers_2d is not None else ece_centers_2d_buf
        vocab_patterns_buf = (
            vocab_patterns if vocab_patterns is not None else vocab_patterns_t
        )
        eff_beat_weights = batch_beat_loss_weights
        if beat_trans_upweight > 0.0 and isinstance(vocab_patterns_buf, torch.Tensor):
            trans_w = losses.compute_beat_transition_weights(
                batch_slots, batch_mask, vocab_patterns_buf, beat_trans_upweight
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
        step_loss = criterion(
            logits_x,
            batch_slots,
            batch_mask,
            **crit_kwargs,
        )
        if (
            use_beat_aux
            and aux_x is not None
            and "beat_active_logit" in aux_x
            and "beat_count_pred" in aux_x
        ):
            step_loss = step_loss + beat_aux_weight * models.compute_beat_aux_loss(
                aux_x["beat_active_logit"],
                aux_x["beat_count_pred"],
                batch_slots,
                batch_mask,
            )
        if (
            use_hold_event
            and aux_x is not None
            and "hold_start_logits" in aux_x
            and "hold_end_logits" in aux_x
            and batch_hold_slots is not None
        ):
            step_loss = step_loss + hold_event_weight * models.compute_hold_event_loss(
                aux_x["hold_start_logits"],
                aux_x["hold_end_logits"],
                batch_hold_slots,
                batch_mask,
                grid_weights=eff_grid_w,
                pos_weight=hold_event_pos_weight,
                dice_weight=hold_event_dice_weight,
                normalize_by_valid_beats=criterion.normalize_by_valid_beats,
            )
        if (
            use_beat_vocab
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
                vocab_weight=beat_vocab_weight,
                consistency_weight=beat_vocab_cons_weight,
                focal_gamma=beat_vocab_focal_gamma,
                transition_upweight=beat_trans_upweight,
                repeat_kl_weight=beat_repeat_kl_weight,
                trans_logits=aux_x.get("beat_transition_logits"),
                normalize_by_valid_beats=criterion.normalize_by_valid_beats,
            )
        if use_beat_card and aux_x is not None and "beat_card_logits" in aux_x:
            step_loss = (
                step_loss
                + beat_card_weight
                * losses.compute_beat_cardinality_loss(
                    aux_x["beat_card_logits"],
                    batch_slots,
                    batch_mask,
                    normalize_by_valid_beats=criterion.normalize_by_valid_beats,
                )
            )
        if (
            use_beat_trans
            and aux_x is not None
            and "beat_transition_logits" in aux_x
            and isinstance(vocab_patterns_buf, torch.Tensor)
        ):
            step_loss = (
                step_loss
                + beat_trans_weight
                * losses.compute_beat_transition_loss(
                    aux_x["beat_transition_logits"],
                    batch_slots,
                    batch_mask,
                    vocab_patterns_buf,
                    normalize_by_valid_beats=criterion.normalize_by_valid_beats,
                )
            )
        if (
            kd_weight > 0.0
            and batch_teacher_probs is not None
            and batch_teacher_mask is not None
        ):
            step_loss = step_loss + kd_weight * losses.compute_kd_bernoulli_loss(
                logits_x,
                batch_teacher_probs,
                batch_teacher_mask,
                temperature=kd_temperature,
                grid_weights=eff_grid_w,
                normalize_by_valid_beats=criterion.normalize_by_valid_beats,
            )
        if (
            use_global_song_style_loss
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
            step_loss = step_loss + draft_slot_loss_weight * draft_loss
        if timing_kernel_dice_weight > 0.0:
            step_loss = (
                step_loss
                + timing_kernel_dice_weight
                * losses.compute_timing_kernel_dice_loss(
                    logits_x, batch_slots, batch_mask
                )
            )
        if timing_emd_loss_weight > 0.0:
            step_loss = (
                step_loss
                + timing_emd_loss_weight
                * losses.compute_timing_emd_loss(logits_x, batch_slots, batch_mask)
            )
        if timing_peak_sharpness_weight > 0.0:
            step_loss = (
                step_loss
                + timing_peak_sharpness_weight
                * losses.compute_timing_peak_sharpness_loss(
                    logits_x, batch_slots, batch_mask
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
        return 0.5 * (loss1 + loss2) + rdrop_kl_weight * kl_loss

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
    ) -> torch.Tensor:
        if use_aux_forward:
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
        )

    def _build_self_cond_step(
        draft_logits: torch.Tensor,
        step_inputs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        draft_probs_out, remasked_out = _build_self_cond_draft_probs(
            draft_logits,
            step_inputs,
            dropout_p=self_cond_dropout,
            mask_top_ratio=self_cond_mask_top_ratio,
        )
        beat_lw_out: torch.Tensor | None = None
        if remasked_out is not None and self_cond_masked_loss_weight > 1.0:
            beat_lw_out = torch.where(
                remasked_out,
                self_cond_masked_loss_weight,
                1.0,
            )
        return draft_probs_out, beat_lw_out

    loss_from_outputs_fn: Any = _loss_from_outputs
    rdrop_tail_fn: Any = _rdrop_step_tail
    forward_and_loss_fn: Any = None
    self_cond_step_fn: Any = _build_self_cond_step
    val_criterion_fn: Any = criterion
    if target_device.type == "tpu":
        loss_from_outputs_fn = _compile_tpu_callable(_loss_from_outputs, target_device)
        val_criterion_fn = _compile_tpu_callable(criterion, target_device)
        if rdrop_kl_weight > 0.0:
            rdrop_tail_fn = _compile_tpu_callable(_rdrop_step_tail, target_device)
        else:
            forward_and_loss_fn = _compile_tpu_callable(
                _forward_and_loss, target_device
            )
        if self_cond_prob > 0.0:
            self_cond_step_fn = _compile_tpu_callable(
                _build_self_cond_step, target_device
            )

    prefetch_iter: _ThreadedPrefetchIter | None = None
    perf_warned: set[str] = set()
    try:
        if train_workers == 0:
            prefetch_iter = _ThreadedPrefetchIter(train_iter, max_prefetch=2)
            train_iter = prefetch_iter
        for epoch_idx in range(start_epoch, total_epochs):
            epoch_num = epoch_idx + 1
            last_completed_epoch = epoch_num
            t0 = time.perf_counter()
            raw_model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss_accum = torch.zeros(
                (), device=target_device, dtype=torch.float32
            )
            accum_count = 0
            data_s = 0.0
            gpu_s = 0.0
            t_wait0 = time.perf_counter()

            with runtime.GpuUtilSampler(
                target_device, enabled=(epoch_num == 2)
            ) as gpu_sampler:
                for step_in_epoch in range(steps_per_epoch):
                    raw_batch = next(train_iter)
                    data_s += time.perf_counter() - t_wait0
                    t_gpu0 = time.perf_counter()

                    current_lr = learning_rate_for_step(experiment.run, global_step)
                    _set_optimizer_lr(optimizer, current_lr)
                    raw_inputs = dict(raw_batch[0])
                    raw_slots = raw_batch[1]
                    raw_mask = raw_batch[2]
                    raw_hold_slots = raw_batch[3] if len(raw_batch) > 3 else None
                    raw_teacher_probs = raw_inputs.pop("_teacher_probs", None)
                    raw_teacher_mask = raw_inputs.pop("_teacher_mask", None)
                    if silence_neg_prob > 0.0:
                        real_beat_counts = [
                            int(v) for v in raw_mask.sum(dim=1).tolist()
                        ]
                        raw_inputs, raw_slots, raw_hold_slots, raw_teacher_probs = (
                            _apply_silence_negative_aug_impl(
                                raw_inputs,
                                raw_slots,
                                raw_hold_slots,
                                raw_mask,
                                silence_rng,
                                silence_neg_prob,
                                real_beat_counts=real_beat_counts,
                                teacher_probs=raw_teacher_probs,
                            )
                        )
                    aug_batch = (
                        (raw_inputs, raw_slots, raw_mask, raw_hold_slots)
                        if raw_hold_slots is not None
                        else (raw_inputs, raw_slots, raw_mask)
                    )
                    inputs, slots, mask, hold_slots = _move_batch(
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

                    with runtime.autocast_context(target_device, amp_dtype):

                        def _run_step_forward(
                            step_inputs: dict[str, torch.Tensor],
                            *,
                            step_draft: torch.Tensor | None = None,
                        ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
                            if use_aux_forward:
                                return (
                                    forward_aux_fn(step_inputs, draft_probs=step_draft)
                                    if step_draft is not None
                                    else forward_aux_fn(step_inputs)
                                )
                            step_logits = (
                                forward_logits_fn(step_inputs, draft_probs=step_draft)
                                if step_draft is not None
                                else forward_logits_fn(step_inputs)
                            )
                            return step_logits, None

                        use_self_cond = (
                            self_cond_prob > 0.0
                            and self_cond_rng.random() < self_cond_prob
                        )
                        if rdrop_kl_weight > 0.0:
                            inputs_pair = {
                                key: torch.cat([val, val], dim=0)
                                for key, val in inputs.items()
                            }
                            draft_probs_pair: torch.Tensor | None = None
                            beat_lw1: torch.Tensor | None = None
                            beat_lw2: torch.Tensor | None = None
                            if use_self_cond:
                                with torch.no_grad():
                                    draft_logits_p, _ = _run_step_forward(inputs_pair)
                                draft_probs_pair, remasked_pair = (
                                    _build_self_cond_draft_probs(
                                        draft_logits_p,
                                        inputs_pair,
                                        dropout_p=self_cond_dropout,
                                        mask_top_ratio=self_cond_mask_top_ratio,
                                    )
                                )
                                if (
                                    remasked_pair is not None
                                    and self_cond_masked_loss_weight > 1.0
                                ):
                                    beat_lw_pair = torch.where(
                                        remasked_pair,
                                        self_cond_masked_loss_weight,
                                        1.0,
                                    )
                                    beat_lw1, beat_lw2 = beat_lw_pair.chunk(2, dim=0)
                                    if is_tpu:
                                        beat_lw1 = beat_lw1.clone()
                                        beat_lw2 = beat_lw2.clone()
                            logits_pair, aux_pair = _run_step_forward(
                                inputs_pair, step_draft=draft_probs_pair
                            )
                            logits1, logits2 = logits_pair.chunk(2, dim=0)
                            if is_tpu:
                                # Materialize owned B-sized buffers: torch_tpu rejects
                                # non-owning chunk views backed by the 2*B storage.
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
                            loss_kw: dict[str, Any] = (
                                {
                                    "grid_w_3d": grid_w_3d_buf,
                                    "pos_w_3d": pos_w_3d_buf,
                                    "dice_mask_3d": dice_mask_3d_buf,
                                    "ece_centers_2d": ece_centers_2d_buf,
                                    "vocab_patterns": vocab_patterns_t,
                                }
                                if target_device.type == "tpu"
                                else {}
                            )
                            loss1 = loss_from_outputs_fn(
                                logits1,
                                aux1_d,
                                slots,
                                mask,
                                hold_slots,
                                teacher_probs,
                                teacher_mask,
                                beat_lw1,
                                **loss_kw,
                            )
                            loss2 = loss_from_outputs_fn(
                                logits2,
                                aux2_d,
                                slots,
                                mask,
                                hold_slots,
                                teacher_probs,
                                teacher_mask,
                                beat_lw2,
                                **loss_kw,
                            )
                            loss = (
                                rdrop_tail_fn(
                                    logits1,
                                    logits2,
                                    loss1,
                                    loss2,
                                    mask,
                                    grid_w_3d=grid_w_3d_buf,
                                )
                                if target_device.type == "tpu"
                                else rdrop_tail_fn(logits1, logits2, loss1, loss2, mask)
                            )
                        else:
                            draft_probs_step: torch.Tensor | None = None
                            beat_lw_step: torch.Tensor | None = None
                            if use_self_cond:
                                with torch.no_grad():
                                    draft_logits_s, _ = _run_step_forward(inputs)
                                draft_probs_step, beat_lw_step = self_cond_step_fn(
                                    draft_logits_s, inputs
                                )
                            tpu_loss_kw: dict[str, Any] = (
                                {
                                    "grid_w_3d": grid_w_3d_buf,
                                    "pos_w_3d": pos_w_3d_buf,
                                    "dice_mask_3d": dice_mask_3d_buf,
                                    "ece_centers_2d": ece_centers_2d_buf,
                                    "vocab_patterns": vocab_patterns_t,
                                }
                                if target_device.type == "tpu"
                                else {}
                            )
                            if forward_and_loss_fn is not None:
                                try:
                                    loss = forward_and_loss_fn(
                                        inputs,
                                        slots,
                                        mask,
                                        hold_slots,
                                        teacher_probs,
                                        teacher_mask,
                                        beat_lw_step,
                                        draft_probs_step,
                                        **tpu_loss_kw,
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
                                    forward_and_loss_fn = None
                                    logits1, aux1 = _run_step_forward(
                                        inputs, step_draft=draft_probs_step
                                    )
                                    loss = loss_from_outputs_fn(
                                        logits1,
                                        aux1,
                                        slots,
                                        mask,
                                        hold_slots,
                                        teacher_probs,
                                        teacher_mask,
                                        beat_lw_step,
                                        **tpu_loss_kw,
                                    )
                            else:
                                logits1, aux1 = _run_step_forward(
                                    inputs, step_draft=draft_probs_step
                                )
                                loss = loss_from_outputs_fn(
                                    logits1,
                                    aux1,
                                    slots,
                                    mask,
                                    hold_slots,
                                    teacher_probs,
                                    teacher_mask,
                                    beat_lw_step,
                                    **tpu_loss_kw,
                                )

                    train_loss_accum = train_loss_accum + loss.detach().float()
                    scaled_loss = loss if grad_accum == 1 else loss / float(grad_accum)
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    accum_count += 1
                    global_step += 1

                    is_last_step = step_in_epoch + 1 == steps_per_epoch
                    should_sync = (
                        _should_tpu_sync_step(
                            step_in_epoch + 1, steps_per_epoch, tpu_sync_every
                        )
                        if is_tpu
                        else True
                    )
                    if accum_count >= grad_accum or is_last_step:
                        if use_grad_scaler:
                            if clipnorm > 0.0:
                                scaler.unscale_(optimizer)
                                torch.nn.utils.clip_grad_norm_(
                                    raw_model.parameters(), clipnorm
                                )
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            if clipnorm > 0.0:
                                runtime.clip_grad_norm(
                                    raw_model.parameters(), clipnorm, target_device
                                )
                            runtime.optimizer_step(
                                optimizer,
                                target_device,
                                barrier=(should_sync and ema is None),
                            )
                        optimizer.zero_grad(set_to_none=True)
                        if ema is not None:
                            ema.update(raw_model)
                            if (not is_tpu) or should_sync:
                                runtime.mark_step(target_device)
                        accum_count = 0
                    elif is_tpu and should_sync:
                        runtime.mark_step(target_device)

                    gpu_s += time.perf_counter() - t_gpu0
                    t_wait0 = time.perf_counter()

            t_sync0 = time.perf_counter()
            if is_tpu:
                runtime.synchronize(target_device)
            mean_train_loss = float(train_loss_accum.detach().cpu().item()) / float(
                steps_per_epoch
            )
            gpu_s += time.perf_counter() - t_sync0

            stopped_early = False
            eval_ctx = (
                ema.average_parameters(raw_model)
                if ema is not None
                else contextlib.nullcontext()
            )
            with eval_ctx:
                t_val0 = time.perf_counter()
                raw_model.eval()
                val_loss_accum = torch.zeros(
                    (), device=target_device, dtype=torch.float32
                )
                val_source: Any = (
                    prepacked_val_batches
                    if prepacked_val_batches is not None
                    else iter(val_loader)
                )
                with torch.no_grad():
                    for val_idx in range(validation_steps):
                        raw_val_batch = (
                            val_source[val_idx]
                            if prepacked_val_batches is not None
                            else next(val_source)
                        )
                        val_inputs, val_slots, val_mask, _ = _move_batch(
                            raw_val_batch, target_device, audio_dtype=audio_dtype
                        )
                        with runtime.autocast_context(target_device, amp_dtype):
                            val_logits = forward_logits_fn(val_inputs)
                            val_loss = (
                                val_criterion_fn(
                                    val_logits,
                                    val_slots,
                                    val_mask,
                                    grid_weights_3d=grid_w_3d_buf,
                                    slot_pos_weights_3d=pos_w_3d_buf,
                                    dice_slot_mask_3d=dice_mask_3d_buf,
                                    soft_ece_centers_2d=ece_centers_2d_buf,
                                )
                                if target_device.type == "tpu"
                                else val_criterion_fn(val_logits, val_slots, val_mask)
                            )
                        val_loss_accum = val_loss_accum + val_loss.detach().float()
                if is_tpu:
                    runtime.synchronize(target_device)
                mean_val_loss = float(val_loss_accum.detach().cpu().item()) / float(
                    validation_steps
                )

                current_lr = float(optimizer.param_groups[0]["lr"])

                save_checkpoint(
                    raw_model,
                    last_path,
                    extra={
                        "epoch": epoch_num,
                        "val_loss": mean_val_loss,
                        "mert_cache_suffix": str(experiment.dataset.mert_cache_suffix),
                    },
                )
                if best_val_loss is None or mean_val_loss < best_val_loss:
                    prev_str = (
                        "inf" if best_val_loss is None else f"{best_val_loss:.5f}"
                    )
                    best_val_loss = mean_val_loss
                    save_checkpoint(
                        raw_model,
                        best_path,
                        extra={
                            "epoch": epoch_num,
                            "val_loss": mean_val_loss,
                            "mert_cache_suffix": str(
                                experiment.dataset.mert_cache_suffix
                            ),
                        },
                    )
                    print(
                        f"Epoch {epoch_num}: val_loss improved from {prev_str} "
                        f"to {mean_val_loss:.5f}, saving model to {best_path}",
                        flush=True,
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
                    if experiment.model.hold_event_head:
                        slot_report, hold_metrics = (
                            evaluation.evaluate_slot48_and_holds(
                                raw_model,
                                val_charts,
                                seed=experiment.run.seed,
                                max_beats=experiment.dataset.max_beats,
                                difficulty_source=experiment.dataset.difficulty_source,
                                device=target_device,
                                amp_dtype=amp_dtype,
                                batch_size=val_eval_batch_size,
                                pad_buckets=tpu_pad_buckets,
                                hold_forward_fn=forward_hold_fn,
                            )
                        )
                    else:
                        slot_report = evaluation.evaluate_slot48(
                            eval_model if is_tpu else raw_model,
                            val_charts,
                            seed=experiment.run.seed,
                            max_beats=experiment.dataset.max_beats,
                            device=target_device,
                            amp_dtype=amp_dtype,
                            batch_size=val_eval_batch_size,
                            pad_buckets=tpu_pad_buckets,
                        )
                        hold_metrics = {}

                    slot_f1_log_str = (
                        f" val_slot_f1={slot_report.f1_at_05:.4f}"
                        f"({slot_report.f1_max:.4f})"
                    )
                    hold_msg = (
                        f" hs_f1={hold_metrics['hold_start_f1']:.4f}"
                        f"({hold_metrics['hold_start_f1_max']:.4f})"
                        f" he_f1={hold_metrics['hold_end_f1']:.4f}"
                        f"({hold_metrics['hold_end_f1_max']:.4f})"
                        if hold_metrics
                        else ""
                    )
                    tb_metrics: dict[str, float] = {
                        "val_slot_f1_at_05": float(slot_report.f1_at_05),
                        "val_slot_f1_max": float(slot_report.f1_max),
                    }
                    if hold_metrics:
                        tb_metrics.update(
                            {
                                "val_hold_start_f1": float(
                                    hold_metrics["hold_start_f1"]
                                ),
                                "val_hold_start_f1_max": float(
                                    hold_metrics["hold_start_f1_max"]
                                ),
                                "val_hold_end_f1": float(hold_metrics["hold_end_f1"]),
                                "val_hold_end_f1_max": float(
                                    hold_metrics["hold_end_f1_max"]
                                ),
                            }
                        )
                    pc.log_tb_scalars(writer, epoch_num, tb_metrics)
                    if best_slot_f1 is None or slot_report.f1_at_05 > best_slot_f1:
                        prev_f1 = (
                            "None" if best_slot_f1 is None else f"{best_slot_f1:.5f}"
                        )
                        best_slot_f1 = float(slot_report.f1_at_05)
                        best_slot_f1_epoch = epoch_num
                        es_bad_evals = 0
                        f1_extra: dict[str, Any] = {
                            "epoch": epoch_num,
                            "val_slot_f1_at_05": best_slot_f1,
                            "val_slot_f1_max": float(slot_report.f1_max),
                            "mert_cache_suffix": str(
                                experiment.dataset.mert_cache_suffix
                            ),
                        }
                        if hold_metrics:
                            f1_extra["hold_event_metrics"] = hold_metrics
                        save_checkpoint(
                            raw_model,
                            best_slot_f1_path,
                            extra=f1_extra,
                        )
                        print(
                            f"Epoch {epoch_num}: val_slot_f1_at_05 improved from "
                            f"{prev_f1} to {slot_report.f1_at_05:.5f} "
                            f"(f1_max={slot_report.f1_max:.5f} @ "
                            f"{slot_report.best_threshold:.2f}{hold_msg}), saving model to "
                            f"{best_slot_f1_path}",
                            flush=True,
                        )
                    else:
                        es_bad_evals += 1
                        print(
                            f"Epoch {epoch_num}: "
                            f"val_slot_f1_at_05={slot_report.f1_at_05:.5f} "
                            f"(f1_max={slot_report.f1_max:.5f}{hold_msg}; "
                            f"best={best_slot_f1:.5f} @ ep {best_slot_f1_epoch})",
                            flush=True,
                        )
                    if es_patience > 0 and es_bad_evals >= es_patience:
                        stopped_early = True

                val_s = time.perf_counter() - t_val0
                elapsed = time.perf_counter() - t0
                print(
                    f"[ep {epoch_num:03d}/{total_epochs:03d}] "
                    f"loss={mean_train_loss:.5f} val_loss={mean_val_loss:.5f}"
                    f"{slot_f1_log_str} lr={current_lr:.2e} "
                    f"({elapsed:.2f}s data={data_s:.2f}s gpu={gpu_s:.2f}s "
                    f"val={val_s:.2f}s)",
                    flush=True,
                )
                if epoch_num == 2:
                    print(
                        runtime.format_steady_perf_line(
                            epoch_num=epoch_num,
                            gpu_s=gpu_s,
                            steps_per_epoch=steps_per_epoch,
                            batch_size=int(experiment.dataset.batch_size),
                            gpu_util_pct=gpu_sampler.peak_gpu_util_pct,
                            gpu_mem_pct=gpu_sampler.peak_mem_util_pct,
                        ),
                        flush=True,
                    )
                for perf_msg in runtime.collect_epoch_perf_warnings(
                    epoch_num=epoch_num,
                    device=target_device,
                    data_s=data_s,
                    gpu_s=gpu_s,
                    val_s=val_s,
                    steps_per_epoch=steps_per_epoch,
                    amp_dtype=amp_dtype,
                    compiled=is_compiled,
                    should_eval=True,
                    gpu_util_pct=gpu_sampler.peak_gpu_util_pct
                    if epoch_num == 2
                    else None,
                    warned_flags=perf_warned,
                ):
                    print(perf_msg, flush=True)

            if backup_every > 0 and (epoch_num % backup_every == 0 or stopped_early):
                if is_tpu:
                    runtime.synchronize(target_device)
                backup_extra: dict[str, Any] = {
                    "completed_epoch": epoch_num,
                    "global_step": global_step,
                    "optimizer_state_dict": (
                        runtime.to_cpu_state(optimizer.state_dict())
                        if is_tpu
                        else optimizer.state_dict()
                    ),
                    "best_val_loss": best_val_loss,
                    "best_slot_f1": best_slot_f1,
                    "best_slot_f1_epoch": best_slot_f1_epoch,
                    "es_bad_evals": es_bad_evals,
                }
                if ema is not None:
                    backup_extra["ema_state_dict"] = ema.state_dict()
                save_checkpoint(raw_model, backup_path, extra=backup_extra)

            if stopped_early:
                print(
                    f"[early stop] epoch={epoch_num}/{total_epochs} "
                    f"es_bad_evals={es_bad_evals}/{es_patience} "
                    f"best_slot_f1={best_slot_f1:.5f} @ ep {best_slot_f1_epoch}",
                    flush=True,
                )
                break
    finally:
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
    save_checkpoint(
        raw_model,
        save_path,
        extra={
            "epoch": last_completed_epoch,
            "mert_cache_suffix": str(experiment.dataset.mert_cache_suffix),
        },
    )
    print(f"saved {save_path}", flush=True)

    last_report = evaluation.evaluate_slot48(
        eval_model if is_tpu else raw_model,
        val_charts,
        seed=experiment.run.seed,
        max_beats=experiment.dataset.max_beats,
        device=target_device,
        amp_dtype=amp_dtype,
        batch_size=val_eval_batch_size,
        pad_buckets=tpu_pad_buckets,
    )
    _write_eval_report(last_report, output_dir / LAST_EVAL_FILENAME, weights="last")

    if best_path.is_file():
        best_model = load_placement_model(best_path, device=target_device)
        runtime.prepare_model_for_tpu(best_model, target_device)
        best_report = evaluation.evaluate_slot48(
            best_model,
            val_charts,
            seed=experiment.run.seed,
            max_beats=experiment.dataset.max_beats,
            device=target_device,
            amp_dtype=amp_dtype,
            batch_size=val_eval_batch_size,
            pad_buckets=tpu_pad_buckets,
        )
        _write_eval_report(best_report, output_dir / BEST_EVAL_FILENAME, weights="best")
        print(f"saved {best_path}", flush=True)

    if best_slot_f1_path.is_file():
        best_f1_model = load_placement_model(best_slot_f1_path, device=target_device)
        runtime.prepare_model_for_tpu(best_f1_model, target_device)
        best_f1_report = evaluation.evaluate_slot48(
            best_f1_model,
            val_charts,
            seed=experiment.run.seed,
            max_beats=experiment.dataset.max_beats,
            device=target_device,
            amp_dtype=amp_dtype,
            batch_size=val_eval_batch_size,
            pad_buckets=tpu_pad_buckets,
        )
        _write_eval_report(
            best_f1_report,
            output_dir / BEST_SLOT_F1_EVAL_FILENAME,
            weights="best_slot_f1",
        )
        print(f"saved {best_slot_f1_path}", flush=True)

    return raw_model
