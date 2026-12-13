"""Shared helpers for Stage-1 placement training, datasets, evaluation, and CLIs."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.core import serde as _serde
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import training_index

BEST_CHECKPOINT_FILENAME = "best.pt"
BEST_SLOT_F1_CHECKPOINT_FILENAME = "best_slot_f1.pt"
LAST_CHECKPOINT_FILENAME = "last.pt"
BACKUP_DIRNAME = "backup"
BACKUP_FILENAME = "resume.pt"
LAST_EVAL_FILENAME = "eval_val_slot48.json"
BEST_EVAL_FILENAME = "eval_val_slot48_best.json"
BEST_SLOT_F1_EVAL_FILENAME = "eval_val_slot48_best_f1.json"


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module when wrapped by ``torch.compile``.

    Args:
        model: Raw or compiled PyTorch module.

    Returns:
        Unwrapped ``nn.Module`` (or ``model`` if ``_orig_mod`` is absent).
    """
    orig_mod = getattr(model, "_orig_mod", model)
    return orig_mod if isinstance(orig_mod, nn.Module) else model


def init_xavier_uniform(module: nn.Module) -> None:
    """Apply Glorot/Xavier uniform weights and zero bias to Linear/Conv layers.

    Args:
        module: Layer to initialize in place.
    """
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def resolve_model_device(
    model: nn.Module,
    device: torch.device | None,
) -> torch.device:
    """Return ``device`` when given, otherwise infer from ``model`` parameters.

    Args:
        model: PyTorch module whose parameter device is inspected as fallback.
        device: Optional explicit target device.

    Returns:
        Target ``torch.device`` (defaults to CPU for parameterless modules).
    """
    if device is not None:
        return device
    first_param = next(model.parameters(), None)
    return first_param.device if first_param is not None else torch.device("cpu")


def to_device_batch(
    inputs_np: dict[str, Any],
    target_np: Any,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Convert NumPy input dicts and targets to ``float32`` tensors on ``device``.

    Args:
        inputs_np: Mapping of input feature names to array-like values.
        target_np: Target array-like values.
        device: Destination PyTorch device.

    Returns:
        Tuple ``(inputs_tensor_dict, target_tensor)`` on ``device``.
    """
    return (
        {
            key: torch.as_tensor(val, dtype=torch.float32, device=device)
            for key, val in inputs_np.items()
        },
        torch.as_tensor(target_np, dtype=torch.float32, device=device),
    )


def limit_songs[T](
    entries: list[T],
    max_songs: int,
    key_fn: Callable[[T], str],
) -> list[T]:
    """Keep manifest rows belonging to the first ``max_songs`` unique songs.

    Args:
        entries: Manifest rows already sorted in iteration order.
        max_songs: Maximum unique songs to retain (negative keeps all).
        key_fn: Callable returning the unique song key for an entry.

    Returns:
        Filtered list of manifest entries.
    """
    if max_songs < 0:
        return list(entries)
    seen: set[str] = set()
    kept: list[T] = []
    for entry in entries:
        key = key_fn(entry)
        if key not in seen:
            if len(seen) >= max_songs:
                continue
            seen.add(key)
        kept.append(entry)
    return kept


def filter_and_sort_entries[T](
    entries: list[T],
    split: str,
    *,
    include_bundles: Any = (),
    exclude_bundles: Any = (),
    exclude_difficulties: Any = (),
    exclude_normalized_ids: Any = (),
) -> list[T]:
    """Filter manifest entries to ``split`` with bundle, difficulty, and ID rules.

    Args:
        entries: Manifest rows from ``training_index.json``.
        split: Target split name (e.g. ``"train"`` or ``"val"``).
        include_bundles: Optional bundle whitelist.
        exclude_bundles: Optional bundle blacklist.
        exclude_difficulties: Optional lowercase difficulty blacklist.
        exclude_normalized_ids: Additional song IDs to exclude alongside
            ``PERMANENT_HOLDOUT_NORMALIZED_IDS``.

    Returns:
        Deterministically sorted manifest entries for ``split``.
    """
    filtered = [entry for entry in entries if entry.split == split]  # type: ignore[attr-defined]
    if include_bundles:
        include_set = set(include_bundles)
        filtered = [
            entry
            for entry in filtered
            if entry.normalized_bundle in include_set  # type: ignore[attr-defined]
        ]
    if exclude_bundles:
        exclude_set = set(exclude_bundles)
        filtered = [
            entry
            for entry in filtered
            if entry.normalized_bundle not in exclude_set  # type: ignore[attr-defined]
        ]
    if exclude_difficulties:
        excluded_diffs = {str(diff).strip().lower() for diff in exclude_difficulties}
        filtered = [
            entry
            for entry in filtered
            if str(entry.difficulty).strip().lower() not in excluded_diffs  # type: ignore[attr-defined]
        ]
    filtered.sort(
        key=lambda entry: (
            entry.split,  # type: ignore[attr-defined]
            entry.normalized_bundle,  # type: ignore[attr-defined]
            entry.normalized_id,  # type: ignore[attr-defined]
            entry.chart_index,  # type: ignore[attr-defined]
        )
    )
    excluded_ids = set(prep_constants.PERMANENT_HOLDOUT_NORMALIZED_IDS) | {
        str(song_id).strip()
        for song_id in exclude_normalized_ids
        if str(song_id).strip()
    }
    if excluded_ids:
        before = len(filtered)
        filtered = [
            entry
            for entry in filtered
            if entry.normalized_id not in excluded_ids  # type: ignore[attr-defined]
        ]
        print(
            f"excluded {before - len(filtered)} {split} rows ({sorted(excluded_ids)})",
            flush=True,
        )
    return filtered


def resolve_data_root(
    dataset_config: Any,
    training_index_mod: Any = training_index,
) -> str:
    """Resolve the prepared output root for audio and chart paths.

    Args:
        dataset_config: Dataset configuration with ``data_root`` and
            ``training_index_path``.
        training_index_mod: Optional ``training_index`` module reference
            (allows test monkeypatching).

    Returns:
        Absolute data root directory string.
    """
    configured = str(dataset_config.data_root).strip()
    if configured:
        return configured
    index_path = dataset_config.training_index_path
    loaded_index = training_index_mod.load_training_index(index_path)
    return str(training_index_mod.resolve_output_dir(loaded_index, index_path))


def setup_train_env(
    run_cfg: Any,
    device: str | torch.device | None,
    precision: str = "fp32",
) -> tuple[torch.device, torch.dtype | None, Any, pathlib.Path]:
    """Seed RNGs, configure device/AMP/GradScaler, and create output directory.

    Args:
        run_cfg: Run configuration carrying ``seed`` and ``model_output_dir``.
        device: Target compute device override.
        precision: Precision mode string (``"fp32"``, ``"bf16"``, ``"fp16"``,
            ``"auto"``).

    Returns:
        ``(target_device, amp_dtype, grad_scaler, output_dir)``.
    """
    runtime.set_seed(run_cfg.seed)
    target_device = runtime.resolve_device(device)
    runtime.configure_cuda_performance(target_device)
    amp_dtype = runtime.resolve_amp_dtype(precision, target_device)
    use_scaler = target_device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)  # type: ignore[attr-defined]
    output_dir = pathlib.Path(run_cfg.model_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return target_device, amp_dtype, scaler, output_dir


def load_train_val_splits(
    datasets_mod: Any,
    dataset_cfg: Any,
    training_index_mod: Any = None,
) -> tuple[list[Any], list[Any]]:
    """Load non-empty ``train`` and ``val`` chart lists via ``datasets_mod``.

    Args:
        datasets_mod: Placement dataset module exposing ``load_split_charts``.
        dataset_cfg: Placement dataset configuration.
        training_index_mod: Optional ``training_index`` module for split names.

    Returns:
        Tuple ``(train_charts, val_charts)``.

    Raises:
        ValueError: If either split is empty.
    """
    train_split = (
        training_index_mod.SPLIT_TRAIN if training_index_mod is not None else "train"
    )
    val_split = (
        training_index_mod.SPLIT_VAL if training_index_mod is not None else "val"
    )
    train_charts = datasets_mod.load_split_charts(dataset_cfg, train_split)
    val_charts = datasets_mod.load_split_charts(dataset_cfg, val_split)
    if not train_charts:
        raise ValueError("train split is empty")
    if not val_charts:
        raise ValueError("val split is empty")
    return train_charts, val_charts


def eval_batch_loss(
    model: Any,
    val_charts: list[Any],
    val_steps: int,
    seed: int,
    sample_fn: Callable[..., tuple[dict[str, Any], Any]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    """Compute mean validation batch loss over ``val_steps`` deterministic batches.

    Args:
        model: Placement model exposing ``forward_logits``.
        val_charts: Loaded validation charts.
        val_steps: Number of validation batches to average.
        seed: Deterministic RNG seed for validation sampling.
        sample_fn: Sampler callable accepting ``(charts, rng=rng)``.
        loss_fn: Criterion callable accepting ``(logits, targets)``.
        device: Target compute device.
        amp_dtype: Optional autocast dtype.

    Returns:
        Scalar mean validation loss.
    """
    model.eval()
    val_loss_accum = torch.zeros((), device=device, dtype=torch.float32)
    val_rng = np.random.default_rng(seed)
    with torch.no_grad():
        for _ in range(val_steps):
            val_inputs_np, val_target_np = sample_fn(val_charts, rng=val_rng)
            val_inputs, val_targets = to_device_batch(
                val_inputs_np, val_target_np, device
            )
            with runtime.autocast_context(device, amp_dtype):
                val_logits = model.forward_logits(val_inputs)
                val_loss = loss_fn(val_logits, val_targets)
            val_loss_accum += val_loss.detach().float()
    return float(val_loss_accum.item()) / float(val_steps)


def save_checkpoint(
    model: nn.Module,
    path: str | os.PathLike[str],
    *,
    extra: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Atomically save a placement checkpoint with ``model_config`` and CPU weights.

    Args:
        model: Placement model (may be ``torch.compile``-wrapped).
        path: Destination ``.pt`` file path.
        extra: Optional metadata dictionary merged into the saved payload.

    Returns:
        Saved :class:`pathlib.Path`.
    """
    unwrapped = unwrap_model(model)
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cfg_fn = getattr(unwrapped, "model_config", None)
    payload: dict[str, Any] = {
        "model_config": cfg_fn() if callable(cfg_fn) else {},
        "state_dict": {
            key: tensor.detach().cpu() for key, tensor in unwrapped.state_dict().items()
        },
    }
    if extra:
        payload.update(extra)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.tmp"
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def load_state_payload(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a placement ``.pt`` checkpoint payload onto CPU.

    Args:
        path: Path to a saved checkpoint file.

    Returns:
        Deserialized checkpoint dictionary.
    """
    return torch.load(pathlib.Path(path), map_location="cpu", weights_only=False)


def tensorboard_run_log_dir(
    callback_root_dir: str,
    model_name: str,
    *,
    default_name: str = "placement",
) -> pathlib.Path:
    """Create and return a timestamped TensorBoard log directory.

    Args:
        callback_root_dir: Root directory containing stage ``logs/``.
        model_name: Run label suffix.
        default_name: Fallback run label when ``model_name`` is blank.

    Returns:
        Created log directory ``{callback_root_dir}/logs/{YYYYMMDD-HHMMSS}-{name}``.
    """
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_name = str(model_name).strip() or default_name
    log_dir = pathlib.Path(callback_root_dir) / "logs" / f"{stamp}-{safe_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def open_summary_writer(
    run_cfg: Any,
    tensorboard_dir_fn: Callable[[str, str], pathlib.Path],
) -> Any:
    """Create a TensorBoard ``SummaryWriter`` when ``callback_root_dir`` is set.

    Args:
        run_cfg: Run configuration carrying ``callback_root_dir`` and
            ``model_name``.
        tensorboard_dir_fn: Callable resolving the timestamped log directory.

    Returns:
        Initialized ``SummaryWriter`` or ``None``.
    """
    if not run_cfg.callback_root_dir:
        return None
    log_dir = tensorboard_dir_fn(run_cfg.callback_root_dir, run_cfg.model_name)
    return runtime.create_summary_writer(log_dir)


def log_tb_scalars(writer: Any, step: int, scalars: dict[str, float]) -> None:
    """Log scalar metrics to TensorBoard and flush if ``writer`` is active.

    Args:
        writer: Optional TensorBoard ``SummaryWriter``.
        step: Global epoch or step index.
        scalars: Mapping from tag name to scalar float value.
    """
    if writer is None:
        return
    for tag, value in scalars.items():
        writer.add_scalar(tag, float(value), step)
    writer.flush()


def write_eval_report(
    path: str | os.PathLike[str],
    payload: dict[str, Any],
    *,
    echo: bool = False,
) -> str:
    """Serialize an evaluation report payload to formatted JSON and optionally print it.

    Args:
        path: Destination JSON file path.
        payload: JSON-serializable report dictionary.
        echo: Print formatted JSON to stdout when True.

    Returns:
        Formatted JSON string written to disk.
    """
    text = json.dumps(payload, indent=2)
    _serde.save_json(path, payload)
    if echo:
        print(text)
    return text


def build_adam_optimizer(
    params: Any,
    *,
    lr: float,
    weight_decay: float,
    fused: bool,
) -> torch.optim.Optimizer:
    """Build AdamW (when ``weight_decay > 0``) or Adam with ``eps=1e-7``.

    Args:
        params: Parameter iterable or parameter group list.
        lr: Initial learning rate.
        weight_decay: Decoupled weight decay (0.0 uses plain Adam).
        fused: Whether fused CUDA Adam kernels are enabled.

    Returns:
        Configured PyTorch optimizer.
    """
    if weight_decay > 0.0:
        return torch.optim.AdamW(
            params,
            lr=lr,
            weight_decay=float(weight_decay),
            eps=1e-7,
            fused=fused,
        )
    return torch.optim.Adam(params, lr=lr, eps=1e-7, fused=fused)


def resolve_preferred_checkpoint(
    model_dir: str | os.PathLike[str],
    model_name: str,
    model_path: str = "",
    *,
    include_slot_f1: bool = True,
    include_last: bool = True,
    require_exists: bool = False,
) -> str:
    """Resolve an explicit or preferred checkpoint path under ``model_dir``.

    Args:
        model_dir: Output directory containing trained checkpoints.
        model_name: Base run name for ``{model_name}.pt``.
        model_path: Optional explicit checkpoint path override.
        include_slot_f1: Check ``best_slot_f1.pt`` first when True.
        include_last: Check ``last.pt`` after ``{model_name}.pt`` when True.
        require_exists: If True, fall back to a unique ``*.pt`` in ``model_dir``
            or raise ``FileNotFoundError`` when none matches.

    Returns:
        Resolved checkpoint path string.

    Raises:
        FileNotFoundError: When ``require_exists=True`` and no preferred or
            unique ``.pt`` checkpoint exists in ``model_dir``.
    """
    if model_path:
        return model_path
    dir_path = pathlib.Path(model_dir)
    named = dir_path / f"{model_name}.pt"
    candidates: list[pathlib.Path] = []
    if include_slot_f1:
        candidates.append(dir_path / BEST_SLOT_F1_CHECKPOINT_FILENAME)
    candidates.append(dir_path / BEST_CHECKPOINT_FILENAME)
    candidates.append(named)
    if include_last:
        candidates.append(dir_path / LAST_CHECKPOINT_FILENAME)

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    if not require_exists:
        return str(dir_path / BEST_CHECKPOINT_FILENAME if include_slot_f1 else named)

    pt_files = sorted(path.name for path in dir_path.glob("*.pt"))
    if len(pt_files) != 1:
        raise FileNotFoundError(
            f"expected best_slot_f1.pt, best.pt, {named.name}, last.pt, or one "
            f".pt in {dir_path}, found {pt_files!r}"
        )
    return str(dir_path / pt_files[0])


def build_base_eval_parser(
    description: str,
    *,
    split_default: str = training_index.SPLIT_VAL,
    split_help: str | None = None,
    device_help: str | None = None,
) -> argparse.ArgumentParser:
    """Build the common Stage-1 placement evaluation CLI argument parser.

    Args:
        description: Program help description.
        split_default: Default manifest split name.
        split_help: Optional help string for ``--split``.
        device_help: Optional help string for ``--device``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model_path", default="")
    parser.add_argument("--output", default="")
    if split_help is not None:
        parser.add_argument("--split", default=split_default, help=split_help)
    else:
        parser.add_argument("--split", default=split_default)
    if device_help is not None:
        parser.add_argument("--device", type=str, default="auto", help=device_help)
    else:
        parser.add_argument("--device", default="auto")
    return parser


def build_base_train_parser(
    description: str,
    *,
    config_help: str = "Path to placement JSON config",
    precision_default: str | None = "fp32",
    precision_help: str | None = None,
    device_help: str | None = None,
    include_fresh: bool = True,
    fresh_help: str | None = None,
) -> argparse.ArgumentParser:
    """Build the common Stage-1 placement training CLI argument parser.

    Args:
        description: Program help description.
        config_help: Help text for ``--config``.
        precision_default: Default value for ``--precision``.
        precision_help: Optional help string for ``--precision``.
        device_help: Optional help string for ``--device``.
        include_fresh: Register ``--fresh`` flag when True.
        fresh_help: Optional help string for ``--fresh``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help=config_help)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps_per_epoch", type=int, default=None)
    parser.add_argument("--model_output_dir", type=str, default=None)
    if device_help is not None:
        parser.add_argument("--device", type=str, default="auto", help=device_help)
    else:
        parser.add_argument("--device", type=str, default="auto")
    if precision_help is not None:
        parser.add_argument(
            "--precision",
            type=str,
            default=precision_default,
            choices=("fp32", "bf16", "fp16", "auto"),
            help=precision_help,
        )
    else:
        parser.add_argument(
            "--precision",
            type=str,
            default=precision_default,
            choices=("fp32", "bf16", "fp16", "auto"),
        )
    if include_fresh:
        if fresh_help is not None:
            parser.add_argument("--fresh", action="store_true", help=fresh_help)
        else:
            parser.add_argument("--fresh", action="store_true")
    return parser


def apply_train_cli_overrides(
    run_cfg: Any,
    args: Any,
    *,
    apply_fresh: bool = True,
) -> None:
    """Apply common CLI training overrides onto a placement run config.

    Args:
        run_cfg: Mutable run config object.
        args: Parsed CLI namespace from :func:`build_base_train_parser`.
        apply_fresh: Disable resume when ``args.fresh`` is True.
    """
    if args.epochs is not None:
        run_cfg.epoch = args.epochs
    if args.steps_per_epoch is not None:
        run_cfg.steps_per_epoch = args.steps_per_epoch
    if args.model_output_dir:
        run_cfg.model_output_dir = args.model_output_dir
    if apply_fresh and getattr(args, "fresh", False):
        run_cfg.resume = False
