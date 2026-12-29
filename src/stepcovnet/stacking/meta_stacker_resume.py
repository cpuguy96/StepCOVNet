"""Atomic per-fold CV checkpointing and report persistence for meta-stacker CLI."""

from __future__ import annotations

import collections.abc
import hashlib
import json
import pathlib
import tempfile
from typing import Any

import numpy as np
import torch

from stepcovnet.stage2.models import factory as stage2_factory

FOLD_CHECKPOINT_FORMAT = "meta_stacker_fold_cv_v1"


def _path_size_tag(path: pathlib.Path | str | None) -> str:
    """Return normalized path plus file size and mtime when the file exists on disk."""
    if not path:
        return ""
    p = pathlib.Path(path)
    if p.is_file():
        st = p.stat()
        return f"{p.resolve(strict=False).as_posix()}@{st.st_size}:{st.st_mtime_ns}"
    return p.as_posix()


def compute_fold_resume_fingerprint(
    *,
    checkpoint_paths: collections.abc.Sequence[pathlib.Path],
    logits_cache_paths: collections.abc.Sequence[pathlib.Path] = (),
    weights: collections.abc.Sequence[float],
    model_families: collections.abc.Sequence[str],
    model_backbones: collections.abc.Sequence[str],
    chart_keys_sig: str,
    stage1_aux_mode: str,
    stage2a_planner_checkpoint: pathlib.Path | str | None,
    stage1_jump_probs_npz: collections.abc.Sequence[pathlib.Path | str] | None,
    stage1_hold_probs_npz: collections.abc.Sequence[pathlib.Path | str] | None,
    stage1_jump_weights: collections.abc.Sequence[float] | None,
    stage1_hold_weights: collections.abc.Sequence[float] | None,
    flags: collections.abc.Mapping[str, Any],
) -> str:
    """Compute SHA-256 fingerprint keying meta-stacker per-fold resume files.

    Args:
        checkpoint_paths: Resolved Stage-2 checkpoint paths being stacked.
        logits_cache_paths: Resolved per-model cached K4 logits NPZ paths.
        weights: Normalized ensemble weights.
        model_families: Per-model architecture type strings.
        model_backbones: Per-model backbone tag strings.
        chart_keys_sig: Validation chart-keys signature string.
        stage1_aux_mode: Normalized Stage-1 auxiliary prior mode.
        stage2a_planner_checkpoint: Optional Stage-2A planner checkpoint path.
        stage1_jump_probs_npz: Optional Stage-1 jump probability NPZ paths.
        stage1_hold_probs_npz: Optional Stage-1 hold probability NPZ paths.
        stage1_jump_weights: Optional Stage-1 jump blend weights.
        stage1_hold_weights: Optional Stage-1 hold blend weights.
        flags: Dictionary of training/loss/early-stopping CLI hyperparameters.

    Returns:
        32-character hexadecimal SHA-256 fingerprint string.
    """
    payload: dict[str, Any] = {
        "format": FOLD_CHECKPOINT_FORMAT,
        "checkpoints": [_path_size_tag(p) for p in checkpoint_paths],
        "logits_caches": [_path_size_tag(p) for p in logits_cache_paths],
        "weights": [float(w) for w in weights],
        "model_families": [str(f) for f in model_families],
        "model_backbones": [str(b) for b in model_backbones],
        "chart_keys_sig": str(chart_keys_sig),
        "stage1_aux_mode": str(stage1_aux_mode),
        "stage2a_planner_checkpoint": _path_size_tag(stage2a_planner_checkpoint),
        "stage1_jump_probs_npz": [
            _path_size_tag(p) for p in (stage1_jump_probs_npz or ())
        ],
        "stage1_hold_probs_npz": [
            _path_size_tag(p) for p in (stage1_hold_probs_npz or ())
        ],
        "stage1_jump_weights": (
            [float(w) for w in stage1_jump_weights] if stage1_jump_weights else None
        ),
        "stage1_hold_weights": (
            [float(w) for w in stage1_hold_weights] if stage1_hold_weights else None
        ),
        "flags": dict(flags),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def fold_checkpoint_path(out_ckpt: pathlib.Path, fold_idx: int) -> pathlib.Path:
    """Return hidden sibling path ``.{stem}_fold_{k}.pt`` for a CV fold."""
    return out_ckpt.parent / f".{out_ckpt.stem}_fold_{int(fold_idx)}.pt"


def save_fold_checkpoint(
    path: pathlib.Path,
    *,
    fingerprint: str,
    fold_idx: int,
    n_folds: int,
    max_epochs: int,
    va_chart_indices: collections.abc.Sequence[int],
    ep_va_list: list[list[np.ndarray]],
) -> None:
    """Atomically save one completed CV fold's OOF predictions to ``path``."""
    payload = {
        "format": FOLD_CHECKPOINT_FORMAT,
        "fingerprint": str(fingerprint),
        "fold_idx": int(fold_idx),
        "n_folds": int(n_folds),
        "max_epochs": int(max_epochs),
        "va_chart_indices": [int(i) for i in va_chart_indices],
        "ep_va_list": ep_va_list,
    }
    stage2_factory.atomic_torch_save(payload, path)


def load_fold_checkpoint(
    path: pathlib.Path,
    *,
    fingerprint: str,
    fold_idx: int,
    n_folds: int,
    max_epochs: int,
    va_chart_indices: collections.abc.Sequence[int],
) -> list[list[np.ndarray]] | None:
    """Load and validate a cached CV fold checkpoint, returning ``None`` on mismatch."""
    if not path.is_file():
        return None
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(loaded, dict):
        return None
    expected_indices = [int(i) for i in va_chart_indices]
    try:
        loaded_fold_idx = int(loaded.get("fold_idx", -1))
        loaded_n_folds = int(loaded.get("n_folds", -1))
        loaded_max_epochs = int(loaded.get("max_epochs", -1))
    except (TypeError, ValueError):
        return None
    if (
        loaded.get("format") != FOLD_CHECKPOINT_FORMAT
        or str(loaded.get("fingerprint", "")) != str(fingerprint)
        or loaded_fold_idx != int(fold_idx)
        or loaded_n_folds != int(n_folds)
        or loaded_max_epochs != int(max_epochs)
        or loaded.get("va_chart_indices") != expected_indices
    ):
        return None
    ep_va_list = loaded.get("ep_va_list")
    if (
        not isinstance(ep_va_list, list)
        or not ep_va_list
        or len(ep_va_list) > int(max_epochs)
    ):
        return None
    for ep_va in ep_va_list:
        if not isinstance(ep_va, list) or len(ep_va) != len(expected_indices):
            return None
        if not all(isinstance(arr, np.ndarray) for arr in ep_va):
            return None
    return ep_va_list


def cleanup_fold_checkpoints(out_ckpt: pathlib.Path, n_folds: int) -> None:
    """Unlink temporary ``.{stem}_fold_{k}.pt`` files after final outputs commit."""
    for fold_idx in range(int(n_folds)):
        fold_checkpoint_path(out_ckpt, fold_idx).unlink(missing_ok=True)


def atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    """Atomically write JSON ``payload`` to ``path`` via sibling temp file replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp.json",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            tmp_file.write(json.dumps(payload, indent=2) + "\n")
            tmp_file.flush()
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


__all__ = [
    "FOLD_CHECKPOINT_FORMAT",
    "atomic_write_json",
    "cleanup_fold_checkpoints",
    "compute_fold_resume_fingerprint",
    "fold_checkpoint_path",
    "load_fold_checkpoint",
    "save_fold_checkpoint",
]
