"""Family/backbone grouping and distribution normalization for meta-stacker."""

from __future__ import annotations

import collections.abc
import pathlib
from typing import Any

import numpy as np

from stepcovnet.stacking.meta_stacker_features import constants as feat_const

__all__ = [
    "compute_backbone_weights",
    "infer_model_backbone",
    "normalize_model_distributions",
    "normalize_weights",
    "resolve_backbone_groups",
    "resolve_family_groups",
]


def normalize_weights(
    n_models: int, weights: collections.abc.Sequence[float] | None
) -> np.ndarray:
    """Return normalized float64 model weights summing to 1.0."""
    if n_models < 1:
        raise ValueError(f"Expected at least 1 model, got {n_models}")
    if weights is None:
        return np.full((n_models,), 1.0 / float(n_models), dtype=np.float64)
    if len(weights) != n_models:
        raise ValueError(
            f"weights length ({len(weights)}) must match models ({n_models})"
        )
    arr = np.asarray([float(w) for w in weights], dtype=np.float64)
    total = float(arr.sum())
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)) or total <= 0.0:
        raise ValueError(
            f"weights must be finite non-negative with positive sum: {arr}"
        )
    return arr / total


def resolve_family_groups(
    n_models: int,
    model_families: collections.abc.Sequence[str] | None,
) -> list[list[int]]:
    """Group model indices by family label when 2+ distinct families exist."""
    if not model_families:
        return []
    if len(model_families) != n_models:
        raise ValueError(
            f"model_families length ({len(model_families)}) must match models ({n_models})"
        )
    by_fam: dict[str, list[int]] = {}
    for idx, fam in enumerate(model_families):
        key = str(fam).strip().lower() or f"model_{idx}"
        by_fam.setdefault(key, []).append(idx)
    if len(by_fam) < 2:
        return []
    return list(by_fam.values())


def _backbone_sort_key(backbone: str) -> tuple[int, str]:
    """Order canonical single backbones (mert=0, muq=1) ahead of dual_ssl/others."""
    if backbone == "mert":
        return (0, backbone)
    if backbone == "muq":
        return (1, backbone)
    return (2, backbone)


def resolve_backbone_groups(
    n_models: int,
    model_backbones: collections.abc.Sequence[str] | None,
) -> list[list[int]]:
    """Group model indices by backbone tag when 2+ distinct backbones exist.

    Prioritizes ``("mert", "muq")`` at indices ``0`` and ``1`` when present
    so cross-backbone contrast features (``[0] - [1]``) preserve pure
    MERT-vs-MuQ disagreement even when ``"dual_ssl"`` or other tags are added.

    Args:
        n_models: Expected number of ensemble models.
        model_backbones: Optional sequence of backbone labels (e.g. ``"mert"``,
            ``"muq"``, ``"dual_ssl"``) aligned with ensemble members.

    Returns:
        Ordered list of model index lists when at least 2 distinct backbones
        are present; otherwise an empty list.

    Raises:
        ValueError: If ``model_backbones`` is non-empty and its length differs
            from ``n_models``.
    """
    if not model_backbones:
        return []
    if len(model_backbones) != n_models:
        raise ValueError(
            f"model_backbones length ({len(model_backbones)}) must match models ({n_models})"
        )
    by_bb: dict[str, list[int]] = {}
    for idx, bb in enumerate(model_backbones):
        key = str(bb).strip().lower() or f"backbone_{idx}"
        by_bb.setdefault(key, []).append(idx)
    if len(by_bb) < 2:
        return []
    return [by_bb[key] for key in sorted(by_bb.keys(), key=_backbone_sort_key)]


def compute_backbone_weights(
    n_models: int,
    w_arr: np.ndarray,
    backbone_groups: collections.abc.Sequence[collections.abc.Sequence[int]],
) -> np.ndarray | None:
    """Return ``(G, M)`` within-backbone normalized weights, or None if ``G < 2``.

    Args:
        n_models: Number of ensemble members ``M``.
        w_arr: Ensemble weights of shape ``(M,)``.
        backbone_groups: Grouped member indices from :func:`resolve_backbone_groups`.

    Returns:
        Float32 matrix of shape ``(G, M)`` where each row sums to ``1.0``, or
        ``None`` when fewer than 2 backbone groups exist.
    """
    if len(backbone_groups) < 2:
        return None
    bb_w = np.zeros((len(backbone_groups), int(n_models)), dtype=np.float64)
    for g_i, grp in enumerate(backbone_groups):
        if not grp:
            continue
        grp_idx = np.asarray(grp, dtype=np.int64)
        sub_w = np.maximum(np.asarray(w_arr[grp_idx], dtype=np.float64), 0.0)
        tot = float(sub_w.sum())
        if tot > 0.0:
            bb_w[g_i, grp_idx] = sub_w / tot
        else:
            bb_w[g_i, grp_idx] = 1.0 / float(len(grp_idx))
    return bb_w.astype(np.float32)


def infer_model_backbone(
    checkpoint_path: str | pathlib.Path,
    experiment_config: Any = None,
) -> str:
    """Infer canonical audio backbone tag (``"mert"``, ``"muq"``, ``"dual_ssl"``, etc.) from metadata.

    Args:
        checkpoint_path: Path to the Stage-2 model checkpoint.
        experiment_config: Optional loaded ``SelectionExperimentConfig`` object.

    Returns:
        Lowercase backbone string such as ``"dual_ssl"``, ``"muq"``, ``"mert"``,
        or ``"unknown"``.
    """
    ds = getattr(experiment_config, "dataset", None)
    sec_suffix = str(getattr(ds, "secondary_mert_file_suffix", "") or "").strip()
    if sec_suffix:
        return "dual_ssl"
    suffix = str(getattr(ds, "mert_file_suffix", "") or "").lower()
    if "muq" in suffix:
        return "muq"
    if "mert" in suffix:
        return "mert"
    path_str = pathlib.Path(checkpoint_path).as_posix().lower()
    if "muq" in path_str:
        return "muq"
    if "mert" in path_str:
        return "mert"
    audio_type = str(getattr(ds, "audio_feature_type", "") or "").lower()
    if audio_type and audio_type != "none":
        return audio_type
    return "unknown"


def normalize_model_distributions(
    arrays: collections.abc.Sequence[np.ndarray] | np.ndarray,
    *,
    is_logits: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(probs, log_probs)`` of shape ``(M, 256)`` in float64."""
    mat = np.stack([np.asarray(a, dtype=np.float64) for a in arrays], axis=0)
    if is_logits:
        shifted = mat - np.max(mat, axis=-1, keepdims=True)
        exp_m = np.exp(shifted)
        probs = exp_m / np.maximum(
            np.sum(exp_m, axis=-1, keepdims=True), feat_const.META_NORM_EPS
        )
    else:
        probs = np.maximum(mat, 0.0)
        probs = probs / np.maximum(
            np.sum(probs, axis=-1, keepdims=True), feat_const.META_NORM_EPS
        )
    clipped = np.clip(probs, feat_const.META_PROB_EPS, 1.0)
    return clipped, np.log(clipped)
