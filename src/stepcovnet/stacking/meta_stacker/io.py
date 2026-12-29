"""Checkpoint persistence for CausalEnsembleMetaStacker."""

from __future__ import annotations

import pathlib
from typing import Any

import torch

from stepcovnet import runtime
from stepcovnet.stacking import meta_stacker_features
from stepcovnet.stacking.meta_stacker import model as model_mod
from stepcovnet.stage2.models import factory as stage2_factory

__all__ = [
    "is_meta_stacker_checkpoint",
    "load_meta_stacker_checkpoint",
    "save_meta_stacker_checkpoint",
]


def is_meta_stacker_checkpoint(checkpoint_path: str | pathlib.Path) -> bool:
    """Return True if ``checkpoint_path`` holds a saved Stage-2 meta-stacker.

    Args:
        checkpoint_path: Path to a candidate ``.pt`` file.

    Returns:
        True iff the file exists and carries :data:`model_mod.META_STACKER_FORMAT`.
    """
    path = pathlib.Path(checkpoint_path)
    if not path.is_file():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False
    return (
        isinstance(payload, dict)
        and payload.get("format") == model_mod.META_STACKER_FORMAT
    )


def save_meta_stacker_checkpoint(
    path: str | pathlib.Path,
    model: model_mod.CausalEnsembleMetaStacker,
    *,
    extra: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Save a trained :class:`model_mod.CausalEnsembleMetaStacker` checkpoint to ``path``.

    Args:
        path: Output ``.pt`` file path.
        model: Trained meta-stacker module.
        extra: Optional metadata dictionary persisted alongside weights.

    Returns:
        Resolved :class:`pathlib.Path` written to disk.
    """
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_out: dict[str, Any] = {
        "n_models": int(model.n_models),
        "top_k": int(model.top_k),
        "seq_dim": int(model.seq_dim),
        "model_families": list(model.model_families),
        "weights": list(model.weights),
        "dropout": float(model.dropout),
    }
    if model.model_backbones:
        cfg_out["model_backbones"] = list(model.model_backbones)
    if model.use_kind_calibration_features:
        cfg_out["use_kind_calibration_features"] = True
    if getattr(model, "stage1_aux_mode", "none") != "none":
        cfg_out["stage1_aux_mode"] = str(model.stage1_aux_mode)
    payload: dict[str, Any] = {
        "format": model_mod.META_STACKER_FORMAT,
        "config": cfg_out,
        "state_dict": model.state_dict(),
    }
    if extra is not None:
        payload["extra"] = extra
    stage2_factory.atomic_torch_save(payload, out_path)
    return out_path


def load_meta_stacker_checkpoint(
    checkpoint_path: str | pathlib.Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[model_mod.CausalEnsembleMetaStacker, dict[str, Any]]:
    """Load a :class:`model_mod.CausalEnsembleMetaStacker` checkpoint from ``checkpoint_path``.

    Args:
        checkpoint_path: Path to a saved ``stepcovnet_selection_meta_stacker_v1`` ``.pt``.
        device: Target compute device (defaults to ``"cpu"``).

    Returns:
        Tuple ``(model, extra)`` with ``model`` set to ``eval()`` on ``device``.

    Raises:
        ValueError: If ``checkpoint_path`` is missing or has an invalid format.
    """
    target_device = (
        runtime.resolve_device(device) if isinstance(device, str) else device
    )
    payload = torch.load(
        pathlib.Path(checkpoint_path), map_location="cpu", weights_only=False
    )
    if (
        not isinstance(payload, dict)
        or payload.get("format") != model_mod.META_STACKER_FORMAT
        or not isinstance(payload.get("config"), dict)
        or not isinstance(payload.get("state_dict"), dict)
    ):
        raise ValueError(
            f"Unsupported Stage-2 meta-stacker checkpoint: {checkpoint_path}"
        )
    cfg = payload["config"]
    model = model_mod.CausalEnsembleMetaStacker(
        n_models=int(cfg["n_models"]),
        top_k=int(cfg.get("top_k", meta_stacker_features.DEFAULT_META_TOP_K)),
        seq_dim=int(cfg.get("seq_dim", meta_stacker_features.DEFAULT_META_SEQ_DIM)),
        model_families=cfg.get("model_families", ()),
        model_backbones=cfg.get("model_backbones", ()),
        use_kind_calibration_features=bool(
            cfg.get("use_kind_calibration_features", False)
        ),
        stage1_aux_mode=str(cfg.get("stage1_aux_mode", "none")),
        weights=cfg.get("weights", ()),
        dropout=float(cfg.get("dropout", 0.3)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(target_device)
    model.eval()
    extra = payload.get("extra", {})
    return model, extra if isinstance(extra, dict) else {}
