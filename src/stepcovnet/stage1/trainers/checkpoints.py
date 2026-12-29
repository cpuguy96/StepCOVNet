"""Checkpoint saving, loading, warm-start initialization, and TensorBoard paths."""

from __future__ import annotations

import collections.abc
import pathlib
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models

RETIRED_MODEL_CONFIG_KEYS = frozenset(
    {
        "early_film",
        "cyclic_measure_pos",
        "continuous_beat_conv",
        "use_nps_condition",
    }
)

OPTIONAL_WARMSTART_PREFIXES = (
    "hold_event.",
    "beat_aux.",
    "song_progress_proj.",
    "beat_act_proj.",
    "struct_bar_proj.",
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
    "cascade_head.",
    "beat_mert.sec_norm.",
    "beat_mert.sec_proj0.",
    "beat_mert.fusion_gate.",
    "beat_mert.tert_norm.",
    "beat_mert.tert_proj0.",
    "beat_mert.tri_fusion_gate.",
    "beat_mert.layer_gate.",
    "layer_gate.",
    "offset_head.",
)


def serialize_beat_hmm_params(
    params: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, torch.Tensor]:
    """Serialize ``(vocab_patterns, log_uni, log_trans)`` to plain CPU tensors.

    Stored as pure tensors so checkpoints stay compatible with both
    ``weights_only=False`` and ``weights_only=True``.
    """
    vocab, log_uni, log_trans = params
    return {
        "vocab_patterns": torch.as_tensor(np.asarray(vocab, dtype=np.float32))
        .contiguous()
        .cpu(),
        "log_uni": torch.as_tensor(np.asarray(log_uni, dtype=np.float64))
        .contiguous()
        .cpu(),
        "log_trans": torch.as_tensor(np.asarray(log_trans, dtype=np.float64))
        .contiguous()
        .cpu(),
    }


def deserialize_beat_hmm_params(
    raw: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Restore ``(vocab_patterns, log_uni, log_trans)`` as float64 arrays if valid."""
    if raw is None:
        return None
    if isinstance(raw, tuple) and len(raw) == 3:
        vocab_raw, uni_raw, trans_raw = raw
    elif isinstance(raw, collections.abc.Mapping):
        vocab_raw = raw.get("vocab_patterns")
        uni_raw = raw.get("log_uni")
        trans_raw = raw.get("log_trans")
    else:
        return None
    if vocab_raw is None or uni_raw is None or trans_raw is None:
        return None
    try:
        vocab_np = np.asarray(
            vocab_raw.detach().cpu().numpy()
            if isinstance(vocab_raw, torch.Tensor)
            else vocab_raw,
            dtype=np.float64,
        )
        uni_np = np.asarray(
            uni_raw.detach().cpu().numpy()
            if isinstance(uni_raw, torch.Tensor)
            else uni_raw,
            dtype=np.float64,
        )
        trans_np = np.asarray(
            trans_raw.detach().cpu().numpy()
            if isinstance(trans_raw, torch.Tensor)
            else trans_raw,
            dtype=np.float64,
        )
    except (TypeError, ValueError):
        return None
    if (
        vocab_np.ndim != 2
        or vocab_np.shape[0] < 1
        or vocab_np.shape[1] != constants.N_SLOTS
    ):
        return None
    k_states = int(vocab_np.shape[0])
    if uni_np.shape != (k_states,) or trans_np.shape != (k_states, k_states):
        return None
    return vocab_np, uni_np, trans_np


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
    save_extra = dict(extra) if extra else {}
    if "beat_hmm_params" not in save_extra:
        attached = deserialize_beat_hmm_params(
            getattr(pc.unwrap_model(model), "beat_hmm_params", None)
        )
        if attached is not None:
            save_extra["beat_hmm_params"] = serialize_beat_hmm_params(attached)
    else:
        parsed_extra = deserialize_beat_hmm_params(save_extra["beat_hmm_params"])
        if parsed_extra is not None:
            save_extra["beat_hmm_params"] = serialize_beat_hmm_params(parsed_extra)
        else:
            save_extra.pop("beat_hmm_params", None)
    if "eval_neutral_song_progress" not in save_extra and bool(
        getattr(pc.unwrap_model(model), "eval_neutral_song_progress", False)
    ):
        save_extra["eval_neutral_song_progress"] = True
    return pc.save_checkpoint(model, path, extra=save_extra or None)


def load_placement_model(
    path: str | pathlib.Path,
    *,
    device: str | torch.device | None = None,
) -> Any:
    """Load a saved PyTorch Stage-1 placement model from a ``.pt`` checkpoint.

    Supports both legacy :class:`ItgptPlacementModel` checkpoints (with or
    without ``"arch": "itgpt"``) and orthogonal Stage-1 checkpoints from
    :mod:`stepcovnet.stage1.models.families`.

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
    for retired_key in RETIRED_MODEL_CONFIG_KEYS:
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
    model.secondary_mert_cache_suffix = str(  # type: ignore[attr-defined]
        checkpoint.get("secondary_mert_cache_suffix") or ""
    )
    model.tertiary_mert_cache_suffix = str(  # type: ignore[attr-defined]
        checkpoint.get("tertiary_mert_cache_suffix") or ""
    )
    model.preserve_primary_layers = bool(  # type: ignore[attr-defined]
        checkpoint.get(
            "preserve_primary_layers",
            getattr(model, "preserve_primary_layers", False),
        )
    )
    model.checkpoint_path = str(path)  # type: ignore[attr-defined]
    if isinstance(checkpoint.get("soup_sources"), list):
        model.soup_sources = tuple(  # type: ignore[attr-defined]
            str(src) for src in checkpoint["soup_sources"]
        )
    embedded_hmm = deserialize_beat_hmm_params(checkpoint.get("beat_hmm_params"))
    if embedded_hmm is not None:
        model.beat_hmm_params = embedded_hmm  # type: ignore[attr-defined]
    if bool(checkpoint.get("eval_neutral_song_progress", False)):
        model.eval_neutral_song_progress = True  # type: ignore[attr-defined]
    model.to(target_device)
    model.eval()
    return model


def load_init_weights(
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
        if not key.startswith(OPTIONAL_WARMSTART_PREFIXES)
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


__all__ = [
    "OPTIONAL_WARMSTART_PREFIXES",
    "RETIRED_MODEL_CONFIG_KEYS",
    "deserialize_beat_hmm_params",
    "load_init_weights",
    "load_placement_model",
    "save_checkpoint",
    "serialize_beat_hmm_params",
    "tensorboard_run_log_dir",
]
