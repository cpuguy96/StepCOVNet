"""Stage-2 arrow model wrappers, checkpoint loading, and device introspection."""

from __future__ import annotations

import collections.abc
import dataclasses
import pathlib
import sys
from typing import Any

import torch

from stepcovnet import beat_tracking, runtime
from stepcovnet.selection import config as selection_config
from stepcovnet.selection import evaluation as selection_eval
from stepcovnet.selection import meta_stacker as selection_meta_stacker
from stepcovnet.selection import models as selection_models


def resolve_facade_hook(
    public_name: str,
    default_impl: Any,
    *,
    legacy_name: str | None = None,
) -> Any:
    """Return any monkeypatched hook on ``stepcovnet.generator`` before ``default_impl``."""
    facade = sys.modules.get("stepcovnet.generator")
    if facade is not None:
        if public_name:
            cand = facade.__dict__.get(public_name)
            if cand is not None and cand is not default_impl:
                return cand
        if legacy_name:
            legacy_cand = facade.__dict__.get(legacy_name)
            if legacy_cand is not None and legacy_cand is not default_impl:
                return legacy_cand
    return default_impl


def resolve_facade_attr(attr_name: str, default_obj: Any) -> Any:
    """Return a potentially patched submodule attribute on ``stepcovnet.generator``."""
    facade = sys.modules.get("stepcovnet.generator")
    if facade is not None:
        return facade.__dict__.get(attr_name, default_obj)
    return default_obj


@dataclasses.dataclass(frozen=True)
class SelectionArrowModelWrapper:
    """Loaded Stage-2 selection model paired with its experiment configuration.

    Attributes:
        model: Loaded PyTorch Stage-2 selection model in eval mode.
        experiment: Matching :class:`SelectionExperimentConfig` describing
            audio representation, radius, context length, and auxiliary flags.
    """

    model: torch.nn.Module
    experiment: selection_config.SelectionExperimentConfig


@dataclasses.dataclass(frozen=True)
class SelectionEnsembleArrowModelWrapper:
    """Weighted ensemble of loaded Stage-2 selection checkpoints.

    Attributes:
        members: Tuple of loaded :class:`SelectionArrowModelWrapper` members.
        weights: Normalized positive ensemble weights summing to 1.0.
        blend_mode: Per-step combination mode (``"probs"`` or ``"logits"``).
        meta_stacker: Optional trained causal GRU meta-stacker module.
    """

    members: tuple[SelectionArrowModelWrapper, ...]
    weights: tuple[float, ...]
    blend_mode: str = "probs"
    meta_stacker: selection_meta_stacker.CausalEnsembleMetaStacker | None = None


def load_arrow_model_auto(
    path: str | pathlib.Path,
    *,
    device: str | torch.device | None = None,
) -> SelectionArrowModelWrapper:
    """Load a Stage-2 selection checkpoint into :class:`SelectionArrowModelWrapper`.

    Args:
        path: Path to a saved ``.pt`` selection checkpoint.
        device: Optional compute device override.

    Returns:
        Loaded :class:`SelectionArrowModelWrapper`.

    Raises:
        ValueError: If ``path`` is not a Stage-2 selection checkpoint.
    """
    if not selection_models.is_selection_checkpoint(path):
        raise ValueError(
            "Expected a Stage-2 selection checkpoint ('stepcovnet_selection_v1'), "
            f"got unsupported checkpoint: {path}"
        )
    target = device if device is not None else "auto"
    if isinstance(target, str):
        target = runtime.resolve_device(target)
    model, experiment, _extra = selection_models.load_selection_checkpoint(
        path, device=target
    )
    return SelectionArrowModelWrapper(model=model, experiment=experiment)


def load_arrow_models_auto(
    paths: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    *,
    weights: collections.abc.Sequence[float] | None = None,
    blend_mode: str = "probs",
    meta_stacker_path: str | pathlib.Path | None = None,
    device: str | torch.device | None = None,
) -> Any:
    """Load a single arrow checkpoint or a weighted Stage-2 selection ensemble.

    Args:
        paths: Checkpoint path or sequence of checkpoint paths.
        weights: Optional non-negative ensemble weights matching ``paths``.
        blend_mode: Combination mode (``"probs"`` or ``"logits"``).
        meta_stacker_path: Optional path to a trained
            :class:`selection_meta_stacker.CausalEnsembleMetaStacker` checkpoint.
        device: Optional compute device override.

    Returns:
        Single loaded arrow/selection wrapper when ``paths`` has length 1, or
        :class:`SelectionEnsembleArrowModelWrapper` when ``len(paths) >= 2``.

    Raises:
        ValueError: If ``paths`` is empty, ``blend_mode`` is invalid, weights
            are invalid, any ensemble member is not a Stage-2 selection
            checkpoint, or ``meta_stacker_path`` disagrees with member count.
    """
    load_single_fn = resolve_facade_hook("load_arrow_model_auto", load_arrow_model_auto)
    if isinstance(paths, (str, pathlib.Path)):
        if meta_stacker_path is not None:
            raise ValueError("meta_stacker_path requires >= 2 ensemble checkpoints")
        return load_single_fn(paths, device=device)
    path_list = list(paths)
    if not path_list:
        raise ValueError("Expected at least one arrow checkpoint path")
    if len(path_list) == 1:
        if meta_stacker_path is not None:
            raise ValueError("meta_stacker_path requires >= 2 ensemble checkpoints")
        return load_single_fn(path_list[0], device=device)
    if blend_mode not in selection_eval.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {selection_eval.VALID_ENSEMBLE_BLEND_MODES}, "
            f"got {blend_mode!r}"
        )
    norm_weights = selection_eval.normalize_ensemble_weights(len(path_list), weights)
    target = device if device is not None else "auto"
    if isinstance(target, str):
        target = runtime.resolve_device(target)

    members: list[SelectionArrowModelWrapper] = []
    for ckpt_path in path_list:
        if not selection_models.is_selection_checkpoint(ckpt_path):
            raise ValueError(
                "Multi-checkpoint arrow ensembling supports only Stage-2 selection "
                f"checkpoints, got legacy/unsupported checkpoint: {ckpt_path}"
            )
        model, experiment, _extra = selection_models.load_selection_checkpoint(
            ckpt_path, device=target
        )
        members.append(SelectionArrowModelWrapper(model=model, experiment=experiment))
    meta_stacker: selection_meta_stacker.CausalEnsembleMetaStacker | None = None
    if meta_stacker_path is not None:
        meta_stacker, _ = selection_meta_stacker.load_meta_stacker_checkpoint(
            meta_stacker_path, device=target
        )
        if meta_stacker.n_models != len(members):
            raise ValueError(
                f"meta_stacker expects {meta_stacker.n_models} models, "
                f"got {len(members)}"
            )
    return SelectionEnsembleArrowModelWrapper(
        members=tuple(members),
        weights=norm_weights,
        blend_mode=blend_mode,
        meta_stacker=meta_stacker,
    )


def unpack_selection_arrow_model(
    arrow_model: Any,
) -> tuple[torch.nn.Module, selection_config.SelectionExperimentConfig] | None:
    """Extract ``(model, selection_config)`` if ``arrow_model`` is Stage-2 selection.

    Args:
        arrow_model: Candidate arrow model, wrapper, or ``(model, config)`` pair.

    Returns:
        Tuple ``(model, selection_config)`` for Stage-2 selection models, else ``None``.
    """
    if isinstance(arrow_model, SelectionArrowModelWrapper):
        return arrow_model.model, arrow_model.experiment
    if (
        isinstance(arrow_model, tuple)
        and len(arrow_model) == 2
        and isinstance(arrow_model[0], torch.nn.Module)
        and isinstance(arrow_model[1], selection_config.SelectionExperimentConfig)
    ):
        return arrow_model[0], arrow_model[1]
    return None


def unpack_selection_arrow_ensemble(
    arrow_model: Any,
) -> SelectionEnsembleArrowModelWrapper | None:
    """Return ``arrow_model`` when it is a :class:`SelectionEnsembleArrowModelWrapper`."""
    if isinstance(arrow_model, SelectionEnsembleArrowModelWrapper):
        return arrow_model
    return None


def is_itgpt_placement_model(model: Any) -> bool:
    """Return True if ``model`` is a beat-slot Stage-1 placement model."""
    if isinstance(model, beat_tracking.OnsetEnsembleModelWrapper):
        return bool(model.models) and all(
            is_itgpt_placement_model(member) for member in model.models
        )
    return (
        callable(getattr(model, "forward_logits", None))
        and hasattr(model, "audio_feature_type")
        and (
            hasattr(model, "n_enc_layers")
            or hasattr(model, "n_layers")
            or hasattr(model, "gru_layers")
        )
    )


def model_device(model: Any) -> torch.device:
    """Return the device storing parameters of ``model`` (defaulting to CPU)."""
    if isinstance(model, beat_tracking.OnsetEnsembleModelWrapper):
        target_model: Any = model.models[0] if model.models else model
    else:
        sel_ens = unpack_selection_arrow_ensemble(model)
        if sel_ens is not None and sel_ens.members:
            target_model = sel_ens.members[0].model
        else:
            sel_pair = unpack_selection_arrow_model(model)
            target_model = sel_pair[0] if sel_pair is not None else model
    if isinstance(target_model, torch.nn.Module):
        param = next(target_model.parameters(), None)
        if param is not None:
            return param.device
    return torch.device("cpu")


__all__ = [
    "SelectionArrowModelWrapper",
    "SelectionEnsembleArrowModelWrapper",
    "is_itgpt_placement_model",
    "load_arrow_model_auto",
    "load_arrow_models_auto",
    "model_device",
    "resolve_facade_attr",
    "resolve_facade_hook",
    "unpack_selection_arrow_ensemble",
    "unpack_selection_arrow_model",
]
