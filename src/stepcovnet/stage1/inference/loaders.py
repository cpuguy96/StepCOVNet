"""Stage-1 checkpoint loading, ensemble wrapper, difficulty presets, and slot decoding."""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import json
import os
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.stage1 import constants as itgpt_constants
from stepcovnet.stage1 import trainers as itgpt_trainers
from stepcovnet.stage1.inference import combiner as combiner_mod
from stepcovnet.stage1.models import families as itgpt_arch_families

__all__ = [
    "DEFAULT_DIFFICULTY_PACK",
    "DifficultyPreset",
    "DEFAULT_INTRO_BEATS",
    "OnsetEnsembleModelWrapper",
    "SLOTS_8TH",
    "SLOTS_16TH",
    "SLOTS_16TH_24TH",
    "SLOTS_16TH_24TH_32ND",
    "SLOW_BPM_32ND_UNLOCK_THRESHOLD",
    "decode_itgpt_slots_to_times",
    "fold_bpm_to_octave",
    "is_itgpt_checkpoint",
    "iter_checkpoint_config_candidates",
    "load_onset_model_auto",
    "load_onset_models_auto",
    "normalize_onset_hold_weights",
    "normalize_onset_jump_weights",
    "normalize_onset_weights",
    "onset_model_supports_beat_card",
    "onset_model_supports_hold_end_probs",
    "onset_model_supports_hold_probs",
    "onset_model_supports_jump_probs",
    "onset_model_supports_subslot_offset",
    "resolve_allowed_slots_for_bpm",
    "resolve_member_hold_end_active_loss_weight",
    "resolve_member_hold_end_active_neg_weight",
    "resolve_member_subslot_offset_loss_weight",
    "validate_subslot_offset_scale",
]


def is_itgpt_checkpoint(checkpoint_path: str | pathlib.Path) -> bool:
    """Return True if ``checkpoint_path`` is a saved PyTorch ITGPT checkpoint.

    Args:
        checkpoint_path: Path to a ``.pt`` checkpoint file.

    Returns:
        True if the file exists and holds a serialized ITGPT placement config.
    """
    path = pathlib.Path(checkpoint_path)
    if not path.is_file():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(payload, dict):
        return False
    model_cfg = payload.get("model_config")
    return isinstance(model_cfg, dict) and (
        "n_enc_layers" in model_cfg
        or model_cfg.get("arch")
        in (itgpt_constants.MODEL_ARCH_ITGPT, *itgpt_arch_families.SUPPORTED_ARCHES)
    )


DEFAULT_INTRO_BEATS: int = 16


@dataclasses.dataclass(frozen=True)
class OnsetEnsembleModelWrapper:
    """Weighted ensemble of loaded Stage-1 ITGPT onset placement models.

    Attributes:
        models: Tuple of loaded ITGPT onset placement models.
        weights: Normalized positive ensemble weights summing to 1.0.
        hold_weights: Optional normalized weights for ``hold_start_probs``
            aggregation (``None`` reuses ``weights``).
        jump_weights: Optional normalized weights for ``jump_probs`` aggregation.
        intro_weights: Optional normalized weights applied to the first
            ``intro_beats`` beats of slot probabilities (``None`` reuses
            ``weights`` for all beats as a zero-overhead no-op).
        intro_beats: Leading beat horizon for ``intro_weights`` (default ``16``).
        beat_hmm_params: Optional pre-mined ``(vocab_patterns, log_uni, log_trans)``
            tuple cached on the ensemble for HMM decoding.
        checkpoint_paths: Optional tuple of checkpoint file paths corresponding to
            ``models``.
        combiner: Optional trained :class:`Stage1EnsembleCombiner` replacing
            flat linear slot-probability averaging across ``models``.
    """

    models: tuple[Any, ...]
    weights: tuple[float, ...]
    hold_weights: tuple[float, ...] | None = None
    jump_weights: tuple[float, ...] | None = None
    intro_weights: tuple[float, ...] | None = None
    intro_beats: int = DEFAULT_INTRO_BEATS
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = (
        dataclasses.field(default=None, compare=False, repr=False)
    )
    checkpoint_paths: tuple[str, ...] | None = dataclasses.field(
        default=None, compare=False, repr=False
    )
    combiner: combiner_mod.Stage1EnsembleCombiner | None = dataclasses.field(
        default=None, compare=False, repr=False
    )


def onset_model_supports_hold_probs(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or any active ensemble member) exposes ``hold_event_head``."""
    if isinstance(itgpt_model, OnsetEnsembleModelWrapper):
        if itgpt_model.hold_weights is not None and len(
            itgpt_model.hold_weights
        ) == len(itgpt_model.models):
            return any(
                float(hw) > 0.0 and onset_model_supports_hold_probs(m)
                for m, hw in zip(
                    itgpt_model.models, itgpt_model.hold_weights, strict=True
                )
            )
        return any(onset_model_supports_hold_probs(m) for m in itgpt_model.models)
    if not isinstance(itgpt_model, torch.nn.Module):
        return False
    base = getattr(itgpt_model, "_orig_mod", itgpt_model)
    return bool(getattr(base, "hold_event_head", False)) or (
        getattr(base, "hold_event", None) is not None
    )


def onset_model_supports_jump_probs(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or any active ensemble member) exposes ``jump_event_head``."""
    if isinstance(itgpt_model, OnsetEnsembleModelWrapper):
        if itgpt_model.jump_weights is not None and len(
            itgpt_model.jump_weights
        ) == len(itgpt_model.models):
            return any(
                float(jw) > 0.0 and onset_model_supports_jump_probs(m)
                for m, jw in zip(
                    itgpt_model.models, itgpt_model.jump_weights, strict=True
                )
            )
        return any(onset_model_supports_jump_probs(m) for m in itgpt_model.models)
    if not isinstance(itgpt_model, torch.nn.Module):
        return False
    base = getattr(itgpt_model, "_orig_mod", itgpt_model)
    if bool(getattr(base, "jump_event_head", False)):
        return True
    hold_mod = getattr(base, "hold_event", None)
    return getattr(hold_mod, "jump_head", None) is not None


_HOLD_END_LOSS_KEY = "hold_event_end_active_loss_weight"
_HOLD_END_NEG_KEY = "hold_event_end_active_neg_weight"
_SUBSLOT_OFFSET_LOSS_KEY = "subslot_offset_loss_weight"


def _extract_hold_end_active_loss_weight(
    obj: Any, *, _depth: int = 0, key: str = _HOLD_END_LOSS_KEY
) -> float:
    """Extract a positive ``key`` scalar (default loss weight) from a model or config."""
    if obj is None or _depth > 3:
        return 0.0
    if isinstance(obj, collections.abc.Mapping):
        raw = obj.get(key)
        if isinstance(raw, (int, float, np.number)) and not isinstance(raw, bool):
            val = float(raw)
            return val if np.isfinite(val) and val > 0.0 else 0.0
        for nested_key in ("run", "run_config", "config", "experiment"):
            if nested_key in obj:
                nested = _extract_hold_end_active_loss_weight(
                    obj[nested_key], _depth=_depth + 1, key=key
                )
                if nested > 0.0:
                    return nested
        return 0.0
    raw_attr = getattr(obj, key, None)
    if isinstance(raw_attr, (int, float, np.number)) and not isinstance(raw_attr, bool):
        val = float(raw_attr)
        if np.isfinite(val) and val > 0.0:
            return val
    for nested_attr in ("run", "run_config", "config", "experiment", "model_config"):
        sub = getattr(obj, nested_attr, None)
        if sub is not None and not callable(sub):
            nested = _extract_hold_end_active_loss_weight(
                sub, _depth=_depth + 1, key=key
            )
            if nested > 0.0:
                return nested
    return 0.0


def resolve_member_hold_end_active_neg_weight(model: Any) -> float:
    """Return ``hold_event_end_active_neg_weight`` for a Stage-1 model (default ``1.0``)."""
    val = _extract_hold_end_active_loss_weight(model, key=_HOLD_END_NEG_KEY)
    if val <= 0.0:
        base = getattr(model, "_orig_mod", model)
        if base is not model:
            val = _extract_hold_end_active_loss_weight(base, key=_HOLD_END_NEG_KEY)
    return val if val > 0.0 else 1.0


def resolve_member_hold_end_active_loss_weight(model: Any) -> float:
    """Return configured ``hold_event_end_active_loss_weight`` for a Stage-1 model."""
    val = _extract_hold_end_active_loss_weight(model)
    if val > 0.0:
        return val
    base = getattr(model, "_orig_mod", model)
    if base is not model:
        return _extract_hold_end_active_loss_weight(base)
    return 0.0


def resolve_member_subslot_offset_loss_weight(model: Any) -> float:
    """Return configured ``subslot_offset_loss_weight`` for a Stage-1 model."""
    val = _extract_hold_end_active_loss_weight(model, key=_SUBSLOT_OFFSET_LOSS_KEY)
    if val > 0.0:
        return val
    base = getattr(model, "_orig_mod", model)
    if base is not model:
        return _extract_hold_end_active_loss_weight(base, key=_SUBSLOT_OFFSET_LOSS_KEY)
    return 0.0


def onset_model_supports_hold_end_probs(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an active member) has calibrated ``hold_end``."""
    if isinstance(itgpt_model, OnsetEnsembleModelWrapper):
        weights = (
            itgpt_model.hold_weights
            if itgpt_model.hold_weights is not None
            and len(itgpt_model.hold_weights) == len(itgpt_model.models)
            else itgpt_model.weights
        )
        return any(
            float(w) > 0.0 and onset_model_supports_hold_end_probs(m)
            for m, w in zip(itgpt_model.models, weights, strict=True)
        )
    return (
        onset_model_supports_hold_probs(itgpt_model)
        and resolve_member_hold_end_active_loss_weight(itgpt_model) > 0.0
    )


def iter_checkpoint_config_candidates(
    checkpoint_path: str | pathlib.Path,
) -> list[pathlib.Path]:
    """Return deduplicated candidate JSON config paths for ``checkpoint_path``.

    Args:
        checkpoint_path: Path to a Stage-1 ``.pt`` checkpoint file.

    Returns:
        Ordered list of candidate JSON config paths (sibling ``config.json``,
        ``experiment.json``, ``<run_name>.json``, and
        ``configs/{stage1,baselines}/<run_name>.json``).
    """
    ckpt_p = pathlib.Path(checkpoint_path)
    parent = ckpt_p.parent
    run_name = parent.name
    candidates: list[pathlib.Path] = [
        parent / "config.json",
        parent / "experiment.json",
    ]
    if run_name:
        candidates.append(parent / f"{run_name}.json")
        config_roots: list[pathlib.Path] = []
        presets_env = os.environ.get("STEPCOVNET_PRESETS_DIR", "").strip()
        if presets_env:
            config_roots.append(pathlib.Path(presets_env).parent)
        app_root_env = os.environ.get("STEPCOVNET_APP_ROOT", "").strip()
        if app_root_env:
            app_root_p = pathlib.Path(app_root_env)
            config_roots.append(app_root_p / "app" / "configs")
            config_roots.append(app_root_p / "configs")
        repo_root = pathlib.Path(__file__).resolve().parents[4]
        config_roots.append(repo_root / "configs")
        config_roots.append(pathlib.Path("configs"))
        for subdir in ("stage1", "baselines"):
            for cfg_root in config_roots:
                candidates.append(cfg_root / subdir / f"{run_name}.json")
    deduped: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for cfg_path in candidates:
        if cfg_path not in seen:
            seen.add(cfg_path)
            deduped.append(cfg_path)
    return deduped


def _resolve_checkpoint_hold_end_active_loss_weight(
    checkpoint_path: str | pathlib.Path, *, key: str = _HOLD_END_LOSS_KEY
) -> float:
    """Read ``key`` (default ``hold_event_end_active_loss_weight``) from Stage-1 JSON config."""
    for cfg_path in iter_checkpoint_config_candidates(checkpoint_path):
        if not cfg_path.is_file():
            continue
        try:
            payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        val = _extract_hold_end_active_loss_weight(payload, key=key)
        if val > 0.0:
            return val
    return 0.0


def onset_model_supports_subslot_offset(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or any ensemble member) exposes ``subslot_offset_head``."""
    if isinstance(itgpt_model, OnsetEnsembleModelWrapper):
        return any(onset_model_supports_subslot_offset(m) for m in itgpt_model.models)
    if not isinstance(itgpt_model, torch.nn.Module):
        return False
    base = getattr(itgpt_model, "_orig_mod", itgpt_model)
    return bool(getattr(base, "subslot_offset_head", False)) or (
        getattr(base, "offset_head", None) is not None
    )


def onset_model_supports_beat_card(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or any ensemble member) exposes ``card_head``."""
    if isinstance(itgpt_model, OnsetEnsembleModelWrapper):
        return any(onset_model_supports_beat_card(m) for m in itgpt_model.models)
    if not isinstance(itgpt_model, torch.nn.Module):
        return False
    base = getattr(itgpt_model, "_orig_mod", itgpt_model)
    return bool(getattr(base, "beat_cardinality_head", False)) or (
        getattr(base, "card_head", None) is not None
    )


def validate_subslot_offset_scale(subslot_offset_scale: float) -> float:
    """Validate and return a finite non-negative ``subslot_offset_scale``.

    Args:
        subslot_offset_scale: Multiplicative scale applied to clamped ``[-0.5, 0.5]``
            sub-slot offsets (``0.0`` disables sub-slot shifting).

    Returns:
        Validated float scale.

    Raises:
        ValueError: If ``subslot_offset_scale`` is negative or non-finite.
    """
    scale = float(subslot_offset_scale)
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError(
            "subslot_offset_scale must be finite and >= 0.0, "
            f"got {subslot_offset_scale!r}"
        )
    return scale


def normalize_onset_weights(
    n_models: int,
    weights: collections.abc.Sequence[float] | None,
    *,
    label: str = "onset_weights",
) -> tuple[float, ...]:
    """Validate and normalize Stage-1 onset ensemble weights to sum to 1.0.

    Args:
        n_models: Number of onset models in the ensemble.
        weights: Optional sequence of non-negative weights matching ``n_models``.
        label: Parameter label used in validation error messages.

    Returns:
        Normalized tuple of floats summing to 1.0.

    Raises:
        ValueError: If ``n_models < 1``, weight counts mismatch, any weight is
            negative/non-finite, or the sum is non-positive.
    """
    if n_models < 1:
        raise ValueError(f"Expected at least 1 onset model, got {n_models}")
    if weights is None:
        return tuple(1.0 / float(n_models) for _ in range(n_models))
    if len(weights) != n_models:
        raise ValueError(
            f"{label} length ({len(weights)}) must match checkpoints ({n_models})"
        )
    vals = [float(w) for w in weights]
    if any(w < 0.0 or not np.isfinite(w) for w in vals):
        raise ValueError(f"{label} must be finite non-negative, got {vals!r}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"{label} must have positive sum, got {vals!r}")
    return tuple(w / total for w in vals)


def normalize_onset_hold_weights(
    models: collections.abc.Sequence[Any],
    hold_weights: collections.abc.Sequence[float] | None,
) -> tuple[float, ...] | None:
    """Validate and normalize ``hold_weights`` over active/hold-capable members.

    Args:
        models: Sequence of loaded Stage-1 ensemble member models.
        hold_weights: Optional non-negative weights matching ``models`` (``None``
            keeps hold aggregation coupled to ``weights``).

    Returns:
        Normalized tuple of floats summing to 1.0, or ``None`` when
        ``hold_weights`` is ``None``.

    Raises:
        ValueError: If ``hold_weights`` are invalid or assign zero weight to all
            hold-capable members.
    """
    if hold_weights is None:
        return None
    norm = normalize_onset_weights(
        len(models), hold_weights, label="onset_hold_weights"
    )
    hold_capable = [onset_model_supports_hold_probs(m) for m in models]
    if not any(hold_capable):
        return norm
    active = [w if cap else 0.0 for w, cap in zip(norm, hold_capable, strict=True)]
    active_total = sum(active)
    if active_total <= 0.0:
        raise ValueError(
            "onset_hold_weights must assign positive weight to at least one "
            "hold-capable model"
        )
    return tuple(w / active_total for w in active)


def normalize_onset_jump_weights(
    models: collections.abc.Sequence[Any],
    jump_weights: collections.abc.Sequence[float] | None,
) -> tuple[float, ...] | None:
    """Validate and normalize ``jump_weights`` over active jump-capable members."""
    if jump_weights is None:
        return None
    norm = normalize_onset_weights(
        len(models), jump_weights, label="onset_jump_weights"
    )
    jump_capable = [onset_model_supports_jump_probs(m) for m in models]
    if not any(jump_capable):
        return norm
    active = [w if cap else 0.0 for w, cap in zip(norm, jump_capable, strict=True)]
    active_total = sum(active)
    if active_total <= 0.0:
        raise ValueError(
            "onset_jump_weights must assign positive weight to at least one "
            "jump-capable model"
        )
    return tuple(w / active_total for w in active)


def load_onset_model_auto(
    checkpoint_path: str | pathlib.Path,
    *,
    device: str | torch.device | None = None,
) -> Any:
    """Load an ITGPT placement checkpoint for onset prediction.

    Args:
        checkpoint_path: Path to a ``.pt`` onset model checkpoint.
        device: Optional target device.

    Returns:
        Loaded PyTorch onset model ready for inference.

    Raises:
        ValueError: If ``checkpoint_path`` is not an ITGPT placement checkpoint.
    """
    target = runtime.resolve_device(device)
    if not runtime.facade.resolve_facade_hook(
        "stepcovnet.stage1.inference", "is_itgpt_checkpoint", is_itgpt_checkpoint
    )(checkpoint_path):
        raise ValueError(
            "Expected an ITGPT placement checkpoint, got unsupported checkpoint: "
            f"{checkpoint_path}"
        )
    model = itgpt_trainers.load_placement_model(str(checkpoint_path), device=target)
    if model is not None:
        with contextlib.suppress(AttributeError, TypeError):
            model.checkpoint_path = str(checkpoint_path)
    if model is not None and resolve_member_hold_end_active_loss_weight(model) <= 0.0:
        he_weight = _resolve_checkpoint_hold_end_active_loss_weight(checkpoint_path)
        if he_weight > 0.0:
            with contextlib.suppress(AttributeError, TypeError):
                model.hold_event_end_active_loss_weight = he_weight
    if model is not None and (
        _extract_hold_end_active_loss_weight(model, key=_HOLD_END_NEG_KEY) <= 0.0
    ):
        he_neg = _resolve_checkpoint_hold_end_active_loss_weight(
            checkpoint_path, key=_HOLD_END_NEG_KEY
        )
        if he_neg > 0.0:
            with contextlib.suppress(AttributeError, TypeError):
                model.hold_event_end_active_neg_weight = he_neg
    if model is not None and resolve_member_subslot_offset_loss_weight(model) <= 0.0:
        off_weight = _resolve_checkpoint_hold_end_active_loss_weight(
            checkpoint_path, key=_SUBSLOT_OFFSET_LOSS_KEY
        )
        if off_weight > 0.0:
            with contextlib.suppress(AttributeError, TypeError):
                model.subslot_offset_loss_weight = off_weight
    return model


def load_onset_models_auto(
    checkpoint_paths: (
        str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path]
    ),
    *,
    weights: collections.abc.Sequence[float] | None = None,
    hold_weights: collections.abc.Sequence[float] | None = None,
    jump_weights: collections.abc.Sequence[float] | None = None,
    intro_weights: collections.abc.Sequence[float] | None = None,
    intro_beats: int = DEFAULT_INTRO_BEATS,
    combiner_path: str | pathlib.Path | None = None,
    device: str | torch.device | None = None,
) -> Any:
    """Load a single ITGPT onset checkpoint or a weighted Stage-1 ensemble.

    Args:
        checkpoint_paths: Checkpoint path or non-empty sequence of checkpoint paths.
        weights: Optional non-negative ensemble weights matching
            ``checkpoint_paths``.
        hold_weights: Optional non-negative hold-head ensemble weights matching
            ``checkpoint_paths`` (``None`` reuses ``weights``).
        combiner_path: Optional path to a trained
            :class:`Stage1EnsembleCombiner` checkpoint (requires ``>= 2`` models).
        device: Optional target compute device.

    Returns:
        Loaded single ITGPT placement model when given one path, or
        :class:`OnsetEnsembleModelWrapper` when given two or more paths.

    Raises:
        ValueError: If ``checkpoint_paths`` is empty, ``weights`` or
            ``hold_weights`` are invalid, ``combiner_path`` disagrees with
            ensemble size, or any path is not an ITGPT placement checkpoint.
    """
    if (
        isinstance(intro_beats, bool)
        or not isinstance(intro_beats, int)
        or intro_beats < 0
    ):
        raise ValueError(f"intro_beats must be a non-negative int, got {intro_beats!r}")
    if isinstance(checkpoint_paths, (str, pathlib.Path)):
        if combiner_path is not None:
            raise ValueError("combiner_path requires >= 2 onset ensemble checkpoints")
        normalize_onset_weights(1, weights)
        if hold_weights is not None:
            normalize_onset_weights(1, hold_weights, label="onset_hold_weights")
        if jump_weights is not None:
            normalize_onset_weights(1, jump_weights, label="onset_jump_weights")
        if intro_weights is not None:
            normalize_onset_weights(1, intro_weights, label="onset_intro_weights")
        return load_onset_model_auto(checkpoint_paths, device=device)
    path_list = list(checkpoint_paths)
    if not path_list:
        raise ValueError("Expected at least one onset checkpoint path")
    norm_weights = normalize_onset_weights(len(path_list), weights)
    if hold_weights is not None:
        normalize_onset_weights(
            len(path_list), hold_weights, label="onset_hold_weights"
        )
    if jump_weights is not None:
        normalize_onset_weights(
            len(path_list), jump_weights, label="onset_jump_weights"
        )
    norm_intro_weights = (
        normalize_onset_weights(
            len(path_list), intro_weights, label="onset_intro_weights"
        )
        if intro_weights is not None
        else None
    )
    if len(path_list) == 1:
        if combiner_path is not None:
            raise ValueError("combiner_path requires >= 2 onset ensemble checkpoints")
        return load_onset_model_auto(path_list[0], device=device)
    target = runtime.resolve_device(device)
    loaded_combiner: combiner_mod.Stage1EnsembleCombiner | None = None
    if combiner_path is not None:
        loaded_combiner = combiner_mod.load_stage1_combiner(
            combiner_path, device=target
        )
        combiner_mod.validate_combiner_for_member_count(loaded_combiner, len(path_list))
    models = tuple(load_onset_model_auto(p, device=target) for p in path_list)
    norm_hold_weights = normalize_onset_hold_weights(models, hold_weights)
    norm_jump_weights = normalize_onset_jump_weights(models, jump_weights)
    return OnsetEnsembleModelWrapper(
        models=models,
        weights=norm_weights,
        hold_weights=norm_hold_weights,
        jump_weights=norm_jump_weights,
        intro_weights=norm_intro_weights,
        intro_beats=int(intro_beats),
        checkpoint_paths=tuple(str(p) for p in path_list),
        combiner=loaded_combiner,
    )


SLOTS_8TH: frozenset[int] = frozenset({0, 24})


SLOTS_16TH: frozenset[int] = frozenset(range(0, 48, 12))


SLOTS_16TH_24TH: frozenset[int] = frozenset(
    s for s in range(48) if s % 12 == 0 or s % 8 == 0
)


SLOTS_16TH_24TH_32ND: frozenset[int] = frozenset(
    s for s in range(48) if s % 12 == 0 or s % 8 == 0 or s % 6 == 0
)


SLOW_BPM_32ND_UNLOCK_THRESHOLD: float = 100.0


_NO_32ND_DIFFICULTIES: frozenset[str] = frozenset({"beginner", "easy", "medium"})


def resolve_allowed_slots_for_bpm(
    allowed_slots: collections.abc.Collection[int] | None,
    bpm: float,
    *,
    slow_bpm_threshold: float = SLOW_BPM_32ND_UNLOCK_THRESHOLD,
    difficulty: str | None = None,
) -> collections.abc.Collection[int] | None:
    """Unlock 32nd-note subdivisions ``{6, 18, 30, 42}`` natively on slow tracks.

    When a track's tempo falls below ``slow_bpm_threshold`` (default ``100.0``
    BPM, e.g., half-time hip-hop/trap/R&B) and the caller uses the standard
    Hard/Challenge grid (:data:`SLOTS_16TH_24TH`), upgrades the allowed slots to
    :data:`SLOTS_16TH_24TH_32ND` so 32nd notes at 80 BPM match 16th notes at
    160 BPM with zero manual knobs. Simpler difficulty grids (:data:`SLOTS_8TH`,
    :data:`SLOTS_16TH`), lower difficulties (``beginner`` / ``easy`` / ``medium``),
    and fast tempos (``bpm >= slow_bpm_threshold``) remain unchanged.

    Args:
        allowed_slots: Base allowed 48th-beat slots (or ``None`` for all).
        bpm: Estimated song tempo in BPM.
        slow_bpm_threshold: BPM cutoff below which 32nd slots unlock.
        difficulty: Optional chart difficulty or preset key (e.g. ``"easy"`` or
            ``"easy:5:1"``); prevents 32nd unlocking on Beginner/Easy/Medium.

    Returns:
        Effective allowed slots collection (or ``None``).
    """
    if allowed_slots is None:
        return None
    if difficulty:
        diff_key = str(difficulty).split(":", 1)[0].strip().lower()
        if diff_key in _NO_32ND_DIFFICULTIES:
            return allowed_slots
    bpm_val = float(bpm)
    if (
        bpm_val > 0.0
        and np.isfinite(bpm_val)
        and bpm_val < float(slow_bpm_threshold)
        and frozenset(int(s) for s in allowed_slots) == SLOTS_16TH_24TH
    ):
        return SLOTS_16TH_24TH_32ND
    return allowed_slots


def decode_itgpt_slots_to_times(
    probs: np.ndarray,
    beat_grid: beat_grid_mod.BeatGrid,
    *,
    threshold: float = 0.5,
    use_slot_centers: bool = True,
    allowed_slots: collections.abc.Collection[int] | None = None,
    subslot_offsets: np.ndarray | None = None,
    subslot_offset_scale: float = 0.0,
) -> np.ndarray:
    """Decode ``(n_beats, n_slots)`` ITGPT probabilities to sorted onset times.

    Args:
        probs: Slot occupancy probabilities of shape ``(n_beats, n_slots)``.
        beat_grid: :class:`BeatGrid` corresponding to ``probs``.
        threshold: Probability cutoff for occupied slots.
        use_slot_centers: If True (default), place each occupied slot at its
            cell center ``(slot + 0.5) / n_slots`` (matching
            :func:`stepcovnet.slot48.slots.occupied_center_times`). If False,
            place notes at exact StepMania grid edges ``slot / n_slots`` so
            quarter/8th/16th/24th notes quantize cleanly without half-slot
            rounding jitter.
        allowed_slots: Optional subset of valid slot indices (e.g.
            :data:`SLOTS_16TH_24TH`) to suppress noisy non-musical slots that
            would otherwise trigger 192-row StepMania measure blocks.
        subslot_offsets: Optional ``(n_beats, n_slots)`` sub-slot offset
            predictions in ``[-0.5, +0.5]`` slots.
        subslot_offset_scale: Scale applied to clamped ``[-0.5, 0.5]``
            ``subslot_offsets`` (``0.0`` disables and preserves exact baseline).

    Returns:
        Sorted 1D float64 array of onset timestamps in seconds.

    Raises:
        ValueError: If ``probs`` is not 2D, exceeds ``beat_grid.n_beats``,
            ``subslot_offset_scale`` is invalid, or ``subslot_offsets`` shape
            mismatches ``probs``.
    """
    scale = validate_subslot_offset_scale(subslot_offset_scale)
    grid = np.asarray(probs, dtype=np.float64)
    if grid.ndim != 2 or grid.shape[1] < 1:
        raise ValueError(f"probs must be 2D (n_beats, n_slots), got {grid.shape}")
    bt_full = beat_grid.beat_times_with_end
    if grid.shape[0] > bt_full.size - 1:
        raise ValueError(
            f"probs has {grid.shape[0]} beats but beat_grid only has {bt_full.size - 1}"
        )
    use_offsets = subslot_offsets is not None and scale > 0.0
    offset_arr: np.ndarray | None = None
    if use_offsets:
        offset_arr = np.asarray(subslot_offsets, dtype=np.float64)
        if offset_arr.shape != grid.shape:
            raise ValueError(
                f"subslot_offsets shape {offset_arr.shape} must match probs shape {grid.shape}"
            )
    n_slots = int(grid.shape[1])
    if allowed_slots is not None:
        allowed_set = {int(s) for s in allowed_slots if 0 <= int(s) < n_slots}
        slot_mask = np.array([s in allowed_set for s in range(n_slots)], dtype=bool)
        grid = np.where(slot_mask[None, :], grid, 0.0)
    slot_offset = 0.5 if use_slot_centers else 0.0
    times: list[float] = []
    for beat_idx, slot_idx in np.argwhere(grid >= float(threshold)):
        b_i = int(beat_idx)
        s_i = int(slot_idx)
        t0 = float(bt_full[b_i])
        t1 = float(bt_full[b_i + 1])
        delta_slots = 0.0
        if offset_arr is not None:
            raw_off = float(offset_arr[b_i, s_i])
            if np.isfinite(raw_off):
                delta_slots = scale * float(np.clip(raw_off, -0.5, 0.5))
        frac = (float(s_i) + slot_offset + delta_slots) / float(n_slots)
        times.append(t0 + frac * (t1 - t0))
    if not times:
        return np.zeros(0, dtype=np.float64)
    return np.sort(np.asarray(times, dtype=np.float64))


CANONICAL_OCTAVE_MIN_RATIO: float = 2.0**-0.5
CANONICAL_OCTAVE_MAX_RATIO: float = 2.0**0.5


def fold_bpm_to_octave(bpm: float, *, ref_bpm: float = 140.0) -> float:
    """Fold positive finite ``bpm`` by powers of 2 into ``[ref/sqrt(2), ref*sqrt(2))``.

    Ensures ``fold_bpm_to_octave(B) == fold_bpm_to_octave(2 * B)`` so doubling
    a song's tracked tempo never inflates its target physical NPS by
    ``2 ** bpm_nps_exponent``.
    """
    val = float(bpm)
    ref = float(ref_bpm)
    if not (val > 0.0 and np.isfinite(val)):
        raise ValueError(f"bpm must be positive finite, got {bpm}")
    if not (ref > 0.0 and np.isfinite(ref)):
        raise ValueError(f"ref_bpm must be positive finite, got {ref_bpm}")
    lo = ref * CANONICAL_OCTAVE_MIN_RATIO
    hi = ref * CANONICAL_OCTAVE_MAX_RATIO
    if not (lo > 0.0 and hi > lo and np.isfinite(hi)):
        raise ValueError(f"ref_bpm out of finite octave range: {ref_bpm}")
    while val < lo:
        val *= 2.0
    while val >= hi:
        val *= 0.5
    return val


@dataclasses.dataclass(frozen=True)
class DifficultyPreset:
    """Target StepMania difficulty metadata and step density for pack generation.

    Supports either fixed steps-per-beat (``target_density``) or BPM-adaptive
    physical foot speed (``target_nps``, converted via ``target_nps * 60 / bpm``
    and clamped to ``[min_density, max_density]``).

    Attributes:
        name: Standard StepMania difficulty name (e.g. ``"Beginner"`` .. ``"Challenge"``).
        meter: StepMania numeric meter written into ``#NOTES``.
        target_density: Fallback/reference average steps per beat for
            density-conditioned ITGPT models.
        target_nps: Optional target physical steps per second (NPS) used to
            adapt steps-per-beat automatically across song tempos.
        min_density: Lower clamp for BPM-adapted steps per beat.
        max_density: Upper clamp for BPM-adapted steps per beat.
        allowed_slots: Optional subset of valid 48-slot beat subdivisions
            (e.g. :data:`SLOTS_8TH` for Beginner, :data:`SLOTS_16TH_24TH` for
            Hard/Challenge).
    """

    name: str
    meter: int
    target_density: float
    target_nps: float | None = None
    bpm_nps_exponent: float = 0.0
    ref_bpm: float = 140.0
    min_density: float = 0.15
    max_density: float = 3.5
    allowed_slots: frozenset[int] | None = None

    def __post_init__(self) -> None:
        """Validate difficulty name, meter, and positive target densities.

        Raises:
            ValueError: If ``name`` is empty, ``meter < 1``,
                ``target_density <= 0``, ``target_nps <= 0``, ``ref_bpm <= 0``,
                ``bpm_nps_exponent`` is non-finite, or density clamps are
                invalid.
        """
        if not self.name.strip():
            raise ValueError("DifficultyPreset.name must be non-empty")
        if int(self.meter) < 1:
            raise ValueError(f"DifficultyPreset.meter must be >= 1, got {self.meter}")
        if not (float(self.target_density) > 0.0 and np.isfinite(self.target_density)):
            raise ValueError(
                f"DifficultyPreset.target_density must be positive finite, got {self.target_density}"
            )
        if self.target_nps is not None and not (
            float(self.target_nps) > 0.0 and np.isfinite(self.target_nps)
        ):
            raise ValueError(
                f"DifficultyPreset.target_nps must be positive finite, got {self.target_nps}"
            )
        if not np.isfinite(self.bpm_nps_exponent):
            raise ValueError(
                f"DifficultyPreset.bpm_nps_exponent must be finite, got {self.bpm_nps_exponent}"
            )
        if not (float(self.ref_bpm) > 0.0 and np.isfinite(self.ref_bpm)):
            raise ValueError(
                f"DifficultyPreset.ref_bpm must be positive finite, got {self.ref_bpm}"
            )
        if not (
            float(self.min_density) > 0.0
            and float(self.max_density) >= float(self.min_density)
        ):
            raise ValueError(
                "DifficultyPreset density bounds must satisfy 0 < min_density <= max_density"
            )

    def resolve_target_density(
        self,
        bpm: float,
        *,
        octave_invariant: bool = False,
        density_bpm: float | None = None,
    ) -> float:
        """Resolve effective steps-per-beat target for a given song ``bpm``.

        Uses a sub-linear BPM power law ``eff_nps = target_nps * (nps_bpm / ref_bpm) ** bpm_nps_exponent``
        when ``target_nps`` is set (reducing to flat ``target_nps`` when
        ``bpm_nps_exponent == 0.0``).

        Root cause of octave-doubling density bloat: when ``octave_invariant=False``
        and a song's tracked BPM doubles ``B -> 2B``, ``eff_nps`` multiplies by
        ``2 ** bpm_nps_exponent`` (``+28%`` Beginner up to ``+60%`` Easy/Medium).
        Passing ``octave_invariant=True`` folds ``nps_bpm`` into the canonical
        octave around ``ref_bpm`` so ``B`` and ``2B`` share identical physical NPS;
        passing ``density_bpm`` uses a pre-doubling reference tempo directly.

        Args:
            bpm: Song tempo in beats per minute used for ``spb = eff_nps * 60 / bpm``.
            octave_invariant: When True, fold ``bpm`` by powers of 2 around
                ``self.ref_bpm`` before computing ``eff_nps``.
            density_bpm: Optional explicit tempo for computing ``eff_nps``
                (e.g. pre-doubling tempo before halftime grid doubling).

        Returns:
            Effective target average steps per beat.
        """
        if density_bpm is not None and not (
            float(density_bpm) > 0.0 and np.isfinite(density_bpm)
        ):
            raise ValueError(f"density_bpm must be positive finite, got {density_bpm}")
        bpm_val = float(bpm)
        if self.target_nps is not None and bpm_val > 0.0 and np.isfinite(bpm_val):
            eff_nps = float(self.target_nps)
            if float(self.bpm_nps_exponent) != 0.0:
                if density_bpm is not None:
                    nps_bpm = float(density_bpm)
                elif octave_invariant:
                    nps_bpm = fold_bpm_to_octave(bpm_val, ref_bpm=self.ref_bpm)
                else:
                    nps_bpm = bpm_val
                eff_nps *= (nps_bpm / float(self.ref_bpm)) ** float(
                    self.bpm_nps_exponent
                )
            raw_spb = eff_nps * 60.0 / bpm_val
            return float(np.clip(raw_spb, self.min_density, self.max_density))
        return float(self.target_density)


DEFAULT_DIFFICULTY_PACK: tuple[DifficultyPreset, ...] = (
    DifficultyPreset(
        name="Beginner",
        meter=2,
        target_density=0.30,
        target_nps=0.69,
        bpm_nps_exponent=0.36,
        ref_bpm=140.0,
        min_density=0.16,
        max_density=0.70,
        allowed_slots=SLOTS_8TH,
    ),
    DifficultyPreset(
        name="Easy",
        meter=4,
        target_density=0.76,
        target_nps=1.78,
        bpm_nps_exponent=0.68,
        ref_bpm=140.0,
        min_density=0.35,
        max_density=1.60,
        allowed_slots=SLOTS_16TH,
    ),
    DifficultyPreset(
        name="Medium",
        meter=6,
        target_density=1.28,
        target_nps=2.99,
        bpm_nps_exponent=0.66,
        ref_bpm=140.0,
        min_density=0.60,
        max_density=2.50,
        allowed_slots=SLOTS_16TH,
    ),
    DifficultyPreset(
        name="Hard",
        meter=9,
        target_density=1.81,
        target_nps=4.23,
        bpm_nps_exponent=0.60,
        ref_bpm=140.0,
        min_density=0.90,
        max_density=3.40,
        allowed_slots=SLOTS_16TH_24TH,
    ),
    DifficultyPreset(
        name="Challenge",
        meter=11,
        target_density=2.21,
        target_nps=5.16,
        bpm_nps_exponent=0.61,
        ref_bpm=140.0,
        min_density=1.30,
        max_density=4.20,
        allowed_slots=SLOTS_16TH_24TH,
    ),
)
