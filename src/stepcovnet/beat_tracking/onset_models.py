"""Stage-1 onset checkpoint loading, SSL/MERT prep, and slot-to-time decoding."""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
import dataclasses
import json
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.core import pretrained
from stepcovnet.itgpt import arch_families as itgpt_arch_families
from stepcovnet.itgpt import constants as itgpt_constants
from stepcovnet.itgpt import trainers as itgpt_trainers
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.slot48 import spectral48, stems48
from stepcovnet.ssl import features as ssl_features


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


@dataclasses.dataclass(frozen=True)
class OnsetEnsembleModelWrapper:
    """Weighted ensemble of loaded Stage-1 ITGPT onset placement models.

    Attributes:
        models: Tuple of loaded ITGPT onset placement models.
        weights: Normalized positive ensemble weights summing to 1.0.
        hold_weights: Optional normalized weights for ``hold_start_probs``
            aggregation (``None`` reuses ``weights``).
        beat_hmm_params: Optional pre-mined ``(vocab_patterns, log_uni, log_trans)``
            tuple cached on the ensemble for HMM decoding.
        checkpoint_paths: Optional tuple of checkpoint file paths corresponding to
            ``models``.
    """

    models: tuple[Any, ...]
    weights: tuple[float, ...]
    hold_weights: tuple[float, ...] | None = None
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = (
        dataclasses.field(default=None, compare=False, repr=False)
    )
    checkpoint_paths: tuple[str, ...] | None = dataclasses.field(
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
    return getattr(base, "hold_event_head", None) is not None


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
        ``experiment.json``, ``<run_name>.json``, and ``configs/ddc/<run_name>.json``).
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
        candidates.append(
            pathlib.Path(__file__).resolve().parents[3]
            / "configs"
            / "ddc"
            / f"{run_name}.json"
        )
        candidates.append(pathlib.Path("configs") / "ddc" / f"{run_name}.json")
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
    if not beat_grid_mod.resolve_facade_hook(
        "is_itgpt_checkpoint", is_itgpt_checkpoint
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
    device: str | torch.device | None = None,
) -> Any:
    """Load a single ITGPT onset checkpoint or a weighted Stage-1 ensemble.

    Args:
        checkpoint_paths: Checkpoint path or non-empty sequence of checkpoint paths.
        weights: Optional non-negative ensemble weights matching
            ``checkpoint_paths``.
        hold_weights: Optional non-negative hold-head ensemble weights matching
            ``checkpoint_paths`` (``None`` reuses ``weights``).
        device: Optional target compute device.

    Returns:
        Loaded single ITGPT placement model when given one path, or
        :class:`OnsetEnsembleModelWrapper` when given two or more paths.

    Raises:
        ValueError: If ``checkpoint_paths`` is empty, ``weights`` or
            ``hold_weights`` are invalid, or any path is not an ITGPT placement
            checkpoint.
    """
    if isinstance(checkpoint_paths, (str, pathlib.Path)):
        normalize_onset_weights(1, weights)
        if hold_weights is not None:
            normalize_onset_weights(1, hold_weights, label="onset_hold_weights")
        return load_onset_model_auto(checkpoint_paths, device=device)
    path_list = list(checkpoint_paths)
    if not path_list:
        raise ValueError("Expected at least one onset checkpoint path")
    norm_weights = normalize_onset_weights(len(path_list), weights)
    if hold_weights is not None:
        normalize_onset_weights(
            len(path_list), hold_weights, label="onset_hold_weights"
        )
    if len(path_list) == 1:
        return load_onset_model_auto(path_list[0], device=device)
    target = runtime.resolve_device(device)
    models = tuple(load_onset_model_auto(p, device=target) for p in path_list)
    norm_hold_weights = normalize_onset_hold_weights(models, hold_weights)
    return OnsetEnsembleModelWrapper(
        models=models,
        weights=norm_weights,
        hold_weights=norm_hold_weights,
        checkpoint_paths=tuple(str(p) for p in path_list),
    )


SLOTS_8TH: frozenset[int] = frozenset({0, 24})


SLOTS_16TH: frozenset[int] = frozenset(range(0, 48, 12))


SLOTS_16TH_24TH: frozenset[int] = frozenset(
    s for s in range(48) if s % 12 == 0 or s % 8 == 0
)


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


def load_or_extract_mert_for_audio(
    audio_path: str,
    *,
    mert_layers: tuple[int, ...] = beat_grid_mod.DEFAULT_MERT_LAYERS,
    mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
    device: str = "cpu",
    use_mert_cache: bool = True,
    mert_cache_dir: str | pathlib.Path | None = None,
) -> np.ndarray:
    """Load sibling or audio-hash cached MERT features if present, else extract.

    Args:
        audio_path: Path to the source audio file.
        mert_layers: Tuple of MERT transformer layer indices to extract/average.
        mert_cache_suffix: Filename suffix for sibling ``.npy`` MERT caches.
        device: Device string for MERT extraction when uncached.
        use_mert_cache: Whether to read/write the shared audio-hash MERT cache.
        mert_cache_dir: Optional override directory for the shared MERT cache.

    Returns:
        2-D float32 MERT feature array of shape ``(n_frames, hidden_dim)``.
    """
    sibling = pathlib.Path(audio_path).with_suffix(mert_cache_suffix)
    if sibling.is_file():
        return ddcl_features.load_mert_features(
            audio_path, cache_suffix=mert_cache_suffix
        )
    cache_dir: str | pathlib.Path | None = None
    if use_mert_cache:
        cache_dir = (
            mert_cache_dir
            if mert_cache_dir is not None
            else pretrained.get_default_mert_cache_dir()
        )
    return ssl_features.load_or_extract_ssl_features_cached(
        audio_path,
        cache_suffix=mert_cache_suffix,
        cache_dir=cache_dir,
        mert_layers=mert_layers,
        device=device,
    )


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
    min_density: float = 0.15
    max_density: float = 3.5
    allowed_slots: frozenset[int] | None = None

    def __post_init__(self) -> None:
        """Validate difficulty name, meter, and positive target densities.

        Raises:
            ValueError: If ``name`` is empty, ``meter < 1``,
                ``target_density <= 0``, ``target_nps <= 0``, or density clamps
                are invalid.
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
        if not (
            float(self.min_density) > 0.0
            and float(self.max_density) >= float(self.min_density)
        ):
            raise ValueError(
                "DifficultyPreset density bounds must satisfy 0 < min_density <= max_density"
            )

    def resolve_target_density(self, bpm: float) -> float:
        """Resolve effective steps-per-beat target for a given song ``bpm``.

        Args:
            bpm: Song tempo in beats per minute.

        Returns:
            Effective target average steps per beat.
        """
        if self.target_nps is not None and float(bpm) > 0.0 and np.isfinite(bpm):
            raw_spb = float(self.target_nps) * 60.0 / float(bpm)
            return float(np.clip(raw_spb, self.min_density, self.max_density))
        return float(self.target_density)


DEFAULT_DIFFICULTY_PACK: tuple[DifficultyPreset, ...] = (
    DifficultyPreset(
        name="Beginner",
        meter=2,
        target_density=0.28,
        target_nps=0.60,
        min_density=0.16,
        max_density=0.50,
        allowed_slots=SLOTS_8TH,
    ),
    DifficultyPreset(
        name="Easy",
        meter=4,
        target_density=0.62,
        target_nps=1.30,
        min_density=0.35,
        max_density=0.95,
        allowed_slots=SLOTS_16TH,
    ),
    DifficultyPreset(
        name="Medium",
        meter=6,
        target_density=0.98,
        target_nps=2.10,
        min_density=0.60,
        max_density=1.50,
        allowed_slots=SLOTS_16TH,
    ),
    DifficultyPreset(
        name="Hard",
        meter=9,
        target_density=1.45,
        target_nps=3.15,
        min_density=0.90,
        max_density=2.20,
        allowed_slots=SLOTS_16TH_24TH,
    ),
    DifficultyPreset(
        name="Challenge",
        meter=11,
        target_density=2.00,
        target_nps=4.30,
        min_density=1.30,
        max_density=3.00,
        allowed_slots=SLOTS_16TH_24TH,
    ),
)


def single_needs_spectral48_transient(model: Any) -> bool:
    """Return True if a single Stage-1 model uses 32-ch (or 56-ch) spectral48 transients."""
    return bool(getattr(model, "use_transient_stream", False)) and getattr(
        getattr(model, "transient_stem", None), "transient_dim", 32
    ) in (32, 56)


def single_needs_stems48_transient(model: Any) -> bool:
    """Return True if a single Stage-1 model requires 24-ch stems48 sidecars (dim=56)."""
    return (
        bool(getattr(model, "use_transient_stream", False))
        and getattr(getattr(model, "transient_stem", None), "transient_dim", 32) == 56
    )


def needs_stems48_transient(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs stems48."""
    if single_needs_stems48_transient(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_stems48_transient(m) for m in members)
    return False


def needs_spectral48_transient(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs spectral48."""
    if single_needs_spectral48_transient(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_spectral48_transient(m) for m in members)
    return False


def single_needs_beat_this_activations(model: Any) -> bool:
    """Return True if a single Stage-1 model uses Beat This! frame activations."""
    base = getattr(model, "_orig_mod", model)
    raw = getattr(
        model,
        "use_beat_this_activations",
        getattr(base, "use_beat_this_activations", False),
    )
    return bool(raw) if isinstance(raw, (bool, int, np.bool_)) else False


def needs_beat_this_activations(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs Beat This! activations."""
    if single_needs_beat_this_activations(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_beat_this_activations(m) for m in members)
    return False


_ACTIVE_PHASE1_AUDIO_CACHE: contextvars.ContextVar[dict[str, dict[Any, Any]] | None] = (
    contextvars.ContextVar("_ACTIVE_PHASE1_AUDIO_CACHE", default=None)
)


@contextlib.contextmanager
def song_phase1_cache_scope() -> collections.abc.Iterator[None]:
    """Cache raw 100 Hz SSL, RMS, Beat This! activations, and STFT frames per song."""
    cache_state: dict[str, dict[Any, Any]] = {
        "rms_env": {},
        "raw_ssl": {},
        "spectral48_frames": {},
        "stems48_frames": {},
        "beat_this_act": {},
    }
    token = _ACTIVE_PHASE1_AUDIO_CACHE.set(cache_state)
    try:
        yield
    finally:
        _ACTIVE_PHASE1_AUDIO_CACHE.reset(token)


def get_active_phase1_audio_cache() -> dict[str, dict[Any, Any]] | None:
    """Return active per-song Phase-1 audio cache dict when inside ``song_phase1_cache_scope``."""
    return _ACTIVE_PHASE1_AUDIO_CACHE.get()


def extract_optional_spectral48(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray | None:
    """Compute beat-synced 32-ch spectral48 features iff ``itgpt_model`` requires them."""
    if not beat_grid_mod.resolve_facade_hook(
        "_needs_spectral48_transient", needs_spectral48_transient
    )(itgpt_model):
        return None
    fn = spectral48.compute_beat_synced_spectral48_features
    if (
        getattr(fn, "__module__", "") == spectral48.__name__
        and pathlib.Path(audio_path).is_file()
    ):
        phase1_cache = _ACTIVE_PHASE1_AUDIO_CACHE.get()
        if phase1_cache is not None:
            sp_cache = phase1_cache["spectral48_frames"]
            cached_frames = sp_cache.get(str(audio_path))
            if cached_frames is None:
                y, actual_sr = beat_grid_mod.load_mono_audio_cached(
                    audio_path, sr=spectral48.SPECTRAL48_SR
                )
                cached_frames = spectral48.extract_spectral48_frame_features(
                    audio_path,
                    sr=int(actual_sr),
                    y=y,
                    device=device,
                )
                sp_cache[str(audio_path)] = cached_frames
            feats, f_times = cached_frames
            return spectral48.align_spectral48_features_to_beats(
                feats, f_times, grid.beat_times_with_end
            ).astype(np.float32)
        y, actual_sr = beat_grid_mod.load_mono_audio_cached(
            audio_path, sr=spectral48.SPECTRAL48_SR
        )
        return fn(
            audio_path,
            grid.beat_times_with_end,
            sr=int(actual_sr),
            y=y,
            device=device,
        ).astype(np.float32)
    return fn(audio_path, grid.beat_times_with_end).astype(np.float32)


def extract_optional_stems48(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray | None:
    """Compute beat-synced 24-ch stems48 features iff ``itgpt_model`` requires them."""
    if not beat_grid_mod.resolve_facade_hook(
        "_needs_stems48_transient", needs_stems48_transient
    )(itgpt_model):
        return None
    fn = stems48.compute_beat_synced_stems48_features
    if (
        getattr(fn, "__module__", "") == stems48.__name__
        and pathlib.Path(audio_path).is_file()
    ):
        phase1_cache = _ACTIVE_PHASE1_AUDIO_CACHE.get()
        if phase1_cache is not None:
            st_cache = phase1_cache.setdefault("stems48_frames", {})
            cached_frames = st_cache.get(str(audio_path))
            if cached_frames is None:
                cached_frames = stems48.extract_stems48_frame_features(
                    audio_path,
                    device=device,
                )
                st_cache[str(audio_path)] = cached_frames
            feats, f_times = cached_frames
            return stems48.align_stems48_features_to_beats(
                feats, f_times, grid.beat_times_with_end
            ).astype(np.float32)
        return fn(
            audio_path,
            grid.beat_times_with_end,
            device=device,
        ).astype(np.float32)
    return fn(audio_path, grid.beat_times_with_end).astype(np.float32)


def extract_optional_beat_this_act(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
) -> dict[int, np.ndarray] | None:
    """Resolve and beat-sync 50 Hz Beat This! activations iff a model requests them.

    Resolution order for raw 50 Hz ``(time, 2)`` activations:
        1. Sibling ``.beat_this_act.npy`` via :func:`ddcl_features.load_beat_this_activations`.
        2. Per-song Phase-1 cache ``phase1_cache["beat_this_act"]`` populated by
           :func:`regularize.estimate_beats_beat_this`.
        3. Fallback :func:`beat_this_model.predict_frame_activations_from_audio`.

    Args:
        audio_path: Path to the source audio file.
        grid: Estimated or oracle :class:`BeatGrid`.
        itgpt_model: Loaded placement model or :class:`OnsetEnsembleModelWrapper`.
        device: Optional compute device for fallback Beat This! extraction.

    Returns:
        Mapping ``{n_frames_per_beat: (n_beats, n_frames_per_beat, 2) float32}``
        for members with ``use_beat_this_activations=True``, or ``None`` when no
        member uses Beat This! activations.
    """
    if not beat_grid_mod.resolve_facade_hook(
        "_needs_beat_this_activations", needs_beat_this_activations
    )(itgpt_model):
        return None

    members = (
        list(itgpt_model.models)
        if isinstance(itgpt_model, OnsetEnsembleModelWrapper) and itgpt_model.models
        else [itgpt_model]
    )
    frame_counts: list[int] = []
    seen_nf: set[int] = set()
    for m in members:
        if single_needs_beat_this_activations(m):
            nf = int(getattr(m, "n_frames_per_beat", 24))
            if nf not in seen_nf:
                seen_nf.add(nf)
                frame_counts.append(nf)
    if not frame_counts:
        frame_counts = [int(getattr(members[0], "n_frames_per_beat", 24))]

    act_50hz: np.ndarray | None = None
    phase1_cache = _ACTIVE_PHASE1_AUDIO_CACHE.get()
    try:
        act_50hz = ddcl_features.load_beat_this_activations(audio_path)
    except FileNotFoundError:
        act_50hz = None

    if act_50hz is None and phase1_cache is not None:
        act_50hz = phase1_cache["beat_this_act"].get(str(audio_path))

    if act_50hz is None:
        target_device = runtime.resolve_device(device)
        act_50hz = beat_this_model.predict_frame_activations_from_audio(
            str(audio_path),
            device=target_device,
            float16=(target_device.type == "cuda"),
        )
        if phase1_cache is not None:
            phase1_cache["beat_this_act"][str(audio_path)] = act_50hz

    beat_times = grid.beat_times_with_end
    return {
        nf: ddcl_features.beats_to_beat_activations_tensor(
            act_50hz, beat_times, n_frames=nf
        ).astype(np.float32, copy=False)
        for nf in frame_counts
    }


def resolve_member_mert_suffix(model: Any, default_suffix: str) -> str:
    """Return the SSL feature suffix requested by ``model``, else ``default_suffix``.

    Args:
        model: Loaded onset placement model object.
        default_suffix: Fallback SSL cache suffix when ``model`` omits it.

    Returns:
        Resolved cache filename suffix string.
    """
    raw = getattr(model, "mert_cache_suffix", None)
    text = str(raw).strip() if raw is not None else ""
    return text or default_suffix


def resolve_member_secondary_mert_suffix(model: Any) -> str:
    """Return the secondary SSL cache suffix requested by ``model``, else ``""``.

    Args:
        model: Loaded onset placement model object.

    Returns:
        Resolved secondary cache filename suffix (empty for single-SSL).
    """
    raw = getattr(model, "secondary_mert_cache_suffix", "")
    return raw.strip() if isinstance(raw, str) else ""


def resolve_member_tertiary_mert_suffix(model: Any) -> str:
    """Return the tertiary SSL cache suffix requested by ``model``, else ``""``.

    Args:
        model: Loaded onset placement model object.

    Returns:
        Resolved tertiary cache filename suffix (empty for single/Dual-SSL).
    """
    raw = getattr(model, "tertiary_mert_cache_suffix", "")
    return raw.strip() if isinstance(raw, str) else ""


def _format_ssl_cache_key(sfx: str, sec_sfx: str, tert_sfx: str) -> str:
    if sec_sfx and tert_sfx:
        return f"{sfx}+{sec_sfx}+{tert_sfx}"
    if tert_sfx:
        return f"{sfx}++{tert_sfx}"
    return f"{sfx}+{sec_sfx}" if sec_sfx else sfx


def resolve_member_ssl_cache_key(model: Any, default_suffix: str) -> str:
    """Return composite SSL cache key for ``model``."""
    sfx = resolve_member_mert_suffix(model, default_suffix)
    sec_sfx = resolve_member_secondary_mert_suffix(model)
    tert_sfx = resolve_member_tertiary_mert_suffix(model)
    return _format_ssl_cache_key(sfx, sec_sfx, tert_sfx)


def _resolve_member_preserve_primary_layers(model: Any) -> bool:
    """Return whether ``model`` expects packed 4D-primary + 3D-secondary SSL."""
    base = getattr(model, "_orig_mod", model)
    raw = getattr(
        model,
        "preserve_primary_layers",
        getattr(base, "preserve_primary_layers", False),
    )
    return bool(raw) if isinstance(raw, (bool, int, np.bool_)) else False


def prepare_beat_ssl_for_onset_model(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    mert_layers: tuple[int, ...],
    mert_cache_suffix: str,
    device: str,
    use_mert_cache: bool,
    out_dtype: np.dtype | type | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[tuple[str, int], np.ndarray]]:
    """Load/extract each unique SSL backbone suffix once and beat-sync per ``n_frames``.

    Supports single-SSL, Dual-SSL, and Tri-SSL (primary + secondary + optional
    tertiary SSL early fusion via ``secondary_mert_cache_suffix`` and
    ``tertiary_mert_cache_suffix``) across ``24f`` and ``48f``.
    Multi-SSL entries are keyed in ``by_suffix_and_n_frames`` using the
    composite key ``(f"{sfx}+{sec_sfx}", n_frames)`` or
    ``(f"{sfx}+{sec_sfx}+{tert_sfx}", n_frames)``.

    Args:
        audio_path: Path to the source audio file.
        grid: Estimated song :class:`BeatGrid`.
        itgpt_model: Loaded placement model or :class:`OnsetEnsembleModelWrapper`.
        mert_layers: MERT transformer layer indices for fallback MERT extraction.
        mert_cache_suffix: Default SSL cache suffix.
        device: Compute device string for on-demand SSL extraction.
        use_mert_cache: Whether to read/write the shared SHA-256 disk cache.

    Returns:
        Tuple ``(primary_beat_features, by_n_frames, by_suffix_and_n_frames)``.
    """
    members = (
        list(itgpt_model.models)
        if isinstance(itgpt_model, OnsetEnsembleModelWrapper) and itgpt_model.models
        else [itgpt_model]
    )
    pair_order: list[tuple[str, str, str, int]] = []
    seen_pairs: set[tuple[str, str, str, int]] = set()
    pair_preserve: dict[tuple[str, str, str, int], bool] = {}
    for m in members:
        sfx = resolve_member_mert_suffix(m, mert_cache_suffix)
        sec_sfx = resolve_member_secondary_mert_suffix(m)
        tert_sfx = resolve_member_tertiary_mert_suffix(m)
        nf = int(getattr(m, "n_frames_per_beat", 24))
        preserve = _resolve_member_preserve_primary_layers(m)
        pair = (sfx, sec_sfx, tert_sfx, nf)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            pair_order.append(pair)
            pair_preserve[pair] = preserve
        else:
            pair_preserve[pair] = pair_preserve[pair] or preserve

    raw_by_suffix: dict[str, np.ndarray] = {}
    raw_reduced_by_key: dict[tuple[str, bool, bool], np.ndarray] = {}
    by_suffix_nf: dict[tuple[str, int], np.ndarray] = {}
    primary_sfx, primary_sec_sfx, primary_tert_sfx, primary_nf = pair_order[0]
    by_nf_primary: dict[int, np.ndarray] = {}
    load_fn = beat_grid_mod.resolve_facade_hook(
        "_load_or_extract_mert_for_audio", load_or_extract_mert_for_audio
    )
    phase1_cache = _ACTIVE_PHASE1_AUDIO_CACHE.get()
    eff_out_dtype = np.dtype(np.float32 if out_dtype is None else out_dtype)

    def _load_raw_ssl(sfx_name: str) -> np.ndarray:
        if sfx_name in raw_by_suffix:
            return raw_by_suffix[sfx_name]
        if phase1_cache is not None:
            raw_cache = phase1_cache["raw_ssl"]
            ck = (str(audio_path), sfx_name)
            if ck in raw_cache:
                raw_by_suffix[sfx_name] = raw_cache[ck]
                return raw_by_suffix[sfx_name]
        arr = load_fn(
            audio_path,
            mert_layers=mert_layers,
            mert_cache_suffix=sfx_name,
            device=device,
            use_mert_cache=use_mert_cache,
        )
        raw_by_suffix[sfx_name] = arr
        if phase1_cache is not None:
            phase1_cache["raw_ssl"][(str(audio_path), sfx_name)] = arr
        return arr

    def _prep_raw_ssl(sfx_name: str, *, reduce_layers: bool) -> np.ndarray:
        raw = _load_raw_ssl(sfx_name)
        will_reduce = bool(reduce_layers and raw.ndim == 3)
        # Pre-reduce and/or pre-cast once at 100 Hz so beat indexing and fusion
        # move less memory while preserving exact float32 mean precision.
        narrow_to_fp16 = eff_out_dtype == np.float16 and (
            will_reduce or raw.dtype == np.float32
        )
        cache_k = (sfx_name, will_reduce, bool(narrow_to_fp16))
        cached = raw_reduced_by_key.get(cache_k)
        if cached is not None:
            return cached
        if will_reduce:
            prepped = raw.mean(axis=1, dtype=np.float32)
            if eff_out_dtype == np.float16:
                prepped = prepped.astype(np.float16)
        elif narrow_to_fp16:
            prepped = raw.astype(np.float16)
        else:
            prepped = raw
        raw_reduced_by_key[cache_k] = prepped
        return prepped

    for sfx, sec_sfx, tert_sfx, nf in pair_order:
        preserve = pair_preserve[(sfx, sec_sfx, tert_sfx, nf)]
        extra_suffixes = [s for s in (sec_sfx, tert_sfx) if s]
        if extra_suffixes:
            raw_prim = _load_raw_ssl(sfx)
            raw_extras = [_load_raw_ssl(s) for s in extra_suffixes]
            all_same_3d_layers = raw_prim.ndim == 3 and all(
                r.ndim == 3 and r.shape[1] == raw_prim.shape[1] for r in raw_extras
            )
            prim_raw = _prep_raw_ssl(
                sfx, reduce_layers=(not preserve and not all_same_3d_layers)
            )
            extra_raws = [
                _prep_raw_ssl(s, reduce_layers=(not all_same_3d_layers))
                for s in extra_suffixes
            ]
            prim_beats = ddcl_features.beats_to_mert_tensor(
                prim_raw, grid.beat_times_with_end, n_frames=nf
            )
            extra_beats = [
                ddcl_features.beats_to_mert_tensor(
                    r, grid.beat_times_with_end, n_frames=nf
                )
                for r in extra_raws
            ]
            beat_arr = ddcl_features.fuse_beat_ssl_tensors(
                prim_beats,
                extra_beats[0],
                tertiary=(extra_beats[1] if len(extra_beats) > 1 else None),
                dtype=eff_out_dtype,
                preserve_primary_layers=preserve,
            )
            cache_key = _format_ssl_cache_key(sfx, sec_sfx, tert_sfx)
        else:
            prim_beats = ddcl_features.beats_to_mert_tensor(
                _prep_raw_ssl(sfx, reduce_layers=False),
                grid.beat_times_with_end,
                n_frames=nf,
            )
            beat_arr = prim_beats.astype(eff_out_dtype, copy=False)
            cache_key = sfx
        by_suffix_nf[(cache_key, nf)] = beat_arr
        if (
            sfx == primary_sfx
            and sec_sfx == primary_sec_sfx
            and tert_sfx == primary_tert_sfx
        ):
            by_nf_primary[nf] = beat_arr
    primary_cache_key = _format_ssl_cache_key(
        primary_sfx, primary_sec_sfx, primary_tert_sfx
    )
    return by_suffix_nf[(primary_cache_key, primary_nf)], by_nf_primary, by_suffix_nf


def prepare_beat_mert_for_onset_model(
    mert_100hz: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Build primary beat MERT tensor and a per-``n_frames`` cache once."""
    if isinstance(itgpt_model, OnsetEnsembleModelWrapper) and itgpt_model.models:
        frame_counts = [
            int(getattr(m, "n_frames_per_beat", 24)) for m in itgpt_model.models
        ]
    else:
        frame_counts = [int(getattr(itgpt_model, "n_frames_per_beat", 24))]
    by_nf: dict[int, np.ndarray] = {}
    for nf in frame_counts:
        if nf not in by_nf:
            by_nf[nf] = ddcl_features.beats_to_mert_tensor(
                mert_100hz, grid.beat_times_with_end, n_frames=nf
            ).astype(np.float32)
    return by_nf[frame_counts[0]], by_nf


__all__ = [
    "is_itgpt_checkpoint",
    "OnsetEnsembleModelWrapper",
    "onset_model_supports_beat_card",
    "onset_model_supports_hold_probs",
    "onset_model_supports_hold_end_probs",
    "onset_model_supports_subslot_offset",
    "resolve_member_hold_end_active_loss_weight",
    "resolve_member_subslot_offset_loss_weight",
    "validate_subslot_offset_scale",
    "normalize_onset_weights",
    "normalize_onset_hold_weights",
    "load_onset_model_auto",
    "load_onset_models_auto",
    "SLOTS_8TH",
    "SLOTS_16TH",
    "SLOTS_16TH_24TH",
    "decode_itgpt_slots_to_times",
    "load_or_extract_mert_for_audio",
    "DifficultyPreset",
    "DEFAULT_DIFFICULTY_PACK",
    "single_needs_spectral48_transient",
    "needs_spectral48_transient",
    "extract_optional_spectral48",
    "single_needs_beat_this_activations",
    "needs_beat_this_activations",
    "extract_optional_beat_this_act",
    "resolve_member_mert_suffix",
    "resolve_member_secondary_mert_suffix",
    "resolve_member_tertiary_mert_suffix",
    "resolve_member_ssl_cache_key",
    "get_active_phase1_audio_cache",
    "prepare_beat_ssl_for_onset_model",
    "prepare_beat_mert_for_onset_model",
    "song_phase1_cache_scope",
]
