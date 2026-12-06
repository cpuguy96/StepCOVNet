"""Disk logit caching and batched per-model chart logit collection."""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from torch import nn

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:  # pragma: no cover - optional dependency guard
    HistGradientBoostingRegressor = None  # type: ignore[assignment,misc]
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional dependency guard
    threadpool_limits = None  # type: ignore[assignment]

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
)


def pick_rich_feature_source(
    experiments: Sequence[config.SelectionExperimentConfig],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
) -> tuple[Sequence[datasets.SelectionChart], config.SelectionDatasetConfig]:
    """Select the richest MERT/motif dataset config and its aligned chart list."""
    best_idx = 0
    best_score = (-1, -1, -1)
    for idx, exp in enumerate(experiments):
        ds = exp.dataset
        score = (
            1 if ds.audio_feature_type == constants.AUDIO_TYPE_MERT else 0,
            1 if ds.use_motif_input else 0,
            int(ds.motif_version),
        )
        if score > best_score:
            best_score = score
            best_idx = idx
    return charts_by_model[best_idx], experiments[best_idx].dataset


def peek_checkpoint_experiment(
    ckpt_path: str | pathlib.Path,
) -> config.SelectionExperimentConfig:
    """Read ``SelectionExperimentConfig`` from a checkpoint without keeping weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    exp = config.SelectionExperimentConfig.from_dict(ckpt["experiment"])
    del ckpt
    return exp


def chart_keys_signature(charts: Sequence[datasets.SelectionChart]) -> str:
    """Compute a deterministic hash over chart keys and step counts."""
    h = hashlib.sha256()
    for ch in charts:
        h.update(f"{ch.song_key}|{ch.difficulty}|{ch.n_steps}\n".encode())
    return h.hexdigest()[:16]


def model_logits_cache_path(
    cache_dir: pathlib.Path,
    ckpt_path: str | pathlib.Path,
    *,
    split: str,
    chart_keys_sig: str,
    k4_tta: bool,
    k4_tta_keep_step0: bool,
    blend_mode: str,
) -> pathlib.Path:
    """Build deterministic ``.npz`` cache path for one model's split logits."""
    resolved = pathlib.Path(ckpt_path).resolve()
    st = resolved.stat()
    payload = (
        f"{resolved}|{st.st_mtime_ns}|{st.st_size}|{split}|{chart_keys_sig}|"
        f"{bool(k4_tta)}|{bool(k4_tta_keep_step0) if k4_tta else False}|"
        f"{blend_mode if k4_tta else 'single'}"
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()[:24]
    mode_tag = f"k4_{blend_mode}" if k4_tta else "single"
    return cache_dir / f"{resolved.parent.name}_{resolved.stem}_{mode_tag}_{digest}.npz"


def try_load_cached_model_logits(
    cache_path: pathlib.Path,
    ref_charts: Sequence[datasets.SelectionChart],
) -> list[np.ndarray] | None:
    """Load cached per-chart logits when shapes match ``ref_charts``."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path) as data:
            if len(data.files) != len(ref_charts):
                return None
            out: list[np.ndarray] = []
            for idx, ch in enumerate(ref_charts):
                key = f"c{idx}"
                if key not in data:
                    return None
                arr = np.asarray(data[key], dtype=np.float32)
                if arr.shape != (ch.n_steps, constants.N_ARROW_CLASSES):
                    return None
                out.append(arr)
            return out
    except (OSError, ValueError):
        return None


def save_cached_model_logits(
    cache_path: pathlib.Path,
    per_chart_logits: Sequence[np.ndarray],
) -> None:
    """Persist per-chart float32 logits to ``cache_path`` atomically."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.npz")
    arrays = {
        f"c{i}": np.asarray(arr, dtype=np.float32)
        for i, arr in enumerate(per_chart_logits)
    }
    np.savez(tmp_path, **cast(dict[str, Any], arrays))
    tmp_path.replace(cache_path)


def collect_single_model_chart_logits(
    mdl: nn.Module,
    exp: config.SelectionExperimentConfig,
    charts: Sequence[datasets.SelectionChart],
    *,
    blend_mode: str,
    device: torch.device,
    k4_tta: bool = False,
    k4_tta_keep_step0: bool = False,
    return_single_view: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int = 512,
) -> tuple[list[np.ndarray] | None, list[np.ndarray] | None]:
    """Evaluate one model across ``charts`` using batched inference, reusing ``m=0`` in K4-TTA."""
    params = list(mdl.parameters())
    orig_device = params[0].device if params else device
    moved = orig_device != device
    if moved:
        mdl.to(device)

    single_out: list[np.ndarray] | None = None
    k4_out: list[np.ndarray] | None = None

    eff_ddcl_target_steps = evaluation.resolve_effective_ddcl_target_steps(
        0, exp, device
    )
    try:
        with torch.inference_mode():
            if k4_tta and return_single_view:
                single_out, k4_out = (
                    evaluation.predict_charts_logits_single_and_k4_batched(
                        mdl,
                        charts,
                        exp,
                        device=device,
                        blend_mode=blend_mode,
                        k4_tta_keep_step0=k4_tta_keep_step0,
                        eval_chart_batch_size=eval_chart_batch_size,
                        ddcl_batch_size=ddcl_batch_size,
                        ddcl_target_steps=eff_ddcl_target_steps,
                    )
                )
            elif k4_tta:
                k4_out = evaluation.predict_charts_logits_batched(
                    mdl,
                    charts,
                    exp,
                    device=device,
                    k4_tta=True,
                    blend_mode=blend_mode,
                    k4_tta_keep_step0=k4_tta_keep_step0,
                    eval_chart_batch_size=eval_chart_batch_size,
                    ddcl_batch_size=ddcl_batch_size,
                    ddcl_target_steps=eff_ddcl_target_steps,
                )
            else:
                single_out = evaluation.predict_charts_logits_batched(
                    mdl,
                    charts,
                    exp,
                    device=device,
                    k4_tta=False,
                    eval_chart_batch_size=eval_chart_batch_size,
                    ddcl_batch_size=ddcl_batch_size,
                    ddcl_target_steps=eff_ddcl_target_steps,
                )
    finally:
        if moved:
            mdl.to(orig_device)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return single_out, k4_out


def transpose_model_major_logits(
    per_model_logits: Sequence[Sequence[np.ndarray]],
    n_charts: int,
) -> list[list[np.ndarray]]:
    """Transpose ``[m_idx][c_idx]`` logits into chart-major ``[c_idx][m_idx]``."""
    return [
        (
            [m_logits[c_idx] for m_logits in per_model_logits]
            if per_model_logits[0][c_idx].shape[0] > 0
            else []
        )
        for c_idx in range(n_charts)
    ]


def collect_ensemble_chart_logits(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    *,
    blend_mode: str,
    device: torch.device,
    k4_tta: bool = False,
    k4_tta_keep_step0: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int = 512,
) -> list[list[np.ndarray]]:
    """Run model-major per-chart inference across all ensemble members."""
    n_charts = len(charts_by_model[0])
    per_model: list[list[np.ndarray]] = []
    for m_idx, (mdl, exp) in enumerate(loaded_models):
        single_out, k4_out = collect_single_model_chart_logits(
            mdl,
            exp,
            charts_by_model[m_idx],
            blend_mode=blend_mode,
            device=device,
            k4_tta=k4_tta,
            k4_tta_keep_step0=k4_tta_keep_step0,
            return_single_view=not k4_tta,
            eval_chart_batch_size=eval_chart_batch_size,
            ddcl_batch_size=ddcl_batch_size,
        )
        selected = k4_out if k4_tta else single_out
        assert selected is not None
        per_model.append(selected)
    return transpose_model_major_logits(per_model, n_charts)


__all__ = [
    "pick_rich_feature_source",
    "peek_checkpoint_experiment",
    "chart_keys_signature",
    "model_logits_cache_path",
    "try_load_cached_model_logits",
    "save_cached_model_logits",
    "collect_single_model_chart_logits",
    "transpose_model_major_logits",
    "collect_ensemble_chart_logits",
]
