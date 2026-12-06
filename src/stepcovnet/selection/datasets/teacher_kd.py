"""Offline teacher logit/probability bundle loading and slicing for knowledge distillation."""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np
import torch

from stepcovnet.selection import constants


@dataclasses.dataclass(frozen=True)
class TeacherChartDistribution:
    """Compact offline teacher distribution for one chart.

    Attributes:
        n_steps: Number of chart steps ``N``.
        probs: Float16 array of probabilities, shaped ``(N, K)`` when
            ``top_k_indices`` is provided or ``(N, 256)`` when full.
        top_k_indices: Optional uint8 class index array ``(N, K)`` when stored
            in compact top-K mode.
    """

    n_steps: int
    probs: np.ndarray
    top_k_indices: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class TeacherKdBundle:
    """Offline cached teacher distributions keyed by ``(song_key, difficulty)``.

    Attributes:
        charts: Mapping from ``(song_key, lowercase_difficulty)`` to
            :class:`TeacherChartDistribution`.
        top_k: Stored top-K count (``256`` when full distributions are stored).
        temperature: Teacher caching softmax temperature (normally ``1.0``).
        k4_tta: Whether 4-way Klein-4 TTA averaging was used.
        blend_mode: Teacher ensemble blend mode (``"probs"`` or ``"logits"``).
    """

    charts: dict[tuple[str, str], TeacherChartDistribution]
    top_k: int = constants.N_ARROW_CLASSES
    temperature: float = 1.0
    k4_tta: bool = False
    blend_mode: str = "probs"

    def get(self, song_key: str, difficulty: str) -> TeacherChartDistribution | None:
        """Look up cached teacher entry for ``(song_key, difficulty)``."""
        return self.charts.get((str(song_key), str(difficulty).strip().lower()))


def load_teacher_kd_bundle(path: str | pathlib.Path) -> TeacherKdBundle:
    """Load an offline teacher KD bundle from ``.npz`` or ``.pt``.

    Args:
        path: Path to a bundle saved by ``scripts/cache_selection_teacher_logits.py``.

    Returns:
        Loaded :class:`TeacherKdBundle`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the bundle format or tensor shapes are invalid.
    """
    bundle_path = pathlib.Path(path)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Teacher KD bundle not found: {bundle_path}")

    charts: dict[tuple[str, str], TeacherChartDistribution] = {}
    if bundle_path.suffix.lower() == ".npz":
        with np.load(bundle_path, allow_pickle=False) as archive:
            if "__meta__" not in archive:
                raise ValueError(f"Missing __meta__ in KD .npz bundle: {bundle_path}")
            meta = json.loads(str(archive["__meta__"].item()))
            if meta.get("format") != "stepcovnet_teacher_kd_v1":
                raise ValueError(
                    f"Unsupported KD bundle format in {bundle_path}: {meta.get('format')!r}"
                )
            keys = meta.get("keys", [])
            for idx, pair in enumerate(keys):
                if len(pair) != 2:
                    raise ValueError(
                        f"Malformed chart key entry {pair!r} in {bundle_path}"
                    )
                song_k, diff_k = str(pair[0]), str(pair[1]).strip().lower()
                prob_arr = np.asarray(archive[f"prob_{idx}"], dtype=np.float16)
                idx_key = f"idx_{idx}"
                top_idx = (
                    np.asarray(archive[idx_key], dtype=np.uint8)
                    if idx_key in archive
                    else None
                )
                charts[(song_k, diff_k)] = TeacherChartDistribution(
                    n_steps=int(prob_arr.shape[0]),
                    probs=prob_arr,
                    top_k_indices=top_idx,
                )
        return TeacherKdBundle(
            charts=charts,
            top_k=int(meta.get("top_k", constants.N_ARROW_CLASSES)),
            temperature=float(meta.get("temperature", 1.0)),
            k4_tta=bool(meta.get("k4_tta", False)),
            blend_mode=str(meta.get("blend_mode", "probs")),
        )

    payload = torch.load(bundle_path, map_location="cpu", weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "stepcovnet_teacher_kd_v1"
    ):
        raise ValueError(f"Not a valid stepcovnet_teacher_kd_v1 bundle: {bundle_path}")
    raw_charts = payload.get("charts", {})
    for key, entry in raw_charts.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"Malformed chart key {key!r} in {bundle_path}")
        song_k, diff_k = str(key[0]), str(key[1]).strip().lower()
        if "probs" in entry:
            prob_arr = np.asarray(entry["probs"].cpu().numpy(), dtype=np.float16)
            top_idx = None
        else:
            prob_arr = np.asarray(entry["top_k_probs"].cpu().numpy(), dtype=np.float16)
            top_idx = np.asarray(entry["top_k_indices"].cpu().numpy(), dtype=np.uint8)
        charts[(song_k, diff_k)] = TeacherChartDistribution(
            n_steps=int(prob_arr.shape[0]),
            probs=prob_arr,
            top_k_indices=top_idx,
        )
    return TeacherKdBundle(
        charts=charts,
        top_k=int(payload.get("top_k", constants.N_ARROW_CLASSES)),
        temperature=float(payload.get("temperature", 1.0)),
        k4_tta=bool(payload.get("k4_tta", False)),
        blend_mode=str(payload.get("blend_mode", "probs")),
    )


def _expand_teacher_probs(
    prob_sub: np.ndarray,
    idx_sub: np.ndarray | None,
    *,
    mirror_mode: int = 0,
) -> np.ndarray:
    """Reconstruct dense ``(L, 256)`` float32 probs and apply Klein-4 mirror."""
    length = int(prob_sub.shape[0])
    if length == 0:
        return np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)

    mode_i = int(mirror_mode)
    if mode_i not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror mode must be in {constants.MIRROR_MODES}, got {mode_i}"
        )
    probs_pos = np.maximum(np.asarray(prob_sub, dtype=np.float32), 0.0)
    if idx_sub is None:
        dense = probs_pos.copy()
        if mode_i != 0:
            dense = dense[:, constants.MIRROR_TABLES[mode_i]].copy()
    else:
        idx_i64 = np.asarray(idx_sub, dtype=np.int64)
        # MIRROR_TABLES[mode] is an involution, so permuting sparse indices
        # directly before scattering avoids a second (L, 256) allocation/copy.
        if mode_i != 0:
            idx_i64 = constants.MIRROR_TABLES[mode_i, idx_i64]
        k = int(idx_i64.shape[1])
        rem_classes = constants.N_ARROW_CLASSES - k
        if rem_classes > 0:
            rem_mass = np.maximum(0.0, 1.0 - probs_pos.sum(axis=-1, keepdims=True))
            tail = (rem_mass / float(rem_classes)).astype(np.float32, copy=False)
            dense = np.empty((length, constants.N_ARROW_CLASSES), dtype=np.float32)
            dense[:] = tail
        else:
            dense = np.zeros((length, constants.N_ARROW_CLASSES), dtype=np.float32)
        rows = np.arange(length, dtype=np.int64)[:, np.newaxis]
        dense[rows, idx_i64] = probs_pos

    row_sum = dense.sum(axis=-1, keepdims=True)
    pos_rows = row_sum[:, 0] > 0.0
    if np.all(pos_rows):
        np.divide(dense, row_sum, out=dense)
    else:
        safe_div = np.where(row_sum > 0.0, row_sum, 1.0)
        np.divide(dense, safe_div, out=dense)
        dense[~pos_rows] = 0.0
    return dense


def slice_teacher_probs(
    entry: TeacherChartDistribution,
    start: int,
    end: int,
    *,
    mirror_mode: int = 0,
) -> np.ndarray:
    """Reconstruct ``(end - start, 256)`` teacher probs with mirror permutation."""
    prob_sub = entry.probs[start:end]
    idx_sub = (
        entry.top_k_indices[start:end] if entry.top_k_indices is not None else None
    )
    return _expand_teacher_probs(prob_sub, idx_sub, mirror_mode=mirror_mode)


def gather_teacher_probs(
    entry: TeacherChartDistribution,
    step_indices: np.ndarray,
    *,
    mirror_mode: int = 0,
) -> np.ndarray:
    """Reconstruct ``(len(step_indices), 256)`` teacher probs with mirror perm."""
    idx_arr = np.asarray(step_indices, dtype=np.int64).reshape(-1)
    prob_sub = entry.probs[idx_arr]
    idx_sub = entry.top_k_indices[idx_arr] if entry.top_k_indices is not None else None
    return _expand_teacher_probs(prob_sub, idx_sub, mirror_mode=mirror_mode)
