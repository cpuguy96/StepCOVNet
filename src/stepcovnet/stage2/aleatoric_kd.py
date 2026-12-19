"""Phase 3 pure-GT aleatoric uncertainty KD and sparse top-K teacher utilities."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import math
import pathlib
from typing import Any

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.stage2 import constants, teacher_bundle_io

PHASE3_CACHE_FORMAT = "stepcovnet_phase3_distill_v1"
PHASE3_DEFAULT_TOP_K = 16
_MIRROR_TABLE_CACHE: dict[str, torch.Tensor] = {}

__all__ = [
    "AleatoricKdConfig",
    "PHASE3_CACHE_FORMAT",
    "PHASE3_DEFAULT_TOP_K",
    "Phase3ChartDistillEntry",
    "Phase3DistillBundle",
    "aleatoric_kd_loss",
    "apply_k4_mirror_sparse_indices_np",
    "apply_k4_mirror_sparse_indices_torch",
    "compute_aleatoric_kd_weights_np",
    "compute_aleatoric_kd_weights_torch",
    "compute_jsd_uncertainty_np",
    "compute_jsd_uncertainty_torch",
    "load_phase3_distill_bundle",
    "pack_sparse_teacher_probs",
    "unpack_sparse_teacher_probs",
    "unpack_sparse_teacher_probs_torch",
    "write_phase3_distill_bundle",
]


@dataclasses.dataclass(frozen=True)
class AleatoricKdConfig:
    """Hyperparameters for JSD-decomposed aleatoric uncertainty KD.

    Attributes:
        w_kd_min: Minimum raw KD weight floor (default ``0.35``).
        w_kd_max: Maximum raw KD weight for aleatoric consensus (``0.80``).
        w_kd_base: Baseline raw KD weight for crisp consensus (``0.65``).
        w_tot_drop: Total-weight attenuation under peak JSD (``0.35``).
        t_kd_min: Minimum KL softmax temperature (``1.5``).
        t_kd_max: Maximum KL softmax temperature (``2.0``).
        gt_anchor_min: Minimum convex GT share (``0.50``; ``0.0`` recovers raw blend).
        polyloss_eps: PolyLoss-1 coefficient on GT loss (``0.5``).
        label_smoothing: Optional GT label smoothing in ``[0, 1)``.
        eps: Numerical probability floor for log/entropy calculations.
    """

    w_kd_min: float = 0.35
    w_kd_max: float = 0.80
    w_kd_base: float = 0.65
    w_tot_drop: float = 0.35
    t_kd_min: float = 1.5
    t_kd_max: float = 2.0
    gt_anchor_min: float = 0.50
    polyloss_eps: float = 0.5
    label_smoothing: float = 0.0
    eps: float = 1e-7

    def __post_init__(self) -> None:
        if not (0.0 <= self.w_kd_min <= self.w_kd_base <= self.w_kd_max <= 1.0):
            raise ValueError("Expected 0 <= w_kd_min <= w_kd_base <= w_kd_max <= 1")
        if not (0.0 <= self.w_tot_drop < 1.0) or not (0.0 <= self.gt_anchor_min < 1.0):
            raise ValueError("w_tot_drop and gt_anchor_min must be in [0, 1)")
        if not (0.0 < self.t_kd_min <= self.t_kd_max) or self.eps <= 0.0:
            raise ValueError("Expected 0 < t_kd_min <= t_kd_max and eps > 0")
        if self.polyloss_eps < 0.0 or not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError("Invalid polyloss_eps or label_smoothing")


@dataclasses.dataclass(frozen=True)
class Phase3ChartDistillEntry:
    """Sparse top-K teacher target and uncertainty stats for one chart.

    Attributes:
        n_steps: Number of chart steps ``N``.
        top_k_indices: Uint8 class indices ``(N, K)``.
        top_k_probs: Float16 probabilities ``(N, K)``.
        jsd: Float16 per-step teacher JSD ``(N,)`` in ``[0, ln M]``.
        entropy: Float16 per-step ensemble entropy ``(N,)``.
    """

    n_steps: int
    top_k_indices: np.ndarray
    top_k_probs: np.ndarray
    jsd: np.ndarray
    entropy: np.ndarray


@dataclasses.dataclass(frozen=True)
class Phase3DistillBundle:
    """Offline Phase 3 sparse distill cache keyed by ``(song_key, difficulty)``.

    Attributes:
        charts: Mapping from ``(song_key, lowercase_difficulty)`` to entry.
        top_k: Sparse top-K width (default ``16``).
        n_classes: Vocabulary size (default ``256``).
        n_teachers: Number of teacher members blended.
        jsd_p95: Corpus 95th-percentile JSD scale.
        entropy_p95: Corpus 95th-percentile entropy scale.
        temperature: Teacher softmax temperature used at cache time.
        k4_tta: Whether 4-way Klein-4 TTA was applied.
        meta_stacker_used: Whether MetaStacker calibration refined targets.
        source_manifests: Tuple of validated ID manifest/config identifiers.
        weights: Normalized teacher ensemble weights.
    """

    charts: dict[tuple[str, str], Phase3ChartDistillEntry]
    top_k: int = PHASE3_DEFAULT_TOP_K
    n_classes: int = constants.N_ARROW_CLASSES
    n_teachers: int = 1
    jsd_p95: float = 1.0
    entropy_p95: float = 1.0
    temperature: float = 1.0
    k4_tta: bool = False
    meta_stacker_used: bool = False
    source_manifests: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()

    def get(self, song_key: str, difficulty: str) -> Phase3ChartDistillEntry | None:
        """Return cached distill entry for ``(song_key, difficulty)``, if present."""
        return self.charts.get((str(song_key), str(difficulty).strip().lower()))


def _get_mirror_table_torch(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _MIRROR_TABLE_CACHE:
        tbl = torch.as_tensor(constants.MIRROR_TABLES, dtype=torch.long, device=device)
        _MIRROR_TABLE_CACHE[key] = _MIRROR_TABLE_CACHE[str(tbl.device)] = tbl
    return _MIRROR_TABLE_CACHE[key]


def _validate_mirror_mode(mirror_mode: int) -> int:
    mode_i = int(mirror_mode)
    if mode_i not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror_mode must be in {constants.MIRROR_MODES}, got {mode_i}"
        )
    return mode_i


def compute_jsd_uncertainty_torch(
    member_probs: torch.Tensor,
    *,
    weights: torch.Tensor | collections.abc.Sequence[float] | None = None,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute TPU/XLA-safe mixture, JSD, and entropy in PyTorch.

    Args:
        member_probs: Float tensor ``(M, ..., C)`` with rank in ``[2, 4]``.
        weights: Optional non-negative teacher weights of shape ``(M,)``.
        eps: Positive lower clamp before ``log``.

    Returns:
        Tuple ``(p_ens, jsd, entropy)`` in float32 (``jsd`` in ``[0, ln M]``).

    Raises:
        ValueError: If rank is outside ``[2, 4]`` or weights are invalid.
    """
    if not 2 <= member_probs.ndim <= 4:
        raise ValueError(
            f"member_probs rank must be in [2, 4], got {member_probs.ndim}"
        )
    m, c = int(member_probs.shape[0]), int(member_probs.shape[-1])
    probs = member_probs.float().clamp(min=0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=eps)
    if weights is None:
        w = probs.new_full((m,), 1.0 / float(m))
    else:
        w = torch.as_tensor(weights, dtype=torch.float32, device=probs.device).view(-1)
        if int(w.shape[0]) != m:
            raise ValueError(f"weights length {int(w.shape[0])} != {m}")
        w = w.clamp(min=0.0)
        w = w / w.sum().clamp(min=eps)
    w_shape = (m,) + (1,) * (probs.ndim - 1)
    p_ens = (probs * w.reshape(w_shape)).sum(dim=0)
    h_m = -(probs * probs.clamp(min=eps).log()).sum(dim=-1)
    h_bar = (h_m * w.reshape(w_shape[:-1])).sum(dim=0)
    h_ens = -(p_ens * p_ens.clamp(min=eps).log()).sum(dim=-1)
    max_jsd = math.log(float(m)) if m > 1 else 0.0
    max_ent = math.log(float(max(1, c)))
    return p_ens, (h_ens - h_bar).clamp(0.0, max_jsd), h_ens.clamp(0.0, max_ent)


def compute_jsd_uncertainty_np(
    member_probs: np.ndarray,
    *,
    weights: collections.abc.Sequence[float] | np.ndarray | None = None,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(p_ens, jsd, entropy)`` float32 NumPy arrays via the Torch math path."""
    arr = np.asarray(member_probs, dtype=np.float32)
    w_t = None
    if weights is not None:
        w_np = np.asarray(weights, dtype=np.float32).reshape(-1)
        if (
            np.any(w_np < 0.0)
            or not np.isfinite(w_np).all()
            or float(w_np.sum()) <= 0.0
        ):
            raise ValueError(f"Invalid teacher weights: {weights!r}")
        w_t = torch.from_numpy(w_np)
    p_ens, jsd, ent = compute_jsd_uncertainty_torch(
        torch.from_numpy(arr), weights=w_t, eps=eps
    )
    return p_ens.numpy(), jsd.numpy(), ent.numpy()


def compute_aleatoric_kd_weights_torch(
    jsd: torch.Tensor,
    entropy: torch.Tensor,
    *,
    n_teachers: int = 8,
    n_classes: int = constants.N_ARROW_CLASSES,
    jsd_scale: float | None = None,
    entropy_scale: float | None = None,
    config: AleatoricKdConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map JSD and entropy to dynamic ``(w_kd, w_tot, t_kd)`` (TPU/XLA-safe).

    Args:
        jsd: Teacher JSD disagreement tensor in ``[0, ln M]``.
        entropy: Ensemble entropy tensor in ``[0, ln C]``.
        n_teachers: Teacher count ``M`` for default JSD scaling.
        n_classes: Vocabulary size ``C`` for default entropy scaling.
        jsd_scale: Optional positive JSD scale (e.g. ``jsd_p95``).
        entropy_scale: Optional positive entropy scale (e.g. ``entropy_p95``).
        config: Optional :class:`AleatoricKdConfig`.

    Returns:
        Tuple ``(w_kd, w_tot, t_kd)`` in float32.
    """
    cfg = config or AleatoricKdConfig()
    j_def = math.log(float(n_teachers)) if n_teachers > 1 else 1.0
    h_def = math.log(float(n_classes)) if n_classes > 1 else 1.0
    j_s = max(float(jsd_scale) if (jsd_scale and jsd_scale > 0.0) else j_def, 1e-6)
    h_s = max(
        float(entropy_scale) if (entropy_scale and entropy_scale > 0.0) else h_def, 1e-6
    )
    u_t = (jsd.float() / j_s).clamp(0.0, 1.0)
    h_t = (entropy.float() / h_s).clamp(0.0, 1.0)
    c_ale = (1.0 - u_t) * h_t
    w_kd = (
        cfg.w_kd_base
        + (cfg.w_kd_max - cfg.w_kd_base) * c_ale
        - (cfg.w_kd_base - cfg.w_kd_min) * u_t
    ).clamp(cfg.w_kd_min, cfg.w_kd_max)
    w_tot = (1.0 - cfg.w_tot_drop * u_t).clamp(1.0 - cfg.w_tot_drop, 1.0)
    t_kd = (cfg.t_kd_min + (cfg.t_kd_max - cfg.t_kd_min) * c_ale).clamp(
        cfg.t_kd_min, cfg.t_kd_max
    )
    return w_kd, w_tot, t_kd


def compute_aleatoric_kd_weights_np(
    jsd: np.ndarray,
    entropy: np.ndarray,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(w_kd, w_tot, t_kd)`` float32 NumPy arrays via the Torch math path."""
    w_kd, w_tot, t_kd = compute_aleatoric_kd_weights_torch(
        torch.from_numpy(np.asarray(jsd, dtype=np.float32)),
        torch.from_numpy(np.asarray(entropy, dtype=np.float32)),
        **kwargs,
    )
    return w_kd.numpy(), w_tot.numpy(), t_kd.numpy()


def apply_k4_mirror_sparse_indices_np(
    top_k_indices: np.ndarray, mirror_mode: int
) -> np.ndarray:
    """Return ``uint8`` sparse class IDs permuted by Klein-4 ``mirror_mode``."""
    m = _validate_mirror_mode(mirror_mode)
    idx = np.asarray(top_k_indices, dtype=np.uint8)
    if m == 0:
        return idx.copy()
    return constants.MIRROR_TABLES[m, idx.astype(np.int64)].astype(np.uint8)


def apply_k4_mirror_sparse_indices_torch(
    top_k_indices: torch.Tensor, mirror_mode: int | torch.Tensor
) -> torch.Tensor:
    """Permute sparse class IDs under Klein-4 symmetries in PyTorch.

    Args:
        top_k_indices: Integer tensor of class IDs in ``[0, 255]``.
        mirror_mode: Scalar mode ``0..3`` or broadcastable per-example tensor.

    Returns:
        Int64 mirrored class index tensor.
    """
    idx = top_k_indices.to(torch.long)
    tbl = _get_mirror_table_torch(idx.device)
    if isinstance(mirror_mode, int):
        m = _validate_mirror_mode(mirror_mode)
        return idx if m == 0 else tbl[m][idx]
    mb = mirror_mode.to(idx.device, torch.long).clamp(0, 3).unsqueeze(-1).expand_as(idx)
    return tbl[mb.reshape(-1), idx.reshape(-1)].reshape(idx.shape)


def pack_sparse_teacher_probs(
    probs: np.ndarray, *, top_k: int = PHASE3_DEFAULT_TOP_K
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``(..., C)`` probs into sorted ``(uint8 indices, float16 probs)``.

    Args:
        probs: Non-negative probability array ``(..., C)`` with ``C <= 256``.
        top_k: Number of top classes kept per step (default ``16``).

    Returns:
        Tuple ``(top_k_indices, top_k_probs)`` with dtypes ``(uint8, float16)``.

    Raises:
        ValueError: If ``probs`` or ``top_k`` is out of range.
    """
    arr = np.maximum(np.asarray(probs, dtype=np.float32), 0.0)
    if arr.ndim < 1 or not 1 <= arr.shape[-1] <= constants.N_ARROW_CLASSES:
        raise ValueError(f"Invalid probs shape {arr.shape}")
    k, c = int(top_k), int(arr.shape[-1])
    if not 1 <= k <= c:
        raise ValueError(f"top_k must be in [1, {c}], got {top_k}")
    if arr.ndim == 2 and c == constants.N_ARROW_CLASSES and k < c:
        idx_u8, probs_f16 = teacher_bundle_io.pack_chart_distribution(arr, top_k=k)
        assert idx_u8 is not None
        return idx_u8, probs_f16
    flat = arr.reshape(-1, c)
    if k == c:
        order = np.argsort(-flat, axis=-1)
    else:
        part = np.argpartition(-flat, kth=k - 1, axis=-1)[:, :k]
        p_vals = np.take_along_axis(flat, part, axis=-1)
        order = np.take_along_axis(part, np.argsort(-p_vals, axis=-1), axis=-1)
    out_shape = arr.shape[:-1] + (k,)
    vals = np.take_along_axis(flat, order, axis=-1)
    return order.astype(np.uint8).reshape(out_shape), vals.astype(np.float16).reshape(
        out_shape
    )


def unpack_sparse_teacher_probs_torch(
    top_k_indices: torch.Tensor,
    top_k_probs: torch.Tensor,
    *,
    n_classes: int = constants.N_ARROW_CLASSES,
    mirror_mode: int | torch.Tensor | None = None,
    fill_tail: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Unpack sparse teacher probs on CPU/CUDA/TPU without ``.item()``.

    Args:
        top_k_indices: Integer tensor ``(..., K)`` with rank in ``[1, 3]``.
        top_k_probs: Float tensor ``(..., K)`` matching ``top_k_indices``.
        n_classes: Vocabulary size (default ``256``).
        mirror_mode: Optional scalar or per-example Klein-4 mode tensor.
        fill_tail: Spread residual mass uniformly over unselected classes.
        eps: Numerical denominator floor.

    Returns:
        Dense float32 probability tensor ``(..., n_classes)``.

    Raises:
        ValueError: If shapes mismatch or rank exceeds 3.
    """
    if top_k_indices.shape != top_k_probs.shape or not 1 <= top_k_indices.ndim <= 3:
        raise ValueError(f"Invalid sparse shapes {tuple(top_k_indices.shape)}")
    idx = (
        apply_k4_mirror_sparse_indices_torch(top_k_indices, mirror_mode)
        if mirror_mode is not None
        else top_k_indices.to(torch.long)
    )
    vals = top_k_probs.float().clamp(min=0.0)
    rem, out_shape = n_classes - int(idx.shape[-1]), idx.shape[:-1] + (n_classes,)
    if fill_tail and rem > 0:
        tail = (1.0 - vals.sum(-1, keepdim=True)).clamp(min=0.0) / float(rem)
        dense = tail.expand(out_shape).clone()
    else:
        dense = vals.new_zeros(out_shape)
    dense = dense.scatter(-1, idx, vals)
    rsum = dense.sum(dim=-1, keepdim=True)
    return torch.where(rsum > 0.0, dense / rsum.clamp(min=eps), dense)


def unpack_sparse_teacher_probs(
    top_k_indices: np.ndarray,
    top_k_probs: np.ndarray,
    *,
    n_classes: int = constants.N_ARROW_CLASSES,
    mirror_mode: int = 0,
    fill_tail: bool = True,
) -> np.ndarray:
    """Return dense float32 NumPy probs unpacked from sparse ``(uint8, float16)``."""
    return unpack_sparse_teacher_probs_torch(
        torch.from_numpy(np.asarray(top_k_indices, dtype=np.int64)),
        torch.from_numpy(np.asarray(top_k_probs, dtype=np.float32)),
        n_classes=n_classes,
        mirror_mode=int(mirror_mode),
        fill_tail=fill_tail,
    ).numpy()


def aleatoric_kd_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    jsd: torch.Tensor | None = None,
    teacher_entropy: torch.Tensor | None = None,
    n_teachers: int = 8,
    jsd_scale: float | None = None,
    entropy_scale: float | None = None,
    config: AleatoricKdConfig | None = None,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    """Compute TPU/XLA-safe uncertainty-weighted KD + ``>= 50%`` GT anchor loss.

    Guarantees convex GT weight ``eff_w_gt >= config.gt_anchor_min`` (default
    ``0.50``) while remaining strictly monotonic in ``w_kd in [0.35, 0.80]``.

    Args:
        student_logits: Student logits ``(..., C)`` with rank in ``[2, 3]``.
        teacher_probs: Dense teacher probabilities ``(..., C)`` at ``T=1``.
        targets: Int64 GT targets matching ``student_logits.shape[:-1]``.
        jsd: Optional per-step teacher JSD matching ``targets``.
        teacher_entropy: Optional precomputed ``H(p_ens)`` matching ``targets``.
        n_teachers: Teacher count for default JSD normalization.
        jsd_scale: Optional positive JSD scale (e.g. ``jsd_p95``).
        entropy_scale: Optional positive entropy scale (e.g. ``entropy_p95``).
        config: Optional :class:`AleatoricKdConfig`.
        ignore_index: Target index excluded from the loss.

    Returns:
        Dict of scalar float32 tensors: ``loss``, ``gt_loss``, ``kl_loss``,
        ``mean_w_kd``, ``mean_w_gt``, ``mean_w_tot``, ``mean_t_kd``.

    Raises:
        ValueError: If tensor shapes mismatch or rank is outside ``[2, 3]``.
    """
    cfg = config or AleatoricKdConfig()
    if (
        not 2 <= student_logits.ndim <= 3
        or student_logits.shape != teacher_probs.shape
        or targets.shape != student_logits.shape[:-1]
    ):
        raise ValueError("Invalid student_logits, teacher_probs, or targets shapes")
    c = int(student_logits.shape[-1])
    flat_s = student_logits.float().reshape(-1, c)
    flat_p = teacher_probs.float().reshape(-1, c).clamp(min=0.0)
    flat_p = flat_p / flat_p.sum(dim=-1, keepdim=True).clamp(min=cfg.eps)
    flat_t = targets.to(torch.long).reshape(-1)
    valid = flat_t != ignore_index
    vf, denom = valid.float(), valid.float().sum().clamp(min=1.0)
    ent = (
        -(flat_p * flat_p.clamp(min=cfg.eps).log()).sum(-1)
        if teacher_entropy is None
        else teacher_entropy.float().reshape(-1)
    )
    jsd_f = ent.new_zeros(ent.shape) if jsd is None else jsd.float().reshape(-1)
    w_kd, w_tot, t_kd = compute_aleatoric_kd_weights_torch(
        jsd_f,
        ent,
        n_teachers=n_teachers,
        n_classes=c,
        jsd_scale=jsd_scale,
        entropy_scale=entropy_scale,
        config=cfg,
    )
    eff_w_kd = (1.0 - cfg.gt_anchor_min) * w_kd
    eff_w_gt = 1.0 - eff_w_kd
    lp_s = nn_func.log_softmax(flat_s, dim=-1)
    safe_t = torch.where(valid, flat_t, torch.zeros_like(flat_t))
    lp_tgt = lp_s.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    ce = (
        -lp_tgt
        if cfg.label_smoothing == 0.0
        else (1.0 - cfg.label_smoothing) * (-lp_tgt)
        - cfg.label_smoothing * lp_s.mean(-1)
    )
    gt_step = ce + cfg.polyloss_eps * (1.0 - lp_tgt.exp())
    t_col = t_kd.unsqueeze(-1)
    lp_t_soft = nn_func.log_softmax(flat_p.clamp(min=cfg.eps).log() / t_col, dim=-1)
    kl_step = (
        lp_t_soft.exp() * (lp_t_soft - nn_func.log_softmax(flat_s / t_col, dim=-1))
    ).sum(-1).clamp(min=0.0) * (t_kd * t_kd)
    tot = w_tot * (eff_w_gt * gt_step + eff_w_kd * kl_step)
    pairs = (
        ("loss", tot),
        ("gt_loss", gt_step),
        ("kl_loss", kl_step),
        ("mean_w_kd", w_kd),
        ("mean_w_gt", eff_w_gt),
        ("mean_w_tot", w_tot),
        ("mean_t_kd", t_kd),
    )
    return {k: (v * vf).sum() / denom for k, v in pairs}


def write_phase3_distill_bundle(
    output_path: str | pathlib.Path,
    entries: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    top_k: int = PHASE3_DEFAULT_TOP_K,
    n_classes: int = constants.N_ARROW_CLASSES,
    n_teachers: int = 1,
    jsd_p95: float = 1.0,
    entropy_p95: float = 1.0,
    temperature: float = 1.0,
    k4_tta: bool = False,
    meta_stacker_used: bool = False,
    source_manifests: collections.abc.Sequence[str] = (),
    weights: collections.abc.Sequence[float] = (),
) -> pathlib.Path:
    """Write a ``stepcovnet_phase3_distill_v1`` ``.npz`` bundle and return its path."""
    out_p = pathlib.Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": PHASE3_CACHE_FORMAT,
        "top_k": int(top_k),
        "n_classes": int(n_classes),
        "n_teachers": int(n_teachers),
        "jsd_p95": float(jsd_p95),
        "entropy_p95": float(entropy_p95),
        "temperature": float(temperature),
        "k4_tta": bool(k4_tta),
        "meta_stacker_used": bool(meta_stacker_used),
        "source_manifests": [str(m) for m in source_manifests],
        "weights": [float(w) for w in weights],
        "keys": [[sk, diff] for sk, diff, _, _, _, _ in entries],
    }
    arrays: dict[str, Any] = {"__meta__": np.array(json.dumps(meta))}
    for i, (_sk, _d, idx_a, pr_a, j_a, e_a) in enumerate(entries):
        arrays[f"idx_{i}"] = np.asarray(idx_a, np.uint8)
        arrays[f"prob_{i}"] = np.asarray(pr_a, np.float16)
        arrays[f"jsd_{i}"] = np.asarray(j_a, np.float16)
        arrays[f"ent_{i}"] = np.asarray(e_a, np.float16)
    np.savez_compressed(out_p, **arrays)
    return out_p


def load_phase3_distill_bundle(path: str | pathlib.Path) -> Phase3DistillBundle:
    """Return a loaded :class:`Phase3DistillBundle` from a compressed ``.npz``."""
    bp = pathlib.Path(path)
    if not bp.is_file():
        raise FileNotFoundError(f"Phase 3 distill bundle not found: {bp}")
    charts: dict[tuple[str, str], Phase3ChartDistillEntry] = {}
    with np.load(bp, allow_pickle=False) as arc:
        if "__meta__" not in arc:
            raise ValueError(f"Missing __meta__ in {bp}")
        meta = json.loads(str(arc["__meta__"].item()))
        if meta.get("format") != PHASE3_CACHE_FORMAT:
            raise ValueError(f"Unsupported format {meta.get('format')!r} in {bp}")
        for i, pair in enumerate(meta.get("keys", [])):
            if len(pair) != 2:
                raise ValueError(f"Malformed key entry {pair!r} in {bp}")
            probs_i = np.asarray(arc[f"prob_{i}"], dtype=np.float16)
            charts[(str(pair[0]), str(pair[1]).strip().lower())] = (
                Phase3ChartDistillEntry(
                    n_steps=int(probs_i.shape[0]),
                    top_k_indices=np.asarray(arc[f"idx_{i}"], dtype=np.uint8),
                    top_k_probs=probs_i,
                    jsd=np.asarray(arc[f"jsd_{i}"], dtype=np.float16),
                    entropy=np.asarray(arc[f"ent_{i}"], dtype=np.float16),
                )
            )
    return Phase3DistillBundle(
        charts=charts,
        top_k=int(meta.get("top_k", PHASE3_DEFAULT_TOP_K)),
        n_classes=int(meta.get("n_classes", constants.N_ARROW_CLASSES)),
        n_teachers=int(meta.get("n_teachers", 1)),
        jsd_p95=float(meta.get("jsd_p95", 1.0)),
        entropy_p95=float(meta.get("entropy_p95", 1.0)),
        temperature=float(meta.get("temperature", 1.0)),
        k4_tta=bool(meta.get("k4_tta", False)),
        meta_stacker_used=bool(meta.get("meta_stacker_used", False)),
        source_manifests=tuple(str(m) for m in meta.get("source_manifests", ())),
        weights=tuple(float(w) for w in meta.get("weights", ())),
    )
