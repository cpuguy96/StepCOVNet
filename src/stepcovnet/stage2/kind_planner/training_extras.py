"""Stage-2A balanced corpus sampling, hold-duration targets, and offline soft-KD."""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch.nn import functional as fn

from stepcovnet.core import hold_duration
from stepcovnet.stage2.kind_planner import aug as kpa


def extract_source_name(audio_path: str, fallback_suite: str = "") -> str:
    """Derive corpus ``source_name`` from ``.../data/<corpus>/...`` audio paths."""
    parts = [p for p in str(audio_path).replace("\\", "/").split("/") if p]
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx] == "data":
            return parts[idx + 1]
    return str(fallback_suite)


def validate_source_max_weight_frac(
    caps: Mapping[str, Any] | None,
) -> dict[str, float]:
    """Validate Stage-2A ``source_max_weight_frac`` mapping matching Stage-1 rules."""
    if not caps:
        return {}
    if not isinstance(caps, Mapping):
        raise ValueError(
            "source_max_weight_frac must be a mapping of source name to "
            "fraction in (0.0, 1.0]"
        )
    norm_caps: dict[str, float] = {}
    for raw_k, raw_v in caps.items():
        key = str(raw_k).strip()
        if not key:
            raise ValueError("source_max_weight_frac keys must be non-empty strings")
        if isinstance(raw_v, bool):
            raise ValueError(
                f"source_max_weight_frac[{key!r}] must be a float in (0.0, 1.0], "
                f"got {raw_v!r}"
            )
        val = float(raw_v)
        if not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError(
                f"source_max_weight_frac[{key!r}] must be finite and in (0.0, 1.0], "
                f"got {raw_v!r}"
            )
        norm_caps[key] = val
    return norm_caps


def parse_source_max_weight_frac_arg(
    raw: str | Mapping[str, Any] | None,
) -> dict[str, float]:
    """Parse CLI JSON string or config dict into validated ``source_max_weight_frac``."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, Mapping):
        return validate_source_max_weight_frac(raw)
    parsed = json.loads(str(raw))
    if not isinstance(parsed, Mapping):
        raise ValueError(
            "source_max_weight_frac JSON must decode to an object mapping "
            "source name to fraction"
        )
    return validate_source_max_weight_frac(parsed)


def compute_source_max_weight_caps(
    charts: Sequence[Any],
    source_max_weight_frac: Mapping[str, float],
    base_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Cap per-corpus total sampling weight fractions via exact water-filling.

    Matches Stage-1 ``apply_source_max_weight_caps`` semantics: preserves relative
    within-corpus weights, preserves proportional ratios across uncapped corpora,
    and guarantees each named corpus ``s`` contributes at most
    ``source_max_weight_frac[s]`` of total sampling weight.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if base_weights is None:
        weights = np.ones((len(charts),), dtype=np.float64)
    else:
        weights = np.asarray(base_weights, dtype=np.float64).copy()
        if weights.ndim != 1 or len(weights) != len(charts):
            raise ValueError(
                f"base_weights must be 1D with length {len(charts)}, "
                f"got shape {weights.shape}"
            )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("base_weights must be finite and non-negative")
    total_orig = float(weights.sum())
    if total_orig <= 0.0:
        raise ValueError("base_weights must have positive sum")
    norm_caps = validate_source_max_weight_frac(source_max_weight_frac)
    if not norm_caps:
        return weights

    group_indices: dict[str, list[int]] = {}
    for idx, meta in enumerate(charts):
        explicit = str(getattr(meta, "source_name", "") or "").strip()
        src = explicit or extract_source_name(
            str(getattr(meta, "audio_path", "")),
            str(getattr(meta, "suite", "")),
        )
        group_indices.setdefault(src, []).append(idx)

    group_w: dict[str, float] = {
        src: float(weights[idxs].sum()) for src, idxs in group_indices.items()
    }
    present_groups = [src for src, w in group_w.items() if w > 0.0]
    if all(src in norm_caps for src in present_groups):
        cap_sum = sum(norm_caps[src] for src in present_groups)
        if cap_sum + 1e-12 < 1.0:
            raise ValueError(
                "Infeasible source_max_weight_frac: sum of caps over active "
                f"corpora is {cap_sum:.4f} < 1.0"
            )

    frozen: dict[str, float] = {}
    for _ in range(len(norm_caps)):
        free_mass = max(0.0, 1.0 - sum(frozen.values()))
        free_groups = [src for src in present_groups if src not in frozen]
        free_total = sum(group_w[src] for src in free_groups)
        newly_frozen = [
            src
            for src in free_groups
            if src in norm_caps
            and (free_mass * group_w[src] / free_total) > norm_caps[src] + 1e-12
        ]
        if not newly_frozen:
            break
        for src in newly_frozen:
            frozen[src] = norm_caps[src]

    free_mass = max(0.0, 1.0 - sum(frozen.values()))
    free_groups = [src for src in present_groups if src not in frozen]
    free_total = sum(group_w[src] for src in free_groups)

    out = weights.copy()
    for src in present_groups:
        target_frac = (
            frozen[src] if src in frozen else (free_mass * group_w[src] / free_total)
        )
        scale = (target_frac * total_orig) / group_w[src]
        idxs = group_indices[src]
        out[idxs] = weights[idxs] * scale
    return out


def sample_weighted_chart_indices(
    weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``len(weights)`` chart indices with replacement proportional to ``weights``."""
    w = np.asarray(weights, dtype=np.float64)
    probs = w / float(w.sum())
    return rng.choice(len(w), size=len(w), replace=True, p=probs)


def compute_hold_dur_targets_from_kind_and_rhythm(
    kind: np.ndarray,
    rhythm: np.ndarray,
    hold_active: np.ndarray | None = None,
) -> np.ndarray:
    """Infer per-step hold-duration buckets ``0..7`` from ``kind`` and ``rhythm``.

    When ``hold_active`` is supplied (standard Stage-2A pool ``hold_active_after``),
    unambiguous single holds are paired 1:1 and any overlapping/chained hold span
    is marked ``-100`` and cleanly reset at the next hold-free boundary
    (``hold_active <= 0.5``) so shared-end or chained holds (``3200``/``3300``)
    can never desynchronize downstream hold durations. Non-hold-start and
    ambiguous/dangling steps receive ``-100``.
    """
    k_arr = np.asarray(kind, dtype=np.int64).reshape(-1)
    n = int(k_arr.shape[0])
    targets = np.full((n,), -100, dtype=np.int64)
    if n == 0:
        return targets

    h_arr: np.ndarray | None = None
    if hold_active is not None:
        h_arr = np.asarray(hold_active, dtype=np.float32).reshape(-1)
        if h_arr.shape[0] != n:
            raise ValueError(
                f"hold_active length {h_arr.shape[0]} does not match kind length {n}"
            )

    dt_next_b = (
        np.maximum(
            np.expm1(
                np.asarray(rhythm[:, kpa.COL_LOG_DT_NEXT_B], dtype=np.float64)
                * kpa.DT_LOG_DIV
            ),
            0.0,
        )
        / kpa.DT_BEAT_LOG_SCALE
    )
    beats = np.empty((n,), dtype=np.float64)
    beats[0] = 0.0
    if n > 1:
        np.cumsum(dt_next_b[:-1], out=beats[1:])

    open_starts: collections.deque[int] = collections.deque()
    if h_arr is None:
        for t_idx in range(n):
            kv = int(k_arr[t_idx])
            if kv == 2:
                open_starts.append(t_idx)
            elif kv == 3 and open_starts:
                st_idx = open_starts.popleft()
                dur = max(0.0, float(beats[t_idx] - beats[st_idx]))
                targets[st_idx] = hold_duration.encode_hold_duration_bucket(dur)
        return targets

    ambiguous = False
    for t_idx in range(n):
        kv = int(k_arr[t_idx])
        ha = float(h_arr[t_idx]) > 0.5
        if kv == 2:
            open_starts.append(t_idx)
            if len(open_starts) > 1:
                ambiguous = True
        elif kv == 3 and len(open_starts) == 1 and not ambiguous:
            st_idx = open_starts.popleft()
            dur = max(0.0, float(beats[t_idx] - beats[st_idx]))
            targets[st_idx] = hold_duration.encode_hold_duration_bucket(dur)
        if not ha:
            open_starts.clear()
            ambiguous = False
    return targets


@dataclasses.dataclass(frozen=True)
class TeacherKDTargets:
    """Loaded offline Stage-2A soft-KD teacher targets aligned to a chart pool."""

    values: np.ndarray
    valid_mask: np.ndarray
    is_logits: bool


def validate_kd_params(
    *,
    kd_teacher_probs_path: str,
    kd_loss_weight: float,
    kd_temperature: float,
) -> None:
    """Validate offline soft-KD hyperparameters."""
    w = float(kd_loss_weight)
    t = float(kd_temperature)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(
            f"kd_loss_weight must be finite and >= 0.0, got {kd_loss_weight!r}"
        )
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(
            f"kd_temperature must be finite and > 0.0, got {kd_temperature!r}"
        )
    if w > 0.0 and not str(kd_teacher_probs_path).strip():
        raise ValueError("kd_teacher_probs_path is required when kd_loss_weight > 0.0")


def chart_pool_key(chart: Any) -> str:
    """Build a canonical chart identity key ``audio_path|difficulty|length``."""
    return (
        f"{getattr(chart, 'audio_path', '')}|"
        f"{getattr(chart, 'difficulty', '')}|"
        f"{int(getattr(chart, 'length', 0))}"
    )


def _align_kd_to_pool(
    vals: np.ndarray,
    vm: np.ndarray,
    payload: Mapping[str, Any],
    pool_charts: Sequence[Any],
    resolved: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and optionally reorder KD teacher rows to match ``pool_charts``."""
    n_pool = len(pool_charts)
    pool_offsets = [int(c.offset) for c in pool_charts]
    pool_lengths = [int(c.length) for c in pool_charts]

    if "n_charts" in payload:
        kd_n = int(np.asarray(payload["n_charts"]).reshape(-1)[0])
        if kd_n != n_pool:
            raise ValueError(
                f"KD teacher n_charts={kd_n} does not match pool n_charts={n_pool} "
                f"in {resolved}"
            )

    if "chart_keys" in payload:
        kd_keys = [
            str(k) for k in np.asarray(payload["chart_keys"]).reshape(-1).tolist()
        ]
        pool_keys = [chart_pool_key(c) for c in pool_charts]
        if len(kd_keys) != n_pool:
            raise ValueError(
                f"KD teacher chart_keys length {len(kd_keys)} != pool {n_pool} "
                f"in {resolved}"
            )
        if kd_keys != pool_keys:
            if "offsets" not in payload or "lengths" not in payload:
                raise ValueError(
                    f"KD teacher chart_keys in {resolved} differ from pool order "
                    "and lack offsets/lengths for safe realignment"
                )
            kd_offs = [
                int(x) for x in np.asarray(payload["offsets"]).reshape(-1).tolist()
            ]
            kd_lens = [
                int(x) for x in np.asarray(payload["lengths"]).reshape(-1).tolist()
            ]
            if len(kd_offs) != n_pool or len(kd_lens) != n_pool:
                raise ValueError(
                    f"KD teacher offsets/lengths count does not match chart_keys "
                    f"({n_pool}) in {resolved}"
                )
            key_to_span: dict[str, tuple[int, int]] = {}
            for k_str, off, ln in zip(kd_keys, kd_offs, kd_lens, strict=True):
                if k_str in key_to_span:
                    raise ValueError(
                        f"Duplicate KD teacher chart_key {k_str!r} in {resolved}"
                    )
                key_to_span[k_str] = (off, ln)
            re_vals = np.zeros_like(vals)
            re_vm = np.zeros_like(vm)
            for c, pk in zip(pool_charts, pool_keys, strict=True):
                if pk not in key_to_span:
                    raise ValueError(
                        f"Pool chart_key {pk!r} missing from KD teacher {resolved}"
                    )
                s_kd, ln_kd = key_to_span[pk]
                if ln_kd != int(c.length):
                    raise ValueError(
                        f"KD teacher length {ln_kd} != pool length {int(c.length)} "
                        f"for {pk!r} in {resolved}"
                    )
                s_p = int(c.offset)
                re_vals[s_p : s_p + ln_kd] = vals[s_kd : s_kd + ln_kd]
                re_vm[s_p : s_p + ln_kd] = vm[s_kd : s_kd + ln_kd]
            return re_vals, re_vm

    if "lengths" in payload:
        kd_lens = [int(x) for x in np.asarray(payload["lengths"]).reshape(-1).tolist()]
        if kd_lens != pool_lengths:
            raise ValueError(
                f"KD teacher chart lengths do not match pool in {resolved}"
            )
    if "offsets" in payload:
        kd_offs = [int(x) for x in np.asarray(payload["offsets"]).reshape(-1).tolist()]
        if kd_offs != pool_offsets:
            raise ValueError(
                f"KD teacher chart offsets do not match pool in {resolved}"
            )
    return vals, vm


def load_kd_teacher_targets(
    path: str | pathlib.Path,
    *,
    expected_steps: int,
    n_classes: int = 4,
    pool_charts: Sequence[Any] | None = None,
) -> TeacherKDTargets:
    """Load pool-aligned offline teacher probabilities or logits from ``.npz`` or ``.pt``."""
    resolved = pathlib.Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"KD teacher file not found: {resolved}")

    suffix = resolved.suffix.lower()
    if suffix == ".npz":
        with np.load(resolved, allow_pickle=False) as zf:
            payload: dict[str, Any] = {k: zf[k] for k in zf.files}
    elif suffix in (".pt", ".pth"):
        raw = torch.load(resolved, map_location="cpu", weights_only=True)
        if not isinstance(raw, Mapping):
            raise ValueError(f"KD .pt file must hold a dict, got {type(raw).__name__}")
        payload = {
            str(k): (
                v.detach().cpu().numpy()
                if isinstance(v, torch.Tensor)
                else np.asarray(v)
            )
            for k, v in raw.items()
        }
    else:
        raise ValueError(
            f"Unsupported KD teacher format {suffix!r}; expected .npz, .pt, or .pth"
        )

    if "probs" in payload:
        vals = np.asarray(payload["probs"], dtype=np.float32)
        is_logits = False
    elif "logits" in payload:
        vals = np.asarray(payload["logits"], dtype=np.float32)
        is_logits = True
    else:
        raise ValueError(
            f"KD teacher file {resolved} must contain key 'probs' or 'logits'"
        )

    if vals.shape != (int(expected_steps), int(n_classes)):
        raise ValueError(
            f"KD teacher array shape {vals.shape} does not match expected "
            f"({int(expected_steps)}, {int(n_classes)})"
        )
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"KD teacher array in {resolved} contains non-finite values")

    if "valid_mask" in payload:
        vm = np.asarray(payload["valid_mask"], dtype=np.bool_)
        if vm.shape != (int(expected_steps),):
            raise ValueError(
                f"KD valid_mask shape {vm.shape} does not match ({int(expected_steps)},)"
            )
    else:
        vm = np.ones((int(expected_steps),), dtype=np.bool_)

    if pool_charts is not None:
        vals, vm = _align_kd_to_pool(vals, vm, payload, pool_charts, resolved)

    if not is_logits:
        if np.any(vals < 0.0):
            raise ValueError(f"KD teacher probs in {resolved} must be non-negative")
        row_sums = vals.sum(axis=1, keepdims=True)
        bad_rows = (row_sums[:, 0] <= 0.0) & vm
        if np.any(bad_rows):
            raise ValueError(
                f"KD teacher probs in {resolved} contain zero-sum valid rows"
            )
        safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
        vals = vals / safe_sums

    return TeacherKDTargets(values=vals, valid_mask=vm, is_logits=is_logits)


def compute_kd_kl_loss(
    student_logits: torch.Tensor,
    teacher_targets: torch.Tensor,
    kd_mask: torch.Tensor,
    *,
    temperature: float,
    teacher_is_logits: bool,
    denom: float,
) -> torch.Tensor:
    """Compute masked temperature-scaled Hinton KL loss ``T^2 * KL(p_T || q_T)``."""
    temp = float(temperature)
    s_log_p = fn.log_softmax(student_logits.float() / temp, dim=-1)
    t_f = teacher_targets.float()
    if teacher_is_logits:
        t_p = fn.softmax(t_f / temp, dim=-1)
    elif abs(temp - 1.0) > 1e-6:
        t_p = fn.softmax(t_f.clamp_min(1e-8).log() / temp, dim=-1)
    else:
        t_p = t_f.clamp_min(1e-8)
        t_p = t_p / t_p.sum(dim=-1, keepdim=True)
    kl_tok = fn.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1)
    m_f = kd_mask.to(dtype=kl_tok.dtype)
    return (kl_tok * m_f).sum() * (temp * temp) / max(float(denom), 1.0)


__all__ = [
    "TeacherKDTargets",
    "chart_pool_key",
    "compute_hold_dur_targets_from_kind_and_rhythm",
    "compute_kd_kl_loss",
    "compute_source_max_weight_caps",
    "extract_source_name",
    "load_kd_teacher_targets",
    "parse_source_max_weight_frac_arg",
    "sample_weighted_chart_indices",
    "validate_kd_params",
    "validate_source_max_weight_frac",
]
