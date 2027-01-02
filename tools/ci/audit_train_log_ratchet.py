"""Dynamic throughput ratchet and roofline headroom helpers for ``train.log``."""

from __future__ import annotations

import collections.abc
import pathlib
from typing import Any

GPU_ROOFLINE_FLOOR_S = 25.0
TPU_ROOFLINE_FLOOR_S = 45.0
GPU_UTIL_FLOOR_PCT = 85.0
GPU_UTIL_CEILING_PCT = 95.0
GPU_UTIL_STEP_PCT = 3.0
RATCHET_SPEEDUP_FACTOR = 0.85


def compute_ratchet_headroom(
    *,
    med_gpu_s: float,
    best_gpu_s: float | None = None,
    is_tpu: bool = False,
    gpu_util_pct: float | None = None,
    best_gpu_util_pct: float | None = None,
) -> dict[str, Any]:
    """Compute downward-ratchet targets and remaining hardware-ceiling headroom.

    Args:
        med_gpu_s: Current run median steady-state step/epoch seconds.
        best_gpu_s: Optional historical best seconds for the same device class.
        is_tpu: Whether the run executed on TPU/XLA rather than GPU.
        gpu_util_pct: Current run CUDA compute utilization percentage, if reported.
        best_gpu_util_pct: Optional historical best utilization percentage.

    Returns:
        Dictionary with ``roofline_floor_s``, ``ratchet_target_s``,
        ``ratchet_headroom_s``, ``util_target_pct``, ``util_gap_pct``, and
        ``ratchet_summary``.
    """
    floor_s = TPU_ROOFLINE_FLOOR_S if is_tpu else GPU_ROOFLINE_FLOOR_S
    candidates = [v for v in (med_gpu_s, best_gpu_s) if v is not None and v > 0.0]
    effective_best_s = min(candidates) if candidates else None
    ratchet_target_s = (
        round(max(floor_s, RATCHET_SPEEDUP_FACTOR * effective_best_s), 2)
        if effective_best_s is not None
        else None
    )
    ratchet_headroom_s = (
        round(max(0.0, float(med_gpu_s) - floor_s), 2) if med_gpu_s > 0.0 else None
    )

    util_candidates = [
        float(v) for v in (gpu_util_pct, best_gpu_util_pct) if v is not None
    ]
    best_util = max(util_candidates) if util_candidates else None
    util_target_pct = (
        round(
            min(
                GPU_UTIL_CEILING_PCT,
                max(GPU_UTIL_FLOOR_PCT, best_util + GPU_UTIL_STEP_PCT),
            ),
            1,
        )
        if best_util is not None
        else None
    )
    util_gap_pct = (
        round(max(0.0, GPU_UTIL_CEILING_PCT - float(gpu_util_pct)), 1)
        if gpu_util_pct is not None
        else None
    )

    parts: list[str] = []
    if ratchet_target_s is not None and ratchet_headroom_s is not None:
        parts.append(
            f"ratchet<={ratchet_target_s:.1f}s"
            f"(floor={floor_s:.0f}s,+{ratchet_headroom_s:.1f}s)"
        )
    if util_gap_pct is not None:
        parts.append(f"util_gap={util_gap_pct:.1f}%<{GPU_UTIL_CEILING_PCT:.0f}%")
    return {
        "roofline_floor_s": floor_s,
        "ratchet_target_s": ratchet_target_s,
        "ratchet_headroom_s": ratchet_headroom_s,
        "util_target_pct": util_target_pct,
        "util_gap_pct": util_gap_pct,
        "ratchet_summary": " ".join(parts) if parts else None,
    }


def compute_ms_per_sample(
    *,
    med_gpu_s: float,
    ms_per_step: float | None,
    samples_per_s: float | None,
    batch_size: int | None,
    steps_per_epoch: int | None,
) -> float | None:
    """Compute steady-state milliseconds per training sample when metrics allow.

    Args:
        med_gpu_s: Median steady-state GPU seconds per epoch.
        ms_per_step: Optional steady-state step duration in milliseconds.
        samples_per_s: Optional steady-state throughput in samples per second.
        batch_size: Optional training batch size from ``[perf-meta]``.
        steps_per_epoch: Optional steps per epoch from ``[perf-meta]``.

    Returns:
        Estimated milliseconds per sample, or ``None`` if metrics are insufficient.
    """
    if samples_per_s is not None and samples_per_s > 0.0:
        return 1000.0 / float(samples_per_s)
    if ms_per_step is not None and batch_size is not None and batch_size > 0:
        return float(ms_per_step) / float(batch_size)
    if (
        med_gpu_s > 0.0
        and batch_size is not None
        and batch_size > 0
        and steps_per_epoch is not None
        and steps_per_epoch > 0
    ):
        return 1000.0 * float(med_gpu_s) / float(batch_size * steps_per_epoch)
    return None


def find_ratchet_baseline_details(
    log_path: pathlib.Path,
    *,
    audit_fn: collections.abc.Callable[..., dict[str, Any]],
    meta_stage: str | None,
    meta_device: str | None,
    meta_gpu_name: str | None,
    cur_params: int | None,
    cur_med_gpu_s: float,
    cur_ms_per_sample: float | None,
    baseline_log_path: str | pathlib.Path | None,
    compare_dir: str | pathlib.Path | None,
    auto_ratchet: bool,
) -> tuple[str | None, float | None, float | None, float | None]:
    """Compare a run against an explicit baseline or fastest comparable sibling.

    Args:
        log_path: Current audited ``train.log`` path.
        audit_fn: Single-log audit function accepting ``(path, auto_ratchet=False)``.
        meta_stage: Parsed ``[perf-meta]`` stage label.
        meta_device: Parsed ``[perf-meta]`` device type.
        meta_gpu_name: Parsed ``[perf-meta]`` GPU device name.
        cur_params: Parsed parameter count of the current model.
        cur_med_gpu_s: Median steady-state GPU seconds for the current log.
        cur_ms_per_sample: Current milliseconds per training sample, if known.
        baseline_log_path: Optional explicit baseline ``train.log`` path.
        compare_dir: Optional directory containing sibling ``<run>/train.log`` dirs.
        auto_ratchet: Whether to scan comparable siblings when no baseline is given.

    Returns:
        ``(best_run_name, best_metric_val, cur_over_best_ratio, best_gpu_s)`` tuple.
    """
    resolved_cur = log_path.resolve()
    if baseline_log_path is not None:
        base_p = pathlib.Path(baseline_log_path)
        if not base_p.is_file() or base_p.resolve() == resolved_cur:
            return None, None, None, None
        base_rep = audit_fn(base_p, auto_ratchet=False)
        base_name = base_p.parent.name or base_p.name
        base_gpu = float(base_rep.get("median_steady_gpu_s", 0.0))
        base_gpu_opt = (
            base_gpu
            if int(base_rep.get("steady_epochs", 0)) > 0 and base_gpu > 0.0
            else None
        )
        base_ms = base_rep.get("ms_per_sample")
        if (
            cur_ms_per_sample is not None
            and isinstance(base_ms, (int, float))
            and float(base_ms) > 0.0
        ):
            ratio = float(cur_ms_per_sample) / float(base_ms)
            return base_name, float(base_ms), ratio, base_gpu_opt
        if base_gpu_opt is not None and cur_med_gpu_s > 0.0:
            ratio = float(cur_med_gpu_s) / base_gpu_opt
            return base_name, base_gpu_opt, ratio, base_gpu_opt
        return None, None, None, None

    if (
        not auto_ratchet
        or not meta_stage
        or not meta_device
        or not meta_gpu_name
        or cur_ms_per_sample is None
        or cur_med_gpu_s < 2.0
    ):
        return None, None, None, None

    scan_root = (
        pathlib.Path(compare_dir) if compare_dir is not None else log_path.parent.parent
    )
    sib_logs = sorted(scan_root.glob("*/train.log")) if scan_root.is_dir() else []
    if not sib_logs and compare_dir is None:
        # Live Colab logs live directly under logs/<run>_colab.log (parent.parent =
        # repo root), so fall back to experiments/colab/*/train.log for Epoch 2-3
        # sibling ratcheting before the run finishes and pulls.
        colab_root = resolved_cur.parent.parent / "experiments" / "colab"
        if colab_root.is_dir():
            sib_logs = sorted(colab_root.glob("*/train.log"))
    if not sib_logs:
        return None, None, None, None

    best_name: str | None = None
    best_ms: float | None = None
    best_gpu_s: float | None = None
    for sib_log in sib_logs:
        try:
            if sib_log.resolve() == resolved_cur or not sib_log.is_file():
                continue
            sib_rep = audit_fn(sib_log, auto_ratchet=False)
        except OSError:
            continue
        if (
            sib_rep.get("stage") != meta_stage
            or sib_rep.get("device") != meta_device
            or sib_rep.get("gpu_name") != meta_gpu_name
        ):
            continue
        if int(sib_rep.get("steady_epochs", 0)) < 1:
            continue
        sib_gpu = float(sib_rep.get("median_steady_gpu_s", 0.0))
        if sib_gpu < 2.0:
            continue
        sib_ms = sib_rep.get("ms_per_sample")
        if not isinstance(sib_ms, (int, float)) or float(sib_ms) <= 0.0:
            continue
        sib_params = sib_rep.get("params")
        if (
            cur_params is not None
            and cur_params > 0
            and isinstance(sib_params, int)
            and sib_params > 0
            and not (0.5 * cur_params <= sib_params <= 2.0 * cur_params)
        ):
            continue
        sib_ms_f = float(sib_ms)
        if best_gpu_s is None or sib_gpu < best_gpu_s:
            best_gpu_s = sib_gpu
        if best_ms is None or sib_ms_f < best_ms:
            best_ms = sib_ms_f
            best_name = sib_log.parent.name or sib_log.name

    if best_name is None or best_ms is None or best_ms <= 0.0:
        return None, None, None, None
    return best_name, best_ms, float(cur_ms_per_sample) / best_ms, best_gpu_s
