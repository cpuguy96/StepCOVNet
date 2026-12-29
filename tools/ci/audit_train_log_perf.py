#!/usr/bin/env python3
"""Audit StepCOVNet ``train.log`` files for silent performance regressions.

Scans a training log for ``torch._dynamo`` ``recompile_limit`` hits, eager
fallbacks, steady-state epochs where validation time exceeds GPU train time
(``val > gpu``), or CPU data-loader stalls (``data > 0.15 * epoch_total``).

Usage:
    python scripts/audit_train_log_perf.py path/to/train.log
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
from typing import Any

_EPOCH_TIMING_RE = re.compile(
    r"\[ep\s+(\d+)/(\d+)\].*?"
    r"\(([\d.]+)s\s+data=([\d.]+)s\s+gpu=([\d.]+)s\s+val=([\d.]+)s\)"
)
_RECOMPILE_RE = re.compile(r"recompile_limit", re.IGNORECASE)
_EAGER_FALLBACK_RE = re.compile(r"falling back to eager", re.IGNORECASE)
_PERF_WARNING_RE = re.compile(r"\[PERF WARNING\]", re.IGNORECASE)
_PERF_META_RE = re.compile(r"^\[perf-meta\]\s+(.*)$", re.MULTILINE)
_PERF_STEADY_RE = re.compile(r"^\[perf-steady\]\s+(.*)$", re.MULTILINE)
_AUX_EVENT_RE = re.compile(
    r"(?:^|\r)[ \t]*\[selection_aux\][ \t]+(?:"
    r"cache[ \t]+MISS[ \t]+\((?:[^)\r\n]*,[ \t]*)?(?P<miss_s>\d+(?:\.\d+)?)s\)"
    r"|warmed[ \t]+(?P<done>\d+)/(?P<total>\d+)[ \t]+songs[ \t]+\((?P<elap_s>\d+(?:\.\d+)?)s\)"
    r")",
    re.MULTILINE,
)

GPU_ROOFLINE_FLOOR_S = 25.0
TPU_ROOFLINE_FLOOR_S = 45.0
GPU_UTIL_FLOOR_PCT = 85.0
GPU_UTIL_CEILING_PCT = 95.0
GPU_UTIL_STEP_PCT = 3.0
RATCHET_SPEEDUP_FACTOR = 0.85

OVERTRAIN_LIVE_PATIENCE_EPOCHS = 5
OVERTRAIN_LIVE_REL_DELTA = 0.03
OVERTRAIN_LIVE_ABS_DELTA = 0.01
OVERTRAIN_POST_MIN_EPOCHS = 8
OVERTRAIN_POST_TAIL_FRAC = 0.35
OVERTRAIN_POST_REL_DELTA = 0.02
OVERTRAIN_POST_ABS_DELTA = 0.008

_VAL_EPOCH_LINE_RE = re.compile(
    r"(?:\[ep\s+(\d+)/(\d+)\]|^\s*epoch\s+(\d+)/(\d+):)([^\n]*)",
    re.MULTILINE,
)
_VAL_METRIC_RE = re.compile(
    r"\b(ema_val_loss|val_loss|val_nll|OOF NLL)=([0-9]+(?:\.[0-9]+)?)"
)
_PRIMARY_METRIC_RE = re.compile(
    r"\b(ema_acc|val_slot_f1|kind|KindAcc)=([0-9]+(?:\.[0-9]+)?)"
)
_OVERTRAIN_COMPLETE_RE = re.compile(
    r"Remote training completed with exit code 0\.|"
    r"Saved locally:|"
    r"\[stage2a DONE\]|"
    r"Saved meta-stacker checkpoint to"
)
_VAL_METRIC_PRIORITY: tuple[str, ...] = ("val_loss", "val_nll", "OOF NLL")
_PRIMARY_METRIC_PRIORITY: tuple[str, ...] = (
    "ema_acc",
    "val_slot_f1",
    "kind",
    "KindAcc",
)


def _no_overtrain_result() -> dict[str, Any]:
    return {
        "detected": False,
        "mode": None,
        "metric": None,
        "best_epoch": None,
        "best_val": None,
        "latest_epoch": None,
        "latest_val": None,
        "total_epochs": None,
        "ep_gap": 0,
        "consec_rising": 0,
        "tail_frac": 0.0,
        "rel_delta": 0.0,
        "abs_delta": 0.0,
        "reason": None,
        "message": None,
    }


def detect_overtrain_in_text(
    text: str,
    *,
    include_post_run: bool | None = None,
) -> dict[str, Any]:
    """Detect live validation divergence or post-run overtraining tail waste.

    Parses epoch-by-epoch validation lines across Stage-1, Stage-2A, Stage-2B,
    and MetaStacker logs. When multiple runs are concatenated in one log file
    (epoch counter resets), evaluates the latest run segment. Prefers
    ``ema_val_loss`` whenever present in the segment so healthy EMA runs are
    not flagged on raw-weight oscillation.

    Args:
        text: Raw training log text (full file or live accumulated text).
        include_post_run: Override completion check for post-run tail waste.
            When ``None`` (default), auto-detects completion from reaching the
            planned final epoch or standard completion markers.

    Returns:
        Structured dict with ``detected``, ``mode`` (``"live"``,
        ``"post_run"``, or ``None``), metric details, ``reason``, and an
        actionable ``message`` prefixed with ``"[OVERTRAIN-WARN]"`` when
        triggered.
    """
    segments: list[
        tuple[int, list[tuple[int, int, dict[str, float], dict[str, float]]]]
    ] = []
    cur: list[tuple[int, int, dict[str, float], dict[str, float]]] = []
    cur_start = 0
    prev_ep: int | None = None
    for match in _VAL_EPOCH_LINE_RE.finditer(text):
        ep_num = int(match.group(1) or match.group(3))
        total_ep = int(match.group(2) or match.group(4))
        tail = match.group(5)
        vals = {k: float(v) for k, v in _VAL_METRIC_RE.findall(tail)}
        if not vals:
            continue
        prim = {k: float(v) for k, v in _PRIMARY_METRIC_RE.findall(tail)}
        if prev_ep is not None and ep_num <= prev_ep:
            segments.append((cur_start, cur))
            cur = []
            cur_start = match.start()
        elif not cur:
            cur_start = match.start()
        prev_ep = ep_num
        cur.append((ep_num, total_ep, vals, prim))
    if cur:
        segments.append((cur_start, cur))
    if not segments:
        return _no_overtrain_result()

    seg_start, seg = segments[-1]
    has_ema = any("ema_val_loss" in vals for _, _, vals, _ in seg)
    points: list[tuple[int, int, float, str]] = []
    if has_ema:
        points = [
            (ep_num, total_ep, vals["ema_val_loss"], "ema_val_loss")
            for ep_num, total_ep, vals, _ in seg
            if "ema_val_loss" in vals
        ]
    else:
        for ep_num, total_ep, vals, _ in seg:
            key = next(k for k in _VAL_METRIC_PRIORITY if k in vals)
            points.append((ep_num, total_ep, vals[key], key))

    primary_points: list[tuple[int, float]] = []
    for p_key in _PRIMARY_METRIC_PRIORITY:
        matched = [(ep_num, prim[p_key]) for ep_num, _, _, prim in seg if p_key in prim]
        if matched:
            primary_points = matched
            break

    best_ep, _best_tot, best_val, metric_name = min(points, key=lambda p: p[2])
    last_ep, last_tot, last_val, _ = points[-1]
    ep_gap = last_ep - best_ep
    consec_rising = 0
    for idx in range(len(points) - 1, 0, -1):
        if points[idx][2] > points[idx - 1][2] and points[idx - 1][0] >= best_ep:
            consec_rising += 1
        else:
            break
    live_window_start_ep = (
        points[len(points) - 1 - min(consec_rising, OVERTRAIN_LIVE_PATIENCE_EPOCHS)][0]
        if consec_rising > 0
        else last_ep
    )
    prim_improved_live = False
    prim_peaked_in_tail = False
    if primary_points:
        best_prim_ep, _best_prim_val = max(primary_points, key=lambda p: p[1])
        prim_improved_live = consec_rising > 0 and best_prim_ep > live_window_start_ep
        prim_peaked_in_tail = last_tot > 0 and best_prim_ep > last_tot * (
            1.0 - OVERTRAIN_POST_TAIL_FRAC
        )
    abs_delta = last_val - best_val
    rel_delta = abs_delta / max(best_val, 1e-12)
    tail_frac = ep_gap / max(last_tot, 1)

    if include_post_run is None:
        is_complete = (last_tot > 0 and last_ep >= last_tot) or bool(
            _OVERTRAIN_COMPLETE_RE.search(text[seg_start:])
        )
    else:
        is_complete = bool(include_post_run)

    live_hit = (
        consec_rising >= OVERTRAIN_LIVE_PATIENCE_EPOCHS
        and rel_delta >= OVERTRAIN_LIVE_REL_DELTA
        and abs_delta >= OVERTRAIN_LIVE_ABS_DELTA
        and not prim_improved_live
    )
    post_hit = (
        is_complete
        and last_ep >= OVERTRAIN_POST_MIN_EPOCHS
        and tail_frac > OVERTRAIN_POST_TAIL_FRAC
        and last_val > best_val * (1.0 + OVERTRAIN_POST_REL_DELTA)
        and abs_delta >= OVERTRAIN_POST_ABS_DELTA
        and not prim_peaked_in_tail
    )
    if not live_hit and not post_hit:
        return {
            **_no_overtrain_result(),
            "metric": metric_name,
            "best_epoch": best_ep,
            "best_val": best_val,
            "latest_epoch": last_ep,
            "latest_val": last_val,
            "total_epochs": last_tot,
            "ep_gap": ep_gap,
            "consec_rising": consec_rising,
            "tail_frac": tail_frac,
            "rel_delta": rel_delta,
            "abs_delta": abs_delta,
        }

    if post_hit:
        mode = "post_run"
        reason = (
            f"overtrain_tail({metric_name} best@{best_ep}/{last_tot} "
            f"{best_val:.4f}->{last_val:.4f} +{rel_delta * 100.0:.1f}% "
            f"tail={tail_frac * 100.0:.0f}%)"
        )
        message = (
            f"[OVERTRAIN-WARN] post-run overtraining tail: {metric_name} peaked at "
            f"ep {best_ep}/{last_tot} ({best_val:.4f}) and ended at {last_val:.4f} "
            f"(+{rel_delta * 100.0:.1f}%, +{abs_delta:.4f}, "
            f"tail={tail_frac * 100.0:.0f}% wasted)."
        )
    else:
        mode = "live"
        reason = (
            f"overtrain_tail(live:{metric_name} best@{best_ep}/{last_tot} "
            f"{best_val:.4f}->{last_val:.4f} +{rel_delta * 100.0:.1f}% "
            f"rising={consec_rising}ep)"
        )
        message = (
            f"[OVERTRAIN-WARN] live divergence: {metric_name} peaked at "
            f"ep {best_ep}/{last_tot} ({best_val:.4f}) and rose strictly to "
            f"{last_val:.4f} (+{rel_delta * 100.0:.1f}%, +{abs_delta:.4f}) over "
            f"{consec_rising} consecutive rising epochs — abort or enable "
            "--early_stopping_patience."
        )
    return {
        "detected": True,
        "mode": mode,
        "metric": metric_name,
        "best_epoch": best_ep,
        "best_val": best_val,
        "latest_epoch": last_ep,
        "latest_val": last_val,
        "total_epochs": last_tot,
        "ep_gap": ep_gap,
        "consec_rising": consec_rising,
        "tail_frac": tail_frac,
        "rel_delta": rel_delta,
        "abs_delta": abs_delta,
        "reason": reason,
        "message": message,
    }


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


def _parse_kv_tokens(blob: str) -> dict[str, str]:
    """Parse space-separated ``key=value`` tokens from a perf telemetry line."""
    parsed: dict[str, str] = {}
    for token in blob.split():
        key, sep, val = token.partition("=")
        if sep and key:
            parsed[key.strip()] = val.strip()
    return parsed


def _parse_optional_float(raw: str | None) -> float | None:
    """Parse a float value or return ``None`` for missing/``na`` strings."""
    if raw is None or raw.lower() == "na":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_optional_int(raw: str | None) -> int | None:
    """Parse an integer value or return ``None`` for missing/``na`` strings."""
    if raw is None or raw.lower() == "na":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _compute_ms_per_sample(
    *,
    med_gpu_s: float,
    ms_per_step: float | None,
    samples_per_s: float | None,
    batch_size: int | None,
    steps_per_epoch: int | None,
) -> float | None:
    """Compute steady-state milliseconds per training sample when metrics allow."""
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


def _find_ratchet_baseline_details(
    log_path: pathlib.Path,
    *,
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
        base_rep = audit_train_log_perf(base_p, auto_ratchet=False)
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
            sib_rep = audit_train_log_perf(sib_log, auto_ratchet=False)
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


def audit_train_log_perf(
    log_path: str | pathlib.Path,
    *,
    data_ratio_threshold: float = 0.15,
    ep1_val_threshold_s: float = 180.0,
    ep1_gpu_threshold_s: float = 600.0,
    aux_warmup_threshold_s: float = 600.0,
    steady_gpu_threshold_s: float = 60.0,
    cuda_saturated_max_ms_per_step: float = 300.0,
    tpu_steady_gpu_threshold_s: float = 110.0,
    tpu_saturated_max_ms_per_step: float = 300.0,
    low_gpu_util_threshold_pct: float = 50.0,
    baseline_log_path: str | pathlib.Path | None = None,
    compare_dir: str | pathlib.Path | None = None,
    auto_ratchet: bool = True,
    regression_ratio_threshold: float = 1.20,
) -> dict[str, Any]:
    """Scan a training ``train.log`` for silent performance regressions.

    Steady-state checks (``ep >= 2``) flag ``val > gpu``,
    ``data > data_ratio_threshold * epoch_total``, steady-state GPU time above
    ``steady_gpu_threshold_s`` (``tpu_steady_gpu_threshold_s`` on TPU), CUDA
    roofline issues (``cuda_fp32``, ``cuda_uncompiled``, ``low_gpu_util``), and
    a dynamic performance ratchet comparing against ``baseline_log_path`` or the
    fastest comparable sibling run under ``compare_dir`` (catching slowdowns even
    well below 60s). Epoch 1 compile/warmup and ``recompile_limit`` /
    ``falling back to eager`` / ``[PERF WARNING]`` are also checked.

    Args:
        log_path: Path to ``train.log`` file.
        data_ratio_threshold: Maximum steady-state ``data / epoch_total`` ratio
            before flagging a CPU data stall (default ``0.15``).
        ep1_val_threshold_s: Maximum Epoch 1 validation seconds before flagging
            ``ep1_val>...`` (default ``180.0``).
        ep1_gpu_threshold_s: Maximum Epoch 1 GPU seconds before flagging
            ``ep1_gpu>...`` (default ``600.0``).
        aux_warmup_threshold_s: Maximum pre-epoch ``[selection_aux]`` warmup or
            cache-miss seconds before flagging ``aux_warmup>...`` (default
            ``600.0``; in-progress projection warns at ``1.5x`` this ceiling).
        steady_gpu_threshold_s: Maximum steady-state CUDA GPU seconds per epoch
            before flagging ``steady_gpu>...`` (default ``60.0``).
        cuda_saturated_max_ms_per_step: Maximum per-step milliseconds for
            saturated compiled AMP CUDA long epochs before flagging
            ``steady_gpu>...`` (default ``300.0``).
        tpu_steady_gpu_threshold_s: Maximum steady-state TPU seconds per epoch
            before flagging ``steady_gpu>...`` (default ``110.0``).
        tpu_saturated_max_ms_per_step: Maximum median per-step milliseconds for
            compiled ``bf16`` TPU long epochs before flagging
            ``steady_gpu>...`` (default ``300.0``).
        low_gpu_util_threshold_pct: Minimum healthy CUDA GPU compute utilization
            percent when ``[perf-steady]`` reports ``gpu_util_pct`` (default ``50.0``).
        baseline_log_path: Optional explicit baseline ``train.log`` to compare against.
        compare_dir: Optional directory containing sibling ``<run>/train.log`` dirs.
        auto_ratchet: Automatically compare against the fastest comparable sibling
            when ``baseline_log_path`` is omitted (default ``True``).
        regression_ratio_threshold: Maximum allowed slowdown ratio vs baseline/floor
            before flagging ``perf_regression(...)`` (default ``1.20``).

    Returns:
        Structured dictionary with ``status`` (``"PASS"`` or ``"WARN"``),
        ``reasons``, epoch timing counts, Epoch 1 timings, median steady-state
        timings, parsed ``[perf-meta]``/``[perf-steady]`` fields, and dynamic
        ratchet comparison fields.

    Raises:
        FileNotFoundError: If ``log_path`` does not exist or is not a file.
    """
    path = pathlib.Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training log not found: {path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    recompile_hits = len(_RECOMPILE_RE.findall(text))
    eager_fallbacks = len(_EAGER_FALLBACK_RE.findall(text))
    perf_warnings = len(_PERF_WARNING_RE.findall(text))
    aux_warmup_s = 0.0
    aux_warmup_projected_s = 0.0
    for m_aux in _AUX_EVENT_RE.finditer(text):
        miss_raw = m_aux.group("miss_s")
        if miss_raw is not None:
            aux_warmup_s = max(aux_warmup_s, float(miss_raw))
            aux_warmup_projected_s = 0.0
            continue
        done_n = int(m_aux.group("done"))
        total_n = int(m_aux.group("total"))
        elap_s = float(m_aux.group("elap_s"))
        aux_warmup_s = max(aux_warmup_s, elap_s)
        if total_n > 0 and done_n >= total_n:
            aux_warmup_projected_s = 0.0
        elif done_n >= 50 and total_n > done_n and elap_s >= 180.0:
            aux_warmup_projected_s = max(
                aux_warmup_projected_s, elap_s * total_n / done_n
            )
    meta_matches = _PERF_META_RE.findall(text)
    meta = _parse_kv_tokens(meta_matches[-1]) if meta_matches else {}
    steady_matches = _PERF_STEADY_RE.findall(text)
    steady_meta = _parse_kv_tokens(steady_matches[-1]) if steady_matches else {}
    meta_stage = meta.get("stage")
    meta_device = meta.get("device")
    meta_gpu_name = meta.get("gpu_name")
    meta_amp = meta.get("amp")
    meta_compile = meta.get("compile")
    meta_batch_size = _parse_optional_int(meta.get("batch_size"))
    meta_steps_per_epoch = _parse_optional_int(meta.get("steps_per_epoch"))
    meta_params = _parse_optional_int(meta.get("params"))
    ms_per_step = _parse_optional_float(steady_meta.get("ms_per_step"))
    samples_per_s = _parse_optional_float(steady_meta.get("samples_per_s"))
    gpu_util_pct = _parse_optional_float(steady_meta.get("gpu_util_pct"))

    parsed_epochs: list[tuple[int, float, float, float, float, bool]] = []
    for match in _EPOCH_TIMING_RE.finditer(text):
        ep_num = int(match.group(1))
        ep_total = float(match.group(3))
        data_s = float(match.group(4))
        gpu_s = float(match.group(5))
        val_s = float(match.group(6))
        has_slot_f1 = "val_slot_f1=" in match.group(0)
        parsed_epochs.append((ep_num, ep_total, data_s, gpu_s, val_s, has_slot_f1))

    ep1_rows = [row for row in parsed_epochs if row[0] == 1]
    ep1_gpu_s = float(ep1_rows[0][3]) if ep1_rows else 0.0
    ep1_val_s = float(ep1_rows[0][4]) if ep1_rows else 0.0

    slot_f1_epochs = [row[0] for row in parsed_epochs if row[5]]
    first_slot_f1_ep = min(slot_f1_epochs) if slot_f1_epochs else None
    has_steady_slot_f1_recovery = bool(
        first_slot_f1_ep is not None
        and first_slot_f1_ep >= 2
        and any(
            row[5] and row[0] > first_slot_f1_ep and row[4] <= row[3]
            for row in parsed_epochs
        )
    )
    first_slot_f1_val_s = 0.0

    steady = [row for row in parsed_epochs if row[0] >= 2]
    val_gt_gpu_epochs: list[int] = []
    data_stall_epochs: list[int] = []
    steady_gpu: list[float] = []
    steady_val: list[float] = []
    max_data_ratio = 0.0

    for ep_num, ep_total, data_s, gpu_s, val_s, _has_slot_f1 in steady:
        steady_gpu.append(gpu_s)
        if val_s > 0.0:
            steady_val.append(val_s)
            if val_s >= 1.0 and val_s > gpu_s:
                # When eval_slot_f1_every >= 2, the first val_slot_f1 epoch runs initial
                # full-val Inductor/XLA compilation; exempt val>gpu only when later
                # val_slot_f1 epochs prove steady val <= gpu (still bounded by ep1_val).
                if has_steady_slot_f1_recovery and ep_num == first_slot_f1_ep:
                    first_slot_f1_val_s = val_s
                else:
                    val_gt_gpu_epochs.append(ep_num)
        if ep_total > 0.0:
            ratio = data_s / ep_total
            if ratio > max_data_ratio:
                max_data_ratio = ratio
            if ratio > float(data_ratio_threshold):
                data_stall_epochs.append(ep_num)

    reasons: list[str] = []
    if recompile_hits > 0:
        reasons.append(f"recompile_limit={recompile_hits}")
    if eager_fallbacks > 0:
        reasons.append(f"eager_fallback={eager_fallbacks}")
    if perf_warnings > 0:
        reasons.append(f"perf_warning={perf_warnings}")
    aux_proj_limit_s = 1.5 * float(aux_warmup_threshold_s)
    if aux_warmup_s > float(aux_warmup_threshold_s):
        reasons.append(
            f"aux_warmup>{int(round(float(aux_warmup_threshold_s)))}s({aux_warmup_s:.1f}s)"
        )
    elif aux_warmup_projected_s > aux_proj_limit_s:
        reasons.append(
            f"aux_warmup_projected>{int(round(aux_proj_limit_s))}s"
            f"({aux_warmup_projected_s:.0f}s)"
        )
    if ep1_rows and ep1_val_s > float(ep1_val_threshold_s):
        reasons.append(
            f"ep1_val>{int(round(float(ep1_val_threshold_s)))}s({ep1_val_s:.1f}s)"
        )
    if has_steady_slot_f1_recovery and first_slot_f1_val_s > float(ep1_val_threshold_s):
        reasons.append(
            f"first_slot_f1_val>{int(round(float(ep1_val_threshold_s)))}s"
            f"({first_slot_f1_val_s:.1f}s)"
        )
    if ep1_rows and ep1_gpu_s > float(ep1_gpu_threshold_s):
        reasons.append(
            f"ep1_gpu>{int(round(float(ep1_gpu_threshold_s)))}s({ep1_gpu_s:.1f}s)"
        )
    if val_gt_gpu_epochs:
        ep_str = ",".join(str(e) for e in val_gt_gpu_epochs[:6])
        if len(val_gt_gpu_epochs) > 6:
            ep_str += ",..."
        reasons.append(f"val>gpu(ep={ep_str})")
    if data_stall_epochs:
        ep_str = ",".join(str(e) for e in data_stall_epochs[:6])
        if len(data_stall_epochs) > 6:
            ep_str += ",..."
        reasons.append(
            f"data>{int(round(float(data_ratio_threshold) * 100))}%(ep={ep_str})"
        )

    is_tpu_log = (meta_device in ("tpu", "xla")) or ("TPU steady-state" in text)
    eff_steady_gpu_threshold_s = float(
        tpu_steady_gpu_threshold_s if is_tpu_log else steady_gpu_threshold_s
    )
    steady_gpu_values = steady_gpu
    if (
        meta_compile == "true"
        and meta_device == "cuda"
        and len(steady) >= 2
        and steady[0][0] == 2
        and steady_gpu[0] > eff_steady_gpu_threshold_s
        and float(statistics.median(steady_gpu[1:])) <= eff_steady_gpu_threshold_s
    ):
        # Ep 2 can absorb final shape/autotune compile settle when Ep 3+ settles cleanly.
        steady_gpu_values = steady_gpu[1:]
    med_gpu_s = (
        float(statistics.median(steady_gpu_values)) if steady_gpu_values else 0.0
    )
    med_val_s = float(statistics.median(steady_val)) if steady_val else 0.0
    median_ms_per_step = (
        1000.0 * med_gpu_s / float(meta_steps_per_epoch)
        if meta_steps_per_epoch is not None and meta_steps_per_epoch > 0
        else None
    )
    eff_ms_per_step = (
        max(ms_per_step, median_ms_per_step)
        if (ms_per_step is not None and median_ms_per_step is not None)
        else (median_ms_per_step if median_ms_per_step is not None else ms_per_step)
    )
    cuda_amp_compiled_saturated_util = (
        not is_tpu_log
        and meta_device == "cuda"
        and meta_compile == "true"
        and meta_amp in ("bf16", "fp16")
        and gpu_util_pct is not None
        and gpu_util_pct >= max(75.0, float(low_gpu_util_threshold_pct))
        and eff_ms_per_step is not None
    )
    cuda_saturated_long_epoch = bool(
        cuda_amp_compiled_saturated_util
        and eff_ms_per_step is not None
        and eff_ms_per_step <= float(cuda_saturated_max_ms_per_step)
    )
    tpu_saturated_long_epoch = (
        is_tpu_log
        and meta_compile == "true"
        and meta_amp == "bf16"
        and eff_ms_per_step is not None
        and eff_ms_per_step <= float(tpu_saturated_max_ms_per_step)
    )
    if (
        steady_gpu_values
        and med_gpu_s > eff_steady_gpu_threshold_s
        and not cuda_saturated_long_epoch
        and not tpu_saturated_long_epoch
    ):
        reasons.append(
            f"steady_gpu>{int(round(eff_steady_gpu_threshold_s))}s({med_gpu_s:.1f}s)"
        )
        if (
            cuda_amp_compiled_saturated_util
            and eff_ms_per_step is not None
            and eff_ms_per_step > float(cuda_saturated_max_ms_per_step)
        ):
            reasons.append(
                f"ms_per_step>{int(round(float(cuda_saturated_max_ms_per_step)))}ms"
                f"({eff_ms_per_step:.1f}ms)"
            )
    if len(steady_gpu_values) >= 2:
        min_steady_g = min(steady_gpu_values)
        max_steady_g = max(steady_gpu_values)
        if (
            min_steady_g >= 5.0
            and max_steady_g > 2.0 * min_steady_g
            and (max_steady_g - min_steady_g) >= 30.0
        ):
            reasons.append(f"gpu_spike({max_steady_g:.1f}s>{2.0 * min_steady_g:.1f}s)")
    if meta_device == "cuda" and med_gpu_s >= 5.0 and meta_amp == "fp32":
        reasons.append("cuda_fp32")
    if meta_device == "cuda" and med_gpu_s >= 10.0 and meta_compile == "false":
        reasons.append("cuda_uncompiled")
    if (
        gpu_util_pct is not None
        and gpu_util_pct < float(low_gpu_util_threshold_pct)
        and med_gpu_s >= 5.0
    ):
        reasons.append(
            f"low_gpu_util<{int(round(float(low_gpu_util_threshold_pct)))}%"
            f"({gpu_util_pct:.0f}%)"
        )

    ms_per_sample = _compute_ms_per_sample(
        med_gpu_s=med_gpu_s,
        ms_per_step=ms_per_step,
        samples_per_s=samples_per_s,
        batch_size=meta_batch_size,
        steps_per_epoch=meta_steps_per_epoch,
    )
    (
        ratchet_best_run,
        ratchet_best_metric,
        ratchet_ratio,
        ratchet_best_gpu_s,
    ) = _find_ratchet_baseline_details(
        path,
        meta_stage=meta_stage,
        meta_device=meta_device,
        meta_gpu_name=meta_gpu_name,
        cur_params=meta_params,
        cur_med_gpu_s=med_gpu_s,
        cur_ms_per_sample=ms_per_sample,
        baseline_log_path=baseline_log_path,
        compare_dir=compare_dir,
        auto_ratchet=auto_ratchet,
    )
    if (
        ratchet_best_run is not None
        and ratchet_ratio is not None
        and ratchet_ratio > float(regression_ratio_threshold)
    ):
        reasons.append(
            f"perf_regression(+{(ratchet_ratio - 1.0) * 100.0:.0f}%_vs_{ratchet_best_run})"
        )

    headroom = compute_ratchet_headroom(
        med_gpu_s=med_gpu_s,
        best_gpu_s=ratchet_best_gpu_s,
        is_tpu=is_tpu_log,
        gpu_util_pct=gpu_util_pct,
    )
    overtrain = detect_overtrain_in_text(text)
    if overtrain["detected"] and overtrain["reason"]:
        reasons.append(str(overtrain["reason"]))
    status = "WARN" if reasons else "PASS"
    return {
        "log_path": str(path),
        "status": status,
        "reasons": reasons,
        "epochs_parsed": len(parsed_epochs),
        "steady_epochs": len(steady),
        "ep1_gpu_s": ep1_gpu_s,
        "ep1_val_s": ep1_val_s,
        "aux_warmup_s": aux_warmup_s,
        "aux_warmup_projected_s": aux_warmup_projected_s,
        "recompile_limit_count": recompile_hits,
        "eager_fallback_count": eager_fallbacks,
        "perf_warning_count": perf_warnings,
        "val_gt_gpu_epochs": val_gt_gpu_epochs,
        "data_stall_epochs": data_stall_epochs,
        "median_steady_gpu_s": med_gpu_s,
        "median_steady_val_s": med_val_s,
        "max_data_ratio": float(max_data_ratio),
        "stage": meta_stage,
        "device": meta_device,
        "gpu_name": meta_gpu_name,
        "amp": meta_amp,
        "compile": meta_compile,
        "params": meta_params,
        "ms_per_step": ms_per_step,
        "ms_per_sample": ms_per_sample,
        "gpu_util_pct": gpu_util_pct,
        "ratchet_best_run": ratchet_best_run,
        "ratchet_best_metric": ratchet_best_metric,
        "ratchet_ratio": ratchet_ratio,
        "overtrain_detected": bool(overtrain["detected"]),
        "overtrain_mode": overtrain["mode"],
        "overtrain_metric": overtrain["metric"],
        "overtrain_best_epoch": overtrain["best_epoch"],
        "overtrain_best_val": overtrain["best_val"],
        "overtrain_latest_epoch": overtrain["latest_epoch"],
        "overtrain_latest_val": overtrain["latest_val"],
        "overtrain_total_epochs": overtrain["total_epochs"],
        "overtrain_message": overtrain["message"],
        **headroom,
    }


def format_perf_audit_line(report: dict[str, Any]) -> str:
    """Format a concise 1-line summary string from :func:`audit_train_log_perf`."""
    name = pathlib.Path(str(report["log_path"])).parent.name or str(report["log_path"])
    base = (
        f"[perf-audit] {report['status']} "
        f"epochs={report['epochs_parsed']} steady={report['steady_epochs']} "
        f"med_gpu={report['median_steady_gpu_s']:.2f}s "
        f"med_val={report['median_steady_val_s']:.2f}s "
        f"max_data={100.0 * float(report['max_data_ratio']):.1f}% "
        f"recompile={report['recompile_limit_count']} "
        f"eager_fallback={report['eager_fallback_count']} "
        f"perf_warning={report['perf_warning_count']}"
    )
    if float(report.get("aux_warmup_s", 0.0)) > 0.0:
        base += f" aux_warmup={float(report['aux_warmup_s']):.1f}s"
    if report.get("ms_per_step") is not None:
        base += f" ms/step={float(report['ms_per_step']):.1f}"
    if report.get("gpu_util_pct") is not None:
        base += f" gpu_util={float(report['gpu_util_pct']):.0f}%"
    if report.get("ratchet_ratio") is not None and report.get("ratchet_best_run"):
        base += (
            f" vs_best={float(report['ratchet_ratio']):.2f}x"
            f"({report['ratchet_best_run']})"
        )
    if report.get("ratchet_summary"):
        base += f" {report['ratchet_summary']}"
    if report["reasons"]:
        base += f" reasons=[{', '.join(report['reasons'])}]"
    line = f"{base} | {name}"
    if report.get("overtrain_message"):
        return f"{line}\n{report['overtrain_message']}"
    return line


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit train.log for compile/data/val performance regressions."
    )
    parser.add_argument("log_path", help="Path to train.log.")
    parser.add_argument(
        "--data_ratio_threshold",
        type=float,
        default=0.15,
        help="Steady-state data/epoch_total warning threshold (default: 0.15).",
    )
    parser.add_argument(
        "--steady_gpu_threshold_s",
        type=float,
        default=60.0,
        help="Steady-state CUDA GPU seconds/epoch warning threshold (default: 60.0).",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Optional explicit baseline train.log path for slowdown comparison.",
    )
    parser.add_argument(
        "--compare_dir",
        default=None,
        help="Optional directory of <run>/train.log siblings for dynamic ratchet comparison.",
    )
    parser.add_argument(
        "--no_ratchet",
        action="store_true",
        default=False,
        help="Disable automatic comparison against fastest comparable sibling run.",
    )
    parser.add_argument(
        "--regression_ratio",
        type=float,
        default=1.20,
        help="Warn when slowdown ratio vs baseline/floor exceeds this multiple (default: 1.20).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print full JSON report instead of the 1-line summary.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Exit with code 1 when status is WARN.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint printing a 1-line perf summary (or JSON) for ``train.log``."""
    args = _build_parser().parse_args(argv)
    report = audit_train_log_perf(
        args.log_path,
        data_ratio_threshold=float(args.data_ratio_threshold),
        steady_gpu_threshold_s=float(args.steady_gpu_threshold_s),
        baseline_log_path=args.baseline,
        compare_dir=args.compare_dir,
        auto_ratchet=not bool(args.no_ratchet),
        regression_ratio_threshold=float(args.regression_ratio),
    )
    if args.json:
        print(json.dumps(report, indent=2), flush=True)
    else:
        print(format_perf_audit_line(report), flush=True)
    if args.strict and report["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
