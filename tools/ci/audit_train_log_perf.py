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
import statistics
from typing import Any

from tools.ci import (
    audit_train_log_overtrain,
    audit_train_log_parse,
    audit_train_log_ratchet,
)

GPU_ROOFLINE_FLOOR_S = audit_train_log_ratchet.GPU_ROOFLINE_FLOOR_S
TPU_ROOFLINE_FLOOR_S = audit_train_log_ratchet.TPU_ROOFLINE_FLOOR_S
GPU_UTIL_FLOOR_PCT = audit_train_log_ratchet.GPU_UTIL_FLOOR_PCT
GPU_UTIL_CEILING_PCT = audit_train_log_ratchet.GPU_UTIL_CEILING_PCT
GPU_UTIL_STEP_PCT = audit_train_log_ratchet.GPU_UTIL_STEP_PCT
RATCHET_SPEEDUP_FACTOR = audit_train_log_ratchet.RATCHET_SPEEDUP_FACTOR

OVERTRAIN_LIVE_PATIENCE_EPOCHS = (
    audit_train_log_overtrain.OVERTRAIN_LIVE_PATIENCE_EPOCHS
)
OVERTRAIN_LIVE_REL_DELTA = audit_train_log_overtrain.OVERTRAIN_LIVE_REL_DELTA
OVERTRAIN_LIVE_ABS_DELTA = audit_train_log_overtrain.OVERTRAIN_LIVE_ABS_DELTA
OVERTRAIN_POST_MIN_EPOCHS = audit_train_log_overtrain.OVERTRAIN_POST_MIN_EPOCHS
OVERTRAIN_POST_TAIL_FRAC = audit_train_log_overtrain.OVERTRAIN_POST_TAIL_FRAC
OVERTRAIN_POST_REL_DELTA = audit_train_log_overtrain.OVERTRAIN_POST_REL_DELTA
OVERTRAIN_POST_ABS_DELTA = audit_train_log_overtrain.OVERTRAIN_POST_ABS_DELTA

compute_ratchet_headroom = audit_train_log_ratchet.compute_ratchet_headroom
detect_overtrain_in_text = audit_train_log_overtrain.detect_overtrain_in_text
_compute_ms_per_sample = audit_train_log_ratchet.compute_ms_per_sample
_parse_kv_tokens = audit_train_log_parse.parse_kv_tokens
_parse_optional_float = audit_train_log_parse.parse_optional_float
_parse_optional_int = audit_train_log_parse.parse_optional_int

__all__ = [
    "GPU_ROOFLINE_FLOOR_S",
    "GPU_UTIL_CEILING_PCT",
    "GPU_UTIL_FLOOR_PCT",
    "GPU_UTIL_STEP_PCT",
    "OVERTRAIN_LIVE_ABS_DELTA",
    "OVERTRAIN_LIVE_PATIENCE_EPOCHS",
    "OVERTRAIN_LIVE_REL_DELTA",
    "OVERTRAIN_POST_ABS_DELTA",
    "OVERTRAIN_POST_MIN_EPOCHS",
    "OVERTRAIN_POST_REL_DELTA",
    "OVERTRAIN_POST_TAIL_FRAC",
    "RATCHET_SPEEDUP_FACTOR",
    "TPU_ROOFLINE_FLOOR_S",
    "audit_train_log_perf",
    "compute_ratchet_headroom",
    "detect_overtrain_in_text",
    "format_perf_audit_line",
    "main",
]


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
    recompile_hits = len(audit_train_log_parse.RECOMPILE_RE.findall(text))
    eager_fallbacks = len(audit_train_log_parse.EAGER_FALLBACK_RE.findall(text))
    perf_warnings = len(audit_train_log_parse.PERF_WARNING_RE.findall(text))
    aux_warmup_s, aux_warmup_projected_s = (
        audit_train_log_parse.parse_aux_warmup_seconds(text)
    )
    meta_matches = audit_train_log_parse.PERF_META_RE.findall(text)
    meta = (
        audit_train_log_parse.parse_kv_tokens(meta_matches[-1]) if meta_matches else {}
    )
    steady_matches = audit_train_log_parse.PERF_STEADY_RE.findall(text)
    steady_meta = (
        audit_train_log_parse.parse_kv_tokens(steady_matches[-1])
        if steady_matches
        else {}
    )
    meta_stage = meta.get("stage")
    meta_device = meta.get("device")
    meta_gpu_name = meta.get("gpu_name")
    meta_amp = meta.get("amp")
    meta_compile = meta.get("compile")
    meta_batch_size = audit_train_log_parse.parse_optional_int(meta.get("batch_size"))
    meta_steps_per_epoch = audit_train_log_parse.parse_optional_int(
        meta.get("steps_per_epoch")
    )
    meta_params = audit_train_log_parse.parse_optional_int(meta.get("params"))
    ms_per_step = audit_train_log_parse.parse_optional_float(
        steady_meta.get("ms_per_step")
    )
    samples_per_s = audit_train_log_parse.parse_optional_float(
        steady_meta.get("samples_per_s")
    )
    gpu_util_pct = audit_train_log_parse.parse_optional_float(
        steady_meta.get("gpu_util_pct")
    )

    parsed_epochs = audit_train_log_parse.parse_epoch_timings(text)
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

    ms_per_sample = audit_train_log_ratchet.compute_ms_per_sample(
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
    ) = audit_train_log_ratchet.find_ratchet_baseline_details(
        path,
        audit_fn=audit_train_log_perf,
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

    headroom = audit_train_log_ratchet.compute_ratchet_headroom(
        med_gpu_s=med_gpu_s,
        best_gpu_s=ratchet_best_gpu_s,
        is_tpu=is_tpu_log,
        gpu_util_pct=gpu_util_pct,
    )
    overtrain = audit_train_log_overtrain.detect_overtrain_in_text(text)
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
    """Format a concise 1-line summary string from :func:`audit_train_log_perf`.

    Args:
        report: Dictionary returned by :func:`audit_train_log_perf`.

    Returns:
        Formatted ``[perf-audit]`` summary line (plus optional overtrain line).
    """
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
    """Return the CLI argument parser for ``audit_train_log_perf``."""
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
