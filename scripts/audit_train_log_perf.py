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


def audit_train_log_perf(
    log_path: str | pathlib.Path,
    *,
    data_ratio_threshold: float = 0.15,
    ep1_val_threshold_s: float = 180.0,
    ep1_gpu_threshold_s: float = 600.0,
) -> dict[str, Any]:
    """Scan a training ``train.log`` for silent performance regressions.

    Steady-state checks (``ep >= 2``) flag ``val > gpu`` and
    ``data > data_ratio_threshold * epoch_total``. Epoch 1 compile/warmup is
    also audited against ``ep1_val_threshold_s`` and ``ep1_gpu_threshold_s`` so
    multi-minute compilation stalls (e.g. dynamic GLA ``n_chunks`` val
    recompiles) are caught instead of ignored. ``recompile_limit`` and
    ``falling back to eager`` are flagged anywhere.

    Args:
        log_path: Path to ``train.log`` file.
        data_ratio_threshold: Maximum steady-state ``data / epoch_total`` ratio
            before flagging a CPU data stall (default ``0.15``).
        ep1_val_threshold_s: Maximum Epoch 1 validation seconds before flagging
            ``ep1_val>...`` (default ``180.0``).
        ep1_gpu_threshold_s: Maximum Epoch 1 GPU seconds before flagging
            ``ep1_gpu>...`` (default ``600.0``).

    Returns:
        Structured dictionary with ``status`` (``"PASS"`` or ``"WARN"``),
        ``reasons``, epoch timing counts, Epoch 1 timings, and median
        steady-state timings.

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
            if val_s > gpu_s:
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

    status = "WARN" if reasons else "PASS"
    return {
        "log_path": str(path),
        "status": status,
        "reasons": reasons,
        "epochs_parsed": len(parsed_epochs),
        "steady_epochs": len(steady),
        "ep1_gpu_s": ep1_gpu_s,
        "ep1_val_s": ep1_val_s,
        "recompile_limit_count": recompile_hits,
        "eager_fallback_count": eager_fallbacks,
        "perf_warning_count": perf_warnings,
        "val_gt_gpu_epochs": val_gt_gpu_epochs,
        "data_stall_epochs": data_stall_epochs,
        "median_steady_gpu_s": float(statistics.median(steady_gpu))
        if steady_gpu
        else 0.0,
        "median_steady_val_s": float(statistics.median(steady_val))
        if steady_val
        else 0.0,
        "max_data_ratio": float(max_data_ratio),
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
    if report["reasons"]:
        base += f" reasons=[{', '.join(report['reasons'])}]"
    return f"{base} | {name}"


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
        args.log_path, data_ratio_threshold=float(args.data_ratio_threshold)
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
