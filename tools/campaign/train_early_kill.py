#!/usr/bin/env python3
"""Deterministic early-kill surrogate for Stage-1 training runs (pure stdlib).

Exit codes: ``0`` = ``CONTINUE``/``WARN``/incomplete, ``2`` = ``KILL``,
``1`` = I/O or usage error.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections.abc import Sequence
from typing import Any

SCHEMA_VERSION = 1
EXIT_CONTINUE, EXIT_ERROR, EXIT_KILL = 0, 1, 2
VALID_MODES: tuple[str, ...] = ("ep5", "2stage")
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_RESUMED_PRELUDE_RUN = (
    "s1_unet_deltanet_trissl_256d8l_44k_abp015_oct25_mcd25_sc_holdact_multigenre_l4"
)
_RESUMED_PRELUDE_LOG = "logs/colab_s1_unet_deltanet_trissl_44k_abp015_oct25_mcd25.log"

EP_RE = re.compile(
    r"\[ep\s+(\d+)/(\d+)\]\s+loss=([0-9.eE+-]+)\s+val_loss=([0-9.eE+-]+)"
    r"(?:\s+val_slot_f1=([0-9.]+)\(([0-9.]+)\))?\s+lr=([0-9.eE+-]+)"
)
F1_RE = re.compile(
    r"Epoch\s+(\d+):\s+val_slot_f1_at_05[^\n]*?"
    r"hs_f1=([0-9.]+)\(([0-9.]+)\)\s+he_f1=([0-9.]+)\(([0-9.]+)\)"
)
BF1_RE = re.compile(
    r"Epoch\s+(\d+):\s+val_slot_f1_at_05"
    r"(?:\s+improved from\s+\S+\s+to\s+|=)([0-9.]+)"
)


def parse_stage1_logs(log_paths: Sequence[pathlib.Path]) -> dict[str, Any]:
    """Parse one or more Stage-1 ``train.log`` files (later files override epochs).

    Args:
        log_paths: Ordered sequence of log file paths.

    Returns:
        Dict with ``epochs``, ``hs_f1``, ``he_f1``, ``best_f1``, ``max_epoch``,
        and ``log_paths``.

    Raises:
        FileNotFoundError: If any log file does not exist.
    """
    epochs: dict[int, dict[str, float | None]] = {}
    hs_f1: dict[int, float] = {}
    he_f1: dict[int, float] = {}
    best_f1: float | None = None
    max_epoch = 0
    for path in log_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Log file not found: {path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in EP_RE.finditer(text):
            ep = int(m.group(1))
            max_epoch = max(max_epoch, ep)
            epochs[ep] = {
                "loss": float(m.group(3)),
                "val_loss": float(m.group(4)),
                "val_slot_f1": float(m.group(5)) if m.group(5) else None,
                "val_slot_f1_max": float(m.group(6)) if m.group(6) else None,
                "lr": float(m.group(7)),
            }
        for m in F1_RE.finditer(text):
            ep = int(m.group(1))
            hs_f1[ep], he_f1[ep] = float(m.group(2)), float(m.group(4))
        for m in BF1_RE.finditer(text):
            val = float(m.group(2))
            best_f1 = val if best_f1 is None or val > best_f1 else best_f1
    return {
        "epochs": epochs,
        "hs_f1": hs_f1,
        "he_f1": he_f1,
        "best_f1": best_f1,
        "max_epoch": max_epoch,
        "log_paths": [str(p) for p in log_paths],
    }


def _extract_metrics(parsed: dict[str, Any]) -> dict[str, float | None]:
    """Compute scalar epoch-5 and epoch-12 diagnostic features."""
    epochs: dict[int, dict[str, float | None]] = parsed["epochs"]
    hs: dict[int, float] = parsed["hs_f1"]
    l3_row, l5_row = epochs.get(3), epochs.get(5)
    l6_row, l12_row = epochs.get(6), epochs.get(12)
    l5 = l5_row["loss"] if l5_row else None
    vl5 = l5_row["val_loss"] if l5_row else None
    vl3 = l3_row["val_loss"] if l3_row else None
    l12 = l12_row["loss"] if l12_row else None
    vl12 = l12_row["val_loss"] if l12_row else None
    return {
        "l5": l5,
        "vl5": vl5,
        "g5": (l5 - vl5) if (l5 is not None and vl5 is not None) else None,
        "vl_slope35": (
            (vl5 - vl3) / 2.0 if (vl5 is not None and vl3 is not None) else None
        ),
        "hs4": hs.get(4),
        "l6": l6_row["loss"] if l6_row else None,
        "l12": l12,
        "vl12": vl12,
        "g12": (l12 - vl12) if (l12 is not None and vl12 is not None) else None,
        "hs10": hs.get(10),
        "best_f1": parsed["best_f1"],
    }


def _is_collapse_ep5(m: dict[str, float | None]) -> bool:
    """Return True when epoch-5 metrics satisfy the collapse kill rule."""
    return bool(
        (m["vl5"] is not None and m["vl5"] > 0.175)
        or (m["vl_slope35"] is not None and m["vl_slope35"] > 0.015)
        or (m["hs4"] is not None and m["hs4"] < 0.15)
    )


def evaluate_early_kill(
    parsed: dict[str, Any], *, mode: str = "2stage", run_name: str = ""
) -> dict[str, Any]:
    """Evaluate a parsed Stage-1 log against the deterministic early-kill gate.

    Args:
        parsed: Dictionary returned by :func:`parse_stage1_logs`.
        mode: Gate mode, ``"2stage"`` (default) or ``"ep5"``.
        run_name: Optional run label included in the output payload.

    Returns:
        Schema-version-1 verdict dictionary with ``verdict``, ``reasons``,
        ``stage``, ``metrics``, and ``exit_code``.

    Raises:
        ValueError: If ``mode`` is not in ``("ep5", "2stage")``.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
    m = _extract_metrics(parsed)
    l5, g5, hs4 = m["l5"], m["g5"], m["hs4"]
    l6, l12, vl12, g12, hs10 = m["l6"], m["l12"], m["vl12"], m["g12"], m["hs10"]
    has_ep5 = l5 is not None and m["vl5"] is not None and g5 is not None
    has_ep12 = l12 is not None and vl12 is not None and g12 is not None

    verdict, stage, reasons = "CONTINUE", "incomplete", []
    if mode == "ep5":
        if not has_ep5:
            reasons.append("missing_ep5")
        else:
            stage = "ep5"
            assert l5 is not None and g5 is not None
            if _is_collapse_ep5(m):
                verdict, reasons = "KILL", ["collapse"]
            if l5 < 0.755 and g5 < 0.625 and hs4 is not None and hs4 < 0.285:
                verdict = "KILL"
                reasons.append("overfit")
    else:
        warn_ep5 = False
        if has_ep5:
            stage = "ep5"
            assert l5 is not None and g5 is not None
            if _is_collapse_ep5(m):
                verdict, reasons = "KILL", ["ep5_collapse"]
            elif (l5 < 0.79 and g5 < 0.66) or (hs4 is not None and hs4 < 0.285):
                warn_ep5 = True
                verdict, reasons = "WARN", ["ep5_warn"]
        if verdict != "KILL" and (warn_ep5 or not has_ep5):
            if has_ep12:
                stage = "ep12"
                assert l12 is not None and vl12 is not None and g12 is not None
                kills: list[str] = []
                if l12 < 0.605 and g12 < 0.485 and hs10 is not None and hs10 < 0.345:
                    kills.append("overfit12")
                if (
                    l6 is not None
                    and (l6 - l12) > 0.08
                    and l12 < 0.62
                    and vl12 >= 0.120
                ):
                    kills.append("overfit_drop")
                if vl12 > 0.165 or (hs10 is not None and hs10 < 0.20):
                    kills.append("collapse12")
                verdict = "KILL" if kills else "CONTINUE"
                reasons = kills or ["ep12_pass"]
            elif not has_ep5:
                reasons.append("missing_ep5_and_ep12")

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "run_name": run_name,
        "verdict": verdict,
        "stage": stage,
        "reasons": reasons,
        "metrics": m,
        "max_epoch": parsed["max_epoch"],
        "exit_code": EXIT_KILL if verdict == "KILL" else EXIT_CONTINUE,
    }


def run_backtest(repo_root: pathlib.Path, *, mode: str = "2stage") -> dict[str, Any]:
    """Evaluate all ``experiments/colab/s1_*/train.log`` runs under ``repo_root``.

    Args:
        repo_root: Root directory containing ``experiments/colab/``.
        mode: Gate mode, ``"2stage"`` or ``"ep5"``.

    Returns:
        Schema-version-1 backtest summary dict.
    """
    prelude = repo_root / _RESUMED_PRELUDE_LOG
    run_dirs = sorted(
        p.parent
        for p in (repo_root / "experiments" / "colab").glob("s1_*/train.log")
        if p.is_file()
    )
    results: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        logs = (
            [prelude, run_dir / "train.log"]
            if (run_dir.name == _RESUMED_PRELUDE_RUN and prelude.is_file())
            else [run_dir / "train.log"]
        )
        parsed = parse_stage1_logs(logs)
        results.append(evaluate_early_kill(parsed, mode=mode, run_name=run_dir.name))
    complete = sum(
        1
        for r in results
        if r["metrics"]["l5"] is not None and r["metrics"]["hs4"] is not None
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "total_runs": len(results),
        "complete_ep5_hs4_runs": complete,
        "killed_count": sum(1 for r in results if r["verdict"] == "KILL"),
        "warned_count": sum(1 for r in results if r["verdict"] == "WARN"),
        "runs": results,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``train_early_kill``."""
    p = argparse.ArgumentParser(description="Deterministic Stage-1 early-kill gate.")
    p.add_argument("--log", action="append", default=[], help="Stage-1 train.log path.")
    p.add_argument("--mode", choices=VALID_MODES, default="2stage")
    p.add_argument("--backtest", action="store_true")
    p.add_argument("--repo-root", default=str(REPO_ROOT))
    p.add_argument("--json", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Stage-1 early-kill CLI and return its process exit code."""
    args = build_parser().parse_args(argv)
    if args.backtest:
        payload = run_backtest(pathlib.Path(args.repo_root), mode=args.mode)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"backtest mode={payload['mode']} total={payload['total_runs']} "
                f"complete_ep5_hs4={payload['complete_ep5_hs4_runs']} "
                f"killed={payload['killed_count']} warned={payload['warned_count']}"
            )
            for row in payload["runs"]:
                if row["verdict"] != "CONTINUE":
                    bf1 = row["metrics"]["best_f1"]
                    bf1_s = f"{bf1:.4f}" if bf1 is not None else "n/a"
                    print(
                        f"  {row['verdict']:8s} {row['stage']:10s} bf1={bf1_s} "
                        f"reasons={','.join(row['reasons'])} {row['run_name']}"
                    )
        return EXIT_CONTINUE

    if not args.log:
        print("Error: pass --log <path> or --backtest", file=sys.stderr)
        return EXIT_ERROR
    log_paths = [pathlib.Path(p) for p in args.log]
    try:
        parsed = parse_stage1_logs(log_paths)
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    run_name = log_paths[-1].parent.name
    res = evaluate_early_kill(parsed, mode=args.mode, run_name=run_name)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"{res['verdict']} mode={res['mode']} stage={res['stage']} "
            f"reasons={','.join(res['reasons']) or 'none'} run={run_name}"
        )
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
