from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
from typing import Any

from tools.campaign import campaign_ratchet


def jwrite(path: pathlib.Path, obj: Any) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def e2e(
    base: pathlib.Path,
    name: str,
    ts: str,
    score: float,
    f1: float = 0.85,
    k4: float = 0.22,
    dec: float = 1.20,
) -> pathlib.Path:
    return jwrite(
        base / name / "eval_e2e.json",
        {
            "schema_version": "rsi_metrics_v1",
            "run_name": name,
            "started_utc": ts,
            "metrics": {
                "e2e_score": score,
                "ev_f1_20ms": f1,
                "matched_note_kind_acc": 0.78,
                "matched_k4_arrow_acc": k4,
                "matched_hold_f1": 0.32,
                "density_cal": 0.98,
                "sec_per_chart_decode": dec,
            },
        },
    )


def tlog(
    base: pathlib.Path, name: str, steady_s: float = 50.0, *, mtime: float | None = None
) -> pathlib.Path:
    p = base / name / "train.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "[perf-meta] device=cuda gpu_name=NVIDIA_L4 amp=bf16 compile=true batch_size=16 steps_per_epoch=100 params=1000000\n"
        "[ep 001/002] loss=1.50 val_loss=1.30 (120.0s data=0.1s gpu=110.0s val=9.9s)\n"
        f"[ep 002/002] loss=1.10 val_loss=1.05 ({steady_s + 2.1:.1f}s data=0.1s gpu={steady_s:.1f}s val=2.0s)\n",
        encoding="utf-8",
    )
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def cli(e2e_d: pathlib.Path, col_d: pathlib.Path, *extra: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = campaign_ratchet.main(
            ["--e2e-roots", str(e2e_d), "--colab-roots", str(col_d), *extra]
        )
    return rc, buf.getvalue()


def ledger(e2e_d: pathlib.Path, col_d: pathlib.Path, **kw: Any) -> dict[str, Any]:
    kw.setdefault("git_state", None)
    return campaign_ratchet.build_campaign_ledger(
        e2e_roots=[e2e_d], colab_roots=[col_d], **kw
    )


def burn(path: pathlib.Path, share: float) -> pathlib.Path:
    return jwrite(
        path,
        {
            "totals": {"eq_per_hr": 1_000_000},
            "by_agent": {"perf-watch-1": {"killed": False, "eq_share_pct": share}},
        },
    )


def git_state(ahead: int = 0, hrs: float = 0.0) -> dict[str, Any]:
    return {
        "upstream": "origin/master",
        "commits_ahead": ahead,
        "hours_since_push": hrs,
    }


def tick(
    *,
    stale: list[str] | None = None,
    meta: list[str] | None = None,
    score: float = 0.85,
    ood: float = 0.85,
    verdict: str = "STRICT_KEEP",
    gpu_s: float | None = 50.0,
    burn_eq: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    latest: dict[str, float] = {"e2e_score": score}
    if gpu_s is not None:
        latest["gpu_s"] = gpu_s
    if burn_eq is not None:
        latest["burn_eq_per_hr"] = burn_eq
    return {
        "stale_axes": stale or [],
        "meta_warnings": meta or [],
        "top3_roi_axes": ["e2e_score"],
        "axis_latest": latest,
        "ood_e2e_score": ood,
        "pareto_verdict": verdict,
        **extra,
    }
