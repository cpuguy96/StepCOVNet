"""Validation-loss divergence and post-run overtraining detection for ``train.log``."""

from __future__ import annotations

import re
from typing import Any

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
    """Return an empty non-triggered overtraining detection payload."""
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
