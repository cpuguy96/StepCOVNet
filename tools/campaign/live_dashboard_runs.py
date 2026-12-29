"""Training epoch log parsing, overtrain detection, and roofline summaries."""

from __future__ import annotations

import contextlib
import re
from typing import Any

_EP_LINE_RE = re.compile(r"^\[ep\s+(\d+)/(\d+)\]\s+(.*)$")
_SLOT_F1_RE = re.compile(
    r"Epoch\s+(\d+):\s+val_slot_f1_at_05.*?(?:to|=)\s*([\d.]+)\s*\(f1_max=([\d.]+)"
    r"(?:.*?hs_f1=([\d.]+))?(?:.*?he_f1=([\d.]+))?"
)
_VAL_SLOT_INLINE_RE = re.compile(r"val_slot_f1=([\d.]+)(?:\(([\d.]+)\))?")
_LR_RE = re.compile(r"\blr=([\d.eE+-]+)")
_SCALAR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("val_loss", re.compile(r"\bval_loss=([\d.]+)")),
    ("ema_val_loss", re.compile(r"\bema_val_loss=([\d.]+)")),
    ("val_nll", re.compile(r"\bval_nll=([\d.]+)")),
    ("tr_ce", re.compile(r"\btr_ce=([\d.]+)")),
    ("tr_loss", re.compile(r"\btr_loss=([\d.]+)")),
    ("loss", re.compile(r"\bloss=([\d.]+)")),
    ("ppl", re.compile(r"\bppl=([\d.]+)")),
    ("acc", re.compile(r"\bacc=([\d.]+)")),
    ("ema_acc", re.compile(r"\bema_acc=([\d.]+)")),
    ("top2", re.compile(r"\btop2=([\d.]+)")),
    ("macro_acc", re.compile(r"\bmacro_acc=([\d.]+)")),
    ("step_acc", re.compile(r"\bstep=([\d.]+)")),
    ("hold_acc", re.compile(r"\bhold=([\d.]+)")),
    ("kind", re.compile(r"\bkind=([\d.]+)")),
    ("ap_kind", re.compile(r"\bap_kind=([\d.]+)")),
    ("mg_kind", re.compile(r"\bmg_kind=([\d.]+)")),
    ("ap_hf1", re.compile(r"\bap_hf1=([\d.]+)")),
    ("ap_jf1", re.compile(r"\bap_jf1=([\d.]+)")),
    ("mg_hf1", re.compile(r"\bmg_hf1=([\d.]+)")),
    ("mg_jf1", re.compile(r"\bmg_jf1=([\d.]+)")),
    ("gpu_s", re.compile(r"\bgpu=([\d.]+)s")),
    ("data_s", re.compile(r"\bdata=([\d.]+)s")),
    ("val_s", re.compile(r"\bval=([\d.]+)s")),
    ("ep_s", re.compile(r"\(([\d.]+)s\s+data=")),
)


def infer_stage_from_name(run_name: str) -> str:
    """Infer pipeline stage tag from a generic run or experiment identifier.

    Args:
        run_name: Run directory name or log file stem.

    Returns:
        Normalized stage slug (`stage1`, `stage2a`, `stage2b`, `meta`,
        `verifier`, or `other`).
    """
    low = run_name.lower()
    if "stage2a" in low or "s2a_" in low or "bi_conformer" in low:
        return "stage2a"
    if (
        low.startswith(("s1_", "stage1_"))
        or "onset" in low
        or "axial" in low
        or "unet" in low
    ):
        return "stage1"
    if (
        low.startswith(("k4_", "s2_", "stage2_"))
        or "itgpt" in low
        or "ddcl" in low
        or "gla" in low
        or "deltanet" in low
        or "stage2b" in low
    ):
        return "stage2b"
    if "meta" in low or "stacker" in low or "slsqp" in low:
        return "meta"
    if "verifier" in low or "rloo" in low:
        return "verifier"
    return "other"


def extract_train_val(row: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract canonical `(train_loss, val_loss)` pair from a parsed epoch row.

    Args:
        row: Parsed epoch metric dictionary.

    Returns:
        Two-tuple of `(train_loss, val_loss)` floats or `None`.
    """
    tr = row.get("tr_ce", row.get("tr_loss", row.get("loss")))
    val = row.get("ema_val_loss", row.get("val_loss", row.get("val_nll")))
    tr_f = float(tr) if isinstance(tr, (int, float)) else None
    val_f = float(val) if isinstance(val, (int, float)) else None
    return tr_f, val_f


def parse_epochs_from_text(text: str) -> list[dict[str, Any]]:
    """Parse training epoch lines from a StepCOVNet log into ordered dicts.

    Args:
        text: Raw log text containing `[ep N/M]` and optional slot-F1 lines.

    Returns:
        Epoch metric dicts sorted ascending by epoch number.
    """
    epochs: dict[int, dict[str, Any]] = {}
    slot_f1_cache: dict[int, tuple[float, float, float | None, float | None]] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_sf = _SLOT_F1_RE.search(line)
        if m_sf:
            ep = int(m_sf.group(1))
            parsed_sf = (
                float(m_sf.group(2)),
                float(m_sf.group(3)),
                float(m_sf.group(4)) if m_sf.group(4) else None,
                float(m_sf.group(5)) if m_sf.group(5) else None,
            )
            slot_f1_cache[ep] = parsed_sf
            if ep in epochs:
                epochs[ep].setdefault("slot_f1_05", parsed_sf[0])
                epochs[ep].setdefault("slot_f1_max", parsed_sf[1])
                if parsed_sf[2] is not None:
                    epochs[ep].setdefault("hs_f1", parsed_sf[2])
                if parsed_sf[3] is not None:
                    epochs[ep].setdefault("he_f1", parsed_sf[3])
            continue

        m_ep = _EP_LINE_RE.match(line)
        if not m_ep:
            continue
        ep = int(m_ep.group(1))
        total = int(m_ep.group(2))
        rest = m_ep.group(3)
        row: dict[str, Any] = {"ep": ep, "total": total}
        for key, pat in _SCALAR_PATTERNS:
            mm = pat.search(rest)
            if mm:
                row[key] = float(mm.group(1))

        m_lr = _LR_RE.search(rest)
        if m_lr:
            with contextlib.suppress(ValueError):
                row["lr"] = float(m_lr.group(1))

        m_vsf = _VAL_SLOT_INLINE_RE.search(rest)
        if m_vsf:
            row["slot_f1_05"] = float(m_vsf.group(1))
            if m_vsf.group(2):
                row["slot_f1_max"] = float(m_vsf.group(2))

        if ep in slot_f1_cache:
            sf = slot_f1_cache[ep]
            row.setdefault("slot_f1_05", sf[0])
            row.setdefault("slot_f1_max", sf[1])
            if sf[2] is not None:
                row["hs_f1"] = sf[2]
            if sf[3] is not None:
                row["he_f1"] = sf[3]

        tr_f, val_f = extract_train_val(row)
        if tr_f is not None:
            row["train_loss"] = tr_f
        if val_f is not None:
            row["val_metric"] = val_f
        epochs[ep] = row

    return [epochs[k] for k in sorted(epochs)]


def analyze_overtrain(epochs: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect monotonic or wasted overfit tails from epoch validation curves.

    Args:
        epochs: Chronological list of parsed epoch dicts.

    Returns:
        Dictionary with `flag`, `best_ep`, `last_ep`, `total_ep`,
        `tail_waste_pct`, `val_delta`, `monotonic_tail`, and `label`.
    """
    points: list[tuple[int, int, float]] = []
    for row in epochs:
        _, val = extract_train_val(row)
        if val is not None:
            points.append((int(row["ep"]), int(row.get("total", row["ep"])), val))

    if len(points) < 4:
        return {
            "flag": False,
            "best_ep": points[0][0] if points else None,
            "last_ep": points[-1][0] if points else None,
            "total_ep": points[-1][1] if points else None,
            "tail_waste_pct": 0.0,
            "val_delta": 0.0,
            "monotonic_tail": False,
            "label": "",
        }

    best_idx = min(range(len(points)), key=lambda i: points[i][2])
    best_ep, _, best_val = points[best_idx]
    last_ep, total_ep, last_val = points[-1]
    tail = points[best_idx:]
    tail_steps = len(tail) - 1
    tail_waste_pct = round(100.0 * (last_ep - best_ep) / max(1, last_ep), 1)
    val_delta = round(last_val - best_val, 5)

    rises = sum(1 for i in range(1, len(tail)) if tail[i][2] > tail[i - 1][2])
    max_consec_rise = 0
    cur_rise = 0
    for i in range(1, len(tail)):
        if tail[i][2] > tail[i - 1][2]:
            cur_rise += 1
            max_consec_rise = max(max_consec_rise, cur_rise)
        else:
            cur_rise = 0

    rel_delta = val_delta / max(1e-6, best_val)
    monotonic_tail = max_consec_rise >= 5
    diverged = val_delta >= 0.01 and rel_delta >= 0.03
    prim_vals = [
        (int(r["ep"]), float(v))
        for r in epochs
        for v in (
            r.get(
                "slot_f1_max",
                r.get("slot_f1_05", r.get("ema_acc", r.get("acc"))),
            ),
        )
        if isinstance(v, (int, float))
    ]
    prim_improved = bool(
        prim_vals
        and max(prim_vals, key=lambda x: x[1])[0] > best_ep
        and max(prim_vals, key=lambda x: x[1])[1]
        > max((v for ep, v in prim_vals if ep <= best_ep), default=-1.0) + 1e-4
    )
    is_overfit = bool(
        diverged
        and not prim_improved
        and (
            monotonic_tail
            or (
                tail_steps >= 4
                and tail_waste_pct > 35.0
                and (rises / tail_steps) >= 0.7
            )
        )
    )
    label = (
        f"Best @ Ep {best_ep}/{total_ep} · "
        f"{int(round(tail_waste_pct))}% overfit tail · +{val_delta:.4f}"
        if is_overfit
        else ""
    )
    return {
        "flag": is_overfit,
        "best_ep": best_ep,
        "last_ep": last_ep,
        "total_ep": total_ep,
        "tail_waste_pct": tail_waste_pct,
        "val_delta": val_delta,
        "monotonic_tail": monotonic_tail,
        "label": label,
    }


def roofline_status(
    stage: str,
    accelerator: str,
    steady_gpu_s: float | None,
) -> dict[str, Any]:
    """Compare measured steady `gpu_s/ep` against generic StepCOVNet ceilings.

    Args:
        stage: Normalized stage tag (`stage1`, `stage2a`, `stage2b`, etc.).
        accelerator: Accelerator descriptor (e.g. `T4`, `L4`, `V5E1`, `Local`).
        steady_gpu_s: Steady-state seconds per epoch, or `None`.

    Returns:
        Dict with `budget_s`, `state` (`ok` | `warn` | `hot` | `unknown`),
        and `label`.
    """
    if steady_gpu_s is None:
        return {"budget_s": None, "state": "unknown", "label": ""}
    acc_low = accelerator.lower()
    if "tpu" in acc_low or "v5e" in acc_low:
        budget = 110.0
    elif stage == "stage1":
        budget = 60.0
    elif stage == "stage2a":
        budget = 140.0
    else:
        budget = 65.0
    state = (
        "ok"
        if steady_gpu_s <= budget
        else ("warn" if steady_gpu_s <= budget * 1.25 else "hot")
    )
    return {
        "budget_s": budget,
        "state": state,
        "label": f"{steady_gpu_s:.1f}s / {budget:.0f}s",
    }


def summarize_run_epochs(
    epochs: list[dict[str, Any]],
    val_metrics: dict[str, Any] | None = None,
    *,
    stage: str = "other",
    accelerator: str = "",
) -> dict[str, Any]:
    """Summarize best metrics, steady throughput, ETA, sparkline, and overtrain.

    Args:
        epochs: Parsed epoch dicts in ascending epoch order.
        val_metrics: Optional `val_metrics.json` dictionary.
        stage: Pipeline stage slug for roofline lookup.
        accelerator: Accelerator descriptor for roofline lookup.

    Returns:
        Flat summary dictionary merged into training run records.
    """
    val_pairs = [
        (int(e["ep"]), v)
        for e in epochs
        for v in (extract_train_val(e)[1],)
        if v is not None
    ]
    best_val_loss = min((v for _, v in val_pairs), default=None)
    best_ep = min(val_pairs, key=lambda x: x[1])[0] if val_pairs else None

    slot_f1s = [
        float(v)
        for e in epochs
        for v in (e.get("slot_f1_max", e.get("slot_f1_05")),)
        if isinstance(v, (int, float))
    ]
    best_slot_f1 = max(slot_f1s) if slot_f1s else None

    accs = [
        float(v)
        for e in epochs
        for v in (e.get("ema_acc", e.get("acc", e.get("kind"))),)
        if isinstance(v, (int, float))
    ]
    best_acc = max(accs) if accs else None

    gpu_times = [
        float(e["gpu_s"]) for e in epochs if isinstance(e.get("gpu_s"), (int, float))
    ]
    if len(gpu_times) >= 2:
        steady_gpu_s: float | None = round(sum(gpu_times[1:]) / len(gpu_times[1:]), 2)
    elif gpu_times:
        steady_gpu_s = round(gpu_times[0], 2)
    else:
        steady_gpu_s = None

    eta_min: float | None = None
    if epochs and steady_gpu_s is not None:
        last = epochs[-1]
        rem = max(0, int(last.get("total", 0)) - int(last.get("ep", 0)))
        if rem > 0:
            val_times = [
                float(e["val_s"])
                for e in epochs[1:]
                if isinstance(e.get("val_s"), (int, float))
            ]
            avg_val = sum(val_times) / len(val_times) if val_times else 0.0
            eta_min = round((rem * (steady_gpu_s + avg_val)) / 60.0, 1)

    if isinstance(val_metrics, dict):
        if best_val_loss is None:
            for key in ("best_ema_val_loss", "best_val_loss", "val_loss"):
                val = val_metrics.get(key)
                if isinstance(val, (int, float)):
                    best_val_loss = float(val)
                    break
        if best_slot_f1 is None:
            for key in ("best_slot_f1_max", "best_slot_f1_at_05", "val_slot_f1_max"):
                val = val_metrics.get(key)
                if isinstance(val, (int, float)):
                    best_slot_f1 = float(val)
                    break

    sparkline = [
        {
            "ep": int(e["ep"]),
            "tr": extract_train_val(e)[0],
            "val": extract_train_val(e)[1],
        }
        for e in epochs[-60:]
    ]
    return {
        "best_ep": best_ep,
        "best_val_loss": round(best_val_loss, 5) if best_val_loss is not None else None,
        "best_slot_f1": round(best_slot_f1, 5) if best_slot_f1 is not None else None,
        "best_acc": round(best_acc, 5) if best_acc is not None else None,
        "steady_gpu_s": steady_gpu_s,
        "eta_min": eta_min,
        "roofline": roofline_status(stage, accelerator, steady_gpu_s),
        "overtrain": analyze_overtrain(epochs),
        "sparkline": sparkline,
    }
