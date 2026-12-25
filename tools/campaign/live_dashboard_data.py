"""Disk artifact & telemetry loaders for the StepCOVNet live dashboard."""

from __future__ import annotations

import datetime
import json
import pathlib
import re
from typing import Any

DEFAULT_DEADLINE_ISO = "2026-12-08T21:28:00-06:00"
ID_BASELINE_NAME = "wave4_94v_plus2_post_cp0"
OOD_BASELINE_NAME = "ood_fraxtil_cute_v4_baseline"

_LOG_HEADER_RE = re.compile(
    r"^LOG:\s*(?P<path>\S+)\s*(?:\(age=(?P<age>\d+)s,\s*eps=(?P<eps>\d+)\))?(?P<stale>.*)$"
)
_EP_LINE_RE = re.compile(r"^\[ep\s+(\d+)/(\d+)\]\s*(.*)$")


_MILESTONE_CATALOG: tuple[tuple[str, str], ...] = (
    ("wave4_94v_plus2_post_cp0", "W4 · Session Baseline"),
    ("ood_fraxtil_cute_v4_baseline", "W4 · Session Baseline"),
    ("ood_fraxtil_cute_wave15c_kdv9", "W15c · KDv9 Selection"),
    ("wave16_s1_holdstruct10m", "W16 · Hold-Struct Stage-1"),
    ("wave17_s1_8m_w17", "W17 · 512d GLA + 8m S1"),
    ("wave17b_s1_8m_w17", "W17b · Hold-End Handoff"),
    ("ood_fraxtil_cute_wave17b", "W17b · Hold-End Handoff"),
    ("wave18_s1_8m_w17", "W18 · Dual-SSL Stage-2"),
    ("ood_fraxtil_cute_wave18_s2", "W18 · Dual-SSL Stage-2"),
    ("wave18c_s1_8m_w17", "W18c · Dual-SSL 3072u DDCL"),
    ("ood_fraxtil_cute_wave18c", "W18c · Dual-SSL 3072u DDCL"),
    ("wave19b_beatv2", "W19b · Beat Tracker v2"),
    ("ood_fraxtil_cute_wave19b", "W19b · Beat Tracker v2"),
    ("wave19d_beatv2", "W19d · Balanced KDv10 + Jitter"),
    ("ood_fraxtil_cute_wave19d", "W19d · Balanced KDv10 + Jitter"),
    ("wave20b_beatv3", "W20b · Beat v3 + W18 S1"),
    ("ood_fraxtil_cute_wave20b", "W20b · Beat v3 + W18 S1"),
    ("wave20d_beatv3", "W20d · 4-Family KDv10"),
    ("ood_fraxtil_cute_wave20d", "W20d · 4-Family KDv10"),
    ("wave21a_beatv3", "W21a · 4-Family KDv11"),
    ("ood_fraxtil_cute_wave21a_beatv3", "W21a · 4-Family KDv11"),
    ("wave21b_beatv3", "W21b · Tri-SSL Stage-1 (10m)"),
    ("ood_fraxtil_cute_wave21b", "W21b · Tri-SSL Stage-1 (10m)"),
    ("wave22a_pivot12", "W22a · ExpBias + Subslot Pivot"),
    ("ood_fraxtil_cute_wave22a", "W22a · ExpBias + Subslot Pivot"),
    ("wave23b_pivot4b_beathmm", "W23b · Beat-HMM Record"),
    ("ood_fraxtil_cute_wave23b", "W23b · Beat-HMM (OOD HoldF1/KindAcc Record)"),
    ("wave23h_s1_12mkdv9", "W23h · Eval-SS3 + 12m KDv9"),
    ("ood_fraxtil_cute_wave23h", "W23h · Eval-SS3 (OOD K4Acc Record)"),
    ("wave24_final", "W24 · Final 4-Family Eval-SS4"),
    ("wave24_closeout", "W24 · Final 3-Mode Closeout Champion"),
    ("ood_fraxtil_cute_wave24", "W24 · Final Blind OOD (Fraxtil Cute)"),
    ("ood_sweet_arrows_v3_wave24", "W24 · Final Blind OOD (Sweet Arrows v3)"),
)


def human_wave_title(name: str) -> str:
    """Return a clean, concise human-readable title for an E2E wave."""
    for prefix, title in _MILESTONE_CATALOG:
        if name.startswith(prefix):
            return title
    s = name
    for prefix in ("ood_fraxtil_cute_", "ood_sweet_arrows_", "ood_"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    m = re.match(r"wave(\d+[a-z]?)[_-]?(.*)", s)
    if m:
        w = f"W{m.group(1)}"
        rest = m.group(2).replace("_", " ").strip()
        tags = []
        if "expbias" in rest or "evalss" in rest or "pivot" in rest:
            tags.append("ExpBias/Eval-SS")
        if "beathmm" in rest:
            tags.append("Beat-HMM")
        if "subslot" in rest:
            tags.append("Subslot")
        if "trissl" in rest:
            tags.append("Tri-SSL")
        if "kdv12" in rest:
            tags.append("KDv12")
        elif "kdv11" in rest:
            tags.append("KDv11")
        elif "kdv10" in rest:
            tags.append("KDv10")
        if "beatv3" in rest:
            tags.append("Beat v3")
        elif "beatv2" in rest:
            tags.append("Beat v2")
        if "cal" in rest and not tags:
            tags.append("Calibration")
        return f"{w} · {' + '.join(tags)}" if tags else w
    return s.replace("_", " ")


def human_lane_title(run_name: str) -> str:
    """Return a concise readable title for a Colab training run."""
    if not run_name or run_name == "idle":
        return "Idle"
    s = run_name.lower()
    stage = "Stage-1" if s.startswith(("s1_", "stage1_")) else "Stage-2"
    arch = ""
    for key, lbl in (
        ("bigla_conformer", "BiGLA-Conformer"),
        ("unet_deltanet", "UNet-DeltaNet"),
        ("axial2d", "Axial-2D"),
        ("conformer", "Conformer"),
        ("deltanet", "DeltaNet 512d"),
        ("gla", "GLA 512d"),
        ("ddcl_attn2", "DDCL-Attn2"),
        ("ddcl", "DDCL 3072u"),
        ("itgpt", "ITGPT 512d"),
    ):
        if key in s:
            arch = lbl
            break
    feats = []
    if "evalss" in s:
        feats.append("Eval-SS + ExpBias")
    elif "expbias" in s:
        feats.append("ExpBias + HoldSpan")
    if "subslot" in s:
        feats.append("Subslot + Salience")
    if "tri_ssl" in s:
        feats.append("Tri-SSL")
    elif "dual_ssl" in s:
        feats.append("Dual-SSL")
    elif "omar_muq" in s:
        feats.append("OMAR+MuQ")
    if "kdv12" in s:
        feats.append("KDv12")
    elif "kdv11" in s:
        feats.append("KDv11")
    elif "kdv9" in s:
        feats.append("KDv9")
    parts = [p for p in (stage, arch) if p]
    head = " ".join(parts)
    return f"{head} · {' / '.join(feats)}" if feats else head


def short_wave_label(name: str) -> str:
    """Turn an experiment directory name into a compact wave label."""
    s = name
    for prefix in ("ood_fraxtil_cute_", "ood_sweet_arrows_", "ood_"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    if s.startswith("wave4_94v_plus2_post_cp0"):
        return "W4 base" if s == "wave4_94v_plus2_post_cp0" else "W4 " + s[25:33]
    if s.startswith("v4_baseline"):
        return "W4 base"
    m = re.match(r"wave(\d+[a-z]?)", s)
    if m:
        return f"W{m.group(1)}"
    return s[:14]


def extract_run_record(eval_path: pathlib.Path) -> dict[str, Any] | None:
    """Parse one ``eval_e2e.json`` file into a flat summary dict."""
    try:
        raw = json.loads(eval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    name = eval_path.parent.name
    modes = raw.get("modes", {})
    e2e = modes.get("e2e")
    if not isinstance(e2e, dict) or "e2e_score" not in e2e:
        return None
    n_songs = int(e2e.get("n_songs", raw.get("n_songs", 0)) or 0)
    n_charts = int(e2e.get("n_charts", raw.get("n_charts", 0)) or 0)
    is_ood = name.startswith("ood_")
    is_extra_ood = is_ood and not name.startswith("ood_fraxtil_cute_")
    if not is_ood and n_songs < 35:
        return None
    if is_ood and n_songs < 10:
        return None
    if "speed2_" in name:
        return None
    mtime = eval_path.stat().st_mtime
    started = str(raw.get("started_utc") or "")
    return {
        "name": name,
        "title": human_wave_title(name),
        "label": short_wave_label(name),
        "is_ood": is_ood,
        "is_extra_ood": is_extra_ood,
        "started_utc": started,
        "mtime": mtime,
        "n_songs": n_songs,
        "n_charts": n_charts,
        "e2e_score": float(e2e.get("e2e_score", 0.0)),
        "ev_f1_20ms": float(e2e.get("ev_f1_20ms", 0.0)),
        "ev_f1_50ms": float(e2e.get("ev_f1_50ms", 0.0)),
        "matched_note_kind_acc": float(e2e.get("matched_note_kind_acc", 0.0)),
        "matched_hold_f1": float(e2e.get("matched_hold_f1", 0.0)),
        "matched_jump_f1": float(e2e.get("matched_jump_f1", 0.0)),
        "matched_k4_arrow_acc": float(e2e.get("matched_k4_arrow_acc", 0.0)),
        "density_cal": float(e2e.get("density_cal", 0.0)),
        "density_ratio": float(e2e.get("density_ratio", 0.0)),
        "style_match": float(e2e.get("style_match", 0.0)),
        "arrow_dist_match": float(e2e.get("arrow_dist_match", 0.0)),
        "note_kind_dist_match": float(e2e.get("note_kind_dist_match", 0.0)),
        "sec_per_chart": float(e2e.get("sec_per_chart", 0.0)),
        "n_violations": int(e2e.get("n_violations", 0)),
        "sm_tick_collisions": int(e2e.get("sm_tick_collisions", 0)),
        "pack_monotonicity_rate": float(e2e.get("pack_monotonicity_rate", 1.0)),
        "guardrails_pass": bool(e2e.get("guardrails_pass", False)),
    }


def load_e2e_runs(
    repo_root: pathlib.Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan ``experiments/e2e/*/eval_e2e.json`` -> ``(id_runs, ood_runs, extra_ood_runs)``."""
    e2e_root = repo_root / "experiments" / "e2e"
    id_runs: list[dict[str, Any]] = []
    ood_runs: list[dict[str, Any]] = []
    extra_ood_runs: list[dict[str, Any]] = []
    if not e2e_root.is_dir():
        return id_runs, ood_runs, extra_ood_runs
    for eval_path in e2e_root.glob("*/eval_e2e.json"):
        rec = extract_run_record(eval_path)
        if rec is None:
            continue
        if rec["is_extra_ood"]:
            extra_ood_runs.append(rec)
        elif rec["is_ood"]:
            ood_runs.append(rec)
        else:
            id_runs.append(rec)

    def _sort_key(r: dict[str, Any]) -> tuple[str, float]:
        return (str(r["started_utc"] or ""), float(r["mtime"]))

    id_runs.sort(key=_sort_key)
    ood_runs.sort(key=_sort_key)
    extra_ood_runs.sort(key=_sort_key)
    return id_runs, ood_runs, extra_ood_runs


def load_burn(repo_root: pathlib.Path) -> dict[str, Any]:
    """Load latest swarm burn telemetry from ``_tmp/latest_burn.json``."""
    p = repo_root / "_tmp" / "latest_burn.json"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        totals = raw.get("totals", {})
        return {
            "until_utc": raw.get("until_utc", ""),
            "calls_per_hr": float(totals.get("calls_per_hr", 0.0)),
            "eq_per_hr": float(totals.get("eq_per_hr", 0.0)),
            "cache_hit_pct": float(totals.get("cache_hit_pct", 0.0)),
            "warnings": list(raw.get("warnings", [])),
        }
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def load_meta_latest(repo_root: pathlib.Path) -> dict[str, Any]:
    """Load the most recent entry from ``_tmp/meta_history.jsonl``."""
    p = repo_root / "_tmp" / "meta_history.jsonl"
    if not p.is_file():
        return {}
    try:
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return {}
        return json.loads(lines[-1])
    except (OSError, json.JSONDecodeError):
        return {}


def parse_colab_probe(stdout: str) -> list[dict[str, Any]]:
    """Parse ``scripts/colab_probe.sh`` output into per-tier lane dicts."""
    lanes: list[dict[str, Any]] = []
    current_tier: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        if current_tier is None:
            return
        run_name = "idle"
        age_sec: int | None = None
        eps_done = 0
        eps_total: int | None = None
        stale = False
        last_ep = ""
        exited = False
        for line in buf:
            s = line.strip()
            m_hdr = _LOG_HEADER_RE.match(s)
            if m_hdr:
                parts = pathlib.Path(m_hdr.group("path")).parts
                if len(parts) >= 2:
                    run_name = parts[-2]
                if m_hdr.group("age") is not None:
                    age_sec = int(m_hdr.group("age"))
                if m_hdr.group("eps") is not None:
                    eps_done = int(m_hdr.group("eps"))
                stale = "STALE-LOG-WARN" in (m_hdr.group("stale") or "")
            m_ep = _EP_LINE_RE.match(s)
            if m_ep:
                eps_done = max(eps_done, int(m_ep.group(1)))
                eps_total = int(m_ep.group(2))
                last_ep = s
            if "Training exit code:" in s:
                exited = True
                last_ep = s
        status = (
            "done"
            if exited
            else ("stale" if stale else ("running" if run_name != "idle" else "idle"))
        )
        val_loss = ""
        m_vl = re.search(r"val_loss=([0-9.]+)", last_ep)
        if m_vl:
            val_loss = f"val_loss {m_vl.group(1)}"
        m_f1 = re.search(r"val_slot_f1=([0-9.]+)", last_ep)
        if m_f1:
            val_loss = f"{val_loss} · F1 {m_f1.group(1)}".strip(" ·")
        m_sec = re.search(r"gpu=([0-9.]+)s", last_ep)
        speed = f"{float(m_sec.group(1)):.0f}s/ep" if m_sec else ""
        summary_bits = [b for b in (val_loss, speed) if b]
        lanes.append(
            {
                "tier": current_tier.upper(),
                "run_name": run_name,
                "title": human_lane_title(run_name),
                "status": status,
                "age_sec": age_sec,
                "eps_done": eps_done,
                "eps_total": eps_total,
                "summary": " · ".join(summary_bits)
                if summary_bits
                else ("Completed" if exited else "Idle / retired"),
                "last_ep": last_ep,
            }
        )

    for raw_line in stdout.splitlines():
        m_sec = re.match(r"^===\s*(\w+)\s*===$", raw_line.strip())
        if m_sec:
            _flush()
            current_tier = m_sec.group(1)
            buf = []
        else:
            buf.append(raw_line)
    _flush()
    return lanes


def _extract_milestones(runs: list[dict[str, Any]], suite: str) -> list[dict[str, Any]]:
    """Return chronological runs setting new high-water marks in E2E or Hold F1."""
    out: list[dict[str, Any]] = []
    best_e2e = -1.0
    best_hold = -1.0
    for idx, r in enumerate(runs):
        e2e = float(r["e2e_score"])
        hold = float(r["matched_hold_f1"])
        is_base = idx == 0
        e2e_gain = e2e - best_e2e if best_e2e >= 0 else 0.0
        hold_gain = hold - best_hold if best_hold >= 0 else 0.0
        if is_base or e2e_gain >= 0.0005 or hold_gain >= 0.015:
            reasons = []
            if is_base:
                reasons.append("Baseline")
            else:
                if e2e_gain >= 0.0005:
                    reasons.append(f"E2E +{round(e2e_gain * 10000)} bps")
                if hold_gain >= 0.015:
                    reasons.append(f"Hold +{(hold_gain * 100):.1f} pp")
            best_e2e = max(best_e2e, e2e)
            best_hold = max(best_hold, hold)
            out.append(
                {
                    "suite": suite,
                    "name": r["name"],
                    "title": r["title"],
                    "label": r["label"],
                    "started_utc": r["started_utc"],
                    "mtime": r["mtime"],
                    "e2e_score": e2e,
                    "matched_hold_f1": hold,
                    "matched_note_kind_acc": float(r["matched_note_kind_acc"]),
                    "reason": " · ".join(reasons),
                }
            )
    return out


def build_state_payload(
    repo_root: pathlib.Path,
    *,
    deadline_iso: str,
    lanes: list[dict[str, Any]] | None = None,
    lanes_updated_utc: str = "",
) -> dict[str, Any]:
    """Assemble live JSON payload from disk artifacts and Colab probe snapshot."""
    id_runs, ood_runs, extra_ood_runs = load_e2e_runs(repo_root)
    id_base = next(
        (r for r in id_runs if r["name"] == ID_BASELINE_NAME),
        id_runs[0] if id_runs else None,
    )
    ood_base = next(
        (r for r in ood_runs if r["name"] == OOD_BASELINE_NAME),
        ood_runs[0] if ood_runs else None,
    )
    id_latest = id_runs[-1] if id_runs else None
    ood_latest = ood_runs[-1] if ood_runs else None

    milestones = sorted(
        _extract_milestones(ood_runs, "OOD") + _extract_milestones(id_runs, "ID"),
        key=lambda m: (m["started_utc"] or "", m["mtime"]),
    )
    burn = load_burn(repo_root)
    meta = load_meta_latest(repo_root)
    axis_latest = meta.get("axis_latest", {}) if isinstance(meta, dict) else {}

    upstream_and_hw = [
        {
            "name": "Stage-1 Ensemble BCE",
            "base": 0.10446,
            "now": 0.10364,
            "min": 0.0,
            "max": 0.15,
            "invert": True,
            "unit": "nll5",
        },
        {
            "name": "Stage-1 24th-Note F1",
            "base": 0.5624,
            "now": 0.6285,
            "min": 0.0,
            "max": 1.0,
            "invert": False,
            "unit": "pct",
        },
        {
            "name": "Stage-2 MetaStacker NLL",
            "base": 0.80765,
            "now": 0.80450,
            "min": 0.0,
            "max": 1.0,
            "invert": True,
            "unit": "nll5",
        },
        {
            "name": "Stage-1 GPU Speed",
            "base": 184.1,
            "now": float(axis_latest.get("train_gpu_stage1_steady_s_ep", 34.2)),
            "min": 0.0,
            "max": 200.0,
            "invert": True,
            "unit": "sec",
        },
        {
            "name": "Stage-2 TPU Speed",
            "base": 98.8,
            "now": float(axis_latest.get("train_tpu_stage2_steady_s_ep", 40.9)),
            "min": 0.0,
            "max": 110.0,
            "invert": True,
            "unit": "sec",
        },
        {
            "name": "Stage-2 GPU Speed",
            "base": 64.7,
            "now": float(axis_latest.get("train_gpu_stage2_steady_s_ep", 57.1)),
            "min": 0.0,
            "max": 75.0,
            "invert": True,
            "unit": "sec",
        },
        {
            "name": "Swarm Token Burn",
            "base": 13.3,
            "now": round(float(burn.get("eq_per_hr", 2_640_000.0)) / 1e6, 2),
            "min": 0.0,
            "max": 15.0,
            "invert": True,
            "unit": "meq",
        },
    ]

    return {
        "server_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "deadline_iso": deadline_iso,
        "id_baseline": id_base,
        "id_latest": id_latest,
        "ood_baseline": ood_base,
        "ood_latest": ood_latest,
        "id_runs": id_runs,
        "ood_runs": ood_runs,
        "extra_ood_runs": extra_ood_runs,
        "milestones": milestones,
        "burn": burn,
        "meta": {
            "ts_utc": meta.get("ts_utc", ""),
            "meta_warnings": meta.get("meta_warnings", []),
            "top3_roi_axes": meta.get("top3_roi_axes", []),
        },
        "lanes": list(lanes or []),
        "lanes_updated_utc": lanes_updated_utc,
        "upstream_and_hw": upstream_and_hw,
    }
