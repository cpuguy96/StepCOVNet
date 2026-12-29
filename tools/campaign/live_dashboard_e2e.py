"""Disk-verified E2E evaluation, Blind OOD firewall, and per-song diff loaders."""

from __future__ import annotations

import json
import pathlib
import re
import time
from typing import Any

_OOD_SEGMENT_RE = re.compile(r"(?:^|[/\\._-])ood(?:$|[/\\._-])")

_IGNORED_AGG_KEYS: frozenset[str] = frozenset(
    {
        "per_song",
        "worst_songs",
        "by_difficulty",
        "by_bundle",
        "by_gt_hs_slice",
        "seeds",
    }
)

_DIFF_METRIC_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("e2e_score", "Overall E2E", "bps", False),
    ("ev_f1_20ms", "evF1@20ms", "bps", False),
    ("ev_f1_50ms", "evF1@50ms", "bps", False),
    ("matched_note_kind_acc", "Note Kind", "bps", False),
    ("matched_k4_arrow_acc", "K4 Arrow", "bps", False),
    ("arrow_dist_match", "Arrow JSD", "bps", False),
    ("style_match", "Style", "bps", False),
    ("matched_hold_f1", "Hold F1", "bps", False),
    ("matched_jump_f1", "Jump F1", "bps", False),
    ("density_cal", "Density Cal", "bps", False),
    ("density_ratio", "Density Ratio", "ratio", False),
    ("n_violations", "Violations", "int", True),
    ("sm_tick_collisions", "SM Collisions", "int", True),
    ("pack_monotonicity_rate", "Monotonicity", "bps", False),
    ("sec_per_chart", "Decode s/ch", "sec", True),
)

_SONG_DRIVER_KEYS: tuple[tuple[str, str], ...] = (
    ("ev_f1_20ms", "evF1@20"),
    ("matched_note_kind_acc", "Kind"),
    ("matched_hold_f1", "Hold"),
    ("matched_jump_f1", "Jump"),
    ("matched_k4_arrow_acc", "K4"),
    ("style_match", "Style"),
    ("arrow_dist_match", "ArrowJSD"),
)


def _safe_mtime(path: pathlib.Path) -> float:
    """Return file mtime in seconds, or ``0.0`` if the file vanished."""
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return 0.0


def is_blind_ood_name(name: str) -> bool:
    """Return True if a report path/name belongs to a Blind OOD evaluation suite.

    Args:
        name: Report filename, stem, or parent directory name.

    Returns:
        True when the identifier marks a blind OOD suite.
    """
    low = name.lower()
    return bool(
        _OOD_SEGMENT_RE.search(low)
        or "blind" in low
        or "sweet_arrows" in low
        or "sweet3" in low
        or "fraxtil_cute" in low
        or "_cute" in low
    )


def infer_suite_name(label: str) -> str:
    """Infer evaluation suite tag (`fast`, `allpad`, `id_mg`, `ood`, `general`) from a label.

    Args:
        label: Report label or relative path.

    Returns:
        Suite tag string.
    """
    low = label.lower()
    if is_blind_ood_name(low):
        return "ood"
    if "_fast" in low or low.startswith("fast_") or "baseline_fast" in low:
        return "fast"
    if "id_mg" in low or "multigenre" in low:
        return "id_mg"
    if "allpad" in low:
        return "allpad"
    return "general"


_KEEP_SONG_KEYS: tuple[str, ...] = (
    "e2e_score",
    "ev_f1_20ms",
    "ev_f1_50ms",
    "matched_note_kind_acc",
    "matched_k4_arrow_acc",
    "matched_hold_f1",
    "matched_jump_f1",
    "density_ratio",
    "density_cal",
    "style_match",
    "arrow_dist_match",
    "n_violations",
    "sm_tick_collisions",
    "doublestep_rate",
    "fast_jack_rate",
    "n_charts",
)


def _extract_per_song_map(raw_per_song: Any) -> dict[str, dict[str, Any]]:
    """Normalize dict- or list-shaped ``per_song`` payloads into ``{song_key: metrics}``."""
    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_per_song, dict):
        items = [(str(k), v) for k, v in raw_per_song.items() if isinstance(v, dict)]
    elif isinstance(raw_per_song, list):
        for entry in raw_per_song:
            if not isinstance(entry, dict):
                continue
            skey = str(
                entry.get("song_key")
                or entry.get("song")
                or entry.get("song_name")
                or entry.get("title")
                or entry.get("name")
                or ""
            )
            if skey:
                items.append((skey, entry))
    out: dict[str, dict[str, Any]] = {}
    for skey, row in items:
        slim: dict[str, Any] = {}
        for mk in _KEEP_SONG_KEYS:
            val = row.get(mk)
            if isinstance(val, (bool, int)):
                slim[mk] = val
            elif isinstance(val, float):
                slim[mk] = round(val, 5)
        if "e2e_score" not in slim and "ev_f1_20ms" in slim:
            slim["e2e_score"] = slim["ev_f1_20ms"]
        out[skey] = slim
    return out


def _extract_mode_scalars(agg: dict[str, Any]) -> dict[str, Any]:
    """Extract scalar aggregate metrics and compact worst-song preview.

    Args:
        agg: Mode dictionary (or nested `aggregate` dict).

    Returns:
        Scalar metrics dictionary.
    """
    scalars: dict[str, Any] = {}
    for k, v in agg.items():
        if k in _IGNORED_AGG_KEYS:
            continue
        if isinstance(v, (bool, int)):
            scalars[k] = v
        elif isinstance(v, float):
            scalars[k] = round(v, 6)
        elif k == "guardrail_failures" and isinstance(v, list):
            scalars[k] = [str(x) for x in v[:10]]
    worst = agg.get("worst_songs")
    if isinstance(worst, list):
        scalars["_worst_songs"] = [
            {
                "song": str(
                    w.get("song_key")
                    or w.get("song")
                    or w.get("song_name")
                    or w.get("title")
                    or w.get("name")
                    or "unknown"
                ),
                "e2e_score": round(float(w["e2e_score"]), 4)
                if isinstance(w.get("e2e_score"), (int, float))
                else None,
                "ev_f1_20ms": round(float(w["ev_f1_20ms"]), 4)
                if isinstance(w.get("ev_f1_20ms"), (int, float))
                else None,
            }
            for w in worst[:5]
            if isinstance(w, dict)
        ]
    return scalars


def load_e2e_report_file(
    path: pathlib.Path,
    repo_root: pathlib.Path,
    *,
    kind: str,
    include_per_song: bool = False,
) -> dict[str, Any] | None:
    """Parse one E2E JSON file into a normalized mission-control report dict.

    Args:
        path: Path to E2E JSON artifact.
        repo_root: Repository root for computing relative path and ID.
        kind: Origin category (`baseline`, `candidate`, `saved`, `ood`).
        include_per_song: Whether to attach the full `per_song` dictionary.

    Returns:
        Normalized report dictionary or `None` if unreadable/invalid.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("modes"), dict):
        return None

    modes_out: dict[str, Any] = {}
    per_song_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for mname, mval in raw["modes"].items():
        if not isinstance(mval, dict):
            continue
        agg = mval.get("aggregate", mval)
        if not isinstance(agg, dict):
            continue
        modes_out[mname] = _extract_mode_scalars(agg)
        if include_per_song and "per_song" in agg:
            per_song_by_mode[mname] = _extract_per_song_map(agg["per_song"])

    e2e = modes_out.get("e2e")
    if not isinstance(e2e, dict) or "e2e_score" not in e2e:
        return None

    rel = str(path.relative_to(repo_root))
    parent_name = path.parent.name
    label = (
        f"{parent_name}/{path.stem}"
        if parent_name not in ("_tmp", "e2e")
        else path.stem
    )
    is_ood = is_blind_ood_name(rel) or is_blind_ood_name(label)
    suite = "ood" if is_ood else infer_suite_name(label)
    if is_ood:
        kind = "ood"
    elif "baseline" in label.lower():
        kind = "baseline"

    mtime_ts = _safe_mtime(path)
    rec: dict[str, Any] = {
        "id": rel,
        "kind": kind,
        "suite": suite,
        "is_ood": is_ood,
        "label": label,
        "run_name": str(raw.get("run_name") or path.stem),
        "path": rel,
        "started_utc": str(raw.get("started_utc") or ""),
        "mtime": time.strftime("%H:%M:%S", time.localtime(mtime_ts)),
        "mtime_ts": mtime_ts,
        "n_songs": int(e2e.get("n_songs", raw.get("n_songs", 0)) or 0),
        "n_charts": int(e2e.get("n_charts", raw.get("n_charts", 0)) or 0),
        "e2e_score": float(e2e.get("e2e_score", 0.0)),
        "guardrails_pass": bool(e2e.get("guardrails_pass", False)),
        "has_per_song": bool(
            isinstance(
                (raw["modes"]["e2e"].get("aggregate", raw["modes"]["e2e"])).get(
                    "per_song"
                ),
                (dict, list),
            )
        ),
        "modes": modes_out,
    }
    if include_per_song:
        rec["per_song"] = per_song_by_mode.get("e2e", {})
    return rec


def load_e2e_reports(
    repo_root: pathlib.Path,
    *,
    max_reports: int = 36,
) -> dict[str, Any]:
    """Scan ``_tmp/e2e_*.json`` and ``experiments/e2e/*/*.json`` with Blind OOD separation.

    Args:
        repo_root: Repository root directory.
        max_reports: Maximum non-OOD + OOD reports to return.

    Returns:
        Dict with `reports` (all), `id_reports` (General-ID only), `ood_reports`
        (Blind OOD firewall-tagged), `baselines_by_suite`, and `trajectory`.
    """
    candidates: list[tuple[str, pathlib.Path]] = []
    tmp_dir = repo_root / "_tmp"
    if tmp_dir.is_dir():
        for p in sorted(tmp_dir.glob("e2e_*.json"), key=_safe_mtime, reverse=True)[:16]:
            candidates.append(("candidate", p))

    e2e_root = repo_root / "experiments" / "e2e"
    if e2e_root.is_dir():
        all_saved = sorted(e2e_root.glob("*/*.json"), key=_safe_mtime, reverse=True)
        baselines = [
            p
            for p in all_saved
            if "baseline" in p.parent.name.lower() or "baseline" in p.stem.lower()
        ][:8]
        for p in baselines:
            candidates.append(("baseline", p))
        for p in all_saved[:30]:
            candidates.append(("saved", p))

    reports: list[dict[str, Any]] = []
    seen: set[str] = set()
    for kind, path in candidates:
        if len(reports) >= max_reports:
            break
        rel = str(path.relative_to(repo_root))
        if rel in seen:
            continue
        seen.add(rel)
        rec = load_e2e_report_file(path, repo_root, kind=kind, include_per_song=False)
        if rec is not None:
            reports.append(rec)

    id_reports = [r for r in reports if not r["is_ood"]]
    ood_reports = [r for r in reports if r["is_ood"]]

    baselines_by_suite: dict[str, dict[str, Any]] = {}
    for suite in sorted({str(r["suite"]) for r in id_reports}):
        suite_rows = [r for r in id_reports if r["suite"] == suite]
        explicit = [r for r in suite_rows if r["kind"] == "baseline"]
        if explicit:
            explicit.sort(key=lambda r: float(r["mtime_ts"]), reverse=True)
            baselines_by_suite[suite] = explicit[0]
        else:
            suite_rows.sort(key=lambda r: (str(r["started_utc"]), float(r["mtime_ts"])))
            baselines_by_suite[suite] = suite_rows[0]

    # Chronological General-ID trajectory (strictly excludes Blind OOD)
    trajectory = sorted(
        id_reports,
        key=lambda r: (str(r["started_utc"] or ""), float(r["mtime_ts"])),
    )
    for item in trajectory:
        base = baselines_by_suite.get(item["suite"], item)
        item["delta_bps"] = round((item["e2e_score"] - base["e2e_score"]) * 10000, 1)
        item["baseline_id"] = base["id"]

    return {
        "reports": reports,
        "id_reports": id_reports,
        "ood_reports": ood_reports,
        "baselines_by_suite": {k: v["id"] for k, v in baselines_by_suite.items()},
        "trajectory": trajectory,
    }


def _resolve_repo_json(repo_root: pathlib.Path, rel: str) -> pathlib.Path | None:
    """Resolve a repo-relative JSON path inside ``repo_root`` (allowing symlinked ``experiments/e2e``)."""
    if not rel or ".." in rel or "\x00" in rel or rel.startswith(("/", "\\")):
        return None
    logical_p = repo_root / rel
    try:
        cand_p = logical_p.resolve()
        allowed_roots = [repo_root.resolve()]
        e2e_dir = repo_root / "experiments" / "e2e"
        if e2e_dir.exists():
            allowed_roots.append(e2e_dir.resolve())
        if not any(cand_p.is_relative_to(r) for r in allowed_roots):
            return None
        return logical_p if cand_p.is_file() else None
    except (ValueError, OSError):
        return None


def compute_e2e_diff(
    repo_root: pathlib.Path, base_rel: str, cand_rel: str
) -> dict[str, Any] | None:
    """Compute metric delta bars and matched per-song diffs for two E2E JSON reports.

    Args:
        repo_root: Repository root directory.
        base_rel: Repo-relative path to baseline E2E JSON.
        cand_rel: Repo-relative path to candidate E2E JSON.

    Returns:
        Structured diff payload or `None` if either path is invalid.
    """
    base_p = _resolve_repo_json(repo_root, base_rel)
    cand_p = _resolve_repo_json(repo_root, cand_rel)
    if base_p is None or cand_p is None:
        return None
    base = load_e2e_report_file(
        base_p, repo_root, kind="baseline", include_per_song=True
    )
    cand = load_e2e_report_file(
        cand_p, repo_root, kind="candidate", include_per_song=True
    )
    if base is None or cand is None:
        return None

    b_e2e, c_e2e = base["modes"].get("e2e", {}), cand["modes"].get("e2e", {})
    metric_deltas: list[dict[str, Any]] = []
    for key, label, unit, invert in _DIFF_METRIC_SPECS:
        bv, cv = b_e2e.get(key), c_e2e.get(key)
        if not isinstance(bv, (int, float)) or not isinstance(cv, (int, float)):
            continue
        diff = float(cv) - float(bv)
        metric_deltas.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "invert": invert,
                "base": round(float(bv), 5),
                "cand": round(float(cv), 5),
                "delta": round(diff, 5),
                "delta_display": round(diff * 10000.0, 2)
                if unit == "bps"
                else round(diff, 4),
                "good": diff <= 0.0 if invert else diff >= 0.0,
            }
        )

    b_songs: dict[str, dict[str, Any]] = base.get("per_song", {})
    c_songs: dict[str, dict[str, Any]] = cand.get("per_song", {})
    per_song_diffs: list[dict[str, Any]] = []
    for skey in sorted(set(b_songs).intersection(c_songs)):
        bs, cs = b_songs[skey], c_songs[skey]
        be, ce = float(bs.get("e2e_score", 0.0)), float(cs.get("e2e_score", 0.0))
        driver_label, worst_delta = "neutral", 0.0
        for dk, dlbl in _SONG_DRIVER_KEYS:
            if isinstance(bs.get(dk), (int, float)) and isinstance(
                cs.get(dk), (int, float)
            ):
                dd = float(cs[dk]) - float(bs[dk])
                if abs(dd) > abs(worst_delta):
                    worst_delta = dd
                    driver_label = (
                        f"{dlbl} {'+' if dd >= 0 else ''}{round(dd * 10000)}b"
                    )
        per_song_diffs.append(
            {
                "song_key": skey,
                "base_e2e": round(be, 4),
                "cand_e2e": round(ce, 4),
                "delta_bps": round((ce - be) * 10000.0, 1),
                "driver": driver_label,
                "base_metrics": bs,
                "cand_metrics": cs,
            }
        )

    per_song_diffs.sort(key=lambda r: float(r["delta_bps"]))
    wins = sum(1 for r in per_song_diffs if float(r["delta_bps"]) > 0.5)
    losses = sum(1 for r in per_song_diffs if float(r["delta_bps"]) < -0.5)
    return {
        "baseline": {k: v for k, v in base.items() if k != "per_song"},
        "candidate": {k: v for k, v in cand.items() if k != "per_song"},
        "metric_deltas": metric_deltas,
        "per_song_diffs": per_song_diffs,
        "summary": {
            "matched_songs": len(per_song_diffs),
            "wins": wins,
            "losses": losses,
            "ties": len(per_song_diffs) - wins - losses,
            "e2e_delta_bps": round((cand["e2e_score"] - base["e2e_score"]) * 10000, 1),
        },
    }


def load_meta_reports(
    repo_root: pathlib.Path, *, limit: int = 16
) -> list[dict[str, Any]]:
    """Load MetaStacker OOF JSON artifacts from ``experiments/meta/*_oof.json``.

    Args:
        repo_root: Repository root directory.
        limit: Maximum number of newest reports to return.

    Returns:
        List of MetaStacker OOF summary dicts sorted newest first.
    """
    meta_dir = repo_root / "experiments" / "meta"
    out: list[dict[str, Any]] = []
    if not meta_dir.is_dir():
        return out
    for path in sorted(meta_dir.glob("*_oof.json"), key=_safe_mtime, reverse=True)[
        :limit
    ]:
        try:
            d = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(d, dict):
            continue
        raw_base_m = d.get("base_metrics")
        base_m: dict[str, Any] = raw_base_m if isinstance(raw_base_m, dict) else {}
        raw_oof_m = d.get("oof_metrics")
        oof_m: dict[str, Any] = raw_oof_m if isinstance(raw_oof_m, dict) else {}
        mtime_ts = _safe_mtime(path)
        out.append(
            {
                "name": path.stem,
                "mtime": time.strftime("%H:%M:%S", time.localtime(mtime_ts)),
                "mtime_ts": mtime_ts,
                "best_epoch": d.get("best_epoch"),
                "base_nll": base_m.get("nll"),
                "oof_nll": oof_m.get("nll"),
                "delta_nll": d.get("delta_nll"),
                "top1": oof_m.get("top1_acc"),
                "hold_acc": oof_m.get("hold_acc"),
                "jump_acc": oof_m.get("jump_acc"),
                "s1_jitter": d.get("stage1_dt_jitter_sec"),
                "models": d.get("model_names") or d.get("models") or [],
            }
        )
    return out
