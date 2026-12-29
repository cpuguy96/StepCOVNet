"""Disk-truth scanners, git probe, and registries for :mod:`tools.campaign.campaign_ratchet`."""

from __future__ import annotations

import collections.abc
import datetime
import json
import pathlib
import subprocess
from typing import Any

from stepcovnet import e2e_eval
from stepcovnet.e2e_eval import scoreboard as e2e_scoreboard
from tools import common
from tools.campaign import campaign_ratchet_types
from tools.ci import audit_train_log_perf

DEFAULT_COLAB_ROOTS = campaign_ratchet_types.DEFAULT_COLAB_ROOTS
DEFAULT_E2E_ROOTS = campaign_ratchet_types.DEFAULT_E2E_ROOTS
DEFAULT_NOISE_TOL = campaign_ratchet_types.DEFAULT_NOISE_TOL
DEFAULT_STALE_WINDOW = campaign_ratchet_types.DEFAULT_STALE_WINDOW
E2E_DECODE_FLOOR_S = campaign_ratchet_types.E2E_DECODE_FLOOR_S
E2eRunRecord = campaign_ratchet_types.E2eRunRecord
GENERIC_METRICS_SCHEMA = campaign_ratchet_types.GENERIC_METRICS_SCHEMA
REPO = campaign_ratchet_types.REPO
RatchetAxisSummary = campaign_ratchet_types.RatchetAxisSummary
TrainPerfRecord = campaign_ratchet_types.TrainPerfRecord
infer_stage_bucket = campaign_ratchet_types.infer_stage_bucket
parse_iso_utc = campaign_ratchet_types.parse_iso_utc

__all__ = [
    "DEFAULT_COLAB_ROOTS",
    "DEFAULT_E2E_ROOTS",
    "DEFAULT_NOISE_TOL",
    "DEFAULT_STALE_WINDOW",
    "E2E_DECODE_FLOOR_S",
    "E2eRunRecord",
    "GENERIC_METRICS_SCHEMA",
    "REPO",
    "RatchetAxisSummary",
    "TrainPerfRecord",
    "append_meta_history",
    "extract_burn_summary",
    "infer_stage_bucket",
    "load_ceilings_registry",
    "load_e2e_run_record",
    "load_meta_history",
    "load_owners_registry",
    "parse_iso_utc",
    "probe_git_state",
    "scan_e2e_runs",
    "scan_train_logs",
]


def _classify_e2e_cohort(run_name: str, report_path: pathlib.Path) -> str:
    low_run = run_name.strip().lower()
    low_dir = report_path.parent.name.strip().lower()
    if low_run.startswith("ood_") or low_dir.startswith("ood_") or "_ood_" in low_run:
        return "ood"
    return "allpad"


def _collect_numeric_metrics(*sources: dict[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for src in sources:
        if not isinstance(src, dict):
            continue
        for key, val in src.items():
            if not isinstance(val, bool) and isinstance(val, (int, float)):
                out[str(key)] = float(val)
    return out


def _extract_decode_s_per_chart(
    row: e2e_scoreboard.E2eScoreboardRow,
    mode_payload: dict[str, Any],
    perf_profile: dict[str, Any] | None,
) -> float | None:
    if isinstance(perf_profile, dict):
        raw = perf_profile.get("sec_per_chart_decode")
        if isinstance(raw, (int, float)) and float(raw) > 0.0:
            return float(raw)
    for key in ("sec_per_chart_decode", "sec_per_chart"):
        raw = mode_payload.get(key)
        if isinstance(raw, (int, float)) and float(raw) > 0.0:
            return float(raw)
    if row.n_charts > 0 and row.n_songs > 0 and row.sec_per_song > 0.0:
        return float(row.sec_per_song) * float(row.n_songs) / float(row.n_charts)
    return None


def _load_generic_metrics_record(
    path: pathlib.Path, raw: dict[str, Any]
) -> E2eRunRecord | None:
    metrics = _collect_numeric_metrics(raw.get("metrics"))
    if not metrics:
        return None
    run_name = str(raw.get("run_name") or path.parent.name or path.stem)
    mtime = path.stat().st_mtime
    started_utc = str(raw.get("started_utc") or "").strip() or (
        datetime.datetime.fromtimestamp(mtime, tz=datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    )
    cohort = str(raw.get("cohort") or "").strip().lower()
    if cohort not in ("allpad", "ood"):
        cohort = _classify_e2e_cohort(run_name, path)
    return E2eRunRecord(
        run_name=run_name,
        cohort=cohort,
        started_utc=started_utc,
        sort_key=(started_utc, mtime, run_name),
        report_path=str(path),
        e2e_score=float(metrics.get("e2e_score", 0.0)),
        ev_f1_20ms=float(metrics.get("ev_f1_20ms", 0.0)),
        matched_note_kind_acc=float(metrics.get("matched_note_kind_acc", 0.0)),
        matched_k4_arrow_acc=float(metrics.get("matched_k4_arrow_acc", 0.0)),
        matched_hold_f1=metrics.get("matched_hold_f1"),
        density_cal=float(metrics.get("density_cal", 1.0)),
        sec_per_chart_decode=metrics.get("sec_per_chart_decode"),
        guardrails_pass=bool(raw.get("guardrails_pass", True)),
        eval_perf_status=str(raw.get("eval_perf_status") or "PASS"),
        extra_metrics=metrics,
    )


def load_e2e_run_record(
    report_path: str | pathlib.Path,
    *,
    mode: str = "e2e",
) -> E2eRunRecord | None:
    """Load one ``e2e_eval_v1`` or ``rsi_metrics_v1`` JSON into :class:`E2eRunRecord`.

    Args:
        report_path: Path to an ``eval_e2e.json`` (or generic metrics) JSON file.
        mode: Evaluation mode section to extract (default ``"e2e"``).

    Returns:
        Parsed :class:`E2eRunRecord`, or ``None`` if invalid or missing ``mode``.
    """
    path = pathlib.Path(report_path)
    raw = common.read_json_dict(path)
    if raw is None:
        return None
    if raw.get("schema_version") == GENERIC_METRICS_SCHEMA:
        return _load_generic_metrics_record(path, raw)
    if raw.get("schema_version") != e2e_eval.SCHEMA_VERSION:
        return None
    row = e2e_scoreboard.load_e2e_report_row(path, source="e2e", mode=mode)
    if row is None:
        return None
    modes = raw.get("modes")
    mode_payload = modes.get(mode) if isinstance(modes, dict) else None
    if not isinstance(mode_payload, dict):
        return None
    perf_profile = raw.get("perf_profile")
    perf_dict = perf_profile if isinstance(perf_profile, dict) else None
    raw_hold = mode_payload.get("matched_hold_f1")
    matched_hold_f1 = float(raw_hold) if isinstance(raw_hold, (int, float)) else None
    raw_dcal = mode_payload.get("density_cal")
    density_cal = (
        float(raw_dcal)
        if isinstance(raw_dcal, (int, float))
        else max(0.0, 1.0 - abs(float(row.density_ratio) - 1.0))
    )
    mtime = path.stat().st_mtime
    started_utc = row.started_utc.strip() or (
        datetime.datetime.fromtimestamp(mtime, tz=datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    )
    return E2eRunRecord(
        run_name=row.run_name,
        cohort=_classify_e2e_cohort(row.run_name, path),
        started_utc=started_utc,
        sort_key=(started_utc, mtime, row.run_name),
        report_path=str(path),
        e2e_score=float(row.e2e_score),
        ev_f1_20ms=float(row.ev_f1_20ms),
        matched_note_kind_acc=float(row.matched_note_kind_acc),
        matched_k4_arrow_acc=float(row.matched_k4_arrow_acc),
        matched_hold_f1=matched_hold_f1,
        density_cal=density_cal,
        sec_per_chart_decode=_extract_decode_s_per_chart(row, mode_payload, perf_dict),
        guardrails_pass=bool(row.guardrails_pass),
        eval_perf_status=row.eval_perf_status,
        extra_metrics=_collect_numeric_metrics(perf_dict, mode_payload),
    )


def scan_e2e_runs(
    roots: collections.abc.Sequence[str | pathlib.Path],
    *,
    mode: str = "e2e",
    since_hours: float = 0.0,
    now_utc: datetime.datetime | None = None,
) -> dict[str, list[E2eRunRecord]]:
    """Scan ``roots`` for ``eval_e2e.json`` reports split into AllPAD and Blind OOD.

    Args:
        roots: Directories (searched for ``eval_e2e.json``) or direct file paths.
        mode: Evaluation mode to extract (default ``"e2e"``).
        since_hours: Optional freshness window in hours (0 keeps all runs).
        now_utc: Optional reference UTC timestamp for ``since_hours`` filtering.

    Returns:
        Dictionary ``{"allpad": [...], "ood": [...]}`` sorted chronologically.
    """
    cutoff = (
        (now_utc or datetime.datetime.now(datetime.UTC))
        - datetime.timedelta(hours=float(since_hours))
        if since_hours > 0.0
        else None
    )
    grouped: dict[str, list[E2eRunRecord]] = {"allpad": [], "ood": []}
    seen: set[pathlib.Path] = set()
    for raw_root in roots:
        root = pathlib.Path(raw_root)
        candidates = (
            [root]
            if root.is_file()
            else (sorted(root.rglob("eval_e2e.json")) if root.is_dir() else [])
        )
        for cand in candidates:
            resolved = cand.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            rec = load_e2e_run_record(cand, mode=mode)
            if rec is None:
                continue
            if cutoff is not None:
                ts = parse_iso_utc(rec.started_utc)
                if ts is not None and ts < cutoff:
                    continue
            grouped[rec.cohort].append(rec)
    for cohort_runs in grouped.values():
        cohort_runs.sort(key=lambda r: r.sort_key)
    return grouped


def scan_train_logs(
    roots: collections.abc.Sequence[str | pathlib.Path],
    *,
    since_hours: float = 0.0,
    now_utc: datetime.datetime | None = None,
) -> list[TrainPerfRecord]:
    """Scan ``roots`` for ``train.log`` runs using :mod:`tools.ci.audit_train_log_perf`.

    Args:
        roots: Directories (searched for ``train.log``) or direct file paths.
        since_hours: Optional freshness window in hours (0 keeps all runs).
        now_utc: Optional reference UTC timestamp for ``since_hours`` filtering.

    Returns:
        Chronologically sorted list of :class:`TrainPerfRecord` items.
    """
    cutoff_ns = (
        int(
            (
                (now_utc or datetime.datetime.now(datetime.UTC))
                - datetime.timedelta(hours=float(since_hours))
            ).timestamp()
            * 1e9
        )
        if since_hours > 0.0
        else None
    )
    records: list[TrainPerfRecord] = []
    seen: set[pathlib.Path] = set()
    for raw_root in roots:
        root = pathlib.Path(raw_root)
        candidates = (
            [root]
            if root.is_file()
            else (sorted(root.rglob("train.log")) if root.is_dir() else [])
        )
        for cand in candidates:
            resolved = cand.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                mtime_ns = cand.stat().st_mtime_ns
                if cutoff_ns is not None and mtime_ns < cutoff_ns:
                    continue
                rep = audit_train_log_perf.audit_train_log_perf(
                    cand, auto_ratchet=False
                )
            except OSError:
                continue
            med_gpu_s = float(rep.get("median_steady_gpu_s") or 0.0)
            if int(rep.get("steady_epochs") or 0) < 1 or med_gpu_s <= 0.0:
                continue
            is_tpu = (
                rep.get("device") in ("tpu", "xla")
                or rep.get("gpu_name") == "tpu"
                or float(rep.get("roofline_floor_s") or 0.0)
                == audit_train_log_perf.TPU_ROOFLINE_FLOOR_S
            )
            raw_util = rep.get("gpu_util_pct")
            util_pct = float(raw_util) if isinstance(raw_util, (int, float)) else None
            clean_compile = (
                int(rep.get("recompile_limit_count") or 0) == 0
                and int(rep.get("eager_fallback_count") or 0) == 0
            )
            run_name = cand.parent.name or cand.name
            raw_stage = rep.get("stage")
            records.append(
                TrainPerfRecord(
                    run_name=run_name,
                    log_path=str(cand),
                    accelerator="tpu" if is_tpu else "gpu",
                    stage=raw_stage,
                    gpu_name=rep.get("gpu_name"),
                    steady_s_ep=med_gpu_s,
                    gpu_util_pct=util_pct,
                    status=str(rep.get("status") or "PASS"),
                    clean_compile=clean_compile,
                    sort_key=(mtime_ns, run_name),
                    stage_bucket=infer_stage_bucket(raw_stage, run_name),
                    mtime_ns=mtime_ns,
                )
            )
    by_run: dict[str, TrainPerfRecord] = {}
    for rec in records:
        prev = by_run.get(rec.run_name)
        if prev is None or rec.sort_key > prev.sort_key:
            by_run[rec.run_name] = rec
    deduped = list(by_run.values())
    deduped.sort(key=lambda r: r.sort_key)
    return deduped


def extract_burn_summary(burn_json_path: str | pathlib.Path) -> dict[str, Any] | None:
    """Load optional ``audit_swarm_burn`` JSON metrics without failing when absent.

    Args:
        burn_json_path: Path to a JSON file produced by ``audit_swarm_burn.py``.

    Returns:
        Normalized burn rate dictionary, or ``None`` if unavailable/invalid.
    """
    if not str(burn_json_path).strip():
        return None
    raw = common.read_json_dict(pathlib.Path(burn_json_path))
    if raw is None or not isinstance(raw.get("totals"), dict):
        return None
    totals = raw["totals"]
    eq_hr = common.resolve_burn_hourly_metric(totals, raw, "eq_per_hr", "eq_total")
    calls_hr = totals.get("calls_per_hr")
    cache_hit = totals.get("cache_hit_pct")
    warnings = raw.get("warnings")
    watcher_agents: dict[str, float] = {}
    watcher_share_pct: float | None = None
    watcher_eq_parts: list[float] = []
    watcher_eq_per_hr: float | None = None
    by_agent = raw.get("by_agent")
    if isinstance(by_agent, dict):
        for agent_name, info in by_agent.items():
            if not isinstance(info, dict) or info.get("killed"):
                continue
            low = str(agent_name).strip().lower()
            if low.startswith(("monitor", "perf-watch")) or "watcher" in low:
                agent_eq = info.get("eq_per_hr")
                if not isinstance(agent_eq, bool) and isinstance(
                    agent_eq, (int, float)
                ):
                    watcher_eq_parts.append(float(agent_eq))
                share = info.get("eq_share_pct")
                if (
                    not isinstance(share, (int, float))
                    and eq_hr
                    and eq_hr > 0
                    and isinstance(agent_eq, (int, float))
                ):
                    share = 100.0 * float(agent_eq) / float(eq_hr)
                if isinstance(share, (int, float)):
                    watcher_agents[str(agent_name)] = round(float(share), 2)
        watcher_share_pct = round(sum(watcher_agents.values()), 2)
        if watcher_eq_parts:
            watcher_eq_per_hr = round(sum(watcher_eq_parts), 2)
    elif isinstance(totals.get("watcher_burn_share_pct"), (int, float)):
        watcher_share_pct = round(float(totals["watcher_burn_share_pct"]), 2)
    raw_tot_weq = totals.get("watcher_eq_per_hr")
    if (
        watcher_eq_per_hr is None
        and not isinstance(raw_tot_weq, bool)
        and isinstance(raw_tot_weq, (int, float))
    ):
        watcher_eq_per_hr = round(float(raw_tot_weq), 2)
    raw_neon_share = totals.get("neon_worker_share_pct")
    neon_worker_share_pct = (
        round(float(raw_neon_share), 2)
        if not isinstance(raw_neon_share, bool)
        and isinstance(raw_neon_share, (int, float))
        else None
    )
    raw_neon_eq = totals.get("neon_worker_eq_per_hr")
    neon_worker_eq_per_hr = (
        round(float(raw_neon_eq), 2)
        if not isinstance(raw_neon_eq, bool) and isinstance(raw_neon_eq, (int, float))
        else None
    )
    raw_active_neon = totals.get("active_neon_workers")
    active_neon_workers = (
        [str(x) for x in raw_active_neon if str(x).strip()]
        if isinstance(raw_active_neon, list)
        else []
    )
    return {
        "eq_per_hr": float(eq_hr) if eq_hr is not None else None,
        "calls_per_hr": float(calls_hr) if calls_hr is not None else None,
        "cache_hit_pct": float(cache_hit) if cache_hit is not None else None,
        "burn_warns": len(warnings) if isinstance(warnings, list) else 0,
        "watcher_share_pct": watcher_share_pct,
        "watcher_eq_per_hr": watcher_eq_per_hr,
        "watcher_agents": watcher_agents,
        "neon_worker_share_pct": neon_worker_share_pct,
        "neon_worker_eq_per_hr": neon_worker_eq_per_hr,
        "active_neon_workers": active_neon_workers,
    }


def load_ceilings_registry(
    ceilings_json_path: str | pathlib.Path,
) -> dict[str, dict[str, Any]]:
    """Load optional falsifiable ceiling registry mapping axis to wall/lever.

    Args:
        ceilings_json_path: Path to JSON mapping metric names to wall/lever dicts.

    Returns:
        Normalized dictionary of ``axis -> {"wall": str, "break_lever": str, ...}``.
    """
    if not str(ceilings_json_path).strip():
        return {}
    raw = common.read_json_dict(pathlib.Path(ceilings_json_path))
    if raw is None:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, val in raw.items():
        if not isinstance(val, dict):
            continue
        wall = str(val.get("wall") or "").strip()
        break_lever = str(val.get("break_lever") or "").strip()
        raw_wval = val.get("wall_value", val.get("ceiling_value"))
        if wall or break_lever or isinstance(raw_wval, (int, float)):
            entry: dict[str, Any] = {"wall": wall, "break_lever": break_lever}
            if isinstance(raw_wval, (int, float)) and not isinstance(raw_wval, bool):
                entry["wall_value"] = float(raw_wval)
            out[str(key).strip()] = entry
    return out


def load_owners_registry(owners_json_path: str | pathlib.Path) -> dict[str, str]:
    """Load optional metric-to-owner JSON mapping (``{metric: "worker-name"}``).

    Args:
        owners_json_path: Path to JSON mapping stale metric names to owners.

    Returns:
        Normalized dictionary of ``metric -> non-empty owner name``.
    """
    if not str(owners_json_path).strip():
        return {}
    raw = common.read_json_dict(pathlib.Path(owners_json_path))
    if raw is None:
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in raw.items()
        if str(k).strip() and str(v or "").strip()
    }


def _run_git(repo_root: pathlib.Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def probe_git_state(
    repo_root: pathlib.Path | None = None,
    *,
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any] | None:
    """Inspect local git ahead count and oldest unpushed commit age without network.

    Args:
        repo_root: Git working tree directory (defaults to ``REPO``).
        now_utc: Optional reference UTC timestamp.

    Returns:
        Dictionary with ``upstream``, ``commits_ahead``, ``hours_since_push``,
        or ``None`` if git/upstream state cannot be determined locally.
    """
    root = repo_root or REPO
    upstream = _run_git(
        root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"
    )
    if not upstream:
        for candidate in ("origin/master", "origin/main"):
            if _run_git(root, "rev-parse", "--verify", candidate) is not None:
                upstream = candidate
                break
    if not upstream:
        return None
    ahead_raw = _run_git(root, "rev-list", "--count", f"{upstream}..HEAD")
    if ahead_raw is None:
        return None
    try:
        commits_ahead = int(ahead_raw)
    except ValueError:
        return None
    if commits_ahead <= 0:
        return {"upstream": upstream, "commits_ahead": 0, "hours_since_push": 0.0}

    ts_raw = _run_git(root, "log", "--format=%ct", "--reverse", f"{upstream}..HEAD")
    hours_since_push: float | None = None
    if ts_raw:
        try:
            oldest_ts = int(ts_raw.splitlines()[0].strip())
            ref_now = (now_utc or datetime.datetime.now(datetime.UTC)).timestamp()
            hours_since_push = round(max(0.0, (ref_now - oldest_ts) / 3600.0), 3)
        except ValueError:
            hours_since_push = None
    return {
        "upstream": upstream,
        "commits_ahead": commits_ahead,
        "hours_since_push": hours_since_push,
    }


def load_meta_history(history_path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Read append-only meta-harness JSONL history snapshots gracefully."""
    if not str(history_path).strip():
        return []
    path = pathlib.Path(history_path)
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def append_meta_history(
    history_path: str | pathlib.Path, entry: dict[str, Any]
) -> None:
    """Append one compact JSON snapshot line to ``history_path``."""
    path = pathlib.Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
