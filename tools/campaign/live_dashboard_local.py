"""Local training log discovery, live local GPU workload detection, and log tail."""

from __future__ import annotations

import json
import pathlib
import re
import time
from typing import Any

from tools.campaign import live_dashboard_runs

_E2E_PHASE_RE = re.compile(
    r"\[e2e\s+(phase\d+)\s+(\d+)/(\d+)\]\s+(\S+)(?:.*?s2=([\d.]+)s)?"
)
_E2E_DONE_RE = re.compile(r"E2E Eval \(([^)]+)\):\s*(\d+)\s*songs\s*/\s*(\d+)\s*charts")
_ACTIVE_GPU_PROC_HINTS: tuple[str, ...] = (
    "eval_e2e_charts.py",
    "train_itgpt_placement.py",
    "train_selection.py",
    "train_ddcl",
    "train_ddc",
    "train_kind_planner",
    "train_meta_stacker",
    "cache_phase3_distill_targets.py",
    "extract_beat_this",
    "extract_mert",
    "extract_stems48",
    "generate_charts",
)
_EXCLUDED_PROC_HINTS: tuple[str, ...] = (
    "live_dashboard",
    "pytest",
    "watch_run_perf",
    "audit_",
)


def is_active_gpu_proc(cmd: str) -> bool:
    """Return True when ``cmd`` matches a StepCOVNet GPU runner script."""
    low = cmd.lower()
    return any(hint in low for hint in _ACTIVE_GPU_PROC_HINTS) and not any(
        excl in low for excl in _EXCLUDED_PROC_HINTS
    )


def _safe_mtime(path: pathlib.Path) -> float:
    """Return file mtime in seconds, or ``0.0`` if the file vanished."""
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return 0.0


def _safe_load_json(path: pathlib.Path) -> dict[str, Any] | None:
    """Read a JSON object from ``path``, returning ``None`` on error.

    Args:
        path: Path to JSON file.

    Returns:
        Parsed dict or `None`.
    """
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_local_run_record(
    log_path: pathlib.Path,
    *,
    run_id: str,
    run_name: str,
    source: str,
    repo_root: pathlib.Path,
    default_status: str | None = None,
) -> dict[str, Any] | None:
    """Build a normalized run dict from one local or pulled training log.

    Args:
        log_path: Path to log file.
        run_id: Unique stable run identifier for `/api/log`.
        run_name: Display name of the run.
        source: Compute source label (e.g. `Local GPU`, `Pulled Colab`).
        repo_root: Repository root for relative path display.
        default_status: Optional fixed status override (`PULLED`).

    Returns:
        Run dictionary or `None` if no epochs exist in the log.
    """
    try:
        txt = log_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    if "[ep " not in txt:
        return None
    epochs = live_dashboard_runs.parse_epochs_from_text(txt)
    if not epochs:
        return None
    lines = txt.splitlines()
    perf_lines = [
        ln
        for ln in lines
        if "[perf-steady]" in ln or "[PERF WARNING]" in ln or "DONE]" in ln
    ][-16:]
    mtime_ts = _safe_mtime(log_path)
    age_s = round(max(0.0, time.time() - mtime_ts), 1)
    is_done = bool(epochs[-1]["ep"] >= epochs[-1]["total"] or "DONE]" in txt)
    if default_status:
        status = default_status
    elif is_done:
        status = "DONE"
    elif age_s < 600:
        status = "RUNNING"
    else:
        status = "STOPPED"
    vm = _safe_load_json(log_path.parent / "val_metrics.json")
    stage = live_dashboard_runs.infer_stage_from_name(run_name)
    summary = live_dashboard_runs.summarize_run_epochs(
        epochs, vm, stage=stage, accelerator=source
    )
    return {
        "id": run_id,
        "source": source,
        "run_name": run_name,
        "stage": stage,
        "status": status,
        "age_s": age_s,
        "mtime_ts": mtime_ts,
        "log_path": str(log_path.relative_to(repo_root)),
        "epochs": epochs,
        "perf_tail": perf_lines,
        "raw_tail": [ln for ln in lines[-20:] if ln.strip()],
        "val_metrics": vm,
        **summary,
    }


def collect_local_runs(
    repo_root: pathlib.Path,
    *,
    gpu_name: str = "Local GPU",
) -> list[dict[str, Any]]:
    """Discover local and pulled training runs across ``runs/``, ``experiments/colab/``, and ``_tmp/``.

    Args:
        repo_root: Repository root directory.
        gpu_name: Hardware label for local GPU logs.

    Returns:
        List of parsed training run dicts sorted newest first.
    """
    runs: list[dict[str, Any]] = []
    sources: list[tuple[pathlib.Path, str, str, str | None]] = []

    runs_dir = repo_root / "runs"
    if runs_dir.is_dir():
        for p in sorted(runs_dir.glob("*/train.log"), key=_safe_mtime, reverse=True)[
            :12
        ]:
            sources.append((p, f"runs:{p.parent.name}", gpu_name, None))

    tmp_dir = repo_root / "_tmp"
    if tmp_dir.is_dir():
        for p in sorted(tmp_dir.glob("*.log"), key=_safe_mtime, reverse=True)[:16]:
            sources.append((p, f"tmp:{p.stem}", gpu_name, None))

    colab_dir = repo_root / "experiments" / "colab"
    if colab_dir.is_dir():
        for p in sorted(colab_dir.glob("*/train.log"), key=_safe_mtime, reverse=True)[
            :12
        ]:
            sources.append((p, f"colab:{p.parent.name}", "Pulled Colab", "PULLED"))

    for log_path, run_id, src, fixed_status in sources:
        run_name = (
            log_path.stem if log_path.parent.name == "_tmp" else log_path.parent.name
        )
        rec = _build_local_run_record(
            log_path,
            run_id=run_id,
            run_name=run_name,
            source=src,
            repo_root=repo_root,
            default_status=fixed_status,
        )
        if rec is not None:
            runs.append(rec)

    runs.sort(key=lambda r: float(r.get("mtime_ts", 0.0)), reverse=True)
    return runs


def detect_local_active_job(
    repo_root: pathlib.Path,
    *,
    gpu_info: dict[str, Any] | None = None,
    locks: list[str] | None = None,
    active_procs: list[str] | None = None,
    local_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Detect the true live local GPU workload (E2E eval, MetaStacker, or training).

    Only reports Local GPU as active when ``/tmp/stepcovnet_gpu.lock`` (or a GPU
    lock) is held in ``lslocks`` OR a matching StepCOVNet ML Python process is
    present in ``ps`` (avoiding false positives from Windows DWM/browser GPU use).

    Args:
        repo_root: Repository root directory.
        gpu_info: Optional `nvidia-smi` dict (metadata only, not an activity trigger).
        locks: Optional list of active StepCOVNet `lslocks` strings.
        active_procs: Optional list of active StepCOVNet `ps` command lines.
        local_runs: Already-parsed local training runs.

    Returns:
        Structured dict describing live local lane activity (`active`, `kind`,
        `title`, `detail`, `progress_done`, `progress_total`, `eta_min`,
        `age_s`, `log_id`).
    """
    _ = gpu_info
    now = time.time()
    gpu_lock_held = any("gpu" in lk.lower() for lk in (locks or []))
    ml_procs = [p for p in (active_procs or []) if is_active_gpu_proc(p)]
    if not gpu_lock_held and not ml_procs:
        return {
            "active": False,
            "kind": "idle",
            "title": "Idle",
            "run_name": "",
            "detail": "Ready for local training or E2E evaluation",
            "progress_done": None,
            "progress_total": None,
            "eta_min": None,
            "age_s": None,
            "log_id": "",
        }
    fresh_window_s = 300.0

    tmp_dir = repo_root / "_tmp"
    if tmp_dir.is_dir():
        recent_logs = sorted(tmp_dir.glob("*.log"), key=_safe_mtime, reverse=True)[:8]
        for log_path in recent_logs:
            age_s = max(0.0, now - _safe_mtime(log_path))
            if age_s > fresh_window_s:
                continue
            try:
                txt = log_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if not lines:
                continue
            tail = lines[-30:]
            if any(_E2E_PHASE_RE.search(ln) for ln in tail):
                last_done_idx = max(
                    (i for i, ln in enumerate(lines) if _E2E_DONE_RE.search(ln)),
                    default=-1,
                )
                last_phase_idx = max(
                    (i for i, ln in enumerate(lines) if _E2E_PHASE_RE.search(ln)),
                    default=-1,
                )
                if last_phase_idx > last_done_idx:
                    m_ph = _E2E_PHASE_RE.search(lines[last_phase_idx])
                    assert m_ph is not None
                    phase = m_ph.group(1)
                    done = int(m_ph.group(2))
                    total = int(m_ph.group(3))
                    song = m_ph.group(4)
                    s2_times = [
                        float(mm.group(5))
                        for ln in tail
                        for mm in (_E2E_PHASE_RE.search(ln),)
                        if mm and mm.group(5)
                    ]
                    eta_min = None
                    if s2_times and total > done:
                        avg_s = sum(s2_times[-6:]) / len(s2_times[-6:])
                        eta_min = round((total - done) * avg_s / 60.0, 1)
                    return {
                        "active": True,
                        "kind": "e2e",
                        "title": f"E2E Eval · {phase} {done}/{total}",
                        "run_name": log_path.stem,
                        "detail": song,
                        "progress_done": done,
                        "progress_total": total,
                        "eta_min": eta_min,
                        "age_s": round(age_s, 1),
                        "log_id": f"tmp:{log_path.stem}",
                    }
            if "[ep " in txt:
                eps = live_dashboard_runs.parse_epochs_from_text(txt)
                if eps and eps[-1]["ep"] < eps[-1]["total"] and "DONE]" not in txt:
                    summary = live_dashboard_runs.summarize_run_epochs(
                        eps,
                        stage=live_dashboard_runs.infer_stage_from_name(log_path.stem),
                    )
                    return {
                        "active": True,
                        "kind": "train",
                        "title": log_path.stem,
                        "run_name": log_path.stem,
                        "detail": f"Ep {eps[-1]['ep']}/{eps[-1]['total']}",
                        "progress_done": int(eps[-1]["ep"]),
                        "progress_total": int(eps[-1]["total"]),
                        "eta_min": summary["eta_min"],
                        "age_s": round(age_s, 1),
                        "log_id": f"tmp:{log_path.stem}",
                        "summary": summary,
                    }

    for run in local_runs or []:
        if run.get("status") == "RUNNING" and run.get("source") != "Pulled Colab":
            eps = run.get("epochs") or []
            last = eps[-1] if eps else {}
            return {
                "active": True,
                "kind": "train",
                "title": str(run["run_name"]),
                "run_name": str(run["run_name"]),
                "detail": f"Ep {last.get('ep', 0)}/{last.get('total', 0)}",
                "progress_done": int(last.get("ep", 0)),
                "progress_total": int(last.get("total", 0)),
                "eta_min": run.get("eta_min"),
                "age_s": run.get("age_s"),
                "log_id": run["id"],
            }

    return {
        "active": True,
        "kind": "gpu_job",
        "title": "Local GPU Active Job",
        "run_name": "local_gpu_job",
        "detail": (locks[0] if locks else ml_procs[0][:90]),
        "progress_done": None,
        "progress_total": None,
        "eta_min": None,
        "age_s": 0.0,
        "log_id": "",
    }


def resolve_run_log_path(repo_root: pathlib.Path, run_id: str) -> pathlib.Path | None:
    """Safely map a run identifier (`tmp:foo`, `runs:bar`, `colab:baz`) to a log file.

    Args:
        repo_root: Repository root directory.
        run_id: Scoped run ID.

    Returns:
        Resolved `Path` inside `repo_root`, or `None` if invalid/missing.
    """
    if ":" not in run_id:
        return None
    scope, name = run_id.split(":", 1)
    if not name or "/" in name or "\\" in name or ".." in name:
        return None
    if scope == "tmp":
        cand = repo_root / "_tmp" / f"{name}.log"
    elif scope == "runs":
        cand = repo_root / "runs" / name / "train.log"
    elif scope == "colab":
        cand = repo_root / "experiments" / "colab" / name / "train.log"
    else:
        return None
    try:
        resolved = cand.resolve()
        resolved.relative_to(repo_root.resolve())
    except ValueError:
        return None
    return resolved if resolved.is_file() else None


def tail_log_lines(path: pathlib.Path, lines: int = 120) -> list[str]:
    """Read the last ``lines`` lines of a log file safely.

    Args:
        path: Log file path.
        lines: Maximum number of trailing lines to return (`1..500`).

    Returns:
        List of trailing lines without newline terminators.
    """
    clamped = max(1, min(500, int(lines)))
    try:
        content = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    return content[-clamped:]
