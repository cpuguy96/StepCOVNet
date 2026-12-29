"""Hardware ring buffer, host telemetry, and v2 Mission Control state assembly."""

from __future__ import annotations

import collections
import contextlib
import datetime
import json
import pathlib
import subprocess
import threading
import time
from typing import Any

from tools import common
from tools.campaign import (
    live_dashboard_colab,
    live_dashboard_e2e,
    live_dashboard_experiments,
    live_dashboard_local,
    live_dashboard_swarm,
)

DEFAULT_DEADLINE_ISO = ""
CU_RESERVE_FLOOR = live_dashboard_colab.CU_RESERVE_FLOOR


class HardwareRingBuffer:
    """Thread-safe fixed-capacity ring buffer of hardware & burn samples.

    Attributes:
        maxlen: Maximum number of retained telemetry samples.
    """

    def __init__(self, maxlen: int = 120) -> None:
        self.maxlen = max(10, int(maxlen))
        self._lock = threading.Lock()
        self._samples: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=self.maxlen
        )

    def push(
        self,
        *,
        system: dict[str, Any],
        cu_balance: float | None = None,
        eq_per_hr: float | None = None,
        ts: float | None = None,
    ) -> dict[str, Any]:
        """Append one hardware telemetry sample and return the recorded entry.

        Args:
            system: Snapshot returned by `collect_system_snapshot`.
            cu_balance: Current Colab compute unit balance, or `None`.
            eq_per_hr: Swarm token burn rate (eq/hr), or `None`.
            ts: Optional UNIX timestamp override.

        Returns:
            Recorded sample dict.
        """
        gpu = system.get("gpu") or {}
        mem = system.get("mem") or {}
        vram_used_mb = gpu.get("vram_used_mb")
        avail_mb = mem.get("avail_mb")
        sample: dict[str, Any] = {
            "ts": round(time.time() if ts is None else float(ts), 1),
            "gpu_util": gpu.get("util_pct"),
            "vram_gib": round(float(vram_used_mb) / 1024.0, 2)
            if isinstance(vram_used_mb, (int, float))
            else None,
            "ram_free_gib": round(float(avail_mb) / 1024.0, 2)
            if isinstance(avail_mb, (int, float))
            else None,
            "cu_balance": round(float(cu_balance), 2)
            if isinstance(cu_balance, (int, float))
            else None,
            "eq_m_per_hr": round(float(eq_per_hr) / 1e6, 2)
            if isinstance(eq_per_hr, (int, float))
            else None,
        }
        with self._lock:
            self._samples.append(sample)
        return sample

    def snapshot(self) -> list[dict[str, Any]]:
        """Return a shallow copy of retained hardware time-series samples."""
        with self._lock:
            return list(self._samples)


def _run_cmd(
    cmd: list[str], *, timeout: float = 6.0, cwd: pathlib.Path | None = None
) -> tuple[int, str]:
    """Run a subprocess safely, returning `(returncode, combined_output)`."""
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode, (res.stdout or "") + (
            ("\n" + res.stderr) if res.stderr else ""
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def read_proc_meminfo(
    meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo"),
) -> dict[str, int] | None:
    """Parse Linux ``/proc/meminfo`` into megabyte totals without spawning subprocesses.

    Args:
        meminfo_path: Path to `meminfo` file (injectable for tests).

    Returns:
        Dict with `total_mb`, `used_mb`, `avail_mb`, `swap_total_mb`,
        `swap_used_mb`, or `None` if unavailable.
    """
    if not meminfo_path.is_file():
        return None
    kv: dict[str, int] = {}
    try:
        for line in meminfo_path.read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":") and parts[1].isdigit():
                kv[parts[0][:-1]] = int(parts[1])
    except OSError:
        return None
    if "MemTotal" not in kv:
        return None
    total_kb = kv["MemTotal"]
    avail_kb = kv.get("MemAvailable", kv.get("MemFree", 0))
    swap_total_kb = kv.get("SwapTotal", 0)
    swap_free_kb = kv.get("SwapFree", 0)
    return {
        "total_mb": total_kb // 1024,
        "avail_mb": avail_kb // 1024,
        "used_mb": max(0, total_kb - avail_kb) // 1024,
        "swap_total_mb": swap_total_kb // 1024,
        "swap_used_mb": max(0, swap_total_kb - swap_free_kb) // 1024,
    }


def collect_system_snapshot(repo_root: pathlib.Path) -> dict[str, Any]:
    """Collect live GPU, host RAM, locks, processes, and git status telemetry.

    Args:
        repo_root: Repository root directory.

    Returns:
        Dict containing `gpu`, `mem`, `locks`, `active_procs`, and `git`.
    """
    sys_info: dict[str, Any] = {
        "gpu": None,
        "mem": read_proc_meminfo(),
        "locks": [],
        "active_procs": [],
        "git": {},
    }

    rc_gpu, out_gpu = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        timeout=4.0,
    )
    if rc_gpu == 0 and out_gpu.strip():
        parts = [x.strip() for x in out_gpu.strip().splitlines()[0].split(",")]
        if len(parts) >= 5:
            with contextlib.suppress(ValueError):
                gpu_obj: dict[str, Any] = {
                    "name": parts[0],
                    "util_pct": float(parts[1]),
                    "vram_used_mb": float(parts[2]),
                    "vram_total_mb": float(parts[3]),
                    "temp_c": float(parts[4]),
                }
                if len(parts) >= 6:
                    with contextlib.suppress(ValueError):
                        gpu_obj["power_w"] = float(parts[5])
                sys_info["gpu"] = gpu_obj

    rc_lk, out_lk = _run_cmd(["lslocks", "-n", "-o", "COMMAND,PID,PATH"], timeout=3.0)
    if rc_lk == 0:
        for line in out_lk.splitlines():
            if "stepcovnet" in line.lower():
                sys_info["locks"].append(line.strip())

    rc_ps, out_ps = _run_cmd(["ps", "-eo", "pid,pcpu,pmem,etime,args"], timeout=3.0)
    if rc_ps == 0:
        gpu_procs: list[str] = []
        other_procs: list[str] = []
        for line in out_ps.splitlines():
            low = line.lower()
            if (
                "stepcovnet" in low
                and "live_dashboard" not in low
                and "ps -eo" not in low
            ):
                trimmed = line.strip()[:180]
                if live_dashboard_local.is_active_gpu_proc(trimmed):
                    gpu_procs.append(trimmed)
                else:
                    other_procs.append(trimmed)
        sys_info["active_procs"] = (gpu_procs + other_procs)[:8]

    rc_h, out_h = _run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root)
    rc_b, out_b = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    rc_a, out_a = _run_cmd(
        ["git", "rev-list", "--count", "origin/master..HEAD"], cwd=repo_root
    )
    rc_s, out_s = _run_cmd(["git", "status", "--porcelain"], cwd=repo_root)
    rc_g, out_g = _run_cmd(["git", "log", "--oneline", "-n", "16"], cwd=repo_root)
    dirty_count = (
        len([ln for ln in out_s.splitlines() if ln.strip()]) if rc_s == 0 else 0
    )
    sys_info["git"] = {
        "head": out_h.strip() if rc_h == 0 else "unknown",
        "branch": out_b.strip() if rc_b == 0 else "",
        "ahead_of_origin": int(out_a.strip())
        if rc_a == 0 and out_a.strip().isdigit()
        else None,
        "dirty_count": dirty_count,
        "recent_commits": out_g.strip().splitlines() if rc_g == 0 else [],
    }
    return sys_info


def load_burn(
    repo_root: pathlib.Path,
    *,
    legacy_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Load swarm burn telemetry from ``_tmp/latest_burn.json`` or campaign state dir."""
    local_p = repo_root / "_tmp" / "latest_burn.json"
    p = (
        local_p
        if local_p.is_file()
        else common.resolve_campaign_state_read_path(
            common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy_dir
        )
    )
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(raw, dict):
            return {}
        raw_totals = raw.get("totals")
        totals: dict[str, Any] = raw_totals if isinstance(raw_totals, dict) else {}
        return {
            **raw,
            "until_utc": raw.get("until_utc", ""),
            "calls_per_hr": float(totals.get("calls_per_hr", 0.0) or 0.0),
            "eq_per_hr": float(totals.get("eq_per_hr", 0.0) or 0.0),
            "cache_hit_pct": float(totals.get("cache_hit_pct", 0.0) or 0.0),
            "warnings": list(raw.get("warnings", [])),
        }
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def load_meta_history(
    repo_root: pathlib.Path, *, limit: int = 20
) -> list[dict[str, Any]]:
    """Load recent entries from ``_tmp/meta_history.jsonl``."""
    p = repo_root / "_tmp" / "meta_history.jsonl"
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return []
    for raw in lines[-limit:]:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def load_axis_owners(
    repo_root: pathlib.Path,
    *,
    legacy_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Load ``_tmp/axis_owners.json`` or persistent campaign ``swarm_axis_owners.json``."""
    local_p = repo_root / "_tmp" / "axis_owners.json"
    p = (
        local_p
        if local_p.is_file()
        else common.resolve_campaign_state_read_path(
            common.DEFAULT_OWNERS_JSON_NAME, legacy_dir=legacy_dir
        )
    )
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def build_state_payload(
    repo_root: pathlib.Path,
    *,
    deadline_iso: str = DEFAULT_DEADLINE_ISO,
    lanes: list[dict[str, Any]] | None = None,
    lanes_updated_utc: str = "",
    swarm_dir: pathlib.Path | None = None,
    colab: dict[str, Any] | None = None,
    system: dict[str, Any] | None = None,
    hw_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the complete v2 Mission Control JSON snapshot (100% repo-generic).

    Args:
        repo_root: Repository root directory.
        deadline_iso: Optional campaign deadline ISO timestamp.
        lanes: Optional legacy `parse_colab_probe` lane list.
        lanes_updated_utc: Optional legacy probe timestamp.
        swarm_dir: Resolved active swarm directory, or `None`.
        colab: Live Colab probe snapshot dict.
        system: Live system snapshot dict.
        hw_history: Hardware ring buffer sample list.

    Returns:
        JSON-serializable state dictionary served by `GET /api/state`.
    """
    sys_snap = system if system is not None else collect_system_snapshot(repo_root)
    colab_snap = (
        colab
        if colab is not None
        else {
            "updated_utc": lanes_updated_utc,
            "status": "idle",
            "cu_balance": None,
            "cu_rate": None,
            "cu_floor": CU_RESERVE_FLOOR,
            "active_assignments": None,
            "sessions": [],
            "probe_lanes": list(lanes or []),
            "error": None,
        }
    )
    gpu_name = str((sys_snap.get("gpu") or {}).get("name") or "Local GPU")
    local_runs = live_dashboard_local.collect_local_runs(repo_root, gpu_name=gpu_name)
    local_activity = live_dashboard_local.detect_local_active_job(
        repo_root,
        gpu_info=sys_snap.get("gpu"),
        locks=sys_snap.get("locks"),
        active_procs=sys_snap.get("active_procs"),
        local_runs=local_runs,
    )
    compute_lanes, active_lane_kinds = live_dashboard_colab.build_compute_lanes(
        colab=colab_snap,
        local_runs=local_runs,
        local_activity=local_activity,
        system=sys_snap,
    )

    remote_runs: list[dict[str, Any]] = []
    for sess in colab_snap.get("sessions", []):
        for r in sess.get("runs") or []:
            remote_runs.append({k: v for k, v in r.items() if k != "raw_tail"})
    slim_local = [{k: v for k, v in r.items() if k != "raw_tail"} for r in local_runs]
    training_runs = remote_runs + slim_local
    slim_colab = {
        **colab_snap,
        "sessions": [
            {k: v for k, v in s.items() if k != "runs"}
            for s in colab_snap.get("sessions", [])
        ],
    }

    e2e_bundle = live_dashboard_e2e.load_e2e_reports(repo_root)
    meta_reports = live_dashboard_e2e.load_meta_reports(repo_root)
    burn = load_burn(repo_root)
    meta_hist = load_meta_history(repo_root)
    axis_owners = load_axis_owners(repo_root)
    swarm = live_dashboard_swarm.collect_swarm_state(
        swarm_dir, burn, active_lane_kinds=active_lane_kinds
    )
    exp_log = live_dashboard_experiments.parse_experiment_log(repo_root)
    pipeline_stages = live_dashboard_experiments.derive_pipeline_stages(
        training_runs=training_runs,
        e2e_reports=e2e_bundle["id_reports"],
        meta_reports=meta_reports,
        exp_log=exp_log,
        swarm=swarm,
        recent_commits=list((sys_snap.get("git") or {}).get("recent_commits") or []),
    )
    experiments = live_dashboard_experiments.build_experiment_explorer(
        training_runs=training_runs,
        e2e_bundle=e2e_bundle,
        exp_log=exp_log,
        swarm=swarm,
    )

    return {
        "schema_version": 2,
        "server_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "server_ts": round(time.time(), 2),
        "deadline_iso": deadline_iso,
        "repo_name": repo_root.resolve().name,
        "system": sys_snap,
        "hw_history": list(hw_history or []),
        "colab": slim_colab,
        "compute_lanes": compute_lanes,
        "local_activity": local_activity,
        "training_runs": training_runs,
        "e2e": e2e_bundle,
        "meta_reports": meta_reports,
        "swarm": swarm,
        "pipeline_stages": pipeline_stages,
        "experiment_log": exp_log,
        "experiments": experiments,
        "burn": burn,
        "axis_owners": axis_owners,
        "meta_history": meta_hist,
        "id_runs": e2e_bundle["trajectory"],
        "ood_runs": e2e_bundle["ood_reports"],
        "lanes": list(lanes or colab_snap.get("probe_lanes") or []),
        "lanes_updated_utc": lanes_updated_utc
        or str(colab_snap.get("updated_utc") or ""),
    }
