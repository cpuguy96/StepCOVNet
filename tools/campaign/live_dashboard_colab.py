"""Colab session discovery, parallel remote log probing, and compute lane assembly."""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import pathlib
import re
import subprocess
import tempfile
import time
from typing import Any

from tools import common
from tools.campaign import live_dashboard_runs

CU_RESERVE_FLOOR = 150.0

_LOG_HEADER_RE = re.compile(
    r"^LOG:\s*(?P<path>\S+)\s*(?:\(age=(?P<age>\d+)s,\s*eps=(?P<eps>\d+)\))?(?P<stale>.*)$"
)
_EP_LINE_RE = re.compile(r"^\[ep\s+(\d+)/(\d+)\]\s*(.*)$")

_REMOTE_PROBE_SNIPPET = (
    "import json,pathlib,time\n"
    "r=pathlib.Path('/content/runs');res={'runs':[]}\n"
    "if r.is_dir():\n"
    " for log in sorted(r.glob('*/train.log'),key=lambda p:p.stat().st_mtime,reverse=True)[:4]:\n"
    "  lines=log.read_text(errors='ignore').splitlines()\n"
    "  vm_p=log.parent/'val_metrics.json';vm=None\n"
    "  if vm_p.is_file():\n"
    "   try:vm=json.loads(vm_p.read_text(errors='ignore'))\n"
    "   except Exception:vm=None\n"
    "  res['runs'].append({'run_name':log.parent.name,'age_s':round(time.time()-log.stat().st_mtime,1),"
    "'epoch_lines':[l for l in lines if l.lstrip().startswith('[ep ') or 'val_slot_f1_at_05' in l],"
    "'perf_lines':[l for l in lines if '[perf-steady]' in l or '[PERF WARNING]' in l or 'best_' in l.lower()][-20:],"
    "'raw_tail':[l for l in lines[-40:] if l.strip()],'val_metrics':vm})\n"
    "print('JSON_BEGIN');print(json.dumps(res))\n"
)


def _run_cmd(
    cmd: list[str], *, timeout: float = 15.0, cwd: pathlib.Path | None = None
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


def human_run_title(name: str) -> str:
    """Turn a snake/kebab run identifier into a concise display label."""
    if not name or name.lower() == "idle":
        return "Idle"
    cleaned = re.sub(r"[_-]+", " ", name).strip()
    return cleaned if len(cleaned) <= 56 else cleaned[:53].rstrip() + "..."


def _parse_probe_section(tier: str, lines: list[str]) -> dict[str, Any]:
    """Parse one `=== tier ===` block from `colab_probe.sh` stdout."""
    run_name, age_sec, eps_done, eps_total = "idle", None, 0, None
    stale, last_ep, exited = False, "", False
    for raw in lines:
        s = raw.strip()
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
            eps_done, eps_total, last_ep = (
                max(eps_done, int(m_ep.group(1))),
                int(m_ep.group(2)),
                s,
            )
        if "Training exit code:" in s:
            exited, last_ep = True, s
    status = (
        "done"
        if exited
        else ("stale" if stale else ("running" if run_name != "idle" else "idle"))
    )
    bits: list[str] = []
    if m_vl := re.search(r"val_loss=([0-9.]+)", last_ep):
        bits.append(f"val_loss {m_vl.group(1)}")
    if m_f1 := re.search(r"val_slot_f1=([0-9.]+)", last_ep):
        bits.append(f"F1 {m_f1.group(1)}")
    if m_sec := re.search(r"gpu=([0-9.]+)s", last_ep):
        bits.append(f"{float(m_sec.group(1)):.0f}s/ep")
    return {
        "tier": tier.upper(),
        "run_name": run_name,
        "title": human_run_title(run_name),
        "status": status,
        "age_sec": age_sec,
        "eps_done": eps_done,
        "eps_total": eps_total,
        "summary": " · ".join(bits) if bits else ("Completed" if exited else "Idle"),
        "last_ep": last_ep,
    }


def parse_colab_probe(stdout: str) -> list[dict[str, Any]]:
    """Parse ``scripts/colab_probe.sh`` stdout into per-tier lane dicts."""
    lanes: list[dict[str, Any]] = []
    current_tier: str | None = None
    buf: list[str] = []
    for raw_line in stdout.splitlines():
        m_sec = re.match(r"^===\s*(\w+)\s*===$", raw_line.strip())
        if m_sec:
            if current_tier is not None:
                lanes.append(_parse_probe_section(current_tier, buf))
            current_tier, buf = m_sec.group(1), []
        else:
            buf.append(raw_line)
    if current_tier is not None:
        lanes.append(_parse_probe_section(current_tier, buf))
    return lanes


def discover_colab_sessions(
    tmp_root: pathlib.Path | None = None,
    *,
    persistent_root: pathlib.Path | None = None,
) -> list[tuple[pathlib.Path, str, dict[str, Any]]]:
    """Discover active Colab session configs across persistent and legacy dirs.

    Scans ``~/.cache/stepcovnet/colab_sessions/*.json`` and legacy
    ``/tmp/colab_*.json`` when both arguments are omitted. Deduplicates by
    resolved realpath, endpoint, and session name, preferring newest mtime
    (and persistent directory on ties).

    Args:
        tmp_root: Legacy directory containing ``colab_*.json`` files.
        persistent_root: Persistent directory containing ``*.json`` files.

    Returns:
        Deduplicated list of ``(config_path, session_name, session_dict)`` tuples.
    """
    found: list[tuple[pathlib.Path, str, dict[str, Any]]] = []
    seen_endpoints: set[str] = set()
    seen_sessions: set[str] = set()
    state_files = common.iter_colab_state_files(
        persistent_root=persistent_root,
        legacy_root=tmp_root,
    )
    for cfg_path in state_files:
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(cfg, dict) or not cfg:
            continue
        candidates = cfg["sessions"] if isinstance(cfg.get("sessions"), dict) else cfg
        for sess_name, sdata in candidates.items():
            if not isinstance(sdata, dict):
                continue
            endpoint = str(
                sdata.get("endpoint")
                or sdata.get("kernel_id")
                or sdata.get("url")
                or ""
            ).strip()
            canonical_name = str(sdata.get("name") or sess_name).strip()
            if not canonical_name:
                continue
            sess_key = canonical_name.lower()
            if sess_key in seen_sessions:
                continue
            seen_sessions.add(sess_key)
            if not endpoint or endpoint in seen_endpoints:
                continue
            seen_endpoints.add(endpoint)
            found.append((cfg_path, canonical_name, sdata))
    return found


def _probe_single_session(
    colab_bin: pathlib.Path,
    cfg_path: pathlib.Path,
    sess_name: str,
    sdata: dict[str, Any],
    probe_script: pathlib.Path,
) -> dict[str, Any]:
    """Execute remote probe script on one Colab session and parse its runs."""
    variant = str(
        sdata.get("variant") or ("TPU" if "tpu" in sess_name.lower() else "GPU")
    )
    accelerator = str(
        sdata.get("accelerator") or sdata.get("gpu") or sdata.get("tpu") or sess_name
    )
    rc, out = _run_cmd(
        [
            "timeout",
            "--kill-after=5",
            "20",
            str(colab_bin),
            "--config",
            str(cfg_path),
            "--auth=oauth2",
            "exec",
            "-s",
            sess_name,
            "-f",
            str(probe_script),
        ],
        timeout=24.0,
    )
    sess_info: dict[str, Any] = {
        "session": sess_name,
        "state_config": cfg_path.name,
        "variant": variant,
        "accelerator": accelerator,
        "machine_shape": str(sdata.get("machine_shape") or ""),
        "ok": False,
        "runs": [],
    }
    if rc == 0 and "JSON_BEGIN" in out:
        payload_txt = out.split("JSON_BEGIN", 1)[1].strip()
        for line in payload_txt.splitlines():
            if line.strip().startswith("{"):
                payload_txt = line.strip()
                break
        try:
            parsed = json.loads(payload_txt)
        except json.JSONDecodeError as exc:
            sess_info["error"] = f"parse error: {exc}"
            return sess_info
        sess_info["ok"] = True
        for r in parsed.get("runs", []):
            epoch_text = "\n".join(r.get("epoch_lines", []))
            eps = live_dashboard_runs.parse_epochs_from_text(epoch_text)
            vm = (
                r.get("val_metrics") if isinstance(r.get("val_metrics"), dict) else None
            )
            stage = live_dashboard_runs.infer_stage_from_name(str(r["run_name"]))
            summary = live_dashboard_runs.summarize_run_epochs(
                eps, vm, stage=stage, accelerator=f"{variant} {accelerator}"
            )
            age_s = float(r.get("age_s", 0.0))
            last_ep = eps[-1] if eps else None
            is_done = bool(last_ep and last_ep["ep"] >= last_ep["total"])
            status = "DONE" if is_done else ("RUNNING" if age_s < 900 else "IDLE")
            sess_info["runs"].append(
                {
                    "id": f"remote:{sess_name}:{r['run_name']}",
                    "source": f"Colab {variant} ({accelerator})",
                    "run_name": str(r["run_name"]),
                    "stage": stage,
                    "status": status,
                    "age_s": round(age_s, 1),
                    "epochs": eps,
                    "perf_tail": r.get("perf_lines", [])[-16:],
                    "raw_tail": r.get("raw_tail", [])[-40:],
                    "val_metrics": vm,
                    **summary,
                }
            )
    else:
        err_lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        sess_info["error"] = (
            " | ".join(err_lines[-2:])[:200] if err_lines else f"exit {rc}"
        )
    return sess_info


def probe_colab_sessions(
    repo_root: pathlib.Path,
    *,
    colab_bin: pathlib.Path | None = None,
    tmp_root: pathlib.Path | None = None,
    persistent_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Query Colab CU usage and probe all active sessions in parallel.

    Args:
        repo_root: Repository root directory (for optional `scripts/colab_probe.sh`).
        colab_bin: Optional override for `colab` CLI path.
        tmp_root: Legacy directory containing `/tmp/colab_*.json`.
        persistent_root: Persistent directory containing session `*.json` files.

    Returns:
        Structured Colab snapshot dict.
    """
    cbin = (
        colab_bin
        if colab_bin is not None
        else pathlib.Path.home() / ".local" / "bin" / "colab"
    )
    snap: dict[str, Any] = {
        "updated_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "updated_ts": time.time(),
        "status": "ok",
        "cu_balance": None,
        "cu_rate": None,
        "cu_floor": CU_RESERVE_FLOOR,
        "active_assignments": None,
        "sessions": [],
        "probe_lanes": [],
        "error": None,
    }
    if cbin.is_file():
        rc_u, out_u = _run_cmd([str(cbin), "--auth=oauth2", "usage"], timeout=15.0)
        if rc_u == 0:
            m_b = re.search(r"Current balance:\s*([\d.]+)", out_u)
            m_r = re.search(r"Usage rate:\s*([\d.]+)", out_u)
            m_a = re.search(r"Active assignments:\s*(\d+)", out_u)
            if m_b:
                snap["cu_balance"] = float(m_b.group(1))
            if m_r:
                snap["cu_rate"] = float(m_r.group(1))
            if m_a:
                snap["active_assignments"] = int(m_a.group(1))

        discovered = discover_colab_sessions(
            tmp_root=tmp_root,
            persistent_root=persistent_root,
        )
        if discovered:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix="_probe.py", encoding="utf-8", delete=True
            ) as tf:
                tf.write(_REMOTE_PROBE_SNIPPET)
                tf.flush()
                probe_path = pathlib.Path(tf.name)
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(4, len(discovered))
                ) as pool:
                    futs = [
                        pool.submit(
                            _probe_single_session,
                            cbin,
                            cfg_p,
                            sname,
                            sdata,
                            probe_path,
                        )
                        for cfg_p, sname, sdata in discovered
                    ]
                    for fut in futs:
                        snap["sessions"].append(fut.result())

    if not snap["sessions"]:
        script = repo_root / "scripts" / "colab_probe.sh"
        if script.is_file():
            rc_p, out_p = _run_cmd(["bash", str(script)], cwd=repo_root, timeout=30.0)
            if rc_p == 0:
                snap["probe_lanes"] = parse_colab_probe(out_p)
    return snap


def _build_lane_card(
    *,
    lane_id: str,
    lane_kind: str,
    lane_name: str,
    accelerator: str,
    status: str,
    run: dict[str, Any] | None,
    run_id: str = "",
    run_name: str = "",
    stage: str = "other",
    progress_done: int | None = None,
    progress_total: int | None = None,
    eta_min: float | None = None,
    detail: str = "",
    age_s: float | None = None,
) -> dict[str, Any]:
    """Assemble one normalized compute lane card dictionary."""
    eps = run.get("epochs", []) if run else []
    last_ep = eps[-1] if eps else {}
    return {
        "lane_id": lane_id,
        "lane_kind": lane_kind,
        "lane_name": lane_name,
        "accelerator": accelerator,
        "status": status,
        "run_id": run_id or (run["id"] if run else ""),
        "run_name": run_name or (run["run_name"] if run else "Idle"),
        "stage": run["stage"] if run else stage,
        "progress_done": progress_done
        if progress_done is not None
        else (int(last_ep.get("ep", 0)) if last_ep else None),
        "progress_total": progress_total
        if progress_total is not None
        else (int(last_ep.get("total", 0)) if last_ep else None),
        "eta_min": eta_min
        if eta_min is not None
        else (run.get("eta_min") if run else None),
        "steady_gpu_s": run.get("steady_gpu_s") if run else None,
        "roofline": run.get("roofline") if run else None,
        "best_val_loss": run.get("best_val_loss") if run else None,
        "best_slot_f1": run.get("best_slot_f1") if run else None,
        "overtrain": run.get("overtrain") if run else None,
        "sparkline": run.get("sparkline", []) if run else [],
        "detail": detail,
        "age_s": age_s if age_s is not None else (run.get("age_s") if run else None),
    }


def build_compute_lanes(
    *,
    colab: dict[str, Any],
    local_runs: list[dict[str, Any]],
    local_activity: dict[str, Any],
    system: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Assemble unified live compute lane cards (`Colab GPU`, `Colab TPU`, `Local GPU`).

    Args:
        colab: Live Colab probe snapshot.
        local_runs: Parsed local training runs.
        local_activity: Live local activity dict from `detect_local_active_job`.
        system: Live system snapshot (`gpu`, `mem`, `locks`).

    Returns:
        Tuple of `(lane_cards, active_lane_kinds)`.
    """
    lanes: list[dict[str, Any]] = []
    active_kinds: set[str] = set()

    for sess in colab.get("sessions", []):
        variant = str(sess.get("variant") or "GPU").upper()
        kind_tag = "tpu" if "TPU" in variant else "gpu"
        runs = sess.get("runs") or []
        top_run = runs[0] if runs else None
        status = (
            str(top_run.get("status") or "IDLE")
            if top_run
            else ("IDLE" if sess.get("ok") else "ERROR")
        )
        if status == "RUNNING":
            active_kinds.add(kind_tag)
        lanes.append(
            _build_lane_card(
                lane_id=f"colab:{sess.get('session')}",
                lane_kind=kind_tag,
                lane_name=f"Colab {variant}",
                accelerator=str(sess.get("accelerator") or variant),
                status=status,
                run=top_run,
                run_name=top_run["run_name"]
                if top_run
                else str(sess.get("session") or "idle"),
                detail=str(sess.get("error") or ""),
            )
        )

    gpu_label = str((system.get("gpu") or {}).get("name") or "Local GPU")
    if local_activity.get("active"):
        active_kinds.add("local")
        matched = next(
            (r for r in local_runs if r["id"] == local_activity.get("log_id")), None
        )
        lanes.append(
            _build_lane_card(
                lane_id="local:gpu",
                lane_kind="local",
                lane_name="Local GPU",
                accelerator=gpu_label,
                status="RUNNING",
                run=matched,
                run_id=str(local_activity.get("log_id") or ""),
                run_name=str(local_activity.get("title") or "Local Active Job"),
                stage="meta" if local_activity.get("kind") == "e2e" else "other",
                progress_done=local_activity.get("progress_done"),
                progress_total=local_activity.get("progress_total"),
                eta_min=local_activity.get("eta_min"),
                detail=str(local_activity.get("detail") or ""),
                age_s=local_activity.get("age_s"),
            )
        )
    else:
        latest_local = next(
            (r for r in local_runs if r.get("source") != "Pulled Colab"), None
        )
        lanes.append(
            _build_lane_card(
                lane_id="local:gpu",
                lane_kind="local",
                lane_name="Local GPU",
                accelerator=gpu_label,
                status="IDLE",
                run=latest_local,
                run_name=f"Idle · last: {latest_local['run_name']}"
                if latest_local
                else "Idle",
                eta_min=None,
                detail="No active local GPU job",
            )
        )
    return lanes, active_kinds
