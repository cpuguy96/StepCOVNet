#!/usr/bin/env python3
"""Audit Antigravity swarm token burn rate from transcript.jsonl logs.

Auto-discovers the active coordinator conversation ID (or accepts
`--coordinator-id`) and every spawned worker transcript created during
the swarm, reports hourly annualized token burn (`calls/hr`, `fresh_in/hr`,
`cache_read/hr`, `output/hr`, weighted `eq/hr`), and emits `[BURN-WARN]`
flags for context bloat (`avg_ctx > 150K`), cold-TTL misses (`> 100K`),
bloated watcher roles (`> 5%`), high coordinator wakeups (`> 80/hr`), or
lane timer-polling loops (`schedule` / `manage_task`).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import pathlib
import re
from typing import Any

from tools import common
from tools.agent import rsi_burn_policy, rsi_swarm_guard

DEFAULT_BRAIN_ROOT = pathlib.Path(
    os.environ.get("ANTIGRAVITY_BRAIN_ROOT")
    or (pathlib.Path.home() / ".gemini" / "antigravity" / "brain")
)
DEFAULT_MAX_WATCHER_SHARE_PCT = 3.5
DEFAULT_MIN_WATCHER_EQ_PER_HR = 500_000.0
DEFAULT_MAX_NEON_WORKER_SHARE_PCT = 35.0
DEFAULT_MIN_NEON_WORKER_EQ_PER_HR = 1_500_000.0
DEFAULT_MAX_NEON_WORKER_AVG_CTX = 150_000
DEFAULT_MAX_NEON_WORKER_COLD_MISS = 100_000
_HARNESS_CONFIG_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "configs" / "rsi_harness.json"
)


def _watcher_burn_thresholds(
    harness_path: pathlib.Path = _HARNESS_CONFIG_PATH,
) -> tuple[float, float]:
    """Read watcher share cap and cruise-mode eq/hr floor from rsi_harness.json."""
    share_cap = DEFAULT_MAX_WATCHER_SHARE_PCT
    eq_floor = DEFAULT_MIN_WATCHER_EQ_PER_HR
    try:
        data = json.loads(harness_path.read_text(encoding="utf-8"))
        inv = data.get("meta_invariants") or {}
        if "max_watcher_burn_share_pct" in inv:
            share_cap = float(inv["max_watcher_burn_share_pct"])
        if "min_watcher_eq_per_hr" in inv:
            eq_floor = float(inv["min_watcher_eq_per_hr"])
    except (OSError, ValueError, TypeError):
        pass
    return share_cap, eq_floor


def _neon_worker_burn_thresholds(
    harness_path: pathlib.Path = _HARNESS_CONFIG_PATH,
) -> tuple[float, float, int, int]:
    """Read adaptive Neon-worker share, floor, and context caps from rsi_harness.json."""
    share_cap = DEFAULT_MAX_NEON_WORKER_SHARE_PCT
    eq_floor = DEFAULT_MIN_NEON_WORKER_EQ_PER_HR
    avg_ctx = DEFAULT_MAX_NEON_WORKER_AVG_CTX
    cold_miss = DEFAULT_MAX_NEON_WORKER_COLD_MISS
    try:
        data = json.loads(harness_path.read_text(encoding="utf-8"))
        inv = data.get("meta_invariants") or {}
        if "max_neon_worker_burn_share_pct" in inv:
            share_cap = float(inv["max_neon_worker_burn_share_pct"])
        if "min_neon_worker_eq_per_hr" in inv:
            eq_floor = float(inv["min_neon_worker_eq_per_hr"])
        if "max_neon_worker_avg_ctx" in inv:
            avg_ctx = int(inv["max_neon_worker_avg_ctx"])
        if "max_neon_worker_cold_miss" in inv:
            cold_miss = int(inv["max_neon_worker_cold_miss"])
    except (OSError, ValueError, TypeError):
        pass
    return share_cap, eq_floor, avg_ctx, cold_miss


def _parse_iso(ts: str | None) -> datetime.datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.UTC)
        return dt
    except ValueError:
        return None


def _detect_coordinator_id(brain_root: pathlib.Path, explicit: str) -> str:
    if explicit.strip():
        return explicit.strip()
    candidates: list[tuple[float, str]] = []
    if not brain_root.exists():
        raise FileNotFoundError(f"Brain root not found: {brain_root}")
    for d in brain_root.iterdir():
        if not d.is_dir() or len(d.name) != 36:
            continue
        tp = d / ".system_generated/logs/transcript.jsonl"
        if not tp.exists():
            continue
        txt = tp.read_text(errors="ignore")
        if '"name": "swarm"' in txt or '"name":"swarm"' in txt:
            candidates.append((tp.stat().st_mtime, d.name))
    if not candidates:
        raise FileNotFoundError(
            f"No coordinator transcript calling `swarm` found in {brain_root}"
        )
    candidates.sort(reverse=True)
    return candidates[0][1]


def _discover_swarm_cids(
    brain_root: pathlib.Path,
    coordinator_id: str,
    since_dt: datetime.datetime,
) -> tuple[dict[str, str], set[str]]:
    """Map conversationId -> roster name and identify killed/completed worker CIDs."""
    cid_map: dict[str, str] = {coordinator_id: "coordinator"}
    swarm_added_cids: set[str] = set()
    killed_names: set[str] = set()
    subagent_active: dict[str, bool] = {}

    for log_name in ("transcript.jsonl", "transcript_full.jsonl"):
        p = brain_root / coordinator_id / ".system_generated/logs" / log_name
        if not p.exists():
            continue
        pending_add_names: list[str] = []
        for line in p.read_text(errors="ignore").splitlines():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            for tc in obj.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tname = tc.get("name")
                args = rsi_burn_policy.extract_tool_args(tc)
                if tname == "swarm":
                    aname = str(args.get("name") or "")
                    if args.get(
                        "action"
                    ) == "add" and rsi_burn_policy.is_valid_agent_name(aname):
                        pending_add_names.append(aname)
                        killed_names.discard(aname)
                    elif args.get(
                        "action"
                    ) == "kill" and rsi_burn_policy.is_valid_agent_name(aname):
                        killed_names.add(aname)
                elif tname == "send_message":
                    recip = rsi_burn_policy.unquote(args.get("Recipient"))
                    if recip and recip in subagent_active:
                        subagent_active[recip] = True
            content = str(obj.get("content") or "")
            if obj.get("type") == "SYSTEM_MESSAGE":
                m_sender = re.search(r"\bsender=([0-9a-f-]{36})\b", content)
                if m_sender:
                    subagent_active[m_sender.group(1)] = False
            if (
                "Created the following subagent" in content
                and "conversationId" in content
            ):
                for sm in re.finditer(
                    r'"conversationId"\s*:\s*"([0-9a-f-]{36})"', content
                ):
                    subagent_active.setdefault(sm.group(1), True)
            if '"status"' in content and '"killed"' in content:
                for km in re.finditer(
                    r'"status"\s*:\s*"killed"[^}]*?"name"\s*:\s*"([^"]+)"'
                    r'|"name"\s*:\s*"([^"]+)"[^}]*?"status"\s*:\s*"killed"',
                    content,
                ):
                    kname = km.group(1) or km.group(2)
                    if rsi_burn_policy.is_valid_agent_name(kname):
                        killed_names.add(kname)
            if '"name"' in content and "conversationId" in content:
                for mm in re.finditer(
                    r'"name"\s*:\s*"([^"]+)"[^}]*?"conversationId"\s*:\s*"([0-9a-f-]{36})"',
                    content,
                ):
                    cid_map[mm.group(2)] = (
                        mm.group(1)
                        if rsi_burn_policy.is_valid_agent_name(mm.group(1))
                        else f"worker-{mm.group(2)[:8]}"
                    )
                    swarm_added_cids.add(mm.group(2))
            if '"name"' in content and '"conversation_id"' in content:
                for mm in re.finditer(
                    r'"name"\s*:\s*"([^"]+)"[^}]*?"conversation_id"\s*:\s*"([0-9a-f-]{36})"',
                    content,
                ):
                    cid_map[mm.group(2)] = (
                        mm.group(1)
                        if rsi_burn_policy.is_valid_agent_name(mm.group(1))
                        else f"worker-{mm.group(2)[:8]}"
                    )
                    swarm_added_cids.add(mm.group(2))
            for cid_m in re.finditer(
                r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
                content,
            ):
                cid = cid_m.group(1)
                if cid not in cid_map and pending_add_names:
                    low = content.lower()
                    if (
                        '"board"' in content
                        or '"state"' in content
                        or "added" in low
                        or "member" in low
                    ):
                        cid_map[cid] = pending_add_names.pop(0)
                        swarm_added_cids.add(cid)

    margin = since_dt - datetime.timedelta(minutes=5)
    for d in brain_root.iterdir():
        if not d.is_dir() or len(d.name) != 36 or d.name in cid_map:
            continue
        tp = d / ".system_generated/logs/transcript.jsonl"
        if not tp.exists():
            continue
        mtime = datetime.datetime.fromtimestamp(tp.stat().st_mtime, tz=datetime.UTC)
        if mtime < margin:
            continue
        head_txt = "\n".join(tp.read_text(errors="ignore").splitlines()[:8])
        # Never swallow unrelated top-level user chats or subagents of other sessions.
        if '"type": "USER_INPUT"' in head_txt or '"type":"USER_INPUT"' in head_txt:
            continue
        m_sender = re.search(r"sender=([0-9a-f-]{36})", head_txt)
        if m_sender and m_sender.group(1) not in cid_map:
            continue
        m_name = re.search(
            r"You are `([^`]+)`|roster name `([^`]+)`|Swarm Worker \(([^)]+)\)",
            head_txt,
        )
        if m_name or (m_sender and m_sender.group(1) in cid_map):
            raw_label = (
                (m_name.group(1) or m_name.group(2) or m_name.group(3))
                if m_name
                else ""
            )
            label = (
                raw_label
                if rsi_burn_policy.is_valid_agent_name(raw_label)
                else f"worker-{d.name[:8]}"
            )
            cid_map[d.name] = label

    killed_cids = {
        cid
        for cid, name in cid_map.items()
        if cid != coordinator_id
        and (
            name in killed_names
            or (cid not in swarm_added_cids and subagent_active.get(cid) is False)
        )
    }
    return cid_map, killed_cids


def _eq(fi: int, cr: int, out: int) -> float:
    return float(fi) + 0.1 * float(cr) + 6.0 * float(out)


def _role_thresholds(name: str) -> tuple[int, int, str] | None:
    """Return ``(avg_ctx_limit, cold_miss_limit, action_hint)`` by swarm role."""
    return rsi_burn_policy.role_thresholds(name)


def _role_family(name: str) -> str:
    """Strip trailing ``-<N>`` suffix so rotations of one role group together."""
    return re.sub(r"-\d+$", "", name)


def audit_window(
    brain_root: pathlib.Path,
    coordinator_id: str,
    since_dt: datetime.datetime,
    until_dt: datetime.datetime,
    *,
    max_watcher_share_pct: float | None = None,
    min_watcher_eq_per_hr: float | None = None,
    max_neon_worker_share_pct: float | None = None,
    min_neon_worker_eq_per_hr: float | None = None,
    max_neon_worker_avg_ctx: int | None = None,
    max_neon_worker_cold_miss: int | None = None,
) -> dict[str, Any]:
    """Aggregate token burn telemetry and `[BURN-WARN]` checks across a time window."""
    default_share, default_eq_floor = _watcher_burn_thresholds()
    (
        default_neon_share,
        default_neon_eq_floor,
        default_neon_ctx,
        default_neon_cold,
    ) = _neon_worker_burn_thresholds()
    watcher_share_cap = (
        default_share if max_watcher_share_pct is None else float(max_watcher_share_pct)
    )
    watcher_eq_floor = (
        default_eq_floor
        if min_watcher_eq_per_hr is None
        else float(min_watcher_eq_per_hr)
    )
    neon_share_cap = (
        default_neon_share
        if max_neon_worker_share_pct is None
        else float(max_neon_worker_share_pct)
    )
    neon_eq_floor = (
        default_neon_eq_floor
        if min_neon_worker_eq_per_hr is None
        else float(min_neon_worker_eq_per_hr)
    )
    neon_ctx_cap = (
        default_neon_ctx
        if max_neon_worker_avg_ctx is None
        else int(max_neon_worker_avg_ctx)
    )
    neon_cold_cap = (
        default_neon_cold
        if max_neon_worker_cold_miss is None
        else int(max_neon_worker_cold_miss)
    )
    elapsed_sec = max(1.0, (until_dt - since_dt).total_seconds())
    scale_to_hr = 3600.0 / elapsed_sec
    cid_map, killed_cids = _discover_swarm_cids(brain_root, coordinator_id, since_dt)

    by_agent: dict[str, dict[str, Any]] = {}
    by_model: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
    tot = [0, 0, 0, 0]
    neon_worker_tot = [0, 0, 0]
    warnings: list[str] = []

    for cid, name in sorted(cid_map.items(), key=lambda kv: kv[1]):
        tp_full = brain_root / cid / ".system_generated/logs/transcript_full.jsonl"
        tp_compact = brain_root / cid / ".system_generated/logs/transcript.jsonl"
        use_full = (
            name.startswith("lane-") or name.startswith("coder-")
        ) and tp_full.exists()
        tp = tp_full if use_full else tp_compact
        if not tp.exists():
            continue
        c = fi = cr = out = misses = max_single_fi = 0
        poll_tracker = rsi_burn_policy.PollingTracker()
        neon_fi = neon_cr = neon_out = 0
        last_model = "unknown"
        disallowed_models: set[str] = set()
        models: dict[str, int] = collections.defaultdict(int)
        for line in tp.read_text(errors="ignore").splitlines():
            try:
                o = json.loads(line)
            except Exception:
                continue
            if "input_tokens" not in o and "output_tokens" not in o:
                continue
            ts = _parse_iso(o.get("created_at"))
            if ts is None or ts < since_dt or ts > until_dt:
                continue
            inp = int(o.get("input_tokens") or 0)
            cache = int(o.get("cache_read_tokens") or 0)
            out_t = int(o.get("output_tokens") or 0)
            m = str(o.get("model") or "unknown")
            last_model = m
            c += 1
            fi += inp
            cr += cache
            out += out_t
            max_single_fi = max(max_single_fi, inp)
            if inp > 25000:
                misses += 1
            if name.startswith("lane-") or name.startswith("coder-"):
                for tc in o.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        poll_tracker.record(tc)
            fam, eff = rsi_swarm_guard.classify_swarm_model(m)
            if fam in {"carbon", "third_party"}:
                disallowed_models.add(m)
            elif name != "coordinator" and fam == "neon":
                neon_fi += inp
                neon_cr += cache
                neon_out += out_t
                neon_worker_tot[0] += inp
                neon_worker_tot[1] += cache
                neon_worker_tot[2] += out_t
                if eff == "xhigh" or rsi_swarm_guard.is_helium_locked_role(name):
                    disallowed_models.add(m)
            models[m] += 1
            by_model[m][0] += 1
            by_model[m][1] += inp
            by_model[m][2] += cache
            by_model[m][3] += out_t
            tot[0] += 1
            tot[1] += inp
            tot[2] += cache
            tot[3] += out_t
        if c:
            eq_w = _eq(fi, cr, out)
            neon_eq_w = _eq(neon_fi, neon_cr, neon_out)
            avg_ctx = round((fi + cr) / c)
            by_agent[name] = {
                "cid": cid,
                "killed": cid in killed_cids,
                "calls": c,
                "calls_per_hr": round(c * scale_to_hr, 1),
                "fresh_in_per_hr": round(fi * scale_to_hr),
                "cache_read_per_hr": round(cr * scale_to_hr),
                "output_per_hr": round(out * scale_to_hr),
                "avg_ctx": avg_ctx,
                "max_single_fresh_in": max_single_fi,
                "cold_misses_gt25k": misses,
                "poll_calls": poll_tracker.poll_calls,
                "eq_per_hr": round(eq_w * scale_to_hr),
                "neon_eq_per_hr": round(neon_eq_w * scale_to_hr),
                "last_model": last_model,
                "disallowed_models": sorted(disallowed_models),
                "models": dict(models),
            }

    tot_eq = max(1.0, _eq(tot[1], tot[2], tot[3]))
    tot_eq_hr = tot_eq * scale_to_hr
    neon_worker_eq_hr = (
        _eq(neon_worker_tot[0], neon_worker_tot[1], neon_worker_tot[2]) * scale_to_hr
    )
    neon_worker_share_pct = 100.0 * neon_worker_eq_hr / max(1.0, tot_eq_hr)
    active_neon_workers: list[str] = []
    killed_by_family: collections.Counter[str] = collections.Counter()
    for name, a in by_agent.items():
        share = 100.0 * a["eq_per_hr"] / max(1.0, tot_eq_hr)
        a["eq_share_pct"] = round(share, 1)
        limits = _role_thresholds(name)
        last_fam, _ = rsi_swarm_guard.classify_swarm_model(
            str(a.get("last_model") or "")
        )
        is_active_neon = (
            not a.get("killed") and name != "coordinator" and last_fam == "neon"
        )
        if is_active_neon:
            active_neon_workers.append(name)
        if limits is not None and is_active_neon:
            ctx_limit = min(limits[0], neon_ctx_cap)
            cold_limit = min(limits[1], neon_cold_cap)
            hint = "down-tier/retire Neon worker after deliverable"
        elif limits is not None:
            ctx_limit, cold_limit, hint = limits
        else:
            ctx_limit = cold_limit = 0
            hint = ""
        a["ctx_limit"] = ctx_limit if limits is not None else None
        if a.get("disallowed_models"):
            bad = ", ".join(a["disallowed_models"])
            warnings.append(
                f"[BURN-WARN] {name} used disallowed model(s) [{bad}] "
                "(violates Gemini Neon/Helium policy)"
            )
        if a.get("killed"):
            if not name.startswith("worker-"):
                killed_by_family[_role_family(name)] += 1
            continue
        if limits is not None:
            if a["avg_ctx"] > ctx_limit:
                warnings.append(
                    f"[BURN-WARN] {name} avg_ctx={a['avg_ctx'] // 1000}K > "
                    f"{ctx_limit // 1000}K ({hint})"
                )
            if a["max_single_fresh_in"] > cold_limit:
                warnings.append(
                    f"[BURN-WARN] {name} cold_miss={a['max_single_fresh_in'] // 1000}K > "
                    f"{cold_limit // 1000}K"
                )
        if (
            (name.startswith("monitor") or name.startswith("perf-watch"))
            and share > watcher_share_cap
            and a["eq_per_hr"] >= watcher_eq_floor
        ):
            warnings.append(
                f"[BURN-WARN] {name} watcher share={share:.1f}% > "
                f"{watcher_share_cap:.1f}% "
                f"(eq={a['eq_per_hr'] / 1e3:.0f}K/h >= "
                f"{watcher_eq_floor / 1e3:.0f}K/h)"
            )
        if name == "coordinator" and a["calls_per_hr"] > 80.0:
            warnings.append(
                f"[BURN-WARN] coordinator calls={a['calls_per_hr']:.0f}/h > 80/h (use mentions_only=true)"
            )
        if a["poll_calls"] > 0:
            warnings.append(
                f"[BURN-WARN] {name} used {a['poll_calls']} schedule/manage_task polling call(s)"
            )
    if neon_worker_share_pct > neon_share_cap and neon_worker_eq_hr >= neon_eq_floor:
        active_str = ",".join(sorted(active_neon_workers)) or "none"
        warnings.append(
            f"[BURN-WARN] neon_workers share={neon_worker_share_pct:.1f}% > "
            f"{neon_share_cap:.1f}% (eq={neon_worker_eq_hr / 1e6:.2f}M/h >= "
            f"{neon_eq_floor / 1e6:.2f}M/h, active={active_str} — down-tier "
            "lingering Neon workers or recalibrate configs/rsi_harness.json)"
        )
    for fam, count in sorted(killed_by_family.items()):
        if count >= 3 and fam not in ("verifier",):
            warnings.append(
                f"[BURN-WARN] role '{fam}' rotated {count}x in window — audit threshold/brief churn"
            )

    hit_pct = 100.0 * tot[2] / max(1, tot[1] + tot[2])
    return {
        "coordinator_id": coordinator_id,
        "since_utc": since_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "until_utc": until_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_min": round(elapsed_sec / 60.0, 2),
        "discovered_cids": len(cid_map),
        "totals": {
            "calls": tot[0],
            "calls_per_hr": round(tot[0] * scale_to_hr, 1),
            "fresh_in_per_hr": round(tot[1] * scale_to_hr),
            "cache_read_per_hr": round(tot[2] * scale_to_hr),
            "output_per_hr": round(tot[3] * scale_to_hr),
            "cache_hit_pct": round(hit_pct, 2),
            "eq_per_hr": round(tot_eq_hr),
            "neon_worker_eq_per_hr": round(neon_worker_eq_hr),
            "neon_worker_share_pct": round(neon_worker_share_pct, 2),
            "active_neon_workers": sorted(active_neon_workers),
        },
        "warnings": warnings,
        "by_agent": dict(sorted(by_agent.items(), key=lambda kv: -kv[1]["eq_per_hr"])),
        "by_model": {
            m: {
                "calls_per_hr": round(v[0] * scale_to_hr, 1),
                "fresh_in_per_hr": round(v[1] * scale_to_hr),
                "cache_read_per_hr": round(v[2] * scale_to_hr),
                "output_per_hr": round(v[3] * scale_to_hr),
                "eq_per_hr": round(_eq(v[1], v[2], v[3]) * scale_to_hr),
            }
            for m, v in sorted(
                by_model.items(), key=lambda kv: -_eq(kv[1][1], kv[1][2], kv[1][3])
            )
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audit swarm token burn rate from transcripts."
    )
    p.add_argument("--brain-root", type=pathlib.Path, default=DEFAULT_BRAIN_ROOT)
    p.add_argument("--coordinator-id", default="", help="Auto-detected if omitted.")
    p.add_argument("--window_min", type=float, default=60.0)
    p.add_argument("--since_iso", default="")
    p.add_argument("--until_iso", default="")
    p.add_argument(
        "--out_json",
        default="",
        help=(
            "Optional JSON output path ('default'/'auto' writes atomically to "
            "~/.cache/stepcovnet/campaign/swarm_burn_latest.json, honoring "
            "STEPCOVNET_CAMPAIGN_STATE_DIR)."
        ),
    )
    p.add_argument(
        "--compare_json",
        default="",
        help=(
            "Optional baseline burn JSON path ('default'/'auto' reads "
            "persistent swarm_burn_latest.json with /tmp fallback)."
        ),
    )
    return p


def main() -> int:
    args = _build_parser().parse_args()
    coord_id = _detect_coordinator_id(args.brain_root, args.coordinator_id)
    until_dt = (
        _parse_iso(args.until_iso)
        if args.until_iso
        else datetime.datetime.now(datetime.UTC)
    )
    assert until_dt is not None
    since_dt = (
        _parse_iso(args.since_iso)
        if args.since_iso
        else until_dt - datetime.timedelta(minutes=args.window_min)
    )
    assert since_dt is not None

    rep = audit_window(args.brain_root, coord_id, since_dt, until_dt)
    t = rep["totals"]
    print(
        f"SWARM BURN {rep['since_utc']} -> {rep['until_utc']} ({rep['elapsed_min']:.1f}m, cids={rep['discovered_cids']}): "
        f"calls={t['calls_per_hr']:.0f}/h | fresh={t['fresh_in_per_hr'] / 1e6:.2f}M/h | "
        f"cache={t['cache_read_per_hr'] / 1e6:.2f}M/h ({t['cache_hit_pct']:.1f}%) | "
        f"out={t['output_per_hr'] / 1e3:.1f}K/h | eq={t['eq_per_hr'] / 1e6:.2f}M/h"
    )
    for name, a in rep["by_agent"].items():
        print(
            f"  {name:14s} calls={a['calls_per_hr']:5.1f}/h | fi={a['fresh_in_per_hr'] / 1e6:4.2f}M/h | "
            f"cr={a['cache_read_per_hr'] / 1e6:5.1f}M/h | out={a['output_per_hr'] / 1e3:5.1f}K/h | "
            f"avgCtx={a['avg_ctx'] / 1e3:5.1f}K | eq={a['eq_per_hr'] / 1e6:4.2f}M/h ({a['eq_share_pct']:4.1f}%)"
        )
    if t["neon_worker_eq_per_hr"] > 0:
        active_str = ",".join(t["active_neon_workers"]) or "none"
        print(
            f"  [neon-workers] eq={t['neon_worker_eq_per_hr'] / 1e6:.2f}M/h "
            f"({t['neon_worker_share_pct']:.1f}% of swarm) | active={active_str}"
        )
    for w in rep["warnings"]:
        print(w)

    if args.compare_json:
        cmp_p = (
            common.resolve_campaign_state_read_path(common.DEFAULT_BURN_JSON_NAME)
            if str(args.compare_json).strip().lower() in ("default", "auto")
            else pathlib.Path(args.compare_json)
        )
        prev = json.loads(cmp_p.read_text(encoding="utf-8"))["totals"]
        print("VS BASELINE:")
        for k in (
            "calls_per_hr",
            "fresh_in_per_hr",
            "cache_read_per_hr",
            "output_per_hr",
            "eq_per_hr",
        ):
            delta = 100.0 * (t[k] - prev[k]) / max(1e-9, float(prev[k]))
            print(f"  {k:18s}: {prev[k]:.0f} -> {t[k]:.0f} ({delta:+.1f}%)")

    if args.out_json:
        out_p = (
            common.default_campaign_state_file(common.DEFAULT_BURN_JSON_NAME)
            if str(args.out_json).strip().lower() in ("default", "auto")
            else pathlib.Path(args.out_json)
        )
        common.atomic_write_json(out_p, rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
