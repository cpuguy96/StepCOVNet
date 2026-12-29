"""Repo-generic swarm directory discovery, board classification, and roster state."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

_MODEL_LABELS: dict[str, str] = {
    "gemini-4-neon-xhigh": "Neon XHigh",
    "gemini-4-neon-high": "Neon High",
    "gemini-4-neon-medium": "Neon Med",
    "gemini-helium-high": "Helium High",
    "gemini-helium-medium": "Helium Med",
    "gemini-helium-low": "Helium Low",
    "gemini-3-pro-high": "Pro High",
    "gemini-3-pro-low": "Pro Low",
    "gemini-3-flash": "Flash",
}

_EXPLICIT_ALERT_TOKENS: tuple[str, ...] = (
    "[warn]",
    "[meta-warn]",
    "[burn-warn]",
    "[block]",
    "[blocked]",
    "[overtrain-warn]",
    "[perf warning]",
)
_EXPLICIT_ALERT_RE = re.compile(r"\boom\b")


_META_CHATTER_TOKENS: tuple[str, ...] = (
    "dashboard",
    "screenshot",
    "favicon",
    "viewport",
    "drawer",
    "live_dashboard",
    "css",
    "tooltip",
)


def _safe_mtime(path: pathlib.Path) -> float:
    """Return file mtime in seconds, or ``0.0`` if the file vanished."""
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return 0.0


def _safe_read_json(path: pathlib.Path) -> Any:
    """Read and decode a JSON file, returning ``None`` on missing or invalid JSON.

    Args:
        path: Path to JSON file.

    Returns:
        Decoded JSON value or `None`.
    """
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError):
        return None


def discover_swarm_dir(
    repo_root: pathlib.Path,
    swarm_dir_arg: str = "auto",
    *,
    brain_root: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Resolve active swarm directory explicitly or by scanning Antigravity brain dirs.

    Args:
        repo_root: Active repository root used to prefer matching workspace swarms.
        swarm_dir_arg: Explicit path, `"auto"`, or `"none"`.
        brain_root: Optional override for `~/.gemini/antigravity/brain`.

    Returns:
        Path to the selected swarm directory, or `None` for standalone mode.
    """
    arg = (swarm_dir_arg or "auto").strip()
    if arg.lower() in ("none", "off", "disabled"):
        return None
    if arg.lower() != "auto":
        explicit = pathlib.Path(arg).expanduser()
        return explicit if explicit.is_dir() else None

    root = (
        brain_root
        if brain_root is not None
        else pathlib.Path.home() / ".gemini" / "antigravity" / "brain"
    )
    if not root.is_dir():
        return None

    repo_name = repo_root.resolve().name.lower()
    candidates: list[tuple[int, float, pathlib.Path]] = []
    for board in root.glob("*/.system_generated/swarm/board.jsonl"):
        sdir = board.parent
        mtime = _safe_mtime(board)
        match_score = 0
        members_raw = _safe_read_json(sdir / "members.json")
        if isinstance(members_raw, dict):
            title = str(members_raw.get("title") or "").lower()
            if repo_name and repo_name in title:
                match_score += 2
            members_map = members_raw.get("members")
            if isinstance(members_map, dict):
                for m in members_map.values():
                    if isinstance(m, dict):
                        ws = str(m.get("workspace") or "").lower()
                        if repo_name and repo_name in ws:
                            match_score += 1
                            break
        candidates.append((match_score, mtime, sdir))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def classify_board_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Classify a swarm board message into category, ML-milestone, and crisp summary.

    Args:
        msg: Raw decoded JSON object from `board.jsonl`.

    Returns:
        Enriched message dictionary.
    """
    text = str(msg.get("text") or "")
    low = text.lower()
    agent = str(msg.get("agent") or "")
    kind = str(msg.get("kind") or "")

    category = "update"
    is_milestone = False
    is_alert = False
    has_explicit_alert = any(tok in low for tok in _EXPLICIT_ALERT_TOKENS) or bool(
        _EXPLICIT_ALERT_RE.search(low)
    )

    if kind == "assignment" or "you are the " in low[:160]:
        category = "assignment"
    elif "[done]" in low:
        category = "alert" if has_explicit_alert else "done"
        is_alert = has_explicit_alert
        is_milestone = True
    elif has_explicit_alert or any(
        tok in low for tok in ("urgent abort", "smoking gun", "poisoned")
    ):
        category = (
            "warn"
            if any(
                tok in low
                for tok in ("[warn]", "[burn-warn]", "[meta-warn]", "[perf warning]")
            )
            else "alert"
        )
        is_alert = True
        is_milestone = True
    elif "15m telemetry" in low or agent.startswith("perf-watch"):
        category = "telemetry"
        is_milestone = True

    agent_low = agent.lower()
    is_dashboard_or_monitor = (
        agent_low.startswith(("coder-dashboard", "monitor"))
        or "dashboard" in agent_low
        or "@coder-dashboard" in low[:260]
    )
    is_meta_chatter = is_dashboard_or_monitor or (
        not is_alert and any(tok in low[:260] for tok in _META_CHATTER_TOKENS)
    )
    is_ml_milestone = bool(is_milestone and not is_meta_chatter)

    cleaned: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
        s = re.sub(r"`([^`]*)`", r"\1", s)
        s = re.sub(r"\s+", " ", s)
        cleaned.append(s)

    summary = ""
    if cleaned:
        first = re.sub(r"^(?:@[a-z0-9_-]+\s+)+", "", cleaned[0], flags=re.I).strip()
        first = first or cleaned[0]
        if (first.endswith(":") or len(first) < 36) and len(cleaned) > 1:
            nxt = re.sub(r"^(?:[-*•]\s+|Line\s+\d+:\s*)", "", cleaned[1], flags=re.I)
            joiner = " " if first.endswith(":") else " | "
            summary = f"{first}{joiner}{nxt.strip()}".strip()
        else:
            summary = first
    if len(summary) > 165:
        summary = summary[:162].rstrip() + "..."

    enriched = dict(msg)
    enriched["text"] = text[:420]
    enriched["category"] = category
    enriched["is_milestone"] = is_milestone
    enriched["is_ml_milestone"] = is_ml_milestone
    enriched["is_meta_chatter"] = is_meta_chatter
    enriched["is_alert"] = is_alert
    enriched["summary"] = summary
    return enriched


def _default_ctx_cap(name: str) -> int:
    """Return default context token cap for a member role prefix."""
    if name == "coordinator":
        return 250_000
    if name.startswith(("coder-", "researcher-")):
        return 220_000
    if name.startswith("lane-"):
        return 120_000
    if name.startswith(("perf-watch", "monitor", "analyst")):
        return 90_000
    return 150_000


def _member_group(name: str, role: str) -> str:
    """Map a member name/role to a topology cluster."""
    low = name.lower()
    if low == "coordinator" or role == "coordinator":
        return "coordinator"
    if low.startswith("lane-"):
        return "lane"
    if low.startswith(("researcher", "analyst")):
        return "research"
    if low.startswith("coder"):
        return "coder"
    return "watcher"


def collect_swarm_state(
    swarm_dir: pathlib.Path | None,
    burn: dict[str, Any] | None = None,
    *,
    active_lane_kinds: set[str] | None = None,
) -> dict[str, Any]:
    """Load swarm plan, live members, topology metadata, and enriched board messages.

    Args:
        swarm_dir: Path to active swarm directory, or `None` for standalone mode.
        burn: Optional `_tmp/latest_burn.json` dict with `by_agent` token telemetry.
        active_lane_kinds: Set of currently busy compute lane tags (`gpu`, `tpu`, `local`).

    Returns:
        Structured swarm dictionary (`mode`, `title`, `plan`, `members`, `counts`,
        `head_seq`, `messages`).
    """
    if swarm_dir is None or not swarm_dir.is_dir():
        return {
            "mode": "standalone",
            "swarm_dir": "",
            "title": "StepCOVNet Autoresearch Mission Control",
            "plan": {},
            "members": {},
            "counts": {
                "active": 0,
                "working": 0,
                "lane_running": 0,
                "waiting": 0,
                "killed": 0,
                "live_total": 0,
            },
            "head_seq": 0,
            "messages": [],
        }

    plan = _safe_read_json(swarm_dir / "plan.json")
    plan_dict = plan if isinstance(plan, dict) else {}
    members_raw = _safe_read_json(swarm_dir / "members.json")
    members_dict = members_raw if isinstance(members_raw, dict) else {}
    raw_members_in = members_dict.get("members")
    members_in: dict[str, Any] = (
        raw_members_in if isinstance(raw_members_in, dict) else {}
    )

    board_msgs: list[dict[str, Any]] = []
    last_post_by_agent: dict[str, dict[str, Any]] = {}
    board_path = swarm_dir / "board.jsonl"
    if board_path.is_file():
        lines = board_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for raw_ln in lines[-200:]:
            try:
                parsed = json.loads(raw_ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            enriched = classify_board_message(parsed)
            board_msgs.append(enriched)
            ag = str(enriched.get("agent") or "")
            if ag:
                last_post_by_agent[ag] = {
                    "seq": enriched.get("seq"),
                    "time": enriched.get("time"),
                }

    raw_by_agent = burn.get("by_agent") if isinstance(burn, dict) else None
    by_agent: dict[str, Any] = raw_by_agent if isinstance(raw_by_agent, dict) else {}
    active_lanes = {k.lower() for k in (active_lane_kinds or set())}
    raw_tasks = plan_dict.get("tasks")
    tasks_map: dict[str, Any] = raw_tasks if isinstance(raw_tasks, dict) else {}

    members_out: dict[str, Any] = {}
    working_n = lane_running_n = waiting_n = killed_n = 0
    for name, m in members_in.items():
        if not isinstance(m, dict):
            continue
        killed = bool(m.get("killed") or m.get("phase") == "KILLED")
        wake_mode = str(m.get("wake_mode") or "")
        low_name = name.lower()
        owns_active_lane = (
            not killed
            and low_name.startswith("lane-")
            and (
                ("tpu" in low_name and "tpu" in active_lanes)
                or ("gpu" in low_name and "gpu" in active_lanes)
                or ("local" in low_name and "local" in active_lanes)
            )
        )
        if killed:
            state = "killed"
            killed_n += 1
        elif wake_mode == "working":
            state = "working"
            working_n += 1
        elif owns_active_lane:
            state = "running"
            lane_running_n += 1
        else:
            state = "waiting"
            waiting_n += 1

        model_id = str(m.get("applied_model") or m.get("model") or "")
        raw_ab = by_agent.get(name)
        agent_burn: dict[str, Any] = raw_ab if isinstance(raw_ab, dict) else {}
        lp = last_post_by_agent.get(name, {})
        ctx_limit = int(agent_burn.get("ctx_limit") or _default_ctx_cap(name))
        ctx_used = int(
            agent_burn.get("ctx_tokens")
            or agent_burn.get("last_input_tokens")
            or agent_burn.get("input_tokens")
            or 0
        )
        ctx_pct = round(min(100.0, 100.0 * ctx_used / max(1, ctx_limit)), 1)
        members_out[name] = {
            **m,
            "killed": killed,
            "state": state,
            "group": _member_group(name, str(m.get("role") or "")),
            "task": str(tasks_map.get(name) or ""),
            "model_display_name": _MODEL_LABELS.get(
                model_id, model_id.replace("gemini-", "")
            ),
            "ctx_limit": ctx_limit,
            "ctx_used": ctx_used,
            "ctx_pct": ctx_pct,
            "calls_per_hr": agent_burn.get("calls_per_hr"),
            "eq_per_hr": agent_burn.get("eq_per_hr"),
            "last_post_seq": lp.get("seq"),
            "last_post_time": lp.get("time"),
        }

    raw_goal = plan_dict.get("goal")
    goal: dict[str, Any] = raw_goal if isinstance(raw_goal, dict) else {}
    title = (
        str(members_dict.get("title") or "")
        or str(goal.get("title") or "")
        or "StepCOVNet Mission Control"
    )
    return {
        "mode": "swarm",
        "swarm_dir": str(swarm_dir),
        "title": title,
        "plan": plan_dict,
        "members": members_out,
        "counts": {
            "active": working_n + lane_running_n,
            "working": working_n,
            "lane_running": lane_running_n,
            "waiting": waiting_n,
            "killed": killed_n,
            "live_total": working_n + lane_running_n + waiting_n,
        },
        "head_seq": int(board_msgs[-1].get("seq", 0)) if board_msgs else 0,
        "messages": board_msgs,
    }
