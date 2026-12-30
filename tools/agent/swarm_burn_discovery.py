"""Swarm transcript CID discovery and lifecycle classification helpers."""

from __future__ import annotations

import datetime
import json
import pathlib
import re
from typing import Any

from tools.agent import rsi_burn_policy

_UUID_PAT = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_UUID_FULL_RE = re.compile(rf"^{_UUID_PAT}$")
_UUID_FIND_RE = re.compile(rf"({_UUID_PAT})")
_SENDER_RE = re.compile(rf"\bsender=({_UUID_PAT})\b")
_CONVERSATION_ID_RE = re.compile(rf'"conversationId"\s*:\s*"({_UUID_PAT})"')
_TOOL_HEADER_RE = re.compile(r"^(?:(?:Created At|Completed At):[^\n]*\n)+")
_WORKER_LABEL_RE = re.compile(
    r"You are `([^`]+)`|roster name `([^`]+)`|Swarm Worker \(([^)]+)\)"
)
_CID_KEYS = ("conversationId", "conversation_id")
_NON_SWARM_OUTPUT_PREFIXES = ("Showing lines ", "Command exited with code ")


def _parse_json_object(body: str) -> dict[str, Any] | None:
    """Parse a top-level JSON dict (or double-encoded dict string) from tool output."""
    text = body.strip()
    if not text or text[0] not in ("{", '"'):
        return None
    try:
        parsed: Any = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, str):
        inner = parsed.strip()
        if not inner.startswith("{"):
            return None
        try:
            parsed = json.loads(inner)
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _expand_add_names(args: dict[str, Any], base_name: str) -> list[str]:
    """Expand ``swarm(action='add')`` base name across ``tasks`` or ``n > 1``."""
    raw_tasks = args.get("tasks")
    if isinstance(raw_tasks, str) and raw_tasks.strip():
        try:
            tasks: Any = json.loads(rsi_burn_policy.unquote(raw_tasks))
        except json.JSONDecodeError:
            tasks = None
    else:
        tasks = raw_tasks
    if isinstance(tasks, list) and tasks:
        return [f"{base_name}-{i}" for i in range(1, len(tasks) + 1)]
    raw_n = rsi_burn_policy.unquote(args.get("n"))
    if raw_n:
        try:
            count = int(raw_n)
        except ValueError:
            count = 1
        if count > 1:
            return [f"{base_name}-{i}" for i in range(1, count + 1)]
    return [base_name]


def _explicit_add_entry(payload: dict[str, Any]) -> tuple[str, str] | None:
    """Return ``(raw_name, cid)`` when ``payload`` is a swarm add result."""
    if "messages" in payload or "request_id" in payload:
        return None
    status = str(payload.get("status") or "").lower()
    if "status" in payload and status != "added":
        return None
    raw_name = payload.get("name")
    if not isinstance(raw_name, str) or not raw_name:
        return None
    for key in _CID_KEYS:
        val = payload.get(key)
        if isinstance(val, str) and _UUID_FULL_RE.fullmatch(val):
            return raw_name, val
    return None


def _explicit_killed_name(payload: dict[str, Any]) -> str | None:
    """Return valid roster name when ``payload`` is a swarm kill result."""
    if str(payload.get("status") or "").lower() != "killed":
        return None
    raw_name = payload.get("name")
    if isinstance(raw_name, str) and rsi_burn_policy.is_valid_agent_name(raw_name):
        return raw_name
    return None


def _process_tool_calls(
    tool_calls: list[Any],
    pending_add_names: list[str],
    killed_names: set[str],
    subagent_active: dict[str, bool],
) -> None:
    """Update pending adds, killed names, and subagent liveness from tool calls."""
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        tname = tc.get("name")
        args = rsi_burn_policy.extract_tool_args(tc)
        if tname == "swarm":
            action = rsi_burn_policy.unquote(args.get("action"))
            aname = rsi_burn_policy.unquote(args.get("name"))
            if action == "add" and rsi_burn_policy.is_valid_agent_name(aname):
                expanded = _expand_add_names(args, aname)
                pending_add_names.extend(expanded)
                killed_names.difference_update(expanded)
            elif action == "kill" and rsi_burn_policy.is_valid_agent_name(aname):
                killed_names.add(aname)
        elif tname == "send_message":
            recip = rsi_burn_policy.unquote(args.get("Recipient"))
            if recip and recip in subagent_active:
                subagent_active[recip] = True


def _scan_recent_worker_dirs(
    brain_root: pathlib.Path,
    cid_map: dict[str, str],
    since_dt: datetime.datetime,
) -> None:
    """Discover recent worker/subagent transcripts linked to ``cid_map``."""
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
        m_sender = _SENDER_RE.search(head_txt)
        if m_sender and m_sender.group(1) not in cid_map:
            continue
        m_name = _WORKER_LABEL_RE.search(head_txt)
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


def discover_swarm_cids(
    brain_root: pathlib.Path,
    coordinator_id: str,
    since_dt: datetime.datetime,
) -> tuple[dict[str, str], set[str]]:
    """Map conversationId -> roster name and identify killed/completed worker CIDs."""
    cid_map: dict[str, str] = {coordinator_id: "coordinator"}
    swarm_added_cids: set[str] = set()
    killed_names: set[str] = set()
    subagent_active: dict[str, bool] = {}

    logs_dir = brain_root / coordinator_id / ".system_generated/logs"
    full_log = logs_dir / "transcript_full.jsonl"
    log_path = full_log if full_log.exists() else logs_dir / "transcript.jsonl"
    if log_path.exists():
        pending_add_names: list[str] = []
        for line in log_path.read_text(errors="ignore").splitlines():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            _process_tool_calls(
                obj.get("tool_calls") or [],
                pending_add_names,
                killed_names,
                subagent_active,
            )
            obj_type = obj.get("type")
            if obj_type in ("USER_INPUT", "PLANNER_RESPONSE"):
                continue
            content = str(obj.get("content") or "")
            body = _TOOL_HEADER_RE.sub("", content).lstrip()
            if obj_type == "SYSTEM_MESSAGE":
                m_sender = _SENDER_RE.search(body)
                if m_sender:
                    subagent_active[m_sender.group(1)] = False
                continue
            if body.startswith(_NON_SWARM_OUTPUT_PREFIXES):
                continue
            if body.startswith("Created the following subagent"):
                if "conversationId" in body:
                    for sm in _CONVERSATION_ID_RE.finditer(body):
                        subagent_active.setdefault(sm.group(1), True)
                continue

            explicit_matched = False
            payload = _parse_json_object(body)
            if payload is not None:
                kname = _explicit_killed_name(payload)
                if kname is not None:
                    killed_names.add(kname)
                add_entry = _explicit_add_entry(payload)
                if add_entry is not None:
                    raw_n, cid = add_entry
                    is_valid = rsi_burn_policy.is_valid_agent_name(raw_n)
                    mapped = raw_n if is_valid else f"worker-{cid[:8]}"
                    cid_map[cid] = mapped
                    swarm_added_cids.add(cid)
                    explicit_matched = True
                    if mapped in pending_add_names:
                        pending_add_names.remove(mapped)
                    elif (
                        not is_valid
                        or str(payload.get("status") or "").lower() == "added"
                        or "open_board" in payload
                    ) and pending_add_names:
                        pending_add_names.pop(0)

            if (
                not explicit_matched
                and pending_add_names
                and '"messages"' not in body
                and '"request_id"' not in body
                and not body.startswith("head: #")
                and "| member |" not in body
            ):
                low = body.lower()
                if "added" in low or "member" in low:
                    for cid_m in _UUID_FIND_RE.finditer(body):
                        cid = cid_m.group(1)
                        if (
                            cid not in cid_map
                            and cid not in subagent_active
                            and pending_add_names
                        ):
                            cid_map[cid] = pending_add_names.pop(0)
                            swarm_added_cids.add(cid)

    _scan_recent_worker_dirs(brain_root, cid_map, since_dt)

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
