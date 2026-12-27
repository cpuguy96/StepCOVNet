"""Stdlib-only hang/stall guardrails for ``tools.agent.rsi_hook``.

Detects unwrapped WSL2 ``/mnt/<drive>/.../*.exe`` invocations (which can
zombie-hang over 9P/interop) and tracks active unreturned subagents or
unwatched background commands so ``Stop`` blocks silent unbounded waits.
"""

from __future__ import annotations

import json
import re
from typing import Any

from tools.agent import rsi_shell_parse

MAX_WATCHDOG_SECONDS = 900

_ENV_PREFIX_RE = re.compile(r"^(?:[A-Z_][A-Z0-9_]*=(?:\"[^\"]*\"|'[^']*'|\S*)\s+)+")
_COMMAND_LOOKUP_RE = re.compile(r"^command\s+(?:-[a-zA-Z]*[vV])(?:\s|$)")
_WRAPPER_PREFIX_RE = re.compile(
    r"^(?:command(?:\s+(?:--?|-[A-Za-z]+))*|"
    r"env(?:\s+(?:(?:-[uCS]|--(?:unset|chdir|split-string))\s+\S+|"
    r"--(?:unset|chdir|split-string)=\S+|--?|-[A-Za-z]+))*)\s+"
)
_WSL_EXE_HEAD_RE = re.compile(
    r"""^(?:"/mnt/[a-zA-Z]/[^"\n]*?\.exe"|'/mnt/[a-zA-Z]/[^'\n]*?\.exe'|/mnt/[a-zA-Z]/(?:\\.|[^\s"'])*?\.exe)(?:\s|$)""",
    re.IGNORECASE,
)
_OS_TIMEOUT_HEAD_RE = re.compile(r"^(?:/usr/bin/|/bin/)?timeout(?:\s|$)")
_BG_TASK_ID_RE = re.compile(
    r"^(?:Created At:[^\n]*\n)?Tool is running as a background task with task id:\s*([^\s\\]+)"
)
_SUBAGENT_CREATED_RE = re.compile(
    r'^(?:Created At:[^\n]*\n)?(?:Completed At:[^\n]*\n)?Created the following subagent:\s*\{[^}]*"conversationId"\s*:\s*"([^"]+)"',
    re.DOTALL,
)
_TASK_DONE_OR_CANCELED_RE = re.compile(
    r'Task id "([^"]+)" (?:finished with result:|was cancel(?:l)?ed)'
)
_STILL_RUNNING_RE = re.compile(
    r"(?:^|\bcontent=)Background command is still running after \d+s:"
)
_SENDER_RE = re.compile(r"\bsender=(\S+)")
_WATCH_CMD_HINT = "watch_run_perf.py"


def _unquote(value: Any) -> str:
    """Decode Antigravity transcript args that double-encode strings as JSON."""
    if value is None:
        return ""
    text = str(value).strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            return str(json.loads(text))
        except json.JSONDecodeError:
            return text[1:-1]
    return text


def _parse_int(value: Any) -> int | None:
    """Parse a positive/integer arg that may be JSON-encoded as a string."""
    raw = _unquote(value)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_bool(value: Any) -> bool:
    """Parse a boolean arg that may be JSON-encoded as a string."""
    if isinstance(value, bool):
        return value
    return _unquote(value).lower() == "true"


def _parse_str_list(value: Any) -> list[str]:
    """Parse a string-list arg that may be raw list or JSON-encoded string."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    raw = _unquote(value)
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return [str(v).strip() for v in parsed if str(v).strip()]
    return []


def has_unwrapped_wsl_exe(cmd: str) -> bool:
    """Return True if any shell segment executes a ``/mnt/<drive>/*.exe`` without ``timeout``."""
    for seg in rsi_shell_parse.split_shell_segments(cmd):
        head = seg.lstrip()
        is_lookup = False
        while True:
            if m_env := _ENV_PREFIX_RE.match(head):
                head = head[m_env.end() :].lstrip()
                continue
            if _COMMAND_LOOKUP_RE.match(head):
                is_lookup = True
                break
            if m_wrap := _WRAPPER_PREFIX_RE.match(head):
                head = head[m_wrap.end() :].lstrip()
                continue
            break
        if is_lookup or _OS_TIMEOUT_HEAD_RE.match(head):
            continue
        if _WSL_EXE_HEAD_RE.match(head):
            return True
    return False


def _is_covered_by_timer(
    target_id: str,
    target_step: int,
    active_timers: dict[str, tuple[int, str, int]],
) -> bool:
    """Return True if an active bounded watchdog timer covers ``target_id``."""
    for timer_step, cond, _duration in active_timers.values():
        if timer_step >= target_step and cond in ("", "never", "any", target_id):
            return True
    return False


def find_unwatched_waits(
    all_rows: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Return ``(unwatched_subagent_ids, unwatched_task_ids)`` still active in ``all_rows``.

    Tracks subagents launched via ``invoke_subagent`` or re-messaged via
    ``send_message``, non-daemon ``run_command`` background tasks lacking
    ``NotificationTimeoutSeconds`` (or whose one-shot notification already
    fired), and background ``run_workflow`` tasks, checking whether each is
    covered by a still-active bounded ``schedule(DurationSeconds<=900)`` timer.

    Args:
        all_rows: Transcript JSONL rows in chronological order.

    Returns:
        Tuple ``(unwatched_subagents, unwatched_tasks)`` sorted by ID.
    """
    known_children: set[str] = set()
    pending_subagents: dict[str, int] = {}
    unwatched_tasks: dict[str, int] = {}
    active_timers: dict[str, tuple[int, str, int]] = {}
    pending_calls: list[tuple[str | None, int, str, dict[str, Any]]] = []
    call_by_id: dict[str, tuple[int, str, dict[str, Any]]] = {}

    for row_idx, row in enumerate(all_rows):
        step_raw = row.get("step_index")
        step_idx = step_raw if isinstance(step_raw, int) else row_idx
        rtype = row.get("type")

        if rtype == "PLANNER_RESPONSE":
            pending_calls = []
            for call in row.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                name = str(call.get("name", ""))
                args = call.get("args") or call.get("arguments") or {}
                args_dict = args if isinstance(args, dict) else {}
                cid_raw = call.get("id") or call.get("tool_call_id")
                cid = cid_raw if isinstance(cid_raw, str) and cid_raw else None
                pending_calls.append((cid, step_idx, name, args_dict))
                if cid is not None:
                    call_by_id[cid] = (step_idx, name, args_dict)

                if name == "send_message":
                    if (
                        recip := _unquote(args_dict.get("Recipient"))
                    ) and recip in known_children:
                        pending_subagents[recip] = step_idx
                elif name == "manage_subagents":
                    action = _unquote(args_dict.get("Action")).lower()
                    if action == "kill_all":
                        pending_subagents.clear()
                        known_children.clear()
                    elif action == "kill":
                        for sub_id in _parse_str_list(args_dict.get("ConversationIds")):
                            pending_subagents.pop(sub_id, None)
                            known_children.discard(sub_id)
                elif (
                    name == "manage_task"
                    and _unquote(args_dict.get("Action")).lower() == "kill"
                    and (tid := _unquote(args_dict.get("TaskId")))
                ):
                    unwatched_tasks.pop(tid, None)
                    active_timers.pop(tid, None)

        elif rtype == "GENERIC":
            tcid = row.get("tool_call_id")
            if isinstance(tcid, str) and tcid in call_by_id:
                call_step, call_name, call_args = call_by_id[tcid]
                for idx_p, (p_cid, *_rest) in enumerate(pending_calls):
                    if p_cid == tcid:
                        pending_calls.pop(idx_p)
                        break
            elif pending_calls:
                _, call_step, call_name, call_args = pending_calls.pop(0)
            else:
                call_step, call_name, call_args = (step_idx, "", {})

            content = str(row.get("content", ""))
            if (
                call_name == "invoke_subagent"
                and (m_sub := _SUBAGENT_CREATED_RE.search(content)) is not None
            ):
                child_id = m_sub.group(1)
                known_children.add(child_id)
                pending_subagents[child_id] = call_step
                continue

            m_bg = _BG_TASK_ID_RE.search(content)
            if m_bg is None:
                continue
            tid = m_bg.group(1).strip(".,;:()'\"`")
            if not tid:
                continue
            if call_name == "schedule":
                dur = _parse_int(call_args.get("DurationSeconds"))
                cond = _unquote(call_args.get("TimerCondition"))
                if dur is not None and 0 < dur <= MAX_WATCHDOG_SECONDS:
                    active_timers[tid] = (call_step, cond, dur)
            elif call_name == "run_command":
                is_daemon = _parse_bool(call_args.get("IsDaemon"))
                notif = _parse_int(call_args.get("NotificationTimeoutSeconds"))
                cmd_str = _unquote(call_args.get("CommandLine"))
                if (
                    not is_daemon
                    and (notif is None or notif <= 0)
                    and _WATCH_CMD_HINT not in cmd_str
                ):
                    unwatched_tasks[tid] = call_step
            elif call_name == "run_workflow":
                unwatched_tasks[tid] = call_step

        elif rtype == "SYSTEM_MESSAGE":
            content = str(row.get("content", ""))
            m_sender = _SENDER_RE.search(content)
            sender = m_sender.group(1) if m_sender is not None else ""
            was_timer = sender in active_timers
            if sender in pending_subagents:
                pending_subagents.pop(sender, None)
            m_done = _TASK_DONE_OR_CANCELED_RE.search(content)
            if m_done is not None:
                done_tid = m_done.group(1)
                unwatched_tasks.pop(done_tid, None)
                active_timers.pop(done_tid, None)
            elif (
                _STILL_RUNNING_RE.search(content)
                and sender
                and sender not in known_children
            ):
                unwatched_tasks[sender] = step_idx
            elif was_timer:
                active_timers.pop(sender, None)
            if sender and not was_timer:
                for timer_id in [
                    t_id
                    for t_id, (_ts, t_cond, _dur) in active_timers.items()
                    if t_cond in ("any", sender)
                ]:
                    active_timers.pop(timer_id, None)

    uncovered_subs = sorted(
        cid
        for cid, launched_step in pending_subagents.items()
        if not _is_covered_by_timer(cid, launched_step, active_timers)
    )
    uncovered_tasks = sorted(
        tid
        for tid, launched_step in unwatched_tasks.items()
        if not _is_covered_by_timer(tid, launched_step, active_timers)
    )
    return (uncovered_subs, uncovered_tasks)


__all__ = [
    "MAX_WATCHDOG_SECONDS",
    "find_unwatched_waits",
    "has_unwrapped_wsl_exe",
]
