"""Shared stdlib-only swarm burn, polling, and live context-budget policies.

Single source of truth imported by both ``tools.agent.audit_swarm_burn`` and
``tools.agent.rsi_hook`` so role context limits, polling-call classification,
and live ``PreInvocation`` context-budget alarms never drift out of sync.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

CONTEXT_BUDGET_WARN_RATIO = 0.85
MIN_WATCHDOG_SECONDS = 300
MIN_COOLDOWN_SECONDS = 600
MAX_FREE_COOLDOWN_TIMERS = 2
_MAX_HEAD_BYTES = 16_384

_WORKER_ROLE_RE = re.compile(
    r"You are `([^`]+)`|roster name `([^`]+)`|Swarm Worker \(([^)]+)\)"
)
_NON_POLL_MANAGE_ACTIONS = frozenset({"kill", "list"})
_UNCONDITIONED_CONDITIONS = frozenset({"", "never", "any"})


def role_thresholds(name: str) -> tuple[int, int, str] | None:
    """Return ``(avg_ctx_limit, cold_miss_limit, action_hint)`` by swarm role."""
    if name == "coordinator":
        return None
    if name.startswith("perf-watch") or name.startswith("monitor"):
        return (90_000, 80_000, "rotate stateless watcher")
    if name.startswith("lane-"):
        return (120_000, 100_000, "rotate lane between runs")
    if name.startswith("coder") or name.startswith("verifier"):
        return (220_000, 150_000, "rotate after PR/audit completes")
    if name.startswith("researcher") or name.startswith("analyst"):
        return (250_000, 180_000, "rotate synthesis worker on topic switch")
    return (150_000, 120_000, "rotate worker")


def extract_tool_args(tool_call: dict[str, Any]) -> dict[str, Any]:
    """Extract a ``dict`` of tool arguments from ``args`` or ``arguments``."""
    raw = tool_call.get("args")
    if raw is None:
        raw = tool_call.get("arguments")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def unquote(value: Any) -> str:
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
    raw = unquote(value)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


class PollingTracker:
    """Distinguish genuine polling loops from cleanups and bounded hang watchdogs.

    Rules for ``lane-*`` and ``coder-*`` workers:
    - ``manage_task(Action="kill" | "list")`` is task cleanup/inventory (0 polls).
    - ``manage_task(Action="status" | "send_input" | missing)`` is polling (+1).
    - ``schedule(CronExpression=...)`` is a standing cron (0 polls).
    - ``schedule(TimerCondition=<task/subagent>, DurationSeconds>=300)`` allows
      1 bounded hang-guard arm per distinct target (required by
      ``rsi_hang_guard``); re-arming the same target >=2x counts as polling.
    - Unconditioned ``schedule(DurationSeconds>=600)`` allows up to 2 long
      cooldown retries (e.g. Colab 503 backoff); tighter (<600s) or >2 retries
      count as polling.
    """

    def __init__(self) -> None:
        self._watchdog_arms: dict[str, int] = {}
        self._cooldown_arms = 0
        self.poll_calls = 0

    def record(self, tool_call: dict[str, Any]) -> bool:
        """Record one tool call and return True when counted as polling."""
        name = str(tool_call.get("name") or "")
        if name not in ("manage_task", "schedule"):
            return False
        args = extract_tool_args(tool_call)
        if name == "manage_task":
            action = unquote(args.get("Action")).lower()
            if action in _NON_POLL_MANAGE_ACTIONS:
                return False
            self.poll_calls += 1
            return True

        # schedule
        if unquote(args.get("CronExpression")):
            return False
        dur = _parse_int(args.get("DurationSeconds"))
        cond = unquote(args.get("TimerCondition"))
        if (
            cond.lower() not in _UNCONDITIONED_CONDITIONS
            and dur is not None
            and dur >= MIN_WATCHDOG_SECONDS
        ):
            seen = self._watchdog_arms.get(cond, 0) + 1
            self._watchdog_arms[cond] = seen
            if seen == 1:
                return False
            self.poll_calls += 1
            return True
        if dur is not None and dur >= MIN_COOLDOWN_SECONDS:
            self._cooldown_arms += 1
            if self._cooldown_arms <= MAX_FREE_COOLDOWN_TIMERS:
                return False
        self.poll_calls += 1
        return True


def detect_worker_role_from_transcript(transcript_path: str) -> str | None:
    """Read initial incoming prompt rows to identify a swarm worker role, or None.

    Stops before the first ``PLANNER_RESPONSE`` and ignores ``GENERIC`` tool
    results so a coordinator spawning ``You are `perf-watch` `` in a Turn-1
    ``swarm(add)`` brief can never be misclassified as a worker.
    """
    if not transcript_path:
        return None
    try:
        with pathlib.Path(transcript_path).open("rb") as fh:
            head_bytes = fh.read(_MAX_HEAD_BYTES)
    except OSError:
        return None
    for line in head_bytes.decode("utf-8", errors="ignore").splitlines()[:12]:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        rtype = str(obj.get("type") or "")
        if rtype == "PLANNER_RESPONSE":
            break
        if rtype == "GENERIC":
            continue
        content = str(obj.get("content") or "")
        m_role = _WORKER_ROLE_RE.search(content)
        if m_role is None:
            continue
        role = (m_role.group(1) or m_role.group(2) or m_role.group(3) or "").strip()
        if not role or role == "coordinator":
            return None
        return role
    return None


def detect_context_budget_warning(
    transcript_path: str,
    all_rows: list[dict[str, Any]],
    *,
    last_warned_step: int = -1,
) -> tuple[int, str] | None:
    """Return ``(step_idx, warning_msg)`` when a swarm worker nears its role ctx cap."""
    role = detect_worker_role_from_transcript(transcript_path)
    if role is None:
        return None
    limits = role_thresholds(role)
    assert limits is not None  # coordinator already filtered above
    ctx_limit, _cold_limit, _hint = limits
    warn_at = int(ctx_limit * CONTEXT_BUDGET_WARN_RATIO)
    for row_idx in range(len(all_rows) - 1, -1, -1):
        row = all_rows[row_idx]
        if "input_tokens" not in row and "cache_read_tokens" not in row:
            continue
        raw_step = row.get("step_index")
        step_idx = raw_step if isinstance(raw_step, int) else row_idx
        if step_idx <= last_warned_step:
            return None
        ctx = int(row.get("input_tokens") or 0) + int(row.get("cache_read_tokens") or 0)
        if ctx < warn_at:
            return None
        msg = (
            f"[RSI-HOOK:CONTEXT-BUDGET step={step_idx} role={role} "
            f"ctx={ctx // 1000}K/{ctx_limit // 1000}K] Context reached >=85% of "
            f"role cap ({ctx_limit // 1000}K). Stop dumping large diffs/profiler "
            "logs into context (write summaries to disk and read <=30 lines), "
            "and commit/post handoff within <=2 turns so @coordinator can retire "
            "or rotate you cleanly before a cold TTL miss."
        )
        return (step_idx, msg)
    return None
