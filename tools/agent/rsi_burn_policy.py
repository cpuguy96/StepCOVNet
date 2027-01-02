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
MAX_FREE_LONG_WATCHDOG_ARMS = 3
_MAX_HEAD_BYTES = 16_384

_WORKER_ROLE_RE = re.compile(
    r"You are `([^`]+)`|roster name `([^`]+)`|Swarm Worker \(([^)]+)\)"
)
VALID_AGENT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def is_valid_agent_name(name: str) -> bool:
    """Return True when ``name`` is a valid lowercase swarm roster identifier."""
    return bool(VALID_AGENT_NAME_RE.fullmatch(name))


_NON_POLL_MANAGE_ACTIONS = frozenset({"kill", "list"})
_UNCONDITIONED_CONDITIONS = frozenset({"", "never", "any"})
_TELEMETRY_AGENTS = ("perf-watch", "monitor")
_BOARD_WARN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("META_WARN", re.compile(r"\[META-WARN:[^\]]+\]")),
    ("STALE_AXIS", re.compile(r"\[STALE-AXIS\]")),
    ("BURN_WARN", re.compile(r"\[BURN-WARN\]")),
    (
        "PERF_OR_BLOCK_WARN",
        re.compile(r"\[(?:PERF WARNING|WARN|OVERTRAIN-WARN|BLOCK)\]"),
    ),
)
_NEGATED_LABEL_RE = r"(?:alarms|warns|warnings|status|alerts|ratchet)"
_OPT_EMPH_LABEL_RE = rf"\*{{0,2}}{_NEGATED_LABEL_RE}\*{{0,2}}:\*{{0,2}}"
_KNOWN_BOARD_TAG_SRC = (
    r"\[(?:PERF WARNING|WARN|OVERTRAIN-WARN|BLOCK|STALE-AXIS|BURN-WARN"
    r"|META-WARN(?::[^\[\]\n]+)?)\]"
)
_NEGATED_CLAUSE_END = r"[`*]*(?:\s*$|[,;.)|\]]|\s+\|)"
_NEGATED_BOARD_PREFIX_RE = re.compile(
    rf"(?:^|(?:^|\s){_OPT_EMPH_LABEL_RE}\s+|[(\[|,;]\s*"
    r"|(?:^|\s)[-*•]\s+|\band\s+)[`*]*(?:0|0x|no|zero|none)$",
    re.IGNORECASE,
)
_TRIM_CHARS = frozenset(" \t`*")
_KNOWN_SLASH_TAG_RE = re.compile(_KNOWN_BOARD_TAG_SRC)
_SLASH_NEXT_TAG_RE = re.compile(rf"/\s*[`*]*{_KNOWN_BOARD_TAG_SRC}")
_NEGATED_PREFIX_TAIL_RE = re.compile(
    r"^(?:\s*$|[.)|\]]"
    rf"|[,;]\s*(?:$|[`*]*(?:(?:ok|healthy|clean|clear|meta-audit\s+ok)"
    rf"{_NEGATED_CLAUSE_END}"
    rf"|(?:{_OPT_EMPH_LABEL_RE}\s+)?(?:0x?|no|zero|none|\d+)[`*]*\s+"
    rf"[`*]*{_KNOWN_BOARD_TAG_SRC}"
    rf"|(?:{_OPT_EMPH_LABEL_RE}\s+)?(?:0x?|no|zero|none){_NEGATED_CLAUSE_END}))"
    r"|\band\s+[`*]*(?:0x?|no|zero|none)\b)",
    re.IGNORECASE,
)
_NEGATED_BOARD_SUFFIX_RE = re.compile(
    rf"^[=:]\s*[`*]*(?:0(?!\d|\.\d)|none|clear){_NEGATED_CLAUSE_END}",
    re.IGNORECASE,
)
_ACTIVE_REMEDIATION_TOOLS = frozenset(
    {
        "run_command",
        "read_file",
        "edit_file",
        "write_file",
        "swarm",
        "invoke_subagent",
        "send_message",
    }
)
PASSIVE_TOOLS = frozenset(
    {
        "schedule",
        "manage_task",
        "update_focus",
        "update_steps",
        "post_message",
        "read_board",
        "swarm_wait",
    }
)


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
    - ``schedule(TimerCondition=<task/subagent>, DurationSeconds>=600)`` allows
      up to ``MAX_FREE_LONG_WATCHDOG_ARMS`` (3) bounded hang-guard arms per
      distinct target (required by ``rsi_hang_guard`` on long GPU runs);
      ``300 <= DurationSeconds < 600`` allows 1 free arm per distinct target.
      Re-arms beyond those caps count as polling.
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
            max_free = MAX_FREE_LONG_WATCHDOG_ARMS if dur >= MIN_COOLDOWN_SECONDS else 1
            if seen <= max_free:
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
        if not is_valid_agent_name(role) or role == "coordinator":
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


def _parse_board_messages(content: str) -> list[dict[str, Any]]:
    """Extract ``messages`` from a ``read_board`` JSON tool-result payload."""
    brace_idx = content.find("{")
    if brace_idx < 0 or "Showing lines " in content[:brace_idx]:
        return []
    if '"messages"' not in content[brace_idx:]:
        return []
    try:
        payload = json.loads(content[brace_idx:])
    except json.JSONDecodeError:
        return []
    msgs = payload.get("messages")
    if not isinstance(msgs, list):
        return []
    return [m for m in msgs if isinstance(m, dict)]


def _rtrim(text: str, start: int, end: int) -> int:
    """Return ``end`` moved left past spaces, tabs, backticks, and ``*``."""
    while end > start and text[end - 1] in _TRIM_CHARS:
        end -= 1
    return end


def _ltrim(text: str, pos: int, end: int) -> int:
    """Return ``pos`` moved right past spaces, tabs, backticks, and ``*``."""
    while pos < end and text[pos] in _TRIM_CHARS:
        pos += 1
    return pos


def _unwrap_slash_tag_chain(
    text: str,
    line_start: int,
    line_end: int,
    p_end: int,
    s_pos: int,
) -> tuple[str, str, int]:
    """Strip surrounding ``/``-separated known board warning tags in O(N) time."""
    while p_end > line_start and text[p_end - 1] == "/":
        prev_end = _rtrim(text, line_start, p_end - 1)
        idx = text.rfind("[", line_start, prev_end)
        if idx < 0 or _KNOWN_SLASH_TAG_RE.fullmatch(text, idx, prev_end) is None:
            break
        p_end = _rtrim(text, line_start, idx)
    while (next_tag := _SLASH_NEXT_TAG_RE.match(text, s_pos, line_end)) is not None:
        s_pos = _ltrim(text, next_tag.end(), line_end)
    return (text[line_start:p_end], text[s_pos:line_end], s_pos)


def _has_active_board_tag(text: str, pat: re.Pattern[str]) -> bool:
    """Return True when ``pat`` matches a tag not negated/zero-counted on its line."""
    negated_until = -1
    for match in pat.finditer(text):
        if match.start() < negated_until:
            continue
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.end())
        if line_end < 0:
            line_end = len(text)
        p_end = _rtrim(text, line_start, match.start())
        s_pos = _ltrim(text, match.end(), line_end)
        if _NEGATED_BOARD_SUFFIX_RE.search(text[s_pos:line_end]):
            continue
        if _KNOWN_SLASH_TAG_RE.fullmatch(text, match.start(), match.end()) is not None:
            prefix, suffix, chain_end = _unwrap_slash_tag_chain(
                text, line_start, line_end, p_end, s_pos
            )
        else:
            prefix, suffix, chain_end = (
                text[line_start:p_end],
                text[s_pos:line_end],
                s_pos,
            )
        if _NEGATED_BOARD_PREFIX_RE.search(prefix) and _NEGATED_PREFIX_TAIL_RE.search(
            suffix
        ):
            negated_until = max(negated_until, chain_end)
            continue
        return True
    return False


def detect_board_telemetry_warnings(
    row: dict[str, Any], *, min_seq: int = -1
) -> tuple[list[str], int]:
    """Return ``(tags, max_seq)`` from ``perf-watch``/``monitor`` board rows."""
    if row.get("type") != "GENERIC":
        return ([], -1)
    msgs = _parse_board_messages(str(row.get("content") or ""))
    tags: list[str] = []
    max_seq = -1
    for msg in msgs:
        agent = str(msg.get("agent") or "").strip().lower()
        if not agent.startswith(_TELEMETRY_AGENTS):
            continue
        raw_seq = msg.get("seq")
        seq = (
            raw_seq
            if isinstance(raw_seq, int) and not isinstance(raw_seq, bool)
            else -1
        )
        if seq >= 0 and seq <= min_seq:
            continue
        text = str(msg.get("text") or "")
        matched = False
        for label, pat in _BOARD_WARN_PATTERNS:
            if _has_active_board_tag(text, pat):
                matched = True
                if label not in tags:
                    tags.append(label)
        if matched and seq > max_seq:
            max_seq = seq
    return (tags, max_seq)


def find_unremediated_board_warning(
    transcript_path: str,
    all_rows: list[dict[str, Any]],
) -> tuple[int, list[str]] | None:
    """Return ``(warn_step, tags)`` when coordinator has unremediated board warnings.

    Restricted strictly to ``@coordinator`` (returns ``None`` on swarm workers)
    so workers reading board summaries are never blocked from parking. Any
    diagnostic or fix tool call (``run_command``, ``read_file``, ``edit_file``,
    ``write_file``, ``swarm``, ``invoke_subagent``, ``send_message``) after the
    warning step clears the gate and advances ``remediated_max_seq`` so re-reading
    already-handled board messages never re-triggers; prose-only ``post_message``
    receipts and ``swarm_wait`` do NOT clear it.
    """
    if detect_worker_role_from_transcript(transcript_path) is not None:
        return None
    last_warn_step = -1
    last_warn_seq = -1
    last_warn_tags: list[str] = []
    last_action_step = -1
    remediated_max_seq = -1
    pending_tools: list[tuple[str | None, str]] = []
    call_id_tools: dict[str, str] = {}
    for idx, row in enumerate(all_rows):
        raw_step = row.get("step_index")
        step_idx = raw_step if isinstance(raw_step, int) else idx
        rtype = row.get("type")
        if rtype == "PLANNER_RESPONSE":
            pending_tools = []
            had_active = False
            for tc in row.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("name") or "")
                cid_raw = tc.get("id") or tc.get("tool_call_id")
                cid = cid_raw if isinstance(cid_raw, str) and cid_raw else None
                pending_tools.append((cid, tname))
                if cid is not None:
                    call_id_tools[cid] = tname
                if tname in _ACTIVE_REMEDIATION_TOOLS:
                    had_active = True
            if had_active:
                last_action_step = max(last_action_step, step_idx)
                if last_warn_step >= 0 and last_action_step > last_warn_step:
                    remediated_max_seq = max(remediated_max_seq, last_warn_seq)
        elif rtype == "GENERIC":
            tcid = row.get("tool_call_id")
            tname = ""
            if isinstance(tcid, str) and tcid in call_id_tools:
                tname = call_id_tools[tcid]
                pending_tools = [
                    (p_cid, p_n) for p_cid, p_n in pending_tools if p_cid != tcid
                ]
            elif pending_tools:
                _, tname = pending_tools.pop(0)
            if tname != "read_board":
                continue
            tags, max_seq = detect_board_telemetry_warnings(
                row, min_seq=remediated_max_seq
            )
            if tags:
                last_warn_step = step_idx
                last_warn_seq = max(last_warn_seq, max_seq)
                last_warn_tags = tags
    if last_warn_step >= 0 and last_action_step <= last_warn_step:
        return (last_warn_step, last_warn_tags)
    return None


def check_swarm_wait_receipt_theater(
    transcript_path: str,
    all_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return PreToolUse decision denying ``swarm_wait`` on unremediated board warns."""
    unremediated = find_unremediated_board_warning(transcript_path, all_rows)
    if unremediated is None:
        return {"decision": "allow"}
    w_step, w_tags = unremediated
    tag_str = ", ".join(w_tags)
    return {
        "decision": "deny",
        "reason": (
            f"[RSI-HOOK:NO-RECEIPT-THEATER step={w_step}] Unremediated "
            f"perf-watch/monitor warning(s) ({tag_str}) on the board with "
            "zero diagnostic/fix tool calls afterward (posting a chat-only "
            "receipt via `post_message` does NOT clear telemetry warnings). "
            "Inspect live disk/transcript/code state or execute/dispatch a "
            "fix (`run_command`, `read_file`, `edit_file`, `swarm`) before "
            "parking on `swarm_wait`."
        ),
    }


def detect_board_telemetry_alert(
    transcript_path: str,
    all_rows: list[dict[str, Any]],
    *,
    last_warned_step: int = -1,
) -> tuple[int, str] | None:
    """Return ``(step_idx, msg)`` once when board warnings arrive unremediated."""
    found = find_unremediated_board_warning(transcript_path, all_rows)
    if found is None:
        return None
    bw_step, bw_tags = found
    if bw_step <= last_warned_step:
        return None
    bw_str = ", ".join(bw_tags)
    msg = (
        f"[RSI-HOOK:SWARM-TELEMETRY-WARN step={bw_step}] Unremediated "
        f"perf-watch/monitor warning(s) on board: {bw_str}. Receipt theater "
        "(explaining warnings away in `post_message` + parking on `swarm_wait` "
        "with zero diagnostic/fix tool calls) is blocked. Inspect live "
        "disk/transcript/code state or execute/dispatch a fix before posting "
        "your receipt."
    )
    return (bw_step, msg)
