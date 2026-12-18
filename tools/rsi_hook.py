"""Cross-session proactive RSI lifecycle hooks (PreToolUse, PreInvocation, Stop).

Reads protojson camelCase hook payloads from ``stdin`` and prints strict
protojson results to ``stdout`` using Python 3.10+ stdlib only (<15 ms).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
from typing import Any

_TAIL_READ_BYTES = 262_144

_TEE_PIPE_RE = re.compile(r"\|\s*tee(?:\s+|$)")
_PIPEFAIL_RE = re.compile(
    r"\bset\s+-[a-zA-Z]*o\s+pipefail\b|\bset\s+-[a-zA-Z]*e[a-zA-Z]*u[a-zA-Z]*o\s+pipefail\b"
)
_POWERSHELL_RE = re.compile(r"\bTee-Object\b|\$LASTEXITCODE\b")
_COLAB_EXEC_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:(?:[A-Z_][A-Z0-9_]*=\S+\s+)*)"
    r"(?:\S+/)?colab\b[^\n;|&]*\bexec\b"
)
_OS_TIMEOUT_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:(?:[A-Z_][A-Z0-9_]*=\S+\s+)*)timeout\b"
)
_WATCHER_EXITED_LOG_RE = re.compile(
    r"\[watch-run-perf\]\s+ANOMALY\s+\([^)]+\)\s+in\s+(\S+?):"
)

_CMD_EXIT_RE = re.compile(r"Command exited with code (-?\d+)\.")
_TASK_RESULT_RE = re.compile(r'Task id "[^"]+" finished with result:')
_BG_TASK_LOG_RE = re.compile(r"Task logs are available at:\s*file://(\S+)")
_LONG_TRAIN_CMD_HINTS = (
    "colab_run_remote.sh",
    "train_itgpt_placement.py",
    "train_selection.py",
    "train_ddcl_placement.py",
    "train_ddc_placement.py",
)
_EPOCH_TIMING_RE = re.compile(r"\bdata=(\d+(?:\.\d+)?)s\s+gpu=(\d+(?:\.\d+)?)s\b")
_STEADY_GPU_UTIL_RE = re.compile(r"\[perf-steady\][^\n]*\bgpu_util_pct=(\d+)\b")
_DATA_STALL_MIN_SECONDS = 10.0
_DATA_STALL_MAX_RATIO = 0.15
_LOW_GPU_UTIL_THRESHOLD_PCT = 75

_ANOMALY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PERF_WARNING", re.compile(r"\[PERF WARNING\]")),
    (
        "OOM_OR_SIGKILL",
        re.compile(
            r"\bOut of memory\b|\bKilled process\b|\bSIGKILL\b|exit(?:ed with)? code 137\b"
            r"|\bRESOURCE_EXHAUSTED\b|\bRuntimeProgramAllocationFailure\b",
            re.IGNORECASE,
        ),
    ),
    (
        "WORKER_CRASH",
        re.compile(
            r"\bworker\s+['\"]?gw\d+['\"]?\s+crashed\b|\bnode down\b", re.IGNORECASE
        ),
    ),
    (
        "RECOMPILE_OR_EAGER",
        re.compile(
            r"\brecompile_limit\b|\bfalling back to eager\b|\bcompile=false\b",
            re.IGNORECASE,
        ),
    ),
    (
        "VRAM_OR_RAM_CLIFF",
        re.compile(
            r"WDDM/VRAM spillover risk|OOM SIGKILL risk|\bgpu_spike\(", re.IGNORECASE
        ),
    ),
    (
        "LOG_STALL",
        re.compile(r"\bLOG_STALL\b|\[STALE-LOG-WARN:"),
    ),
    (
        "COLAB_CONN_LOST",
        re.compile(r"RuntimeError:\s*Connection was lost\."),
    ),
    (
        "CRITICAL_EXIT_NONZERO",
        re.compile(r"Command exited with code (?:[1-9]\d*|-\d+)\."),
    ),
)

_CRITICAL_CMD_HINTS = (
    "train_",
    "eval_",
    "pre_submit",
    "pytest",
    "colab_run_remote",
    "audit_train_log_perf",
)

_ASK_INSTEAD_OF_ACT_RE = re.compile(
    r"(?:\b(?:want me to|would you like me to|should i|do you want me to)\s+"
    r"(?:fix|patch|run|resume|restart|implement|add|update|clean|stop|kill|audit|check|investigate|optimize|profile|apply|regenerate)\b"
    r"|\b(?:tell me|let me know)\s+which\b[^\n]{0,60}\b(?:want|applied|apply|run|do)\b"
    r"|\bsay\s+['\"*]*do\s+(?:it|them|all|\d)[^\n]{0,40})",
    re.IGNORECASE,
)
_DEFER_INSTEAD_OF_ACT_RE = re.compile(
    r"\b(?:for future runs|worth (?:optimizing|fixing) later|in a follow[- ]up|"
    r"next refactor|biggest remaining [^\n]{0,40} win|left on the table)\b",
    re.IGNORECASE,
)
_INLINE_CODE_SPAN_RE = re.compile(r"`[^`\n]+`")
_ADVISORY_LINE_RE = re.compile(r"If any xdist worker crashed \('worker gwN crashed'")
_DIFF_OR_CODE_LISTING_LINE_RE = re.compile(r"^\s*\d*\s*[+\-|]\s")
_GREP_LISTING_LINE_RE = re.compile(r"^\s*(?:[^\s:]+:)?\d+[:-]")
_EDIT_TOOLS = frozenset({"edit_file", "write_file"})
_DESTRUCTIVE_OR_CHOICE_RE = re.compile(
    r"\b(?:force[- ]push|reset\s+--hard|delete|drop\s+table|rm\s+-rf|choose\s+between)\b",
    re.IGNORECASE,
)
_WHATS_NEXT_QUERY_RE = re.compile(
    r"^\s*(?:what\s+now|what['’]?s\s+next|what\s+is\s+next|"
    r"what\s+(?:should\s+(?:we|i)\s+do|do\s+(?:we|i)\s+do|to\s+do)\s+(?:now|next)|"
    r"where\s+are\s+we(?:\s+(?:at|now))?|project\s+status|status|orientation)\s*[?!.]*\s*$",
    re.IGNORECASE,
)
_USER_REQUEST_TAG_RE = re.compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL | re.I
)
_PASSIVE_TOOLS = frozenset({"schedule", "manage_task", "update_focus", "update_steps"})


def _tail_transcript_rows(transcript_path: str) -> list[dict[str, Any]]:
    """Read recent JSONL rows from the tail of ``transcript_path`` quickly."""
    if not transcript_path:
        return []
    path = pathlib.Path(transcript_path)
    if not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > _TAIL_READ_BYTES:
                fh.seek(size - _TAIL_READ_BYTES)
                fh.readline()  # discard partial first line
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _is_user_input_row(row: dict[str, Any]) -> bool:
    """Return True when ``row`` is the user's message for the current turn."""
    return bool(
        row.get("type") == "USER_INPUT" or str(row.get("source", "")).startswith("USER")
    )


def _current_turn_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Slice ``rows`` to steps starting at the most recent ``USER_INPUT``."""
    last_user_idx = -1
    for idx, row in enumerate(rows):
        if _is_user_input_row(row):
            last_user_idx = idx
    return rows[last_user_idx:] if last_user_idx >= 0 else rows[-25:]


def _is_whats_next_orientation_turn(rows: list[dict[str, Any]]) -> bool:
    """Return True when the turn's user prompt is a pure read-only orientation query."""
    for row in rows:
        if _is_user_input_row(row):
            raw = str(row.get("content", ""))
            match = _USER_REQUEST_TAG_RE.search(raw)
            text = (match.group(1) if match else raw).strip()
            return bool(text and _WHATS_NEXT_QUERY_RE.match(text))
    return False


def _is_anomaly_scannable_row(row: dict[str, Any]) -> bool:
    """Return True for command/task outputs or user-pasted logs."""
    return _is_command_or_task_output(row) or _is_user_input_row(row)


def _is_command_or_task_output(row: dict[str, Any]) -> bool:
    """Return True only for actual command/task outputs (never ``read_file``)."""
    content = str(row.get("content", ""))
    if not content:
        return False
    row_type = str(row.get("type", ""))
    if row_type == "SYSTEM_MESSAGE":
        return bool(_TASK_RESULT_RE.search(content))
    if row_type == "GENERIC":
        if content.startswith("Created At:") and "Showing lines " in content[:240]:
            return False
        return bool(_CMD_EXIT_RE.search(content) or "Log output:" in content)
    return False


def _strip_diff_and_code_listing_lines(text: str) -> str:
    """Drop ruff/git diff preview lines so source literals don't false-fire."""
    cleaned: list[str] = []
    for line in text.splitlines():
        if _DIFF_OR_CODE_LISTING_LINE_RE.match(line):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def _strip_advisory_and_grep_listing_lines(text: str, command_hint: str) -> str:
    """Drop pre_submit advisory banners and ``grep -n`` source listings.

    pre_submit prints a fixed "If any xdist worker crashed (... SIGKILL / OOM)"
    hint on every pytest failure, and ``grep``/``rg`` over hook/test sources
    echo the anomaly regex literals themselves; neither is a live anomaly.
    """
    is_grep = bool(re.search(r"(?:^|[\s;&|(])(?:grep|rg)\s", command_hint))
    kept: list[str] = []
    for line in text.splitlines():
        if _ADVISORY_LINE_RE.search(line):
            continue
        if is_grep and _GREP_LISTING_LINE_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def detect_anomalies_in_text(
    text: str,
    *,
    command_hint: str = "",
) -> list[str]:
    """Detect high-precision actionable anomalies in command/task output text."""
    if (
        "file would be reformatted" in text
        or "files would be reformatted" in text
        or "diff --git " in text
        or re.search(r"\bgit\s+(?:diff|show)\b", command_hint)
    ):
        text = _strip_diff_and_code_listing_lines(text)
    text = _strip_advisory_and_grep_listing_lines(text, command_hint)
    hits: list[str] = []
    for label, pattern in _ANOMALY_PATTERNS:
        if label == "CRITICAL_EXIT_NONZERO":
            match = _CMD_EXIT_RE.search(text)
            if not match:
                continue
            code = int(match.group(1))
            if code == 0:
                continue
            if code == 137:
                if "OOM_OR_SIGKILL" not in hits:
                    hits.append("OOM_OR_SIGKILL")
                continue
            if command_hint and any(h in command_hint for h in _CRITICAL_CMD_HINTS):
                hits.append(f"EXIT_{code}")
            continue
        if pattern.search(text):
            hits.append(label)
    for m_ep in _EPOCH_TIMING_RE.finditer(text):
        data_s = float(m_ep.group(1))
        gpu_s = float(m_ep.group(2))
        total_s = data_s + gpu_s
        if (
            data_s >= _DATA_STALL_MIN_SECONDS
            and total_s > 0.0
            and (data_s / total_s) > _DATA_STALL_MAX_RATIO
        ):
            if "HIGH_DATA_STALL" not in hits:
                hits.append("HIGH_DATA_STALL")
            break
    for m_util in _STEADY_GPU_UTIL_RE.finditer(text):
        if int(m_util.group(1)) < _LOW_GPU_UTIL_THRESHOLD_PCT:
            if "LOW_GPU_UTIL" not in hits:
                hits.append("LOW_GPU_UTIL")
            break
    return hits


def _turn_had_code_edit(rows: list[dict[str, Any]]) -> bool:
    """Return True when any tool call in ``rows`` invoked an edit/write tool."""
    return any(
        isinstance(c, dict) and str(c.get("name", "")) in _EDIT_TOOLS
        for r in rows
        if r.get("type") == "PLANNER_RESPONSE"
        for c in (r.get("tool_calls") or [])
    )


def _latest_tool_name_by_step(rows: list[dict[str, Any]]) -> dict[int, str]:
    """Map result ``step_index`` -> nearest preceding tool call name."""
    name_map: dict[int, str] = {}
    last_name = ""
    for row in rows:
        if row.get("type") == "PLANNER_RESPONSE":
            calls = row.get("tool_calls") or []
            if calls and isinstance(calls[-1], dict):
                last_name = str(calls[-1].get("name", ""))
        elif row.get("type") == "GENERIC":
            step_idx = row.get("step_index")
            if isinstance(step_idx, int):
                name_map[step_idx] = last_name
    return name_map


def _latest_tool_command_by_step(rows: list[dict[str, Any]]) -> dict[int, str]:
    """Map result ``step_index`` -> nearest preceding ``run_command`` string."""
    cmd_map: dict[int, str] = {}
    last_cmd = ""
    for row in rows:
        if row.get("type") == "PLANNER_RESPONSE":
            for call in row.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("name") == "run_command":
                    args = call.get("args") or {}
                    if isinstance(args, dict):
                        last_cmd = str(args.get("CommandLine", ""))
        elif row.get("type") == "GENERIC":
            step_idx = row.get("step_index")
            if isinstance(step_idx, int):
                cmd_map[step_idx] = last_cmd
    return cmd_map


def _load_hook_state(state_path: pathlib.Path | None) -> dict[str, Any]:
    if state_path is None or not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_hook_state(state_path: pathlib.Path | None, state: dict[str, Any]) -> None:
    if state_path is None:
        return
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    except OSError:
        return


def _state_file(payload: dict[str, Any]) -> pathlib.Path | None:
    art_dir = str(payload.get("artifactDirectoryPath", "")).strip()
    if not art_dir:
        return None
    return pathlib.Path(art_dir) / "scratch" / ".rsi_hook_state.json"


def handle_pre_tool_use(payload: dict[str, Any]) -> dict[str, Any]:
    """Enforce ``set -o pipefail`` on ``| tee`` and OS ``timeout`` on ``colab exec``."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict) or tool_call.get("name") != "run_command":
        return {"decision": "allow"}
    args = tool_call.get("args")
    if not isinstance(args, dict):
        return {"decision": "allow"}
    cmd = str(args.get("CommandLine", ""))
    if not cmd or _POWERSHELL_RE.search(cmd):
        return {"decision": "allow"}
    if _COLAB_EXEC_RE.search(cmd) and not _OS_TIMEOUT_RE.search(cmd):
        return {
            "decision": "deny",
            "reason": (
                "[RSI-HOOK:COLAB-EXEC-TIMEOUT] Wrap `colab exec` with an explicit OS "
                "`timeout --kill-after=5 <sec>` (e.g. `timeout --kill-after=5 30 "
                "~/.local/bin/colab --auth=oauth2 exec -s <session> --timeout 15 -f <tmp.py>` "
                "or `bash scripts/colab_probe.sh`) and set `NotificationTimeoutSeconds` on "
                "async probes — `google-colab-cli` zombie-hangs indefinitely after "
                "`RuntimeError: Connection was lost.`."
            ),
        }
    if _TEE_PIPE_RE.search(cmd) and not _PIPEFAIL_RE.search(cmd):
        return {
            "decision": "allow",
            "overwrite": {"CommandLine": f"set -o pipefail\n{cmd}"},
        }
    return {"decision": "allow"}


def handle_pre_invocation(payload: dict[str, Any]) -> dict[str, Any]:
    """Inject a fresh bottom-of-context RSI alarm on new command anomalies."""
    transcript_path = str(payload.get("transcriptPath", "")).strip()
    rows = _current_turn_rows(_tail_transcript_rows(transcript_path))
    if not rows:
        return {}
    conv_id = str(payload.get("conversationId", "default"))
    state_path = _state_file(payload)
    state = _load_hook_state(state_path)
    conv_state = state.get(conv_id, {}) if isinstance(state.get(conv_id), dict) else {}
    last_alerted_step = int(conv_state.get("last_anomaly_step", -1))
    last_watch_step = int(conv_state.get("last_watch_step", -1))
    last_rewatch_step = int(conv_state.get("last_rewatch_step", -1))

    cmd_map = _latest_tool_command_by_step(rows)
    has_watcher = any("watch_run_perf.py" in cmd for cmd in cmd_map.values())
    latest_watch_cmd_step_by_log: dict[str, int] = {}
    for s_idx, cmd_str in cmd_map.items():
        if "watch_run_perf.py" in cmd_str:
            for tok in cmd_str.split():
                if tok.endswith(".log"):
                    latest_watch_cmd_step_by_log[tok] = max(
                        latest_watch_cmd_step_by_log.get(tok, -1), s_idx
                    )
    newest_step = -1
    newest_hits: list[str] = []
    unwatched_step = -1
    unwatched_log = ""
    rewatch_step = -1
    rewatch_log = ""
    for row in rows:
        step_idx = row.get("step_index")
        content_str = str(row.get("content", ""))
        if isinstance(step_idx, int) and row.get("type") == "GENERIC":
            cmd_str = cmd_map.get(step_idx, "")
            if (
                not has_watcher
                and step_idx > last_watch_step
                and any(h in cmd_str for h in _LONG_TRAIN_CMD_HINTS)
            ):
                m_log = _BG_TASK_LOG_RE.search(content_str)
                if m_log:
                    unwatched_step = step_idx
                    unwatched_log = m_log.group(1)
        if isinstance(step_idx, int) and row.get("type") == "SYSTEM_MESSAGE":
            m_exited = _WATCHER_EXITED_LOG_RE.search(content_str)
            if m_exited and step_idx > last_rewatch_step:
                exited_log = m_exited.group(1)
                if latest_watch_cmd_step_by_log.get(exited_log, -1) <= step_idx:
                    rewatch_step = step_idx
                    rewatch_log = exited_log
        if not _is_anomaly_scannable_row(row):
            continue
        if not isinstance(step_idx, int) or step_idx <= last_alerted_step:
            continue
        hits = detect_anomalies_in_text(
            content_str,
            command_hint=cmd_map.get(step_idx, ""),
        )
        if hits:
            newest_step = step_idx
            newest_hits = hits

    injected: list[dict[str, Any]] = []
    updated_state = dict(conv_state)
    if newest_step >= 0:
        updated_state["last_anomaly_step"] = newest_step
        sig_str = ", ".join(newest_hits)
        msg = (
            f"[RSI-HOOK:LIVE-ANOMALY step={newest_step}] Actionable signal(s) detected "
            f"in command output: {sig_str}. Do NOT rationalize as warmup/resume refill, "
            "schedule a timer to wait it out, or ask permission — measure live state "
            "immediately (vmstat / ps -T / micro-benchmark 1 cold item / nvidia-smi / "
            "traceback), root-cause, fix mechanically, and verify before moving on."
        )
        injected.append({"systemMessage": {"systemMessage": msg}})
    if unwatched_step >= 0 and unwatched_log:
        updated_state["last_watch_step"] = unwatched_step
        watch_msg = (
            f"[RSI-HOOK:WATCH-TRAINING step={unwatched_step}] Background training "
            "launched without a live anomaly watcher. Launch "
            f"`python3 scripts/watch_run_perf.py {unwatched_log} --stall-seconds 600` "
            "in the background so mid-run [PERF WARNING], data>15%, gpu_util<75%, "
            "LOG_STALL, or OOM wakes you within 15s."
        )
        injected.append({"systemMessage": {"systemMessage": watch_msg}})
    if rewatch_step >= 0 and rewatch_log:
        updated_state["last_rewatch_step"] = rewatch_step
        rewatch_msg = (
            f"[RSI-HOOK:REWATCH-TRAINING step={rewatch_step}] Prior `watch_run_perf.py` "
            f"exited on anomaly for `{rewatch_log}` — the job is now UNWATCHED. After "
            "diagnosing/fixing, either relaunch a watcher on the resumed run or "
            f"re-attach `python3 scripts/watch_run_perf.py {rewatch_log} --stall-seconds 600` "
            "immediately so remaining epochs never run blind."
        )
        injected.append({"systemMessage": {"systemMessage": rewatch_msg}})
    if not injected:
        return {}

    state[conv_id] = updated_state
    _save_hook_state(state_path, state)
    return {"injectSteps": injected}


def handle_stop(payload: dict[str, Any]) -> dict[str, Any]:
    """Block stopping when ending with a lazy fix offer or unresolved anomaly."""
    if payload.get("terminationReason") != "NO_TOOL_CALL":
        return {}
    if bool(payload.get("continuationActive", False)):
        return {}

    transcript_path = str(payload.get("transcriptPath", "")).strip()
    rows = _current_turn_rows(_tail_transcript_rows(transcript_path))
    if not rows:
        return {}

    final_reply = ""
    for row in reversed(rows):
        if row.get("type") == "PLANNER_RESPONSE" and not row.get("tool_calls"):
            final_reply = str(row.get("content", ""))
            break

    prose_reply = _INLINE_CODE_SPAN_RE.sub("", final_reply) if final_reply else ""
    cmd_map = _latest_tool_command_by_step(rows)
    tool_name_map = _latest_tool_name_by_step(rows)
    had_code_edit = _turn_had_code_edit(rows) or any(
        name in _EDIT_TOOLS for name in tool_name_map.values()
    )
    is_read_only_whats_next = (
        _is_whats_next_orientation_turn(rows) and not had_code_edit
    )

    if (
        not is_read_only_whats_next
        and prose_reply
        and _ASK_INSTEAD_OF_ACT_RE.search(prose_reply)
        and not _DESTRUCTIVE_OR_CHOICE_RE.search(prose_reply)
    ):
        return {
            "decision": "continue",
            "reason": (
                "[RSI-HOOK:ACT-DONT-ASK] Your response asked permission to execute "
                "a fix/check/win instead of doing it. Execute the fix and "
                "verification now, then report the verified result."
            ),
        }

    if (
        not is_read_only_whats_next
        and prose_reply
        and not had_code_edit
        and _DEFER_INSTEAD_OF_ACT_RE.search(prose_reply)
        and not _DESTRUCTIVE_OR_CHOICE_RE.search(prose_reply)
    ):
        return {
            "decision": "continue",
            "reason": (
                "[RSI-HOOK:DEFER-INSTEAD-OF-ACT] Your response named a concrete "
                "perf/bug win and deferred it instead of acting. Implement and "
                "verify the fix now (or measure live why it is not actionable) "
                "before stopping."
            ),
        }
    last_active_tool_step = -1
    last_anomaly_step = -1
    last_anomaly_hits: list[str] = []
    for row in rows:
        step_idx = row.get("step_index")
        if not isinstance(step_idx, int):
            continue
        if row.get("type") == "GENERIC":
            tool_name = tool_name_map.get(step_idx, "")
            if tool_name not in _PASSIVE_TOOLS:
                last_active_tool_step = step_idx
        if _is_anomaly_scannable_row(row):
            hits = detect_anomalies_in_text(
                str(row.get("content", "")),
                command_hint=cmd_map.get(step_idx, ""),
            )
            if hits:
                last_anomaly_step = step_idx
                last_anomaly_hits = hits

    if last_anomaly_step >= 0 and last_anomaly_step >= last_active_tool_step:
        sig_str = ", ".join(last_anomaly_hits)
        return {
            "decision": "continue",
            "reason": (
                f"[RSI-HOOK:UNRESOLVED-ANOMALY] Step {last_anomaly_step} reported "
                f"{sig_str} with no diagnostic/fix tool call afterward (passive "
                "timers/status calls like schedule do not resolve anomalies). "
                "Measure live state (vmstat/ps/nvidia-smi/1-item timing), fix "
                "mechanically, and verify before stopping."
            ),
        }
    return {}


def dispatch_hook(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch an incoming hook payload by ``hookEventName``."""
    event = str(payload.get("hookEventName", "")).strip()
    if event == "PreToolUse":
        return handle_pre_tool_use(payload)
    if event == "PreInvocation":
        return handle_pre_invocation(payload)
    if event == "Stop":
        return handle_stop(payload)
    return {}


def main() -> int:
    """CLI entrypoint: read JSON on stdin, write strict protojson on stdout."""
    if os.environ.get("STEPCOVNET_DISABLE_RSI_HOOKS", "").strip() == "1":
        print("{}")
        return 0
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        result = dispatch_hook(payload)
    except Exception as exc:
        print(f"[rsi_hook] unexpected error: {exc!r}", file=sys.stderr)
        result = {}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
