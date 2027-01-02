"""Stdlib-only helpers for ``tools.agent.rsi_hook`` (transcript scan, anomaly & audit gates)."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from tools.agent.rsi_hook_anomalies import (
    ADVISORY_LINE_RE,
    ANOMALY_PATTERNS,
    AUX_CACHE_MISS_MAX_S,
    AUX_CACHE_MISS_RE,
    AUX_WARMUP_MIN_DONE,
    AUX_WARMUP_MIN_ELAPSED_S,
    AUX_WARMUP_PROGRESS_RE,
    AUX_WARMUP_PROJECTED_MAX_S,
    CMD_EXIT_RE,
    CRITICAL_CMD_HINTS,
    DATA_STALL_MAX_RATIO,
    DATA_STALL_MIN_SECONDS,
    DIFF_OR_CODE_LISTING_LINE_RE,
    EPOCH_TIMING_RE,
    GREP_LISTING_LINE_RE,
    STEADY_GPU_UTIL_RE,
    TASK_RESULT_RE,
    detect_anomalies_in_text,
    is_anomaly_scannable_row,
    is_command_or_task_output,
    is_user_input_row,
)
from tools.agent.rsi_hook_turns import (
    EDIT_TOOLS,
    USER_REQUEST_TAG_RE,
    WHATS_NEXT_QUERY_RE,
    current_turn_rows,
    extract_turn_user_text,
    is_read_only_diagnostic_turn,
    is_whats_next_orientation_turn,
    turn_had_code_edit,
    turn_had_non_doc_code_edit,
    turn_has_steering_critique,
    turn_promoted_steering_jrn,
    unquote_arg,
    unquote_cmd_arg,
)
from tools.agent.rsi_nvidia_smi import (
    LOW_GPU_UTIL_THRESHOLD_PCT,
    NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT,
    NVIDIA_SMI_ACTIVE_VRAM_MIN_MIB,
    NVIDIA_SMI_ACTIVE_VRAM_MIN_RATIO,
    NVIDIA_SMI_CSV_UTIL_RE,
    NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO,
    has_low_nvidia_smi_util,
)
from tools.agent.rsi_shell_parse import (
    is_git_commit_like_command,
    needs_blind_audit_for_push,
    split_shell_segments,
)

__all__ = [
    "ADVISORY_LINE_RE",
    "ANOMALY_PATTERNS",
    "AUDIT_CHUNK_BYTES",
    "AUDIT_THRASH_MAX_ROUNDS",
    "AUX_CACHE_MISS_MAX_S",
    "AUX_CACHE_MISS_RE",
    "AUX_WARMUP_MIN_DONE",
    "AUX_WARMUP_MIN_ELAPSED_S",
    "AUX_WARMUP_PROGRESS_RE",
    "AUX_WARMUP_PROJECTED_MAX_S",
    "CMD_EXIT_RE",
    "CRITICAL_CMD_HINTS",
    "DATA_STALL_MAX_RATIO",
    "DATA_STALL_MIN_SECONDS",
    "DIFF_OR_CODE_LISTING_LINE_RE",
    "EDIT_TOOLS",
    "EPOCH_TIMING_RE",
    "GREP_LISTING_LINE_RE",
    "LOW_GPU_UTIL_THRESHOLD_PCT",
    "MAX_AUDIT_SCAN_BYTES",
    "NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT",
    "NVIDIA_SMI_ACTIVE_VRAM_MIN_MIB",
    "NVIDIA_SMI_ACTIVE_VRAM_MIN_RATIO",
    "NVIDIA_SMI_CSV_UTIL_RE",
    "NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO",
    "STEADY_GPU_UTIL_RE",
    "TAIL_READ_BYTES",
    "TASK_RESULT_RE",
    "USER_REQUEST_TAG_RE",
    "WHATS_NEXT_QUERY_RE",
    "check_blind_audit_status",
    "count_turn_blind_audits",
    "current_turn_rows",
    "detect_anomalies_in_text",
    "extract_turn_user_text",
    "has_low_nvidia_smi_util",
    "is_anomaly_scannable_row",
    "is_code_edit_path",
    "is_command_or_task_output",
    "is_git_commit_like_command",
    "is_read_only_diagnostic_turn",
    "is_user_input_row",
    "is_whats_next_orientation_turn",
    "latest_tool_command_by_step",
    "latest_tool_name_by_step",
    "load_hook_state",
    "needs_blind_audit_for_push",
    "save_hook_state",
    "split_shell_segments",
    "state_file",
    "tail_transcript_rows",
    "turn_had_code_edit",
    "turn_had_non_doc_code_edit",
    "turn_has_steering_critique",
    "turn_promoted_steering_jrn",
    "unquote_arg",
    "unquote_cmd_arg",
]

TAIL_READ_BYTES = 262_144
AUDIT_CHUNK_BYTES = 262_144
MAX_AUDIT_SCAN_BYTES = 1_048_576
AUDIT_THRASH_MAX_ROUNDS = 3

_AUDIT_MODEL_RE = re.compile(r"\b(?:pro|neon)\b")
_CODE_PATH_RE = re.compile(
    r"(?:(?:^|/)(?:src|scripts|tools|configs)/.+\.(?:py|json)|(?:^|/)pre_submit\.py)$"
)
_AUDIT_LINE_HINTS = (
    "edit_file",
    "write_file",
    "invoke_subagent",
    "commit",
    "cherry-pick",
    "merge",
)
_BG_TASK_ID_RE = re.compile(
    r"Tool is running as a background task with task id:\s*(\S+)"
)
_TASK_DONE_ID_RE = re.compile(r'Task id "([^"]+)" finished with result:')
_AUDIT_ROLE_OR_PROMPT_RE = re.compile(r"\baudit(?:or|ing)?\b", re.IGNORECASE)
_EVAL_GRADER_ROLE_RE = re.compile(r"\b(?:grade|grader|eval)\b", re.IGNORECASE)

_extract_turn_user_text = extract_turn_user_text
_unquote_arg = unquote_arg
_unquote_cmd_arg = unquote_cmd_arg


def tail_transcript_rows(
    transcript_path: str, *, max_bytes: int = TAIL_READ_BYTES
) -> list[dict[str, Any]]:
    """Read recent JSONL rows from the tail of ``transcript_path`` quickly."""
    path = pathlib.Path(transcript_path) if transcript_path else None
    if path is None or not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
                fh.readline()
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not (stripped := line.strip()):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def latest_tool_name_by_step(rows: list[dict[str, Any]]) -> dict[int, str]:
    """Map result ``step_index`` -> corresponding tool call name (parallel-call safe)."""
    name_map: dict[int, str] = {}
    pending_names: list[tuple[str | None, str]] = []
    call_id_names: dict[str, str] = {}
    last_name = ""
    for row in rows:
        rtype = row.get("type")
        if rtype == "PLANNER_RESPONSE":
            pending_names = []
            for call in row.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                cname = str(call.get("name", ""))
                cid_raw = call.get("id") or call.get("tool_call_id")
                cid = cid_raw if isinstance(cid_raw, str) and cid_raw else None
                pending_names.append((cid, cname))
                if cid is not None:
                    call_id_names[cid] = cname
                if cname:
                    last_name = cname
        elif rtype == "GENERIC":
            step_idx = row.get("step_index")
            tcid = row.get("tool_call_id")
            if isinstance(tcid, str) and tcid in call_id_names:
                cname = call_id_names[tcid]
                pending_names = [
                    (p_cid, p_n) for p_cid, p_n in pending_names if p_cid != tcid
                ]
            elif pending_names:
                _, cname = pending_names.pop(0)
            else:
                cname = last_name
            if isinstance(step_idx, int):
                name_map[step_idx] = cname
    return name_map


def latest_tool_command_by_step(rows: list[dict[str, Any]]) -> dict[int, str]:
    """Map result ``step_index`` -> corresponding ``run_command`` string (parallel & bg safe)."""
    cmd_map: dict[int, str] = {}
    pending_cmds: list[tuple[str | None, str]] = []
    call_id_cmds: dict[str, str] = {}
    task_id_cmds: dict[str, str] = {}
    last_cmd = ""
    for row in rows:
        rtype = row.get("type")
        if is_user_input_row(row):
            pending_cmds = []
            last_cmd = ""
        elif rtype == "PLANNER_RESPONSE":
            pending_cmds = []
            for call in row.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                cmd = ""
                if call.get("name") == "run_command":
                    args = call.get("args") or call.get("arguments") or {}
                    if isinstance(args, dict):
                        raw_cmd = args.get("CommandLine")
                        cmd = unquote_cmd_arg(raw_cmd) if raw_cmd is not None else ""
                cid_raw = call.get("id") or call.get("tool_call_id")
                cid = cid_raw if isinstance(cid_raw, str) and cid_raw else None
                pending_cmds.append((cid, cmd))
                if cid is not None:
                    call_id_cmds[cid] = cmd
                if cmd:
                    last_cmd = cmd
        elif rtype == "GENERIC":
            step_idx = row.get("step_index")
            tcid = row.get("tool_call_id")
            if isinstance(tcid, str) and tcid in call_id_cmds:
                cmd = call_id_cmds[tcid]
                for idx_p, (p_cid, _) in enumerate(pending_cmds):
                    if p_cid == tcid:
                        pending_cmds.pop(idx_p)
                        break
            elif pending_cmds:
                _, cmd = pending_cmds.pop(0)
            else:
                cmd = last_cmd
            if isinstance(step_idx, int):
                cmd_map[step_idx] = cmd
            content = str(row.get("content", ""))
            m_bg = _BG_TASK_ID_RE.search(content)
            if m_bg is not None and cmd:
                clean_tid = m_bg.group(1).strip(".,;:()'\"`")
                if clean_tid:
                    task_id_cmds[clean_tid] = cmd
        elif rtype == "SYSTEM_MESSAGE":
            step_idx = row.get("step_index")
            content = str(row.get("content", ""))
            m_done = _TASK_DONE_ID_RE.search(content)
            if m_done is not None and isinstance(step_idx, int):
                bg_cmd = task_id_cmds.get(m_done.group(1), "")
                if bg_cmd:
                    cmd_map[step_idx] = bg_cmd
    return cmd_map


def load_hook_state(state_path: pathlib.Path | None) -> dict[str, Any]:
    """Load persisted JSON hook state dictionary from ``state_path``."""
    if state_path is None or not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_hook_state(state_path: pathlib.Path | None, state: dict[str, Any]) -> None:
    """Persist JSON hook ``state`` to ``state_path`` best-effort."""
    if state_path is None:
        return
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    except OSError:
        return


def state_file(payload: dict[str, Any]) -> pathlib.Path | None:
    """Return per-conversation hook state file path for ``payload``, or ``None``."""
    art_dir = str(payload.get("artifactDirectoryPath", "")).strip()
    return (
        pathlib.Path(art_dir) / "scratch" / ".rsi_hook_state.json" if art_dir else None
    )


def is_code_edit_path(path: str) -> bool:
    """Return True for ``.py``/``.json`` paths under code/config dirs or ``pre_submit.py``."""
    norm = path.strip().replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm.startswith("tests/") or "/tests/" in norm:
        return False
    return bool(_CODE_PATH_RE.search(norm))


def _classify_audit_call(call: dict[str, Any]) -> str | None:
    """Return ``"audit"``, a code-mod description, or ``None`` for one tool call."""
    name = str(call.get("name", ""))
    args = call.get("args") or call.get("arguments") or {}
    if not isinstance(args, dict):
        return None
    if name in EDIT_TOOLS:
        raw = args.get("Path") or args.get("TargetFile") or args.get("file_path") or ""
        target = unquote_arg(raw)
        return f"{name}({target})" if is_code_edit_path(target) else None
    if name == "run_command":
        cmd = unquote_arg(args.get("CommandLine", ""))
        return (
            f"run_command({cmd[:80]})"
            if cmd and is_git_commit_like_command(cmd)
            else None
        )
    if name == "invoke_subagent":
        model = (
            unquote_arg(args.get("Model") or args.get("model") or "").strip().lower()
        )
        return (
            "audit"
            if (model in {"pro", "neon"} or _AUDIT_MODEL_RE.search(model))
            else None
        )
    return None


def count_turn_blind_audits(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Return ``(audit_count, latest_step)`` for blind-audit subagents in ``rows``."""
    count = 0
    latest_step = -1
    for row in rows:
        if row.get("type") != "PLANNER_RESPONSE":
            continue
        step_idx = row.get("step_index")
        step_num = step_idx if isinstance(step_idx, int) else -1
        for call in row.get("tool_calls") or []:
            if not isinstance(call, dict) or _classify_audit_call(call) != "audit":
                continue
            args = call.get("args") or call.get("arguments") or {}
            role = unquote_arg(args.get("Role") or args.get("role") or "")
            prompt = unquote_arg(args.get("Prompt") or args.get("prompt") or "")
            if _EVAL_GRADER_ROLE_RE.search(role):
                continue
            if _AUDIT_ROLE_OR_PROMPT_RE.search(role) or _AUDIT_ROLE_OR_PROMPT_RE.search(
                prompt[:400]
            ):
                count += 1
                latest_step = max(latest_step, step_num)
    return (count, latest_step)


def check_blind_audit_status(transcript_path: str) -> tuple[bool, int | None, str]:
    """Scan tail of transcript backward for latest code mod/commit vs ``pro`` audit."""
    path = pathlib.Path(transcript_path) if transcript_path else None
    if path is None or not path.is_file():
        return (True, None, "")
    try:
        pos = path.stat().st_size
        bytes_read = 0
        carry = b""
        with path.open("rb") as fh:
            while pos > 0 and bytes_read < MAX_AUDIT_SCAN_BYTES:
                read_sz = min(AUDIT_CHUNK_BYTES, pos, MAX_AUDIT_SCAN_BYTES - bytes_read)
                pos -= read_sz
                fh.seek(pos)
                chunk = fh.read(read_sz) + carry
                bytes_read += read_sz
                lines = chunk.split(b"\n")
                if pos > 0 and bytes_read < MAX_AUDIT_SCAN_BYTES:
                    carry = lines.pop(0)
                else:
                    carry = b""
                for raw_line in reversed(lines):
                    if not raw_line or b"PLANNER_RESPONSE" not in raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace")
                    if not any(h in line for h in _AUDIT_LINE_HINTS):
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (
                        not isinstance(row, dict)
                        or row.get("type") != "PLANNER_RESPONSE"
                    ):
                        continue
                    step_idx = row.get("step_index")
                    step_num = step_idx if isinstance(step_idx, int) else 0
                    for call in reversed(row.get("tool_calls") or []):
                        if not isinstance(call, dict):
                            continue
                        kind = _classify_audit_call(call)
                        if kind == "audit":
                            return (True, None, "")
                        if kind is not None:
                            return (False, step_num, kind)
    except OSError:
        return (True, None, "")
    return (True, None, "")
