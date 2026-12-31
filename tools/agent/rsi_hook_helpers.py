"""Stdlib-only helpers for ``tools.agent.rsi_hook`` (transcript scan, anomaly & audit gates)."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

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
    "AUDIT_THRASH_MAX_ROUNDS",
    "LOW_GPU_UTIL_THRESHOLD_PCT",
    "NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT",
    "NVIDIA_SMI_ACTIVE_VRAM_MIN_MIB",
    "NVIDIA_SMI_ACTIVE_VRAM_MIN_RATIO",
    "NVIDIA_SMI_CSV_UTIL_RE",
    "NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO",
    "count_turn_blind_audits",
    "has_low_nvidia_smi_util",
    "is_git_commit_like_command",
    "needs_blind_audit_for_push",
    "split_shell_segments",
]

TAIL_READ_BYTES = 262_144
AUDIT_CHUNK_BYTES = 262_144
MAX_AUDIT_SCAN_BYTES = 1_048_576

CMD_EXIT_RE = re.compile(r"Command exited with code (-?\d+)\.")
TASK_RESULT_RE = re.compile(r'Task id "[^"]+" finished with result:')
EPOCH_TIMING_RE = re.compile(r"\bdata=(\d+(?:\.\d+)?)s\s+gpu=(\d+(?:\.\d+)?)s\b")
STEADY_GPU_UTIL_RE = re.compile(r"\[perf-steady\][^\n]*\bgpu_util_pct=(\d+)\b")
AUX_WARMUP_PROGRESS_RE = re.compile(
    r"(?:^|\r)[ \t]*\[selection_aux\][ \t]+warmed[ \t]+(\d+)/(\d+)[ \t]+songs[ \t]+\((\d+(?:\.\d+)?)s\)",
    re.MULTILINE,
)
AUX_CACHE_MISS_RE = re.compile(
    r"(?:^|\r)[ \t]*\[selection_aux\][ \t]+cache[ \t]+MISS[ \t]+\((?:[^)\r\n]*,[ \t]*)?(\d+(?:\.\d+)?)s\)",
    re.MULTILINE,
)
DATA_STALL_MIN_SECONDS = 10.0
DATA_STALL_MAX_RATIO = 0.15
AUX_WARMUP_MIN_ELAPSED_S = 180.0
AUX_WARMUP_MIN_DONE = 50
AUX_WARMUP_PROJECTED_MAX_S = 900.0
AUX_CACHE_MISS_MAX_S = 600.0

_ANOMALY_DEFS: tuple[tuple[str, str, int], ...] = (
    ("PERF_WARNING", r"\[PERF WARNING\]", 0),
    ("OVERTRAIN_WARN", r"\[OVERTRAIN-WARN\]", 0),
    (
        "NAN_OR_INF_LOSS",
        r"\b(?:[a-z0-9_]*(?:_loss|_nll|_ce|_bce|_ppl)|loss|nll|ce|bce|ppl)=[+-]?(?:nan|inf)(?=$|[\s,;)\].:\"'\}])",
        re.IGNORECASE,
    ),
    (
        "SLOW_CI_OR_TEST_BUDGET",
        r"\[WARN\]\s+(?:slow CI (?:run|job)|Unit tests took\b)",
        0,
    ),
    (
        "OOM_OR_SIGKILL",
        r"\bOut of memory\b|\bKilled process\b|\bSIGKILL\b|exit(?:ed with)? code 137\b|\bRESOURCE_EXHAUSTED\b|\bRuntimeProgramAllocationFailure\b",
        re.IGNORECASE,
    ),
    (
        "WORKER_CRASH",
        r"\bworker\s+['\"]?gw\d+['\"]?\s+crashed\b|\bnode down\b",
        re.IGNORECASE,
    ),
    (
        "RECOMPILE_OR_EAGER",
        r"\brecompile_limit\b|\bfalling back to eager\b|\bcompile=false\b",
        re.IGNORECASE,
    ),
    (
        "VRAM_OR_RAM_CLIFF",
        r"WDDM/VRAM spillover risk|OOM SIGKILL risk|\bgpu_spike\(",
        re.IGNORECASE,
    ),
    ("LOG_STALL", r"\bLOG_STALL\b|\[STALE-LOG-WARN:", 0),
    ("COLAB_CONN_LOST", r"RuntimeError:\s*Connection was lost\.", 0),
    (
        "REMOTE_EXIT_NONZERO",
        r"Remote training completed with exit code (?:[1-9]\d*|-\d+)\."
        r"|ERROR: Remote runner process exited unexpectedly",
        0,
    ),
    ("CRITICAL_EXIT_NONZERO", r"Command exited with code (?:[1-9]\d*|-\d+)\.", 0),
)
ANOMALY_PATTERNS = tuple((lbl, re.compile(pat, flg)) for lbl, pat, flg in _ANOMALY_DEFS)

CRITICAL_CMD_HINTS = (
    "train_",
    "eval_",
    "pre_submit",
    "pytest",
    "colab_run_remote",
    "audit_train_log_perf",
)

ADVISORY_LINE_RE = re.compile(r"If any xdist worker crashed \('worker gwN crashed'")
DIFF_OR_CODE_LISTING_LINE_RE = re.compile(r"^\s*\d*\s*[+\-|]\s")
GREP_LISTING_LINE_RE = re.compile(r"^\s*(?:[^\s:]+:)?\d+[:-]")
EDIT_TOOLS = frozenset({"edit_file", "write_file"})
WHATS_NEXT_QUERY_RE = re.compile(
    r"^\s*(?:(?:in\s+the\s+scope\s+of\s+(?:the\s+)?(?:entire|whole)\s+project|"
    r"(?:across|for)\s+the\s+(?:entire|whole)\s+project)\s*[,:]?\s*)?"
    r"(?:what\s+now|what['’]?s\s+next|what\s+is\s+next|"
    r"what(?:['’]?s|\s+is)\s+left(?:\s+to\s+do)?|"
    r"what\s+(?:should\s+(?:we|i)\s+do|do\s+(?:we|i)\s+do|to\s+do)\s+(?:now|next)|"
    r"where\s+are\s+we(?:\s+(?:at|now))?|project\s+status|status|orientation)"
    r"\s*[?!.]*\s*$",
    re.IGNORECASE,
)
USER_REQUEST_TAG_RE = re.compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL | re.I
)

_AUDIT_MODEL_RE = re.compile(r"\b(?:pro|neon)\b")
_CODE_PATH_RE = re.compile(
    r"(?:(?:^|/)(?:src|scripts|tools|configs)/.+\.(?:py|json)|(?:^|/)pre_submit\.py)$"
)
_STEERING_CRITIQUE_RE = re.compile(
    r"\b(?:you\s+just\s+said|"
    r"you\s+(?:(?:once\s+)?again\s+|still\s+)?(?:missed|forgot|ignored|skipped|"
    r"did(?:n['’]?t|\s+not)\s+(?:catch|see|spot|notice|fix))|"
    r"you(?:\s+(?:are\s+(?:(?:once\s+)?again\s+|still\s+)?|(?:once\s+)?again\s+|(?:keep|kept)\s+)|['’]re\s+(?:(?:once\s+)?again\s+|still\s+)?)failing\s+to|"
    r"you\s+(?:(?:once\s+)?again\s+|still\s+)?failed\s+to|"
    r"you\s+should\s+have|once\s+again\s+you|"
    r"stop\s+asking\s+me|don['’]?t\s+ask\s+me(?!\s+(?:why|how|what)\b)|"
    r"i(?:\s+am|['’]m)\s+giving\s+you\s+a\s+correction(?!\s+(?:dataset|file|patch|pr|script)\b)|"
    r"why\s+are\s+you\s+(?:still\s+|again\s+)?(?:asking\s+me|"
    r"(?:putting|showing|leaking|exposing|displaying|hardcoding)\s+"
    r"(?:my\s+(?:name|email|personal|info|pii)|internal\b|specific\s+things|"
    r"(?:model|eval)\s+(?:metrics?|names?|presets?)))|"
    r"you(?:\s+(?:are\s+(?:still\s+)?|keep\s+)|['’]re\s+(?:still\s+)?)"
    r"(?:showing|putting|doing|making|repeating|leaking)\b[^\n]{0,50}\bagain|"
    r"you\s+(?:keep|kept)\s+(?:putting|showing|asking|leaking|repeating)\b|"
    r"you\s+(?:put|showed)\s+(?:my\s+(?:name|email)|internal\b)[^\n]{0,40}\bagain|"
    r"isn['’]?t\s+(?:that|this|it|having\b[^\n]{0,60})\s+(?:(?:super|too|very|really)\s+)?"
    r"(?:confusing|cluttered)(?=(?:\s+(?:to\s+have\b|for\s+(?:users|players|visitors))|\s*[?!]+(?:\s|$)|\s*[.]?\s*$))|"
    r"why\s+did(?:n['’]?t|\s+not)\s+(?:you|rsi|(?:the\s+)?rsi\s+(?:gates?|system)|"
    r"(?:the\s+)?(?:rsi\s+)?(?:hooks?|audits?|watchers?))|"
    r"why\s+do\s+you|why\s+did\s+(?:you|rsi)|again,?\s+you|"
    r"remember\s+this|did\s+nothing\s+about|you\s+(?:just\s+)?were\s+corrected)\b",
    re.IGNORECASE,
)
_READ_ONLY_DIAGNOSTIC_RE = re.compile(
    r"(?:\bread[- ]only(?:\s*:|\s+(?:audit|check|diagnostic|diagnose|inspection|analysis|review|run|pass|mode)\b)"
    r"|\b(?:diagnos(?:e|tic)|inspect|audit|check|investigate)\s+only\b"
    r"|\b(?:do\s+not|don['’]t)\s+(?:edit|modify|change|fix|patch)\s+(?:any\s+)?(?:(?:code|files?|anything|it|this|that)\b|(?:src|tools|scripts)/)"
    r"|\bwithout\s+(?:editing|modifying|changing|patching)\s+(?:any\s+)?(?:(?:code|files?|anything)\b|(?:src|tools|scripts)/))",
    re.IGNORECASE,
)
_USER_ACTION_FIX_RE = re.compile(
    r"(?:\bdo\s+it\b|\b(?:fix|patch|implement)\s+(?:any|the|this|that|it|bugs?)\b)",
    re.IGNORECASE,
)
_USER_ACTION_NEG_PREFIX_RE = re.compile(
    r"\b(?:do\s+not|don['’]t|not|never|without)\b",
    re.IGNORECASE,
)
_USER_CLAUSE_SPLIT_RE = re.compile(r"[.;!?—–]| - ")
_REAL_CODE_OR_CONFIG_PATH_RE = re.compile(
    r"(?:\.(?:py|sh)$|"
    r"(?:^|/)(?:configs|\.github)/.+\.(?:json|ya?ml|toml)$|"
    r"(?:^|/)pyproject\.toml$)",
    re.IGNORECASE,
)
_SCRATCH_OR_DOC_PATH_RE = re.compile(
    r"(?:^|/)(?:_tmp|logs|experiments)/|\.(?:md|txt|rst)$",
    re.IGNORECASE,
)
_JRN_PATH_RE = re.compile(
    r"(?:^|/)docs/agents/journal/\d{4}-\d{2}-\d{2}/JRN-\d{8}-\d+\.md$"
)
_DURABLE_STEERING_ARTIFACT_RE = re.compile(
    r"(?:^|/)(?:\.agents/|tools/|tests/|scripts/|src/|configs/|pre_submit\.py$)"
)
_AUDIT_LINE_HINTS = (
    "edit_file",
    "write_file",
    "invoke_subagent",
    "commit",
    "cherry-pick",
    "merge",
)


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


def is_user_input_row(row: dict[str, Any]) -> bool:
    """Return True when ``row`` is the user's message for the current turn."""
    return bool(
        row.get("type") == "USER_INPUT" or str(row.get("source", "")).startswith("USER")
    )


def current_turn_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Slice ``rows`` to steps starting at the most recent ``USER_INPUT``."""
    last_user_idx = -1
    for idx, row in enumerate(rows):
        if is_user_input_row(row):
            last_user_idx = idx
    return rows[last_user_idx:] if last_user_idx >= 0 else rows[-25:]


def _extract_turn_user_text(rows: list[dict[str, Any]]) -> str:
    """Return unwrapped ``<USER_REQUEST>`` text for the current turn, or ``""``."""
    for row in rows:
        if is_user_input_row(row):
            raw = str(row.get("content", ""))
            match = USER_REQUEST_TAG_RE.search(raw)
            return (match.group(1) if match else raw).strip()
    return ""


def is_whats_next_orientation_turn(rows: list[dict[str, Any]]) -> bool:
    """Return True when the turn's user prompt is a pure read-only orientation query."""
    text = _extract_turn_user_text(rows)
    return bool(text and WHATS_NEXT_QUERY_RE.match(text))


def _has_positive_action_fix_request(text: str) -> bool:
    """Return True when ``text`` contains a non-negated fix/patch/do-it request."""
    for match in _USER_ACTION_FIX_RE.finditer(text):
        raw_prefix = text[max(0, match.start() - 48) : match.start()]
        clause_prefix = _USER_CLAUSE_SPLIT_RE.split(raw_prefix)[-1]
        if not _USER_ACTION_NEG_PREFIX_RE.search(clause_prefix):
            return True
    return False


def is_read_only_diagnostic_turn(rows: list[dict[str, Any]]) -> bool:
    """Return True when the user explicitly requested a read-only diagnostic turn."""
    text = _extract_turn_user_text(rows)
    return bool(
        text
        and _READ_ONLY_DIAGNOSTIC_RE.search(text)
        and not _has_positive_action_fix_request(text)
    )


def turn_has_steering_critique(rows: list[dict[str, Any]]) -> bool:
    """Return True when the turn's user prompt is a steering correction or critique."""
    text = _extract_turn_user_text(rows)
    return bool(text and _STEERING_CRITIQUE_RE.search(text))


def turn_promoted_steering_jrn(rows: list[dict[str, Any]]) -> bool:
    """Return True when the turn edited both a durable artifact and a ``JRN-*.md``."""
    wrote_jrn = False
    wrote_durable = False
    for row in rows:
        if row.get("type") != "PLANNER_RESPONSE":
            continue
        for call in row.get("tool_calls") or []:
            if (
                not isinstance(call, dict)
                or str(call.get("name", "")) not in EDIT_TOOLS
            ):
                continue
            args = call.get("args") or call.get("arguments") or {}
            if not isinstance(args, dict):
                continue
            raw_path = (
                args.get("Path")
                or args.get("path")
                or args.get("TargetFile")
                or args.get("file_path")
                or ""
            )
            norm = _unquote_arg(raw_path).replace("\\", "/")
            if norm.startswith("./"):
                norm = norm[2:]
            if _JRN_PATH_RE.search(norm):
                wrote_jrn = True
            elif _DURABLE_STEERING_ARTIFACT_RE.search(norm):
                wrote_durable = True
    return wrote_jrn and wrote_durable


def is_command_or_task_output(row: dict[str, Any]) -> bool:
    """Return True only for actual command/task outputs (never ``read_file``)."""
    content = str(row.get("content", ""))
    if not content:
        return False
    row_type = str(row.get("type", ""))
    if row_type == "SYSTEM_MESSAGE":
        return bool(TASK_RESULT_RE.search(content))
    if row_type == "GENERIC":
        if content.startswith("Created At:") and "Showing lines " in content[:240]:
            return False
        return bool(CMD_EXIT_RE.search(content) or "Log output:" in content)
    return False


def is_anomaly_scannable_row(row: dict[str, Any]) -> bool:
    """Return True for command/task outputs or user-pasted logs."""
    return is_command_or_task_output(row) or is_user_input_row(row)


_SMI_TABLE_PROC_RE = re.compile(
    r"^\|\s*\d+\s+(?:(?:\d+|N/A)\s+){0,3}\d+\s+C(?:\+G)?\s+\S+", re.IGNORECASE
)


def _strip_diff_and_code_listing_lines(text: str) -> str:
    return "\n".join(
        ln
        for ln in text.splitlines()
        if _SMI_TABLE_PROC_RE.match(ln) or not DIFF_OR_CODE_LISTING_LINE_RE.match(ln)
    )


_ISO_TS_PREFIX_RE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
_PCI_BUS_ID_PREFIX_RE = re.compile(
    r"^\s*[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]\s*,"
)


def _strip_grep_lines_preserving_iso_ts(text: str, command_hint: str) -> str:
    is_grep = bool(re.search(r"(?:^|[\s;&|(])(?:grep|rg)\s", command_hint))
    if not is_grep:
        return text
    return "\n".join(
        ln
        for ln in text.splitlines()
        if not (
            GREP_LISTING_LINE_RE.match(ln)
            and not _ISO_TS_PREFIX_RE.match(ln)
            and not _PCI_BUS_ID_PREFIX_RE.match(ln)
        )
    )


def _strip_advisory_and_grep_listing_lines(text: str, command_hint: str) -> str:
    is_grep = bool(re.search(r"(?:^|[\s;&|(])(?:grep|rg)\s", command_hint))
    return "\n".join(
        ln
        for ln in text.splitlines()
        if not ADVISORY_LINE_RE.search(ln)
        and not (is_grep and GREP_LISTING_LINE_RE.match(ln))
    )


_BG_TASK_HEADER_RE = re.compile(
    r"^(?:Created At:[^\n]*\n)?Tool is running as a background task\b"
)
_LOG_OUTPUT_LINE_RE = re.compile(r"^Log output:", re.MULTILINE)


def detect_anomalies_in_text(text: str, *, command_hint: str = "") -> list[str]:
    """Detect high-precision actionable anomalies in command/task output text."""
    if _BG_TASK_HEADER_RE.match(text):
        m_log = _LOG_OUTPUT_LINE_RE.search(text)
        if m_log is not None:
            text = text[m_log.end() :]
    if (
        "file would be reformatted" in text
        or "files would be reformatted" in text
        or "diff --git " in text
        or re.search(r"\bgit\s+(?:diff|show)\b", command_hint)
    ):
        text = _strip_diff_and_code_listing_lines(text)
    text_for_smi = _strip_grep_lines_preserving_iso_ts(text, command_hint)
    text = _strip_advisory_and_grep_listing_lines(text, command_hint)
    hits: list[str] = []
    for label, pattern in ANOMALY_PATTERNS:
        if label == "CRITICAL_EXIT_NONZERO":
            match = CMD_EXIT_RE.search(text)
            if not match or (code := int(match.group(1))) == 0:
                continue
            if code == 137:
                continue
            if command_hint and any(h in command_hint for h in CRITICAL_CMD_HINTS):
                hits.append(f"EXIT_{code}")
        elif pattern.search(text):
            hits.append(label)
    has_stall = any(
        (d := float(m.group(1))) >= DATA_STALL_MIN_SECONDS
        and (tot := d + float(m.group(2))) > 0.0
        and (d / tot) > DATA_STALL_MAX_RATIO
        for m in EPOCH_TIMING_RE.finditer(text)
    )
    if has_stall and "HIGH_DATA_STALL" not in hits:
        hits.append("HIGH_DATA_STALL")
    low_smi_util = has_low_nvidia_smi_util(text_for_smi, command_hint=command_hint)
    if (
        any(
            int(m.group(1)) < LOW_GPU_UTIL_THRESHOLD_PCT
            for m in STEADY_GPU_UTIL_RE.finditer(text)
        )
        or low_smi_util
    ) and "LOW_GPU_UTIL" not in hits:
        hits.append("LOW_GPU_UTIL")
    slow_aux = any(
        (elapsed := float(m.group(3))) > AUX_CACHE_MISS_MAX_S
        or (
            (done := int(m.group(1))) >= AUX_WARMUP_MIN_DONE
            and (total := int(m.group(2))) > done
            and elapsed >= AUX_WARMUP_MIN_ELAPSED_S
            and (elapsed * total / done) > AUX_WARMUP_PROJECTED_MAX_S
        )
        for m in AUX_WARMUP_PROGRESS_RE.finditer(text)
    ) or any(
        float(m.group(1)) > AUX_CACHE_MISS_MAX_S
        for m in AUX_CACHE_MISS_RE.finditer(text)
    )
    if slow_aux and "SLOW_AUX_WARMUP" not in hits:
        hits.append("SLOW_AUX_WARMUP")
    return hits


def turn_had_code_edit(rows: list[dict[str, Any]]) -> bool:
    """Return True when any tool call in ``rows`` invoked an edit/write tool."""
    return any(
        isinstance(c, dict) and str(c.get("name", "")) in EDIT_TOOLS
        for r in rows
        if r.get("type") == "PLANNER_RESPONSE"
        for c in (r.get("tool_calls") or [])
    )


def turn_had_non_doc_code_edit(rows: list[dict[str, Any]]) -> bool:
    """Return True when an edit/write tool call targeted a real code/config path."""
    for row in rows:
        if row.get("type") != "PLANNER_RESPONSE":
            continue
        for call in row.get("tool_calls") or []:
            if (
                not isinstance(call, dict)
                or str(call.get("name", "")) not in EDIT_TOOLS
            ):
                continue
            args = call.get("args") or call.get("arguments") or {}
            if not isinstance(args, dict):
                return True
            raw_path = (
                args.get("Path")
                or args.get("path")
                or args.get("TargetFile")
                or args.get("file_path")
                or ""
            )
            norm = _unquote_arg(raw_path).replace("\\", "/")
            if norm.startswith("./"):
                norm = norm[2:]
            if not norm:
                return True
            if _SCRATCH_OR_DOC_PATH_RE.search(norm):
                continue
            if _REAL_CODE_OR_CONFIG_PATH_RE.search(norm):
                return True
    return False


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


_BG_TASK_ID_RE = re.compile(
    r"Tool is running as a background task with task id:\s*(\S+)"
)
_TASK_DONE_ID_RE = re.compile(r'Task id "([^"]+)" finished with result:')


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
                        cmd = _unquote_cmd_arg(raw_cmd) if raw_cmd is not None else ""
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
    if state_path is None or not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_hook_state(state_path: pathlib.Path | None, state: dict[str, Any]) -> None:
    if state_path is None:
        return
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    except OSError:
        return


def state_file(payload: dict[str, Any]) -> pathlib.Path | None:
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


def _unquote_cmd_arg(value: Any) -> str:
    """Decode JSON-double-encoded command strings without stripping shell quotes."""
    if value is None:
        return ""
    text = str(value).strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            return str(json.loads(text))
        except json.JSONDecodeError:
            return text
    return text


def _unquote_arg(value: Any) -> str:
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


def _classify_audit_call(call: dict[str, Any]) -> str | None:
    """Return ``"audit"``, a code-mod description, or ``None`` for one tool call."""
    name = str(call.get("name", ""))
    args = call.get("args") or call.get("arguments") or {}
    if not isinstance(args, dict):
        return None
    if name in EDIT_TOOLS:
        raw = args.get("Path") or args.get("TargetFile") or args.get("file_path") or ""
        target = _unquote_arg(raw)
        return f"{name}({target})" if is_code_edit_path(target) else None
    if name == "run_command":
        cmd = _unquote_arg(args.get("CommandLine", ""))
        return (
            f"run_command({cmd[:80]})"
            if cmd and is_git_commit_like_command(cmd)
            else None
        )
    if name == "invoke_subagent":
        model = (
            _unquote_arg(args.get("Model") or args.get("model") or "").strip().lower()
        )
        return (
            "audit"
            if (model in {"pro", "neon"} or _AUDIT_MODEL_RE.search(model))
            else None
        )
    return None


AUDIT_THRASH_MAX_ROUNDS = 3
_AUDIT_ROLE_OR_PROMPT_RE = re.compile(r"\baudit(?:or|ing)?\b", re.IGNORECASE)
_EVAL_GRADER_ROLE_RE = re.compile(r"\b(?:grade|grader|eval)\b", re.IGNORECASE)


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
            role = _unquote_arg(args.get("Role") or args.get("role") or "")
            prompt = _unquote_arg(args.get("Prompt") or args.get("prompt") or "")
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
