"""Turn-level intent, steering-critique, and code-edit classifiers for RSI hooks."""

from __future__ import annotations

import json
import re
from typing import Any

from tools.agent.rsi_hook_anomalies import is_user_input_row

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


def unquote_cmd_arg(value: Any) -> str:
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


def unquote_arg(value: Any) -> str:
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


def current_turn_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Slice ``rows`` to steps starting at the most recent ``USER_INPUT``."""
    last_user_idx = -1
    for idx, row in enumerate(rows):
        if is_user_input_row(row):
            last_user_idx = idx
    return rows[last_user_idx:] if last_user_idx >= 0 else rows[-25:]


def extract_turn_user_text(rows: list[dict[str, Any]]) -> str:
    """Return unwrapped ``<USER_REQUEST>`` text for the current turn, or ``""``."""
    for row in rows:
        if is_user_input_row(row):
            raw = str(row.get("content", ""))
            match = USER_REQUEST_TAG_RE.search(raw)
            return (match.group(1) if match else raw).strip()
    return ""


def is_whats_next_orientation_turn(rows: list[dict[str, Any]]) -> bool:
    """Return True when the turn's user prompt is a pure read-only orientation query."""
    text = extract_turn_user_text(rows)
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
    text = extract_turn_user_text(rows)
    return bool(
        text
        and _READ_ONLY_DIAGNOSTIC_RE.search(text)
        and not _has_positive_action_fix_request(text)
    )


def turn_has_steering_critique(rows: list[dict[str, Any]]) -> bool:
    """Return True when the turn's user prompt is a steering correction or critique."""
    text = extract_turn_user_text(rows)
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
            norm = unquote_arg(raw_path).replace("\\", "/")
            if norm.startswith("./"):
                norm = norm[2:]
            if _JRN_PATH_RE.search(norm):
                wrote_jrn = True
            elif _DURABLE_STEERING_ARTIFACT_RE.search(norm):
                wrote_durable = True
    return wrote_jrn and wrote_durable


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
            norm = unquote_arg(raw_path).replace("\\", "/")
            if norm.startswith("./"):
                norm = norm[2:]
            if not norm:
                return True
            if _SCRATCH_OR_DOC_PATH_RE.search(norm):
                continue
            if _REAL_CODE_OR_CONFIG_PATH_RE.search(norm):
                return True
    return False


__all__ = [
    "EDIT_TOOLS",
    "USER_REQUEST_TAG_RE",
    "WHATS_NEXT_QUERY_RE",
    "current_turn_rows",
    "extract_turn_user_text",
    "is_read_only_diagnostic_turn",
    "is_whats_next_orientation_turn",
    "turn_had_code_edit",
    "turn_had_non_doc_code_edit",
    "turn_has_steering_critique",
    "turn_promoted_steering_jrn",
    "unquote_arg",
    "unquote_cmd_arg",
]
