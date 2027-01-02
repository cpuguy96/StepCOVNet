"""Anomaly regexes, output-row classifiers, and text anomaly detection for RSI hooks."""

from __future__ import annotations

import re
from typing import Any

from tools.agent.rsi_nvidia_smi import (
    LOW_GPU_UTIL_THRESHOLD_PCT,
    has_low_nvidia_smi_util,
)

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

_SMI_TABLE_PROC_RE = re.compile(
    r"^\|\s*\d+\s+(?:(?:\d+|N/A)\s+){0,3}\d+\s+C(?:\+G)?\s+\S+", re.IGNORECASE
)
_ISO_TS_PREFIX_RE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
_PCI_BUS_ID_PREFIX_RE = re.compile(
    r"^\s*[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]\s*,"
)
_BG_TASK_HEADER_RE = re.compile(
    r"^(?:Created At:[^\n]*\n)?Tool is running as a background task\b"
)
_LOG_OUTPUT_LINE_RE = re.compile(r"^Log output:", re.MULTILINE)


def is_user_input_row(row: dict[str, Any]) -> bool:
    """Return True when ``row`` is the user's message for the current turn."""
    return bool(
        row.get("type") == "USER_INPUT" or str(row.get("source", "")).startswith("USER")
    )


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


def _strip_diff_and_code_listing_lines(text: str) -> str:
    return "\n".join(
        ln
        for ln in text.splitlines()
        if _SMI_TABLE_PROC_RE.match(ln) or not DIFF_OR_CODE_LISTING_LINE_RE.match(ln)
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


__all__ = [
    "ADVISORY_LINE_RE",
    "ANOMALY_PATTERNS",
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
    "EPOCH_TIMING_RE",
    "GREP_LISTING_LINE_RE",
    "STEADY_GPU_UTIL_RE",
    "TASK_RESULT_RE",
    "detect_anomalies_in_text",
    "is_anomaly_scannable_row",
    "is_command_or_task_output",
    "is_user_input_row",
]
