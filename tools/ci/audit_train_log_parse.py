"""Low-level regex and telemetry token parsers for ``train.log`` performance audits."""

from __future__ import annotations

import re

EPOCH_TIMING_RE = re.compile(
    r"\[ep\s+(\d+)/(\d+)\].*?"
    r"\(([\d.]+)s\s+data=([\d.]+)s\s+gpu=([\d.]+)s\s+val=([\d.]+)s\)"
)
RECOMPILE_RE = re.compile(r"recompile_limit", re.IGNORECASE)
EAGER_FALLBACK_RE = re.compile(r"falling back to eager", re.IGNORECASE)
PERF_WARNING_RE = re.compile(r"\[PERF WARNING\]", re.IGNORECASE)
PERF_META_RE = re.compile(r"^\[perf-meta\]\s+(.*)$", re.MULTILINE)
PERF_STEADY_RE = re.compile(r"^\[perf-steady\]\s+(.*)$", re.MULTILINE)
AUX_EVENT_RE = re.compile(
    r"(?:^|\r)[ \t]*\[selection_aux\][ \t]+(?:"
    r"cache[ \t]+MISS[ \t]+\((?:[^)\r\n]*,[ \t]*)?(?P<miss_s>\d+(?:\.\d+)?)s\)"
    r"|warmed[ \t]+(?P<done>\d+)/(?P<total>\d+)[ \t]+songs[ \t]+\((?P<elap_s>\d+(?:\.\d+)?)s\)"
    r")",
    re.MULTILINE,
)


def parse_kv_tokens(blob: str) -> dict[str, str]:
    """Parse space-separated ``key=value`` tokens from a perf telemetry line.

    Args:
        blob: Raw space-separated telemetry payload.

    Returns:
        Mapping of stripped keys to stripped string values.
    """
    parsed: dict[str, str] = {}
    for token in blob.split():
        key, sep, val = token.partition("=")
        if sep and key:
            parsed[key.strip()] = val.strip()
    return parsed


def parse_optional_float(raw: str | None) -> float | None:
    """Parse a float value or return ``None`` for missing/``na`` strings.

    Args:
        raw: Optional raw telemetry token string.

    Returns:
        Parsed float value, or ``None`` if absent, ``"na"``, or non-numeric.
    """
    if raw is None or raw.lower() == "na":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def parse_optional_int(raw: str | None) -> int | None:
    """Parse an integer value or return ``None`` for missing/``na`` strings.

    Args:
        raw: Optional raw telemetry token string.

    Returns:
        Parsed integer value, or ``None`` if absent, ``"na"``, or non-integer.
    """
    if raw is None or raw.lower() == "na":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def parse_aux_warmup_seconds(text: str) -> tuple[float, float]:
    """Extract observed and projected ``[selection_aux]`` warmup seconds.

    Args:
        text: Full ``train.log`` text.

    Returns:
        ``(aux_warmup_s, aux_warmup_projected_s)`` tuple in seconds.
    """
    aux_warmup_s = 0.0
    aux_warmup_projected_s = 0.0
    for m_aux in AUX_EVENT_RE.finditer(text):
        miss_raw = m_aux.group("miss_s")
        if miss_raw is not None:
            aux_warmup_s = max(aux_warmup_s, float(miss_raw))
            aux_warmup_projected_s = 0.0
            continue
        done_n = int(m_aux.group("done"))
        total_n = int(m_aux.group("total"))
        elap_s = float(m_aux.group("elap_s"))
        aux_warmup_s = max(aux_warmup_s, elap_s)
        if total_n > 0 and done_n >= total_n:
            aux_warmup_projected_s = 0.0
        elif done_n >= 50 and total_n > done_n and elap_s >= 180.0:
            aux_warmup_projected_s = max(
                aux_warmup_projected_s, elap_s * total_n / done_n
            )
    return aux_warmup_s, aux_warmup_projected_s


def parse_epoch_timings(
    text: str,
) -> list[tuple[int, float, float, float, float, bool]]:
    """Parse per-epoch timing lines from ``train.log``.

    Args:
        text: Full ``train.log`` text.

    Returns:
        List of ``(ep_num, ep_total, data_s, gpu_s, val_s, has_slot_f1)`` tuples.
    """
    parsed_epochs: list[tuple[int, float, float, float, float, bool]] = []
    for match in EPOCH_TIMING_RE.finditer(text):
        ep_num = int(match.group(1))
        ep_total = float(match.group(3))
        data_s = float(match.group(4))
        gpu_s = float(match.group(5))
        val_s = float(match.group(6))
        has_slot_f1 = "val_slot_f1=" in match.group(0)
        parsed_epochs.append((ep_num, ep_total, data_s, gpu_s, val_s, has_slot_f1))
    return parsed_epochs
