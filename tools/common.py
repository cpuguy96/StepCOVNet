"""Shared pure-Python helpers for ``tools/`` CLI utilities."""

from __future__ import annotations

import json
import pathlib
import re
from collections.abc import Sequence
from typing import Any

FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---", re.DOTALL)

__all__ = [
    "FRONTMATTER_RE",
    "parse_excluded_ids",
    "parse_frontmatter",
    "read_json_dict",
    "resolve_burn_hourly_metric",
    "resolve_repo_roots",
]


def parse_frontmatter(text: str) -> dict[str, str]:
    """Extract YAML frontmatter fields including folded/literal scalar blocks.

    Args:
        text: Markdown document text possibly starting with YAML frontmatter.

    Returns:
        Mapping of frontmatter keys to parsed string values.
    """
    text = text.lstrip("\ufeff")
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}

    lines = match.group(1).splitlines()
    out: dict[str, str] = {}
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if ":" not in line or line.startswith((" ", "\t")):
            idx += 1
            continue
        key, _, raw_val = line.partition(":")
        key = key.strip()
        val = raw_val.strip()
        if val in {">", ">-", "|", "|-"}:
            parts: list[str] = []
            idx += 1
            while idx < len(lines) and (
                lines[idx].startswith((" ", "\t")) or not lines[idx].strip()
            ):
                stripped = lines[idx].strip()
                if stripped:
                    parts.append(stripped)
                idx += 1
            out[key] = " ".join(parts)
            continue
        out[key] = val.strip('"').strip("'")
        idx += 1
    return out


def resolve_repo_roots(
    raw_roots: Sequence[str],
    repo_root: pathlib.Path,
) -> list[pathlib.Path]:
    """Resolve relative root paths against ``repo_root``.

    Args:
        raw_roots: Raw path strings (relative or absolute).
        repo_root: Base repository root used for relative paths.

    Returns:
        List of resolved :class:`pathlib.Path` entries.
    """
    resolved: list[pathlib.Path] = []
    for raw in raw_roots:
        path = pathlib.Path(raw)
        if not path.is_absolute():
            path = repo_root / path
        resolved.append(path)
    return resolved


def parse_excluded_ids(raw_values: Sequence[str] | None) -> set[str]:
    """Parse space- and comma-separated normalized ID exclusions.

    Args:
        raw_values: Sequence of exclusion flag values or ``None``.

    Returns:
        Set of non-empty stripped identifier strings.
    """
    excluded: set[str] = set()
    for item in raw_values or []:
        for part in str(item).split(","):
            slug = part.strip()
            if slug:
                excluded.add(slug)
    return excluded


def read_json_dict(path: pathlib.Path) -> dict[str, Any] | None:
    """Load a JSON object from ``path``, returning ``None`` on missing/bad files.

    Args:
        path: Path to a JSON file.

    Returns:
        Parsed JSON object dict, or ``None`` if unreadable or not a JSON object.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def resolve_burn_hourly_metric(
    totals: dict[str, Any],
    burn: dict[str, Any],
    key_hr: str,
    key_total: str,
) -> float | None:
    """Extract a normalized per-hour swarm burn metric from ``totals``/``burn``.

    Args:
        totals: Summary metrics mapping containing hourly or total counts.
        burn: Parent burn payload possibly providing ``scale_to_hr``.
        key_hr: Key for precomputed per-hour metric inside ``totals``.
        key_total: Key for raw total metric inside ``totals``.

    Returns:
        Floating-point hourly rate, or ``None`` when neither key is present.
    """
    if key_hr in totals:
        return float(totals[key_hr])
    if key_total in totals:
        return float(totals[key_total]) * float(burn.get("scale_to_hr") or 1.0)
    return None
