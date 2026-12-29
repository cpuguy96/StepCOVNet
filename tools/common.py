"""Shared pure-Python helpers for ``tools/`` CLI utilities."""

from __future__ import annotations

import json
import os
import pathlib
import re
import stat
from collections.abc import Sequence
from typing import Any

FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---", re.DOTALL)

__all__ = [
    "FRONTMATTER_RE",
    "default_colab_state_dir",
    "iter_colab_state_files",
    "list_running_colab_state_files",
    "normalize_colab_session_key",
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
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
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


def default_colab_state_dir() -> pathlib.Path:
    """Return the persistent Colab session-state directory."""
    raw = os.environ.get("COLAB_STATE_DIR", "").strip()
    if raw:
        return pathlib.Path(raw).expanduser()
    return pathlib.Path.home() / ".cache" / "stepcovnet" / "colab_sessions"


def iter_colab_state_files(
    *,
    persistent_root: pathlib.Path | None = None,
    legacy_root: pathlib.Path | None = None,
) -> list[pathlib.Path]:
    """Return Colab session-state JSON paths ordered newest-mtime-first.

    Scans ``persistent_root`` (``*.json``) and ``legacy_root`` (``colab_*.json``).
    When both roots are ``None``, defaults to
    ``~/.cache/stepcovnet/colab_sessions`` and ``/tmp``. Symlinks and duplicate
    paths pointing to the same real file are deduplicated, preferring the
    persistent directory on ties.

    Args:
        persistent_root: Persistent state directory containing ``*.json``.
        legacy_root: Legacy directory containing ``colab_*.json``.

    Returns:
        Deduplicated list of existing state JSON paths, newest mtime first.
    """
    if persistent_root is None and legacy_root is None:
        persistent_root = default_colab_state_dir()
        legacy_root = pathlib.Path("/tmp")

    roots: list[tuple[pathlib.Path, str, int]] = []
    if persistent_root is not None:
        roots.append((persistent_root, "*.json", 1))
    if legacy_root is not None:
        roots.append((legacy_root, "colab_*.json", 0))

    by_real: dict[str, tuple[int, int, pathlib.Path]] = {}
    for root, pattern, is_pers in roots:
        if not root.is_dir():
            continue
        for candidate in sorted(root.glob(pattern)):
            try:
                st = candidate.stat()
                if not stat.S_ISREG(st.st_mode):
                    continue
                real = str(candidate.resolve(strict=True))
            except OSError:
                continue
            mtime_ns = st.st_mtime_ns
            prev = by_real.get(real)
            if prev is None or (is_pers, -len(str(candidate))) > (
                prev[1],
                -len(str(prev[2])),
            ):
                by_real[real] = (mtime_ns, is_pers, candidate)

    ordered = sorted(
        by_real.values(),
        key=lambda item: (-item[0], -item[1], str(item[2])),
    )
    return [item[2] for item in ordered]


def normalize_colab_session_key(path: pathlib.Path) -> str:
    """Normalize a Colab state filename stem across persistent and legacy dirs.

    Args:
        path: Path to a Colab session-state JSON file.

    Returns:
        Lowercased identifier key stripped of any leading ``colab_`` prefix.
    """
    stem = path.stem.lower()
    if stem.startswith("colab_"):
        stem = stem[len("colab_") :]
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def list_running_colab_state_files(
    *,
    persistent_root: pathlib.Path | None = None,
    legacy_root: pathlib.Path | None = None,
) -> list[str]:
    """Return deduplicated basenames of Colab state JSONs marked ``status=running``.

    Evaluates newest-mtime files first (persistent directory winning ties) and
    deduplicates by normalized session filename key so a newer ``stopped`` entry
    masks an older ``running`` copy.

    Args:
        persistent_root: Persistent state directory containing ``*.json``.
        legacy_root: Legacy directory containing ``colab_*.json``.

    Returns:
        Sorted list of active Colab state filenames.
    """
    active_vms: list[str] = []
    seen_keys: set[str] = set()
    for st_path in iter_colab_state_files(
        persistent_root=persistent_root,
        legacy_root=legacy_root,
    ):
        data = read_json_dict(st_path)
        if data is None:
            continue
        vm_key = normalize_colab_session_key(st_path)
        if vm_key in seen_keys:
            continue
        seen_keys.add(vm_key)
        if data.get("status") == "running":
            active_vms.append(st_path.name)
    return sorted(active_vms)
