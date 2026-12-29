"""Shared pure-Python helpers for ``tools/`` CLI utilities."""

from __future__ import annotations

import json
import os
import pathlib
import re
import stat
import threading
from collections.abc import Sequence
from typing import Any

FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---", re.DOTALL)
CAMPAIGN_STATE_DIR_ENV_VAR = "STEPCOVNET_CAMPAIGN_STATE_DIR"
DEFAULT_BURN_JSON_NAME = "swarm_burn_latest.json"
DEFAULT_META_HISTORY_NAME = "meta_history.jsonl"
DEFAULT_OWNERS_JSON_NAME = "swarm_axis_owners.json"
LEGACY_CAMPAIGN_STATE_DIR = pathlib.Path("/tmp")

__all__ = [
    "CAMPAIGN_STATE_DIR_ENV_VAR",
    "DEFAULT_BURN_JSON_NAME",
    "DEFAULT_META_HISTORY_NAME",
    "DEFAULT_OWNERS_JSON_NAME",
    "FRONTMATTER_RE",
    "LEGACY_CAMPAIGN_STATE_DIR",
    "atomic_write_json",
    "atomic_write_text",
    "default_campaign_state_dir",
    "default_campaign_state_file",
    "default_colab_state_dir",
    "iter_colab_state_files",
    "list_running_colab_state_files",
    "normalize_colab_session_key",
    "parse_excluded_ids",
    "parse_frontmatter",
    "read_json_dict",
    "resolve_burn_hourly_metric",
    "resolve_campaign_state_read_path",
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


def default_campaign_state_dir() -> pathlib.Path:
    """Return the persistent campaign state directory."""
    raw = os.environ.get(CAMPAIGN_STATE_DIR_ENV_VAR, "").strip()
    if raw:
        return pathlib.Path(raw).expanduser()
    return pathlib.Path.home() / ".cache" / "stepcovnet" / "campaign"


def default_campaign_state_file(filename: str) -> pathlib.Path:
    """Return canonical persistent path for a campaign state file."""
    return default_campaign_state_dir() / filename


def resolve_campaign_state_read_path(
    filename: str,
    *,
    explicit: str | pathlib.Path = "",
    legacy_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve a campaign state JSON path preferring newer valid JSON across dirs.

    Args:
        filename: Canonical state filename (e.g. ``"swarm_burn_latest.json"``).
        explicit: Optional explicit path override from CLI flags.
        legacy_dir: Legacy fallback directory (defaults to ``/tmp``).

    Returns:
        Explicit path when set; otherwise the newer readable JSON object file
        between persistent and legacy dirs (preferring persistent on ties),
        falling back to whichever exists or the persistent path if neither does.
    """
    raw_explicit = str(explicit).strip()
    if raw_explicit:
        return pathlib.Path(raw_explicit)
    persistent = default_campaign_state_file(filename)
    eff_legacy = LEGACY_CAMPAIGN_STATE_DIR if legacy_dir is None else legacy_dir
    legacy = eff_legacy / filename
    has_pers = persistent.is_file()
    has_leg = legacy.is_file()
    if has_pers and has_leg:
        pers_ok = read_json_dict(persistent) is not None
        leg_ok = read_json_dict(legacy) is not None
        if pers_ok and leg_ok:
            return (
                persistent
                if persistent.stat().st_mtime_ns >= legacy.stat().st_mtime_ns
                else legacy
            )
        if pers_ok:
            return persistent
        if leg_ok:
            return legacy
        return persistent
    if has_pers:
        return persistent
    if has_leg:
        return legacy
    return persistent


def atomic_write_text(
    path: str | pathlib.Path,
    text: str,
    *,
    encoding: str = "utf-8",
) -> pathlib.Path:
    """Atomically write ``text`` to ``path`` via fsync'd sibling temp file replace.

    Args:
        path: Destination file path.
        text: Text content to persist.
        encoding: File text encoding (default ``"utf-8"``).

    Returns:
        Resolved destination :class:`pathlib.Path`.
    """
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out


def atomic_write_json(
    path: str | pathlib.Path,
    payload: Any,
    *,
    indent: int = 2,
) -> pathlib.Path:
    """Atomically write JSON ``payload`` to ``path`` via sibling temp file replace."""
    return atomic_write_text(path, json.dumps(payload, indent=indent) + "\n")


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
