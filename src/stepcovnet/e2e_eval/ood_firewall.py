"""Hard firewall preventing Blind OOD targets from leaking into inner search.

Inner research loops (forensic mining, logit-sandbox optimization, archive
parent selection, adversarial audio checks) must only read in-distribution (ID)
Song-CV validation splits (``AllPAD 94v`` and ``MG 134v``). Blind OOD suites
(``Cute``, ``Sweet Arrows`` / ``Sweet3``, and ``Blind MG OOD``) are strictly
reserved for read-only outer promotion gates with
``allow_outer_promotion_gate=True``.
"""

from __future__ import annotations

import collections.abc
import pathlib
import re
from typing import Any

__all__ = [
    "BLIND_OOD_SUITE_PATTERNS",
    "BLIND_OOD_TOKENS",
    "BlindOODFirewallError",
    "assert_inner_search_allowed",
    "assert_inner_search_allowed_payload",
    "is_blind_ood_target",
    "matched_blind_ood_tokens",
]

BLIND_OOD_TOKENS: tuple[str, ...] = (
    "cute",
    "sweet_arrows",
    "sweet3",
    "mg_ood",
    "blind_ood",
    "ood",
)

# Report filenames whose suite name omits the literal ``ood`` token even though
# their manifest is Blind MG OOD (``data/ood_multigenre/training_index_clean.json``).
BLIND_OOD_SUITE_PATTERNS: tuple[str, ...] = ("eval_e2e_multigenre",)

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        token,
        re.compile(rf"(?:^|[^a-z]){re.escape(token)}(?:[^a-z]|$)"),
    )
    for token in BLIND_OOD_TOKENS
)
_PAYLOAD_SCALAR_KEYS: tuple[str, ...] = (
    "run_name",
    "suite",
    "eval_suite",
    "manifest",
    "dataset",
)
_METADATA_LIST_KEYS: tuple[str, ...] = (
    "training_index_paths",
    "manifest_paths",
    "eval_suites",
)


class BlindOODFirewallError(PermissionError):
    """Raised when inner search attempts to touch a Blind OOD target."""


def _normalize_target(path_or_name: str | pathlib.Path) -> str:
    """Normalize a path or identifier for case- and separator-insensitive checks."""
    raw = str(path_or_name).replace("\\", "/")
    return _CAMEL_BOUNDARY_RE.sub(r"\1_\2", raw).lower()


def matched_blind_ood_tokens(path_or_name: str | pathlib.Path) -> tuple[str, ...]:
    """Return every Blind OOD token or suite pattern matched by ``path_or_name``.

    Args:
        path_or_name: File path, manifest path, suite name, or run identifier.

    Returns:
        Tuple of matched canonical tokens/patterns in priority order (empty when
        the target is permitted for inner search).
    """
    normalized = _normalize_target(path_or_name)
    if not normalized:
        return ()
    hits: list[str] = []
    for token, pattern in _TOKEN_PATTERNS:
        if pattern.search(normalized):
            hits.append(token)
    for suite_pat in BLIND_OOD_SUITE_PATTERNS:
        if suite_pat in normalized:
            hits.append(suite_pat)
    return tuple(hits)


def is_blind_ood_target(path_or_name: str | pathlib.Path) -> bool:
    """Return ``True`` when ``path_or_name`` references a Blind OOD suite or file.

    Args:
        path_or_name: File path, manifest path, suite name, or run identifier.
    """
    return bool(matched_blind_ood_tokens(path_or_name))


def assert_inner_search_allowed(
    path_or_name: str | pathlib.Path,
    *,
    allow_outer_promotion_gate: bool = False,
    context: str = "",
) -> None:
    """Block Blind OOD paths/suites unless called from an outer promotion gate.

    Args:
        path_or_name: File path, manifest path, suite name, or run identifier.
        allow_outer_promotion_gate: Set ``True`` only for read-only outer
            promotion verification. Must remain ``False`` during inner search,
            forensic mining, hyperparameter tuning, and archive selection.
        context: Optional caller label included in the error message.

    Raises:
        BlindOODFirewallError: If ``path_or_name`` matches any Blind OOD token
            or suite pattern and ``allow_outer_promotion_gate`` is ``False``.
    """
    if allow_outer_promotion_gate:
        return
    hits = matched_blind_ood_tokens(path_or_name)
    if not hits:
        return
    prefix = f"[{context}] " if context else ""
    raise BlindOODFirewallError(
        f"{prefix}Blind OOD firewall blocked inner-search access to "
        f"{str(path_or_name)!r} (matched: {', '.join(hits)}). "
        "Pass allow_outer_promotion_gate=True only for read-only outer promotion gates."
    )


def _iter_payload_targets(
    payload: collections.abc.Mapping[str, Any],
) -> list[tuple[str, str]]:
    """Collect ``(field_label, value)`` strings from an eval JSON payload."""
    targets: list[tuple[str, str]] = []
    for key in _PAYLOAD_SCALAR_KEYS:
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            targets.append((key, val))

    meta = payload.get("metadata")
    if isinstance(meta, collections.abc.Mapping):
        for key in _PAYLOAD_SCALAR_KEYS:
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                targets.append((f"metadata.{key}", val))
        for key in _METADATA_LIST_KEYS:
            seq = meta.get(key)
            if isinstance(seq, (list, tuple)):
                for idx, item in enumerate(seq):
                    if isinstance(item, (str, pathlib.Path)):
                        targets.append((f"metadata.{key}[{idx}]", str(item)))

    modes = payload.get("modes")
    if isinstance(modes, collections.abc.Mapping):
        for mode_name, mode_data in modes.items():
            if not isinstance(mode_data, collections.abc.Mapping):
                continue
            per_song = mode_data.get("per_song")
            if isinstance(per_song, collections.abc.Mapping):
                bundles = {
                    str(song_key).split("/", 1)[0]
                    for song_key in per_song
                    if "/" in str(song_key)
                }
                for bundle in sorted(bundles):
                    targets.append((f"modes.{mode_name}.per_song.bundle", bundle))
            by_bundle = mode_data.get("by_bundle")
            if isinstance(by_bundle, collections.abc.Mapping):
                for bundle in sorted(str(k) for k in by_bundle):
                    targets.append((f"modes.{mode_name}.by_bundle", bundle))
    return targets


def assert_inner_search_allowed_payload(
    payload: collections.abc.Mapping[str, Any],
    *,
    source: str | pathlib.Path = "",
    allow_outer_promotion_gate: bool = False,
) -> None:
    """Validate an eval report path and its embedded suite/manifest metadata.

    Catches Blind OOD reports even when the filename omits ``ood`` (for example
    ``eval_e2e_multigenre.json`` whose ``run_name`` is ``..._ood_multigenre``
    and ``metadata.training_index_paths`` points to ``data/ood_multigenre/``).

    Args:
        payload: Parsed JSON mapping from an evaluation report.
        source: Optional source path or label for the report.
        allow_outer_promotion_gate: Set ``True`` only for read-only outer
            promotion verification.

    Raises:
        BlindOODFirewallError: If ``source`` or any embedded manifest, run name,
            suite identifier, or bundle name matches a Blind OOD target and
            ``allow_outer_promotion_gate`` is ``False``.
    """
    if allow_outer_promotion_gate:
        return
    if source:
        assert_inner_search_allowed(
            source,
            allow_outer_promotion_gate=False,
            context="source",
        )
    for field_label, value in _iter_payload_targets(payload):
        assert_inner_search_allowed(
            value,
            allow_outer_promotion_gate=False,
            context=field_label,
        )
