"""Manifest firewall pre-scan and Stage-2 guard-scope helpers for BT pair mining."""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import json
import pathlib
import sys
from typing import Any

from stepcovnet.core import ood_firewall
from stepcovnet.e2e_eval import bt_verifier_mining_scoring as mining_scoring
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.stage2.evaluation import sampling

__all__ = [
    "check_resolved_bundle_allowed",
    "enter_preset_guard_scopes",
    "normalized_excludes",
    "prescan_manifest_firewall",
    "select_charts_round_robin",
]


def normalized_excludes(extra: collections.abc.Sequence[str]) -> tuple[str, ...]:
    """Return sorted excluded bundle names always containing ``DEFAULT_EXCLUDED_BUNDLES``."""
    merged = {b.strip().lower() for b in mining_scoring.DEFAULT_EXCLUDED_BUNDLES}
    merged.update(b.strip().lower() for b in extra if b.strip())
    return tuple(sorted(merged))


def check_resolved_bundle_allowed(
    raw_path: str | pathlib.Path,
    *,
    excludes: collections.abc.Set[str],
    context: str,
) -> bool:
    """Check raw and resolved paths against OOD firewall and excluded bundles.

    Args:
        raw_path: Audio or asset path to inspect.
        excludes: Lowercase bundle names to exclude.
        context: Diagnostic label included in firewall errors.

    Returns:
        ``True`` if both raw and symlink-resolved paths clear excluded bundles.
    """
    resolved = mining_scoring.assert_path_allowed(raw_path, context=context)
    for candidate in (pathlib.Path(raw_path), resolved):
        if candidate.parent.parent.name.lower() in excludes:
            return False
    return True


def _needs_full_resolve(path: pathlib.Path) -> bool:
    """Return True if ``path`` is a symlink or cannot be safely checked via ``is_symlink``."""
    if "\x00" in str(path):
        return True
    try:
        return path.is_symlink()
    except OSError:
        return True


def _resolve_dir_cached(
    directory: pathlib.Path,
    dir_resolve_cache: dict[pathlib.Path, pathlib.Path],
) -> pathlib.Path:
    """Resolve ``directory`` with symlink-safe recursive ancestor caching on POSIX."""
    cached = dir_resolve_cache.get(directory)
    if cached is not None:
        return cached
    parent = directory.parent
    if (
        parent == directory
        or ".." in directory.parts
        or directory.name in ("", ".", "..")
    ):
        resolved = directory.resolve()
    else:
        resolved_parent = _resolve_dir_cached(parent, dir_resolve_cache)
        candidate = resolved_parent / directory.name
        resolved = directory.resolve() if _needs_full_resolve(candidate) else candidate
    dir_resolve_cache[directory] = resolved
    return resolved


def _assert_manifest_entry_path_allowed(
    candidate: pathlib.Path,
    *,
    context: str,
    dir_resolve_cache: dict[pathlib.Path, pathlib.Path],
) -> pathlib.Path:
    """Validate a manifest entry path while caching symlink-free ancestor resolutions.

    Preserves exact ``Path.resolve()`` Blind OOD firewall semantics across POSIX
    and Windows (bypassing POSIX ``is_symlink()`` shortcuts on Windows where NTFS
    junctions and 8.3 short names require full ``resolve()``).
    """
    if sys.platform == "win32":
        return mining_scoring.assert_path_allowed(candidate, context=context)
    ood_firewall.assert_inner_search_allowed(candidate, context=context)
    if ".." in candidate.parts or candidate.name in ("", ".", ".."):
        resolved = candidate.resolve()
        ood_firewall.assert_inner_search_allowed(
            resolved, context=f"{context}.resolved"
        )
        return resolved
    resolved_parent = _resolve_dir_cached(candidate.parent, dir_resolve_cache)
    resolved_leaf = resolved_parent / candidate.name
    resolved = (
        candidate.resolve() if _needs_full_resolve(resolved_leaf) else resolved_leaf
    )
    ood_firewall.assert_inner_search_allowed(resolved, context=f"{context}.resolved")
    return resolved


def prescan_manifest_firewall(
    index_paths: collections.abc.Sequence[str | pathlib.Path],
    *,
    exclude_bundles: collections.abc.Sequence[str] = (
        mining_scoring.DEFAULT_EXCLUDED_BUNDLES
    ),
) -> None:
    """Pre-scan raw manifest JSON files before loading any song or chart JSON.

    Args:
        index_paths: Manifest JSON paths to inspect.
        exclude_bundles: Bundle names expected to be excluded downstream.

    Raises:
        stepcovnet.core.ood_firewall.BlindOODFirewallError: If any manifest
            header, ``output_dir``, or entry path hits a Blind OOD target.
    """
    _ = exclude_bundles  # Scan every entry unconditionally regardless of bundle tag.
    dir_resolve_cache: dict[pathlib.Path, pathlib.Path] = {}
    for idx, raw_idx_path in enumerate(index_paths):
        resolved_idx = mining_scoring.assert_path_allowed(
            raw_idx_path, context=f"index_paths[{idx}]"
        )
        if not resolved_idx.is_file():
            continue
        payload = json.loads(resolved_idx.read_text(encoding="utf-8"))
        if not isinstance(payload, collections.abc.Mapping):
            continue
        ood_firewall.assert_inner_search_allowed_payload(payload, source=resolved_idx)
        raw_out_dir = payload.get("output_dir")
        if raw_out_dir:
            cand_out_dir = pathlib.Path(str(raw_out_dir))
            mining_scoring.assert_path_allowed(
                cand_out_dir, context=f"index_paths[{idx}].output_dir"
            )
            out_dir = cand_out_dir if cand_out_dir.is_dir() else resolved_idx.parent
        else:
            out_dir = resolved_idx.parent
        mining_scoring.assert_path_allowed(
            out_dir, context=f"index_paths[{idx}].output_dir.resolved_base"
        )
        entries = payload.get("entries")
        if not isinstance(entries, list):
            continue
        for e_idx, entry in enumerate(entries):
            if not isinstance(entry, collections.abc.Mapping):
                continue
            for key in ("audio_relpath", "chart_relpath", "chart_json_relpath"):
                rel = entry.get(key)
                if isinstance(rel, str) and rel.strip():
                    _assert_manifest_entry_path_allowed(
                        out_dir / rel,
                        context=f"index_paths[{idx}].entries[{e_idx}].{key}",
                        dir_resolve_cache=dir_resolve_cache,
                    )


def enter_preset_guard_scopes(
    stack: contextlib.ExitStack,
    raw_kwargs: collections.abc.Mapping[str, Any],
) -> None:
    """Activate serve-time Stage-2 context guard scopes matching ``pipeline.py``.

    Args:
        stack: Active :class:`contextlib.ExitStack` managing guard lifetimes.
        raw_kwargs: Full preset Stage-2 decoding kwargs mapping.
    """
    tg_cur = sampling.get_active_trill_guard()
    cg_cur = sampling.get_active_cycle_guard()
    fj_ms = float(
        raw_kwargs.get("selection_fast_jack_max_ms", sampling.DEFAULT_FAST_JACK_MAX_MS)
    )
    sampling.validate_fast_jack_max_ms(fj_ms)
    fg_pen = float(raw_kwargs.get("selection_fourgram_rep_penalty", 0.0))
    sampling.validate_fourgram_rep_penalty(fg_pen)
    stack.enter_context(
        sampling.fast_transition_guard_scope(
            fast_jack_penalty=float(raw_kwargs.get("selection_fast_jack_penalty", 0.0)),
            fast_jump_overlap_penalty=float(
                raw_kwargs.get("selection_fast_jump_overlap_penalty", 0.0)
            ),
            max_dt_sec=fj_ms / sampling.fourgram_guard.MS_PER_SEC,
        )
    )
    stack.enter_context(sampling.fourgram_rep_guard_scope(penalty=fg_pen))
    stack.enter_context(
        sampling.stream_jump_damping_scope(
            float(raw_kwargs.get("selection_stream_jump_damping", 0.0))
        )
    )
    stack.enter_context(
        sampling.trill_guard_scope(
            penalty=float(
                raw_kwargs.get(
                    "selection_trill_penalty", sampling.DEFAULT_TRILL_PENALTY
                )
            ),
            min_run=tg_cur.min_run,
            max_penalty=tg_cur.max_penalty,
        )
    )
    stack.enter_context(
        sampling.cycle_guard_scope(
            penalty=float(
                raw_kwargs.get(
                    "selection_cycle_penalty", sampling.DEFAULT_CYCLE_PENALTY
                )
            ),
            min_period=cg_cur.min_period,
            max_period=cg_cur.max_period,
            min_run=cg_cur.min_run,
            min_extra=cg_cur.min_extra,
            max_penalty=cg_cur.max_penalty,
        )
    )
    stack.enter_context(
        sampling.s2a_jump_logodds_scope(
            float(raw_kwargs.get("selection_kind_planner_jump_logodds_beta", 0.0))
        )
    )
    stack.enter_context(
        sampling.drum_repeat_guard_scope(
            enabled=bool(raw_kwargs.get("selection_drum_repeat_guard", False)),
            jack_bonus=float(raw_kwargs.get("selection_drum_repeat_jack_bonus", 0.0)),
        )
    )


def select_charts_round_robin(
    songs: collections.abc.Sequence[e2e_types.E2eSongGroup],
    *,
    max_charts: int,
) -> dict[str, list[int]]:
    """Select chart indices per song round-robin across packs up to ``max_charts``.

    Args:
        songs: Loaded General-ID song groups.
        max_charts: Maximum total charts to select (``0`` keeps all charts).

    Returns:
        Mapping from ``song_key`` to sorted list of selected chart indices.
    """
    if max_charts <= 0:
        return {song.song_key: list(range(len(song.charts))) for song in songs}
    by_pack: dict[str, collections.deque[tuple[str, int]]] = collections.defaultdict(
        collections.deque
    )
    for song in songs:
        pack = mining_scoring.assert_pack_allowed(
            song.song_key.split("/", 1)[0], context="song_pack"
        )
        for chart_idx in range(len(song.charts)):
            by_pack[pack].append((song.song_key, chart_idx))
    pack_order = sorted(by_pack)
    selected: dict[str, list[int]] = collections.defaultdict(list)
    total = 0
    while total < max_charts:
        progressed = False
        for pack in pack_order:
            queue = by_pack[pack]
            if not queue:
                continue
            song_key, chart_idx = queue.popleft()
            selected[song_key].append(chart_idx)
            total += 1
            progressed = True
            if total >= max_charts:
                break
        if not progressed:
            break
    return {k: sorted(v) for k, v in selected.items()}
