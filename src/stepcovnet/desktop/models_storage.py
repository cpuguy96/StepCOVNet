"""Filesystem footprint, preset checkpoint inventory, and manifest path helpers."""

from __future__ import annotations

import collections.abc
import contextlib
import os
import pathlib

from stepcovnet.core import preset_validators, pretrained
from stepcovnet.generator import presets


def resolve_app_root(app_root: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolve the active StepCOVNet root directory for portable or repo runs.

    Args:
        app_root: Optional explicit root path override.

    Returns:
        Resolved directory path.
    """
    if app_root is not None and str(app_root).strip():
        return pathlib.Path(app_root).resolve()
    env_root = os.environ.get(presets.APP_ROOT_ENV_VAR, "").strip()
    if env_root:
        return pathlib.Path(env_root).resolve()
    return presets.repo_root()


def directory_size_bytes(path: pathlib.Path) -> int:
    """Return total byte size of regular files under ``path`` safely.

    Resolves ``path`` first so symlinked directories (e.g., WSL ext4 workspaces)
    are traversed accurately without following nested file symlinks.

    Args:
        path: Directory path to measure.

    Returns:
        Total file size in bytes (``0`` if directory does not exist).
    """
    try:
        resolved = path.resolve()
        if not resolved.is_dir():
            return 0
    except (OSError, RuntimeError):
        return 0
    total = 0
    try:
        for item in resolved.rglob("*"):
            try:
                if item.is_file() and not item.is_symlink():
                    total += int(item.stat().st_size)
            except OSError:
                continue
    except OSError:
        return total
    return total


def _safe_is_dir(path: pathlib.Path) -> bool:
    """Return ``True`` if ``path`` is a directory, or ``False`` on ``OSError``."""
    try:
        return path.is_dir()
    except OSError:
        return False


def is_reparse_or_symlink(path: pathlib.Path) -> bool:
    """Return ``True`` for POSIX/Windows symlinks, junctions, or unreadable links."""
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        return bool(callable(is_junction) and is_junction())
    except OSError:
        return True


def directory_size_no_follow(path: pathlib.Path) -> int:
    """Return total regular-file bytes inside ``path`` without following links/junctions."""
    if is_reparse_or_symlink(path) or not _safe_is_dir(path):
        return 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
        cur = pathlib.Path(dirpath)
        dirnames[:] = [d for d in dirnames if not is_reparse_or_symlink(cur / d)]
        for fname in filenames:
            fp = cur / fname
            if is_reparse_or_symlink(fp):
                continue
            try:
                total += int(fp.stat().st_size)
            except OSError:
                continue
    return total


def preset_resolved_paths(
    preset_name: str,
    *,
    app_root: pathlib.Path,
) -> list[pathlib.Path]:
    """Return unique existing checkpoint paths for ``preset_name`` inside ``<app_root>/models``.

    Returns un-resolved local paths inside ``<app_root>/models`` (rejecting
    symlinked parent directories) so deleting a symlinked checkpoint unlinks
    only the symlink itself rather than its target.

    Args:
        preset_name: Generation preset name (e.g. ``"fast"`` or ``"champion"``).
        app_root: Portable or repository root directory.

    Returns:
        List of local file/symlink paths strictly inside ``<app_root>/models``.
    """
    try:
        loaded = presets.load_preset(preset_name, app_root=app_root)
    except (FileNotFoundError, ValueError, OSError):
        return []
    raw_models_root = app_root / "models"
    if is_reparse_or_symlink(raw_models_root) or not _safe_is_dir(raw_models_root):
        return []
    try:
        models_root = raw_models_root.resolve()
    except (OSError, RuntimeError):
        return []
    rels: list[str] = [
        spec.path for spec in (*loaded.stage1.models, *loaded.stage2.models)
    ]
    if loaded.stage1.combiner_path:
        rels.append(loaded.stage1.combiner_path)
    if loaded.stage2.meta_stacker_path:
        rels.append(loaded.stage2.meta_stacker_path)
    kp_paths, _ = preset_validators.resolve_kind_planner_spec(
        loaded.stage2.decoding.get("selection_kind_planner_path"),
        loaded.stage2.decoding.get("selection_kind_planner_paths"),
        loaded.stage2.decoding.get("selection_kind_planner_weights"),
    )
    rels.extend(kp_paths)
    lv_path = loaded.stage2.decoding.get("selection_learned_verifier_path")
    if lv_path:
        rels.append(str(lv_path))
    local_files: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for rel in dict.fromkeys(rels):
        pure = pathlib.PurePosixPath(rel.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts:
            continue
        raw_cand = app_root / pure.as_posix()
        # Reject any symlinked/junctioned intermediate directory between models/ and the file.
        has_symlink_parent = False
        cur = raw_cand.parent
        while cur != raw_models_root and cur != cur.parent:
            if is_reparse_or_symlink(cur):
                has_symlink_parent = True
                break
            cur = cur.parent
        if has_symlink_parent:
            continue
        try:
            parent_resolved = raw_cand.parent.resolve()
            parent_resolved.relative_to(models_root)
            local_path = parent_resolved / raw_cand.name
            is_junc = getattr(local_path, "is_junction", None)
            is_target = (
                local_path.is_symlink()
                or bool(callable(is_junc) and is_junc())
                or local_path.is_file()
            )
        except (OSError, RuntimeError, ValueError):
            continue
        if is_target and local_path not in seen:
            seen.add(local_path)
            local_files.append(local_path)
    return local_files


def prune_empty_dirs(root: pathlib.Path) -> None:
    """Remove empty subdirectories beneath ``root`` bottom-up without removing ``root``."""
    if is_reparse_or_symlink(root) or not _safe_is_dir(root):
        return
    dirs: list[pathlib.Path] = []
    for dirpath, dirnames, _filenames in os.walk(root, topdown=True, followlinks=False):
        cur = pathlib.Path(dirpath)
        kept: list[str] = []
        for d in dirnames:
            sub = cur / d
            if not is_reparse_or_symlink(sub):
                kept.append(d)
                dirs.append(sub)
        dirnames[:] = kept
    for d in reversed(dirs):
        with contextlib.suppress(OSError):
            d.rmdir()


def preset_file_stats(
    preset_name: str,
    *,
    app_root: pathlib.Path,
) -> tuple[bool, int, int, int, str, str, bool, list[tuple[pathlib.Path, int]]]:
    """Return readiness, counts, byte size, metadata, SHA flag, and resolved files."""
    try:
        loaded = presets.load_preset(preset_name, app_root=app_root)
    except (FileNotFoundError, ValueError, OSError):
        return (False, 0, 0, 0, "", "", False, [])
    paths: list[str] = [
        spec.path for spec in (*loaded.stage1.models, *loaded.stage2.models)
    ]
    if loaded.stage1.combiner_path:
        paths.append(loaded.stage1.combiner_path)
    if loaded.stage2.meta_stacker_path:
        paths.append(loaded.stage2.meta_stacker_path)
    kp_paths, _ = preset_validators.resolve_kind_planner_spec(
        loaded.stage2.decoding.get("selection_kind_planner_path"),
        loaded.stage2.decoding.get("selection_kind_planner_paths"),
        loaded.stage2.decoding.get("selection_kind_planner_weights"),
    )
    paths.extend(kp_paths)
    lv_path = loaded.stage2.decoding.get("selection_learned_verifier_path")
    if lv_path:
        paths.append(str(lv_path))
    unique_rels = list(dict.fromkeys(paths))
    ready_count = 0
    total_bytes = 0
    resolved_files: list[tuple[pathlib.Path, int]] = []
    for rel in unique_rels:
        try:
            resolved = presets.resolve_checkpoint_path(rel, base_dir=app_root)
            resolved_path = resolved.resolve()
            size_bytes = int(resolved_path.stat().st_size)
            total_bytes += size_bytes
            ready_count += 1
            resolved_files.append((resolved_path, size_bytes))
        except (FileNotFoundError, OSError):
            continue
    ready = bool(unique_rels) and ready_count == len(unique_rels)
    sha_present = any(
        bool(spec.sha256) for spec in (*loaded.stage1.models, *loaded.stage2.models)
    )
    return (
        ready,
        ready_count,
        len(unique_rels),
        total_bytes,
        loaded.version,
        loaded.description,
        sha_present,
        resolved_files,
    )


def installed_generation_models_breakdown(
    *,
    app_root: pathlib.Path,
    default_files: list[pathlib.Path],
    cache_dir: pathlib.Path,
    resolved_preset_files: collections.abc.Iterable[tuple[pathlib.Path, int]] = (),
) -> tuple[int, int, int]:
    """Return ``(presets_bytes, external_presets_bytes, encoders_bytes)`` on disk."""
    seen: set[pathlib.Path] = set()
    presets_total = 0

    def _add_file(file_path: pathlib.Path) -> None:
        nonlocal presets_total
        if is_reparse_or_symlink(file_path):
            return
        try:
            resolved = file_path.resolve()
            if resolved in seen or not resolved.is_file():
                return
            seen.add(resolved)
            presets_total += int(resolved.stat().st_size)
        except (OSError, RuntimeError):
            return

    for key in presets.list_presets(app_root=app_root):
        for local_path in preset_resolved_paths(key, app_root=app_root):
            _add_file(local_path)

    raw_models_root = app_root / "models"
    local_models_root: pathlib.Path | None = None
    if not is_reparse_or_symlink(raw_models_root):
        if _safe_is_dir(raw_models_root):
            with contextlib.suppress(OSError, RuntimeError):
                local_models_root = raw_models_root.resolve()
        for extra_dir in (
            raw_models_root / "release",
            raw_models_root / "imported",
        ):
            if is_reparse_or_symlink(extra_dir) or not _safe_is_dir(extra_dir):
                continue
            for dirpath, dirnames, filenames in os.walk(
                extra_dir, topdown=True, followlinks=False
            ):
                cur = pathlib.Path(dirpath)
                dirnames[:] = [
                    d for d in dirnames if not is_reparse_or_symlink(cur / d)
                ]
                for fname in filenames:
                    if not fname.endswith(".pt"):
                        continue
                    _add_file(cur / fname)

    for df in default_files:
        if not is_reparse_or_symlink(df.parent):
            _add_file(df)

    external_presets_total = 0
    for resolved_path, size_bytes in resolved_preset_files:
        if resolved_path in seen:
            continue
        seen.add(resolved_path)
        if local_models_root is not None and resolved_path.is_relative_to(
            local_models_root
        ):
            presets_total += size_bytes
        else:
            external_presets_total += size_bytes

    encoders_total = sum(
        directory_size_no_follow(aux_model_dir)
        for aux_model_dir in (cache_dir / "hf_cache", cache_dir / "torch_cache")
    )
    return presets_total, external_presets_total, encoders_total


def installed_generation_models_bytes(
    *,
    app_root: pathlib.Path,
    default_files: list[pathlib.Path],
    cache_dir: pathlib.Path,
) -> int:
    """Return deduplicated disk bytes used by installed model and audio encoder weights."""
    presets_bytes, _external_presets_bytes, encoders_bytes = (
        installed_generation_models_breakdown(
            app_root=app_root,
            default_files=default_files,
            cache_dir=cache_dir,
        )
    )
    return presets_bytes + encoders_bytes


def feature_cache_bytes(cache_dir: pathlib.Path) -> int:
    """Return total bytes in clearable temporary caches (excluding model weights)."""
    total = 0
    mert_dir = pretrained.get_default_mert_cache_dir()
    seen_dirs: set[pathlib.Path] = set()
    for cand in (
        mert_dir,
        cache_dir / "desktop_covers",
        cache_dir / "previews",
        cache_dir / "uv_cache",
    ):
        if cand is None or is_reparse_or_symlink(cand):
            continue
        try:
            resolved = cand.resolve()
            if resolved in seen_dirs or not resolved.is_dir():
                continue
        except (OSError, RuntimeError):
            continue
        seen_dirs.add(resolved)
        total += directory_size_no_follow(cand)
    return total


def collect_known_manifest_targets(
    *,
    app_root: pathlib.Path | None = None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Build SHA-256 and basename lookup maps from known generation presets.

    Args:
        app_root: Optional app root for resolving bundled + overlay presets.

    Returns:
        Tuple of ``(sha_to_rel_path, basename_to_rel_paths)``.
    """
    sha_map: dict[str, str] = {}
    name_map: dict[str, list[str]] = {}
    for preset_name in presets.list_presets(app_root=app_root):
        try:
            loaded = presets.load_preset(preset_name, app_root=app_root)
        except (FileNotFoundError, ValueError, OSError):
            continue
        entries: list[tuple[str, str]] = [
            (spec.path, spec.sha256)
            for spec in (*loaded.stage1.models, *loaded.stage2.models)
        ]
        if loaded.stage1.combiner_path:
            entries.append((loaded.stage1.combiner_path, loaded.stage1.combiner_sha256))
        if loaded.stage2.meta_stacker_path:
            entries.append(
                (loaded.stage2.meta_stacker_path, loaded.stage2.meta_stacker_sha256)
            )
        kp_multi = loaded.stage2.decoding.get("selection_kind_planner_paths")
        if kp_multi:
            shas = loaded.stage2.kind_planner_sha256s
            for idx, kp_item in enumerate(kp_multi):
                entries.append((str(kp_item), shas[idx] if shas is not None else ""))
        elif kp_path := loaded.stage2.decoding.get("selection_kind_planner_path"):
            entries.append((str(kp_path), loaded.stage2.kind_planner_sha256))
        lv_path = loaded.stage2.decoding.get("selection_learned_verifier_path")
        if lv_path:
            entries.append((str(lv_path), loaded.stage2.learned_verifier_sha256))
        for rel, sha in entries:
            clean_rel = pathlib.PurePosixPath(rel.replace("\\", "/")).as_posix()
            if sha:
                sha_map[sha.lower()] = clean_rel
            base = pathlib.PurePosixPath(clean_rel).name
            bucket = name_map.setdefault(base, [])
            if clean_rel not in bucket:
                bucket.append(clean_rel)
    return sha_map, name_map


__all__ = [
    "collect_known_manifest_targets",
    "directory_size_bytes",
    "directory_size_no_follow",
    "feature_cache_bytes",
    "installed_generation_models_breakdown",
    "installed_generation_models_bytes",
    "is_reparse_or_symlink",
    "preset_file_stats",
    "preset_resolved_paths",
    "prune_empty_dirs",
    "resolve_app_root",
]
