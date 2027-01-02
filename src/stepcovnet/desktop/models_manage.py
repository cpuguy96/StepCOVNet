"""Local model checkpoint import, symlink-safe removal, and cache cleanup."""

from __future__ import annotations

import collections.abc
import contextlib
import os
import pathlib
import shutil
import uuid

from stepcovnet.core import pretrained
from stepcovnet.desktop import models_storage
from stepcovnet.generator import preset_loading


def import_local_models_folder(
    folder_path: str | pathlib.Path,
    *,
    app_root: str | pathlib.Path | None = None,
) -> list[str]:
    """Copy and validate local ``.pt`` checkpoints into ``<app_root>/models/``.

    Matches files first by SHA-256 digest against known presets, then by unique
    checkpoint basename, copying matched files into their manifest locations and
    placing unmatched ``.pt`` files under ``models/imported/``.

    Args:
        folder_path: Source folder containing ``.pt`` model checkpoints.
        app_root: Optional portable or repo root override.

    Returns:
        List of destination relative paths imported.

    Raises:
        FileNotFoundError: If ``folder_path`` does not exist or is not a folder.
    """
    src_dir = pathlib.Path(folder_path)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Models folder not found: {src_dir}")
    root = models_storage.resolve_app_root(app_root)
    sha_map, name_map = models_storage.collect_known_manifest_targets(app_root=root)
    imported: list[str] = []

    for candidate in sorted(src_dir.rglob("*.pt")):
        if not candidate.is_file():
            continue
        digest = preset_loading.compute_file_sha256(candidate)
        rel_target: str | None = sha_map.get(digest)
        if rel_target is None:
            matches = name_map.get(candidate.name, [])
            rel_target = matches[0] if len(matches) == 1 else None
        if rel_target is None:
            rel_target = f"models/imported/{candidate.name}"
        pure = pathlib.PurePosixPath(rel_target)
        if pure.is_absolute() or ".." in pure.parts:
            continue
        dest = (root / pure.as_posix()).resolve()
        try:
            dest.relative_to(root)
        except ValueError:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if candidate.resolve() != dest:
            tmp_dest = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.part")
            try:
                shutil.copy2(candidate, tmp_dest)
                tmp_dest.replace(dest)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_dest.unlink(missing_ok=True)
                raise
        imported.append(pure.as_posix())
    return imported


def delete_dir_tree_no_follow(
    target_dir: pathlib.Path,
    *,
    remove_root: bool,
) -> tuple[int, int]:
    """Delete files inside ``target_dir`` without following symlinked directories.

    If ``target_dir`` itself is a symlink or does not exist, nothing is deleted
    so user-symlinked shared caches (e.g. ``~/.cache/huggingface``) are never
    traversed or wiped.

    Args:
        target_dir: Local directory path to empty or remove.
        remove_root: Whether to remove ``target_dir`` itself after emptying.

    Returns:
        Tuple of ``(removed_files, freed_bytes)``.
    """
    if models_storage.is_reparse_or_symlink(target_dir) or not target_dir.is_dir():
        return 0, 0
    removed = 0
    freed = 0
    dirs_to_rmdir: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(
        target_dir, topdown=True, followlinks=False
    ):
        cur = pathlib.Path(dirpath)
        real_subdirs: list[str] = []
        for dname in dirnames:
            sub = cur / dname
            if models_storage.is_reparse_or_symlink(sub):
                # Never descend into symlinks or Windows NTFS junctions; remove only the link.
                try:
                    sub.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    try:
                        sub.rmdir()
                        removed += 1
                    except OSError:
                        pass
            else:
                real_subdirs.append(dname)
                dirs_to_rmdir.append(sub)
        dirnames[:] = real_subdirs
        for fname in filenames:
            fp = cur / fname
            try:
                size = (
                    int(fp.stat().st_size)
                    if not models_storage.is_reparse_or_symlink(fp)
                    else 0
                )
            except OSError:
                size = 0
            try:
                fp.unlink(missing_ok=True)
                removed += 1
                freed += size
            except OSError:
                pass
    for sub_dir in reversed(dirs_to_rmdir):
        with contextlib.suppress(OSError):
            sub_dir.rmdir()
    if remove_root:
        with contextlib.suppress(OSError):
            target_dir.rmdir()
    return removed, freed


def remove_installed_model_files(
    target: str,
    *,
    app_root: str | pathlib.Path | None = None,
    before_delete: collections.abc.Callable[[], None] | None = None,
) -> tuple[int, int]:
    """Remove downloaded preset checkpoints or all installed model weights from disk.

    Validates ``target``, invokes ``before_delete`` (e.g., to unload cached
    PyTorch models and auxiliary audio encoders), and removes files without
    following symlinked model or cache directories.

    Args:
        target: ``"fast"``, ``"champion"``, ``"encoders"``, or ``"all"``.
        app_root: Optional portable or repository root override.
        before_delete: Optional callback run after target validation and before
            unlinking files.

    Returns:
        Tuple of ``(removed_files, freed_bytes)``.

    Raises:
        ValueError: If ``target`` is not ``"fast"``, ``"champion"``,
            ``"encoders"``, or ``"all"``.
    """
    clean_target = str(target or "").strip().lower()
    if clean_target not in {"fast", "champion", "encoders", "all"}:
        raise ValueError(f"Unsupported model removal target: {target!r}")

    if before_delete is not None:
        before_delete()

    root = models_storage.resolve_app_root(app_root)
    raw_models_root = root / "models"
    removed = 0
    freed = 0

    def _unlink_file(path: pathlib.Path) -> None:
        nonlocal removed, freed
        try:
            size = int(path.stat().st_size) if not path.is_symlink() else 0
        except OSError:
            size = 0
        try:
            path.unlink(missing_ok=True)
            removed += 1
            freed += size
        except OSError:
            pass

    if clean_target in {"fast", "champion"}:
        if models_storage.is_reparse_or_symlink(raw_models_root):
            return 0, 0
        models_root = raw_models_root.resolve()
        own_files = models_storage.preset_resolved_paths(clean_target, app_root=root)
        protected: set[pathlib.Path] = set()
        for other in ("fast", "champion"):
            if other == clean_target:
                continue
            other_ready, *_ = models_storage.preset_file_stats(other, app_root=root)
            if other_ready:
                protected.update(
                    models_storage.preset_resolved_paths(other, app_root=root)
                )
        for fp in own_files:
            if fp in protected:
                continue
            _unlink_file(fp)
        models_storage.prune_empty_dirs(models_root)
        return removed, freed

    if clean_target == "encoders":
        cache_dir = pretrained.get_default_cache_dir()
        for subdir_name in ("hf_cache", "torch_cache"):
            r_sub, f_sub = delete_dir_tree_no_follow(
                cache_dir / subdir_name, remove_root=True
            )
            removed += r_sub
            freed += f_sub
        return removed, freed

    # target == "all": remove checkpoints under <app_root>/models plus
    # fallback checkpoints and audio encoder weights under cache_dir without
    # following symlinked directories.
    r_mod, f_mod = delete_dir_tree_no_follow(raw_models_root, remove_root=False)
    removed += r_mod
    freed += f_mod

    cache_dir = pretrained.get_default_cache_dir()
    for subdir_name in ("models", "hf_cache", "torch_cache"):
        r_sub, f_sub = delete_dir_tree_no_follow(
            cache_dir / subdir_name, remove_root=True
        )
        removed += r_sub
        freed += f_sub
    return removed, freed


def clear_desktop_cache(*, cache_dir: pathlib.Path | None = None) -> int:
    """Clear temporary song feature, cover, preview, and installer wheel caches.

    Preserves downloaded model checkpoints and audio encoder weights
    (``hf_cache``, ``torch_cache``) and never follows symlinked directories.

    Args:
        cache_dir: Optional cache root override (defaults to
            :func:`pretrained.get_default_cache_dir`).

    Returns:
        Total number of removed cache files.
    """
    removed = int(pretrained.clear_mert_cache())
    target_cache = (
        pathlib.Path(cache_dir).resolve()
        if cache_dir is not None
        else pretrained.get_default_cache_dir()
    )
    for subdir_name in (
        "desktop_covers",
        "previews",
        "uv_cache",
    ):
        r_sub, _ = delete_dir_tree_no_follow(
            target_cache / subdir_name, remove_root=True
        )
        removed += r_sub
    return removed


__all__ = [
    "clear_desktop_cache",
    "delete_dir_tree_no_follow",
    "import_local_models_folder",
    "remove_installed_model_files",
]
