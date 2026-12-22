"""Automatic native-ext4 shadow mirror for WSL ``/mnt/*`` ``pre_submit.py`` runs.

When ``pre_submit.py`` is invoked from a Windows drive mount under WSL2
(``/mnt/<drive>/...``, 9P/v9fs), Python imports and pytest collection pay a
~5x filesystem overhead.  This module maintains a locked, isolated shadow
mirror under ``~/.cache/stepcovnet/ext4_mirror/<hash>/`` with a read-only
``.git/objects/info/alternates`` bridge so ``ruff``, ``pyright``, ``pytest``,
and ``nbmake`` execute purely on native Linux ext4 without ever modifying
``<source_root>/.git`` or any existing user checkout (such as ``~/StepCOVNet``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping

_ASSET_SYMLINK_DIRS: tuple[str, ...] = (
    "data",
    "models",
    "models_wsl",
    "experiments",
    "callbacks",
    "output",
    "trained_models",
    "training_data",
)
_STATE_FILENAME = ".ext4_mirror_state.json"
_SYNC_LIST_FILENAME = ".ext4_sync_list"
_STATE_SCHEMA_VERSION = 1


def _clean_git_env() -> dict[str, str]:
    """Return process env with ``GIT_*`` vars stripped so hooks never cross-write repos."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _run_git(
    repo: pathlib.Path, args: list[str], *, binary: bool = False
) -> subprocess.CompletedProcess[bytes] | subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=repo,
        env=_clean_git_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=not binary,
        check=False,
    )


def is_wsl_drvfs(path: pathlib.Path, *, platform: str | None = None) -> bool:
    """Return True when ``path`` lives on a WSL Windows drive mount (``/mnt/<drive>``)."""
    plat = sys.platform if platform is None else platform
    if plat != "linux":
        return False
    posix = path.resolve().as_posix()
    return (
        len(posix) >= 6
        and posix.startswith("/mnt/")
        and posix[5].isascii()
        and posix[5].isalpha()
        and (len(posix) == 6 or posix[6] == "/")
    )


def should_use_ext4_mirror(
    source_root: pathlib.Path,
    *,
    no_ext4_mirror: bool = False,
    has_disk_heavy_step: bool = True,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> bool:
    """Return True when ``pre_submit.py`` should run inside a native ext4 mirror."""
    e = os.environ if env is None else env
    return (
        is_wsl_drvfs(source_root, platform=platform)
        and not no_ext4_mirror
        and has_disk_heavy_step
        and e.get("STEPCOVNET_NO_EXT4_MIRROR") != "1"
        and e.get("STEPCOVNET_EXT4_MIRROR_ACTIVE") != "1"
    )


def default_mirror_root(
    source_root: pathlib.Path,
    *,
    cache_base: pathlib.Path | None = None,
) -> pathlib.Path:
    """Return deterministic native-ext4 mirror directory for ``source_root``."""
    base = (
        cache_base
        if cache_base is not None
        else pathlib.Path.home() / ".cache" / "stepcovnet" / "ext4_mirror"
    )
    digest = hashlib.sha256(str(source_root.resolve()).encode("utf-8")).hexdigest()[:12]
    return base / digest


def _parse_porcelain_z(raw: bytes) -> list[str]:
    """Parse ``git status --porcelain -z -uall`` into unique repo-relative paths."""
    tokens = raw.split(b"\0")
    paths: list[str] = []
    seen: set[str] = set()
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        idx += 1
        if len(tok) < 4:
            continue
        status = tok[:2].decode("utf-8", errors="replace")
        rel = tok[3:].decode("utf-8", errors="surrogateescape")
        if rel and rel not in seen:
            seen.add(rel)
            paths.append(rel)
        if (status[0] in ("R", "C") or status[1] in ("R", "C")) and idx < len(tokens):
            old_rel = tokens[idx].decode("utf-8", errors="surrogateescape")
            idx += 1
            if old_rel and old_rel not in seen:
                seen.add(old_rel)
                paths.append(old_rel)
    return paths


def _list_repo_files(source_root: pathlib.Path) -> list[str]:
    proc = _run_git(
        source_root,
        ["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        binary=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git ls-files failed in {source_root}: {proc.stderr!r}")
    assert isinstance(proc.stdout, bytes)
    return [
        entry.decode("utf-8", errors="surrogateescape")
        for entry in proc.stdout.split(b"\0")
        if entry
    ]


def _sync_git_metadata(source_root: pathlib.Path, mirror_root: pathlib.Path) -> bool:
    """Maintain an isolated ext4 ``.git`` sharing objects read-only via alternates."""
    git_dir_proc = _run_git(source_root, ["rev-parse", "--git-dir"])
    common_dir_proc = _run_git(source_root, ["rev-parse", "--git-common-dir"])
    if git_dir_proc.returncode != 0 or common_dir_proc.returncode != 0:
        return False
    assert isinstance(git_dir_proc.stdout, str) and isinstance(
        common_dir_proc.stdout, str
    )
    src_git_dir = (source_root / git_dir_proc.stdout.strip()).resolve()
    src_common_dir = (source_root / common_dir_proc.stdout.strip()).resolve()
    mirror_git = mirror_root / ".git"
    if not (mirror_git / "HEAD").is_file():
        init_proc = _run_git(mirror_root, ["init", "-q"])
        if init_proc.returncode != 0:
            return False

    alt_path = mirror_git / "objects" / "info" / "alternates"
    alt_path.parent.mkdir(parents=True, exist_ok=True)
    alt_line = f"{src_common_dir / 'objects'}\n"
    if not alt_path.is_file() or alt_path.read_text(encoding="utf-8") != alt_line:
        alt_path.write_text(alt_line, encoding="utf-8")

    src_head = src_git_dir / "HEAD"
    if src_head.is_file():
        shutil.copy2(src_head, mirror_git / "HEAD")
    src_packed = src_common_dir / "packed-refs"
    dst_packed = mirror_git / "packed-refs"
    if src_packed.is_file():
        shutil.copy2(src_packed, dst_packed)
    elif dst_packed.exists():
        dst_packed.unlink()
    src_refs = src_common_dir / "refs"
    dst_refs = mirror_git / "refs"
    if dst_refs.exists():
        shutil.rmtree(dst_refs)
    if src_refs.is_dir():
        shutil.copytree(src_refs, dst_refs)

    read_proc = _run_git(mirror_root, ["read-tree", "--reset", "HEAD"])
    return read_proc.returncode == 0


def _ensure_asset_symlinks(
    source_root: pathlib.Path, mirror_root: pathlib.Path
) -> None:
    for name in _ASSET_SYMLINK_DIRS:
        src_path = source_root / name
        dst_path = mirror_root / name
        if not src_path.exists():
            if dst_path.is_symlink():
                dst_path.unlink()
            continue
        if dst_path.is_symlink():
            if str(dst_path.readlink()) == str(src_path):
                continue
            dst_path.unlink()
        elif dst_path.exists():
            continue
        dst_path.symlink_to(src_path)


def _sync_local_agent_evals(
    source_root: pathlib.Path, mirror_root: pathlib.Path
) -> None:
    """Mirror small gitignored local agent eval JSONs so brain/eval tests pass."""
    patterns = (
        ".agents/rules/evals/*.json",
        ".agents/skills/*/evals/*.json",
    )
    src_rel: set[str] = set()
    for pat in patterns:
        for path in source_root.glob(pat):
            if path.is_file():
                rel = path.relative_to(source_root).as_posix()
                src_rel.add(rel)
                dst = mirror_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if (
                    not dst.is_file()
                    or dst.stat().st_mtime_ns != path.stat().st_mtime_ns
                    or dst.stat().st_size != path.stat().st_size
                ):
                    shutil.copy2(path, dst)
    for pat in patterns:
        for dst in mirror_root.glob(pat):
            if dst.is_file():
                rel = dst.relative_to(mirror_root).as_posix()
                if rel not in src_rel:
                    dst.unlink()


def _copy_or_remove_relpath(
    source_root: pathlib.Path, mirror_root: pathlib.Path, rel: str
) -> None:
    src = source_root / rel
    dst = mirror_root / rel
    if src.is_symlink():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        dst.symlink_to(src.readlink())
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        shutil.copy2(src, dst)
    elif not src.exists():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)


def _cold_sync_files(
    source_root: pathlib.Path, mirror_root: pathlib.Path, rel_paths: list[str]
) -> None:
    rsync_bin = shutil.which("rsync")
    if rsync_bin is not None:
        list_file = mirror_root / _SYNC_LIST_FILENAME
        try:
            list_file.write_bytes(
                b"\0".join(
                    p.encode("utf-8", errors="surrogateescape") for p in rel_paths
                )
                + (b"\0" if rel_paths else b"")
            )
            res = subprocess.run(
                [
                    rsync_bin,
                    "-a",
                    "--from0",
                    f"--files-from={list_file}",
                    "--delete-missing-args",
                    f"{source_root}/",
                    f"{mirror_root}/",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                return
        finally:
            list_file.unlink(missing_ok=True)
    for rel in rel_paths:
        _copy_or_remove_relpath(source_root, mirror_root, rel)


def _load_state(state_path: pathlib.Path) -> dict[str, object]:
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@contextlib.contextmanager
def synced_ext4_mirror(
    source_root: pathlib.Path,
    *,
    cache_base: pathlib.Path | None = None,
) -> Iterator[tuple[pathlib.Path, str, int, float]]:
    """Sync ``source_root`` into a locked ext4 mirror and yield ``(mirror, mode, n, sec)``.

    Falls back to yielding ``(source_root, "disabled", 0, 0.0)`` on Windows or
    when ``source_root`` is not a valid git repository.
    """
    src_resolved = source_root.resolve()
    if sys.platform == "win32":
        yield src_resolved, "disabled", 0, 0.0
        return

    import fcntl  # noqa: PLC0415

    head_proc = _run_git(src_resolved, ["rev-parse", "HEAD"])
    if head_proc.returncode != 0:
        yield src_resolved, "disabled", 0, 0.0
        return
    assert isinstance(head_proc.stdout, str)
    cur_head = head_proc.stdout.strip()

    mirror_root = default_mirror_root(src_resolved, cache_base=cache_base)
    mirror_root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = mirror_root.parent / f"{mirror_root.name}.lock"

    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            t0 = time.monotonic()
            mirror_root.mkdir(parents=True, exist_ok=True)
            state_path = mirror_root / _STATE_FILENAME
            state = _load_state(state_path)

            porcelain_proc = _run_git(
                src_resolved, ["status", "--porcelain", "-z", "-uall"], binary=True
            )
            if porcelain_proc.returncode != 0 or not isinstance(
                porcelain_proc.stdout, bytes
            ):
                yield src_resolved, "disabled", 0, 0.0
                return
            cur_dirty = _parse_porcelain_z(porcelain_proc.stdout)

            prev_head = str(state.get("head", ""))
            can_warm = (
                state.get("schema_version") == _STATE_SCHEMA_VERSION
                and state.get("source_root") == str(src_resolved)
                and bool(prev_head)
                and (mirror_root / ".git" / "HEAD").is_file()
            )
            if can_warm and prev_head != cur_head:
                valid_prev = _run_git(
                    src_resolved, ["cat-file", "-e", f"{prev_head}^{{commit}}"]
                )
                if valid_prev.returncode != 0:
                    can_warm = False

            delta: set[str] = set()
            if can_warm:
                delta.update(cur_dirty)
                prev_dirty = state.get("dirty_paths")
                if isinstance(prev_dirty, list):
                    delta.update(str(p) for p in prev_dirty if isinstance(p, str))
                if prev_head != cur_head:
                    diff_proc = _run_git(
                        src_resolved,
                        [
                            "diff",
                            "--name-only",
                            "--no-renames",
                            "-z",
                            prev_head,
                            cur_head,
                        ],
                        binary=True,
                    )
                    if diff_proc.returncode == 0 and isinstance(
                        diff_proc.stdout, bytes
                    ):
                        delta.update(
                            entry.decode("utf-8", errors="surrogateescape")
                            for entry in diff_proc.stdout.split(b"\0")
                            if entry
                        )
                    else:
                        can_warm = False

            if can_warm:
                for rel in sorted(delta):
                    _copy_or_remove_relpath(src_resolved, mirror_root, rel)
                mode = "warm"
                n_synced = len(delta)
            else:
                # Fresh cold mirror: wipe stale working files (preserve .git caches).
                for child in list(mirror_root.iterdir()):
                    if child.name in (".git", ".pytest_cache", ".ruff_cache"):
                        continue
                    if child.is_symlink() or child.is_file():
                        child.unlink()
                    elif child.is_dir():
                        shutil.rmtree(child)
                all_files = _list_repo_files(src_resolved)
                _cold_sync_files(src_resolved, mirror_root, all_files)
                mode = "cold"
                n_synced = len(all_files)

            if not _sync_git_metadata(src_resolved, mirror_root):
                yield src_resolved, "disabled", 0, 0.0
                return
            _ensure_asset_symlinks(src_resolved, mirror_root)
            _sync_local_agent_evals(src_resolved, mirror_root)

            state_path.write_text(
                json.dumps(
                    {
                        "schema_version": _STATE_SCHEMA_VERSION,
                        "source_root": str(src_resolved),
                        "head": cur_head,
                        "dirty_paths": sorted(set(cur_dirty)),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            elapsed = time.monotonic() - t0
            yield mirror_root, mode, n_synced, elapsed
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
