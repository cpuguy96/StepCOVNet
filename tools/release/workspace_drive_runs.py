"""Append-only upload of local Colab runs plus shared lock and path guards.

Provides local root containment checks, cross-platform non-blocking advisory
file locking, and resumable upload of local-only ``experiments/colab/`` run
directories via ``rclone copy``.
"""

from __future__ import annotations

import collections.abc
import contextlib
import importlib
import json
import pathlib
import subprocess
import typing

from tools.release import workspace_drive_timer

DEFAULT_RUNS_REMOTE = "gdrive:StepCOVNet/runs"
RUNS_REMOTE_ENV_VAR = "STEPCOVNET_RUNS_REMOTE"

RUN_COPY_EXCLUDES: tuple[str, ...] = (
    "*.tmp*",
    "*.partial",
    "*.lock",
    "*.lck",
    "*.swp",
    ".DS_Store",
    ".git/**",
    "data/**",
    "output/**",
)


def assert_safe_local_root(
    target: pathlib.Path,
    *,
    repo_root: pathlib.Path | None = None,
    allow_external_colab_symlink: bool = False,
) -> None:
    """Reject symlinked roots escaping the repo or targeting excluded folders.

    Args:
        target: Candidate local directory root.
        repo_root: Optional enclosing repository root for containment checks.
        allow_external_colab_symlink: When ``True``, allow ``experiments/colab``
            itself to be a symlink to a sibling ``.../experiments/colab`` mirror
            while still blocking ``output/``, ``data/``, or ``.git/`` targets.

    Raises:
        ValueError: If ``target`` or an ancestor violates symlink/containment rules.
    """
    if repo_root is not None:
        resolved_repo = repo_root.resolve()
        forbidden = tuple(
            (resolved_repo / name).resolve() for name in ("output", "data", ".git")
        )
        resolved_target = target.resolve()
        if any(
            resolved_target == bad or resolved_target.is_relative_to(bad)
            for bad in forbidden
        ):
            raise ValueError(
                f"Refusing to sync forbidden path target: {target} -> {resolved_target}"
            )
        if allow_external_colab_symlink and target.is_symlink():
            if resolved_target.name != "colab":
                raise ValueError(
                    f"Refusing symlinked experiments/colab pointing to unexpected "
                    f"directory: {resolved_target}"
                )
            return
        if not resolved_target.is_relative_to(resolved_repo):
            raise ValueError(
                f"Refusing to sync path outside repo root: "
                f"{target} -> {resolved_target}"
            )
        cur = target
        while cur != repo_root and cur != cur.parent:
            if cur.is_symlink():
                raise ValueError(
                    f"Refusing to sync symlinked directory inside repo: {cur}"
                )
            cur = cur.parent
    elif target.is_symlink():
        raise ValueError(f"Refusing to sync symlinked directory: {target}")


@contextlib.contextmanager
def try_file_lock(
    lock_path: pathlib.Path,
    *,
    import_module_fn: collections.abc.Callable[[str], object] | None = None,
) -> collections.abc.Iterator[bool]:
    """Acquire a non-blocking advisory lock; yield ``False`` if already held.

    Args:
        lock_path: Path to the lockfile on local disk.
        import_module_fn: Optional module loader override (defaults to
            ``importlib.import_module``).

    Yields:
        bool: ``True`` if this process acquired the exclusive lock, else ``False``.
    """
    loader = (
        import_module_fn if import_module_fn is not None else importlib.import_module
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        try:
            fcntl: typing.Any = loader("fcntl")
        except ImportError:
            msvcrt: typing.Any = loader("msvcrt")
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                yield False
                return
            try:
                yield True
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def load_in_progress_runs(state_path: pathlib.Path) -> set[str]:
    """Read interrupted run directory names recorded in ``state_path``.

    Args:
        state_path: Path to ``push_runs_in_progress.json``.

    Returns:
        Set of run directory names to resume, or an empty set when missing,
        unreadable, or malformed.
    """
    if not state_path.is_file():
        return set()
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if not isinstance(raw, list):
        return set()
    return {str(item) for item in raw if isinstance(item, str)}


def list_missing_local_runs(
    *,
    repo_root: pathlib.Path,
    runs_remote: str,
    rclone_bin: str,
    in_progress: collections.abc.Collection[str] = (),
    subprocess_run: collections.abc.Callable[..., subprocess.CompletedProcess[str]]
    | None = None,
) -> list[pathlib.Path]:
    """Return non-empty local ``experiments/colab/<run>`` dirs absent or incomplete.

    Args:
        repo_root: Repository root directory.
        runs_remote: Validated remote runs directory.
        rclone_bin: Resolved ``rclone`` binary path.
        in_progress: Run names whose previous upload was interrupted and should resume.
        subprocess_run: Optional ``subprocess.run`` override (defaults to
            ``subprocess.run``).

    Returns:
        Sorted list of non-symlink local run directories containing at least
        one regular non-symlink file that need uploading.

    Raises:
        ValueError: If ``runs_remote`` or ``experiments/colab`` fails validation.
        RuntimeError: If listing ``runs_remote`` fails.
    """
    run_fn = subprocess_run if subprocess_run is not None else subprocess.run
    clean_remote = workspace_drive_timer.validate_remote_path(
        runs_remote, field_name="runs_remote"
    )
    local_root = repo_root / "experiments" / "colab"
    if not local_root.is_dir():
        return []
    assert_safe_local_root(
        local_root, repo_root=repo_root, allow_external_colab_symlink=True
    )
    proc = run_fn(
        [rclone_bin, "lsf", "--dirs-only", clean_remote],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to list remote runs at {clean_remote}: {proc.stderr.strip()}"
        )
    remote_names = {
        line.strip().rstrip("/") for line in proc.stdout.splitlines() if line.strip()
    }
    resume_set = set(in_progress)
    missing: list[pathlib.Path] = []
    for cand in sorted(local_root.iterdir()):
        if cand.is_symlink() or not cand.is_dir():
            continue
        if cand.name in remote_names and cand.name not in resume_set:
            continue
        if any(p.is_file() and not p.is_symlink() for p in cand.rglob("*")):
            missing.append(cand)
    return missing


def push_missing_local_runs(
    *,
    repo_root: pathlib.Path,
    runs_remote: str = DEFAULT_RUNS_REMOTE,
    rclone_bin: str,
    state_dir: pathlib.Path | None = None,
    home_dir: pathlib.Path | None = None,
    dry_run: bool = False,
    subprocess_run: collections.abc.Callable[..., subprocess.CompletedProcess[str]]
    | None = None,
    import_module_fn: collections.abc.Callable[[str], object] | None = None,
) -> int:
    """Append-only upload of local-only ``experiments/colab/`` runs to Drive.

    Args:
        repo_root: Repository root directory.
        runs_remote: Validated destination Drive runs directory.
        rclone_bin: Resolved ``rclone`` binary path.
        state_dir: Optional state directory override for lock and resume tracking.
        home_dir: Optional home directory override.
        dry_run: Pass ``--dry-run`` without uploading or creating local state.
        subprocess_run: Optional ``subprocess.run`` override (defaults to
            ``subprocess.run``).
        import_module_fn: Optional module loader override for file locking.

    Returns:
        ``0`` on success, or the first non-zero ``rclone`` exit code.

    Raises:
        ValueError: If ``runs_remote`` or ``experiments/colab`` fails validation.
        RuntimeError: If listing ``runs_remote`` fails.
    """
    clean_remote = workspace_drive_timer.validate_remote_path(
        runs_remote, field_name="runs_remote"
    )
    resolved_state = (
        state_dir
        if state_dir is not None
        else workspace_drive_timer.default_state_dir(
            repo_root=repo_root, remote_base=clean_remote, home_dir=home_dir
        )
    )
    progress_path = resolved_state / "push_runs_in_progress.json"
    if dry_run:
        return _execute_push_runs(
            repo_root=repo_root,
            clean_remote=clean_remote,
            rclone_bin=rclone_bin,
            progress_path=progress_path,
            dry_run=True,
            subprocess_run=subprocess_run,
        )
    with try_file_lock(
        resolved_state / "push_runs.lock",
        import_module_fn=import_module_fn,
    ) as acquired:
        if not acquired:
            print("[workspace_drive_sync] Another run upload is active; skipping.")
            return 0
        return _execute_push_runs(
            repo_root=repo_root,
            clean_remote=clean_remote,
            rclone_bin=rclone_bin,
            progress_path=progress_path,
            dry_run=False,
            subprocess_run=subprocess_run,
        )


def _execute_push_runs(
    *,
    repo_root: pathlib.Path,
    clean_remote: str,
    rclone_bin: str,
    progress_path: pathlib.Path,
    dry_run: bool,
    subprocess_run: collections.abc.Callable[..., subprocess.CompletedProcess[str]]
    | None = None,
) -> int:
    run_fn = subprocess_run if subprocess_run is not None else subprocess.run
    in_progress = load_in_progress_runs(progress_path)
    missing = list_missing_local_runs(
        repo_root=repo_root,
        runs_remote=clean_remote,
        rclone_bin=rclone_bin,
        in_progress=in_progress,
        subprocess_run=run_fn,
    )
    if not missing:
        if in_progress and not dry_run:
            workspace_drive_timer.atomic_write_text(progress_path, "[]")
        print(
            f"[workspace_drive_sync] All non-empty local runs exist in {clean_remote}."
        )
        return 0
    print(
        f"[workspace_drive_sync] Uploading {len(missing)} local-only run(s) -> "
        f"{clean_remote}..."
    )
    exclude_args: list[str] = []
    for pattern in RUN_COPY_EXCLUDES:
        exclude_args.extend(["--exclude", pattern])
    for run_dir in missing:
        if not dry_run:
            in_progress.add(run_dir.name)
            workspace_drive_timer.atomic_write_text(
                progress_path, json.dumps(sorted(in_progress))
            )
        dst = f"{clean_remote.rstrip('/')}/{run_dir.name}"
        cmd = [
            rclone_bin,
            "copy",
            str(run_dir),
            dst,
            "--ignore-existing",
            "--skip-links",
            *exclude_args,
            "--transfers",
            "6",
            "--checkers",
            "8",
            "--stats-one-line",
            "--stats",
            "15s",
        ]
        if dry_run:
            cmd.append("--dry-run")
        proc = run_fn(cmd, stdin=subprocess.DEVNULL, check=False)
        if proc.returncode != 0:
            return int(proc.returncode)
        if not dry_run:
            in_progress.discard(run_dir.name)
            workspace_drive_timer.atomic_write_text(
                progress_path, json.dumps(sorted(in_progress))
            )
    print(f"[workspace_drive_sync] Uploaded {len(missing)} run(s) -> {clean_remote}.")
    return 0


__all__ = [
    "DEFAULT_RUNS_REMOTE",
    "RUNS_REMOTE_ENV_VAR",
    "RUN_COPY_EXCLUDES",
    "assert_safe_local_root",
    "list_missing_local_runs",
    "load_in_progress_runs",
    "push_missing_local_runs",
    "try_file_lock",
]
