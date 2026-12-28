"""Seamless two-way Google Drive sync for local-only StepCOVNet workspace state.

Synchronizes small, mutable git-ignored workspace assets (agent evals, meta
stacker artifacts, and agent eval logs) using ``rclone bisync`` while
intentionally excluding ``output/``, ``data/``, and ``.git/``. Also supports
append-only upload of local ``experiments/colab/`` runs and one-command
new-machine bootstrap (``--init``).
"""

from __future__ import annotations

import argparse
import collections.abc
import contextlib
import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

from tools.ci import install_git_hooks
from tools.release import workspace_drive_timer

DEFAULT_WORKSPACE_REMOTE = workspace_drive_timer.DEFAULT_WORKSPACE_REMOTE
DEFAULT_RUNS_REMOTE = "gdrive:StepCOVNet/runs"
WORKSPACE_REMOTE_ENV_VAR = "STEPCOVNET_WORKSPACE_REMOTE"
RUNS_REMOTE_ENV_VAR = "STEPCOVNET_RUNS_REMOTE"

_AGENTS_EVALS_FILTERS: tuple[str, ...] = (
    "- *.tmp*",
    "- *.partial",
    "- *.lock",
    "- *.lck",
    "+ /rules/evals/**.json",
    "+ /skills/*/evals/**.json",
    "- **",
)
_TEMP_EXCLUDE_FILTERS: tuple[str, ...] = (
    "- *.tmp*",
    "- *.partial",
    "- *.lock",
    "- *.lck",
    "- *.swp",
    "- .DS_Store",
    "- .git/**",
    "- data/**",
    "- output/**",
)
_RUN_COPY_EXCLUDES: tuple[str, ...] = (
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
_VALID_RESYNC_MODES = frozenset(
    {"newer", "older", "path1", "path2", "larger", "smaller"}
)
_BISYNC_FLAGS: tuple[str, ...] = (
    "--fast-list",
    "--skip-links",
    "--resilient",
    "--recover",
    "--max-lock",
    "15m",
    "--conflict-resolve",
    "newer",
    "--conflict-loser",
    "num",
    "--max-delete",
    "50",
    "--transfers",
    "6",
    "--checkers",
    "8",
)


@dataclasses.dataclass(frozen=True)
class SyncPair:
    """One local directory paired with a remote Drive subdirectory for bisync.

    Attributes:
        name: Stable identifier used for filter filenames and status reporting.
        local_dir: Absolute local filesystem path (Path1).
        remote_subpath: Subdirectory appended to the workspace remote (Path2).
        filters: Optional rclone ``--filters-file`` rules applied to this pair.
    """

    name: str
    local_dir: pathlib.Path
    remote_subpath: str
    filters: tuple[str, ...] = _TEMP_EXCLUDE_FILTERS


@dataclasses.dataclass(frozen=True)
class PairSyncResult:
    """Outcome of synchronizing a single :class:`SyncPair`.

    Attributes:
        name: Pair identifier.
        returncode: Subprocess exit code (``0`` indicates success).
        elapsed_sec: Wall-clock duration in seconds.
        stderr_tail: Last diagnostic line from ``rclone`` when failing.
    """

    name: str
    returncode: int
    elapsed_sec: float
    stderr_tail: str = ""


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def build_sync_pairs(repo_root: pathlib.Path) -> tuple[SyncPair, ...]:
    """Return curated local-only sync pairs (explicitly excluding ``output/``).

    Args:
        repo_root: Absolute repository root directory.

    Returns:
        Tuple of :class:`SyncPair` entries covering agent evals, meta stackers,
        and agent eval logs.
    """
    return (
        SyncPair(
            name="agents_evals",
            local_dir=repo_root / ".agents",
            remote_subpath="agents_evals",
            filters=_AGENTS_EVALS_FILTERS,
        ),
        SyncPair(
            name="experiments_meta",
            local_dir=repo_root / "experiments" / "meta",
            remote_subpath="experiments_meta",
        ),
        SyncPair(
            name="logs_agent_evals",
            local_dir=repo_root / "logs" / "agent_evals",
            remote_subpath="logs_agent_evals",
        ),
    )


def _assert_safe_local_root(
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
                f"Refusing to sync path outside repo root: {target} -> {resolved_target}"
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
def _try_file_lock(lock_path: pathlib.Path) -> collections.abc.Iterator[bool]:
    """Acquire a non-blocking advisory lock; yield ``False`` if already held.

    Args:
        lock_path: Path to the lockfile on local disk.

    Yields:
        bool: ``True`` if this process acquired the exclusive lock, else ``False``.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        try:
            import fcntl  # noqa: PLC0415
        except ImportError:
            import msvcrt  # noqa: PLC0415

            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
            except OSError:
                yield False
                return
            try:
                yield True
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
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


def _write_stable_filters_file(
    filters_dir: pathlib.Path, pair: SyncPair
) -> pathlib.Path | None:
    """Atomically write a deterministic filter file only when content changes.

    Args:
        filters_dir: Directory storing per-pair filter files.
        pair: Sync pair whose filter rules should be persisted.

    Returns:
        Path to the filter file, or ``None`` if the pair defines no filters.
    """
    if not pair.filters:
        return None
    path = filters_dir / f"{pair.name}.filters"
    content = "\n".join(pair.filters) + "\n"
    if not path.is_file() or path.read_text(encoding="utf-8") != content:
        workspace_drive_timer.atomic_write_text(path, content)
    return path


def _remote_pair_path(remote_base: str, subpath: str) -> str:
    clean_base = workspace_drive_timer.validate_remote_path(
        remote_base, field_name="remote_base"
    )
    return f"{clean_base.rstrip('/')}/{subpath.lstrip('/')}"


def sync_pair(
    pair: SyncPair,
    *,
    remote_base: str,
    rclone_bin: str,
    state_dir: pathlib.Path,
    repo_root: pathlib.Path | None = None,
    resync: bool = False,
    resync_mode: str = "newer",
    dry_run: bool = False,
    verbose: bool = False,
) -> PairSyncResult:
    """Run ``rclone bisync`` for one :class:`SyncPair`.

    Args:
        pair: Local/remote pair definition.
        remote_base: Validated base rclone remote directory.
        rclone_bin: Resolved path to the ``rclone`` executable.
        state_dir: Local state directory holding bisync listings and filters.
        repo_root: Optional repository root for symlink/containment checks.
        resync: Pass ``--resync --resync-mode <resync_mode>`` to seed or repair.
        resync_mode: Conflict preference during ``--resync``.
        dry_run: Simulate without creating/mutating local state or remote files.
        verbose: Pass ``-v`` and stream diagnostics.

    Returns:
        :class:`PairSyncResult` summarizing exit code and duration.

    Raises:
        ValueError: If ``remote_base``, ``resync_mode``, or ``pair.local_dir`` is invalid.
    """
    if resync_mode not in _VALID_RESYNC_MODES:
        raise ValueError(
            f"Unsupported resync_mode {resync_mode!r}; expected one of "
            f"{sorted(_VALID_RESYNC_MODES)}."
        )
    remote_path = _remote_pair_path(remote_base, pair.remote_subpath)
    _assert_safe_local_root(pair.local_dir, repo_root=repo_root)
    start = time.monotonic()

    if dry_run:
        if not pair.local_dir.is_dir():
            print(
                f"[workspace_drive_sync] [dry-run] {pair.name}: local dir "
                f"{pair.local_dir} does not exist yet (would create on real run)."
            )
            return PairSyncResult(
                name=pair.name,
                returncode=0,
                elapsed_sec=round(time.monotonic() - start, 3),
            )
        with tempfile.TemporaryDirectory(prefix="stepcovnet_dryrun_") as tmp_state:
            tmp_path = pathlib.Path(tmp_state)
            return _invoke_bisync(
                pair=pair,
                remote_path=remote_path,
                rclone_bin=rclone_bin,
                bisync_workdir=tmp_path / "bisync",
                filters_dir=tmp_path / "filters",
                resync=resync,
                resync_mode=resync_mode,
                dry_run=True,
                verbose=verbose,
                start=start,
            )

    pair.local_dir.mkdir(parents=True, exist_ok=True)
    if resync:
        mk = subprocess.run(
            [rclone_bin, "mkdir", remote_path],
            stdin=subprocess.DEVNULL,
            capture_output=not verbose,
            text=True,
            check=False,
        )
        if mk.returncode != 0:
            tail = (mk.stderr or "").strip().splitlines()[-1:] or [""]
            return PairSyncResult(
                name=pair.name,
                returncode=int(mk.returncode),
                elapsed_sec=round(time.monotonic() - start, 3),
                stderr_tail=tail[0],
            )
    return _invoke_bisync(
        pair=pair,
        remote_path=remote_path,
        rclone_bin=rclone_bin,
        bisync_workdir=state_dir / "bisync",
        filters_dir=state_dir / "filters",
        resync=resync,
        resync_mode=resync_mode,
        dry_run=False,
        verbose=verbose,
        start=start,
    )


def _invoke_bisync(
    *,
    pair: SyncPair,
    remote_path: str,
    rclone_bin: str,
    bisync_workdir: pathlib.Path,
    filters_dir: pathlib.Path,
    resync: bool,
    resync_mode: str,
    dry_run: bool,
    verbose: bool,
    start: float,
) -> PairSyncResult:
    bisync_workdir.mkdir(parents=True, exist_ok=True)
    filter_file = _write_stable_filters_file(filters_dir, pair)
    cmd = [
        rclone_bin,
        "bisync",
        str(pair.local_dir),
        remote_path,
        "--workdir",
        str(bisync_workdir),
        *_BISYNC_FLAGS,
    ]
    if filter_file is not None:
        cmd.extend(["--filters-file", str(filter_file)])
    if resync:
        cmd.extend(["--resync", "--resync-mode", resync_mode])
    if dry_run:
        cmd.append("--dry-run")
    if verbose:
        cmd.append("-v")

    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=not verbose,
        text=True,
        check=False,
    )
    stderr_tail = ""
    if proc.returncode != 0 and not verbose:
        lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        stderr_tail = lines[-1] if lines else ""
    return PairSyncResult(
        name=pair.name,
        returncode=int(proc.returncode),
        elapsed_sec=round(time.monotonic() - start, 3),
        stderr_tail=stderr_tail,
    )


def sync_all_pairs(
    *,
    repo_root: pathlib.Path,
    remote_base: str = DEFAULT_WORKSPACE_REMOTE,
    rclone_bin: str,
    home_dir: pathlib.Path | None = None,
    state_dir: pathlib.Path | None = None,
    resync: bool = False,
    resync_mode: str = "newer",
    dry_run: bool = False,
    verbose: bool = False,
    fail_if_locked: bool = False,
) -> tuple[int, list[PairSyncResult]]:
    """Run two-way sync across all workspace pairs under an exclusive lock.

    Args:
        repo_root: Absolute repository root path.
        remote_base: Validated base rclone remote directory.
        rclone_bin: Resolved ``rclone`` binary path.
        home_dir: Optional user home directory override.
        state_dir: Optional cache/state directory override.
        resync: Perform initial/repair resync across all pairs.
        resync_mode: Resync conflict preference mode.
        dry_run: Simulate sync without creating/modifying local state or remote files.
        verbose: Stream ``rclone -v`` diagnostics.
        fail_if_locked: Return exit code ``1`` instead of ``0`` when locked.

    Returns:
        Tuple ``(exit_code, results)``.
    """
    clean_remote = workspace_drive_timer.validate_remote_path(
        remote_base, field_name="remote_base"
    )
    resolved_state = (
        state_dir
        if state_dir is not None
        else workspace_drive_timer.default_state_dir(
            repo_root=repo_root, remote_base=clean_remote, home_dir=home_dir
        )
    )
    pairs = build_sync_pairs(repo_root)
    if dry_run:
        results = [
            sync_pair(
                pair,
                remote_base=clean_remote,
                rclone_bin=rclone_bin,
                state_dir=resolved_state,
                repo_root=repo_root,
                resync=resync,
                resync_mode=resync_mode,
                dry_run=True,
                verbose=verbose,
            )
            for pair in pairs
        ]
        ok = all(item.returncode == 0 for item in results)
        return (0 if ok else 1), results

    start = time.monotonic()
    with _try_file_lock(resolved_state / "sync.lock") as acquired:
        if not acquired:
            print("[workspace_drive_sync] Another sync is already running; skipping.")
            return (1 if fail_if_locked else 0), []
        results = [
            sync_pair(
                pair,
                remote_base=clean_remote,
                rclone_bin=rclone_bin,
                state_dir=resolved_state,
                repo_root=repo_root,
                resync=resync,
                resync_mode=resync_mode,
                dry_run=False,
                verbose=verbose,
            )
            for pair in pairs
        ]
        ok = all(item.returncode == 0 for item in results)
        total_sec = round(time.monotonic() - start, 3)
        workspace_drive_timer.atomic_write_text(
            resolved_state / "status.json",
            json.dumps(
                {
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "mode": f"resync:{resync_mode}" if resync else "sync",
                    "remote_base": clean_remote,
                    "ok": ok,
                    "duration_sec": total_sec,
                    "pairs": [dataclasses.asdict(item) for item in results],
                },
                indent=2,
            )
            + "\n",
        )
        return (0 if ok else 1), results


def _load_in_progress_runs(state_path: pathlib.Path) -> set[str]:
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
) -> list[pathlib.Path]:
    """Return non-empty local ``experiments/colab/<run>`` dirs absent or incomplete.

    Args:
        repo_root: Repository root directory.
        runs_remote: Validated remote runs directory.
        rclone_bin: Resolved ``rclone`` binary path.
        in_progress: Run names whose previous upload was interrupted and should resume.

    Returns:
        Sorted list of non-symlink local run directories containing at least
        one regular non-symlink file that need uploading.

    Raises:
        RuntimeError: If listing ``runs_remote`` fails.
    """
    clean_remote = workspace_drive_timer.validate_remote_path(
        runs_remote, field_name="runs_remote"
    )
    local_root = repo_root / "experiments" / "colab"
    if not local_root.is_dir():
        return []
    _assert_safe_local_root(
        local_root, repo_root=repo_root, allow_external_colab_symlink=True
    )
    proc = subprocess.run(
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
) -> int:
    """Append-only upload of local-only ``experiments/colab/`` runs to Drive.

    Args:
        repo_root: Repository root directory.
        runs_remote: Validated destination Drive runs directory.
        rclone_bin: Resolved ``rclone`` binary path.
        state_dir: Optional state directory override for lock and resume tracking.
        home_dir: Optional home directory override.
        dry_run: Pass ``--dry-run`` without uploading or creating local state.

    Returns:
        ``0`` on success, or the first non-zero ``rclone`` exit code.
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
        )
    with _try_file_lock(resolved_state / "push_runs.lock") as acquired:
        if not acquired:
            print("[workspace_drive_sync] Another run upload is active; skipping.")
            return 0
        return _execute_push_runs(
            repo_root=repo_root,
            clean_remote=clean_remote,
            rclone_bin=rclone_bin,
            progress_path=progress_path,
            dry_run=False,
        )


def _execute_push_runs(
    *,
    repo_root: pathlib.Path,
    clean_remote: str,
    rclone_bin: str,
    progress_path: pathlib.Path,
    dry_run: bool,
) -> int:
    in_progress = _load_in_progress_runs(progress_path)
    missing = list_missing_local_runs(
        repo_root=repo_root,
        runs_remote=clean_remote,
        rclone_bin=rclone_bin,
        in_progress=in_progress,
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
    for pattern in _RUN_COPY_EXCLUDES:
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
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, check=False)
        if proc.returncode != 0:
            return int(proc.returncode)
        if not dry_run:
            in_progress.discard(run_dir.name)
            workspace_drive_timer.atomic_write_text(
                progress_path, json.dumps(sorted(in_progress))
            )
    print(f"[workspace_drive_sync] Uploaded {len(missing)} run(s) -> {clean_remote}.")
    return 0


def _print_sync_results(results: collections.abc.Sequence[PairSyncResult]) -> None:
    for item in results:
        tag = "OK" if item.returncode == 0 else f"ERR({item.returncode})"
        tail = f" -- {item.stderr_tail}" if item.stderr_tail else ""
        print(
            f"[workspace_drive_sync] [{tag:7s}] {item.elapsed_sec:5.2f}s  "
            f"{item.name}{tail}"
        )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Two-way Google Drive sync for local-only StepCOVNet files "
            "(agent evals, meta stackers, agent eval logs; excludes output/ and data/)."
        )
    )
    act = p.add_mutually_exclusive_group()
    act.add_argument("--sync", action="store_true", help="Two-way bisync (default).")
    act.add_argument(
        "--init", action="store_true", help="Bootstrap hooks, sync, models, timer."
    )
    act.add_argument(
        "--push-local-runs", action="store_true", help="Upload local-only colab runs."
    )
    act.add_argument(
        "--install-timer", action="store_true", help="Install systemd --user timer."
    )
    act.add_argument(
        "--uninstall-timer", action="store_true", help="Remove systemd --user timer."
    )
    act.add_argument("--status", action="store_true", help="Show sync status.")
    p.add_argument("--resync", action="store_true", help="Run bisync --resync.")
    p.add_argument(
        "--resync-mode", default="newer", choices=sorted(_VALID_RESYNC_MODES)
    )
    p.add_argument(
        "--remote",
        default=os.environ.get(WORKSPACE_REMOTE_ENV_VAR, "").strip()
        or DEFAULT_WORKSPACE_REMOTE,
    )
    p.add_argument(
        "--runs-remote",
        default=os.environ.get(RUNS_REMOTE_ENV_VAR, "").strip() or DEFAULT_RUNS_REMOTE,
    )
    p.add_argument("--interval", default=workspace_drive_timer.DEFAULT_TIMER_INTERVAL)
    p.add_argument(
        "--skip-models", action="store_true", help="Skip model pull in --init."
    )
    p.add_argument(
        "--skip-timer", action="store_true", help="Skip timer install in --init."
    )
    p.add_argument("--rclone-bin", default=None, help="Explicit rclone path.")
    p.add_argument("--repo-root", default=None, help="Override repo root.")
    p.add_argument("--dry-run", action="store_true", help="Dry-run without mutations.")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose rclone.")
    return p


def _run_init(
    args: argparse.Namespace, repo_root: pathlib.Path, rclone_bin: str
) -> int:
    if (
        not args.dry_run
        and not (
            repo_root / install_git_hooks.EXPECTED_HOOKS_PATH / "pre-push"
        ).is_file()
    ):
        print(
            f"Missing tracked hook file: "
            f"{repo_root / install_git_hooks.EXPECTED_HOOKS_PATH / 'pre-push'}",
            file=sys.stderr,
        )
        return 1
    rc, results = sync_all_pairs(
        repo_root=repo_root,
        remote_base=args.remote,
        rclone_bin=rclone_bin,
        resync=True,
        resync_mode=args.resync_mode,
        dry_run=bool(args.dry_run),
        verbose=bool(args.verbose),
        fail_if_locked=True,
    )
    _print_sync_results(results)
    if rc != 0:
        return rc
    if not args.dry_run:
        if not install_git_hooks.ensure_hooks_installed(repo_root):
            return 1
        if not workspace_drive_timer.set_git_drive_sync_enabled(
            repo_root, enabled=True
        ):
            print(
                "[workspace_drive_sync] Failed to set git config stepcovnet.driveSync.",
                file=sys.stderr,
            )
            return 1
    if not args.skip_models:
        model_script = repo_root / "scripts" / "sync_generation_models.py"
        if not model_script.is_file():
            print(
                f"[workspace_drive_sync] Missing preset sync script: {model_script}",
                file=sys.stderr,
            )
            return 1
        model_cmd = [
            sys.executable,
            str(model_script),
            "--pull",
            "--repo-root",
            str(repo_root),
        ]
        if args.rclone_bin:
            model_cmd.extend(["--rclone-bin", args.rclone_bin])
        if args.dry_run:
            model_cmd.append("--dry-run")
        model_res = subprocess.run(model_cmd, stdin=subprocess.DEVNULL, check=False)
        if model_res.returncode != 0:
            return int(model_res.returncode)
    if not args.skip_timer and not args.dry_run:
        ok = workspace_drive_timer.install_systemd_timer(
            repo_root=repo_root,
            remote_base=args.remote,
            interval=args.interval,
            rclone_bin=args.rclone_bin,
        )
        if not ok:
            return 1
    return 0


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for StepCOVNet Google Drive workspace auto-sync.

    Args:
        argv: Optional CLI argument sequence (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success, non-zero on failure).
    """
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    repo_root = (
        pathlib.Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    )
    if args.status:
        return workspace_drive_timer.print_status(
            repo_root=repo_root, remote_base=args.remote
        )
    if args.uninstall_timer:
        return workspace_drive_timer.uninstall_systemd_timer()
    if args.install_timer:
        ok = workspace_drive_timer.install_systemd_timer(
            repo_root=repo_root,
            remote_base=args.remote,
            interval=args.interval,
            rclone_bin=args.rclone_bin,
        )
        return 0 if ok else 1

    rclone_bin = workspace_drive_timer.resolve_rclone_binary(args.rclone_bin)
    if args.push_local_runs:
        return push_missing_local_runs(
            repo_root=repo_root,
            runs_remote=args.runs_remote,
            rclone_bin=rclone_bin,
            dry_run=bool(args.dry_run),
        )
    if args.init:
        return _run_init(args, repo_root, rclone_bin)

    rc, results = sync_all_pairs(
        repo_root=repo_root,
        remote_base=args.remote,
        rclone_bin=rclone_bin,
        resync=bool(args.resync),
        resync_mode=args.resync_mode,
        dry_run=bool(args.dry_run),
        verbose=bool(args.verbose),
    )
    _print_sync_results(results)
    return rc


__all__ = [
    "DEFAULT_RUNS_REMOTE",
    "DEFAULT_WORKSPACE_REMOTE",
    "PairSyncResult",
    "RUNS_REMOTE_ENV_VAR",
    "SyncPair",
    "WORKSPACE_REMOTE_ENV_VAR",
    "build_sync_pairs",
    "list_missing_local_runs",
    "main",
    "push_missing_local_runs",
    "sync_all_pairs",
    "sync_pair",
]


if __name__ == "__main__":
    raise SystemExit(main())
