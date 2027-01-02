"""Two-way ``rclone bisync`` pair definitions, filter writing, and execution."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import pathlib
import subprocess
import tempfile
import time

from tools.release import workspace_drive_runs, workspace_drive_timer

DEFAULT_WORKSPACE_REMOTE = workspace_drive_timer.DEFAULT_WORKSPACE_REMOTE

AGENTS_EVALS_FILTERS: tuple[str, ...] = (
    "- *.tmp*",
    "- *.partial",
    "- *.lock",
    "- *.lck",
    "+ /rules/evals/**.json",
    "+ /skills/*/evals/**.json",
    "- **",
)
TEMP_EXCLUDE_FILTERS: tuple[str, ...] = (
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
VALID_RESYNC_MODES = frozenset(
    {"newer", "older", "path1", "path2", "larger", "smaller"}
)
BISYNC_FLAGS: tuple[str, ...] = (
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
    filters: tuple[str, ...] = TEMP_EXCLUDE_FILTERS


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
            filters=AGENTS_EVALS_FILTERS,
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


def write_stable_filters_file(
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
    subprocess_run: collections.abc.Callable[..., subprocess.CompletedProcess[str]]
    | None = None,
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
        subprocess_run: Optional ``subprocess.run`` override (defaults to
            ``subprocess.run``).

    Returns:
        :class:`PairSyncResult` summarizing exit code and duration.

    Raises:
        ValueError: If ``remote_base``, ``resync_mode``, or ``pair.local_dir``
            is invalid.
    """
    if resync_mode not in VALID_RESYNC_MODES:
        raise ValueError(
            f"Unsupported resync_mode {resync_mode!r}; expected one of "
            f"{sorted(VALID_RESYNC_MODES)}."
        )
    run_fn = subprocess_run if subprocess_run is not None else subprocess.run
    remote_path = _remote_pair_path(remote_base, pair.remote_subpath)
    workspace_drive_runs.assert_safe_local_root(pair.local_dir, repo_root=repo_root)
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
                subprocess_run=run_fn,
            )

    pair.local_dir.mkdir(parents=True, exist_ok=True)
    if resync:
        mk = run_fn(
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
        subprocess_run=run_fn,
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
    subprocess_run: collections.abc.Callable[..., subprocess.CompletedProcess[str]],
) -> PairSyncResult:
    bisync_workdir.mkdir(parents=True, exist_ok=True)
    filter_file = write_stable_filters_file(filters_dir, pair)
    cmd = [
        rclone_bin,
        "bisync",
        str(pair.local_dir),
        remote_path,
        "--workdir",
        str(bisync_workdir),
        *BISYNC_FLAGS,
    ]
    if filter_file is not None:
        cmd.extend(["--filters-file", str(filter_file)])
    if resync:
        cmd.extend(["--resync", "--resync-mode", resync_mode])
    if dry_run:
        cmd.append("--dry-run")
    if verbose:
        cmd.append("-v")

    proc = subprocess_run(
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
    subprocess_run: collections.abc.Callable[..., subprocess.CompletedProcess[str]]
    | None = None,
    import_module_fn: collections.abc.Callable[[str], object] | None = None,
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
        subprocess_run: Optional ``subprocess.run`` override (defaults to
            ``subprocess.run``).
        import_module_fn: Optional module loader override for file locking.

    Returns:
        Tuple ``(exit_code, results)``.

    Raises:
        ValueError: If ``remote_base``, ``resync_mode``, or any sync root is invalid.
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
                subprocess_run=subprocess_run,
            )
            for pair in pairs
        ]
        ok = all(item.returncode == 0 for item in results)
        return (0 if ok else 1), results

    start = time.monotonic()
    with workspace_drive_runs.try_file_lock(
        resolved_state / "sync.lock",
        import_module_fn=import_module_fn,
    ) as acquired:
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
                subprocess_run=subprocess_run,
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


__all__ = [
    "AGENTS_EVALS_FILTERS",
    "BISYNC_FLAGS",
    "DEFAULT_WORKSPACE_REMOTE",
    "PairSyncResult",
    "SyncPair",
    "TEMP_EXCLUDE_FILTERS",
    "VALID_RESYNC_MODES",
    "build_sync_pairs",
    "sync_all_pairs",
    "sync_pair",
    "write_stable_filters_file",
]
