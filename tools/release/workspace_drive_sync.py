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
import importlib
import os
import pathlib
import subprocess
import sys

from tools.ci import install_git_hooks
from tools.release import (
    workspace_drive_bisync,
    workspace_drive_runs,
    workspace_drive_timer,
)

DEFAULT_WORKSPACE_REMOTE = workspace_drive_timer.DEFAULT_WORKSPACE_REMOTE
DEFAULT_RUNS_REMOTE = workspace_drive_runs.DEFAULT_RUNS_REMOTE
WORKSPACE_REMOTE_ENV_VAR = "STEPCOVNET_WORKSPACE_REMOTE"
RUNS_REMOTE_ENV_VAR = workspace_drive_runs.RUNS_REMOTE_ENV_VAR

_AGENTS_EVALS_FILTERS = workspace_drive_bisync.AGENTS_EVALS_FILTERS
_TEMP_EXCLUDE_FILTERS = workspace_drive_bisync.TEMP_EXCLUDE_FILTERS
_RUN_COPY_EXCLUDES = workspace_drive_runs.RUN_COPY_EXCLUDES
_VALID_RESYNC_MODES = workspace_drive_bisync.VALID_RESYNC_MODES
_BISYNC_FLAGS = workspace_drive_bisync.BISYNC_FLAGS

SyncPair = workspace_drive_bisync.SyncPair
PairSyncResult = workspace_drive_bisync.PairSyncResult
build_sync_pairs = workspace_drive_bisync.build_sync_pairs

_assert_safe_local_root = workspace_drive_runs.assert_safe_local_root
_load_in_progress_runs = workspace_drive_runs.load_in_progress_runs
_write_stable_filters_file = workspace_drive_bisync.write_stable_filters_file


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


@contextlib.contextmanager
def _try_file_lock(lock_path: pathlib.Path) -> collections.abc.Iterator[bool]:
    """Acquire a non-blocking advisory lock; yield ``False`` if already held.

    Args:
        lock_path: Path to the lockfile on local disk.

    Yields:
        bool: ``True`` if this process acquired the exclusive lock, else ``False``.
    """
    with workspace_drive_runs.try_file_lock(
        lock_path, import_module_fn=importlib.import_module
    ) as acquired:
        yield acquired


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
        ValueError: If ``remote_base``, ``resync_mode``, or ``pair.local_dir``
            is invalid.
    """
    return workspace_drive_bisync.sync_pair(
        pair,
        remote_base=remote_base,
        rclone_bin=rclone_bin,
        state_dir=state_dir,
        repo_root=repo_root,
        resync=resync,
        resync_mode=resync_mode,
        dry_run=dry_run,
        verbose=verbose,
        subprocess_run=subprocess.run,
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

    Raises:
        ValueError: If ``remote_base``, ``resync_mode``, or any sync root is invalid.
    """
    return workspace_drive_bisync.sync_all_pairs(
        repo_root=repo_root,
        remote_base=remote_base,
        rclone_bin=rclone_bin,
        home_dir=home_dir,
        state_dir=state_dir,
        resync=resync,
        resync_mode=resync_mode,
        dry_run=dry_run,
        verbose=verbose,
        fail_if_locked=fail_if_locked,
        subprocess_run=subprocess.run,
        import_module_fn=importlib.import_module,
    )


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
        ValueError: If ``runs_remote`` or ``experiments/colab`` fails validation.
        RuntimeError: If listing ``runs_remote`` fails.
    """
    return workspace_drive_runs.list_missing_local_runs(
        repo_root=repo_root,
        runs_remote=runs_remote,
        rclone_bin=rclone_bin,
        in_progress=in_progress,
        subprocess_run=subprocess.run,
    )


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

    Raises:
        ValueError: If ``runs_remote`` or ``experiments/colab`` fails validation.
        RuntimeError: If listing ``runs_remote`` fails.
    """
    return workspace_drive_runs.push_missing_local_runs(
        repo_root=repo_root,
        runs_remote=runs_remote,
        rclone_bin=rclone_bin,
        state_dir=state_dir,
        home_dir=home_dir,
        dry_run=dry_run,
        subprocess_run=subprocess.run,
        import_module_fn=importlib.import_module,
    )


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
