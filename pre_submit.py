"""Run the same checks as .github/workflows/pre-submit.yml locally."""

from __future__ import annotations

import argparse
import contextlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence

DEFAULT_WARN_TEST_SECONDS = 60.0
DEFAULT_CHANGED_COV_BASE = "origin/master"
_CHANGED_COV_EXCLUDE_LINES: tuple[str, ...] = (
    "pragma: no cover",
    "def __repr__",
    "raise AssertionError",
    "raise NotImplementedError",
    "if __name__ == .__main__.:",
    "if TYPE_CHECKING:",
    "@overload",
)
_XDIST_BYTES_PER_WORKER = int(2.5 * 1024**3)
_XDIST_OS_RESERVE_BYTES = int(3.0 * 1024**3)
_XDIST_AVAIL_HEADROOM_BYTES = int(1.5 * 1024**3)
_LOCAL_TRAINING_MIN_AVAIL_BYTES = int(6.0 * 1024**3)
_LOCAL_TRAINING_SCRIPTS = (
    "train_selection.py",
    "train_itgpt_placement.py",
    "train_ddcl_placement.py",
    "train_ddc_placement.py",
)
_NON_TRAINING_ARGV_MARKERS = ("colab_run_remote", "pytest", "watch_run_perf")
_PYTHON_VALUE_FLAGS = frozenset({"-W", "-X"})
_GIT_REPO_ENV_VARS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _scrub_git_repo_env(env: dict[str, str]) -> dict[str, str]:
    """Remove Git repo-locator env vars so child processes respect their ``cwd``."""
    for var in _GIT_REPO_ENV_VARS:
        env.pop(var, None)
    return env


def _get_total_memory_bytes() -> int | None:
    """Return total physical host RAM in bytes on POSIX, or None when unknown."""
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return None
    try:
        page_size = int(sysconf("SC_PAGE_SIZE"))
        phys_pages = int(sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError):
        return None
    if page_size <= 0 or phys_pages <= 0:
        return None
    return page_size * phys_pages


def _get_available_memory_bytes() -> int | None:
    """Return live reclaimable/free RAM (MemAvailable) in bytes on Linux, or None."""
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def _resolve_xdist_workers() -> str:
    """Choose pytest-xdist worker count capped by usable host RAM to avoid OOM kills."""
    override = os.environ.get("STEPCOVNET_PYTEST_WORKERS", "").strip()
    if override:
        return override
    cpu_count = os.cpu_count() or 1
    total_bytes = _get_total_memory_bytes()
    avail_bytes = _get_available_memory_bytes()
    budgets: list[int] = []
    if total_bytes is not None:
        budgets.append(max(0, total_bytes - _XDIST_OS_RESERVE_BYTES))
    if avail_bytes is not None:
        budgets.append(max(0, avail_bytes - _XDIST_AVAIL_HEADROOM_BYTES))
    if budgets and cpu_count > 1:
        ram_cap = max(1, min(budgets) // _XDIST_BYTES_PER_WORKER)
        if ram_cap < cpu_count:
            return str(ram_cap)
    return "auto"


def _match_local_training_script(argv: Sequence[str]) -> str | None:
    """Return matched training script name when ``argv`` executes it locally."""
    if not argv:
        return None
    exe = pathlib.PurePosixPath(argv[0].replace("\\", "/")).name.lower()
    if not exe.startswith("python"):
        return None
    idx = 1
    while idx < len(argv):
        tok = argv[idx]
        low = tok.lower()
        if any(marker in low for marker in _NON_TRAINING_ARGV_MARKERS):
            return None
        if tok in ("-c", "-m"):
            return None
        if tok in _PYTHON_VALUE_FLAGS:
            idx += 2
            continue
        if tok == "--":
            idx += 1
            break
        if tok.startswith("-"):
            idx += 1
            continue
        break
    if idx >= len(argv):
        return None
    for tok in argv[idx + 1 :]:
        if any(marker in tok.lower() for marker in _NON_TRAINING_ARGV_MARKERS):
            return None
    base = pathlib.PurePosixPath(argv[idx].replace("\\", "/")).name
    return base if base in _LOCAL_TRAINING_SCRIPTS else None


def _find_active_local_training_pids() -> list[tuple[int, str]]:
    """Return ``[(pid, script_name)]`` for active local training processes on Linux."""
    proc = pathlib.Path("/proc")
    if not proc.is_dir():
        return []
    me = os.getpid()
    found: list[tuple[int, str]] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        argv = [
            part.decode("utf-8", errors="ignore") for part in raw.split(b"\x00") if part
        ]
        script = _match_local_training_script(argv)
        if script is not None:
            found.append((pid, script))
    return found


def _guard_local_training_ram_pressure() -> None:
    """Refuse heavy local checks when live training leaves <6 GiB RAM available."""
    active = _find_active_local_training_pids()
    if not active:
        return
    avail = _get_available_memory_bytes()
    if avail is None or avail >= _LOCAL_TRAINING_MIN_AVAIL_BYTES:
        return
    avail_gib = avail / float(1024**3)
    procs = ", ".join(f"{script}(pid={pid})" for pid, script in active)
    print(
        f"Error: active local training detected ({procs}) with only "
        f"{avail_gib:.2f} GiB MemAvailable (< 6.0 GiB); refusing to launch "
        "memory-heavy pyright/pytest to avoid OOM-killing training.\n"
        "Wait for training to finish, pass --skip-pyright --skip-tests, or "
        "override with --allow-under-training.",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(1)


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent


def _is_wsl_drvfs(path: pathlib.Path) -> bool:
    """Return True when ``path`` lives on a WSL Windows drive mount (``/mnt/<drive>``)."""
    from tools.ci import pre_submit_ext4  # noqa: PLC0415

    return pre_submit_ext4.is_wsl_drvfs(path, platform=sys.platform)


def find_code_changes_without_tests(changed_paths: Sequence[str]) -> list[str]:
    """Return ``src/``, ``scripts/``, or ``tools/`` Python paths when no ``tests/`` file changed.

    Args:
        changed_paths: Repo-relative modified or untracked paths.

    Returns:
        Sorted list of changed Python files under ``src/``, ``scripts/``, or
        ``tools/`` when no ``.py`` file under ``tests/`` was changed alongside
        them; otherwise an empty list.
    """
    normalized = [path.replace("\\", "/").lstrip("./") for path in changed_paths]
    code_paths = sorted(
        {
            path
            for path in normalized
            if path.endswith(".py") and path.startswith(("src/", "scripts/", "tools/"))
        }
    )
    if not code_paths:
        return []
    has_test_change = any(
        path.endswith(".py") and path.startswith("tests/") for path in normalized
    )
    return [] if has_test_change else code_paths


def git_changed_paths(root: pathlib.Path, *, diff_base: str | None = None) -> list[str]:
    """Collect modified, added, renamed, and untracked paths via ``git``.

    Args:
        root: Repository root directory.
        diff_base: Optional base git ref (for example ``origin/master``) to
            also include committed changes in ``<diff_base>...HEAD``.

    Returns:
        Deduplicated list of repo-relative paths excluding pure deletions (or
        empty list if ``git`` is unavailable or exits non-zero).
    """
    git_env = _scrub_git_repo_env(os.environ.copy())
    completed = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        cwd=root,
        env=git_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    seen: set[str] = set()
    paths: list[str] = []
    if completed.returncode == 0:
        for raw_line in completed.stdout.splitlines():
            if len(raw_line) < 4:
                continue
            status = raw_line[:2]
            if status.strip() == "D":
                continue
            path_part = raw_line[3:].strip()
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1].strip()
            path_part = path_part.strip('"')
            if path_part and path_part not in seen:
                seen.add(path_part)
                paths.append(path_part)

    if diff_base:
        diff_proc = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{diff_base}...HEAD"],
            cwd=root,
            env=git_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if diff_proc.returncode == 0:
            for raw_line in diff_proc.stdout.splitlines():
                cleaned = raw_line.strip().strip('"')
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    paths.append(cleaned)
    return paths


def find_changed_src_paths(
    changed_paths: Sequence[str], *, root: pathlib.Path
) -> list[str]:
    """Return sorted existing 100%%-locked Python paths from ``changed_paths``.

    Includes ``src/stepcovnet/**/*.py`` and ``tools/**/*.py`` (matching
    ``configs/ci/coverage_ratchet.json``).

    Args:
        changed_paths: Repo-relative modified or untracked paths.
        root: Repository root used to filter out missing/deleted files.

    Returns:
        Sorted deduplicated list of existing locked POSIX paths.
    """
    from tools.ci import pre_submit_cov  # noqa: PLC0415

    return pre_submit_cov.find_locked_changed_paths(changed_paths, root=root)


def _changed_cov_dirs(src_paths: Sequence[str]) -> list[str]:
    """Return minimal sorted parent directories covering ``src_paths``."""
    raw_dirs = sorted({pathlib.PurePosixPath(p).parent.as_posix() for p in src_paths})
    minimal: list[str] = []
    for directory in raw_dirs:
        if any(directory.startswith(existing + "/") for existing in minimal):
            continue
        minimal.append(directory)
    return minimal


def _write_changed_cov_config(
    tmp_dir: pathlib.Path, src_paths: Sequence[str]
) -> pathlib.Path:
    """Write a minimal ``coverage.py`` config enforcing 100% on ``src_paths`` only."""
    cfg_path = tmp_dir / "changed_cov.ini"
    data_file = (tmp_dir.resolve() / ".coverage").as_posix()
    include_block = "\n".join(f"    {path}" for path in src_paths)
    exclude_block = "\n".join(f"    {line}" for line in _CHANGED_COV_EXCLUDE_LINES)
    cfg_path.write_text(
        "[run]\n"
        f"data_file = {data_file}\n"
        "branch = true\n"
        "relative_files = true\n"
        "omit = */__pycache__/*\n"
        "[report]\n"
        f"include =\n{include_block}\n"
        f"exclude_lines =\n{exclude_block}\n",
        encoding="utf-8",
    )
    return cfg_path


def _default_python(root: pathlib.Path) -> pathlib.Path:
    """Resolve the best local Python executable for the current host OS.

    On Windows, prefers ``venv/Scripts/python.exe``. On Linux/WSL/macOS, never
    picks a Windows ``.exe`` and instead checks ``venv/bin/python``,
    ``$STEPCOVNET_WSL_PYTHON``, and ``~/stepcovnet-venv-wsl/bin/python``.
    """
    if sys.platform == "win32":
        win_py = root / "venv" / "Scripts" / "python.exe"
        return win_py if win_py.is_file() else pathlib.Path(sys.executable)

    candidates: list[pathlib.Path] = [root / "venv" / "bin" / "python"]
    env_wsl = os.environ.get("STEPCOVNET_WSL_PYTHON", "").strip()
    if env_wsl:
        candidates.append(pathlib.Path(env_wsl))
    candidates.append(pathlib.Path.home() / "stepcovnet-venv-wsl" / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return pathlib.Path(sys.executable)


def _has_module(python: pathlib.Path, module_name: str) -> bool:
    """Check whether ``module_name`` is importable in the target ``python``."""
    completed = subprocess.run(
        [
            str(python),
            "-c",
            f"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({module_name!r}) else 1)",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
    )
    return completed.returncode == 0


def _build_step_env(
    *, for_tests: bool, allow_gpu: bool, root: pathlib.Path | None = None
) -> dict[str, str]:
    """Build subprocess env mirroring GitHub Actions CPU CI unless GPU opted in."""
    env = _scrub_git_repo_env(os.environ.copy())
    repo_root = root if root is not None else _repo_root()
    prefix_entries = [str(repo_root / "src"), str(repo_root)]
    existing_entries = [
        entry for entry in env.get("PYTHONPATH", "").split(os.pathsep) if entry
    ]
    merged_entries: list[str] = []
    for entry in [*prefix_entries, *existing_entries]:
        if entry not in merged_entries:
            merged_entries.append(entry)
    env["PYTHONPATH"] = os.pathsep.join(merged_entries)
    if sys.platform != "win32":
        env["STEPCOVNET_WSL_GPU_ENV"] = "1"
        env["STEPCOVNET_IN_WSL"] = "1"
    if for_tests:
        # Cap OpenMP/BLAS threads per pytest-xdist worker to avoid CPU thrashing.
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        if not allow_gpu:
            # Mirror CPU-only ubuntu-latest CI (incl. non-AVX512 runners) and keep
            # pytest -n auto workers off local VRAM.
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("ONEDNN_MAX_CPU_ISA", "AVX2")
    return env


def _print_xdist_failure_diagnosis(
    *,
    workers: str,
    returncode: object,
) -> None:
    """Emit host-memory and non-transient diagnosis hints when parallel pytest fails."""
    avail_bytes = _get_available_memory_bytes()
    total_bytes = _get_total_memory_bytes()
    avail_str = (
        f"{avail_bytes / (1024**3):.2f} GiB" if avail_bytes is not None else "unknown"
    )
    total_str = (
        f"{total_bytes / (1024**3):.2f} GiB" if total_bytes is not None else "unknown"
    )
    print(
        f"[PRE-SUBMIT FAILURE] pytest -n {workers} exited {returncode} "
        f"(MemAvailable={avail_str}, MemTotal={total_str}).\n"
        "  If any xdist worker crashed ('worker gwN crashed' / SIGKILL / OOM), "
        "do NOT dismiss as transient/flaky just because a standalone run passes — "
        "diagnose worker RAM budget, test leaks, or concurrency races and fix durably "
        "before retrying.",
        file=sys.stderr,
        flush=True,
    )


def _run_step(
    label: str,
    command: list[str],
    *,
    cwd: pathlib.Path,
    env: dict[str, str] | None = None,
) -> None:
    print(f"=== {label} ===", flush=True)
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main(argv: list[str] | None = None) -> None:
    """Execute pre-submit validation steps.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Raises:
        SystemExit: If the test-diff gate, interpreter pre-flight, or any
            enabled check fails.
    """
    parser = argparse.ArgumentParser(
        description="Mirror GitHub Actions Pre-Submit Checks locally."
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help=(
            "Static checks only (ruff check, ruff format --check, file-size hints, "
            "mock/pragma/magic-math/workflow audits, and pyright)."
        ),
    )
    parser.add_argument(
        "--python",
        default=None,
        help="Explicit Python executable path (overrides auto-detection).",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip pip install -e .[dev]",
    )
    parser.add_argument(
        "--skip-ruff",
        action="store_true",
        help="Skip ruff check . and ruff format --check .",
    )
    parser.add_argument(
        "--skip-file-size",
        action="store_true",
        help="Skip scripts/audit_file_sizes.py --changed soft-hint check.",
    )
    parser.add_argument(
        "--skip-mock-hygiene",
        action="store_true",
        help="Skip scripts/audit_test_mocks.py AST ratchet check.",
    )
    parser.add_argument(
        "--skip-pragma-hygiene",
        action="store_true",
        help="Skip scripts/audit_pragma_hygiene.py ratchet check.",
    )
    parser.add_argument(
        "--skip-magic-math",
        action="store_true",
        help="Skip scripts/audit_magic_math.py AST check.",
    )
    parser.add_argument(
        "--skip-workflow-audit",
        action="store_true",
        help="Skip scripts/audit_workflows.py GitHub Actions security audit.",
    )
    parser.add_argument(
        "--skip-pyright",
        action="store_true",
        help="Skip pyright type check",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip pytest tests/",
    )
    parser.add_argument(
        "--tests",
        nargs="+",
        default=None,
        help="Optional test file or directory paths instead of running all of tests/.",
    )
    parser.add_argument(
        "-k",
        dest="test_expr",
        default=None,
        help="Optional pytest -k filter expression passed through to pytest.",
    )
    parser.add_argument(
        "--no-cov",
        action="store_true",
        help=(
            "Skip full-repo coverage (still checks 100%% line+branch coverage on "
            "changed locked src/stepcovnet and tools files plus direct/facade "
            "reverse importers vs origin/master on full-suite runs unless "
            "--skip-changed-cov is passed)."
        ),
    )
    parser.add_argument(
        "--skip-changed-cov",
        action="store_true",
        help=(
            "Skip targeted 100%% line+branch coverage check on changed locked "
            "files and their direct/facade reverse importers when --no-cov is set."
        ),
    )
    parser.add_argument(
        "--allow-gpu",
        action="store_true",
        help="Keep CUDA visible during tests instead of mirroring CPU-only CI.",
    )
    parser.add_argument(
        "--diff-base",
        default=None,
        help="Optional git ref (e.g. origin/master) included in test-diff checks.",
    )
    parser.add_argument(
        "--skip-nbmake",
        action="store_true",
        help="Skip pytest --nbmake notebooks",
    )
    parser.add_argument(
        "--codacy",
        action="store_true",
        help="Upload coverage.xml to Codacy (needs CODACY_PROJECT_TOKEN)",
    )
    parser.add_argument(
        "--skip-test-diff-check",
        action="store_true",
        help="Skip checking that src/, scripts/, or tools/ Python changes include tests/ changes.",
    )
    parser.add_argument(
        "--warn-test-seconds",
        type=float,
        default=DEFAULT_WARN_TEST_SECONDS,
        help=(
            "Warn on stderr if full-suite --no-cov unit tests exceed this many "
            "seconds (0 disables)."
        ),
    )
    parser.add_argument(
        "--allow-under-training",
        action="store_true",
        help=(
            "Allow memory-heavy pyright/pytest even when an active local "
            "training job leaves <6 GiB MemAvailable."
        ),
    )
    parser.add_argument(
        "--no-ext4-mirror",
        action="store_true",
        help=(
            "Disable automatic native-ext4 shadow mirroring when running from "
            "a WSL /mnt/* Windows drive mount."
        ),
    )
    args = parser.parse_args(argv)
    if args.fast:
        args.skip_install = True
        args.skip_tests = True
        args.skip_nbmake = True

    source_root = _repo_root()
    os.chdir(source_root)
    python = pathlib.Path(args.python) if args.python else _default_python(source_root)

    if not args.skip_test_diff_check:
        uncovered = find_code_changes_without_tests(
            git_changed_paths(source_root, diff_base=args.diff_base)
        )
        if uncovered:
            listed = ", ".join(uncovered)
            print(
                "Error: Python code changes under src/ or scripts/ have no "
                f"accompanying tests/ Python changes: {listed}\n"
                "Add or update unit tests in tests/ (or pass "
                "--skip-test-diff-check for pure formatting/docstring edits).",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(1)

    if not args.allow_under_training and (
        not args.skip_pyright or not args.skip_tests or not args.skip_nbmake
    ):
        _guard_local_training_ram_pressure()

    from tools.ci import pre_submit_ext4  # noqa: PLC0415

    use_ext4_mirror = pre_submit_ext4.should_use_ext4_mirror(
        source_root,
        no_ext4_mirror=bool(args.no_ext4_mirror),
        has_disk_heavy_step=(
            not args.skip_ruff
            or not args.skip_pyright
            or not args.skip_tests
            or not args.skip_nbmake
        ),
    )
    with contextlib.ExitStack() as stack:
        root = source_root
        if use_ext4_mirror:
            root, sync_mode, n_synced, sync_s = stack.enter_context(
                pre_submit_ext4.synced_ext4_mirror(source_root)
            )
            if root != source_root:
                print(
                    f"[pre-submit] Native ext4 mirror ready: {root} "
                    f"({sync_mode} sync, {n_synced} file(s) in {sync_s:.2f}s)",
                    flush=True,
                )

        base_env = _build_step_env(
            for_tests=False, allow_gpu=bool(args.allow_gpu), root=root
        )
        test_env = _build_step_env(
            for_tests=True, allow_gpu=bool(args.allow_gpu), root=root
        )
        if root != source_root:
            base_env["STEPCOVNET_EXT4_MIRROR_ACTIVE"] = "1"
            test_env["STEPCOVNET_EXT4_MIRROR_ACTIVE"] = "1"

        if not args.skip_install:
            _run_step(
                "Install dependencies",
                [str(python), "-m", "pip", "install", "-e", ".[dev]"],
                cwd=source_root,
                env=base_env,
            )

        if not args.skip_ruff:
            _run_step(
                "Ruff check (ruff check .)",
                [str(python), "-m", "ruff", "check", "."],
                cwd=root,
                env=base_env,
            )
            _run_step(
                "Ruff format check (ruff format --check .)",
                [str(python), "-m", "ruff", "format", "--check", "."],
                cwd=root,
                env=base_env,
            )

        if not args.skip_file_size:
            _run_step(
                "File size soft hints (scripts/audit_file_sizes.py --changed)",
                [str(python), "scripts/audit_file_sizes.py", "--changed"],
                cwd=source_root,
                env=base_env,
            )

        if not args.skip_mock_hygiene:
            _run_step(
                "Mock hygiene AST ratchet (scripts/audit_test_mocks.py)",
                [str(python), "scripts/audit_test_mocks.py"],
                cwd=root,
                env=base_env,
            )

        if not args.skip_pragma_hygiene:
            _run_step(
                "Pragma hygiene ratchet (scripts/audit_pragma_hygiene.py)",
                [str(python), "scripts/audit_pragma_hygiene.py"],
                cwd=root,
                env=base_env,
            )

        if not args.skip_magic_math:
            _run_step(
                "Magic math constant AST gate (scripts/audit_magic_math.py)",
                [str(python), "scripts/audit_magic_math.py"],
                cwd=root,
                env=base_env,
            )

        if not args.skip_workflow_audit:
            _run_step(
                "Workflow security ratchet (scripts/audit_workflows.py)",
                [str(python), "scripts/audit_workflows.py"],
                cwd=root,
                env=base_env,
            )

        if not args.skip_pyright:
            _run_step(
                "Pyright type check",
                [
                    str(python),
                    "-m",
                    "pyright",
                    "--threads",
                    "4",
                    "--pythonpath",
                    str(python),
                ],
                cwd=root,
                env=base_env,
            )

        if not args.skip_tests:
            missing = [
                mod for mod in ("pytest", "torch") if not _has_module(python, mod)
            ]
            if missing:
                print(
                    f"Error: {python} is missing {', '.join(missing)} required for CI-parity "
                    "unit tests.\nRun via ~/stepcovnet-venv-wsl/bin/python (after "
                    "`bash scripts/wsl_ensure_env.sh`) or pass `--python <path>` so PyTorch "
                    "tests are never silently skipped.",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(1)
            has_xdist = _has_module(python, "xdist")
            test_targets = list(args.tests) if args.tests else ["tests/"]
            parallel_targets = (
                not args.tests
                or len(test_targets) > 1
                or any((root / target).is_dir() for target in test_targets)
            )
            pytest_cmd = [str(python), "-m", "pytest"]
            xdist_workers: str | None = None
            if has_xdist and parallel_targets:
                xdist_workers = _resolve_xdist_workers()
                pytest_cmd.extend(["-n", xdist_workers, "--dist=worksteal"])
            elif not has_xdist and parallel_targets:
                print(
                    "[warn] pytest-xdist not installed; running single-process (install pytest-xdist for CI -n auto parity).",
                    file=sys.stderr,
                    flush=True,
                )
            pytest_cmd.extend(test_targets)
            if not args.tests:
                pytest_cmd.append("--durations=5")
            if args.test_expr:
                pytest_cmd.extend(["-k", str(args.test_expr)])
            changed_src_paths: list[str] = []
            if (
                args.no_cov
                and not args.tests
                and not args.test_expr
                and not args.skip_changed_cov
            ):
                diff_base = args.diff_base or DEFAULT_CHANGED_COV_BASE
                changed_src_paths = find_changed_src_paths(
                    git_changed_paths(source_root, diff_base=diff_base),
                    root=source_root,
                )
            if changed_src_paths:
                from tools.ci import pre_submit_cov  # noqa: PLC0415

                cov_target_paths = pre_submit_cov.expand_with_reverse_importers(
                    changed_src_paths, root=source_root
                )
                cov_tmp = pathlib.Path(
                    stack.enter_context(
                        tempfile.TemporaryDirectory(prefix="stepcovnet_changed_cov_")
                    )
                )
                cov_cfg = _write_changed_cov_config(cov_tmp, cov_target_paths)
                pytest_cmd.extend(
                    [
                        "--override-ini=addopts=-v --tb=short --import-mode=importlib",
                        f"--cov-config={cov_cfg}",
                    ]
                )
                for cov_dir in _changed_cov_dirs(cov_target_paths):
                    pytest_cmd.append(f"--cov={cov_dir}")
                pytest_cmd.extend(
                    [
                        "--cov-branch",
                        "--cov-report=term-missing",
                        "--cov-fail-under=100",
                    ]
                )
                n_rev = len(cov_target_paths) - len(changed_src_paths)
                print(
                    f"[pre-submit] Targeted 100% coverage gate enabled for "
                    f"{len(cov_target_paths)} file(s) "
                    f"({len(changed_src_paths)} changed, "
                    f"{n_rev} reverse importer(s)): "
                    f"{', '.join(changed_src_paths)}",
                    flush=True,
                )
            elif args.no_cov:
                pytest_cmd.append("--no-cov")
            else:
                if "COVERAGE_FILE" not in test_env:
                    cov_run_tmp = pathlib.Path(
                        stack.enter_context(
                            tempfile.TemporaryDirectory(prefix="stepcovnet_cov_")
                        )
                    )
                    test_env["COVERAGE_FILE"] = str(cov_run_tmp / ".coverage")
                pytest_cmd.extend(["--cov-report=term", "--cov-report=xml"])
            t0 = time.monotonic()
            try:
                _run_step(
                    f"Unit tests ({' '.join(test_targets)})",
                    pytest_cmd,
                    cwd=root,
                    env=test_env,
                )
            except SystemExit as exc:
                if xdist_workers is not None:
                    _print_xdist_failure_diagnosis(
                        workers=xdist_workers,
                        returncode=exc.code,
                    )
                raise
            elapsed = time.monotonic() - t0
            if (
                not args.no_cov
                and root != source_root
                and (root / "coverage.xml").is_file()
            ):
                shutil.copy2(root / "coverage.xml", source_root / "coverage.xml")
            if not args.tests and not args.test_expr and not args.no_cov:
                _run_step(
                    "Coverage ratchet (scripts/audit_coverage_ratchet.py)",
                    [str(python), "scripts/audit_coverage_ratchet.py"],
                    cwd=source_root,
                    env=base_env,
                )
            warn_limit = float(args.warn_test_seconds)
            if (
                not args.tests
                and args.no_cov
                and warn_limit > 0
                and elapsed > warn_limit
            ):
                print(
                    f"[WARN] Unit tests took {elapsed:.1f}s (> {warn_limit:.0f}s budget); "
                    "inspect slowest tests above.",
                    file=sys.stderr,
                    flush=True,
                )
                if _is_wsl_drvfs(root):
                    print(
                        "[HINT] Repo is on WSL /mnt/* (9P/v9fs); run "
                        "`bash scripts/wsl_setup_ext4_workspace.sh` for native ext4 speed.",
                        file=sys.stderr,
                        flush=True,
                    )

        if not args.skip_nbmake:
            if not _has_module(python, "nbmake"):
                print(
                    f"Error: {python} is missing nbmake required for notebook tests "
                    "(pass --skip-nbmake to skip).",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(1)
            _run_step(
                "Notebook tests (pytest --nbmake notebooks --no-cov)",
                [
                    str(python),
                    "-m",
                    "pytest",
                    "--nbmake",
                    "notebooks",
                    "--ignore=notebooks/generate_charts_colab.ipynb",
                    "--no-cov",
                ],
                cwd=root,
                env=test_env,
            )

        if args.codacy:
            token = os.environ.get("CODACY_PROJECT_TOKEN")
            if not token:
                print(
                    "CODACY_PROJECT_TOKEN is not set; skipping Codacy upload.",
                    file=sys.stderr,
                )
            else:
                _run_step(
                    "Codacy coverage upload",
                    [
                        "bash",
                        "-lc",
                        "bash <(curl -Ls https://coverage.codacy.com/get.sh) report -r coverage.xml",
                    ],
                    cwd=source_root,
                    env=base_env,
                )

    print("Pre-submit checks passed.", flush=True)


if __name__ == "__main__":
    main()
