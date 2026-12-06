#!/usr/bin/env python3
"""Install or verify tracked git hooks (``core.hooksPath = scripts/git_hooks``)."""

from __future__ import annotations

import argparse
import os
import pathlib
import stat
import subprocess
import sys

EXPECTED_HOOKS_PATH = "scripts/git_hooks"


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1]


def ensure_hooks_installed(
    repo_root: pathlib.Path, *, check_only: bool = False
) -> bool:
    """Ensure ``core.hooksPath`` points to ``scripts/git_hooks`` and hooks are +x."""
    hook_file = repo_root / EXPECTED_HOOKS_PATH / "pre-push"
    if not hook_file.is_file():
        print(f"Missing tracked hook file: {hook_file}", file=sys.stderr)
        return False

    cur = subprocess.run(
        ["git", "config", "--get", "core.hooksPath"],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    current_val = cur.stdout.strip() if cur.returncode == 0 else ""

    if check_only:
        ok = current_val == EXPECTED_HOOKS_PATH and (
            os.name == "nt" or os.access(hook_file, os.X_OK)
        )
        if not ok:
            print(
                f"Git hooks not configured (core.hooksPath={current_val!r}, "
                f"expected {EXPECTED_HOOKS_PATH!r}). Run: "
                "python scripts/install_git_hooks.py",
                file=sys.stderr,
            )
        else:
            print(f"Git hooks active: core.hooksPath={current_val}")
        return ok

    mode = hook_file.stat().st_mode
    hook_file.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    res = subprocess.run(
        ["git", "config", "core.hooksPath", EXPECTED_HOOKS_PATH],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        print(res.stderr.strip() or "Failed to set core.hooksPath", file=sys.stderr)
        return False
    print(f"Installed tracked git hooks: core.hooksPath={EXPECTED_HOOKS_PATH}")
    return True


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for installing or checking git hooks."""
    parser = argparse.ArgumentParser(
        description="Configure git core.hooksPath to tracked scripts/git_hooks."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify hook configuration without modifying git config.",
    )
    args = parser.parse_args(argv)
    return 0 if ensure_hooks_installed(_repo_root(), check_only=args.check) else 1


if __name__ == "__main__":
    raise SystemExit(main())
