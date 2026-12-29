from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
from unittest import mock

from tools.ci import install_git_hooks


def test_ensure_hooks_installed_missing_check_and_install(capsys) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        assert install_git_hooks.ensure_hooks_installed(root, check_only=True) is False
        assert "Missing tracked hook file" in capsys.readouterr().err

        hook = root / "scripts" / "git_hooks" / "pre-push"
        hook.parent.mkdir(parents=True)
        hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        hook.chmod(0o644)
        commit_msg = hook.parent / "commit-msg"
        commit_msg.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        commit_msg.chmod(0o644)
        post_commit = hook.parent / "post-commit"
        post_commit.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        post_commit.chmod(0o644)

        with mock.patch.object(
            install_git_hooks.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 1, "", ""),
            autospec=True,
        ):
            assert (
                install_git_hooks.ensure_hooks_installed(root, check_only=True) is False
            )
            assert "not configured" in capsys.readouterr().err

        hook.chmod(0o755)
        if os.name != "nt":
            with mock.patch.object(
                install_git_hooks.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, "scripts/git_hooks\n", ""
                ),
                autospec=True,
            ):
                assert (
                    install_git_hooks.ensure_hooks_installed(root, check_only=True)
                    is False
                )
                assert "not configured" in capsys.readouterr().err

        commit_msg.chmod(0o755)
        post_commit.chmod(0o755)
        with mock.patch.object(
            install_git_hooks.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, "scripts/git_hooks\n", ""),
            autospec=True,
        ):
            assert (
                install_git_hooks.ensure_hooks_installed(root, check_only=True) is True
            )
            assert "Git hooks active" in capsys.readouterr().out

        commit_msg.chmod(0o644)
        with mock.patch.object(
            install_git_hooks.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 1, "", ""),
                subprocess.CompletedProcess([], 1, "", "git config failed"),
            ],
            autospec=True,
        ):
            assert install_git_hooks.ensure_hooks_installed(root) is False
            assert "git config failed" in capsys.readouterr().err

        with mock.patch.object(
            install_git_hooks.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 1, "", ""),
                subprocess.CompletedProcess([], 0, "", ""),
            ],
            autospec=True,
        ):
            assert install_git_hooks.ensure_hooks_installed(root) is True
            assert os.access(hook, os.X_OK)
            assert os.access(commit_msg, os.X_OK)
            assert "Installed tracked git hooks" in capsys.readouterr().out

        with mock.patch.object(
            install_git_hooks,
            "ensure_hooks_installed",
            return_value=True,
            autospec=True,
        ):
            assert install_git_hooks.main(["--check"]) == 0
