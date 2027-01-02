from __future__ import annotations

import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.release import release_notes_git


class ReleaseNotesGitTest(unittest.TestCase):
    def test_parse_conventional_commit_and_empty_description(self) -> None:
        self.assertEqual(
            release_notes_git.parse_conventional_commit("feat(web): add preview"),
            ("feat", "web", "Add preview"),
        )
        self.assertEqual(
            release_notes_git.parse_conventional_commit("fix!: breaking change"),
            ("breaking", "", "Breaking change"),
        )
        self.assertEqual(
            release_notes_git.parse_conventional_commit("docs: pip install"),
            ("docs", "", "pip install"),
        )
        self.assertEqual(
            release_notes_git.parse_conventional_commit("   "),
            ("other", "", ""),
        )

    def test_default_subprocess_delegation_and_error_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertIsNone(release_notes_git.resolve_commit_sha(root, ""))
            self.assertIsNone(release_notes_git.resolve_commit_sha(root, "-n1"))

            with mock.patch.object(
                release_notes_git.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    ["git"],
                    0,
                    stdout="abcdef1234567\x1fabcdef1\x1ffix: ok\n",
                    stderr="",
                ),
                autospec=True,
            ) as m_run:
                entries = release_notes_git.read_git_log(root, ["HEAD"])
            m_run.assert_called_once()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].subject, "fix: ok")

            with mock.patch.object(
                release_notes_git.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    ["git"], 0, stdout="deadbeef1234567890\n", stderr=""
                ),
                autospec=True,
            ) as m_rev:
                sha = release_notes_git.resolve_commit_sha(root, "HEAD")
            m_rev.assert_called_once()
            self.assertEqual(sha, "deadbeef1234567890")

            with mock.patch.object(
                release_notes_git.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["git"], 1, "", "err"),
                autospec=True,
            ) as m_err:
                self.assertFalse(release_notes_git.is_ancestor(root, "aaa", "bbb"))
                self.assertIsNone(
                    release_notes_git.find_previous_stable_tag(root, "bbb")
                )
            self.assertEqual(m_err.call_count, 2)

    def test_collect_release_assets_msix_and_nightly_suffix(self) -> None:
        valid_hex = "B" * 64
        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = pathlib.Path(tmp)
            msix = assets_dir / "StepCOVNet-nightly-windows-x64.msix"
            msix.write_bytes(b"PK-msix")
            msix.with_suffix(".msix.sha256").write_text(
                f"{valid_hex}  StepCOVNet-nightly-windows-x64.msix\n",
                encoding="utf-8",
            )
            assets = release_notes_git.collect_release_assets(
                assets_dir, channel="nightly"
            )
            self.assertEqual(len(assets), 1)
            self.assertEqual(
                assets[0].platform_label, "Windows (x64) Microsoft Store MSIX"
            )
            self.assertEqual(assets[0].sha256, "b" * 64)


if __name__ == "__main__":
    unittest.main()
