from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools.release import release_notes


def _git(cwd: pathlib.Path, *args: str) -> str:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "Test User")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "Test User")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return res.stdout.strip()


def _commit(repo: pathlib.Path, filename: str, content: str, message: str) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class ParseConventionalCommitTest(unittest.TestCase):
    def test_parses_all_categories_scopes_breaking_and_casing(self) -> None:
        self.assertEqual(
            release_notes.parse_conventional_commit(
                "feat(desktop): add portable uv launcher"
            ),
            ("feat", "desktop", "Add portable uv launcher"),
        )
        self.assertEqual(
            release_notes.parse_conventional_commit("fix(web)!: drop legacy endpoint"),
            ("breaking", "web", "Drop legacy endpoint"),
        )
        self.assertEqual(
            release_notes.parse_conventional_commit("perf: speed up onset inference"),
            ("perf", "", "Speed up onset inference"),
        )
        self.assertEqual(
            release_notes.parse_conventional_commit("fix: handle empty path"),
            ("fix", "", "Handle empty path"),
        )
        self.assertEqual(
            release_notes.parse_conventional_commit("docs(readme): uv bootstrap guide"),
            ("docs", "readme", "uv bootstrap guide"),
        )
        self.assertEqual(
            release_notes.parse_conventional_commit(
                "ci(desktop): schedule nightly cron"
            ),
            ("maintenance", "desktop", "Schedule nightly cron"),
        )
        self.assertEqual(
            release_notes.parse_conventional_commit(
                "misc: unknown conventional prefix"
            ),
            ("other", "", "Unknown conventional prefix"),
        )
        self.assertEqual(
            release_notes.parse_conventional_commit("Plain non-conventional subject"),
            ("other", "", "Plain non-conventional subject"),
        )
        self.assertEqual(
            release_notes.parse_conventional_commit("   "),
            ("other", "", ""),
        )


class CollectCommitsAndAssetsTest(unittest.TestCase):
    def test_collect_commits_for_release_initial_delta_nightly_and_rebuild(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "master")
            c1 = _commit(repo, "a.txt", "1", "feat(desktop): add portable bundle")
            c2 = _commit(repo, "b.txt", "2", "fix(web): repair download link")

            # Initial stable release (no prior tag) uses fallback recent history.
            commits_init, base_init, summary_init = (
                release_notes.collect_commits_for_release(
                    repo, channel="stable", target_sha=c2, max_fallback_commits=10
                )
            )
            self.assertIsNone(base_init)
            self.assertEqual([c.sha for c in commits_init], [c2, c1])
            self.assertIn(c2[:7], summary_init)

            # Legacy stable tag still works when no vX.Y.Z tags exist.
            _git(repo, "tag", "stable", c1)
            commits_delta, base_delta, summary_delta = (
                release_notes.collect_commits_for_release(
                    repo, channel="stable", target_sha=c2
                )
            )
            self.assertEqual(base_delta, c1)
            self.assertEqual([c.sha for c in commits_delta], [c2])
            self.assertIn("previous `stable`", summary_delta)

            # Rebuilding legacy stable on same SHA reports rebuild cleanly.
            commits_s_same, base_s_same, summary_s_same = (
                release_notes.collect_commits_for_release(
                    repo, channel="stable", target_sha=c1
                )
            )
            self.assertEqual(commits_s_same, [])
            self.assertIsNone(base_s_same)
            self.assertIn("no new commits", summary_s_same)

            # Nightly with no nightly tag yet falls back to diff ahead of legacy stable.
            commits_n_vs_s, base_n_vs_s, summary_n_vs_s = (
                release_notes.collect_commits_for_release(
                    repo, channel="nightly", target_sha=c2
                )
            )
            self.assertEqual(base_n_vs_s, c1)
            self.assertEqual([c.sha for c in commits_n_vs_s], [c2])
            self.assertIn("ahead of `stable`", summary_n_vs_s)

            # Versioned semver tags take precedence over legacy stable, skip current target tag,
            # peel annotated tags, and ignore non-semver tags like date-stamped research tags.
            _git(repo, "tag", "-a", "v2.2.0", "-m", "v2.2.0", c1)
            _git(repo, "tag", "v2026.12.17-research", c1)
            _git(repo, "tag", "-a", "v2.2.1", "-m", "v2.2.1", c2)
            commits_ver, base_ver, summary_ver = (
                release_notes.collect_commits_for_release(
                    repo, channel="stable", target_sha=c2
                )
            )
            self.assertEqual(base_ver, c1)
            self.assertEqual([c.sha for c in commits_ver], [c2])
            self.assertIn("Changes since `v2.2.0`", summary_ver)

            # Nightly with no nightly tag prefers latest ancestor vX.Y.Z tag over legacy stable.
            c_n = _commit(repo, "n.txt", "n", "feat: post-2.2.1 nightly")
            commits_n_vs_v, base_n_vs_v, summary_n_vs_v = (
                release_notes.collect_commits_for_release(
                    repo, channel="nightly", target_sha=c_n
                )
            )
            self.assertEqual(base_n_vs_v, c2)
            self.assertEqual([c.sha for c in commits_n_vs_v], [c_n])
            self.assertIn("ahead of `v2.2.1`", summary_n_vs_v)

            # Non-ancestor higher semver tag on a side branch is skipped in favor of ancestor v2.2.0.
            _git(repo, "checkout", "-b", "side", c1)
            c_side = _commit(repo, "side.txt", "s", "feat: side branch")
            _git(repo, "tag", "v9.9.9", c_side)
            _git(repo, "checkout", "master")
            commits_side_skip, base_side_skip, summary_side_skip = (
                release_notes.collect_commits_for_release(
                    repo, channel="stable", target_sha=c2
                )
            )
            self.assertEqual(base_side_skip, c1)
            self.assertEqual([c.sha for c in commits_side_skip], [c2])
            self.assertIn("`v2.2.0`", summary_side_skip)

            # Tag nightly at c_n -> re-running nightly on same SHA reports rebuild.
            _git(repo, "tag", "nightly", c_n)
            commits_same, base_same, summary_same = (
                release_notes.collect_commits_for_release(
                    repo, channel="nightly", target_sha=c_n
                )
            )
            self.assertEqual(commits_same, [])
            self.assertIsNone(base_same)
            self.assertIn("no new commits", summary_same)

            # New commit c3 -> nightly delta against previous nightly tag c_n.
            c3 = _commit(repo, "c.txt", "3", "ci(desktop): run nightly daily")
            commits_n_delta, base_n_delta, summary_n_delta = (
                release_notes.collect_commits_for_release(
                    repo, channel="nightly", target_sha=c3
                )
            )
            self.assertEqual(base_n_delta, c_n)
            self.assertEqual([c.sha for c in commits_n_delta], [c3])
            self.assertIn("previous `nightly`", summary_n_delta)

            # Non-ancestor tag (e.g. force-reset/orphan branch) falls back cleanly on both channels.
            _git(repo, "checkout", "--orphan", "other-root")
            _git(repo, "rm", "-rf", ".")
            c_orphan = _commit(repo, "o.txt", "x", "chore: orphan commit")
            commits_orph, base_orph, _ = release_notes.collect_commits_for_release(
                repo, channel="nightly", target_sha=c_orphan
            )
            self.assertIsNone(base_orph)
            self.assertEqual([c.sha for c in commits_orph], [c_orphan])
            commits_orph_s, base_orph_s, _ = release_notes.collect_commits_for_release(
                repo, channel="stable", target_sha=c_orphan
            )
            self.assertIsNone(base_orph_s)
            self.assertEqual([c.sha for c in commits_orph_s], [c_orphan])

            # Dash-prefixed option-like rev and non-git directory return empty cleanly.
            commits_dash, base_dash, _ = release_notes.collect_commits_for_release(
                repo, channel="stable", target_sha="-n1"
            )
            self.assertEqual(commits_dash, [])
            self.assertIsNone(base_dash)

            non_git = pathlib.Path(tmp) / "not_a_repo"
            non_git.mkdir()
            commits_err, base_err, _ = release_notes.collect_commits_for_release(
                non_git, channel="stable", target_sha="deadbeef"
            )
            self.assertEqual(commits_err, [])
            self.assertIsNone(base_err)

    def test_read_git_log_handles_errors_and_malformed_lines(self) -> None:
        fake_ok = subprocess.CompletedProcess(
            args=["git"],
            returncode=0,
            stdout="\nmalformed-line\n\x1f\x1fmissing-sha\nabcdef1234567\x1fabcdef1\x1ffix: ok\n",
            stderr="",
        )
        fake_err = subprocess.CompletedProcess(
            args=["git"], returncode=128, stdout="", stderr="fatal"
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                release_notes.subprocess, "run", return_value=fake_ok, autospec=True
            ):
                entries = release_notes._read_git_log(pathlib.Path(tmp), ["HEAD"])
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].subject, "fix: ok")
            self.assertEqual(entries[0].short_sha, "abcdef1")

            with mock.patch.object(
                release_notes.subprocess, "run", return_value=fake_err, autospec=True
            ):
                self.assertEqual(
                    release_notes._read_git_log(pathlib.Path(tmp), ["HEAD"]), []
                )
                self.assertIsNone(
                    release_notes._find_previous_stable_tag(
                        pathlib.Path(tmp), "deadbeef"
                    )
                )

            fake_refs_bad = subprocess.CompletedProcess(
                args=["git"], returncode=0, stdout="malformed-line\n", stderr=""
            )
            with mock.patch.object(
                release_notes.subprocess,
                "run",
                return_value=fake_refs_bad,
                autospec=True,
            ):
                self.assertIsNone(
                    release_notes._find_previous_stable_tag(
                        pathlib.Path(tmp), "deadbeef"
                    )
                )

    def test_collect_release_assets_reads_installer_zips_and_validates_sha256(
        self,
    ) -> None:
        valid_hex = "A" * 64
        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = pathlib.Path(tmp)
            win_exe = assets_dir / "StepCOVNet-Setup-windows-x64.exe"
            win_exe.write_bytes(b"MZ-setup")
            win_exe.with_suffix(".exe.sha256").write_text(
                f"{valid_hex}  StepCOVNet-Setup-windows-x64.exe\n",
                encoding="utf-8",
            )
            mac_dmg = assets_dir / "StepCOVNet-macos-arm64.dmg"
            mac_dmg.write_bytes(b"HFS-dmg")
            mac_dmg.with_suffix(".dmg.sha256").write_text(
                f"{valid_hex}  StepCOVNet-macos-arm64.dmg\n",
                encoding="utf-8",
            )
            lin_app = assets_dir / "StepCOVNet-x86_64.AppImage"
            lin_app.write_bytes(b"\x7fELF-app")
            lin_app.with_suffix(".AppImage.sha256").write_text(
                f"{valid_hex}  StepCOVNet-x86_64.AppImage\n",
                encoding="utf-8",
            )
            win_zip = assets_dir / "StepCOVNet-Portable-windows-x64.zip"
            win_zip.write_bytes(b"zip-win")
            win_zip.with_suffix(".zip.sha256").write_text(
                "not-valid-hex|pipe  StepCOVNet-Portable-windows-x64.zip\n",
                encoding="utf-8",
            )
            mac_zip = assets_dir / "StepCOVNet-Portable-macos-arm64.zip"
            mac_zip.write_bytes(b"zip-mac")
            mac_zip.with_suffix(".zip.sha256").write_text("   \n", encoding="utf-8")
            lin_zip = assets_dir / "StepCOVNet-Portable-linux-x64.zip"
            lin_zip.write_bytes(b"zip-lin")

            stable_assets = release_notes.collect_release_assets(
                assets_dir, channel="stable"
            )
            self.assertEqual(len(stable_assets), 6)
            self.assertEqual(stable_assets[0].platform_label, "Windows (x64) Installer")
            self.assertEqual(
                stable_assets[1].platform_label, "macOS (Apple Silicon) Disk Image"
            )
            self.assertEqual(stable_assets[2].platform_label, "Linux (x86_64) AppImage")
            self.assertEqual(stable_assets[0].sha256, "a" * 64)
            self.assertEqual(stable_assets[3].sha256, "")
            self.assertEqual(stable_assets[4].sha256, "")
            self.assertEqual(stable_assets[5].sha256, "")

            self.assertEqual(
                release_notes.collect_release_assets(assets_dir, channel="nightly"), []
            )


class RenderAndCliTest(unittest.TestCase):
    def test_render_stable_and_nightly_with_html_escape_truncation_and_compare(
        self,
    ) -> None:
        assets = [
            release_notes.AssetEntry(
                platform_label="Windows (x64) Installer",
                filename="StepCOVNet-Setup-windows-x64.exe",
                size_bytes=20 * 1024 * 1024,
                sha256="a" * 64,
            ),
            release_notes.AssetEntry(
                platform_label="Linux (x64)",
                filename="StepCOVNet-Portable-linux-x64.zip",
                size_bytes=25 * 1024 * 1024,
                sha256="",
            ),
        ]
        commits = [
            release_notes.CommitEntry(
                "1" * 40, "1111111", "feat(desktop): support <T> & installer"
            ),
            release_notes.CommitEntry("2" * 40, "2222222", "fix: prevent crash"),
            release_notes.CommitEntry("3" * 40, "3333333", "ci: tighten checks"),
        ]
        md_stable = release_notes.render_release_notes(
            channel="stable",
            version="2.1.0",
            target_sha="1" * 40,
            target_branch="master",
            repo="cpuguy96/StepCOVNet",
            assets=assets,
            commits=commits,
            compare_base_sha="0" * 40,
            range_summary="Changes since previous `stable` (`0000000`).",
            max_listed_commits=2,
        )
        self.assertIn("## StepCOVNet Desktop `2.1.0`", md_stable)
        self.assertIn("### Downloads", md_stable)
        self.assertIn(
            "/releases/download/v2.1.0/StepCOVNet-Setup-windows-x64.exe", md_stable
        )
        self.assertIn("20.00 MiB", md_stable)
        self.assertIn("`aaaaaaaaaaaa…`", md_stable)
        self.assertIn("| — |", md_stable)
        self.assertNotIn("SignPath", md_stable)
        self.assertNotIn("CODE_SIGNING_POLICY.md", md_stable)
        self.assertIn("#### Features", md_stable)
        self.assertIn("- **desktop:** Support &lt;T&gt; &amp; installer", md_stable)
        self.assertIn("#### Bug Fixes", md_stable)
        self.assertIn("- Prevent crash", md_stable)
        self.assertIn("1 additional commit(s)", md_stable)
        self.assertIn("**Full Changelog:**", md_stable)

        md_nightly = release_notes.render_release_notes(
            channel="nightly",
            version="2.1.0",
            target_sha="1" * 40,
            target_branch="master",
            repo="cpuguy96/StepCOVNet",
            assets=[],
            commits=[],
            compare_base_sha=None,
            range_summary="Rebuilt assets.",
        )
        self.assertIn("## StepCOVNet Nightly (`2.1.0` · `1111111`)", md_nightly)
        self.assertIn("StepCOVNet-Setup-nightly-windows-x64.exe", md_nightly)
        self.assertNotIn("### Downloads", md_nightly)
        self.assertNotIn("**Full Changelog:**", md_nightly)

    def test_main_cli_resolves_head_writes_file_stdout_and_module_entrypoint(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            repo = tmp_p / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "master")
            sha = _commit(repo, "a.txt", "1", "feat(desktop): add windows installer")
            assets_dir = tmp_p / "assets"
            assets_dir.mkdir()
            (assets_dir / "StepCOVNet-Setup-windows-x64.exe").write_bytes(b"MZ")
            out_md = tmp_p / "out" / "notes.md"
            listing_json = tmp_p / "listing.json"
            listing_json.write_text(
                json.dumps(
                    {
                        "locales": {
                            "en-us": {
                                "description": "Clean description.",
                                "features": ["Play Along stage"],
                                "release_notes": {
                                    "2.1.0": "Fresh desktop workspace with artwork editing."
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            rc = release_notes.main(
                [
                    "--channel",
                    "stable",
                    "--version",
                    "2.1.0",
                    "--target-sha",
                    "HEAD",
                    "--repo-root",
                    str(repo),
                    "--assets-dir",
                    str(assets_dir),
                    "--store-listing",
                    str(listing_json),
                    "--output",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            written = out_md.read_text(encoding="utf-8")
            self.assertIn("StepCOVNet Desktop `2.1.0`", written)
            self.assertIn("### Highlights", written)
            self.assertIn("Fresh desktop workspace with artwork editing.", written)
            self.assertIn(sha, written)
            self.assertIn("StepCOVNet-Setup-windows-x64.exe", written)

            # Missing --store-listing file on stable gracefully omits Highlights.
            stdout_missing = io.StringIO()
            with contextlib.redirect_stdout(stdout_missing):
                rc_miss = release_notes.main(
                    [
                        "--channel",
                        "stable",
                        "--version",
                        "2.1.0",
                        "--target-sha",
                        sha,
                        "--repo-root",
                        str(repo),
                        "--store-listing",
                        str(tmp_p / "does_not_exist.json"),
                    ]
                )
            self.assertEqual(rc_miss, 0)
            self.assertNotIn("### Highlights", stdout_missing.getvalue())

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc2 = release_notes.main(
                    [
                        "--channel",
                        "nightly",
                        "--version",
                        "2.1.0",
                        "--target-sha",
                        sha,
                        "--repo-root",
                        str(repo),
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertIn("StepCOVNet Nightly", stdout.getvalue())

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.release.release_notes",
                    "--channel",
                    "stable",
                    "--version",
                    "2.1.0",
                    "--target-sha",
                    sha,
                    "--repo-root",
                    str(repo),
                ],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Summary of Changes", proc.stdout)
