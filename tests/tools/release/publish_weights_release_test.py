from __future__ import annotations

import hashlib
import io
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.release import publish_weights_release


def _make_repo(root: pathlib.Path, *, mismatch: bool = False) -> dict[str, str]:
    pdir = root / "configs" / "generation"
    pdir.mkdir(parents=True)
    s1_rel = "models/release/stage1/r1/best.pt"
    s2_rel = "models/release/stage2/r2/best.pt"
    s1_bytes = b"stage1-checkpoint"
    s2_bytes = b"stage2-checkpoint"
    (root / s1_rel).parent.mkdir(parents=True, exist_ok=True)
    (root / s2_rel).parent.mkdir(parents=True, exist_ok=True)
    (root / s1_rel).write_bytes(s1_bytes)
    (root / s2_rel).write_bytes(s2_bytes)
    s1_sha = "0" * 64 if mismatch else hashlib.sha256(s1_bytes).hexdigest()
    s2_sha = hashlib.sha256(s2_bytes).hexdigest()
    (pdir / "fast.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "fast",
                "version": "v1",
                "description": "Fast",
                "stage1": {
                    "models": [{"path": s1_rel, "weight": 1.0, "sha256": s1_sha}]
                },
                "stage2": {
                    "models": [{"path": s2_rel, "weight": 1.0, "sha256": s2_sha}]
                },
            }
        ),
        encoding="utf-8",
    )
    return {s1_rel: s1_sha, s2_rel: s2_sha}


class PublishWeightsReleaseTest(unittest.TestCase):
    def test_resolve_gh_binary_paths_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_gh = pathlib.Path(tmp) / "gh"
            fake_gh.write_text("#!/bin/sh\n", encoding="utf-8")

            with mock.patch.object(
                publish_weights_release.shutil,
                "which",
                return_value="/usr/bin/gh",
                autospec=True,
            ):
                self.assertEqual(
                    publish_weights_release.resolve_gh_binary("gh"), "/usr/bin/gh"
                )
                self.assertEqual(
                    publish_weights_release.resolve_gh_binary(), "/usr/bin/gh"
                )

            with mock.patch.object(
                publish_weights_release.shutil,
                "which",
                return_value=None,
                autospec=True,
            ):
                self.assertEqual(
                    publish_weights_release.resolve_gh_binary(str(fake_gh)),
                    str(fake_gh),
                )
                with self.assertRaises(FileNotFoundError):
                    publish_weights_release.resolve_gh_binary(str(fake_gh) + "_missing")

                with mock.patch.object(
                    pathlib.Path,
                    "is_file",
                    return_value=True,
                    autospec=True,
                ):
                    self.assertIn("gh.exe", publish_weights_release.resolve_gh_binary())
                with (
                    mock.patch.object(
                        pathlib.Path, "is_file", return_value=False, autospec=True
                    ),
                    self.assertRaisesRegex(FileNotFoundError, "GitHub CLI"),
                ):
                    publish_weights_release.resolve_gh_binary()

    def test_collect_stage_and_publish_dry_run_and_create_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "repo"
            _make_repo(root)

            assets = publish_weights_release.collect_verified_weight_assets(
                repo_root=root, preset_names=["fast"]
            )
            self.assertEqual(len(assets), 2)
            self.assertEqual(
                assets[0].asset_name, "models--release--stage1--r1--best.pt"
            )

            # Stage with hardlink + fallback copy2 when hardlink fails.
            stage_dir = pathlib.Path(tmp) / "stage"
            with mock.patch.object(
                pathlib.Path,
                "hardlink_to",
                side_effect=OSError("cross-device"),
                autospec=True,
            ):
                staged, manifest = publish_weights_release.stage_assets_for_upload(
                    assets, stage_dir, repo_root=root, preset_names=["fast"]
                )
            self.assertEqual(len(staged), 4)
            self.assertTrue((stage_dir / "preset--fast.json").is_file())
            self.assertTrue(manifest.is_file())
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(data["assets"]), 2)
            self.assertIn("/releases/download/weights", data["base_url"])
            self.assertIn("LICENSE-WEIGHTS", data["license"])
            self.assertTrue(data["license_url"].endswith("/blob/HEAD/LICENSE-WEIGHTS"))
            self.assertIn("fast", data["presets"])

            # LICENSE-WEIGHTS is staged automatically when present in repo_root.
            (root / "LICENSE-WEIGHTS").write_text(
                "Non-commercial weights notice\n", encoding="utf-8"
            )
            stage_dir_lic = pathlib.Path(tmp) / "stage_lic"
            staged_lic, _ = publish_weights_release.stage_assets_for_upload(
                assets, stage_dir_lic, repo_root=root, preset_names=["fast"]
            )
            self.assertEqual(len(staged_lic), 5)
            self.assertTrue((stage_dir_lic / "LICENSE-WEIGHTS").is_file())
            self.assertEqual(data["presets"]["fast"]["asset_name"], "preset--fast.json")
            self.assertEqual(data["presets"]["fast"]["version"], "v1")
            self.assertEqual(
                data["presets"]["fast"]["sha256"],
                hashlib.sha256(
                    (stage_dir / "preset--fast.json").read_bytes()
                ).hexdigest(),
            )
            self.assertIsInstance(
                data["presets"]["fast"]["required_capabilities"], list
            )

            # Dry-run CLI succeeds without calling gh.
            stdout = io.StringIO()
            with mock.patch("sys.stdout", stdout):
                rc = publish_weights_release.main(
                    ["--repo-root", str(root), "--preset", "fast", "--dry-run"]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Verified (dry-run) 2 checkpoints", stdout.getvalue())

            # Full publish creates release if absent and uploads flat files.
            seen_cmds: list[list[str]] = []

            def _fake_run(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                if cmd[1:3] == ["release", "view"]:
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=1, stdout="", stderr="not found"
                    )
                if cmd[0] == "wslpath":
                    return subprocess.CompletedProcess(
                        args=cmd,
                        returncode=0,
                        stdout="C:\\staged\\" + pathlib.Path(cmd[-1]).name + "\n",
                        stderr="",
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            orig_is_dir_pub = pathlib.Path.is_dir

            def _with_mnt_c(self_p: pathlib.Path) -> bool:
                if str(self_p) == "/mnt/c/Users":
                    return True
                return orig_is_dir_pub(self_p)

            with (
                mock.patch.object(
                    publish_weights_release,
                    "resolve_gh_binary",
                    return_value="/usr/bin/gh.exe",
                    autospec=True,
                ),
                mock.patch.object(
                    pathlib.Path, "is_dir", side_effect=_with_mnt_c, autospec=True
                ),
                mock.patch.object(
                    publish_weights_release.subprocess,
                    "run",
                    side_effect=_fake_run,
                    autospec=True,
                ),
            ):
                published = publish_weights_release.publish_weights_release(
                    repo_root=root, preset_names=["fast"]
                )
            self.assertEqual(len(published), 2)
            self.assertEqual(list((root / "models").glob(".publish_stage_*")), [])
            self.assertTrue(any(c[1:3] == ["release", "create"] for c in seen_cmds))
            create_cmd = next(c for c in seen_cmds if c[1:3] == ["release", "create"])
            notes_val = create_cmd[create_cmd.index("--notes") + 1]
            self.assertIn("LICENSE-WEIGHTS", notes_val)
            upload_cmd = next(c for c in seen_cmds if c[1:3] == ["release", "upload"])
            self.assertIn("--clobber", upload_cmd)

    def test_error_paths_mismatch_create_fail_and_upload_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "bad_repo"
            _make_repo(root, mismatch=True)
            with self.assertRaisesRegex(ValueError, "SHA_MISMATCH"):
                publish_weights_release.collect_verified_weight_assets(repo_root=root)

            good_root = pathlib.Path(tmp) / "good_repo"
            _make_repo(good_root)

            def _fail_create(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                if cmd[1:3] == ["release", "view"]:
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=1, stdout="", stderr="auth expired"
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout="", stderr="denied"
                )

            with (
                mock.patch.object(
                    publish_weights_release,
                    "resolve_gh_binary",
                    return_value="/usr/bin/gh",
                    autospec=True,
                ),
                mock.patch.object(
                    publish_weights_release.subprocess,
                    "run",
                    side_effect=_fail_create,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "auth expired"),
            ):
                publish_weights_release.publish_weights_release(repo_root=good_root)

            def _fail_edit(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                if cmd[1:3] == ["release", "view"]:
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="ok", stderr=""
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout="", stderr="edit denied"
                )

            with (
                mock.patch.object(
                    publish_weights_release,
                    "resolve_gh_binary",
                    return_value="/usr/bin/gh",
                    autospec=True,
                ),
                mock.patch.object(
                    publish_weights_release.subprocess,
                    "run",
                    side_effect=_fail_edit,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "release edit"),
            ):
                publish_weights_release.publish_weights_release(repo_root=good_root)

            def _fail_upload(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "wslpath":
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="C:\\staged\\file\n", stderr=""
                    )
                if cmd[1:3] in (["release", "view"], ["release", "edit"]):
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="ok", stderr=""
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout="", stderr="upload error"
                )

            orig_is_dir_err = pathlib.Path.is_dir

            def _with_mnt_c_err(self_p: pathlib.Path) -> bool:
                if str(self_p) == "/mnt/c/Users":
                    return True
                return orig_is_dir_err(self_p)

            with (
                mock.patch.object(
                    publish_weights_release,
                    "resolve_gh_binary",
                    return_value="/usr/bin/gh.exe",
                    autospec=True,
                ),
                mock.patch.object(
                    pathlib.Path, "is_dir", side_effect=_with_mnt_c_err, autospec=True
                ),
                mock.patch.object(
                    publish_weights_release.subprocess,
                    "run",
                    side_effect=_fail_upload,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "release upload"),
            ):
                publish_weights_release.publish_weights_release(repo_root=good_root)
            self.assertEqual(
                list((good_root / "models").glob(".publish_stage_*")),
                [],
            )

            # Native POSIX gh (non-.exe) uses standard temp dir and POSIX paths,
            # and updates release notes via gh release edit when release exists.
            edit_cmds: list[list[str]] = []

            def _ok_existing(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                edit_cmds.append(list(cmd))
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with (
                mock.patch.object(
                    publish_weights_release,
                    "resolve_gh_binary",
                    return_value="/usr/bin/gh",
                    autospec=True,
                ),
                mock.patch.object(
                    publish_weights_release.subprocess,
                    "run",
                    side_effect=_ok_existing,
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    len(
                        publish_weights_release.publish_weights_release(
                            repo_root=good_root, preset_names=["fast"]
                        )
                    ),
                    2,
                )
            edit_cmd = next(c for c in edit_cmds if c[1:3] == ["release", "edit"])
            self.assertIn("LICENSE-WEIGHTS", edit_cmd[edit_cmd.index("--notes") + 1])

            # gh.exe without /mnt/c/Users falls back to default tempfile dir.
            orig_is_dir = pathlib.Path.is_dir

            def _no_mnt_c(self_p: pathlib.Path) -> bool:
                if str(self_p) == "/mnt/c/Users":
                    return False
                return orig_is_dir(self_p)

            def _ok_exe_run(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "wslpath":
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="C:\\tmp\\file\n", stderr=""
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with (
                mock.patch.object(
                    publish_weights_release,
                    "resolve_gh_binary",
                    return_value="/usr/bin/gh.exe",
                    autospec=True,
                ),
                mock.patch.object(
                    pathlib.Path, "is_dir", side_effect=_no_mnt_c, autospec=True
                ),
                mock.patch.object(
                    publish_weights_release.subprocess,
                    "run",
                    side_effect=_ok_exe_run,
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    len(
                        publish_weights_release.publish_weights_release(
                            repo_root=good_root, preset_names=["fast"]
                        )
                    ),
                    2,
                )

            # Duplicate flattened asset names fail loudly.
            dup_root = pathlib.Path(tmp) / "dup_repo"
            pdir_dup = dup_root / "configs" / "generation"
            pdir_dup.mkdir(parents=True)
            for rel, payload in (
                ("models/a/b.pt", b"one"),
                ("models--a/b.pt", b"two"),
            ):
                p = dup_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)
            (pdir_dup / "fast.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "fast",
                        "version": "v1",
                        "description": "Dup",
                        "stage1": {
                            "models": [
                                {
                                    "path": "models/a/b.pt",
                                    "weight": 1.0,
                                    "sha256": hashlib.sha256(b"one").hexdigest(),
                                }
                            ]
                        },
                        "stage2": {
                            "models": [
                                {
                                    "path": "models--a/b.pt",
                                    "weight": 1.0,
                                    "sha256": hashlib.sha256(b"two").hexdigest(),
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate flattened asset name"):
                publish_weights_release.collect_verified_weight_assets(
                    repo_root=dup_root, preset_names=["fast"]
                )

            # Partial --preset live upload is blocked when other presets exist.
            champ_payload = json.loads(
                (good_root / "configs" / "generation" / "fast.json").read_text(
                    encoding="utf-8"
                )
            )
            champ_payload["name"] = "champion"
            (good_root / "configs" / "generation" / "champion.json").write_text(
                json.dumps(champ_payload),
                encoding="utf-8",
            )
            (good_root / "configs" / "generation" / "default.json").write_text(
                json.dumps({"preset": "champion"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "partial --preset live upload"):
                publish_weights_release.publish_weights_release(
                    repo_root=good_root, preset_names=["fast"]
                )
            # Passing ["default", "fast"] resolves "default" -> "champion" when staging.
            assets_all = publish_weights_release.collect_verified_weight_assets(
                repo_root=good_root, preset_names=["default", "fast"]
            )
            stage_alias_dir = pathlib.Path(tmp) / "stage_alias"
            staged_alias, alias_manifest_path = (
                publish_weights_release.stage_assets_for_upload(
                    assets_all,
                    stage_alias_dir,
                    repo="owner/repo",
                    tag="weights",
                    repo_root=good_root,
                    preset_names=["default", "fast"],
                )
            )
            alias_manifest = json.loads(alias_manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(alias_manifest["presets"].keys()),
                ["champion", "fast"],
            )
            self.assertIn("preset--champion.json", [p.name for p in staged_alias])
            self.assertIn("preset--fast.json", [p.name for p in staged_alias])

            # repo_root=None omits presets metadata; nonexistent preset_name skips missing json.
            staged_no_root, no_root_manifest_p = (
                publish_weights_release.stage_assets_for_upload(
                    assets_all,
                    pathlib.Path(tmp) / "stage_no_root",
                    repo="owner/repo",
                    tag="weights",
                )
            )
            no_root_manifest = json.loads(
                no_root_manifest_p.read_text(encoding="utf-8")
            )
            self.assertNotIn("presets", no_root_manifest)
            self.assertTrue(staged_no_root)
            _, missing_preset_manifest_p = (
                publish_weights_release.stage_assets_for_upload(
                    assets_all,
                    pathlib.Path(tmp) / "stage_missing_preset",
                    repo="owner/repo",
                    tag="weights",
                    repo_root=good_root,
                    preset_names=["nonexistent"],
                )
            )
            self.assertNotIn(
                "presets",
                json.loads(missing_preset_manifest_p.read_text(encoding="utf-8")),
            )
            # Dry-run subset remains allowed for verification.
            self.assertEqual(
                len(
                    publish_weights_release.publish_weights_release(
                        repo_root=good_root, preset_names=["fast"], dry_run=True
                    )
                ),
                2,
            )

            # wslpath failure for Windows gh.exe raises loudly instead of passing POSIX paths.
            with (
                mock.patch.object(
                    publish_weights_release.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="wslpath error"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "wslpath -w failed"),
            ):
                publish_weights_release._to_cli_path(
                    pathlib.Path("/tmp/a.pt"), gh_bin="/usr/bin/gh.exe"
                )


if __name__ == "__main__":
    unittest.main()
