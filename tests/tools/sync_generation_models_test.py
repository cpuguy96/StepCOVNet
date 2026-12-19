from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from tools import sync_generation_models as sync_mod


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_sample_presets(
    root: pathlib.Path,
    *,
    s1_sha: str,
    s2_sha: str,
    s2_alt_sha: str,
    meta_sha: str,
    s1_alt_sha: str,
) -> pathlib.Path:
    gen_dir = root / "configs" / "generation"
    gen_dir.mkdir(parents=True, exist_ok=True)
    (gen_dir / "default.json").write_text(
        json.dumps({"schema_version": 1, "default": "champion"}),
        encoding="utf-8",
    )
    (gen_dir / "champion.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "champion",
                "version": "v1",
                "stage1": {
                    "models": [
                        {
                            "path": "experiments/colab/s1_a/best.pt",
                            "weight": 1.0,
                            "sha256": s1_sha,
                        }
                    ]
                },
                "stage2": {
                    "models": [
                        {
                            "path": "models_wsl/s2_a/best.pt",
                            "weight": 0.5,
                            "sha256": s2_sha,
                        },
                        {
                            "path": "models_wsl/s2_b/best.pt",
                            "weight": 0.5,
                            "sha256": s2_alt_sha,
                        },
                    ],
                    "meta_stacker_path": "models/selection/meta.pt",
                    "meta_stacker_sha256": meta_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    (gen_dir / "fast.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "fast",
                "version": "v1",
                "stage1": {
                    "models": [
                        {
                            "path": "experiments/colab/s1_a/best.pt",
                            "weight": 0.5,
                            "sha256": s1_sha,
                        },
                        {
                            "path": "experiments/colab/s1_b/best.pt",
                            "weight": 0.5,
                            "sha256": s1_alt_sha,
                        },
                    ]
                },
                "stage2": {
                    "models": [
                        {
                            "path": "models_wsl/s2_a/best.pt",
                            "weight": 1.0,
                            "sha256": s2_sha,
                        }
                    ],
                    "meta_stacker_path": None,
                },
            }
        ),
        encoding="utf-8",
    )
    return gen_dir


class SyncGenerationModelsTest(unittest.TestCase):
    def test_collect_dedupes_across_presets_and_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1_sha = _sha256_bytes(b"s1")
            s2_sha = _sha256_bytes(b"s2")
            s2_alt_sha = _sha256_bytes(b"s2b")
            meta_sha = _sha256_bytes(b"meta")
            alt_sha = _sha256_bytes(b"alt")
            gen_dir = _write_sample_presets(
                root,
                s1_sha=s1_sha,
                s2_sha=s2_sha,
                s2_alt_sha=s2_alt_sha,
                meta_sha=meta_sha,
                s1_alt_sha=alt_sha,
            )

            all_entries = sync_mod.collect_preset_checkpoints(presets_dir=gen_dir)
            self.assertEqual(
                [e.rel_path for e in all_entries],
                [
                    "experiments/colab/s1_a/best.pt",
                    "experiments/colab/s1_b/best.pt",
                    "models/selection/meta.pt",
                    "models_wsl/s2_a/best.pt",
                    "models_wsl/s2_b/best.pt",
                ],
            )
            self.assertEqual(all_entries[0].presets, ("champion", "fast"))

            default_entries = sync_mod.collect_preset_checkpoints(
                ["default"], presets_dir=gen_dir
            )
            self.assertEqual(
                [e.rel_path for e in default_entries],
                [
                    "experiments/colab/s1_a/best.pt",
                    "models/selection/meta.pt",
                    "models_wsl/s2_a/best.pt",
                    "models_wsl/s2_b/best.pt",
                ],
            )

            with self.assertRaises(ValueError):
                sync_mod._normalize_repo_rel_path("../outside.pt")
            with self.assertRaises(ValueError):
                sync_mod._normalize_repo_rel_path("/abs/model.pt")

    def test_verify_push_and_pull_roundtrip_with_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            payloads = {
                "experiments/colab/s1_a/best.pt": b"stage1-a-weights",
                "experiments/colab/s1_b/best.pt": b"stage1-b-weights",
                "models_wsl/s2_a/best.pt": b"stage2-a-weights",
                "models_wsl/s2_b/best.pt": b"stage2-b-weights",
                "models/selection/meta.pt": b"meta-weights",
            }
            _write_sample_presets(
                root,
                s1_sha=_sha256_bytes(payloads["experiments/colab/s1_a/best.pt"]),
                s2_sha=_sha256_bytes(payloads["models_wsl/s2_a/best.pt"]),
                s2_alt_sha=_sha256_bytes(payloads["models_wsl/s2_b/best.pt"]),
                meta_sha=_sha256_bytes(payloads["models/selection/meta.pt"]),
                s1_alt_sha=_sha256_bytes(payloads["experiments/colab/s1_b/best.pt"]),
            )

            # Missing files fail --verify and abort --push before calling rclone.
            self.assertEqual(sync_mod.main(["--verify", "--repo-root", str(root)]), 1)
            with (
                mock.patch.object(
                    sync_mod,
                    "resolve_rclone_binary",
                    return_value="/usr/bin/rclone",
                    autospec=True,
                ),
                mock.patch.object(
                    sync_mod.subprocess, "run", autospec=True
                ) as mock_run,
            ):
                rc = sync_mod.main(["--push", "--repo-root", str(root)])
                self.assertEqual(rc, 1)
                mock_run.assert_not_called()

            # Write valid files -> --verify succeeds and --push passes exact file list.
            for rel, blob in payloads.items():
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(blob)
            self.assertEqual(sync_mod.main(["--verify", "--repo-root", str(root)]), 0)

            seen_files: list[str] = []
            seen_cmds: list[list[str]] = []

            def _fake_rclone(cmd: list[str], **_kwargs: object) -> object:
                seen_cmds.append(list(cmd))
                if cmd[1] == "copy":
                    idx = cmd.index("--files-from-raw") + 1
                    seen_files.extend(
                        pathlib.Path(cmd[idx]).read_text(encoding="utf-8").splitlines()
                    )
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch.object(
                    sync_mod,
                    "resolve_rclone_binary",
                    return_value="/usr/bin/rclone",
                    autospec=True,
                ),
                mock.patch.object(
                    sync_mod.subprocess, "run", side_effect=_fake_rclone, autospec=True
                ),
            ):
                rc_push = sync_mod.main(
                    [
                        "--push",
                        "--repo-root",
                        str(root),
                        "--remote",
                        "gdrive:Test/release_models",
                    ]
                )
            self.assertEqual(rc_push, 0)
            self.assertEqual(seen_files, sorted(payloads))
            self.assertEqual(
                seen_cmds[0], ["/usr/bin/rclone", "mkdir", "gdrive:Test/release_models"]
            )
            self.assertEqual(seen_cmds[1][1], "copy")
            self.assertEqual(seen_cmds[1][2], str(root.resolve()))
            self.assertEqual(seen_cmds[1][3], "gdrive:Test/release_models")

            # Corrupt one local file -> --verify detects SHA_MISMATCH.
            (root / "models/selection/meta.pt").write_bytes(b"corrupted")
            self.assertEqual(sync_mod.main(["--verify", "--repo-root", str(root)]), 1)

            # Simulate --pull restoring all files -> post-pull verification exits 0.
            def _fake_pull(cmd: list[str], **_kwargs: object) -> object:
                for rel, blob in payloads.items():
                    target = root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(blob)
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch.object(
                    sync_mod,
                    "resolve_rclone_binary",
                    return_value="/usr/bin/rclone",
                    autospec=True,
                ),
                mock.patch.object(
                    sync_mod.subprocess, "run", side_effect=_fake_pull, autospec=True
                ),
            ):
                rc_pull = sync_mod.main(["--pull", "--repo-root", str(root)])
            self.assertEqual(rc_pull, 0)


if __name__ == "__main__":
    unittest.main()
