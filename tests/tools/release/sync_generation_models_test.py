from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.release import sync_generation_models as sync_mod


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
        json.dumps({"schema_version": 1, "preset": "champion"}),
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
            self.assertIn("--no-traverse", seen_cmds[1])
            self.assertNotIn("--fast-list", seen_cmds[1])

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

    def test_sync_generation_models_edge_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # _repo_root, empty path, conflicting sha256, duplicate same sha256, no sha check,
            # empty preset dir, dry-run, mkdir failure, resolve_rclone_binary branches.
            self.assertTrue(sync_mod._repo_root().is_dir())
            with self.assertRaises(ValueError):
                sync_mod._normalize_repo_rel_path("   ")
            gen_dir = root / "configs" / "generation"
            gen_dir.mkdir(parents=True)
            self.assertEqual(sync_mod.main(["--repo-root", str(root)]), 0)
            with self.assertRaises(FileNotFoundError):
                sync_mod._load_preset_manifest_json("default", presets_dir=gen_dir)
            with self.assertRaises(FileNotFoundError):
                sync_mod._load_preset_manifest_json("missing", presets_dir=gen_dir)
            (gen_dir / "bad.json").write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                sync_mod._load_preset_manifest_json("bad", presets_dir=gen_dir)
            (gen_dir / "bad.json").unlink()
            p_a = gen_dir / "a.json"
            p_b = gen_dir / "b.json"
            p_a.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "a",
                        "version": "v1",
                        "stage1": {
                            "models": [
                                {"path": "m/x.pt", "weight": 1.0, "sha256": "aaa"}
                            ]
                        },
                        "stage2": {
                            "models": [
                                {"path": "m/y.pt", "weight": 1.0, "sha256": "bbb"}
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            p_b.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "b",
                        "version": "v1",
                        "stage1": {
                            "models": [
                                {"path": "m/x.pt", "weight": 1.0, "sha256": "ccc"}
                            ]
                        },
                        "stage2": {
                            "models": [
                                {"path": "m/y.pt", "weight": 1.0, "sha256": "bbb"}
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                sync_mod.collect_preset_checkpoints(presets_dir=gen_dir)

            entry = sync_mod.CheckpointEntry(
                rel_path="m/x.pt", sha256="aaa", presets=("a",)
            )
            (root / "m").mkdir()
            (root / "m" / "x.pt").write_bytes(b"data")
            res_nosh = sync_mod.verify_local_checkpoints(
                [entry], repo_root=root, check_sha256=False
            )
            self.assertEqual(res_nosh[0].status, "OK")

            with self.assertRaises(ValueError):
                sync_mod.run_rclone_transfer(
                    direction="sideways",
                    entries=[entry],
                    repo_root=root,
                    remote="r:",
                    rclone_bin="rclone",
                )
            self.assertEqual(
                sync_mod.run_rclone_transfer(
                    direction="push",
                    entries=[],
                    repo_root=root,
                    remote="r:",
                    rclone_bin="rclone",
                ),
                0,
            )
            with mock.patch.object(
                sync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 9),
                autospec=True,
            ):
                self.assertEqual(
                    sync_mod.run_rclone_transfer(
                        direction="push",
                        entries=[entry],
                        repo_root=root,
                        remote="r:",
                        rclone_bin="rclone",
                    ),
                    9,
                )
            with mock.patch.object(
                sync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0),
                autospec=True,
            ):
                self.assertEqual(
                    sync_mod.run_rclone_transfer(
                        direction="pull",
                        entries=[entry],
                        repo_root=root,
                        remote="r:",
                        rclone_bin="rclone",
                        dry_run=True,
                    ),
                    0,
                )
            # resolve_rclone_binary branches.
            bin_file = root / "fake_rclone"
            bin_file.write_text("", encoding="utf-8")
            with mock.patch.object(
                sync_mod.shutil, "which", return_value=str(bin_file), autospec=True
            ):
                self.assertEqual(
                    sync_mod.resolve_rclone_binary("rclone"), str(bin_file)
                )
                self.assertEqual(sync_mod.resolve_rclone_binary(), str(bin_file))
            with mock.patch.object(
                sync_mod.shutil, "which", return_value=None, autospec=True
            ):
                self.assertEqual(
                    sync_mod.resolve_rclone_binary(str(bin_file)), str(bin_file)
                )
                with self.assertRaises(FileNotFoundError):
                    sync_mod.resolve_rclone_binary(str(root / "no_bin"))
                with mock.patch.object(
                    sync_mod.pathlib.Path, "home", return_value=root, autospec=True
                ):
                    with self.assertRaises(FileNotFoundError):
                        sync_mod.resolve_rclone_binary()
                    local_bin = root / ".local" / "bin" / "rclone"
                    local_bin.parent.mkdir(parents=True)
                    local_bin.write_text("", encoding="utf-8")
                    self.assertEqual(sync_mod.resolve_rclone_binary(), str(local_bin))
            # Pull dry_run exits cleanly without verifying.
            p_b.unlink()
            with (
                mock.patch.object(
                    sync_mod,
                    "resolve_rclone_binary",
                    return_value="rclone",
                    autospec=True,
                ),
                mock.patch.object(
                    sync_mod, "run_rclone_transfer", return_value=0, autospec=True
                ),
            ):
                self.assertEqual(
                    sync_mod.main(["--pull", "--dry-run", "--repo-root", str(root)]), 0
                )
            # Duplicate owner in same preset hits 120->122; push rc=0 prints completion.
            (root / "m" / "z.pt").write_bytes(b"z")
            (root / "m" / "w.pt").write_bytes(b"w")
            z_sha = _sha256_bytes(b"z")
            w_sha = _sha256_bytes(b"w")
            dup_p = gen_dir / "dup.json"
            dup_p.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "dup",
                        "version": "v1",
                        "stage1": {
                            "models": [
                                {"path": "m/z.pt", "weight": 0.5, "sha256": z_sha},
                                {"path": "m/z.pt", "weight": 0.5, "sha256": z_sha},
                            ]
                        },
                        "stage2": {
                            "models": [
                                {"path": "m/w.pt", "weight": 1.0, "sha256": w_sha}
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            entries_dup = sync_mod.collect_preset_checkpoints(
                ["dup"], presets_dir=gen_dir
            )
            self.assertEqual(len(entries_dup), 2)

            # Collect and deduplicate stage2.decoding.selection_kind_planner_path.
            kp_sha = _sha256_bytes(b"kp")
            lv_sha = _sha256_bytes(b"lv")
            kp_p = gen_dir / "kp.json"
            kp_p.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "kp",
                        "version": "v1",
                        "stage1": {
                            "models": [
                                {"path": "m/z.pt", "weight": 1.0, "sha256": z_sha}
                            ]
                        },
                        "stage2": {
                            "models": [
                                {"path": "m/w.pt", "weight": 1.0, "sha256": w_sha}
                            ],
                            "kind_planner_sha256": kp_sha,
                            "learned_verifier_sha256": lv_sha,
                            "decoding": {
                                "selection_kind_planner_path": "m/kp.pt",
                                "selection_learned_verifier_path": "m/lv.pt",
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            kp_entries = sync_mod.collect_preset_checkpoints(
                ["kp"], presets_dir=gen_dir
            )
            self.assertEqual(
                [(e.rel_path, e.sha256) for e in kp_entries],
                [
                    ("m/kp.pt", kp_sha),
                    ("m/lv.pt", lv_sha),
                    ("m/w.pt", w_sha),
                    ("m/z.pt", z_sha),
                ],
            )
            # Collect multi-model selection_kind_planner_paths with full, short, and missing sha256s.
            kp2_sha = _sha256_bytes(b"kp2")
            kp_multi_p = gen_dir / "kp_multi.json"
            kp_multi_p.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "kp_multi",
                        "version": "v1",
                        "stage1": {
                            "models": [
                                {"path": "m/z.pt", "weight": 1.0, "sha256": z_sha}
                            ]
                        },
                        "stage2": {
                            "models": [
                                {"path": "m/w.pt", "weight": 1.0, "sha256": w_sha}
                            ],
                            "kind_planner_sha256s": [kp_sha, kp2_sha],
                            "decoding": {
                                "selection_kind_planner_paths": [
                                    "m/kp1.pt",
                                    "m/kp2.pt",
                                ],
                                "selection_kind_planner_weights": [0.4, 0.6],
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                [
                    (e.rel_path, e.sha256)
                    for e in sync_mod.collect_preset_checkpoints(
                        ["kp_multi"], presets_dir=gen_dir
                    )
                ],
                [
                    ("m/kp1.pt", kp_sha),
                    ("m/kp2.pt", kp2_sha),
                    ("m/w.pt", w_sha),
                    ("m/z.pt", z_sha),
                ],
            )
            kp_short_p = gen_dir / "kp_short.json"
            kp_short_p.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "kp_short",
                        "version": "v1",
                        "stage1": {
                            "models": [
                                {"path": "m/z.pt", "weight": 1.0, "sha256": z_sha}
                            ]
                        },
                        "stage2": {
                            "models": [
                                {"path": "m/w.pt", "weight": 1.0, "sha256": w_sha}
                            ],
                            "kind_planner_sha256s": [kp_sha],
                            "decoding": {
                                "selection_kind_planner_paths": [
                                    "m/kp1.pt",
                                    "m/kp2.pt",
                                ],
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                [
                    (e.rel_path, e.sha256)
                    for e in sync_mod.collect_preset_checkpoints(
                        ["kp_short"], presets_dir=gen_dir
                    )
                ],
                [
                    ("m/kp1.pt", kp_sha),
                    ("m/kp2.pt", ""),
                    ("m/w.pt", w_sha),
                    ("m/z.pt", z_sha),
                ],
            )
            kp_nosha_p = gen_dir / "kp_nosha.json"
            kp_nosha_p.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "kp_nosha",
                        "version": "v1",
                        "stage1": {
                            "models": [
                                {"path": "m/z.pt", "weight": 1.0, "sha256": z_sha}
                            ]
                        },
                        "stage2": {
                            "models": [
                                {"path": "m/w.pt", "weight": 1.0, "sha256": w_sha}
                            ],
                            "decoding": {
                                "selection_kind_planner_paths": ["m/kp1.pt"],
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                [
                    (e.rel_path, e.sha256)
                    for e in sync_mod.collect_preset_checkpoints(
                        ["kp_nosha"], presets_dir=gen_dir
                    )
                ],
                [
                    ("m/kp1.pt", ""),
                    ("m/w.pt", w_sha),
                    ("m/z.pt", z_sha),
                ],
            )
            with (
                mock.patch.object(
                    sync_mod,
                    "resolve_rclone_binary",
                    return_value="rclone",
                    autospec=True,
                ),
                mock.patch.object(
                    sync_mod, "run_rclone_transfer", return_value=0, autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as pbuf,
            ):
                self.assertEqual(
                    sync_mod.main(
                        ["--push", "--preset", "dup", "--repo-root", str(root)]
                    ),
                    0,
                )
            self.assertIn("Push complete", pbuf.getvalue())
            with (
                mock.patch.object(
                    sync_mod,
                    "resolve_rclone_binary",
                    return_value="rclone",
                    autospec=True,
                ),
                mock.patch.object(
                    sync_mod, "run_rclone_transfer", return_value=3, autospec=True
                ),
            ):
                self.assertEqual(
                    sync_mod.main(
                        ["--push", "--preset", "dup", "--repo-root", str(root)]
                    ),
                    3,
                )


if __name__ == "__main__":
    unittest.main()
