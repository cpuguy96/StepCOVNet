from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import presets


def _write_test_preset(
    presets_dir: pathlib.Path,
    name: str,
    s1_rel: str,
    s2_rel: str,
    *,
    meta_stacker_path: str | None = None,
    kind_planner_path: str | None = None,
    extra_s2: list[dict[str, object]] | None = None,
) -> None:
    presets_dir.mkdir(parents=True, exist_ok=True)
    s2_models: list[dict[str, object]] = [{"path": s2_rel, "weight": 1.0, "sha256": ""}]
    if extra_s2:
        s2_models.extend(extra_s2)
    stage2: dict[str, object] = {"models": s2_models}
    if meta_stacker_path:
        stage2["meta_stacker_path"] = meta_stacker_path
    if kind_planner_path:
        stage2["decoding"] = {"selection_kind_planner_path": kind_planner_path}
    payload = {
        "schema_version": 1,
        "name": name,
        "version": "v2",
        "description": "Test",
        "stage1": {"models": [{"path": s1_rel, "weight": 1.0, "sha256": ""}]},
        "stage2": stage2,
    }
    (presets_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


class PruneSupersededCheckpointsTest(unittest.TestCase):
    def test_prunes_old_release_weights_on_portable_and_preserves_active_imported_custom_and_symlinks(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            root = tmp_p / "portable"
            pdir = root / "app" / "configs" / "generation"
            _write_test_preset(
                pdir,
                "fast",
                "models/release/stage1/new_s1/best.pt",
                "models/release/stage2/new_s2/best.pt",
            )

            active_s1 = root / "models" / "release" / "stage1" / "new_s1" / "best.pt"
            active_s2 = root / "models" / "release" / "stage2" / "new_s2" / "best.pt"
            old_s1 = root / "models" / "release" / "stage1" / "old_s1" / "best.pt"
            old_part = root / "models" / "release" / "stage2" / "old_s2" / "a.part"
            custom_keep = (
                root / "models" / "release" / "stage1" / "custom_old" / "best.pt"
            )
            imported_keep = root / "models" / "imported" / "user_model.pt"
            for p, data in (
                (active_s1, b"active-1"),
                (active_s2, b"active-2"),
                (old_s1, b"superseded-1111"),
                (old_part, b"part-222"),
                (custom_keep, b"custom-333"),
                (imported_keep, b"imported-444"),
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)

            # Symlinked directory inside models/release/ must NEVER be traversed.
            ext_dir = tmp_p / "external_weights"
            ext_dir.mkdir()
            ext_file = ext_dir / "keep.pt"
            ext_file.write_bytes(b"external-keep")
            (root / "models" / "release" / "linked_dir").symlink_to(
                ext_dir, target_is_directory=True
            )

            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                # Non-portable dev checkout is skipped when only_if_portable=True.
                self.assertEqual(
                    desktop_updates.prune_superseded_release_checkpoints(
                        root, only_if_portable=True
                    ),
                    (0, 0),
                )
                self.assertTrue(old_s1.is_file())

                # Mark as bundled portable app via bundle_manifest.json.
                manifest = root / "app" / "bundle_manifest.json"
                manifest.write_text('{"version":"2.1.2"}', encoding="utf-8")

                removed, freed = desktop_updates.prune_superseded_release_checkpoints(
                    root,
                    custom_paths=(str(custom_keep),),
                    only_if_portable=True,
                )
                self.assertEqual(removed, 2)
                self.assertEqual(freed, len(b"superseded-1111") + len(b"part-222"))
                self.assertFalse(old_s1.exists())
                self.assertFalse(old_part.exists())
                self.assertFalse(old_s1.parent.exists())  # empty parent dir pruned
                self.assertTrue(active_s1.is_file())
                self.assertTrue(active_s2.is_file())
                self.assertTrue(custom_keep.is_file())
                self.assertTrue(imported_keep.is_file())
                self.assertTrue(ext_file.is_file())

                # Overlay preset under <root>/presets/ protects its weights too.
                ov_dir = root / "presets"
                ov_s1 = root / "models" / "release" / "stage1" / "ov_s1" / "best.pt"
                ov_s2 = root / "models" / "release" / "stage2" / "ov_s2" / "best.pt"
                for p in (ov_s1, ov_s2):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"overlay-active")
                _write_test_preset(
                    ov_dir,
                    "fast",
                    "models/release/stage1/ov_s1/best.pt",
                    "models/release/stage2/ov_s2/best.pt",
                )
                ov_json = json.loads((ov_dir / "fast.json").read_text(encoding="utf-8"))
                ov_json["version"] = "v3"
                (ov_dir / "fast.json").write_text(json.dumps(ov_json), encoding="utf-8")
                rem_ov, _ = desktop_updates.prune_superseded_release_checkpoints(
                    root, custom_paths=(str(custom_keep),), only_if_portable=True
                )
                self.assertEqual(rem_ov, 2)  # old bundled active_s1 & active_s2 pruned!
                self.assertTrue(ov_s1.is_file())
                self.assertTrue(ov_s2.is_file())
                self.assertFalse(active_s1.exists())
                self.assertFalse(active_s2.exists())

                # Corrupt preset manifest aborts pruning safely without deleting
                # anything.
                (pdir / "broken.json").write_text("{not-json", encoding="utf-8")
                extra_old = root / "models" / "release" / "stage1" / "stale" / "x.pt"
                extra_old.parent.mkdir(parents=True, exist_ok=True)
                extra_old.write_bytes(b"stale")
                self.assertEqual(
                    desktop_updates.prune_superseded_release_checkpoints(
                        root, only_if_portable=True
                    ),
                    (0, 0),
                )
                self.assertTrue(extra_old.is_file())

    def test_prune_edge_cases_meta_stacker_symlinks_nonweights_and_oserrors(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            root = tmp_p / "portable"
            pdir = root / "app" / "configs" / "generation"
            pdir.mkdir(parents=True)
            (root / "app" / "bundle_manifest.json").write_text(
                '{"version":"2.1.2"}', encoding="utf-8"
            )
            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                # Missing models/release dir returns (0, 0).
                self.assertEqual(
                    desktop_updates.prune_superseded_release_checkpoints(root),
                    (0, 0),
                )
                rel_dir = root / "models" / "release"
                rel_dir.mkdir(parents=True)
                # Empty presets dir returns (0, 0).
                self.assertEqual(
                    desktop_updates.prune_superseded_release_checkpoints(root),
                    (0, 0),
                )

                _write_test_preset(
                    pdir,
                    "fast",
                    "models/release/s1.pt",
                    "models/release/s2.pt",
                    meta_stacker_path="models/release/meta.pt",
                    kind_planner_path="models/release/kp.pt",
                    extra_s2=[
                        {"path": "../escape.pt", "weight": 1.0, "sha256": ""},
                        {
                            "path": "models/release/bad_resolve.pt",
                            "weight": 1.0,
                            "sha256": "",
                        },
                    ],
                )
                for name in (
                    "s1.pt",
                    "s2.pt",
                    "meta.pt",
                    "kp.pt",
                    "stat_err.pt",
                    "unlink_err.pt",
                    "res_err.pt",
                    "README.txt",
                ):
                    (rel_dir / name).write_bytes(b"data")
                (rel_dir / "sym_weight.pt").symlink_to(rel_dir / "s1.pt")

                orig_resolve = pathlib.Path.resolve
                orig_stat = pathlib.Path.stat
                orig_unlink = pathlib.Path.unlink

                def _flaky_resolve(
                    self_p: pathlib.Path, strict: bool = False
                ) -> pathlib.Path:
                    if self_p.name in {"bad_resolve.pt", "res_err.pt"}:
                        raise OSError("resolve err")
                    return orig_resolve(self_p, strict=strict)

                def _flaky_stat(
                    self_p: pathlib.Path, *, follow_symlinks: bool = True
                ) -> os.stat_result:
                    if follow_symlinks and self_p.name == "stat_err.pt":
                        raise OSError("stat err")
                    return orig_stat(self_p, follow_symlinks=follow_symlinks)

                def _flaky_unlink(
                    self_p: pathlib.Path, missing_ok: bool = False
                ) -> None:
                    if self_p.name == "unlink_err.pt":
                        raise OSError("unlink err")
                    orig_unlink(self_p, missing_ok=missing_ok)

                with (
                    mock.patch.object(
                        pathlib.Path,
                        "resolve",
                        side_effect=_flaky_resolve,
                        autospec=True,
                    ),
                    mock.patch.object(
                        pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
                    ),
                    mock.patch.object(
                        pathlib.Path,
                        "unlink",
                        side_effect=_flaky_unlink,
                        autospec=True,
                    ),
                ):
                    removed, freed = (
                        desktop_updates.prune_superseded_release_checkpoints(
                            root, custom_paths=("", str(rel_dir / "s1.pt"))
                        )
                    )
                self.assertEqual(removed, 1)  # stat_err.pt unlinked with size 0
                self.assertEqual(freed, 0)
                self.assertTrue((rel_dir / "meta.pt").is_file())
                self.assertTrue((rel_dir / "kp.pt").is_file())
                self.assertTrue((rel_dir / "README.txt").is_file())
                self.assertTrue((rel_dir / "sym_weight.pt").is_symlink())
                self.assertTrue((rel_dir / "unlink_err.pt").is_file())

    def test_prune_preserves_active_learned_verifier_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_root = pathlib.Path(tmp)
            pdir = app_root / "configs" / "generation"
            pdir.mkdir(parents=True, exist_ok=True)
            s1 = app_root / "models" / "release" / "s1.pt"
            s2 = app_root / "models" / "release" / "s2.pt"
            lv = app_root / "models" / "release" / "musicality" / "bt.pt"
            stale = app_root / "models" / "release" / "musicality" / "old_bt.pt"
            for f in (s1, s2, lv, stale):
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"weights")
            (pdir / "btp.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "btp",
                        "version": "v1",
                        "stage1": {"models": [{"path": "models/release/s1.pt"}]},
                        "stage2": {
                            "models": [{"path": "models/release/s2.pt"}],
                            "decoding": {
                                "selection_learned_verifier_path": (
                                    "models/release/musicality/bt.pt"
                                )
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            removed, _bytes = desktop_updates.prune_superseded_release_checkpoints(
                app_root=app_root, only_if_portable=False
            )
            self.assertEqual(removed, 1)
            self.assertTrue(lv.is_file())
            self.assertFalse(stale.is_file())


if __name__ == "__main__":
    unittest.main()
