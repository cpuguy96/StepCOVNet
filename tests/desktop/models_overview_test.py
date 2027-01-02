from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
import time
import types
import unittest
from unittest import mock

import torch

from stepcovnet.desktop import models as desktop_models
from stepcovnet.generator import presets
from tests.desktop import _models_test_helpers as _h


class ModelsOverviewProbeAndDedupTest(unittest.TestCase):
    def test_overview_meta_stacker_kind_planner_invalid_preset_and_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "app"
            cache_dir = pathlib.Path(tmp) / "cache"
            pdir = root / "app" / "configs" / "generation"
            pdir.mkdir(parents=True)

            files = {
                "models/release/s1.pt": b"stage1",
                "models/release/s2a.pt": b"stage2a",
                "models/release/s2b.pt": b"stage2b",
                "models/release/meta.pt": b"meta",
                "models/release/kp.pt": b"kind",
            }
            for rel, data in files.items():
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)

            _h._write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                hashlib.sha256(files["models/release/s1.pt"]).hexdigest(),
                "models/release/s2a.pt",
                "",
                extra_s2_models=[
                    {"path": "models/release/s2b.pt", "weight": 1.0, "sha256": ""}
                ],
                meta_stacker_path="models/release/meta.pt",
                meta_stacker_sha256=hashlib.sha256(
                    files["models/release/meta.pt"]
                ).hexdigest(),
                kind_planner_path="models/release/kp.pt",
                kind_planner_sha256=hashlib.sha256(
                    files["models/release/kp.pt"]
                ).hexdigest(),
            )
            # Corrupt champion preset exercises error handlers in stats + disk scan.
            (pdir / "champion.json").write_text(
                json.dumps({"schema_version": 999}), encoding="utf-8"
            )
            imp_dir = root / "models" / "imported"
            imp_dir.mkdir(parents=True, exist_ok=True)
            (imp_dir / "sym.pt").symlink_to(root / "models/release/s1.pt")

            previews_dir = cache_dir / "previews"
            previews_dir.mkdir(parents=True, exist_ok=True)
            (previews_dir / "p.bin").write_bytes(b"12345")

            env_off = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
                "STEPCOVNET_MERT_CACHE_DIR": "off",
                "STEPCOVNET_WEIGHTS_BASE_URL": "ftp://invalid.example",
            }
            cache = desktop_models.ModelSessionCache()
            with mock.patch.dict(os.environ, env_off, clear=False):
                overview = desktop_models.get_models_overview(cache, app_root=root)

            self.assertIsNone(overview["mirror_url"])
            fast_entry = next(p for p in overview["presets"] if p["key"] == "fast")
            champ_entry = next(p for p in overview["presets"] if p["key"] == "champion")
            self.assertTrue(fast_entry["ready"])
            self.assertEqual(fast_entry["file_count"], 5)
            self.assertEqual(
                fast_entry["total_bytes"], sum(len(v) for v in files.values())
            )
            self.assertFalse(champ_entry["ready"])
            self.assertEqual(overview["disk"]["cache_bytes"], 5)

            # Deduplicated cache dir + OSError resilience on Path.resolve.
            orig_resolve = pathlib.Path.resolve

            def _selective_resolve(
                self_path: pathlib.Path, strict: bool = False
            ) -> pathlib.Path:
                if self_path.name in {
                    "imported",
                    "mert_cache",
                    "onset_allpad_arm1.pt",
                }:
                    raise OSError("resolve failed")
                return orig_resolve(self_path, strict=strict)

            env_mert = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
                "STEPCOVNET_MERT_CACHE_DIR": str(cache_dir / "mert_cache"),
                "STEPCOVNET_WEIGHTS_BASE_URL": "",
            }
            with (
                mock.patch.dict(os.environ, env_mert, clear=False),
                mock.patch.object(
                    pathlib.Path,
                    "resolve",
                    side_effect=_selective_resolve,
                    autospec=True,
                ),
            ):
                overview2 = desktop_models.get_models_overview(cache, app_root=root)
            self.assertEqual(overview2["disk"]["cache_bytes"], 5)

    def test_external_presets_bytes_deduplicated_separately_from_local_encoders(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            root = tmp_p / "app"
            pdir = root / "configs" / "generation"
            cache_dir = tmp_p / "cache"
            ext_models = tmp_p / "external_models"
            (ext_models / "release").mkdir(parents=True)
            root.mkdir(parents=True)
            (root / "models").symlink_to(ext_models, target_is_directory=True)

            shared_s1 = b"shared-stage1-weights"
            shared_s2 = b"shared-stage2-weights"
            champ_s2 = b"champion-extra-stage2-weights"
            (ext_models / "release" / "s1.pt").write_bytes(shared_s1)
            (ext_models / "release" / "s2.pt").write_bytes(shared_s2)
            (ext_models / "release" / "c2.pt").write_bytes(champ_s2)

            _h._write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                hashlib.sha256(shared_s1).hexdigest(),
                "models/release/s2.pt",
                hashlib.sha256(shared_s2).hexdigest(),
            )
            _h._write_preset(
                pdir,
                "champion",
                "models/release/s1.pt",
                hashlib.sha256(shared_s1).hexdigest(),
                "models/release/s2.pt",
                hashlib.sha256(shared_s2).hexdigest(),
                extra_s2_models=[
                    {
                        "path": "models/release/c2.pt",
                        "weight": 1.0,
                        "sha256": hashlib.sha256(champ_s2).hexdigest(),
                    }
                ],
            )
            (cache_dir / "torch_cache").mkdir(parents=True)
            (cache_dir / "torch_cache" / "beat_this.ckpt").write_bytes(b"0123456789")

            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
                "STEPCOVNET_MERT_CACHE_DIR": "off",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                overview = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            self.assertEqual(overview["disk"]["presets_bytes"], 0)
            self.assertEqual(
                overview["disk"]["external_presets_bytes"],
                len(shared_s1) + len(shared_s2) + len(champ_s2),
            )
            self.assertEqual(overview["disk"]["encoders_bytes"], 10)
            self.assertEqual(overview["disk"]["models_bytes"], 10)

            # Real <app_root>/models containing an internal symlink
            # (models/release/s1.pt -> models/v2/s1.pt) counts inside presets_bytes
            # (not external), while a
            # per-file external symlink counts in external_presets_bytes; removing
            # "encoders" deletes only hf_cache/torch_cache and never touches models/ or
            # cache/models/.
            root2 = tmp_p / "app_mixed"
            pdir2 = root2 / "configs" / "generation"
            cache_dir2 = tmp_p / "cache_mixed"
            (root2 / "models" / "v2").mkdir(parents=True)
            (root2 / "models" / "release").mkdir(parents=True)
            local_v2 = root2 / "models" / "v2" / "s1.pt"
            local_v2.write_bytes(shared_s1)
            local_link = root2 / "models" / "release" / "s1.pt"
            local_link.symlink_to(local_v2)
            ext_link = root2 / "models" / "release" / "s2.pt"
            ext_link.symlink_to(ext_models / "release" / "s2.pt")
            _h._write_preset(
                pdir2,
                "fast",
                "models/release/s1.pt",
                hashlib.sha256(shared_s1).hexdigest(),
                "models/release/s2.pt",
                hashlib.sha256(shared_s2).hexdigest(),
            )
            (cache_dir2 / "models").mkdir(parents=True)
            preserved_default = cache_dir2 / "models" / "custom_keep.pt"
            preserved_default.write_bytes(b"keep")
            (cache_dir2 / "hf_cache").mkdir(parents=True)
            (cache_dir2 / "hf_cache" / "mert.bin").write_bytes(b"12345")
            (cache_dir2 / "torch_cache").mkdir(parents=True)
            (cache_dir2 / "torch_cache" / "beat_this.ckpt").write_bytes(b"678901")

            env2 = {
                presets.APP_ROOT_ENV_VAR: str(root2),
                presets.PRESETS_ENV_VAR: str(pdir2),
                "STEPCOVNET_CACHE_DIR": str(cache_dir2),
                "STEPCOVNET_MERT_CACHE_DIR": "off",
            }
            with mock.patch.dict(os.environ, env2, clear=False):
                mixed_ov = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root2
                )
                self.assertEqual(mixed_ov["disk"]["presets_bytes"], len(shared_s1))
                self.assertEqual(
                    mixed_ov["disk"]["external_presets_bytes"], len(shared_s2)
                )
                self.assertEqual(mixed_ov["disk"]["encoders_bytes"], 11)

                rem_files, freed_bytes = desktop_models.remove_installed_models(
                    "encoders",
                    session_cache=desktop_models.ModelSessionCache(),
                    app_root=root2,
                )
                self.assertEqual(rem_files, 2)
                self.assertEqual(freed_bytes, 11)
                self.assertTrue(local_link.is_symlink())
                self.assertTrue(ext_link.is_symlink())
                self.assertTrue(local_v2.is_file())
                self.assertTrue(preserved_default.is_file())
                self.assertFalse((cache_dir2 / "hf_cache").exists())
                self.assertFalse((cache_dir2 / "torch_cache").exists())

    def test_fast_overview_probe_cache_roundtrip_invalidation_and_lazy_attrs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "app"
            cache_dir = pathlib.Path(tmp) / "cache"
            pdir = root / "app" / "configs" / "generation"
            s1_bytes = b"s1-data"
            s2_bytes = b"s2-data"
            (root / "models" / "release").mkdir(parents=True)
            (root / "models" / "release" / "s1.pt").write_bytes(s1_bytes)
            ext_dir = pathlib.Path(tmp) / "ext"
            ext_dir.mkdir()
            (ext_dir / "s2.pt").write_bytes(s2_bytes)
            _h._write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                hashlib.sha256(s1_bytes).hexdigest(),
                str(ext_dir / "s2.pt"),
                hashlib.sha256(s2_bytes).hexdigest(),
            )
            # Second preset sharing checkpoints verifies deduplication in fast=True.
            _h._write_preset(
                pdir,
                "champion",
                "models/release/s1.pt",
                hashlib.sha256(s1_bytes).hexdigest(),
                str(ext_dir / "s2.pt"),
                hashlib.sha256(s2_bytes).hexdigest(),
            )
            (cache_dir / "hf_cache").mkdir(parents=True)
            (cache_dir / "hf_cache" / "enc.bin").write_bytes(b"123456")
            (cache_dir / "previews").mkdir(parents=True)
            (cache_dir / "previews" / "tmp.sm").write_bytes(b"abcd")
            (root / ".venv").mkdir(parents=True)
            stamp = root / ".venv" / ".stepcovnet-stamp"
            stamp.write_text("stamp-v1", encoding="utf-8")

            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
                "STEPCOVNET_MERT_CACHE_DIR": "off",
            }
            cache = desktop_models.ModelSessionCache()
            with mock.patch.dict(os.environ, env, clear=False):
                # 1. Cold fast=True skips detect_accelerator & nvidia-smi and
                #    sets probing=True.
                with mock.patch.object(
                    desktop_models.desktop_launch,
                    "detect_accelerator",
                    side_effect=AssertionError("fast=True must not probe torch"),
                    autospec=True,
                ):
                    cold = desktop_models.get_models_overview(
                        cache, app_root=root, fast=True, cache_dir=cache_dir
                    )
                self.assertTrue(cold["hardware"]["probing"])
                self.assertEqual(cold["hardware"]["device_name"], "Detecting…")
                self.assertEqual(cold["disk"]["presets_bytes"], len(s1_bytes))
                self.assertEqual(cold["disk"]["external_presets_bytes"], len(s2_bytes))
                self.assertEqual(cold["disk"]["encoders_bytes"], 0)

                # 2. Live fast=False persists hardware_probe_cache.json; next
                #    fast=True reuses it.
                fake_accel = desktop_models.desktop_launch.AcceleratorInfo(
                    device_type="cuda",
                    device_name="NVIDIA RTX 4090",
                    cuda_available=True,
                    mps_available=False,
                    torch_version="2.6.0",
                )
                with (
                    mock.patch.object(
                        desktop_models.desktop_launch,
                        "detect_accelerator",
                        return_value=fake_accel,
                        autospec=True,
                    ),
                    mock.patch.object(
                        desktop_models.desktop_accel,
                        "get_acceleration_capabilities",
                        return_value={
                            "nvidia_gpu_name": "NVIDIA RTX 4090",
                            "can_install_cuda": False,
                            "can_switch_to_cpu": True,
                        },
                        autospec=True,
                    ),
                ):
                    live = desktop_models.get_models_overview(
                        cache, app_root=root, fast=False, cache_dir=cache_dir
                    )
                self.assertFalse(live["hardware"]["probing"])
                self.assertEqual(live["hardware"]["device_type"], "cuda")
                self.assertEqual(live["disk"]["encoders_bytes"], 6)
                self.assertEqual(live["disk"]["cache_bytes"], 4)

                with mock.patch.object(
                    desktop_models.desktop_launch,
                    "detect_accelerator",
                    side_effect=AssertionError("cached fast=True must not probe torch"),
                    autospec=True,
                ):
                    warm = desktop_models.get_models_overview(
                        cache,
                        app_root=root,
                        force_cpu=False,
                        fast=True,
                        cache_dir=cache_dir,
                    )
                    warm_cpu = desktop_models.get_models_overview(
                        cache,
                        app_root=root,
                        force_cpu=True,
                        fast=True,
                        cache_dir=cache_dir,
                    )
                self.assertFalse(warm["hardware"]["probing"])
                self.assertEqual(warm["hardware"]["device_type"], "cuda")
                self.assertEqual(warm["hardware"]["device_name"], "NVIDIA RTX 4090")
                self.assertEqual(warm["disk"]["encoders_bytes"], 6)
                self.assertEqual(warm["disk"]["cache_bytes"], 4)
                self.assertEqual(warm_cpu["hardware"]["device_type"], "cpu")
                self.assertEqual(warm_cpu["hardware"]["device_name"], "CPU (forced)")

                # 3. Cache invalidates on CUDA_VISIBLE_DEVICES change, stale TTL,
                #    or corrupt JSON.
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
                    inv_env = desktop_models.get_models_overview(
                        cache, app_root=root, fast=True, cache_dir=cache_dir
                    )
                self.assertTrue(inv_env["hardware"]["probing"])

                probe_file = cache_dir / desktop_models.HARDWARE_PROBE_CACHE_FILENAME
                stale_data = json.loads(probe_file.read_text(encoding="utf-8"))
                stale_data["saved_at"] = 0.0
                probe_file.write_text(json.dumps(stale_data), encoding="utf-8")
                self.assertTrue(
                    desktop_models.get_models_overview(
                        cache, app_root=root, fast=True, cache_dir=cache_dir
                    )["hardware"]["probing"]
                )

                probe_file.write_text("{bad json", encoding="utf-8")
                self.assertTrue(
                    desktop_models.get_models_overview(
                        cache, app_root=root, fast=True, cache_dir=cache_dir
                    )["hardware"]["probing"]
                )
                probe_file.write_text("[]", encoding="utf-8")
                self.assertTrue(
                    desktop_models.get_models_overview(
                        cache, app_root=root, fast=True, cache_dir=cache_dir
                    )["hardware"]["probing"]
                )
                key = desktop_models._hardware_probe_cache_key(root)
                probe_file.write_text(
                    json.dumps(
                        {
                            "saved_at": time.time(),
                            "key": key,
                            "hardware": "not-a-dict",
                        }
                    ),
                    encoding="utf-8",
                )
                self.assertTrue(
                    desktop_models.get_models_overview(
                        cache, app_root=root, fast=True, cache_dir=cache_dir
                    )["hardware"]["probing"]
                )
                # Reject bool, NaN, Infinity, and future saved_at timestamps.
                for bad_ts in ("true", "NaN", "Infinity", str(time.time() + 3600.0)):
                    bad_probe = (
                        f'{{"saved_at": {bad_ts}, "key": {json.dumps(key)}, '
                        f'"hardware": {{"device": "cpu"}}}}'
                    )
                    probe_file.write_text(bad_probe, encoding="utf-8")
                    self.assertTrue(
                        desktop_models.get_models_overview(
                            cache, app_root=root, fast=True, cache_dir=cache_dir
                        )["hardware"]["probing"]
                    )
                # Unset vs empty CUDA_VISIBLE_DEVICES must not collide in the cache key.
                probe_file.write_text(
                    json.dumps(
                        {
                            "saved_at": time.time(),
                            "key": {**key, "cuda_visible_devices": None},
                            "hardware": {"device": "cuda"},
                        }
                    ),
                    encoding="utf-8",
                )
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                    self.assertTrue(
                        desktop_models.get_models_overview(
                            cache, app_root=root, fast=True, cache_dir=cache_dir
                        )["hardware"]["probing"]
                    )

        # 4. Lazy __getattr__ raises AttributeError on unknown names & CUDA probe
        #    handles partial torch imports.
        with self.assertRaises(AttributeError):
            _ = desktop_models.__getattr__("no_such_module")
        self.assertIsNone(desktop_models._resolve_loaded_cuda(None))  # noqa: SLF001
        self.assertIsNone(
            desktop_models._resolve_loaded_cuda(types.SimpleNamespace())  # noqa: SLF001
        )
        broken_cuda = types.SimpleNamespace(
            is_available=lambda: (_ for _ in ()).throw(RuntimeError("init race"))
        )
        self.assertIsNone(
            desktop_models._resolve_loaded_cuda(  # noqa: SLF001
                types.SimpleNamespace(cuda=broken_cuda)
            )
        )
        desktop_models._invoke_loaded_callbacks(  # noqa: SLF001
            [("ssl_cache", "noop", {})], loaded_modules={}
        )
        lazy_aux = ("ssl_cache", "stems48", "kind_planner", "beat_this_model")
        saved_attrs = {
            k: desktop_models.__dict__.pop(k)
            for k in lazy_aux
            if k in desktop_models.__dict__
        }
        try:
            with mock.patch.object(
                torch.cuda, "is_available", return_value=False, autospec=True
            ):
                desktop_models.release_aux_feature_models(evict=True)
                desktop_models.release_aux_feature_models(evict=False)
                st = desktop_models.ModelSessionCache().status()
        finally:
            desktop_models.__dict__.update(saved_attrs)
        self.assertEqual(st["vram_mb"], 0.0)
        self.assertIsNone(st["vram_total_mb"])

    def test_learned_verifier_local_files_stats_and_import_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_root = pathlib.Path(tmp)
            pdir = app_root / "configs" / "generation"
            s1 = app_root / "models" / "s1.pt"
            s2 = app_root / "models" / "s2.pt"
            lv = app_root / "models" / "release" / "musicality" / "bt.pt"
            for f in (s1, s2, lv):
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(f.name.encode("utf-8"))
            lv_sha = hashlib.sha256(lv.read_bytes()).hexdigest()
            pdir.mkdir(parents=True, exist_ok=True)
            lv_rel = "models/release/musicality/bt.pt"
            (pdir / "btp.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "btp",
                        "version": "v1",
                        "stage1": {"models": [{"path": "models/s1.pt"}]},
                        "stage2": {
                            "models": [{"path": "models/s2.pt"}],
                            "learned_verifier_sha256": lv_sha,
                            "decoding": {
                                "selection_learned_verifier_path": lv_rel,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            local_files = desktop_models._preset_resolved_paths(
                "btp", app_root=app_root
            )
            self.assertIn(lv.resolve(), local_files)
            stats = desktop_models._preset_file_stats("btp", app_root=app_root)
            self.assertTrue(stats[0])
            self.assertEqual(stats[1], 3)
            sha_map, name_map = desktop_models._collect_known_manifest_targets(
                app_root=app_root
            )
            self.assertEqual(sha_map[lv_sha], "models/release/musicality/bt.pt")
            self.assertEqual(name_map["bt.pt"], ["models/release/musicality/bt.pt"])


if __name__ == "__main__":
    unittest.main()
