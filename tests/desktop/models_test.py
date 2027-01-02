from __future__ import annotations

import hashlib
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import torch

from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import (
    models_download,
    models_manage,
    models_overview,
    models_storage,
)
from stepcovnet.generator import presets
from tests.desktop import _models_test_helpers as _h


class ModelSessionCacheTest(unittest.TestCase):
    def test_cache_hit_miss_replace_and_unload(self) -> None:
        cache = desktop_models.ModelSessionCache()
        self.assertIsNone(cache.warm_preset)
        self.assertIsNone(cache.device)
        self.assertIsNone(cache.get("fast", "cpu"))
        self.assertFalse(cache.status()["loaded"])

        cache.put("fast", "cpu", "onset_m", "arrow_m", {"threshold": 0.4})
        self.assertEqual(cache.warm_preset, "fast")
        self.assertEqual(cache.device, "cpu")
        hit = cache.get("fast", "cpu")
        self.assertEqual(hit, ("onset_m", "arrow_m", {"threshold": 0.4}))
        self.assertIsNone(cache.get("fast", "cuda"))
        self.assertTrue(cache.status()["loaded"])

        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "memory_allocated",
                return_value=10 * 1024 * 1024,
                autospec=True,
            ),
            mock.patch.object(torch.cuda, "empty_cache", autospec=True) as m_empty,
            mock.patch.object(
                desktop_models.ssl_cache,
                "clear_ssl_model_cache",
                return_value=0,
                autospec=True,
            ) as m_clear_ssl,
            mock.patch.object(
                desktop_models.stems48,
                "release_hdemucs_cache",
                return_value=0,
                autospec=True,
            ) as m_clear_demucs,
            mock.patch.object(
                desktop_models.kind_planner,
                "release_cached_kind_planners",
                return_value=0,
                autospec=True,
            ) as m_rel_kp,
        ):
            status = cache.status()
            self.assertEqual(status["vram_mb"], 10.0)
            cache.unload()
            m_clear_ssl.assert_called_once_with(intentional=True)
            m_clear_demucs.assert_called_once_with()
            m_rel_kp.assert_called_once_with()
            m_empty.assert_called_once()

        with (
            mock.patch.object(
                desktop_models.ssl_cache,
                "offload_ssl_models_to_cpu",
                return_value=True,
                autospec=True,
            ) as m_offload,
            mock.patch.object(
                desktop_models.stems48,
                "clear_stems_separation_cache",
                autospec=True,
            ) as m_clear_sep,
            mock.patch.object(
                desktop_models.kind_planner,
                "release_cached_kind_planners",
                return_value=0,
                autospec=True,
            ) as m_rel_kp_batch,
        ):
            desktop_models.release_aux_feature_models(evict=False)
            m_offload.assert_called_once_with()
            m_clear_sep.assert_called_once_with()
            m_rel_kp_batch.assert_called_once_with()

        self.assertIsNone(cache.warm_preset)
        self.assertFalse(cache.status()["loaded"])

    def test_unload_without_cuda_and_status_cuda_memory_error(self) -> None:
        cache = desktop_models.ModelSessionCache()
        cache.put("fast|o|a", "cpu", "onset_m", "arrow_m")
        with mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ):
            cache.unload()
        self.assertIsNone(cache.warm_preset)

        cache.put("fast|o|a", "cuda", "onset_m", "arrow_m")
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "memory_allocated",
                side_effect=RuntimeError("cuda query failed"),
                autospec=True,
            ),
        ):
            status = cache.status()
        self.assertEqual(status["warm_preset"], "fast")
        self.assertEqual(status["vram_mb"], 0.0)


class ModelsOverviewAndImportTest(unittest.TestCase):
    def test_overview_import_and_clear_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "app"
            cache_dir = pathlib.Path(tmp) / "cache"
            pdir = root / "app" / "configs" / "generation"
            src_dir = pathlib.Path(tmp) / "incoming"
            src_dir.mkdir()

            s1_bytes = b"stage1-checkpoint-data"
            s2_bytes = b"stage2-checkpoint-data"
            unmatched_bytes = b"custom-extra"
            s1_sha = hashlib.sha256(s1_bytes).hexdigest()
            s2_sha = hashlib.sha256(s2_bytes).hexdigest()
            _h._write_preset(
                pdir,
                "fast",
                "models/release/s1/best.pt",
                s1_sha,
                "models/release/s2/best.pt",
                s2_sha,
            )
            (src_dir / "renamed_s1.pt").write_bytes(s1_bytes)
            (src_dir / "best.pt").write_bytes(s2_bytes)
            (src_dir / "other.pt").write_bytes(unmatched_bytes)

            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                cache = desktop_models.ModelSessionCache()
                before = desktop_models.get_models_overview(
                    cache, app_root=root, force_cpu=True
                )
                self.assertEqual(before["hardware"]["device_type"], "cpu")
                fast_before = next(p for p in before["presets"] if p["key"] == "fast")
                self.assertFalse(fast_before["ready"])
                self.assertEqual(fast_before["ready_file_count"], 0)
                self.assertTrue(fast_before["mirror_available"])
                self.assertFalse(before["fallback_models_ready"])
                self.assertIn("can_install_cuda", before["hardware"])

                imported = desktop_models.import_local_models_folder(
                    src_dir, app_root=root
                )
                self.assertIn("models/release/s1/best.pt", imported)
                self.assertIn("models/release/s2/best.pt", imported)
                self.assertIn("models/imported/other.pt", imported)

                after = desktop_models.get_models_overview(cache, app_root=root)
                fast_after = next(p for p in after["presets"] if p["key"] == "fast")
                self.assertTrue(fast_after["ready"])
                self.assertEqual(fast_after["ready_file_count"], 2)
                self.assertEqual(
                    [p["key"] for p in after["presets"]],
                    ["fast", "champion", "custom"],
                )
                self.assertEqual(
                    after["disk"]["models_bytes"],
                    len(s1_bytes) + len(s2_bytes) + len(unmatched_bytes),
                )

                # Symlinked root directory is resolved and measured accurately.
                real_dir = pathlib.Path(tmp) / "real_models"
                real_dir.mkdir()
                (real_dir / "w.pt").write_bytes(b"123456")
                link_dir = pathlib.Path(tmp) / "link_models"
                link_dir.symlink_to(real_dir, target_is_directory=True)
                self.assertEqual(desktop_models.directory_size_bytes(link_dir), 6)
                self.assertTrue(fast_after["sha_verified"])
                self.assertGreater(after["disk"]["models_bytes"], 0)

                # Clear cache removes temp caches while preserving downloaded models
                # and audio encoder caches (hf_cache, torch_cache), in Weights.
                (cache_dir / "models").mkdir(parents=True, exist_ok=True)
                default_model = cache_dir / "models" / "onset_allpad_arm1.pt"
                default_model.write_bytes(b"o")
                (cache_dir / "mert_cache").mkdir(parents=True, exist_ok=True)
                (cache_dir / "mert_cache" / "abc.mert.npy").write_bytes(b"m")
                (cache_dir / "desktop_covers").mkdir(parents=True, exist_ok=True)
                (cache_dir / "desktop_covers" / "cover_1.jpg").write_bytes(b"c")
                (cache_dir / "hf_cache").mkdir(parents=True, exist_ok=True)
                hf_weight = cache_dir / "hf_cache" / "hub.bin"
                hf_weight.write_bytes(b"hhhh")
                (cache_dir / "torch_cache").mkdir(parents=True, exist_ok=True)
                torch_weight = cache_dir / "torch_cache" / "beat_this.ckpt"
                torch_weight.write_bytes(b"tttttt")
                (cache_dir / "uv_cache").mkdir(parents=True, exist_ok=True)
                (cache_dir / "uv_cache" / "pkg.whl").write_bytes(b"uu")

                overview_with_aux = desktop_models.get_models_overview(
                    cache, app_root=root
                )
                self.assertEqual(
                    overview_with_aux["disk"]["presets_bytes"],
                    len(s1_bytes)
                    + len(s2_bytes)
                    + len(unmatched_bytes)
                    + 1,  # default_model
                )
                self.assertEqual(
                    overview_with_aux["disk"]["external_presets_bytes"],
                    0,
                )
                self.assertEqual(
                    overview_with_aux["disk"]["encoders_bytes"],
                    4 + 6,  # hf_cache/hub.bin + torch_cache/beat_this.ckpt
                )
                self.assertEqual(
                    overview_with_aux["disk"]["models_bytes"],
                    overview_with_aux["disk"]["presets_bytes"]
                    + overview_with_aux["disk"]["encoders_bytes"],
                )
                self.assertEqual(
                    desktop_models._PRESET_LABELS["champion"],
                    "Best",
                )
                self.assertEqual(
                    desktop_models._installed_generation_models_bytes(
                        app_root=root,
                        default_files=[default_model],
                        cache_dir=cache_dir,
                    ),
                    overview_with_aux["disk"]["models_bytes"],
                )
                self.assertEqual(
                    overview_with_aux["disk"]["cache_bytes"],
                    1 + 1 + 2,  # mert_cache + desktop_covers + uv_cache
                )

                removed = desktop_models.clear_desktop_cache()
                self.assertEqual(removed, 3)
                self.assertTrue(default_model.is_file())
                self.assertTrue(hf_weight.is_file())
                self.assertTrue(torch_weight.is_file())

                # Removing champion removes only champion-exclusive weights when fast
                # shares checkpoints, leaving fast ready; then fast and "all"
                # can be removed.
                champ_extra = b"champion-only-checkpoint"
                champ_sha = hashlib.sha256(champ_extra).hexdigest()
                _h._write_preset(
                    pdir,
                    "champion",
                    "models/release/s1/best.pt",
                    s1_sha,
                    "models/release/s2/best.pt",
                    s2_sha,
                    extra_s2_models=[
                        {
                            "path": "models/release/s2/champ_only.pt",
                            "weight": 0.5,
                            "sha256": champ_sha,
                        }
                    ],
                )
                champ_only_file = root / "models/release/s2/champ_only.pt"
                champ_only_file.parent.mkdir(parents=True, exist_ok=True)
                champ_only_file.write_bytes(champ_extra)

                both_ov = desktop_models.get_models_overview(cache, app_root=root)
                fast_ov = next(p for p in both_ov["presets"] if p["key"] == "fast")
                champ_ov = next(p for p in both_ov["presets"] if p["key"] == "champion")
                self.assertTrue(fast_ov["shared_only"])
                self.assertEqual(fast_ov["removable_bytes"], 0)
                self.assertFalse(champ_ov["shared_only"])
                self.assertEqual(champ_ov["removable_bytes"], len(champ_extra))

                rem_c, freed_c = desktop_models.remove_installed_models(
                    "champion", session_cache=cache, app_root=root
                )
                self.assertEqual(rem_c, 1)
                self.assertEqual(freed_c, len(champ_extra))
                self.assertFalse(champ_only_file.exists())

                after_champ_ov = desktop_models.get_models_overview(
                    cache, app_root=root
                )
                fast_after_champ = next(
                    p for p in after_champ_ov["presets"] if p["key"] == "fast"
                )
                self.assertTrue(fast_after_champ["ready"])
                self.assertFalse(fast_after_champ["shared_only"])
                self.assertEqual(
                    fast_after_champ["removable_bytes"], len(s1_bytes) + len(s2_bytes)
                )

                rem_f, freed_f = desktop_models.remove_installed_models(
                    "fast", session_cache=cache, app_root=root
                )
                self.assertEqual(rem_f, 2)
                self.assertEqual(freed_f, len(s1_bytes) + len(s2_bytes))

                # Seed temp mert_cache file to verify "all" keeps temporary cache.
                (cache_dir / "mert_cache").mkdir(parents=True, exist_ok=True)
                temp_mert = cache_dir / "mert_cache" / "keep.npy"
                temp_mert.write_bytes(b"tmp")

                rem_all, freed_all = desktop_models.remove_installed_models(
                    "all", session_cache=cache, app_root=root
                )
                self.assertEqual(rem_all, 4)  # other.pt + default + hf + torch
                self.assertEqual(freed_all, len(unmatched_bytes) + 1 + 4 + 6)
                self.assertFalse(hf_weight.exists())
                self.assertFalse(torch_weight.exists())
                self.assertFalse(default_model.exists())
                self.assertTrue(temp_mert.is_file())
                final_ov = desktop_models.get_models_overview(cache, app_root=root)
                self.assertEqual(final_ov["disk"]["models_bytes"], 0)

                with self.assertRaisesRegex(ValueError, "Unsupported model removal"):
                    desktop_models.remove_installed_models("bogus", app_root=root)

                # Symlinked cache/models directories must NEVER be traversed, wiped,
                # or counted in models_bytes (keeping meter aligned with removal).
                external_hf = pathlib.Path(tmp) / "external_shared_hf"
                external_hf.mkdir()
                external_weight = external_hf / "shared.bin"
                external_weight.write_bytes(b"keep-me-safe")
                (cache_dir / "hf_cache").symlink_to(
                    external_hf, target_is_directory=True
                )
                sym_ov = desktop_models.get_models_overview(cache, app_root=root)
                self.assertEqual(sym_ov["disk"]["models_bytes"], 0)
                rem_sym, freed_sym = desktop_models.remove_installed_models(
                    "all", session_cache=cache, app_root=root
                )
                self.assertEqual(rem_sym, 0)
                self.assertEqual(freed_sym, 0)
                self.assertTrue(external_weight.is_file())
                self.assertEqual(external_weight.read_bytes(), b"keep-me-safe")

                # Removing a preset whose checkpoint is a symlink inside models/
                # unlinks only the symlink, preserving the symlink's target file.
                keep_target = root / "models" / "imported" / "custom_target.pt"
                keep_target.parent.mkdir(parents=True, exist_ok=True)
                keep_target.write_bytes(b"target-bytes")
                sym_ckpt = root / "models" / "release" / "s1" / "best.pt"
                sym_ckpt.parent.mkdir(parents=True, exist_ok=True)
                sym_ckpt.symlink_to(keep_target)
                rem_preset_sym, freed_preset_sym = (
                    desktop_models.remove_installed_models(
                        "fast", session_cache=cache, app_root=root
                    )
                )
                self.assertEqual(rem_preset_sym, 1)
                self.assertEqual(freed_preset_sym, 0)
                self.assertFalse(sym_ckpt.exists() or sym_ckpt.is_symlink())
                self.assertTrue(keep_target.is_file())
                self.assertEqual(keep_target.read_bytes(), b"target-bytes")

            with self.assertRaises(FileNotFoundError):
                desktop_models.import_local_models_folder(
                    root / "missing", app_root=root
                )

    def test_submodule_direct_api_and_facade_parity(self) -> None:
        self.assertIs(desktop_models.resolve_app_root, models_storage.resolve_app_root)
        self.assertIs(
            desktop_models.directory_size_bytes, models_storage.directory_size_bytes
        )
        self.assertIs(
            desktop_models.import_local_models_folder,
            models_manage.import_local_models_folder,
        )
        self.assertIs(
            desktop_models.clear_desktop_cache, models_manage.clear_desktop_cache
        )
        self.assertIs(
            desktop_models.ModelDownloadManager, models_download.ModelDownloadManager
        )
        self.assertIs(
            desktop_models.preset_mirror_downloadable,
            models_download.preset_mirror_downloadable,
        )
        self.assertIs(
            desktop_models.get_models_overview, models_overview.get_models_overview
        )
        self.assertEqual(
            desktop_models.HARDWARE_PROBE_CACHE_FILENAME,
            models_overview.HARDWARE_PROBE_CACHE_FILENAME,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cache_dir = root / "cache"
            enc_file = cache_dir / "hf_cache" / "enc.bin"
            enc_file.parent.mkdir(parents=True, exist_ok=True)
            enc_file.write_bytes(b"12345")
            with mock.patch.object(
                desktop_models.pretrained,
                "get_default_cache_dir",
                return_value=cache_dir,
                autospec=True,
            ):
                removed, freed = models_manage.remove_installed_model_files(
                    "encoders", app_root=root, before_delete=None
                )
            self.assertEqual((removed, freed), (1, 5))
            self.assertFalse(enc_file.exists())
            warm = desktop_models.ModelSessionCache()
            warm.put("fast|o|a", "cpu", "onset", "arrow")
            with self.assertRaises(ValueError):
                desktop_models.remove_installed_models(
                    "invalid", session_cache=warm, app_root=root
                )
            self.assertEqual(warm.warm_preset, "fast|o|a")


if __name__ == "__main__":
    unittest.main()
