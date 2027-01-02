import errno
import hashlib
import inspect
import json
import os
import pathlib
import tempfile
import threading
import time
import types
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


class _BadResolvePath(pathlib.Path):
    def resolve(self, strict: bool = False) -> pathlib.Path:
        raise OSError("unresolvable path")


def _write_preset(
    presets_dir: pathlib.Path,
    name: str,
    s1_rel: str,
    s1_sha: str,
    s2_rel: str,
    s2_sha: str,
    *,
    extra_s2_models: list[dict[str, object]] | None = None,
    meta_stacker_path: str | None = None,
    meta_stacker_sha256: str = "",
    kind_planner_path: str | None = None,
    kind_planner_sha256: str = "",
) -> None:
    presets_dir.mkdir(parents=True, exist_ok=True)
    s2_models: list[dict[str, object]] = [
        {"path": s2_rel, "weight": 1.0, "sha256": s2_sha}
    ]
    if extra_s2_models:
        s2_models.extend(extra_s2_models)
    stage2: dict[str, object] = {"models": s2_models}
    if meta_stacker_path:
        stage2["meta_stacker_path"] = meta_stacker_path
        stage2["meta_stacker_sha256"] = meta_stacker_sha256
    if kind_planner_path:
        stage2["decoding"] = {"selection_kind_planner_path": kind_planner_path}
        stage2["kind_planner_sha256"] = kind_planner_sha256
    payload = {
        "schema_version": 1,
        "name": name,
        "version": "v1",
        "description": "Test preset",
        "stage1": {"models": [{"path": s1_rel, "weight": 1.0, "sha256": s1_sha}]},
        "stage2": stage2,
    }
    (presets_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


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
            _write_preset(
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

                # Clear cache removes temporary caches while preserving downloaded models
                # and audio encoder caches (hf_cache, torch_cache), which count in Weights.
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
                # shares checkpoints, leaving fast ready; then fast and "all" can be removed.
                champ_extra = b"champion-only-checkpoint"
                champ_sha = hashlib.sha256(champ_extra).hexdigest()
                _write_preset(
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

                # Seed temporary mert_cache file to verify "all" preserves temporary cache.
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

    def test_download_manager_default_and_mirror_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            mgr = desktop_models.ModelDownloadManager(app_root=root)
            self.assertIsNone(mgr.subscribe("unknown"))
            self.assertIsNone(mgr.get("unknown"))

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.pretrained,
                    "resolve_onset_model_path",
                    return_value="/tmp/o.pt",
                    autospec=True,
                ) as m_o,
                mock.patch.object(
                    desktop_models.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/tmp/a.pt",
                    autospec=True,
                ) as m_a,
            ):
                finished_before_done: list[bool] = []
                finish_count = [0]

                def _on_fin() -> None:
                    finish_count[0] += 1

                snap = mgr.start("default", on_finish=_on_fin)
                q = mgr.subscribe(snap["download_id"])
                assert q is not None
                events = []
                while True:
                    item = q.get(timeout=5.0)
                    if item is None:
                        break
                    if item["status"] == "done":
                        finished_before_done.append(finish_count[0] == 1)
                    events.append(item)
                mgr.unsubscribe(snap["download_id"], q)
                self.assertEqual(events[-1]["status"], "done")
                self.assertEqual(finished_before_done, [True])
                self.assertEqual(finish_count[0], 1)
                m_o.assert_called_once_with(None)
                m_a.assert_called_once_with(None)

            def _fake_ensure(
                _preset: str,
                *,
                app_root: pathlib.Path,
                base_url: str | None = None,
                progress_cb: object = None,
            ) -> list[pathlib.Path]:
                assert callable(progress_cb)
                progress_cb("models/s1.pt", 50, 100)
                return [app_root / "models/s1.pt"]

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value="https://mirror.example",
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "ensure_preset_weights",
                    side_effect=_fake_ensure,
                    autospec=True,
                ),
            ):
                snap2 = mgr.start("fast")
                q2 = mgr.subscribe(snap2["download_id"])
                assert q2 is not None
                ev2 = []
                while True:
                    item = q2.get(timeout=5.0)
                    if item is None:
                        break
                    ev2.append(item)
                self.assertEqual(ev2[-1]["status"], "done")
                self.assertEqual(mgr.get(snap2["download_id"])["status"], "done")

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value=None,
                    autospec=True,
                ),
            ):
                snap_custom = mgr.start("custom")
                q_custom = mgr.subscribe(snap_custom["download_id"])
                assert q_custom is not None
                ev_custom = []
                while True:
                    item = q_custom.get(timeout=5.0)
                    if item is None:
                        break
                    ev_custom.append(item)
                self.assertEqual(ev_custom[-1]["status"], "error")
                self.assertIn("Custom", ev_custom[-1]["error"])

                snap_nomirror = mgr.start("fast")
                q_nm = mgr.subscribe(snap_nomirror["download_id"])
                assert q_nm is not None
                ev_nm = []
                while True:
                    item = q_nm.get(timeout=5.0)
                    if item is None:
                        break
                    ev_nm.append(item)
                self.assertEqual(ev_nm[-1]["status"], "error")
                self.assertIn("mirror", ev_nm[-1]["error"].lower())

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    side_effect=RuntimeError("boom"),
                    autospec=True,
                ),
            ):
                snap3 = mgr.start("champion")
                q3 = mgr.subscribe(snap3["download_id"])
                assert q3 is not None
                ev3 = []
                while True:
                    item = q3.get(timeout=5.0)
                    if item is None:
                        break
                    ev3.append(item)
                self.assertEqual(ev3[-1]["status"], "error")
                self.assertIn("boom", ev3[-1]["error"])

    def test_resolve_app_root_env_and_repo_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_root = pathlib.Path(tmp) / "portable"
            env_root.mkdir()
            with mock.patch.dict(
                os.environ, {presets.APP_ROOT_ENV_VAR: str(env_root)}, clear=False
            ):
                self.assertEqual(desktop_models.resolve_app_root(), env_root.resolve())
                self.assertEqual(
                    desktop_models.resolve_app_root("   "), env_root.resolve()
                )
            with mock.patch.dict(
                os.environ, {presets.APP_ROOT_ENV_VAR: ""}, clear=False
            ):
                self.assertEqual(desktop_models.resolve_app_root(), presets.repo_root())

    def test_directory_size_bytes_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            self.assertEqual(desktop_models.directory_size_bytes(tmp_p / "missing"), 0)
            regular = tmp_p / "single.bin"
            regular.write_bytes(b"abc")
            self.assertEqual(desktop_models.directory_size_bytes(regular), 0)
            self.assertEqual(
                desktop_models.directory_size_bytes(_BadResolvePath(tmp_p)), 0
            )

            scan_dir = tmp_p / "scan"
            sub_dir = scan_dir / "nested"
            sub_dir.mkdir(parents=True)
            good = scan_dir / "good.bin"
            good.write_bytes(b"1234")
            flaky = sub_dir / "flaky.bin"
            flaky.write_bytes(b"999999")
            link = scan_dir / "link.bin"
            link.symlink_to(good)

            orig_stat = pathlib.Path.stat

            def _flaky_stat(
                self_path: pathlib.Path, *, follow_symlinks: bool = True
            ) -> os.stat_result:
                if self_path.name == "flaky.bin":
                    raise OSError(errno.EIO, "io failure")
                return orig_stat(self_path, follow_symlinks=follow_symlinks)

            with mock.patch.object(
                pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
            ):
                self.assertEqual(desktop_models.directory_size_bytes(scan_dir), 4)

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

            _write_preset(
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

    def test_import_edge_cases_and_clear_cache_unlink_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            root = tmp_p / "app"
            pdir = root / "app" / "configs" / "generation"
            src_dir = tmp_p / "incoming"
            outside_dir = tmp_p / "outside"
            cache_dir = tmp_p / "cache"
            src_dir.mkdir(parents=True)
            outside_dir.mkdir(parents=True)
            (root / "models").mkdir(parents=True)
            (root / "models" / "escape_link").symlink_to(
                outside_dir, target_is_directory=True
            )

            s1_bytes = b"s1-data"
            s2_bytes = b"s2-data"
            ms_bytes = b"ms-data"
            kp_bytes = b"kp-data"
            trav_bytes = b"trav-data"
            sym_bytes = b"sym-data"
            extra_bytes = b"extra-data"

            _write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                hashlib.sha256(s1_bytes).hexdigest(),
                "models/release/s2.pt",
                "",
                extra_s2_models=[
                    {
                        "path": "../escape.pt",
                        "weight": 1.0,
                        "sha256": hashlib.sha256(trav_bytes).hexdigest(),
                    },
                    {
                        "path": "models/escape_link/out.pt",
                        "weight": 1.0,
                        "sha256": hashlib.sha256(sym_bytes).hexdigest(),
                    },
                ],
                meta_stacker_path="models/release/meta.pt",
                meta_stacker_sha256=hashlib.sha256(ms_bytes).hexdigest(),
                kind_planner_path="models/release/kp.pt",
                kind_planner_sha256=hashlib.sha256(kp_bytes).hexdigest(),
            )
            # Duplicate relative path in second preset + invalid third preset.
            _write_preset(
                pdir,
                "dup",
                "models/release/s1.pt",
                "",
                "models/release/s2.pt",
                "",
            )
            (pdir / "broken.json").write_text(
                json.dumps({"schema_version": 999}), encoding="utf-8"
            )

            (src_dir / "not_a_file.pt").mkdir()
            (src_dir / "a.pt").write_bytes(s1_bytes)
            (src_dir / "s2.pt").write_bytes(s2_bytes)
            (src_dir / "m.pt").write_bytes(ms_bytes)
            (src_dir / "k.pt").write_bytes(kp_bytes)
            (src_dir / "trav.pt").write_bytes(trav_bytes)
            (src_dir / "sym.pt").write_bytes(sym_bytes)
            (src_dir / "extra.pt").write_bytes(extra_bytes)

            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                imported = desktop_models.import_local_models_folder(
                    src_dir, app_root=root
                )
                self.assertEqual(
                    sorted(imported),
                    [
                        "models/imported/extra.pt",
                        "models/release/kp.pt",
                        "models/release/meta.pt",
                        "models/release/s1.pt",
                        "models/release/s2.pt",
                    ],
                )
                self.assertFalse((outside_dir / "out.pt").exists())

                # Re-importing directly from models/imported exercises same-path skip.
                reimported = desktop_models.import_local_models_folder(
                    root / "models" / "imported", app_root=root
                )
                self.assertEqual(reimported, ["models/imported/extra.pt"])

                # clear_desktop_cache skips nested dirs and ignores unlink OSError.
                nested_dir = cache_dir / "previews" / "nested"
                nested_dir.mkdir(parents=True)
                (nested_dir / "ok.bin").write_bytes(b"ok")
                (nested_dir / "locked.bin").write_bytes(b"no")
                orig_unlink = pathlib.Path.unlink

                def _flaky_unlink(
                    self_path: pathlib.Path, missing_ok: bool = False
                ) -> None:
                    if self_path.name == "locked.bin":
                        raise OSError("locked")
                    orig_unlink(self_path, missing_ok=missing_ok)

                with mock.patch.object(
                    pathlib.Path, "unlink", side_effect=_flaky_unlink, autospec=True
                ):
                    removed = desktop_models.clear_desktop_cache()
                self.assertEqual(removed, 1)

    def test_download_manager_live_subscribe_unsubscribe_and_completed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            mgr = desktop_models.ModelDownloadManager(app_root=root)
            started = threading.Event()
            release = threading.Event()

            def _gated_ensure(
                _preset: str,
                *,
                app_root: pathlib.Path,
                base_url: str | None = None,
                progress_cb: object = None,
            ) -> list[pathlib.Path]:
                started.set()
                release.wait(timeout=5.0)
                assert callable(progress_cb)
                progress_cb("models/s1.pt", 25, 100)
                progress_cb("models/s1.pt", 50, None)
                return [app_root / "models/s1.pt"]

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value="https://mirror.example",
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "ensure_preset_weights",
                    side_effect=_gated_ensure,
                    autospec=True,
                ),
            ):
                snap = mgr.start("fast")
                dl_id = snap["download_id"]
                self.assertTrue(started.wait(timeout=5.0))
                q_keep = mgr.subscribe(dl_id)
                q_drop = mgr.subscribe(dl_id)
                assert q_keep is not None and q_drop is not None
                mgr.unsubscribe(dl_id, q_drop)
                release.set()

                events: list[dict[str, object]] = []
                while True:
                    item = q_keep.get(timeout=5.0)
                    if item is None:
                        break
                    events.append(item)

            self.assertTrue(any(e["current_file"] == "models/s1.pt" for e in events))
            self.assertEqual(events[-1]["status"], "done")
            self.assertEqual(q_drop.get(timeout=1.0)["status"], "running")
            self.assertTrue(q_drop.empty())

            q_after = mgr.subscribe(dl_id)
            assert q_after is not None
            self.assertEqual(q_after.get(timeout=1.0)["status"], "done")
            self.assertIsNone(q_after.get(timeout=1.0))

    def test_preset_mirror_downloadable_requires_sha256_on_https_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "app"
            pdir = root / "app" / "configs" / "generation"
            pdir.mkdir(parents=True)
            (pdir / "fast.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "fast",
                        "version": "v1",
                        "description": "Unhashed test preset",
                        "stage1": {
                            "models": [{"path": "models/release/s1.pt", "weight": 1.0}]
                        },
                        "stage2": {
                            "models": [{"path": "models/release/s2.pt", "weight": 1.0}]
                        },
                    }
                ),
                encoding="utf-8",
            )
            env = {
                desktop_models.presets.APP_ROOT_ENV_VAR: str(root),
                desktop_models.presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_WEIGHTS_BASE_URL": "https://mirror.example/weights",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                self.assertFalse(
                    desktop_models.preset_mirror_downloadable(
                        "fast",
                        mirror_url="https://mirror.example/weights",
                        app_root=root,
                    )
                )
                with mock.patch.object(
                    desktop_models.desktop_launch,
                    "collect_preset_download_items",
                    return_value=[],
                    autospec=True,
                ):
                    self.assertFalse(
                        desktop_models.preset_mirror_downloadable(
                            "fast",
                            mirror_url="https://mirror.example/weights",
                            app_root=root,
                        )
                    )
                overview = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            fast_entry = next(p for p in overview["presets"] if p["key"] == "fast")
            self.assertFalse(fast_entry["mirror_available"])
            self.assertFalse(fast_entry["update_requires_app_upgrade"])

            # Cached incompatible_presets from remote sync surfaces app-upgrade hint.
            ov_dir = root / "presets"
            ov_dir.mkdir(parents=True, exist_ok=True)
            (ov_dir / ".preset_sync_state.json").write_text(
                json.dumps({"checked_at": 1.0, "incompatible_presets": ["fast"]}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, env, clear=False):
                overview_incompat = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            fast_incompat = next(
                p for p in overview_incompat["presets"] if p["key"] == "fast"
            )
            self.assertTrue(fast_incompat["update_requires_app_upgrade"])

            # Malformed non-list incompatible_presets in sync state fails safe.
            (ov_dir / ".preset_sync_state.json").write_text(
                json.dumps({"checked_at": 1.0, "incompatible_presets": 123}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, env, clear=False):
                overview_bad_state = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            fast_bad_state = next(
                p for p in overview_bad_state["presets"] if p["key"] == "fast"
            )
            self.assertFalse(fast_bad_state["update_requires_app_upgrade"])

            # Overlay-only checkpoint path is counted in disk footprint and matched by import.
            ov_s1_bytes = b"overlay-s1-ckpt-payload"
            ov_s2_bytes = b"overlay-s2-ckpt-payload"
            ov_s1_rel = "models/custom_overlay/ov_s1.pt"
            ov_s2_rel = "models/custom_overlay/ov_s2.pt"
            _write_preset(
                ov_dir,
                "fast",
                ov_s1_rel,
                hashlib.sha256(ov_s1_bytes).hexdigest(),
                ov_s2_rel,
                hashlib.sha256(ov_s2_bytes).hexdigest(),
            )
            # Bump overlay version so it shadows bundled fast.json.
            ov_json = json.loads((ov_dir / "fast.json").read_text(encoding="utf-8"))
            ov_json["version"] = "2026.12.29-overlay-test"
            (ov_dir / "fast.json").write_text(json.dumps(ov_json), encoding="utf-8")

            incoming_ov = pathlib.Path(tmp) / "incoming_overlay"
            incoming_ov.mkdir()
            (incoming_ov / "renamed_s1.pt").write_bytes(ov_s1_bytes)
            (incoming_ov / "renamed_s2.pt").write_bytes(ov_s2_bytes)
            with mock.patch.dict(os.environ, env, clear=False):
                imported_ov = desktop_models.import_local_models_folder(
                    incoming_ov, app_root=root
                )
                overview_ov = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
            self.assertIn(ov_s1_rel, imported_ov)
            self.assertIn(ov_s2_rel, imported_ov)
            self.assertGreaterEqual(
                overview_ov["disk"]["models_bytes"],
                len(ov_s1_bytes) + len(ov_s2_bytes),
            )

            # ModelDownloadManager falls back to dynamic seen_order when manifest lookup fails.
            mgr_fb = desktop_models.ModelDownloadManager(app_root=root)

            def _ensure_two_calls(
                _preset: str,
                *,
                app_root: pathlib.Path,
                base_url: str | None = None,
                progress_cb: object = None,
            ) -> list[pathlib.Path]:
                assert callable(progress_cb)
                progress_cb("models/a.pt", 10, 100)
                progress_cb("models/a.pt", 100, 100)
                return [app_root / "models/a.pt"]

            with (
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "resolve_weights_base_url",
                    return_value="https://mirror.example/weights",
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "collect_preset_download_items",
                    side_effect=FileNotFoundError("no manifest"),
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.desktop_launch,
                    "ensure_preset_weights",
                    side_effect=_ensure_two_calls,
                    autospec=True,
                ),
            ):
                snap_fb = mgr_fb.start("fast")
                q_fb = mgr_fb.subscribe(snap_fb["download_id"])
                assert q_fb is not None
                evs_fb = []
                while True:
                    it = q_fb.get(timeout=5.0)
                    if it is None:
                        break
                    evs_fb.append(it)
            self.assertEqual(evs_fb[-1]["status"], "done")

    def test_storage_symlinks_import_failure_removal_and_download_thread_errors(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            root = tmp_p / "app"
            cache_dir = tmp_p / "cache"
            pdir = root / "app" / "configs" / "generation"
            outside_dir = tmp_p / "outside"
            outside_dir.mkdir(parents=True)
            (root / "models" / "release").mkdir(parents=True)
            (root / "models" / "escape_link").symlink_to(
                outside_dir, target_is_directory=True
            )
            (root / "outside").mkdir(parents=True)
            (root / "outside" / "ext.pt").write_bytes(b"ext")

            s1 = root / "models" / "release" / "s1.pt"
            s2 = root / "models" / "release" / "s2.pt"
            stat_err_pt = root / "models" / "release" / "stat_err.pt"
            unlink_err_pt = root / "models" / "release" / "unlink_err.pt"
            s1.write_bytes(b"stage1")
            s2.write_bytes(b"stage2")
            stat_err_pt.write_bytes(b"stat-err")
            unlink_err_pt.write_bytes(b"unlink-err")
            sym_pt = root / "models" / "release" / "sym.pt"
            sym_pt.symlink_to(s1)

            _write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                "",
                "models/release/s2.pt",
                "",
                extra_s2_models=[
                    {"path": "../escape.pt", "weight": 1.0, "sha256": ""},
                    {"path": "models/escape_link/out.pt", "weight": 1.0, "sha256": ""},
                    {"path": "outside/ext.pt", "weight": 1.0, "sha256": ""},
                    {"path": "models/release/sym.pt", "weight": 1.0, "sha256": ""},
                    {"path": "models/release/stat_err.pt", "weight": 1.0, "sha256": ""},
                    {
                        "path": "models/release/unlink_err.pt",
                        "weight": 1.0,
                        "sha256": "",
                    },
                ],
            )
            hf_dir = cache_dir / "hf_cache"
            hf_dir.mkdir(parents=True)
            (hf_dir / "real.bin").write_bytes(b"1234")
            (hf_dir / "hf_stat_err.bin").write_bytes(b"9999")
            (hf_dir / "sym.bin").symlink_to(hf_dir / "real.bin")

            orig_stat = pathlib.Path.stat
            orig_unlink = pathlib.Path.unlink
            orig_rmdir = pathlib.Path.rmdir

            def _flaky_stat(
                self_p: pathlib.Path, *, follow_symlinks: bool = True
            ) -> os.stat_result:
                if (
                    follow_symlinks
                    and self_p.name in {"hf_stat_err.bin", "stat_err.pt"}
                    and not any(
                        fr.function in {"is_file", "exists"}
                        for fr in inspect.stack()[:8]
                    )
                ):
                    raise OSError("stat fail")
                return orig_stat(self_p, follow_symlinks=follow_symlinks)

            def _flaky_unlink(self_p: pathlib.Path, missing_ok: bool = False) -> None:
                if self_p.name in {"unlink_err.pt", "junc_ok", "junc_fail"}:
                    raise OSError("unlink fail")
                orig_unlink(self_p, missing_ok=missing_ok)

            def _flaky_rmdir(self_p: pathlib.Path) -> None:
                if self_p.name == "junc_fail":
                    raise OSError("rmdir fail")
                if self_p.name == "junc_ok":
                    orig_unlink(self_p, missing_ok=True)
                    return
                orig_rmdir(self_p)

            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                with mock.patch.object(
                    pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
                ):
                    ov = desktop_models.get_models_overview(
                        desktop_models.ModelSessionCache(), app_root=root
                    )
                fast_ov = next(p for p in ov["presets"] if p["key"] == "fast")
                self.assertEqual(
                    fast_ov["removable_bytes"],
                    len(b"stage1") + len(b"stage2") + len(b"unlink-err"),
                )

                # Remove preset without session_cache; hits stat/unlink OSErrors + symlink skip in _prune_empty_dirs.
                with (
                    mock.patch.object(
                        pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
                    ),
                    mock.patch.object(
                        pathlib.Path, "unlink", side_effect=_flaky_unlink, autospec=True
                    ),
                ):
                    rem, _ = desktop_models.remove_installed_models(
                        "fast", session_cache=None, app_root=root
                    )
                self.assertGreaterEqual(rem, 3)

                # Remove preset when models/ root does not exist -> _prune_empty_dirs early return.
                empty_root = tmp_p / "empty_app"
                empty_root.mkdir()
                self.assertEqual(
                    desktop_models.remove_installed_models("fast", app_root=empty_root),
                    (0, 0),
                )

                # Remove preset when models/ itself is a symlink -> (0, 0), and
                # get_models_overview never counts symlinked models/ or fallback
                # STEPCOVNET_APP_ROOT checkpoints or symlinked cache_dir/models.
                (outside_dir / "ext_huge.pt").write_bytes(b"z" * 4096)
                (outside_dir / "release").mkdir(parents=True, exist_ok=True)
                (outside_dir / "release" / "s1.pt").write_bytes(b"q" * 7000)
                (root / "models" / "imported").mkdir(parents=True, exist_ok=True)
                (root / "models" / "imported" / "notes.txt").write_text(
                    "ignore", encoding="utf-8"
                )
                (root / "models" / "imported" / "linked_sub").symlink_to(
                    outside_dir, target_is_directory=True
                )
                ov_non_pt = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
                self.assertLess(ov_non_pt["disk"]["models_bytes"], 4096)

                sym_root = tmp_p / "sym_app"
                sym_root.mkdir()
                (sym_root / "models").symlink_to(outside_dir, target_is_directory=True)
                sym_cache = tmp_p / "sym_cache"
                sym_cache.mkdir()
                (sym_cache / "models").symlink_to(outside_dir, target_is_directory=True)
                with mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(sym_cache)}, clear=False
                ):
                    ov_sym = desktop_models.get_models_overview(
                        desktop_models.ModelSessionCache(), app_root=sym_root
                    )
                self.assertEqual(ov_sym["disk"]["models_bytes"], 0)
                self.assertEqual(
                    desktop_models.remove_installed_models("fast", app_root=sym_root),
                    (0, 0),
                )

                # Remove all exercises symlinked subdirs (unlink -> rmdir fallback + rmdir failure) & stat OSError.
                (root / "models" / "sym_ok").symlink_to(
                    outside_dir, target_is_directory=True
                )
                (root / "models" / "junc_ok").symlink_to(
                    outside_dir, target_is_directory=True
                )
                (root / "models" / "junc_fail").symlink_to(
                    outside_dir, target_is_directory=True
                )
                (root / "models" / "stat_err.pt").write_bytes(b"abc")
                with (
                    mock.patch.object(
                        pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
                    ),
                    mock.patch.object(
                        pathlib.Path, "unlink", side_effect=_flaky_unlink, autospec=True
                    ),
                    mock.patch.object(
                        pathlib.Path, "rmdir", side_effect=_flaky_rmdir, autospec=True
                    ),
                ):
                    rem_all, _ = desktop_models.remove_installed_models(
                        "all", app_root=root
                    )
                self.assertGreaterEqual(rem_all, 3)
                orig_unlink(root / "models" / "junc_fail", missing_ok=True)

                # Import copy failure cleans up partial temp file and re-raises.
                src_fail = tmp_p / "src_fail"
                src_fail.mkdir()
                (src_fail / "fail.pt").write_bytes(b"payload")

                def _boom_copy(_src: object, dst: pathlib.Path) -> None:
                    dst.write_bytes(b"partial")
                    raise OSError("disk full")

                with (
                    mock.patch.object(
                        desktop_models.shutil,
                        "copy2",
                        side_effect=_boom_copy,
                        autospec=True,
                    ),
                    self.assertRaises(OSError),
                ):
                    desktop_models.import_local_models_folder(src_fail, app_root=root)
                self.assertEqual(
                    list((root / "models" / "imported").glob("*.part")), []
                )

            # ModelDownloadManager.start marks snapshot error if thread.start fails.
            mgr = desktop_models.ModelDownloadManager(app_root=root)
            with (
                mock.patch.object(
                    threading.Thread,
                    "start",
                    side_effect=RuntimeError("thread limit"),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                mgr.start("fast")
            self.assertFalse(mgr.is_running())

            # ModelSessionCache.status uses max(allocated, reserved) and get_device_properties.
            vram_cache = desktop_models.ModelSessionCache()
            with (
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "is_available",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "memory_allocated",
                    return_value=128 * 1024 * 1024,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "memory_reserved",
                    return_value=256 * 1024 * 1024,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "get_device_properties",
                    return_value=types.SimpleNamespace(total_memory=8192 * 1024 * 1024),
                    autospec=True,
                ),
            ):
                vram_st = vram_cache.status()
            self.assertEqual(vram_st["vram_mb"], 256.0)
            self.assertEqual(vram_st["vram_total_mb"], 8192.0)

            with (
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "is_available",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "memory_allocated",
                    side_effect=RuntimeError("cuda"),
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "get_device_properties",
                    side_effect=RuntimeError("cuda"),
                    autospec=True,
                ),
            ):
                vram_err = vram_cache.status()
            self.assertEqual(vram_err["vram_mb"], 0.0)
            self.assertIsNone(vram_err["vram_total_mb"])

            with mock.patch.object(
                desktop_models.torch.cuda,
                "is_available",
                return_value=False,
                autospec=True,
            ):
                vram_cpu = vram_cache.status()
            self.assertEqual(vram_cpu["vram_mb"], 0.0)
            self.assertIsNone(vram_cpu["vram_total_mb"])

            # release_aux_feature_models(evict=True) also evicts Beat This! LRU cache.
            with mock.patch.object(
                desktop_models.beat_this_model,
                "clear_cached_bundles",
                wraps=desktop_models.beat_this_model.clear_cached_bundles,
                autospec=True,
            ) as m_bt_clear:
                desktop_models.release_aux_feature_models(evict=True)
            m_bt_clear.assert_called_once()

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

            _write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                hashlib.sha256(shared_s1).hexdigest(),
                "models/release/s2.pt",
                hashlib.sha256(shared_s2).hexdigest(),
            )
            _write_preset(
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

            # Real <app_root>/models containing an internal symlink (models/release/s1.pt
            # -> models/v2/s1.pt) must count inside presets_bytes (not external), while a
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
            _write_preset(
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
            _write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                hashlib.sha256(s1_bytes).hexdigest(),
                str(ext_dir / "s2.pt"),
                hashlib.sha256(s2_bytes).hexdigest(),
            )
            # Second preset sharing the same checkpoints verifies deduplication in fast=True.
            _write_preset(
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
                # 1. Cold fast=True skips detect_accelerator & nvidia-smi and sets probing=True.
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

                # 2. Live fast=False persists hardware_probe_cache.json; next fast=True reuses it.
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

                # 3. Cache invalidates on CUDA_VISIBLE_DEVICES change, stale TTL, or corrupt JSON.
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
                    probe_file.write_text(
                        f'{{"saved_at": {bad_ts}, "key": {json.dumps(key)}, "hardware": {{"device": "cpu"}}}}',
                        encoding="utf-8",
                    )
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

        # 4. Lazy __getattr__ raises AttributeError on unknown names & CUDA probe handles partial torch imports.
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
                                "selection_learned_verifier_path": "models/release/musicality/bt.pt"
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
