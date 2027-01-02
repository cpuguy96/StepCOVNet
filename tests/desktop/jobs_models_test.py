from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
import threading
import unittest
from unittest import mock

from stepcovnet.desktop import jobs as desktop_jobs
from stepcovnet.desktop import jobs_models
from stepcovnet.desktop import models as desktop_models
from stepcovnet.generator import presets
from tests.desktop import _jobs_test_helpers as jobs_helpers


class JobsModelsTest(unittest.TestCase):
    def test_discover_audio_files_deduplicates_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            a = root / "a.wav"
            b = root / "sub" / "b.mp3"
            txt = root / "note.txt"
            jobs_helpers.write_wav(a)
            b.parent.mkdir()
            b.write_bytes(b"mp3")
            txt.write_text("hi", encoding="utf-8")

            found = jobs_models.discover_audio_files(
                [str(a), str(a), str(root), "", str(txt)]
            )
            self.assertEqual(found, [a.resolve(), b.resolve()])

            # Symlink extension spoofing, symlink loops, and NUL paths are skipped safely.
            spoof_direct = root / "spoof_direct.mp3"
            spoof_direct.symlink_to(txt)
            spoof_nested = root / "sub" / "spoof_nested.mp3"
            spoof_nested.symlink_to(txt)
            loop_a = root / "loop_a.wav"
            loop_b = root / "loop_b.wav"
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            sub_loop_a = root / "sub" / "sub_loop_a.mp3"
            sub_loop_b = root / "sub" / "sub_loop_b.mp3"
            sub_loop_a.symlink_to(sub_loop_b)
            sub_loop_b.symlink_to(sub_loop_a)
            alias_a = root / "sub" / "alias_a.mp3"
            alias_a.symlink_to(a)
            broken = root / "broken.wav"
            broken.symlink_to(root / "does_not_exist.wav")
            locked_dir = root / "locked"
            locked_dir.mkdir()
            secret = locked_dir / "secret.wav"
            jobs_helpers.write_wav(secret)
            link_to_secret = root / "sub" / "link_secret.wav"
            link_to_secret.symlink_to(secret)
            overlong = str(root / ("a" * 300 + ".wav"))

            locked_dir.chmod(0o000)
            try:
                found_safe = jobs_models.discover_audio_files(
                    [
                        str(spoof_direct),
                        str(loop_a),
                        "bad\x00.wav",
                        str(broken),
                        str(root / "missing.wav"),
                        str(link_to_secret),
                        overlong,
                        str(root),
                    ]
                )
            finally:
                locked_dir.chmod(0o755)
            self.assertEqual(found_safe, [a.resolve(), b.resolve()])

    def test_resolve_warm_models_preset_fallback_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "app"
            pdir = root / "app" / "configs" / "generation"
            pdir.mkdir(parents=True)
            s1_rel = "models/release/s1.pt"
            s2_rel = "models/release/s2.pt"
            (pdir / "fast.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "fast",
                        "version": "v1",
                        "description": "Fast test preset",
                        "stage1": {"models": [{"path": s1_rel, "weight": 1.0}]},
                        "stage2": {"models": [{"path": s2_rel, "weight": 1.0}]},
                    }
                ),
                encoding="utf-8",
            )
            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                # Missing preset checkpoints -> falls back honestly to "default" (not "fast").
                pre_fb, bt_fb, gen_fb = jobs_helpers.make_fake_deps()
                fb_cache = desktop_models.ModelSessionCache()
                o_fb, a_fb, kw_fb, label_fb = jobs_models.resolve_warm_models(
                    fb_cache,
                    {"preset": "fast", "force_cpu": True},
                    app_root=root,
                    pretrained_mod=pre_fb,
                    beat_tracking_mod=bt_fb,
                    generator_mod=gen_fb,
                )
                self.assertEqual(
                    (o_fb, a_fb, kw_fb, label_fb),
                    ("onset_model", "arrow_model", {}, "default"),
                )
                self.assertEqual(fb_cache.status()["warm_preset"], "default")
                pre_fb.resolve_onset_model_path.assert_called_once_with(None)
                pre_fb.resolve_arrow_model_path.assert_called_once_with(None)
                # Second call reuses the cached "default" fallback without reloading.
                _, _, _, label_fb2 = jobs_models.resolve_warm_models(
                    fb_cache,
                    {"preset": "fast", "force_cpu": True},
                    app_root=root,
                    pretrained_mod=pre_fb,
                    beat_tracking_mod=bt_fb,
                    generator_mod=gen_fb,
                )
                self.assertEqual(label_fb2, "default")
                self.assertEqual(bt_fb.load_onset_model_auto.call_count, 1)

                # Present preset checkpoints -> loads preset Stage-1 & Stage-2.
                for rel in (s1_rel, s2_rel):
                    p = root / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"pt")
                pre_p, bt_p, gen_p = jobs_helpers.make_fake_deps()
                o_p, a_p, kw_p, label_p = jobs_models.resolve_warm_models(
                    desktop_models.ModelSessionCache(),
                    {"preset": "fast", "force_cpu": True},
                    app_root=root,
                    pretrained_mod=pre_p,
                    beat_tracking_mod=bt_p,
                    generator_mod=gen_p,
                )
                self.assertEqual(
                    (o_p, a_p, label_p), ("onset_model", "arrow_model", "fast")
                )
                self.assertIn("threshold", kw_p)
                bt_p.load_onset_model_auto.assert_called_once()
                gen_p.load_arrow_model_auto.assert_called_once()

                # Preset with explicit onset + arrow checkpoint overrides.
                pre_ov, bt_ov, gen_ov = jobs_helpers.make_fake_deps()
                jobs_models.resolve_warm_models(
                    desktop_models.ModelSessionCache(),
                    {
                        "preset": "fast",
                        "onset_model_path": "custom_s1.pt",
                        "arrow_model_path": "custom_s2.pt",
                        "force_cpu": True,
                    },
                    app_root=root,
                    pretrained_mod=pre_ov,
                    beat_tracking_mod=bt_ov,
                    generator_mod=gen_ov,
                )
                pre_ov.resolve_onset_model_path.assert_called_once_with("custom_s1.pt")
                pre_ov.resolve_arrow_model_path.assert_called_once_with("custom_s2.pt")

    def test_resolve_warm_models_auto_downloads_verified_preset_from_mirror(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            root = tmp_p / "app"
            mirror = tmp_p / "mirror"
            pdir = root / "app" / "configs" / "generation"
            pdir.mkdir(parents=True)
            s1_rel = "models/release/s1.pt"
            s2_rel = "models/release/s2.pt"
            s1_bytes = b"stage1-mirror"
            s2_bytes = b"stage2-mirror"
            for rel, data in ((s1_rel, s1_bytes), (s2_rel, s2_bytes)):
                src = mirror / rel
                src.parent.mkdir(parents=True, exist_ok=True)
                src.write_bytes(data)

            (pdir / "fast.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "fast",
                        "version": "v1",
                        "description": "Fast hashed",
                        "stage1": {
                            "models": [
                                {
                                    "path": s1_rel,
                                    "weight": 1.0,
                                    "sha256": hashlib.sha256(s1_bytes).hexdigest(),
                                }
                            ]
                        },
                        "stage2": {
                            "models": [
                                {
                                    "path": s2_rel,
                                    "weight": 1.0,
                                    "sha256": hashlib.sha256(s2_bytes).hexdigest(),
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_WEIGHTS_BASE_URL": mirror.as_uri(),
            }
            dl_events: list[str] = []
            pre_m, bt_m, gen_m = jobs_helpers.make_fake_deps()
            with mock.patch.dict(os.environ, env, clear=False):
                o_m, a_m, kw_m, label_m = jobs_models.resolve_warm_models(
                    desktop_models.ModelSessionCache(),
                    {"preset": "fast", "force_cpu": True},
                    app_root=root,
                    on_download_progress=lambda rel, _d, _t: dl_events.append(rel),
                    pretrained_mod=pre_m,
                    beat_tracking_mod=bt_m,
                    generator_mod=gen_m,
                )
            self.assertEqual(
                (o_m, a_m, label_m), ("onset_model", "arrow_model", "fast")
            )
            self.assertIn("threshold", kw_m)
            self.assertEqual(dl_events, [s1_rel, s2_rel])
            self.assertTrue((root / s1_rel).is_file())
            self.assertTrue((root / s2_rel).is_file())
            pre_m.resolve_onset_model_path.assert_not_called()

            # Explicit app_root without STEPCOVNET_APP_ROOT in env uses <app_root>/presets overlay.
            ov_root = tmp_p / "overlay_only_app"
            ov_bundled = ov_root / "app" / "configs" / "generation"
            ov_dir = ov_root / "presets"
            ov_bundled.mkdir(parents=True)
            ov_dir.mkdir(parents=True)
            ov_s1_rel = "models/release/ov_s1.pt"
            ov_s2_rel = "models/release/ov_s2.pt"
            ov_s1_bytes = b"ov-stage1"
            ov_s2_bytes = b"ov-stage2"
            for rel, data in ((ov_s1_rel, ov_s1_bytes), (ov_s2_rel, ov_s2_bytes)):
                src = mirror / rel
                src.parent.mkdir(parents=True, exist_ok=True)
                src.write_bytes(data)
            (ov_bundled / "fast.json").write_text(
                (pdir / "fast.json").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (ov_dir / "fast.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "fast",
                        "version": "2026.12.29-overlay-job",
                        "description": "Overlay fast",
                        "stage1": {
                            "models": [
                                {
                                    "path": ov_s1_rel,
                                    "weight": 1.0,
                                    "sha256": hashlib.sha256(ov_s1_bytes).hexdigest(),
                                }
                            ]
                        },
                        "stage2": {
                            "models": [
                                {
                                    "path": ov_s2_rel,
                                    "weight": 1.0,
                                    "sha256": hashlib.sha256(ov_s2_bytes).hexdigest(),
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"STEPCOVNET_WEIGHTS_BASE_URL": mirror.as_uri()},
                clear=True,
            ):
                pre_ov2, bt_ov2, gen_ov2 = jobs_helpers.make_fake_deps()
                _, _, _, label_ov2 = jobs_models.resolve_warm_models(
                    desktop_models.ModelSessionCache(),
                    {"preset": "fast", "force_cpu": True},
                    app_root=ov_root,
                    pretrained_mod=pre_ov2,
                    beat_tracking_mod=bt_ov2,
                    generator_mod=gen_ov2,
                )
            self.assertEqual(label_ov2, "fast")
            self.assertTrue((ov_root / ov_s1_rel).is_file())
            self.assertTrue((ov_root / ov_s2_rel).is_file())
            self.assertFalse((ov_root / s1_rel).exists())

            # Invalid mirror URL or missing preset manifest falls back cleanly.
            with mock.patch.dict(
                os.environ,
                {**env, "STEPCOVNET_WEIGHTS_BASE_URL": "ftp://invalid.example"},
                clear=False,
            ):
                pre_inv, bt_inv, gen_inv = jobs_helpers.make_fake_deps()
                jobs_models.resolve_warm_models(
                    desktop_models.ModelSessionCache(),
                    {"preset": "nonexistent_preset", "force_cpu": True},
                    app_root=tmp_p / "empty_app",
                    pretrained_mod=pre_inv,
                    beat_tracking_mod=bt_inv,
                    generator_mod=gen_inv,
                )
                pre_inv.resolve_onset_model_path.assert_called_once_with(None)

            # End-to-end execute_single_generation surfaces download stage messages.
            fresh_root = tmp_p / "fresh_app"
            fresh_pdir = fresh_root / "app" / "configs" / "generation"
            fresh_pdir.mkdir(parents=True)
            (fresh_pdir / "fast.json").write_text(
                (pdir / "fast.json").read_text(encoding="utf-8"), encoding="utf-8"
            )
            audio = tmp_p / "dl_song.wav"
            jobs_helpers.write_wav(audio)
            stage_msgs: list[str] = []
            with mock.patch.dict(
                os.environ,
                {
                    presets.APP_ROOT_ENV_VAR: str(fresh_root),
                    presets.PRESETS_ENV_VAR: str(fresh_pdir),
                    "STEPCOVNET_WEIGHTS_BASE_URL": mirror.as_uri(),
                },
                clear=False,
            ):
                pre_e, bt_e, gen_e = jobs_helpers.make_fake_deps()
                desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p / "dl_out"),
                    settings={"preset": "fast", "force_cpu": True},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=threading.Event(),
                    on_stage=lambda _s, _p, msg, _b: stage_msgs.append(msg),
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    app_root=fresh_root,
                    pretrained_mod=pre_e,
                    beat_tracking_mod=bt_e,
                    generator_mod=gen_e,
                )
            self.assertTrue(any("Downloading s1.pt" in m for m in stage_msgs))

    def test_pre_cancelled_warm_models_and_public_stage_helpers(self) -> None:
        pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
        pre_ev = threading.Event()
        pre_ev.set()
        with self.assertRaises(jobs_models.JobCancelledError):
            jobs_models.resolve_warm_models(
                desktop_models.ModelSessionCache(),
                {"preset": "default"},
                cancel_event=pre_ev,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )

        stages = jobs_models.set_stage_state(
            jobs_models.make_initial_stages(), "stage1", stage_progress=0.4
        )
        self.assertEqual(stages[2]["progress"], 0.4)
        self.assertEqual(jobs_models.collect_torch_modules(None), [])

    def test_queue_add_paths_reads_metadata_outside_queue_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = pathlib.Path(tmp) / "song.wav"
            jobs_helpers.write_wav(audio)
            qm = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
            )
            snap_ok: list[bool] = []
            real_read = desktop_jobs.jobs_queue.audio_metadata.read_audio_metadata

            def _probe_snapshot(path: str | pathlib.Path) -> object:
                t = threading.Thread(
                    target=lambda: snap_ok.append(isinstance(qm.snapshot(), dict)),
                    daemon=True,
                )
                t.start()
                t.join(timeout=2.0)
                return real_read(path)

            with mock.patch.object(
                desktop_jobs.jobs_queue.audio_metadata,
                "read_audio_metadata",
                side_effect=_probe_snapshot,
                autospec=True,
            ):
                snap = qm.add_paths([str(audio)])
            self.assertEqual(len(snap["items"]), 1)
            self.assertEqual(snap_ok, [True])

            # Failed start() preserves prior pack_name/output_dir/status and allows recovery.
            out_dir = pathlib.Path(tmp) / "out"
            pre_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            qm2 = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pre_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm2.add_paths([str(audio)], pack_name="Original", output_dir=str(out_dir))
            with (
                mock.patch.object(
                    threading.Thread,
                    "start",
                    side_effect=RuntimeError("thread limit"),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                qm2.start(
                    settings={"preset": "default"},
                    pack_name="ShouldNotCommit",
                    output_dir=str(pathlib.Path(tmp) / "other_out"),
                )
            rolled = qm2.snapshot()
            self.assertEqual(rolled["status"], "idle")
            self.assertEqual(rolled["pack_name"], "Original")
            self.assertEqual(rolled["output_dir"], str(out_dir))
            # Subsequent start() recovers cleanly.
            sub = qm2.subscribe()
            qm2.start(settings={"preset": "default"})
            done_snap = None
            for _ in range(30):
                cur = sub.get(timeout=5.0)
                if cur["status"] == "idle" and cur["items"][0]["status"] == "done":
                    done_snap = cur
                    break
            qm2.unsubscribe(sub)
            self.assertIsNotNone(done_snap)


if __name__ == "__main__":
    unittest.main()
