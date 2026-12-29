import hashlib
import http.server
import json
import os
import pathlib
import tempfile
import threading
import time
import types
import unittest
import wave
from unittest import mock

import torch

from stepcovnet.desktop import jobs as desktop_jobs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.generator import presets


def _write_wav(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 1600)


class _FakeOutputData:
    def __init__(self, title: str, bpm: int = 128) -> None:
        self.title = title
        self.bpm = bpm
        self.offset = -0.1
        self.beat_grid = types.SimpleNamespace(bpm=float(bpm))

    def generate_sm_output(self, *, music_filename: str = "") -> str:
        return (
            f"#TITLE:{self.title};\n#MUSIC:{music_filename};\n"
            "#OFFSET:-0.100000;\n#BPMS:0.000=128.000;\n"
            "#NOTES:\n dance-single:\n StepCOVNet:\n Hard:\n 8:\n 0,0,0,0,0:\n"
            "1000\n0100\n0010\n0001\n;\n"
        )

    def generate_txt_output(self) -> str:
        return f"TITLE {self.title}\nBPM {self.bpm}\nNOTES\n"


def _make_fake_generator(
    output_dir_holder: list[pathlib.Path] | None = None,
) -> mock.Mock:
    gen = mock.Mock(
        spec=[
            "load_arrow_model_auto",
            "generate_output_data",
            "export_stepmania_song_folder",
        ]
    )
    gen.load_arrow_model_auto.return_value = "arrow_model"
    gen.generate_output_data.side_effect = lambda **kw: _FakeOutputData(
        kw["song_title"]
    )

    def _export(
        output_data: _FakeOutputData, *, audio_path: str, output_dir: pathlib.Path
    ):
        song_dir = pathlib.Path(output_dir) / output_data.title
        song_dir.mkdir(parents=True, exist_ok=True)
        sm_p = song_dir / f"{output_data.title}.sm"
        sm_p.write_text(
            output_data.generate_sm_output(
                music_filename=pathlib.Path(audio_path).name
            ),
            encoding="utf-8",
        )
        dst_audio = song_dir / pathlib.Path(audio_path).name
        dst_audio.write_bytes(pathlib.Path(audio_path).read_bytes())
        if output_dir_holder is not None:
            output_dir_holder.append(song_dir)
        return types.SimpleNamespace(
            song_dir=song_dir,
            sm_path=sm_p,
            audio_path=dst_audio,
            jacket_path=None,
            banner_path=None,
            background_path=None,
        )

    gen.export_stepmania_song_folder.side_effect = _export
    return gen


def _make_fake_deps() -> tuple[mock.Mock, mock.Mock, mock.Mock]:
    pretrained_stub = mock.Mock(
        spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
    )
    pretrained_stub.resolve_onset_model_path.return_value = "o.pt"
    pretrained_stub.resolve_arrow_model_path.return_value = "a.pt"
    bt_stub = mock.Mock(spec=["load_onset_model_auto"])
    bt_stub.load_onset_model_auto.return_value = "onset_model"
    gen_stub = _make_fake_generator()
    return pretrained_stub, bt_stub, gen_stub


class DiscoverAndExecuteTest(unittest.TestCase):
    def test_discover_audio_files_deduplicates_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            a = root / "a.wav"
            b = root / "sub" / "b.mp3"
            txt = root / "note.txt"
            _write_wav(a)
            b.parent.mkdir()
            b.write_bytes(b"mp3")
            txt.write_text("hi", encoding="utf-8")

            found = desktop_jobs.discover_audio_files(
                [str(a), str(a), str(root), "", str(txt)]
            )
            self.assertEqual(found, [a.resolve(), b.resolve()])

    def test_execute_validation_cancel_and_warm_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            out_dir = tmp_p / "out"
            _write_wav(audio)
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            stages: list[str] = []

            with self.assertRaises(ValueError):
                desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir="",
                    settings={"preset": "default"},
                    session_cache=cache,
                    cancel_event=threading.Event(),
                    on_stage=lambda s, *_: stages.append(s),
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            cancelled = threading.Event()
            cancelled.set()
            with self.assertRaises(desktop_jobs.JobCancelledError):
                desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                    session_cache=cache,
                    cancel_event=cancelled,
                    on_stage=lambda s, *_: stages.append(s),
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            # Preview mode stages into preview_dir with saved=False when output_dir="".
            c_prev = desktop_jobs.execute_single_generation(
                audio_path=str(audio),
                output_dir="",
                preview_dir=tmp_p / "previews",
                settings={"preset": "default"},
                session_cache=cache,
                cancel_event=threading.Event(),
                on_stage=lambda s, *_: stages.append(s),
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertFalse(c_prev["saved"])
            self.assertEqual(c_prev["output_dir"], "")
            self.assertTrue(pathlib.Path(c_prev["sm_path"]).is_file())

            # First run loads models with all 5 difficulties (omits `difficulties`
            # override so pipeline_pack runs dynamic meter estimation).
            c1 = desktop_jobs.execute_single_generation(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default", "export_song_folder": True, "bpm": 128},
                session_cache=cache,
                cancel_event=threading.Event(),
                on_stage=lambda s, *_: stages.append(s),
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            first_call_kwargs = gen_stub.generate_output_data.call_args.kwargs
            self.assertTrue(first_call_kwargs["all_difficulties"])
            self.assertNotIn("difficulties", first_call_kwargs)
            self.assertNotIn("threshold", first_call_kwargs)

            # Second run reuses warm cache, selects a subset of difficulties, and
            # writes a standalone .sm file when export_song_folder is False.
            c2 = desktop_jobs.execute_single_generation(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={
                    "preset": "default",
                    "difficulties": ["Challenge", "Hard"],
                    "export_song_folder": False,
                },
                session_cache=cache,
                cancel_event=threading.Event(),
                on_stage=lambda s, *_: stages.append(s),
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            second_call_kwargs = gen_stub.generate_output_data.call_args.kwargs
            self.assertEqual(
                [p.name for p in second_call_kwargs["difficulties"]],
                ["Hard", "Challenge"],
            )
            self.assertEqual(bt_stub.load_onset_model_auto.call_count, 1)
            self.assertEqual(gen_stub.load_arrow_model_auto.call_count, 1)
            self.assertEqual(c1["bpm"], 128.0)
            self.assertEqual(len(c1["difficulties"]), 1)
            self.assertTrue(c2["sm_path"].endswith(".sm"))
            self.assertEqual(c2["song_dir"], "")
            self.assertEqual(
                stages[:6],
                ["audio", "beats", "beats", "stage1", "stage2", "export"],
            )

            # force_cpu=True forwards device=cpu to non-preset model loaders.
            desktop_jobs.resolve_warm_models(
                desktop_models.ModelSessionCache(),
                {"preset": "default", "force_cpu": True},
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertEqual(
                bt_stub.load_onset_model_auto.call_args.kwargs["device"],
                torch.device("cpu"),
            )
            self.assertEqual(
                gen_stub.load_arrow_model_auto.call_args.kwargs["device"],
                torch.device("cpu"),
            )

    def test_cancel_aborts_immediately_and_triggers_torch_forward_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "cancel.wav"
            _write_wav(audio)
            cache = desktop_models.ModelSessionCache()
            onset_mod = torch.nn.Linear(4, 4)
            arrow_mod = types.SimpleNamespace(model=torch.nn.Linear(4, 4))

            started = threading.Event()
            release_gate = threading.Event()
            pretrained_stub = mock.Mock(
                spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
            )
            pretrained_stub.resolve_onset_model_path.return_value = "o.pt"
            pretrained_stub.resolve_arrow_model_path.return_value = "a.pt"
            bt_stub = mock.Mock(spec=["load_onset_model_auto"])
            bt_stub.load_onset_model_auto.return_value = onset_mod
            gen_stub = _make_fake_generator()
            gen_stub.load_arrow_model_auto.return_value = arrow_mod

            def _slow_generate(**kw):
                started.set()
                release_gate.wait(timeout=5.0)
                # Next forward pass must raise JobCancelledError via pre-hook.
                kw["onset_model"](torch.zeros(1, 4))
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _slow_generate
            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            snap = jm.start_job(
                audio_path=str(audio),
                output_dir="",
                settings={"preset": "default"},
            )
            q = jm.subscribe(snap["job_id"])
            assert q is not None
            self.assertTrue(started.wait(timeout=5.0))

            # Cancel returns immediately with status=cancelled while worker is mid-flight.
            cancelled = jm.cancel_job(snap["job_id"])
            self.assertIsNotNone(cancelled)
            assert cancelled is not None
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertFalse(jm.is_running())

            events: list[tuple[str, dict]] = []
            while True:
                item = q.get(timeout=5.0)
                if item is None:
                    break
                events.append(item)
            self.assertEqual(events[-1][0], "cancelled")

            release_gate.set()
            # Hooks are cleaned up in finally and cancelled job never records a chart.
            deadline = threading.Event()
            for _ in range(40):
                if len(onset_mod._forward_pre_hooks) == 0:
                    break
                deadline.wait(0.05)
            self.assertEqual(len(onset_mod._forward_pre_hooks), 0)
            self.assertEqual(len(arrow_mod.model._forward_pre_hooks), 0)
            self.assertEqual(created, [])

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
                pre_fb, bt_fb, gen_fb = _make_fake_deps()
                fb_cache = desktop_models.ModelSessionCache()
                o_fb, a_fb, kw_fb, label_fb = desktop_jobs.resolve_warm_models(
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
                _, _, _, label_fb2 = desktop_jobs.resolve_warm_models(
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
                pre_p, bt_p, gen_p = _make_fake_deps()
                o_p, a_p, kw_p, label_p = desktop_jobs.resolve_warm_models(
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
                pre_ov, bt_ov, gen_ov = _make_fake_deps()
                desktop_jobs.resolve_warm_models(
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
            import hashlib  # noqa: PLC0415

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
            pre_m, bt_m, gen_m = _make_fake_deps()
            with mock.patch.dict(os.environ, env, clear=False):
                o_m, a_m, kw_m, label_m = desktop_jobs.resolve_warm_models(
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
                pre_ov2, bt_ov2, gen_ov2 = _make_fake_deps()
                _, _, _, label_ov2 = desktop_jobs.resolve_warm_models(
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
                pre_inv, bt_inv, gen_inv = _make_fake_deps()
                desktop_jobs.resolve_warm_models(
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
            _write_wav(audio)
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
                pre_e, bt_e, gen_e = _make_fake_deps()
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

    def test_execute_hooks_assets_invalid_offset_cuda_and_stage2_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            out_dir = tmp_p / "out"
            _write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()

            with self.assertRaises(ValueError):
                desktop_jobs.execute_single_generation(
                    audio_path="",
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: str(p),
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            m1 = torch.nn.Linear(4, 4)
            m2 = torch.nn.Linear(4, 4)
            deep_leaf = torch.nn.Linear(4, 4)
            deep_wrapper = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    model=types.SimpleNamespace(
                        model=types.SimpleNamespace(model=deep_leaf)
                    )
                )
            )
            onset_wrapper = types.SimpleNamespace(
                models=[m1, m1, None],
                members=deep_wrapper,
            )
            arrow_wrapper = types.SimpleNamespace(model=m2)
            bt_stub.load_onset_model_auto.return_value = onset_wrapper
            gen_stub.load_arrow_model_auto.return_value = arrow_wrapper

            class _BadOffsetOutputData(_FakeOutputData):
                def generate_sm_output(self, *, music_filename: str = "") -> str:
                    return (
                        f"#TITLE:{self.title};\n#MUSIC:{music_filename};\n"
                        "#OFFSET:not-a-float;\n#BPMS:0.000=128.000;\n"
                        "#NOTES:\n dance-single:\n StepCOVNet:\n Hard:\n 8:\n 0,0,0,0,0:\n"
                        "1000\n0100\n0010\n0001\n;\n"
                    )

            def _gen_with_hooks(**kw):
                m1(torch.zeros(1, 4))
                m1(torch.zeros(1, 4))
                m2(torch.zeros(1, 4))
                m2(torch.zeros(1, 4))
                return _BadOffsetOutputData(kw["song_title"])

            def _export_with_assets(
                output_data: _FakeOutputData,
                *,
                audio_path: str,
                output_dir: pathlib.Path,
            ):
                song_dir = pathlib.Path(output_dir) / output_data.title
                song_dir.mkdir(parents=True, exist_ok=True)
                sm_p = song_dir / f"{output_data.title}.sm"
                sm_p.write_text(
                    output_data.generate_sm_output(
                        music_filename=pathlib.Path(audio_path).name
                    ),
                    encoding="utf-8",
                )
                jacket = song_dir / "jacket.png"
                banner = song_dir / "banner.png"
                bg = song_dir / "bg.png"
                for img in (jacket, banner, bg):
                    img.write_bytes(b"png")
                return types.SimpleNamespace(
                    song_dir=song_dir,
                    sm_path=sm_p,
                    audio_path=None,
                    jacket_path=jacket,
                    banner_path=banner,
                    background_path=bg,
                )

            gen_stub.generate_output_data.side_effect = _gen_with_hooks
            gen_stub.export_stepmania_song_folder.side_effect = _export_with_assets

            stages: list[str] = []
            with (
                mock.patch.object(
                    torch.cuda, "is_available", return_value=True, autospec=True
                ),
                mock.patch.object(torch.cuda, "empty_cache", autospec=True) as m_empty,
            ):
                chart = desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default", "export_song_folder": True},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=threading.Event(),
                    on_stage=lambda s, *_: stages.append(s),
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
            m_empty.assert_called_once()
            self.assertEqual(chart["offset_sec"], 0.0)
            self.assertEqual(chart["cover_url"], "/api/media/jacket.png")
            self.assertEqual(chart["banner_url"], "/api/media/banner.png")
            self.assertEqual(chart["bg_url"], "/api/media/bg.png")
            self.assertEqual(chart["audio_path"], str(audio.resolve()))
            self.assertEqual(stages.count("stage1"), 1)
            self.assertEqual(stages.count("stage2"), 1)

            # Stage-2 forward pre-hook raises JobCancelledError when cancelled mid-run.
            cancel_ev = threading.Event()

            def _cancel_before_stage2(**kw):
                m1(torch.zeros(1, 4))
                cancel_ev.set()
                m2(torch.zeros(1, 4))
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _cancel_before_stage2
            with self.assertRaises(desktop_jobs.JobCancelledError):
                desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=cancel_ev,
                    on_stage=lambda *_: None,
                    register_media=lambda p: str(p),
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )


class JobAndQueueManagerTest(unittest.TestCase):
    def test_job_manager_streams_events_and_cancels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "track.wav"
            out_dir = tmp_p / "out"
            _write_wav(audio)
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertIsNone(jm.get_active_job())
            self.assertIsNone(jm.cancel_job("missing"))
            with self.assertRaises(ValueError):
                jm.start_job(audio_path=str(audio), output_dir="", settings={})

            snap = jm.start_job(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            q = jm.subscribe(snap["job_id"])
            assert q is not None
            events: list[tuple[str, dict]] = []
            while True:
                item = q.get(timeout=5.0)
                if item is None:
                    break
                events.append(item)
            jm.unsubscribe(snap["job_id"], q)
            self.assertEqual(events[-1][0], "done")
            self.assertEqual(len(created), 1)
            self.assertIsNotNone(jm.get_job(snap["job_id"]))

            # Error path when audio missing.
            err_snap = jm.start_job(
                audio_path=str(tmp_p / "nope.wav"),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            eq = jm.subscribe(err_snap["job_id"])
            assert eq is not None
            err_events = []
            while True:
                item = eq.get(timeout=5.0)
                if item is None:
                    break
                err_events.append(item)
            self.assertEqual(err_events[-1][0], "error")

    def test_queue_manager_sequential_reuse_retry_remove_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "in" / "one.wav"
            a2 = tmp_p / "in" / "two.wav"
            out_dir = tmp_p / "out"
            _write_wav(a1)
            _write_wav(a2)
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            created: list[dict] = []
            qm = desktop_jobs.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            with self.assertRaises(ValueError):
                qm.start(settings={"preset": "default"}, output_dir="")

            sub = qm.subscribe()
            snap = qm.add_paths(
                [str(tmp_p / "in")], pack_name="MyPack", output_dir=str(out_dir)
            )
            self.assertEqual(len(snap["items"]), 2)
            first_id = snap["items"][0]["id"]
            qm.remove_item(first_id)
            self.assertEqual(len(qm.snapshot()["items"]), 1)

            qm.add_paths([str(a1)])
            qm.start(settings={"preset": "default"})
            final_snap = None
            for _ in range(50):
                cur = sub.get(timeout=5.0)
                if (
                    cur["status"] == "idle"
                    and cur["items"]
                    and all(i["status"] == "done" for i in cur["items"])
                ):
                    final_snap = cur
                    break
            qm.unsubscribe(sub)
            self.assertIsNotNone(final_snap)
            self.assertEqual(len(created), 2)
            # Warm cache reused across both queue items!
            self.assertEqual(bt_stub.load_onset_model_auto.call_count, 1)
            self.assertEqual(gen_stub.load_arrow_model_auto.call_count, 1)

            item_id = final_snap["items"][0]["id"]
            self.assertEqual(qm.retry_item(item_id)["items"][0]["status"], "queued")
            self.assertEqual(qm.pause()["status"], "idle")
            self.assertEqual(qm.cancel()["status"], "cancelled")
            self.assertEqual(qm.clear()["items"], [])

            # Mutual exclusion: busy check rejects overlapping start.
            busy_qm = desktop_jobs.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                is_other_busy=lambda: True,
            )
            with self.assertRaises(ValueError):
                busy_qm.start(settings={"preset": "default"}, output_dir=str(out_dir))
            busy_jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                is_other_busy=lambda: True,
            )
            with self.assertRaises(ValueError):
                busy_jm.start_job(
                    audio_path=str(a1),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                )

    def test_job_manager_active_heartbeat_unsubscribe_and_cancel_races(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "track.wav"
            out_dir = tmp_p / "out"
            _write_wav(audio)
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            started = threading.Event()
            release = threading.Event()

            def _slow_gen(**kw):
                started.set()
                release.wait(timeout=5.0)
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _slow_gen
            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertIsNone(jm.subscribe("missing"))
            with self.assertRaises(ValueError):
                jm.start_job(audio_path="", output_dir=str(out_dir), settings={})

            snap1 = jm.start_job(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            job1_id = snap1["job_id"]
            self.assertTrue(started.wait(timeout=5.0))
            self.assertTrue(jm.is_running())
            active = jm.get_active_job()
            self.assertIsNotNone(active)
            assert active is not None
            self.assertEqual(active["job_id"], job1_id)

            with self.assertRaises(ValueError):
                jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                )

            q_hb = jm.subscribe(job1_id)
            q_drop = jm.subscribe(job1_id)
            assert q_hb is not None and q_drop is not None
            jm.unsubscribe(job1_id, q_drop)

            saw_heartbeat = False
            for _ in range(10):
                ev = q_hb.get(timeout=3.0)
                assert ev is not None
                if ev[0] == "heartbeat":
                    saw_heartbeat = True
                    break
            self.assertTrue(saw_heartbeat)

            # Cancel Job 1 while it still holds _exec_lock; second cancel hits non-running path.
            jm.cancel_job(job1_id)
            again = jm.cancel_job(job1_id)
            self.assertIsNotNone(again)
            assert again is not None
            self.assertEqual(again["status"], "cancelled")

            q_done = jm.subscribe(job1_id)
            assert q_done is not None
            self.assertEqual(q_done.get(timeout=1.0)[0], "cancelled")
            self.assertIsNone(q_done.get(timeout=1.0))

            # Start Job 2 while Job 1 still holds _exec_lock, cancel Job 2 before it enters.
            snap2 = jm.start_job(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            job2_id = snap2["job_id"]
            jm.cancel_job(job2_id)
            release.set()

            # Wait for both worker threads to unwind cleanly.
            deadline = threading.Event()
            for _ in range(40):
                if not jm.is_running():
                    break
                deadline.wait(0.05)

            # Cancel during register_media (after execute_single_generation's last check).
            _, bt_post, gen_post = _make_fake_deps()
            post_created: list[dict] = []
            active_id_holder: list[str] = []
            jm_post: desktop_jobs.JobManager

            def _cancel_on_register(path: str | pathlib.Path) -> str:
                if active_id_holder:
                    jm_post.cancel_job(active_id_holder[0])
                return f"/api/media/{pathlib.Path(path).name}"

            jm_post = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                _cancel_on_register,
                post_created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_post,
                generator_mod=gen_post,
            )
            snap3 = jm_post.start_job(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            active_id_holder.append(snap3["job_id"])
            q3 = jm_post.subscribe(snap3["job_id"])
            assert q3 is not None
            while q3.get(timeout=5.0) is not None:
                pass
            self.assertEqual(post_created, [])

    def test_job_manager_preserves_prior_bpm_across_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "bpm.wav"
            out_dir = tmp_p / "out"
            _write_wav(audio)

            def _fake_exec(**kw):
                kw["on_stage"]("beats", 0.3, "Tracking", 132.5)
                kw["on_stage"]("stage1", 0.5, "Timing", None)
                return {
                    "id": "chart1",
                    "title": "bpm",
                    "bpm": 132.5,
                    "saved": True,
                }

            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: str(p),
                created.append,
            )
            with mock.patch.object(
                desktop_jobs,
                "execute_single_generation",
                side_effect=_fake_exec,
                autospec=True,
            ):
                snap = jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                )
                q = jm.subscribe(snap["job_id"])
                assert q is not None
                events: list[tuple[str, dict]] = []
                while True:
                    ev = q.get(timeout=5.0)
                    if ev is None:
                        break
                    events.append(ev)
            self.assertEqual(events[-1][0], "done")
            self.assertEqual(events[-1][1]["bpm"], 132.5)
            self.assertEqual(len(created), 1)

    def test_queue_manager_pause_resume_cancel_clear_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "in" / "one.wav"
            a2 = tmp_p / "in" / "two.wav"
            out_dir = tmp_p / "out"
            _write_wav(a1)
            _write_wav(a2)

            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            started = threading.Event()
            release = threading.Event()

            def _gated_gen(**kw):
                started.set()
                release.wait(timeout=5.0)
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gated_gen
            created: list[dict] = []
            qm = desktop_jobs.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertFalse(qm.is_running())
            sub = qm.subscribe()
            qm.unsubscribe(sub)
            qm.unsubscribe(sub)

            qm.add_paths([str(a1), str(a2)], output_dir=str(out_dir))
            qm.start(settings={"preset": "default"}, pack_name="PackA")
            self.assertTrue(started.wait(timeout=5.0))
            self.assertTrue(qm.is_running())

            # Pause while running, resume while worker still alive, then pause again.
            self.assertEqual(qm.pause()["status"], "paused")
            self.assertEqual(
                qm.start(settings={"preset": "default"})["status"], "running"
            )
            self.assertEqual(qm.pause()["status"], "paused")
            release.set()

            deadline = threading.Event()
            for _ in range(60):
                if not qm.is_running():
                    break
                deadline.wait(0.05)
            self.assertFalse(qm.is_running())
            paused_snap = qm.snapshot()
            self.assertEqual(paused_snap["status"], "paused")
            self.assertEqual(paused_snap["items"][0]["status"], "done")
            self.assertEqual(paused_snap["items"][1]["status"], "queued")
            # Non-matching retry_item scans all items without mutating.
            qm.retry_item("nonexistent-item")

            # Clear while running keeps active item; cancel stops mid-run item and loop.
            started.clear()
            release.clear()
            qm2 = desktop_jobs.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm2.add_paths([str(a1), str(a2)], output_dir=str(out_dir))
            qm2.start(settings={"preset": "default"})
            self.assertTrue(started.wait(timeout=5.0))
            cleared_snap = qm2.clear()
            self.assertEqual(len(cleared_snap["items"]), 1)
            self.assertEqual(cleared_snap["status"], "running")
            qm2.cancel()
            self.assertFalse(qm2.is_running())
            release.set()
            worker = qm2._worker  # noqa: SLF001
            if worker is not None:
                worker.join(timeout=3.0)
            cancelled_snap = qm2.snapshot()
            self.assertEqual(cancelled_snap["status"], "cancelled")
            self.assertEqual(cancelled_snap["items"][0]["status"], "cancelled")

            # Error path inside QueueManager._run_loop marks item failed.
            _, bt_err, gen_err = _make_fake_deps()
            gen_err.generate_output_data.side_effect = RuntimeError("queue boom")
            qm_err = desktop_jobs.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_err,
                generator_mod=gen_err,
            )
            qm_err.add_paths([str(a1)], output_dir=str(out_dir))
            qm_err.start(settings={"preset": "default"})
            for _ in range(60):
                if not qm_err.is_running():
                    break
                deadline.wait(0.05)
            err_snap = qm_err.snapshot()
            self.assertEqual(err_snap["items"][0]["status"], "error")
            self.assertIn("queue boom", err_snap["items"][0]["error"])

    def test_aux_model_eviction_wiring_and_start_during_eviction_race(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            a1 = root / "song1.mp3"
            a2 = root / "song2.mp3"
            a1.write_bytes(b"a1")
            a2.write_bytes(b"a2")
            out_dir = root / "out"
            out_dir.mkdir()

            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()

            # Single-song default evicts aux models; evict_aux_models=False offloads only.
            evict_calls: list[bool] = []
            with mock.patch.object(
                desktop_models,
                "release_aux_feature_models",
                side_effect=lambda *, evict=True: evict_calls.append(bool(evict)),
                autospec=True,
            ):
                desktop_jobs.execute_single_generation(
                    audio_path=str(a1),
                    output_dir=out_dir,
                    settings={"preset": "default"},
                    session_cache=cache,
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
                desktop_jobs.execute_single_generation(
                    audio_path=str(a1),
                    output_dir=out_dir,
                    settings={"preset": "default"},
                    evict_aux_models=False,
                    session_cache=cache,
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
            self.assertEqual(evict_calls, [True, False])

            # QueueManager passes evict_aux_models=False per item, evicts once on
            # exit, and re-enters the loop if start() arrives during final eviction.
            evicting_started = threading.Event()
            release_evict = threading.Event()
            q_evict_calls: list[bool] = []

            def _evict_hook(*, evict: bool = True) -> None:
                q_evict_calls.append(bool(evict))
                if evict and q_evict_calls.count(True) == 1:
                    evicting_started.set()
                    release_evict.wait(timeout=5.0)

            created: list[dict] = []
            qm = desktop_jobs.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            with mock.patch.object(
                desktop_models,
                "release_aux_feature_models",
                side_effect=_evict_hook,
                autospec=True,
            ):
                qm.add_paths([str(a1)], output_dir=str(out_dir))
                qm.start(settings={"preset": "default"})
                self.assertTrue(evicting_started.wait(timeout=5.0))
                # Enqueue & start a second song while worker is inside final eviction.
                qm.add_paths([str(a2)], output_dir=str(out_dir))
                qm.start(settings={"preset": "default"})
                release_evict.set()
                deadline = threading.Event()
                for _ in range(100):
                    if not qm.is_running():
                        break
                    deadline.wait(0.05)

            snap = qm.snapshot()
            self.assertEqual(snap["status"], "idle")
            self.assertEqual([it["status"] for it in snap["items"]], ["done", "done"])
            self.assertEqual(q_evict_calls, [False, True, False, True])

    def test_studio_cancel_mid_model_download_then_retry_completes_without_freezing(
        self,
    ) -> None:
        s1_bytes = b"stage1-checkpoint-payload" * 4096
        s2_bytes = b"stage2-checkpoint-payload" * 4096
        s1_sha = hashlib.sha256(s1_bytes).hexdigest()
        s2_sha = hashlib.sha256(s2_bytes).hexdigest()

        first_req_stalled = threading.Event()
        release_first_req = threading.Event()
        req_count = {"s1": 0}
        count_lock = threading.Lock()

        class _FlakyModelMirror(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.endswith("/s1.pt"):
                    with count_lock:
                        req_count["s1"] += 1
                        attempt = req_count["s1"]
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(s1_bytes)))
                    self.end_headers()
                    try:
                        if attempt == 1:
                            # First attempt stalls mid-download so user cancels here.
                            self.wfile.write(s1_bytes[:4096])
                            self.wfile.flush()
                            first_req_stalled.set()
                            release_first_req.wait(timeout=10.0)
                        else:
                            self.wfile.write(s1_bytes)
                            self.wfile.flush()
                    except OSError:
                        return
                    return
                if self.path.endswith("/s2.pt"):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(s2_bytes)))
                    self.end_headers()
                    try:
                        self.wfile.write(s2_bytes)
                        self.wfile.flush()
                    except OSError:
                        return
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyModelMirror)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = pathlib.Path(tmp)
                root = tmp_p / "portable"
                pdir = root / "app" / "configs" / "generation"
                pdir.mkdir(parents=True)
                (pdir / "fast.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "name": "fast",
                            "version": "v1",
                            "description": "Fast retry test",
                            "stage1": {
                                "models": [
                                    {
                                        "path": "models/release/s1.pt",
                                        "weight": 1.0,
                                        "sha256": s1_sha,
                                    }
                                ]
                            },
                            "stage2": {
                                "models": [
                                    {
                                        "path": "models/release/s2.pt",
                                        "weight": 1.0,
                                        "sha256": s2_sha,
                                    }
                                ]
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                audio = tmp_p / "song.wav"
                _write_wav(audio)
                pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
                created: list[dict] = []
                jm = desktop_jobs.JobManager(
                    desktop_models.ModelSessionCache(),
                    lambda p: f"/api/media/{pathlib.Path(p).name}",
                    created.append,
                    app_root=root,
                    preview_dir=tmp_p / "previews",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
                env = {
                    presets.APP_ROOT_ENV_VAR: str(root),
                    presets.PRESETS_ENV_VAR: str(pdir),
                    "STEPCOVNET_WEIGHTS_BASE_URL": f"http://127.0.0.1:{port}",
                }
                with mock.patch.dict(os.environ, env, clear=False):
                    # 1. Start generation; wait until it stalls mid-download of s1.pt.
                    j1 = jm.start_job(
                        audio_path=str(audio),
                        output_dir="",
                        settings={"preset": "fast", "force_cpu": True},
                    )
                    self.assertTrue(first_req_stalled.wait(timeout=5.0))

                    # 2. Cancel midway through downloading models.
                    jm.cancel_job(j1["job_id"])

                    # 3. Immediately retry — must NOT freeze at "Starting".
                    t0 = time.monotonic()
                    j2 = jm.start_job(
                        audio_path=str(audio),
                        output_dir="",
                        settings={"preset": "fast", "force_cpu": True},
                    )
                    q2 = jm.subscribe(j2["job_id"])
                    assert q2 is not None
                    events2: list[tuple[str, dict]] = []
                    while True:
                        ev = q2.get(timeout=5.0)
                        if ev is None:
                            break
                        events2.append(ev)
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 3.0)
                    self.assertEqual(events2[-1][0], "done")
                    self.assertEqual(len(created), 1)
                    self.assertEqual(created[0]["preset"], "fast")
        finally:
            release_first_req.set()
            srv.shutdown()
            srv.server_close()

    def test_retry_while_previous_job_unwinding_reports_waiting_and_is_cancellable(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "wait.wav"
            _write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            in_first = threading.Event()
            release_first = threading.Event()
            calls = {"n": 0}

            def _gen(**kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    in_first.set()
                    release_first.wait(timeout=5.0)
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen
            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )

            j1 = jm.start_job(
                audio_path=str(audio),
                output_dir="",
                settings={"preset": "default"},
            )
            self.assertTrue(in_first.wait(timeout=5.0))
            jm.cancel_job(j1["job_id"])

            # Start Job 2 while Job 1 is still inside an uninterruptible call.
            j2 = jm.start_job(
                audio_path=str(audio),
                output_dir="",
                settings={"preset": "default"},
            )
            q2 = jm.subscribe(j2["job_id"])
            assert q2 is not None
            saw_waiting = False
            for _ in range(20):
                ev = q2.get(timeout=3.0)
                assert ev is not None
                if "Waiting for previous run to stop" in str(ev[1].get("message", "")):
                    saw_waiting = True
                    break
            self.assertTrue(saw_waiting)

            # Cancelling Job 2 while waiting aborts it without blocking on Job 1.
            jm.cancel_job(j2["job_id"])
            while q2.get(timeout=3.0) is not None:
                pass

            # Starting Job 3, confirming it waits on Job 1, then releasing Job 1
            # lets Job 3 acquire the lock cleanly and finish.
            j3 = jm.start_job(
                audio_path=str(audio),
                output_dir="",
                settings={"preset": "default"},
            )
            q3 = jm.subscribe(j3["job_id"])
            assert q3 is not None
            saw_waiting3 = False
            events3: list[tuple[str, dict]] = []
            for _ in range(20):
                ev = q3.get(timeout=3.0)
                assert ev is not None
                events3.append(ev)
                if "Waiting for previous run to stop" in str(ev[1].get("message", "")):
                    saw_waiting3 = True
                    break
            self.assertTrue(saw_waiting3)
            release_first.set()
            while True:
                ev = q3.get(timeout=5.0)
                if ev is None:
                    break
                events3.append(ev)
            self.assertEqual(events3[-1][0], "done")
            self.assertEqual(len(created), 1)

    def test_queue_cancel_then_restart_does_not_uncancel_old_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "one.wav"
            a2 = tmp_p / "two.wav"
            out_dir = tmp_p / "out"
            _write_wav(a1)
            _write_wav(a2)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            in_first = threading.Event()
            release_first = threading.Event()
            seen_titles: list[str] = []

            def _gen(**kw):
                seen_titles.append(kw["song_title"])
                if len(seen_titles) == 1:
                    in_first.set()
                    release_first.wait(timeout=5.0)
                    # Simulate raising after cancel_event triggered.
                    raise RuntimeError("interrupted by cancel")
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen
            created: list[dict] = []
            qm = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm.add_paths([str(a1), str(a2)], output_dir=str(out_dir))
            qm.start(settings={"preset": "default"})
            self.assertTrue(in_first.wait(timeout=5.0))

            # Cancel old run, immediately start new run while old worker unwinds.
            qm.cancel()
            qm.start(settings={"preset": "default"})
            release_first.set()

            deadline = threading.Event()
            for _ in range(100):
                snap = qm.snapshot()
                if not qm.is_running() and snap["status"] == "idle":
                    break
                deadline.wait(0.05)

            snap = qm.snapshot()
            self.assertEqual(snap["status"], "idle")
            self.assertEqual(snap["items"][0]["status"], "cancelled")
            self.assertEqual(snap["items"][1]["status"], "done")
            self.assertEqual(len(created), 1)

    def test_queue_cancel_retry_same_item_and_shared_exec_lock_with_job_manager(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "retry_same.wav"
            out_dir = tmp_p / "out"
            _write_wav(a1)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            in_first = threading.Event()
            release_first = threading.Event()
            calls = {"n": 0}

            def _gen(**kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    in_first.set()
                    release_first.wait(timeout=5.0)
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen
            created: list[dict] = []
            shared_lock = threading.Lock()
            qm = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )
            snap0 = qm.add_paths([str(a1)], output_dir=str(out_dir))
            item_id = snap0["items"][0]["id"]
            qm.start(settings={"preset": "default"})
            self.assertTrue(in_first.wait(timeout=5.0))

            # retry_item while item is actively running is ignored.
            self.assertEqual(qm.retry_item(item_id)["items"][0]["status"], "running")

            # Cancel immediately marks item cancelled, then retry + start launches W2
            # which waits for W1 on shared_lock without W1 clobbering W2's item!
            cancelled_snap = qm.cancel()
            self.assertEqual(cancelled_snap["items"][0]["status"], "cancelled")
            qm.retry_item(item_id)
            qm.start(settings={"preset": "default"})

            saw_waiting = False
            deadline = threading.Event()
            for _ in range(40):
                cur = qm.snapshot()
                if "Waiting for previous run to stop" in cur["items"][0]["message"]:
                    saw_waiting = True
                    break
                deadline.wait(0.05)
            self.assertTrue(saw_waiting)

            release_first.set()
            for _ in range(100):
                cur = qm.snapshot()
                if not qm.is_running() and cur["status"] == "idle":
                    break
                deadline.wait(0.05)
            final = qm.snapshot()
            self.assertEqual(final["items"][0]["status"], "done")
            self.assertEqual(len(created), 1)

            # Shared exec_lock also serializes JobManager cancel -> immediate QueueManager start.
            in_job = threading.Event()
            release_job = threading.Event()
            overlap_detected: list[bool] = []
            active_flag = {"count": 0}
            flag_lock = threading.Lock()

            def _track_overlap(**kw):
                with flag_lock:
                    active_flag["count"] += 1
                    if active_flag["count"] > 1:
                        overlap_detected.append(True)
                try:
                    if not in_job.is_set():
                        in_job.set()
                        release_job.wait(timeout=5.0)
                    return _FakeOutputData(kw["song_title"])
                finally:
                    with flag_lock:
                        active_flag["count"] -= 1

            gen_stub.generate_output_data.side_effect = _track_overlap
            jm_shared = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )
            j1 = jm_shared.start_job(
                audio_path=str(a1), output_dir="", settings={"preset": "default"}
            )
            self.assertTrue(in_job.wait(timeout=5.0))
            jm_shared.cancel_job(j1["job_id"])

            qm.retry_item(item_id)
            qm.start(settings={"preset": "default"})
            time.sleep(0.1)
            release_job.set()
            for _ in range(100):
                cur = qm.snapshot()
                if not qm.is_running() and cur["status"] == "idle":
                    break
                deadline.wait(0.05)
            self.assertEqual(overlap_detected, [])
            self.assertEqual(qm.snapshot()["items"][0]["status"], "done")

    def test_queue_cancel_allows_immediate_studio_start_and_skips_overlapping_aux_evict(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "overlap.wav"
            out_dir = tmp_p / "out"
            _write_wav(a1)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()

            in_queue = threading.Event()
            release_queue = threading.Event()
            overlap_detected: list[bool] = []
            active_flag = {"count": 0}
            flag_lock = threading.Lock()

            def _track_overlap(**kw):
                with flag_lock:
                    active_flag["count"] += 1
                    if active_flag["count"] > 1:
                        overlap_detected.append(True)
                try:
                    if not in_queue.is_set():
                        in_queue.set()
                        release_queue.wait(timeout=5.0)
                    return _FakeOutputData(kw["song_title"])
                finally:
                    with flag_lock:
                        active_flag["count"] -= 1

            gen_stub.generate_output_data.side_effect = _track_overlap
            created: list[dict] = []
            shared_lock = threading.Lock()
            qm = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )
            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )

            evict_calls: list[bool] = []
            with mock.patch.object(
                desktop_models,
                "release_aux_feature_models",
                side_effect=lambda *, evict=True: evict_calls.append(bool(evict)),
                autospec=True,
            ):
                qm.add_paths([str(a1)], output_dir=str(out_dir))
                qm.start(settings={"preset": "default"})
                self.assertTrue(in_queue.wait(timeout=5.0))

                # Cancel Queue -> is_running() drops immediately so Studio can start
                # right away and serialize safely on shared_lock.
                qm.cancel()
                self.assertFalse(qm.is_running())

                j_snap = jm.start_job(
                    audio_path=str(a1),
                    output_dir="",
                    settings={"preset": "default"},
                )
                q_job = jm.subscribe(j_snap["job_id"])
                assert q_job is not None
                release_queue.set()
                events: list[tuple[str, dict]] = []
                while True:
                    ev = q_job.get(timeout=5.0)
                    if ev is None:
                        break
                    events.append(ev)
                self.assertEqual(events[-1][0], "done")
                self.assertEqual(overlap_detected, [])

                # Verify QueueManager skips final evict=True when shared_lock is held.
                evict_calls.clear()
                in_q2 = threading.Event()
                rel_q2 = threading.Event()

                def _gen2(**kw):
                    in_q2.set()
                    rel_q2.wait(timeout=5.0)
                    return _FakeOutputData(kw["song_title"])

                gen_stub.generate_output_data.side_effect = _gen2
                qm_ev = desktop_jobs.QueueManager(
                    desktop_models.ModelSessionCache(),
                    lambda p: f"/api/media/{pathlib.Path(p).name}",
                    created.append,
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                    exec_lock=shared_lock,
                )
                # Hold shared_lock while worker exits by letting worker hit cancel before lock.
                shared_lock.acquire()
                try:
                    qm_ev.add_paths([str(a1)], output_dir=str(out_dir))
                    qm_ev.start(settings={"preset": "default"})
                    time.sleep(0.08)
                    qm_ev.cancel()
                    worker = qm_ev._worker  # noqa: SLF001
                    if worker is not None:
                        worker.join(timeout=3.0)
                finally:
                    shared_lock.release()
                self.assertNotIn(True, evict_calls)

    def test_late_aux_download_progress_preserves_stage1_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "stage_keep.wav"
            _write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            onset_mod = torch.nn.Identity()
            bt_stub.load_onset_model_auto.return_value = onset_mod

            def _gen_with_stage1_dl(**kw):
                # Trigger the real Stage-1 forward pre-hook attached to onset_model.
                kw["onset_model"](torch.zeros(1))
                # Trigger an aux download progress callback during Stage-1.
                scope = desktop_jobs.download_cancel._current_scope()  # noqa: SLF001
                assert scope is not None and scope.on_progress is not None
                scope.on_progress("MuQ", 500_000, 1_000_000)
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen_with_stage1_dl
            stages_seen: list[tuple[str, str]] = []
            desktop_jobs.execute_single_generation(
                audio_path=str(audio),
                output_dir=tmp_p / "out",
                settings={"preset": "default"},
                session_cache=desktop_models.ModelSessionCache(),
                cancel_event=threading.Event(),
                on_stage=lambda st, _p, msg, _b: stages_seen.append((st, msg)),
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            dl_events = [(st, msg) for st, msg in stages_seen if "MuQ" in msg]
            self.assertTrue(
                dl_events, f"expected MuQ progress event in {stages_seen!r}"
            )
            self.assertTrue(
                all(st == "stage1" for st, _ in dl_events),
                f"expected stage1 on late aux download, got {dl_events!r}",
            )

    def test_on_chart_created_error_terminates_sse_and_marks_queue_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "persist_err.wav"
            out_dir = tmp_p / "out"
            _write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()

            def _boom_record(_chart: dict) -> None:
                raise OSError("disk full")

            # JobManager must emit terminal "error" + None sentinel (never hang SSE).
            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                _boom_record,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            snap = jm.start_job(
                audio_path=str(audio), output_dir="", settings={"preset": "default"}
            )
            q = jm.subscribe(snap["job_id"])
            assert q is not None
            events: list[tuple[str, dict]] = []
            while True:
                ev = q.get(timeout=5.0)
                if ev is None:
                    break
                events.append(ev)
            self.assertEqual(events[-1][0], "error")
            self.assertIn("disk full", str(events[-1][1].get("error")))
            self.assertFalse(jm.is_running())

            # QueueManager must mark item "error" (not falsely "done").
            qm = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                _boom_record,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm.add_paths([str(audio)], output_dir=str(out_dir))
            qm.start(settings={"preset": "default"})
            worker = qm._worker  # noqa: SLF001
            if worker is not None:
                worker.join(timeout=5.0)
            q_snap = qm.snapshot()
            self.assertEqual(q_snap["items"][0]["status"], "error")
            self.assertIn("disk full", str(q_snap["items"][0]["error"]))

    def test_aux_download_during_beats_preserves_monotonic_25_percent_progress(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "mono.wav"
            _write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()

            def _gen_with_beats_dl(**kw):
                scope = desktop_jobs.download_cancel._current_scope()  # noqa: SLF001
                assert scope is not None and scope.on_progress is not None
                scope.on_progress("Beat This!", 500_000, 1_000_000)
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen_with_beats_dl
            prog_events: list[tuple[str, float, str]] = []
            desktop_jobs.execute_single_generation(
                audio_path=str(audio),
                output_dir=tmp_p / "out",
                settings={"preset": "default"},
                session_cache=desktop_models.ModelSessionCache(),
                cancel_event=threading.Event(),
                on_stage=lambda st, p, msg, _b: prog_events.append((st, p, msg)),
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            bt_events = [p for _, p, msg in prog_events if "Beat This!" in msg]
            self.assertTrue(bt_events)
            self.assertGreaterEqual(min(bt_events), 0.25)

    def test_cancel_throttle_and_worker_handover_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "edge.wav"
            out_dir = tmp_p / "out"
            _write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()

            # 1. Pre-cancelled resolve_warm_models raises JobCancelledError.
            pre_ev = threading.Event()
            pre_ev.set()
            with self.assertRaises(desktop_jobs.JobCancelledError):
                desktop_jobs.resolve_warm_models(
                    desktop_models.ModelSessionCache(),
                    {"preset": "default"},
                    cancel_event=pre_ev,
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            # 2. Throttled duplicate download updates skip redundant on_stage emits.
            def _gen_rapid_progress(**kw):
                scope = desktop_jobs.download_cancel._current_scope()  # noqa: SLF001
                assert scope is not None and scope.on_progress is not None
                scope.on_progress("MuQ", 100, 1000)
                scope.on_progress("MuQ", 150, 1000)
                return _FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen_rapid_progress
            seen_msgs: list[str] = []
            desktop_jobs.execute_single_generation(
                audio_path=str(audio),
                output_dir=out_dir,
                settings={"preset": "default"},
                session_cache=desktop_models.ModelSessionCache(),
                cancel_event=threading.Event(),
                on_stage=lambda _s, _p, msg, _b: seen_msgs.append(msg),
                register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertEqual(sum(1 for m in seen_msgs if "MuQ" in m), 1)

            # 3. DownloadCancelledError & cancelled Exception during model load / generate.
            bt_stub.load_onset_model_auto.side_effect = (
                desktop_jobs.download_cancel.DownloadCancelledError("aborted")
            )
            with self.assertRaises(desktop_jobs.JobCancelledError):
                desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=out_dir,
                    settings={"preset": "default"},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            ev_load_err = threading.Event()

            def _load_err_after_cancel(*_a, **_kw):
                ev_load_err.set()
                raise RuntimeError("socket closed")

            bt_stub.load_onset_model_auto.side_effect = _load_err_after_cancel
            with self.assertRaises(desktop_jobs.JobCancelledError):
                desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=out_dir,
                    settings={"preset": "default"},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=ev_load_err,
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            bt_stub.load_onset_model_auto.side_effect = RuntimeError("corrupt pt")
            with self.assertRaises(RuntimeError):
                desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=out_dir,
                    settings={"preset": "default"},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            gen_stub.generate_output_data.side_effect = (
                desktop_jobs.download_cancel.DownloadCancelledError("gen aborted")
            )
            with self.assertRaises(desktop_jobs.JobCancelledError):
                desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=out_dir,
                    settings={"preset": "default"},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            # 4. JobManager cancel during on_chart_created (plain return & raise).
            for should_raise in (False, True):
                pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
                holder: dict[str, str] = {}
                jm_holder: list[desktop_jobs.JobManager] = []

                def _cancel_in_record(
                    _chart: dict,
                    *,
                    _raise: bool = should_raise,
                    _h: dict[str, str] = holder,
                    _jm: list[desktop_jobs.JobManager] = jm_holder,
                ) -> None:
                    _jm[0].cancel_job(_h["id"])
                    if _raise:
                        raise RuntimeError("cancelled persist")

                jm_c = desktop_jobs.JobManager(
                    desktop_models.ModelSessionCache(),
                    lambda p: f"/api/media/{pathlib.Path(p).name}",
                    _cancel_in_record,
                    preview_dir=tmp_p / "previews",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
                jm_holder.append(jm_c)
                snap_c = jm_c.start_job(
                    audio_path=str(audio),
                    output_dir="",
                    settings={"preset": "default"},
                )
                holder["id"] = snap_c["job_id"]
                q_c = jm_c.subscribe(snap_c["job_id"])
                assert q_c is not None
                evs_c: list[tuple[str, dict]] = []
                while True:
                    ev = q_c.get(timeout=5.0)
                    if ev is None:
                        break
                    evs_c.append(ev)
                self.assertEqual(evs_c[-1][0], "cancelled")

            # 5. QueueManager: non-owner _on_stage, cancel after exec, cancel in
            #    on_chart_created, DownloadCancelledError on owned item, and replaced-worker exit.
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            qm_ref: list[desktop_jobs.QueueManager] = []

            class _CancellingOutputData(_FakeOutputData):
                @property
                def beat_grid(self) -> types.SimpleNamespace:  # type: ignore[override]
                    qm_ref[0].cancel()
                    return types.SimpleNamespace(bpm=120.0)

                @beat_grid.setter
                def beat_grid(self, _value: object) -> None:
                    return

            gen_stub.generate_output_data.side_effect = lambda **kw: (
                _CancellingOutputData(kw["song_title"])
            )
            qm1 = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm_ref.append(qm1)
            qm1.add_paths([str(audio)], output_dir=str(out_dir))
            qm1.start(settings={"preset": "default"})
            worker = qm1._worker  # noqa: SLF001
            if worker is not None:
                worker.join(timeout=5.0)
            self.assertEqual(qm1.snapshot()["items"][0]["status"], "cancelled")

            # Cancel inside on_chart_created hits post-record check AND cancelled Exception skip.
            for raise_in_rec in (False, True):
                pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
                qm2_ref: list[desktop_jobs.QueueManager] = []

                def _record_cancel(
                    _c: dict,
                    *,
                    _ref: list[desktop_jobs.QueueManager] = qm2_ref,
                    _boom: bool = raise_in_rec,
                ) -> None:
                    _ref[0].cancel()
                    if _boom:
                        raise RuntimeError("cancelled persist")

                qm2 = desktop_jobs.QueueManager(
                    desktop_models.ModelSessionCache(),
                    lambda p: f"/api/media/{pathlib.Path(p).name}",
                    _record_cancel,
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
                qm2_ref.append(qm2)
                qm2.add_paths([str(audio)], output_dir=str(out_dir))
                qm2.start(settings={"preset": "default"})
                worker = qm2._worker  # noqa: SLF001
                if worker is not None:
                    worker.join(timeout=5.0)
                self.assertEqual(qm2.snapshot()["items"][0]["status"], "cancelled")

            # DownloadCancelledError while item is still owned flips item to cancelled.
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            gen_stub.generate_output_data.side_effect = (
                desktop_jobs.download_cancel.DownloadCancelledError("net cancel")
            )
            qm3 = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm3.add_paths([str(audio)], output_dir=str(out_dir))
            qm3.start(settings={"preset": "default"})
            worker = qm3._worker  # noqa: SLF001
            if worker is not None:
                worker.join(timeout=5.0)
            self.assertEqual(qm3.snapshot()["items"][0]["status"], "cancelled")

            # Replaced worker exit: W1 pauses in on_chart_created (after releasing _exec_lock),
            # W2 completes and clears _worker, then W1 unwinds and skips final aux eviction.
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            w1_in_rec = threading.Event()
            w1_rel_rec = threading.Event()
            rec_calls = {"n": 0}

            def _rec_handover(_chart: dict) -> None:
                rec_calls["n"] += 1
                if rec_calls["n"] == 1:
                    w1_in_rec.set()
                    w1_rel_rec.wait(timeout=5.0)

            qm4 = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                _rec_handover,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            audio2 = tmp_p / "edge2.wav"
            _write_wav(audio2)
            qm4.add_paths([str(audio), str(audio2)], output_dir=str(out_dir))
            qm4.start(settings={"preset": "default"})
            w1_thread = qm4._worker  # noqa: SLF001
            self.assertTrue(w1_in_rec.wait(timeout=5.0))
            qm4.cancel()
            qm4.start(settings={"preset": "default"})
            w2_thread = qm4._worker  # noqa: SLF001
            if w2_thread is not None:
                w2_thread.join(timeout=5.0)
            w1_rel_rec.set()
            if w1_thread is not None:
                w1_thread.join(timeout=5.0)
            self.assertEqual(qm4.snapshot()["items"][1]["status"], "done")

            # Cancelled before "Waiting..." message update when lock is held.
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            shared_lock = threading.Lock()
            qm5 = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )
            shared_lock.acquire()
            try:
                orig_acquire = shared_lock.acquire

                class _CancelOnAcquireLock:
                    def acquire(
                        self, blocking: bool = True, timeout: float = -1.0
                    ) -> bool:
                        if not blocking:
                            qm5.cancel()
                            return False
                        return orig_acquire(blocking=False)

                    def release(self) -> None:
                        shared_lock.release()

                qm5._exec_lock = _CancelOnAcquireLock()  # type: ignore[assignment]  # noqa: SLF001
                qm5.add_paths([str(audio)], output_dir=str(out_dir))
                qm5.start(settings={"preset": "default"})
                worker = qm5._worker  # noqa: SLF001
                if worker is not None:
                    worker.join(timeout=5.0)
            finally:
                shared_lock.release()
            self.assertEqual(qm5.snapshot()["items"][0]["status"], "cancelled")

            # QueueManager completed-chart lookup/update/discard helpers cover both
            # hit and miss paths (used to keep evicted >12 batch items openable).
            pretrained_stub, bt_stub, gen_stub = _make_fake_deps()
            qm6 = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm6.add_paths([str(audio)], output_dir=str(out_dir))
            self.assertIsNone(qm6.get_completed_chart("missing"))
            self.assertFalse(qm6.update_completed_chart({"id": ""}))
            self.assertFalse(qm6.update_completed_chart({"id": "missing"}))
            qm6.discard_completed_chart("missing")
            self.assertEqual(qm6.prune_missing_completed_charts(lambda _c: True), [])
            qm6.start(settings={"preset": "default"})
            worker6 = qm6._worker  # noqa: SLF001
            if worker6 is not None:
                worker6.join(timeout=5.0)
            done_item = qm6.snapshot()["items"][0]
            cid6 = str(done_item["chart_id"])
            self.assertIsNotNone(qm6.get_completed_chart(cid6))
            updated_payload = dict(done_item["chart"])
            updated_payload["title"] = "Polished Batch Title"
            self.assertTrue(qm6.update_completed_chart(updated_payload))
            fetched = qm6.get_completed_chart(cid6)
            assert fetched is not None
            self.assertEqual(fetched["title"], "Polished Batch Title")
            self.assertEqual(qm6.prune_missing_completed_charts(lambda _c: True), [])
            self.assertEqual(
                qm6.prune_missing_completed_charts(lambda _c: False), [cid6]
            )
            self.assertIsNone(qm6.get_completed_chart(cid6))
            # Re-run once to also cover discard_completed_chart on a live item.
            qm6.add_paths([str(audio)], output_dir=str(out_dir))
            qm6.start(settings={"preset": "default"})
            worker6b = qm6._worker  # noqa: SLF001
            if worker6b is not None:
                worker6b.join(timeout=5.0)
            cid6b = str(qm6.snapshot()["items"][-1]["chart_id"])
            qm6.discard_completed_chart(cid6b)
            self.assertIsNone(qm6.get_completed_chart(cid6b))

    def test_lazy_getattr_resolves_and_rejects_unknown(self) -> None:
        self.assertIsNotNone(desktop_jobs.__getattr__("runtime"))
        self.assertIsNotNone(desktop_jobs.runtime)
        with self.assertRaises(AttributeError):
            _ = desktop_jobs.__getattr__("no_such_module")

        # Default beat_tracking_mod=None / generator_mod=None resolve lazily.
        warm_cache = desktop_models.ModelSessionCache()
        warm_cache.put("fast||", "cpu", object(), object(), {})
        resolved = desktop_jobs.resolve_warm_models(
            warm_cache,
            {"force_cpu": True, "preset": "fast"},
        )
        self.assertEqual(resolved[3], "fast")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            _write_wav(audio)
            out_dir = tmp_p / "out"
            out_dir.mkdir()
            gen_mod = desktop_jobs.generator
            with mock.patch.object(
                gen_mod,
                "generate_output_data",
                return_value=_FakeOutputData("LazyGen"),
                autospec=True,
            ):
                rec = desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={
                        "force_cpu": True,
                        "preset": "fast",
                        "export_song_folder": False,
                    },
                    session_cache=warm_cache,
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                )
            self.assertTrue(rec["sm_path"].endswith(".sm"))

    def test_online_mode_routing_and_offline_engine_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            _write_wav(audio)
            out_dir = tmp_p / "out"
            out_dir.mkdir()
            cache = desktop_models.ModelSessionCache()
            created: list[dict[str, object]] = []
            jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "prev",
            )
            # Online mode without Turnstile token raises immediately.
            with self.assertRaisesRegex(ValueError, "verification"):
                jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"run_mode": "online"},
                    turnstile_token="",
                )
            # Offline mode when engine is missing raises actionable error.
            with (
                mock.patch.object(
                    desktop_jobs.desktop_accel,
                    "is_offline_engine_installed",
                    return_value=False,
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "Offline AI engine"),
            ):
                jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"run_mode": "offline"},
                )
            # Online mode with Turnstile token dispatches to execute_online_generation.
            fake_online_chart = {
                "id": "on1",
                "title": "OnlineSong",
                "bpm": 128.0,
                "sm_path": str(out_dir / "OnlineSong.sm"),
                "preset": "online",
            }
            with mock.patch.object(
                desktop_jobs.desktop_online_jobs,
                "execute_online_generation",
                return_value=fake_online_chart,
                autospec=True,
            ) as mock_online:
                snap = jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"run_mode": "online"},
                    turnstile_token="valid-ts",
                )
                q = jm.subscribe(snap["job_id"])
                assert q is not None
                evs = []
                while True:
                    ev = q.get(timeout=5.0)
                    if ev is None:
                        break
                    evs.append(ev)
                self.assertEqual(evs[-1][0], "done")
                mock_online.assert_called_once()
                self.assertEqual(created[0]["id"], "on1")

            # QueueManager rejects both missing offline engine and online run_mode.
            qm = desktop_jobs.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
            )
            with (
                mock.patch.object(
                    desktop_jobs.desktop_accel,
                    "is_offline_engine_installed",
                    return_value=False,
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "Offline AI engine"),
            ):
                qm.start(settings={"run_mode": "offline"}, output_dir=str(out_dir))
            with self.assertRaisesRegex(ValueError, "Offline mode"):
                qm.start(settings={"run_mode": "online"}, output_dir=str(out_dir))


if __name__ == "__main__":
    unittest.main()
