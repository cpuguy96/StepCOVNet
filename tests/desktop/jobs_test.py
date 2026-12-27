import json
import os
import pathlib
import tempfile
import threading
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
            release.set()
            for _ in range(60):
                if not qm2.is_running():
                    break
                deadline.wait(0.05)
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


if __name__ == "__main__":
    unittest.main()
