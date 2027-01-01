from __future__ import annotations

import pathlib
import tempfile
import threading
import types
import unittest
from unittest import mock

import torch

from stepcovnet.core import download_cancel
from stepcovnet.desktop import jobs as desktop_jobs
from stepcovnet.desktop import jobs_exec, jobs_models
from stepcovnet.desktop import models as desktop_models
from tests.desktop import _jobs_test_helpers as jobs_helpers


class JobsExecTest(unittest.TestCase):
    def test_execute_validation_cancel_and_warm_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(audio)
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            stages: list[str] = []

            with self.assertRaises(ValueError):
                jobs_exec.execute_single_generation(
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
            with self.assertRaises(jobs_models.JobCancelledError):
                jobs_exec.execute_single_generation(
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
            c_prev = jobs_exec.execute_single_generation(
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
            c1 = jobs_exec.execute_single_generation(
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
            c2 = jobs_exec.execute_single_generation(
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
            jobs_models.resolve_warm_models(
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

    def test_execute_hooks_assets_invalid_offset_cuda_and_stage2_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()

            with self.assertRaises(ValueError):
                jobs_exec.execute_single_generation(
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

            class _BadOffsetOutputData(jobs_helpers.FakeOutputData):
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
                output_data: jobs_helpers.FakeOutputData,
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
                chart = jobs_exec.execute_single_generation(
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
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _cancel_before_stage2
            with self.assertRaises(jobs_models.JobCancelledError):
                jobs_exec.execute_single_generation(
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

    def test_late_aux_download_progress_preserves_stage1_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "stage_keep.wav"
            jobs_helpers.write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            onset_mod = torch.nn.Identity()
            bt_stub.load_onset_model_auto.return_value = onset_mod

            def _gen_with_stage1_dl(**kw):
                # Trigger the real Stage-1 forward pre-hook attached to onset_model.
                kw["onset_model"](torch.zeros(1))
                # Trigger an aux download progress callback during Stage-1.
                scope = download_cancel._current_scope()  # noqa: SLF001
                assert scope is not None and scope.on_progress is not None
                scope.on_progress("MuQ", 500_000, 1_000_000)
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen_with_stage1_dl
            stages_seen: list[tuple[str, str]] = []
            jobs_exec.execute_single_generation(
                audio_path=str(audio),
                output_dir=str(tmp_p / "out"),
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

    def test_aux_download_during_beats_preserves_monotonic_25_percent_progress(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "mono.wav"
            jobs_helpers.write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()

            def _gen_with_beats_dl(**kw):
                scope = download_cancel._current_scope()  # noqa: SLF001
                assert scope is not None and scope.on_progress is not None
                scope.on_progress("Beat This!", 500_000, 1_000_000)
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen_with_beats_dl
            prog_events: list[tuple[str, float, str]] = []
            jobs_exec.execute_single_generation(
                audio_path=str(audio),
                output_dir=str(tmp_p / "out"),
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

    def test_aux_model_eviction_single_song_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            a1 = root / "song1.mp3"
            a1.write_bytes(b"a1")
            out_dir = root / "out"
            out_dir.mkdir()
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()

            evict_calls: list[bool] = []
            with mock.patch.object(
                desktop_models,
                "release_aux_feature_models",
                side_effect=lambda *, evict=True: evict_calls.append(bool(evict)),
                autospec=True,
            ):
                desktop_jobs.execute_single_generation(
                    audio_path=str(a1),
                    output_dir=str(out_dir),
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
                    output_dir=str(out_dir),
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

    def test_execute_throttle_and_download_cancel_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "edge.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()

            # Throttled duplicate download updates skip redundant on_stage emits.
            def _gen_rapid_progress(**kw):
                scope = download_cancel._current_scope()  # noqa: SLF001
                assert scope is not None and scope.on_progress is not None
                scope.on_progress("MuQ", 100, 1000)
                scope.on_progress("MuQ", 150, 1000)
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen_rapid_progress
            seen_msgs: list[str] = []
            jobs_exec.execute_single_generation(
                audio_path=str(audio),
                output_dir=str(out_dir),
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

            # DownloadCancelledError & cancelled Exception during model load / generate.
            bt_stub.load_onset_model_auto.side_effect = (
                download_cancel.DownloadCancelledError("aborted")
            )
            with self.assertRaises(jobs_models.JobCancelledError):
                jobs_exec.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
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
            with self.assertRaises(jobs_models.JobCancelledError):
                jobs_exec.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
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
                jobs_exec.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )

            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            gen_stub.generate_output_data.side_effect = (
                download_cancel.DownloadCancelledError("gen aborted")
            )
            with self.assertRaises(jobs_models.JobCancelledError):
                jobs_exec.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                    session_cache=desktop_models.ModelSessionCache(),
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )


if __name__ == "__main__":
    unittest.main()
