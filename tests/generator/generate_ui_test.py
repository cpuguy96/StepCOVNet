import json
import pathlib
import queue
import tempfile
import tkinter as tk
import unittest
from unittest import mock

from stepcovnet.generator import ui_app as generate_ui
from stepcovnet.stage1 import inference as stage1_inference
from tests.generator._generate_ui_helpers import (
    _GenerateOutputDataStub,
    _make_app,
    _torch_model_stub,
)


class ValidateInputsTest(unittest.TestCase):
    """Tests for _validate_inputs."""

    def _valid_args(self):
        return (
            "/path/to/audio.mp3",
            "My Song",
            "120",
            "/path/to/onset.pt",
            "/path/to/arrow.pt",
            "/path/to/output.txt",
        )

    def test_validate_inputs_success(self):
        ok, result = generate_ui._validate_inputs(*self._valid_args())
        self.assertTrue(ok)
        self.assertIsInstance(result, tuple)
        audio_path, song_title, bpm, onset_path, arrow_path, output_path = result
        self.assertEqual(audio_path, "/path/to/audio.mp3")
        self.assertEqual(song_title, "My Song")
        self.assertEqual(bpm, 120)
        self.assertEqual(onset_path, "/path/to/onset.pt")
        self.assertEqual(arrow_path, "/path/to/arrow.pt")
        self.assertEqual(output_path, "/path/to/output.txt")

    def test_validate_inputs_success_strips_whitespace(self):
        ok, result = generate_ui._validate_inputs(
            "  /path/to/audio.mp3  ",
            "  My Song  ",
            "  120  ",
            "  /path/to/onset.pt  ",
            "  /path/to/arrow.pt  ",
            "  /path/to/output.txt  ",
        )
        self.assertTrue(ok)
        self.assertEqual(result[0], "/path/to/audio.mp3")
        self.assertEqual(result[1], "My Song")
        self.assertEqual(result[2], 120)

    def test_validate_inputs_missing_audio(self):
        args = list(self._valid_args())
        args[0] = ""
        ok, msg = generate_ui._validate_inputs(*args)
        self.assertFalse(ok)
        self.assertEqual(msg, "Please select an audio file.")

    def test_validate_inputs_missing_song_title(self):
        args = list(self._valid_args())
        args[1] = ""
        ok, msg = generate_ui._validate_inputs(*args)
        self.assertFalse(ok)
        self.assertEqual(msg, "Please enter a song title.")

    def test_validate_inputs_missing_bpm_valid_returns_none(self):
        """Empty BPM is valid; result[2] is None (BPM will be estimated from audio)."""
        args = list(self._valid_args())
        args[2] = ""
        ok, result = generate_ui._validate_inputs(*args)
        self.assertTrue(ok)
        self.assertIsNone(result[2])

    def test_validate_inputs_bpm_not_integer(self):
        args = list(self._valid_args())
        args[2] = "not a number"
        ok, msg = generate_ui._validate_inputs(*args)
        self.assertFalse(ok)
        self.assertEqual(msg, "BPM must be an integer.")

    def test_validate_inputs_bpm_zero(self):
        args = list(self._valid_args())
        args[2] = "0"
        ok, msg = generate_ui._validate_inputs(*args)
        self.assertFalse(ok)
        self.assertEqual(msg, "BPM must be between 1 and 9999.")

    def test_validate_inputs_bpm_negative(self):
        args = list(self._valid_args())
        args[2] = "-1"
        ok, msg = generate_ui._validate_inputs(*args)
        self.assertFalse(ok)
        self.assertEqual(msg, "BPM must be between 1 and 9999.")

    def test_validate_inputs_bpm_too_high(self):
        args = list(self._valid_args())
        args[2] = "10000"
        ok, msg = generate_ui._validate_inputs(*args)
        self.assertFalse(ok)
        self.assertEqual(msg, "BPM must be between 1 and 9999.")

    def test_validate_inputs_bpm_boundary_valid(self):
        for bpm_str in ("1", "9999"):
            with self.subTest(bpm=bpm_str):
                args = list(self._valid_args())
                args[2] = bpm_str
                ok, result = generate_ui._validate_inputs(*args)
                self.assertTrue(ok)
                self.assertEqual(result[2], int(bpm_str))

    def test_validate_inputs_empty_onset_path_valid_returns_none(self):
        """Empty onset path is valid; result[3] is None (will resolve/download in worker)."""
        args = list(self._valid_args())
        args[3] = ""
        ok, result = generate_ui._validate_inputs(*args)
        self.assertTrue(ok)
        self.assertIsNone(result[3])

    def test_validate_inputs_empty_arrow_path_valid_returns_none(self):
        """Empty arrow path is valid; result[4] is None (will resolve/download in worker)."""
        args = list(self._valid_args())
        args[4] = ""
        ok, result = generate_ui._validate_inputs(*args)
        self.assertTrue(ok)
        self.assertIsNone(result[4])

    def test_validate_inputs_missing_output_path(self):
        args = list(self._valid_args())
        args[5] = ""
        ok, msg = generate_ui._validate_inputs(*args)
        self.assertFalse(ok)
        self.assertEqual(msg, "Please choose an output file.")


class RunGenerationTest(unittest.TestCase):
    """Tests for _run_generation."""

    def test_run_generation_success(self):
        """_run_generation loads models, runs generator, writes file and puts (True, path) in queue."""
        mock_output = "TITLE Test\nBPM 120\nNOTES\nDIFFICULTY Challenge\n1.0 0001\n"
        mock_output_data = _GenerateOutputDataStub(mock_output)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = pathlib.Path(tmpdir) / "output.txt"
            result_queue = queue.Queue()
            with (
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_onset_model_path",
                    side_effect=lambda p: p or pathlib.Path(tmpdir) / "onset.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_arrow_model_path",
                    side_effect=lambda p: p or pathlib.Path(tmpdir) / "arrow.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "load_arrow_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "generate_output_data",
                    return_value=mock_output_data,
                    autospec=True,
                ),
            ):
                generate_ui._run_generation(
                    audio_path="/nonexistent/audio.mp3",
                    song_title="Test",
                    bpm=120,
                    onset_model_path="/p/onset.pt",
                    arrow_model_path="/p/arrow.pt",
                    output_path=output_path,
                    use_post_processing=False,
                    result_queue=result_queue,
                )

            source, success, value = result_queue.get_nowait()
            self.assertEqual(source, "generation")
            self.assertTrue(success)
            self.assertEqual(value, output_path)
            with pathlib.Path(output_path).open() as f:
                self.assertEqual(f.read(), mock_output)

    def test_run_generation_with_none_bpm_calls_generator_with_none(self):
        """_run_generation with bpm=None calls generate_output_data with bpm=None."""
        mock_output_data = _GenerateOutputDataStub("TITLE X\nBPM 100\nNOTES\n")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = pathlib.Path(tmpdir) / "output.txt"
            result_queue = queue.Queue()
            with (
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_onset_model_path",
                    side_effect=lambda p: p or pathlib.Path(tmpdir) / "onset.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_arrow_model_path",
                    side_effect=lambda p: p or pathlib.Path(tmpdir) / "arrow.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "load_arrow_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "generate_output_data",
                    return_value=mock_output_data,
                    autospec=True,
                ) as mock_gen,
            ):
                generate_ui._run_generation(
                    audio_path="/a.mp3",
                    song_title="Song",
                    bpm=None,
                    onset_model_path="/o.pt",
                    arrow_model_path="/ar.pt",
                    output_path=output_path,
                    use_post_processing=False,
                    result_queue=result_queue,
                )

            mock_gen.assert_called_once()
            call_kwargs = mock_gen.call_args[1]
            self.assertIsNone(call_kwargs["bpm"])
            source, success, _ = result_queue.get_nowait()
            self.assertEqual(source, "generation")
            self.assertTrue(success)

    def test_run_generation_writes_txt_format(self):
        """Written file contains TITLE, BPM, NOTES, DIFFICULTY."""
        mock_output_data = _GenerateOutputDataStub(
            "TITLE My Song\nBPM 128\nNOTES\nDIFFICULTY Challenge\n0.5 1000\n"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = pathlib.Path(tmpdir) / "output.txt"
            result_queue = queue.Queue()
            with (
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_onset_model_path",
                    side_effect=lambda p: p or pathlib.Path(tmpdir) / "onset.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_arrow_model_path",
                    side_effect=lambda p: p or pathlib.Path(tmpdir) / "arrow.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "load_arrow_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "generate_output_data",
                    return_value=mock_output_data,
                    autospec=True,
                ),
            ):
                generate_ui._run_generation(
                    audio_path="/a.mp3",
                    song_title="My Song",
                    bpm=128,
                    onset_model_path="/o.pt",
                    arrow_model_path="/ar.pt",
                    output_path=output_path,
                    use_post_processing=True,
                    result_queue=result_queue,
                )

            source, success, _ = result_queue.get_nowait()
            self.assertEqual(source, "generation")
            self.assertTrue(success)
            with pathlib.Path(output_path).open() as f:
                content = f.read()
            self.assertIn("TITLE My Song", content)
            self.assertIn("BPM 128", content)
            self.assertIn("NOTES", content)
            self.assertIn("DIFFICULTY Challenge", content)

    def test_run_generation_forwards_intro_notes_and_intro_holds(self):
        """intro_notes and intro_holds flags propagate cleanly to generate_output_data."""
        mock_output_data = _GenerateOutputDataStub("TITLE Intro Song\n")
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(pathlib.Path(tmpdir) / "out.txt")
            result_queue = queue.Queue()
            with (
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_onset_model_path",
                    side_effect=lambda p: p or str(pathlib.Path(tmpdir) / "onset.pt"),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_arrow_model_path",
                    side_effect=lambda p: p or str(pathlib.Path(tmpdir) / "arrow.pt"),
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "load_arrow_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "generate_output_data",
                    return_value=mock_output_data,
                    autospec=True,
                ) as mock_gen,
            ):
                generate_ui._run_generation(
                    audio_path="/a.mp3",
                    song_title="Intro Song",
                    bpm=128,
                    onset_model_path="/o.pt",
                    arrow_model_path="/ar.pt",
                    output_path=output_path,
                    use_post_processing=False,
                    result_queue=result_queue,
                    intro_notes=True,
                    intro_holds=True,
                )

            mock_gen.assert_called_once()
            call_kwargs = mock_gen.call_args[1]
            self.assertTrue(call_kwargs["intro_notes"])
            self.assertTrue(call_kwargs["intro_holds"])
            source, success, _ = result_queue.get_nowait()
            self.assertEqual(source, "generation")
            self.assertTrue(success)

    def test_run_generation_load_model_raises(self):
        """When load_onset_model raises, queue receives (False, error_message)."""
        result_queue = queue.Queue()
        with (
            mock.patch.object(
                generate_ui.pretrained,
                "resolve_onset_model_path",
                side_effect=lambda p: p or "/resolved/onset.pt",
                autospec=True,
            ),
            mock.patch.object(
                generate_ui.pretrained,
                "resolve_arrow_model_path",
                side_effect=lambda p: p or "/resolved/arrow.pt",
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                side_effect=OSError("No such file"),
                autospec=True,
            ),
        ):
            generate_ui._run_generation(
                audio_path="/a.mp3",
                song_title="Song",
                bpm=120,
                onset_model_path="/onset.pt",
                arrow_model_path="/arrow.pt",
                output_path="/out.txt",
                use_post_processing=False,
                result_queue=result_queue,
            )

        source, success, value = result_queue.get_nowait()
        self.assertEqual(source, "generation")
        self.assertFalse(success)
        self.assertIn("No such file", value)

    def test_run_generation_generator_raises(self):
        """When generate_output_data raises, queue receives (False, error_message)."""
        result_queue = queue.Queue()
        with (
            mock.patch.object(
                generate_ui.pretrained,
                "resolve_onset_model_path",
                side_effect=lambda p: p or "/resolved/onset.pt",
                autospec=True,
            ),
            mock.patch.object(
                generate_ui.pretrained,
                "resolve_arrow_model_path",
                side_effect=lambda p: p or "/resolved/arrow.pt",
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "load_onset_model_auto",
                return_value=_torch_model_stub(),
                autospec=True,
            ),
            mock.patch.object(
                generate_ui.generator,
                "load_arrow_model_auto",
                return_value=_torch_model_stub(),
                autospec=True,
            ),
            mock.patch.object(
                generate_ui.generator,
                "generate_output_data",
                side_effect=ValueError("Failed to predict any onsets"),
                autospec=True,
            ),
        ):
            generate_ui._run_generation(
                audio_path="/a.mp3",
                song_title="Song",
                bpm=120,
                onset_model_path="/o.pt",
                arrow_model_path="/a.pt",
                output_path="/out.txt",
                use_post_processing=False,
                result_queue=result_queue,
            )

        source, success, value = result_queue.get_nowait()
        self.assertEqual(source, "generation")
        self.assertFalse(success)
        self.assertIn("Failed to predict any onsets", value)

    def test_run_generation_with_none_model_paths_calls_resolve(self):
        """When onset/arrow paths are None, resolve_onset_model_path and resolve_arrow_model_path are called."""
        mock_output_data = _GenerateOutputDataStub("TITLE X\nBPM 100\nNOTES\n")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = pathlib.Path(tmpdir) / "output.txt"
            onset_resolved = pathlib.Path(tmpdir) / "onset.pt"
            arrow_resolved = pathlib.Path(tmpdir) / "arrow.pt"
            result_queue = queue.Queue()
            with (
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_onset_model_path",
                    return_value=onset_resolved,
                    autospec=True,
                ) as m_resolve_onset,
                mock.patch.object(
                    generate_ui.pretrained,
                    "resolve_arrow_model_path",
                    return_value=arrow_resolved,
                    autospec=True,
                ) as m_resolve_arrow,
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "load_arrow_model_auto",
                    return_value=_torch_model_stub(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui.generator,
                    "generate_output_data",
                    return_value=mock_output_data,
                    autospec=True,
                ),
            ):
                generate_ui._run_generation(
                    audio_path="/a.mp3",
                    song_title="Song",
                    bpm=100,
                    onset_model_path=None,
                    arrow_model_path=None,
                    output_path=output_path,
                    use_post_processing=False,
                    result_queue=result_queue,
                )

            m_resolve_onset.assert_called_once_with(None)
            m_resolve_arrow.assert_called_once_with(None)
            source, success, _ = result_queue.get_nowait()
            self.assertEqual(source, "generation")
            self.assertTrue(success)


class ConstantsTest(unittest.TestCase):
    """Tests for file type constants used by file dialogs."""

    def test_audio_types_defined(self):
        self.assertIsInstance(generate_ui.AUDIO_TYPES, list)
        self.assertGreater(len(generate_ui.AUDIO_TYPES), 0)

    def test_model_types_defined(self):
        self.assertIsInstance(generate_ui.MODEL_TYPES, list)
        self.assertGreater(len(generate_ui.MODEL_TYPES), 0)

    def test_txt_types_defined(self):
        self.assertIsInstance(generate_ui.TXT_TYPES, list)
        self.assertGreater(len(generate_ui.TXT_TYPES), 0)


class MainWindowTest(unittest.TestCase):
    """Tests for main window and _GeneratorApp setup."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_window_title(self):
        self.assertEqual(self.root.title(), "StepCOVNet Generator")

    def test_window_geometry_was_set(self):
        self.root.update_idletasks()
        geom = self.root.geometry()
        if "480" in geom and "540" in geom:
            return
        self.skipTest("geometry not applied when window withdrawn (platform-dependent)")

    def test_window_minsize_was_set(self):
        self.root.update_idletasks()
        try:
            w, h = self.root.winfo_minsize()
            self.assertEqual(w, 400)
            self.assertEqual(h, 320)
        except AttributeError:
            self.skipTest("winfo_minsize not available on this Tk")

    def test_vars_initialized(self):
        self.assertEqual(self.app.audio_path_var.get(), "")
        self.assertEqual(self.app.song_title_var.get(), "")
        self.assertEqual(self.app.bpm_var.get(), "")
        self.assertEqual(self.app.onset_model_var.get(), "")
        self.assertEqual(self.app.arrow_model_var.get(), "")
        self.assertEqual(self.app.output_path_var.get(), "")
        self.assertFalse(self.app.use_post_processing_var.get())
        self.assertFalse(self.app.intro_notes_var.get())
        self.assertFalse(self.app.intro_holds_var.get())
        self.assertEqual(self.app.status_var.get(), "")

    def test_on_preset_changed_syncs_ui_fields_from_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = pathlib.Path(tmp)
            (pdir / "custom_ui.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "custom_ui",
                        "version": "1.0",
                        "description": "Custom UI preset",
                        "stage1": {
                            "models": [{"path": "s1.pt", "weight": 1.0}],
                            "threshold": 0.42,
                            "extra_kwargs": {
                                "beat_tracker": "librosa",
                                "snap_beats": False,
                            },
                        },
                        "stage2": {
                            "models": [{"path": "s2.pt", "weight": 1.0}],
                            "decoding": {
                                "selection_roll_threshold": 0.35,
                                "intro_notes": True,
                                "intro_holds": True,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict("os.environ", {"STEPCOVNET_PRESETS_DIR": str(pdir)}):
                self.app._on_preset_changed("custom_ui")
        self.assertEqual(self.app.threshold_var.get(), "0.42")
        self.assertEqual(self.app.roll_threshold_var.get(), "0.35")
        self.assertEqual(self.app.beat_tracker_var.get(), "librosa")
        self.assertFalse(self.app.snap_beats_var.get())
        self.assertTrue(self.app.intro_notes_var.get())
        self.assertTrue(self.app.intro_holds_var.get())

    def test_run_btn_and_status_label_exist(self):
        self.assertIsNotNone(self.app.run_btn)
        self.assertIsNotNone(self.app.status_label)
        self.assertEqual(self.app.run_btn["text"], "Generate chart")

    def test_wm_delete_window_protocol_set(self):
        """WM_DELETE_WINDOW is handled so clicking X cleanly shuts down the app."""
        handler = self.root.protocol("WM_DELETE_WINDOW")
        self.assertIsNotNone(handler)
        # Tk may return the callable or an internal name; ensure we have a handler
        if callable(handler):
            handler_name = getattr(handler, "__name__", None)
            if handler_name is not None:
                self.assertEqual(handler_name, "_on_close")


class CloseBehaviorTest(unittest.TestCase):
    """Tests for _on_close and clean shutdown (WM_DELETE_WINDOW)."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_on_close_calls_quit_and_destroy(self):
        """_on_close sets _closing, calls root.quit() and root.destroy()."""
        with (
            mock.patch.object(self.root, "quit", autospec=True) as m_quit,
            mock.patch.object(self.root, "destroy", autospec=True) as m_destroy,
        ):
            self.app._on_close()
        self.assertTrue(self.app._closing)
        m_quit.assert_called_once()
        m_destroy.assert_called_once()

    def test_on_close_cancels_poll_after_id(self):
        """_on_close cancels pending after() callback so mainloop can exit."""
        self.app._poll_after_id = "fake_after_id"
        with (
            mock.patch.object(self.root, "after_cancel", autospec=True) as m_cancel,
            mock.patch.object(self.root, "quit", autospec=True),
            mock.patch.object(self.root, "destroy", autospec=True),
        ):
            self.app._on_close()
        m_cancel.assert_called_once_with("fake_after_id")
        self.assertIsNone(self.app._poll_after_id)

    def test_on_close_handles_tcl_error_from_after_cancel(self):
        """_on_close catches tk.TclError from after_cancel and still clears _poll_after_id and quits."""
        self.app._poll_after_id = "stale_after_id"
        with (
            mock.patch.object(
                self.root,
                "after_cancel",
                side_effect=tk.TclError("invalid command name"),
                autospec=True,
            ),
            mock.patch.object(self.root, "quit", autospec=True) as m_quit,
            mock.patch.object(self.root, "destroy", autospec=True) as m_destroy,
        ):
            self.app._on_close()
        self.assertIsNone(self.app._poll_after_id)
        m_quit.assert_called_once()
        m_destroy.assert_called_once()

    def test_on_close_idempotent(self):
        """_on_close does nothing if already closing (avoids double destroy)."""
        with (
            mock.patch.object(self.root, "quit", autospec=True) as m_quit,
            mock.patch.object(self.root, "destroy", autospec=True) as m_destroy,
        ):
            self.app._on_close()
            m_quit.reset_mock()
            m_destroy.reset_mock()
            self.app._on_close()
        m_quit.assert_not_called()
        m_destroy.assert_not_called()

    def test_poll_result_does_not_reschedule_when_closing(self):
        """_poll_result does not schedule another poll when _closing is True."""
        self.app._closing = True
        with mock.patch.object(self.root, "after", autospec=True) as m_after:
            self.app._poll_result()
        m_after.assert_not_called()


class PortablePresetSelectionAndMainTest(unittest.TestCase):
    def test_select_initial_preset_prefers_default_then_fast_then_custom(self):
        with mock.patch.object(
            generate_ui.preset_loading,
            "preset_checkpoints_available",
            side_effect=lambda name: name == "fast",
            autospec=True,
        ):
            self.assertEqual(
                generate_ui.select_initial_preset(["champion", "fast"], "champion"),
                "fast",
            )
        with mock.patch.object(
            generate_ui.preset_loading,
            "preset_checkpoints_available",
            return_value=False,
            autospec=True,
        ):
            self.assertEqual(
                generate_ui.select_initial_preset(["champion", "fast"], "champion"),
                generate_ui.generator_presets.CUSTOM_PRESET_NAME,
            )

    def test_main_guards_none_stdout_for_windowed_pythonw(self):
        class _StopAfterGuardError(RuntimeError):
            pass

        observed_streams: list[object] = []

        def _fake_tk() -> object:
            observed_streams.append(generate_ui.sys.stdout)
            raise _StopAfterGuardError

        with (
            mock.patch.object(generate_ui.sys, "stdout", None),
            mock.patch.object(
                generate_ui.tk, "Tk", side_effect=_fake_tk, autospec=True
            ),
            self.assertRaises(_StopAfterGuardError),
        ):
            generate_ui.main()
        self.assertEqual(len(observed_streams), 1)
        self.assertIsNotNone(observed_streams[0])
        generate_ui._close_stdout_stderr_fallbacks()

    def test_apply_window_icon_sets_png_and_ico_and_suppresses_tk_errors(self):
        class _FakeRoot:
            def __init__(self, fail: bool = False) -> None:
                self.fail = fail
                self.ico_calls: list[str] = []
                self.photo_calls: list[tuple[bool, object]] = []

            def iconbitmap(self, *, default: str) -> None:
                if self.fail:
                    raise generate_ui.tk.TclError("bad ico")
                self.ico_calls.append(default)

            def iconphoto(self, default: bool, photo: object) -> None:
                if self.fail:
                    raise generate_ui.tk.TclError("bad png")
                self.photo_calls.append((default, photo))

        fake_app = generate_ui._GeneratorApp.__new__(generate_ui._GeneratorApp)
        fake_app._icon_photo = None
        ok_root = _FakeRoot(fail=False)
        sentinel_photo = object()
        with (
            mock.patch.object(generate_ui.sys, "platform", "win32"),
            mock.patch.object(
                generate_ui.tk,
                "PhotoImage",
                return_value=sentinel_photo,
                autospec=True,
            ),
        ):
            fake_app._apply_window_icon(ok_root)  # type: ignore[arg-type]

        self.assertEqual(len(ok_root.ico_calls), 1)
        self.assertTrue(ok_root.ico_calls[0].endswith("icon.ico"))
        self.assertEqual(ok_root.photo_calls, [(True, sentinel_photo)])
        self.assertIs(fake_app._icon_photo, sentinel_photo)

        err_app = generate_ui._GeneratorApp.__new__(generate_ui._GeneratorApp)
        err_app._icon_photo = None
        err_root = _FakeRoot(fail=True)
        with (
            mock.patch.object(generate_ui.sys, "platform", "win32"),
            mock.patch.object(
                generate_ui.tk,
                "PhotoImage",
                return_value=sentinel_photo,
                autospec=True,
            ),
        ):
            err_app._apply_window_icon(err_root)  # type: ignore[arg-type]
        self.assertIsNone(err_app._icon_photo)

        missing_app = generate_ui._GeneratorApp.__new__(generate_ui._GeneratorApp)
        missing_app._icon_photo = None
        missing_root = _FakeRoot(fail=False)
        with (
            mock.patch.object(generate_ui.sys, "platform", "win32"),
            mock.patch.object(
                pathlib.Path, "is_file", return_value=False, autospec=True
            ),
        ):
            missing_app._apply_window_icon(missing_root)  # type: ignore[arg-type]
        self.assertEqual(missing_root.ico_calls, [])
        self.assertEqual(missing_root.photo_calls, [])
        self.assertIsNone(missing_app._icon_photo)

        # Portable STEPCOVNET_APP_ROOT/resources takes precedence when present.
        with tempfile.TemporaryDirectory() as tmp:
            p_root = pathlib.Path(tmp) / "portable"
            p_res = p_root / "resources"
            p_res.mkdir(parents=True)
            (p_res / "icon.ico").write_bytes(b"ico")
            (p_res / "icon.png").write_bytes(b"png")
            portable_app = generate_ui._GeneratorApp.__new__(generate_ui._GeneratorApp)
            portable_app._icon_photo = None
            portable_root = _FakeRoot(fail=False)
            with (
                mock.patch.dict(
                    "os.environ",
                    {generate_ui.generator_presets.APP_ROOT_ENV_VAR: str(p_root)},
                    clear=False,
                ),
                mock.patch.object(generate_ui.sys, "platform", "win32"),
                mock.patch.object(
                    generate_ui.tk,
                    "PhotoImage",
                    return_value=sentinel_photo,
                    autospec=True,
                ),
            ):
                portable_app._apply_window_icon(portable_root)  # type: ignore[arg-type]
            self.assertEqual(portable_root.ico_calls, [str(p_res / "icon.ico")])
            self.assertIs(portable_app._icon_photo, sentinel_photo)


if __name__ == "__main__":
    unittest.main()
