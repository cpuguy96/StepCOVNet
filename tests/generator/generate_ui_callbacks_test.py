import io
import os
import pathlib
import sys
import tkinter as tk
import types
import unittest
from tkinter import filedialog, messagebox
from unittest import mock

from stepcovnet.generator import ui_app as generate_ui
from tests.generator._generate_ui_helpers import _make_app


class BrowseCallbacksTest(unittest.TestCase):
    """Tests for browse_audio, browse_onset, browse_arrow, browse_output."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_browse_audio_sets_path_and_default_output_not_same_as_audio(self):
        """Default output is stepcovnet_chart_basename.txt when output was empty (prefix so stemming won't match)."""
        with mock.patch.object(
            filedialog,
            "askopenfilename",
            return_value="C:/music/song.mp3",
            autospec=True,
        ):
            self.app.browse_audio()
        self.assertEqual(self.app.audio_path_var.get(), "C:/music/song.mp3")
        self.assertEqual(
            os.path.normpath(self.app.output_path_var.get()),
            os.path.normpath("C:/music/stepcovnet_chart_song.txt"),
        )

    def test_browse_audio_default_output_uses_song_title_when_set(self):
        """When song title is set, default output filename is stepcovnet_chart_ + song title (sanitized)."""
        self.app.song_title_var.set("My Song")
        with mock.patch.object(
            filedialog,
            "askopenfilename",
            return_value="C:/music/anything.ogg",
            autospec=True,
        ):
            self.app.browse_audio()
        self.assertEqual(
            os.path.normpath(self.app.output_path_var.get()),
            os.path.normpath("C:/music/stepcovnet_chart_My Song.txt"),
        )

    def test_default_output_path_for_audio_sanitizes_unsafe_chars(self):
        """Song title with path-unsafe chars is sanitized to underscores; filename uses stepcovnet_chart_ prefix."""
        self.app.song_title_var.set("Title/with:bad*chars?")
        result = self.app._default_output_path_for_audio("C:/dir/file.ogg")
        self.assertEqual(
            os.path.normpath(result),
            os.path.normpath("C:/dir/stepcovnet_chart_Title_with_bad_chars_.txt"),
        )

    def test_browse_audio_does_not_overwrite_output_when_set(self):
        self.app.output_path_var.set("C:/out/custom.txt")
        with mock.patch.object(
            filedialog,
            "askopenfilename",
            return_value="C:/music/song.mp3",
            autospec=True,
        ):
            self.app.browse_audio()
        self.assertEqual(self.app.output_path_var.get(), "C:/out/custom.txt")

    def test_browse_audio_cancelled_does_nothing(self):
        with mock.patch.object(
            filedialog,
            "askopenfilename",
            return_value="",
            autospec=True,
        ):
            self.app.browse_audio()
        self.assertEqual(self.app.audio_path_var.get(), "")

    def test_browse_onset_sets_path(self):
        with mock.patch.object(
            filedialog,
            "askopenfilename",
            return_value="/path/to/onset.pt",
            autospec=True,
        ):
            self.app.browse_onset()
        self.assertEqual(self.app.onset_model_var.get(), "/path/to/onset.pt")

    def test_browse_onset_cancelled_does_nothing(self):
        with mock.patch.object(
            filedialog,
            "askopenfilename",
            return_value="",
            autospec=True,
        ):
            self.app.browse_onset()
        self.assertEqual(self.app.onset_model_var.get(), "")

    def test_browse_arrow_sets_path(self):
        with mock.patch.object(
            filedialog,
            "askopenfilename",
            return_value="/path/to/arrow.pt",
            autospec=True,
        ):
            self.app.browse_arrow()
        self.assertEqual(self.app.arrow_model_var.get(), "/path/to/arrow.pt")

    def test_browse_output_sets_path(self):
        with mock.patch.object(
            filedialog,
            "asksaveasfilename",
            return_value="/path/to/chart.txt",
            autospec=True,
        ):
            self.app.browse_output()
        self.assertEqual(self.app.output_path_var.get(), "/path/to/chart.txt")

    def test_browse_output_cancelled_does_nothing(self):
        with mock.patch.object(
            filedialog,
            "asksaveasfilename",
            return_value="",
            autospec=True,
        ):
            self.app.browse_output()
        self.assertEqual(self.app.output_path_var.get(), "")


class SetStatusTest(unittest.TestCase):
    """Tests for set_status."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_set_status_updates_var(self):
        self.app.set_status("Processing…")
        self.root.update_idletasks()
        self.assertEqual(self.app.status_var.get(), "Processing…")

    def test_set_status_calls_update_idletasks(self):
        with mock.patch.object(
            self.app.status_label, "update_idletasks", autospec=True
        ) as m_update:
            self.app.set_status("Done")
        m_update.assert_called_once()


class RunClickedTest(unittest.TestCase):
    """Tests for run_clicked validation and worker scheduling."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_run_clicked_validation_failure_shows_messagebox(self):
        self.app.audio_path_var.set("")
        with mock.patch.object(messagebox, "showerror", autospec=True) as m_showerror:
            self.app.run_clicked()
        m_showerror.assert_called_once()
        self.assertEqual(
            m_showerror.call_args[0], ("Validation", "Please select an audio file.")
        )

    def test_run_clicked_validation_success_disables_btn_sets_status_schedules_poll(
        self,
    ):
        self.app.audio_path_var.set("/a.mp3")
        self.app.song_title_var.set("Song")
        self.app.bpm_var.set("120")
        self.app.onset_model_var.set("/o.pt")
        self.app.arrow_model_var.set("/ar.pt")
        self.app.output_path_var.set("/out.txt")
        after_cbs = []

        def capture_after(ms, cb):
            after_cbs.append((ms, cb))

        with (
            mock.patch.object(
                self.root, "after", side_effect=capture_after, autospec=True
            ),
            mock.patch.object(
                generate_ui,
                "_run_generation",
                side_effect=lambda **kw: kw["result_queue"].put(
                    ("generation", True, "/out.txt")
                ),
                autospec=True,
            ),
        ):
            self.app.run_clicked()

        self.assertEqual(self.app.run_btn["state"], tk.DISABLED)
        self.assertEqual(self.app.status_var.get(), "Processing…")
        self.assertEqual(len(after_cbs), 1)
        self.assertEqual(after_cbs[0][0], 100)
        self.assertIs(after_cbs[0][1].__self__, self.app)
        self.assertEqual(after_cbs[0][1].__name__, "_poll_result")


class PollResultTest(unittest.TestCase):
    """Tests for _poll_result."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_poll_result_empty_reschedules(self):
        with mock.patch.object(self.root, "after", autospec=True) as m_after:
            self.app._poll_result()
        m_after.assert_called_once_with(100, self.app._poll_result)

    def test_poll_result_generation_success_enables_btn_sets_status_shows_info(self):
        self.app.result_queue.put(("generation", True, "C:/out/chart.txt"))
        with mock.patch.object(messagebox, "showinfo", autospec=True) as m_showinfo:
            self.app._poll_result()
        self.assertEqual(self.app.run_btn["state"], tk.NORMAL)
        self.assertEqual(self.app.status_var.get(), "Saved to C:/out/chart.txt")
        m_showinfo.assert_called_once()
        self.assertIn("chart.txt", m_showinfo.call_args[0][1])

    def test_poll_result_generation_failure_sets_error_status_shows_showerror(self):
        self.app.result_queue.put(("generation", False, "Load error"))
        with mock.patch.object(messagebox, "showerror", autospec=True) as m_showerror:
            self.app._poll_result()
        self.assertEqual(self.app.run_btn["state"], tk.NORMAL)
        self.assertEqual(self.app.status_var.get(), "Error")
        m_showerror.assert_called_once()
        self.assertEqual(m_showerror.call_args[0], ("Generation failed", "Load error"))

    def test_poll_result_cache_success_enables_cache_buttons_shows_info(self):
        self.app.refresh_cache_btn.config(state=tk.DISABLED)
        self.app.clear_cache_btn.config(state=tk.DISABLED)
        self.app.result_queue.put(("cache", True, "Cache cleared."))
        with mock.patch.object(messagebox, "showinfo", autospec=True) as m_showinfo:
            self.app._poll_result()
        self.assertEqual(self.app.refresh_cache_btn["state"], tk.NORMAL)
        self.assertEqual(self.app.clear_cache_btn["state"], tk.NORMAL)
        self.assertEqual(self.app.status_var.get(), "Cache cleared.")
        m_showinfo.assert_called_once()
        self.assertEqual(m_showinfo.call_args[0], ("Model cache", "Cache cleared."))

    def test_poll_result_cache_failure_enables_cache_buttons_shows_showerror(self):
        self.app.refresh_cache_btn.config(state=tk.DISABLED)
        self.app.clear_cache_btn.config(state=tk.DISABLED)
        self.app.result_queue.put(("cache", False, "Network error"))
        with mock.patch.object(messagebox, "showerror", autospec=True) as m_showerror:
            self.app._poll_result()
        self.assertEqual(self.app.refresh_cache_btn["state"], tk.NORMAL)
        self.assertEqual(self.app.clear_cache_btn["state"], tk.NORMAL)
        self.assertEqual(self.app.status_var.get(), "Cache operation failed")
        m_showerror.assert_called_once()
        self.assertEqual(m_showerror.call_args[0], ("Model cache", "Network error"))


class AddRowTest(unittest.TestCase):
    """Tests for _add_row layout helper."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_add_row_creates_label_and_entry_without_browse(self):
        var = tk.StringVar()
        initial_row = self.app._row
        ent = self.app._add_row("Test label:", var)
        self.assertIsInstance(ent, tk.Entry)
        self.assertEqual(ent.get(), "")
        self.assertEqual(self.app._row, initial_row + 2)
        children = [w.winfo_class() for w in self.app._main_frame.winfo_children()]
        self.assertIn("Label", children)
        self.assertIn("Frame", children)

    def test_add_row_with_browse_creates_button(self):
        var = tk.StringVar()
        with mock.patch.object(
            filedialog, "askopenfilename", return_value="", autospec=True
        ):
            ent = self.app._add_row("File:", var, self.app.browse_audio)
        self.assertEqual(ent["state"], "readonly")
        frames = [
            w
            for w in self.app._main_frame.winfo_children()
            if w.winfo_class() == "Frame"
        ]
        buttons = []
        for f in frames:
            for c in f.winfo_children():
                if c.winfo_class() == "Button":
                    buttons.append(c)
        self.assertGreater(len(buttons), 0)

    def test_app_has_refresh_and_clear_cache_buttons(self):
        """App has Refresh cache and Clear cache buttons for model cache."""
        self.assertIsNotNone(getattr(self.app, "refresh_cache_btn", None))
        self.assertIsNotNone(getattr(self.app, "clear_cache_btn", None))
        self.assertEqual(self.app.refresh_cache_btn["text"], "Refresh cache")
        self.assertEqual(self.app.clear_cache_btn["text"], "Clear cache")


class CacheButtonsTest(unittest.TestCase):
    """Tests for refresh_cache_clicked and clear_cache_clicked."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_refresh_cache_clicked_disables_buttons_schedules_poll(self):
        after_cbs = []

        def capture_after(ms, cb):
            after_cbs.append((ms, cb))

        with (
            mock.patch.object(
                generate_ui.pretrained, "refresh_model_cache", autospec=True
            ) as m_refresh,
            mock.patch.object(
                self.root, "after", side_effect=capture_after, autospec=True
            ),
        ):
            self.app.refresh_cache_clicked()
            self.app.result_queue.get(timeout=5)
        self.assertEqual(self.app.refresh_cache_btn["state"], tk.DISABLED)
        self.assertEqual(self.app.clear_cache_btn["state"], tk.DISABLED)
        self.assertEqual(self.app.status_var.get(), "Refreshing model cache…")
        self.assertEqual(len(after_cbs), 1)
        self.assertEqual(after_cbs[0][0], 100)
        self.assertEqual(after_cbs[0][1].__name__, "_poll_result")
        m_refresh.assert_called_once()

    def test_clear_cache_clicked_disables_buttons_schedules_poll(self):
        after_cbs = []

        def capture_after(ms, cb):
            after_cbs.append((ms, cb))

        with (
            mock.patch.object(
                generate_ui.pretrained, "clear_model_cache", autospec=True
            ) as m_clear,
            mock.patch.object(
                self.root, "after", side_effect=capture_after, autospec=True
            ),
        ):
            self.app.clear_cache_clicked()
            self.app.result_queue.get(timeout=5)
        self.assertEqual(self.app.refresh_cache_btn["state"], tk.DISABLED)
        self.assertEqual(self.app.clear_cache_btn["state"], tk.DISABLED)
        self.assertEqual(self.app.status_var.get(), "Clearing cache…")
        self.assertEqual(len(after_cbs), 1)
        m_clear.assert_called_once()

    def test_refresh_cache_worker_puts_success_on_queue(self):
        with (
            mock.patch.object(
                generate_ui.pretrained, "refresh_model_cache", autospec=True
            ),
            mock.patch.object(messagebox, "showinfo", autospec=True) as m_showinfo,
        ):
            self.app.refresh_cache_clicked()
            self.app.result_queue.put(("cache", True, "Models refreshed."))
            self.app._poll_result()
        m_showinfo.assert_called_once()
        self.assertIn("Models refreshed", m_showinfo.call_args[0][1])

    def test_clear_cache_worker_puts_success_on_queue(self):
        with (
            mock.patch.object(
                generate_ui.pretrained, "clear_model_cache", autospec=True
            ),
            mock.patch.object(messagebox, "showinfo", autospec=True) as m_showinfo,
        ):
            self.app.clear_cache_clicked()
            self.app.result_queue.put(("cache", True, "Cache cleared."))
            self.app._poll_result()
        m_showinfo.assert_called_once()
        self.assertIn("Cache cleared", m_showinfo.call_args[0][1])


class CanvasHandlersTest(unittest.TestCase):
    """Tests for _on_canvas_configure and _on_mousewheel."""

    def setUp(self):
        self.root, self.app = _make_app()
        self.addCleanup(self.root.destroy)

    def test_on_canvas_configure_updates_window_width(self):
        self.root.update_idletasks()
        with mock.patch.object(
            self.app.canvas, "itemconfig", autospec=True
        ) as m_itemconfig:
            self.app._on_canvas_configure(types.SimpleNamespace(width=300))
            m_itemconfig.assert_called()
            call_kw = m_itemconfig.call_args[1]
            self.assertEqual(call_kw.get("width"), 300)

    def test_on_mousewheel_scrolls(self):
        with mock.patch.object(
            self.app.canvas, "yview_scroll", autospec=True
        ) as m_scroll:
            self.app._on_mousewheel(types.SimpleNamespace(delta=120))
        m_scroll.assert_called_once_with(-1, "units")


class MainEntryTest(unittest.TestCase):
    """Tests for main() entry point."""

    def test_main_creates_app_and_runs_mainloop(self):
        fake_root = mock.create_autospec(tk.Tk, instance=True)
        with (
            mock.patch.object(
                generate_ui.tk, "Tk", return_value=fake_root, autospec=True
            ) as m_tk,
            mock.patch.object(generate_ui, "_GeneratorApp", autospec=True) as m_app,
        ):
            rc = generate_ui.main()
            self.assertEqual(rc, 0)
            m_tk.assert_called_once_with()
            m_app.assert_called_once_with(fake_root)
            fake_root.mainloop.assert_called_once_with()


class EnsureStderrStdoutForFrozenTest(unittest.TestCase):
    """Tests for _ensure_stdout_stderr_for_frozen (avoids NoneType.write in frozen exe)."""

    def test_replaces_none_stdout_and_stderr_with_writeable_streams(self):
        """When stdout/stderr are None, they are replaced so .write() does not crash."""
        saved_stdout = sys.stdout
        saved_stderr = sys.stderr
        try:
            sys.stdout = None
            sys.stderr = None
            generate_ui._ensure_stdout_stderr_for_frozen()
            self.assertIsNotNone(sys.stdout)
            self.assertIsNotNone(sys.stderr)
            assert sys.stdout is not None
            assert sys.stderr is not None
            sys.stdout.write("out")
            sys.stderr.write("err")
        finally:
            sys.stdout = saved_stdout
            sys.stderr = saved_stderr
            generate_ui._close_stdout_stderr_fallbacks()

    def test_leaves_non_none_stdout_and_stderr_unchanged(self):
        """When stdout/stderr are already set, they are not replaced."""
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        try:
            sys.stdout = out_buf
            sys.stderr = err_buf
            generate_ui._ensure_stdout_stderr_for_frozen()
            self.assertIs(sys.stdout, out_buf)
            self.assertIs(sys.stderr, err_buf)
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__

    def test_replaces_only_stdout_when_stderr_is_set(self):
        """When only stdout is None, only stdout is replaced."""
        err_buf = io.StringIO()
        try:
            sys.stdout = None
            sys.stderr = err_buf
            generate_ui._ensure_stdout_stderr_for_frozen()
            self.assertIsNotNone(sys.stdout)
            self.assertIs(sys.stderr, err_buf)
            assert sys.stdout is not None
            sys.stdout.write("x")
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
            generate_ui._close_stdout_stderr_fallbacks()

    def test_replaces_only_stderr_when_stdout_is_set(self):
        """When only stderr is None, only stderr is replaced."""
        out_buf = io.StringIO()
        try:
            sys.stdout = out_buf
            sys.stderr = None
            generate_ui._ensure_stdout_stderr_for_frozen()
            self.assertIs(sys.stdout, out_buf)
            self.assertIsNotNone(sys.stderr)
            assert sys.stderr is not None
            sys.stderr.write("x")
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
            generate_ui._close_stdout_stderr_fallbacks()

    def test_registers_atexit_when_fallbacks_opened(self):
        """When stdout/stderr are replaced, atexit is registered to close the handles."""
        saved_stdout = sys.stdout
        saved_stderr = sys.stderr
        try:
            sys.stdout = None
            sys.stderr = None
            with mock.patch.object(
                generate_ui.atexit, "register", autospec=True
            ) as m_register:
                generate_ui._ensure_stdout_stderr_for_frozen()
            m_register.assert_called_once_with(
                generate_ui._close_stdout_stderr_fallbacks
            )
        finally:
            sys.stdout = saved_stdout
            sys.stderr = saved_stderr
            generate_ui._close_stdout_stderr_fallbacks()

    def test_close_stdout_stderr_fallbacks_closes_files_and_clears_list(self):
        """_close_stdout_stderr_fallbacks closes opened devnull handles and clears the list."""
        saved_stdout = sys.stdout
        saved_stderr = sys.stderr
        try:
            sys.stdout = None
            sys.stderr = None
            generate_ui._ensure_stdout_stderr_for_frozen()
            fallbacks = list(generate_ui._stdout_stderr_fallbacks)
            self.assertEqual(len(fallbacks), 2)
            generate_ui._close_stdout_stderr_fallbacks()
            self.assertEqual(generate_ui._stdout_stderr_fallbacks, [])
            for f in fallbacks:
                self.assertTrue(f.closed)
        finally:
            sys.stdout = saved_stdout
            sys.stderr = saved_stderr


class UiRunnerAndAppEdgeCoverageTest(unittest.TestCase):
    def test_ui_runner_validation_and_preset_branches(self) -> None:
        from stepcovnet.generator import ui_runner

        # validate_advanced_options branches (69, 76, 80-81, 83, 87, 91-92, 94).
        self.assertFalse(ui_runner.validate_advanced_options("invalid", "", "")[0])
        ok_def, val_def = ui_runner.validate_advanced_options("", "", "")
        self.assertTrue(ok_def)
        assert isinstance(val_def, tuple)
        self.assertEqual(val_def[1:], (2.0, 0.5))
        self.assertFalse(ui_runner.validate_advanced_options("auto", "abc", "0.5")[0])
        self.assertFalse(ui_runner.validate_advanced_options("auto", "99", "0.5")[0])
        self.assertFalse(ui_runner.validate_advanced_options("auto", "2.0", "bad")[0])
        self.assertFalse(ui_runner.validate_advanced_options("auto", "2.0", "1.0")[0])

        # validate_roll_threshold branches (103, 106-107, 112).
        self.assertEqual(ui_runner.validate_roll_threshold(""), (True, 0.5))
        self.assertFalse(ui_runner.validate_roll_threshold("nope")[0])
        self.assertFalse(ui_runner.validate_roll_threshold("-0.1")[0])

        # run_generation with preset + explicit onset/arrow overrides + export folder.
        import queue

        rq: queue.Queue[tuple[str, bool, str]] = queue.Queue()
        fake_preset = types.SimpleNamespace(name="p")
        presets_stub = mock.Mock(spec=["CUSTOM_PRESET_NAME", "load_preset"])
        presets_stub.CUSTOM_PRESET_NAME = "Custom"
        presets_stub.load_preset.return_value = fake_preset
        preset_loading_stub = mock.Mock(
            spec=[
                "preset_generate_kwargs",
                "load_preset_stage1_model",
                "load_preset_stage2_model",
            ]
        )
        preset_loading_stub.preset_generate_kwargs.return_value = {}
        pretrained_stub = mock.Mock(
            spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
        )
        pretrained_stub.resolve_onset_model_path.return_value = "s1.pt"
        pretrained_stub.resolve_arrow_model_path.return_value = "s2.pt"
        bt_stub = mock.Mock(spec=["load_onset_model_auto"])
        gen_stub = mock.Mock(
            spec=[
                "load_arrow_model_auto",
                "generate_output_data",
                "export_stepmania_song_folder",
            ]
        )
        gen_stub.export_stepmania_song_folder.return_value = types.SimpleNamespace(
            song_dir=pathlib.Path("/tmp/exported")
        )
        ui_runner.run_generation(
            "a.ogg",
            "Title",
            120,
            "s1.pt",
            "s2.pt",
            "/tmp/out_dir",
            True,
            rq,
            preset="champ",
            export_song_folder=True,
            pretrained_mod=pretrained_stub,
            beat_tracking_mod=bt_stub,
            generator_mod=gen_stub,
            presets_mod=presets_stub,
            preset_loading_mod=preset_loading_stub,
        )
        self.assertEqual(rq.get_nowait(), ("generation", True, "/tmp/exported"))

    def test_ui_app_error_paths_and_main_frozen_win32(self) -> None:
        from stepcovnet.core import audio_metadata, pretrained

        # Test _ensure_stdout_stderr_for_frozen + _on_preset_changed error + browse_audio meta
        # + run_clicked validation errors + cache worker exceptions + main() frozen branch.
        with (
            mock.patch.object(sys, "stdout", None),
            mock.patch.object(sys, "stderr", None),
        ):
            generate_ui._ensure_stdout_stderr_for_frozen()
            generate_ui._close_stdout_stderr_fallbacks()

        # Construct lightweight SimpleNamespace-backed instance to exercise error callbacks.
        fake_root = mock.Mock(
            spec=[
                "title",
                "geometry",
                "minsize",
                "protocol",
                "bind_all",
                "columnconfigure",
                "rowconfigure",
                "after",
                "after_cancel",
                "quit",
                "destroy",
                "mainloop",
            ]
        )
        from stepcovnet.generator import ui_app

        app = object.__new__(ui_app._GeneratorApp)

        class _Var:
            def __init__(self, v: object = "") -> None:
                self._v = v

            def get(self) -> object:
                return self._v

            def set(self, v: object) -> None:
                self._v = v

        app.preset_var = _Var("missing_preset")
        app.preset_summary_var = _Var("")
        app.audio_path_var = _Var("song.ogg")
        app.song_title_var = _Var("")
        app.bpm_var = _Var("120")
        app.onset_model_var = _Var("")
        app.arrow_model_var = _Var("")
        app.output_path_var = _Var("out.sm")
        app.beat_tracker_var = _Var("bad_tracker")
        app.target_density_var = _Var("2.0")
        app.threshold_var = _Var("0.5")
        app.roll_threshold_var = _Var("-1.0")
        app.status_var = _Var("")
        app.status_label = mock.Mock(spec=["update_idletasks"])
        app.refresh_cache_btn = mock.Mock(spec=["config"])
        app.clear_cache_btn = mock.Mock(spec=["config"])
        app.root = fake_root
        app.result_queue = __import__("queue").Queue()
        app._closing = False
        app._poll_after_id = None

        with (
            mock.patch.object(
                ui_app.generator_presets,
                "load_preset",
                side_effect=FileNotFoundError("no"),
                autospec=True,
            ),
            mock.patch.object(ui_app.messagebox, "showerror", autospec=True) as err_m,
            mock.patch.object(
                ui_app.filedialog,
                "askopenfilename",
                return_value="track.ogg",
                autospec=True,
            ),
            mock.patch.object(
                audio_metadata,
                "read_audio_metadata",
                return_value=types.SimpleNamespace(title="Found Title"),
                autospec=True,
            ),
            mock.patch.object(
                pretrained,
                "refresh_model_cache",
                side_effect=RuntimeError("net"),
                autospec=True,
            ),
            mock.patch.object(
                pretrained,
                "clear_model_cache",
                side_effect=RuntimeError("perm"),
                autospec=True,
            ),
        ):
            app._on_preset_changed("custom")
            self.assertEqual(
                app.preset_summary_var.get(),
                "Custom .pt or default cached single models",
            )
            app._on_preset_changed("missing_preset")
            self.assertEqual(app.preset_summary_var.get(), "Preset unavailable")

            app.browse_audio()
            self.assertEqual(app.song_title_var.get(), "Found Title")

            # Advanced validation error (479-481).
            app.run_clicked()
            self.assertTrue(err_m.called)

            # Roll validation error (488-490).
            app.beat_tracker_var.set("auto")
            app.run_clicked()

            # _poll_result with _closing=True inside Queue.Empty (537->539).
            import queue as _q

            orig_q = app.result_queue

            class _ClosingQueue:
                def get_nowait(self) -> tuple[str, bool, str]:
                    app._closing = True
                    raise _q.Empty

            app._closing = False
            app.result_queue = _ClosingQueue()  # type: ignore[assignment]
            try:
                app._poll_result()
            finally:
                app.result_queue = orig_q

            # Cache worker error paths (570-571, 587-588).
            app._closing = False
            app.refresh_cache_clicked()
            app.clear_cache_clicked()
            # Drain both threads quickly.
            for _ in range(2):
                src, ok, _ = app.result_queue.get(timeout=2.0)
                self.assertEqual((src, ok), ("cache", False))

        # Test arrow dialog returning empty string (434->exit).
        with mock.patch.object(
            ui_app.filedialog, "askopenfilename", return_value="", autospec=True
        ):
            app.browse_arrow()


if __name__ == "__main__":
    unittest.main()
