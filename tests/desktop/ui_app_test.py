import io
import pathlib
import queue
import sys
import tempfile
import types
import unittest
from unittest import mock

from stepcovnet.desktop import ui_app as generate_ui
from stepcovnet.stage1 import inference as stage1_inference
from tests.generator._generate_ui_helpers import (
    _GenerateOutputDataStub,
    _torch_model_stub,
)


class ValidateInputsTest(unittest.TestCase):
    def _valid_args(self):
        return (
            "/path/to/audio.mp3",
            "My Song",
            "120",
            "/path/to/onset.pt",
            "/path/to/arrow.pt",
            "/path/to/output.txt",
        )

    def test_validate_inputs_success_and_strips_whitespace(self):
        ok, result = generate_ui._validate_inputs(
            "  /path/to/audio.mp3  ",
            "  My Song  ",
            "  120  ",
            "  /path/to/onset.pt  ",
            "  /path/to/arrow.pt  ",
            "  /path/to/output.txt  ",
        )
        self.assertTrue(ok)
        self.assertEqual(
            result,
            (
                "/path/to/audio.mp3",
                "My Song",
                120,
                "/path/to/onset.pt",
                "/path/to/arrow.pt",
                "/path/to/output.txt",
            ),
        )

    def test_validate_inputs_errors_and_optional_fields(self):
        args = list(self._valid_args())
        args[0] = ""
        self.assertEqual(
            generate_ui._validate_inputs(*args),
            (False, "Please select an audio file."),
        )
        args = list(self._valid_args())
        args[1] = ""
        self.assertEqual(
            generate_ui._validate_inputs(*args),
            (False, "Please enter a song title."),
        )
        args = list(self._valid_args())
        args[2] = ""
        ok, res = generate_ui._validate_inputs(*args)
        self.assertTrue(ok)
        self.assertIsNone(res[2])
        args[2] = "abc"
        self.assertFalse(generate_ui._validate_inputs(*args)[0])
        args[2] = "0"
        self.assertFalse(generate_ui._validate_inputs(*args)[0])
        args[2] = "10000"
        self.assertFalse(generate_ui._validate_inputs(*args)[0])
        args = list(self._valid_args())
        args[3] = ""
        args[4] = ""
        ok2, res2 = generate_ui._validate_inputs(*args)
        self.assertTrue(ok2)
        self.assertIsNone(res2[3])
        self.assertIsNone(res2[4])
        args[5] = ""
        self.assertEqual(
            generate_ui._validate_inputs(*args),
            (False, "Please choose an output file."),
        )


class RunGenerationTest(unittest.TestCase):
    def test_run_generation_success_and_flags(self):
        mock_output = "TITLE Test\nBPM 120\nNOTES\nDIFFICULTY Challenge\n1.0 0001\n"
        mock_output_data = _GenerateOutputDataStub(mock_output)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = pathlib.Path(tmpdir) / "output.txt"
            result_queue: queue.Queue = queue.Queue()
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
                ) as m_gen,
            ):
                generate_ui._run_generation(
                    audio_path="/nonexistent/audio.mp3",
                    song_title="Test",
                    bpm=None,
                    onset_model_path=None,
                    arrow_model_path=None,
                    output_path=str(output_path),
                    use_post_processing=False,
                    result_queue=result_queue,
                    intro_notes=True,
                    intro_holds=True,
                )
            source, success, value = result_queue.get_nowait()
            self.assertEqual(
                (source, success, value), ("generation", True, str(output_path))
            )
            self.assertEqual(output_path.read_text(encoding="utf-8"), mock_output)
            self.assertIsNone(m_gen.call_args.kwargs["bpm"])
            self.assertTrue(m_gen.call_args.kwargs["intro_notes"])
            self.assertTrue(m_gen.call_args.kwargs["intro_holds"])

    def test_run_generation_error_paths(self):
        result_queue: queue.Queue = queue.Queue()
        with (
            mock.patch.object(
                generate_ui.pretrained,
                "resolve_onset_model_path",
                return_value="/o.pt",
                autospec=True,
            ),
            mock.patch.object(
                generate_ui.pretrained,
                "resolve_arrow_model_path",
                return_value="/a.pt",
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
                onset_model_path="/o.pt",
                arrow_model_path="/a.pt",
                output_path="/out.txt",
                use_post_processing=False,
                result_queue=result_queue,
            )
        source, success, value = result_queue.get_nowait()
        self.assertEqual((source, success), ("generation", False))
        self.assertIn("No such file", value)


class ConstantsPresetAndMainTest(unittest.TestCase):
    def test_constants_and_select_initial_preset(self):
        self.assertIsInstance(generate_ui.AUDIO_TYPES, list)
        self.assertIsInstance(generate_ui.MODEL_TYPES, list)
        self.assertIsInstance(generate_ui.TXT_TYPES, list)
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

    def test_main_routes_to_desktop_window_and_guards_none_streams(self):
        observed_streams: list[object] = []

        def _fake_launch() -> int:
            observed_streams.append(generate_ui.sys.stdout)
            return 0

        with (
            mock.patch.object(generate_ui.sys, "stdout", None),
            mock.patch.object(generate_ui.sys, "stderr", None),
            mock.patch.object(
                generate_ui.desktop_window,
                "launch_desktop_studio",
                side_effect=_fake_launch,
                autospec=True,
            ),
        ):
            rc = generate_ui.main()
        self.assertEqual(rc, 0)
        self.assertEqual(len(observed_streams), 1)
        self.assertIsNotNone(observed_streams[0])
        generate_ui._close_stdout_stderr_fallbacks()

    def test_ensure_streams_noop_when_present(self):
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        saved = (sys.stdout, sys.stderr)
        try:
            sys.stdout = out_buf
            sys.stderr = err_buf
            generate_ui._ensure_stdout_stderr_for_frozen()
            self.assertIs(sys.stdout, out_buf)
            self.assertIs(sys.stderr, err_buf)
        finally:
            sys.stdout, sys.stderr = saved

    def test_ui_runner_preset_and_export_branches(self):
        from stepcovnet.desktop import ui_runner

        self.assertFalse(ui_runner.validate_advanced_options("invalid", "", "")[0])
        ok_def, val_def = ui_runner.validate_advanced_options("", "", "")
        self.assertTrue(ok_def)
        assert isinstance(val_def, tuple)
        self.assertEqual(val_def[1:], (2.0, 0.5))
        self.assertFalse(ui_runner.validate_advanced_options("auto", "abc", "0.5")[0])
        self.assertFalse(ui_runner.validate_advanced_options("auto", "99", "0.5")[0])
        self.assertFalse(ui_runner.validate_advanced_options("auto", "2.0", "bad")[0])
        self.assertFalse(ui_runner.validate_advanced_options("auto", "2.0", "1.0")[0])
        self.assertEqual(ui_runner.validate_roll_threshold(""), (True, 0.5))
        self.assertFalse(ui_runner.validate_roll_threshold("nope")[0])
        self.assertFalse(ui_runner.validate_roll_threshold("-0.1")[0])

        rq: queue.Queue[tuple[str, bool, str]] = queue.Queue()
        presets_stub = mock.Mock(spec=["CUSTOM_PRESET_NAME", "load_preset"])
        presets_stub.CUSTOM_PRESET_NAME = "Custom"
        presets_stub.load_preset.return_value = types.SimpleNamespace(name="p")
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

    def test_lazy_getattr_resolves_validators_and_rejects_unknown(self) -> None:
        self.assertIsNotNone(generate_ui.__getattr__("ui_runner"))
        self.assertIsNotNone(generate_ui._validate_inputs)
        self.assertIsNotNone(generate_ui._validate_advanced_options)
        with self.assertRaises(AttributeError):
            _ = generate_ui.__getattr__("not_a_symbol")


if __name__ == "__main__":
    unittest.main()
