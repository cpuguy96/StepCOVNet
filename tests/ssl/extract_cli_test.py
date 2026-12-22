import contextlib
import io
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from stepcovnet.core import constants, wsl_gpu
from stepcovnet.dataset_prep import pairing
from stepcovnet.ssl import extract_cli as ssl_extract_cli
from stepcovnet.ssl import features as ssl_features

_MERT_LOAD_RETURN = (types.SimpleNamespace(), types.SimpleNamespace())


class ExtractMertFeaturesScriptTest(unittest.TestCase):
    def test_main_extracts_pairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            out_dir = pathlib.Path(tmpdir) / "mert"
            pathlib.Path(data_dir).mkdir(parents=True, exist_ok=True)
            audio_path = pathlib.Path(data_dir) / "song.mp3"
            chart_path = pathlib.Path(data_dir) / "song.txt"
            with pathlib.Path(audio_path).open("wb") as audio_file:
                audio_file.write(b"audio")
            with pathlib.Path(chart_path).open("w") as chart_file:
                chart_file.write("TITLE test\nBPM 120\nNOTES\n")

            argv = [
                f"--data_dir={data_dir}",
                f"--output_dir={out_dir}",
            ]
            with (
                mock.patch.object(
                    wsl_gpu,
                    "maybe_dispatch_for_mert_extract",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    return_value=str(pathlib.Path(out_dir) / "song.mert.npy"),
                    autospec=True,
                ) as mock_extract,
            ):
                ssl_extract_cli.main(argv)
            mock_extract.assert_called_once()
            call_kwargs = mock_extract.call_args.kwargs
            self.assertEqual(call_kwargs["device"], "cpu")

    def test_main_extracts_pairs_beside_audio(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            pathlib.Path(data_dir).mkdir(parents=True, exist_ok=True)
            audio_path = pathlib.Path(data_dir) / "song.mp3"
            chart_path = pathlib.Path(data_dir) / "song.txt"
            with pathlib.Path(audio_path).open("wb") as audio_file:
                audio_file.write(b"audio")
            with pathlib.Path(chart_path).open("w") as chart_file:
                chart_file.write("TITLE test\nBPM 120\nNOTES\n")

            argv = [
                f"--data_dir={data_dir}",
                "--beside_audio",
            ]
            with (
                mock.patch.object(
                    wsl_gpu,
                    "maybe_dispatch_for_mert_extract",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    return_value=str(pathlib.Path(data_dir) / "song.mert.npy"),
                    autospec=True,
                ) as mock_extract,
            ):
                ssl_extract_cli.main(argv)
            mock_extract.assert_called_once()
            output_path = mock_extract.call_args.args[1]
            self.assertTrue(str(output_path).endswith("song.mert.npy"))

    def test_main_training_index_beside_audio(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = str(pathlib.Path(tmpdir) / "song.ogg")
            argv = [
                f"--training_index_path={tmpdir}/training_index.json",
                "--beside_audio",
            ]
            with (
                mock.patch.object(
                    wsl_gpu,
                    "maybe_dispatch_for_mert_extract",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    pairing,
                    "list_unique_audio_paths",
                    return_value=([audio_path], tmpdir),
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    autospec=True,
                ) as mock_extract,
            ):
                ssl_extract_cli.main(argv)
            mock_extract.assert_called_once()
            call_kwargs = mock_extract.call_args.kwargs
            self.assertEqual(mock_extract.call_args.args[0], audio_path)
            self.assertEqual(
                mock_extract.call_args.args[1],
                ssl_features.mert_npy_path(audio_path, "", tmpdir),
            )
            self.assertEqual(call_kwargs["device"], "cpu")
            self.assertIsNotNone(call_kwargs["model"])
            self.assertIsNotNone(call_kwargs["processor"])

    def test_main_exits_when_no_pairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            argv = [
                f"--data_dir={tmpdir}",
                f"--output_dir={pathlib.Path(tmpdir) / 'out'}",
            ]
            with (
                mock.patch.object(
                    wsl_gpu,
                    "maybe_dispatch_for_mert_extract",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(sys, "argv", argv),
                self.assertRaises(SystemExit),
            ):
                ssl_extract_cli.main(argv)

    def test_main_skip_existing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            out_dir = pathlib.Path(tmpdir) / "mert"
            pathlib.Path(data_dir).mkdir(parents=True, exist_ok=True)
            audio_path = pathlib.Path(data_dir) / "song.mp3"
            chart_path = pathlib.Path(data_dir) / "song.txt"
            with pathlib.Path(audio_path).open("wb") as audio_file:
                audio_file.write(b"audio")
            with pathlib.Path(chart_path).open("w") as chart_file:
                chart_file.write("TITLE test\nBPM 120\nNOTES\n")
            existing = ssl_features.mert_npy_path(
                audio_path,
                out_dir,
                data_dir,
            )
            pathlib.Path(existing).parent.mkdir(parents=True, exist_ok=True)
            np.save(
                existing, np.zeros((1, constants.MERT_HIDDEN_SIZE), dtype=np.float32)
            )

            argv = [
                f"--data_dir={data_dir}",
                f"--output_dir={out_dir}",
                "--skip_existing",
            ]
            stdout = io.StringIO()
            with (
                mock.patch.object(
                    wsl_gpu,
                    "maybe_dispatch_for_mert_extract",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    autospec=True,
                ) as mock_extract,
                mock.patch.object(sys, "stdout", stdout),
            ):
                ssl_extract_cli.main(argv)
            mock_extract.assert_not_called()
            self.assertIn("Nothing to do", stdout.getvalue())

    def test_main_dispatches_cuda_to_wsl(self):
        argv = [
            "--data_dir=C:\\data",
            "--output_dir=C:\\out",
            "--device=cuda",
        ]
        with (
            mock.patch.object(
                wsl_gpu,
                "bootstrap_gpu_script",
                side_effect=SystemExit(0),
                autospec=True,
            ) as mock_bootstrap,
            self.assertRaises(SystemExit) as ctx,
        ):
            ssl_extract_cli.main(argv)
        self.assertEqual(ctx.exception.code, 0)
        mock_bootstrap.assert_called_once()
        bootstrap_argv = mock_bootstrap.call_args[0][1]
        self.assertTrue(bootstrap_argv[0].endswith("extract_mert_features.py"))
        self.assertIn("--device=cuda", bootstrap_argv[1:])
        self.assertEqual(mock_bootstrap.call_args.kwargs.get("dispatch"), "mert")

    def test_main_align_endpoint_flag_opt_in(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            out_dir = pathlib.Path(tmpdir) / "mert"
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "song.mp3").write_bytes(b"audio")
            (data_dir / "song.txt").write_text("TITLE test\nBPM 120\nNOTES\n")

            argv = [
                f"--data_dir={data_dir}",
                f"--output_dir={out_dir}",
                "--align_endpoint",
            ]
            with (
                mock.patch.object(
                    wsl_gpu,
                    "maybe_dispatch_for_mert_extract",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    return_value=str(out_dir / "song.mert.npy"),
                    autospec=True,
                ) as mock_extract,
            ):
                ssl_extract_cli.main(argv)
            mock_extract.assert_called_once()
            self.assertTrue(mock_extract.call_args.kwargs.get("align_endpoint"))

    def test_main_missing_source_output_and_empty_layers_exit(self):
        with (
            mock.patch.object(
                wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
            ),
            self.assertRaises(SystemExit),
        ):
            ssl_extract_cli.main(["--output_dir=/tmp/out"])

        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            data_dir.mkdir()
            (data_dir / "song.mp3").write_bytes(b"audio")
            (data_dir / "song.txt").write_text("TITLE test\nBPM 120\nNOTES\n")
            with (
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                self.assertRaises(SystemExit),
            ):
                ssl_extract_cli.main([f"--data_dir={data_dir}"])
            with (
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                self.assertRaises(SystemExit),
            ):
                ssl_extract_cli.main(
                    [f"--data_dir={data_dir}", "--beside_audio", "--layers= , ,"]
                )

    def test_main_exclude_bundles_split_model_suffix_and_layers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir) / "root"
            out_dir = pathlib.Path(tmpdir) / "out"
            keep_song = root / "keep_bundle" / "a.ogg"
            skip_song = root / "skip_bundle" / "b.ogg"
            outside_song = pathlib.Path(tmpdir) / "outside" / "c.ogg"
            for song in (keep_song, skip_song, outside_song):
                song.parent.mkdir(parents=True, exist_ok=True)
                song.write_bytes(b"audio")

            argv = [
                f"--training_index_path={tmpdir}/training_index.json",
                "--split=train",
                "--exclude_bundles=skip_bundle",
                f"--output_dir={out_dir}",
                "--model_name=custom/mert",
                "--layers=2,6",
                "--stack_layers",
                "--suffix=.custom.npy",
            ]
            with (
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                mock.patch.object(
                    pairing,
                    "list_unique_audio_paths",
                    return_value=(
                        [str(keep_song), str(skip_song), str(outside_song)],
                        str(root),
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    side_effect=lambda _a, out, **_kw: out,
                    autospec=True,
                ) as mock_extract,
            ):
                self.assertEqual(ssl_extract_cli.main(argv), 0)
            self.assertEqual(mock_extract.call_count, 2)
            self.assertEqual(mock_extract.call_args_list[0].kwargs["layers"], (2, 6))
            self.assertTrue(mock_extract.call_args_list[0].kwargs["stack_layers"])
            self.assertEqual(
                mock_extract.call_args_list[0].kwargs["model_name"], "custom/mert"
            )
            self.assertTrue(
                str(mock_extract.call_args_list[0].args[1]).endswith(".custom.npy")
            )

    def test_main_mert_layers_default_suffix_and_quiet_hf_logs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            out_dir = pathlib.Path(tmpdir) / "out"
            data_dir.mkdir()
            (data_dir / "song.mp3").write_bytes(b"audio")
            (data_dir / "song.txt").write_text("TITLE test\nBPM 120\nNOTES\n")

            seen_hf = []
            fake_hf_logging = types.SimpleNamespace(
                set_verbosity_error=lambda: seen_hf.append(True)
            )
            fake_tf_utils = types.ModuleType("transformers.utils")
            fake_tf_utils.logging = fake_hf_logging  # type: ignore[attr-defined]
            fake_tf = types.ModuleType("transformers")
            fake_tf.utils = fake_tf_utils  # type: ignore[attr-defined]

            @contextlib.contextmanager
            def _override_modules(mapping: dict[str, types.ModuleType | None]):
                sentinel = object()
                saved = {k: sys.modules.get(k, sentinel) for k in mapping}
                for k, v in mapping.items():
                    sys.modules[k] = v  # type: ignore[assignment]
                try:
                    yield
                finally:
                    for k, prev in saved.items():
                        if prev is sentinel:
                            sys.modules.pop(k, None)
                        else:
                            sys.modules[k] = prev  # type: ignore[assignment]

            argv = [
                f"--data_dir={data_dir}",
                f"--output_dir={out_dir}",
                "--layers=1,3",
            ]
            with (
                _override_modules(
                    {"transformers": fake_tf, "transformers.utils": fake_tf_utils}
                ),
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    side_effect=lambda _a, out, **_kw: out,
                    autospec=True,
                ) as mock_extract,
            ):
                self.assertEqual(ssl_extract_cli.main(argv), 0)
            self.assertEqual(seen_hf, [True])
            self.assertTrue(
                str(mock_extract.call_args.args[1]).endswith(".mert_l1_3.npy")
            )

            # Missing transformers is tolerated quietly.
            with (
                _override_modules({"transformers": None, "transformers.utils": None}),
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    side_effect=lambda _a, out, **_kw: out,
                    autospec=True,
                ),
            ):
                self.assertEqual(ssl_extract_cli.main([*argv, "--stack_layers"]), 0)

    def test_main_logs_sizes_durations_and_cross_drive_display_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            out_dir = pathlib.Path(tmpdir) / "out"
            data_dir.mkdir()
            out_dir.mkdir()
            outputs: list[str] = []
            for idx, size in enumerate((16, 2048, 1024 * 1024 + 8)):
                (data_dir / f"s{idx}.mp3").write_bytes(b"a")
                (data_dir / f"s{idx}.txt").write_text("TITLE t\nBPM 120\nNOTES\n")
                saved = data_dir / f"s{idx}.mert.npy"
                saved.write_bytes(b"x" * size)
                outputs.append(str(saved))

            # Timings: batch_start, load_start, load_end, 3*(start,end), batch_end.
            clock = iter([0.0, 0.0, 0.5, 0.0, 65.0, 0.0, 3665.0, 0.0, 1.0, 10.0])
            stdout = io.StringIO()
            with (
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                mock.patch.object(
                    os.path,
                    "relpath",
                    side_effect=ValueError("cross-drive"),
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_extract_cli.time,
                    "perf_counter",
                    side_effect=lambda: next(clock),
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    side_effect=outputs,
                    autospec=True,
                ),
                mock.patch.object(sys, "stdout", stdout),
            ):
                self.assertEqual(
                    ssl_extract_cli.main([f"--data_dir={data_dir}", "--beside_audio"]),
                    0,
                )
            text = stdout.getvalue()
            self.assertIn("16 B", text)
            self.assertIn("2.0 KiB", text)
            self.assertIn("1.0 MiB", text)
            self.assertIn("1m 5s", text)
            self.assertIn("1h 1m 5s", text)

    def test_main_cuda_guard_and_omar_muq_backbones(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            out_dir = pathlib.Path(tmpdir) / "out"
            data_dir.mkdir()
            (data_dir / "song.mp3").write_bytes(b"audio")
            (data_dir / "song.txt").write_text("TITLE test\nBPM 120\nNOTES\n")

            with (
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                mock.patch.object(
                    wsl_gpu, "assert_wsl_gpu_free_for_training", autospec=True
                ) as mock_assert_free,
                mock.patch.object(
                    wsl_gpu, "guard_gpu_device_job", autospec=True
                ) as mock_guard,
                mock.patch.object(
                    ssl_features,
                    "load_omar_rq_model",
                    return_value=types.SimpleNamespace(),
                    autospec=True,
                ) as mock_omar_load,
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_omar_rq_features",
                    side_effect=lambda _a, out, **_kw: out,
                    autospec=True,
                ) as mock_omar_extract,
            ):
                self.assertEqual(
                    ssl_extract_cli.main(
                        [
                            f"--data_dir={data_dir}",
                            f"--output_dir={out_dir}",
                            "--backbone=omar_rq",
                            "--device=cuda",
                        ]
                    ),
                    0,
                )
            mock_assert_free.assert_called_once()
            mock_guard.assert_called_once()
            mock_omar_load.assert_called_once()
            mock_omar_extract.assert_called_once()
            self.assertTrue(
                str(mock_omar_extract.call_args.args[1]).endswith(".omar_rq.npy")
            )

            with (
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                mock.patch.object(
                    ssl_features,
                    "load_muq_model",
                    return_value=types.SimpleNamespace(),
                    autospec=True,
                ) as mock_muq_load,
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_muq_features",
                    side_effect=lambda _a, out, **_kw: out,
                    autospec=True,
                ) as mock_muq_extract,
            ):
                self.assertEqual(
                    ssl_extract_cli.main(
                        [
                            f"--data_dir={data_dir}",
                            f"--output_dir={out_dir}",
                            "--backbone=muq",
                        ]
                    ),
                    0,
                )
            mock_muq_load.assert_called_once()
            mock_muq_extract.assert_called_once()
            self.assertTrue(
                str(mock_muq_extract.call_args.args[1]).endswith(".muq.npy")
            )

    def test_main_reports_skipped_and_more_than_five_failures(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir) / "data"
            out_dir = pathlib.Path(tmpdir) / "out"
            data_dir.mkdir()
            out_dir.mkdir()
            (data_dir / "s0.mp3").write_bytes(b"a")
            (data_dir / "s0.txt").write_text("TITLE t\nBPM 120\nNOTES\n")
            (out_dir / "s0.mert.npy").write_bytes(b"cached")
            for idx in range(1, 7):
                (data_dir / f"s{idx}.mp3").write_bytes(b"a")
                (data_dir / f"s{idx}.txt").write_text("TITLE t\nBPM 120\nNOTES\n")

            stdout = io.StringIO()
            with (
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    side_effect=RuntimeError("boom"),
                    autospec=True,
                ),
                mock.patch.object(sys, "stdout", stdout),
                self.assertRaises(SystemExit) as ctx,
            ):
                ssl_extract_cli.main(
                    [
                        f"--data_dir={data_dir}",
                        f"--output_dir={out_dir}",
                        "--skip_existing",
                    ]
                )
            self.assertEqual(ctx.exception.code, 1)
            text = stdout.getvalue()
            self.assertIn("skipped:   1", text)
            self.assertIn("failed:    6", text)
            self.assertIn("... and 1 more", text)

            # Five or fewer failures omit the truncation line.
            few_dir = pathlib.Path(tmpdir) / "few"
            few_dir.mkdir()
            (few_dir / "s0.mp3").write_bytes(b"a")
            (few_dir / "s0.txt").write_text("TITLE t\nBPM 120\nNOTES\n")
            stdout_few = io.StringIO()
            with (
                mock.patch.object(
                    wsl_gpu, "bootstrap_gpu_script", return_value=False, autospec=True
                ),
                mock.patch.object(
                    ssl_features,
                    "load_mert_model",
                    return_value=_MERT_LOAD_RETURN,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_and_save_mert_features",
                    side_effect=RuntimeError("boom"),
                    autospec=True,
                ),
                mock.patch.object(sys, "stdout", stdout_few),
                self.assertRaises(SystemExit) as ctx_few,
            ):
                ssl_extract_cli.main([f"--data_dir={few_dir}", "--beside_audio"])
            self.assertEqual(ctx_few.exception.code, 1)
            self.assertIn("failed:    1", stdout_few.getvalue())
            self.assertNotIn("... and", stdout_few.getvalue())
