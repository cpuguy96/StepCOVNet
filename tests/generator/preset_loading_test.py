from __future__ import annotations

import argparse
import json
import pathlib
import queue
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from stepcovnet import generator
from stepcovnet.desktop import ui_runner
from stepcovnet.generator import arrow_models, preset_loading, presets
from stepcovnet.generator import cli as gen_cli
from stepcovnet.stage1 import inference as stage1_inference


def _write_dummy_ckpt(
    directory: pathlib.Path, name: str, payload: bytes
) -> pathlib.Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _make_sample_preset(
    base_dir: pathlib.Path,
    *,
    multi_stage1: bool = True,
    multi_stage2: bool = True,
    with_meta_stacker: bool = True,
    with_hashes: bool = True,
) -> presets.GenerationPreset:
    s1_a = _write_dummy_ckpt(base_dir, "s1_a.pt", b"stage1-a")
    s1_models = [
        presets.ModelSpec(
            path=str(s1_a.relative_to(base_dir)),
            weight=0.6 if multi_stage1 else 1.0,
            hold_weight=0.2 if multi_stage1 else None,
            sha256=preset_loading.compute_file_sha256(s1_a) if with_hashes else "",
        )
    ]
    if multi_stage1:
        s1_b = _write_dummy_ckpt(base_dir, "s1_b.pt", b"stage1-b")
        s1_models.append(
            presets.ModelSpec(
                path=str(s1_b.relative_to(base_dir)),
                weight=0.4,
                hold_weight=0.8,
                sha256=preset_loading.compute_file_sha256(s1_b) if with_hashes else "",
            )
        )

    s2_a = _write_dummy_ckpt(base_dir, "s2_a.pt", b"stage2-a")
    s2_models = [
        presets.ModelSpec(
            path=str(s2_a.relative_to(base_dir)),
            weight=0.7 if multi_stage2 else 1.0,
            sha256=preset_loading.compute_file_sha256(s2_a) if with_hashes else "",
        )
    ]
    ms_path: str | None = None
    ms_sha = ""
    if multi_stage2:
        s2_b = _write_dummy_ckpt(base_dir, "s2_b.pt", b"stage2-b")
        s2_models.append(
            presets.ModelSpec(
                path=str(s2_b.relative_to(base_dir)),
                weight=0.3,
                sha256=preset_loading.compute_file_sha256(s2_b) if with_hashes else "",
            )
        )
        if with_meta_stacker:
            ms_file = _write_dummy_ckpt(base_dir, "meta.pt", b"meta-stacker")
            ms_path = str(ms_file.relative_to(base_dir))
            ms_sha = preset_loading.compute_file_sha256(ms_file) if with_hashes else ""

    return presets.GenerationPreset(
        schema_version=presets.SCHEMA_VERSION,
        name="sample",
        version="2026.12.12-test",
        description="Test preset bundle",
        stage1=presets.Stage1Spec(
            models=tuple(s1_models),
            threshold=0.48,
            s1_quiet_rel_db=-18.0,
            s1_quiet_window_sec=0.25,
            extra_kwargs={"beat_tracker": "auto", "snap_beats": True},
        ),
        stage2=presets.Stage2Spec(
            models=tuple(s2_models),
            blend_mode="probs",
            meta_stacker_path=ms_path,
            meta_stacker_sha256=ms_sha,
            decoding={
                "selection_note_kind_temperature": 0.3,
                "selection_crossover_penalty": 0.25,
                "selection_crossover_deadband": 0.0,
                "selection_rate_control_bands": "cp0_hihold2",
                "selection_s1_hold_prior_per_diff": True,
                "selection_roll_threshold": 0.45,
            },
        ),
    )


class PresetLoadingTest(unittest.TestCase):
    def test_verify_hashes_and_availability_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdir = root / "configs" / "generation"
            preset = _make_sample_preset(root, with_hashes=True)
            presets.save_preset(preset, pdir / "sample.json")

            self.assertTrue(
                preset_loading.preset_checkpoints_available(
                    "sample", presets_dir=pdir, base_dir=root
                )
            )
            self.assertIn(
                "2m S1 + 2m+meta S2", preset_loading.format_preset_summary(preset)
            )
            preset_loading.verify_preset_hashes(preset, base_dir=root)

            (root / "s2_a.pt").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                preset_loading.verify_preset_hashes(preset, base_dir=root)

            # Verify kind_planner_sha256 check in verify_preset_hashes (pass + mismatch).
            kp_file = _write_dummy_ckpt(root, "kp.pt", b"kind-planner")
            kp_sha = preset_loading.compute_file_sha256(kp_file)
            s1_ok = _write_dummy_ckpt(root, "ok_s1.pt", b"ok-s1")
            s2_ok = _write_dummy_ckpt(root, "ok_s2.pt", b"ok-s2")
            kp_preset = presets.GenerationPreset(
                schema_version=presets.SCHEMA_VERSION,
                name="kp_test",
                version="v1",
                description="d",
                stage1=presets.Stage1Spec(
                    models=(
                        presets.ModelSpec(
                            path="ok_s1.pt",
                            sha256=preset_loading.compute_file_sha256(s1_ok),
                        ),
                    ),
                ),
                stage2=presets.Stage2Spec(
                    models=(
                        presets.ModelSpec(
                            path="ok_s2.pt",
                            sha256=preset_loading.compute_file_sha256(s2_ok),
                        ),
                    ),
                    kind_planner_sha256=kp_sha,
                    decoding={"selection_kind_planner_path": "kp.pt"},
                ),
            )
            preset_loading.verify_preset_hashes(kp_preset, base_dir=root)
            gen_stub = mock.Mock(
                spec=["load_arrow_model_auto", "load_arrow_models_auto"]
            )
            preset_loading.load_preset_stage2_model(
                kp_preset,
                device="cpu",
                generator_mod=gen_stub,
                base_dir=root,
                verify_sha256=True,
            )
            kp_ens_preset = presets.GenerationPreset(
                schema_version=presets.SCHEMA_VERSION,
                name="kp_ens",
                version="v1",
                description="d",
                stage1=kp_preset.stage1,
                stage2=presets.Stage2Spec(
                    models=(
                        presets.ModelSpec(
                            path="ok_s2.pt",
                            sha256=preset_loading.compute_file_sha256(s2_ok),
                        ),
                        presets.ModelSpec(
                            path="ok_s2.pt",
                            sha256=preset_loading.compute_file_sha256(s2_ok),
                        ),
                    ),
                    kind_planner_sha256=kp_sha,
                    decoding={"selection_kind_planner_path": "kp.pt"},
                ),
            )
            preset_loading.load_preset_stage2_model(
                kp_ens_preset,
                device="cpu",
                generator_mod=gen_stub,
                base_dir=root,
                verify_sha256=True,
            )
            kp_file.write_bytes(b"tampered-kp")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                preset_loading.verify_preset_hashes(kp_preset, base_dir=root)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                preset_loading.load_preset_stage2_model(
                    kp_preset,
                    device="cpu",
                    generator_mod=gen_stub,
                    base_dir=root,
                    verify_sha256=True,
                )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                preset_loading.load_preset_stage2_model(
                    kp_ens_preset,
                    device="cpu",
                    generator_mod=gen_stub,
                    base_dir=root,
                    verify_sha256=True,
                )

            bad_file = pdir / "missing.json"
            bad_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "stage1": {"models": [{"path": "no_such_s1.pt"}]},
                        "stage2": {"models": [{"path": "no_such_s2.pt"}]},
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(
                preset_loading.preset_checkpoints_available(bad_file, base_dir=root)
            )

    def test_load_preset_models_dispatches_single_and_ensemble(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            solo = _make_sample_preset(
                root, multi_stage1=False, multi_stage2=False, with_meta_stacker=False
            )
            bt_mod = SimpleNamespace(
                load_onset_model_auto=mock.create_autospec(
                    stage1_inference.load_onset_model_auto, return_value="s1_solo"
                ),
                load_onset_models_auto=mock.create_autospec(
                    stage1_inference.load_onset_models_auto, return_value="s1_ens"
                ),
            )
            gen_mod = SimpleNamespace(
                load_arrow_model_auto=mock.create_autospec(
                    generator.load_arrow_model_auto, return_value="s2_solo"
                ),
                load_arrow_models_auto=mock.create_autospec(
                    generator.load_arrow_models_auto, return_value="s2_ens"
                ),
            )
            self.assertEqual(
                preset_loading.load_preset_stage1_model(
                    solo,
                    device="cpu",
                    beat_tracking_mod=bt_mod,
                    base_dir=root,
                    verify_sha256=True,
                ),
                "s1_solo",
            )
            self.assertEqual(
                preset_loading.load_preset_stage2_model(
                    solo,
                    device="cpu",
                    generator_mod=gen_mod,
                    base_dir=root,
                    verify_sha256=True,
                ),
                "s2_solo",
            )
            bt_mod.load_onset_model_auto.assert_called_once()
            gen_mod.load_arrow_model_auto.assert_called_once()

            ens = _make_sample_preset(root, multi_stage1=True, multi_stage2=True)
            self.assertEqual(
                preset_loading.load_preset_stage1_model(
                    ens,
                    device="cpu",
                    beat_tracking_mod=bt_mod,
                    base_dir=root,
                    verify_sha256=True,
                ),
                "s1_ens",
            )
            self.assertEqual(
                preset_loading.load_preset_stage2_model(
                    ens,
                    device="cpu",
                    generator_mod=gen_mod,
                    base_dir=root,
                    verify_sha256=True,
                ),
                "s2_ens",
            )
            bt_mod.load_onset_models_auto.assert_called_once()
            self.assertEqual(
                bt_mod.load_onset_models_auto.call_args.kwargs["hold_weights"],
                [0.2, 0.8],
            )
            gen_mod.load_arrow_models_auto.assert_called_once()
            self.assertTrue(
                gen_mod.load_arrow_models_auto.call_args.kwargs[
                    "meta_stacker_path"
                ].endswith("meta.pt")
            )

    def test_apply_preset_to_cli_args_respects_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            preset = _make_sample_preset(root)
            argv = [
                "--audio_path",
                "song.ogg",
                "--output_file",
                "out.sm",
                "--selection_crossover_penalty",
                "0.75",
                "--onset_model_path",
                "custom_s1.pt",
            ]
            args = gen_cli.PARSER.parse_args(argv)
            preset_loading.apply_preset_to_cli_args(
                args, preset, parser=gen_cli.PARSER, argv=argv, base_dir=root
            )
            self.assertEqual(args.selection_crossover_penalty, 0.75)
            self.assertEqual(args.onset_model_path, "custom_s1.pt")
            self.assertIsNone(args.onset_model_paths)
            self.assertEqual(len(args.arrow_model_paths), 2)
            self.assertTrue(args.arrow_meta_stacker_path.endswith("meta.pt"))
            self.assertAlmostEqual(args.selection_note_kind_temperature, 0.3)
            self.assertAlmostEqual(args.selection_roll_threshold, 0.45)
            self.assertEqual(args.selection_rate_control_bands, "cp0_hihold2")
            self.assertEqual(args.s1_quiet_rel_db, -18.0)

    def test_cli_list_presets_and_preset_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            preset = _make_sample_preset(root)
            manifest = presets.save_preset(preset, root / "sample.json")
            out_sm = root / "out.sm"

            fake_output = mock.create_autospec(generator.OutputData, instance=True)
            fake_output.generate_sm_output.return_value = "#TITLE:Test;\n"
            with (
                mock.patch.object(
                    presets, "repo_root", return_value=root, autospec=True
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_onset_models_auto",
                    return_value="s1_m",
                    autospec=True,
                ) as m_s1,
                mock.patch.object(
                    generator,
                    "load_arrow_models_auto",
                    return_value="s2_m",
                    autospec=True,
                ) as m_s2,
                mock.patch.object(
                    generator,
                    "generate_output_data",
                    return_value=fake_output,
                    autospec=True,
                ) as m_gen,
            ):
                rc = gen_cli.main(
                    [
                        "--preset",
                        str(manifest),
                        "--verify_preset_hashes",
                        "--audio_path",
                        str(root / "song.ogg"),
                        "--output_file",
                        str(out_sm),
                        "--selection_roll_threshold",
                        "0.8",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_sm.is_file())
            m_s1.assert_called_once()
            m_s2.assert_called_once()
            self.assertAlmostEqual(
                m_gen.call_args.kwargs["selection_crossover_penalty"], 0.25
            )
            self.assertAlmostEqual(
                m_gen.call_args.kwargs["selection_roll_threshold"], 0.8
            )

        self.assertEqual(gen_cli.main(["--list_presets"]), 0)

    def test_ui_runner_loads_preset_ensemble_and_decoding_kwargs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            preset = _make_sample_preset(root)
            manifest = presets.save_preset(preset, root / "sample.json")
            out_sm = root / "ui_out.sm"
            rq: queue.Queue = queue.Queue()

            fake_out = mock.create_autospec(generator.OutputData, instance=True)
            fake_out.generate_sm_output.return_value = "#TITLE:UI;\n"
            bt_mod = SimpleNamespace(
                load_onset_model_auto=mock.create_autospec(
                    stage1_inference.load_onset_model_auto, return_value="s1_solo"
                ),
                load_onset_models_auto=mock.create_autospec(
                    stage1_inference.load_onset_models_auto, return_value="s1_ens"
                ),
            )
            gen_mod = SimpleNamespace(
                load_arrow_model_auto=mock.create_autospec(
                    generator.load_arrow_model_auto, return_value="s2_solo"
                ),
                load_arrow_models_auto=mock.create_autospec(
                    generator.load_arrow_models_auto, return_value="s2_ens"
                ),
                generate_output_data=mock.create_autospec(
                    generator.generate_output_data, return_value=fake_out
                ),
            )
            with mock.patch.object(
                presets, "repo_root", return_value=root, autospec=True
            ):
                ui_runner.run_generation(
                    audio_path=str(root / "song.ogg"),
                    song_title="UI",
                    bpm=None,
                    onset_model_path=None,
                    arrow_model_path=None,
                    output_path=str(out_sm),
                    use_post_processing=False,
                    result_queue=rq,
                    preset=str(manifest),
                    verify_preset_hashes=True,
                    beat_tracking_mod=bt_mod,
                    generator_mod=gen_mod,
                )
            src, ok, val = rq.get_nowait()
            self.assertEqual((src, ok), ("generation", True))
            self.assertEqual(val, str(out_sm))
            bt_mod.load_onset_models_auto.assert_called_once()
            gen_mod.load_arrow_models_auto.assert_called_once()
            gen_kw = gen_mod.generate_output_data.call_args.kwargs
            self.assertAlmostEqual(gen_kw["selection_crossover_penalty"], 0.25)
            self.assertEqual(gen_kw["selection_rate_control_bands"], "cp0_hihold2")
            self.assertEqual(gen_kw["s1_quiet_rel_db"], -18.0)

    def test_apply_preset_with_jump_weights_clears_when_onset_overridden(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            preset = _make_sample_preset(root, with_hashes=False)
            s1_with_jumps = tuple(
                presets.ModelSpec(
                    path=m.path,
                    weight=m.weight,
                    hold_weight=m.hold_weight,
                    jump_weight=0.5,
                )
                for m in preset.stage1.models
            )
            preset_jw = presets.GenerationPreset(
                schema_version=preset.schema_version,
                name=preset.name,
                version=preset.version,
                description=preset.description,
                stage1=presets.Stage1Spec(
                    models=s1_with_jumps,
                    threshold=preset.stage1.threshold,
                    s1_quiet_rel_db=preset.stage1.s1_quiet_rel_db,
                    s1_quiet_window_sec=preset.stage1.s1_quiet_window_sec,
                    extra_kwargs=preset.stage1.extra_kwargs,
                ),
                stage2=preset.stage2,
            )
            argv = [
                "--audio_path",
                "song.ogg",
                "--output_file",
                "out.sm",
                "--onset_model_path",
                "custom_s1.pt",
            ]
            args = gen_cli.PARSER.parse_args(argv)
            preset_loading.apply_preset_to_cli_args(
                args, preset_jw, parser=gen_cli.PARSER, argv=argv, base_dir=root
            )
            self.assertEqual(args.onset_model_path, "custom_s1.pt")
            self.assertIsNone(args.onset_model_paths)
            self.assertIsNone(args.onset_jump_weights)

    def test_preset_loading_single_model_empty_sha_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            p_a = root / "a.pt"
            p_b = root / "b.pt"
            p_a.write_bytes(b"aa")
            p_b.write_bytes(b"bb")
            # verify_file_sha256 with empty expected is a no-op (44).
            preset_loading.verify_file_sha256(p_a, "   ")
            # Single-model S1 + S2 without hold/jump weights, plus e2e-only key.
            e2e_key = next(iter(presets.E2E_ONLY_STAGE1_EXTRA_KEYS))
            single = presets.GenerationPreset(
                schema_version=1,
                name="single",
                version="v1",
                description="d",
                stage1=presets.Stage1Spec(
                    models=(presets.ModelSpec(path="a.pt", weight=1.0),),
                    threshold=0.5,
                    s1_quiet_rel_db=None,
                    s1_quiet_window_sec=0.25,
                    extra_kwargs={e2e_key: 0.1},
                ),
                stage2=presets.Stage2Spec(
                    models=(presets.ModelSpec(path="b.pt", weight=1.0),),
                    blend_mode="probs",
                    meta_stacker_path=None,
                    meta_stacker_sha256="",
                    decoding={},
                ),
            )
            defaults = preset_loading.preset_cli_defaults(single, base_dir=root)
            self.assertEqual(defaults["onset_model_path"], str(p_a.resolve()))
            self.assertEqual(defaults["arrow_model_path"], str(p_b.resolve()))
            preset_loading.verify_preset_hashes(single, base_dir=root)
            self.assertNotIn(e2e_key, preset_loading.preset_generate_kwargs(single))

            # Multi-model S1 with no hold_weight/jump_weight -> None (142, 149).
            multi_plain = presets.GenerationPreset(
                schema_version=1,
                name="multi",
                version="v1",
                description="d",
                stage1=presets.Stage1Spec(
                    models=(
                        presets.ModelSpec(path="a.pt", weight=1.0),
                        presets.ModelSpec(path="b.pt", weight=1.0),
                    ),
                    threshold=0.5,
                    s1_quiet_rel_db=None,
                    s1_quiet_window_sec=0.25,
                    extra_kwargs={},
                ),
                stage2=single.stage2,
            )
            mp_def = preset_loading.preset_cli_defaults(multi_plain, base_dir=root)
            self.assertIsNone(mp_def["onset_hold_weights"])
            self.assertIsNone(mp_def["onset_jump_weights"])

            # Empty argv and s2_overridden + e2e-only key in apply_preset_to_cli_args.
            args = gen_cli.PARSER.parse_args(
                ["--audio_path", "s.ogg", "--output_file", "o.sm"]
            )
            preset_loading.apply_preset_to_cli_args(
                args, single, parser=gen_cli.PARSER, argv=None, base_dir=root
            )
            argv_s2 = [
                "--audio_path",
                "s.ogg",
                "--output_file",
                "o.sm",
                "--arrow_model_path=custom_s2.pt",
            ]
            args2 = gen_cli.PARSER.parse_args(argv_s2)
            preset_loading.apply_preset_to_cli_args(
                args2, single, parser=gen_cli.PARSER, argv=argv_s2, base_dir=root
            )
            self.assertEqual(args2.arrow_model_path, "custom_s2.pt")

            # Parser containing an E2E_ONLY_STAGE1_EXTRA_KEYS dest exercises line 353.
            custom_parser = argparse.ArgumentParser()
            custom_parser.add_argument(f"--{e2e_key}", type=float, default=0.0)
            c_args = custom_parser.parse_args([])
            preset_loading.apply_preset_to_cli_args(
                c_args, single, parser=custom_parser, argv=[], base_dir=root
            )
            self.assertEqual(getattr(c_args, e2e_key), 0.1)

            # preset_checkpoints_available without meta_stacker_path (73->79).
            p_file = root / "single.json"
            presets.save_preset(single, p_file)
            self.assertTrue(
                preset_loading.preset_checkpoints_available(p_file, base_dir=root)
            )
            # load_preset_stage1_model / stage2_model with verify_sha256=False (222, 277, 287).
            bt_stub = mock.Mock(
                spec=["load_onset_model_auto", "load_onset_models_auto"]
            )
            gen_stub = mock.Mock(
                spec=["load_arrow_model_auto", "load_arrow_models_auto"]
            )
            preset_loading.load_preset_stage1_model(
                single, device="cpu", beat_tracking_mod=bt_stub, base_dir=root
            )
            preset_loading.load_preset_stage2_model(
                single, device="cpu", generator_mod=gen_stub, base_dir=root
            )
            # Default generator_mod=None lazily imports stepcovnet.generator.arrow_models.
            with mock.patch.object(
                arrow_models,
                "load_arrow_model_auto",
                return_value="lazy_arrow_model",
                autospec=True,
            ) as mock_lazy_arrow:
                self.assertEqual(
                    preset_loading.load_preset_stage2_model(
                        single, device="cpu", base_dir=root
                    ),
                    "lazy_arrow_model",
                )
            mock_lazy_arrow.assert_called_once()
            # Multi-model S2 with meta_stacker_path and verify_sha256=False.
            multi_s2 = presets.GenerationPreset(
                schema_version=1,
                name="ms2",
                version="v1",
                description="d",
                stage1=single.stage1,
                stage2=presets.Stage2Spec(
                    models=(
                        presets.ModelSpec(path="a.pt", weight=1.0),
                        presets.ModelSpec(path="b.pt", weight=1.0),
                    ),
                    blend_mode="probs",
                    meta_stacker_path="a.pt",
                    meta_stacker_sha256="",
                    decoding={},
                ),
            )
            preset_loading.load_preset_stage2_model(
                multi_s2,
                device="cpu",
                generator_mod=gen_stub,
                base_dir=root,
                verify_sha256=False,
            )
            bt_stub.load_onset_model_auto.assert_called_once()
            gen_stub.load_arrow_models_auto.assert_called_once()
            # Multi-model S2 without meta_stacker_path (283->290).
            multi_no_ms = presets.GenerationPreset(
                schema_version=1,
                name="ms2noms",
                version="v1",
                description="d",
                stage1=single.stage1,
                stage2=presets.Stage2Spec(
                    models=(
                        presets.ModelSpec(path="a.pt", weight=1.0),
                        presets.ModelSpec(path="b.pt", weight=1.0),
                    ),
                    blend_mode="probs",
                    meta_stacker_path=None,
                    meta_stacker_sha256="",
                    decoding={},
                ),
            )
            preset_loading.load_preset_stage2_model(
                multi_no_ms,
                device="cpu",
                generator_mod=gen_stub,
                base_dir=root,
                verify_sha256=False,
            )
            # Unknown CLI flag token ignored (323->319).
            args3 = gen_cli.PARSER.parse_args(
                ["--audio_path", "s.ogg", "--output_file", "o.sm"]
            )
            preset_loading.apply_preset_to_cli_args(
                args3,
                single,
                parser=gen_cli.PARSER,
                argv=["--unknown-flag"],
                base_dir=root,
            )
