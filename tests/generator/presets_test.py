from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import pytest

from stepcovnet.generator import cli, preset_loading, presets


def _make_sample_preset() -> presets.GenerationPreset:
    return presets.GenerationPreset(
        schema_version=presets.SCHEMA_VERSION,
        name="sample",
        version="2026.12.12-test",
        description="Test preset bundle",
        stage1=presets.Stage1Spec(
            models=(
                presets.ModelSpec(path="s1_a.pt", weight=0.6, hold_weight=0.2),
                presets.ModelSpec(path="s1_b.pt", weight=0.4, hold_weight=0.8),
            ),
            threshold=0.48,
            s1_quiet_rel_db=-18.0,
            s1_quiet_window_sec=0.25,
            extra_kwargs={"beat_tracker": "auto", "snap_beats": True},
        ),
        stage2=presets.Stage2Spec(
            models=(
                presets.ModelSpec(path="s2_a.pt", weight=0.7),
                presets.ModelSpec(path="s2_b.pt", weight=0.3),
            ),
            blend_mode="probs",
            meta_stacker_path="meta.pt",
            decoding={
                "selection_note_kind_temperature": 0.3,
                "selection_crossover_penalty": 0.25,
                "selection_crossover_deadband": 0.0,
                "selection_rate_control_bands": "cp0_hihold2",
                "selection_stream_jump_damping": 0.5,
                "selection_s1_hold_prior_per_diff": True,
                "selection_roll_threshold": 0.45,
            },
        ),
    )


class PresetsManifestTest(unittest.TestCase):
    def test_tracked_repo_presets_load_and_validate(self):
        names = presets.list_presets()
        self.assertIn("champion", names)
        self.assertIn("fast", names)
        self.assertEqual(presets.get_default_preset_name(), "champion")

        champ = presets.load_preset("default")
        self.assertEqual(champ.name, "champion")
        self.assertEqual(len(champ.stage1.models), 8)
        self.assertEqual(len(champ.stage2.models), 8)
        self.assertIsNotNone(champ.stage2.meta_stacker_path)
        self.assertEqual(
            float(champ.stage2.decoding["selection_crossover_penalty"]), -0.4
        )
        self.assertGreater(
            sum(float(m.hold_weight or 0.0) for m in champ.stage1.models), 0.0
        )
        self.assertGreaterEqual(
            float(champ.stage2.decoding["selection_s1_hold_prior_alpha"]), 0.0
        )

        fast = presets.load_preset("fast")
        self.assertEqual(len(fast.stage1.models), 1)
        self.assertEqual(len(fast.stage2.models), 1)
        self.assertIsNone(fast.stage2.meta_stacker_path)
        self.assertEqual(champ.version, "2026.12.31-step1-mv2-s2b")
        self.assertEqual(champ.stage2.decoding["selection_best_of_n"], 8)
        self.assertEqual(champ.stage1.threshold, 0.505)
        self.assertEqual(fast.version, "2026.12.30-fast-itgpt-kdmv2")
        self.assertEqual(fast.stage2.decoding.get("selection_best_of_n", 1), 1)
        self.assertEqual(fast.stage1.threshold, 0.5)
        self.assertEqual(
            fast.stage2.models[0].path,
            "models/release/stage2/k4_itgpt_muq_512d12l_cross4_hdur_drum_local_sim_clean_kd_mv2_tpu/best_ema.pt",
        )
        self.assertEqual(
            champ.stage2.kind_planner_sha256,
            "f94f7eb9e480293bda389d9dd8cb8d93a1a16b756412f6952629bf6cc1c72960",
        )
        self.assertEqual(
            fast.stage2.kind_planner_sha256,
            "e29e7890a315ff22d064859c5c901b0e4183e36479e0f303e59594e9a887b6dd",
        )
        for preset in (champ, fast):
            self.assertEqual(preset.stage1.extra_kwargs["s1_gap4_nms_prob_cap"], 0.85)
            self.assertEqual(
                preset.stage2.decoding["selection_rate_control_bands"],
                "cp0_hihold2_s2ajmp",
            )
            self.assertEqual(
                preset.stage2.decoding["selection_kind_planner_jump_logodds_beta"],
                0.25,
            )
            self.assertTrue(preset.stage2.decoding["selection_drum_repeat_guard"])
            self.assertEqual(
                preset.stage2.decoding["selection_drum_repeat_jack_bonus"], 0.6
            )
            self.assertEqual(preset.stage2.decoding["selection_cycle_penalty"], 1.5)
            self.assertEqual(preset.stage2.decoding["selection_fast_jack_penalty"], 0.5)
            self.assertEqual(
                preset.stage2.decoding["selection_stream_jump_damping"], 0.0
            )
            self.assertEqual(
                preset.stage2.decoding["selection_note_kind_temperature"], 0.45
            )
            self.assertEqual(
                preset.stage2.decoding["selection_fast_jack_max_ms"], 140.0
            )
            self.assertEqual(preset.stage2.decoding["selection_trill_penalty"], 1.0)
            self.assertEqual(
                preset.stage2.decoding["selection_kind_planner_pool_mode"], "linear"
            )
            self.assertEqual(
                preset.stage2.decoding["selection_kind_planner_pool_weight"], 0.5
            )
            self.assertTrue(
                preset.stage2.decoding["selection_kind_planner_keep_s1_priors"]
            )
            self.assertEqual(
                preset.stage2.decoding["selection_extreme_twist_penalty"], 3.0
            )
            self.assertEqual(
                preset.stage2.decoding["selection_s1_hold_prior_alpha"], 3.5
            )
        self.assertEqual(fast.stage2.decoding["selection_crossover_penalty"], 0.0)
        self.assertEqual(
            fast.stage2.decoding["selection_kind_planner_logodds_beta"], 0.0
        )
        self.assertEqual(
            champ.stage2.decoding["selection_kind_planner_logodds_beta"], 0.15
        )
        self.assertEqual(champ.stage2.decoding["s1_hold_end_alpha"], 1.0)
        self.assertEqual(fast.stage2.decoding["s1_hold_end_alpha"], 0.5)
        self.assertEqual(champ.stage1.extra_kwargs["s1_intro_preroll_beats"], 24)
        self.assertEqual(champ.stage1.extra_kwargs["s1_intro_threshold"], 0.65)
        self.assertEqual(
            champ.stage2.decoding["selection_fast_jump_overlap_penalty"], 1.5
        )
        self.assertEqual(
            fast.stage2.decoding["selection_fast_jump_overlap_penalty"], 0.0
        )
        self.assertEqual(fast.stage1.extra_kwargs["s1_intro_preroll_beats"], 16)
        self.assertEqual(fast.stage1.extra_kwargs["s1_intro_threshold"], 0.7)

    def test_save_load_roundtrip_and_default_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdir = root / "configs" / "generation"
            preset = _make_sample_preset()
            saved = presets.save_preset(preset, pdir / "sample.json")
            self.assertTrue(saved.is_file())
            presets.set_default_preset("sample", presets_dir=pdir)

            self.assertEqual(presets.list_presets(pdir), ["sample"])
            self.assertEqual(presets.get_default_preset_name(pdir), "sample")
            loaded = presets.load_preset("default", presets_dir=pdir)
            self.assertEqual(loaded.name, "sample")
            self.assertEqual(loaded.version, "2026.12.12-test")
            self.assertEqual(len(loaded.stage1.models), 2)
            self.assertEqual(len(loaded.stage2.models), 2)
            self.assertEqual(loaded.stage2.meta_stacker_path, "meta.pt")

    def test_subslot_offset_scale_extra_kwarg_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = pathlib.Path(tmp)
            preset = _make_sample_preset()
            preset.stage1.extra_kwargs["subslot_offset_scale"] = 0.5
            presets.save_preset(preset, pdir / "sub.json")
            loaded = presets.load_preset("sub", presets_dir=pdir)
            self.assertAlmostEqual(
                float(loaded.stage1.extra_kwargs["subslot_offset_scale"]), 0.5
            )
            preset.stage1.extra_kwargs["subslot_offset_scale"] = -0.1
            presets.save_preset(preset, pdir / "bad_sub.json")
            with self.assertRaisesRegex(ValueError, "subslot_offset_scale"):
                presets.load_preset("bad_sub", presets_dir=pdir)

    def test_validation_rejects_bad_schema_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = pathlib.Path(tmp)
            bad_schema = pdir / "bad_schema.json"
            bad_schema.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "Unsupported preset schema_version"
            ):
                presets.load_preset(bad_schema)

            bad_dec = pdir / "bad_dec.json"
            bad_dec.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "stage1": {"models": [{"path": "a.pt"}]},
                        "stage2": {
                            "models": [{"path": "b.pt"}],
                            "decoding": {"not_a_real_flag": 1},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unknown keys"):
                presets.load_preset(bad_dec)

            bad_ms = pdir / "bad_ms.json"
            bad_ms.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "stage1": {"models": [{"path": "a.pt"}]},
                        "stage2": {
                            "models": [{"path": "b.pt"}],
                            "meta_stacker_path": "m.pt",
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fewer than 2 models"):
                presets.load_preset(bad_ms)

            with self.assertRaises(FileNotFoundError):
                presets.resolve_preset_path("does_not_exist", presets_dir=pdir)

    def test_env_var_and_checkpoint_path_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = pathlib.Path(tmp)
            ckpt = pdir / "sub" / "model.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"ok")
            with mock.patch.dict("os.environ", {presets.PRESETS_ENV_VAR: str(pdir)}):
                self.assertEqual(presets.get_default_presets_dir(), pdir)
            self.assertEqual(
                presets.resolve_checkpoint_path("sub/model.pt", base_dir=pdir),
                ckpt.resolve(),
            )
            with self.assertRaises(FileNotFoundError):
                presets.resolve_checkpoint_path("missing.pt", base_dir=pdir)

    def test_presets_missing_edge_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = pathlib.Path(tmp)
            # default.json with blank preset falls back to DEFAULT_PRESET_NAME (218).
            (pdir / "default.json").write_text('{"preset": "  "}', encoding="utf-8")
            self.assertEqual(
                presets.get_default_preset_name(pdir), presets.DEFAULT_PRESET_NAME
            )
            # Non-existent presets_dir returns [] (236).
            self.assertEqual(presets.list_presets(pdir / "nope"), [])
            # Empty preset string raises FileNotFoundError (263).
            with self.assertRaises(FileNotFoundError):
                presets.resolve_preset_path("   ", presets_dir=pdir)
            # Absolute checkpoint path (existing and missing) (309-311).
            ck = pdir / "abs.pt"
            ck.write_bytes(b"ok")
            self.assertEqual(presets.resolve_checkpoint_path(str(ck)), ck.resolve())
            with self.assertRaises(FileNotFoundError):
                presets.resolve_checkpoint_path(str(pdir / "no_abs.pt"))
            # Validation errors in _parse_model_specs & _validate_extra_dict & load_preset.
            bad_cases = [
                ([], "must be a JSON object"),
                (
                    {
                        "schema_version": 1,
                        "stage1": "bad",
                        "stage2": {"models": [{"path": "b.pt"}]},
                    },
                    "must define",
                ),
                (
                    {
                        "schema_version": 1,
                        "stage1": {"models": []},
                        "stage2": {"models": [{"path": "b.pt"}]},
                    },
                    "non-empty",
                ),
                (
                    {
                        "schema_version": 1,
                        "stage1": {"models": [{"path": ""}]},
                        "stage2": {"models": [{"path": "b.pt"}]},
                    },
                    "path",
                ),
                (
                    {
                        "schema_version": 1,
                        "stage1": {"models": [{"path": "a.pt", "weight": -1.0}]},
                        "stage2": {"models": [{"path": "b.pt"}]},
                    },
                    "weight",
                ),
                (
                    {
                        "schema_version": 1,
                        "stage1": {"models": [{"path": "a.pt", "hold_weight": -1.0}]},
                        "stage2": {"models": [{"path": "b.pt"}]},
                    },
                    "hold_weight",
                ),
                (
                    {
                        "schema_version": 1,
                        "stage1": {"models": [{"path": "a.pt", "jump_weight": -1.0}]},
                        "stage2": {"models": [{"path": "b.pt"}]},
                    },
                    "jump_weight",
                ),
                (
                    {
                        "schema_version": 1,
                        "stage1": {"models": [{"path": "a.pt"}], "extra_kwargs": []},
                        "stage2": {"models": [{"path": "b.pt"}]},
                    },
                    "JSON object",
                ),
            ]
            for idx, (payload, pat) in enumerate(bad_cases):
                fp = pdir / f"bad_{idx}.json"
                fp.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pat):
                    presets.load_preset(fp)
            # preset_to_dict serializes jump_weight when set (509).
            p_obj = presets.GenerationPreset(
                schema_version=1,
                name="jw",
                version="v1",
                description="d",
                stage1=presets.Stage1Spec(
                    models=(
                        presets.ModelSpec(path="a.pt", weight=1.0, jump_weight=0.5),
                    ),
                    threshold=0.5,
                    s1_quiet_rel_db=None,
                    s1_quiet_window_sec=0.25,
                    extra_kwargs={},
                ),
                stage2=presets.Stage2Spec(
                    models=(presets.ModelSpec(path="b.pt", weight=1.0),),
                    blend_mode="probs",
                    meta_stacker_path=None,
                    meta_stacker_sha256="",
                    kind_planner_sha256="abc123",
                    decoding={
                        "selection_kind_planner_path": "kp.pt",
                    },
                ),
            )
            d = presets.preset_to_dict(p_obj)
            self.assertEqual(d["stage1"]["models"][0]["jump_weight"], 0.5)
            self.assertNotIn("extra_kwargs", d["stage1"])
            self.assertEqual(d["stage2"]["kind_planner_sha256"], "abc123")


@pytest.mark.parametrize("bad_blend", ["invalid", ""])
def test_invalid_blend_mode_raises(tmp_path: pathlib.Path, bad_blend: str) -> None:
    bad_file = tmp_path / "bad_blend.json"
    bad_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {"models": [{"path": "b.pt"}], "blend_mode": bad_blend},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="blend_mode"):
        presets.load_preset(bad_file)


def test_default_presets_dir_and_name_fallbacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(presets.PRESETS_ENV_VAR, raising=False)
    default_dir = presets.get_default_presets_dir()
    assert default_dir.name == "generation"
    assert presets.get_default_presets_dir(tmp_path) == (
        tmp_path / "configs" / "generation"
    )
    assert presets.get_default_preset_name(tmp_path) == presets.DEFAULT_PRESET_NAME


def test_selection_best_of_n_preset_validation(tmp_path: pathlib.Path) -> None:
    good_file = tmp_path / "bon.json"
    good_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {
                    "models": [{"path": "b.pt"}],
                    "decoding": {"selection_best_of_n": 8},
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = presets.load_preset(good_file)
    assert loaded.stage2.decoding["selection_best_of_n"] == 8

    for bad_val in (None, 0, -2, True, False, 1.5, "8"):
        bad_file = tmp_path / f"bad_{type(bad_val).__name__}_{bad_val}.json"
        bad_file.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "stage1": {"models": [{"path": "a.pt"}]},
                    "stage2": {
                        "models": [{"path": "b.pt"}],
                        "decoding": {"selection_best_of_n": bad_val},
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="selection_best_of_n"):
            presets.load_preset(bad_file)

    # CLI preset default & explicit override behavior.
    (tmp_path / "a.pt").write_bytes(b"a")
    (tmp_path / "b.pt").write_bytes(b"b")
    argv_def = ["--audio_path", "song.ogg", "--output_file", "out.sm"]
    ns_def = cli.PARSER.parse_args(argv_def)
    preset_loading.apply_preset_to_cli_args(
        ns_def, loaded, parser=cli.PARSER, argv=argv_def, base_dir=tmp_path
    )
    assert ns_def.selection_best_of_n == 8
    argv_ovr = [*argv_def, "--selection_best_of_n", "4"]
    ns_ovr = cli.PARSER.parse_args(argv_ovr)
    preset_loading.apply_preset_to_cli_args(
        ns_ovr, loaded, parser=cli.PARSER, argv=argv_ovr, base_dir=tmp_path
    )
    assert ns_ovr.selection_best_of_n == 4

    for bad_arg in ("0", "-1", "1.5"):
        with pytest.raises(SystemExit):
            cli.main(
                [
                    "--audio_path",
                    "song.ogg",
                    "--output_file",
                    "out.sm",
                    "--selection_best_of_n",
                    bad_arg,
                ]
            )


def test_selection_learned_verifier_preset_loading_and_cli(
    tmp_path: pathlib.Path,
) -> None:
    from stepcovnet.generator import preset_downloads

    s1 = tmp_path / "a.pt"
    s2 = tmp_path / "b.pt"
    lv = tmp_path / "bt.pt"
    s1.write_bytes(b"a")
    s2.write_bytes(b"b")
    lv.write_bytes(b"bt-weights")
    lv_sha = preset_loading.compute_file_sha256(lv)

    preset_file = tmp_path / "bt_preset.json"
    preset_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {
                    "models": [{"path": "b.pt"}],
                    "learned_verifier_sha256": lv_sha,
                    "decoding": {
                        "selection_best_of_n": 4,
                        "selection_learned_verifier_path": "bt.pt",
                        "selection_learned_verifier_mode": "wco",
                        "selection_learned_verifier_blend": 0.5,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = presets.load_preset(preset_file)
    assert loaded.stage2.learned_verifier_sha256 == lv_sha
    assert loaded.stage2.decoding["selection_learned_verifier_path"] == "bt.pt"
    assert loaded.stage2.decoding["selection_learned_verifier_mode"] == "wco"
    assert loaded.stage2.decoding["selection_learned_verifier_blend"] == 0.5
    ser = presets.preset_to_dict(loaded)
    assert ser["stage2"]["learned_verifier_sha256"] == lv_sha
    assert preset_loading.preset_checkpoints_available(
        loaded.source_path, base_dir=tmp_path
    )
    preset_loading.verify_preset_hashes(loaded, base_dir=tmp_path)
    artifacts = dict(preset_downloads.iter_manifest_entries(loaded))
    assert artifacts["bt.pt"] == lv_sha

    argv_def = ["--audio_path", "song.ogg", "--output_file", "out.sm"]
    ns_def = cli.PARSER.parse_args(argv_def)
    preset_loading.apply_preset_to_cli_args(
        ns_def, loaded, parser=cli.PARSER, argv=argv_def, base_dir=tmp_path
    )
    assert ns_def.selection_learned_verifier_path == str(lv.resolve())
    assert ns_def.selection_learned_verifier_mode == "wco"
    assert ns_def.selection_learned_verifier_blend == 0.5

    argv_ovr = [
        *argv_def,
        "--selection_learned_verifier_mode",
        "mean",
        "--selection_learned_verifier_blend",
        "0.25",
    ]
    ns_ovr = cli.PARSER.parse_args(argv_ovr)
    preset_loading.apply_preset_to_cli_args(
        ns_ovr, loaded, parser=cli.PARSER, argv=argv_ovr, base_dir=tmp_path
    )
    assert ns_ovr.selection_learned_verifier_mode == "mean"
    assert ns_ovr.selection_learned_verifier_blend == 0.25

    # Explicit null path stays None in preset_cli_defaults.
    null_file = tmp_path / "bt_null.json"
    null_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {
                    "models": [{"path": "b.pt"}],
                    "decoding": {
                        "selection_learned_verifier_path": None,
                        "selection_kind_planner_paths": None,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    null_loaded = presets.load_preset(null_file)
    null_defaults = preset_loading.preset_cli_defaults(null_loaded, base_dir=tmp_path)
    assert null_defaults["selection_learned_verifier_path"] is None
    assert null_defaults["selection_kind_planner_paths"] is None

    # Empty list selection_kind_planner_paths also normalizes to None.
    empty_kp_file = tmp_path / "kp_empty.json"
    empty_kp_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {
                    "models": [{"path": "b.pt"}],
                    "decoding": {"selection_kind_planner_paths": []},
                },
            }
        ),
        encoding="utf-8",
    )
    empty_kp_loaded = presets.load_preset(empty_kp_file)
    assert (
        preset_loading.preset_cli_defaults(empty_kp_loaded, base_dir=tmp_path)[
            "selection_kind_planner_paths"
        ]
        is None
    )
    assert (
        "learned_verifier_sha256" not in presets.preset_to_dict(null_loaded)["stage2"]
    )
    assert preset_loading.preset_checkpoints_available(
        null_loaded.source_path, base_dir=tmp_path
    )
    preset_loading.verify_preset_hashes(null_loaded, base_dir=tmp_path)
    assert set(dict(preset_downloads.iter_manifest_entries(null_loaded))) == {
        "a.pt",
        "b.pt",
    }

    # sha256 without path fails validation.
    bad_sha_file = tmp_path / "bt_bad_sha.json"
    bad_sha_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {
                    "models": [{"path": "b.pt"}],
                    "learned_verifier_sha256": lv_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="learned_verifier_sha256"):
        presets.load_preset(bad_sha_file)

    # Invalid mode/blend CLI flags exit non-zero.
    for extra in (
        ["--selection_learned_verifier_blend", "1.5"],
        ["--selection_learned_verifier_mode", "bad"],
    ):
        with pytest.raises(SystemExit):
            cli.main(["--audio_path", "song.ogg", "--output_file", "out.sm", *extra])

    # Explicit null mode/blend/sha normalize cleanly to defaults; non-str sha rejected.
    null_opts_file = tmp_path / "bt_null_opts.json"
    null_opts_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {
                    "models": [{"path": "b.pt"}],
                    "learned_verifier_sha256": None,
                    "decoding": {
                        "selection_learned_verifier_path": "bt.pt",
                        "selection_learned_verifier_mode": None,
                        "selection_learned_verifier_blend": None,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    null_opts = presets.load_preset(null_opts_file)
    assert null_opts.stage2.learned_verifier_sha256 == ""
    assert null_opts.stage2.decoding["selection_learned_verifier_mode"] == "uwo"
    assert null_opts.stage2.decoding["selection_learned_verifier_blend"] == 1.0

    bad_sha_type = tmp_path / "bt_bad_sha_type.json"
    bad_sha_type.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {
                    "models": [{"path": "b.pt"}],
                    "learned_verifier_sha256": 123,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a string or null"):
        presets.load_preset(bad_sha_type)

    # load_preset_stage2_model(verify_sha256=True) verifies learned_verifier_sha256.
    class _FakeGen:
        @staticmethod
        def load_arrow_model_auto(_path: str, *, device: object) -> str:
            return f"loaded:{device}"

    assert (
        preset_loading.load_preset_stage2_model(
            loaded,
            device="cpu",
            generator_mod=_FakeGen,
            base_dir=tmp_path,
            verify_sha256=True,
        )
        == "loaded:cpu"
    )
    assert (
        preset_loading.load_preset_stage2_model(
            null_loaded,
            device="cpu",
            generator_mod=_FakeGen,
            base_dir=tmp_path,
            verify_sha256=True,
        )
        == "loaded:cpu"
    )
    bad_hash_preset = presets.GenerationPreset(
        schema_version=1,
        name="bad",
        version="v1",
        description="",
        stage1=loaded.stage1,
        stage2=presets.Stage2Spec(
            models=loaded.stage2.models,
            learned_verifier_sha256="0" * 64,
            decoding=loaded.stage2.decoding,
        ),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        preset_loading.load_preset_stage2_model(
            bad_hash_preset,
            device="cpu",
            generator_mod=_FakeGen,
            base_dir=tmp_path,
            verify_sha256=True,
        )


def test_portable_app_root_and_models_base_dir_resolution(
    tmp_path: pathlib.Path,
) -> None:
    app_root = tmp_path / "portable"
    portable_gen = app_root / "app" / "configs" / "generation"
    portable_gen.mkdir(parents=True)
    ckpt = app_root / "models" / "release" / "s1.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ok")

    with mock.patch.dict(
        "os.environ",
        {presets.APP_ROOT_ENV_VAR: str(app_root)},
        clear=True,
    ):
        assert presets.get_default_presets_dir() == portable_gen
        assert presets.resolve_checkpoint_path("models/release/s1.pt") == ckpt.resolve()

    alt_root = tmp_path / "alt_portable"
    (alt_root / "configs" / "generation").mkdir(parents=True)
    alt_models = tmp_path / "alt_models"
    alt_ckpt = alt_models / "models" / "alt.pt"
    alt_ckpt.parent.mkdir(parents=True)
    alt_ckpt.write_bytes(b"ok")
    with mock.patch.dict(
        "os.environ",
        {
            presets.APP_ROOT_ENV_VAR: str(alt_root),
            presets.MODELS_BASE_DIR_ENV_VAR: str(alt_models),
        },
        clear=True,
    ):
        assert presets.get_default_presets_dir() == alt_root / "configs" / "generation"
        assert presets.resolve_checkpoint_path("models/alt.pt") == alt_ckpt.resolve()


def test_get_default_presets_dir_cwd_and_repo_fallbacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_repo = tmp_path / "missing_repo"
    cwd_with_configs = tmp_path / "cwd_with_configs"
    cwd_gen = cwd_with_configs / "configs" / "generation"
    cwd_gen.mkdir(parents=True)
    cwd_empty = tmp_path / "cwd_empty"
    cwd_empty.mkdir()

    with (
        mock.patch.dict("os.environ", {}, clear=True),
        mock.patch.object(
            presets, "repo_root", return_value=missing_repo, autospec=True
        ),
    ):
        monkeypatch.chdir(cwd_with_configs)
        assert presets.get_default_presets_dir() == cwd_gen
        monkeypatch.chdir(cwd_empty)
        assert presets.get_default_presets_dir() == (
            missing_repo / "configs" / "generation"
        )


def test_invalid_drum_repeat_guard_non_bool_raises(tmp_path: pathlib.Path) -> None:
    bad_file = tmp_path / "bad_drg.json"
    bad_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage1": {"models": [{"path": "a.pt"}]},
                "stage2": {
                    "models": [{"path": "b.pt"}],
                    "decoding": {"selection_drum_repeat_guard": "false"},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="selection_drum_repeat_guard must be a bool"):
        presets.load_preset(bad_file)
