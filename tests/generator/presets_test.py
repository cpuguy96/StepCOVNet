from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import pytest

from stepcovnet.generator import presets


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
        self.assertGreaterEqual(
            float(champ.stage2.decoding["selection_crossover_penalty"]), 0.0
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
