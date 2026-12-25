from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.generator import preset_loading, presets
from tools.release import promote_champion


class PromoteChampionTest(unittest.TestCase):
    def test_promote_from_e2e_json_and_set_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1_a = root / "models" / "s1_a.pt"
            s1_b = root / "models" / "s1_b.pt"
            s2_a = root / "models" / "s2_a.pt"
            s2_b = root / "models" / "s2_b.pt"
            ms = root / "models" / "meta.pt"
            for p, data in (
                (s1_a, b"s1a"),
                (s1_b, b"s1b"),
                (s2_a, b"s2a"),
                (s2_b, b"s2b"),
                (ms, b"meta"),
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)

            e2e_json = root / "eval_e2e.json"
            e2e_json.write_text(
                json.dumps(
                    {
                        "run_name": "test_champion_run",
                        "metadata": {
                            "onset_model_paths": ["models/s1_a.pt", "models/s1_b.pt"],
                            "onset_weights": [0.6, 0.4],
                            "onset_hold_weights": [0.2, 0.8],
                            "arrow_model_paths": ["models/s2_a.pt", "models/s2_b.pt"],
                            "arrow_weights": [0.7, 0.3],
                            "arrow_blend_mode": "probs",
                            "arrow_meta_stacker_path": "models/meta.pt",
                        },
                        "decoding": {
                            "threshold": 0.5,
                            "s1_quiet_rel_db": -18.0,
                            "s1_quiet_window_sec": 0.25,
                            "selection_crossover_penalty": 0.25,
                            "selection_crossover_deadband": 0.0,
                            "selection_note_kind_temperature": 0.3,
                            "selection_rate_control_bands": "cp0_hihold2",
                            "selection_s1_hold_prior_per_diff": True,
                            "unused_eval_only_key": 123,
                        },
                    }
                ),
                encoding="utf-8",
            )

            rc = promote_champion.main(
                [
                    "--from_e2e_json",
                    str(e2e_json),
                    "--name",
                    "champion",
                    "--version",
                    "2026.12.12-test",
                    "--description",
                    "Unit test champion",
                    "--set_default",
                ],
                repo_root=root,
            )
            self.assertEqual(rc, 0)

            pdir = root / "configs" / "generation"
            loaded = presets.load_preset("default", presets_dir=pdir)
            self.assertEqual(loaded.name, "champion")
            self.assertEqual(loaded.version, "2026.12.12-test")
            self.assertEqual(
                [m.path for m in loaded.stage1.models],
                ["models/release/stage1/s1_a.pt", "models/release/stage1/s1_b.pt"],
            )
            self.assertEqual([m.hold_weight for m in loaded.stage1.models], [0.2, 0.8])
            self.assertEqual(
                loaded.stage2.meta_stacker_path, "models/release/meta/meta.pt"
            )
            self.assertTrue(loaded.stage2.meta_stacker_sha256)
            self.assertAlmostEqual(
                loaded.stage2.decoding["selection_crossover_penalty"], 0.25
            )
            self.assertAlmostEqual(
                loaded.stage2.decoding["selection_roll_threshold"], 0.5
            )
            self.assertNotIn("unused_eval_only_key", loaded.stage2.decoding)
            preset_loading.verify_preset_hashes(loaded, base_dir=root)

    def test_promote_manual_solo_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1 = root / "s1.pt"
            s2 = root / "s2.pt"
            s1.write_bytes(b"solo-s1")
            s2.write_bytes(b"solo-s2")
            rc = promote_champion.main(
                [
                    "--name",
                    "fast",
                    "--onset_model_paths",
                    str(s1),
                    "--arrow_model_paths",
                    str(s2),
                    "--selection_roll_threshold",
                    "0.45",
                ],
                repo_root=root,
            )
            self.assertEqual(rc, 0)
            pdir = root / "configs" / "generation"
            loaded = presets.load_preset("fast", presets_dir=pdir)
            self.assertEqual(len(loaded.stage1.models), 1)
            self.assertEqual(len(loaded.stage2.models), 1)
            self.assertAlmostEqual(
                loaded.stage2.decoding["selection_roll_threshold"], 0.45
            )
            preset_loading.verify_preset_hashes(loaded, base_dir=root)

    def test_promote_auto_sync_and_missing_checkpoint_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1 = root / "s1.pt"
            s2 = root / "s2.pt"
            s1.write_bytes(b"solo-s1")
            s2.write_bytes(b"solo-s2")
            with mock.patch.object(
                promote_champion.sync_generation_models,
                "main",
                return_value=0,
                autospec=True,
            ) as mock_sync:
                rc = promote_champion.main(
                    [
                        "--name",
                        "fast",
                        "--onset_model_paths",
                        str(s1),
                        "--arrow_model_paths",
                        str(s2),
                        "--sync_models",
                        "--sync_remote",
                        "gdrive:Custom/models",
                    ],
                    repo_root=root,
                )
            self.assertEqual(rc, 0)
            mock_sync.assert_called_once_with(
                [
                    "--push",
                    "--preset",
                    "fast",
                    "--repo-root",
                    str(root),
                    "--remote",
                    "gdrive:Custom/models",
                ]
            )

            with self.assertRaises(FileNotFoundError) as ctx:
                presets.resolve_checkpoint_path("missing/model.pt", base_dir=root)
            self.assertIn(
                "scripts/sync_generation_models.py --pull", str(ctx.exception)
            )

    def test_stage_release_preserves_run_dir_and_no_stage_release_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1 = root / "models_wsl" / "ddc" / "s1_run_a" / "best_slot_f1.pt"
            s2_a = root / "experiments" / "colab" / "k4_run_b" / "best_ema.pt"
            s2_b = root / "experiments" / "colab" / "k4_run_c" / "best.pt"
            ms = root / "models" / "selection" / "meta_top8.pt"
            for p, payload in (
                (s1, b"w-s1"),
                (s2_a, b"w-s2a"),
                (s2_b, b"w-s2b"),
                (ms, b"w-ms"),
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)

            rc = promote_champion.main(
                [
                    "--name",
                    "staged",
                    "--onset_model_paths",
                    str(s1),
                    "--arrow_model_paths",
                    str(s2_a),
                    str(s2_b),
                    "--arrow_meta_stacker_path",
                    str(ms),
                ],
                repo_root=root,
            )
            self.assertEqual(rc, 0)
            pdir = root / "configs" / "generation"
            loaded = presets.load_preset("staged", presets_dir=pdir)
            self.assertEqual(
                loaded.stage1.models[0].path,
                "models/release/stage1/s1_run_a/best_slot_f1.pt",
            )
            self.assertEqual(
                [m.path for m in loaded.stage2.models],
                [
                    "models/release/stage2/k4_run_b/best_ema.pt",
                    "models/release/stage2/k4_run_c/best.pt",
                ],
            )
            self.assertEqual(
                loaded.stage2.meta_stacker_path,
                "models/release/meta/meta_top8.pt",
            )
            preset_loading.verify_preset_hashes(loaded, base_dir=root)

            # Re-staging an already-staged release path is idempotent.
            again = promote_champion.stage_release_checkpoint(
                loaded.stage1.models[0].path, root=root, stage_subdir="stage1"
            )
            self.assertEqual(again, "models/release/stage1/s1_run_a/best_slot_f1.pt")

            # --no-stage_release preserves original repo-relative paths.
            rc_raw = promote_champion.main(
                [
                    "--name",
                    "raw",
                    "--no-stage_release",
                    "--onset_model_paths",
                    str(s1),
                    "--arrow_model_paths",
                    str(s2_a),
                ],
                repo_root=root,
            )
            self.assertEqual(rc_raw, 0)
            loaded_raw = presets.load_preset("raw", presets_dir=pdir)
            self.assertEqual(
                loaded_raw.stage1.models[0].path,
                "models_wsl/ddc/s1_run_a/best_slot_f1.pt",
            )

    def test_promote_rejects_missing_sources(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            promote_champion.main(["--name", "bad"], repo_root=pathlib.Path(tmp))

    def test_promote_champion_remaining_branches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # External path fallback in _to_repo_relative.
            ext = root.parent / "outside_ckpt.pt"
            self.assertEqual(
                promote_champion._to_repo_relative(str(ext), root=root), ext.as_posix()
            )
            # Empty paths / mismatched weights / hold_weights / jump_weights.
            with self.assertRaises(ValueError):
                promote_champion._build_model_specs(
                    [], weights=None, hold_weights=None, root=root, compute_hashes=False
                )
            with self.assertRaises(ValueError):
                promote_champion._build_model_specs(
                    ["a.pt"],
                    weights=[1.0, 2.0],
                    hold_weights=None,
                    root=root,
                    compute_hashes=False,
                )
            with self.assertRaises(ValueError):
                promote_champion._build_model_specs(
                    ["a.pt"],
                    weights=None,
                    hold_weights=[1.0, 2.0],
                    root=root,
                    compute_hashes=False,
                )
            with self.assertRaises(ValueError):
                promote_champion._build_model_specs(
                    ["a.pt"],
                    weights=None,
                    hold_weights=None,
                    jump_weights=[1.0, 2.0],
                    root=root,
                    compute_hashes=False,
                )
            # --no_sha256 skips hashing.
            s1 = root / "s1.pt"
            s2 = root / "s2.pt"
            s1.write_bytes(b"abc")
            s2.write_bytes(b"def")
            # stage_release_checkpoint: samefile idempotent, same-bytes idempotent, overwrite diff bytes, copy2 fallback.
            rel = promote_champion.stage_release_checkpoint(
                str(s1), root=root, stage_subdir="stage1"
            )
            self.assertEqual(
                promote_champion.stage_release_checkpoint(
                    str(s1), root=root, stage_subdir="stage1"
                ),
                rel,
            )
            dst = root / rel
            dst.unlink()
            dst.write_bytes(b"abc")
            self.assertEqual(
                promote_champion.stage_release_checkpoint(
                    str(s1), root=root, stage_subdir="stage1"
                ),
                rel,
            )
            dst.unlink()
            dst.write_bytes(b"different")
            with mock.patch.object(
                promote_champion.os, "link", side_effect=OSError("EXDEV"), autospec=True
            ):
                self.assertEqual(
                    promote_champion.stage_release_checkpoint(
                        str(s1), root=root, stage_subdir="stage1"
                    ),
                    rel,
                )
            self.assertEqual(dst.read_bytes(), b"abc")
            # E2E JSON missing paths + singular onset_model_path/arrow_model_path fallbacks.
            bad_e2e = root / "bad.json"
            bad_e2e.write_text(json.dumps({"metadata": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                promote_champion.build_preset_from_e2e_json(
                    bad_e2e, name="x", root=root
                )
            sing_e2e = root / "sing.json"
            sing_e2e.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "onset_model_path": str(s1),
                            "arrow_model_path": str(s2),
                        }
                    }
                ),
                encoding="utf-8",
            )
            p_sing = promote_champion.build_preset_from_e2e_json(
                sing_e2e, name="sing", root=root, compute_hashes=False
            )
            self.assertEqual(p_sing.stage1.models[0].sha256, "")
            # --sync_models failure propagates exit code, --no_sha256 passes --skip-sha256.
            with mock.patch.object(
                promote_champion.sync_generation_models,
                "main",
                return_value=7,
                autospec=True,
            ) as m_sync:
                rc = promote_champion.main(
                    [
                        "--name",
                        "fast",
                        "--onset_model_paths",
                        str(s1),
                        "--arrow_model_paths",
                        str(s2),
                        "--no_sha256",
                        "--sync_models",
                    ],
                    repo_root=root,
                )
            self.assertEqual(rc, 7)
            self.assertIn("--skip-sha256", m_sync.call_args.args[0])
            # samefile() raising OSError falls through cleanly to sha256/unlink check.
            with mock.patch.object(
                promote_champion.pathlib.Path,
                "samefile",
                side_effect=OSError("bad"),
                autospec=True,
            ):
                self.assertEqual(
                    promote_champion.stage_release_checkpoint(
                        str(s1), root=root, stage_subdir="stage1"
                    ),
                    rel,
                )
