from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.generator import preset_loading, presets
from tools import promote_champion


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
                ["models/s1_a.pt", "models/s1_b.pt"],
            )
            self.assertEqual([m.hold_weight for m in loaded.stage1.models], [0.2, 0.8])
            self.assertEqual(loaded.stage2.meta_stacker_path, "models/meta.pt")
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
                promote_champion.sync_generation_models, "main", return_value=0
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

    def test_promote_rejects_missing_sources(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            promote_champion.main(["--name", "bad"], repo_root=pathlib.Path(tmp))
