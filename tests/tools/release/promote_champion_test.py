from __future__ import annotations

import contextlib
import io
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
            s1 = root / "s1.pt"
            s2 = root / "s2.pt"
            s1.write_bytes(b"abc")
            s2.write_bytes(b"def")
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

    def test_stage2a_staging_and_fast_parity_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1 = root / "runs" / "s1_run" / "best_slot_f1.pt"
            s1_old = root / "runs" / "s1_old" / "best_slot_f1.pt"
            s2 = root / "runs" / "s2_run" / "best_ema.pt"
            s2_old = root / "runs" / "s2_old" / "best_ema.pt"
            kp = root / "runs" / "s2a_run" / "best_ema.pt"
            for p, data in (
                (s1, b"s1"),
                (s1_old, b"s1o"),
                (s2, b"s2"),
                (s2_old, b"s2o"),
                (kp, b"s2a"),
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)

            # First promote a lagging fast.json.
            fast_e2e = root / "fast_e2e.json"
            fast_e2e.write_text(
                json.dumps(
                    {
                        "run_name": "fast_old",
                        "metadata": {
                            "onset_model_paths": [str(s1_old)],
                            "arrow_model_paths": [str(s2_old)],
                        },
                        "decoding": {
                            "threshold": 0.5,
                            "s1_intro_preroll_beats": 16,
                            "s1_intro_threshold": 0.7,
                            "selection_kind_planner_path": str(kp),
                            "selection_rate_control_bands": "cp0_hihold2",
                            "selection_drum_repeat_guard": False,
                            "s1_hold_end_alpha": 0.5,
                        },
                    }
                ),
                encoding="utf-8",
            )
            rc_fast = promote_champion.main(
                [
                    "--from_e2e_json",
                    str(fast_e2e),
                    "--name",
                    "fast",
                    "--version",
                    "2026.12.24-old",
                ],
                repo_root=root,
            )
            self.assertEqual(rc_fast, 0)
            pdir = root / "configs" / "generation"
            fast_loaded = presets.load_preset("fast", presets_dir=pdir)
            self.assertEqual(
                fast_loaded.stage2.decoding["selection_kind_planner_path"],
                "models/release/stage2a/s2a_run/best_ema.pt",
            )
            self.assertEqual(
                fast_loaded.stage2.kind_planner_sha256,
                preset_loading.compute_file_sha256(kp),
            )
            self.assertEqual(
                fast_loaded.stage1.extra_kwargs["s1_intro_preroll_beats"], 16
            )
            self.assertEqual(fast_loaded.stage1.extra_kwargs["s1_intro_threshold"], 0.7)

            # stage_release=False keeps relative Stage-2A path without staging,
            # while stage_release=True + compute_hashes=False stages without hashing.
            p_nostage = promote_champion.build_preset_from_e2e_json(
                fast_e2e,
                name="nostage",
                root=root,
                stage_release=False,
                compute_hashes=False,
            )
            self.assertEqual(
                p_nostage.stage2.decoding["selection_kind_planner_path"],
                "runs/s2a_run/best_ema.pt",
            )
            self.assertEqual(p_nostage.stage2.kind_planner_sha256, "")
            p_stage_nohash = promote_champion.build_preset_from_e2e_json(
                fast_e2e,
                name="stage_nohash",
                root=root,
                stage_release=True,
                compute_hashes=False,
            )
            self.assertEqual(
                p_stage_nohash.stage2.decoding["selection_kind_planner_path"],
                "models/release/stage2a/s2a_run/best_ema.pt",
            )
            self.assertEqual(p_stage_nohash.stage2.kind_planner_sha256, "")

            # Promoting champion with newer settings emits [FAST-PARITY] drift warning.
            lv = root / "experiments" / "musicality" / "bt_id_5f.pt"
            lv.parent.mkdir(parents=True, exist_ok=True)
            lv.write_bytes(b"bt-weights")
            lv_sha = preset_loading.compute_file_sha256(lv)
            champ_e2e = root / "champ_e2e.json"
            champ_e2e.write_text(
                json.dumps(
                    {
                        "run_name": "champ_new",
                        "metadata": {
                            "onset_model_paths": [str(s1)],
                            "arrow_model_paths": [str(s2)],
                        },
                        "decoding": {
                            "threshold": 0.505,
                            "s1_intro_preroll_beats": 24,
                            "s1_intro_threshold": 0.65,
                            "s1_gap4_nms_prob_cap": 0.85,
                            "selection_kind_planner_path": str(kp),
                            "selection_kind_planner_jump_logodds_beta": 0.25,
                            "selection_rate_control_bands": "cp0_hihold2_s2ajmp",
                            "selection_drum_repeat_guard": True,
                            "selection_drum_repeat_jack_bonus": 0.6,
                            "selection_fast_jump_overlap_penalty": 1.5,
                            "selection_best_of_n": 8,
                            "selection_learned_verifier_path": str(lv),
                            "selection_learned_verifier_mode": "uwo",
                            "selection_learned_verifier_blend": 0.5,
                            "s1_hold_end_alpha": 1.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_champ = promote_champion.main(
                    [
                        "--from_e2e_json",
                        str(champ_e2e),
                        "--name",
                        "champion",
                        "--version",
                        "2026.12.27-new",
                    ],
                    repo_root=root,
                )
            self.assertEqual(rc_champ, 0)
            promoted_champ = presets.load_preset("champion", presets_dir=pdir)
            self.assertEqual(
                promoted_champ.stage2.decoding["selection_learned_verifier_path"],
                "models/release/musicality/bt_id_5f.pt",
            )
            self.assertEqual(promoted_champ.stage2.learned_verifier_sha256, lv_sha)
            out_txt = buf.getvalue()
            self.assertIn("[FAST-PARITY]", out_txt)
            self.assertIn("stage1.models", out_txt)
            self.assertIn("stage2.models", out_txt)
            self.assertIn("stage1.threshold", out_txt)
            self.assertIn("stage1.s1_gap4_nms_prob_cap", out_txt)
            self.assertIn("stage2.decoding.selection_drum_repeat_guard", out_txt)
            # Ensemble-only selection_best_of_n=8 and BT verifier must NOT be flagged as fast drift.
            self.assertNotIn("selection_best_of_n", out_txt)
            self.assertNotIn("selection_learned_verifier", out_txt)

            # Once fast.json is promoted with same-day companion tag and matching
            # non-ensemble keys (keeping N=1), audit is clean.
            rc_sync_fast = promote_champion.main(
                [
                    "--from_e2e_json",
                    str(champ_e2e),
                    "--name",
                    "fast",
                    "--version",
                    "2026.12.27-fast-new",
                ],
                repo_root=root,
            )
            self.assertEqual(rc_sync_fast, 0)
            champ_loaded = presets.load_preset("champion", presets_dir=pdir)
            fast_aligned = presets.load_preset("fast", presets_dir=pdir)
            fast_aligned.stage2.decoding["selection_best_of_n"] = 1
            presets.save_preset(fast_aligned, pdir / "fast.json")
            self.assertEqual(
                promote_champion.audit_fast_preset_parity(
                    champ_loaded, presets.load_preset("fast", presets_dir=pdir)
                ),
                [],
            )
            buf_clean = io.StringIO()
            with contextlib.redirect_stdout(buf_clean):
                self.assertEqual(
                    promote_champion.main(
                        [
                            "--from_e2e_json",
                            str(champ_e2e),
                            "--name",
                            "champion",
                            "--version",
                            "2026.12.27-new",
                        ],
                        repo_root=root,
                    ),
                    0,
                )
            self.assertNotIn("[FAST-PARITY]", buf_clean.getvalue())

            # --publish_weights calls publish_weights_release.main and propagates errors.
            with mock.patch.object(
                promote_champion.publish_weights_release,
                "main",
                return_value=0,
                autospec=True,
            ) as mock_pub:
                rc_pub = promote_champion.main(
                    [
                        "--from_e2e_json",
                        str(champ_e2e),
                        "--name",
                        "fast",
                        "--version",
                        "2026.12.27-fast-pub",
                        "--publish_weights",
                    ],
                    repo_root=root,
                )
            self.assertEqual(rc_pub, 0)
            mock_pub.assert_called_once_with(["--repo-root", str(root)])

            with mock.patch.object(
                promote_champion.publish_weights_release,
                "main",
                return_value=7,
                autospec=True,
            ):
                rc_pub_err = promote_champion.main(
                    [
                        "--from_e2e_json",
                        str(champ_e2e),
                        "--name",
                        "fast",
                        "--version",
                        "2026.12.27-fast-pub",
                        "--publish_weights",
                    ],
                    repo_root=root,
                )
            self.assertEqual(rc_pub_err, 7)

    def test_stage2a_multi_model_staging_and_single_collapse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1 = root / "runs" / "s1_run" / "best_slot_f1.pt"
            s2 = root / "runs" / "s2_run" / "best_ema.pt"
            kp1 = root / "runs" / "s2a_a" / "best_ema.pt"
            kp2 = root / "runs" / "s2a_b" / "best_ema.pt"
            for p, data in (
                (s1, b"s1"),
                (s2, b"s2"),
                (kp1, b"s2a-a"),
                (kp2, b"s2a-b"),
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)

            multi_e2e = root / "multi_s2a.json"
            multi_e2e.write_text(
                json.dumps(
                    {
                        "run_name": "multi_s2a_run",
                        "metadata": {
                            "onset_model_paths": [str(s1)],
                            "arrow_model_paths": [str(s2)],
                        },
                        "decoding": {
                            "threshold": 0.5,
                            "selection_kind_planner_paths": [str(kp1), str(kp2)],
                            "selection_kind_planner_weights": [0.4, 0.6],
                        },
                    }
                ),
                encoding="utf-8",
            )
            rc = promote_champion.main(
                ["--from_e2e_json", str(multi_e2e), "--name", "multi_s2a"],
                repo_root=root,
            )
            self.assertEqual(rc, 0)
            pdir = root / "configs" / "generation"
            loaded = presets.load_preset("multi_s2a", presets_dir=pdir)
            self.assertNotIn("selection_kind_planner_path", loaded.stage2.decoding)
            self.assertEqual(
                loaded.stage2.decoding["selection_kind_planner_paths"],
                [
                    "models/release/stage2a/s2a_a/best_ema.pt",
                    "models/release/stage2a/s2a_b/best_ema.pt",
                ],
            )
            self.assertEqual(
                loaded.stage2.decoding["selection_kind_planner_weights"],
                [0.4, 0.6],
            )
            self.assertEqual(loaded.stage2.kind_planner_sha256, "")
            self.assertEqual(
                loaded.stage2.kind_planner_sha256s,
                [
                    preset_loading.compute_file_sha256(kp1),
                    preset_loading.compute_file_sha256(kp2),
                ],
            )
            preset_loading.verify_preset_hashes(loaded, base_dir=root)

            # Single-entry plural list collapses to singular path + kind_planner_sha256.
            one_plural_e2e = root / "one_plural_s2a.json"
            one_plural_e2e.write_text(
                json.dumps(
                    {
                        "run_name": "one_plural",
                        "metadata": {
                            "onset_model_paths": [str(s1)],
                            "arrow_model_paths": [str(s2)],
                        },
                        "decoding": {
                            "threshold": 0.5,
                            "selection_kind_planner_paths": [str(kp1)],
                            "selection_kind_planner_weights": [1.0],
                        },
                    }
                ),
                encoding="utf-8",
            )
            p_single = promote_champion.build_preset_from_e2e_json(
                one_plural_e2e,
                name="one_plural",
                root=root,
                stage_release=False,
                compute_hashes=True,
            )
            self.assertEqual(
                p_single.stage2.decoding["selection_kind_planner_path"],
                "runs/s2a_a/best_ema.pt",
            )
            self.assertNotIn("selection_kind_planner_paths", p_single.stage2.decoding)
            self.assertNotIn("selection_kind_planner_weights", p_single.stage2.decoding)
            self.assertEqual(
                p_single.stage2.kind_planner_sha256,
                preset_loading.compute_file_sha256(kp1),
            )
            self.assertIsNone(p_single.stage2.kind_planner_sha256s)
