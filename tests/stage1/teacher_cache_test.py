from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import (
    config,
    constants,
    datasets,
    evaluation,
    teacher_cache,
    teacher_cache_io,
    trainers,
)
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models


def _make_chart(
    song_key: str,
    difficulty: str,
    meter: int,
    n_beats: int,
    *,
    n_frames: int = constants.CNN_FRAMES_OUT,
    feature_dim: int = 8,
    seed: int = 0,
) -> ddcl_datasets.DdclChart:
    rng = np.random.default_rng(seed)
    beat_audio = rng.standard_normal((n_beats, n_frames, feature_dim)).astype(
        np.float16
    )
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 0] = float(meter)
    stream[:, 1] = 140.0
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[::2, 0] = 1.0
    slots[1::3, 12] = 1.0
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=meter,
        beat_audio=beat_audio,
        stream=stream,
        slots=slots,
        memlen=0,
    )


def _write_cfg(
    path: pathlib.Path,
    tmp: pathlib.Path,
    *,
    n_frames_per_beat: int,
    mert_cache_suffix: str = ".mert.npy",
    secondary_mert_cache_suffix: str = "",
    transient_cache_suffix: str = "",
) -> pathlib.Path:
    exp_cfg = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path=str(tmp / "idx.json"),
            data_root=str(tmp),
            max_beats=128,
            audio_feature_type="mert",
            n_frames_per_beat=n_frames_per_beat,
            mert_cache_suffix=mert_cache_suffix,
            secondary_mert_cache_suffix=secondary_mert_cache_suffix,
            transient_cache_suffix=transient_cache_suffix,
            mert_cache_dtype="float16",
        ),
        model=config.ItgptModelConfig(
            d_model=16,
            n_heads=4,
            n_enc_layers=1,
            cnn_hidden=4,
        ),
        run=config.ItgptRunConfig(
            epoch=1,
            steps_per_epoch=1,
            model_output_dir=str(tmp / "out"),
        ),
    )
    path.write_text(json.dumps(exp_cfg.as_dict()), encoding="utf-8")
    return path


class HeterogeneousTeacherCacheTest(unittest.TestCase):
    def test_heterogeneous_multi_group_24f_and_48f_parity_and_cli(self) -> None:
        torch.manual_seed(7)
        charts_mert24 = [
            _make_chart("pack/a", "Easy", 5, 12, n_frames=24, feature_dim=8, seed=1),
            _make_chart("pack/b", "Hard", 10, 16, n_frames=24, feature_dim=8, seed=2),
        ]
        # Permuted order + lowercase difficulty to test canonical alignment.
        charts_muq24 = [
            _make_chart("pack/b", "hard", 10, 16, n_frames=24, feature_dim=12, seed=3),
            _make_chart("pack/a", "easy", 5, 12, n_frames=24, feature_dim=12, seed=4),
        ]
        charts_dual48 = [
            _make_chart("pack/b", "Hard", 10, 16, n_frames=48, feature_dim=16, seed=5),
            _make_chart("pack/a", "Easy", 5, 12, n_frames=48, feature_dim=16, seed=6),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_a = _write_cfg(tmp / "cfg_mert24.json", tmp, n_frames_per_beat=24)
            cfg_b = _write_cfg(
                tmp / "cfg_muq24.json",
                tmp,
                n_frames_per_beat=24,
                mert_cache_suffix=".muq.npy",
            )
            cfg_c = _write_cfg(
                tmp / "cfg_dual48.json",
                tmp,
                n_frames_per_beat=48,
                secondary_mert_cache_suffix=".muq.npy",
            )

            m_a = models.build_itgpt_placement_model(
                d_model=16,
                n_heads=4,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                max_beats=128,
                audio_feature_type="mert",
                n_frames_per_beat=24,
                feature_dim=8,
            )
            ckpt_a = tmp / "mert24.pt"
            trainers.save_checkpoint(m_a, ckpt_a)

            m_b = arch_families.Stage1SubBeatUNetBiGRU(
                d_sub24=16,
                d_sub6=16,
                d_beat=16,
                gru_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                cond_dim=8,
                feature_dim=12,
            )
            ckpt_b = tmp / "muq24_unet.pt"
            torch.save(
                {"model_config": m_b.model_config(), "state_dict": m_b.state_dict()},
                ckpt_b,
            )

            m_c = arch_families.build_arch_model(
                arch_families.ARCH_CONFORMER,
                d_model=16,
                n_heads=4,
                n_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                audio_feature_type="mert",
                n_frames_per_beat=48,
                feature_dim=16,
            )
            ckpt_c = tmp / "dual48.pt"
            torch.save(
                {"model_config": m_c.model_config(), "state_dict": m_c.state_dict()},
                ckpt_c,
            )

            manifest_path = tmp / "groups.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "name": "mert24",
                                "config": str(cfg_a),
                                "checkpoints": [str(ckpt_a)],
                                "weight": 0.25,
                            },
                            {
                                "name": "muq24",
                                "config": str(cfg_b),
                                "checkpoints": [str(ckpt_b)],
                                "weight": 0.35,
                            },
                            {
                                "name": "dual48",
                                "config": str(cfg_c),
                                "checkpoints": [str(ckpt_c)],
                                "weight": 0.40,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            def _fake_load(
                ds_cfg: config.ItgptDatasetConfig,
                _split: str,
                *,
                load_aux_targets: bool = True,
            ):
                self.assertFalse(load_aux_targets)
                if ds_cfg.n_frames_per_beat == 48:
                    return charts_dual48
                if ds_cfg.mert_cache_suffix == ".muq.npy":
                    return charts_muq24
                return charts_mert24

            out_npz = tmp / "kdv6_probs.npz"
            summary_path = tmp / "kdv6_summary.json"
            with mock.patch.object(
                datasets,
                "load_split_charts",
                side_effect=_fake_load,
                autospec=True,
            ):
                report = teacher_cache.run_cache_teacher_probs(
                    groups_json=manifest_path,
                    output_path=out_npz,
                    split="train",
                    blend_mode="probs",
                    batch_size=2,
                    device="cpu",
                    precision="fp32",
                    summary_json=str(summary_path),
                )

            self.assertEqual(report["mode"], "multi_group")
            self.assertEqual(report["matched_charts"], 2)
            self.assertEqual(report["total_beats"], 28)
            self.assertEqual(len(report["groups"]), 3)  # type: ignore[arg-type]

            # Check manual reference probabilities match saved bundle.
            p_a, _, _ = evaluation.predict_charts_slots_and_holds(
                m_a, charts_mert24, max_beats=128, device=torch.device("cpu")
            )
            p_b_raw, _, _ = evaluation.predict_charts_slots_and_holds(
                m_b, charts_muq24, max_beats=128, device=torch.device("cpu")
            )
            p_c_raw, _, _ = evaluation.predict_charts_slots_and_holds(
                m_c, charts_dual48, max_beats=128, device=torch.device("cpu")
            )
            p_b = [p_b_raw[1], p_b_raw[0]]
            p_c = [p_c_raw[1], p_c_raw[0]]
            expected = teacher_cache.blend_per_chart_probs(
                [p_a, p_b, p_c], [0.25, 0.35, 0.40], blend_mode="probs"
            )
            bundle = trainers.load_teacher_probs_bundle(out_npz)
            aligned, matched = trainers.align_teacher_probs_to_charts(
                charts_mert24, bundle
            )
            self.assertEqual(matched, 2)
            for got, exp in zip(aligned, expected, strict=True):
                assert got is not None
                np.testing.assert_allclose(got.astype(np.float32), exp, atol=1e-3)

            # Verify repeatable --group CLI (:: syntax and JSON syntax) in logits mode.
            cli_out = tmp / "cli_groups.npz"
            argv = [
                "--group",
                f"{cfg_a}::{ckpt_a}::0.25",
                "--group",
                json.dumps(
                    {"config": str(cfg_b), "checkpoints": [str(ckpt_b)], "weight": 0.35}
                ),
                "--group",
                f"{cfg_c}::{ckpt_c}::0.40",
                "--blend_mode",
                "logits",
                "--device",
                "cpu",
                "--precision",
                "fp32",
                "--output",
                str(cli_out),
            ]
            with mock.patch.object(
                datasets,
                "load_split_charts",
                side_effect=_fake_load,
                autospec=True,
            ):
                rc = teacher_cache.main(argv)
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out.is_file())

    def test_multi_group_parity_errors(self) -> None:
        c0 = [_make_chart("pack/a", "Easy", 5, 10, seed=1)]
        c_missing = [_make_chart("pack/b", "Easy", 5, 10, seed=2)]
        c_beats = [_make_chart("pack/a", "Easy", 5, 12, seed=3)]
        c_dup = [
            _make_chart("pack/a", "Easy", 5, 10, seed=1),
            _make_chart("pack/a", "easy", 5, 10, seed=2),
        ]

        with self.assertRaises(ValueError):
            teacher_cache_io.align_charts_and_predictions(
                c0, c_missing, (), group_label="group[1]"
            )
        with self.assertRaises(ValueError):
            teacher_cache_io.align_charts_and_predictions(
                c0, c_beats, (), group_label="group[1]"
            )
        with self.assertRaises(ValueError):
            teacher_cache_io.build_reference_chart_index(c_dup, label="dup")

    def test_input_bundles_blend_zero_forward_passes_and_parity(self) -> None:
        charts = [
            _make_chart("pack/a", "Easy", 6, 12, seed=10),
            _make_chart("pack/b", "Hard", 11, 18, seed=11),
        ]
        charts_perm = [charts[1], charts[0]]

        p1 = [
            np.full((12, constants.N_SLOTS), 0.2, dtype=np.float32),
            np.full((18, constants.N_SLOTS), 0.8, dtype=np.float32),
        ]
        p2_perm = [
            np.full((18, constants.N_SLOTS), 0.4, dtype=np.float32),
            np.full((12, constants.N_SLOTS), 0.6, dtype=np.float32),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_path = _write_cfg(
                tmp / "cfg.json",
                tmp,
                n_frames_per_beat=48,
                secondary_mert_cache_suffix=".muq.npy",
                transient_cache_suffix=".spectral48.npy",
            )
            b1 = evaluation.save_val_probs_npz(tmp / "b1.npz", charts, p1)
            b2 = evaluation.save_val_probs_npz(tmp / "b2.npz", charts_perm, p2_perm)
            out_npz = tmp / "blended.npz"

            seen_ds_cfgs: list[config.ItgptDatasetConfig] = []

            def _fake_load(
                ds_cfg: config.ItgptDatasetConfig,
                _split: str,
                *,
                load_aux_targets: bool = True,
            ):
                self.assertFalse(load_aux_targets)
                seen_ds_cfgs.append(ds_cfg)
                return charts

            with (
                mock.patch.object(
                    datasets,
                    "load_split_charts",
                    side_effect=_fake_load,
                    autospec=True,
                ),
                mock.patch.object(
                    teacher_cache,
                    "load_stage1_model",
                    side_effect=AssertionError("Must not load models in bundle mode"),
                    autospec=True,
                ),
                mock.patch.object(
                    evaluation,
                    "predict_charts_slots_and_holds",
                    side_effect=AssertionError("Must not run forward passes"),
                    autospec=True,
                ),
            ):
                report = teacher_cache.run_cache_teacher_probs(
                    input_bundles=[b1, b2],
                    weights=[0.25, 0.75],
                    config_path=cfg_path,
                    blend_mode="probs",
                    output_path=out_npz,
                )

            self.assertEqual(report["mode"], "input_bundles")
            self.assertEqual(report["n_forward_passes"], 0)
            self.assertEqual(report["matched_charts"], 2)
            # Verify metadata-only fast path cleared heavy sidecar loading.
            self.assertEqual(seen_ds_cfgs[0].secondary_mert_cache_suffix, "")
            self.assertEqual(seen_ds_cfgs[0].transient_cache_suffix, "")
            self.assertGreaterEqual(seen_ds_cfgs[0].lazy_mert_cache_size, 1)

            bundle = trainers.load_teacher_probs_bundle(out_npz)
            aligned, matched = trainers.align_teacher_probs_to_charts(charts, bundle)
            self.assertEqual(matched, 2)
            assert aligned[0] is not None and aligned[1] is not None
            np.testing.assert_allclose(aligned[0], 0.5, atol=1e-3)
            np.testing.assert_allclose(aligned[1], 0.5, atol=1e-3)

            # Without --config, reconstruct targets from bundle[0] and blend in logits.
            out_nocfg = tmp / "blended_nocfg.npz"
            with mock.patch.object(
                teacher_cache,
                "load_stage1_model",
                side_effect=AssertionError("Must not load models"),
                autospec=True,
            ):
                report_nocfg = teacher_cache.run_cache_teacher_probs(
                    input_bundles=[b1, b2],
                    weights=[0.5, 0.5],
                    blend_mode="logits",
                    output_path=out_nocfg,
                )
            self.assertEqual(report_nocfg["matched_charts"], 2)

            # Parity failure when bundle has mismatched n_beats.
            bad_charts = [_make_chart("pack/a", "Easy", 6, 14, seed=10), charts[1]]
            b_bad = evaluation.save_val_probs_npz(
                tmp / "bad.npz",
                bad_charts,
                [
                    np.full((14, constants.N_SLOTS), 0.2, dtype=np.float32),
                    p1[1],
                ],
            )
            with self.assertRaises(ValueError):
                teacher_cache.run_cache_teacher_probs(
                    input_bundles=[b1, b_bad],
                    output_path=tmp / "fail.npz",
                )

    def test_train_only_active_slot_calibration_preserves_inactive_slots(self) -> None:
        charts = [_make_chart("pack/cal", "Hard", 10, 20, seed=99)]
        rng = np.random.default_rng(123)
        slots = charts[0].slots
        raw_p = np.zeros_like(slots, dtype=np.float32)
        # Inactive slots strictly <= 1e-4 (mix of 0.0, 1e-5, 1e-4).
        raw_p[:] = rng.choice(
            np.array([0.0, 1e-5, 1e-4], dtype=np.float32), size=raw_p.shape
        )
        # Positive slots with precision-skewed probs (some in [0.38, 0.49], some > 0.6).
        pos_mask = slots >= 0.5
        raw_p[pos_mask] = rng.uniform(0.38, 0.85, size=int(np.count_nonzero(pos_mask)))
        # Active negatives in (1e-4, 0.32].
        act_neg = (~pos_mask) & (rng.random(slots.shape) < 0.25)
        raw_p[act_neg] = rng.uniform(0.01, 0.32, size=int(np.count_nonzero(act_neg)))

        cal = teacher_cache.calibrate_active_slots_probs([raw_p], charts)
        self.assertEqual(cal.inactive_slot_max_abs_diff, 0.0)
        self.assertGreater(cal.logit_bias, 0.0)
        self.assertGreater(cal.uncalibrated_precision, cal.uncalibrated_recall)
        self.assertLess(abs(cal.calibrated_precision - cal.calibrated_recall), 0.02)
        self.assertGreaterEqual(cal.calibrated_f1, cal.uncalibrated_f1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            b_in = evaluation.save_val_probs_npz(tmp / "raw.npz", charts, [raw_p])
            out_cal = tmp / "cal.npz"
            summary_path = tmp / "summary.json"
            report = teacher_cache.run_cache_teacher_probs(
                input_bundles=[b_in],
                output_path=out_cal,
                split="train",
                calibrate_active_slots=True,
                summary_json=str(summary_path),
            )
            self.assertEqual(report["calibration_split"], "train_only")
            self.assertEqual(report["inactive_slot_max_abs_diff"], 0.0)
            self.assertIn("calibration_logit_bias_active_p_gt_1e4", report)
            self.assertIn("n_inactive_slots", report)
            self.assertLess(
                abs(
                    float(report["slot_precision_at_05"])  # type: ignore[arg-type]
                    - float(report["slot_recall_at_05"])  # type: ignore[arg-type]
                ),
                0.02,
            )

            # Train-only guard: val split must fail loudly.
            with self.assertRaises(ValueError):
                teacher_cache.run_cache_teacher_probs(
                    input_bundles=[b_in],
                    output_path=tmp / "val_cal.npz",
                    split="val",
                    calibrate_active_slots=True,
                )

    def test_cli_validation_and_group_parsing_errors(self) -> None:
        with self.assertRaises(ValueError):
            teacher_cache.parse_group_spec("")
        with self.assertRaises(ValueError):
            teacher_cache.parse_group_spec("only_config")
        with self.assertRaises(ValueError):
            teacher_cache.parse_group_spec("cfg.json::a.pt::not_a_float")
        with self.assertRaises(ValueError):
            teacher_cache.parse_group_spec("cfg.json::a.pt::-0.5")
        with self.assertRaises(ValueError):
            teacher_cache.parse_group_spec("{bad json")
        with self.assertRaises(ValueError):
            teacher_cache.parse_group_spec("[]")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                teacher_cache.load_groups_manifest(tmp / "missing.json")
            with self.assertRaises(ValueError):
                teacher_cache.run_cache_teacher_probs(output_path=tmp / "x.npz")
            with self.assertRaises(ValueError):
                teacher_cache.run_cache_teacher_probs(
                    config_path="a.json",
                    checkpoints=["a.pt"],
                    groups=["b.json::b.pt"],
                    output_path=tmp / "x.npz",
                )
            with self.assertRaises(ValueError):
                teacher_cache.run_cache_teacher_probs(
                    config_path="a.json",
                    groups=["b.json::b.pt"],
                    output_path=tmp / "x.npz",
                )
            with self.assertRaises(ValueError):
                teacher_cache.run_cache_teacher_probs(
                    checkpoints=["a.pt"],
                    output_path=tmp / "x.npz",
                )
            with self.assertRaises(ValueError):
                teacher_cache.run_cache_teacher_probs(
                    checkpoints=["a.pt"],
                    output_path=tmp / "x.npz",
                    batch_size=0,
                )
            cfg_empty = _write_cfg(tmp / "cfg_empty.json", tmp, n_frames_per_beat=24)
            with (
                mock.patch.object(
                    datasets,
                    "load_split_charts",
                    return_value=[],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                teacher_cache.run_cache_teacher_probs(
                    config_path=cfg_empty,
                    checkpoints=["a.pt"],
                    output_path=tmp / "empty.npz",
                )
            with self.assertRaises(ValueError):
                teacher_cache.calibrate_active_slots_probs(
                    [np.zeros((2, 48), dtype=np.float32)],
                    [_make_chart("s", "Easy", 5, 2)],
                    active_threshold=0.5,
                )

    def test_constrained_ram_lazy_guard_enables_lazy_cache_only_when_needed(
        self,
    ) -> None:
        cfg = config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            lazy_mert_cache_size=0,
        )
        with mock.patch.object(
            teacher_cache.dataset_cache,
            "read_system_ram_gib",
            return_value=16.0,
            autospec=True,
        ):
            teacher_cache._apply_constrained_ram_lazy_guard(cfg)
        self.assertEqual(cfg.lazy_mert_cache_size, 24)

        cfg_large = config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            lazy_mert_cache_size=0,
        )
        with mock.patch.object(
            teacher_cache.dataset_cache,
            "read_system_ram_gib",
            return_value=64.0,
            autospec=True,
        ):
            teacher_cache._apply_constrained_ram_lazy_guard(cfg_large)
        self.assertEqual(cfg_large.lazy_mert_cache_size, 0)

        cfg_explicit = config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            lazy_mert_cache_size=12,
        )
        with mock.patch.object(
            teacher_cache.dataset_cache,
            "read_system_ram_gib",
            return_value=16.0,
            autospec=True,
        ):
            teacher_cache._apply_constrained_ram_lazy_guard(cfg_explicit)
        self.assertEqual(cfg_explicit.lazy_mert_cache_size, 12)

    def test_teacher_cache_blend_io_guard_error_paths(self) -> None:
        from stepcovnet.stage1 import teacher_cache_blend, teacher_cache_guard

        # blend validation errors
        with self.assertRaises(ValueError):
            teacher_cache_blend.accumulate_weighted_probs(
                None, [], 1.0, blend_mode="probs"
            )
        with self.assertRaises(ValueError):
            teacher_cache_blend.accumulate_weighted_probs(
                None, [np.zeros((2, 48))], 1.0, blend_mode="bad"
            )
        with self.assertRaises(ValueError):
            teacher_cache_blend.accumulate_weighted_probs(
                [np.zeros((2, 48))], [], 1.0, blend_mode="probs"
            )
        with self.assertRaises(ValueError):
            teacher_cache_blend.accumulate_weighted_probs(
                [np.zeros((2, 48))], [np.zeros((3, 48))], 1.0, blend_mode="probs"
            )
        # weight <= 0 returns accum unchanged
        buf = [np.zeros((2, 48), dtype=np.float64)]
        self.assertIs(
            teacher_cache_blend.accumulate_weighted_probs(buf, [np.ones((2, 48))], 0.0),
            buf,
        )
        with self.assertRaises(ValueError):
            teacher_cache_blend.finalize_blended_probs([])
        with self.assertRaises(ValueError):
            teacher_cache_blend.finalize_blended_probs(buf, blend_mode="bad")

        # calibrate_active_slots_probs: empty, total_gt_pos >= n_active, tied logits
        with self.assertRaises(ValueError):
            teacher_cache_blend.calibrate_active_slots_probs([], [])
        ch = _make_chart("p/s", "Easy", 5, 2)
        ch.slots[:] = 1.0
        cal_all = teacher_cache_blend.calibrate_active_slots_probs(
            [np.full((2, 48), 0.2, dtype=np.float32)], [ch]
        )
        self.assertGreater(cal_all.logit_bias, 0.0)
        ch_tie = _make_chart("p/t", "Easy", 5, 2)
        ch_tie.slots[:] = 0.0
        ch_tie.slots[0, 0] = 1.0
        cal_tie = teacher_cache_blend.calibrate_active_slots_probs(
            [np.full((2, 48), 0.5, dtype=np.float32)], [ch_tie]
        )
        self.assertIsInstance(cal_tie.logit_bias, float)

        # verify_cached_bundle_parity errors
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            npz_p = tmp / "b.npz"
            np.savez(
                npz_p,
                onset_probs=np.zeros((2, 48), dtype=np.float16),
                song_keys=np.array(["other/s"]),
                difficulties=np.array(["easy"]),
                meters=np.array([5], dtype=np.int32),
                n_beats=np.array([2], dtype=np.int32),
            )
            with self.assertRaises(ValueError):
                teacher_cache_blend.verify_cached_bundle_parity(
                    npz_p, [ch], [np.zeros((2, 48), dtype=np.float32)]
                )
            # 3D bundle + missing key + bad dim errors in teacher_cache_io
            npz_bad_key = tmp / "badk.npz"
            np.savez(npz_bad_key, foo=np.zeros((1, 1)))
            with self.assertRaises(ValueError):
                teacher_cache_io.load_bundle_with_parity(npz_bad_key, [ch])
            npz_3d = tmp / "b3d.npz"
            np.savez(
                npz_3d,
                probs=np.zeros((1, 2, 48), dtype=np.float16),
                targets=np.zeros((1, 2, 48), dtype=np.float16),
                song_keys=np.array(["p/s"]),
                difficulties=np.array(["easy"]),
                meters=np.array([5], dtype=np.int32),
                n_beats=np.array([2], dtype=np.int32),
            )
            aligned = teacher_cache_io.load_bundle_with_parity(npz_3d, [ch])
            self.assertEqual(len(aligned), 1)
            shells = teacher_cache_io.charts_from_teacher_bundle(npz_3d)
            self.assertEqual(len(shells), 1)
            with self.assertRaises(FileNotFoundError):
                teacher_cache_io.load_bundle_with_parity(tmp / "nope.npz", [ch])
            with self.assertRaises(FileNotFoundError):
                teacher_cache_io.charts_from_teacher_bundle(tmp / "nope.npz")

            # parse_group_spec & load_groups_manifest errors
            for bad in (
                "",
                "{bad",
                "[]",
                "a::b::c::d",
                "::ckpt",
                "cfg::",
                "cfg::c::",
                "cfg::c::x",
                "cfg::c::-1",
            ):
                with self.assertRaises(ValueError):
                    teacher_cache_io.parse_group_spec(bad)
            with self.assertRaises(FileNotFoundError):
                teacher_cache_io.load_groups_manifest(tmp / "missing.json")
            empty_g = tmp / "empty.json"
            empty_g.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                teacher_cache_io.load_groups_manifest(empty_g)
            bad_obj = tmp / "bad_obj.json"
            bad_obj.write_text('{"x": 1}', encoding="utf-8")
            with self.assertRaises(ValueError):
                teacher_cache_io.load_groups_manifest(bad_obj)

            # teacher_cache_guard: corrupt json and corrupt npz handled gracefully
            bad_cfg = tmp / "bad.json"
            bad_cfg.write_text("{corrupt", encoding="utf-8")
            bad_npz = tmp / "corrupt.npz"
            bad_npz.write_bytes(b"corrupt")
            teacher_cache_guard.validate_stage1_teacher_inputs(
                config_path=bad_cfg, input_bundles=[bad_npz]
            )
            teacher_cache_guard.validate_stage1_teacher_inputs(
                groups=[
                    f'{{"config": "{bad_cfg}", "checkpoints": ["a.pt"]}}'.replace(
                        "\\", "\\\\"
                    )
                ]
            )

            # Extra teacher_cache_io error branches
            ch_dup = _make_chart("p/s", "Easy", 5, 2)
            with self.assertRaises(ValueError):
                teacher_cache_io.build_reference_chart_index([])
            with self.assertRaises(ValueError):
                teacher_cache_io.build_reference_chart_index([ch, ch_dup])
            ch_diff = _make_chart("p/other", "Easy", 5, 2)
            with self.assertRaises(ValueError):
                teacher_cache_io.align_charts_and_predictions(
                    [ch], [ch_diff], [[np.zeros((2, 48))]], group_label="g1"
                )
            ch_nb = _make_chart("p/s", "Easy", 5, 3)
            with self.assertRaises(ValueError):
                teacher_cache_io.align_charts_and_predictions(
                    [ch], [ch_nb], [[np.zeros((3, 48))]], group_label="g1"
                )
            with self.assertRaises(ValueError):
                teacher_cache_io.align_charts_and_predictions(
                    [ch], [ch], [[]], group_label="g1"
                )
            # parse_group_spec JSON mapping errors
            for bad_j in (
                '{"checkpoints": ["a.pt"]}',
                '{"config": "c.json", "checkpoints": "a.pt"}',
                '{"config": "c.json", "checkpoints": []}',
                '{"config": "c.json", "checkpoints": ["a.pt"], "weight": -1}',
                '{"config": "c.json", "checkpoints": ["a.pt"], "checkpoint_weights": "bad"}',
                '{"config": "c.json", "checkpoints": ["a.pt"], "checkpoint_weights": [1.0]}',
            ):
                if 'checkpoint_weights": [1.0]' in bad_j:
                    spec = teacher_cache_io.parse_group_spec(bad_j)
                    self.assertEqual(spec.checkpoint_weights, (1.0,))
                else:
                    with self.assertRaises(ValueError):
                        teacher_cache_io.parse_group_spec(bad_j)
            with self.assertRaises(ValueError):
                teacher_cache_io.resolve_group_specs(groups=[], groups_json="")
            # load_bundle_with_parity: missing metadata, duplicate 3D key, bad ndim
            npz_nometa = tmp / "nometa.npz"
            np.savez(npz_nometa, probs=np.zeros((1, 2, 48)))
            with self.assertRaises(ValueError):
                teacher_cache_io.load_bundle_with_parity(npz_nometa, [ch])
            npz_dup2d = tmp / "dup2d.npz"
            np.savez(
                npz_dup2d,
                probs=np.zeros((4, 48), dtype=np.float16),
                song_keys=np.array(["p/s", "p/s"]),
                difficulties=np.array(["easy", "easy"]),
                meters=np.array([5, 5], dtype=np.int32),
                n_beats=np.array([2, 2], dtype=np.int32),
            )
            with self.assertRaises(ValueError):
                teacher_cache_io.load_bundle_with_parity(npz_dup2d, [ch])
            npz_dup3d = tmp / "dup3d.npz"
            np.savez(
                npz_dup3d,
                probs=np.zeros((2, 2, 48), dtype=np.float16),
                song_keys=np.array(["p/s", "p/s"]),
                difficulties=np.array(["easy", "easy"]),
                meters=np.array([5, 5], dtype=np.int32),
                n_beats=np.array([2, 2], dtype=np.int32),
            )
            with self.assertRaises(ValueError):
                teacher_cache_io.load_bundle_with_parity(npz_dup3d, [ch])
            npz_4d = tmp / "b4d.npz"
            np.savez(
                npz_4d,
                probs=np.zeros((1, 1, 2, 48), dtype=np.float16),
                targets=np.zeros((1, 1, 2, 48), dtype=np.float16),
                song_keys=np.array(["p/s"]),
                difficulties=np.array(["easy"]),
                meters=np.array([5], dtype=np.int32),
                n_beats=np.array([2], dtype=np.int32),
            )
            with self.assertRaises(ValueError):
                teacher_cache_io.load_bundle_with_parity(npz_4d, [ch])
            with self.assertRaises(ValueError):
                teacher_cache_io.charts_from_teacher_bundle(npz_4d)
            npz_0 = tmp / "b0.npz"
            np.savez(
                npz_0,
                targets=np.zeros((0, 48), dtype=np.float16),
                song_keys=np.array([]),
                difficulties=np.array([]),
                meters=np.array([], dtype=np.int32),
                n_beats=np.array([], dtype=np.int32),
            )
            with self.assertRaises(ValueError):
                teacher_cache_io.charts_from_teacher_bundle(npz_0)
            with self.assertRaises(ValueError):
                teacher_cache_io.charts_from_teacher_bundle(npz_nometa)
            # strip_chart_audio_payload clears _transient_loader without invoking it.
            import dataclasses

            tr_strip_calls = 0

            def _strip_tr_loader() -> np.ndarray:
                nonlocal tr_strip_calls
                tr_strip_calls += 1
                raise AssertionError("_transient_loader must not run on strip")

            ch_lazy_tr = dataclasses.replace(
                ch,
                transient_features=np.empty((0, 0, 0), dtype=np.float16),
                hold_start_slots=np.ones((2, 48), dtype=np.uint8),
                hold_end_slots=np.ones((2, 48), dtype=np.uint8),
                active_hold_slots=np.ones((2, 48), dtype=np.uint8),
                jump_slots=np.ones((2, 48), dtype=np.uint8),
                hold_dur_slots=np.full((2, 48), -100, dtype=np.int8),
                gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
            )
            ch_lazy_tr._transient_loader = _strip_tr_loader
            stripped = teacher_cache_io.strip_chart_audio_payload([ch, ch_lazy_tr])
            self.assertEqual(stripped[0].beat_audio.size, 0)
            self.assertIsNone(stripped[1].transient_features)
            self.assertIsNone(stripped[1].hold_start_slots)
            self.assertIsNone(stripped[1].hold_end_slots)
            self.assertIsNone(stripped[1].active_hold_slots)
            self.assertIsNone(stripped[1].jump_slots)
            self.assertIsNone(stripped[1].hold_dur_slots)
            self.assertEqual(stripped[1].gt_times_sec.size, 0)
            self.assertIsNone(object.__getattribute__(stripped[1], "_transient_loader"))
            self.assertEqual(tr_strip_calls, 0)

            # teacher_cache_guard extra branches (non-dict json, missing file, non-npz, npz without song_keys)
            list_cfg = tmp / "list.json"
            list_cfg.write_text("[]", encoding="utf-8")
            nokey_npz = tmp / "nokey.npz"
            np.savez(nokey_npz, foo=np.zeros((1,)))
            teacher_cache_guard.validate_stage1_teacher_inputs(
                config_path=list_cfg,
                input_bundles=["", tmp / "missing.json", nokey_npz],
            )
            teacher_cache_guard.validate_stage1_teacher_inputs(
                config_path=tmp / "does_not_exist.json"
            )
            # load_bundle_with_parity with explicit chart_offsets & run_input_bundles_blend empty charts
            npz_off = tmp / "off.npz"
            np.savez(
                npz_off,
                probs=np.zeros((2, 48), dtype=np.float16),
                song_keys=np.array(["p/s"]),
                difficulties=np.array(["easy"]),
                meters=np.array([5], dtype=np.int32),
                n_beats=np.array([2], dtype=np.int32),
                chart_offsets=np.array([0, 2], dtype=np.int64),
            )
            self.assertEqual(
                len(teacher_cache_io.load_bundle_with_parity(npz_off, [ch])), 1
            )
            # Mismatched chart keys vs ref_charts covers teacher_cache_io.py:422-424
            with self.assertRaises(ValueError):
                teacher_cache_io.load_bundle_with_parity(npz_off, [ch_diff])
            cfg_b = tmp / "cfg_b.json"
            cfg_b.write_text(
                json.dumps({"dataset": {"training_index_path": "x.json"}}),
                encoding="utf-8",
            )
            # teacher_cache.py:249 (cuda empty_cache), 291 (empty group_charts), 417 (bad blend_mode)
            with self.assertRaises(ValueError):
                teacher_cache.run_cache_teacher_probs(
                    config_path=cfg_b,
                    split="val",
                    checkpoints=["a.pt"],
                    output_path=tmp / "o.npz",
                    blend_mode="bad",
                )
            with (
                mock.patch.object(
                    teacher_cache.datasets,
                    "load_split_charts",
                    return_value=[],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                teacher_cache.run_cache_teacher_probs(
                    config_path="",
                    split="val",
                    groups=[f"{cfg_b}::a.pt"],
                    output_path=tmp / "o.npz",
                    device="cpu",
                )
            with (
                mock.patch.object(
                    teacher_cache.torch.cuda, "empty_cache", autospec=True
                ) as spy_ec,
                mock.patch.object(
                    teacher_cache.runtime,
                    "resolve_device",
                    return_value=torch.device("cuda", 0),
                    autospec=True,
                ),
                mock.patch.object(
                    teacher_cache,
                    "load_stage1_model",
                    return_value=torch.nn.Linear(2, 2),
                    autospec=True,
                ),
                mock.patch.object(
                    teacher_cache.evaluation,
                    "predict_charts_slots_and_holds",
                    return_value=([np.zeros((2, 48), dtype=np.float32)], None, None),
                    autospec=True,
                ),
            ):
                teacher_cache._score_and_accumulate_checkpoints(
                    ["a.pt"],
                    [1.0],
                    [ch],
                    accum=None,
                    blend_mode="probs",
                    dataset_cfg=config.ItgptDatasetConfig(training_index_path="x.json"),
                    target_device=torch.device("cuda", 0),
                    amp_dtype=None,
                    batch_size=1,
                )
                spy_ec.assert_called_once()
            # teacher_cache_blend.py:134 (len mismatch), 418 (missing chart), 421 (shape mismatch), 474 (ref skip)
            with self.assertRaises(ValueError):
                teacher_cache_blend.accumulate_weighted_probs(
                    [np.zeros((2, 48))],
                    [np.zeros((2, 48)), np.zeros((2, 48))],
                    1.0,
                )
            with (
                mock.patch.object(
                    teacher_cache_blend.teacher_loader,
                    "align_teacher_probs_to_charts",
                    return_value=([None], 1),
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                teacher_cache_blend.verify_cached_bundle_parity(
                    npz_off, [ch], [np.zeros((2, 48), dtype=np.float32)]
                )
            with (
                mock.patch.object(
                    teacher_cache_blend.teacher_loader,
                    "align_teacher_probs_to_charts",
                    return_value=([np.zeros((3, 48), dtype=np.float32)], 1),
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                teacher_cache_blend.verify_cached_bundle_parity(
                    npz_off, [ch], [np.zeros((2, 48), dtype=np.float32)]
                )
            # Pre-cal with inactive_max_err > 0 & reference_npz_path with None aligned ref
            with (
                mock.patch.object(
                    teacher_cache_blend.teacher_loader,
                    "load_teacher_probs_bundle",
                    return_value={},
                    autospec=True,
                ),
                mock.patch.object(
                    teacher_cache_blend.teacher_loader,
                    "align_teacher_probs_to_charts",
                    side_effect=[
                        ([np.full((2, 48), 0.25, dtype=np.float16)], 1),
                        ([None], 0),
                    ],
                    autospec=True,
                ),
            ):
                ver = teacher_cache_blend.verify_cached_bundle_parity(
                    npz_off,
                    [ch],
                    [np.full((2, 48), 0.25, dtype=np.float32)],
                    pre_calibration_probs=[np.zeros((2, 48), dtype=np.float32)],
                    reference_npz_path=npz_off,
                )
                self.assertGreater(float(ver["inactive_slot_max_abs_diff"]), 0.0)
            # teacher_cache_blend.py:300->332 (n_active==0), 333->342 (logit_bias==0.0), 431->443 (all active)
            import dataclasses

            ch_no_pos = dataclasses.replace(
                ch, slots=np.zeros((2, 48), dtype=np.float32)
            )
            cal_none = teacher_cache_blend.calibrate_active_slots_probs(
                [np.zeros((2, 48), dtype=np.float32)],
                [ch_no_pos],
                active_threshold=1e-4,
            )
            self.assertEqual(cal_none.n_active_slots, 0)
            cal_zero_bias = teacher_cache_blend.calibrate_active_slots_probs(
                [np.full((2, 48), 0.2, dtype=np.float32)],
                [ch_no_pos],
                active_threshold=1e-4,
            )
            self.assertEqual(cal_zero_bias.logit_bias, 0.0)
            with (
                mock.patch.object(
                    teacher_cache_blend.teacher_loader,
                    "load_teacher_probs_bundle",
                    return_value={},
                    autospec=True,
                ),
                mock.patch.object(
                    teacher_cache_blend.teacher_loader,
                    "align_teacher_probs_to_charts",
                    return_value=([np.full((2, 48), 0.5, dtype=np.float16)], 1),
                    autospec=True,
                ),
            ):
                ver_all_act = teacher_cache_blend.verify_cached_bundle_parity(
                    npz_off,
                    [ch],
                    [np.full((2, 48), 0.5, dtype=np.float32)],
                    pre_calibration_probs=[np.full((2, 48), 0.5, dtype=np.float32)],
                )
                self.assertEqual(float(ver_all_act["inactive_slot_max_abs_diff"]), 0.0)
            # Duplicate chart_offsets=True covered above; also bad JSON non-dict via parse_group_spec
            with self.assertRaises(ValueError):
                teacher_cache_io.parse_group_spec(
                    '{"config": "c", "checkpoints": ["a.pt"], "weight": "bad"}'
                )
            # run_input_bundles_blend empty loaded charts raises ValueError
            cfg_b = tmp / "cfg_b.json"
            cfg_b.write_text(
                json.dumps({"dataset": {"training_index_path": "x.json"}}),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    teacher_cache_io.datasets,
                    "load_split_charts",
                    return_value=[],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                teacher_cache_io.run_input_bundles_blend(
                    input_bundles=[npz_off],
                    config_path=cfg_b,
                    split="val",
                    weights=[1.0],
                    blend_mode="probs",
                )

    def test_streaming_checkpoint_accumulation_frees_preds_and_bit_exact(self) -> None:
        import weakref

        class _WeakArray(np.ndarray):
            pass

        charts = [
            _make_chart("pack/s0", "Easy", 5, 8, seed=1),
            _make_chart("pack/s1", "Hard", 9, 10, seed=2),
        ]
        rng = np.random.default_rng(42)
        raw_preds = [
            [
                rng.uniform(0.01, 0.99, size=(8, 48)).astype(np.float32),
                rng.uniform(0.01, 0.99, size=(10, 48)).astype(np.float32),
            ]
            for _ in range(3)
        ]
        weights = [0.2, 0.3, 0.5]
        refs: list[weakref.ReferenceType[_WeakArray]] = []
        call_idx = 0

        def _fake_predict(_model, _chs, **_kw):
            nonlocal call_idx
            # Every previous checkpoint's prediction buffers must already be freed.
            for r in refs:
                self.assertIsNone(r())
            cur = [arr.copy().view(_WeakArray) for arr in raw_preds[call_idx]]
            refs.extend(weakref.ref(a) for a in cur)
            call_idx += 1
            return cur, None, None

        for blend_mode in ("probs", "logits"):
            refs.clear()
            call_idx = 0
            with (
                mock.patch.object(
                    teacher_cache,
                    "load_stage1_model",
                    return_value=torch.nn.Linear(2, 2),
                    autospec=True,
                ),
                mock.patch.object(
                    teacher_cache.evaluation,
                    "predict_charts_slots_and_holds",
                    side_effect=_fake_predict,
                    autospec=True,
                ),
            ):
                accum = teacher_cache._score_and_accumulate_checkpoints(
                    ["c1.pt", "c2.pt", "c3.pt"],
                    weights,
                    charts,
                    accum=None,
                    blend_mode=blend_mode,
                    dataset_cfg=config.ItgptDatasetConfig(training_index_path="x.json"),
                    target_device=torch.device("cpu"),
                    amp_dtype=None,
                    batch_size=2,
                )
            for r in refs:
                self.assertIsNone(r())
            got = teacher_cache.teacher_cache_blend.finalize_blended_probs(
                accum, blend_mode=blend_mode
            )
            expected = teacher_cache.blend_per_chart_probs(
                raw_preds, weights, blend_mode=blend_mode
            )
            for g, e in zip(got, expected, strict=True):
                np.testing.assert_array_equal(g, e)
