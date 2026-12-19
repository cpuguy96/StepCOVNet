from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets, trainers
from stepcovnet.stage1 import teacher_cache as cache_script
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models


def _synthetic_mert_chart(
    song_key: str,
    difficulty: str,
    meter: int,
    n_beats: int,
    *,
    feature_dim: int = 16,
    seed: int = 0,
) -> ddcl_datasets.DdclChart:
    rng = np.random.default_rng(seed)
    beat_audio = rng.standard_normal(
        (n_beats, constants.CNN_FRAMES_OUT, feature_dim)
    ).astype(np.float16)
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 0] = float(meter)
    stream[:, 1] = 145.0
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[::2, 0] = 1.0
    slots[1::4, 24] = 1.0
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=meter,
        beat_audio=beat_audio,
        stream=stream,
        slots=slots,
        memlen=0,
    )


class CacheStage1TeacherProbsTest(unittest.TestCase):
    def test_resolve_blend_weights_and_blend_per_chart_probs(self) -> None:
        self.assertEqual(cache_script.resolve_blend_weights(2, None), [0.5, 0.5])
        w = cache_script.resolve_blend_weights(2, [3.0, 1.0])
        self.assertAlmostEqual(w[0], 0.75)
        self.assertAlmostEqual(w[1], 0.25)

        for bad_args in (
            (0, None),
            (2, [1.0]),
            (2, [-0.1, 1.0]),
            (2, [0.0, 0.0]),
        ):
            with self.assertRaises(ValueError):
                cache_script.resolve_blend_weights(*bad_args)

        p1 = [np.array([[0.2, 0.8]], dtype=np.float32)]
        p2 = [np.array([[0.6, 0.4]], dtype=np.float32)]
        prob_blend = cache_script.blend_per_chart_probs(
            [p1, p2], [0.25, 0.75], blend_mode="probs"
        )
        np.testing.assert_allclose(prob_blend[0], [[0.5, 0.5]], atol=1e-6)

        logit_blend = cache_script.blend_per_chart_probs(
            [p1, p2], [0.5, 0.5], blend_mode="logits"
        )
        # 0.5 * logit(0.2) + 0.5 * logit(0.8) == 0 -> sigmoid(0) == 0.5
        np.testing.assert_allclose(
            logit_blend[0],
            [
                [
                    1.0
                    / (1.0 + np.exp(-0.5 * (np.log(0.2 / 0.8) + np.log(0.6 / 0.4)))),
                    1.0
                    / (1.0 + np.exp(-0.5 * (np.log(0.8 / 0.2) + np.log(0.4 / 0.6)))),
                ]
            ],
            atol=1e-5,
        )

        with self.assertRaises(ValueError):
            cache_script.blend_per_chart_probs([], [])
        with self.assertRaises(ValueError):
            cache_script.blend_per_chart_probs([p1], [0.5, 0.5])
        with self.assertRaises(ValueError):
            cache_script.blend_per_chart_probs([p1, p2], [0.5, 0.5], blend_mode="bad")
        with self.assertRaises(ValueError):
            cache_script.blend_per_chart_probs([p1, [p2[0], p2[0]]], [0.5, 0.5])

    def test_end_to_end_multi_family_cache_and_teacher_bundle_roundtrip(self) -> None:
        torch.manual_seed(0)
        charts = [
            _synthetic_mert_chart("pack/song_a", "Easy", 6, 20, seed=1),
            _synthetic_mert_chart("pack/song_a", "Hard", 11, 35, seed=2),
            _synthetic_mert_chart("pack/song_b", "Challenge", 13, 64, seed=3),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_path = tmp / "cfg.json"
            exp_cfg = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(tmp / "idx.json"),
                    data_root=str(tmp),
                    max_beats=128,
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    mert_cache_dtype="float16",
                ),
                model=config.ItgptModelConfig(
                    d_model=32,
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
            cfg_path.write_text(json.dumps(exp_cfg.as_dict()), encoding="utf-8")

            # Checkpoint 1: baseline ItgptPlacementModel
            m1 = models.build_itgpt_placement_model(
                d_model=32,
                n_heads=4,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                max_beats=128,
                audio_feature_type="mert",
                n_frames_per_beat=constants.CNN_FRAMES_OUT,
                feature_dim=16,
            )
            ckpt1 = tmp / "arm1.pt"
            trainers.save_checkpoint(m1, ckpt1)

            # Checkpoint 2: Stage1SubBeatUNetBiGRU from arch_families.py
            m2 = arch_families.Stage1SubBeatUNetBiGRU(
                d_sub24=16,
                d_sub6=24,
                d_beat=32,
                gru_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                cond_dim=8,
                feature_dim=16,
            )
            ckpt2 = tmp / "unet_bigru.pt"
            torch.save(
                {"model_config": m2.model_config(), "state_dict": m2.state_dict()},
                ckpt2,
            )

            out_probs_npz = tmp / "teacher_probs.npz"
            out_logits_npz = tmp / "teacher_logits.npz"
            summary_json = tmp / "summary.json"

            with mock.patch.object(
                datasets, "load_split_charts", autospec=True, return_value=charts
            ):
                report_p = cache_script.run_cache_teacher_probs(
                    config_path=cfg_path,
                    checkpoints=[ckpt1, ckpt2],
                    weights=[0.6, 0.4],
                    blend_mode="probs",
                    batch_size=2,
                    device="cpu",
                    precision="fp32",
                    output_path=out_probs_npz,
                )
                report_l = cache_script.run_cache_teacher_probs(
                    config_path=cfg_path,
                    checkpoints=[ckpt1, ckpt2],
                    weights=[0.6, 0.4],
                    blend_mode="logits",
                    batch_size=2,
                    device="cpu",
                    precision="fp32",
                    output_path=out_logits_npz,
                    val_verify_npz=str(out_probs_npz),
                    summary_json=str(summary_json),
                )

            self.assertTrue(out_probs_npz.is_file())
            self.assertTrue(out_logits_npz.is_file())
            self.assertTrue(summary_json.is_file())
            self.assertEqual(report_p["matched_charts"], 3)
            self.assertEqual(report_p["total_beats"], 20 + 35 + 64)
            self.assertLess(float(report_p["fp16_roundtrip_max_abs_diff"]), 1e-3)
            self.assertIn("reference_verify", report_l)
            summary_obj = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertEqual(summary_obj["blend_mode"], "logits")

            # Verify direct compatibility with trainers.load_teacher_probs_bundle & align.
            bundle = trainers.load_teacher_probs_bundle(out_probs_npz)
            aligned, matched = trainers.align_teacher_probs_to_charts(charts, bundle)
            self.assertEqual(matched, 3)
            for chart, arr in zip(charts, aligned, strict=True):
                assert arr is not None
                self.assertEqual(arr.dtype, np.float16)
                self.assertEqual(arr.shape, (chart.n_beats, constants.N_SLOTS))

            # Verify CLI main() and error guards.
            cli_out = tmp / "cli_teacher.npz"
            argv = [
                "cache_stage1_teacher_probs.py",
                "--config",
                str(cfg_path),
                "--checkpoints",
                str(ckpt1),
                "--output",
                str(cli_out),
                "--device",
                "cpu",
                "--precision",
                "fp32",
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    datasets, "load_split_charts", autospec=True, return_value=charts
                ),
            ):
                cache_script.main()
            self.assertTrue(cli_out.is_file())

            with self.assertRaises(ValueError):
                cache_script.run_cache_teacher_probs(
                    config_path=cfg_path,
                    checkpoints=[ckpt1],
                    output_path=cli_out,
                    batch_size=0,
                )
            with (
                mock.patch.object(
                    datasets, "load_split_charts", autospec=True, return_value=[]
                ),
                self.assertRaises(ValueError),
            ):
                cache_script.run_cache_teacher_probs(
                    config_path=cfg_path,
                    checkpoints=[ckpt1],
                    output_path=cli_out,
                )

    def test_stage1_teacher_cache_ood_firewall_and_atomic_write(self) -> None:
        from stepcovnet.e2e_eval import ood_firewall
        from stepcovnet.stage1 import evaluation

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bad_cfg = tmp / "id_wrapper.json"
            bad_cfg.write_text(
                json.dumps(
                    {
                        "dataset": {
                            "training_index_path": "data/ood_multigenre/training_index_clean.json"
                        }
                    }
                ),
                encoding="utf-8",
            )
            groups_json = tmp / "groups.json"
            groups_json.write_text(
                json.dumps(
                    [
                        {
                            "config": str(bad_cfg),
                            "checkpoints": [str(tmp / "c.pt")],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            # --config with embedded OOD manifest
            with self.assertRaises(ood_firewall.BlindOODFirewallError):
                cache_script.run_cache_teacher_probs(
                    config_path=bad_cfg,
                    checkpoints=[tmp / "c.pt"],
                    output_path=tmp / "out.npz",
                )
            # --input_bundles with embedded OOD song_key inside ID-named file
            ood_chart = _synthetic_mert_chart(
                "final_data/cute_secret_song", "Hard", 10, 12, seed=5
            )
            ood_bundle = evaluation.save_val_probs_npz(
                tmp / "id_named_bundle.npz",
                [ood_chart],
                [np.full((12, constants.N_SLOTS), 0.1, dtype=np.float32)],
            )
            with self.assertRaises(ood_firewall.BlindOODFirewallError):
                cache_script.run_cache_teacher_probs(
                    input_bundles=[ood_bundle],
                    output_path=tmp / "out.npz",
                )
            # --config with bare-string extra_sources and non-list sequence field
            bare_extra_cfg = tmp / "bare_extra.json"
            bare_extra_cfg.write_text(
                json.dumps(
                    {
                        "dataset": {
                            "include_bundles": "not_a_list",
                            "extra_sources": ["data/ood_multigenre/index.json"],
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ood_firewall.BlindOODFirewallError):
                cache_script.run_cache_teacher_probs(
                    config_path=bare_extra_cfg,
                    checkpoints=[tmp / "c.pt"],
                    output_path=tmp / "out.npz",
                )
            # --group pointing to OOD config
            with self.assertRaises(ood_firewall.BlindOODFirewallError):
                cache_script.run_cache_teacher_probs(
                    groups=[f"{bad_cfg}::{tmp / 'c.pt'}"],
                    output_path=tmp / "out.npz",
                )
            # --groups_json pointing to OOD config
            with self.assertRaises(ood_firewall.BlindOODFirewallError):
                cache_script.run_cache_teacher_probs(
                    groups_json=groups_json,
                    output_path=tmp / "out.npz",
                )
            # Atomic write leaves no stray .tmp.npz on os.replace failure.
            clean_chart = _synthetic_mert_chart(
                "final_data/clean_song", "Hard", 10, 12, seed=6
            )
            with (
                mock.patch.object(
                    pathlib.Path,
                    "replace",
                    side_effect=OSError("disk full"),
                    autospec=True,
                ),
                self.assertRaises(OSError),
            ):
                evaluation.save_val_probs_npz(
                    tmp / "atomic_fail.npz",
                    [clean_chart],
                    [np.full((12, constants.N_SLOTS), 0.1, dtype=np.float32)],
                )
            self.assertEqual(list(tmp.glob("*.tmp.npz")), [])

    def test_stage1_teacher_cache_blocks_ood_song_key_before_scoring(self) -> None:
        from stepcovnet.e2e_eval import ood_firewall

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_path = tmp / "id_cfg.json"
            exp_cfg = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(tmp / "idx.json"),
                    data_root=str(tmp),
                    max_beats=64,
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    mert_cache_dtype="float16",
                ),
                model=config.ItgptModelConfig(
                    d_model=16, n_heads=2, n_enc_layers=1, cnn_hidden=4
                ),
                run=config.ItgptRunConfig(
                    epoch=1, steps_per_epoch=1, model_output_dir=str(tmp / "out")
                ),
            )
            cfg_path.write_text(json.dumps(exp_cfg.as_dict()), encoding="utf-8")
            ood_chart = _synthetic_mert_chart(
                "final_data/cute_secret_song", "Hard", 10, 12, seed=9
            )
            out_npz = tmp / "should_not_exist.npz"
            with (
                mock.patch.object(
                    datasets,
                    "load_split_charts",
                    autospec=True,
                    return_value=[ood_chart],
                ),
                mock.patch.object(
                    cache_script,
                    "load_stage1_model",
                    autospec=True,
                ) as spy_load,
                self.assertRaises(ood_firewall.BlindOODFirewallError),
            ):
                cache_script.run_cache_teacher_probs(
                    config_path=cfg_path,
                    checkpoints=[tmp / "id_ckpt.pt"],
                    output_path=out_npz,
                    device="cpu",
                    precision="fp32",
                )
            self.assertEqual(spy_load.call_count, 0)
            self.assertFalse(out_npz.exists())
