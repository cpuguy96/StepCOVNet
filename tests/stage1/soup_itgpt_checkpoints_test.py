from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, soup, trainers
from stepcovnet.stage1 import soup_cli as soup_script
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.models.families import itgpt_v2 as models_v2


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
    ).astype(np.float32)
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


def _make_small_v2(
    *,
    d_model: int = 16,
    d_skip: int = 8,
    fill_offset: float = 0.0,
) -> arch_families.ItgptPlacementV2:
    torch.manual_seed(0)
    model = arch_families.ItgptPlacementV2(
        d_model=d_model,
        n_heads=2,
        n_enc_layers=1,
        cnn_hidden=4,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        cond_dim=8,
        d_skip=d_skip,
        max_beats=constants.CHUNK_ALIGN,
        feature_dim=16,
    )
    if fill_offset != 0.0:
        with torch.no_grad():
            for param in model.parameters():
                param.add_(fill_offset)
    return model


class SoupItgptCheckpointsTest(unittest.TestCase):
    """Tests for same-trajectory Stage-1 checkpoint weight souping."""

    def test_resolve_weights_and_average_state_dicts_float32_dtypes(self) -> None:
        self.assertEqual(soup_script.resolve_soup_weights(3, None), [1.0 / 3.0] * 3)
        norm_w = soup_script.resolve_soup_weights(2, [3.0, 1.0])
        self.assertAlmostEqual(norm_w[0], 0.75)
        self.assertAlmostEqual(norm_w[1], 0.25)

        for n_ckpts, bad_w in (
            (0, None),
            (2, [1.0]),
            (2, [-0.1, 1.0]),
            (2, [float("nan"), 1.0]),
            (2, [0.0, 0.0]),
        ):
            with self.assertRaises(ValueError):
                soup_script.resolve_soup_weights(n_ckpts, bad_w)

        sd1 = {
            "w32": torch.tensor([1.0, 3.0], dtype=torch.float32),
            "w16": torch.tensor([2.0, 6.0], dtype=torch.float16),
            "idx": torch.tensor([3, 7], dtype=torch.long),
        }
        sd2 = {
            "w32": torch.tensor([5.0, 7.0], dtype=torch.float32),
            "w16": torch.tensor([6.0, 2.0], dtype=torch.float16),
            "idx": torch.tensor([3, 7], dtype=torch.long),
        }
        avg_u = soup_script.average_state_dicts([sd1, sd2])
        self.assertEqual(avg_u["w32"].dtype, torch.float32)
        self.assertEqual(avg_u["w16"].dtype, torch.float16)
        self.assertEqual(avg_u["idx"].dtype, torch.long)
        torch.testing.assert_close(avg_u["w32"], torch.tensor([3.0, 5.0]))
        torch.testing.assert_close(
            avg_u["w16"], torch.tensor([4.0, 4.0], dtype=torch.float16)
        )
        torch.testing.assert_close(avg_u["idx"], torch.tensor([3, 7], dtype=torch.long))

        avg_w = soup_script.average_state_dicts([sd1, sd2], weights=[0.25, 0.75])
        torch.testing.assert_close(avg_w["w32"], torch.tensor([4.0, 6.0]))

        with self.assertRaises(ValueError):
            soup_script.average_state_dicts([])
        with self.assertRaises(ValueError):
            soup_script.average_state_dicts([sd1, {"w32": sd2["w32"]}])
        with self.assertRaises(ValueError):
            soup_script.average_state_dicts([sd1, {**sd2, "w32": torch.zeros(3)}])
        with self.assertRaises(ValueError):
            soup_script.average_state_dicts(
                [sd1, {**sd2, "w32": torch.tensor([1, 2], dtype=torch.long)}]
            )

    def test_soup_uniform_weighted_metadata_and_load_placement_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            m0 = _make_small_v2(fill_offset=0.0)
            m1 = _make_small_v2(fill_offset=0.2)
            m2 = _make_small_v2(fill_offset=0.4)

            p0 = tmp / "best_slot_f1.pt"
            p1 = tmp / "best.pt"
            p2 = tmp / "last.pt"
            trainers.save_checkpoint(
                m0, p0, extra={"epoch": 12, "extra_state": {"ema_step": 100}}
            )
            trainers.save_checkpoint(m1, p1, extra={"epoch": 14})
            trainers.save_checkpoint(m2, p2, extra={"epoch": 16})

            soup_u_pt = tmp / "soup_uniform.pt"
            summary_u = soup_script.soup_itgpt_checkpoints([p0, p1, p2], soup_u_pt)
            self.assertEqual(summary_u["model_arch"], constants.MODEL_ARCH_ITGPT_V2)
            self.assertEqual(summary_u["soup_mode"], "uniform")
            self.assertTrue(summary_u["preserved_extra_state"])
            self.assertEqual(summary_u["source_epochs"], [12, 14, 16])

            reloaded_u = trainers.load_placement_model(soup_u_pt, device="cpu")
            self.assertEqual(reloaded_u.model_config(), m0.model_config())
            raw_u = torch.load(soup_u_pt, map_location="cpu", weights_only=False)
            self.assertEqual(raw_u["extra_state"], {"ema_step": 100})
            self.assertEqual(raw_u["ref_epoch"], 12)
            self.assertEqual(raw_u["soup_mode"], "uniform")
            for k, t0 in m0.state_dict().items():
                if t0.is_floating_point():
                    ref = (
                        t0.float()
                        + m1.state_dict()[k].float()
                        + m2.state_dict()[k].float()
                    ) / 3.0
                    torch.testing.assert_close(
                        reloaded_u.state_dict()[k],
                        ref.to(t0.dtype),
                        atol=1e-6,
                        rtol=1e-6,
                    )

            # Weighted soup + legacy 'itgpt' arch verification.
            leg0 = models.build_itgpt_placement_model(
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                max_beats=constants.CHUNK_ALIGN,
                audio_feature_type="mert",
                n_frames_per_beat=constants.CNN_FRAMES_OUT,
                feature_dim=16,
            )
            leg1 = models.build_itgpt_placement_model(
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                max_beats=constants.CHUNK_ALIGN,
                audio_feature_type="mert",
                n_frames_per_beat=constants.CNN_FRAMES_OUT,
                feature_dim=16,
            )
            with torch.no_grad():
                for p in leg1.parameters():
                    p.copy_(torch.ones_like(p))
            lp0 = tmp / "leg0.pt"
            lp1 = tmp / "leg1.pt"
            trainers.save_checkpoint(leg0, lp0)
            trainers.save_checkpoint(leg1, lp1)
            soup_w_pt = tmp / "soup_weighted.pt"
            summary_w = soup_script.soup_itgpt_checkpoints(
                [lp0, lp1], soup_w_pt, weights=[0.75, 0.25]
            )
            self.assertEqual(summary_w["model_arch"], constants.MODEL_ARCH_ITGPT)
            self.assertEqual(summary_w["soup_mode"], "weighted")
            reloaded_w = trainers.load_placement_model(soup_w_pt, device="cpu")
            for k, t0 in leg0.state_dict().items():
                if t0.is_floating_point():
                    ref = 0.75 * t0.float() + 0.25 * leg1.state_dict()[k].float()
                    torch.testing.assert_close(
                        reloaded_w.state_dict()[k],
                        ref.to(t0.dtype),
                        atol=1e-6,
                        rtol=1e-6,
                    )

    def test_soup_rejects_mismatched_arch_config_shapes_and_bad_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            m_v2 = _make_small_v2(d_model=16, d_skip=8)
            m_v2_wide = _make_small_v2(d_model=32, d_skip=8)
            m_conf = arch_families.Stage1Conformer(
                d_model=16,
                n_heads=2,
                n_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                drop_path_rate=0.0,
                cond_dim=8,
                d_skip=8,
                feature_dim=16,
            )
            p_v2 = tmp / "v2.pt"
            p_v2_wide = tmp / "v2_wide.pt"
            p_conf = tmp / "conf.pt"
            trainers.save_checkpoint(m_v2, p_v2)
            trainers.save_checkpoint(m_v2_wide, p_v2_wide)
            trainers.save_checkpoint(m_conf, p_conf)

            out = tmp / "bad.pt"
            with self.assertRaises(ValueError):
                soup_script.soup_itgpt_checkpoints([p_v2], out)
            with self.assertRaises(ValueError):
                soup_script.soup_itgpt_checkpoints([p_v2, p_conf], out)
            with self.assertRaises(ValueError):
                soup_script.soup_itgpt_checkpoints([p_v2, p_v2_wide], out)
            with self.assertRaises(ValueError):
                soup_script.soup_itgpt_checkpoints([p_v2, p_v2], out, run_eval=True)

            # Corrupt shape inside matching model_config checkpoint.
            p_corrupt = tmp / "corrupt.pt"
            payload = torch.load(p_v2, map_location="cpu", weights_only=False)
            first_key = next(iter(payload["state_dict"]))
            payload["state_dict"][first_key] = torch.zeros(1)
            torch.save(payload, p_corrupt)
            with self.assertRaises(ValueError):
                soup_script.soup_itgpt_checkpoints([p_v2, p_corrupt], out)

            # Invalid checkpoint payload.
            p_invalid = tmp / "invalid.pt"
            torch.save({"foo": "bar"}, p_invalid)
            with self.assertRaises(ValueError):
                soup_script.soup_itgpt_checkpoints([p_v2, p_invalid], out)

            # Mismatched --config model_arch.
            bad_cfg_path = tmp / "bad_cfg.json"
            bad_exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(tmp / "idx.json"),
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    model_arch=constants.MODEL_ARCH_CONFORMER,
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                ),
            )
            bad_cfg_path.write_text(json.dumps(bad_exp.as_dict()), encoding="utf-8")
            with self.assertRaises(ValueError):
                soup_script.soup_itgpt_checkpoints(
                    [p_v2, p_v2], out, config_path=bad_cfg_path
                )

    def test_cli_end_to_end_eval_grounding_breakdown_val_probs_and_report(
        self,
    ) -> None:
        charts = [
            _synthetic_mert_chart("pack/song_a", "Hard", 8, 16, seed=1),
            _synthetic_mert_chart("pack/song_b", "Challenge", 11, 20, seed=2),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            m0 = _make_small_v2(fill_offset=0.0)
            m1 = _make_small_v2(fill_offset=0.1)
            p0 = tmp / "best_slot_f1.pt"
            p1 = tmp / "best.pt"
            trainers.save_checkpoint(m0, p0, extra={"epoch": 5})
            trainers.save_checkpoint(m1, p1, extra={"epoch": 6})

            cfg_path = tmp / "exp.json"
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(tmp / "idx.json"),
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    model_arch=constants.MODEL_ARCH_ITGPT_V2,
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    subbeat_skip_dim=8,
                ),
            )
            cfg_path.write_text(json.dumps(exp.as_dict()), encoding="utf-8")

            soup_pt = tmp / "soup.pt"
            val_probs_npz = tmp / "val_probs_soup.npz"
            report_json = tmp / "soup_report.json"

            with mock.patch.object(
                soup_script.datasets,
                "load_split_charts",
                autospec=True,
                return_value=charts,
            ):
                rc = soup_script.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--checkpoints",
                        str(p0),
                        str(p1),
                        "--output",
                        str(soup_pt),
                        "--eval",
                        "--diagnose_grounding",
                        "--error_breakdown",
                        "--save_val_probs",
                        str(val_probs_npz),
                        "--device",
                        "cpu",
                        "--batch_size",
                        "2",
                        "--self_cond_passes",
                        "2",
                        "--self_cond_mask_ratio",
                        "0.30",
                        "--self_cond_blend",
                        "0.80",
                        "--report_json",
                        str(report_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(soup_pt.is_file())
            self.assertTrue(val_probs_npz.is_file())
            self.assertTrue(report_json.is_file())

            with np.load(val_probs_npz, allow_pickle=False) as zf:
                self.assertIn("onset_probs", zf)
                self.assertEqual(zf["onset_probs"].dtype, np.float16)

            report = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertEqual(report["model_arch"], constants.MODEL_ARCH_ITGPT_V2)
            self.assertEqual(report["soup_mode"], "uniform")
            self.assertIn("eval", report)
            self.assertIn("f1_at_05", report["eval"])
            self.assertIn("grounding", report)
            self.assertIn("slot_f1_drop_shuffle", report["grounding"])
            self.assertIn("error_breakdown", report)
            self.assertEqual(report["val_probs_path"], str(val_probs_npz))

    def test_soup_validation_errors_and_cli_gpu_guard(self) -> None:
        from stepcovnet.stage1 import soup_cli

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            p_retired = tmp / "retired.pt"
            torch.save(
                {
                    "model_config": {"early_film": True},
                    "state_dict": {"a": torch.zeros(1)},
                },
                p_retired,
            )
            with self.assertRaises(ValueError):
                soup.load_raw_itgpt_payload(p_retired)

            p_nontensor = tmp / "nontensor.pt"
            torch.save({"model_config": {}, "state_dict": {"a": "bad"}}, p_nontensor)
            with self.assertRaises(ValueError):
                soup.load_raw_itgpt_payload(p_nontensor)

        ref = {"a": torch.zeros(2), "i": torch.zeros(2, dtype=torch.int64)}
        diff_keys = {"b": torch.zeros(2), "i": torch.zeros(2, dtype=torch.int64)}
        diff_kind = {
            "a": torch.zeros(2, dtype=torch.int64),
            "i": torch.zeros(2, dtype=torch.int64),
        }
        diff_int = {"a": torch.zeros(2), "i": torch.zeros(2, dtype=torch.int32)}
        for bad_sd in (diff_keys, diff_kind, diff_int):
            with self.assertRaises(ValueError):
                soup.validate_soup_compatibility(
                    "itgpt",
                    {},
                    ref,
                    "itgpt",
                    {},
                    bad_sd,
                    ref_path=pathlib.Path("a"),
                    other_path=pathlib.Path("b"),
                )

        # CLI GPU guard when eval=True and device=auto
        with (
            mock.patch.object(
                soup_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True
            ) as spy_gpu,
            mock.patch.object(
                soup_cli,
                "soup_itgpt_checkpoints",
                return_value={
                    "model_arch": "itgpt",
                    "soup_mode": "uniform",
                    "soup_sources": ["a", "b"],
                    "soup_weights": [0.5, 0.5],
                    "output_path": "o.pt",
                },
                autospec=True,
            ),
        ):
            rc = soup_cli.main(
                [
                    "--checkpoints",
                    "a.pt",
                    "b.pt",
                    "--output",
                    "o.pt",
                    "--eval",
                    "--config",
                    "c.json",
                ]
            )
            self.assertEqual(rc, 0)
            spy_gpu.assert_called_once()

        # Zero weight entry in average_state_dicts (191->190) & beat_hmm_params propagated from 2nd ckpt (278-281)
        sd_a = {"w": torch.ones(2)}
        sd_b = {"w": torch.full((2,), 5.0)}
        avg = soup.average_state_dicts([sd_a, sd_b], weights=[0.0, 1.0])
        torch.testing.assert_close(avg["w"], sd_b["w"])
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            m0 = models_v2.ItgptPlacementV2(
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                d_skip=8,
                feature_dim=16,
            )
            p_a = tmp / "a.pt"
            p_b = tmp / "b.pt"
            out_s = tmp / "s.pt"
            torch.save(
                {"model_config": m0.model_config(), "state_dict": m0.state_dict()}, p_a
            )
            hmm_p = (
                np.zeros((2, 48), dtype=np.float32),
                np.zeros((2,), dtype=np.float64),
                np.zeros((2, 2), dtype=np.float64),
            )
            from stepcovnet.stage1.trainers import checkpoints as ckpt_mod

            torch.save(
                {
                    "model_config": m0.model_config(),
                    "state_dict": m0.state_dict(),
                    "beat_hmm_params": ckpt_mod.serialize_beat_hmm_params(hmm_p),
                },
                p_b,
            )
            soup.soup_itgpt_checkpoints([p_a, p_b], out_s)
            saved_p = torch.load(out_s, map_location="cpu", weights_only=False)
            self.assertIn("beat_hmm_params", saved_p)
            # p_b first covers 272->282 ("beat_hmm_params" already in ref_extra)
            soup.soup_itgpt_checkpoints([p_b, p_a], tmp / "s_ba.pt")
            # Also cover soup.py:272->282 (no beat_hmm_params in any ckpt) and 334->344, 354->368, 368->376 (eval flags off)
            p_c = tmp / "c.pt"
            torch.save(
                {"model_config": m0.model_config(), "state_dict": m0.state_dict()}, p_c
            )
            fake_ds = types.SimpleNamespace(
                load_split_charts=lambda _cfg, _sp: [
                    _synthetic_mert_chart("p/s", "hard", 8, 4, feature_dim=16)
                ]
            )
            fake_exp = config.ItgptExperimentConfig(
                model=config.ItgptModelConfig(model_arch="itgpt_v2"),
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(tmp / "idx.json"),
                    max_beats=64,
                ),
            )
            exp_path = tmp / "exp.json"
            exp_path.write_text(json.dumps(fake_exp.as_dict()), encoding="utf-8")
            res_min_eval = soup.soup_itgpt_checkpoints(
                [p_a, p_c],
                tmp / "s_min.pt",
                config_path=exp_path,
                run_eval=True,
                datasets_mod=fake_ds,
                diagnose_grounding=False,
                error_breakdown=False,
                save_val_probs=None,
                device="cpu",
            )
            self.assertIn("eval", res_min_eval)
            self.assertNotIn("val_probs_path", res_min_eval)
            self.assertNotIn("grounding", res_min_eval)
            self.assertNotIn("error_breakdown", res_min_eval)


if __name__ == "__main__":
    unittest.main()
