from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, models, trainers
from stepcovnet.stage2 import soup as soup_selection_checkpoints
from tests.stage2.selection_test import (
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class SoupSelectionCheckpointsTest(unittest.TestCase):
    """Tests for same-architecture Stage-2 checkpoint weight souping."""

    def test_average_state_dicts_dtypes_and_mismatch_errors(self) -> None:
        """Verify float64 accumulation, dtype preservation, and strict validation."""
        sd1 = {
            "w32": torch.tensor([1.0, 3.0], dtype=torch.float32),
            "w16": torch.tensor([2.0, 6.0], dtype=torch.float16),
            "idx": torch.tensor([0, 1], dtype=torch.long),
        }
        sd2 = {
            "w32": torch.tensor([5.0, 7.0], dtype=torch.float32),
            "w16": torch.tensor([6.0, 2.0], dtype=torch.float16),
            "idx": torch.tensor([0, 1], dtype=torch.long),
        }
        avg_u = soup_selection_checkpoints.average_state_dicts([sd1, sd2])
        self.assertEqual(avg_u["w32"].dtype, torch.float32)
        self.assertEqual(avg_u["w16"].dtype, torch.float16)
        self.assertEqual(avg_u["idx"].dtype, torch.long)
        torch.testing.assert_close(avg_u["w32"], torch.tensor([3.0, 5.0]))
        torch.testing.assert_close(
            avg_u["w16"], torch.tensor([4.0, 4.0], dtype=torch.float16)
        )

        avg_w = soup_selection_checkpoints.average_state_dicts(
            [sd1, sd2], weights=[0.75, 0.25]
        )
        torch.testing.assert_close(avg_w["w32"], torch.tensor([2.0, 4.0]))

        with self.assertRaises(ValueError):
            soup_selection_checkpoints.average_state_dicts([])
        with self.assertRaises(ValueError):
            soup_selection_checkpoints.average_state_dicts([sd1, {"w32": sd2["w32"]}])
        with self.assertRaises(ValueError):
            soup_selection_checkpoints.average_state_dicts(
                [sd1, {**sd2, "w32": torch.zeros(3)}]
            )

    def test_uniform_weighted_mismatch_and_greedy_val_cli(self) -> None:
        """Verify uniform/weighted soup, mismatch rejection, greedy_val, and eval."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=16,
                lstm_layers=1,
                dropout_rate=0.0,
                use_ddc_step_mert=True,
                mert_dim=_SMALL_MERT_DIM,
                ddc_step_mert_bottleneck_dim=8,
            )

            ckpts: list[pathlib.Path] = []
            for idx_seed in range(2):
                out_dir = root / f"run_{idx_seed}"
                trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(out_dir),
                            seed=10 + idx_seed,
                        ),
                    ),
                    device="cpu",
                    precision="fp32",
                )
                ckpts.append(out_dir / "best.pt")

            # 1. Weighted soup exact parameter check + load_selection_checkpoint roundtrip.
            weighted_pt = root / "soup_weighted.pt"
            summary_w = soup_selection_checkpoints.soup_selection_checkpoints(
                ckpts,
                weighted_pt,
                weights=[0.75, 0.25],
            )
            self.assertEqual(summary_w["soup_mode"], "weighted")
            self.assertAlmostEqual(summary_w["soup_weights"][0], 0.75, places=6)
            self.assertAlmostEqual(summary_w["soup_weights"][1], 0.25, places=6)

            m0, _, _ = models.load_selection_checkpoint(ckpts[0], device="cpu")
            m1, _, _ = models.load_selection_checkpoint(ckpts[1], device="cpu")
            ms, _, extra_s = models.load_selection_checkpoint(weighted_pt, device="cpu")
            self.assertEqual(extra_s["soup_mode"], "weighted")
            self.assertEqual(len(extra_s["soup_sources"]), 2)
            for k in m0.state_dict():
                t0 = m0.state_dict()[k]
                if t0.is_floating_point():
                    ref = 0.75 * t0.double() + 0.25 * m1.state_dict()[k].double()
                    torch.testing.assert_close(
                        ms.state_dict()[k], ref.to(t0.dtype), atol=1e-6, rtol=1e-6
                    )

            # 2. Mismatch rejection: different lstm_units & aux_dim & invalid weights+greedy.
            diff_dir = root / "run_diff"
            trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg,
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=24,
                        lstm_layers=1,
                        dropout_rate=0.0,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(diff_dir),
                        seed=99,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            with self.assertRaises(ValueError):
                soup_selection_checkpoints.soup_selection_checkpoints(
                    [ckpts[0], diff_dir / "best.pt"],
                    root / "bad_arch.pt",
                )
            with self.assertRaises(ValueError):
                soup_selection_checkpoints.soup_selection_checkpoints(
                    ckpts,
                    root / "bad_combo.pt",
                    weights=[0.5, 0.5],
                    greedy_val=True,
                )

            # 3. Greedy val selection averages complementary twins & rejects toxic outlier.
            good_clone = root / "good_clone.pt"
            models.save_selection_checkpoint(
                m0,
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc_cfg, run=config.SelectionRunConfig()
                ),
                good_clone,
            )
            g_noise = torch.Generator().manual_seed(7)
            delta = 4.0 * torch.randn(
                m0.head.weight.shape, generator=g_noise, dtype=m0.head.weight.dtype
            )
            twin_a_m, exp_a, _ = models.load_selection_checkpoint(
                ckpts[0], device="cpu"
            )
            twin_b_m, _, _ = models.load_selection_checkpoint(ckpts[0], device="cpu")
            with torch.no_grad():
                twin_a_m.head.weight.add_(delta)
                twin_b_m.head.weight.sub_(delta)
            twin_a_pt = root / "twin_a.pt"
            twin_b_pt = root / "twin_b.pt"
            models.save_selection_checkpoint(twin_a_m, exp_a, twin_a_pt)
            models.save_selection_checkpoint(twin_b_m, exp_a, twin_b_pt)

            bad_model, bad_exp, _ = models.load_selection_checkpoint(
                ckpts[0], device="cpu"
            )
            with torch.no_grad():
                bad_model.head.weight.zero_()
                bad_model.head.bias.fill_(-50.0)
                bad_model.head.bias[constants.N_ARROW_CLASSES - 1] = 0.0
            bad_ckpt = root / "toxic.pt"
            models.save_selection_checkpoint(bad_model, bad_exp, bad_ckpt)

            greedy_pt = root / "soup_greedy.pt"
            greedy_json = root / "soup_greedy.json"
            rc = soup_selection_checkpoints.main(
                [
                    "--checkpoints",
                    str(twin_a_pt),
                    str(bad_ckpt),
                    str(twin_b_pt),
                    "--output",
                    str(greedy_pt),
                    "--greedy_val",
                    "--k4_tta",
                    "--k4_tta_keep_step0",
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--eval",
                    "--output_json",
                    str(greedy_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(greedy_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["soup_mode"], "greedy_val")
            self.assertNotIn(str(bad_ckpt), rep["soup_sources"])
            self.assertEqual(set(rep["soup_sources"]), {str(twin_a_pt), str(twin_b_pt)})
            self.assertEqual(rep["soup_weights"], [0.5, 0.5])
            self.assertLess(
                rep["greedy_val_best_loss"],
                min(
                    rep["candidate_val_losses"][str(twin_a_pt)],
                    rep["candidate_val_losses"][str(twin_b_pt)],
                ),
            )
            self.assertTrue(np.isfinite(rep["eval"]["micro"]["loss"]))
            self.assertTrue(np.isfinite(rep["k4_tta"]["micro"]["loss"]))
            self.assertTrue(greedy_pt.exists())

            # 4. Uniform CLI smoke check without --greedy_val.
            uni_pt = root / "soup_uniform.pt"
            rc_u = soup_selection_checkpoints.main(
                [
                    "--checkpoints",
                    str(ckpts[0]),
                    str(good_clone),
                    "-o",
                    str(uni_pt),
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(rc_u, 0)
            mu, _, extra_u = models.load_selection_checkpoint(uni_pt, device="cpu")
            self.assertEqual(extra_u["soup_mode"], "uniform")
            torch.testing.assert_close(
                mu.state_dict()["head.weight"],
                m0.state_dict()["head.weight"],
                atol=1e-6,
                rtol=1e-6,
            )

            # 5. Mismatch rejection when secondary_mert_file_suffix differs.
            dual_ckpt = root / "dual_ssl.pt"
            dual_exp = config.SelectionExperimentConfig(
                dataset=dataclasses.replace(
                    ds_cfg, secondary_mert_file_suffix=".muq.npy"
                ),
                model=mc_cfg,
                run=config.SelectionRunConfig(),
            )
            models.save_selection_checkpoint(m0, dual_exp, dual_ckpt)
            with self.assertRaisesRegex(ValueError, "secondary_mert_file_suffix"):
                soup_selection_checkpoints.soup_selection_checkpoints(
                    [ckpts[0], dual_ckpt],
                    root / "bad_dual_soup.pt",
                )

            # 6. Validation errors: bad payload, empty state_dict, mismatched keys/shapes,
            # empty soup inputs, and data_index/data_root overrides.
            bad_fmt = root / "bad_fmt.pt"
            torch.save({"format": "wrong"}, bad_fmt)
            with self.assertRaisesRegex(ValueError, "stepcovnet_selection_v1"):
                soup_selection_checkpoints.soup_selection_checkpoints(
                    [bad_fmt], root / "x.pt"
                )
            empty_sd = root / "empty_sd.pt"
            torch.save(
                {
                    "format": "stepcovnet_selection_v1",
                    "experiment": exp_a.as_dict(),
                    "state_dict": {},
                },
                empty_sd,
            )
            with self.assertRaisesRegex(ValueError, "empty state_dict"):
                soup_selection_checkpoints.soup_selection_checkpoints(
                    [empty_sd], root / "x.pt"
                )
            bad_keys = root / "bad_keys.pt"
            sd_ref = torch.load(ckpts[0], map_location="cpu", weights_only=False)[
                "state_dict"
            ]
            torch.save(
                {
                    "format": "stepcovnet_selection_v1",
                    "experiment": exp_a.as_dict(),
                    "state_dict": {"other_key": torch.zeros(1)},
                },
                bad_keys,
            )
            with self.assertRaisesRegex(ValueError, "keys differ"):
                soup_selection_checkpoints.soup_selection_checkpoints(
                    [ckpts[0], bad_keys], root / "x.pt"
                )
            bad_shape = root / "bad_shape.pt"
            sd_shape = dict(sd_ref)
            first_k = next(iter(sd_shape))
            sd_shape[first_k] = torch.zeros(1)
            torch.save(
                {
                    "format": "stepcovnet_selection_v1",
                    "experiment": exp_a.as_dict(),
                    "state_dict": sd_shape,
                },
                bad_shape,
            )
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                soup_selection_checkpoints.soup_selection_checkpoints(
                    [ckpts[0], bad_shape], root / "x.pt"
                )
            with self.assertRaisesRegex(ValueError, "checkpoint_paths"):
                soup_selection_checkpoints.soup_selection_checkpoints([], root / "x.pt")
            rep_max = soup_selection_checkpoints.soup_selection_checkpoints(
                [ckpts[0]],
                root / "ovr.pt",
                run_eval=True,
                data_index=str(idx_path),
                data_root=str(root),
                max_charts=1,
            )
            self.assertEqual(rep_max["eval"]["micro"]["n_charts"], 1)
            ovr_res = soup_selection_checkpoints.soup_selection_checkpoints(
                [ckpts[0]],
                root / "ovr_ok.pt",
                run_eval=True,
                data_index=str(ds_cfg.training_index_path),
                data_root=str(root),
                max_charts=1,
                device="cpu",
                precision="fp32",
            )
            self.assertIn("eval", ovr_res)


if __name__ == "__main__":
    unittest.main()
