from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, hold_state
from stepcovnet.selection.datasets import (
    ddcl_step_batch,
    loader,
    sequence_batch,
    teacher_kd,
)
from tests.selection._fixtures import _write_synthetic_selection_dataset


class SelectionDatasetsTeacherKdTest(unittest.TestCase):
    def test_mirror_class_distribution_and_batch_kd_equivariance(self) -> None:
        rng = np.random.default_rng(11)
        probs = rng.dirichlet(
            np.ones(constants.N_ARROW_CLASSES, dtype=np.float64), size=8
        ).astype(np.float32)

        for mode in constants.MIRROR_MODES:
            mirrored = hold_state.mirror_class_distribution(probs, mode)
            for c in range(constants.N_ARROW_CLASSES):
                c_m = int(constants.MIRROR_TABLES[mode, c])
                np.testing.assert_allclose(mirrored[:, c_m], probs[:, c], atol=1e-7)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_base = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                context_len=32,
                batch_size=2,
                mirror_augment=True,
            )
            train_charts = loader.load_selection_split(ds_base, split="train")
            chart = train_charts[0]
            n = chart.n_steps
            secondary = (chart.arrow_codes + 17) % constants.N_ARROW_CLASSES
            top_idx = np.zeros((n, 4), dtype=np.uint8)
            top_probs = np.zeros((n, 4), dtype=np.float16)
            top_idx[:, 0] = chart.arrow_codes.astype(np.uint8)
            top_idx[:, 1] = secondary.astype(np.uint8)
            top_idx[:, 2] = ((chart.arrow_codes + 31) % 256).astype(np.uint8)
            top_idx[:, 3] = ((chart.arrow_codes + 53) % 256).astype(np.uint8)
            top_probs[:, 0] = np.float16(0.80)
            top_probs[:, 1] = np.float16(0.12)
            top_probs[:, 2] = np.float16(0.05)
            top_probs[:, 3] = np.float16(0.02)

            bundle = teacher_kd.TeacherKdBundle(
                charts={
                    (
                        chart.song_key,
                        chart.difficulty,
                    ): teacher_kd.TeacherChartDistribution(
                        n_steps=n, probs=top_probs, top_k_indices=top_idx
                    )
                },
                top_k=4,
            )

            for mode in constants.MIRROR_MODES:
                ds_m = dataclasses.replace(ds_base, mirror_modes=(mode,))
                batch_seq = sequence_batch.sample_sequence_batch(
                    train_charts,
                    ds_m,
                    np.random.default_rng(42),
                    teacher_bundle=bundle,
                )
                tp = batch_seq["teacher_probs"]
                tgt = batch_seq["targets"]
                self.assertEqual(tp.shape, (2, 32, constants.N_ARROW_CLASSES))
                for step_i in range(n):
                    self.assertAlmostEqual(
                        float(tp[0, step_i, int(tgt[0, step_i])]), 0.80, places=2
                    )
                    sec_m = int(constants.MIRROR_TABLES[mode, int(secondary[step_i])])
                    self.assertAlmostEqual(float(tp[0, step_i, sec_m]), 0.12, places=2)
                    self.assertAlmostEqual(float(tp[0, step_i].sum()), 1.0, places=4)
                np.testing.assert_array_equal(tp[:, n:, :], 0.0)

                ddcl_ex = ddcl_step_batch.build_ddcl_step_examples(
                    chart,
                    np.arange(n, dtype=np.int64),
                    ds_m,
                    mirror_mode=mode,
                    teacher_bundle=bundle,
                )
                for step_i in range(n):
                    self.assertAlmostEqual(
                        float(
                            ddcl_ex["teacher_probs"][
                                step_i, int(ddcl_ex["targets"][step_i])
                            ]
                        ),
                        0.80,
                        places=2,
                    )

    def test_load_teacher_kd_bundle_npz_pt_and_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(FileNotFoundError):
                teacher_kd.load_teacher_kd_bundle(root / "missing.npz")

            # Valid .npz in both compact top-k and dense full-probs forms.
            npz_path = root / "kd.npz"
            p_full = np.full(
                (3, constants.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float16
            )
            np.savez(
                npz_path,
                __meta__=json.dumps(
                    {
                        "format": "stepcovnet_teacher_kd_v1",
                        "keys": [["pack/s1", "Hard"], ["pack/s2", "challenge"]],
                        "top_k": 2,
                        "temperature": 1.5,
                        "k4_tta": True,
                        "blend_mode": "logits",
                    }
                ),
                prob_0=np.array([[0.7, 0.2], [0.5, 0.5]], dtype=np.float16),
                idx_0=np.array([[1, 2], [4, 8]], dtype=np.uint8),
                prob_1=p_full,
            )
            b_npz = teacher_kd.load_teacher_kd_bundle(npz_path)
            self.assertEqual(b_npz.top_k, 2)
            self.assertTrue(b_npz.k4_tta)
            self.assertEqual(b_npz.blend_mode, "logits")
            self.assertIsNotNone(b_npz.get("pack/s1", "HARD"))
            self.assertIsNone(b_npz.get("pack/s1", "easy"))

            # Malformed .npz error branches.
            no_meta = root / "no_meta.npz"
            np.savez(no_meta, prob_0=p_full)
            with self.assertRaises(ValueError):
                teacher_kd.load_teacher_kd_bundle(no_meta)

            bad_fmt = root / "bad_fmt.npz"
            np.savez(bad_fmt, __meta__=json.dumps({"format": "wrong"}))
            with self.assertRaises(ValueError):
                teacher_kd.load_teacher_kd_bundle(bad_fmt)

            bad_key = root / "bad_key.npz"
            np.savez(
                bad_key,
                __meta__=json.dumps(
                    {"format": "stepcovnet_teacher_kd_v1", "keys": [["only_one"]]}
                ),
            )
            with self.assertRaises(ValueError):
                teacher_kd.load_teacher_kd_bundle(bad_key)

            # Valid .pt (full probs + top_k_probs/top_k_indices) and malformed .pt branches.
            pt_path = root / "kd.pt"
            torch.save(
                {
                    "format": "stepcovnet_teacher_kd_v1",
                    "top_k": 2,
                    "charts": {
                        ("pack/s1", "Hard"): {"probs": torch.from_numpy(p_full)},
                        ("pack/s2", "Expert"): {
                            "top_k_probs": torch.tensor(
                                [[0.6, 0.4]], dtype=torch.float16
                            ),
                            "top_k_indices": torch.tensor([[1, 2]], dtype=torch.uint8),
                        },
                    },
                },
                pt_path,
            )
            b_pt = teacher_kd.load_teacher_kd_bundle(pt_path)
            self.assertIsNotNone(b_pt.get("pack/s1", "hard"))
            self.assertIsNotNone(b_pt.get("pack/s2", "expert"))

            bad_pt = root / "bad.pt"
            torch.save({"format": "wrong"}, bad_pt)
            with self.assertRaises(ValueError):
                teacher_kd.load_teacher_kd_bundle(bad_pt)

            bad_pt_key = root / "bad_key.pt"
            torch.save(
                {"format": "stepcovnet_teacher_kd_v1", "charts": {"bad": {}}},
                bad_pt_key,
            )
            with self.assertRaises(ValueError):
                teacher_kd.load_teacher_kd_bundle(bad_pt_key)

    def test_expand_slice_and_gather_edge_cases(self) -> None:
        empty = teacher_kd._expand_teacher_probs(
            np.zeros((0, 256), dtype=np.float16), None, mirror_mode=0
        )
        self.assertEqual(empty.shape, (0, constants.N_ARROW_CLASSES))

        with self.assertRaises(ValueError):
            teacher_kd._expand_teacher_probs(
                np.ones((2, 256), dtype=np.float16), None, mirror_mode=99
            )

        # Exact K == 256 branch (rem_classes == 0) + all-zero row safety.
        idx_256 = np.broadcast_to(
            np.arange(constants.N_ARROW_CLASSES, dtype=np.uint8), (2, 256)
        )
        probs_256 = np.zeros((2, 256), dtype=np.float16)
        probs_256[0, 1] = np.float16(1.0)
        expanded = teacher_kd._expand_teacher_probs(probs_256, idx_256, mirror_mode=0)
        self.assertAlmostEqual(float(expanded[0, 1]), 1.0, places=4)
        np.testing.assert_array_equal(expanded[1], 0.0)

        entry = teacher_kd.TeacherChartDistribution(n_steps=2, probs=probs_256)
        sl = teacher_kd.slice_teacher_probs(entry, 0, 2, mirror_mode=0)
        gt = teacher_kd.gather_teacher_probs(
            entry, np.array([0, 1], dtype=np.int64), mirror_mode=0
        )
        np.testing.assert_allclose(sl, gt, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
