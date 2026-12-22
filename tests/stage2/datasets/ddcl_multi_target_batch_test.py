from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import (
    ddcl_multi_target_batch,
    ddcl_step_batch,
    loader,
    teacher_kd,
)
from tests.stage2._fixtures import _SMALL_MERT_DIM, _write_synthetic_selection_dataset


class SelectionDatasetsDdclMultiTargetBatchTest(unittest.TestCase):
    def test_sample_ddcl_multi_target_batch_shapes_masking_and_step_parity(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                audio_radius=2,
                context_len=16,
                ddcl_audio_steps=4,
                ddcl_target_steps=4,
                ddcl_steps_per_chart=2,
                batch_size=4,
                mirror_augment=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_future_rhythm_lookahead=True,
            )
            charts = loader.load_selection_split(ds_cfg, split="train")
            ch = charts[0]
            p = np.full(
                (ch.n_steps, constants.N_ARROW_CLASSES),
                1.0 / constants.N_ARROW_CLASSES,
                dtype=np.float16,
            )
            bundle = teacher_kd.TeacherKdBundle(
                charts={
                    (ch.song_key, ch.difficulty): teacher_kd.TeacherChartDistribution(
                        n_steps=ch.n_steps, probs=p
                    )
                },
                top_k=0,
            )

            for pool_mert in (True, False):
                b = ddcl_multi_target_batch.sample_ddcl_multi_target_batch(
                    charts,
                    ds_cfg,
                    np.random.default_rng(13),
                    batch_size=6,
                    include_future_rhythm=True,
                    teacher_bundle=bundle,
                    pool_ddcl_mert=pool_mert,
                    mtp_horizons=2,
                    target_steps=4,
                )
                self.assertEqual(b["prev_tokens"].shape, (6, 16))
                self.assertEqual(b["targets"].shape, (6, 4))
                self.assertEqual(b["future_targets"].shape, (6, 4, 2))
                self.assertEqual(b["future_rhythm"].shape, (6, 4, 4, 3))
                self.assertEqual(
                    b["teacher_probs"].shape, (6, 4, constants.N_ARROW_CLASSES)
                )
                self.assertEqual(b["past_audio"].shape[:3], (6, 4, 4))
                self.assertEqual(b["future_audio"].shape[:3], (6, 4, 4))
                self.assertEqual(b["motif_cand_valid"].shape[:2], (6, 4))

            # Direct _fill_ddcl_multi_target_examples checks:
            # t_end=1 with k_tgt=4 must mask slots [0, 1] (t=-2, -1) and match
            # build_ddcl_step_examples on valid trailing slot t_end=1 & full interior row.
            cand_slots = 3 + (
                constants.MOTIF_V3_PREV_CONT_SLOTS
                if ds_cfg.use_motif_v3_prev_cont
                else 0
            )
            bufs: dict[str, np.ndarray] = {}
            ddcl_multi_target_batch._fill_ddcl_multi_target_examples(
                ch,
                np.empty(0, dtype=np.int64),
                ds_cfg,
                out_bufs=bufs,
                offset=0,
                total_rows=2,
                k_tgt=4,
                include_future_rhythm=True,
                teacher_bundle=teacher_kd.TeacherKdBundle(charts={}),
                use_v3=True,
                eff_v3_k=3,
                cand_slots=cand_slots,
                cand_dim=config.effective_motif_v3_cand_dim(ds_cfg),
                pool_ddcl_mert=False,
                mtp_horizons=2,
            )
            self.assertEqual(bufs["targets"].shape, (2, 4))

            bufs_fill: dict[str, np.ndarray] = {}
            idx_test = np.array([1, ch.n_steps - 2], dtype=np.int64)
            ddcl_multi_target_batch._fill_ddcl_multi_target_examples(
                ch,
                idx_test,
                ds_cfg,
                out_bufs=bufs_fill,
                offset=0,
                total_rows=2,
                k_tgt=4,
                include_future_rhythm=True,
                teacher_bundle=bundle,
                use_v3=True,
                eff_v3_k=3,
                cand_slots=cand_slots,
                cand_dim=config.effective_motif_v3_cand_dim(ds_cfg),
                pool_ddcl_mert=False,
                mtp_horizons=2,
            )
            # Row 0 (t_end=1): slots 0,1 are out-of-bounds (< 0) -> masked sentinels.
            np.testing.assert_array_equal(bufs_fill["targets"][0, :2], -100)
            np.testing.assert_array_equal(bufs_fill["future_targets"][0, :2], -100)
            np.testing.assert_array_equal(bufs_fill["past_audio"][0, :2], 0)
            np.testing.assert_array_equal(bufs_fill["future_audio"][0, :2], 0)
            np.testing.assert_array_equal(bufs_fill["future_rhythm"][0, :2], 0.0)
            np.testing.assert_array_equal(bufs_fill["teacher_probs"][0, :2], 0.0)
            np.testing.assert_array_equal(bufs_fill["motif_cand_feats"][0, :2], 0.0)
            np.testing.assert_array_equal(bufs_fill["motif_cand_targets"][0, :2], 0)
            self.assertTrue(np.all(~bufs_fill["motif_cand_valid"][0, :2]))

            # Row 0 slot 3 (t=1) and Row 1 slot 3 (t=N-2) match build_ddcl_step_examples.
            ref = ddcl_step_batch.build_ddcl_step_examples(
                ch,
                idx_test,
                ds_cfg,
                include_future_rhythm=True,
                teacher_bundle=bundle,
                pool_ddcl_mert=False,
                mtp_horizons=2,
            )
            np.testing.assert_array_equal(bufs_fill["targets"][:, -1], ref["targets"])
            np.testing.assert_array_equal(
                bufs_fill["future_targets"][:, -1], ref["future_targets"]
            )
            np.testing.assert_allclose(
                bufs_fill["future_rhythm"][:, -1], ref["future_rhythm"], atol=1e-6
            )
            np.testing.assert_allclose(
                bufs_fill["teacher_probs"][:, -1], ref["teacher_probs"], atol=1e-6
            )

            # Second fill into existing buffers + interior indices + missing KD + tempo octave + no audio + no v3
            import dataclasses

            interior = np.array([ch.n_steps // 2], dtype=np.int64)
            ddcl_multi_target_batch._fill_ddcl_multi_target_examples(
                ch,
                interior,
                ds_cfg,
                out_bufs=bufs_fill,
                offset=0,
                total_rows=2,
                k_tgt=4,
                include_future_rhythm=True,
                teacher_bundle=teacher_kd.TeacherKdBundle(charts={}),
                use_v3=True,
                eff_v3_k=3,
                cand_slots=cand_slots,
                cand_dim=config.effective_motif_v3_cand_dim(ds_cfg),
                pool_ddcl_mert=False,
                mtp_horizons=2,
                tempo_octave_scale=2.0,
            )
            np.testing.assert_array_equal(bufs_fill["teacher_probs"][0, :4], 0.0)
            # Interior index with valid teacher_bundle hits all_t_valid=True branch.
            ddcl_multi_target_batch._fill_ddcl_multi_target_examples(
                ch,
                interior,
                ds_cfg,
                out_bufs=bufs_fill,
                offset=0,
                total_rows=2,
                k_tgt=4,
                teacher_bundle=bundle,
                pool_ddcl_mert=False,
            )
            ds_no_aud = dataclasses.replace(
                ds_cfg, audio_feature_type="none", use_motif_input=False
            )
            b_min = ddcl_multi_target_batch.sample_ddcl_multi_target_batch(
                [ch],
                ds_no_aud,
                np.random.default_rng(1),
                batch_size=2,
                include_motif_v3=False,
                target_steps=2,
            )
            self.assertNotIn("past_audio", b_min)
            self.assertNotIn("motif_cand_feats", b_min)


if __name__ == "__main__":
    unittest.main()
