from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import ddcl_step_batch, loader, teacher_kd
from tests.stage2._fixtures import (
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class SelectionDatasetsDdclStepBatchTest(unittest.TestCase):
    def test_sample_ddcl_batch_parity_and_step_examples_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
                mirror_augment=True,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_prev_cont=True,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            ds_mel = dataclasses.replace(
                ds_mert,
                audio_feature_type="mel",
                use_mert_accent_input=False,
                use_sustain_to_next_input=False,
            )

            for ds_cfg, pool_mert in ((ds_mert, True), (ds_mel, False)):
                base = loader.load_selection_split(ds_cfg, split="train")[0]
                charts = [base, _slice_selection_chart(base, 9)]
                kd_rng = np.random.default_rng(31)
                probs_map = {}
                for ch in charts:
                    p = kd_rng.uniform(
                        0.1, 1.0, size=(ch.n_steps, constants.N_ARROW_CLASSES)
                    ).astype(np.float32)
                    p /= p.sum(axis=-1, keepdims=True)
                    probs_map[(ch.song_key, ch.difficulty)] = (
                        teacher_kd.TeacherChartDistribution(
                            n_steps=ch.n_steps, probs=p.astype(np.float16)
                        )
                    )
                bundle = teacher_kd.TeacherKdBundle(
                    charts=probs_map, top_k=0, k4_tta=True
                )

                seed = 2026
                batch_size = 40
                b_fast = ddcl_step_batch.sample_ddcl_batch(
                    charts,
                    ds_cfg,
                    np.random.default_rng(seed),
                    batch_size=batch_size,
                    include_future_rhythm=True,
                    teacher_bundle=bundle,
                    pool_ddcl_mert=pool_mert,
                    mtp_horizons=2,
                )
                rng_ref = np.random.default_rng(seed)
                chart_ids = rng_ref.choice(len(charts), size=batch_size, replace=True)
                grouped: dict[int, list[int]] = {}
                for cid in chart_ids:
                    cid_i = int(cid)
                    grouped.setdefault(cid_i, []).append(
                        int(rng_ref.integers(0, charts[cid_i].n_steps))
                    )
                ref_parts = []
                for cid_i, steps in grouped.items():
                    mode = int(rng_ref.choice(ds_cfg.mirror_modes))
                    ref_parts.append(
                        ddcl_step_batch.build_ddcl_step_examples(
                            charts[cid_i],
                            np.asarray(steps, dtype=np.int64),
                            ds_cfg,
                            mirror_mode=mode,
                            include_future_rhythm=True,
                            teacher_bundle=bundle,
                            pool_ddcl_mert=pool_mert,
                            mtp_horizons=2,
                        )
                    )
                b_ref = {
                    k: np.concatenate([part[k] for part in ref_parts], axis=0)
                    for k in ref_parts[0]
                }
                self.assertEqual(set(b_fast.keys()), set(b_ref.keys()))
                self.assertEqual(b_fast["future_targets"].shape, (batch_size, 2))
                for k, ref_arr in b_ref.items():
                    if np.issubdtype(ref_arr.dtype, np.floating):
                        np.testing.assert_allclose(
                            b_fast[k], ref_arr, atol=1e-6, rtol=1e-6
                        )
                    else:
                        np.testing.assert_array_equal(b_fast[k], ref_arr)

            # Direct coverage of m==0, m==1, boundary m>1, missing KD, and corruption.
            ch_val = loader.load_selection_split(ds_mert, split="val")[0]
            empty_ex = ddcl_step_batch.build_ddcl_step_examples(
                ch_val, np.empty(0, dtype=np.int64), ds_mert
            )
            self.assertEqual(empty_ex["targets"].shape, (0,))

            one_sparse = ddcl_step_batch.build_ddcl_step_examples(
                ch_val,
                np.array([0]),
                ds_mert,
                pool_ddcl_mert=False,
                teacher_bundle=teacher_kd.TeacherKdBundle(charts={}),
            )
            self.assertEqual(one_sparse["past_audio"].shape[:2], (1, 4))
            np.testing.assert_array_equal(one_sparse["past_audio"][0, :3], 0)
            np.testing.assert_array_equal(one_sparse["teacher_probs"], 0.0)

            one_pooled = ddcl_step_batch.build_ddcl_step_examples(
                ch_val,
                np.array([ch_val.n_steps - 1]),
                ds_mert,
                pool_ddcl_mert=True,
            )
            np.testing.assert_array_equal(one_pooled["future_audio"][0, :3], 0)

            multi_sparse = ddcl_step_batch.build_ddcl_step_examples(
                ch_val,
                np.array([0, ch_val.n_steps - 1]),
                ds_mert,
                pool_ddcl_mert=False,
                audio_corruption="zeros",
            )
            np.testing.assert_array_equal(multi_sparse["past_audio"], 0)

            # Dispatch check: ddcl_target_steps > 1 delegates to multi-target batching.
            ds_multi = dataclasses.replace(ds_mert, ddcl_target_steps=4)
            mt_batch = ddcl_step_batch.sample_ddcl_batch(
                [ch_val], ds_multi, np.random.default_rng(5), batch_size=3
            )
            self.assertEqual(mt_batch["targets"].shape, (3, 4))

            # Cover m==0 with teacher_bundle, m==1 pooled t==0, m>1 pooled interior,
            # m==1 sparse interior & tail, tempo_octave_scale != 1.0, and minimal sample_ddcl_batch.
            bufs: dict[str, np.ndarray] = {}
            ddcl_step_batch._fill_ddcl_step_examples(
                ch_val,
                np.empty(0, dtype=np.int64),
                ds_mert,
                out_bufs=bufs,
                offset=0,
                total_rows=2,
                teacher_bundle=teacher_kd.TeacherKdBundle(charts={}),
                use_v3=True,
                eff_v3_k=4,
                cand_slots=6,
                cand_dim=config.effective_motif_v3_cand_dim(ds_mert),
                pool_ddcl_mert=True,
            )
            mid = ch_val.n_steps // 2
            ddcl_step_batch._fill_ddcl_step_examples(
                ch_val,
                np.array([0]),
                ds_mert,
                out_bufs=bufs,
                offset=0,
                total_rows=2,
                pool_ddcl_mert=True,
            )
            ddcl_step_batch._fill_ddcl_step_examples(
                ch_val,
                np.array([mid, mid + 1]),
                ds_mert,
                out_bufs=bufs,
                offset=0,
                total_rows=2,
                pool_ddcl_mert=True,
                use_v3=True,
                eff_v3_k=4,
                cand_slots=6,
                cand_dim=config.effective_motif_v3_cand_dim(ds_mert),
                tempo_octave_scale=2.0,
            )
            self.assertEqual(
                ddcl_step_batch.build_ddcl_step_examples(
                    ch_val, np.array([mid]), ds_mert, pool_ddcl_mert=False
                )["past_audio"].shape[0],
                1,
            )
            self.assertEqual(
                ddcl_step_batch.build_ddcl_step_examples(
                    ch_val,
                    np.array([ch_val.n_steps - 1]),
                    ds_mert,
                    pool_ddcl_mert=False,
                )["future_audio"].shape[0],
                1,
            )
            ds_min = dataclasses.replace(
                ds_mert, audio_feature_type="none", use_motif_input=False
            )
            b_min = ddcl_step_batch.sample_ddcl_batch(
                [ch_val],
                ds_min,
                np.random.default_rng(1),
                batch_size=2,
                include_future_rhythm=False,
                teacher_bundle=None,
                include_motif_v3=False,
                mtp_horizons=0,
            )
            self.assertNotIn("future_rhythm", b_min)
            self.assertNotIn("teacher_probs", b_min)
            self.assertNotIn("motif_cand_feats", b_min)
            self.assertNotIn("future_targets", b_min)


if __name__ == "__main__":
    unittest.main()
