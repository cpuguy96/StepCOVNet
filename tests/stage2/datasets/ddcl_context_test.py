from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.stage2 import config, constants, hold_state, motif
from stepcovnet.stage2.datasets import aux_features, ddcl_context, loader
from tests.stage2._fixtures import _SMALL_MERT_DIM, _write_synthetic_selection_dataset


class SelectionDatasetsDdclContextTest(unittest.TestCase):
    def test_future_rhythm_lookahead_exact_and_arrow_invariant(self) -> None:
        beats = np.array([0.0, 0.25, 0.5, 0.75, 1.75, 2.0, 2.25], dtype=np.float32)
        dt_prev = np.zeros_like(beats)
        dt_prev[1:] = beats[1:] - beats[:-1]
        dt_next = np.zeros_like(beats)
        dt_next[:-1] = beats[1:] - beats[:-1]

        feat = motif.compute_future_rhythm_lookahead_features(dt_prev, dt_next)
        self.assertEqual(feat.shape, (len(beats), 8))
        denom = float(np.log1p(constants.MAX_DELTA_BEATS))
        self.assertAlmostEqual(
            float(feat[0, 0]), float(np.log1p(1.0) / denom), places=5
        )
        self.assertAlmostEqual(
            float(feat[0, 1]), float(np.log1p(0.25) / denom), places=5
        )
        self.assertAlmostEqual(float(feat[0, 4]), 3.0 / 8.0, places=5)
        self.assertAlmostEqual(float(feat[3, 6]), 1.0, places=6)
        self.assertAlmostEqual(float(feat[4, 7]), 1.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_off = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                use_future_rhythm_lookahead=False,
            )
            ds_on = dataclasses.replace(ds_off, use_future_rhythm_lookahead=True)
            ch = loader.load_selection_split(ds_on, split="val")[0]
            aux_off = aux_features.build_aux_features(ch, ds_off)
            aux_on = aux_features.build_aux_features(ch, ds_on)
            self.assertEqual(aux_on.shape[1] - aux_off.shape[1], 8)
            zero_codes = np.zeros_like(ch.arrow_codes)
            ch_mut = dataclasses.replace(
                ch,
                arrow_codes=zero_codes,
                hold_states=hold_state.compute_causal_hold_states(zero_codes),
            )
            aux_mut = aux_features.build_aux_features(ch_mut, ds_on)
            sl = ds_on.future_rhythm_lookahead_slice
            assert sl is not None
            np.testing.assert_allclose(
                aux_on[:, sl[0] : sl[1]], aux_mut[:, sl[0] : sl[1]], atol=1e-6
            )

    def test_ddcl_future_rhythm_history_grouped_and_audio_prep_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=8,
                ddcl_audio_steps=4,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=3,
                use_motif_v3_prev_cont=False,
            )
            ch = loader.load_selection_split(ds_cfg, split="val")[0]
            n = ch.n_steps

            # build_ddcl_future_rhythm across m==0, m==1 (tail pad), and m>1 (mixed).
            fr_empty = ddcl_context.build_ddcl_future_rhythm(
                ch, np.empty(0, dtype=np.int64), 4
            )
            self.assertEqual(fr_empty.shape, (0, 4, 3))
            fr_one = ddcl_context.build_ddcl_future_rhythm(ch, np.array([n - 1]), 4)
            self.assertEqual(fr_one.shape, (1, 4, 3))
            np.testing.assert_array_equal(fr_one[0, :3], 0.0)
            np.testing.assert_allclose(fr_one[0, 3, 2], ch.beat_phase[n - 1], atol=1e-6)

            fr_multi = ddcl_context.build_ddcl_future_rhythm(
                ch, np.array([2, n - 2]), 4
            )
            np.testing.assert_array_equal(fr_multi[1, :2], 0.0)
            np.testing.assert_allclose(fr_multi[0, 3, 2], ch.beat_phase[2], atol=1e-6)
            fr_in = ddcl_context.build_ddcl_future_rhythm(ch, np.array([0, 2]), 4)
            np.testing.assert_allclose(fr_in[1], fr_multi[0], atol=1e-6)

            # _resolve_ddcl_v3_meta & _sample_ddcl_grouped_indices
            self.assertEqual(
                ddcl_context._resolve_ddcl_v3_meta(ds_cfg, None, None)[:3],
                (True, 3, 3),
            )
            self.assertEqual(
                ddcl_context._resolve_ddcl_v3_meta(ds_cfg, False, 5)[:3],
                (False, 5, 0),
            )
            g1 = ddcl_context._sample_ddcl_grouped_indices(
                [ch], 5, 1, np.random.default_rng(1), None
            )
            self.assertEqual(sum(len(v) for v in g1.values()), 5)
            g2 = ddcl_context._sample_ddcl_grouped_indices(
                [ch], 5, 2, np.random.default_rng(1), None
            )
            self.assertEqual(sum(len(v) for v in g2.values()), 5)

            # _fill_ddcl_history_ctx across m==0, m==1 (early & deep), m>1 (padded & full).
            prev0 = np.empty((0, 8), dtype=np.int64)
            aux0 = np.empty((0, 8, ds_cfg.aux_dim), dtype=np.float32)
            ddcl_context._fill_ddcl_history_ctx(
                ch,
                np.empty(0, dtype=np.int64),
                ds_cfg,
                prev0,
                aux0,
                mirror_mode=0,
                audio_corruption="none",
                corruption_seed=0,
            )
            for idx_list in ([2], [12], [1, 3], [10, 14]):
                idx_arr = np.asarray(idx_list, dtype=np.int64)
                p_buf = np.empty((len(idx_list), 8), dtype=np.int64)
                a_buf = np.empty((len(idx_list), 8, ds_cfg.aux_dim), dtype=np.float32)
                ddcl_context._fill_ddcl_history_ctx(
                    ch,
                    idx_arr,
                    ds_cfg,
                    p_buf,
                    a_buf,
                    mirror_mode=0,
                    audio_corruption="none",
                    corruption_seed=0,
                )
                if idx_list[0] == 2:
                    self.assertTrue(np.all(p_buf[0, :5] == constants.BLANK_TOKEN_ID))
                    self.assertEqual(int(p_buf[0, 5]), constants.START_TOKEN_ID)

            # _prepare_ddcl_chart_audio: pooled, clean sparse (m==0, m==1, m>1), corrupted.
            p_res = ddcl_context._prepare_ddcl_chart_audio(
                ch,
                np.array([2]),
                ds_cfg,
                4,
                pool_ddcl_mert=True,
                audio_corruption="none",
                corruption_seed=0,
            )
            self.assertIsNotNone(p_res[0])
            for arr in (np.empty(0, dtype=np.int64), np.array([2]), np.array([2, 5])):
                sp = ddcl_context._prepare_ddcl_chart_audio(
                    ch,
                    arr,
                    ds_cfg,
                    4,
                    pool_ddcl_mert=False,
                    audio_corruption="none",
                    corruption_seed=0,
                )
                self.assertIsNone(sp[0])
                self.assertEqual(sp[2].shape[0], len(sp[1]))
            corr = ddcl_context._prepare_ddcl_chart_audio(
                ch,
                np.array([2]),
                ds_cfg,
                4,
                pool_ddcl_mert=False,
                audio_corruption="zeros",
                corruption_seed=0,
            )
            self.assertIsNotNone(corr[0])
            np.testing.assert_array_equal(corr[0], 0.0)

            # tempo_octave_scale != 1.0 + m==1 edge cases (t==0, t>=n)
            fr_sc = np.empty((2, 4, 3), dtype=np.float32)
            ddcl_context._fill_ddcl_future_rhythm(
                ch, np.array([0, 2]), 4, fr_sc, tempo_octave_scale=2.0
            )
            self.assertEqual(fr_sc.shape, (2, 4, 3))
            fr_t0 = np.empty((1, 4, 3), dtype=np.float32)
            ddcl_context._fill_ddcl_future_rhythm(ch, np.array([0]), 4, fr_t0)
            fr_oob = np.empty((1, 4, 3), dtype=np.float32)
            ddcl_context._fill_ddcl_future_rhythm(ch, np.array([n + 2]), 4, fr_oob)
            p_sc = np.empty((1, 8), dtype=np.int64)
            a_sc = np.empty((1, 8, ds_cfg.aux_dim), dtype=np.float32)
            ddcl_context._fill_ddcl_history_ctx(
                ch,
                np.array([2]),
                ds_cfg,
                p_sc,
                a_sc,
                mirror_mode=0,
                audio_corruption="none",
                corruption_seed=0,
                tempo_octave_scale=2.0,
            )


if __name__ == "__main__":
    unittest.main()
