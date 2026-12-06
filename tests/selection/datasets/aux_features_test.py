from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.selection import config, hold_state, motif
from stepcovnet.selection.datasets import aux_features, loader
from tests.selection._fixtures import (
    _SMALL_MERT_DIM,
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class SelectionDatasetsAuxFeaturesTest(unittest.TestCase):
    def test_motif_v3_rhythm_context_exact_causality_k4_and_step_parity(self) -> None:
        """Verify Wave-4 [55..58] values, strict causality, K4 invariance, and cache."""
        rows = [
            "0100",
            "0010",
            "0100",
            "1000",
            "0100",
            "0010",
            "0100",
            "0001",
        ]
        codes = np.array([_arrow_code(r) for r in rows], dtype=np.int64)
        beats = np.array([0.0, 0.5, 1.0, 7.9, 1.5, 2.0, 2.5, 4.0], dtype=np.float64)
        n = len(codes)
        top_k = 2
        cand_idx = np.full((n, top_k), -1, dtype=np.int64)
        cand_sim = np.zeros((n, top_k), dtype=np.float32)
        cand_lag = np.zeros((n, top_k), dtype=np.float32)
        cand_idx[7, 0] = 3
        cand_sim[7, 0] = 0.9
        cand_lag[7, 0] = 3.9
        cand_idx[7, 1] = 4
        cand_sim[7, 1] = 0.5
        cand_lag[7, 1] = 2.5
        motif_idx = motif.CausalMotifIndex(
            match_idx=cand_idx[:, 0],
            match_sim=cand_sim[:, 0],
            match_beat_lag=cand_lag[:, 0],
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_lag,
        )

        cf_seq, ct_seq, cv_seq = motif.compute_motif_v3_candidates_sequence(
            codes,
            motif_idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        self.assertEqual(cf_seq.shape, (n, top_k + 2, 59))
        np.testing.assert_allclose(cf_seq[7, 0, 55:59], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(cf_seq[7, 1, 55:59], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

        for t in range(n):
            cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
                t,
                codes[:t],
                motif_idx,
                min_sim=0.0,
                include_prev_cont=True,
                include_rhythm_context=True,
                beats=beats,
            )
            np.testing.assert_allclose(cf_s, cf_seq[t], atol=1e-6)
            np.testing.assert_array_equal(ct_s, ct_seq[t])
            np.testing.assert_array_equal(cv_s, cv_seq[t])

        codes_fut = codes.copy()
        codes_fut[6:] = _arrow_code("1111")
        cf_fut, _, _ = motif.compute_motif_v3_candidates_sequence(
            codes_fut,
            motif_idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        np.testing.assert_allclose(cf_seq[:7], cf_fut[:7], atol=1e-6)

        for mode in range(4):
            m_codes = hold_state.mirror_arrow_codes(codes, mode)
            cf_m, _, _ = motif.compute_motif_v3_candidates_sequence(
                m_codes,
                motif_idx,
                min_sim=0.0,
                include_prev_cont=True,
                include_rhythm_context=True,
                beats=beats,
            )
            np.testing.assert_allclose(
                cf_m[:, :, 55:59], cf_seq[:, :, 55:59], atol=1e-6
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_off = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_rhythm_context=False,
            )
            ds_on = dataclasses.replace(ds_off, use_motif_v3_rhythm_context=True)
            ch = loader.load_selection_split(ds_off, split="val")[0]
            cf_55, _, _ = ch.get_motif_v3_candidates(ds_off, mirror_mode=0)
            cf_59, _, _ = ch.get_motif_v3_candidates(ds_on, mirror_mode=0)
            self.assertEqual(cf_55.shape[-1], 55)
            self.assertEqual(cf_59.shape[-1], 59)
            np.testing.assert_allclose(cf_59[:, :, :55], cf_55, atol=1e-6)

    def test_build_aux_features_cache_variants_and_prewarm_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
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
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            charts = loader.load_selection_split(ds_mert, split="train")
            charts.extend(loader.load_selection_split(ds_mert, split="val"))
            ch = dataclasses.replace(charts[0], panel_recency=None, foot_stance=None)

            # Empty list is a clean no-op.
            aux_features.precompute_selection_aux([], ds_mert)

            # Clean build caches per (config_key, mirror_mode); corruption bypasses cache.
            self.assertNotEqual(
                aux_features._aux_cache_key(ds_mert, 0),
                aux_features._aux_cache_key(ds_mert, 1),
            )
            a0 = aux_features.build_aux_features(ch, ds_mert, mirror_mode=0)
            self.assertIs(
                aux_features.build_aux_features(ch, ds_mert, mirror_mode=0), a0
            )
            self.assertEqual(a0.shape, (ch.n_steps, ds_mert.aux_dim))

            a_corr = aux_features.build_aux_features(
                ch, ds_mert, mirror_mode=0, audio_corruption="zeros"
            )
            self.assertEqual(a_corr.shape, a0.shape)
            self.assertEqual(len(ch._aux_cache), 1)

            ds_min = dataclasses.replace(
                ds_mert,
                use_beat_phase=False,
                use_hold_state_input=False,
                use_panel_recency_input=False,
                use_difficulty_input=False,
                use_density_input=False,
                use_mert_accent_input=False,
                use_motif_input=False,
                use_foot_stance_input=False,
                use_sustain_to_next_input=False,
                use_future_rhythm_lookahead=False,
            )
            self.assertEqual(
                aux_features.build_aux_features(ch, ds_min).shape,
                (ch.n_steps, ds_min.aux_dim),
            )

            # Zero caps leave aux and v3 caches empty, while worker pool warms audio caches.
            for c in charts:
                c._aux_cache.clear()
                c._motif_v3_cand_cache.clear()
            aux_features.precompute_selection_aux(
                charts,
                ds_mert,
                max_aux_cache_bytes=0,
                max_v3_cache_bytes=0,
                include_ddcl_mert_pooled=True,
                num_workers=2,
            )
            self.assertTrue(all(len(c._aux_cache) == 0 for c in charts))
            self.assertTrue(all(len(c._motif_v3_cand_cache) == 0 for c in charts))
            self.assertTrue(all(c._ddcl_mert_pooled_cache is not None for c in charts))

            # Single-mode cap warms mode=0 only for aux and v3.
            ch0 = charts[0]
            aux_one_mode_bytes = ch0.n_steps * ds_mert.aux_dim * 4
            cand_dim = config.effective_motif_v3_cand_dim(ds_mert)
            v3_one_mode_bytes = ch0.n_steps * 4 * (cand_dim * 4 + 4 * 8 + 1)
            ch0._aux_cache.clear()
            ch0._motif_v3_cand_cache.clear()
            aux_features.precompute_selection_aux(
                [ch0],
                ds_mert,
                max_aux_cache_bytes=aux_one_mode_bytes,
                max_v3_cache_bytes=v3_one_mode_bytes,
                num_workers=1,
            )
            self.assertEqual(len(ch0._aux_cache), 1)
            self.assertEqual(len(ch0._motif_v3_cand_cache), 1)


if __name__ == "__main__":
    unittest.main()
