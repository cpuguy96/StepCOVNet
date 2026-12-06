from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.selection import config, constants
from stepcovnet.selection.datasets import (
    chart,
    loader,
    sequence_batch,
    teacher_kd,
)
from tests.selection._fixtures import (
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class SelectionDatasetsSequenceBatchTest(unittest.TestCase):
    def test_sample_sequence_batch_parity_padding_and_missing_kd(self) -> None:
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
                p = kd_rng.uniform(
                    0.1, 1.0, size=(base.n_steps, constants.N_ARROW_CLASSES)
                ).astype(np.float32)
                p /= p.sum(axis=-1, keepdims=True)
                # Leave sliced chart out of bundle to exercise missing KD fallback.
                bundle = teacher_kd.TeacherKdBundle(
                    charts={
                        (
                            base.song_key,
                            base.difficulty,
                        ): teacher_kd.TeacherChartDistribution(
                            n_steps=base.n_steps, probs=p.astype(np.float16)
                        )
                    },
                    top_k=0,
                    k4_tta=True,
                )

                seq_a = sequence_batch.sample_sequence_batch(
                    charts,
                    ds_cfg,
                    np.random.default_rng(2026),
                    batch_size=24,
                    include_step_audio=True,
                    pool_step_mert=pool_mert,
                    teacher_bundle=bundle,
                )
                seq_b = sequence_batch.sample_sequence_batch(
                    charts,
                    ds_cfg,
                    np.random.default_rng(2026),
                    batch_size=24,
                    include_step_audio=True,
                    pool_step_mert=pool_mert,
                    teacher_bundle=bundle,
                )
                self.assertEqual(set(seq_a.keys()), set(seq_b.keys()))
                for k in seq_a:
                    if np.issubdtype(seq_a[k].dtype, np.floating):
                        np.testing.assert_allclose(
                            seq_a[k], seq_b[k], atol=1e-6, rtol=1e-6
                        )
                    else:
                        np.testing.assert_array_equal(seq_a[k], seq_b[k])

                short_rows = np.where(~seq_a["valid_mask"][:, -1])[0]
                self.assertGreater(short_rows.size, 0)
                r0 = int(short_rows[0])
                self.assertTrue(
                    np.all(seq_a["prev_tokens"][r0, 9:] == constants.BLANK_TOKEN_ID)
                )
                self.assertTrue(np.all(seq_a["targets"][r0, 9:] == -100))
                self.assertTrue(np.all(seq_a["aux"][r0, 9:] == 0.0))
                self.assertTrue(np.all(seq_a["step_audio"][r0, 9:] == 0.0))
                self.assertTrue(np.all(seq_a["teacher_probs"][r0] == 0.0))
                self.assertTrue(np.all(seq_a["motif_cand_feats"][r0, 9:] == 0.0))
                self.assertTrue(np.all(seq_a["motif_cand_targets"][r0, 9:] == 0))
                self.assertTrue(np.all(~seq_a["motif_cand_valid"][r0, 9:]))

                # Verify include_step_audio=False + uniform weights omits step_audio.
                no_aud = sequence_batch.sample_sequence_batch(
                    charts,
                    ds_cfg,
                    np.random.default_rng(7),
                    batch_size=4,
                    chart_weights=chart.chart_sampling_weights(charts),
                    include_step_audio=False,
                    include_motif_v3=False,
                )
                self.assertNotIn("step_audio", no_aud)
                self.assertNotIn("motif_cand_feats", no_aud)


if __name__ == "__main__":
    unittest.main()
