from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import chart, loader, sequence_batch, teacher_kd
from tests.stage2._fixtures import (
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

            # Cover jitter, tempo-octave, hold_dur_targets, roll_targets, phase3_bundle
            # (hit + miss + mirror), 1-step chart, and mirror_augment=False.
            import types

            ds_full = dataclasses.replace(
                ds_mert,
                mirror_augment=True,
                tempo_octave_aug_prob=1.0,
                tempo_octave_half_min_bpm=40.0,
                tempo_octave_double_max_bpm=300.0,
            )
            base_full = loader.load_selection_split(ds_full, split="train")[0]
            ch_full = dataclasses.replace(
                base_full,
                bpm=120.0,
                hold_dur_targets=np.zeros(base_full.n_steps, dtype=np.int64),
                roll_targets=np.zeros((base_full.n_steps, 4), dtype=np.float32),
            )
            ch_one = _slice_selection_chart(ch_full, 1)
            batch_oct = sequence_batch.sample_sequence_batch(
                [ch_full, ch_one],
                ds_full,
                np.random.default_rng(11),
                batch_size=8,
                pool_step_mert=False,
                stage1_dt_jitter_sec=0.01,
                include_hold_dur_targets=True,
                include_roll_targets=True,
            )
            self.assertIn("hold_dur_targets", batch_oct)
            self.assertIn("roll_targets", batch_oct)
            self.assertIn("step_audio", batch_oct)

            # Without tempo octave + with hold_dur_targets + phase3_bundle (hit & miss)
            ds_p3 = dataclasses.replace(
                ds_mert,
                tempo_octave_aug_prob=0.0,
                mirror_augment=True,
                mirror_modes=(1,),
            )
            p3_entry = types.SimpleNamespace(
                top_k_indices=np.zeros((ch_full.n_steps, 2), dtype=np.uint8),
                top_k_probs=np.full((ch_full.n_steps, 2), 0.5, dtype=np.float16),
                jsd=np.zeros(ch_full.n_steps, dtype=np.float16),
                entropy=np.zeros(ch_full.n_steps, dtype=np.float16),
            )
            p3_bundle = types.SimpleNamespace(
                top_k=2,
                get=lambda key, diff: (
                    p3_entry
                    if key == ch_full.song_key and diff == ch_full.difficulty
                    else None
                ),
            )
            ch_miss = dataclasses.replace(ch_full, song_key="other/song")
            batch_p3 = sequence_batch.sample_sequence_batch(
                [ch_full, ch_miss],
                ds_p3,
                np.random.default_rng(3),
                batch_size=6,
                pool_step_mert=True,
                phase3_bundle=p3_bundle,
                include_hold_dur_targets=True,
                include_roll_targets=True,
            )
            self.assertIn("teacher_top_k_indices", batch_p3)
            self.assertEqual(batch_p3["teacher_top_k_indices"].shape, (6, 16, 2))
            # Jitter helper boundary branches (start > 0, end < n_total, length == 1).
            jt = sequence_batch._jitter_sliced_times_and_rhythm(
                ch_full, 2, 3, 0.005, np.random.default_rng(2)
            )
            self.assertEqual(jt[0].shape, (1,))
            # Cover octave_scale==1.0 with jitter, use_beat_phase=False,
            # hold_dur_targets=None on short chart, and phase3 mirror_mode==0.
            ch_short_no_hd = dataclasses.replace(ch_one, hold_dur_targets=None)
            ds_no_bp = dataclasses.replace(
                ds_mert,
                tempo_octave_aug_prob=0.0,
                use_beat_phase=False,
                mirror_augment=False,
            )
            b_nbp = sequence_batch.sample_sequence_batch(
                [ch_full],
                ds_no_bp,
                np.random.default_rng(4),
                batch_size=2,
                stage1_dt_jitter_sec=0.005,
                include_hold_dur_targets=True,
                include_roll_targets=True,
                phase3_bundle=p3_bundle,
            )
            self.assertIn("teacher_top_k_indices", b_nbp)
            b_short = sequence_batch.sample_sequence_batch(
                [ch_short_no_hd],
                ds_no_bp,
                np.random.default_rng(4),
                batch_size=1,
                include_hold_dur_targets=True,
            )
            self.assertEqual(b_short["hold_dur_targets"][0, -1], -100)


if __name__ == "__main__":
    unittest.main()
