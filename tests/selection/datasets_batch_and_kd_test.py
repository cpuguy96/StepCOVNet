"""Tests for ``stepcovnet.selection.datasets`` batch samplers, aux cache, and teacher KD."""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.selection import config, constants, datasets, hold_state, motif
from tests.selection._fixtures import (
    _SMALL_MERT_DIM,
    _arrow_code,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class SelectionDatasetsBatchAndKdTest(unittest.TestCase):
    """Auxiliary feature causality, teacher KD equivariance, and batch parity."""

    def test_mirror_class_distribution_and_batch_kd_equivariance(self) -> None:
        rng = np.random.default_rng(11)
        probs = rng.dirichlet(
            np.ones(constants.N_ARROW_CLASSES, dtype=np.float64), size=8
        )
        probs = probs.astype(np.float32)

        # Strict elementwise equivariance across all 4 mirror modes and all 256 classes.
        for mode in constants.MIRROR_MODES:
            mirrored = hold_state.mirror_class_distribution(probs, mode)
            for c in range(constants.N_ARROW_CLASSES):
                c_m = int(constants.MIRROR_TABLES[mode, c])
                np.testing.assert_allclose(mirrored[:, c_m], probs[:, c], atol=1e-7)

        # Batch-level equivariance through compact top-K teacher bundle & mirror_augment.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_base = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                context_len=32,  # > 24 steps so padded tail is also verified
                batch_size=2,
                mirror_augment=True,
            )
            train_charts = datasets.load_selection_split(ds_base, split="train")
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

            bundle = datasets.TeacherKdBundle(
                charts={
                    (
                        chart.song_key,
                        chart.difficulty,
                    ): datasets.TeacherChartDistribution(
                        n_steps=n, probs=top_probs, top_k_indices=top_idx
                    )
                },
                top_k=4,
            )

            for mode in constants.MIRROR_MODES:
                ds_m = dataclasses.replace(ds_base, mirror_modes=(mode,))
                batch_seq = datasets.sample_sequence_batch(
                    train_charts,
                    ds_m,
                    np.random.default_rng(42),
                    teacher_bundle=bundle,
                )
                tp = batch_seq["teacher_probs"]
                tgt = batch_seq["targets"]
                self.assertEqual(tp.shape, (2, 32, constants.N_ARROW_CLASSES))
                # Valid positions 0..n-1 must peak at mirrored target and secondary class.
                for step_i in range(n):
                    self.assertAlmostEqual(
                        float(tp[0, step_i, int(tgt[0, step_i])]), 0.80, places=2
                    )
                    sec_m = int(constants.MIRROR_TABLES[mode, int(secondary[step_i])])
                    self.assertAlmostEqual(float(tp[0, step_i, sec_m]), 0.12, places=2)
                    self.assertAlmostEqual(float(tp[0, step_i].sum()), 1.0, places=4)
                # Padded positions n..31 must remain zero.
                np.testing.assert_array_equal(tp[:, n:, :], 0.0)

                # DDCL step batch must also permute teacher_probs identically.
                ddcl_ex = datasets.build_ddcl_step_examples(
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

    def test_motif_v3_rhythm_context_exact_causality_k4_and_step_parity(self) -> None:
        """Verify Wave-4 [55..58] values, strict causality, K4 invariance, and cache."""
        # Sequence engineered with repeated motifs and consecutive D/U chains:
        # 0:L(0100->64? no, use _arrow_code), let's spell exact rows:
        # 0:D, 1:U, 2:D -> at s=3: consec_du[3]=3
        # 3:L -> resets -> at s=4: consec_du[4]=0
        # 4:D, 5:U, 6:R -> at s=7: D(7), U(8), R? No: use D(4),U(5),D(6) so at s=7 consec_du=3,
        # and at s=7 match candidate j=3? Let's test exact values cleanly!
        rows = [
            "0100",  # 0: D (consec_du before 0 = 0)
            "0010",  # 1: U (consec_du before 1 = 1)
            "0100",  # 2: D (consec_du before 2 = 2)
            "1000",  # 3: L (consec_du before 3 = 3)
            "0100",  # 4: D (consec_du before 4 = 0)
            "0010",  # 5: U (consec_du before 5 = 1)
            "0100",  # 6: D (consec_du before 6 = 2)
            "0001",  # 7: R (consec_du before 7 = 3)
        ]
        codes = np.array([_arrow_code(r) for r in rows], dtype=np.int64)
        # Beats: bar 0 (0.0..3.5) and bar 1 (4.0, 4.5, 5.0, 7.9 -> 7.9%4=3.9 vs 3.5 diff=0.4;
        # set beat[6]=2.0, beat[7]=4.0 and beat[3]=7.9 for circular wrap test: |(3.9)-(0.0)| -> 0.1<=0.125)
        beats = np.array([0.0, 0.5, 1.0, 7.9, 1.5, 2.0, 2.5, 4.0], dtype=np.float64)
        n = len(codes)
        top_k = 2
        cand_idx = np.full((n, top_k), -1, dtype=np.int64)
        cand_sim = np.zeros((n, top_k), dtype=np.float32)
        cand_lag = np.zeros((n, top_k), dtype=np.float32)
        # At t=7: candidate j=3 shares L<->R (m=1 LR flip) across p1(D==D), p2(U==U), p3(D==D),
        # consec_du[7]=3 == consec_du[3]=3, and circular bar phase |4.0%4 - 7.9%4| = 0.1 <= 0.125!
        cand_idx[7, 0] = 3
        cand_sim[7, 0] = 0.9
        cand_lag[7, 0] = 3.9
        # Candidate j=4 has p1(D!=L) -> p12_same_m=0, p123_same_m=0, consec_du[4]=0!=3 -> 0,
        # bar phase |0.0 - 1.5|=1.5 > 0.125 -> 0.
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
        # Candidate 0 at t=7 matches all 4 context flags.
        np.testing.assert_allclose(cf_seq[7, 0, 55:59], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
        # Candidate 1 at t=7 matches none.
        np.testing.assert_allclose(cf_seq[7, 1, 55:59], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

        # Bit-exact step-by-step vs vectorized sequence parity.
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

        # Strict causality: mutating codes[6:] must not change features[<=6].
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

        # Klein-4 invariance of [55:59] across all mirror modes 0..3.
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

        # Cache key separation in SelectionChart.get_motif_v3_candidates.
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
            ch = datasets.load_selection_split(ds_off, split="val")[0]
            cf_55, _, _ = ch.get_motif_v3_candidates(ds_off, mirror_mode=0)
            cf_59, _, _ = ch.get_motif_v3_candidates(ds_on, mirror_mode=0)
            self.assertEqual(cf_55.shape[-1], 55)
            self.assertEqual(cf_59.shape[-1], 59)
            np.testing.assert_allclose(cf_59[:, :, :55], cf_55, atol=1e-6)

    def test_future_rhythm_lookahead_exact_and_arrow_invariant(self) -> None:
        """Verify future rhythm lookahead values, zero arrow dependence, and cache key."""
        # Beats: 3 fast 16ths (0.25) -> gap (1.0) -> 2 fast 16ths (0.25)
        beats = np.array([0.0, 0.25, 0.5, 0.75, 1.75, 2.0, 2.25], dtype=np.float32)
        dt_prev = np.zeros_like(beats)
        dt_prev[1:] = beats[1:] - beats[:-1]
        dt_next = np.zeros_like(beats)
        dt_next[:-1] = beats[1:] - beats[:-1]

        feat = motif.compute_future_rhythm_lookahead_features(dt_prev, dt_next)
        self.assertEqual(feat.shape, (len(beats), 8))
        denom = float(np.log1p(constants.MAX_DELTA_BEATS))
        # At t=0: dt_next[0..3] = [0.25, 0.25, 0.25, 1.0]; dt_next[3]=1.0, dt_next[4]=0.25
        self.assertAlmostEqual(
            float(feat[0, 0]), float(np.log1p(1.0) / denom), places=5
        )  # dt_next_3
        self.assertAlmostEqual(
            float(feat[0, 1]), float(np.log1p(0.25) / denom), places=5
        )  # dt_next_4
        self.assertAlmostEqual(
            float(feat[0, 2]), float(np.log1p(1.0) / denom), places=5
        )  # max_ahead
        self.assertAlmostEqual(
            float(feat[0, 3]), float(np.log1p(0.25) / denom), places=5
        )  # min_ahead
        # From t=0, steps 0,1,2 have dt_next=0.25 (stream_len_ahead=3 -> 3/8).
        self.assertAlmostEqual(float(feat[0, 4]), 3.0 / 8.0, places=5)
        self.assertAlmostEqual(float(feat[0, 5]), 0.0, places=5)
        # Step t=3 is exiting fast stream into gap (dt_prev[3]=0.25, dt_next[3]=1.0).
        self.assertAlmostEqual(float(feat[3, 6]), 1.0, places=6)
        self.assertAlmostEqual(float(feat[3, 7]), 0.0, places=6)
        # Step t=4 is entering fast stream from gap (dt_prev[4]=1.0, dt_next[4]=0.25).
        self.assertAlmostEqual(float(feat[4, 6]), 0.0, places=6)
        self.assertAlmostEqual(float(feat[4, 7]), 1.0, places=6)
        # Behind step t=3 has 3 fast steps (dt_prev[1,2,3]=0.25 -> 3/8).
        self.assertAlmostEqual(float(feat[3, 5]), 3.0 / 8.0, places=5)

        # Chart-level aux invariance to future/all arrow mutations and K4 mirroring.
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
            ch = datasets.load_selection_split(ds_on, split="val")[0]
            aux_off = datasets.build_aux_features(ch, ds_off)
            aux_on = datasets.build_aux_features(ch, ds_on)
            self.assertEqual(aux_on.shape[1] - aux_off.shape[1], 8)
            zero_codes = np.zeros_like(ch.arrow_codes)
            ch_mut = dataclasses.replace(
                ch,
                arrow_codes=zero_codes,
                hold_states=hold_state.compute_causal_hold_states(zero_codes),
            )
            aux_mut = datasets.build_aux_features(ch_mut, ds_on)
            sl = ds_on.future_rhythm_lookahead_slice
            assert sl is not None
            np.testing.assert_allclose(
                aux_on[:, sl[0] : sl[1]], aux_mut[:, sl[0] : sl[1]], atol=1e-6
            )
            for mode in range(4):
                aux_m = datasets.build_aux_features(ch, ds_on, mirror_mode=mode)
                np.testing.assert_allclose(
                    aux_m[:, sl[0] : sl[1]], aux_on[:, sl[0] : sl[1]], atol=1e-6
                )

    def test_sample_ddcl_and_sequence_batch_fixed_seed_parity_and_v3_cap(self) -> None:
        """Verify pre-allocated batch collation <=1e-6 parity and Motif-v3 prewarm cap."""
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

            for tag, ds_cfg, pool_mert in (
                ("mert_pooled", ds_mert, True),
                ("mel_raw", ds_mel, False),
            ):
                with self.subTest(cfg=tag):
                    base_charts = datasets.load_selection_split(ds_cfg, split="train")
                    ch_full = base_charts[0]
                    # Mix full (>= ctx=16) and short (< ctx=16) charts to exercise
                    # both m==1 / m>1 groups and right-padding branches.
                    charts = [ch_full, _slice_selection_chart(ch_full, 9)]
                    kd_rng = np.random.default_rng(31)
                    probs_map = {}
                    for ch in charts:
                        p = kd_rng.uniform(
                            0.1, 1.0, size=(ch.n_steps, constants.N_ARROW_CLASSES)
                        ).astype(np.float32)
                        p /= p.sum(axis=-1, keepdims=True)
                        probs_map[(ch.song_key, ch.difficulty)] = (
                            datasets.TeacherChartDistribution(
                                n_steps=ch.n_steps,
                                probs=p.astype(np.float16),
                            )
                        )
                    bundle = datasets.TeacherKdBundle(
                        charts=probs_map, top_k=0, k4_tta=True
                    )

                    # 1) DDCL batch parity against explicit step-by-step reference.
                    seed = 2026
                    batch_size = 40
                    b_fast = datasets.sample_ddcl_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
                        batch_size=batch_size,
                        include_future_rhythm=True,
                        teacher_bundle=bundle,
                        pool_ddcl_mert=pool_mert,
                    )
                    rng_ref = np.random.default_rng(seed)
                    chart_ids = rng_ref.choice(
                        len(charts), size=batch_size, replace=True
                    )
                    grouped: dict[int, list[int]] = {}
                    for cid in chart_ids:
                        cid_i = int(cid)
                        t = int(rng_ref.integers(0, charts[cid_i].n_steps))
                        grouped.setdefault(cid_i, []).append(t)
                    ref_parts = []
                    for cid_i, steps in grouped.items():
                        mode = int(rng_ref.choice(ds_cfg.mirror_modes))
                        ref_parts.append(
                            datasets.build_ddcl_step_examples(
                                charts[cid_i],
                                np.asarray(steps, dtype=np.int64),
                                ds_cfg,
                                mirror_mode=mode,
                                include_future_rhythm=True,
                                teacher_bundle=bundle,
                                pool_ddcl_mert=pool_mert,
                            )
                        )
                    b_ref = {
                        k: np.concatenate([p[k] for p in ref_parts], axis=0)
                        for k in ref_parts[0]
                    }
                    self.assertEqual(set(b_fast.keys()), set(b_ref.keys()))
                    for k, ref_arr in b_ref.items():
                        if np.issubdtype(ref_arr.dtype, np.floating):
                            np.testing.assert_allclose(
                                b_fast[k], ref_arr, atol=1e-6, rtol=1e-6
                            )
                        else:
                            np.testing.assert_array_equal(b_fast[k], ref_arr)

                    # 2) Sequence batch parity + determinism + short-chart padding sentinels.
                    seq_a = datasets.sample_sequence_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
                        batch_size=24,
                        include_step_audio=True,
                        pool_step_mert=pool_mert,
                        teacher_bundle=bundle,
                    )
                    seq_b = datasets.sample_sequence_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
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

                    # Verify short-chart (len=9 < ctx=16) rows have exact right-padding sentinels.
                    short_rows = np.where(~seq_a["valid_mask"][:, -1])[0]
                    self.assertGreater(short_rows.size, 0)
                    r0 = int(short_rows[0])
                    self.assertTrue(
                        np.all(seq_a["prev_tokens"][r0, 9:] == constants.BLANK_TOKEN_ID)
                    )
                    self.assertTrue(np.all(seq_a["targets"][r0, 9:] == -100))
                    self.assertTrue(np.all(seq_a["aux"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["step_audio"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["teacher_probs"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["motif_cand_feats"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["motif_cand_targets"][r0, 9:] == 0))
                    self.assertTrue(np.all(~seq_a["motif_cand_valid"][r0, 9:]))

            # 3) precompute_selection_aux raises v3_cap >= 1_536 MiB when cap_bytes > 0.
            ch_cap = datasets.load_selection_split(ds_mert, split="val")[0]
            ch_cap._aux_cache.clear()
            ch_cap._motif_v3_cand_cache.clear()
            datasets.precompute_selection_aux([ch_cap], ds_mert, max_aux_cache_bytes=0)
            self.assertEqual(len(ch_cap._aux_cache), 0)
            self.assertEqual(len(ch_cap._motif_v3_cand_cache), 0)

            datasets.precompute_selection_aux(
                [ch_cap],
                ds_mert,
                max_aux_cache_bytes=512 * 1024 * 1024,
                max_v3_cache_bytes=None,
            )
            self.assertEqual(len(ch_cap._motif_v3_cand_cache), 4)
            sample_cf = next(iter(ch_cap._motif_v3_cand_cache.values()))[0]
            self.assertEqual(sample_cf.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
