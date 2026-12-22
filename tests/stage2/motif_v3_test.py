from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stage2 import hold_state, motif, motif_index, motif_v3, motif_v3_batch


class SelectionMotifV3Test(unittest.TestCase):
    def test_motif_facade_reexports(self) -> None:
        for sym in motif.__all__:
            self.assertTrue(hasattr(motif, sym), sym)

    def test_consec_du_tracking_and_m_star_step_vs_seq_parity(self) -> None:
        # Step codes: D=4 (0100), U=16 (0010), L=1 (1000? no, L=64 (1000) -> 4^3=64),
        # R=1 (0001), empty=0.
        codes = np.array([16, 4, 16, 0, 64, 4, 16], dtype=np.int64)
        # update_consec_du tracks consecutive single-step D(0100=16)/U(0010=4)? wait:
        # check against _causal_consec_du_counts directly.
        seq_counts = motif_v3._causal_consec_du_counts(codes, len(codes))
        cur = 0
        step_counts = []
        for c in codes:
            step_counts.append(cur)
            cur = motif_v3.update_consec_du(cur, int(c))
        np.testing.assert_array_equal(seq_counts, step_counts)

        # Build a 2-candidate CausalMotifIndex testing all 4 M* branches.
        n = len(codes)
        cand_idx = np.full((n, 2), -1, dtype=np.int64)
        cand_sim = np.zeros((n, 2), dtype=np.float32)
        cand_lag = np.zeros((n, 2), dtype=np.float32)
        cand_idx[5, 0] = 2
        cand_sim[5, 0] = 0.9
        cand_lag[5, 0] = 3.0
        cand_idx[6, 0] = 2
        cand_sim[6, 0] = 0.95
        cand_lag[6, 0] = 4.0
        idx = motif_index.CausalMotifIndex(
            match_idx=cand_idx[:, 0],
            match_sim=cand_sim[:, 0],
            match_beat_lag=cand_lag[:, 0],
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_lag,
        )

        # Sequence vs step parity across all combinations of prev_cont & rhythm_context.
        beats = np.arange(n, dtype=np.float64) * 0.5
        for prev_cont in (False, True):
            for rhythm_ctx in (False, True):
                cf_seq, ct_seq, cv_seq = motif_v3.compute_motif_v3_candidates_sequence(
                    codes,
                    idx,
                    min_sim=0.0,
                    include_prev_cont=prev_cont,
                    include_rhythm_context=rhythm_ctx,
                    beats=beats,
                )
                for t in range(n):
                    cf_s, ct_s, cv_s = motif_v3.motif_v3_candidates_for_step(
                        t,
                        codes[:t],
                        idx,
                        min_sim=0.0,
                        include_prev_cont=prev_cont,
                        include_rhythm_context=rhythm_ctx,
                        beats=beats,
                    )
                    np.testing.assert_allclose(cf_s, cf_seq[t], atol=1e-6)
                    np.testing.assert_array_equal(ct_s, ct_seq[t])
                    np.testing.assert_array_equal(cv_s, cv_seq[t])

        # Verify Klein-4 equivariance of target candidates across modes 0..3.
        _, ct_base, _ = motif_v3.compute_motif_v3_candidates_sequence(
            codes, idx, min_sim=0.0, include_prev_cont=True
        )
        for mode in range(4):
            m_codes = hold_state.mirror_arrow_codes(codes, mode)
            _, ct_m, _ = motif_v3.compute_motif_v3_candidates_sequence(
                m_codes, idx, min_sim=0.0, include_prev_cont=True
            )
            np.testing.assert_array_equal(ct_m[:, :, 0], ct_base[:, :, mode])

        # Empty chart edge case.
        empty_cf, empty_ct, empty_cv = motif_v3.compute_motif_v3_candidates_sequence(
            np.empty(0, dtype=np.int64),
            motif_index.CausalMotifIndex(
                match_idx=np.empty(0, dtype=np.int64),
                match_sim=np.empty(0, dtype=np.float32),
                match_beat_lag=np.empty(0, dtype=np.float32),
            ),
        )
        self.assertEqual(empty_cf.shape[0], 0)
        self.assertEqual(empty_ct.shape[0], 0)
        self.assertEqual(empty_cv.shape[0], 0)

    def test_batched_step_motif_v3_bit_exact_parity(self) -> None:
        rng = np.random.default_rng(2026)
        b_cnt, max_n, k_cap = 6, 24, 8
        lengths = [24, 18, 12, 24, 9, 15]
        codes_mat = rng.integers(0, 256, size=(b_cnt, max_n), dtype=np.int64)
        beats_mat = np.broadcast_to(
            np.arange(max_n, dtype=np.float64)[np.newaxis, :] * 0.25, (b_cnt, max_n)
        ).copy()
        bar_phase_pad = np.mod(beats_mat, 4.0)
        cdu_mat = np.zeros((b_cnt, max_n + 1), dtype=np.int64)
        idxs: list[motif_index.CausalMotifIndex | None] = []
        for b in range(b_cnt):
            cur = 0
            for t in range(max_n):
                cdu_mat[b, t] = cur
                cur = motif_v3.update_consec_du(cur, int(codes_mat[b, t]))
            cdu_mat[b, max_n] = cur
            if b == 4:
                idxs.append(None)
                continue
            ns = lengths[b]
            c_idx = np.full((ns, k_cap), -1, dtype=np.int64)
            for t in range(1, ns):
                c_idx[t] = rng.integers(-1, t, size=k_cap)
            c_sim = rng.uniform(0.3, 1.0, size=(ns, k_cap)).astype(np.float32)
            c_lag = rng.uniform(0.0, 48.0, size=(ns, k_cap)).astype(np.float32)
            idxs.append(
                motif_index.CausalMotifIndex(
                    match_idx=c_idx[:, 0],
                    match_sim=c_sim[:, 0],
                    match_beat_lag=c_lag[:, 0],
                    cand_idx=c_idx,
                    cand_sim=c_sim,
                    cand_beat_lag=c_lag,
                )
            )

        for prev_cont in (False, True):
            for rhythm_ctx in (False, True):
                tables = motif_v3_batch.build_v3_group_batch_tables(
                    idxs,
                    real_b_cnt=b_cnt,
                    max_n=max_n,
                    min_sim=0.45,
                    include_prev_cont=prev_cont,
                )
                assert tables is not None
                cand_dim = (
                    motif_v3.MOTIF_V3_CAND_PLUS_DIM
                    if rhythm_ctx
                    else motif_v3.MOTIF_V3_CAND_DIM
                )
                cf_bat = np.zeros((b_cnt, tables.total_k, cand_dim), dtype=np.float32)
                ct_bat = np.zeros((b_cnt, tables.total_k, 4), dtype=np.int64)
                cv_bat = np.zeros((b_cnt, tables.total_k), dtype=bool)
                cf_ref = np.zeros_like(cf_bat)
                ct_ref = np.zeros_like(ct_bat)
                cv_ref = np.zeros_like(cv_bat)
                for t in range(max_n):
                    active = np.array(
                        [t < lengths[b] for b in range(b_cnt)], dtype=bool
                    )
                    motif_v3_batch.fill_v3_candidates_step_batch(
                        tables,
                        t,
                        active_mask=active,
                        codes_mat=codes_mat,
                        bar_phase_pad=bar_phase_pad,
                        consec_du_mat=cdu_mat,
                        include_prev_cont=prev_cont,
                        include_rhythm_context=rhythm_ctx,
                        out_feats=cf_bat,
                        out_targets=ct_bat,
                        out_valid=cv_bat,
                    )
                    cf_ref.fill(0.0)
                    ct_ref.fill(0)
                    cv_ref.fill(False)
                    for b in range(b_cnt):
                        if active[b] and idxs[b] is not None:
                            motif_v3.motif_v3_candidates_for_step(
                                t,
                                codes_mat[b, :t],
                                idxs[b],
                                min_sim=0.45,
                                include_prev_cont=prev_cont,
                                include_rhythm_context=rhythm_ctx,
                                beats=beats_mat[b],
                                consec_du=cdu_mat[b, : t + 1],
                                out_feats=cf_ref[b],
                                out_targets=ct_ref[b],
                                out_valid=cv_ref[b],
                            )
                    np.testing.assert_array_equal(cv_bat, cv_ref)
                    np.testing.assert_array_equal(ct_bat, ct_ref)
                    np.testing.assert_array_equal(cf_bat, cf_ref)

    def test_uncapped_consec_du_history_matches_capped_sequence_training(self) -> None:
        """Uncapped update_consec_du history matches capped training consec_du_match (>=3)."""
        # 7 consecutive single D(16)/U(4) steps -> uncapped consec_du = [0, 1, 2, 3, 4, 5, 6].
        codes = np.array([16, 4, 16, 4, 16, 4, 16], dtype=np.int64)
        n = len(codes)
        beats = np.arange(n, dtype=np.float64) * 0.25
        c_idx = np.full((n, 2), -1, dtype=np.int64)
        c_sim = np.zeros((n, 2), dtype=np.float32)
        c_lag = np.zeros((n, 2), dtype=np.float32)
        # Step t=6 (streak=6 -> capped 3) attends to candidate j=4 (streak=4 -> capped 3).
        c_idx[6, 0] = 4
        c_sim[6, 0] = 0.95
        c_lag[6, 0] = 0.5
        idx = motif_index.CausalMotifIndex(
            match_idx=c_idx[:, 0],
            match_sim=c_sim[:, 0],
            match_beat_lag=c_lag[:, 0],
            cand_idx=c_idx,
            cand_sim=c_sim,
            cand_beat_lag=c_lag,
        )

        cf_seq, _, _ = motif_v3.compute_motif_v3_candidates_sequence(
            codes,
            idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        self.assertEqual(float(cf_seq[6, 0, 57]), 1.0)

        cdu_mat = np.zeros((1, n + 1), dtype=np.int64)
        cur = 0
        for t in range(n):
            cdu_mat[0, t] = cur
            cur = motif_v3.update_consec_du(cur, int(codes[t]))
        cdu_mat[0, n] = cur
        self.assertEqual(int(cdu_mat[0, 4]), 4)
        self.assertEqual(int(cdu_mat[0, 6]), 6)

        cf_step, _, _ = motif_v3.motif_v3_candidates_for_step(
            6,
            codes[:6],
            idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
            consec_du=cdu_mat[0, :7],
        )
        np.testing.assert_allclose(cf_step, cf_seq[6], atol=1e-6)

        tables = motif_v3_batch.build_v3_group_batch_tables(
            [idx],
            real_b_cnt=1,
            max_n=n,
            min_sim=0.0,
            include_prev_cont=True,
        )
        assert tables is not None
        cf_bat = np.zeros(
            (1, tables.total_k, motif_v3.MOTIF_V3_CAND_PLUS_DIM), dtype=np.float32
        )
        ct_bat = np.zeros((1, tables.total_k, 4), dtype=np.int64)
        cv_bat = np.zeros((1, tables.total_k), dtype=bool)
        motif_v3_batch.fill_v3_candidates_step_batch(
            tables,
            6,
            active_mask=np.array([True], dtype=bool),
            codes_mat=codes[np.newaxis, :],
            bar_phase_pad=np.mod(beats[np.newaxis, :], 4.0),
            consec_du_mat=cdu_mat,
            include_prev_cont=True,
            include_rhythm_context=True,
            out_feats=cf_bat,
            out_targets=ct_bat,
            out_valid=cv_bat,
        )
        np.testing.assert_allclose(cf_bat[0], cf_seq[6], atol=1e-6)

    def test_motif_v3_public_edge_cases(self) -> None:
        # Out-of-range arrow code keeps prev_count unchanged.
        self.assertEqual(motif_v3.update_consec_du(2, 999), 2)
        self.assertEqual(motif_v3.update_consec_du(2, -1), 2)

        # Two-step chart with include_prev_cont=True hits n_steps == 2 branch.
        codes = np.array([64, 16], dtype=np.int64)
        c_idx = np.array([[-1, -1], [0, -1]], dtype=np.int64)
        c_sim = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        c_lag = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        idx = motif_index.CausalMotifIndex(
            match_idx=c_idx[:, 0],
            match_sim=c_sim[:, 0],
            match_beat_lag=c_lag[:, 0],
            cand_idx=c_idx,
            cand_sim=c_sim,
            cand_beat_lag=c_lag,
        )
        cf, ct, cv = motif_v3.compute_motif_v3_candidates_sequence(
            codes,
            idx,
            min_sim=1.0,  # clamps denom < 1e-6
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=None,
        )
        self.assertEqual(cf.shape, (2, 4, motif_v3.MOTIF_V3_CAND_PLUS_DIM))
        self.assertTrue(bool(cv[1, 0]))
        self.assertEqual(ct.shape, (2, 4, 4))

        # Step helper with sim > 1.0, lag <= 0, beats=None, short consec_du.
        cf_s, _, _ = motif_v3.motif_v3_candidates_for_step(
            1,
            codes[:1],
            motif_index.CausalMotifIndex(
                match_idx=np.array([-1, 0], dtype=np.int64),
                match_sim=np.array([0.0, 1.5], dtype=np.float32),
                match_beat_lag=np.array([0.0, 0.0], dtype=np.float32),
                cand_idx=c_idx,
                cand_sim=np.array([[0.0, 0.0], [1.5, 0.0]], dtype=np.float32),
                cand_beat_lag=c_lag,
            ),
            min_sim=0.5,
            include_rhythm_context=True,
            beats=None,
            consec_du=[],
        )
        self.assertEqual(float(cf_s[0, 1]), 1.0)
        self.assertEqual(float(cf_s[0, 2]), 0.0)

        # Out-of-range code in sequence consec_du and full 2-step K4 match (no rem).
        codes_4 = np.array([64, 16, 64, 16, 1], dtype=np.int64)
        c4_idx = np.full((5, 1), -1, dtype=np.int64)
        c4_idx[4, 0] = 2
        idx_4 = motif_index.CausalMotifIndex(
            match_idx=c4_idx[:, 0],
            match_sim=np.full(5, 0.9, dtype=np.float32),
            match_beat_lag=np.full(5, 1.0, dtype=np.float32),
            cand_idx=c4_idx,
            cand_sim=np.full((5, 1), 0.9, dtype=np.float32),
            cand_beat_lag=np.full((5, 1), 1.0, dtype=np.float32),
        )
        _, _, cv4 = motif_v3.compute_motif_v3_candidates_sequence(
            codes_4, idx_4, include_prev_cont=True, include_rhythm_context=True
        )
        self.assertTrue(bool(cv4[4, 0]))
        codes_oob = np.array([999, 16, 4], dtype=np.int64)
        self.assertEqual(
            motif_v3._causal_consec_du_counts(codes_oob, 3).tolist(), [0, 0, 1]
        )
        self.assertEqual(motif_v3._causal_consec_du_counts(codes_oob, 0).shape, (0,))

        # Scalar _scale_sim clamp (denom < 1e-6) and vectorized _resolve_m_star_seq
        # both_prev=False (j_prev == 0) + all-matched (rem all False).
        cf_clamp, _, _ = motif_v3.motif_v3_candidates_for_step(
            1,
            codes[:1],
            idx,
            min_sim=1.0,
        )
        self.assertEqual(float(cf_clamp[0, 1]), 0.0)
        c_j0 = np.full((3, 1), -1, dtype=np.int64)
        c_j0[1, 0] = 0
        idx_j0 = motif_index.CausalMotifIndex(
            match_idx=c_j0[:, 0],
            match_sim=np.full(3, 0.9, dtype=np.float32),
            match_beat_lag=np.full(3, 1.0, dtype=np.float32),
            cand_idx=c_j0,
            cand_sim=np.full((3, 1), 0.9, dtype=np.float32),
            cand_beat_lag=np.full((3, 1), 1.0, dtype=np.float32),
        )
        motif_v3.compute_motif_v3_candidates_sequence(
            np.array([64, 64, 16], dtype=np.int64), idx_j0, include_prev_cont=True
        )
        c_2m = np.full((5, 1), -1, dtype=np.int64)
        c_2m[3, 0] = 1
        idx_2m = motif_index.CausalMotifIndex(
            match_idx=c_2m[:, 0],
            match_sim=np.full(5, 0.9, dtype=np.float32),
            match_beat_lag=np.full(5, 1.0, dtype=np.float32),
            cand_idx=c_2m,
            cand_sim=np.full((5, 1), 0.9, dtype=np.float32),
            cand_beat_lag=np.full((5, 1), 1.0, dtype=np.float32),
        )
        motif_v3.compute_motif_v3_candidates_sequence(
            np.array([16, 64, 16, 64, 1], dtype=np.int64),
            idx_2m,
            include_prev_cont=True,
        )


if __name__ == "__main__":
    unittest.main()
