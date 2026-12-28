from __future__ import annotations

import numpy as np

from stepcovnet.stage2 import constants, motif_index, motif_v3_batch


def test_motif_v3_batch_edge_branches() -> None:
    # Empty / all-None / zero-K tables return None.
    assert (
        motif_v3_batch.build_v3_group_batch_tables(
            [], real_b_cnt=0, max_n=0, min_sim=0.5, include_prev_cont=False
        )
        is None
    )
    assert (
        motif_v3_batch.build_v3_group_batch_tables(
            [None], real_b_cnt=1, max_n=4, min_sim=0.5, include_prev_cont=False
        )
        is None
    )
    empty_k = motif_index.CausalMotifIndex(
        match_idx=np.zeros(2, dtype=np.int64),
        match_sim=np.zeros(2, dtype=np.float32),
        match_beat_lag=np.zeros(2, dtype=np.float32),
        cand_idx=np.zeros((2, 0), dtype=np.int64),
        cand_sim=np.zeros((2, 0), dtype=np.float32),
        cand_beat_lag=np.zeros((2, 0), dtype=np.float32),
    )
    assert (
        motif_v3_batch.build_v3_group_batch_tables(
            [empty_k], real_b_cnt=1, max_n=2, min_sim=0.5, include_prev_cont=False
        )
        is None
    )
    # Mix of None, 0-length index, and K=1 with include_prev_cont=True (pads slots < n_cont).
    zero_len = motif_index.CausalMotifIndex(
        match_idx=np.zeros(0, dtype=np.int64),
        match_sim=np.zeros(0, dtype=np.float32),
        match_beat_lag=np.zeros(0, dtype=np.float32),
    )
    one_k = motif_index.CausalMotifIndex(
        match_idx=np.array([-1, 0, 1], dtype=np.int64),
        match_sim=np.array([0.0, 0.9, 0.9], dtype=np.float32),
        match_beat_lag=np.array([0.0, 1.0, 1.0], dtype=np.float32),
    )
    tbl = motif_v3_batch.build_v3_group_batch_tables(
        [None, zero_len, one_k],
        real_b_cnt=3,
        max_n=3,
        min_sim=0.5,
        include_prev_cont=True,
    )
    assert tbl is not None
    assert tbl.total_k > tbl.k_cap

    # build_v3_group_step_inputs with empty groups returns [].
    assert (
        motif_v3_batch.build_v3_group_step_inputs(
            [],
            0,
            real_b_cnt=0,
            max_n=0,
            active_mask=np.zeros(0, dtype=bool),
            generated_lists=[],
            consec_du_hists=[],
            generated_codes_pad=np.zeros((0, 0), dtype=np.int64),
            consec_du_pad=np.zeros((0, 0), dtype=np.int64),
            bar_phase_pad=np.zeros((0, 0), dtype=np.float32),
            ref_charts=[],
        )
        == []
    )

    # Inactive row + fallback path + tables=None path + out-of-range t_idx.
    d_cand = constants.MOTIF_V3_CAND_PLUS_DIM
    grp_none = {
        "cf_np": np.zeros((2, 1, tbl.total_k, d_cand), dtype=np.float32),
        "ct_np": np.zeros((2, 1, tbl.total_k, 4), dtype=np.int64),
        "cv_np": np.zeros((2, 1, tbl.total_k), dtype=bool),
        "motif_min_sim": 0.5,
        "use_prev_cont": True,
        "use_rhythm_context": True,
        "motif_idxs": [None, None],
    }
    res_none = motif_v3_batch.build_v3_group_step_inputs(
        [grp_none],
        1,
        real_b_cnt=2,
        max_n=3,
        active_mask=np.array([False, True]),
        generated_lists=[[], [64]],
        consec_du_hists=[[], [0, 1]],
        generated_codes_pad=np.full((2, 3), -1, dtype=np.int64),
        consec_du_pad=np.zeros((2, 3), dtype=np.int64),
        bar_phase_pad=np.zeros((2, 3), dtype=np.float32),
        ref_charts=[type("_C", (), {"beats": np.arange(3, dtype=np.float64)})()] * 2,
    )
    assert len(res_none) == 1 and not np.any(grp_none["cv_np"])

    # Fallback path (generated_lists shorter than t) with active m_idx=None and active m_idx!=None.
    grp_fb = {
        "cf_np": np.zeros((2, 1, tbl.total_k, d_cand), dtype=np.float32),
        "ct_np": np.zeros((2, 1, tbl.total_k, 4), dtype=np.int64),
        "cv_np": np.zeros((2, 1, tbl.total_k), dtype=bool),
        "motif_min_sim": 0.5,
        "use_prev_cont": True,
        "use_rhythm_context": True,
        "motif_idxs": [None, one_k],
    }
    motif_v3_batch.build_v3_group_step_inputs(
        [grp_fb],
        2,
        real_b_cnt=2,
        max_n=3,
        active_mask=np.array([True, True]),
        generated_lists=[[64, 16], [64]],  # item 1 len 1 < t=2 -> fallback!
        consec_du_hists=[[0], [0]],
        generated_codes_pad=np.full((2, 3), -1, dtype=np.int64),
        consec_du_pad=np.zeros((2, 3), dtype=np.int64),
        bar_phase_pad=np.zeros((2, 3), dtype=np.float32),
        ref_charts=[type("_C", (), {"beats": np.arange(3, dtype=np.float64)})()] * 2,
    )
    assert grp_fb["cv_np"].shape == (2, 1, tbl.total_k)
    # Also hit inactive row in fallback loop (365) and short consec_du_hists (326->318).
    grp_fb2 = {
        "cf_np": np.zeros((2, 1, tbl.total_k, d_cand), dtype=np.float32),
        "ct_np": np.zeros((2, 1, tbl.total_k, 4), dtype=np.int64),
        "cv_np": np.zeros((2, 1, tbl.total_k), dtype=bool),
        "motif_min_sim": 0.5,
        "use_prev_cont": True,
        "use_rhythm_context": True,
        "motif_idxs": [None, one_k],
    }
    motif_v3_batch.build_v3_group_step_inputs(
        [grp_fb2],
        2,
        real_b_cnt=2,
        max_n=3,
        active_mask=np.array([False, True]),
        generated_lists=[[], [64]],
        consec_du_hists=[[], [0]],
        generated_codes_pad=np.full((2, 3), -1, dtype=np.int64),
        consec_du_pad=np.zeros((2, 3), dtype=np.int64),
        bar_phase_pad=np.zeros((2, 3), dtype=np.float32),
        ref_charts=[type("_C", (), {"beats": np.arange(3, dtype=np.float64)})()] * 2,
    )
    grp_short_cdu = {
        "cf_np": np.zeros((1, 1, tbl.total_k, d_cand), dtype=np.float32),
        "ct_np": np.zeros((1, 1, tbl.total_k, 4), dtype=np.int64),
        "cv_np": np.zeros((1, 1, tbl.total_k), dtype=bool),
        "motif_min_sim": 0.5,
        "use_prev_cont": True,
        "use_rhythm_context": True,
        "motif_idxs": [one_k],
    }
    motif_v3_batch.build_v3_group_step_inputs(
        [grp_short_cdu],
        1,
        real_b_cnt=1,
        max_n=3,
        active_mask=np.array([True]),
        generated_lists=[[64]],
        consec_du_hists=[[0]],
        generated_codes_pad=np.full((1, 3), -1, dtype=np.int64),
        consec_du_pad=np.zeros((1, 3), dtype=np.int64),
        bar_phase_pad=np.zeros((1, 3), dtype=np.float32),
        ref_charts=[type("_C", (), {"beats": np.arange(3, dtype=np.float64)})()],
    )

    # fill_v3_candidates_step_batch with no valid rows (all active False) returns cleanly.
    out_f = np.zeros((3, tbl.total_k, d_cand), dtype=np.float32)
    out_t = np.zeros((3, tbl.total_k, 4), dtype=np.int64)
    out_v = np.zeros((3, tbl.total_k), dtype=bool)
    motif_v3_batch.fill_v3_candidates_step_batch(
        tbl,
        1,
        active_mask=np.array([False, False, False]),
        codes_mat=np.zeros((3, 3), dtype=np.int64),
        bar_phase_pad=np.zeros((3, 3), dtype=np.float32),
        consec_du_mat=np.zeros((3, 3), dtype=np.int64),
        include_prev_cont=True,
        include_rhythm_context=True,
        out_feats=out_f,
        out_targets=out_t,
        out_valid=out_v,
    )
    assert not np.any(out_v)

    # All valid prev-cont candidates match on 2-step history -> `rem` is empty (145->149).
    match2_idx = motif_index.CausalMotifIndex(
        match_idx=np.array([-1, -1, 1, 2], dtype=np.int64),
        match_sim=np.array([0.0, 0.0, 0.9, 0.9], dtype=np.float32),
        match_beat_lag=np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
    )
    tbl_m2 = motif_v3_batch.build_v3_group_batch_tables(
        [match2_idx],
        real_b_cnt=1,
        max_n=4,
        min_sim=0.5,
        include_prev_cont=True,
    )
    assert tbl_m2 is not None
    out_f2 = np.zeros((1, tbl_m2.total_k, d_cand), dtype=np.float32)
    out_t2 = np.zeros((1, tbl_m2.total_k, 4), dtype=np.int64)
    out_v2 = np.zeros((1, tbl_m2.total_k), dtype=bool)
    motif_v3_batch.fill_v3_candidates_step_batch(
        tbl_m2,
        3,
        active_mask=np.array([True]),
        codes_mat=np.array([[64, 64, 64, -1]], dtype=np.int64),
        bar_phase_pad=np.zeros((1, 4), dtype=np.float32),
        consec_du_mat=np.zeros((1, 4), dtype=np.int64),
        include_prev_cont=True,
        include_rhythm_context=True,
        out_feats=out_f2,
        out_targets=out_t2,
        out_valid=out_v2,
    )
    assert bool(np.any(out_v2))
