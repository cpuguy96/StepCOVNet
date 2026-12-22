from __future__ import annotations

from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    models,
    motif,
    motif_index,
    motif_v2_batch,
)
from stepcovnet.stage2.evaluation import ensemble_generate


def _make_random_motif_index(
    rng: np.random.Generator,
    n_steps: int,
    *,
    top_k: int | None,
    with_no_match: bool = True,
) -> motif_index.CausalMotifIndex:
    m_idx = np.full((n_steps,), -1, dtype=np.int64)
    m_sim = np.zeros((n_steps,), dtype=np.float32)
    m_lag = np.zeros((n_steps,), dtype=np.float32)
    for t in range(1, n_steps):
        if with_no_match and rng.random() < 0.15:
            continue
        m_idx[t] = int(rng.integers(0, t))
        m_sim[t] = float(rng.uniform(0.3, 1.0))
        m_lag[t] = float(rng.uniform(0.0, 20.0))

    c_idx = c_sim = c_lag = None
    if top_k is not None:
        c_idx = np.full((n_steps, top_k), -1, dtype=np.int64)
        c_sim = np.zeros((n_steps, top_k), dtype=np.float32)
        c_lag = np.zeros((n_steps, top_k), dtype=np.float32)
        for t in range(1, n_steps):
            if m_idx[t] < 0 and rng.random() < 0.5:
                continue
            c_idx[t, 0] = m_idx[t]
            c_sim[t, 0] = m_sim[t]
            c_lag[t, 0] = m_lag[t]
            for k in range(1, top_k):
                if rng.random() < 0.2:
                    continue
                c_idx[t, k] = int(rng.integers(0, t))
                c_sim[t, k] = float(rng.uniform(0.7, 1.0))
                c_lag[t, k] = float(rng.uniform(0.0, 20.0))
    return motif_index.CausalMotifIndex(
        match_idx=m_idx,
        match_sim=m_sim,
        match_beat_lag=m_lag,
        cand_idx=c_idx,
        cand_sim=c_sim,
        cand_beat_lag=c_lag,
    )


def test_fill_v2_features_step_batch_bit_exact_against_scalar() -> None:
    """``fill_v2_features_step_batch`` matches scalar ``motif_features_for_step`` at ``atol=0.0``."""
    rng = np.random.default_rng(123)
    b_cnt = 6
    max_n = 24
    codes_mat = rng.integers(0, 256, size=(b_cnt, max_n), dtype=np.int64)
    # Inject repeated K4-mirrored phrases to trigger score=1/2/3 tie-breaking & switches.
    codes_mat[0, 6:10] = constants.MIRROR_TABLES[1, codes_mat[0, 2:6]]
    codes_mat[1, 8:12] = constants.MIRROR_TABLES[2, codes_mat[1, 3:7]]
    codes_mat[2, 10:14] = constants.MIRROR_TABLES[3, codes_mat[2, 4:8]]

    m_idxs: list[motif_index.CausalMotifIndex | None] = [
        _make_random_motif_index(rng, max_n, top_k=5),
        _make_random_motif_index(rng, max_n - 4, top_k=5),
        _make_random_motif_index(rng, max_n, top_k=None),
        None,
        _make_random_motif_index(rng, max_n, top_k=3),
        _make_random_motif_index(rng, max_n - 2, top_k=5),
    ]
    min_sim = 0.55
    tables = motif_v2_batch.build_v2_group_batch_tables(
        m_idxs, real_b_cnt=b_cnt, max_n=max_n, min_sim=min_sim
    )
    assert tables is not None

    for ver in (1, 2, 3):
        dim = motif.motif_feature_dim(ver)
        out_batch = np.empty((b_cnt, dim), dtype=np.float32)
        for t in range(max_n):
            active = np.array(
                [True, t < max_n - 4, True, True, t % 3 != 0, t < max_n - 2],
                dtype=bool,
            )
            motif_v2_batch.fill_v2_features_step_batch(
                tables,
                t,
                active_mask=active,
                codes_mat=codes_mat,
                version=ver,
                out_feats=out_batch,
            )
            for b in range(b_cnt):
                if not active[b] or m_idxs[b] is None:
                    np.testing.assert_array_equal(out_batch[b], 0.0)
                else:
                    m_obj = m_idxs[b]
                    assert m_obj is not None
                    expected = motif.motif_features_for_step(
                        t,
                        codes_mat[b, :t],
                        m_obj,
                        min_sim=min_sim,
                        version=ver,
                    )
                    np.testing.assert_array_equal(out_batch[b], expected)


def test_batched_ensemble_generate_motif_v2_matches_single_chart_parity() -> None:
    """End-to-end ``motif_version=2`` batched ensemble decode matches scalar single-chart decode."""
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            use_motif_input=True,
            motif_version=2,
            motif_top_k=4,
            motif_min_lag_beats=0.5,
            motif_min_sim=0.0,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )
    torch.manual_seed(202)
    m1 = models.build_selection_model(exp).eval()
    m2 = models.build_selection_model(exp).eval()
    dev = torch.device("cpu")
    rng = np.random.default_rng(99)

    def _toy_chart(n_steps: int) -> datasets.SelectionChart:
        ch = datasets.SelectionChart(
            song_key="pack/v2_song",
            difficulty="Challenge",
            meter=10,
            bpm=140.0,
            density=4.0,
            times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
            beats=np.linspace(0.0, 2.5, n_steps, dtype=np.float64),
            arrow_codes=np.ones((n_steps,), dtype=np.int64),
            delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=np.zeros((n_steps, 4), dtype=np.float32),
            audio_path="",
        )
        m_obj = _make_random_motif_index(rng, n_steps, top_k=4, with_no_match=False)
        ch.get_motif_index = mock.create_autospec(  # type: ignore[method-assign]
            ch.get_motif_index, return_value=m_obj
        )
        return ch

    ch_a = _toy_chart(12)
    ch_b = _toy_chart(9)
    batched = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        [(m1, exp), (m2, exp)],
        [[ch_a, ch_a], [ch_b, ch_b]],
        [0.5, 0.5],
        device=dev,
        greedy=True,
        seeds=[7, 11],
        precision="fp32",
    )
    # Compare vectorized motif_v2_batch vs scalar motif_features_for_step under
    # identical B=2 GEMM batching so B=1 GEMV vs B=2 GEMM rounding cannot flake.
    with mock.patch.object(
        motif_v2_batch, "build_v2_group_step_features", return_value=None, autospec=True
    ):
        batched_scalar = (
            ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                [(m1, exp), (m2, exp)],
                [[ch_a, ch_a], [ch_b, ch_b]],
                [0.5, 0.5],
                device=dev,
                greedy=True,
                seeds=[7, 11],
                precision="fp32",
            )
        )
    np.testing.assert_array_equal(batched[0], batched_scalar[0])
    np.testing.assert_array_equal(batched[1], batched_scalar[1])


def test_build_v2_group_batch_tables_and_step_features_edge_cases() -> None:
    empty_idx = motif_index.CausalMotifIndex(
        match_idx=np.zeros((0,), dtype=np.int64),
        match_sim=np.zeros((0,), dtype=np.float32),
        match_beat_lag=np.zeros((0,), dtype=np.float32),
    )
    assert (
        motif_v2_batch.build_v2_group_batch_tables(
            [None], real_b_cnt=1, max_n=4, min_sim=0.5
        )
        is None
    )
    assert (
        motif_v2_batch.build_v2_group_batch_tables(
            [empty_idx], real_b_cnt=0, max_n=4, min_sim=0.5
        )
        is None
    )
    tables_empty = motif_v2_batch.build_v2_group_batch_tables(
        [empty_idx], real_b_cnt=1, max_n=4, min_sim=0.5
    )
    assert tables_empty is not None
    assert bool(tables_empty.has_motif[0]) is True

    # mot_sl is None -> returns None immediately.
    assert (
        motif_v2_batch.build_v2_group_step_features(
            {"mot_sl": None},
            0,
            real_b_cnt=1,
            max_n=4,
            active_mask=np.array([True]),
            generated_lists=[[]],
            generated_codes_pad=np.full((1, 4), -1, dtype=np.int64),
            step_cache={},
        )
        is None
    )

    # All motif_idxs None -> tables is None, caches and returns zeros.
    grp_none = {
        "mot_sl": slice(0, 84),
        "motif_idxs": [None, None],
        "motif_min_sim": 0.5,
        "motif_version": 2,
    }
    cache_none: dict[tuple[object, ...], np.ndarray] = {}
    out_none = motif_v2_batch.build_v2_group_step_features(
        grp_none,
        1,
        real_b_cnt=2,
        max_n=4,
        active_mask=np.array([True, False]),
        generated_lists=[[1], [1]],
        generated_codes_pad=np.full((2, 4), -1, dtype=np.int64),
        step_cache=cache_none,
    )
    assert out_none is not None
    np.testing.assert_array_equal(out_none, 0.0)
    # Second call hits step_cache.
    out_cached = motif_v2_batch.build_v2_group_step_features(
        grp_none,
        1,
        real_b_cnt=2,
        max_n=4,
        active_mask=np.array([True, False]),
        generated_lists=[[1], [1]],
        generated_codes_pad=np.full((2, 4), -1, dtype=np.int64),
        step_cache=cache_none,
    )
    assert out_cached is out_none

    # Fallback path when an active item has len(generated_lists[b]) < t,
    # alongside an inactive item and a None motif index.
    rng = np.random.default_rng(7)
    m_obj = _make_random_motif_index(rng, 4, top_k=2, with_no_match=False)
    grp_fb = {
        "mot_sl": slice(0, 84),
        "motif_idxs": [m_obj, None, m_obj],
        "motif_min_sim": 0.0,
        "motif_version": 2,
    }
    out_fb = motif_v2_batch.build_v2_group_step_features(
        grp_fb,
        2,
        real_b_cnt=3,
        max_n=4,
        active_mask=np.array([True, True, False]),
        generated_lists=[[1], [1, 2], [1, 2]],
        generated_codes_pad=np.full((3, 4), -1, dtype=np.int64),
        step_cache={},
    )
    assert out_fb is not None
    expected_0 = motif.motif_features_for_step(2, [1], m_obj, min_sim=0.0, version=2)
    np.testing.assert_array_equal(out_fb[0], expected_0)
    np.testing.assert_array_equal(out_fb[1], 0.0)
    np.testing.assert_array_equal(out_fb[2], 0.0)
