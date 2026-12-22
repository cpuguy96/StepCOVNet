from __future__ import annotations

import numpy as np
import pytest

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import joint_rerank_align
from stepcovnet.generator import joint_rerank_types


def _make_result(
    base_mask: np.ndarray,
    selected_mask: np.ndarray,
    *,
    n_added: int,
    n_dropped: int,
) -> joint_rerank_types.RerankResult:
    return joint_rerank_types.RerankResult(
        selected_mask=selected_mask,
        base_mask=base_mask,
        active_windows=1 if (n_added or n_dropped) else 0,
        total_windows=1,
        candidates_evaluated=1,
        n_added=n_added,
        n_dropped=n_dropped,
        density_ratio=1.0,
        n_illegal_holds=0,
        window_results=(),
    )


def test_local_slot_tol_fallback_when_no_positive_neighbors() -> None:
    assert (
        joint_rerank_align.local_slot_tol(np.array([1.0], dtype=np.float64), 0) == 0.005
    )


def test_apply_window_deltas_edge_cases() -> None:
    slot_times = np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64)
    base_onsets = np.array([0.1, 0.2], dtype=np.float64)

    # No-op when neither added nor dropped.
    noop = _make_result(
        np.array([False, True, True, False]),
        np.array([False, True, True, False]),
        n_added=0,
        n_dropped=0,
    )
    assert (
        joint_rerank_align.apply_window_deltas_to_onsets(base_onsets, noop, slot_times)
        is base_onsets
    )

    # Dropped index far from base_onsets leaves base_onsets intact.
    miss_drop = _make_result(
        np.array([True, False, False, False]),
        np.array([False, False, False, False]),
        n_added=0,
        n_dropped=1,
    )
    np.testing.assert_allclose(
        joint_rerank_align.apply_window_deltas_to_onsets(
            base_onsets, miss_drop, slot_times
        ),
        base_onsets,
    )

    # Added onset into empty base_onsets inserts cleanly.
    add_only = _make_result(
        np.array([False, False, False, False]),
        np.array([True, False, False, False]),
        n_added=1,
        n_dropped=0,
    )
    np.testing.assert_allclose(
        joint_rerank_align.apply_window_deltas_to_onsets(
            np.array([], dtype=np.float64), add_only, slot_times
        ),
        [0.0],
    )

    # Drop all base onsets and add a new one (hits empty-kept _has_nearby_sorted).
    replace_all = _make_result(
        np.array([True, False, False, False]),
        np.array([False, True, False, False]),
        n_added=1,
        n_dropped=1,
    )
    np.testing.assert_allclose(
        joint_rerank_align.apply_window_deltas_to_onsets(
            np.array([0.0], dtype=np.float64), replace_all, slot_times
        ),
        [0.1],
    )

    # Drop-only (no add) returns kept array directly.
    drop_only = _make_result(
        np.array([False, True, False, False]),
        np.array([False, False, False, False]),
        n_added=0,
        n_dropped=1,
    )
    np.testing.assert_allclose(
        joint_rerank_align.apply_window_deltas_to_onsets(
            base_onsets, drop_only, slot_times
        ),
        [0.2],
    )


def test_align_reranked_aux_probs_edge_cases() -> None:
    orig = np.array([0.5, 1.0], dtype=np.float64)
    probs = np.array([0.2, 0.8], dtype=np.float32)

    assert joint_rerank_align.align_reranked_aux_probs(orig, orig, None) is None
    np.testing.assert_allclose(
        joint_rerank_align.align_reranked_aux_probs(orig, orig, probs), probs
    )
    assert (
        joint_rerank_align.align_reranked_aux_probs(
            orig, np.array([0.5]), np.array([0.1], dtype=np.float32)
        )
        is None
    )

    # Empty orig_onsets with mismatched grid shape falls back to default_value.
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 1.0], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=60.0,
        tracker="oracle",
    )
    out_bad_grid = joint_rerank_align.align_reranked_aux_probs(
        np.array([], dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        np.array([], dtype=np.float32),
        slot_prob_grid=np.ones((2, 3), dtype=np.float32),
        beat_grid=grid,
        default_value=-1.0,
    )
    np.testing.assert_allclose(out_bad_grid, [-1.0])

    # Match existing onset + out-of-range interpolated slot index.
    out_matched = joint_rerank_align.align_reranked_aux_probs(
        orig,
        np.array([0.5, 10.0], dtype=np.float64),
        probs,
        slot_prob_grid=np.ones((2, 48), dtype=np.float32),
        beat_grid=grid,
        default_value=0.0,
    )
    assert out_matched is not None
    assert float(out_matched[0]) == pytest.approx(0.2)
    # Out-of-bounds s_idx skipped -> stays default_value (0.0) or clipped end.
    assert float(out_matched[1]) >= 0.0
