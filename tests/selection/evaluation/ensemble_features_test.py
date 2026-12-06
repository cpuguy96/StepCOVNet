"""Public-API tests for ``stepcovnet.selection.evaluation.ensemble_features``."""

from __future__ import annotations

import numpy as np

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import ensemble_features


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    """Create a tiny synthetic chart for CPU feature deduplication tests."""
    return datasets.SelectionChart(
        song_key="pack/ens_feat_song",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_public_all_exports_only() -> None:
    """``ensemble_features.__all__`` exports public symbols only."""
    assert ensemble_features.__all__
    assert all(not s.startswith("_") for s in ensemble_features.__all__)
    for sym in ensemble_features.__all__:
        assert hasattr(ensemble_features, sym), sym


def test_build_member_prepared_and_feature_grouping() -> None:
    """Verify identical ensemble member configs deduplicate into one aux group."""
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )
    m1 = models.build_selection_model(exp).eval()
    m2 = models.build_selection_model(exp).eval()
    ch = _toy_chart(4)

    prepared, aux_cache, all_fast = ensemble_features.build_member_prepared(
        [(m1, exp), (m2, exp)],
        [[ch, ch]],
        real_nonempty=[0],
        nonempty_orig=[0],
        real_n_total=1,
        shortest_orig=0,
        cache_mode="auto",
    )
    assert all_fast
    assert len(prepared) == 2

    aux_groups, v3_groups, member_aux_gidx, member_v3_gidx, _, _ = (
        ensemble_features.build_member_feature_groups(prepared, aux_cache)
    )
    assert len(aux_groups) == 1
    assert len(v3_groups) == 0
    assert member_aux_gidx == [0, 0]
    assert member_v3_gidx == [None, None]
