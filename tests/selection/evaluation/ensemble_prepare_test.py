"""Public-API tests for ``stepcovnet.selection.evaluation.ensemble_prepare``."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import ensemble_prepare


def _toy_chart(n_steps: int = 6) -> datasets.SelectionChart:
    """Create a minimal CPU chart for ensemble preparation unit tests."""
    return datasets.SelectionChart(
        song_key="pack/ens_prep_song",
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


def test_public_all_exports_only() -> None:
    """``ensemble_prepare.__all__`` exports public symbols only."""
    assert ensemble_prepare.__all__
    assert all(not s.startswith("_") for s in ensemble_prepare.__all__)
    for sym in ensemble_prepare.__all__:
        assert hasattr(ensemble_prepare, sym), sym


def test_prepare_ensemble_batch_and_validation() -> None:
    """Verify ``prepare_ensemble_batch``, warm bucket sizing, and setup on CPU."""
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
    dev = torch.device("cpu")
    ch = _toy_chart(6)

    assert (
        ensemble_prepare.prepare_ensemble_batch(
            [(m1, exp), (m2, exp)],
            [],
            [0.5, 0.5],
            blend_mode="probs",
            device=dev,
            seeds=None,
            seed=42,
            precision=None,
            cache_mode="auto",
            meta_stacker=None,
            compile_step=False,
            compile_step_inductor=False,
        )
        is None
    )

    with pytest.raises(ValueError, match="blend_mode"):
        ensemble_prepare.prepare_ensemble_batch(
            [(m1, exp)],
            [[ch]],
            [1.0],
            blend_mode="bad",
            device=dev,
            seeds=None,
            seed=42,
            precision=None,
            cache_mode="auto",
            meta_stacker=None,
            compile_step=False,
            compile_step_inductor=False,
        )

    prep = ensemble_prepare.prepare_ensemble_batch(
        [(m1, exp), (m2, exp)],
        [[ch, ch]],
        [0.6, 0.4],
        blend_mode="probs",
        device=dev,
        seeds=None,
        seed=42,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep is not None
    assert prep.real_b_cnt == 1
    assert prep.all_use_fast_step
    assert len(prep.member_prepared) == 2
