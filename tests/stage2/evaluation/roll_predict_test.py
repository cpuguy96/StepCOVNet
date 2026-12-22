from __future__ import annotations

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import roll_predict


def test_predict_single_model_roll_probs_empty_and_no_roll_head() -> None:
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            use_roll_head=False,
        ),
        run=config.SelectionRunConfig(),
    )
    mdl = models.build_selection_model(exp).eval()
    ch = datasets.SelectionChart(
        song_key="s/rp",
        difficulty="Hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.array([0.0, 0.5], dtype=np.float64),
        beats=np.array([0.0, 1.0], dtype=np.float64),
        arrow_codes=np.array([128, 192], dtype=np.int64),
        delta_beat_prev=np.full((2,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((2,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((2,), dtype=np.float32),
        hold_states=np.zeros((2, 4), dtype=np.float32),
        audio_path="",
    )
    assert (
        roll_predict._predict_single_model_roll_probs(
            mdl,
            ch,
            exp,
            np.zeros(0, dtype=np.int64),
            device=torch.device("cpu"),
            amp_dtype=None,
        )
        is None
    )
    assert (
        roll_predict._predict_single_model_roll_probs(
            mdl,
            ch,
            exp,
            np.array([128, 192], dtype=np.int64),
            device=torch.device("cpu"),
            amp_dtype=None,
        )
        is None
    )
