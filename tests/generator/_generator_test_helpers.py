"""Shared tiny ITGPT onset and beat grid stubs for generator tests."""

import numpy as np
import torch

from stepcovnet import beat_tracking
from stepcovnet.stage1.models.baselines import itgpt as itgpt_models


def _tiny_itgpt_onset_model() -> torch.nn.Module:
    return itgpt_models.build_itgpt_placement_model(
        d_model=32,
        n_heads=4,
        n_enc_layers=1,
        dropout_rate=0.0,
        max_beats=64,
        audio_feature_type="mert",
        n_frames_per_beat=24,
        feature_dim=16,
        difficulty_source="density",
        beat_aux_head=True,
    ).eval()


def _fake_grid() -> beat_tracking.BeatGrid:
    return beat_tracking.BeatGrid(
        beat_times=np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64),
        downbeat_times=np.array([0.5, 2.5], dtype=np.float64),
        bpm=120.0,
        tracker=beat_tracking.TRACKER_BEAT_THIS,
    )
