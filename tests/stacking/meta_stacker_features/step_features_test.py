from __future__ import annotations

import inspect

import numpy as np

from stepcovnet.stacking.meta_stacker_features import step_features
from stepcovnet.stage2 import constants


def test_build_step_cand_features_signature() -> None:
    sig = inspect.signature(step_features.build_step_cand_features)
    assert "step_scores" in sig.parameters


def test_build_step_cand_features_kind_cal_without_backbone_split() -> None:
    p = np.full((constants.N_ARROW_CLASSES,), 1.0 / constants.N_ARROW_CLASSES)
    feats = step_features.build_step_cand_features(
        [p, p],
        weights=(0.5, 0.5),
        model_families=("k4_gla", "k4_itgpt"),
        model_backbones=("mert", "mert"),
        use_kind_calibration_features=True,
        holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
        is_last_step=False,
        progress=0.5,
        delta_beat_prev=0.5,
        delta_beat_next=0.5,
        difficulty="hard",
        top_k=4,
        scores_are_logits=False,
    )
    assert feats.cand_xf.shape[0] == 4
    assert feats.step_xf.ndim == 1
    assert np.all(np.isfinite(feats.cand_xf))
