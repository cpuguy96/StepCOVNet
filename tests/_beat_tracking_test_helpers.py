"""Shared synthetic wrapper helper for beat tracking tests."""

from __future__ import annotations

from stepcovnet import (
    generator,
)
from stepcovnet.selection import config as sel_config
from stepcovnet.selection import constants as sel_constants
from stepcovnet.selection import models as sel_models


def _tiny_selection_arrow_wrapper() -> generator.SelectionArrowModelWrapper:
    exp = sel_config.SelectionExperimentConfig(
        dataset=sel_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
            context_len=8,
        ),
        model=sel_config.SelectionModelConfig(
            model_type=sel_constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            dropout_rate=0.0,
            use_abs_pos=False,
        ),
        run=sel_config.SelectionRunConfig(),
    )
    return generator.SelectionArrowModelWrapper(
        model=sel_models.build_selection_model(exp).eval(),
        experiment=exp,
    )
