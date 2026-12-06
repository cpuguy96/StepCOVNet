"""Shared model/experiment factories for batched teacher logit cache tests."""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


from stepcovnet.selection import (  # noqa: E402
    config,
    constants,
)
from tests.selection.selection_test import (  # noqa: E402
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
)


def _build_small_model_config(model_type: str) -> config.SelectionModelConfig:
    """Create a tiny model config for CPU parity tests."""
    if model_type == constants.MODEL_TYPE_DDCL:
        return config.SelectionModelConfig(
            model_type=model_type,
            convlstm_filters=(4, 4),
            fc_dims=(16, 16),
            fc_dropout=0.0,
            lstm_dropout=0.0,
            mert_dim=_SMALL_MERT_DIM,
            ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
            use_ddcl_future_rhythm=True,
            use_motif_v3_attention=True,
            motif_v3_dim=8,
        )
    if model_type == constants.MODEL_TYPE_DDC:
        return config.SelectionModelConfig(
            model_type=model_type,
            lstm_units=16,
            lstm_layers=1,
            dropout_rate=0.0,
            mert_dim=_SMALL_MERT_DIM,
            use_ddc_step_mert=True,
            ddc_step_mert_dim=8,
            ddc_step_mert_bottleneck_dim=4,
            ddc_step_mert_dropout=0.0,
            use_motif_v3_attention=True,
            motif_v3_dim=8,
        )
    return config.SelectionModelConfig(
        model_type=model_type,
        d_model=16,
        n_heads=2,
        n_audio_layers=1,
        n_pre_cross_layers=1,
        n_cross_layers=1,
        n_post_cross_layers=1,
        cnn_hidden=8,
        dropout_rate=0.0,
        audio_dropout=0.0,
        mert_dim=_SMALL_MERT_DIM,
        use_motif_v3_attention=True,
        motif_v3_dim=8,
    )


def _make_experiment(
    idx_path: pathlib.Path,
    root: pathlib.Path,
    model_type: str,
    *,
    ctx: int = 16,
) -> config.SelectionExperimentConfig:
    """Create a tiny SelectionExperimentConfig backed by a synthetic dataset."""
    ds = config.SelectionDatasetConfig(
        training_index_path=str(idx_path),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=2,
        context_len=ctx,
        ddcl_audio_steps=4,
        use_motif_input=True,
        motif_version=3,
        motif_min_lag_beats=1.0,
        motif_min_sim=0.0,
        motif_top_k=4,
    )
    return config.SelectionExperimentConfig(
        dataset=ds,
        model=_build_small_model_config(model_type),
        run=config.SelectionRunConfig(seed=17),
    )
