from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.stacking.meta_stacker import model
from stepcovnet.stage2 import constants


def test_causal_meta_stacker_constructs_and_exposes_format() -> None:
    m = model.CausalEnsembleMetaStacker(n_models=2, top_k=8, seq_dim=16)
    assert m.n_models == 2
    assert model.META_STACKER_FORMAT.startswith("stepcovnet_")


def test_ensure_eval_switches_mode_and_refine_validates_model_count() -> None:
    m = model.CausalEnsembleMetaStacker(n_models=2, top_k=4, seq_dim=8)
    m.train()
    m.ensure_eval_on_device(torch.device("cpu"))
    assert m.training is False

    from unittest import mock

    m_meta = model.CausalEnsembleMetaStacker(n_models=2, top_k=4, seq_dim=8).to("meta")
    with mock.patch.object(m_meta, "to", autospec=True) as mock_to:
        m_meta.ensure_eval_on_device(torch.device("cpu"))
    mock_to.assert_called_once_with(torch.device("cpu"))

    with pytest.raises(ValueError, match="expects 2 models"):
        m.refine_step_logits(
            [np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)],
            holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
            is_last_step=False,
            progress=0.0,
            delta_beat_prev=0.0,
            delta_beat_next=0.0,
            difficulty="hard",
        )


def test_ensure_eval_resolves_unindexed_cuda_device() -> None:
    from unittest import mock

    m = model.CausalEnsembleMetaStacker(n_models=2, top_k=4, seq_dim=8).to("meta")
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0, autospec=True),
        mock.patch.object(m, "to", autospec=True) as mock_to,
    ):
        m.ensure_eval_on_device(torch.device("cuda"))
    mock_to.assert_called_once_with(torch.device("cuda", 0))
