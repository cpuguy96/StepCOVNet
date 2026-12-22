import numpy as np

from stepcovnet.baselines.ddc import models as ddc_models
from stepcovnet.core import reproducibility


def _first_weight(model) -> np.ndarray:
    return next(model.parameters()).detach().cpu().numpy().copy()


def test_apply_training_seed_stabilizes_model_init() -> None:
    reproducibility.apply_training_seed(123)
    model_a = ddc_models.DdcClstmPlacementModel(
        lstm_units=16, lstm_layers=1, dnn_sizes=(16,)
    )
    weights_a = _first_weight(model_a)

    reproducibility.apply_training_seed(123)
    model_b = ddc_models.DdcClstmPlacementModel(
        lstm_units=16, lstm_layers=1, dnn_sizes=(16,)
    )
    weights_b = _first_weight(model_b)

    np.testing.assert_array_equal(weights_a, weights_b)


def test_different_seeds_change_model_init() -> None:
    reproducibility.apply_training_seed(1)
    model_a = ddc_models.DdcClstmPlacementModel(
        lstm_units=16, lstm_layers=1, dnn_sizes=(16,)
    )
    weights_a = _first_weight(model_a)

    reproducibility.apply_training_seed(2)
    model_b = ddc_models.DdcClstmPlacementModel(
        lstm_units=16, lstm_layers=1, dnn_sizes=(16,)
    )
    weights_b = _first_weight(model_b)

    assert not np.allclose(weights_a, weights_b)


def test_apply_training_seed_calls_cuda_seed_when_available() -> None:
    from unittest import mock

    import torch

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "manual_seed_all", autospec=True) as mock_seed,
    ):
        reproducibility.apply_training_seed(7)
    mock_seed.assert_called_with(7)
    with mock.patch.object(
        torch.cuda, "is_available", return_value=False, autospec=True
    ):
        reproducibility.apply_training_seed(9)
