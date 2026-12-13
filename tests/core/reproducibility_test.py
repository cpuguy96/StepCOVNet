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
