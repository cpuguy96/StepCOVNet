from __future__ import annotations

from stepcovnet.stage1.inference import ensemble, loaders


def test_resolve_ensemble_member_weights_single_model() -> None:
    wrapper = loaders.OnsetEnsembleModelWrapper(
        models=(object(),),
        weights=(1.0,),
        hold_weights=(1.0,),
    )
    weights, hold_weights = ensemble.resolve_ensemble_member_weights(wrapper)
    assert list(weights) == [1.0]
    assert list(hold_weights) == [1.0]
