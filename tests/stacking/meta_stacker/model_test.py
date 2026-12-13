from __future__ import annotations

from stepcovnet.stacking.meta_stacker import model


def test_causal_meta_stacker_constructs_and_exposes_format() -> None:
    m = model.CausalEnsembleMetaStacker(n_models=2, top_k=8, seq_dim=16)
    assert m.n_models == 2
    assert model.META_STACKER_FORMAT.startswith("stepcovnet_")
