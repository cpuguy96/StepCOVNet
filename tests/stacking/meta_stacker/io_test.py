from __future__ import annotations

import pathlib

from stepcovnet.stacking.meta_stacker import io, model


def test_meta_stacker_checkpoint_save_and_load_roundtrip(
    tmp_path: pathlib.Path,
) -> None:
    m = model.CausalEnsembleMetaStacker(n_models=2, top_k=8, seq_dim=16)
    ckpt = tmp_path / "meta.pt"
    io.save_meta_stacker_checkpoint(ckpt, m)
    assert io.is_meta_stacker_checkpoint(ckpt)
    loaded, _meta = io.load_meta_stacker_checkpoint(ckpt, device="cpu")
    assert loaded.n_models == 2
    assert loaded.top_k == 8
