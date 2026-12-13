from __future__ import annotations

import torch

from stepcovnet.stacking.meta_stacker import gpu_refine, model


def test_ensure_gpu_meta_buffers_populates_cpu_tensors() -> None:
    m = model.CausalEnsembleMetaStacker(n_models=2, top_k=8, seq_dim=16)
    w_t, nk_oh, act_f, r_norm = gpu_refine.ensure_gpu_meta_buffers(
        m, torch.device("cpu"), weights=(0.5, 0.5)
    )
    assert w_t.shape == (2,)
    assert nk_oh.shape[0] == 256
    assert act_f.shape == (256,)
    assert r_norm.shape == (8,)
