from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.stacking.meta_stacker import gpu_refine, model
from stepcovnet.stage2 import constants


def test_ensure_gpu_meta_buffers_populates_cpu_tensors() -> None:
    m = model.CausalEnsembleMetaStacker(n_models=2, top_k=8, seq_dim=16)
    w_t, nk_oh, act_f, r_norm = gpu_refine.ensure_gpu_meta_buffers(
        m, torch.device("cpu"), weights=(0.5, 0.5)
    )
    assert w_t.shape == (2,)
    assert nk_oh.shape[0] == 256
    assert act_f.shape == (256,)
    assert r_norm.shape == (8,)


def test_gpu_refine_kind_cal_no_bb_no_fam_precomputed_and_validation() -> None:
    m = model.CausalEnsembleMetaStacker(
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("itgpt", "itgpt"),
        model_backbones=("mert", "mert"),
        use_kind_calibration_features=True,
        stage1_aux_mode="jump",
        weights=(0.5, 0.5),
        dropout=0.0,
    ).eval()
    gpu_refine.ensure_gpu_meta_buffers(m, torch.device("cpu"), weights=(0.5, 0.5))
    # Changing weights invalidates kind-cal CG cache cleanly.
    gpu_refine.ensure_gpu_meta_buffers(m, torch.device("cpu"), weights=(0.7, 0.3))

    with pytest.raises(ValueError, match="Expected step_logits_gpu shape"):
        gpu_refine.refine_step_logits_batched(
            m,
            torch.zeros((1, 1, constants.N_ARROW_CLASSES), dtype=torch.float32),
            holding=np.zeros((1, constants.N_PANELS), dtype=np.float32),
            is_last_step=np.array([False]),
            progress=np.array([0.0], dtype=np.float32),
            delta_beat_prev=np.array([0.5], dtype=np.float32),
            delta_beat_next=np.array([0.5], dtype=np.float32),
            diff_onehot=np.zeros(
                (1, len(constants.DIFFICULTY_LABELS)), dtype=np.float32
            ),
            use_cudagraph=False,
        )

    base_tail_dim = 3 + constants.N_PANELS + len(constants.DIFFICULTY_LABELS)
    out, _ = gpu_refine.refine_step_logits_batched(
        m,
        torch.zeros((1, 2, constants.N_ARROW_CLASSES), dtype=torch.float32),
        holding=np.zeros((1, constants.N_PANELS), dtype=np.float32),
        is_last_step=np.array([False]),
        progress=np.array([0.0], dtype=np.float32),
        delta_beat_prev=np.array([0.5], dtype=np.float32),
        delta_beat_next=np.array([0.5], dtype=np.float32),
        diff_onehot=np.zeros((1, len(constants.DIFFICULTY_LABELS)), dtype=np.float32),
        stage1_aux_probs=np.array([[0.2, 0.1, 0.0]], dtype=np.float32),
        use_cudagraph=False,
        precomputed_legal_np=np.ones((1, constants.N_ARROW_CLASSES), dtype=bool),
        precomputed_crossed_np=np.zeros(
            (1, constants.N_ARROW_CLASSES), dtype=np.float32
        ),
        precomputed_tail_np=np.zeros((1, base_tail_dim), dtype=np.float32),
    )
    assert out.shape == (1, constants.N_ARROW_CLASSES)
    assert torch.all(torch.isfinite(out))

    m_plain = model.CausalEnsembleMetaStacker(
        n_models=2,
        top_k=4,
        seq_dim=8,
        model_families=("itgpt", "itgpt"),
        weights=(0.5, 0.5),
        dropout=0.0,
    ).eval()
    out_plain, _ = gpu_refine.refine_step_logits_batched(
        m_plain,
        torch.zeros((1, 2, constants.N_ARROW_CLASSES), dtype=torch.float32),
        holding=np.zeros((1, constants.N_PANELS), dtype=np.float32),
        is_last_step=np.array([False]),
        progress=np.array([0.0], dtype=np.float32),
        delta_beat_prev=np.array([0.5], dtype=np.float32),
        delta_beat_next=np.array([0.5], dtype=np.float32),
        diff_onehot=np.zeros((1, len(constants.DIFFICULTY_LABELS)), dtype=np.float32),
        use_cudagraph=False,
    )
    assert out_plain.shape == (1, constants.N_ARROW_CLASSES)
