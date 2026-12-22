from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import constants, losses


def test_losses_validation_and_edge_branches() -> None:
    class _DummyChart:
        def get_mirrored_arrow_codes(self, _mode: int) -> np.ndarray:
            return np.array([1, 4], dtype=np.int64)

    with pytest.raises(ValueError, match="smoothing"):
        losses.compute_selection_class_log_prior([_DummyChart()], smoothing=0.0)
    lp = losses.compute_selection_class_log_prior([_DummyChart()], mirror_modes=())
    assert lp.shape == (constants.N_ARROW_CLASSES,)

    log_p = torch.log_softmax(torch.randn(2, 3, constants.N_ARROW_CLASSES), dim=-1)
    tgt = torch.randint(0, constants.N_ARROW_CLASSES, (2, 3))
    with pytest.raises(ValueError, match="polyloss_eps"):
        losses.selection_step0_losses_from_log_probs(log_p, tgt, polyloss_eps=-0.1)
    with pytest.raises(ValueError, match="label_smoothing"):
        losses.selection_step0_losses_from_log_probs(log_p, tgt, label_smoothing=1.0)
    with pytest.raises(ValueError, match="polyloss_eps"):
        losses.selection_cross_entropy(log_p, tgt, polyloss_eps=-0.1)

    logits_2d = torch.randn(2, constants.N_ARROW_CLASSES)
    tgt_2d = torch.randint(0, constants.N_ARROW_CLASSES, (2,))
    fut_2d = [
        torch.randn(2, constants.N_ARROW_CLASSES),
        torch.randn(2, constants.N_ARROW_CLASSES),
    ]
    fut_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 1))
    # Covers offset_idx - 1 >= n_fut_targets (continue) and w_k <= 0.0 (continue).
    tot, ce = losses.compute_selection_loss(
        logits_2d,
        tgt_2d,
        future_logits=[fut_2d[0], fut_2d[0]],
        future_targets=fut_t,
        horizon_weights=[1.0, 0.0],
    )
    assert torch.isfinite(tot) and torch.isfinite(ce)
    tot2, _ = losses.compute_selection_loss(
        logits_2d,
        tgt_2d,
        future_logits=[fut_2d[0], fut_2d[1]],
        future_targets=fut_t,
        horizon_weights=[1.0, 0.5, 0.5],
    )
    assert torch.isfinite(tot2)

    # Sequence future_logits with offset_idx >= seq_len.
    logits_3d = torch.randn(2, 1, constants.N_ARROW_CLASSES)
    tgt_3d = torch.randint(0, constants.N_ARROW_CLASSES, (2, 1))
    tot3, _ = losses.compute_selection_loss(
        logits_3d,
        tgt_3d,
        future_logits=[torch.randn(2, 1, constants.N_ARROW_CLASSES)],
        horizon_weights=[1.0, 0.5],
    )
    assert torch.isfinite(tot3)

    # Note-kind marginal CE validation errors.
    with pytest.raises(ValueError, match="length"):
        losses.selection_note_kind_marginal_ce_from_log_probs(
            log_p, tgt, class_weights=(1.0, 2.0)
        )
    with pytest.raises(ValueError, match="> 0"):
        losses.selection_note_kind_marginal_ce_from_log_probs(
            log_p, tgt, class_weights=(1.0, 0.0, 1.0, 1.0, 1.0)
        )

    # KD KL validation error and temperature == 1.0 fast path.
    teacher = torch.softmax(torch.randn(2, 3, constants.N_ARROW_CLASSES), dim=-1)
    with pytest.raises(ValueError, match="temperature"):
        losses.selection_kd_kl(log_p, teacher, tgt, temperature=0.0)
    kl_t1 = losses.selection_kd_kl(log_p, teacher, tgt, temperature=1.0)
    assert torch.isfinite(kl_t1)
