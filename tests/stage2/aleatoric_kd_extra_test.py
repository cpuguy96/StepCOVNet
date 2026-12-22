from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import aleatoric_kd, constants


def test_aleatoric_kd_validation_and_bundle_errors(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="polyloss_eps"):
        aleatoric_kd.AleatoricKdConfig(polyloss_eps=-0.1)
    with pytest.raises(ValueError, match="label_smoothing"):
        aleatoric_kd.AleatoricKdConfig(label_smoothing=1.0)

    with pytest.raises(ValueError, match="Invalid probs shape"):
        aleatoric_kd.pack_sparse_teacher_probs(np.zeros((2, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="top_k"):
        aleatoric_kd.pack_sparse_teacher_probs(
            np.zeros((2, 4), dtype=np.float32), top_k=5
        )
    idx_full, prob_full = aleatoric_kd.pack_sparse_teacher_probs(
        np.array([[0.1, 0.5, 0.3, 0.1]], dtype=np.float32), top_k=4
    )
    assert idx_full.shape == (1, 4)
    assert idx_full[0, 0] == 1
    assert prob_full.dtype == np.float16

    with pytest.raises(ValueError, match="Invalid sparse shapes"):
        aleatoric_kd.unpack_sparse_teacher_probs_torch(
            torch.zeros((2, 3), dtype=torch.long),
            torch.zeros((2, 4), dtype=torch.float32),
        )
    dense_no_tail = aleatoric_kd.unpack_sparse_teacher_probs_torch(
        torch.tensor([[1, 2]], dtype=torch.long),
        torch.tensor([[0.4, 0.4]], dtype=torch.float32),
        n_classes=constants.N_ARROW_CLASSES,
        fill_tail=False,
    )
    assert float(dense_no_tail[0, 0].item()) == 0.0
    assert torch.isclose(dense_no_tail.sum(), torch.tensor(1.0))

    with pytest.raises(ValueError, match="Invalid student_logits"):
        aleatoric_kd.aleatoric_kd_loss(
            torch.zeros((2, 4)),
            torch.zeros((2, 5)),
            torch.zeros((2,), dtype=torch.long),
        )

    with pytest.raises(FileNotFoundError):
        aleatoric_kd.load_phase3_distill_bundle(tmp_path / "missing.npz")

    no_meta = tmp_path / "no_meta.npz"
    np.savez(no_meta, a=np.zeros(1))
    with pytest.raises(ValueError, match="__meta__"):
        aleatoric_kd.load_phase3_distill_bundle(no_meta)

    bad_fmt = tmp_path / "bad_fmt.npz"
    np.savez(bad_fmt, __meta__=np.array(json.dumps({"format": "wrong"})))
    with pytest.raises(ValueError, match="Unsupported format"):
        aleatoric_kd.load_phase3_distill_bundle(bad_fmt)

    bad_key = tmp_path / "bad_key.npz"
    np.savez(
        bad_key,
        __meta__=np.array(
            json.dumps(
                {
                    "format": aleatoric_kd.PHASE3_CACHE_FORMAT,
                    "keys": [["only_song"]],
                }
            )
        ),
    )
    with pytest.raises(ValueError, match="Malformed key entry"):
        aleatoric_kd.load_phase3_distill_bundle(bad_key)
