from __future__ import annotations

import types

import numpy as np

from stepcovnet.stacking.meta_stacker_features import groups


def test_normalize_weights_and_family_groups() -> None:
    w = groups.normalize_weights(2, [2.0, 6.0])
    assert abs(float(w.sum()) - 1.0) < 1e-6
    fams = groups.resolve_family_groups(3, ["k4_gla", "k4_itgpt", "k4_gla"])
    assert len(fams) == 2


def test_backbone_weights_infer_backbone_and_normalize_distributions() -> None:
    w_arr = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    bb_w = groups.compute_backbone_weights(3, w_arr, [[], [0, 1], [2]])
    assert bb_w is not None
    np.testing.assert_allclose(bb_w[1, :2], [0.5, 0.5])
    np.testing.assert_allclose(bb_w[2, 2], 1.0)

    cfg_muq = types.SimpleNamespace(
        dataset=types.SimpleNamespace(
            secondary_mert_file_suffix="",
            mert_file_suffix="_muq.npy",
            audio_feature_type="",
        )
    )
    assert groups.infer_model_backbone("ckpt/a.pt", cfg_muq) == "muq"
    assert groups.infer_model_backbone("ckpt/my_mert_model.pt", None) == "mert"
    cfg_audio = types.SimpleNamespace(
        dataset=types.SimpleNamespace(
            secondary_mert_file_suffix="",
            mert_file_suffix="",
            audio_feature_type="Spectrogram",
        )
    )
    assert groups.infer_model_backbone("ckpt/a.pt", cfg_audio) == "spectrogram"
    assert groups.infer_model_backbone("ckpt/a.pt", None) == "unknown"

    probs = np.array([[0.25, 0.75], [0.0, 2.0]], dtype=np.float32)
    out_p, out_lp = groups.normalize_model_distributions(probs, is_logits=False)
    np.testing.assert_allclose(out_p.sum(axis=-1), [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(np.exp(out_lp), out_p, atol=1e-6)
