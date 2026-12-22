from __future__ import annotations

import numpy as np

from stepcovnet.stage2.evaluation.sampling import decode


def test_normalize_ensemble_weights_and_greedy_sample() -> None:
    w = decode.normalize_ensemble_weights(2, [1.0, 3.0])
    assert np.allclose(w, [0.25, 0.75])
    logits = np.full(256, -10.0, dtype=np.float32)
    logits[64] = 5.0
    valid = np.ones(256, dtype=bool)
    choice = decode.sample_from_logits(logits, valid, temperature=0.0)
    assert choice == 64


def test_decode_edge_cases_and_validation() -> None:
    import pytest

    rng = np.random.default_rng(0)
    # _scale_kind_probs with T=1 and all-zero probs
    kp = np.array([0.0, 0.5, 0.5], dtype=np.float64)
    assert decode._scale_kind_probs(kp, 1.0) is kp
    zeros = np.zeros(3, dtype=np.float64)
    assert decode._scale_kind_probs(zeros, 0.5) is zeros

    # sample_from_logits with T != 1, all -inf masked, kind_preserving_top_p + note_kind_temp
    all_masked = np.full(256, -1e9, dtype=np.float32)
    assert (
        decode.sample_from_logits(all_masked, rng, greedy=False, temperature=0.5) == 0
    )
    logits = np.full(256, -2.0, dtype=np.float32)
    logits[64] = 2.0
    logits[16] = 1.0
    logits[0] = 0.5
    c_kp = decode.sample_from_logits(
        logits,
        rng,
        greedy=False,
        temperature=0.8,
        top_p=0.9,
        kind_preserving_top_p=True,
        note_kind_temperature=0.7,
    )
    assert 0 <= c_kp < 256
    c_kp_full = decode.sample_from_logits(
        logits,
        rng,
        greedy=False,
        temperature=0.8,
        top_p=1.0,
        kind_preserving_top_p=True,
    )
    assert 0 <= c_kp_full < 256
    c_nk = decode.sample_from_logits(
        logits,
        rng,
        greedy=False,
        temperature=1.0,
        top_p=0.9,
        kind_preserving_top_p=False,
        note_kind_temperature=0.5,
    )
    assert 0 <= c_nk < 256
    c_nolog = decode.sample_from_logits(
        logits, rng, greedy=False, temperature=1.0, top_p=1.0
    )
    assert 0 <= c_nolog < 256
    # Out-of-range token id in history (118->117)
    pen = decode.apply_itgpt_repetition_penalty(
        np.zeros(4, dtype=np.float32), [99, 99, 99, 99], base=1.2, min_ngram=2
    )
    assert pen.shape == (4,)
    # note_kind_temperature=0.5 with zero-mass kind & sub_sum=0 (268->262, 271->274)
    one_kind = np.full(256, -1e9, dtype=np.float32)
    one_kind[64] = 5.0
    assert (
        decode.sample_from_logits(
            one_kind,
            rng,
            greedy=False,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=False,
            note_kind_temperature=0.5,
        )
        == 64
    )
    # kind_preserving_top_p with kind_total == 0 / sub_total == 0 fallback (239->259, 245->259)
    from unittest import mock

    with mock.patch.object(
        decode, "NOTE_KIND_MASK_MAT", np.zeros_like(decode.NOTE_KIND_MASK_MAT)
    ):
        assert (
            0
            <= decode.sample_from_logits(
                logits,
                rng,
                greedy=False,
                temperature=1.0,
                top_p=0.9,
                kind_preserving_top_p=True,
                note_kind_temperature=0.5,
            )
            < 256
        )
    # kind_preserving_top_p with chosen kind having zero mass in probs (245->259)
    # and factored note_kind_temp skipping zero sub_sum (268->262)
    bad_mask = np.zeros_like(decode.NOTE_KIND_MASK_MAT)
    bad_mask[4, 64] = 1.0
    with mock.patch.object(decode, "NOTE_KIND_MASK_MAT", bad_mask):
        assert (
            decode.sample_from_logits(
                one_kind,
                rng,
                greedy=False,
                temperature=1.0,
                top_p=0.9,
                kind_preserving_top_p=True,
                note_kind_temperature=0.5,
            )
            == 64
        )

    # normalize_ensemble_weights & blend_selection_logits error guards
    with pytest.raises(ValueError, match="at least 1"):
        decode.normalize_ensemble_weights(0, None)
    with pytest.raises(ValueError, match="must match"):
        decode.normalize_ensemble_weights(2, [1.0])
    with pytest.raises(ValueError, match="finite non-negative"):
        decode.normalize_ensemble_weights(2, [-1.0, 2.0])
    with pytest.raises(ValueError, match="positive sum"):
        decode.normalize_ensemble_weights(2, [0.0, 0.0])
    with pytest.raises(ValueError, match="non-empty"):
        decode.blend_selection_logits([], [])
    with pytest.raises(ValueError, match="mode must be"):
        decode.blend_selection_logits(
            [np.zeros(256, dtype=np.float32)], [1.0], mode="bad"
        )
