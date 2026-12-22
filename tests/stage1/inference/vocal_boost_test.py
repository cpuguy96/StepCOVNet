from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import vocal_boost


def test_public_only_all_exports() -> None:
    expected = {
        "apply_vocal_boost_to_slot_probs",
        "compute_vocal_onset_scores",
        "validate_s1_vocal_boost",
    }
    assert expected.issubset(set(vocal_boost.__all__))
    assert expected.issubset(set(stage1_inference.__all__))
    assert all(not sym.startswith("_") for sym in vocal_boost.__all__)


def test_validate_s1_vocal_boost_bounds() -> None:
    assert vocal_boost.validate_s1_vocal_boost(0.0) == 0.0
    assert vocal_boost.validate_s1_vocal_boost(1.0) == 1.0
    with pytest.raises(ValueError, match="s1_vocal_boost"):
        vocal_boost.validate_s1_vocal_boost(-0.2)
    with pytest.raises(ValueError, match="s1_vocal_boost"):
        vocal_boost.validate_s1_vocal_boost(float("inf"))


def test_instrumental_and_sustained_vocal_suppress_noise() -> None:
    probs = np.full((8, 48), 0.25, dtype=np.float32)
    silent_stems = np.zeros((8, 48, 24), dtype=np.float32)
    out_sil, slots_sil = vocal_boost.apply_vocal_boost_to_slot_probs(
        probs,
        silent_stems,
        strength=1.0,
        target_density=2.5,
        bpm=80.0,
        allowed_slots=onset_models.SLOTS_16TH_24TH,
    )
    np.testing.assert_allclose(out_sil, probs)
    assert slots_sil == onset_models.SLOTS_16TH_24TH

    # Sustained vowel with a clear crisp peak on slot 12 and broad tail on 13..15
    stems = np.zeros((4, 48, 24), dtype=np.float32)
    stems[1, 10:18, 23] = 0.60  # high vocal ratio across sustained region
    stems[1, 10:18, 19] = 0.04  # sustained flux floor
    stems[1, 12, 19] = 0.20  # sharp syllable onset peak at slot 12
    stems[1, 12, 21] = 0.15  # sharp attack peak at slot 12
    peak_score, _ = vocal_boost.compute_vocal_onset_scores(stems)
    assert peak_score[1, 12] > 0.0
    assert peak_score[1, 13] == 0.0
    assert peak_score[1, 14] == 0.0


def test_vocal_boost_lifts_rap_syllables_and_unlocks_halftime_32nds() -> None:
    probs = np.full((6, 48), 0.05, dtype=np.float32)
    # Standard 16th vocal syllable slightly below threshold (0.28)
    probs[2, 24] = 0.28
    # Sharp vocal peaks in beat 2 at slot 24 (8th) and slot 30 (32nd rap cadence)
    stems = np.zeros((6, 48, 24), dtype=np.float32)
    # Provide baseline background distribution so p90 isn't distorted
    stems[:, 0, 19] = 0.05
    stems[:, 0, 21] = 0.03
    stems[:, 0, 23] = 0.10
    stems[2, 24, 19] = 0.18
    stems[2, 24, 21] = 0.12
    stems[2, 24, 23] = 0.70
    stems[2, 30, 19] = 0.22
    stems[2, 30, 21] = 0.14
    stems[2, 30, 23] = 0.75

    # Half-time 80 BPM Challenge: lifts standard slot 24 AND activates 32nd slot 30,
    # while zeroing non-vocal 32nd slots (e.g. slot 6)
    probs[1, 6] = 0.60
    out_ht, slots_ht = vocal_boost.apply_vocal_boost_to_slot_probs(
        probs,
        stems,
        strength=1.0,
        target_density=3.0,
        bpm=80.0,
        allowed_slots=onset_models.SLOTS_16TH_24TH,
    )
    assert slots_ht is not None and 30 in slots_ht
    assert out_ht[2, 24] > 0.50
    assert out_ht[2, 30] >= 0.50
    assert out_ht[1, 6] == 0.0

    # Normal BPM (140 BPM): lifts standard slot 24, does NOT unlock 32nd slots
    out_fast, slots_fast = vocal_boost.apply_vocal_boost_to_slot_probs(
        probs,
        stems,
        strength=1.0,
        target_density=1.84,
        bpm=140.0,
        allowed_slots=onset_models.SLOTS_16TH_24TH,
    )
    assert slots_fast == onset_models.SLOTS_16TH_24TH
    assert out_fast[2, 24] > 0.50

    # allowed_slots=None (all 48 slots allowed) must remain None under half-time rap boost.
    _, slots_none = vocal_boost.apply_vocal_boost_to_slot_probs(
        probs,
        stems,
        strength=1.0,
        target_density=3.0,
        bpm=80.0,
        allowed_slots=None,
    )
    assert slots_none is None

    # Invalid / empty stems48 array returns empty arrays cleanly
    empty_ps, empty_vr = vocal_boost.compute_vocal_onset_scores(
        np.empty((0, 48, 24), dtype=np.float32)
    )
    assert empty_ps.shape == (0, 48) and empty_vr.shape == (0, 48)

    # Disabled strength returns input unchanged
    out_off, _ = vocal_boost.apply_vocal_boost_to_slot_probs(
        probs, stems, strength=0.0, target_density=2.0, bpm=120.0
    )
    np.testing.assert_allclose(out_off, probs)

    # Shorter stems48 than probs clears trailing 32nd slots under half-time rap boost
    long_probs = np.full((8, 48), 0.30, dtype=np.float32)
    out_short, _ = vocal_boost.apply_vocal_boost_to_slot_probs(
        long_probs, stems, strength=1.0, target_density=3.0, bpm=80.0
    )
    assert out_short[7, 6] == 0.0

    # No standard slot >= 0.12 skips std lift cleanly
    low_probs = np.full((6, 48), 0.01, dtype=np.float32)
    out_low, _ = vocal_boost.apply_vocal_boost_to_slot_probs(
        low_probs, stems, strength=1.0, target_density=2.0, bpm=140.0
    )
    assert np.all(out_low == 0.01)

    # Half-time rap boost with mid vocal scores passes std gate (line 130) but fails rap_hit (163->170)
    from unittest import mock

    with mock.patch.object(
        vocal_boost,
        "compute_vocal_onset_scores",
        return_value=(
            np.full((6, 48), 1.0, dtype=np.float32),
            np.full((6, 48), 0.20, dtype=np.float32),
        ),
        autospec=True,
    ):
        out_weak, _ = vocal_boost.apply_vocal_boost_to_slot_probs(
            probs, stems, strength=1.0, target_density=3.0, bpm=80.0
        )
    assert np.all(out_weak[:, (6, 18, 30, 42)] == 0.0)
