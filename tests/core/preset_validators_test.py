from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from stepcovnet.core import preset_validators


def test_validate_s1_intro_preroll_beats(monkeypatch: pytest.MonkeyPatch) -> None:
    assert preset_validators.validate_s1_intro_preroll_beats(0) == 0
    assert preset_validators.validate_s1_intro_preroll_beats(8) == 8
    assert preset_validators.validate_s1_intro_preroll_beats(64) == 64
    assert preset_validators.validate_s1_intro_preroll_beats(np.int64(12)) == 12

    for bad in (True, False, np.bool_(True), 1.5, -4, 3, 68, "4"):
        with pytest.raises(ValueError, match="s1_intro_preroll_beats"):
            preset_validators.validate_s1_intro_preroll_beats(bad)  # type: ignore[arg-type]

    # Exercise pure-Python path when numpy is absent from sys.modules.
    monkeypatch.delitem(sys.modules, "numpy", raising=False)
    assert preset_validators.validate_s1_intro_preroll_beats(4) == 4
    with pytest.raises(ValueError, match="s1_intro_preroll_beats"):
        preset_validators.validate_s1_intro_preroll_beats(1.5)  # type: ignore[arg-type]


def test_validate_s1_intro_threshold() -> None:
    assert preset_validators.validate_s1_intro_threshold(None) is None
    assert preset_validators.validate_s1_intro_threshold(0.0) == 0.0
    assert preset_validators.validate_s1_intro_threshold(0.5) == 0.5
    assert preset_validators.validate_s1_intro_threshold(1.0) == 1.0

    for bad in (True, False, np.bool_(False), -0.1, 1.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="s1_intro_threshold"):
            preset_validators.validate_s1_intro_threshold(bad)  # type: ignore[arg-type]


def test_validate_subslot_offset_scale() -> None:
    assert preset_validators.validate_subslot_offset_scale(0.0) == 0.0
    assert preset_validators.validate_subslot_offset_scale(0.5) == 0.5
    assert preset_validators.validate_subslot_offset_scale(1.5) == 1.5

    for bad in (True, False, np.bool_(True), -0.01, math.nan, math.inf):
        with pytest.raises(ValueError, match="subslot_offset_scale"):
            preset_validators.validate_subslot_offset_scale(bad)  # type: ignore[arg-type]


def test_validate_s2a_weights_and_betas() -> None:
    assert preset_validators.validate_s2a_logodds_beta(0.0) == 0.0
    assert preset_validators.validate_s2a_logodds_beta(1.5) == 1.5
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="s2a_logodds_beta"):
            preset_validators.validate_s2a_logodds_beta(bad)

    assert preset_validators.validate_s2a_jump_logodds_beta(0.0) == 0.0
    assert preset_validators.validate_s2a_jump_logodds_beta(0.75) == 0.75
    for bad in (True, np.bool_(True), -0.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="s2a_jump_logodds_beta"):
            preset_validators.validate_s2a_jump_logodds_beta(bad)  # type: ignore[arg-type]

    assert preset_validators.validate_s2a_pool_weight(0.0) == 0.0
    assert preset_validators.validate_s2a_pool_weight(0.5) == 0.5
    assert preset_validators.validate_s2a_pool_weight(1.0) == 1.0
    for bad in (-0.01, 1.01, math.nan, math.inf):
        with pytest.raises(ValueError, match="s2a_kind_pool_weight"):
            preset_validators.validate_s2a_pool_weight(bad)


def test_validate_decoding_guard_penalties_and_constants() -> None:
    assert preset_validators.VALID_ENSEMBLE_BLEND_MODES == ("probs", "logits")

    assert preset_validators.validate_drum_repeat_jack_bonus(0.0) == 0.0
    assert preset_validators.validate_drum_repeat_jack_bonus(0.4) == 0.4
    for bad in (True, np.bool_(True), -0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="drum_repeat_jack_bonus"):
            preset_validators.validate_drum_repeat_jack_bonus(bad)  # type: ignore[arg-type]

    assert preset_validators.validate_trill_penalty(0.0) == 0.0
    assert preset_validators.validate_trill_penalty(0.8) == 0.8
    for bad in (True, np.bool_(False), -0.2, math.nan):
        with pytest.raises(ValueError, match="trill_penalty"):
            preset_validators.validate_trill_penalty(bad)  # type: ignore[arg-type]

    assert preset_validators.validate_cycle_penalty(0.0) == 0.0
    assert preset_validators.validate_cycle_penalty(1.2) == 1.2
    for bad in (False, np.bool_(True), -1.0, math.inf):
        with pytest.raises(ValueError, match="cycle_penalty"):
            preset_validators.validate_cycle_penalty(bad)  # type: ignore[arg-type]

    assert preset_validators.validate_fast_transition_penalty(0.5, name="my_pen") == 0.5
    for bad in (True, np.bool_(True), -0.5, math.nan):
        with pytest.raises(ValueError, match="my_pen"):
            preset_validators.validate_fast_transition_penalty(bad, name="my_pen")  # type: ignore[arg-type]

    assert preset_validators.validate_fast_jack_max_ms(120.0) == 120.0
    for bad in (True, np.bool_(False), 0.0, -5.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="selection_fast_jack_max_ms"):
            preset_validators.validate_fast_jack_max_ms(bad)  # type: ignore[arg-type]

    assert preset_validators.validate_fourgram_rep_penalty(0.0) == 0.0
    assert preset_validators.validate_fourgram_rep_penalty(0.6) == 0.6
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="fourgram_rep_penalty"):
            preset_validators.validate_fourgram_rep_penalty(bad)
