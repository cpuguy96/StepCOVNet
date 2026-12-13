from __future__ import annotations

from stepcovnet.stacking.meta_stacker_features import constants


def test_difficulty_index_and_feature_dims() -> None:
    assert constants.difficulty_to_index("beginner") == 0
    assert constants.difficulty_to_index("challenge") == 4
    assert constants.cand_feature_dim(3) > 0
    assert constants.step_feature_dim(3) > 0
