from __future__ import annotations

from stepcovnet.stacking.meta_stacker_features import groups


def test_normalize_weights_and_family_groups() -> None:
    w = groups.normalize_weights(2, [2.0, 6.0])
    assert abs(float(w.sum()) - 1.0) < 1e-6
    fams = groups.resolve_family_groups(3, ["k4_gla", "k4_itgpt", "k4_gla"])
    assert len(fams) == 2
