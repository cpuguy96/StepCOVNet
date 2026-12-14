from __future__ import annotations

import numpy as np

from stepcovnet.stage1.inference import density_prior, loaders


def test_load_default_song_density_prior_and_predict_monotonic_nps() -> None:
    prior = density_prior.load_song_density_prior()
    assert prior is not None
    assert set(prior["diffs"].keys()) == {
        "beginner",
        "easy",
        "medium",
        "hard",
        "challenge",
    }

    rng = np.random.default_rng(42)
    ch_mu = np.asarray(prior["diffs"]["challenge"]["mean"][:32], dtype=np.float32)
    ch_sd = np.asarray(prior["diffs"]["challenge"]["mean"][32:64], dtype=np.float32)
    spec = ch_mu[None, None, :] + rng.normal(
        loc=0.0, scale=1.0, size=(32, 48, 32)
    ).astype(np.float32) * np.maximum(ch_sd[None, None, :], 1e-3)
    nps_120 = density_prior.predict_song_pack_nps(spec, bpm=120.0, prior=prior)
    nps_180 = density_prior.predict_song_pack_nps(spec, bpm=180.0, prior=prior)
    assert nps_120 is not None and nps_180 is not None

    vals_120 = [nps_120[k] for k in ("beginner", "easy", "medium", "hard", "challenge")]
    vals_180 = [nps_180[k] for k in ("beginner", "easy", "medium", "hard", "challenge")]
    assert all(a < b for a, b in zip(vals_120, vals_120[1:], strict=False))
    assert all(a < b for a, b in zip(vals_180, vals_180[1:], strict=False))
    assert nps_180["challenge"] > nps_120["challenge"]


def test_adapt_difficulty_pack_applies_prior_and_falls_back_cleanly() -> None:
    rng = np.random.default_rng(7)
    spec = rng.normal(loc=0.4, scale=0.2, size=(24, 48, 32)).astype(np.float32)
    adapted = density_prior.adapt_difficulty_pack(
        loaders.DEFAULT_DIFFICULTY_PACK, spec, bpm=150.0
    )
    assert len(adapted) == 5
    densities = [p.resolve_target_density(150.0) for p in adapted]
    assert densities == sorted(densities)

    # None or non-32ch arrays gracefully fall back to the input BPM-law pack.
    assert (
        density_prior.adapt_difficulty_pack(
            loaders.DEFAULT_DIFFICULTY_PACK, None, bpm=150.0
        )
        == loaders.DEFAULT_DIFFICULTY_PACK
    )
    wrong_ch = np.zeros((16, 48, 12), dtype=np.float32)
    assert (
        density_prior.adapt_difficulty_pack(
            loaders.DEFAULT_DIFFICULTY_PACK, wrong_ch, bpm=150.0
        )
        == loaders.DEFAULT_DIFFICULTY_PACK
    )
