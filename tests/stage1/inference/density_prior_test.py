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


def test_density_prior_malformed_and_edge_cases(tmp_path) -> None:
    missing = tmp_path / "missing.json"
    assert density_prior.load_song_density_prior(missing) is None
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    assert density_prior.load_song_density_prior(bad_json) is None
    bad_schema = tmp_path / "schema.json"
    bad_schema.write_text('{"x": 1}', encoding="utf-8")
    assert density_prior.load_song_density_prior(bad_schema) is None

    spec = np.ones((4, 48, 32), dtype=np.float32)
    assert density_prior.extract_spectral48_summary(spec, bpm=0.0) is None
    bad_spec = spec.copy()
    bad_spec[0, 0, 0] = np.nan
    assert density_prior.extract_spectral48_summary(bad_spec, bpm=120.0) is None
    assert density_prior.predict_song_pack_nps(spec, 120.0, prior={"diffs": []}) is None
    assert (
        density_prior.predict_song_pack_nps(
            spec, 120.0, prior={"diffs": {"beginner": "x"}}
        )
        is None
    )
    bad_entry = {"mean": [0.0], "std": [1.0], "weights": [0.0], "intercept": 0.0}
    assert (
        density_prior.predict_song_pack_nps(
            spec, 120.0, prior={"diffs": {"beginner": bad_entry}}
        )
        is None
    )
    assert density_prior.predict_song_pack_nps(spec, 0.0, prior={"diffs": {}}) is None
    # Non-matching preset name preserved untouched
    custom_preset = loaders.DifficultyPreset("Custom", 5, 1.0)
    prior = density_prior.load_song_density_prior()
    assert prior is not None
    adapted = density_prior.adapt_difficulty_pack(
        [custom_preset], spec, 120.0, prior=prior
    )
    assert adapted == (custom_preset,)

    from unittest import mock

    with mock.patch.object(
        density_prior, "load_song_density_prior", return_value=None, autospec=True
    ):
        assert density_prior.predict_song_pack_nps(spec, 120.0) is None


def test_adapt_difficulty_pack_auto_single_authoritative_path(tmp_path) -> None:
    import soundfile as sf

    sr = 22050
    t = np.linspace(0.0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    wav = tmp_path / "song.wav"
    sf.write(str(wav), (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr)
    spec = np.ones((8, 48, 32), dtype=np.float32)

    # Primary audio scaler takes precedence when audio is readable (no double-scaling).
    expected = density_prior.scale_difficulty_pack(
        loaders.DEFAULT_DIFFICULTY_PACK, wav, bpm=140.0
    )
    auto_res = density_prior.adapt_difficulty_pack_auto(
        loaders.DEFAULT_DIFFICULTY_PACK,
        audio_path=wav,
        spectral48=spec,
        bpm=140.0,
    )
    assert auto_res == expected

    # Missing audio falls back cleanly to spectral48 prior when provided.
    missing = tmp_path / "missing.wav"
    fb_expected = density_prior.adapt_difficulty_pack(
        loaders.DEFAULT_DIFFICULTY_PACK, spec, bpm=140.0
    )
    fb_res = density_prior.adapt_difficulty_pack_auto(
        loaders.DEFAULT_DIFFICULTY_PACK,
        audio_path=missing,
        spectral48=spec,
        bpm=140.0,
    )
    assert fb_res == fb_expected

    # Both missing/None -> unchanged default pack.
    assert (
        density_prior.adapt_difficulty_pack_auto(
            loaders.DEFAULT_DIFFICULTY_PACK,
            audio_path=missing,
            spectral48=None,
            bpm=140.0,
        )
        == loaders.DEFAULT_DIFFICULTY_PACK
    )


def test_extract_song_audio_features_m4a_fallback(tmp_path) -> None:
    from unittest import mock

    import soundfile as sf

    fake_m4a = tmp_path / "song.m4a"
    fake_m4a.write_bytes(b"fake-m4a-bytes")
    sr = 22050
    t = np.linspace(0.0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    sine = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)

    with (
        mock.patch.object(
            sf, "info", side_effect=RuntimeError("unsupported format"), autospec=True
        ),
        mock.patch.object(
            density_prior.beat_grid,
            "load_mono_audio_cached",
            return_value=(sine, sr),
            autospec=True,
        ),
    ):
        feats = density_prior.extract_song_audio_features(fake_m4a, bpm=140.0)
    assert feats is not None and feats.shape == (27,)
    assert np.all(np.isfinite(feats))

    with (
        mock.patch.object(
            sf, "info", side_effect=RuntimeError("unsupported format"), autospec=True
        ),
        mock.patch.object(
            density_prior.beat_grid,
            "load_mono_audio_cached",
            side_effect=RuntimeError("no decoder"),
            autospec=True,
        ),
    ):
        assert density_prior.extract_song_audio_features(fake_m4a, bpm=140.0) is None

    # Empty or short m4a fallback returns None cleanly.
    for fallback_audio, fallback_sr in (
        (np.empty(0, dtype=np.float32), sr),
        (np.zeros(sr // 2, dtype=np.float32), sr),
    ):
        with (
            mock.patch.object(
                sf,
                "info",
                side_effect=RuntimeError("unsupported format"),
                autospec=True,
            ),
            mock.patch.object(
                density_prior.beat_grid,
                "load_mono_audio_cached",
                return_value=(fallback_audio, fallback_sr),
                autospec=True,
            ),
        ):
            assert (
                density_prior.extract_song_audio_features(fake_m4a, bpm=140.0) is None
            )


def test_density_prior_mono_feature_and_auto_pack_edge_cases(tmp_path) -> None:
    import soundfile as sf

    # Too short, bad sr, downsampling too short, NaN, too few frames, and non-finite full_dur.
    assert density_prior._extract_mono_features(np.zeros(64), 22050, 120.0, 2.0) is None
    assert (
        density_prior._extract_mono_features(np.zeros(3000), 48000, 120.0, 2.0) is None
    )
    bad = np.zeros(8192, dtype=np.float32)
    bad[0] = np.nan
    assert density_prior._extract_mono_features(bad, 22050, 120.0, 2.0) is None
    assert (
        density_prior._extract_mono_features(
            np.full(density_prior.N_FFT * 2, 0.2, dtype=np.float32), 22050, 120.0, 2.0
        )
        is None
    )
    sr_hi = 48000
    t_hi = np.linspace(0.0, 2.0, sr_hi * 2, endpoint=False, dtype=np.float32)
    sine_hi = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_hi)
    feats_hi = density_prior._extract_mono_features(sine_hi, sr_hi, 120.0, 2.0)
    assert feats_hi is not None and feats_hi.shape == (27,)
    assert (
        density_prior._extract_mono_features(sine_hi, sr_hi, 120.0, float("inf"))
        is None
    )

    # Short audio file (<= 1.0 s) returns None.
    short_wav = tmp_path / "short.wav"
    sf.write(str(short_wav), np.zeros(8000, dtype=np.float32), 22050)
    assert density_prior.extract_song_audio_features(short_wav, bpm=120.0) is None

    # Identity multiplier and empty pack paths.
    assert (
        density_prior.scale_difficulty_pack_with_multiplier(
            loaders.DEFAULT_DIFFICULTY_PACK, 1.0
        )
        == loaders.DEFAULT_DIFFICULTY_PACK
    )
    assert (
        density_prior.adapt_difficulty_pack_auto(
            (), audio_path=None, spectral48=None, bpm=120.0
        )
        == ()
    )
    spec = np.ones((8, 48, 32), dtype=np.float32)
    assert density_prior.adapt_difficulty_pack_auto(
        loaders.DEFAULT_DIFFICULTY_PACK,
        audio_path=None,
        spectral48=spec,
        bpm=120.0,
    ) == density_prior.adapt_difficulty_pack(
        loaders.DEFAULT_DIFFICULTY_PACK, spec, bpm=120.0
    )

    from unittest import mock

    with mock.patch.object(
        density_prior, "predict_density_multiplier", return_value=1.0, autospec=True
    ):
        assert (
            density_prior.adapt_difficulty_pack_auto(
                loaders.DEFAULT_DIFFICULTY_PACK,
                audio_path=short_wav,
                spectral48=spec,
                bpm=120.0,
            )
            == loaders.DEFAULT_DIFFICULTY_PACK
        )


def test_resolve_default_prior_path_honors_portable_env(tmp_path, monkeypatch) -> None:
    from unittest import mock

    app_root = tmp_path / "portable"
    portable_prior = (
        app_root
        / "app"
        / "configs"
        / "generation"
        / "priors"
        / "song_density_prior.json"
    )
    portable_prior.parent.mkdir(parents=True)
    portable_prior.write_text('{"diffs": {"challenge": {}}}', encoding="utf-8")

    with mock.patch.dict(
        "os.environ",
        {"STEPCOVNET_APP_ROOT": str(app_root)},
        clear=True,
    ):
        assert density_prior.resolve_default_prior_path() == portable_prior

    custom_presets = tmp_path / "custom_gen"
    custom_prior = custom_presets / "priors" / "song_density_prior.json"
    custom_prior.parent.mkdir(parents=True)
    custom_prior.write_text('{"diffs": {"hard": {}}}', encoding="utf-8")
    with mock.patch.dict(
        "os.environ",
        {"STEPCOVNET_PRESETS_DIR": str(custom_presets)},
        clear=True,
    ):
        assert density_prior.resolve_default_prior_path() == custom_prior
        loaded_custom = density_prior.load_song_density_prior()
        assert loaded_custom == {"diffs": {"hard": {}}}

    # Switching env dynamically must not return the stale cached prior.
    with mock.patch.dict(
        "os.environ",
        {"STEPCOVNET_APP_ROOT": str(app_root)},
        clear=True,
    ):
        loaded_app = density_prior.load_song_density_prior()
        assert loaded_app == {"diffs": {"challenge": {}}}

    # When no candidate exists on disk, fall back to DEFAULT_PRIOR_PATH.
    missing_default = tmp_path / "missing_default.json"
    monkeypatch.chdir(tmp_path)
    with (
        mock.patch.dict(
            "os.environ",
            {"STEPCOVNET_APP_ROOT": str(tmp_path / "missing_app")},
            clear=True,
        ),
        mock.patch.object(density_prior, "DEFAULT_PRIOR_PATH", missing_default),
    ):
        assert density_prior.resolve_default_prior_path() == missing_default
