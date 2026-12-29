from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest

from stepcovnet.stage2 import config, constants, motif, motif_audio, soup
from stepcovnet.stage2.datasets import aux_disk_cache, aux_features
from stepcovnet.stage2.datasets import chart as chart_mod


def _make_chart(
    song_audio: np.ndarray | None, n_steps: int = 8
) -> chart_mod.SelectionChart:
    times = np.arange(n_steps, dtype=np.float64) * 0.25 + 0.10
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    dprev = np.full(n_steps, 0.5, dtype=np.float32)
    dnext = np.full(n_steps, 0.5, dtype=np.float32)
    if n_steps > 0:
        dprev[0] = 0.0
        dnext[-1] = 0.0
    return chart_mod.SelectionChart(
        song_key="s_local_sim",
        difficulty="challenge",
        meter=10,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=np.ones(n_steps, dtype=np.int64),
        delta_beat_prev=dprev,
        delta_beat_next=dnext,
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
        audio_path="",
        _song_audio_loader=(lambda: song_audio) if song_audio is not None else None,
    )


def test_drum_local_sim_features_config_chart_and_disk_cache(
    tmp_path: pathlib.Path,
) -> None:
    # Build 6-beat stems48_44k (6, 48, 36): beats 0..2 identical snare hits, beats 3..5 varied hits.
    stems36 = np.zeros((6, 48, 36), dtype=np.float32)
    for b in range(3):
        stems36[b, :6, 24:30] = 1.0
    stems36[3, :6, 30:36] = 1.0
    stems36[4, :6, 0:6] = 1.0
    stems36[5, :6, 24:26] = 0.5
    stems36[5, :6, 32:36] = 1.0
    beats = np.arange(6, dtype=np.float64)

    f36 = motif_audio.compute_drum_local_sim_features(stems36, beats)
    assert f36.shape == (6, constants.DRUM_LOCAL_SIM_DIM)
    assert f36.dtype == np.float32
    assert float(f36[1:3, 1].min()) == pytest.approx(1.0, abs=1e-5)
    assert float(f36[3, 1]) == pytest.approx(0.0, abs=1e-5)
    assert float(f36[2, 5]) > 0.0

    # 24-channel fallback uses _DRUM_BASE_COLS (0:6); slots_per_beat <= 0 falls back to shape[1].
    stems24 = np.zeros((6, 48, 24), dtype=np.float32)
    stems24[:, :6, 0:6] = 1.0
    f24 = motif_audio.compute_drum_local_sim_features(stems24, beats, slots_per_beat=0)
    assert float(f24[1:, 1].min()) == pytest.approx(1.0, abs=1e-5)

    # Edge cases: <=1 step, 2 steps, zeros/shuffle/invalid corruption, None/bad shape.
    assert np.all(motif.compute_drum_local_sim_features(stems36, beats[:1]) == 0.0)
    f_two = motif.compute_drum_local_sim_features(stems36, beats[:2])
    assert float(f_two[1, 1]) == pytest.approx(1.0, abs=1e-5)
    assert np.all(motif.compute_drum_local_sim_features(None, beats) == 0.0)
    assert np.all(
        motif.compute_drum_local_sim_features(
            np.zeros((2, 48, 3), dtype=np.float32), beats
        )
        == 0.0
    )
    assert np.all(
        motif.compute_drum_local_sim_features(
            stems36, beats, audio_corruption=constants.GROUNDING_ZEROS
        )
        == 0.0
    )
    f_shuf = motif.compute_drum_local_sim_features(
        stems36,
        beats,
        audio_corruption=constants.GROUNDING_SHUFFLE,
        corruption_seed=11,
    )
    assert f_shuf.shape == f36.shape
    assert not np.array_equal(f_shuf, f36)
    with pytest.raises(ValueError, match="audio_corruption"):
        motif.compute_drum_local_sim_features(stems36, beats, audio_corruption="bogus")

    # Config aux_dim, drum_local_sim_slice, audio_aux_indices, and soup validation.
    ds_off = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=False,
        audio_radius=3,
    )
    ds_on = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
        audio_radius=3,
    )
    assert ds_off.drum_local_sim_slice is None
    assert ds_on.aux_dim == ds_off.aux_dim + constants.DRUM_LOCAL_SIM_DIM
    dsl = ds_on.drum_local_sim_slice
    assert dsl == (ds_off.aux_dim, ds_on.aux_dim)
    assert all(i in ds_on.audio_aux_indices for i in range(dsl[0], dsl[1]))

    mc_cfg = config.SelectionModelConfig()
    run_cfg = config.SelectionRunConfig()
    exp_a = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_mert_accent_input=True,
            use_drum_local_sim_input=False,
        ),
        model=mc_cfg,
        run=run_cfg,
    )
    exp_b = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_mert_accent_input=False,
            use_drum_local_sim_input=True,
        ),
        model=mc_cfg,
        run=run_cfg,
    )
    assert exp_a.dataset.aux_dim == exp_b.dataset.aux_dim
    with pytest.raises(ValueError, match="use_drum_local_sim_input"):
        soup._validate_soup_compatibility(
            exp_a,
            {},
            exp_b,
            {},
            ref_path=pathlib.Path("ref.pt"),
            other_path=pathlib.Path("candidate.pt"),
        )

    # Chart sibling stems48_44k resolution, disallow_sibling_stems48, corrupt file, explicit array.
    rng = np.random.default_rng(17)
    aud = rng.standard_normal((300, 8)).astype(np.float32)
    wav = tmp_path / "drum_song.ogg"
    wav.write_bytes(b"fake")
    stems_file = tmp_path / "drum_song.stems48_44k.npy"
    np.save(stems_file, stems36)

    def _chart_with(**overrides: object) -> chart_mod.SelectionChart:
        base = _make_chart(aud, n_steps=6)
        fields = {
            k: getattr(base, k)
            for k in base.__dataclass_fields__
            if not k.startswith("_") or k == "_song_audio_loader"
        }
        fields["beats"] = beats
        fields["audio_path"] = str(wav)
        fields.update(overrides)
        return chart_mod.SelectionChart(**fields)

    ch_sib = _chart_with()
    d_sib = ch_sib.get_drum_local_sim_features()
    assert d_sib is ch_sib.get_drum_local_sim_features()
    np.testing.assert_allclose(d_sib, f36, atol=1e-6)
    assert np.all(
        ch_sib.get_drum_local_sim_features(audio_corruption=constants.GROUNDING_ZEROS)
        == 0.0
    )

    ch_dis = _chart_with(disallow_sibling_stems48=True)
    assert ch_dis._resolve_stems48_44k() is None
    assert np.all(ch_dis.get_drum_local_sim_features() == 0.0)

    ch_exp = _chart_with(stems48_44k=stems36, disallow_sibling_stems48=True)
    np.testing.assert_allclose(ch_exp.get_drum_local_sim_features(), f36, atol=1e-6)

    bad_wav = tmp_path / "corrupt_song.ogg"
    bad_wav.write_bytes(b"fake")
    (tmp_path / "corrupt_song.stems48_44k.npy").write_bytes(b"not-npy")
    assert _chart_with(audio_path=str(bad_wav))._resolve_stems48_44k() is None

    miss_dir = tmp_path / "empty_stems_dir"
    miss_dir.mkdir()
    miss_wav = miss_dir / "no_stems.ogg"
    miss_wav.write_bytes(b"fake")
    ch_miss = _chart_with(audio_path=str(miss_wav))
    assert ch_miss._resolve_stems48_44k() is None
    assert ch_miss.get_drum_local_sim_features(
        preloaded_stems48=stems36, audio_corruption=constants.GROUNDING_SHUFFLE
    ).shape == (6, constants.DRUM_LOCAL_SIM_DIM)

    # build_cache_key with use_drum_local_sim_input=True when stems file is absent
    assert aux_disk_cache.build_cache_key([ch_miss], ds_on, motif_k=1) is not None
    assert (
        aux_disk_cache.build_cache_key(
            [_chart_with(audio_path="", disallow_sibling_stems48=True)],
            ds_on,
            motif_k=1,
        )
        is None
    )
    # Multi-chart same-song: second chart with in-memory stems48_44k must disable disk cache,
    # and flipping disallow_sibling_stems48 on a second chart must produce a distinct cache key.
    assert aux_disk_cache.build_cache_key([ch_sib, ch_exp], ds_on, motif_k=1) is None
    key_allow_only = aux_disk_cache.build_cache_key([ch_sib], ds_on, motif_k=1)
    key_mixed_dis = aux_disk_cache.build_cache_key([ch_sib, ch_dis], ds_on, motif_k=1)
    assert key_allow_only is not None and key_mixed_dis is not None
    assert key_allow_only != key_mixed_dis

    # Non-48 slot count uses stems48_44k.shape[1] cleanly when slots_per_beat is omitted.
    stems_16sl = stems36[:, :16, :].copy()
    f16_auto = motif.compute_drum_local_sim_features(stems_16sl, beats)
    f16_expl = motif.compute_drum_local_sim_features(
        stems_16sl, beats, slots_per_beat=16
    )
    np.testing.assert_allclose(f16_auto, f16_expl, atol=1e-6)

    # build_aux_features + disk cache round-trip + base-cache fast-path + corrupt-shape reject.
    aux_off = aux_features.build_aux_features(ch_sib, ds_off)
    aux_on = aux_features.build_aux_features(ch_sib, ds_on)
    np.testing.assert_array_equal(aux_on[:, : ds_off.aux_dim], aux_off)
    np.testing.assert_allclose(aux_on[:, dsl[0] : dsl[1]], f36, atol=1e-6)

    # Drum-only precompute short-circuit (no raw MERT audio load needed).
    ds_drum_only = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        use_mert_accent_input=False,
        use_sustain_to_next_input=False,
        use_motif_input=False,
        use_local_audio_sim_input=False,
        use_drum_local_sim_input=True,
    )
    ch_donly = _chart_with(
        _song_audio_loader=lambda: (_ for _ in ()).throw(AssertionError("no audio"))
    )
    aux_features.precompute_selection_aux(
        [ch_donly], ds_drum_only, include_ddcl_mert_pooled=False, num_workers=1
    )
    assert ch_donly._drum_local_sim_cache is not None
    np.testing.assert_allclose(ch_donly._drum_local_sim_cache, f36, atol=1e-6)

    # Base-cache derivation with BOTH use_local_audio_sim_input + use_drum_local_sim_input.
    mert_dir = tmp_path / "drum_mert"
    mert_dir.mkdir()
    np.save(mert_dir / "drum_song.mert.npy", aud)
    ds_v1 = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=False,
        use_drum_local_sim_input=False,
        audio_radius=3,
    )
    ds_v2 = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
        audio_radius=3,
    )
    ch_v1 = _chart_with()
    ch_v1_h = _chart_with(difficulty="hard")
    k_v1 = aux_disk_cache.build_cache_key([ch_v1, ch_v1_h], ds_v1, motif_k=1)
    k_v2 = aux_disk_cache.build_cache_key([ch_v1, ch_v1_h], ds_v2, motif_k=1)
    assert k_v1 is not None and k_v2 is not None and k_v1 != k_v2
    aux_features.precompute_selection_aux(
        [ch_v1, ch_v1_h], ds_v1, include_ddcl_mert_pooled=True, num_workers=1
    )
    d_cache_dir = tmp_path / "drum_aux_cache"
    d_cache_dir.mkdir()
    aux_disk_cache.save_cached_aux(
        d_cache_dir, k_v1, [ch_v1, ch_v1_h], ds_v1, motif_k=1, need_pooled=True
    )

    old_env = os.environ.get("STEPCOVNET_AUX_CACHE_DIR")
    try:
        os.environ["STEPCOVNET_AUX_CACHE_DIR"] = str(d_cache_dir)
        ch_v2_a = _chart_with(
            _song_audio_loader=lambda: (_ for _ in ()).throw(AssertionError("no raw"))
        )
        ch_v2_b = _chart_with(
            difficulty="hard",
            _song_audio_loader=lambda: (_ for _ in ()).throw(AssertionError("no raw")),
        )
        aux_features.precompute_selection_aux(
            [ch_v2_a, ch_v2_b], ds_v2, include_ddcl_mert_pooled=False, num_workers=1
        )
        assert ch_v2_a._drum_local_sim_cache is not None
        assert ch_v2_b._drum_local_sim_cache is not None
        np.testing.assert_allclose(ch_v2_a._drum_local_sim_cache, f36, atol=1e-6)

        # Base-cache derivation with ONLY use_drum_local_sim_input=True (need_local_sim=False).
        ds_v3 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            data_root=str(tmp_path),
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            mert_features_dir=str(mert_dir),
            use_mert_accent_input=True,
            use_sustain_to_next_input=True,
            use_local_audio_sim_input=False,
            use_drum_local_sim_input=True,
            audio_radius=3,
        )
        ch_v3_a = _chart_with(
            _song_audio_loader=lambda: (_ for _ in ()).throw(AssertionError("no raw"))
        )
        ch_v3_b = _chart_with(
            difficulty="hard",
            _song_audio_loader=lambda: (_ for _ in ()).throw(AssertionError("no raw")),
        )
        aux_features.precompute_selection_aux(
            [ch_v3_a, ch_v3_b], ds_v3, include_ddcl_mert_pooled=False, num_workers=1
        )
        assert ch_v3_a._drum_local_sim_cache is not None
        assert ch_v3_a._local_audio_sim_cache is None
        np.testing.assert_allclose(ch_v3_a._drum_local_sim_cache, f36, atol=1e-6)

        # Direct hit on saved k_v2.core.npz
        ch_v2_hit = _chart_with()
        ch_v2_hit_b = _chart_with(difficulty="hard")
        hit_c, _ = aux_disk_cache.try_load_cached_aux(
            d_cache_dir,
            k_v2,
            [ch_v2_hit, ch_v2_hit_b],
            ds_v2,
            motif_k=1,
            need_pooled=False,
        )
        assert hit_c is True
        assert ch_v2_hit._drum_local_sim_cache is not None

        # Save returns (False, False) when _drum_local_sim_cache is missing; load rejects bad shape.
        ch_v2_hit._drum_local_sim_cache = None
        assert aux_disk_cache.save_cached_aux(
            tmp_path / "missing_dsim",
            k_v2,
            [ch_v2_hit, ch_v2_hit_b],
            ds_v2,
            motif_k=1,
            need_pooled=False,
        ) == (False, False)
        core_npz = d_cache_dir / f"{k_v2}.core.npz"
        with np.load(core_npz) as raw_npz:
            bad_p = {k: raw_npz[k] for k in raw_npz.files}
        bad_p["drum_local_sim"] = np.zeros((1, 1), dtype=np.float32)
        np.savez(core_npz, **bad_p)
        assert aux_disk_cache.try_load_cached_aux(
            d_cache_dir,
            k_v2,
            [ch_v2_hit, ch_v2_hit_b],
            ds_v2,
            motif_k=1,
            need_pooled=False,
        ) == (False, True)

        # Sibling .stems48_44k.npy present while audio & MERT/MuQ are missing:
        # cache_key is non-None, base_key is None -> must not crash with AssertionError.
        only_stems_audio = tmp_path / "stems_only" / "ghost.ogg"
        only_stems_audio.parent.mkdir(parents=True, exist_ok=True)
        np.save(
            only_stems_audio.with_suffix(".stems48_44k.npy"),
            np.zeros((8, 48, 36), dtype=np.float32),
        )
        ch_stems_only = _chart_with(audio_path=str(only_stems_audio))
        ds_stems_only = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            use_drum_local_sim_input=True,
            audio_radius=3,
        )
        assert (
            aux_disk_cache.build_cache_key([ch_stems_only], ds_stems_only, motif_k=1)
            is not None
        )
        aux_features.precompute_selection_aux(
            [ch_stems_only],
            ds_stems_only,
            include_ddcl_mert_pooled=False,
            num_workers=1,
        )
        assert ch_stems_only._drum_local_sim_cache is not None
    finally:
        if old_env is None:
            os.environ.pop("STEPCOVNET_AUX_CACHE_DIR", None)
        else:
            os.environ["STEPCOVNET_AUX_CACHE_DIR"] = old_env


def test_drum_local_sim_fail_loud_warning_and_zero_cache_rejection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_ogg = tmp_path / "missing_stems.ogg"
    empty_ogg.write_bytes(b"fake")
    beats = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    dprev = np.array([0.0, 0.5, 0.5], dtype=np.float32)
    dnext = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    codes = np.array([1, 2, 4], dtype=np.int64)

    def _mk_chart(
        song_key: str,
        audio_path: str,
        *,
        loader: object | None = None,
    ) -> chart_mod.SelectionChart:
        return chart_mod.SelectionChart(
            song_key=song_key,
            difficulty="hard",
            meter=8,
            bpm=120.0,
            density=2.0,
            times_sec=times,
            beats=beats,
            arrow_codes=codes,
            delta_beat_prev=dprev,
            delta_beat_next=dnext,
            beat_phase=np.mod(beats, 1.0).astype(np.float32),
            hold_states=np.zeros((3, constants.N_PANELS), dtype=np.float32),
            audio_path=audio_path,
            _song_audio_loader=loader,  # type: ignore[arg-type]
            stems48_44k=None,
            disallow_sibling_stems48=False,
        )

    ch_missing = _mk_chart(
        "missing_stems_song",
        str(empty_ogg),
        loader=lambda: np.ones((16, 4), dtype=np.float32),
    )
    with pytest.warns(RuntimeWarning, match="Missing stems48_44k"):
        zeros = ch_missing.get_drum_local_sim_features()
    assert zeros.shape == (3, constants.DRUM_LOCAL_SIM_DIM)
    assert not np.any(zeros)

    # Full warmup path fails loud on missing stems48_44k unless override env is set.
    ds_drum = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        use_mert_accent_input=False,
        use_sustain_to_next_input=False,
        use_motif_input=False,
        use_local_audio_sim_input=False,
        use_drum_local_sim_input=True,
    )
    ch_miss_warm = _mk_chart(
        "missing_stems_song",
        str(empty_ogg),
        loader=lambda: np.ones((16, 4), dtype=np.float32),
    )
    monkeypatch.delenv("STEPCOVNET_ALLOW_MISSING_DRUM_STEMS", raising=False)
    monkeypatch.setenv("STEPCOVNET_AUX_CACHE_DIR", str(tmp_path / "no_cache"))
    with pytest.raises(FileNotFoundError, match="stems48_44k"):
        aux_features.precompute_selection_aux(
            [ch_miss_warm], ds_drum, include_ddcl_mert_pooled=False, num_workers=1
        )
    monkeypatch.setenv("STEPCOVNET_ALLOW_MISSING_DRUM_STEMS", "1")
    ch_miss_warm._drum_local_sim_cache = None
    aux_features.precompute_selection_aux(
        [ch_miss_warm], ds_drum, include_ddcl_mert_pooled=False, num_workers=1
    )
    assert ch_miss_warm._drum_local_sim_cache is not None
    monkeypatch.delenv("STEPCOVNET_ALLOW_MISSING_DRUM_STEMS", raising=False)

    # Base-cache derivation path also fails loud when stems48_44k is missing.
    mert_dir = tmp_path / "mert_base"
    mert_dir.mkdir()
    np.save(mert_dir / "base.mert.npy", np.ones((32, 4), dtype=np.float32))
    base_ogg = tmp_path / "base.ogg"
    base_ogg.write_bytes(b"fake")
    ds_base = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=False,
        use_drum_local_sim_input=False,
        audio_radius=2,
    )
    ds_base_drum = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=False,
        use_drum_local_sim_input=True,
        audio_radius=2,
    )
    ch_b = _mk_chart(
        "base_song",
        str(base_ogg),
        loader=lambda: np.ones((32, 4), dtype=np.float32),
    )
    cdir = tmp_path / "poison_cache"
    cdir.mkdir()
    monkeypatch.setenv("STEPCOVNET_AUX_CACHE_DIR", str(cdir))
    k_base = aux_disk_cache.build_cache_key([ch_b], ds_base, motif_k=1)
    assert k_base is not None
    aux_features.precompute_selection_aux(
        [ch_b], ds_base, include_ddcl_mert_pooled=False, num_workers=1
    )
    aux_disk_cache.save_cached_aux(
        cdir, k_base, [ch_b], ds_base, motif_k=1, need_pooled=False
    )
    ch_b_miss = _mk_chart(
        "base_song",
        str(base_ogg),
        loader=lambda: (_ for _ in ()).throw(AssertionError("no raw")),
    )
    with pytest.raises(FileNotFoundError, match="stems48_44k"):
        aux_features.precompute_selection_aux(
            [ch_b_miss], ds_base_drum, include_ddcl_mert_pooled=False, num_workers=1
        )

    # try_load_cached_aux rejects all-zero poisoned drum_local_sim & chroma_contour_sim caches
    # and unlinks the poisoned .core.npz so subsequent saves self-heal cleanly.
    ds_both = config.SelectionDatasetConfig(
        training_index_path="dummy.json",
        data_root=str(tmp_path),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir=str(mert_dir),
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_drum_local_sim_input=True,
        use_chroma_contour_sim_input=True,
        audio_radius=2,
    )
    ch_b._drum_local_sim_cache = np.zeros(
        (3, constants.DRUM_LOCAL_SIM_DIM), dtype=np.float32
    )
    ch_b._chroma_contour_sim_cache = np.zeros(
        (3, constants.CHROMA_CONTOUR_SIM_DIM), dtype=np.float32
    )
    k_both = aux_disk_cache.build_cache_key([ch_b], ds_both, motif_k=1)
    assert k_both is not None
    core_both = cdir / f"{k_both}.core.npz"
    assert aux_disk_cache.save_cached_aux(
        cdir, k_both, [ch_b], ds_both, motif_k=1, need_pooled=False
    ) == (True, False)
    assert core_both.is_file()
    assert aux_disk_cache.try_load_cached_aux(
        cdir, k_both, [ch_b_miss], ds_both, motif_k=1, need_pooled=False
    ) == (False, True)
    assert not core_both.exists()

    # Non-zero drum_local_sim + all-zero chroma_contour_sim is persisted, rejected, and unlinked.
    nz_drum = np.zeros((3, constants.DRUM_LOCAL_SIM_DIM), dtype=np.float32)
    nz_drum[0, 0] = 0.5
    ch_b._drum_local_sim_cache = nz_drum
    assert aux_disk_cache.save_cached_aux(
        cdir, k_both, [ch_b], ds_both, motif_k=1, need_pooled=False
    ) == (True, False)
    assert core_both.is_file()
    assert aux_disk_cache.try_load_cached_aux(
        cdir, k_both, [ch_b_miss], ds_both, motif_k=1, need_pooled=False
    ) == (False, True)
    assert not core_both.exists()

    # Self-heal reload: saving non-zero drum + chroma succeeds and reloads cleanly.
    nz_chroma = np.zeros((3, constants.CHROMA_CONTOUR_SIM_DIM), dtype=np.float32)
    nz_chroma[1, 0] = 0.25
    ch_b._chroma_contour_sim_cache = nz_chroma
    assert aux_disk_cache.save_cached_aux(
        cdir, k_both, [ch_b], ds_both, motif_k=1, need_pooled=False
    ) == (True, False)
    assert aux_disk_cache.try_load_cached_aux(
        cdir, k_both, [ch_b_miss], ds_both, motif_k=1, need_pooled=False
    ) == (True, True)
    assert ch_b_miss._drum_local_sim_cache is not None
    assert ch_b_miss._chroma_contour_sim_cache is not None
    assert np.any(ch_b_miss._drum_local_sim_cache)
    assert np.any(ch_b_miss._chroma_contour_sim_cache)

    # Explicit override envs bypass poisoned-zero rejection.
    ch_b._drum_local_sim_cache = np.zeros(
        (3, constants.DRUM_LOCAL_SIM_DIM), dtype=np.float32
    )
    ch_b._chroma_contour_sim_cache = np.zeros(
        (3, constants.CHROMA_CONTOUR_SIM_DIM), dtype=np.float32
    )
    core_both.unlink()
    assert aux_disk_cache.save_cached_aux(
        cdir, k_both, [ch_b], ds_both, motif_k=1, need_pooled=False
    ) == (True, False)
    monkeypatch.setenv("STEPCOVNET_ALLOW_MISSING_DRUM_STEMS", "1")
    monkeypatch.setenv("STEPCOVNET_ALLOW_MISSING_CHROMA", "1")
    assert aux_disk_cache.try_load_cached_aux(
        cdir, k_both, [ch_b_miss], ds_both, motif_k=1, need_pooled=False
    ) == (True, True)
    monkeypatch.delenv("STEPCOVNET_ALLOW_MISSING_DRUM_STEMS", raising=False)
    monkeypatch.delenv("STEPCOVNET_ALLOW_MISSING_CHROMA", raising=False)

    # Single-step chart (has_multi_step=False) legitimately yields zeros and is NOT rejected.
    ch_one = chart_mod.SelectionChart(
        song_key="one_step",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.array([0.0], dtype=np.float64),
        beats=np.array([0.0], dtype=np.float64),
        arrow_codes=np.array([1], dtype=np.int64),
        delta_beat_prev=np.array([0.0], dtype=np.float32),
        delta_beat_next=np.array([0.0], dtype=np.float32),
        beat_phase=np.array([0.0], dtype=np.float32),
        hold_states=np.zeros((1, constants.N_PANELS), dtype=np.float32),
        audio_path=str(base_ogg),
        _song_audio_loader=lambda: np.ones((32, 4), dtype=np.float32),
        stems48_44k=None,
        disallow_sibling_stems48=False,
    )
    ch_one._mert_accent_cache = (
        2,
        np.zeros((1, motif.MERT_ACCENT_DIM), dtype=np.float32),
    )
    ch_one._sustain_to_next_cache = (
        2,
        np.zeros((1, motif.SUSTAIN_TO_NEXT_DIM), dtype=np.float32),
    )
    ch_one._drum_local_sim_cache = np.zeros(
        (1, constants.DRUM_LOCAL_SIM_DIM), dtype=np.float32
    )
    ch_one._chroma_contour_sim_cache = np.zeros(
        (1, constants.CHROMA_CONTOUR_SIM_DIM), dtype=np.float32
    )
    k_one = aux_disk_cache.build_cache_key([ch_one], ds_both, motif_k=1)
    assert k_one is not None
    assert aux_disk_cache.save_cached_aux(
        cdir, k_one, [ch_one], ds_both, motif_k=1, need_pooled=False
    ) == (True, False)
    assert aux_disk_cache.try_load_cached_aux(
        cdir, k_one, [ch_one], ds_both, motif_k=1, need_pooled=False
    ) == (True, True)

    # build_cache_key returns None when AUDIO_TYPE_NONE + use_drum_local_sim_input=True
    # and no stems48_44k file exists on disk (sibling parity with chroma).
    ch_no_file = _mk_chart("no_file_song", str(tmp_path / "does_not_exist.ogg"))
    assert aux_disk_cache.build_cache_key([ch_no_file], ds_drum, motif_k=1) is None
