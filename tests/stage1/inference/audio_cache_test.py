from __future__ import annotations

import pathlib
import types
from unittest import mock

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.slot48 import stems48
from stepcovnet.stage1.inference import audio_cache, ensemble


def test_phase1_cache_scope_reexport_and_suffix_defaults() -> None:
    assert audio_cache.get_active_phase1_audio_cache() is None
    with audio_cache.song_phase1_cache_scope():
        assert audio_cache.get_active_phase1_audio_cache() is not None
    assert audio_cache.resolve_member_mert_suffix(object(), ".mert.npy") == ".mert.npy"


def test_fullband_44k_transient_dim_detection_and_routing() -> None:
    def _fake_model(dim: int, *, use_tr: bool = True) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            use_transient_stream=use_tr,
            transient_stem=types.SimpleNamespace(transient_dim=dim),
        )

    m32 = _fake_model(32)
    m56 = _fake_model(56)
    m48 = _fake_model(48)
    m84 = _fake_model(84)
    m88 = _fake_model(88)
    m_off = _fake_model(48, use_tr=False)

    assert audio_cache.single_needs_spectral48_transient(m32)
    assert not audio_cache.single_needs_spectral48_44k_transient(m32)
    assert audio_cache.single_needs_stems48_transient(m56)
    assert not audio_cache.single_needs_stems48_44k_transient(m56)

    assert audio_cache.single_needs_spectral48_44k_transient(m48)
    assert not audio_cache.single_needs_stems48_44k_transient(m48)
    assert not audio_cache.single_needs_spectral48_transient(m48)

    assert audio_cache.single_needs_spectral48_44k_transient(m84)
    assert audio_cache.single_needs_stems48_44k_transient(m84)
    assert not audio_cache.single_needs_accomp_hpss48_transient(m84)
    assert not audio_cache.single_needs_stems48_transient(m84)
    assert not audio_cache.single_needs_spectral48_44k_transient(m_off)

    assert audio_cache.single_needs_spectral48_44k_transient(m88)
    assert audio_cache.single_needs_stems48_44k_transient(m88)
    assert audio_cache.single_needs_accomp_hpss48_transient(m88)

    ens = types.SimpleNamespace(models=(m56, m84, m88))
    assert audio_cache.needs_spectral48_transient(ens)
    assert audio_cache.needs_stems48_transient(ens)
    assert audio_cache.needs_spectral48_44k_transient(ens)
    assert audio_cache.needs_stems48_44k_transient(ens)
    assert audio_cache.needs_accomp_hpss48_transient(ens)
    assert not audio_cache.needs_accomp_hpss48_transient(m84)
    assert not audio_cache.needs_accomp_hpss48_transient(
        types.SimpleNamespace(models="bad")
    )

    t32 = np.zeros((4, 48, 32), dtype=np.float32)
    t56 = np.zeros((4, 48, 56), dtype=np.float32)
    t48 = np.zeros((4, 48, 48), dtype=np.float32)
    t84 = np.zeros((4, 48, 84), dtype=np.float32)
    t88 = np.zeros((4, 48, 88), dtype=np.float32)
    assert (
        ensemble.resolve_member_transient(
            m32,
            beat_transient=t32,
            beat_transient_56=t56,
            beat_transient_48=t48,
            beat_transient_84=t84,
            beat_transient_88=t88,
        )
        is t32
    )
    assert (
        ensemble.resolve_member_transient(
            m56,
            beat_transient=t32,
            beat_transient_56=t56,
            beat_transient_48=t48,
            beat_transient_84=t84,
            beat_transient_88=t88,
        )
        is t56
    )
    assert (
        ensemble.resolve_member_transient(
            m48,
            beat_transient=t32,
            beat_transient_56=t56,
            beat_transient_48=t48,
            beat_transient_84=t84,
            beat_transient_88=t88,
        )
        is t48
    )
    assert (
        ensemble.resolve_member_transient(
            m84,
            beat_transient=t32,
            beat_transient_56=t56,
            beat_transient_48=t48,
            beat_transient_84=t84,
            beat_transient_88=t88,
        )
        is t84
    )
    assert (
        ensemble.resolve_member_transient(
            m88,
            beat_transient=t32,
            beat_transient_56=t56,
            beat_transient_48=t48,
            beat_transient_84=t84,
            beat_transient_88=t88,
        )
        is t88
    )
    assert (
        ensemble.resolve_member_transient(
            m_off,
            beat_transient=t32,
            beat_transient_56=t56,
            beat_transient_48=t48,
            beat_transient_84=t84,
            beat_transient_88=t88,
        )
        is None
    )


def test_extract_optional_features_and_ssl_caches(tmp_path) -> None:
    from unittest import mock

    from stepcovnet.beat_tracking import beat_grid
    from stepcovnet.slot48 import spectral48, stems48
    from stepcovnet.slot48 import structure as ddcl_structure
    from stepcovnet.stage1.inference import loaders

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    grid_oracle = beat_grid.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    grid_raw = beat_grid.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )

    def _m(
        dim: int = 32,
        *,
        use_tr: bool = True,
        use_act: bool = False,
        use_sb: bool = False,
        nf: int = 24,
        sfx: str = ".m.npy",
        sec: str = "",
        tert: str = "",
        preserve: bool = False,
    ) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            use_transient_stream=use_tr,
            transient_stem=types.SimpleNamespace(transient_dim=dim),
            use_beat_this_activations=use_act,
            use_struct_bar=use_sb,
            n_frames_per_beat=nf,
            mert_cache_suffix=sfx,
            secondary_mert_cache_suffix=sec,
            tertiary_mert_cache_suffix=tert,
            preserve_primary_layers=preserve,
        )

    # Non-iterable members & single_needs_* fallbacks
    m_plain = types.SimpleNamespace(models="not_iterable")
    assert not audio_cache.needs_stems48_transient(m_plain)
    assert not audio_cache.needs_spectral48_transient(m_plain)
    assert not audio_cache.needs_stems48_44k_transient(m_plain)
    assert not audio_cache.needs_spectral48_44k_transient(m_plain)
    assert not audio_cache.needs_beat_this_activations(m_plain)
    assert not audio_cache.needs_struct_bar(m_plain)

    # Ensemble queries for all flags
    m_ens = types.SimpleNamespace(
        models=(_m(32), _m(56, use_act=True, use_sb=True), _m(48), _m(84))
    )
    assert audio_cache.needs_spectral48_transient(m_ens)
    assert audio_cache.needs_stems48_transient(m_ens)
    assert audio_cache.needs_spectral48_44k_transient(m_ens)
    assert audio_cache.needs_stems48_44k_transient(m_ens)
    assert audio_cache.needs_beat_this_activations(m_ens)
    assert audio_cache.needs_struct_bar(m_ens)

    # Composite SSL cache keys (tertiary-only, sec+tert, sec-only)
    assert (
        audio_cache.resolve_member_ssl_cache_key(_m(sfx=".a", tert=".t"), ".d")
        == ".a++.t"
    )
    assert (
        audio_cache.resolve_member_ssl_cache_key(
            _m(sfx=".a", sec=".s", tert=".t"), ".d"
        )
        == ".a+.s+.t"
    )
    assert (
        audio_cache.resolve_member_ssl_cache_key(_m(sfx=".a", sec=".s"), ".d")
        == ".a+.s"
    )

    # load_or_extract_mert_for_audio: use_mert_cache=False path
    fake_raw = np.ones((200, 4), dtype=np.float32)
    with mock.patch.object(
        audio_cache.ssl_features,
        "load_or_extract_ssl_features_cached",
        return_value=fake_raw,
        autospec=True,
    ) as mock_ssl:
        arr = audio_cache.load_or_extract_mert_for_audio(
            str(audio), use_mert_cache=False
        )
        assert arr.shape == (200, 4)
        assert mock_ssl.call_args.kwargs["cache_dir"] is None

    # extract_optional_spectral48 / stems48 / spectral48_44k / stems48_44k
    fake_frames_32 = (np.ones((20, 32), dtype=np.float32), np.linspace(0, 2, 20))
    fake_frames_24 = (np.ones((20, 24), dtype=np.float32), np.linspace(0, 2, 20))
    fake_frames_48 = (np.ones((20, 48), dtype=np.float32), np.linspace(0, 2, 20))
    fake_frames_36 = (np.ones((20, 36), dtype=np.float32), np.linspace(0, 2, 20))
    fake_y = np.zeros((2205,), dtype=np.float32)

    assert (
        audio_cache.extract_optional_spectral48_44k(str(audio), grid_raw, _m(32))
        is None
    )
    assert (
        audio_cache.extract_optional_stems48_44k(str(audio), grid_raw, _m(32)) is None
    )

    # Sidecar reuse for stems48_44k on oracle grid with use_mert_cache=True
    st_path = audio.with_suffix(ddcl_structure.STRUCT_STEMS_CACHE_SUFFIX)
    np.save(
        st_path, np.ones((4, 48, stems48.STEMS48_44K_FEATURE_DIM), dtype=np.float32)
    )
    out_side = audio_cache.extract_optional_stems48_44k(
        str(audio), grid_oracle, _m(84), use_mert_cache=True
    )
    assert out_side is not None and out_side.shape == (
        4,
        48,
        stems48.STEMS48_44K_FEATURE_DIM,
    )
    # Explicit is_oracle_grid=True / False
    out_side2 = audio_cache.extract_optional_stems48_44k(
        str(audio), grid_raw, _m(84), use_mert_cache=True, is_oracle_grid=True
    )
    assert out_side2 is not None

    with (
        audio_cache.song_phase1_cache_scope(),
        mock.patch.object(
            audio_cache.beat_grid_mod,
            "load_mono_audio_cached",
            return_value=(fake_y, 22050),
            autospec=True,
        ),
        mock.patch.object(
            spectral48,
            "extract_spectral48_frame_features",
            return_value=fake_frames_32,
            autospec=True,
        ),
        mock.patch.object(
            stems48,
            "extract_stems48_frame_features",
            return_value=fake_frames_24,
            autospec=True,
        ),
        mock.patch.object(
            spectral48,
            "extract_spectral48_44k_frame_features",
            return_value=fake_frames_48,
            autospec=True,
        ),
        mock.patch.object(
            stems48,
            "extract_stems48_44k_frame_features",
            return_value=fake_frames_36,
            autospec=True,
        ),
    ):
        # Populate and hit phase1_cache for all 4 extractors
        for _ in range(2):
            assert (
                audio_cache.extract_optional_spectral48(str(audio), grid_raw, _m(32))
                is not None
            )
            assert (
                audio_cache.extract_optional_stems48(str(audio), grid_raw, _m(56))
                is not None
            )
            assert (
                audio_cache.extract_optional_spectral48_44k(
                    str(audio), grid_raw, _m(48)
                )
                is not None
            )
            assert (
                audio_cache.extract_optional_stems48_44k(str(audio), grid_raw, _m(84))
                is not None
            )

    # Non-phase1-cached direct paths for spectral48_44k and stems48_44k
    with (
        mock.patch.object(
            audio_cache.beat_grid_mod,
            "load_mono_audio_cached",
            return_value=(fake_y, 44100),
            autospec=True,
        ),
        mock.patch.object(
            spectral48,
            "compute_beat_synced_spectral48_44k_features",
            return_value=np.zeros((4, 48, 48), dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            stems48,
            "compute_beat_synced_stems48_44k_features",
            return_value=np.zeros((4, 48, 36), dtype=np.float32),
            autospec=True,
        ),
    ):
        assert (
            audio_cache.extract_optional_spectral48_44k(str(audio), grid_raw, _m(48))
            is not None
        )
        assert (
            audio_cache.extract_optional_stems48_44k(str(audio), grid_raw, _m(84))
            is not None
        )

    # Non-file fallback for stems48_44k / spectral48_44k / spectral48 / stems48
    missing_audio = str(tmp_path / "missing.wav")
    with (
        mock.patch.object(
            spectral48,
            "compute_beat_synced_spectral48_44k_features",
            return_value=np.zeros((4, 48, 48), dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            stems48,
            "compute_beat_synced_stems48_44k_features",
            return_value=np.zeros((4, 48, 36), dtype=np.float32),
            autospec=True,
        ),
    ):
        assert (
            audio_cache.extract_optional_spectral48_44k(missing_audio, grid_raw, _m(48))
            is not None
        )
        assert (
            audio_cache.extract_optional_stems48_44k(missing_audio, grid_raw, _m(84))
            is not None
        )

    # extract_optional_beat_this_act fallback when no member reports single_needs_beat_this_activations
    ens_act = loaders.OnsetEnsembleModelWrapper(
        models=(_m(32, use_act=True, nf=24), _m(32, use_act=True, nf=24)),
        weights=(0.5, 0.5),
    )
    with (
        mock.patch.object(
            audio_cache.ddcl_features,
            "load_beat_this_activations",
            side_effect=FileNotFoundError,
            autospec=True,
        ),
        mock.patch.object(
            audio_cache.beat_this_model,
            "predict_frame_activations_from_audio",
            return_value=np.zeros((100, 2), dtype=np.float32),
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.needs_beat_this_activations",
            return_value=True,
            autospec=True,
        ),
    ):
        res_act = audio_cache.extract_optional_beat_this_act(
            str(audio), grid_raw, ens_act, device="cpu"
        )
        assert res_act is not None and 24 in res_act
        # Trigger line 487 (empty frame_counts)
        res_act2 = audio_cache.extract_optional_beat_this_act(
            str(audio), grid_raw, _m(32, use_act=False, nf=24), device="cpu"
        )
        assert res_act2 is not None and 24 in res_act2

    # extract_optional_struct_bar: n_beats == 0, sidecar reuse, and phase1 stems48_44k cache
    assert audio_cache.extract_optional_struct_bar(
        str(audio), grid_raw, _m(use_sb=True), target_n_beats=0
    ).shape == (0, ddcl_structure.STRUCT_BAR_DIM)
    np.save(
        audio.with_suffix(".muq.npy"),
        np.ones((60, 4), dtype=np.float16),
    )
    with (
        audio_cache.song_phase1_cache_scope(),
        mock.patch.object(
            stems48,
            "extract_stems48_44k_frame_features",
            return_value=fake_frames_36,
            autospec=True,
        ),
        mock.patch.object(
            audio_cache,
            "load_or_extract_mert_for_audio",
            return_value=np.ones((60, 4), dtype=np.float16),
            autospec=True,
        ),
    ):
        sb_oracle = audio_cache.extract_optional_struct_bar(
            str(audio), grid_oracle, _m(use_sb=True), use_mert_cache=True
        )
        assert sb_oracle is not None and sb_oracle.shape == (
            4,
            ddcl_structure.STRUCT_BAR_DIM,
        )
        sb_live = audio_cache.extract_optional_struct_bar(
            str(audio), grid_raw, _m(use_sb=True), use_mert_cache=False
        )
        assert sb_live is not None and sb_live.shape == (
            4,
            ddcl_structure.STRUCT_BAR_DIM,
        )

    # prepare_beat_ssl_for_onset_model: fp16 narrowing, 3D layers, duplicate pairs, phase1 raw_ssl hit
    np.save(audio.with_suffix(".m.npy"), np.ones((100, 2, 4), dtype=np.float32))
    np.save(audio.with_suffix(".s.npy"), np.ones((100, 2, 4), dtype=np.float32))
    ens_ssl = loaders.OnsetEnsembleModelWrapper(
        models=(
            _m(sfx=".m.npy", sec=".s.npy", nf=24, preserve=False),
            _m(sfx=".m.npy", sec=".s.npy", nf=24, preserve=True),
        ),
        weights=(0.5, 0.5),
    )
    with audio_cache.song_phase1_cache_scope():
        p1, by_nf1, by_sn1 = audio_cache.prepare_beat_ssl_for_onset_model(
            str(audio),
            grid_raw,
            ens_ssl,
            mert_layers=(1,),
            mert_cache_suffix=".m.npy",
            device="cpu",
            use_mert_cache=True,
            out_dtype=np.float16,
        )
        assert (
            p1.dtype == np.float16 and 24 in by_nf1 and (".m.npy+.s.npy", 24) in by_sn1
        )
        # Second call hits phase1 raw_ssl cache
        p2, _, _ = audio_cache.prepare_beat_ssl_for_onset_model(
            str(audio),
            grid_raw,
            ens_ssl,
            mert_layers=(1,),
            mert_cache_suffix=".m.npy",
            device="cpu",
            use_mert_cache=True,
            out_dtype=np.float32,
        )
        assert p2.dtype == np.float32

    # prepare_beat_mert_for_onset_model with ensemble wrapper
    prim, nf_map = audio_cache.prepare_beat_mert_for_onset_model(
        np.ones((100, 4), dtype=np.float32),
        grid_raw,
        loaders.OnsetEnsembleModelWrapper(
            models=(_m(nf=24), _m(nf=48)), weights=(0.5, 0.5)
        ),
    )
    assert prim.shape[1] == 24 and 48 in nf_map

    # Non-phase1 stems48 / spectral48_44k / stems48_44k / struct_bar direct paths
    with (
        mock.patch.object(
            audio_cache.beat_grid_mod,
            "load_mono_audio_cached",
            return_value=(fake_y, 44100),
            autospec=True,
        ),
        mock.patch.object(
            stems48,
            "extract_stems48_frame_features",
            return_value=fake_frames_24,
            autospec=True,
        ),
        mock.patch.object(
            spectral48,
            "extract_spectral48_44k_frame_features",
            return_value=fake_frames_48,
            autospec=True,
        ),
        mock.patch.object(
            stems48,
            "extract_stems48_44k_frame_features",
            return_value=fake_frames_36,
            autospec=True,
        ),
        mock.patch.object(
            audio_cache,
            "load_or_extract_mert_for_audio",
            return_value=np.ones((60, 4), dtype=np.float16),
            autospec=True,
        ),
    ):
        assert (
            audio_cache.extract_optional_stems48(str(audio), grid_raw, _m(56))
            is not None
        )
        assert (
            audio_cache.extract_optional_spectral48_44k(str(audio), grid_raw, _m(48))
            is not None
        )
        assert (
            audio_cache.extract_optional_stems48_44k(str(audio), grid_raw, _m(84))
            is not None
        )
        assert (
            audio_cache.extract_optional_struct_bar(
                str(audio), grid_raw, _m(use_sb=True), use_mert_cache=False
            )
            is not None
        )
        st_path.unlink(missing_ok=True)
        assert (
            audio_cache.extract_optional_stems48_44k(
                str(audio), grid_oracle, _m(84), use_mert_cache=True
            )
            is not None
        )
        assert (
            audio_cache.extract_optional_struct_bar(
                str(audio), grid_oracle, _m(use_sb=True), use_mert_cache=True
            )
            is not None
        )
        # Duplicate n_frames in prepare_beat_mert_for_onset_model covers 899->898
        p_d, nf_d = audio_cache.prepare_beat_mert_for_onset_model(
            np.ones((100, 4), dtype=np.float32),
            grid_raw,
            loaders.OnsetEnsembleModelWrapper(
                models=(_m(nf=24), _m(nf=24)), weights=(0.5, 0.5)
            ),
        )
        assert p_d.shape[1] == 24 and list(nf_d.keys()) == [24]
        # Single non-ensemble model in prepare_beat_mert_for_onset_model covers 896
        p_s, nf_s = audio_cache.prepare_beat_mert_for_onset_model(
            np.ones((100, 4), dtype=np.float32),
            grid_raw,
            _m(nf=24),
        )
        assert p_s.shape[1] == 24 and list(nf_s.keys()) == [24]
        # phase1 cache hit for stems48_44k_frames inside struct_bar covers 611->616
        with audio_cache.song_phase1_cache_scope():
            assert (
                audio_cache.extract_optional_stems48_44k(str(audio), grid_raw, _m(84))
                is not None
            )
            assert (
                audio_cache.extract_optional_struct_bar(
                    str(audio), grid_raw, _m(use_sb=True), use_mert_cache=False
                )
                is not None
            )
        # Non-existent audio path falls back to fn(audio_path, beat_times) for stems48 (318)
        assert (
            audio_cache.extract_optional_stems48(
                str(tmp_path / "missing.wav"), grid_raw, _m(56)
            )
            is not None
        )


def test_resolve_beat_synced_stems48_44k_blocks_gt_sidecar_and_reuses_phase1_cache(
    tmp_path: pathlib.Path,
) -> None:
    audio_path = tmp_path / "track.ogg"
    audio_path.write_bytes(b"fake")
    gt_sidecar = np.full((4, 48, 36), 9.0, dtype=np.float16)
    np.save(tmp_path / "track.stems48_44k.npy", gt_sidecar)

    pred_grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    oracle_grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    live_frames = np.full((200, 36), 2.5, dtype=np.float32)
    live_times = np.linspace(0.0, 2.0, 200, dtype=np.float64)

    with (
        audio_cache.song_phase1_cache_scope(),
        mock.patch.object(
            stems48,
            "extract_stems48_44k_frame_features",
            return_value=(live_frames, live_times),
            autospec=True,
        ) as ext_mock,
    ):
        # Predicted BeatGrid MUST NEVER read GT-grid .stems48_44k.npy even with use_mert_cache=True.
        out1 = audio_cache.resolve_beat_synced_stems48_44k(
            str(audio_path),
            pred_grid,
            use_mert_cache=True,
            is_oracle_grid=False,
        )
        # Second call inside the same phase1 scope must reuse cached frame features.
        out2 = audio_cache.resolve_beat_synced_stems48_44k(
            str(audio_path),
            pred_grid,
            use_mert_cache=True,
            is_oracle_grid=False,
        )
        assert ext_mock.call_count == 1
        assert out1.shape == (4, 48, 36)
        assert out1.dtype == np.float16
        np.testing.assert_allclose(out1, 2.5, atol=1e-2)
        np.testing.assert_array_equal(out1, out2)

        # Verified Oracle grid with use_mert_cache=True reuses matching sidecar directly.
        out_oracle = audio_cache.resolve_beat_synced_stems48_44k(
            str(audio_path),
            oracle_grid,
            use_mert_cache=True,
        )
        assert ext_mock.call_count == 1
        np.testing.assert_allclose(out_oracle, 9.0, atol=1e-2)

        # Mismatched Oracle sidecar shape falls back to live extraction (420->427).
        np.save(
            tmp_path / "track.stems48_44k.npy",
            np.zeros((2, 48, 36), dtype=np.float16),
        )
        out_mismatch = audio_cache.resolve_beat_synced_stems48_44k(
            str(audio_path),
            oracle_grid,
            use_mert_cache=True,
        )
        assert out_mismatch.shape == (4, 48, 36)
        np.testing.assert_allclose(out_mismatch, 2.5, atol=1e-2)


def test_stems48_frames_disk_cache_inside_member_cache_scope(
    tmp_path: pathlib.Path,
) -> None:
    """Scoped member_cache_dir caches 22k/44k stems48 frames bit-exact and recovers from corruption."""
    import pytest

    from stepcovnet.beat_tracking import beat_grid
    from stepcovnet.stage1.inference import member_cache

    audio_path = tmp_path / "track.ogg"
    audio_path.write_bytes(b"fake-audio-bytes")
    bt = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    grid = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    f22 = np.full((120, 24), 1.25, dtype=np.float32)
    f44 = np.full((120, 36), 2.75, dtype=np.float32)
    ft = np.linspace(0.0, 2.0, 120, dtype=np.float64)
    m56 = types.SimpleNamespace(
        use_transient_stream=True,
        transient_stem=types.SimpleNamespace(transient_dim=56),
    )
    cache_dir = tmp_path / "s1_cache"

    with (
        member_cache.member_cache_scope(cache_dir),
        mock.patch.object(
            stems48,
            "extract_stems48_frame_features",
            return_value=(f22, ft),
            autospec=True,
        ) as ext22,
        mock.patch.object(
            stems48,
            "extract_stems48_44k_frame_features",
            return_value=(f44, ft),
            autospec=True,
        ) as ext44,
    ):
        # First call populates disk cache (miss -> save)
        a1 = audio_cache.extract_optional_stems48(str(audio_path), grid, m56)
        b1 = audio_cache.resolve_beat_synced_stems48_44k(str(audio_path), grid)
        assert ext22.call_count == 1 and ext44.call_count == 1
        assert a1 is not None

        # Second call with fresh process (no phase1_cache) hits disk cache (0 live extractions)
        a2 = audio_cache.extract_optional_stems48(str(audio_path), grid, m56)
        b2 = audio_cache.resolve_beat_synced_stems48_44k(str(audio_path), grid)
        assert ext22.call_count == 1 and ext44.call_count == 1
        assert a2 is not None
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(b1, b2)

        # With phase1_cache active too: disk cache hit populates phase1_cache
        with audio_cache.song_phase1_cache_scope():
            a3 = audio_cache.extract_optional_stems48(str(audio_path), grid, m56)
            assert a3 is not None
            np.testing.assert_array_equal(a1, a3)
            assert ext22.call_count == 1

        # Corrupt disk cache file and missing-key npz both recover cleanly via live extraction
        npz_files = sorted((cache_dir / "stems48_frames").glob("*.npz"))
        assert len(npz_files) == 2
        npz_files[0].write_bytes(b"corrupt-npz-data")
        np.savez(npz_files[1], wrong_key=np.zeros((2,), dtype=np.float32))
        a4 = audio_cache.extract_optional_stems48(str(audio_path), grid, m56)
        b4 = audio_cache.resolve_beat_synced_stems48_44k(str(audio_path), grid)
        assert a4 is not None
        np.testing.assert_array_equal(a1, a4)
        np.testing.assert_array_equal(b1, b4)
        assert ext22.call_count == 2 and ext44.call_count == 2

        # Atomic write failure cleans up sibling temp file without leaking
        npz_files[0].unlink()
        with (
            mock.patch.object(
                np, "savez", side_effect=OSError("disk full"), autospec=True
            ),
            pytest.raises(OSError, match="disk full"),
        ):
            audio_cache.extract_optional_stems48(str(audio_path), grid, m56)
        assert not list((cache_dir / "stems48_frames").glob("*.tmp.npz"))


def test_stems48_frames_persistent_xdg_disk_cache_outside_member_scope(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    """When use_mert_cache=True and no member_cache_dir is active, stems48 frames persist to XDG cache."""
    from stepcovnet.beat_tracking import beat_grid
    from stepcovnet.slot48 import structure as ddcl_structure

    xdg_dir = tmp_path / "xdg_stems"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    audio_path = tmp_path / "raw_song.ogg"
    audio_path.write_bytes(b"unique-raw-song-bytes-for-xdg-cache-test")
    np.save(audio_path.with_suffix(".muq.npy"), np.ones((60, 4), dtype=np.float16))
    grid = beat_grid.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    f22 = np.full((120, 24), 1.5, dtype=np.float32)
    f44 = np.full((120, 36), 3.0, dtype=np.float32)
    ft = np.linspace(0.0, 2.0, 120, dtype=np.float64)
    m56 = types.SimpleNamespace(
        use_transient_stream=True,
        transient_stem=types.SimpleNamespace(transient_dim=56),
    )
    m_sb = types.SimpleNamespace(use_struct_bar=True)
    with (
        mock.patch.object(
            stems48,
            "extract_stems48_frame_features",
            return_value=(f22, ft),
            autospec=True,
        ) as ext22,
        mock.patch.object(
            stems48,
            "extract_stems48_44k_frame_features",
            return_value=(f44, ft),
            autospec=True,
        ) as ext44,
    ):
        out44_1 = audio_cache.resolve_beat_synced_stems48_44k(
            str(audio_path), grid, use_mert_cache=True, is_oracle_grid=False
        )
        out22_1 = audio_cache.extract_optional_stems48(
            str(audio_path), grid, m56, use_mert_cache=True
        )
        assert ext44.call_count == 1 and ext22.call_count == 1
        assert len(list((xdg_dir / "stepcovnet" / "stems48_frames").glob("*.npz"))) == 2
        out44_2 = audio_cache.resolve_beat_synced_stems48_44k(
            str(audio_path), grid, use_mert_cache=True, is_oracle_grid=False
        )
        out22_2 = audio_cache.extract_optional_stems48(
            str(audio_path), grid, m56, use_mert_cache=True
        )
        sb = audio_cache.extract_optional_struct_bar(
            str(audio_path), grid, m_sb, use_mert_cache=True, is_oracle_grid=False
        )
        assert ext44.call_count == 1 and ext22.call_count == 1
        assert out22_1 is not None and out22_2 is not None
        assert sb is not None and sb.shape == (4, ddcl_structure.STRUCT_BAR_DIM)
        np.testing.assert_array_equal(out44_1, out44_2)
        np.testing.assert_array_equal(out22_1, out22_2)


def test_accomp_hpss48_extract_oracle_phase1_and_disk_cache(
    tmp_path: pathlib.Path,
) -> None:
    """Cover oracle sidecar reuse, phase1 cache, disk cache hit/corrupt/cleanup, and fallback."""
    import pytest

    from stepcovnet.beat_tracking import beat_grid
    from stepcovnet.slot48 import accomp_hpss48
    from stepcovnet.stage1.inference import member_cache

    audio_path = tmp_path / "song_hpss.ogg"
    audio_path.write_bytes(b"unique-accomp-hpss-audio-bytes")
    grid_oracle = beat_grid.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    grid_live = beat_grid.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="beat_this",
    )
    m84 = types.SimpleNamespace(
        use_transient_stream=True,
        transient_stem=types.SimpleNamespace(transient_dim=84),
    )
    m88 = types.SimpleNamespace(
        use_transient_stream=True,
        transient_stem=types.SimpleNamespace(transient_dim=88),
    )
    assert (
        audio_cache.extract_optional_accomp_hpss48(str(audio_path), grid_live, m84)
        is None
    )

    # Oracle sidecar reuse when shape matches (4, 48, 4).
    sidecar = np.full((4, 48, 4), 2.5, dtype=np.float16)
    np.save(audio_path.with_suffix(".accomp_hpss48.npy"), sidecar)
    out_oracle = audio_cache.extract_optional_accomp_hpss48(
        str(audio_path), grid_oracle, m88, use_mert_cache=True
    )
    assert out_oracle is not None and out_oracle.shape == (4, 48, 4)
    np.testing.assert_allclose(out_oracle, 2.5)

    # Non-oracle ignores sidecar; exercises direct uncached path + phase1 + disk cache.
    feats = np.full((120, 4), 1.25, dtype=np.float32)
    ft = np.linspace(0.0, 2.0, 120, dtype=np.float64)
    with mock.patch.object(
        accomp_hpss48,
        "extract_accomp_hpss48_frame_features",
        return_value=(feats, ft),
        autospec=True,
    ) as ext_fn:
        out_direct = audio_cache.extract_optional_accomp_hpss48(
            str(audio_path), grid_live, m88, use_mert_cache=False
        )
        assert out_direct is not None and out_direct.shape == (4, 48, 4)
        assert ext_fn.call_count == 1

        cache_dir = tmp_path / "mcache"
        with audio_cache.song_phase1_cache_scope():
            # Phase1-only (member_cache_dir=None) miss -> populates phase1_cache.
            p_only = audio_cache.extract_optional_accomp_hpss48(
                str(audio_path), grid_live, m88, use_mert_cache=False
            )
            assert p_only is not None and ext_fn.call_count == 2

        with member_cache.member_cache_scope(cache_dir):
            # Miss -> writes disk cache; second call hits disk cache (outside phase1).
            a1 = audio_cache.extract_optional_accomp_hpss48(
                str(audio_path), grid_live, m88
            )
            a1_hit = audio_cache.extract_optional_accomp_hpss48(
                str(audio_path), grid_live, m88
            )
            assert ext_fn.call_count == 3 and a1_hit is not None
            with audio_cache.song_phase1_cache_scope():
                # Hits disk cache and populates phase1_cache.
                a2 = audio_cache.extract_optional_accomp_hpss48(
                    str(audio_path), grid_live, m88
                )
                # Hits phase1_cache directly.
                a3 = audio_cache.extract_optional_accomp_hpss48(
                    str(audio_path), grid_live, m88
                )
            assert ext_fn.call_count == 3
            assert a1 is not None and a2 is not None and a3 is not None
            np.testing.assert_array_equal(a1, a2)
            np.testing.assert_array_equal(a1, a3)

            # Corrupt disk cache + missing-key disk cache trigger recompute cleanly.
            npz_files = list((cache_dir / "accomp_hpss48_frames").glob("*.npz"))
            assert len(npz_files) == 1
            npz_files[0].write_bytes(b"corrupt")
            a4 = audio_cache.extract_optional_accomp_hpss48(
                str(audio_path), grid_live, m88
            )
            assert a4 is not None and ext_fn.call_count == 4
            np.savez(npz_files[0], wrong_key=np.zeros((2,), dtype=np.float32))
            a5 = audio_cache.extract_optional_accomp_hpss48(
                str(audio_path), grid_live, m88
            )
            assert a5 is not None and ext_fn.call_count == 5

            # Atomic write failure cleans up temp file.
            npz_files[0].unlink()
            with (
                mock.patch.object(
                    np, "savez", side_effect=OSError("disk full"), autospec=True
                ),
                pytest.raises(OSError, match="disk full"),
            ):
                audio_cache.extract_optional_accomp_hpss48(
                    str(audio_path), grid_live, m88
                )
            assert not list((cache_dir / "accomp_hpss48_frames").glob("*.tmp.npz"))

        # Oracle grid with mismatched sidecar shape or missing sidecar falls back cleanly.
        np.save(
            audio_path.with_suffix(".accomp_hpss48.npy"),
            np.zeros((2, 48, 4), dtype=np.float16),
        )
        out_bad_shape = audio_cache.resolve_beat_synced_accomp_hpss48(
            str(audio_path), grid_oracle, use_mert_cache=True
        )
        assert out_bad_shape.shape == (4, 48, 4)
        audio_path.with_suffix(".accomp_hpss48.npy").unlink()
        out_no_sidecar = audio_cache.resolve_beat_synced_accomp_hpss48(
            str(audio_path), grid_oracle, use_mert_cache=True
        )
        assert out_no_sidecar.shape == (4, 48, 4)

    # Missing audio file falls back to compute_beat_synced_accomp_hpss48_features.
    with mock.patch.object(
        accomp_hpss48,
        "compute_beat_synced_accomp_hpss48_features",
        return_value=np.zeros((4, 48, 4), dtype=np.float16),
        autospec=True,
    ) as comp_fn:
        out_fb = audio_cache.resolve_beat_synced_accomp_hpss48(
            str(tmp_path / "missing.ogg"), grid_live
        )
        assert out_fb.shape == (4, 48, 4) and comp_fn.call_count == 1
