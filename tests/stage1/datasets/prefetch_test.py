from __future__ import annotations

from stepcovnet.stage1.datasets import prefetch


def test_resolve_song_prefetch_workers_bounds() -> None:
    workers = prefetch.resolve_song_prefetch_workers(0)
    assert workers >= 1
    assert prefetch.resolve_song_prefetch_workers(2) == 2


def test_acoustic_balance_reads_ssl_signature_for_lazy_charts(tmp_path) -> None:
    """Lazy charts must read mmap SSL sidecar signatures rather than silently skipping SSL."""
    import types

    import numpy as np

    # Create 4 identical-BPM songs: 3 cluster at SSL=+1, 1 outlier at SSL=-5.
    charts = []
    for idx, val in enumerate([1.0, 1.0, 1.0, -5.0]):
        audio_p = tmp_path / f"song_{idx}.ogg"
        audio_p.write_bytes(b"")
        ssl_arr = np.full((128, 16), val, dtype=np.float16)
        np.save(tmp_path / f"song_{idx}.muq.npy", ssl_arr)
        ch = types.SimpleNamespace(
            song_key=f"pack/song_{idx}",
            beat_audio=np.empty(0, dtype=np.float16),
            _beat_audio_loader=lambda: np.zeros((1, 48, 16), dtype=np.float16),
            _ssl_signature_audio_key=str(audio_p),
            _ssl_signature_suffix=".muq.npy",
            transient_features=None,
            stream=np.array([[10.0, 120.0]], dtype=np.float32),
            n_beats=1,
            bpm=120.0,
        )
        charts.append(ch)

    weights = prefetch.compute_acoustic_balanced_chart_weights(charts, power=0.5)
    # Without SSL signatures all 4 songs have identical BPM=120 and weights=[1,1,1,1].
    # With SSL signatures, outlier song 3 gets strictly higher weight than cluster songs 0..2.
    assert float(weights[3]) > float(weights[0]) * 1.15


def test_prefetch_edge_cases_and_weight_validation(tmp_path) -> None:
    import types

    import numpy as np
    import pytest

    from stepcovnet.stage1 import config as s1_config
    from stepcovnet.stage1 import constants

    # is_lazy_chart without loader attribute
    assert prefetch.is_lazy_chart(types.SimpleNamespace()) is False  # type: ignore[arg-type]

    # compute_density_subdiv_chart_weights errors & positive 24th/density hits
    with pytest.raises(ValueError, match="non-empty"):
        prefetch.compute_density_subdiv_chart_weights([])
    with pytest.raises(ValueError, match="positive"):
        prefetch.compute_density_subdiv_chart_weights(
            [types.SimpleNamespace()],
            density_mult=0.0,  # type: ignore[list-item]
        )

    slots_24th = np.zeros((4, 48), dtype=np.float32)
    slots_24th[0, constants.INDICES_24TH[0]] = 1.0
    slots_24th[1, 0] = 1.0
    ch_24 = types.SimpleNamespace(n_beats=4, slots=slots_24th)
    w = prefetch.compute_density_subdiv_chart_weights([ch_24])  # type: ignore[list-item]
    assert float(w[0]) == 4.0

    # Opt-in 32nd-rich and high-density (>= 2.8 spb) climax multipliers + bad mults.
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive finite"):
            prefetch.compute_density_subdiv_chart_weights(
                [ch_24],  # type: ignore[list-item]
                subdiv_32nd_mult=bad,
            )
        with pytest.raises(ValueError, match="positive finite"):
            prefetch.compute_density_subdiv_chart_weights(
                [ch_24],  # type: ignore[list-item]
                high_density_mult=bad,
            )
    for bad_fin in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must be finite"):
            s1_config.ItgptRunConfig(subdiv_32nd_chart_mult=bad_fin)
        with pytest.raises(ValueError, match="must be finite"):
            s1_config.ItgptRunConfig(high_density_chart_mult=bad_fin)
    with pytest.raises(ValueError, match="subdiv_32nd_chart_mult"):
        s1_config.ItgptRunConfig(subdiv_32nd_chart_mult=0.0)
    with pytest.raises(ValueError, match="high_density_chart_mult"):
        s1_config.ItgptRunConfig(high_density_chart_mult=-1.0)
    slots_32nd_hi = np.zeros((4, 48), dtype=np.float32)
    # 12 steps across 4 beats => 3.0 spb (>= 2.8), includes 32nd slot.
    slots_32nd_hi[:, (0, 12, 24)] = 1.0
    slots_32nd_hi[0, constants.INDICES_32ND[0]] = 1.0
    ch_32_hi = types.SimpleNamespace(n_beats=4, slots=slots_32nd_hi)
    w_opt = prefetch.compute_density_subdiv_chart_weights(
        [ch_32_hi],  # type: ignore[list-item]
        subdiv_32nd_mult=1.75,
        high_density_mult=1.5,
    )
    assert np.isclose(float(w_opt[0]), 1.75 * 1.5)
    # Plain chart with no 32nds and density < 2.8 leaves opt-in weights at 1.0.
    w_plain = prefetch.compute_density_subdiv_chart_weights(
        [ch_24],  # type: ignore[list-item]
        subdiv_32nd_mult=1.75,
        high_density_mult=1.5,
    )
    assert float(w_plain[0]) == 4.0

    # compute_acoustic_balanced_chart_weights errors & eager/3D/missing/bad-ssl/dup-song
    with pytest.raises(ValueError, match="non-empty"):
        prefetch.compute_acoustic_balanced_chart_weights([])

    audio_p = tmp_path / "s3d.ogg"
    audio_p.write_bytes(b"")
    np.save(tmp_path / "s3d.muq.npy", np.ones((8, 2, 4), dtype=np.float16))
    bad_p = tmp_path / "bad.ogg"
    bad_p.write_bytes(b"")
    (tmp_path / "bad.muq.npy").write_bytes(b"corrupt")

    ch_eager = types.SimpleNamespace(
        song_key="p/eager",
        beat_audio=np.ones((2, 4, 4), dtype=np.float32),
        transient_features=np.ones((2, 4, 2), dtype=np.float32),
        stream=np.array([[0.0, 120.0], [1.0, 120.0]], dtype=np.float32),
        n_beats=2,
        bpm=120.0,
    )
    ch_eager_dup = types.SimpleNamespace(**ch_eager.__dict__)
    ch_lazy_nosig = types.SimpleNamespace(
        song_key="p/nosig",
        beat_audio=np.empty(0, dtype=np.float16),
        _beat_audio_loader=lambda: np.zeros((1, 4, 4), dtype=np.float16),
        transient_features=None,
        stream=None,
        n_beats=1,
        bpm=130.0,
    )
    ch_lazy_3d = types.SimpleNamespace(
        song_key="p/3d",
        beat_audio=np.empty(0, dtype=np.float16),
        _beat_audio_loader=lambda: np.zeros((1, 4, 4), dtype=np.float16),
        _ssl_signature_audio_key=str(audio_p),
        _ssl_signature_suffix=".muq.npy",
        transient_features=None,
        stream=np.array([[0.0, 120.0]], dtype=np.float32),
        n_beats=1,
        bpm=120.0,
    )
    ch_lazy_bad = types.SimpleNamespace(
        song_key="p/bad",
        beat_audio=np.empty(0, dtype=np.float16),
        _beat_audio_loader=lambda: np.zeros((1, 4, 4), dtype=np.float16),
        _ssl_signature_audio_key=str(bad_p),
        _ssl_signature_suffix=".muq.npy",
        transient_features=None,
        stream=np.array([[0.0, 120.0]], dtype=np.float32),
        n_beats=1,
        bpm=120.0,
    )
    aw = prefetch.compute_acoustic_balanced_chart_weights(
        [ch_eager, ch_eager_dup, ch_lazy_nosig, ch_lazy_3d, ch_lazy_bad]  # type: ignore[list-item]
    )
    assert aw.shape == (5,)
    assert float(aw[0]) == float(aw[1])

    # Empty beat_audio eager chart & 0-row / 1D lazy SSL cover 182->215, 195->215, 211->215
    empty_ssl_p = tmp_path / "empty_ssl.ogg"
    empty_ssl_p.write_bytes(b"")
    np.save(tmp_path / "empty_ssl.muq.npy", np.empty((0, 4), dtype=np.float16))
    oned_ssl_p = tmp_path / "oned_ssl.ogg"
    oned_ssl_p.write_bytes(b"")
    np.save(tmp_path / "oned_ssl.muq.npy", np.ones((4,), dtype=np.float16))
    ch_empty_eager = types.SimpleNamespace(
        song_key="p/ee",
        beat_audio=np.empty((0, 4), dtype=np.float32),
        transient_features=None,
        stream=None,
        n_beats=1,
        bpm=120.0,
    )
    ch_lazy_empty = types.SimpleNamespace(
        song_key="p/le",
        beat_audio=np.empty(0, dtype=np.float16),
        _beat_audio_loader=lambda: np.zeros((1, 4, 4), dtype=np.float16),
        _ssl_signature_audio_key=str(empty_ssl_p),
        _ssl_signature_suffix=".muq.npy",
        transient_features=None,
        stream=None,
        n_beats=1,
        bpm=120.0,
    )
    ch_lazy_1d = types.SimpleNamespace(
        song_key="p/l1d",
        beat_audio=np.empty(0, dtype=np.float16),
        _beat_audio_loader=lambda: np.zeros((1, 4, 4), dtype=np.float16),
        _ssl_signature_audio_key=str(oned_ssl_p),
        _ssl_signature_suffix=".muq.npy",
        transient_features=None,
        stream=None,
        n_beats=1,
        bpm=120.0,
    )
    aw2 = prefetch.compute_acoustic_balanced_chart_weights(
        [ch_empty_eager, ch_lazy_empty, ch_lazy_1d]  # type: ignore[list-item]
    )
    assert aw2.shape == (3,)
    # Non-mmap load_mert_features covers mm_obj is None branches (197->202, 204->209)
    from unittest import mock

    with mock.patch.object(
        prefetch.ddcl_features,
        "load_mert_features",
        return_value=np.ones((4, 4), dtype=np.float32),
        autospec=True,
    ):
        aw3 = prefetch.compute_acoustic_balanced_chart_weights([ch_lazy_3d])  # type: ignore[list-item]
        assert aw3.shape == (1,)
    # 4D non-empty lazy SSL stays ndim==4 after mean check, hitting 211->215
    with mock.patch.object(
        prefetch.ddcl_features,
        "load_mert_features",
        return_value=np.ones((2, 2, 2, 2), dtype=np.float32),
        autospec=True,
    ):
        aw4 = prefetch.compute_acoustic_balanced_chart_weights([ch_lazy_3d])  # type: ignore[list-item]
        assert aw4.shape == (1,)


def test_compute_acoustic_balanced_chart_weights_lazy_transient_strided_mmap() -> None:
    import pathlib
    import tempfile
    from unittest import mock

    import numpy as np

    from stepcovnet.slot48 import dataset_cache

    with tempfile.TemporaryDirectory() as tmpdir:
        root = pathlib.Path(tmpdir)
        tr1 = root / "s1.tr48.npy"
        tr2 = root / "s1.stems36.npy"
        empty_tr = root / "s1.empty.npy"
        bad_tr = root / "s1.bad.npy"
        np.save(tr1, np.ones((128, 48, 4), dtype=np.float16))
        np.save(tr2, np.full((128, 48, 2), 2.0, dtype=np.float16))
        np.save(empty_tr, np.empty((0, 48, 4), dtype=np.float16))
        bad_tr.write_bytes(b"corrupt")

        cache = dataset_cache.LazyMertBeatCache(max_songs=2)
        calls = 0

        def _make_chart(paths: tuple[pathlib.Path, ...], *, with_meta: bool = True):
            def _boom() -> np.ndarray:
                nonlocal calls
                calls += 1
                raise AssertionError("_transient_loader must not be invoked")

            if with_meta:
                _boom._lazy_cache = cache  # type: ignore[attr-defined]
                _boom._lazy_song_key = "s1"  # type: ignore[attr-defined]
                _boom._lazy_source_paths = paths  # type: ignore[attr-defined]
            return dataset_cache.DdclChart(
                song_key=f"pack/{len(paths)}",
                difficulty="hard",
                meter=8,
                beat_audio=np.ones((4, 4, 4), dtype=np.float16),
                stream=np.full((4, 2), 120.0, dtype=np.float32),
                slots=np.zeros((4, 48), dtype=np.float32),
                memlen=0,
                transient_features=np.empty((0, 0, 0), dtype=np.float16),
                _transient_loader=_boom,
            )

        c_single = _make_chart((tr1,))
        c_multi = _make_chart((tr1, tr2))
        c_nometa = _make_chart((), with_meta=False)
        c_empty = _make_chart((empty_tr,))
        c_bad = _make_chart((bad_tr,))

        assert prefetch._sample_lazy_transient_features(c_single).shape == (64, 48, 4)  # type: ignore[union-attr]
        assert prefetch._sample_lazy_transient_features(c_multi).shape == (64, 48, 6)  # type: ignore[union-attr]
        assert prefetch._sample_lazy_transient_features(c_nometa) is None
        assert prefetch._sample_lazy_transient_features(c_empty) is None
        assert prefetch._sample_lazy_transient_features(c_bad) is None
        with mock.patch.object(
            prefetch.np,
            "load",
            return_value=np.ones((4, 48, 4), dtype=np.float16),
            autospec=True,
        ):
            assert prefetch._sample_lazy_transient_features(c_single).shape == (
                4,
                48,
                4,
            )  # type: ignore[union-attr]

        weights = prefetch.compute_acoustic_balanced_chart_weights(
            [c_single, c_multi], power=0.5
        )
        assert weights.shape == (2,)
        assert calls == 0
