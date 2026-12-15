from __future__ import annotations

import types

import numpy as np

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
    assert not audio_cache.single_needs_stems48_transient(m84)
    assert not audio_cache.single_needs_spectral48_44k_transient(m_off)

    ens = types.SimpleNamespace(models=(m56, m84))
    assert audio_cache.needs_spectral48_transient(ens)
    assert audio_cache.needs_stems48_transient(ens)
    assert audio_cache.needs_spectral48_44k_transient(ens)
    assert audio_cache.needs_stems48_44k_transient(ens)

    t32 = np.zeros((4, 48, 32), dtype=np.float32)
    t56 = np.zeros((4, 48, 56), dtype=np.float32)
    t48 = np.zeros((4, 48, 48), dtype=np.float32)
    t84 = np.zeros((4, 48, 84), dtype=np.float32)
    assert (
        ensemble.resolve_member_transient(
            m32,
            beat_transient=t32,
            beat_transient_56=t56,
            beat_transient_48=t48,
            beat_transient_84=t84,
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
        )
        is t84
    )
    assert (
        ensemble.resolve_member_transient(
            m_off,
            beat_transient=t32,
            beat_transient_56=t56,
            beat_transient_48=t48,
            beat_transient_84=t84,
        )
        is None
    )
