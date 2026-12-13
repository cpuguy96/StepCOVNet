from __future__ import annotations

from stepcovnet.stage1.inference import audio_cache


def test_phase1_cache_scope_reexport_and_suffix_defaults() -> None:
    assert audio_cache.get_active_phase1_audio_cache() is None
    with audio_cache.song_phase1_cache_scope():
        assert audio_cache.get_active_phase1_audio_cache() is not None
    assert audio_cache.resolve_member_mert_suffix(object(), ".mert.npy") == ".mert.npy"
