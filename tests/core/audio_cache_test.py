from __future__ import annotations

from stepcovnet.core import audio_cache


def test_song_phase1_cache_scope_isolates_and_resets() -> None:
    assert audio_cache.get_active_phase1_audio_cache() is None
    with audio_cache.song_phase1_cache_scope():
        active = audio_cache.get_active_phase1_audio_cache()
        assert active is not None
        assert "beat_this_act" in active
        active["rms_env"]["song.ogg"] = [1.0]
        assert audio_cache.get_active_phase1_audio_cache() is active
    assert audio_cache.get_active_phase1_audio_cache() is None
