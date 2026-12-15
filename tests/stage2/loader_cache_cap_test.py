from __future__ import annotations

from stepcovnet.stage2.datasets import loader


def test_resolve_host_capped_audio_cache_size_caps_large_corpus_on_47gib_host() -> None:
    assert (
        loader.resolve_host_capped_audio_cache_size(
            192, n_charts=8182, split="train", host_total_gib=47.05
        )
        == 96
    )
    assert (
        loader.resolve_host_capped_audio_cache_size(
            192, n_charts=228, split="val", host_total_gib=47.05
        )
        == 48
    )


def test_resolve_host_capped_audio_cache_size_preserves_high_ram_and_small_corpora() -> (
    None
):
    assert (
        loader.resolve_host_capped_audio_cache_size(
            384, n_charts=8182, split="train", host_total_gib=83.5
        )
        == 384
    )
    assert (
        loader.resolve_host_capped_audio_cache_size(
            192, n_charts=1200, split="train", host_total_gib=47.05
        )
        == 192
    )
    assert (
        loader.resolve_host_capped_audio_cache_size(
            32, n_charts=8182, split="train", host_total_gib=47.05
        )
        == 32
    )
