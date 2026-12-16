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
