from __future__ import annotations

import pathlib

import numpy as np
import torch

from stepcovnet.runtime import perf


def test_public_all_exports_only() -> None:
    """``perf.__all__`` contains only public symbols."""
    assert perf.__all__
    assert all(not s.startswith("_") for s in perf.__all__)
    for sym in perf.__all__:
        assert hasattr(perf, sym), sym


def test_perf_formatting_warnings_and_audio_cache(tmp_path: pathlib.Path) -> None:
    """Verify telemetry formatters, ``[PERF WARNING]`` checks, and LRU cache."""
    cpu = torch.device("cpu")
    meta = perf.format_perf_meta_line(
        stage="itgpt",
        device=cpu,
        amp_dtype=torch.bfloat16,
        compiled=False,
        batch_size=8,
        steps_per_epoch=20,
        n_params=100,
    )
    assert "[perf-meta]" in meta and "amp=bf16" in meta

    steady = perf.format_steady_perf_line(
        epoch_num=2, gpu_s=2.0, steps_per_epoch=20, batch_size=8
    )
    assert "[perf-steady]" in steady

    warns = perf.collect_epoch_perf_warnings(
        epoch_num=2,
        device=cpu,
        data_s=5.0,
        gpu_s=2.0,
        val_s=3.0,
        steps_per_epoch=10,
        amp_dtype=None,
        compiled=False,
    )
    assert any("CPU data stall" in w for w in warns)

    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"0")
    calls = 0

    def _loader(_p: object, *, sr: int, mono: bool) -> tuple[np.ndarray, int]:
        nonlocal calls
        del mono
        calls += 1
        return np.zeros((4,), dtype=np.float32), sr

    perf.load_mono_audio_cached(dummy, sr=16000, load_fn=_loader)
    perf.load_mono_audio_cached(dummy, sr=16000, load_fn=_loader)
    assert calls == 1


def test_load_mono_audio_cached_true_lru_eviction(tmp_path: pathlib.Path) -> None:
    """Cache hit promotes entry to MRU so the least-recently-used file is evicted."""
    perf.AUDIO_LOAD_CACHE.clear()
    loaded_names: list[str] = []

    def _loader(p: object, *, sr: int, mono: bool) -> tuple[np.ndarray, int]:
        del mono
        loaded_names.append(pathlib.Path(str(p)).name)
        return np.zeros((4,), dtype=np.float32), sr

    files = [tmp_path / f"song_{i}.wav" for i in range(perf.MAX_AUDIO_LOAD_CACHE + 1)]
    for f in files:
        f.write_bytes(b"0")

    for f in files[:-1]:
        perf.load_mono_audio_cached(f, sr=16000, load_fn=_loader)
    # Touch song_0 so song_1 becomes the LRU entry.
    perf.load_mono_audio_cached(files[0], sr=16000, load_fn=_loader)
    # Insert one more file to trigger eviction of song_1 (not song_0).
    perf.load_mono_audio_cached(files[-1], sr=16000, load_fn=_loader)

    loaded_names.clear()
    perf.load_mono_audio_cached(files[0], sr=16000, load_fn=_loader)
    assert loaded_names == []
    perf.load_mono_audio_cached(files[1], sr=16000, load_fn=_loader)
    assert loaded_names == ["song_1.wav"]
