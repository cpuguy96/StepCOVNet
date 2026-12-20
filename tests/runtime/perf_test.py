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


def test_cuda_steady_gpu_skips_saturated_long_epoch_but_flags_real_slowdowns() -> None:
    """Saturated compiled AMP long epochs skip >60s noise; real slowdowns still warn."""
    cuda = torch.device("cuda")
    # 800-step L4 run at 168 ms/step, 87% GPU util, bf16, compiled -> healthy, no warning.
    warns_ok = perf.collect_epoch_perf_warnings(
        epoch_num=3,
        device=cuda,
        data_s=0.9,
        gpu_s=134.3,
        val_s=3.5,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=True,
        gpu_util_pct=87.0,
    )
    assert not any("CUDA steady-state GPU time" in w for w in warns_ok), warns_ok

    # Same 134s but starved GPU (util 45%) -> must warn.
    warns_starved = perf.collect_epoch_perf_warnings(
        epoch_num=3,
        device=cuda,
        data_s=0.9,
        gpu_s=134.3,
        val_s=3.5,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=True,
        gpu_util_pct=45.0,
    )
    assert any("CUDA steady-state GPU time" in w for w in warns_starved)

    # High per-step latency (>300 ms/step) even at 90% util -> must warn.
    warns_slow_step = perf.collect_epoch_perf_warnings(
        epoch_num=3,
        device=cuda,
        data_s=0.5,
        gpu_s=96.0,
        val_s=3.5,
        steps_per_epoch=100,
        amp_dtype=torch.bfloat16,
        compiled=True,
        gpu_util_pct=90.0,
    )
    assert any("CUDA steady-state GPU time" in w for w in warns_slow_step)

    # Uncompiled eager -> must warn.
    warns_eager = perf.collect_epoch_perf_warnings(
        epoch_num=3,
        device=cuda,
        data_s=0.9,
        gpu_s=134.3,
        val_s=3.5,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=False,
        gpu_util_pct=90.0,
    )
    assert any("CUDA steady-state GPU time" in w for w in warns_eager)

    # Once Ep 2 confirms saturated CUDA, Ep 4 (where gpu_util_pct is not re-sampled)
    # must stay quiet via warned_flags instead of firing a delayed false positive.
    shared_flags: set[str] = set()
    ep2_warns = perf.collect_epoch_perf_warnings(
        epoch_num=2,
        device=cuda,
        data_s=0.7,
        gpu_s=124.7,
        val_s=3.5,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=True,
        gpu_util_pct=100.0,
        warned_flags=shared_flags,
    )
    assert ep2_warns == []
    ep4_warns = perf.collect_epoch_perf_warnings(
        epoch_num=4,
        device=cuda,
        data_s=0.6,
        gpu_s=122.7,
        val_s=3.5,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=True,
        gpu_util_pct=None,
        warned_flags=shared_flags,
        prior_min_steady_gpu_s=122.3,
    )
    assert ep4_warns == []


def test_tpu_steady_gpu_skips_saturated_long_epoch_but_flags_real_remat() -> None:
    """Compiled bf16 800-step TPU <=300ms/step skips noise; real remat cliffs warn."""
    from unittest import mock

    tpu_dev = mock.create_autospec(torch.device, instance=True)
    tpu_dev.type = "tpu"
    # 800-step compiled bf16 TPU at 182s (227.5ms/step <= 300ms) -> no false alarm.
    warns_ok = perf.collect_epoch_perf_warnings(
        epoch_num=2,
        device=tpu_dev,
        data_s=0.4,
        gpu_s=182.0,
        val_s=12.0,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=True,
    )
    assert not any("TPU steady-state" in w for w in warns_ok), warns_ok

    # Real HBM remat cliff: 118.7s for 180 steps (659.4ms/step > 300ms) -> warns!
    warns_remat = perf.collect_epoch_perf_warnings(
        epoch_num=2,
        device=tpu_dev,
        data_s=0.3,
        gpu_s=118.7,
        val_s=6.0,
        steps_per_epoch=180,
        amp_dtype=torch.bfloat16,
        compiled=True,
    )
    assert any(
        "TPU steady-state step time" in w and "659.4ms/step" in w for w in warns_remat
    ), warns_remat

    # Uncompiled TPU above 110s still warns even when ms/step <= 300ms.
    warns_eager = perf.collect_epoch_perf_warnings(
        epoch_num=2,
        device=tpu_dev,
        data_s=0.3,
        gpu_s=182.0,
        val_s=12.0,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=False,
    )
    assert any("TPU steady-state step time" in w for w in warns_eager), warns_eager

    # Multi-epoch sequence: healthy Ep 2 must NOT mark "tpu_remat" seen,
    # so a degraded Ep 3 (>300ms/step) still emits a warning.
    tpu_flags: set[str] = set()
    ep2_tpu = perf.collect_epoch_perf_warnings(
        epoch_num=2,
        device=tpu_dev,
        data_s=0.3,
        gpu_s=182.0,
        val_s=12.0,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=True,
        warned_flags=tpu_flags,
    )
    assert ep2_tpu == []
    assert "tpu_remat" not in tpu_flags
    ep3_tpu = perf.collect_epoch_perf_warnings(
        epoch_num=3,
        device=tpu_dev,
        data_s=0.3,
        gpu_s=280.0,
        val_s=12.0,
        steps_per_epoch=800,
        amp_dtype=torch.bfloat16,
        compiled=True,
        warned_flags=tpu_flags,
    )
    assert any("350.0ms/step" in w for w in ep3_tpu), ep3_tpu
    assert "tpu_remat" in tpu_flags
