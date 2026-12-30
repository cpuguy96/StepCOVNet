from __future__ import annotations

import io
import pathlib
import subprocess
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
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


def test_load_mono_audio_cached_missing_and_stat_error(tmp_path: pathlib.Path) -> None:
    def _loader(_p: object, *, sr: int, mono: bool) -> tuple[np.ndarray, int]:
        del mono
        return np.ones((2,), dtype=np.float32), sr

    missing = tmp_path / "does_not_exist.wav"
    arr, sr = perf.load_mono_audio_cached(missing, sr=8000, load_fn=_loader)
    assert sr == 8000 and arr.shape == (2,)

    existing = tmp_path / "stat_fail.wav"
    existing.write_bytes(b"0")
    with (
        mock.patch.object(pathlib.Path, "is_file", return_value=True, autospec=True),
        mock.patch.object(
            pathlib.Path, "stat", side_effect=OSError("stat boom"), autospec=True
        ),
    ):
        arr2, sr2 = perf.load_mono_audio_cached(existing, sr=8000, load_fn=_loader)
    assert sr2 == 8000 and arr2.shape == (2,)


def test_format_amp_name_and_query_cuda_utilization_edge_cases() -> None:
    assert perf.format_amp_name(torch.float16) == "fp16"
    assert perf.format_amp_name(None) == "fp32"
    assert perf.format_amp_name(torch.bfloat16) == "bf16"

    cuda_no_idx = torch.device("cuda")
    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            subprocess, "run", side_effect=OSError("no nvidia-smi"), autospec=True
        ),
    ):
        assert perf.query_cuda_utilization(cuda_no_idx) == (None, None)

    for rc, stdout in (
        (1, "50, 20\n"),
        (0, "\n\n"),
        (0, "only_one_col\n"),
        (0, "bad, num\n"),
    ):
        proc = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=rc, stdout=stdout, stderr=""
        )
        with mock.patch.object(subprocess, "run", return_value=proc, autospec=True):
            assert perf.query_cuda_utilization(torch.device("cuda", 0)) == (None, None)


def test_gpu_util_sampler_early_stop_and_interval_stop() -> None:
    cuda_dev = torch.device("cuda", 0)
    # Exit immediately while waiting on initial_delay_s.
    with (
        mock.patch.object(
            runtime, "query_cuda_utilization", return_value=(50.0, 25.0), autospec=True
        ),
        perf.GpuUtilSampler(
            cuda_dev, enabled=True, initial_delay_s=5.0, interval_s=5.0, max_samples=2
        ) as sampler,
    ):
        pass
    assert sampler.peak_gpu_util_pct is None

    # First sample succeeds, second wait stops early on __exit__.
    with (
        mock.patch.object(
            runtime, "query_cuda_utilization", return_value=(55.0, 30.0), autospec=True
        ),
        perf.GpuUtilSampler(
            cuda_dev, enabled=True, initial_delay_s=0.0, interval_s=5.0, max_samples=3
        ) as sampler2,
    ):
        import time

        deadline = time.monotonic() + 1.0
        while sampler2.peak_gpu_util_pct is None and time.monotonic() < deadline:
            time.sleep(0.005)
    assert sampler2.peak_gpu_util_pct == 55.0
    assert sampler2.peak_mem_util_pct == 30.0


def test_query_host_ram_and_cuda_vram_pressure() -> None:
    status_text = "VmRSS:\nVmRSS: 1024 kB\nRssAnon:\nRssAnon: 512 kB\nRssShmem:\nRssShmem: 256 kB\n"
    meminfo_text = "Other: 1\nMemTotal: 1048576 kB\n"

    def _fake_open(self_path: pathlib.Path, *_a: object, **_kw: object) -> io.StringIO:
        if self_path.name == "status":
            return io.StringIO(status_text)
        return io.StringIO(meminfo_text)

    with mock.patch.object(pathlib.Path, "open", side_effect=_fake_open, autospec=True):
        res = perf.query_host_ram_pressure()
    assert res is not None
    assert res[0] == (512 + 256) / float(1024**2)
    assert res[1] == 1.0

    # Short MemTotal line -> None.
    with mock.patch.object(
        pathlib.Path,
        "open",
        side_effect=lambda self_p, *_a, **_kw: io.StringIO(
            status_text if self_p.name == "status" else "MemTotal:\n"
        ),
        autospec=True,
    ):
        assert perf.query_host_ram_pressure() is None

    # Missing MemTotal -> None.
    with mock.patch.object(
        pathlib.Path,
        "open",
        side_effect=lambda self_p, *_a, **_kw: io.StringIO(
            status_text if self_p.name == "status" else "Other: 1\n"
        ),
        autospec=True,
    ):
        assert perf.query_host_ram_pressure() is None

    # OSError -> None.
    with mock.patch.object(
        pathlib.Path, "open", side_effect=OSError("no proc"), autospec=True
    ):
        assert perf.query_host_ram_pressure() is None

    # VRAM pressure: CPU -> None; zero total_memory -> None.
    assert perf.query_cuda_vram_pressure(torch.device("cpu")) is None
    cuda_dev = torch.device("cuda", 0)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(total_memory=0),
            autospec=True,
        ),
    ):
        assert perf.query_cuda_vram_pressure(cuda_dev) is None

    # Positive + exception paths (works with CUDA_VISIBLE_DEVICES="").
    gib = 1024**3
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(total_memory=8 * gib),
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda, "max_memory_reserved", return_value=7 * gib, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "memory_reserved", return_value=6 * gib, autospec=True
        ),
    ):
        assert perf.query_cuda_vram_pressure(cuda_dev) == (7.0, 8.0)
        warns = perf.collect_epoch_perf_warnings(
            epoch_num=2,
            device=cuda_dev,
            data_s=0.1,
            gpu_s=1.0,
            val_s=0.1,
            steps_per_epoch=10,
            amp_dtype=torch.bfloat16,
            compiled=True,
            vram_spillover_ratio=0.80,
            warned_flags=set(),
        )
        assert any("CUDA peak reserved VRAM" in w for w in warns)

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            side_effect=RuntimeError("no cuda"),
            autospec=True,
        ),
    ):
        assert perf.query_cuda_vram_pressure(cuda_dev) is None


def test_collect_epoch_perf_warnings_host_ram_and_cuda_spike() -> None:
    cuda_dev = torch.device("cuda", 0)
    seen: set[str] = {"host_ram_oom_risk"}
    # host_ram_oom_risk already seen -> skipped.
    msgs_skip = perf.collect_epoch_perf_warnings(
        epoch_num=3,
        device=cuda_dev,
        data_s=0.1,
        gpu_s=100.0,
        val_s=1.0,
        steps_per_epoch=100,
        amp_dtype=torch.bfloat16,
        compiled=True,
        warned_flags=seen,
        prior_min_steady_gpu_s=20.0,
        peak_vram_gib=1.0,
        total_vram_gib=8.0,
    )
    assert any("CUDA GPU time spiked" in m for m in msgs_skip)
    assert not any("host RSS" in m for m in msgs_skip)

    # host_ram_oom_risk triggered via explicit args.
    msgs_ram = perf.collect_epoch_perf_warnings(
        epoch_num=2,
        device=torch.device("cpu"),
        data_s=0.1,
        gpu_s=1.0,
        val_s=0.1,
        steps_per_epoch=10,
        amp_dtype=None,
        compiled=False,
        host_rss_gib=15.0,
        host_total_ram_gib=16.0,
        warned_flags=set(),
    )
    assert any("OOM SIGKILL risk" in m for m in msgs_ram)

    # query_host_ram_pressure returning None handled cleanly.
    with mock.patch.object(
        pathlib.Path, "open", side_effect=OSError("no proc"), autospec=True
    ):
        msgs_none = perf.collect_epoch_perf_warnings(
            epoch_num=2,
            device=torch.device("cpu"),
            data_s=0.1,
            gpu_s=1.0,
            val_s=0.1,
            steps_per_epoch=10,
            amp_dtype=None,
            compiled=False,
            warned_flags=set(),
        )
    assert msgs_none == []


def test_load_mono_audio_cached_falls_back_to_ffmpeg_on_m4a_without_warnings(
    tmp_path: pathlib.Path,
) -> None:
    """Unmocked ``librosa.load`` delegates through ``audio_io.load_audio`` cleanly."""
    import warnings

    import librosa
    import pytest

    from stepcovnet.core import audio_io

    perf.AUDIO_LOAD_CACHE.clear()
    try:
        m4a = tmp_path / "voice.m4a"
        m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A ")
        expected = np.array([0.25, -0.5, 0.75], dtype=np.float32)

        with (
            warnings.catch_warnings(record=True) as caught,
            mock.patch.object(
                audio_io,
                "decode_audio_ffmpeg",
                return_value=(expected, 22050),
                autospec=True,
            ) as m_ffmpeg,
        ):
            warnings.simplefilter("always")
            y1, sr1 = perf.load_mono_audio_cached(m4a, sr=22050, load_fn=librosa.load)
            y2, sr2 = perf.load_mono_audio_cached(m4a, sr=22050, load_fn=librosa.load)

        assert caught == []
        assert sr1 == 22050 and sr2 == 22050
        np.testing.assert_allclose(y1, expected)
        np.testing.assert_allclose(y2, expected)
        m_ffmpeg.assert_called_once_with(
            str(m4a), sr=22050, mono=True, offset=0.0, duration=None
        )

        # Custom non-librosa load_fn exceptions still propagate directly.
        def _broken_loader(
            _p: object, *, sr: int, mono: bool
        ) -> tuple[np.ndarray, int]:
            del sr, mono
            raise RuntimeError("custom loader boom")

        with pytest.raises(RuntimeError, match="custom loader boom"):
            perf.load_mono_audio_cached(m4a, sr=16000, load_fn=_broken_loader)
    finally:
        perf.AUDIO_LOAD_CACHE.clear()
