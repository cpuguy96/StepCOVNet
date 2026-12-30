from __future__ import annotations

import contextlib
import importlib
import pathlib
from collections.abc import Iterator
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import config, constants, trainers_setup
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_pooled_q8,
    sequence_batch,
)
from stepcovnet.stage2.datasets import chart as chart_mod


def _make_chart(
    n_steps: int,
    *,
    song_key: str = "s0",
    pooled: object | None = None,
    radius: int = 1,
) -> chart_mod.SelectionChart:
    codes = np.zeros((n_steps,), dtype=np.int64)
    times = np.linspace(0.5, 0.5 + 0.25 * max(0, n_steps - 1), n_steps)
    beats = np.linspace(1.0, 1.0 + 0.5 * max(0, n_steps - 1), n_steps)
    ch = chart_mod.SelectionChart(
        song_key=song_key,
        difficulty="Challenge",
        meter=10,
        bpm=120.0,
        density=4.0,
        times_sec=times.astype(np.float64),
        beats=beats.astype(np.float64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        arrow_codes=codes,
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="fake.npy",
        _song_audio_loader=lambda: np.zeros((200, 128), dtype=np.float16),
    )
    if pooled is not None:
        ch._ddcl_mert_pooled_cache = (radius, pooled)
    return ch


def _make_ds_cfg(
    *, context_len: int = 8, audio_radius: int = 1, dtype: str = "float16"
) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=audio_radius,
        context_len=context_len,
        audio_cache_dtype=dtype,
        use_mert_accent_input=False,
        use_sustain_to_next_input=False,
        use_motif_input=False,
    )


def _write_fp16_npy(path: pathlib.Path, arr: np.ndarray) -> None:
    np.save(path, arr.astype(np.float16), allow_pickle=False)


@contextlib.contextmanager
def _without_torch() -> Iterator[None]:
    aux_pooled_q8._get_torch.cache_clear()
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, package)

    try:
        with mock.patch.object(
            importlib, "import_module", side_effect=_fake_import, autospec=True
        ):
            yield
    finally:
        aux_pooled_q8._get_torch.cache_clear()


def test_lazy_torch_import_handles_missing_torch() -> None:
    aux_pooled_q8._get_torch.cache_clear()
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, package)

    try:
        with mock.patch.object(
            importlib, "import_module", side_effect=_fake_import, autospec=True
        ):
            assert aux_pooled_q8._get_torch() is None
    finally:
        aux_pooled_q8._get_torch.cache_clear()
    assert aux_pooled_q8._get_torch() is torch


def test_quant_block_size_and_sidecar_paths() -> None:
    assert aux_pooled_q8.quant_block_size(1024, 64) == 64
    assert aux_pooled_q8.quant_block_size(100, 64) == 100
    assert aux_pooled_q8.quant_block_size(100, 0) == 100
    assert aux_pooled_q8.quant_block_size(0, 64) == 1

    q1, s1 = aux_pooled_q8.quantized_sidecar_paths(pathlib.Path("/tmp/abc.pooled.npy"))
    assert q1.name == "abc.pooled_q8.npy"
    assert s1.name == "abc.pooled_q8_scale.npy"

    q2, s2 = aux_pooled_q8.quantized_sidecar_paths(pathlib.Path("/tmp/other.npy"))
    assert q2.name == "other.pooled_q8.npy"
    assert s2.name == "other.pooled_q8_scale.npy"


def test_should_quantize_pooled_mmap_env_and_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gib = 1024**3
    monkeypatch.delenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, raising=False)
    # Below 8 GiB -> False
    assert (
        aux_pooled_q8.should_quantize_pooled_mmap(
            pooled_nbytes=2 * gib, avail_bytes=4 * gib
        )
        is False
    )
    # Unknown RAM -> False
    assert (
        aux_pooled_q8.should_quantize_pooled_mmap(
            pooled_nbytes=26 * gib, avail_bytes=None
        )
        is False
    )
    # Colab TPU V5E1: 26.58 GiB > 0.45 * 36.8 GiB (16.56 GiB) -> True
    assert (
        aux_pooled_q8.should_quantize_pooled_mmap(
            pooled_nbytes=int(26.58 * gib), avail_bytes=int(36.8 * gib), is_tpu=True
        )
        is True
    )
    # High-RAM L4/A100: 20 GiB <= 0.45 * 50 GiB (22.5 GiB) -> False
    assert (
        aux_pooled_q8.should_quantize_pooled_mmap(
            pooled_nbytes=20 * gib, avail_bytes=50 * gib
        )
        is False
    )
    # Empty env falls through to auto
    monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, "   ")
    assert (
        aux_pooled_q8.should_quantize_pooled_mmap(
            pooled_nbytes=2 * gib, avail_bytes=4 * gib
        )
        is False
    )
    # Explicit "auto"
    monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, "auto")
    assert (
        aux_pooled_q8.should_quantize_pooled_mmap(
            pooled_nbytes=10 * gib, avail_bytes=16 * gib
        )
        is True
    )
    # Force on / off
    for val in ("q8", "int8", "1", "true"):
        monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, val)
        assert (
            aux_pooled_q8.should_quantize_pooled_mmap(
                pooled_nbytes=1024, avail_bytes=100 * gib
            )
            is True
        )
        assert (
            aux_pooled_q8.should_quantize_pooled_mmap(
                pooled_nbytes=0, avail_bytes=100 * gib
            )
            is False
        )
    for val in ("off", "none", "0", "false", "fp16"):
        monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, val)
        assert (
            aux_pooled_q8.should_quantize_pooled_mmap(
                pooled_nbytes=30 * gib, avail_bytes=8 * gib
            )
            is False
        )
    # Unrecognized warns and falls back to auto
    monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, "bogus")
    with pytest.warns(UserWarning, match="Ignoring unrecognized"):
        assert (
            aux_pooled_q8.should_quantize_pooled_mmap(
                pooled_nbytes=10 * gib, avail_bytes=16 * gib
            )
            is True
        )


def test_quantize_dequantize_torch_and_numpy_fallback() -> None:
    rng = np.random.default_rng(7)
    arr = rng.normal(0.0, 0.5, size=(12, 2, 128)).astype(np.float16)
    arr[0, 0, :64] = 0.0  # zero block edge case

    q_t, sc_t = aux_pooled_q8.quantize_chunk_blockwise(arr, 64)
    assert q_t.dtype == np.int8 and q_t.shape == (12, 2, 128)
    assert sc_t.dtype == np.float16 and sc_t.shape == (12, 2, 2)
    assert np.all(q_t[0, 0, :64] == 0)

    # Empty array paths
    q_e, sc_e = aux_pooled_q8.quantize_chunk_blockwise(
        np.empty((0, 2, 128), dtype=np.float16), 64
    )
    assert q_e.shape == (0, 2, 128) and sc_e.shape == (0, 2, 2)
    assert aux_pooled_q8.dequantize_q8_to_tensor(q_e, sc_e, 64).shape == (0, 2, 128)
    assert aux_pooled_q8.dequantize_q8_to_numpy(q_e, sc_e, 64).shape == (0, 2, 128)

    # PyTorch dequant paths (bf16 default + fp16 + fp32)
    tb = aux_pooled_q8.dequantize_q8_to_tensor(q_t, sc_t, 64)
    assert tb.dtype == torch.bfloat16
    tf32 = aux_pooled_q8.dequantize_q8_to_tensor(q_t, sc_t, 64, dtype=torch.float32)
    assert tf32.dtype == torch.float32
    np_out = aux_pooled_q8.dequantize_q8_to_numpy(q_t, sc_t, 64)
    assert np_out.dtype == np.float16

    a = arr.astype(np.float32).reshape(-1, 128)
    b = np_out.astype(np.float32).reshape(-1, 128)
    mask = np.linalg.norm(a, axis=-1) > 0
    cos = np.sum(a[mask] * b[mask], axis=-1) / (
        np.linalg.norm(a[mask], axis=-1) * np.linalg.norm(b[mask], axis=-1)
    )
    assert float(cos.mean()) > 0.99995

    # Non-contiguous and read-only inputs into _from_numpy_quiet
    nc = np.asfortranarray(q_t)
    assert aux_pooled_q8._from_numpy_quiet(torch, nc).shape == q_t.shape
    ro = q_t.copy()
    ro.setflags(write=False)
    assert aux_pooled_q8._from_numpy_quiet(torch, ro).shape == q_t.shape

    # Pure-NumPy fallback when torch is absent
    with _without_torch():
        q_np, sc_np = aux_pooled_q8.quantize_chunk_blockwise(arr, 64)
        np_fb = aux_pooled_q8.dequantize_q8_to_numpy(q_np, sc_np, 64)
    assert np_fb.dtype == np.float16
    assert np.allclose(q_np, q_t)
    assert np.allclose(np_fb.astype(np.float32), np_out.astype(np.float32), atol=1e-2)


def test_quantized_pooled_view_api_and_validation() -> None:
    q = np.ones((5, 2, 128), dtype=np.int8)
    sc = np.full((5, 2, 2), 0.5, dtype=np.float16)
    view = aux_pooled_q8.QuantizedPooledView(q, sc, 64)

    assert view.shape == (5, 2, 128)
    assert view.ndim == 3
    assert view.dtype == np.dtype(np.float16)
    assert view.itemsize == 2
    assert view.size == 5 * 2 * 128
    assert view.nbytes == q.nbytes + sc.nbytes
    assert view.flags.writeable is False
    assert view.flags.c_contiguous is False
    assert view.block_size == 64
    assert view.q_slice is q
    assert view.scale_slice is sc
    assert len(view) == 5
    view.setflags(write=False)

    # Scalar int, slice, fancy int array, bool mask, raw_pair, to_bfloat16_tensor
    assert view[2].shape == (2, 128) and view[2].dtype == np.float16
    assert view[1:4].shape == (3, 2, 128)
    idx = np.array([0, 3, 4], dtype=np.int64)
    assert view[idx].shape == (3, 2, 128)
    bmask = np.array([True, False, True, False, True])
    assert view[bmask].shape == (3, 2, 128)
    assert np.allclose(view[1:3], 0.5)
    rq, rsc = view.raw_pair(slice(1, 3))
    assert rq.shape == (2, 2, 128) and rsc.shape == (2, 2, 2)
    t_bf = view.to_bfloat16_tensor(idx)
    assert t_bf.dtype == torch.bfloat16 and tuple(t_bf.shape) == (3, 2, 128)

    # __array__ protocol (same dtype and cast)
    arr16 = np.asarray(view)
    assert arr16.dtype == np.float16 and arr16.shape == (5, 2, 128)
    arr32 = np.asarray(view, dtype=np.float32)
    assert arr32.dtype == np.float32

    # Validation errors
    with pytest.raises(ValueError, match="int8/float16"):
        aux_pooled_q8.QuantizedPooledView(q.astype(np.float16), sc, 64)
    with pytest.raises(ValueError, match="int8/float16"):
        aux_pooled_q8.QuantizedPooledView(q, sc.astype(np.float32), 64)
    with pytest.raises(ValueError, match="Invalid q/scale/block"):
        aux_pooled_q8.QuantizedPooledView(
            np.ones((5,), dtype=np.int8), np.ones((5,), dtype=np.float16), 1
        )
    with pytest.raises(ValueError, match="Invalid q/scale/block"):
        aux_pooled_q8.QuantizedPooledView(q, sc[:, :, :1], 64)
    with pytest.raises(ValueError, match="Invalid q/scale/block"):
        aux_pooled_q8.QuantizedPooledView(q, sc, 0)


def test_sequence_batch_and_prefetch_q8_vectorized_bf16() -> None:
    rng = np.random.default_rng(19)
    raw0 = rng.normal(0.0, 0.5, size=(12, 2, 128)).astype(np.float16)
    raw1 = rng.normal(0.0, 0.5, size=(5, 2, 128)).astype(np.float16)
    q0, s0 = aux_pooled_q8.quantize_chunk_blockwise(raw0, 64)
    q1, s1 = aux_pooled_q8.quantize_chunk_blockwise(raw1, 64)
    v0 = aux_pooled_q8.QuantizedPooledView(q0, s0, 64)
    v1 = aux_pooled_q8.QuantizedPooledView(q1, s1, 64)

    ch_q0 = _make_chart(12, song_key="q0", pooled=v0)
    ch_q1 = _make_chart(5, song_key="q1", pooled=v1)  # triggers out_len < ctx padding
    ch_fp_long = _make_chart(12, song_key="fpl", pooled=raw0.copy())
    ds_cfg = _make_ds_cfg(context_len=8)

    # All-q8 batch with defer_q8_audio=True (full + padded rows)
    b_q8 = sequence_batch.sample_sequence_batch(
        [ch_q0, ch_q1],
        ds_cfg,
        np.random.default_rng(0),
        batch_size=4,
        pool_step_mert=True,
        defer_q8_audio=True,
    )
    assert "step_audio_q8" in b_q8 and "step_audio" not in b_q8
    assert b_q8["step_audio_q8"].dtype == np.int8
    assert b_q8["step_audio_q8_scale"].dtype == np.float16

    # defer_q8_audio=False calls __getitem__ directly
    b_eager = sequence_batch.sample_sequence_batch(
        [ch_q0, ch_q1],
        ds_cfg,
        np.random.default_rng(0),
        batch_size=4,
        pool_step_mert=True,
        defer_q8_audio=False,
    )
    assert b_eager["step_audio"].dtype == np.float16

    # Mixed batch: q8 first, then fp16 (materializes previous rows)
    b_mix1 = sequence_batch.sample_sequence_batch(
        [ch_q0, ch_fp_long],
        ds_cfg,
        np.random.default_rng(0),
        batch_size=4,
        chart_weights=np.array([0.5, 0.5]),
        pool_step_mert=True,
        defer_q8_audio=True,
    )
    assert b_mix1["step_audio"].dtype == np.float16

    # Force q8 -> fp16 -> q8 ordering via deterministic choice sequence
    class _SeqRng(np.random.Generator):
        def __init__(self, picks: list[int]) -> None:
            super().__init__(np.random.PCG64(0))
            self._picks = picks

        def choice(
            self, a: object, size: object = None, *args: object, **kwargs: object
        ) -> object:  # type: ignore[override]
            _ = (a, args, kwargs)
            if size is None:
                return 0
            return np.asarray(self._picks[: int(size)], dtype=np.int64)  # type: ignore[arg-type]

        def integers(
            self, low: object, high: object = None, *args: object, **kwargs: object
        ) -> int:  # type: ignore[override]
            _ = (high, args, kwargs)
            return int(low)  # type: ignore[arg-type]

    # Case A: q8 (b=0), fp16 (b=1), q8 (b=2), fp16 (b=3)
    b_case_a = sequence_batch.sample_sequence_batch(
        [ch_q0, ch_fp_long],
        ds_cfg,
        _SeqRng([0, 1, 0, 1]),
        batch_size=4,
        pool_step_mert=True,
        defer_q8_audio=True,
    )
    assert b_case_a["step_audio"].shape == (4, 8, 2, 128)
    # Case B: fp16 (b=0), q8 (b=1)
    b_case_b = sequence_batch.sample_sequence_batch(
        [ch_fp_long, ch_q0],
        ds_cfg,
        _SeqRng([0, 1]),
        batch_size=2,
        pool_step_mert=True,
        defer_q8_audio=True,
    )
    assert b_case_b["step_audio"].shape == (2, 8, 2, 128)
    # Case C: q8 at b=0 only -> fp16 at b=0? Wait: b_idx==0 fp16->q8 covered above,
    # also cover q8 first when b_idx == 0 vs >0:
    b_case_c = sequence_batch.sample_sequence_batch(
        [ch_q0],
        ds_cfg,
        np.random.default_rng(1),
        batch_size=1,
        pool_step_mert=True,
        defer_q8_audio=True,
    )
    assert b_case_c["step_audio_q8"].shape == (1, 8, 2, 128)

    # iter_prefetched_batches with tpu_bf16_audio=True produces bfloat16 directly
    batches = list(
        trainers_setup.iter_prefetched_batches(
            [ch_q0, ch_q1],
            ds_cfg,
            np.random.default_rng(3),
            np.array([0.5, 0.5]),
            steps_per_epoch=2,
            is_ddcl=False,
            pool_step_mert=True,
            pin_memory=False,
            tpu_bf16_audio=True,
        )
    )
    assert len(batches) == 2
    for b in batches:
        assert "step_audio" in b and "step_audio_q8" not in b
        assert b["step_audio"].dtype == torch.bfloat16

    # Verify pin_memory=True branch on q8 tensor
    pin_calls = 0

    def _fake_pin(self: torch.Tensor) -> torch.Tensor:
        nonlocal pin_calls
        pin_calls += 1
        return self

    with mock.patch.object(torch.Tensor, "pin_memory", _fake_pin):
        pinned = list(
            trainers_setup.iter_prefetched_batches(
                [ch_q0],
                ds_cfg,
                np.random.default_rng(3),
                np.array([1.0]),
                steps_per_epoch=1,
                is_ddcl=False,
                pool_step_mert=True,
                pin_memory=True,
                tpu_bf16_audio=True,
            )
        )
        assert pinned[0]["step_audio"].dtype == torch.bfloat16
        assert pin_calls >= 1


def test_corrupt_step_audio_and_try_load_miss_branches(
    tmp_path: pathlib.Path,
) -> None:
    from stepcovnet.stage2.datasets import audio

    rng = np.random.default_rng(23)
    raw = rng.normal(0.0, 0.5, size=(4, 2, 64)).astype(np.float16)
    q, sc = aux_pooled_q8.quantize_chunk_blockwise(raw, 64)
    view = aux_pooled_q8.QuantizedPooledView(q, sc, 64)

    z = audio.corrupt_step_audio(view, constants.GROUNDING_ZEROS)  # type: ignore[arg-type]
    assert z.dtype == np.float16 and z.shape == (4, 2, 64) and not z.any()

    sh = audio.corrupt_step_audio(view, constants.GROUNDING_SHUFFLE, seed=7)  # type: ignore[arg-type]
    assert sh.dtype == np.float16 and sh.shape == (4, 2, 64)

    q1, sc1 = aux_pooled_q8.quantize_chunk_blockwise(raw[:1], 64)
    v1 = aux_pooled_q8.QuantizedPooledView(q1, sc1, 64)
    sh1 = audio.corrupt_step_audio(v1, constants.GROUNDING_SHUFFLE, seed=7)  # type: ignore[arg-type]
    assert sh1.dtype == np.float16 and sh1.shape == (1, 2, 64)
    np.testing.assert_array_equal(sh1, v1[:])

    # Cover aux_disk_cache try_load_cached_aux miss branches & register_active_mmap=False
    ch = _make_chart(4, song_key="miss_ch")
    ds_cfg = _make_ds_cfg(context_len=4)
    ds_core = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        context_len=4,
        use_mert_accent_input=True,
    )
    core_hit, pooled_hit = aux_disk_cache.try_load_cached_aux(
        tmp_path,
        "missing_key",
        [ch],
        ds_core,
        motif_k=1,
        need_pooled=True,
        register_active_mmap=False,
    )
    assert core_hit is False and pooled_hit is False

    # Cover register_active_mmap=False on fp16 mmap hit
    pooled_path = tmp_path / "noreg.pooled.npy"
    np.save(pooled_path, raw)
    saved_mmaps = dict(aux_disk_cache._ACTIVE_POOLED_MMAPS)
    try:
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        with mock.patch.object(
            aux_pooled_q8,
            "should_quantize_pooled_mmap",
            return_value=False,
            autospec=True,
        ):
            ok = aux_disk_cache._load_pooled_bundle(
                pooled_path,
                [ch],
                ds_cfg,
                force_mmap=True,
                allow_prewarm=False,
                register_active_mmap=False,
            )
        assert ok is True
        assert pooled_path.resolve() not in aux_disk_cache._ACTIVE_POOLED_MMAPS
    finally:
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS.update(saved_mmaps)


def test_r1_nonfinite_inf_nan_and_fp16_scale_overflow() -> None:
    arr = np.zeros((3, 2, 64), dtype=np.float32)
    # Block 0: ±inf + finite values
    arr[0, 0, 0] = 1.0
    arr[0, 0, 1] = 2.0
    arr[0, 0, 2] = np.inf
    arr[0, 0, 3] = -np.inf
    # Block 1: finite |x| > 8.32e6 causing float16 scale overflow (1e7 / 127 > 65504)
    arr[1, 0, 0] = 1e7
    arr[1, 0, 1] = 2.0
    # Block 2: NaN + finite values
    arr[2, 0, 0] = np.nan
    arr[2, 0, 1] = -3.0

    for use_torch in (True, False):
        if use_torch:
            q, sc = aux_pooled_q8.quantize_chunk_blockwise(arr, 64)
            deq = aux_pooled_q8.dequantize_q8_to_numpy(q, sc, 64)
        else:
            with _without_torch():
                q, sc = aux_pooled_q8.quantize_chunk_blockwise(arr, 64)
                deq = aux_pooled_q8.dequantize_q8_to_numpy(q, sc, 64)
        assert np.all(np.isfinite(sc)), f"non-finite scale (torch={use_torch}): {sc}"
        assert np.all(np.isfinite(deq)), f"non-finite deq (torch={use_torch})"
        # Overflow block zeroes scale and q cleanly
        assert float(sc[1, 0, 0]) == 0.0
        assert np.all(q[1, 0, :] == 0)
        # ±inf and NaN blocks preserve finite elements
        assert abs(float(deq[0, 0, 1]) - 2.0) < 0.05
        assert abs(float(deq[2, 0, 1]) - (-3.0)) < 0.05


def test_r2_fp16_max_dequant_clamps_without_overflow_warning() -> None:
    import warnings

    arr = np.full((1, 2, 64), 65504.0, dtype=np.float16)
    arr[0, 1, :] = -65504.0
    for use_torch in (True, False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            if use_torch:
                q, sc = aux_pooled_q8.quantize_chunk_blockwise(arr, 64)
                deq = aux_pooled_q8.dequantize_q8_to_numpy(q, sc, 64)
                t16 = aux_pooled_q8.dequantize_q8_to_tensor(
                    q, sc, 64, dtype=torch.float16
                )
                assert torch.all(torch.isfinite(t16))
                assert float(t16[0, 0, 0]) == 65504.0
                assert float(t16[0, 1, 0]) == -65504.0
            else:
                with _without_torch():
                    q, sc = aux_pooled_q8.quantize_chunk_blockwise(arr, 64)
                    deq = aux_pooled_q8.dequantize_q8_to_numpy(q, sc, 64)
        rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not rt_warns, (
            f"unexpected RuntimeWarning (torch={use_torch}): {rt_warns}"
        )
        assert deq.dtype == np.float16
        assert np.all(np.isfinite(deq))
        assert float(deq[0, 0, 0]) == 65504.0
        assert float(deq[0, 1, 0]) == -65504.0
