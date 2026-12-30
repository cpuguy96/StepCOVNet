from __future__ import annotations

import errno
import os
import pathlib
import threading
import types
from unittest import mock

import numpy as np
import pytest

from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import aux_pooled_io, aux_pooled_stream
from stepcovnet.stage2.datasets import chart as chart_mod

_GIB = 1024 * 1024 * 1024


def _make_chart(song_key: str, n_steps: int) -> chart_mod.SelectionChart:
    return chart_mod.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=140.0,
        density=2.0,
        times_sec=np.linspace(0.1, 0.9, max(n_steps, 1), dtype=np.float32)[:n_steps],
        beats=np.linspace(0.0, 4.0, max(n_steps, 1), dtype=np.float32)[:n_steps],
        arrow_codes=np.arange(n_steps, dtype=np.int64) % 4,
        delta_beat_prev=np.full(n_steps, 0.5, dtype=np.float32),
        delta_beat_next=np.full(n_steps, 0.5, dtype=np.float32),
        beat_phase=np.zeros(n_steps, dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def _make_ds_cfg(
    data_root: pathlib.Path, *, dtype: str = "float16"
) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path=str(data_root / "idx.json"),
        data_root=str(data_root),
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype=dtype,
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_motif_input=False,
        mirror_augment=False,
    )


def test_coalesce_runs_and_ranges() -> None:
    assert aux_pooled_io.coalesce_ranges([]) == []
    assert aux_pooled_io.coalesce_ranges([(10, 0), (5, -1)]) == []
    assert aux_pooled_io.coalesce_ranges(
        [(20, 10), (0, 10), (10, 12), (40, 5), (42, 1)]
    ) == [(0, 30), (40, 5)]

    runs = aux_pooled_io.coalesce_contiguous_runs(
        [
            (10, 2, 5, 1),
            (15, 7, 3, 2),
            (0, 10, 4, 0),
            (4, 20, 2, 3),  # breaks dst contiguity
            (50, 50, 0, 4),  # zero-row skipped
        ]
    )
    assert [(r.src_row_start, r.dst_row_start, r.row_count) for r in runs] == [
        (0, 10, 4),
        (4, 20, 2),
        (10, 2, 8),
    ]
    assert runs[2].charts == [(1, 0, 5), (2, 5, 3)]


def test_raw_npy_layout_validation_and_fallbacks(tmp_path: pathlib.Path) -> None:
    # Valid v1.0 C-order header
    p_ok = tmp_path / "ok.npy"
    arr = np.arange(48, dtype=np.float16).reshape(6, 2, 4)
    np.save(p_ok, arr)
    layout = aux_pooled_io.read_npy_data_layout(p_ok)
    assert layout is not None
    shape, dtype, off, fortran = layout
    assert shape == (6, 2, 4)
    assert dtype == np.dtype(np.float16)
    assert off > 0
    assert fortran is False

    # Truncated payload rejected
    p_trunc = tmp_path / "trunc.npy"
    p_trunc.write_bytes(p_ok.read_bytes()[:-4])
    assert aux_pooled_io.read_npy_data_layout(p_trunc) is None

    # Unsupported v3.0 / bad magic rejected
    p_bad = tmp_path / "bad.npy"
    p_bad.write_bytes(b"not-a-npy-file")
    assert aux_pooled_io.read_npy_data_layout(p_bad) is None
    p_v3 = tmp_path / "v3.npy"
    p_v3.write_bytes(b"\x93NUMPY\x03\x00\x00\x00\x00\x00")
    assert aux_pooled_io.read_npy_data_layout(p_v3) is None

    # Object dtype rejected
    p_obj = tmp_path / "obj.npy"
    np.save(p_obj, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    assert aux_pooled_io.read_npy_data_layout(p_obj) is None

    # Non-existent file rejected
    assert aux_pooled_io.read_npy_data_layout(tmp_path / "missing.npy") is None

    # Empty array view
    assert len(aux_pooled_io.raw_bytes_view(np.zeros((0, 2, 4), dtype=np.float16))) == 0


def test_pwrite_pread_and_copy_file_range_fallbacks(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "io.bin"
    payload = bytes(range(256)) * 4
    fd = os.open(str(target), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        # Short pwrite loop
        calls = {"n": 0}
        real_pwrite = os.pwrite

        def _short_pwrite(f: int, buf: object, off: int) -> int:
            calls["n"] += 1
            mv = memoryview(buf)  # type: ignore[arg-type]
            return real_pwrite(f, mv[: min(100, len(mv))], off)

        with mock.patch.object(os, "pwrite", side_effect=_short_pwrite, autospec=True):
            aux_pooled_io.pwrite_all(fd, payload, 16)
        assert calls["n"] > 1

        # Windows lseek+write fallback at non-overlapping offset 2048
        with mock.patch.object(os, "pwrite", None, create=True):
            aux_pooled_io.pwrite_all(fd, payload[:32], 2048, lock=threading.Lock())

        # pread fallback (no preadv) and Windows lseek+read fallback
        out1 = bytearray(len(payload))
        with mock.patch.object(os, "preadv", None, create=True):
            aux_pooled_io.pread_into_all(fd, memoryview(out1), 16, len(payload))
        assert bytes(out1) == payload

        out2 = bytearray(32)
        with (
            mock.patch.object(os, "preadv", None, create=True),
            mock.patch.object(os, "pread", None, create=True),
        ):
            aux_pooled_io.pread_into_all(
                fd, memoryview(out2), 2048, 32, lock=threading.Lock()
            )
        assert bytes(out2) == payload[:32]

        # EOF error on reading past end
        with pytest.raises(EOFError):
            aux_pooled_io.pread_into_all(fd, memoryview(bytearray(16)), 10_000, 16)
    finally:
        os.close(fd)

    # copy_file_range success + fallback errno
    src = tmp_path / "src.bin"
    dst = tmp_path / "dst.bin"
    src.write_bytes(payload)
    dst.write_bytes(b"\x00" * len(payload))
    sfd = os.open(str(src), os.O_RDONLY)
    dfd = os.open(str(dst), os.O_RDWR)
    try:

        def _fake_cfr(
            sf: int,
            df: int,
            count: int,
            *,
            offset_src: int,
            offset_dst: int,
        ) -> int:
            take = min(count, 200)
            os.pwrite(df, os.pread(sf, take, offset_src), offset_dst)
            return take

        with mock.patch.object(os, "copy_file_range", _fake_cfr, create=True):
            assert aux_pooled_io.try_copy_file_range_chunk(sfd, dfd, 0, 0, len(payload))
        assert dst.read_bytes() == payload

        def _raise_exdev(*_a: object, **_kw: object) -> int:
            raise OSError(errno.EXDEV, "cross-device")

        with mock.patch.object(os, "copy_file_range", _raise_exdev, create=True):
            assert not aux_pooled_io.try_copy_file_range_chunk(sfd, dfd, 0, 0, 16)
    finally:
        os.close(sfd)
        os.close(dfd)


def test_copy_from_pooled_npy_contiguous_straddle_and_mismatch(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(42)
    src_data = rng.standard_normal((12, 2, 4)).astype(np.float16)
    src_path = tmp_path / "src.pooled.npy"
    np.save(src_path, src_data)
    src_offsets = np.asarray([0, 3, 7, 12], dtype=np.int64)
    # Copy in non-trivial order producing two runs plus one 0-row chart
    charts = [
        _make_chart("s0", 3),
        _make_chart("s1", 4),
        _make_chart("s2", 0),
        _make_chart("s3", 5),
    ]
    ds_cfg = _make_ds_cfg(tmp_path)
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    got_cb: dict[int, np.ndarray] = {}

    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path,
            "bulk_cb",
            charts,
            ds_cfg,
            force_mmap_pooled=True,
            flush_interval_bytes=64,
        ) as writer,
    ):
        # Record callback slices with explicit typing for pyright.
        def _record_cb(idx: int, arr: np.ndarray) -> None:
            got_cb.setdefault(idx, arr.copy())

        assert writer.copy_from_pooled_npy(
            src_path,
            [(0, 0), (1, 1), (2, 3)],
            src_offsets,
            on_chart_slice=_record_cb,
        )
        assert writer.is_streaming is True
        writer.write_chart(2, np.empty((0, 2, 4), dtype=np.float16))
        assert writer.finalize() is True

    np.testing.assert_array_equal(
        np.asarray(charts[0]._ddcl_mert_pooled_cache[1]),  # type: ignore[index]
        src_data[0:3],
    )
    np.testing.assert_array_equal(
        np.asarray(charts[1]._ddcl_mert_pooled_cache[1]),  # type: ignore[index]
        src_data[3:7],
    )
    np.testing.assert_array_equal(
        np.asarray(charts[3]._ddcl_mert_pooled_cache[1]),  # type: ignore[index]
        src_data[7:12],
    )
    np.testing.assert_array_equal(got_cb[0], src_data[0:3])
    np.testing.assert_array_equal(got_cb[1], src_data[3:7])
    np.testing.assert_array_equal(got_cb[3], src_data[7:12])
    for ch in charts:
        ch._ddcl_mert_pooled_cache = None

    # Force chunk_bytes smaller than a single chart so straddling callback staging runs!
    straddle_src = rng.standard_normal((10, 2, 4)).astype(np.float16)
    straddle_path = tmp_path / "straddle.pooled.npy"
    np.save(straddle_path, straddle_src)
    straddle_offsets = np.asarray([0, 7, 10], dtype=np.int64)
    straddle_charts = [_make_chart("a", 7), _make_chart("b", 3)]
    cb_straddle: dict[int, np.ndarray] = {}
    orig_stream_copy = aux_pooled_io.stream_run_copy

    def _tiny_chunks(*args: object, **kwargs: object) -> bool:
        kwargs["chunk_bytes"] = 32  # 2 rows per chunk (row_bytes == 16)
        return orig_stream_copy(*args, **kwargs)  # type: ignore[arg-type]

    def _record_straddle(idx: int, arr: np.ndarray) -> None:
        cb_straddle.setdefault(idx, arr.copy())

    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_io, "stream_run_copy", side_effect=_tiny_chunks, autospec=True
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "straddle", straddle_charts, ds_cfg, force_mmap_pooled=True
        ) as w_st,
    ):
        assert w_st.copy_from_pooled_npy(
            straddle_path,
            [(0, 0), (1, 1)],
            straddle_offsets,
            on_chart_slice=_record_straddle,
        )
        assert w_st.finalize() is True

    np.testing.assert_array_equal(cb_straddle[0], straddle_src[0:7])
    np.testing.assert_array_equal(cb_straddle[1], straddle_src[7:10])
    np.testing.assert_array_equal(
        np.asarray(straddle_charts[0]._ddcl_mert_pooled_cache[1]),  # type: ignore[index]
        straddle_src[0:7],
    )
    for ch in straddle_charts:
        ch._ddcl_mert_pooled_cache = None

    # Dtype & Fortran-order mismatches return False cleanly without touching dst.
    f_path = tmp_path / "fortran.pooled.npy"
    np.save(f_path, np.asfortranarray(src_data))
    f32_path = tmp_path / "f32.pooled.npy"
    np.save(f32_path, src_data.astype(np.float32))
    c_chk = [_make_chart("s0", 3), _make_chart("s1", 4), _make_chart("s2", 5)]
    with aux_pooled_stream.StreamingPooledWriter(
        tmp_path, "mismatch_chk", c_chk, ds_cfg, force_mmap_pooled=True
    ) as w_mm:
        assert w_mm.copy_from_pooled_npy(f_path, [(0, 0)], src_offsets) is False
        assert w_mm.copy_from_pooled_npy(f32_path, [(0, 0)], src_offsets) is False
        assert w_mm.copy_from_pooled_npy(src_path, [], src_offsets) is False
        assert w_mm.is_streaming is False


def test_page_size_sync_advise_and_flush_guards(tmp_path: pathlib.Path) -> None:
    with mock.patch.object(os, "sysconf", return_value=0, autospec=True):
        assert aux_pooled_io._page_size() == 4096
    with mock.patch.object(
        os, "sysconf", side_effect=OSError("no sysconf"), autospec=True
    ):
        assert aux_pooled_io._page_size() == 4096

    p = tmp_path / "adv.bin"
    p.write_bytes(b"\x00" * (aux_pooled_io._PAGE_SIZE * 2))
    fd = os.open(str(p), os.O_RDWR)
    try:
        with (
            mock.patch.object(os, "fdatasync", None),
            mock.patch.object(os, "fsync", autospec=True) as m_fsync,
        ):
            aux_pooled_io.sync_fd(fd)
        m_fsync.assert_called_once_with(fd)

        with mock.patch.object(os, "posix_fadvise", None):
            aux_pooled_io.advise_sequential(fd)
            aux_pooled_io.advise_dontneed_range(fd, 0, aux_pooled_io._PAGE_SIZE)

        with mock.patch.object(os, "posix_fadvise", autospec=True) as m_fadvise:
            aux_pooled_io.advise_dontneed_range(fd, 4096, 0)
            m_fadvise.assert_not_called()
            aux_pooled_io.advise_dontneed_range(fd, 0, aux_pooled_io._PAGE_SIZE * 2)
            assert m_fadvise.call_count == 1
            assert m_fadvise.call_args.args[:3] == (
                fd,
                0,
                aux_pooled_io._PAGE_SIZE * 2,
            )

        with mock.patch.object(aux_pooled_io, "sync_fd", autospec=True) as m_sync:
            aux_pooled_io.flush_and_drop_ranges(fd, [])
            aux_pooled_io.flush_and_drop_ranges(fd, [(0, 0)])
        m_sync.assert_not_called()
    finally:
        os.close(fd)


def test_pwrite_pread_header_and_cfr_edge_cases(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "edge.bin"
    fd = os.open(str(p), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        # Non-"B" memoryview casts to bytes; empty payload is a no-op.
        arr_i32 = np.asarray([1, 2, 3, 4], dtype=np.int32)
        aux_pooled_io.pwrite_all(fd, memoryview(arr_i32), 0)
        aux_pooled_io.pwrite_all(fd, b"", 0)

        with (
            mock.patch.object(os, "pwrite", return_value=0, autospec=True),
            pytest.raises(OSError, match="Short pwrite"),
        ):
            aux_pooled_io.pwrite_all(fd, b"abc", 0)

        with (
            mock.patch.object(os, "pwrite", None, create=True),
            mock.patch.object(os, "write", return_value=0, autospec=True),
            pytest.raises(OSError, match="Short write"),
        ):
            aux_pooled_io.pwrite_all(fd, b"abc", 0)

        # pread_into_all zero-length no-op, undersized buffer, and EOF fallbacks.
        aux_pooled_io.pread_into_all(fd, memoryview(bytearray(0)), 0, 0)
        with pytest.raises(ValueError, match="Buffer too small"):
            aux_pooled_io.pread_into_all(fd, memoryview(bytearray(2)), 0, 4)

        def _empty_pread(*_a: object, **_kw: object) -> bytes:
            return b""

        with (
            mock.patch.object(os, "preadv", None, create=True),
            mock.patch.object(os, "pread", _empty_pread, create=True),
            pytest.raises(EOFError),
        ):
            aux_pooled_io.pread_into_all(fd, memoryview(bytearray(4)), 0, 4)

        with (
            mock.patch.object(os, "preadv", None, create=True),
            mock.patch.object(os, "pread", None, create=True),
            mock.patch.object(os, "read", return_value=b"", autospec=True),
            pytest.raises(EOFError),
        ):
            aux_pooled_io.pread_into_all(fd, memoryview(bytearray(4)), 0, 4)
    finally:
        os.close(fd)

    # write_npy_header falls back to v2.0 when v1.0 raises ValueError.
    v2_path = tmp_path / "v2.npy"
    v2_fd = os.open(str(v2_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with mock.patch.object(
            aux_pooled_io.np_format,
            "write_array_header_1_0",
            side_effect=ValueError("header too large"),
            autospec=True,
        ):
            off = aux_pooled_io.write_npy_header(v2_fd, (2, 2, 4), np.dtype(np.float16))
        os.ftruncate(v2_fd, off + 2 * 2 * 4 * 2)
    finally:
        os.close(v2_fd)
    layout = aux_pooled_io.read_npy_data_layout(v2_path)
    assert layout is not None
    assert layout[0] == (2, 2, 4)

    # copy_file_range unavailable, zero return, and non-fallback errno re-raise.
    src = tmp_path / "cfr_src.bin"
    dst = tmp_path / "cfr_dst.bin"
    src.write_bytes(b"x" * 32)
    dst.write_bytes(b"\x00" * 32)
    sfd = os.open(str(src), os.O_RDONLY)
    dfd = os.open(str(dst), os.O_RDWR)
    try:

        def _zero_cfr(*_a: object, **_kw: object) -> int:
            return 0

        def _raise_eio(*_a: object, **_kw: object) -> int:
            raise OSError(errno.EIO, "io failure")

        with mock.patch.object(os, "copy_file_range", None, create=True):
            assert not aux_pooled_io.try_copy_file_range_chunk(sfd, dfd, 0, 0, 16)
        with mock.patch.object(os, "copy_file_range", _zero_cfr, create=True):
            assert not aux_pooled_io.try_copy_file_range_chunk(sfd, dfd, 0, 0, 16)
        with (
            mock.patch.object(os, "copy_file_range", _raise_eio, create=True),
            pytest.raises(OSError, match="io failure"),
        ):
            aux_pooled_io.try_copy_file_range_chunk(sfd, dfd, 0, 0, 16)
    finally:
        os.close(sfd)
        os.close(dfd)


def test_stream_run_copy_and_shard_error_branches(tmp_path: pathlib.Path) -> None:
    row_bytes = 2 * 4 * 2  # (2, 4) float16
    src_arr = np.arange(6 * 2 * 4, dtype=np.float16).reshape(6, 2, 4)
    src = tmp_path / "sr_src.bin"
    dst = tmp_path / "sr_dst.bin"
    src.write_bytes(src_arr.tobytes())
    dst.write_bytes(b"\x00" * src_arr.nbytes)
    run = aux_pooled_io.ContiguousRun(
        src_row_start=0,
        dst_row_start=0,
        row_count=6,
        charts=[(0, 0, 2), (1, 2, 4)],
    )
    written_chunks: list[tuple[int, int]] = []
    written_charts: list[int] = []

    def _on_chunk(off: int, n: int) -> None:
        written_chunks.append((off, n))

    def _on_chart(idx: int) -> None:
        written_charts.append(idx)

    sfd = os.open(str(src), os.O_RDONLY)
    dfd = os.open(str(dst), os.O_RDWR)
    try:
        # 1) Explicit buf_mv + chunk_bytes=2 rows: hits buf_mv branch,
        # c_rel_start >= chunk_end_row break (after chart 0 ends at row 2),
        # and on_chart_slice=None straddling break on chart 1 (rows 2..6).
        res = aux_pooled_io.stream_run_copy(
            sfd,
            dfd,
            run,
            src_data_offset=0,
            dst_data_offset=0,
            row_bytes=row_bytes,
            tail_shape=(2, 4),
            out_dtype=np.dtype(np.float16),
            buf_mv=memoryview(bytearray(2 * row_bytes)),
            dst_lock=threading.Lock(),
            allow_cfr=False,
            on_chart_slice=None,
            on_chunk_written=_on_chunk,
            on_chart_written=_on_chart,
            chunk_bytes=2 * row_bytes,
        )
        assert res is False
        assert written_charts == [0, 1]

        # 2) Pre-populated buf_state + allow_cfr=True where CFR succeeds.
        written_charts.clear()
        with mock.patch.object(
            aux_pooled_io, "try_copy_file_range_chunk", return_value=True, autospec=True
        ):
            res_cfr = aux_pooled_io.stream_run_copy(
                sfd,
                dfd,
                run,
                src_data_offset=0,
                dst_data_offset=0,
                row_bytes=row_bytes,
                tail_shape=(2, 4),
                out_dtype=np.dtype(np.float16),
                buf_mv=None,
                dst_lock=threading.Lock(),
                allow_cfr=True,
                on_chart_slice=None,
                on_chunk_written=_on_chunk,
                on_chart_written=_on_chart,
                buf_state=[memoryview(bytearray(6 * row_bytes))],
            )
        assert res_cfr is True

        # 3) buf_mv=None and buf_state=None with CFR returning False -> lazy alloc fallback.
        written_charts.clear()
        with mock.patch.object(
            aux_pooled_io,
            "try_copy_file_range_chunk",
            return_value=False,
            autospec=True,
        ):
            res_lazy = aux_pooled_io.stream_run_copy(
                sfd,
                dfd,
                run,
                src_data_offset=0,
                dst_data_offset=0,
                row_bytes=row_bytes,
                tail_shape=(2, 4),
                out_dtype=np.dtype(np.float16),
                buf_mv=None,
                dst_lock=threading.Lock(),
                allow_cfr=True,
                on_chart_slice=None,
                on_chunk_written=_on_chunk,
                on_chart_written=_on_chart,
                chunk_bytes=3 * row_bytes,
                buf_state=None,
            )
        assert res_lazy is False
        assert written_charts == [0, 1]
    finally:
        os.close(sfd)
        os.close(dfd)

    # copy_pooled_shard_to_target treats OSError from copy_from_pooled_npy as bulk_handled=True.
    class _FailingWriter:
        is_streaming = True

        def has_chart(self, _idx: int) -> bool:
            return False

        def copy_from_pooled_npy(self, *_args: object, **_kwargs: object) -> bool:
            raise OSError("corrupt shard")

    copied = aux_pooled_io.copy_pooled_shard_to_target(
        src,
        [(0, 0)],
        np.asarray([0, 2], dtype=np.int64),
        pooled_writer=_FailingWriter(),
        on_ram_slice=lambda _i, _a: None,
        on_chart_copied=lambda _i, _a: None,
        on_chart_slice=None,
        advise_dontneed_path=lambda _p: None,
    )
    assert copied == 0


def test_stream_run_copy_buf_state_lazy_size_and_fallback_rejection(
    tmp_path: pathlib.Path,
) -> None:
    row_bytes = 2 * 4 * 2  # (2, 4) float16
    src_arr = np.arange(6 * 2 * 4, dtype=np.float16).reshape(6, 2, 4)
    src = tmp_path / "lazy_src.bin"
    dst = tmp_path / "lazy_dst.bin"
    src.write_bytes(src_arr.tobytes())
    dst.write_bytes(b"\x00" * src_arr.nbytes)
    run_small = aux_pooled_io.ContiguousRun(
        src_row_start=0, dst_row_start=0, row_count=1, charts=[(0, 0, 1)]
    )
    run_large = aux_pooled_io.ContiguousRun(
        src_row_start=1, dst_row_start=1, row_count=5, charts=[(1, 0, 5)]
    )
    sfd = os.open(str(src), os.O_RDONLY)
    dfd = os.open(str(dst), os.O_RDWR)
    try:
        # P1-1: shared buf_state sized to lazy_buf_size, NOT pinned to run_small's 1 row.
        buf_state: list[memoryview] = []
        lazy_size = 3 * row_bytes
        aux_pooled_io.stream_run_copy(
            sfd,
            dfd,
            run_small,
            src_data_offset=0,
            dst_data_offset=0,
            row_bytes=row_bytes,
            tail_shape=(2, 4),
            out_dtype=np.dtype(np.float16),
            buf_mv=None,
            dst_lock=threading.Lock(),
            allow_cfr=False,
            on_chart_slice=None,
            on_chunk_written=lambda _o, _n: None,
            on_chart_written=lambda _i: None,
            chunk_bytes=6 * row_bytes,
            buf_state=buf_state,
            lazy_buf_size=lazy_size,
        )
        assert len(buf_state) == 1
        assert len(buf_state[0]) == lazy_size

        aux_pooled_io.stream_run_copy(
            sfd,
            dfd,
            run_large,
            src_data_offset=0,
            dst_data_offset=0,
            row_bytes=row_bytes,
            tail_shape=(2, 4),
            out_dtype=np.dtype(np.float16),
            buf_mv=None,
            dst_lock=threading.Lock(),
            allow_cfr=False,
            on_chart_slice=None,
            on_chunk_written=lambda _o, _n: None,
            on_chart_written=lambda _i: None,
            chunk_bytes=6 * row_bytes,
            buf_state=buf_state,
            lazy_buf_size=lazy_size,
        )
        assert dst.read_bytes() == src.read_bytes()

        # P1-2: lazy_buf_size smaller than min(chunk_bytes, run_bytes) re-clamps nbytes cleanly.
        dst.write_bytes(b"\x00" * src_arr.nbytes)
        aux_pooled_io.stream_run_copy(
            sfd,
            dfd,
            run_large,
            src_data_offset=0,
            dst_data_offset=0,
            row_bytes=row_bytes,
            tail_shape=(2, 4),
            out_dtype=np.dtype(np.float16),
            buf_mv=None,
            dst_lock=threading.Lock(),
            allow_cfr=False,
            on_chart_slice=None,
            on_chunk_written=lambda _o, _n: None,
            on_chart_written=lambda _i: None,
            chunk_bytes=6 * row_bytes,
            buf_state=None,
            lazy_buf_size=2 * row_bytes,
        )
        got_large = np.frombuffer(dst.read_bytes(), dtype=np.float16).reshape(6, 2, 4)
        np.testing.assert_array_equal(got_large[1:], src_arr[1:])
    finally:
        os.close(sfd)
        os.close(dfd)

    # P2-2: _mode is None before fallback write_chart; when write_chart transitions
    # to streaming and rejects a row-mismatch slice, copied must stay 0 and
    # on_chart_copied must NOT be called.
    npy_path = tmp_path / "mismatch_fb.pooled.npy"
    np.save(npy_path, src_arr)
    charts = [_make_chart("fb0", 4)]  # expects 4 rows, shard slice has 6 rows
    ds_cfg = _make_ds_cfg(tmp_path)
    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    notified: list[int] = []
    with (
        mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        aux_pooled_stream.StreamingPooledWriter(
            tmp_path, "p2_2_fb", charts, ds_cfg, force_mmap_pooled=True
        ) as writer,
        mock.patch.object(
            writer, "copy_from_pooled_npy", return_value=False, autospec=True
        ),
    ):
        assert writer.is_streaming is False
        copied_mm = aux_pooled_io.copy_pooled_shard_to_target(
            npy_path,
            [(0, 0)],
            np.asarray([0, 6], dtype=np.int64),
            pooled_writer=writer,
            on_ram_slice=lambda _i, _a: None,
            on_chart_copied=lambda idx, _a: notified.append(idx),
            on_chart_slice=None,
            advise_dontneed_path=lambda _p: None,
        )
        assert writer.is_streaming is True
        assert writer.has_chart(0) is False
        assert copied_mm == 0
        assert notified == []
