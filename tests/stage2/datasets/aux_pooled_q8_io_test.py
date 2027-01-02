from __future__ import annotations

import os
import pathlib
from unittest import mock

import numpy as np
import pytest

from stepcovnet.core import disk_cache
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_pooled_budget,
    aux_pooled_io,
    aux_pooled_q8,
    aux_pooled_q8_io,
)
from tests.stage2.datasets.aux_pooled_q8_test import (
    _make_chart,
    _make_ds_cfg,
    _write_fp16_npy,
)


def test_ensure_attach_and_load_pooled_bundle_q8(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rng = np.random.default_rng(11)
    data = rng.normal(0.0, 0.4, size=(10, 2, 128)).astype(np.float16)
    pooled_path = tmp_path / "abc.pooled.npy"
    _write_fp16_npy(pooled_path, data)

    # Invalid source files return None
    missing = tmp_path / "missing.pooled.npy"
    assert aux_pooled_q8.ensure_quantized_pooled_cache(missing) is None
    fp32_path = tmp_path / "fp32.pooled.npy"
    np.save(fp32_path, data.astype(np.float32), allow_pickle=False)
    assert aux_pooled_q8.ensure_quantized_pooled_cache(fp32_path) is None

    # Streaming conversion with small chunk_bytes (forces multiple chunks)
    res1 = aux_pooled_q8.ensure_quantized_pooled_cache(
        pooled_path, block_size=64, chunk_bytes=1024
    )
    assert res1 is not None
    q_path, sc_path = res1
    assert q_path.is_file() and sc_path.is_file()
    # Second call is instant HIT
    res2 = aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path, block_size=64)
    assert res2 == res1

    # OSError during conversion cleans up temp files and returns None
    corrupt_dir = tmp_path / "sub"
    corrupt_dir.mkdir()
    p2 = corrupt_dir / "p2.pooled.npy"
    _write_fp16_npy(p2, data)
    with mock.patch.object(
        aux_pooled_io, "pread_into_all", side_effect=OSError("io"), autospec=True
    ):
        assert aux_pooled_q8.ensure_quantized_pooled_cache(p2) is None
    assert not list(corrupt_dir.glob("*.tmp"))

    # OSError during os.open before q_fd/sc_fd created (fd-None finally branch)
    with mock.patch("os.open", side_effect=OSError("open failed"), autospec=True):
        assert aux_pooled_q8.ensure_quantized_pooled_cache(p2) is None

    # _close_mmap handles None, normal, and raising mmap
    aux_pooled_q8._close_mmap(object())

    class _BadMm:
        def close(self) -> None:
            raise OSError("close fail")

    aux_pooled_q8._close_mmap(type("Obj", (), {"_mmap": _BadMm()})())

    # attach_quantized_pooled_bundle failure branches
    ch0 = _make_chart(4, song_key="a")
    ch1 = _make_chart(6, song_key="b")
    counts = np.array([4, 6], dtype=np.int64)
    with mock.patch.object(
        aux_pooled_q8_io,
        "ensure_quantized_pooled_cache",
        return_value=None,
        autospec=True,
    ):
        assert (
            aux_pooled_q8.attach_quantized_pooled_bundle(
                pooled_path, [ch0, ch1], expected_counts=counts, total_steps=10, r_key=1
            )
            is None
        )
    with mock.patch("numpy.load", side_effect=OSError("mmap fail"), autospec=True):
        assert (
            aux_pooled_q8.attach_quantized_pooled_bundle(
                pooled_path, [ch0, ch1], expected_counts=counts, total_steps=10, r_key=1
            )
            is None
        )
    # Rebuild after unlink, then test total_steps mismatch closes & unlinks
    assert aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path) is not None
    assert (
        aux_pooled_q8.attach_quantized_pooled_bundle(
            pooled_path, [ch0, ch1], expected_counts=counts, total_steps=99, r_key=1
        )
        is None
    )
    assert not q_path.exists() and not sc_path.exists()

    # End-to-end aux_disk_cache._load_pooled_bundle activates mmap-q8
    ds_cfg = _make_ds_cfg()
    monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, "q8")
    monkeypatch.setenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, "1")
    saved_mmaps = dict(aux_disk_cache._ACTIVE_POOLED_MMAPS)
    aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
    try:
        ok = aux_disk_cache._load_pooled_bundle(
            pooled_path, [ch0, ch1], ds_cfg, force_mmap=True, allow_prewarm=True
        )
        assert ok is True
        assert ch0._ddcl_mert_pooled_cache is not None
        assert isinstance(
            ch0._ddcl_mert_pooled_cache[1], aux_pooled_q8.QuantizedPooledView
        )
        assert q_path.resolve() in aux_disk_cache._ACTIVE_POOLED_MMAPS
        assert sc_path.resolve() in aux_disk_cache._ACTIVE_POOLED_MMAPS
        out_txt = capsys.readouterr().out
        assert "mode=mmap-q8" in out_txt

        # try_attach_q8_pooled with register_active_mmap=False, allow_prewarm=False, avail=None
        assert (
            aux_pooled_q8.try_attach_q8_pooled(
                pooled_path,
                [ch0, ch1],
                expected_counts=counts,
                total_steps=10,
                r_key=1,
                size_bytes=pooled_path.stat().st_size,
                avail_before=None,
                headroom_bytes=0,
                allow_prewarm=False,
                register_active_mmap=False,
                active_lock=aux_disk_cache._ACTIVE_MMAP_LOCK,
                active_mmaps=aux_disk_cache._ACTIVE_POOLED_MMAPS,
                spawn_prewarm=lambda *_a, **_kw: None,
                advise_dontneed=lambda _p: True,
            )
            is True
        )
        # try_attach_q8_pooled returns False when attach fails
        with mock.patch.object(
            aux_pooled_q8_io,
            "attach_quantized_pooled_bundle",
            return_value=None,
            autospec=True,
        ):
            assert (
                aux_pooled_q8.try_attach_q8_pooled(
                    pooled_path,
                    [ch0, ch1],
                    expected_counts=counts,
                    total_steps=10,
                    r_key=1,
                    size_bytes=pooled_path.stat().st_size,
                    avail_before=1024**3,
                    headroom_bytes=0,
                    allow_prewarm=True,
                    register_active_mmap=False,
                    active_lock=aux_disk_cache._ACTIVE_MMAP_LOCK,
                    active_mmaps=aux_disk_cache._ACTIVE_POOLED_MMAPS,
                    spawn_prewarm=lambda *_a, **_kw: None,
                    advise_dontneed=lambda _p: False,
                )
                is False
            )
        # Prewarm returning non-None sets bg_prewarm=True (line 558)
        assert (
            aux_pooled_q8.try_attach_q8_pooled(
                pooled_path,
                [ch0, ch1],
                expected_counts=counts,
                total_steps=10,
                r_key=1,
                size_bytes=pooled_path.stat().st_size,
                avail_before=1024**3,
                headroom_bytes=0,
                allow_prewarm=True,
                register_active_mmap=False,
                active_lock=aux_disk_cache._ACTIVE_MMAP_LOCK,
                active_mmaps=aux_disk_cache._ACTIVE_POOLED_MMAPS,
                spawn_prewarm=lambda *_a, **_kw: object(),
                advise_dontneed=lambda _p: False,
            )
            is True
        )
        assert "bg_prewarm=True" in capsys.readouterr().out
        # Prewarm returning None branch
        assert (
            aux_pooled_q8.try_attach_q8_pooled(
                pooled_path,
                [ch0, ch1],
                expected_counts=counts,
                total_steps=10,
                r_key=1,
                size_bytes=pooled_path.stat().st_size,
                avail_before=1024**3,
                headroom_bytes=0,
                allow_prewarm=True,
                register_active_mmap=False,
                active_lock=aux_disk_cache._ACTIVE_MMAP_LOCK,
                active_mmaps=aux_disk_cache._ACTIVE_POOLED_MMAPS,
                spawn_prewarm=lambda *_a, **_kw: None,
                advise_dontneed=lambda _p: False,
            )
            is True
        )
        # Fallback to fp16 when try_attach_q8_pooled returns False
        with mock.patch.object(
            aux_pooled_q8_io, "try_attach_q8_pooled", return_value=False, autospec=True
        ):
            assert (
                aux_disk_cache._load_pooled_bundle(
                    pooled_path,
                    [ch0, ch1],
                    ds_cfg,
                    force_mmap=True,
                    allow_prewarm=False,
                )
                is True
            )
            assert isinstance(ch0._ddcl_mert_pooled_cache[1], np.ndarray)  # type: ignore[index]

        # unlink_quantized_sidecars removes sidecars cleanly (including missing case)
        aux_disk_cache._unlink_stale_pooled(pooled_path)
        assert not q_path.exists() and not sc_path.exists()
        with mock.patch.object(
            pathlib.Path, "unlink", side_effect=OSError("nope"), autospec=True
        ):
            aux_pooled_q8.unlink_quantized_sidecars(pooled_path)
    finally:
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS.update(saved_mmaps)


def test_aux_pooled_budget_cache_dir_and_stream_helpers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = "STEPCOVNET_TEST_AUX_DIR"
    dis = frozenset({"off", "0"})
    monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg1"))
    assert (
        aux_pooled_budget._resolve_cache_dir(env, dis)
        == tmp_path / "xdg1" / "stepcovnet" / "selection_aux_cache" / "v1"
    )
    monkeypatch.setenv(env, "off")
    assert aux_pooled_budget._resolve_cache_dir(env, dis) is None
    monkeypatch.setenv(env, "  ")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg2"))
    assert (
        aux_pooled_budget._resolve_cache_dir(env, dis)
        == tmp_path / "xdg2" / "stepcovnet" / "selection_aux_cache" / "v1"
    )
    monkeypatch.setenv(env, str(tmp_path / "custom"))
    assert aux_pooled_budget._resolve_cache_dir(env, dis) == tmp_path / "custom"
    with mock.patch.object(
        pathlib.Path, "mkdir", side_effect=OSError("ro"), autospec=True
    ):
        assert aux_pooled_budget._resolve_cache_dir(env, dis) is None
    with mock.patch.object(os, "access", return_value=False, autospec=True):
        assert aux_pooled_budget._resolve_cache_dir(env, dis) is None

    out = tmp_path / "streamed.pooled.npy"
    p0 = np.empty((0, 2, 4), dtype=np.float16)
    p1 = np.ones((3, 2, 4), dtype=np.float16)
    aux_pooled_budget._stream_pooled_to_disk(
        out,
        [p0, p1],
        np.dtype(np.float16),
        (3, 2, 4),
        aux_disk_cache._atomic_write,
    )
    loaded = np.load(out, allow_pickle=False)
    assert loaded.shape == (3, 2, 4) and np.allclose(loaded, 1.0)


def test_r1_obinary_and_tmp_pid_tid_flags(tmp_path: pathlib.Path) -> None:
    import threading

    pooled_path = tmp_path / "win.pooled.npy"
    data = np.ones((4, 2, 64), dtype=np.float16)
    _write_fp16_npy(pooled_path, data)
    real_open = os.open
    seen: list[tuple[str, int]] = []

    def _spy_open(path: str, flags: int, mode: int = 0o777) -> int:
        seen.append((path, flags))
        return real_open(path, flags & ~0x8000, mode)

    fake_usage = type("U", (), {"free": 50 * 1024**3})()
    with (
        mock.patch.object(os, "O_BINARY", 0x8000, create=True),
        mock.patch.object(os, "open", side_effect=_spy_open, autospec=True),
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
    ):
        res = aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path)
    assert res is not None
    assert len(seen) == 3
    for path_s, flags in seen:
        assert flags & 0x8000, f"missing O_BINARY on {path_s}: {flags:#x}"
    suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"
    assert seen[1][0].endswith(suffix)
    assert seen[2][0].endswith(suffix)


def test_r1_stale_mtime_and_partial_second_replace_cleanup(
    tmp_path: pathlib.Path,
) -> None:
    pooled_path = tmp_path / "m.pooled.npy"
    data = np.full((6, 2, 64), 0.25, dtype=np.float16)
    _write_fp16_npy(pooled_path, data)
    fake_usage = type("U", (), {"free": 50 * 1024**3})()
    with mock.patch.object(
        aux_pooled_budget.shutil, "disk_usage", return_value=fake_usage, autospec=True
    ):
        res = aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path)
        assert res is not None
        q_path, sc_path = res
        base_ns = pooled_path.stat().st_mtime_ns
        # Make q_path strictly older than pooled_path -> mismatch
        os.utime(q_path, ns=(base_ns - 5_000_000_000, base_ns - 5_000_000_000))
        os.utime(sc_path, ns=(base_ns + 1_000_000_000, base_ns + 1_000_000_000))
        assert (
            aux_pooled_q8._sidecars_match(
                pooled_path,
                q_path,
                sc_path,
                expected_q_shape=(6, 2, 64),
                expected_scale_shape=(6, 2, 1),
            )
            is False
        )
        # Make scale_path strictly older than pooled_path -> mismatch
        os.utime(q_path, ns=(base_ns + 1_000_000_000, base_ns + 1_000_000_000))
        os.utime(sc_path, ns=(base_ns - 5_000_000_000, base_ns - 5_000_000_000))
        assert (
            aux_pooled_q8._sidecars_match(
                pooled_path,
                q_path,
                sc_path,
                expected_q_shape=(6, 2, 64),
                expected_scale_shape=(6, 2, 1),
            )
            is False
        )
        # stat() raising OSError -> False
        with mock.patch.object(
            pathlib.Path, "stat", side_effect=OSError("stat boom"), autospec=True
        ):
            assert (
                aux_pooled_q8._sidecars_match(
                    pooled_path,
                    q_path,
                    sc_path,
                    expected_q_shape=(6, 2, 64),
                    expected_scale_shape=(6, 2, 1),
                )
                is False
            )

        # Partial replace failure: first replace succeeds, second raises OSError
        orig_replace = pathlib.Path.replace
        calls = {"n": 0}

        def _fail_second(self_p: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("second replace failed")
            return orig_replace(self_p, target)

        with mock.patch.object(
            pathlib.Path, "replace", side_effect=_fail_second, autospec=True
        ):
            assert aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path) is None
        assert calls["n"] == 2
        assert not q_path.exists()
        assert not sc_path.exists()
        assert not list(tmp_path.glob("*.tmp"))


def test_r1_budget_record_touch_and_save_protection(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pooled_path = tmp_path / "b.pooled.npy"
    core_path = tmp_path / "b.core.npz"
    core_path.write_bytes(b"core")
    data = np.ones((8, 2, 64), dtype=np.float16)
    _write_fp16_npy(pooled_path, data)
    q_path, sc_path = aux_pooled_q8.quantized_sidecar_paths(pooled_path)
    fake_usage = type("U", (), {"free": 50 * 1024**3})()

    # Budget rejection returns None and writes no sidecars
    monkeypatch.setenv(aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR, "0.00000001")
    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        pytest.warns(UserWarning, match="STEPCOVNET_AUX_CACHE_MAX_GIB"),
    ):
        assert aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path) is None
    assert not q_path.exists() and not sc_path.exists()

    # Fresh write calls check_pooled_write_budget with all 4 protected paths and record_cache_write
    monkeypatch.delenv(aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR, raising=False)
    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_budget,
            "check_pooled_write_budget",
            wraps=aux_pooled_budget.check_pooled_write_budget,
            autospec=True,
        ) as spy_budget,
        mock.patch.object(
            disk_cache,
            "record_cache_write",
            wraps=disk_cache.record_cache_write,
            autospec=True,
        ) as spy_record,
    ):
        res = aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path)
    assert res == (q_path, sc_path)
    assert spy_budget.call_count == 1
    prot = set(spy_budget.call_args.kwargs["protected_filenames"])
    assert {pooled_path, core_path, q_path, sc_path}.issubset(prot)
    assert spy_record.call_count == 1
    assert spy_record.call_args.args[1] == (
        q_path.stat().st_size + sc_path.stat().st_size
    )

    # Stale rebuild calls measure_dir_bytes instead of double-counting record_cache_write
    base_ns = pooled_path.stat().st_mtime_ns
    os.utime(q_path, ns=(base_ns - 5_000_000_000, base_ns - 5_000_000_000))
    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            disk_cache,
            "measure_dir_bytes",
            wraps=disk_cache.measure_dir_bytes,
            autospec=True,
        ) as spy_measure,
    ):
        res2 = aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path)
    assert res2 == (q_path, sc_path)
    assert spy_measure.call_count >= 1

    # touch_pooled_with_sidecars keeps >1h sidecars at least as new as pooled_path
    old_ns = base_ns - 7_200_000_000_000
    os.utime(pooled_path, ns=(old_ns, old_ns))
    os.utime(q_path, ns=(old_ns, old_ns))
    os.utime(sc_path, ns=(old_ns, old_ns))
    ds_cfg = _make_ds_cfg(context_len=4)
    monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, "q8")
    monkeypatch.setenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, "1")
    with mock.patch.object(
        disk_cache, "touch_cache_hit", wraps=disk_cache.touch_cache_hit, autospec=True
    ) as spy_touch:
        aux_pooled_q8_io.touch_pooled_with_sidecars(pooled_path)
    touched = {c.args[0] for c in spy_touch.call_args_list}
    assert pooled_path in touched and q_path in touched and sc_path in touched
    assert q_path.stat().st_mtime_ns >= pooled_path.stat().st_mtime_ns > old_ns
    assert sc_path.stat().st_mtime_ns >= pooled_path.stat().st_mtime_ns > old_ns

    # save_cached_aux protects q_path and scale_path in all_protected and unlinks orphans
    ch_save = _make_chart(
        4, song_key="sv", pooled=np.ones((4, 2, 64), dtype=np.float16)
    )
    save_key = "prot_key"
    sv_pooled = tmp_path / f"{save_key}.pooled.npy"
    sv_q, sv_sc = aux_pooled_q8.quantized_sidecar_paths(sv_pooled)
    sv_q.write_bytes(b"orphan-q")
    sv_sc.write_bytes(b"orphan-sc")
    monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, "off")
    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_budget,
            "check_pooled_write_budget",
            wraps=aux_pooled_budget.check_pooled_write_budget,
            autospec=True,
        ) as spy_sv_budget,
    ):
        aux_disk_cache.save_cached_aux(
            tmp_path, save_key, [ch_save], ds_cfg, motif_k=0, need_pooled=True
        )
    sv_prot = set(spy_sv_budget.call_args.kwargs["protected_filenames"])
    assert sv_q in sv_prot and sv_sc in sv_prot
    assert not sv_q.exists() and not sv_sc.exists()


def test_dual_ssl_q8_quantization_uses_96gib_budget_cap(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dual-SSL q8 sidecar conversion uses the 2x (96 GiB) default budget cap."""
    monkeypatch.delenv(aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR, raising=False)
    monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, "q8")
    monkeypatch.setenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, "1")
    pooled_path = tmp_path / "dual.pooled.npy"
    _write_fp16_npy(pooled_path, np.ones((8, 2, 64), dtype=np.float16))
    fake_usage = type("U", (), {"free": 200 * 1024**3})()

    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_budget,
            "check_pooled_write_budget",
            wraps=aux_pooled_budget.check_pooled_write_budget,
            autospec=True,
        ) as spy_budget,
    ):
        assert (
            aux_pooled_q8_io.ensure_quantized_pooled_cache(
                pooled_path, is_dual_ssl=False
            )
            is not None
        )
    assert spy_budget.call_args.kwargs["max_cache_bytes"] == 48 * 1024**3

    aux_pooled_q8_io.unlink_quantized_sidecars(pooled_path)
    from stepcovnet.stage2 import config

    dual_cfg = config.SelectionDatasetConfig(
        training_index_path=str(tmp_path / "idx.json"),
        data_root=str(tmp_path),
        audio_feature_type="mert",
        mert_file_suffix=".mert.npy",
        secondary_mert_file_suffix=".muq.npy",
        audio_cache_dtype="float16",
        audio_radius=2,
    )
    ch = _make_chart(8, song_key="dual_q8")
    with (
        mock.patch.object(
            aux_pooled_budget.shutil,
            "disk_usage",
            return_value=fake_usage,
            autospec=True,
        ),
        mock.patch.object(
            aux_pooled_budget,
            "check_pooled_write_budget",
            wraps=aux_pooled_budget.check_pooled_write_budget,
            autospec=True,
        ) as spy_dual_budget,
    ):
        assert (
            aux_disk_cache._load_pooled_bundle(
                pooled_path,
                [ch],
                dual_cfg,
                force_mmap=True,
                allow_prewarm=False,
                register_active_mmap=False,
            )
            is True
        )
    assert spy_dual_budget.call_args.kwargs["max_cache_bytes"] == 96 * 1024**3
    ch._ddcl_mert_pooled_cache = None


def test_r2_try_load_cached_aux_double_hit_preserves_q8_freshness(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "double_hit"
    ch = _make_chart(8, song_key="dh", pooled=np.ones((8, 2, 64), dtype=np.float16))
    ds_cfg = _make_ds_cfg(context_len=4)
    fake_usage = type("U", (), {"free": 50 * 1024**3})()
    monkeypatch.setenv(aux_pooled_q8.POOLED_QUANT_ENV_VAR, "q8")
    monkeypatch.setenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, "1")
    with mock.patch.object(
        aux_pooled_budget.shutil, "disk_usage", return_value=fake_usage, autospec=True
    ):
        _core_saved, pooled_saved = aux_disk_cache.save_cached_aux(
            tmp_path, key, [ch], ds_cfg, motif_k=0, need_pooled=True
        )
        assert pooled_saved
        pooled_path = tmp_path / f"{key}.pooled.npy"
        q_path, sc_path = aux_pooled_q8.quantized_sidecar_paths(pooled_path)
        assert aux_pooled_q8.ensure_quantized_pooled_cache(pooled_path) == (
            q_path,
            sc_path,
        )

        # Case 1: pooled.npy and both sidecars are >1h old -> two consecutive hits
        old_ns = pooled_path.stat().st_mtime_ns - 7_200_000_000_000
        os.utime(pooled_path, ns=(old_ns, old_ns))
        os.utime(q_path, ns=(old_ns, old_ns))
        os.utime(sc_path, ns=(old_ns, old_ns))
        _core_h1, pooled_h1 = aux_disk_cache.try_load_cached_aux(
            tmp_path,
            key,
            [ch],
            ds_cfg,
            motif_k=0,
            need_pooled=True,
            allow_prewarm=False,
        )
        assert pooled_h1
        assert aux_pooled_q8._sidecars_match(
            pooled_path,
            q_path,
            sc_path,
            expected_q_shape=(8, 2, 64),
            expected_scale_shape=(8, 2, 1),
        )
        with (
            mock.patch.object(
                aux_pooled_q8_io,
                "ensure_quantized_pooled_cache",
                wraps=aux_pooled_q8_io.ensure_quantized_pooled_cache,
                autospec=True,
            ) as spy_ensure,
            mock.patch.object(
                aux_pooled_q8,
                "quantize_chunk_blockwise",
                wraps=aux_pooled_q8.quantize_chunk_blockwise,
                autospec=True,
            ) as spy_quant,
        ):
            _core_h2, pooled_h2 = aux_disk_cache.try_load_cached_aux(
                tmp_path,
                key,
                [ch],
                ds_cfg,
                motif_k=0,
                need_pooled=True,
                allow_prewarm=False,
            )
        assert pooled_h2
        assert spy_ensure.call_count == 1
        assert spy_quant.call_count == 0
        assert aux_pooled_q8._sidecars_match(
            pooled_path,
            q_path,
            sc_path,
            expected_q_shape=(8, 2, 64),
            expected_scale_shape=(8, 2, 1),
        )

        # Case 2: fresh sidecars + >1h old pooled.npy -> touching pooled keeps sidecars >=
        os.utime(pooled_path, ns=(old_ns, old_ns))
        aux_pooled_q8_io.touch_pooled_with_sidecars(pooled_path)
        assert q_path.stat().st_mtime_ns >= pooled_path.stat().st_mtime_ns
        assert sc_path.stat().st_mtime_ns >= pooled_path.stat().st_mtime_ns

        # Case 3: stat() OSError in touch_pooled_with_sidecars falls back safely
        with mock.patch.object(
            pathlib.Path, "stat", side_effect=OSError("boom"), autospec=True
        ):
            aux_pooled_q8_io.touch_pooled_with_sidecars(pooled_path)
        # Case 4: missing sidecars skip sidecar touch loop cleanly
        aux_pooled_q8.unlink_quantized_sidecars(pooled_path)
        aux_pooled_q8_io.touch_pooled_with_sidecars(pooled_path)
