from __future__ import annotations

import pathlib
from unittest import mock

import numpy as np
import pytest

from stepcovnet.stage2 import (
    aleatoric_kd_cache_guards as guards,
)
from stepcovnet.stage2 import (
    constants,
)
from stepcovnet.stage2 import (
    teacher_accumulator as ta,
)


def test_allocate_logits_accumulator_in_ram_and_empty() -> None:
    # Disabled memmap -> heap arrays.
    with ta.allocate_logits_accumulator(
        [0, 3, 2], n_classes=4, use_memmap=False
    ) as acc:
        assert acc.is_memmap is False
        assert acc.temp_path is None
        assert len(acc.views) == 3
        assert acc.views[0].shape == (0, 4)
        assert np.all(acc.views[1] == 0.0)
        acc.views[1][0, 2] = 1.5
        assert acc.views[1][0, 2] == 1.5
    assert acc.views == []
    # Idempotent close.
    acc.close()

    # Enabled memmap but below threshold -> heap arrays.
    with ta.allocate_logits_accumulator(
        [2], n_classes=4, use_memmap=True, threshold_bytes=1024
    ) as acc_small:
        assert acc_small.is_memmap is False
        assert acc_small.temp_path is None

    # Enabled memmap with zero total steps -> heap arrays, no temp file.
    with ta.allocate_logits_accumulator(
        [0, 0], n_classes=4, use_memmap=True, threshold_bytes=0
    ) as acc_zero:
        assert acc_zero.is_memmap is False
        assert len(acc_zero.views) == 2

    # Negative step_counts rejected before creating any temp dir.
    with pytest.raises(ValueError, match="non-negative"):
        ta.allocate_logits_accumulator([-1, 2], n_classes=4, use_memmap=True)


def test_allocate_logits_accumulator_memmap_lifecycle_and_errors() -> None:
    mm_path: pathlib.Path | None = None
    with ta.allocate_logits_accumulator(
        [0, 3, 2],
        n_classes=constants.N_ARROW_CLASSES,
        use_memmap=True,
        threshold_bytes=0,
    ) as acc:
        assert acc.is_memmap is True
        mm_path = acc.temp_path
        assert mm_path is not None and mm_path.is_file()
        assert acc.views[0].shape == (0, constants.N_ARROW_CLASSES)
        assert np.all(acc.views[1] == 0.0)
        assert np.all(acc.views[2] == 0.0)
        acc.views[1][1, 5] = 2.25
        acc.views[2][0, 7] = -1.0
        assert acc.views[1][1, 5] == 2.25
        assert acc.views[2][0, 7] == -1.0
    assert mm_path is not None and not mm_path.exists()
    assert not mm_path.parent.exists()
    acc.close()

    # Exception inside context manager still deletes temp memmap file & dir.
    err_path: pathlib.Path | None = None
    with (
        pytest.raises(RuntimeError, match="boom"),
        ta.allocate_logits_accumulator(
            [2], n_classes=4, use_memmap=True, threshold_bytes=0
        ) as acc_err,
    ):
        err_path = acc_err.temp_path
        assert err_path is not None and err_path.is_file()
        raise RuntimeError("boom")
    assert err_path is not None and not err_path.exists()
    assert not err_path.parent.exists()

    # np.memmap failure cleans up temp dir and re-raises.
    with (
        mock.patch.object(
            np, "memmap", side_effect=OSError("disk full"), autospec=True
        ),
        pytest.raises(OSError, match="disk full"),
    ):
        ta.allocate_logits_accumulator(
            [2], n_classes=4, use_memmap=True, threshold_bytes=0
        )

    # Error during view slicing after np.memmap succeeds closes mmap and cleans temp dir.
    real_memmap = np.memmap

    class _BadSliceMemmap:
        def __init__(self, real_mm: np.memmap[object, object]) -> None:
            self._real = real_mm
            self._mmap = self
            self.closed = False

        def __getitem__(self, _idx: object) -> object:
            raise KeyboardInterrupt("slice interrupted")

        def close(self) -> None:
            self.closed = True
            self._real._mmap.close()  # type: ignore[union-attr]

    created_mms: list[_BadSliceMemmap] = []

    def _spy_mm(*args: object, **kwargs: object) -> _BadSliceMemmap:
        wrapped = _BadSliceMemmap(real_memmap(*args, **kwargs))  # type: ignore[call-overload]
        created_mms.append(wrapped)
        return wrapped

    with (
        mock.patch.object(np, "memmap", side_effect=_spy_mm, autospec=True),
        pytest.raises(KeyboardInterrupt, match="slice interrupted"),
    ):
        ta.allocate_logits_accumulator(
            [2], n_classes=4, use_memmap=True, threshold_bytes=0
        )
    assert len(created_mms) == 1
    assert created_mms[0].closed is True

    # LogitsAccumulator.close() still cleans temp dir even if mmap.close() raises.
    class _FailingCloseMmap:
        def __init__(self, real_mm: np.memmap[object, object]) -> None:
            self._real = real_mm
            self._mmap = self

        def close(self) -> None:
            self._real._mmap.close()  # type: ignore[union-attr]
            raise OSError("close failed")

    with ta.allocate_logits_accumulator(
        [2], n_classes=4, use_memmap=True, threshold_bytes=0
    ) as acc_close_err:
        err_mm_path = acc_close_err.temp_path
        acc_close_err._mmap = _FailingCloseMmap(acc_close_err._mmap)  # type: ignore[assignment,arg-type]
        with pytest.raises(OSError, match="close failed"):
            acc_close_err.close()
    assert err_mm_path is not None and not err_mm_path.exists()
    assert not err_mm_path.parent.exists()


def test_npz_bundle_stream_writer_roundtrip_and_cleanup(
    tmp_path: pathlib.Path,
) -> None:
    out_p = tmp_path / "streamed.npz"
    meta = ta.build_teacher_bundle_meta(
        [["final_data/a", "hard"], ["final_data/b", "expert"]],
        top_k=4,
        temperature=1.0,
        k4_tta=True,
        blend_mode="probs",
        source_manifests=["final_data/m.json", ""],
    )
    idx0 = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    prob0 = np.array([[0.5, 0.25, 0.15, 0.1]], dtype=np.float16)
    prob1 = np.full((2, constants.N_ARROW_CLASSES), 1.0 / 256.0, dtype=np.float16)
    with ta.NpzBundleStreamWriter(out_p, meta) as writer:
        writer.write_chart(0, idx0, prob0)
        writer.write_chart(1, None, prob1)
    assert out_p.is_file()
    with np.load(out_p, allow_pickle=False) as arc:
        assert np.array_equal(arc["idx_0"], idx0)
        assert np.array_equal(arc["prob_0"], prob0)
        assert "idx_1" not in arc
        assert np.array_equal(arc["prob_1"], prob1)

    # Full-dense top_k=256 validates cleanly with _is_valid_teacher_shard.
    dense_p = tmp_path / "dense.npz"
    dense_meta = ta.build_teacher_bundle_meta(
        [["final_data/a", "hard"]],
        top_k=constants.N_ARROW_CLASSES,
        temperature=1.0,
        k4_tta=False,
        blend_mode="probs",
    )
    with ta.NpzBundleStreamWriter(dense_p, dense_meta) as writer:
        writer.write_chart(0, None, prob1)
    assert guards._is_valid_teacher_shard(dense_p) is True

    # Exception during writes removes tmp file and does not create output.
    fail_p = tmp_path / "fail.npz"
    with (
        pytest.raises(RuntimeError, match="write fail"),
        ta.NpzBundleStreamWriter(fail_p, meta) as writer,
    ):
        writer.write_chart(0, idx0, prob0)
        raise RuntimeError("write fail")
    assert not fail_p.exists()
    assert list(tmp_path.glob("*.tmp.npz")) == []

    # Exception during ZipFile construction cleans up tmp file.
    ctor_fail = tmp_path / "ctor_fail.npz"
    with (
        mock.patch.object(
            ta.zipfile, "ZipFile", side_effect=OSError("bad zip"), autospec=True
        ),
        pytest.raises(OSError, match="bad zip"),
    ):
        ta.NpzBundleStreamWriter(ctor_fail, meta).__enter__()
    assert not ctor_fail.exists()
    assert list(tmp_path.glob("*.tmp.npz")) == []

    # Exception while writing __meta__ closes ZipFile and cleans up tmp file.
    meta_fail = tmp_path / "meta_fail.npz"
    with (
        mock.patch.object(
            ta.np_format,
            "write_array",
            side_effect=KeyboardInterrupt("meta kb"),
            autospec=True,
        ),
        pytest.raises(KeyboardInterrupt, match="meta kb"),
    ):
        ta.NpzBundleStreamWriter(meta_fail, meta).__enter__()
    assert not meta_fail.exists()
    assert list(tmp_path.glob("*.tmp.npz")) == []

    # __exit__ suppresses close() error when an earlier exception is active.
    mask_fail = tmp_path / "mask_fail.npz"
    with (
        mock.patch.object(
            ta.zipfile.ZipFile,
            "close",
            side_effect=OSError("enospc"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="primary"),
        ta.NpzBundleStreamWriter(mask_fail, meta) as writer,
    ):
        writer.write_chart(0, idx0, prob0)
        raise RuntimeError("primary")
    assert not mask_fail.exists()
    assert list(tmp_path.glob("*.tmp.npz")) == []


def test_deduplicate_identical_charts_and_build_ref_meta(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import types

    def _mk(
        song_key: str,
        difficulty: str,
        arrow_codes: list[int],
        beats: list[float],
        **extra: object,
    ) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            song_key=song_key,
            difficulty=difficulty,
            n_steps=len(arrow_codes),
            arrow_codes=np.array(arrow_codes, dtype=np.int64),
            beats=np.array(beats, dtype=np.float64),
            meter=extra.pop("meter", 8),
            bpm=extra.pop("bpm", 120.0),
            audio_path=extra.pop("audio_path", "song.ogg"),
            times_sec=extra.pop(
                "times_sec", np.arange(len(arrow_codes), dtype=np.float64)
            ),
            **extra,
        )

    c1 = _mk("pack/gravity_blast", "beginner", [1, 4, 16], [0.0, 1.0, 2.0])
    c1_exact = _mk("pack/gravity_blast", "beginner", [1, 4, 16], [0.0, 1.0, 2.0])
    c1_tol = _mk("pack/gravity_blast", "beginner", [1, 4, 16], [0.0, 1.0 + 5e-7, 2.0])
    c_zero = _mk("pack/empty", "easy", [], [])
    c2 = _mk("pack/other", "hard", [2], [0.5])

    deduped = ta.deduplicate_identical_charts([c1, c1_exact, c1_tol, c_zero, c2])
    assert deduped == [c1, c_zero, c2]
    assert (
        "[cache teacher KD] deduplicated 2 identical duplicate chart(s)"
        in capsys.readouterr().out
    )

    # build_ref_meta skips 0-step keys and rejects duplicates.
    meta = ta.build_ref_meta(deduped)
    assert len(meta) == 3
    with pytest.raises(ValueError, match="Duplicate chart key"):
        ta.build_ref_meta([c1, c1_exact])

    # Conflicting n_steps, metadata, arrow_codes, beats, times_sec, or optional arrays raise.
    for bad in (
        _mk("pack/gravity_blast", "beginner", [1, 4], [0.0, 1.0]),
        _mk("pack/gravity_blast", "beginner", [1, 4, 16], [0.0, 1.0, 2.0], meter=9),
        _mk("pack/gravity_blast", "beginner", [1, 4, 16], [0.0, 1.0, 2.0], bpm=130.0),
        _mk(
            "pack/gravity_blast",
            "beginner",
            [1, 4, 16],
            [0.0, 1.0, 2.0],
            audio_path="other.ogg",
        ),
        _mk("pack/gravity_blast", "beginner", [1, 4, 64], [0.0, 1.0, 2.0]),
        _mk("pack/gravity_blast", "beginner", [1, 4, 16], [0.0, 1.5, 2.0]),
        _mk(
            "pack/gravity_blast",
            "beginner",
            [1, 4, 16],
            [0.0, 1.0, 2.0],
            times_sec=np.array([0.0, 2.0, 4.0]),
        ),
        _mk(
            "pack/gravity_blast",
            "beginner",
            [1, 4, 16],
            [0.0, 1.0, 2.0],
            hold_dur_targets=np.zeros(3),
        ),
        _mk(
            "pack/gravity_blast",
            "beginner",
            [1, 4, 16],
            [0.0, 1.0, 2.0],
            density=9.5,
        ),
        _mk(
            "pack/gravity_blast",
            "beginner",
            [1, 4, 16],
            [0.0, 1.0, 2.0],
            chroma_sr=44100,
        ),
    ):
        with pytest.raises(ValueError, match="conflicting chart data"):
            ta.deduplicate_identical_charts([c1, bad])
    c_opt_a = _mk(
        "pack/gravity_blast",
        "beginner",
        [1, 4, 16],
        [0.0, 1.0, 2.0],
        hold_dur_targets=np.array([0.0, 1.0, 2.0]),
    )
    c_opt_b = _mk(
        "pack/gravity_blast",
        "beginner",
        [1, 4, 16],
        [0.0, 1.0, 2.0],
        hold_dur_targets=np.array([0.0, 1.0, 2.0]),
    )
    c_opt_c = _mk(
        "pack/gravity_blast",
        "beginner",
        [1, 4, 16],
        [0.0, 1.0, 2.0],
        hold_dur_targets=np.array([0.0, 9.0, 2.0]),
    )
    assert ta.deduplicate_identical_charts([c_opt_a, c_opt_b]) == [c_opt_a]
    with pytest.raises(ValueError, match="conflicting chart data"):
        ta.deduplicate_identical_charts([c_opt_a, c_opt_c])
    c_bad_shape = types.SimpleNamespace(
        song_key="pack/gravity_blast",
        difficulty="beginner",
        n_steps=3,
        meter=8,
        bpm=120.0,
        audio_path="song.ogg",
        arrow_codes=np.array([1, 4, 16], dtype=np.int64),
        beats=np.array([0.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="conflicting chart data"):
        ta.deduplicate_identical_charts([c1, c_bad_shape])


def test_disable_aux_disk_cache_and_clear_song_audio_lru_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import types

    # 1) Unset env -> temporarily "0", removed after exit (including on exception).
    monkeypatch.delenv("STEPCOVNET_AUX_CACHE_DIR", raising=False)
    with ta.disable_aux_disk_cache():
        assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "0"
    assert "STEPCOVNET_AUX_CACHE_DIR" not in os.environ

    with (
        pytest.raises(RuntimeError, match="env boom"),
        ta.disable_aux_disk_cache(),
    ):
        assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "0"
        raise RuntimeError("env boom")
    assert "STEPCOVNET_AUX_CACHE_DIR" not in os.environ

    # 2) Previously set env -> restored exactly after exit.
    monkeypatch.setenv("STEPCOVNET_AUX_CACHE_DIR", "/custom/cache")
    with ta.disable_aux_disk_cache():
        assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "0"
    assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "/custom/cache"

    # 3) Clears both _song_audio_cache attribute (real _CachedSongAudioLoader)
    #    and closure-captured caches, deduplicating shared cache instances.
    class _FakeCache:
        cached_song_count = 1

        def __init__(self) -> None:
            self.clear_count = 0

        def clear(self) -> None:
            self.clear_count += 1

    attr_cache = _FakeCache()
    closure_cache = _FakeCache()

    class _AttrLoader:
        def __init__(self) -> None:
            self._song_audio_cache = attr_cache

    def _make_closure_loader() -> object:
        non_cache = 42
        if False:
            unbound = 1

        def _inner() -> object:
            return (closure_cache, non_cache, unbound)  # type: ignore[name-defined]

        return _inner

    c1 = types.SimpleNamespace(_song_audio_loader=_AttrLoader())
    c2 = types.SimpleNamespace(_song_audio_loader=_AttrLoader())
    c3 = types.SimpleNamespace(_song_audio_loader=_make_closure_loader())
    c4 = types.SimpleNamespace(_song_audio_loader=object())
    ta.clear_song_audio_lru_caches([c1, c2, c3, c4])
    assert attr_cache.clear_count == 1
    assert closure_cache.clear_count == 1

    # 4) Nested & concurrent refcounted disable_aux_disk_cache restores original value.
    import threading

    monkeypatch.setenv("STEPCOVNET_AUX_CACHE_DIR", "/outer/cache")
    with ta.disable_aux_disk_cache():
        assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "0"
        with ta.disable_aux_disk_cache():
            assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "0"
        assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "0"
    assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "/outer/cache"

    entered = threading.Barrier(2)
    t1_done = threading.Event()
    env_mid: list[str | None] = []

    def _worker(idx: int) -> None:
        with ta.disable_aux_disk_cache():
            entered.wait(timeout=5.0)
            if idx == 1:
                t1_done.wait(timeout=5.0)
                env_mid.append(os.environ.get("STEPCOVNET_AUX_CACHE_DIR"))
        if idx == 0:
            t1_done.set()

    threads = [threading.Thread(target=_worker, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert env_mid == ["0"]
    assert os.environ["STEPCOVNET_AUX_CACHE_DIR"] == "/outer/cache"


def test_split_shard_waves_headroom_and_fallback() -> None:
    import shutil
    import types

    assert ta.split_shard_waves([], [10]) == []
    assert ta.split_shard_waves(["a"], [10]) == [["a"]]
    assert ta.split_shard_waves(
        ["a", "b", "c"], [0, 0], n_classes=4, max_concurrent_cap=2
    ) == [["a", "b"], ["c"]]

    # 100 steps * 4 classes * 4 bytes = 1600 bytes per shard; *2 headroom = 3200 bytes.
    # Free 7000 bytes -> max_concurrent = 2 -> waves [2, 1].
    with mock.patch.object(
        shutil,
        "disk_usage",
        return_value=types.SimpleNamespace(total=10000, used=3000, free=7000),
        autospec=True,
    ):
        assert ta.split_shard_waves(["a", "b", "c"], [100], n_classes=4) == [
            ["a", "b"],
            ["c"],
        ]

    # Tiny free space floors at 1 shard per wave.
    with mock.patch.object(
        shutil,
        "disk_usage",
        return_value=types.SimpleNamespace(total=10000, used=9999, free=1),
        autospec=True,
    ):
        assert ta.split_shard_waves(["a", "b"], [100], n_classes=4) == [["a"], ["b"]]

    # OSError fallback uses 1 shard per wave safely.
    with mock.patch.object(
        shutil, "disk_usage", side_effect=OSError("no statvfs"), autospec=True
    ):
        assert ta.split_shard_waves(["a", "b"], [100], n_classes=4) == [["a"], ["b"]]
