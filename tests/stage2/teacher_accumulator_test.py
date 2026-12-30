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
