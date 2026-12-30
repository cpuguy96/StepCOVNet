"""Low-RAM memmap logits accumulator and streaming ``.npz`` writer for Stage-2 KD."""

from __future__ import annotations

import contextlib
import ctypes
import json
import math
import os
import pathlib
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import numpy as np
from numpy.lib import format as np_format

from stepcovnet.stage2 import constants

MEMMAP_THRESHOLD_BYTES = 256 * 1024 * 1024
MAX_CONCURRENT_LOW_RAM_SHARDS = 8
_AUX_CACHE_ENV_KEY = "STEPCOVNET_AUX_CACHE_DIR"
_AUX_DISABLE_LOCK = threading.Lock()
_AUX_DISABLE_REFCOUNT = 0
_AUX_DISABLE_PREV: str | None = None


class LogitsAccumulator:
    """Contiguous float32 accumulator backed by heap arrays or a temp ``np.memmap``."""

    def __init__(
        self,
        views: list[np.ndarray],
        *,
        mmap_array: np.memmap[Any, Any] | None = None,
        tmp_dir: tempfile.TemporaryDirectory[str] | None = None,
        temp_path: pathlib.Path | None = None,
    ) -> None:
        self.views = views
        self._mmap = mmap_array
        self._tmp_dir = tmp_dir
        self.temp_path = temp_path

    @property
    def is_memmap(self) -> bool:
        """Return True when backed by a temporary on-disk ``np.memmap`` file."""
        return self.temp_path is not None

    def close(self) -> None:
        """Release all views, close any backing mmap, and remove its temp dir."""
        self.views.clear()
        mm = self._mmap
        tmp_dir = self._tmp_dir
        self._mmap = None
        self._tmp_dir = None
        try:
            if mm is not None:
                cast(Any, mm)._mmap.close()
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()

    def __enter__(self) -> LogitsAccumulator:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def allocate_logits_accumulator(
    step_counts: Sequence[int],
    *,
    n_classes: int = constants.N_ARROW_CLASSES,
    use_memmap: bool = False,
    threshold_bytes: int | None = None,
) -> LogitsAccumulator:
    """Allocate per-chart zeroed float32 accumulator buffers.

    When ``use_memmap`` is True and the total byte footprint reaches
    ``threshold_bytes`` (defaults to :data:`MEMMAP_THRESHOLD_BYTES`), backs all
    non-empty chart views with a single sparse temporary ``np.memmap`` file so
    host heap stays O(1 chart) instead of holding the full ``(total_steps, C)``
    array in RAM.
    """
    counts = [int(n) for n in step_counts]
    if any(n < 0 for n in counts):
        raise ValueError(f"step_counts must be non-negative, got {counts!r}")
    total_steps = sum(counts)
    total_bytes = total_steps * int(n_classes) * 4
    eff_threshold = (
        MEMMAP_THRESHOLD_BYTES if threshold_bytes is None else int(threshold_bytes)
    )
    if not (use_memmap and total_steps > 0 and total_bytes >= eff_threshold):
        views = [np.zeros((n, n_classes), dtype=np.float32) for n in counts]
        return LogitsAccumulator(views)

    tmp_dir = tempfile.TemporaryDirectory(prefix="stepcovnet_tcache_")
    mm_path = pathlib.Path(tmp_dir.name) / "accum.f32.mmap"
    mm: np.memmap[Any, Any] | None = None
    views: list[np.ndarray] = []
    try:
        mm = np.memmap(
            mm_path,
            dtype=np.float32,
            mode="w+",
            shape=(total_steps, n_classes),
        )
        offset = 0
        for n in counts:
            if n == 0:
                views.append(np.zeros((0, n_classes), dtype=np.float32))
            else:
                views.append(mm[offset : offset + n])
                offset += n
    except BaseException:
        views.clear()
        try:
            if mm is not None:
                cast(Any, mm)._mmap.close()
        finally:
            tmp_dir.cleanup()
        raise
    return LogitsAccumulator(views, mmap_array=mm, tmp_dir=tmp_dir, temp_path=mm_path)


def build_teacher_bundle_meta(
    keys: Sequence[Sequence[str]],
    *,
    top_k: int,
    temperature: float,
    k4_tta: bool,
    blend_mode: str,
    source_manifests: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the JSON-serializable ``__meta__`` dict for a Stage-2 KD bundle."""
    return {
        "format": "stepcovnet_teacher_kd_v1",
        "top_k": int(top_k),
        "n_classes": constants.N_ARROW_CLASSES,
        "temperature": float(temperature),
        "k4_tta": bool(k4_tta),
        "blend_mode": str(blend_mode),
        "source_manifests": [str(m) for m in source_manifests if str(m).strip()],
        "keys": [[str(sk), str(diff)] for sk, diff in keys],
    }


class NpzBundleStreamWriter:
    """Atomically stream chart arrays into a compressed ``.npz`` KD bundle."""

    def __init__(self, output_path: pathlib.Path, meta: dict[str, Any]) -> None:
        self.output_path = pathlib.Path(output_path)
        self.meta = meta
        self._tmp_path: pathlib.Path | None = None
        self._zf: zipfile.ZipFile | None = None

    def __enter__(self) -> NpzBundleStreamWriter:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.output_path.parent,
            prefix=f".{self.output_path.stem}.",
            suffix=".tmp.npz",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
        self._tmp_path = tmp_path
        try:
            self._zf = zipfile.ZipFile(
                tmp_path,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                allowZip64=True,
            )
            self._write_array("__meta__", np.array(json.dumps(self.meta)))
        except BaseException:
            zf = self._zf
            self._zf = None
            self._tmp_path = None
            try:
                if zf is not None:
                    zf.close()
            finally:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
            raise
        return self

    def _write_array(self, name: str, arr: np.ndarray) -> None:
        assert self._zf is not None
        with self._zf.open(f"{name}.npy", mode="w", force_zip64=True) as entry:
            np_format.write_array(entry, np.asanyarray(arr), allow_pickle=False)

    def write_chart(
        self,
        chart_idx: int,
        top_idx: np.ndarray | None,
        top_probs: np.ndarray,
    ) -> None:
        """Write one chart's optional ``idx_<i>`` and ``prob_<i>`` arrays."""
        if top_idx is not None:
            self._write_array(f"idx_{chart_idx}", top_idx)
        self._write_array(f"prob_{chart_idx}", top_probs)

    def __exit__(self, exc_type: object, *_exc: object) -> None:
        tmp_path = self._tmp_path
        zf = self._zf
        self._tmp_path = None
        self._zf = None
        assert tmp_path is not None and zf is not None
        try:
            if exc_type is not None:
                with contextlib.suppress(Exception):
                    zf.close()
            else:
                zf.close()
                tmp_path.replace(self.output_path)
        finally:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


_STAGE2_OPTIONAL_ARRAYS: tuple[str, ...] = (
    "times_sec",
    "delta_beat_prev",
    "delta_beat_next",
    "beat_phase",
    "hold_states",
    "density",
    "panel_recency",
    "foot_stance",
    "stage2a_posteriors",
    "stems48_44k",
    "chroma",
    "motif_prior_alpha",
    "motif_prior_min_sim",
    "chroma_sr",
    "chroma_hop_length",
    "hold_dur_targets",
    "roll_targets",
    "s1_hold_start_probs",
    "s1_hold_end_probs",
    "s1_jump_probs",
    "s1_slot_probs",
)


def _optional_arrays_close(prev: Any, cur: Any, names: Sequence[str]) -> bool:
    """Return True when every named optional array matches in presence, shape, and values."""
    for name in names:
        a = getattr(prev, name, None)
        b = getattr(cur, name, None)
        if (a is None) != (b is None):
            return False
        if a is not None:
            arr_a = np.asarray(a)
            arr_b = np.asarray(b)
            if arr_a.shape != arr_b.shape or not np.allclose(
                arr_b, arr_a, atol=1e-6, rtol=0.0
            ):
                return False
    return True


def _charts_are_identical(prev: Any, cur: Any) -> bool:
    """Return True when two same-key Stage-2 charts have identical metadata and targets."""
    if int(cur.n_steps) != int(prev.n_steps):
        return False
    if getattr(prev, "meter", None) != getattr(cur, "meter", None):
        return False
    if not np.isclose(
        float(getattr(cur, "bpm", 0.0)),
        float(getattr(prev, "bpm", 0.0)),
        atol=1e-6,
        rtol=0.0,
    ):
        return False
    if str(getattr(prev, "audio_path", "")) != str(getattr(cur, "audio_path", "")):
        return False
    if not np.array_equal(cur.arrow_codes, prev.arrow_codes):
        return False
    prev_beats = np.asarray(prev.beats)
    cur_beats = np.asarray(cur.beats)
    if prev_beats.shape != cur_beats.shape or not np.allclose(
        cur_beats, prev_beats, atol=1e-6, rtol=0.0
    ):
        return False
    return _optional_arrays_close(prev, cur, _STAGE2_OPTIONAL_ARRAYS)


def deduplicate_identical_charts(charts: Sequence[Any]) -> list[Any]:
    """Keep the first chart per ``(song_key, difficulty)``, skipping exact duplicates.

    Args:
        charts: Sequence of Stage-2 ``SelectionChart`` instances.

    Returns:
        Deduplicated list preserving first-seen chart order.

    Raises:
        ValueError: If a duplicate ``(song_key, difficulty)`` has conflicting
            step count, metadata, arrow codes, beat/time arrays, or targets.
    """
    deduped: list[Any] = []
    seen: dict[tuple[str, str], Any] = {}
    n_deduped = 0
    for ch in charts:
        key = (ch.song_key, ch.difficulty)
        prev = seen.get(key)
        if prev is None:
            seen[key] = ch
            deduped.append(ch)
        elif _charts_are_identical(prev, ch):
            n_deduped += 1
        else:
            raise ValueError(
                f"Duplicate chart key {key!r} with conflicting chart data "
                f"(n_steps {ch.n_steps} vs {prev.n_steps})"
            )
    if n_deduped > 0:
        print(
            f"[cache teacher KD] deduplicated {n_deduped} identical duplicate chart(s)",
            flush=True,
        )
    return deduped


def build_ref_meta(
    charts: Sequence[Any],
) -> list[tuple[str, str, int, np.ndarray]]:
    """Build validated ``(song_key, difficulty, n_steps, arrow_codes)`` metadata."""
    ref_meta: list[tuple[str, str, int, np.ndarray]] = []
    seen_keys: set[tuple[str, str]] = set()
    for ch in charts:
        ref_meta.append(
            (
                ch.song_key,
                ch.difficulty,
                int(ch.n_steps),
                np.asarray(ch.arrow_codes, dtype=np.int64).copy(),
            )
        )
        if ch.n_steps == 0:
            continue
        key = (ch.song_key, ch.difficulty)
        if key in seen_keys:
            raise ValueError(
                f"Duplicate chart key {key!r} encountered when caching KD bundle"
            )
        seen_keys.add(key)
    return ref_meta


def trim_host_memory() -> None:
    """Ask glibc to return freed malloc arenas to the OS on Linux hosts."""
    if os.name != "posix":
        return
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def split_shard_waves[T](
    items: Sequence[T],
    step_counts: Sequence[int],
    *,
    n_classes: int = constants.N_ARROW_CLASSES,
    tmp_dir: str | pathlib.Path | None = None,
    max_concurrent_cap: int = MAX_CONCURRENT_LOW_RAM_SHARDS,
) -> list[list[T]]:
    """Partition shard items into waves fitting available temp-disk headroom."""
    if len(items) <= 1:
        return [list(items)] if items else []
    shard_bytes = sum(max(0, int(n)) for n in step_counts) * int(n_classes) * 4
    cap = max(1, int(max_concurrent_cap))
    if shard_bytes <= 0:
        max_concurrent = min(cap, len(items))
    else:
        try:
            free_bytes = int(shutil.disk_usage(tmp_dir or tempfile.gettempdir()).free)
        except OSError:
            max_concurrent = 1
        else:
            max_concurrent = min(cap, max(1, free_bytes // max(1, shard_bytes * 2)))
    return [
        list(items[i : i + max_concurrent])
        for i in range(0, len(items), max_concurrent)
    ]


@contextlib.contextmanager
def disable_aux_disk_cache() -> Iterator[None]:
    """Thread-safely disable Stage-2 aux disk-cache probes/writes via refcount."""
    global _AUX_DISABLE_REFCOUNT, _AUX_DISABLE_PREV
    with _AUX_DISABLE_LOCK:
        if _AUX_DISABLE_REFCOUNT == 0:
            _AUX_DISABLE_PREV = os.environ.get(_AUX_CACHE_ENV_KEY)
            os.environ[_AUX_CACHE_ENV_KEY] = "0"
        _AUX_DISABLE_REFCOUNT += 1
    try:
        yield
    finally:
        with _AUX_DISABLE_LOCK:
            _AUX_DISABLE_REFCOUNT -= 1
            if _AUX_DISABLE_REFCOUNT == 0:
                if _AUX_DISABLE_PREV is None:
                    os.environ.pop(_AUX_CACHE_ENV_KEY, None)
                else:
                    os.environ[_AUX_CACHE_ENV_KEY] = _AUX_DISABLE_PREV
                _AUX_DISABLE_PREV = None


def clear_song_audio_lru_caches(charts: Sequence[Any]) -> None:
    """Clear unique song-audio LRU caches attached to ``charts`` loaders."""
    seen_caches: set[int] = set()
    for ch in charts:
        loader = ch._song_audio_loader
        candidates: list[Any] = []
        raw_cache = getattr(loader, "_song_audio_cache", None)
        if raw_cache is not None:
            candidates.append(raw_cache)
        closure = getattr(loader, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    candidates.append(cell.cell_contents)
                except ValueError:
                    continue
        for obj in candidates:
            if hasattr(obj, "clear") and hasattr(obj, "cached_song_count"):
                oid = id(obj)
                if oid not in seen_caches:
                    seen_caches.add(oid)
                    obj.clear()


def validate_aligned_charts(
    ref_meta: Sequence[tuple[str, str, int, np.ndarray]],
    cur_charts: Sequence[Any],
    model_idx: int,
) -> None:
    """Validate that ``cur_charts`` matches ``ref_meta`` length, step counts, and codes."""
    if len(cur_charts) != len(ref_meta):
        raise ValueError(
            f"Checkpoint {model_idx} loaded {len(cur_charts)} charts vs "
            f"checkpoint 0's {len(ref_meta)}"
        )
    for c_idx, ((ref_song, _ref_diff, ref_steps, ref_codes), c_cur) in enumerate(
        zip(ref_meta, cur_charts, strict=True)
    ):
        if c_cur.n_steps != ref_steps or not np.array_equal(
            ref_codes, c_cur.arrow_codes
        ):
            raise ValueError(
                f"Chart mismatch at index {c_idx} between checkpoint 0 "
                f"({ref_song}) and checkpoint {model_idx} ({c_cur.song_key})"
            )


def validate_cache_params(
    top_k: int,
    temperature: float,
    blend_mode: str,
    valid_blend_modes: Sequence[str],
    n_checkpoints: int,
    shard_output_paths: Sequence[str | pathlib.Path] | None,
) -> tuple[int, float]:
    """Validate scalar caching parameters and shard path arity."""
    k_val = int(top_k)
    if not 1 <= k_val <= constants.N_ARROW_CLASSES:
        raise ValueError(
            f"top_k must be in [1, {constants.N_ARROW_CLASSES}], got {top_k}"
        )
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if blend_mode not in valid_blend_modes:
        raise ValueError(
            f"blend_mode must be in {valid_blend_modes}, got {blend_mode!r}"
        )
    if shard_output_paths is not None and len(shard_output_paths) != n_checkpoints:
        raise ValueError(
            f"shard_output_paths length ({len(shard_output_paths)}) must match "
            f"checkpoint_paths length ({n_checkpoints})"
        )
    return k_val, temp


def flush_shard_wave(
    wave: Sequence[Any],
    per_model_handles: dict[int, LogitsAccumulator],
    shard_output_paths: Sequence[str | pathlib.Path],
    ref_meta: Sequence[tuple[str, str, int, np.ndarray]],
    *,
    dataset_config_path: str | pathlib.Path,
    collect_manifests_fn: Callable[[Any], list[str]],
    pack_fn: Callable[..., tuple[int, dict[str, float]]],
    micro_fn: Callable[[dict[str, float]], dict[str, float]],
    on_shard_written: Callable[[int, pathlib.Path, dict[str, Any]], None] | None,
    blend_mode: str,
    k4_tta: bool,
    amp_label: str,
    batch_size: int,
    ddcl_batch_size: int,
    ddcl_target_steps: int,
    split: str,
    top_k: int,
    temperature: float,
) -> None:
    """Pack/write each shard in ``wave``, close its accumulator, and invoke callback."""
    cfg_s = str(dataset_config_path).strip()
    cfg_items = [cfg_s] if cfg_s else []
    for m_idx, ckpt_m, _, _, eff_ds_m, _, _ in wave:
        s_manifests = list(dict.fromkeys([*cfg_items, *collect_manifests_fn(eff_ds_m)]))
        shard_p = pathlib.Path(shard_output_paths[m_idx])
        shard_handle = per_model_handles.pop(m_idx)
        try:
            n_ent, s_tot = pack_fn(
                shard_p,
                ref_meta,
                shard_handle.views,
                blend_mode=blend_mode,
                top_k=top_k,
                temperature=temperature,
                k4_tta=k4_tta,
                source_manifests=s_manifests,
            )
        finally:
            shard_handle.close()
        if on_shard_written is not None:
            on_shard_written(
                m_idx,
                shard_p,
                {
                    "output_path": str(shard_p),
                    "bytes": int(shard_p.stat().st_size),
                    "checkpoints": [str(ckpt_m)],
                    "weights": [1.0],
                    "blend_mode": blend_mode,
                    "k4_tta": bool(k4_tta),
                    "amp": amp_label,
                    "batch_size": max(1, int(batch_size)),
                    "ddcl_batch_size": max(1, int(ddcl_batch_size)),
                    "ddcl_target_steps": int(ddcl_target_steps),
                    "split": split,
                    "top_k": int(top_k),
                    "temperature": float(temperature),
                    "n_charts": int(n_ent),
                    "n_steps": int(s_tot["n_steps"]),
                    "teacher_micro": micro_fn(s_tot),
                    "source_manifests": s_manifests,
                },
            )


__all__ = [
    "MAX_CONCURRENT_LOW_RAM_SHARDS",
    "MEMMAP_THRESHOLD_BYTES",
    "LogitsAccumulator",
    "NpzBundleStreamWriter",
    "allocate_logits_accumulator",
    "build_ref_meta",
    "build_teacher_bundle_meta",
    "clear_song_audio_lru_caches",
    "deduplicate_identical_charts",
    "disable_aux_disk_cache",
    "flush_shard_wave",
    "split_shard_waves",
    "trim_host_memory",
    "validate_aligned_charts",
    "validate_cache_params",
]
