"""Randomized Stage-1 chart PyTorch Dataset and DataLoader builders."""

from __future__ import annotations

import concurrent.futures
import pathlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import torch
from torch.utils import data

from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.datasets import packing, prefetch

__all__ = [
    "ItgptRandomChartDataset",
    "batch_generator",
    "build_dataloader",
]


_SONG_LOOKAHEAD_LIMIT = 4


class ItgptRandomChartDataset(data.IterableDataset[tuple[Any, ...]]):
    """Infinite PyTorch iterable dataset sampling padded chart batches per step.

    When ``batch_size == 1``, matches :func:`stepcovnet.stage1.datasets.batch_generator`
    exactly so each step draws uniformly at random with replacement from
    ``charts``. When ``batch_size > 1``, uses length-bucketing so charts in a
    batch share similar lengths and pads to the batch max multiple of 64 (or
    matching static ``pad_buckets``), capped at ``max_beats``, while keeping
    every chart's marginal sampling probability uniform.

    Args:
        charts: Non-empty list of loaded charts.
        max_beats: Padded beat length cap.
        seed: Base NumPy RNG seed.
        batch_size: Charts per yielded batch (``>= 1``).
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"``).
        include_hold_targets: Include ``hold_slots`` 4th tensor per batch.
        include_hold_context_targets: Emit 4-channel
            ``[hold_start, hold_end, active_hold, jump]`` ``hold_slots``.
        include_subslot_offsets: Include ``inputs["_subslot_offsets"]`` targets.
        pad_buckets: Optional static pad bucket lengths (e.g. for TPU).
        pad_align: Positive beat multiple when ``pad_buckets`` is omitted
            (default ``constants.CHUNK_ALIGN == 64``).
        bucket_width: Optional bucket width in beats when ``pad_buckets`` is
            omitted (defaults to ``pad_align`` for tightest aligned bucketing).
        teacher_probs_per_chart: Optional sequence aligned with ``charts``
            holding per-chart cached teacher probabilities for Stage-1 KD.
        song_locality_songs: Optional working-set song block size (``> 0``) to
            keep shuffled songs resident in a bounded lazy-MERT cache window
            before advancing to the next block (``0`` disables).
        chart_weights: Optional non-negative per-chart sampling weights aligned
            with ``charts`` (``None`` uses uniform sampling).

    Raises:
        ValueError: If ``charts`` is empty, ``batch_size < 1``,
            ``song_locality_songs < 0``, ``teacher_probs_per_chart`` length
            mismatches ``charts``, ``chart_weights`` is invalid, or
            ``difficulty_source`` is invalid.
    """

    def __init__(
        self,
        charts: list[ddcl_datasets.DdclChart],
        *,
        max_beats: int,
        seed: int,
        batch_size: int = 1,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        include_hold_targets: bool = False,
        include_hold_context_targets: bool = False,
        include_subslot_offsets: bool = False,
        include_hold_dur_targets: bool = False,
        pad_buckets: Sequence[int] | None = None,
        pad_align: int = constants.CHUNK_ALIGN,
        bucket_width: int | None = None,
        teacher_probs_per_chart: Sequence[np.ndarray | None] | None = None,
        song_locality_songs: int = 0,
        song_locality_repeats: int = 1,
        chart_weights: Sequence[float] | np.ndarray | None = None,
        reuse_audio_buffers: bool = False,
        pin_audio_buffers: bool = False,
        max_pinned_audio_bytes: int | None = None,
    ) -> None:
        super().__init__()
        if not charts:
            raise ValueError("charts must be non-empty")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if int(song_locality_songs) < 0:
            raise ValueError(
                f"song_locality_songs must be >= 0, got {song_locality_songs}"
            )
        if int(song_locality_repeats) < 1:
            raise ValueError(
                f"song_locality_repeats must be >= 1, got {song_locality_repeats}"
            )
        if difficulty_source not in constants.DIFFICULTY_SOURCES:
            raise ValueError(
                "difficulty_source must be one of "
                f"{constants.DIFFICULTY_SOURCES}, got {difficulty_source!r}"
            )
        if teacher_probs_per_chart is not None and len(teacher_probs_per_chart) != len(
            charts
        ):
            raise ValueError(
                f"teacher_probs_per_chart length ({len(teacher_probs_per_chart)}) "
                f"!= charts length ({len(charts)})"
            )
        self.charts = charts
        self.max_beats = int(max_beats)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.difficulty_source = str(difficulty_source)
        self.include_hold_targets = bool(include_hold_targets)
        self.include_hold_context_targets = bool(include_hold_context_targets)
        self.include_subslot_offsets = bool(include_subslot_offsets)
        self.include_hold_dur_targets = bool(include_hold_dur_targets)
        if int(pad_align) < 1:
            raise ValueError(f"pad_align must be >= 1, got {pad_align}")
        resolved_bw = int(pad_align) if bucket_width is None else int(bucket_width)
        if resolved_bw < 1:
            raise ValueError(f"bucket_width must be >= 1, got {bucket_width}")
        self.pad_buckets = tuple(int(b) for b in pad_buckets) if pad_buckets else None
        self.pad_align = int(pad_align)
        self.bucket_width = resolved_bw
        self.teacher_probs_per_chart = (
            list(teacher_probs_per_chart)
            if teacher_probs_per_chart is not None
            else None
        )
        self.song_locality_songs = int(song_locality_songs)
        self.song_locality_repeats = int(song_locality_repeats)
        self.reuse_audio_buffers = bool(reuse_audio_buffers)
        self.pin_audio_buffers = bool(pin_audio_buffers)
        self.max_pinned_audio_bytes = (
            max(0, int(max_pinned_audio_bytes))
            if max_pinned_audio_bytes is not None
            else None
        )
        self._audio_ring: list[np.ndarray | torch.Tensor | None] = [None, None]
        self._audio_ring_slot: int = 0
        self._chart_weights: np.ndarray | None = None
        self._chart_cdf: np.ndarray | None = None
        if chart_weights is not None:
            weights_arr = np.asarray(chart_weights, dtype=np.float64)
            if weights_arr.ndim != 1 or len(weights_arr) != len(self.charts):
                raise ValueError(
                    f"chart_weights must be 1D with length {len(self.charts)}, "
                    f"got shape {weights_arr.shape}"
                )
            if not np.all(np.isfinite(weights_arr)) or np.any(weights_arr < 0.0):
                raise ValueError("chart_weights must be finite and non-negative")
            total_w = float(weights_arr.sum())
            if total_w <= 0.0:
                raise ValueError("chart_weights must have positive sum")
            self._chart_weights = weights_arr
            probs_arr = weights_arr / total_w
            cdf = np.cumsum(probs_arr)
            cdf[-1] = 1.0
            self._chart_cdf = cdf
        self._padded_lengths = [
            packing.pad_length(
                chart.n_beats,
                self.max_beats,
                pad_buckets=self.pad_buckets,
                pad_align=self.pad_align,
            )
            for chart in self.charts
        ]
        self._max_padded_beats = max(self._padded_lengths, default=0)
        self._buckets: list[list[int]] = []
        self._bucket_cdfs: list[np.ndarray | None] = []
        self._chart_to_bucket: list[int] = []
        if self.batch_size > 1:
            grouped: dict[int, list[int]] = {}
            for idx, padded_len in enumerate(self._padded_lengths):
                key = (
                    padded_len
                    if self.pad_buckets is not None
                    or self.bucket_width <= self.pad_align
                    else (padded_len + self.bucket_width - 1) // self.bucket_width
                )
                grouped.setdefault(key, []).append(idx)
            self._chart_to_bucket = [0] * len(self.charts)
            for bucket_id, key in enumerate(sorted(grouped)):
                indices = grouped[key]
                self._buckets.append(indices)
                if self._chart_weights is not None:
                    b_w = self._chart_weights[indices]
                    b_sum = float(b_w.sum())
                    if b_sum > 0.0:
                        b_cdf = np.cumsum(b_w / b_sum)
                        b_cdf[-1] = 1.0
                        self._bucket_cdfs.append(b_cdf)
                    else:
                        self._bucket_cdfs.append(None)
                else:
                    self._bucket_cdfs.append(None)
                for idx in indices:
                    self._chart_to_bucket[idx] = bucket_id
        self._song_groups: list[list[int]] = []
        self._song_probs: np.ndarray | None = None
        self._song_mean_w_by_chart: np.ndarray | None = None
        if self.song_locality_songs > 0:
            song_grouped: dict[str, list[int]] = {}
            for idx, chart in enumerate(self.charts):
                song_grouped.setdefault(chart.song_key, []).append(idx)
            self._song_groups = list(song_grouped.values())
            if self._chart_weights is not None and self._song_groups:
                song_means = np.array(
                    [
                        float(np.mean(self._chart_weights[grp]))
                        for grp in self._song_groups
                    ],
                    dtype=np.float64,
                )
                mean_sum = float(song_means.sum())
                self._song_probs = song_means / mean_sum
                mean_by_chart = np.ones((len(self.charts),), dtype=np.float64)
                for grp, s_mean in zip(self._song_groups, song_means, strict=True):
                    if s_mean > 0.0:
                        for idx in grp:
                            mean_by_chart[idx] = s_mean
                self._song_mean_w_by_chart = mean_by_chart

    def _pack_indices(
        self,
        indices: Sequence[int],
        *,
        padded_beats: int | None = None,
        copy_executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> tuple[Any, ...]:
        batch_charts = [self.charts[i] for i in indices]
        t_probs = (
            [self.teacher_probs_per_chart[i] for i in indices]
            if self.teacher_probs_per_chart is not None
            else None
        )
        audio_buf: np.ndarray | torch.Tensor | None = None
        if self.reuse_audio_buffers and batch_charts:
            eff_padded = (
                int(padded_beats)
                if padded_beats is not None
                else max(
                    packing.pad_length(
                        ch.n_beats,
                        self.max_beats,
                        pad_buckets=self.pad_buckets,
                        pad_align=self.pad_align,
                    )
                    for ch in batch_charts
                )
            )
            first_audio = batch_charts[0].beat_audio
            per_beat_bytes = int(np.prod(first_audio.shape[1:])) * int(
                first_audio.dtype.itemsize
            )
            need_bytes = len(batch_charts) * eff_padded * per_beat_bytes
            if need_bytes > 0:
                slot = self._audio_ring_slot
                self._audio_ring_slot ^= 1
                buf = self._audio_ring[slot]
                buf_bytes = (
                    int(buf.numel())
                    if isinstance(buf, torch.Tensor)
                    else (int(buf.nbytes) if buf is not None else 0)
                )
                if buf is None or buf_bytes < need_bytes:
                    # Release the previous buffer before allocating so PyTorch's
                    # CachingHostAllocator never retains duplicate live slabs,
                    # and pre-size pinned ring slots once to the corpus ceiling
                    # to avoid leaking every intermediate power-of-2 size class.
                    self._audio_ring[slot] = None
                    buf = None
                    alloc_bytes = need_bytes
                    if self.pin_audio_buffers and self._max_padded_beats > 0:
                        alloc_bytes = max(
                            need_bytes,
                            self.batch_size * self._max_padded_beats * per_beat_bytes,
                        )
                    within_pin_cap = (
                        self.max_pinned_audio_bytes is None
                        or alloc_bytes <= self.max_pinned_audio_bytes
                    )
                    new_buf: np.ndarray | torch.Tensor
                    if (
                        self.pin_audio_buffers
                        and within_pin_cap
                        and torch.cuda.is_available()
                    ):
                        try:
                            new_buf = torch.empty(
                                alloc_bytes, dtype=torch.uint8, pin_memory=True
                            )
                        except RuntimeError:
                            self.pin_audio_buffers = False
                            new_buf = np.empty(need_bytes, dtype=np.uint8)
                    else:
                        new_buf = np.empty(need_bytes, dtype=np.uint8)
                    self._audio_ring[slot] = new_buf
                    buf = new_buf
                audio_buf = buf
        return packing.pack_charts_tensors(
            batch_charts,
            max_beats=self.max_beats,
            padded_beats=padded_beats,
            difficulty_source=self.difficulty_source,
            include_hold_targets=self.include_hold_targets,
            include_hold_context_targets=self.include_hold_context_targets,
            include_subslot_offsets=self.include_subslot_offsets,
            include_hold_dur_targets=self.include_hold_dur_targets,
            pad_buckets=self.pad_buckets if padded_beats is None else None,
            pad_align=self.pad_align,
            teacher_probs=t_probs,
            audio_buffer=audio_buf,
            copy_executor=copy_executor,
        )

    def _build_locality_block_batches(
        self,
        block_indices: list[int],
        rng: np.random.Generator,
    ) -> list[list[int]]:
        """Build length-bucketed batches inside one song working-set block."""
        if self._chart_weights is not None and block_indices:
            if self._song_mean_w_by_chart is not None:
                rel_w = np.array(
                    [
                        self._chart_weights[idx] / self._song_mean_w_by_chart[idx]
                        for idx in block_indices
                    ],
                    dtype=np.float64,
                )
            else:
                rel_w = self._chart_weights[block_indices]
            rel_sum = float(rel_w.sum())
            if rel_sum > 0.0:
                drawn = rng.choice(
                    block_indices,
                    size=len(block_indices),
                    replace=True,
                    p=rel_w / rel_sum,
                )
                block_indices = [int(x) for x in drawn]
        if self.batch_size == 1:
            order = rng.permutation(len(block_indices))
            return [[block_indices[int(pos)]] for pos in order]

        block_buckets: dict[int, list[int]] = {}
        for idx in block_indices:
            block_buckets.setdefault(self._chart_to_bucket[idx], []).append(idx)

        bucket_groups = [block_buckets[k] for k in sorted(block_buckets)]
        if self.pad_buckets is None and len(bucket_groups) > 1:
            # Merge undersized tail buckets with adjacent length buckets so
            # batches avoid duplicate rows while keeping E[count_i] = 1.0 exact.
            merged: list[list[int]] = []
            carry: list[int] = []
            for grp in bucket_groups:
                cur = carry + grp
                if len(cur) < self.batch_size:
                    carry = cur
                else:
                    merged.append(cur)
                    carry = []
            if carry:
                if merged:
                    merged[-1].extend(carry)
                else:
                    merged.append(carry)
            bucket_groups = merged

        batches: list[list[int]] = []
        for bucket_indices in bucket_groups:
            shuffled = [
                bucket_indices[int(pos)] for pos in rng.permutation(len(bucket_indices))
            ]
            n_full = len(shuffled) // self.batch_size
            for b_idx in range(n_full):
                start = b_idx * self.batch_size
                batches.append(shuffled[start : start + self.batch_size])
            rem = len(shuffled) % self.batch_size
            if rem > 0 and float(rng.random()) < (float(rem) / float(self.batch_size)):
                tail = shuffled[-rem:]
                needed = self.batch_size - rem
                if len(shuffled) >= self.batch_size:
                    pool = shuffled[:-rem]
                    extra = rng.choice(pool, size=needed, replace=False)
                else:
                    extra = rng.choice(shuffled, size=needed, replace=True)
                batches.append(tail + [int(x) for x in extra])

        if not batches:
            largest = max(block_buckets.values(), key=len)
            chosen = rng.choice(largest, size=self.batch_size, replace=True)
            batches.append([int(x) for x in chosen])

        batch_order = rng.permutation(len(batches))
        return [batches[int(pos)] for pos in batch_order]

    def _iter_locality_blocks(
        self,
        rng: np.random.Generator,
    ) -> Iterator[list[list[int]]]:
        """Yield shuffled block batch schedules in exact RNG call order."""
        n_songs = len(self._song_groups)
        block_size = min(self.song_locality_songs, n_songs)
        n_blocks = max(1, (n_songs + block_size - 1) // block_size)
        while True:
            if self._song_probs is not None:
                song_perm = rng.choice(
                    n_songs, size=n_songs, replace=True, p=self._song_probs
                )
            else:
                song_perm = rng.permutation(n_songs)
            for block_song_ids in np.array_split(song_perm, n_blocks):
                block_indices = [
                    idx for sid in block_song_ids for idx in self._song_groups[int(sid)]
                ]
                if self.song_locality_repeats == 1:
                    yield self._build_locality_block_batches(block_indices, rng)
                else:
                    block_batches: list[list[int]] = []
                    for _ in range(self.song_locality_repeats):
                        block_batches.extend(
                            self._build_locality_block_batches(block_indices, rng)
                        )
                    yield block_batches

    def _collect_block_song_reps(
        self,
        batches: Sequence[Sequence[int]],
    ) -> list[
        tuple[
            str,
            ddcl_datasets.DdclChart,
            ddcl_dataset_cache.LazyMertBeatCache | None,
            pathlib.Path | None,
        ]
    ]:
        """Return ordered unique ``(song_key, longest_chart, cache, ssd_path)``."""
        reps: dict[
            str,
            tuple[
                ddcl_datasets.DdclChart,
                ddcl_dataset_cache.LazyMertBeatCache | None,
                pathlib.Path | None,
            ],
        ] = {}
        for batch in batches:
            for idx in batch:
                ch = self.charts[idx]
                cache, pk, ssd_path, _ = ddcl_dataset_cache.extract_lazy_chart_meta(ch)
                prev = reps.get(pk)
                if prev is None or ch.n_beats > prev[0].n_beats:
                    reps[pk] = (ch, cache, ssd_path)
        return [(pk, ch, cache, ssd_path) for pk, (ch, cache, ssd_path) in reps.items()]

    def _schedule_lookahead_songs(
        self,
        executor: concurrent.futures.ThreadPoolExecutor,
        in_flight: dict[str, concurrent.futures.Future[None]],
        *,
        curr_remaining_batches: Sequence[Sequence[int]],
        next_batches: Sequence[Sequence[int]],
        warmed_block_keys: set[str],
        warmed_next_keys: set[str],
        advised_next: set[str],
        allow_next_block_load: bool,
        lookahead_limit: int = _SONG_LOOKAHEAD_LIMIT,
        curr_reps: Sequence[
            tuple[
                str,
                ddcl_datasets.DdclChart,
                ddcl_dataset_cache.LazyMertBeatCache | None,
                pathlib.Path | None,
            ]
        ]
        | None = None,
        next_reps: Sequence[
            tuple[
                str,
                ddcl_datasets.DdclChart,
                ddcl_dataset_cache.LazyMertBeatCache | None,
                pathlib.Path | None,
            ]
        ]
        | None = None,
        protected_keys: frozenset[str] | None = None,
    ) -> None:
        """Queue up to ``lookahead_limit`` cold songs without thrashing LRU."""
        limit = max(1, int(lookahead_limit))
        for pk in [k for k, fut in in_flight.items() if fut.done()]:
            in_flight.pop(pk).result()

        resolved_curr_reps = (
            curr_reps
            if curr_reps is not None
            else self._collect_block_song_reps(curr_remaining_batches)
        )
        resolved_protected = (
            protected_keys
            if protected_keys is not None
            else frozenset(pk for pk, _, _, _ in resolved_curr_reps)
        )

        for pk, rep_ch, rep_cache, _ in resolved_curr_reps:
            if pk not in resolved_protected:
                continue
            if len(in_flight) >= limit:
                return
            if pk in in_flight or prefetch.is_song_warm(
                rep_cache, pk, warmed_block_keys
            ):
                continue
            in_flight[pk] = executor.submit(prefetch.warm_chart_song, rep_ch)
            warmed_block_keys.add(pk)

        if len(in_flight) >= limit:
            return

        resolved_next_reps = (
            next_reps
            if next_reps is not None
            else self._collect_block_song_reps(next_batches)
        )
        for pk_next, rep_ch_next, rep_cache_next, ssd_path in resolved_next_reps:
            if pk_next in resolved_protected:
                continue
            if len(advised_next) < limit and pk_next not in advised_next:
                if ssd_path is not None and ssd_path.is_file():
                    ddcl_dataset_cache.advise_file_willneed(ssd_path)
                advised_next.add(pk_next)
            if not allow_next_block_load:
                continue
            if rep_cache_next is None and resolved_protected:
                continue
            if len(in_flight) >= limit:
                break
            if pk_next in in_flight or prefetch.is_song_warm(
                rep_cache_next, pk_next, warmed_next_keys
            ):
                continue
            cache_cap = (
                rep_cache_next.max_songs
                if rep_cache_next is not None
                else self.song_locality_songs
            )
            queued_next = {k for k in in_flight if k not in resolved_protected}
            already_warmed_next = {
                k for k in warmed_next_keys if k not in resolved_protected
            }
            occupied = len(resolved_protected) + len(queued_next | already_warmed_next)
            if occupied >= cache_cap:
                continue
            keep_keys = frozenset(
                resolved_protected | queued_next | already_warmed_next
            )
            in_flight[pk_next] = executor.submit(
                prefetch.warm_chart_song, rep_ch_next, protected_keys=keep_keys
            )
            warmed_next_keys.add(pk_next)

    def _pack_batch_with_overlap(
        self,
        indices: Sequence[int],
        executor: concurrent.futures.ThreadPoolExecutor,
        in_flight: dict[str, concurrent.futures.Future[None]],
        warmed_block_keys: set[str],
        *,
        copy_executor: concurrent.futures.ThreadPoolExecutor | None = None,
        on_ready_to_pack: Callable[[], None] | None = None,
    ) -> tuple[Any, ...]:
        """Materialize ``indices`` overlapping multi-song cold loads, then pack."""
        if len(indices) > 1:
            for idx in indices[1:]:
                ch = self.charts[idx]
                ch_cache, pk, _, _ = ddcl_dataset_cache.extract_lazy_chart_meta(ch)
                if pk not in in_flight and not prefetch.is_song_warm(
                    ch_cache, pk, warmed_block_keys
                ):
                    in_flight[pk] = executor.submit(prefetch.warm_chart_song, ch)
        if on_ready_to_pack is not None:
            on_ready_to_pack()
        first_ch = self.charts[indices[0]]
        _, first_pk, _, _ = ddcl_dataset_cache.extract_lazy_chart_meta(first_ch)
        first_fut = in_flight.pop(first_pk, None)
        if first_fut is not None:
            first_fut.result()
        else:
            _ = first_ch.beat_audio
        warmed_block_keys.add(first_pk)
        for idx in indices[1:]:
            _, pk, _, _ = ddcl_dataset_cache.extract_lazy_chart_meta(self.charts[idx])
            fut = in_flight.pop(pk, None)
            if fut is not None:
                fut.result()
            warmed_block_keys.add(pk)
        if self.batch_size == 1:
            return self._pack_indices(indices, copy_executor=copy_executor)
        batch_padded = max(self._padded_lengths[i] for i in indices)
        return self._pack_indices(
            indices, padded_beats=batch_padded, copy_executor=copy_executor
        )

    def _iter_song_locality(
        self,
        rng: np.random.Generator,
    ) -> Iterator[tuple[Any, ...]]:
        """Yield batches grouped by shuffled song working-set blocks."""
        block_gen = self._iter_locality_blocks(rng)
        if not any(prefetch.is_lazy_chart(chart) for chart in self.charts):
            while True:
                block_batches = next(block_gen)
                for indices in block_batches:
                    if self.batch_size == 1:
                        yield self._pack_indices(indices)
                    else:
                        batch_padded = max(self._padded_lengths[i] for i in indices)
                        yield self._pack_indices(indices, padded_beats=batch_padded)
        else:
            curr_batches = next(block_gen)
            next_batches = next(block_gen)
            in_flight: dict[str, concurrent.futures.Future[None]] = {}
            warmed_block_keys: set[str] = set()
            warmed_next_keys: set[str] = set()
            advised_next: set[str] = set()
            prefetch_workers = prefetch.resolve_song_prefetch_workers(self.batch_size)
            lookahead_limit = max(24, prefetch_workers * 6)
            executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=prefetch_workers,
                thread_name_prefix="itgpt-song-prefetch",
            )
            # Keep in-RAM batch memcpy isolated from slow SSD lookahead I/O so
            # warm batches never head-of-line block behind queued next-block loads.
            copy_executor = (
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(4, self.batch_size),
                    thread_name_prefix="itgpt-batch-copy",
                )
                if self.batch_size > 1
                else None
            )
            try:
                chart_pks: dict[int, str] = {}

                def _chart_pk(chart_idx: int) -> str:
                    pk = chart_pks.get(chart_idx)
                    if pk is None:
                        _, pk, _, _ = ddcl_dataset_cache.extract_lazy_chart_meta(
                            self.charts[chart_idx]
                        )
                        chart_pks[chart_idx] = pk
                    return pk

                def _build_remaining_counts(
                    batches: Sequence[Sequence[int]],
                ) -> dict[str, int]:
                    counts: dict[str, int] = {}
                    for batch in batches:
                        for idx in batch:
                            pk = _chart_pk(idx)
                            counts[pk] = counts.get(pk, 0) + 1
                    return counts

                curr_reps = self._collect_block_song_reps(curr_batches)
                next_reps = self._collect_block_song_reps(next_batches)
                remaining_counts = _build_remaining_counts(curr_batches)
                self._schedule_lookahead_songs(
                    executor,
                    in_flight,
                    curr_remaining_batches=curr_batches,
                    next_batches=next_batches,
                    warmed_block_keys=warmed_block_keys,
                    warmed_next_keys=warmed_next_keys,
                    advised_next=advised_next,
                    allow_next_block_load=True,
                    lookahead_limit=lookahead_limit,
                    curr_reps=curr_reps,
                    next_reps=next_reps,
                    protected_keys=frozenset(remaining_counts),
                )
                while True:
                    n_curr = len(curr_batches)
                    for b_idx, indices in enumerate(curr_batches):
                        has_after = b_idx + 1 < n_curr
                        step_protected = frozenset(remaining_counts)

                        def _schedule_ahead(
                            _curr_r: Sequence[Any] = curr_reps,
                            _next_r: Sequence[Any] = next_reps,
                            _prot: frozenset[str] = step_protected,
                            _wb: set[str] = warmed_block_keys,
                            _wn: set[str] = warmed_next_keys,
                            _lim: int = lookahead_limit,
                        ) -> None:
                            self._schedule_lookahead_songs(
                                executor,
                                in_flight,
                                curr_remaining_batches=(),
                                next_batches=(),
                                warmed_block_keys=_wb,
                                warmed_next_keys=_wn,
                                advised_next=advised_next,
                                allow_next_block_load=True,
                                lookahead_limit=_lim,
                                curr_reps=_curr_r,
                                next_reps=_next_r,
                                protected_keys=_prot,
                            )

                        packed = self._pack_batch_with_overlap(
                            indices,
                            executor,
                            in_flight,
                            warmed_block_keys,
                            copy_executor=copy_executor,
                            on_ready_to_pack=_schedule_ahead if has_after else None,
                        )
                        for idx in indices:
                            pk = _chart_pk(idx)
                            rem_c = remaining_counts.get(pk, 0) - 1
                            if rem_c <= 0:
                                remaining_counts.pop(pk, None)
                            else:
                                remaining_counts[pk] = rem_c
                        if not has_after:
                            self._schedule_lookahead_songs(
                                executor,
                                in_flight,
                                curr_remaining_batches=(),
                                next_batches=(),
                                warmed_block_keys=warmed_block_keys,
                                warmed_next_keys=warmed_next_keys,
                                advised_next=advised_next,
                                allow_next_block_load=True,
                                lookahead_limit=lookahead_limit,
                                curr_reps=(),
                                next_reps=next_reps,
                                protected_keys=frozenset(),
                            )
                        yield packed
                    curr_batches = next_batches
                    curr_reps = next_reps
                    next_batches = next(block_gen)
                    next_reps = self._collect_block_song_reps(next_batches)
                    remaining_counts = _build_remaining_counts(curr_batches)
                    warmed_block_keys = warmed_next_keys
                    warmed_next_keys = set()
                    advised_next.clear()
            finally:
                for fut in in_flight.values():
                    fut.cancel()
                executor.shutdown(wait=True, cancel_futures=True)
                if copy_executor is not None:
                    copy_executor.shutdown(wait=True, cancel_futures=True)

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        """Yield packed chart batches indefinitely.

        Yields:
            Packed ``(inputs_dict, slots_tensor, beat_mask_tensor[, hold_slots])``.
        """
        worker_info = torch.utils.data.get_worker_info()
        worker_offset = 0 if worker_info is None else int(worker_info.id) + 1
        rng = np.random.default_rng(self.seed + worker_offset * 100003)
        if self.song_locality_songs > 0:
            yield from self._iter_song_locality(rng)
        else:
            n_charts = len(self.charts)
            if self.batch_size == 1:
                while True:
                    if self._chart_cdf is not None:
                        chart_idx = min(
                            int(
                                np.searchsorted(
                                    self._chart_cdf, rng.random(), side="right"
                                )
                            ),
                            n_charts - 1,
                        )
                    else:
                        chart_idx = int(rng.integers(0, n_charts))
                    yield self._pack_indices([chart_idx])
            while True:
                if self._chart_cdf is not None:
                    anchor = min(
                        int(
                            np.searchsorted(self._chart_cdf, rng.random(), side="right")
                        ),
                        n_charts - 1,
                    )
                    bucket_id = self._chart_to_bucket[anchor]
                    bucket = self._buckets[bucket_id]
                    b_cdf = self._bucket_cdfs[bucket_id]
                    if b_cdf is not None:
                        u = rng.random(size=self.batch_size - 1)
                        other_offsets = np.minimum(
                            np.searchsorted(b_cdf, u, side="right"),
                            len(bucket) - 1,
                        )
                    else:
                        other_offsets = rng.integers(
                            0, len(bucket), size=self.batch_size - 1
                        )
                else:
                    anchor = int(rng.integers(0, n_charts))
                    bucket = self._buckets[self._chart_to_bucket[anchor]]
                    other_offsets = rng.integers(
                        0, len(bucket), size=self.batch_size - 1
                    )
                indices = [anchor, *(bucket[int(offset)] for offset in other_offsets)]
                batch_padded = max(self._padded_lengths[i] for i in indices)
                yield self._pack_indices(indices, padded_beats=batch_padded)


def build_dataloader(
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    seed: int,
    batch_size: int = 1,
    pin_memory: bool = False,
    num_workers: int = 0,
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
    include_hold_targets: bool = False,
    include_hold_context_targets: bool = False,
    include_subslot_offsets: bool = False,
    include_hold_dur_targets: bool = False,
    pad_buckets: Sequence[int] | None = None,
    pad_align: int = constants.CHUNK_ALIGN,
    bucket_width: int | None = None,
    teacher_probs_per_chart: Sequence[np.ndarray | None] | None = None,
    song_locality_songs: int = 0,
    song_locality_repeats: int = 1,
    chart_weights: Sequence[float] | np.ndarray | None = None,
    reuse_audio_buffers: bool = False,
    pin_audio_buffers: bool = False,
    max_pinned_audio_bytes: int | None = None,
) -> data.DataLoader:
    """Build a PyTorch :class:`data.DataLoader` yielding pre-batched chart tuples.

    Args:
        charts: Loaded split (non-empty).
        max_beats: Padded beat length cap.
        seed: Base RNG seed.
        batch_size: Charts per step (``1`` preserves single-chart packing;
            ``> 1`` uses length-bucketed batching).
        pin_memory: Whether to pin CPU host memory for faster CUDA transfers.
        num_workers: Subprocess worker count (``0`` loads on the main process).
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"``).
        include_hold_targets: When True, include ``hold_slots`` targets.
        include_hold_context_targets: When True, emit 4-channel
            ``[hold_start, hold_end, active_hold, jump]`` ``hold_slots``.
        include_subslot_offsets: When True, include ``inputs["_subslot_offsets"]``
            continuous sub-slot offset targets.
        pad_buckets: Optional static pad bucket lengths (e.g. for TPU).
        pad_align: Positive beat multiple when ``pad_buckets`` is omitted
            (default ``constants.CHUNK_ALIGN == 64``).
        bucket_width: Optional bucket width in beats when ``pad_buckets`` is
            omitted (defaults to ``pad_align``).
        teacher_probs_per_chart: Optional per-chart teacher probability list
            aligned with ``charts`` for Stage-1 KD.
        song_locality_songs: Optional working-set song block size (``> 0``) to
            bound lazy-MERT cache eviction across epochs.
        chart_weights: Optional non-negative per-chart sampling weights aligned
            with ``charts`` (``None`` uses uniform sampling).

    Returns:
        Configured :class:`data.DataLoader` (``batch_size=None`` because charts are
        already packed with leading batch axis and have dynamic/bucketed lengths).

    Raises:
        ValueError: If ``num_workers`` is negative, ``song_locality_songs < 0``,
            or ``batch_size < 1``.
    """
    workers = int(num_workers)
    if workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    dataset = ItgptRandomChartDataset(
        charts,
        max_beats=max_beats,
        seed=seed,
        batch_size=batch_size,
        difficulty_source=difficulty_source,
        include_hold_targets=include_hold_targets,
        include_hold_context_targets=include_hold_context_targets,
        include_subslot_offsets=include_subslot_offsets,
        include_hold_dur_targets=include_hold_dur_targets,
        pad_buckets=pad_buckets,
        pad_align=pad_align,
        bucket_width=bucket_width,
        teacher_probs_per_chart=teacher_probs_per_chart,
        song_locality_songs=song_locality_songs,
        song_locality_repeats=song_locality_repeats,
        chart_weights=chart_weights,
        reuse_audio_buffers=reuse_audio_buffers,
        pin_audio_buffers=pin_audio_buffers,
        max_pinned_audio_bytes=max_pinned_audio_bytes,
    )
    if workers > 0:
        return data.DataLoader(
            dataset,
            batch_size=None,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=True,
            prefetch_factor=2,
        )
    return data.DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
        pin_memory=pin_memory,
    )


def batch_generator(
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    seed: int,
) -> Iterator[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]]:
    """Infinite NumPy generator of one padded chart per step.

    Args:
        charts: Loaded split.
        max_beats: Pad cap.
        seed: RNG seed.

    Yields:
        tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
            Packed ``(inputs, slots, beat_mask)`` arrays.
    """
    rng = np.random.default_rng(seed)
    while True:
        chart = charts[int(rng.integers(0, len(charts)))]
        yield packing.pack_chart(chart, max_beats=max_beats)
