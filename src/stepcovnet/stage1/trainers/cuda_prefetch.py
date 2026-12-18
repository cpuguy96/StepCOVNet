"""Double-buffered pinned-slab asynchronous CUDA H2D batch prefetcher."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from typing import Any

import torch

from stepcovnet import runtime

_ALIGN_BYTES = 16
_HIGH_RAM_SLAB_BYTES = 768 * 1024 * 1024
_VERY_HIGH_RAM_GIB = 40.0
_VERY_HIGH_RAM_SLAB_BYTES = 1408 * 1024 * 1024
_MIN_ASYNC_VRAM_GIB = 6.0
_MIN_WIDE_SSL_ASYNC_VRAM_GIB = 12.0
_WIDE_SSL_FEATURE_DIM = 1536


def default_max_pinned_slab_bytes(*, ram_gib: float | None = None) -> int:
    """Return per-slab pinned byte ceiling scaled to host RAM.

    Caps total pinned staging memory (2 slabs) at ``2.75 GiB`` on ``>= 40 GiB``
    hosts (e.g. 52 GiB Colab L4 so ``B=4, T=1024, 48f`` Tri-SSL batches stay
    pinned), ``1.5 GiB`` on ``24-40 GiB`` hosts, and returns ``0`` (direct
    copy-stream H2D without non-swappable pinned slabs) on constrained
    ``< 24 GiB`` hosts (e.g. 15 GiB WSL2) so page-locked buffers never trigger
    host swap thrashing.
    """
    host_ram = runtime.get_system_ram_gib() if ram_gib is None else ram_gib
    if host_ram is not None and host_ram < 24.0:
        return 0
    if host_ram is not None and host_ram >= _VERY_HIGH_RAM_GIB:
        return _VERY_HIGH_RAM_SLAB_BYTES
    return _HIGH_RAM_SLAB_BYTES


def should_use_cuda_async_prefetch(
    device: torch.device,
    *,
    is_tpu: bool = False,
    feature_dim: int = 0,
) -> bool:
    """Return True when asynchronous pinned-slab CUDA H2D prefetching is safe."""
    if is_tpu or device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(device)
        vram_gib = float(props.total_memory) / float(1024**3)
    except (RuntimeError, AssertionError):
        return False
    min_vram = (
        _MIN_WIDE_SSL_ASYNC_VRAM_GIB
        if int(feature_dim) >= _WIDE_SSL_FEATURE_DIM
        else _MIN_ASYNC_VRAM_GIB
    )
    return vram_gib >= min_vram


def _align_up(offset: int, alignment: int = _ALIGN_BYTES) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


class _PinnedSlabPair:
    """Two reusable flat pinned ``uint8`` staging slabs with a hard byte cap."""

    def __init__(self, max_slab_bytes: int) -> None:
        self.max_slab_bytes = max(0, int(max_slab_bytes))
        self._slabs: list[torch.Tensor | None] = [None, None]

    def _ensure_slab(self, slot: int, needed_bytes: int) -> torch.Tensor:
        slab = self._slabs[slot]
        if slab is not None and int(slab.numel()) >= needed_bytes:
            return slab
        # Drop old slab reference before allocating and round up to the next
        # power-of-2 bucket (clamped to max_slab_bytes) to match PyTorch's
        # CachingHostAllocator buckets without stranding duplicate live slabs.
        self._slabs[slot] = None
        del slab
        min_bytes = max(needed_bytes, _ALIGN_BYTES)
        pow2_bytes = 1 << (min_bytes - 1).bit_length()
        alloc_bytes = min(self.max_slab_bytes, max(min_bytes, pow2_bytes))
        new_slab = torch.empty(alloc_bytes, dtype=torch.uint8, pin_memory=True)
        self._slabs[slot] = new_slab
        return new_slab

    def stage_batch_tensors(
        self,
        slot: int,
        tensors: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Copy contiguous CPU tensors into reusable pinned slab ``slot``.

        Falls back per-tensor to the original CPU tensor if the batch exceeds
        ``max_slab_bytes`` or pinning fails.
        """
        if self.max_slab_bytes <= 0 or not tensors:
            return tensors
        total_bytes = 0
        sizes: list[int] = []
        for tensor in tensors:
            if (
                tensor.device.type != "cpu"
                or tensor.numel() == 0
                or (tensor.is_pinned() and tensor.is_contiguous())
            ):
                sizes.append(0)
                continue
            nbytes = int(tensor.numel()) * int(tensor.element_size())
            total_bytes = _align_up(total_bytes) + nbytes
            sizes.append(nbytes)
        if total_bytes <= 0 or total_bytes > self.max_slab_bytes:
            return tensors
        try:
            slab = self._ensure_slab(slot, total_bytes)
        except RuntimeError:
            return tensors
        staged: list[torch.Tensor] = []
        offset = 0
        for tensor, nbytes in zip(tensors, sizes, strict=True):
            if nbytes == 0:
                staged.append(tensor)
                continue
            offset = _align_up(offset)
            view = slab[offset : offset + nbytes].view(tensor.dtype).view(tensor.shape)
            view.copy_(tensor.contiguous())
            staged.append(view)
            offset += nbytes
        return staged

    def release(self) -> None:
        """Drop references to allocated pinned slabs."""
        self._slabs = [None, None]


class CudaAsyncBatchPrefetcher(Iterator[Any]):
    """Overlap CPU->pinned staging and async CUDA H2D DMA with GPU compute.

    Pulls CPU batches from ``source`` in a daemon thread, stages tensors into a
    fixed-cap pair of reusable pinned byte slabs, enqueues non-blocking H2D
    copies (plus device-side ``audio_dtype`` casts) on a dedicated CUDA stream,
    and hands ready GPU batches to the training loop with stream-safe events.
    """

    _SENTINEL = object()

    def __init__(
        self,
        source: Iterator[Any],
        device: torch.device,
        *,
        audio_dtype: torch.dtype | None = None,
        max_slab_bytes: int | None = None,
    ) -> None:
        if device.type != "cuda":
            raise ValueError(
                f"CudaAsyncBatchPrefetcher requires CUDA device, got {device}"
            )
        self._source = source
        self._device = device
        self._audio_dtype = audio_dtype
        cap = (
            default_max_pinned_slab_bytes()
            if max_slab_bytes is None
            else int(max_slab_bytes)
        )
        self._slabs = _PinnedSlabPair(cap)
        self._copy_stream = torch.cuda.Stream(device=device)
        self._slot_events: list[torch.cuda.Event | None] = [None, None]
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._producer,
            name="itgpt-cuda-h2d",
            daemon=True,
        )
        self._thread.start()

    def _put_item(self, item: Any) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _transfer_batch(
        self, raw_batch: tuple[Any, ...], slot: int
    ) -> tuple[tuple[Any, ...], torch.cuda.Event]:
        prev_ev = self._slot_events[slot]
        if prev_ev is not None:
            prev_ev.synchronize()

        raw_inputs = dict(raw_batch[0])
        raw_slots = raw_batch[1]
        raw_mask = raw_batch[2]
        raw_hold_slots = raw_batch[3] if len(raw_batch) > 3 else None
        real_beat_counts = tuple(int(v) for v in raw_mask.sum(dim=1).tolist())

        input_keys = [k for k, v in raw_inputs.items() if isinstance(v, torch.Tensor)]
        non_tensor_inputs = {
            k: v for k, v in raw_inputs.items() if not isinstance(v, torch.Tensor)
        }
        cpu_tensors: list[torch.Tensor] = [raw_inputs[k] for k in input_keys]
        cpu_tensors.append(raw_slots)
        cpu_tensors.append(raw_mask)
        if raw_hold_slots is not None:
            cpu_tensors.append(raw_hold_slots)

        staged = self._slabs.stage_batch_tensors(slot, cpu_tensors)
        n_in = len(input_keys)

        with torch.cuda.stream(self._copy_stream):
            inputs_dev: dict[str, Any] = dict(non_tensor_inputs)
            inputs_dev["_real_beat_counts"] = real_beat_counts
            for idx, key in enumerate(input_keys):
                moved = staged[idx].to(self._device, non_blocking=True)
                if (
                    key in ("audio", "transient")
                    and self._audio_dtype is not None
                    and moved.dtype != self._audio_dtype
                ):
                    moved = moved.to(dtype=self._audio_dtype)
                elif key in ("_teacher_probs", "_subslot_offsets"):
                    moved = moved.float()
                elif key == "_hold_dur_targets":
                    moved = moved.long()
                inputs_dev[key] = moved
            slots_dev = staged[n_in].to(self._device, non_blocking=True)
            mask_dev = staged[n_in + 1].to(self._device, non_blocking=True)
            hold_dev = (
                staged[n_in + 2].to(self._device, non_blocking=True)
                if raw_hold_slots is not None
                else None
            )
            ready_ev = torch.cuda.Event()
            ready_ev.record(self._copy_stream)

        self._slot_events[slot] = ready_ev
        out_batch: tuple[Any, ...] = (
            (inputs_dev, slots_dev, mask_dev, hold_dev)
            if hold_dev is not None
            else (inputs_dev, slots_dev, mask_dev)
        )
        return out_batch, ready_ev

    def _producer(self) -> None:
        slot = 0
        try:
            while not self._stop_event.is_set():
                # Synchronize the slot's previous H2D transfer BEFORE calling
                # next(self._source) so a 2-slot pinned ring buffer in the
                # dataset can safely overwrite slot without racing DMA.
                prev_ev = self._slot_events[slot]
                if prev_ev is not None:
                    prev_ev.synchronize()
                    self._slot_events[slot] = None
                try:
                    raw_batch = next(self._source)
                except StopIteration:
                    self._put_item((self._SENTINEL, None))
                    return
                transferred = self._transfer_batch(raw_batch, slot)
                slot ^= 1
                if not self._put_item((None, transferred)):
                    return
        except BaseException as exc:
            self._put_item((self._SENTINEL, exc))

    def __iter__(self) -> CudaAsyncBatchPrefetcher:
        return self

    def __next__(self) -> tuple[Any, ...]:
        if self._closed:
            raise StopIteration
        marker, payload = self._queue.get()
        if marker is self._SENTINEL:
            self._closed = True
            if isinstance(payload, BaseException):
                raise payload
            raise StopIteration
        gpu_batch, ready_ev = payload
        compute_stream = torch.cuda.current_stream(self._device)
        compute_stream.wait_event(ready_ev)
        inputs_dev = gpu_batch[0]
        for val in inputs_dev.values():
            if isinstance(val, torch.Tensor):
                val.record_stream(compute_stream)
        for item in gpu_batch[1:]:
            if isinstance(item, torch.Tensor):
                item.record_stream(compute_stream)
        return gpu_batch

    def close(self) -> None:
        """Stop the H2D prefetcher thread and release pinned slabs."""
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
        for ev in self._slot_events:
            if ev is not None:
                ev.synchronize()
        self._slot_events = [None, None]
        self._slabs.release()


__all__ = [
    "CudaAsyncBatchPrefetcher",
    "default_max_pinned_slab_bytes",
    "should_use_cuda_async_prefetch",
]
