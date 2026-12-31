"""Block-scoped, refcounted device cache sharing heavy song tensors across difficulties."""

from __future__ import annotations

import typing
import warnings

import numpy as np
import torch

from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants, datasets

__all__ = ["SongEvalTensorCache", "chart_audio_identity", "chart_transient_identity"]


def chart_audio_identity(chart: ddcl_datasets.DdclChart) -> tuple[typing.Any, ...]:
    """Return an audio identity key without triggering lazy SSD loads."""
    if datasets.is_lazy_chart(chart):
        loader = object.__getattribute__(chart, "_beat_audio_loader")
        defaults = getattr(loader, "__defaults__", None)
        if defaults:
            return ("lazy", id(defaults[0]))
        return ("lazy_song", id(loader))
    return ("eager", id(chart.beat_audio))


def chart_transient_identity(
    chart: ddcl_datasets.DdclChart,
) -> tuple[typing.Any, ...] | None:
    """Return a transient identity key without triggering lazy disk loads."""
    if ddcl_dataset_cache.is_lazy_transient_chart(chart):
        cache, song_key, _ = ddcl_dataset_cache.extract_lazy_transient_meta(chart)
        if cache is not None:
            return ("lazy_transient", id(cache), song_key)
        loader = object.__getattribute__(chart, "_transient_loader")
        return ("lazy_transient_fn", id(loader))
    arr = getattr(chart, "transient_features", None)
    if arr is None:
        return None
    return ("eager_transient", _sidecar_base_identity(arr))


def _sidecar_base_identity(arr: np.ndarray) -> tuple[typing.Any, ...]:
    """Return a buffer identity invariant across leading-beat slices of one song."""
    return (
        int(arr.__array_interface__["data"][0]),
        arr.shape[1:],
        arr.strides,
        str(arr.dtype),
    )


def _pad_or_slice_device_tensor(
    src: torch.Tensor,
    usable: int,
    padded_len: int,
) -> torch.Tensor:
    """Return ``(1, padded_len, *rest)`` view/copy from ``src`` ``(T, *rest)``."""
    if usable == padded_len and int(src.shape[0]) == padded_len:
        return src.unsqueeze(0)
    out = torch.zeros(
        (1, padded_len, *src.shape[1:]), dtype=src.dtype, device=src.device
    )
    if usable > 0:
        out[0, :usable].copy_(src[:usable])
    return out


def _pack_scalar_cond_tensors(
    chart: ddcl_datasets.DdclChart,
    *,
    padded_len: int,
    diff_src: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack single-chart ``(bpm, difficulty)`` scalar tensors without copying audio."""
    bpm_np = np.zeros((1, 1), dtype=np.float32)
    diff_np = np.zeros((1, 1), dtype=np.float32)
    usable = min(chart.n_beats, padded_len)
    if usable > 0:
        bpm_np[0, 0] = float(np.median(chart.stream[:usable, 1]))
    if diff_src == constants.DIFFICULTY_SOURCE_DENSITY:
        diff_np[0, 0] = float(np.sum(chart.slots[:usable])) / float(max(1, usable))
    else:
        diff_np[0, 0] = float(chart.meter)
    non_blocking = device.type == "cuda"
    return (
        torch.from_numpy(bpm_np).to(device=device, non_blocking=non_blocking),
        torch.from_numpy(diff_np).to(device=device, non_blocking=non_blocking),
    )


class SongEvalTensorCache:
    """Block-scoped, refcounted device cache sharing heavy song tensors across difficulties.

    For multi-chart songs inside one eval block, uploads ``beat_audio`` (and any
    optional ``transient`` / ``beat_act`` / ``struct_bar`` sidecars) once at the
    song's longest chart length (capped at ``max_beats``) and slices/zero-pads
    on-device for every difficulty—even when ``n_beats`` or ``padded_len``
    differs across difficulties. Entries are freed as soon as a song's final
    chart in the block is released, keeping peak extra VRAM bounded to the
    active song(s).
    """

    def __init__(
        self,
        block_charts: typing.Sequence[ddcl_datasets.DdclChart],
        *,
        max_beats: int,
        target_device: torch.device,
        amp_dtype: torch.dtype | None,
    ) -> None:
        self._max_beats = int(max_beats)
        self._device = target_device
        self._amp_dtype = amp_dtype
        self._target_audio_dtype = amp_dtype if amp_dtype is not None else torch.float32
        self._non_blocking = target_device.type == "cuda"

        audio_counts: dict[tuple[typing.Any, ...], int] = {}
        audio_reps: dict[
            tuple[typing.Any, ...], tuple[ddcl_datasets.DdclChart, int]
        ] = {}
        sidecar_counts: dict[tuple[str, tuple[typing.Any, ...]], int] = {}
        sidecar_reps: dict[
            tuple[str, tuple[typing.Any, ...]], tuple[np.ndarray, int]
        ] = {}
        transient_counts: dict[tuple[typing.Any, ...], int] = {}
        transient_reps: dict[
            tuple[typing.Any, ...], tuple[ddcl_datasets.DdclChart, int]
        ] = {}

        for ch in block_charts:
            ak = chart_audio_identity(ch)
            audio_counts[ak] = audio_counts.get(ak, 0) + 1
            n_b = min(int(ch.n_beats), self._max_beats)
            prev_rep = audio_reps.get(ak)
            if prev_rep is None or n_b > prev_rep[1]:
                audio_reps[ak] = (ch, n_b)
            tr_key = chart_transient_identity(ch)
            if tr_key is not None:
                transient_counts[tr_key] = transient_counts.get(tr_key, 0) + 1
                prev_tr = transient_reps.get(tr_key)
                if prev_tr is None or n_b > prev_tr[1]:
                    transient_reps[tr_key] = (ch, n_b)
            for name, arr in (
                ("beat_act", ch.beat_activations),
                ("struct_bar", getattr(ch, "struct_bar", None)),
            ):
                if arr is None:
                    continue
                full_sk = (name, _sidecar_base_identity(arr))
                sidecar_counts[full_sk] = sidecar_counts.get(full_sk, 0) + 1
                prev_s = sidecar_reps.get(full_sk)
                use_len = min(n_b, int(arr.shape[0]))
                if prev_s is None or use_len > prev_s[1]:
                    sidecar_reps[full_sk] = (arr, use_len)

        self._audio_remaining = {k: c for k, c in audio_counts.items() if c >= 2}
        self._audio_reps = {k: audio_reps[k] for k in self._audio_remaining}
        self._transient_remaining = {
            k: c for k, c in transient_counts.items() if c >= 2
        }
        self._transient_reps = {k: transient_reps[k] for k in self._transient_remaining}
        self._sidecar_remaining = {k: c for k, c in sidecar_counts.items() if c >= 2}
        self._sidecar_reps = {k: sidecar_reps[k] for k in self._sidecar_remaining}
        self._audio_tensors: dict[tuple[typing.Any, ...], torch.Tensor] = {}
        self._transient_tensors: dict[tuple[typing.Any, ...], torch.Tensor] = {}
        self._sidecar_tensors: dict[
            tuple[str, tuple[typing.Any, ...]], torch.Tensor
        ] = {}

    def is_shared_audio(self, chart: ddcl_datasets.DdclChart) -> bool:
        """Return True when ``chart`` belongs to a multi-chart song in this block."""
        return chart_audio_identity(chart) in self._audio_remaining

    def _upload_tensor(
        self, arr: np.ndarray, *, desired_dtype: torch.dtype
    ) -> torch.Tensor:
        arr_c = np.ascontiguousarray(arr)
        if not arr_c.flags.writeable and self._device.type != "cuda":
            arr_c = arr_c.copy()
        if not arr_c.flags.writeable:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*NumPy array is not writable.*",
                    category=UserWarning,
                )
                val = torch.from_numpy(arr_c)
        else:
            val = torch.from_numpy(arr_c)
        if val.dtype == desired_dtype:
            return val.to(device=self._device, non_blocking=self._non_blocking)
        if self._device.type == "cuda" and val.element_size() <= desired_dtype.itemsize:
            return val.to(device=self._device, non_blocking=self._non_blocking).to(
                dtype=desired_dtype
            )
        return val.to(dtype=desired_dtype).to(
            device=self._device, non_blocking=self._non_blocking
        )

    def _get_audio_base(self, chart: ddcl_datasets.DdclChart) -> torch.Tensor | None:
        ak = chart_audio_identity(chart)
        if ak not in self._audio_remaining:
            return None
        cached = self._audio_tensors.get(ak)
        if cached is not None:
            return cached
        rep_chart, max_b = self._audio_reps[ak]
        raw = rep_chart.beat_audio[:max_b]
        uploaded = self._upload_tensor(raw, desired_dtype=self._target_audio_dtype)
        self._audio_tensors[ak] = uploaded
        return uploaded

    def _get_transient_base(
        self,
        chart: ddcl_datasets.DdclChart,
        chart_arr: np.ndarray | None = None,
    ) -> torch.Tensor | None:
        tr_key = chart_transient_identity(chart)
        if tr_key is None or tr_key not in self._transient_remaining:
            return None
        rep_chart, max_b = self._transient_reps[tr_key]
        raw = (
            chart_arr
            if rep_chart is chart and chart_arr is not None
            else getattr(rep_chart, "transient_features", None)
        )
        if raw is None:
            return None
        use_len = min(max_b, int(raw.shape[0]))
        uploaded = self._upload_tensor(
            raw[:use_len], desired_dtype=self._target_audio_dtype
        )
        self._transient_tensors[tr_key] = uploaded
        return uploaded

    def _get_sidecar_base(self, name: str, arr: np.ndarray) -> torch.Tensor | None:
        sk = _sidecar_base_identity(arr)
        full_sk = (name, sk)
        if full_sk not in self._sidecar_remaining:
            return None
        cached = self._sidecar_tensors.get(full_sk)
        if cached is not None:
            return cached
        rep_arr, max_b = self._sidecar_reps[full_sk]
        desired = self._target_audio_dtype if name == "transient" else torch.float32
        uploaded = self._upload_tensor(rep_arr[:max_b], desired_dtype=desired)
        self._sidecar_tensors[full_sk] = uploaded
        return uploaded

    def pack_single_chart_inputs(
        self,
        chart: ddcl_datasets.DdclChart,
        *,
        padded_len: int,
        diff_src: str,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor] | None:
        """Build device tensor inputs for one chart reusing cached song tensors.

        Returns ``None`` when ``chart`` does not belong to a shared song group.
        """
        audio_base = self._get_audio_base(chart)
        if audio_base is None:
            return None
        usable = min(int(chart.n_beats), padded_len)
        if usable > int(audio_base.shape[0]):
            return None
        audio_t = _pad_or_slice_device_tensor(audio_base, usable, padded_len)
        mask_np = np.zeros((1, padded_len), dtype=np.float32)
        prog_np = np.zeros((1, padded_len, 2), dtype=np.float32)
        if usable > 0:
            mask_np[0, :usable] = 1.0
            frac = np.arange(usable, dtype=np.float32) / float(max(usable - 1, 1))
            prog_np[0, :usable, 0] = frac
            prog_np[0, :usable, 1] = 1.0 - frac
        bpm_t, diff_t = _pack_scalar_cond_tensors(
            chart, padded_len=padded_len, diff_src=diff_src, device=self._device
        )
        mask_cpu = torch.from_numpy(mask_np)
        tensor_inputs: dict[str, torch.Tensor] = {
            "audio": audio_t,
            "bpm": bpm_t,
            "difficulty": diff_t,
            "song_progress": torch.from_numpy(prog_np).to(
                device=self._device, non_blocking=self._non_blocking
            ),
            "beat_mask": mask_cpu.to(
                device=self._device, non_blocking=self._non_blocking
            ),
        }
        tr_key = chart_transient_identity(chart)
        if tr_key is not None:
            tr_cached = self._transient_tensors.get(tr_key)
            if tr_cached is not None:
                n_tr = min(usable, int(tr_cached.shape[0]))
                tensor_inputs["transient"] = _pad_or_slice_device_tensor(
                    tr_cached, n_tr, padded_len
                )
            else:
                tr_arr = getattr(chart, "transient_features", None)
                if tr_arr is not None:
                    tr_base = self._get_transient_base(chart, tr_arr)
                    if tr_base is not None:
                        n_tr = min(usable, int(tr_arr.shape[0]), int(tr_base.shape[0]))
                        tensor_inputs["transient"] = _pad_or_slice_device_tensor(
                            tr_base, n_tr, padded_len
                        )
                    else:
                        n_tr = min(usable, int(tr_arr.shape[0]))
                        buf = np.zeros(
                            (1, padded_len, *tr_arr.shape[1:]), dtype=tr_arr.dtype
                        )
                        if n_tr > 0:
                            buf[0, :n_tr] = tr_arr[:n_tr]
                        tensor_inputs["transient"] = self._upload_tensor(
                            buf, desired_dtype=self._target_audio_dtype
                        )
        for name, arr in (
            ("beat_act", chart.beat_activations),
            ("struct_bar", getattr(chart, "struct_bar", None)),
        ):
            if arr is None:
                continue
            sc_base = self._get_sidecar_base(name, arr)
            if sc_base is not None:
                n_s = min(usable, int(arr.shape[0]), int(sc_base.shape[0]))
                tensor_inputs[name] = _pad_or_slice_device_tensor(
                    sc_base, n_s, padded_len
                )
            else:
                n_s = min(usable, int(arr.shape[0]))
                buf = np.zeros((1, padded_len, *arr.shape[1:]), dtype=arr.dtype)
                if n_s > 0:
                    buf[0, :n_s] = arr[:n_s]
                tensor_inputs[name] = self._upload_tensor(
                    buf, desired_dtype=torch.float32
                )
        return tensor_inputs, mask_cpu

    def release_charts(self, charts: typing.Sequence[ddcl_datasets.DdclChart]) -> None:
        """Decrement refcounts and drop device tensors for completed songs."""
        for ch in charts:
            ak = chart_audio_identity(ch)
            if ak in self._audio_remaining:
                left = self._audio_remaining[ak] - 1
                if left <= 0:
                    self._audio_remaining.pop(ak, None)
                    self._audio_reps.pop(ak, None)
                    self._audio_tensors.pop(ak, None)
                else:
                    self._audio_remaining[ak] = left
            tr_key = chart_transient_identity(ch)
            if tr_key is not None and tr_key in self._transient_remaining:
                left_t = self._transient_remaining[tr_key] - 1
                if left_t <= 0:
                    self._transient_remaining.pop(tr_key, None)
                    self._transient_reps.pop(tr_key, None)
                    self._transient_tensors.pop(tr_key, None)
                else:
                    self._transient_remaining[tr_key] = left_t
            for name, arr in (
                ("beat_act", ch.beat_activations),
                ("struct_bar", getattr(ch, "struct_bar", None)),
            ):
                if arr is None:
                    continue
                full_sk = (name, _sidecar_base_identity(arr))
                if full_sk in self._sidecar_remaining:
                    left_s = self._sidecar_remaining[full_sk] - 1
                    if left_s <= 0:
                        self._sidecar_remaining.pop(full_sk, None)
                        self._sidecar_reps.pop(full_sk, None)
                        self._sidecar_tensors.pop(full_sk, None)
                    else:
                        self._sidecar_remaining[full_sk] = left_s

    def clear(self) -> None:
        """Drop all retained device tensors and references immediately."""
        self._audio_tensors.clear()
        self._transient_tensors.clear()
        self._sidecar_tensors.clear()
        self._audio_reps.clear()
        self._transient_reps.clear()
        self._sidecar_reps.clear()
        self._audio_remaining.clear()
        self._transient_remaining.clear()
        self._sidecar_remaining.clear()
