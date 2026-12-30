"""Block-64 symmetric int8 quantization for Stage-2 ``.pooled.npy`` mmap caches."""

from __future__ import annotations

import dataclasses
import functools
import importlib
import os
import warnings
from typing import Any

import numpy as np

from stepcovnet.stage2.datasets import aux_pooled_q8_io as _io

POOLED_QUANT_ENV_VAR = "STEPCOVNET_POOLED_QUANT"
DEFAULT_POOLED_Q8_BLOCK_SIZE = _io.DEFAULT_POOLED_Q8_BLOCK_SIZE
POOLED_Q8_MIN_BYTES = 8 * 1024 * 1024 * 1024
POOLED_Q8_AVAIL_RAM_RATIO = 0.45
POOLED_Q8_SUFFIX = _io.POOLED_Q8_SUFFIX
POOLED_Q8_SCALE_SUFFIX = _io.POOLED_Q8_SCALE_SUFFIX
CONVERT_CHUNK_BYTES = _io.CONVERT_CHUNK_BYTES
_QUANT_ENABLE_VALUES = frozenset({"1", "true", "yes", "on", "q8", "int8", "always"})
_QUANT_DISABLE_VALUES = frozenset(
    {"0", "false", "no", "off", "none", "never", "fp16", "disable", "disabled"}
)
_FP16_MAX = float(np.finfo(np.float16).max)

quant_block_size = _io.quant_block_size
quantized_sidecar_paths = _io.quantized_sidecar_paths
_sidecars_match = _io._sidecars_match
_close_mmap = _io._close_mmap
ensure_quantized_pooled_cache = _io.ensure_quantized_pooled_cache
unlink_quantized_sidecars = _io.unlink_quantized_sidecars
attach_quantized_pooled_bundle = _io.attach_quantized_pooled_bundle
try_attach_q8_pooled = _io.try_attach_q8_pooled


@functools.cache
def _get_torch() -> Any | None:
    """Lazily import ``torch`` so torch-free environments remain importable."""
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


@dataclasses.dataclass(frozen=True, slots=True)
class _ViewFlags:
    """Minimal read-only non-contiguous flags view matching ``np.ndarray.flags``."""

    writeable: bool = False
    c_contiguous: bool = False
    f_contiguous: bool = False
    aligned: bool = False


_READONLY_FLAGS = _ViewFlags()


def should_quantize_pooled_mmap(
    *, pooled_nbytes: int, avail_bytes: int | None, is_tpu: bool = False
) -> bool:
    """Return True when ``.pooled.npy`` mmap should use block-64 ``int8`` sidecars."""
    _ = is_tpu
    override = os.environ.get(POOLED_QUANT_ENV_VAR)
    if override is not None:
        low = override.strip().lower()
        if low:
            if low in _QUANT_ENABLE_VALUES:
                return pooled_nbytes > 0
            if low in _QUANT_DISABLE_VALUES:
                return False
            if low != "auto":
                warnings.warn(
                    f"Ignoring unrecognized {POOLED_QUANT_ENV_VAR}={override!r}; "
                    "falling back to auto RAM-ratio heuristic.",
                    UserWarning,
                    stacklevel=2,
                )
    return (
        pooled_nbytes >= POOLED_Q8_MIN_BYTES
        and avail_bytes is not None
        and pooled_nbytes > int(avail_bytes * POOLED_Q8_AVAIL_RAM_RATIO)
    )


def _quantize_numpy(
    x: np.ndarray, orig_shape: tuple[int, ...], lead: tuple[int, ...], n_blocks: int
) -> tuple[np.ndarray, np.ndarray]:
    x_fin = np.where(np.isfinite(x), x, 0.0)
    max_abs = np.max(np.abs(x_fin), axis=-1, keepdims=True)
    scale_f32 = max_abs / 127.0
    in_range = (scale_f32 > 0.0) & np.isfinite(scale_f32) & (scale_f32 <= _FP16_MAX)
    scale = np.where(in_range, scale_f32, 0.0).astype(np.float16)
    valid = (scale > 0.0) & np.isfinite(scale)
    denom = np.where(valid, scale.astype(np.float32), 1.0)
    q_f = np.where(valid, np.clip(np.rint(x_fin / denom), -127.0, 127.0), 0.0)
    q = np.where(np.isfinite(q_f), q_f, 0.0).astype(np.int8)
    return q.reshape(orig_shape), scale.reshape((*lead, n_blocks))


def quantize_chunk_blockwise(
    arr: np.ndarray, block_size: int = DEFAULT_POOLED_Q8_BLOCK_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetrically quantize a float array along its last axis into ``int8`` blocks."""
    orig_shape = tuple(int(d) for d in arr.shape)
    lead = orig_shape[:-1]
    last_dim = orig_shape[-1]
    eff_block = quant_block_size(last_dim, block_size)
    n_blocks = last_dim // eff_block
    if arr.size == 0:
        return np.empty(orig_shape, dtype=np.int8), np.empty(
            (*lead, n_blocks), dtype=np.float16
        )
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(
        (*lead, n_blocks, eff_block)
    )
    torch_mod = _get_torch()
    if torch_mod is None:
        return _quantize_numpy(x, orig_shape, lead, n_blocks)
    xt = torch_mod.from_numpy(x)
    xt_fin = torch_mod.where(torch_mod.isfinite(xt), xt, torch_mod.zeros_like(xt))
    max_abs = xt_fin.abs().amax(dim=-1, keepdim=True)
    scale_f32 = max_abs / 127.0
    in_range = (
        (scale_f32 > 0) & torch_mod.isfinite(scale_f32) & (scale_f32 <= _FP16_MAX)
    )
    raw_scale = torch_mod.where(
        in_range, scale_f32, torch_mod.zeros_like(scale_f32)
    ).to(torch_mod.float16)
    valid = (raw_scale > 0) & torch_mod.isfinite(raw_scale)
    scale_f16 = torch_mod.where(valid, raw_scale, torch_mod.zeros_like(raw_scale))
    denom = torch_mod.where(valid, scale_f16.float(), torch_mod.ones_like(max_abs))
    q_f = torch_mod.where(
        valid,
        torch_mod.clamp(torch_mod.round(xt_fin / denom), -127.0, 127.0),
        torch_mod.zeros_like(xt_fin),
    )
    q_t = torch_mod.where(torch_mod.isfinite(q_f), q_f, torch_mod.zeros_like(q_f)).to(
        torch_mod.int8
    )
    return q_t.reshape(orig_shape).numpy(), scale_f16.squeeze(-1).numpy()


def _from_numpy_quiet(torch_mod: Any, arr: np.ndarray) -> Any:
    """Wrap ``arr`` with ``torch.from_numpy`` without read-only mmap warnings."""
    arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
    if arr_c.flags.writeable:
        return torch_mod.from_numpy(arr_c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch_mod.from_numpy(arr_c)


def dequantize_q8_to_tensor(
    q_arr: np.ndarray,
    scale_arr: np.ndarray,
    block_size: int,
    *,
    dtype: Any | None = None,
) -> Any:
    """Dequantize ``(q_arr, scale_arr)`` to a PyTorch CPU tensor via SIMD multiply.

    Uses ``bfloat16`` math on CPU (fast AVX2/AMX path, ~21x faster than NumPy
    software ``float16`` multiply), then casts only if a different target
    ``dtype`` (e.g. ``torch.float16``) is requested.
    """
    torch_mod = _get_torch()
    assert torch_mod is not None
    target_dtype = torch_mod.bfloat16 if dtype is None else dtype
    q_shape = tuple(int(d) for d in q_arr.shape)
    if q_arr.size == 0:
        return torch_mod.empty(q_shape, dtype=target_dtype)
    lead = q_shape[:-1]
    n_blocks = int(scale_arr.shape[-1])
    q_t = _from_numpy_quiet(torch_mod, q_arr).view(*lead, n_blocks, block_size)
    sc_t = _from_numpy_quiet(torch_mod, scale_arr).unsqueeze(-1)
    # Use bfloat16 SIMD multiply on CPU to avoid ~21x slower software fp16 ops.
    out_t = q_t.to(torch_mod.bfloat16) * sc_t.to(torch_mod.bfloat16)
    if target_dtype != torch_mod.bfloat16:
        if target_dtype == torch_mod.float16:
            out_t = out_t.float().clamp(-_FP16_MAX, _FP16_MAX)
        out_t = out_t.to(target_dtype)
    return out_t.reshape(q_shape)


def dequantize_q8_to_numpy(
    q_arr: np.ndarray,
    scale_arr: np.ndarray,
    block_size: int,
) -> np.ndarray:
    """Dequantize ``(q_arr, scale_arr)`` into a contiguous ``float16`` NumPy array."""
    q_shape = tuple(int(d) for d in q_arr.shape)
    if q_arr.size == 0:
        return np.empty(q_shape, dtype=np.float16)
    torch_mod = _get_torch()
    if torch_mod is not None:
        return dequantize_q8_to_tensor(
            q_arr, scale_arr, block_size, dtype=torch_mod.float16
        ).numpy()
    lead = q_shape[:-1]
    n_blocks = int(scale_arr.shape[-1])
    out = np.clip(
        q_arr.reshape((*lead, n_blocks, block_size)).astype(np.float32)
        * scale_arr.reshape((*lead, n_blocks, 1)).astype(np.float32),
        -_FP16_MAX,
        _FP16_MAX,
    ).astype(np.float16)
    return np.ascontiguousarray(out.reshape(q_shape))


class QuantizedPooledView:
    """Read-only drop-in array view wrapping block-64 ``int8`` + ``float16`` scales."""

    __slots__ = ("_q", "_scale", "_block_size", "_dtype")

    def __init__(
        self, q_slice: np.ndarray, scale_slice: np.ndarray, block_size: int
    ) -> None:
        if q_slice.dtype != np.int8 or scale_slice.dtype != np.float16:
            raise ValueError(
                f"Expected int8/float16 pair, got {q_slice.dtype}/{scale_slice.dtype}"
            )
        b_val = int(block_size)
        if (
            q_slice.ndim < 2
            or scale_slice.shape[:-1] != q_slice.shape[:-1]
            or b_val <= 0
            or int(q_slice.shape[-1]) != int(scale_slice.shape[-1]) * b_val
        ):
            raise ValueError(
                f"Invalid q/scale/block: {q_slice.shape}, {scale_slice.shape}, {b_val}"
            )
        self._q = q_slice
        self._scale = scale_slice
        self._block_size = b_val
        self._dtype = np.dtype(np.float16)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self._q.shape)

    @property
    def ndim(self) -> int:
        return int(self._q.ndim)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._dtype

    @property
    def itemsize(self) -> int:
        return 2

    @property
    def size(self) -> int:
        return int(self._q.size)

    @property
    def nbytes(self) -> int:
        return int(self._q.nbytes + self._scale.nbytes)

    @property
    def flags(self) -> _ViewFlags:
        return _READONLY_FLAGS

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def q_slice(self) -> np.ndarray:
        return self._q

    @property
    def scale_slice(self) -> np.ndarray:
        return self._scale

    def setflags(self, **_kwargs: Any) -> None:
        """No-op compatibility stub; views are always read-only."""

    def __len__(self) -> int:
        return int(self._q.shape[0])

    def raw_pair(self, idx: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return raw ``(q_sub, scale_sub)`` slices for batched dequantization."""
        return self._q[idx], self._scale[idx]

    def to_bfloat16_tensor(self, idx: Any = slice(None)) -> Any:
        """Dequantize ``idx`` directly into a ``torch.bfloat16`` CPU tensor."""
        q_s, sc_s = self._q[idx], self._scale[idx]
        return dequantize_q8_to_tensor(q_s, sc_s, self._block_size)

    def __getitem__(self, idx: Any) -> np.ndarray:
        q_s = self._q[idx]
        sc_s = self._scale[idx]
        return dequantize_q8_to_numpy(q_s, sc_s, self._block_size)

    def __array__(
        self,
        dtype: Any | None = None,
        copy: bool | None = None,
    ) -> np.ndarray:
        _ = copy
        out = dequantize_q8_to_numpy(self._q, self._scale, self._block_size)
        if dtype is not None and np.dtype(dtype) != out.dtype:
            return out.astype(dtype, copy=False)
        return out


__all__ = [
    "CONVERT_CHUNK_BYTES",
    "DEFAULT_POOLED_Q8_BLOCK_SIZE",
    "POOLED_Q8_AVAIL_RAM_RATIO",
    "POOLED_Q8_MIN_BYTES",
    "POOLED_Q8_SCALE_SUFFIX",
    "POOLED_Q8_SUFFIX",
    "POOLED_QUANT_ENV_VAR",
    "QuantizedPooledView",
    "attach_quantized_pooled_bundle",
    "dequantize_q8_to_numpy",
    "dequantize_q8_to_tensor",
    "ensure_quantized_pooled_cache",
    "quant_block_size",
    "quantize_chunk_blockwise",
    "quantized_sidecar_paths",
    "should_quantize_pooled_mmap",
    "try_attach_q8_pooled",
    "unlink_quantized_sidecars",
]
