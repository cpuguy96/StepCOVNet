"""Static-cache copy and in-place row-gather helpers for hold lookahead."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet.stage2 import constants

_STATIC_SONG_TENSOR_KEYS: tuple[str, ...] = (
    "audio_ctx",
    "audio_ctx_mem",
    "aligned_audio_delta",
    "biaudio_delta",
    "b_ctx_mem",
    "step_mert_emb",
    "biaudio_ctx",
    "mem_mask",
    "mem_mask_streams",
    "mem_bias_streams",
)

_STREAM_STATE_KEYS: tuple[str, ...] = (
    "pre_states",
    "cross_interleaved_states",
    "post_states",
    "pre_cross_kv",
    "cross_self_kv",
    "post_cross_kv",
    "attn_kv_caches",
    "layer_states",
)


def _pick_row_index(
    dst_rows: int,
    batch_cap: int,
    idx_b: torch.Tensor | None,
    idx_stream: torch.Tensor | None,
    n_beams: int,
) -> tuple[torch.Tensor | None, int] | None:
    """Return ``(row_idx, n_rows)`` matching ``dst_rows`` as ``cap`` or ``cap*4``."""
    if dst_rows == batch_cap:
        return idx_b, n_beams
    if dst_rows == batch_cap * 4:
        return idx_stream, n_beams * 4
    return None


def _copy_selected_rows(
    dst_sl: torch.Tensor,
    src_v: torch.Tensor,
    row_idx: torch.Tensor | None,
    n_rows: int,
    *,
    batch_dim: int = 0,
) -> None:
    """Copy ``n_rows`` from ``src_v`` into ``dst_sl`` using ``out=`` when possible."""
    if row_idx is None:
        src_sl = src_v.narrow(batch_dim, 0, n_rows)
        dst_sl.copy_(
            src_sl if src_sl.dtype == dst_sl.dtype else src_sl.to(dst_sl.dtype)
        )
    elif batch_dim == 0 and src_v.dtype == dst_sl.dtype and dst_sl.is_contiguous():
        torch.index_select(src_v, 0, row_idx, out=dst_sl)
    else:
        dst_sl.copy_(src_v.index_select(batch_dim, row_idx).to(dst_sl.dtype))


def _copy_rows_into_dst(
    dst_v: torch.Tensor,
    src_v: torch.Tensor,
    row_idx: torch.Tensor | None,
    n_rows: int,
) -> bool:
    """Copy ``n_rows`` from ``src_v`` into ``dst_v[:n_rows]`` handling time padding."""
    if src_v.ndim != dst_v.ndim or tuple(src_v.shape[2:]) != tuple(dst_v.shape[2:]):
        return False
    if n_rows > int(dst_v.shape[0]):
        return False
    if row_idx is None and int(src_v.shape[0]) < n_rows:
        return False
    if row_idx is not None and int(row_idx.shape[0]) != n_rows:
        return False
    has_time = dst_v.ndim >= 2
    l_src = int(src_v.shape[1]) if has_time else 0
    l_dst = int(dst_v.shape[1]) if has_time else 0
    if has_time and l_src > l_dst:
        return False
    with torch.no_grad():
        if not has_time or l_src == l_dst:
            _copy_selected_rows(dst_v[:n_rows], src_v, row_idx, n_rows)
        else:
            if l_src < l_dst:
                dst_v[:n_rows, l_src:].zero_()
            if l_src > 0:
                _copy_selected_rows(
                    dst_v[:n_rows, :l_src], src_v[:, :l_src], row_idx, n_rows
                )
    return True


def _copy_kv_ring_entry(
    dst_entry: dict[str, Any],
    src_entry: Any,
    *,
    row_idx: torch.Tensor | None,
    n_rows: int,
    eff_tau: int,
    seen_sos_ptrs: set[int],
) -> bool:
    """Copy a static dict or dynamic ``(k, v)`` tuple into a static KV ring buffer."""
    k_key = "k_buf" if "k_buf" in dst_entry else "k"
    v_key = "v_buf" if "v_buf" in dst_entry else "v"
    dst_k, dst_v, dst_sos = (
        dst_entry[k_key],
        dst_entry[v_key],
        dst_entry["step_of_slot"],
    )
    cap = int(dst_k.shape[-2])
    sos_ptr = int(dst_sos.data_ptr())
    if src_entry is None:
        if sos_ptr not in seen_sos_ptrs:
            dst_sos.fill_(-1)
        return True
    if isinstance(src_entry, dict) and "step_of_slot" in src_entry:
        sk_key = "k_buf" if "k_buf" in src_entry else "k"
        sv_key = "v_buf" if "v_buf" in src_entry else "v"
        src_k, src_v = src_entry[sk_key], src_entry[sv_key]
        if (
            int(src_k.shape[-2]) != cap
            or int(src_k.shape[1]) != int(dst_k.shape[1])
            or int(src_k.shape[-1]) != int(dst_k.shape[-1])
        ):
            return False
        with torch.no_grad():
            _copy_selected_rows(dst_k[:n_rows], src_k, row_idx, n_rows)
            _copy_selected_rows(dst_v[:n_rows], src_v, row_idx, n_rows)
            if sos_ptr not in seen_sos_ptrs:
                dst_sos.copy_(src_entry["step_of_slot"])
                seen_sos_ptrs.add(sos_ptr)
        return True
    if isinstance(src_entry, tuple) and len(src_entry) == 2:
        src_k, src_v = src_entry
        if not isinstance(src_k, torch.Tensor) or not isinstance(src_v, torch.Tensor):
            return False
        l_dyn = int(src_k.shape[-2])
        if (
            l_dyn > cap
            or int(src_k.shape[1]) != int(dst_k.shape[1])
            or int(src_k.shape[-1]) != int(dst_k.shape[-1])
            or eff_tau < l_dyn
        ):
            return False
        with torch.no_grad():
            if l_dyn > 0:
                rk = (
                    src_k[:n_rows]
                    if row_idx is None
                    else src_k.index_select(0, row_idx)
                ).to(dst_k.dtype)
                rv = (
                    src_v[:n_rows]
                    if row_idx is None
                    else src_v.index_select(0, row_idx)
                ).to(dst_v.dtype)
                slot0 = (eff_tau - l_dyn) % cap
                if slot0 + l_dyn <= cap:
                    dst_k[:n_rows, :, slot0 : slot0 + l_dyn, :].copy_(rk)
                    dst_v[:n_rows, :, slot0 : slot0 + l_dyn, :].copy_(rv)
                else:
                    first = cap - slot0
                    dst_k[:n_rows, :, slot0:cap, :].copy_(rk[:, :, :first, :])
                    dst_v[:n_rows, :, slot0:cap, :].copy_(rv[:, :, :first, :])
                    dst_k[:n_rows, :, : l_dyn - first, :].copy_(rk[:, :, first:, :])
                    dst_v[:n_rows, :, : l_dyn - first, :].copy_(rv[:, :, first:, :])
            if sos_ptr not in seen_sos_ptrs:
                dst_sos.fill_(-1)
                if l_dyn > 0:
                    s_vals = torch.arange(
                        eff_tau - l_dyn,
                        eff_tau,
                        device=dst_sos.device,
                        dtype=torch.long,
                    )
                    dst_sos.index_copy_(0, s_vals % cap, s_vals)
                    seen_sos_ptrs.add(sos_ptr)
        return True
    return False


def _copy_mem_state(
    dst_mem: dict[str, Any],
    src_mem: Any,
    *,
    row_idx: torch.Tensor | None,
    n_beams: int,
    step_idx: int,
) -> bool:
    """Copy a static dict or dynamic 5-tuple memory state into ``dst_mem``."""
    has_null0 = bool(dst_mem.get("has_null_slot0", False))
    start = 1 if has_null0 else 0
    if src_mem is None:
        with torch.no_grad():
            dst_mem["prev_h"][:n_beams].zero_()
            dst_mem["prev_aud"][:n_beams].zero_()
            dst_mem["k_buf"][:n_beams, :, start:].zero_()
            dst_mem["v_buf"][:n_beams, :, start:].zero_()
            if has_null0:
                dst_mem["arrow_buf"][:n_beams].fill_(constants.N_ARROW_CLASSES)
            else:
                dst_mem["arrow_buf"][:n_beams].zero_()
        return True
    if isinstance(src_mem, dict) and src_mem.get("static", False):
        if bool(src_mem.get("has_null_slot0", False)) != has_null0:
            return False
        end_k = min(
            int(dst_mem["k_buf"].shape[2]),
            int(src_mem["k_buf"].shape[2]),
            start + max(0, step_idx) + 1,
        )
        end_a = min(
            int(dst_mem["arrow_buf"].shape[1]),
            int(src_mem["arrow_buf"].shape[1]),
            max(0, step_idx) + 1,
        )
        with torch.no_grad():
            for mk in ("prev_h", "prev_aud"):
                _copy_selected_rows(
                    dst_mem[mk][:n_beams], src_mem[mk], row_idx, n_beams
                )
            for mk in ("k_buf", "v_buf"):
                _copy_selected_rows(
                    dst_mem[mk][:n_beams, :, :end_k],
                    src_mem[mk][:, :, :end_k],
                    row_idx,
                    n_beams,
                )
            _copy_selected_rows(
                dst_mem["arrow_buf"][:n_beams, :end_a],
                src_mem["arrow_buf"][:, :end_a],
                row_idx,
                n_beams,
            )
        return True
    if isinstance(src_mem, tuple) and len(src_mem) == 5:
        prev_h, prev_aud, k_past, v_past, arrow_past = src_mem
        n_past = int(arrow_past.shape[1])
        if (
            int(k_past.shape[2]) != n_past
            or start + n_past > int(dst_mem["k_buf"].shape[2])
            or n_past > int(dst_mem["arrow_buf"].shape[1])
        ):
            return False
        with torch.no_grad():
            _copy_selected_rows(dst_mem["prev_h"][:n_beams], prev_h, row_idx, n_beams)
            _copy_selected_rows(
                dst_mem["prev_aud"][:n_beams], prev_aud, row_idx, n_beams
            )
            if n_past > 0:
                _copy_selected_rows(
                    dst_mem["k_buf"][:n_beams, :, start : start + n_past],
                    k_past,
                    row_idx,
                    n_beams,
                )
                _copy_selected_rows(
                    dst_mem["v_buf"][:n_beams, :, start : start + n_past],
                    v_past,
                    row_idx,
                    n_beams,
                )
                _copy_selected_rows(
                    dst_mem["arrow_buf"][:n_beams, :n_past],
                    arrow_past,
                    row_idx,
                    n_beams,
                )
            if has_null0 and n_past < int(dst_mem["arrow_buf"].shape[1]):
                dst_mem["arrow_buf"][:n_beams, n_past:].fill_(constants.N_ARROW_CLASSES)
        return True
    return False


def _copy_stream_state_list(
    dst_list: list[Any],
    src_list: list[Any],
    *,
    batch_cap: int,
    n_beams: int,
    eff_tau: int,
    row_indices_b: torch.Tensor | None,
    row_indices_stream: torch.Tensor | None,
    seen_sos_ptrs: set[int],
) -> bool:
    """Copy one layer-state list (recurrent dicts or KV ring buffers)."""
    if len(dst_list) != len(src_list):
        return False
    for d_ent, s_ent in zip(dst_list, src_list, strict=True):
        if d_ent is None and s_ent is None:
            continue
        if not isinstance(d_ent, dict):
            return False
        if "state" in d_ent and isinstance(d_ent["state"], torch.Tensor):
            dst_s = d_ent["state"]
            picked = _pick_row_index(
                int(dst_s.shape[0]),
                batch_cap,
                row_indices_b,
                row_indices_stream,
                n_beams,
            )
            if picked is None:
                return False
            src_s = s_ent["state"] if isinstance(s_ent, dict) else s_ent
            with torch.no_grad():
                if src_s is None:
                    dst_s[: picked[1]].zero_()
                elif isinstance(src_s, torch.Tensor) and tuple(
                    src_s.shape[1:]
                ) == tuple(dst_s.shape[1:]):
                    _copy_selected_rows(dst_s[: picked[1]], src_s, picked[0], picked[1])
                else:
                    return False
        elif "step_of_slot" in d_ent:
            k_key = "k_buf" if "k_buf" in d_ent else "k"
            picked = _pick_row_index(
                int(d_ent[k_key].shape[0]),
                batch_cap,
                row_indices_b,
                row_indices_stream,
                n_beams,
            )
            if picked is None or not _copy_kv_ring_entry(
                d_ent,
                s_ent,
                row_idx=picked[0],
                n_rows=picked[1],
                eff_tau=eff_tau,
                seen_sos_ptrs=seen_sos_ptrs,
            ):
                return False
        else:
            return False
    return True


def copy_cache_into_static(
    dst_cache: dict[str, Any],
    src_cache: dict[str, Any],
    *,
    batch_cap: int,
    n_beams: int,
    step_idx: int,
    row_indices_b: torch.Tensor | None = None,
    row_indices_stream: torch.Tensor | None = None,
) -> bool:
    """Copy a static or dynamic ``freerun_cache`` into fixed-cap ``dst_cache``.

    Args:
        dst_cache: Destination static cache allocated with ``batch_cap`` rows.
        src_cache: Source static or dynamic cache.
        batch_cap: Fixed batch capacity of ``dst_cache``.
        n_beams: Active beam count (``<= batch_cap``).
        step_idx: Rollout step index ``tau`` about to run (source holds steps ``< tau``).
        row_indices_b: Optional device ``int64`` indices gathering ``n_beams`` rows.
        row_indices_stream: Optional 4-stream ``int64`` indices for K4 models.

    Returns:
        ``True`` if every cache buffer copied cleanly, else ``False``.
    """
    if n_beams <= 0 or n_beams > batch_cap:
        return False
    if int(dst_cache.get("pos_offset", 0)) != int(src_cache.get("pos_offset", 0)):
        return False
    if dst_cache.get("max_cache_len") != src_cache.get("max_cache_len"):
        return False
    eff_tau = int(step_idx) + int(src_cache.get("pos_offset", 0))

    for key in _STATIC_SONG_TENSOR_KEYS:
        dst_v, src_v = dst_cache.get(key), src_cache.get(key)
        if dst_v is None and src_v is None:
            continue
        if not isinstance(dst_v, torch.Tensor) or not isinstance(src_v, torch.Tensor):
            return False
        picked = _pick_row_index(
            int(dst_v.shape[0]), batch_cap, row_indices_b, row_indices_stream, n_beams
        )
        if picked is None or not _copy_rows_into_dst(
            dst_v, src_v, picked[0], picked[1]
        ):
            return False

    dst_paf, src_paf = (
        dst_cache.get("precomputed_audio_feats"),
        src_cache.get("precomputed_audio_feats"),
    )
    if (dst_paf is None) != (src_paf is None):
        return False
    if isinstance(dst_paf, dict) and isinstance(src_paf, dict):
        if set(dst_paf.keys()) != set(src_paf.keys()):
            return False
        for pk, dst_pv in dst_paf.items():
            picked = _pick_row_index(
                int(dst_pv.shape[0]),
                batch_cap,
                row_indices_b,
                row_indices_stream,
                n_beams,
            )
            if picked is None or not _copy_rows_into_dst(
                dst_pv, src_paf[pk], picked[0], picked[1]
            ):
                return False

    dst_ckv, src_ckv = dst_cache.get("cross_kv"), src_cache.get("cross_kv")
    if bool(dst_ckv) != bool(src_ckv):
        return False
    if dst_ckv and src_ckv:
        if len(dst_ckv) != len(src_ckv):
            return False
        for (dk, dv), (sk, sv) in zip(dst_ckv, src_ckv, strict=True):
            picked = _pick_row_index(
                int(dk.shape[0]), batch_cap, row_indices_b, row_indices_stream, n_beams
            )
            if picked is None or not (
                _copy_rows_into_dst(dk, sk, picked[0], picked[1])
                and _copy_rows_into_dst(dv, sv, picked[0], picked[1])
            ):
                return False

    dst_lstm, src_lstm = dst_cache.get("lstm_hidden"), src_cache.get("lstm_hidden")
    if (dst_lstm is None) != (src_lstm is None):
        return False
    if dst_lstm is not None and src_lstm is not None:
        dh, dc = dst_lstm
        sh, sc = src_lstm
        picked = _pick_row_index(
            int(dh.shape[1]), batch_cap, row_indices_b, row_indices_stream, n_beams
        )
        if picked is None or int(sh.shape[0]) != int(dh.shape[0]):
            return False
        with torch.no_grad():
            _copy_selected_rows(
                dh[:, : picked[1]], sh, picked[0], picked[1], batch_dim=1
            )
            _copy_selected_rows(
                dc[:, : picked[1]], sc, picked[0], picked[1], batch_dim=1
            )

    seen_sos_ptrs: set[int] = set()
    for list_key in _STREAM_STATE_KEYS:
        dst_list, src_list = dst_cache.get(list_key), src_cache.get(list_key)
        if dst_list is None and src_list is None:
            continue
        if not isinstance(dst_list, list) or not isinstance(src_list, list):
            return False
        if not _copy_stream_state_list(
            dst_list,
            src_list,
            batch_cap=batch_cap,
            n_beams=n_beams,
            eff_tau=eff_tau,
            row_indices_b=row_indices_b,
            row_indices_stream=row_indices_stream,
            seen_sos_ptrs=seen_sos_ptrs,
        ):
            return False

    for mem_key in ("memory_state", "mem_state"):
        dst_mem, src_mem = dst_cache.get(mem_key), src_cache.get(mem_key)
        if dst_mem is None and src_mem is None:
            continue
        if not isinstance(dst_mem, dict) or not dst_mem.get("static", False):
            return False
        if not _copy_mem_state(
            dst_mem, src_mem, row_idx=row_indices_b, n_beams=n_beams, step_idx=step_idx
        ):
            return False
    return True


def _gather_rows_in_place(
    t: torch.Tensor, idx_t: torch.Tensor, *, batch_dim: int = 0
) -> None:
    """Gather ``t`` along ``batch_dim`` into ``t[:len(idx_t)]`` safely."""
    with torch.no_grad():
        tmp = t.index_select(batch_dim, idx_t)
        t.narrow(batch_dim, 0, int(idx_t.shape[0])).copy_(tmp)


def gather_static_cache_rows_in_place(
    cache: dict[str, Any],
    surv_parent: Sequence[int],
    *,
    batch_cap: int,
    n_prev: int,
    device: torch.device,
    precomputed_idx_b: torch.Tensor | None = None,
    precomputed_idx_stream: torch.Tensor | None = None,
    skip_song_tensors: bool = False,
) -> bool:
    """Reorder surviving beam rows in-place inside a static lookahead cache."""
    n_next = len(surv_parent)
    if n_next <= 0 or n_next > batch_cap:
        return False
    if n_next == n_prev and all(i == int(p) for i, p in enumerate(surv_parent)):
        return True
    idx_np = np.asarray(surv_parent, dtype=np.int64)
    idx_b = (
        precomputed_idx_b
        if precomputed_idx_b is not None
        else torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
    )
    idx_stream = precomputed_idx_stream

    def _get_idx(rows: int) -> torch.Tensor | None:
        nonlocal idx_stream
        if rows == batch_cap:
            return idx_b
        if rows == batch_cap * 4:
            if idx_stream is None:
                i4 = (
                    idx_np[:, None] * 4 + np.arange(4, dtype=np.int64)[None, :]
                ).reshape(-1)
                idx_stream = torch.from_numpy(i4).to(device=device, dtype=torch.long)
            return idx_stream
        return None

    if not skip_song_tensors:
        for key in _STATIC_SONG_TENSOR_KEYS:
            val = cache.get(key)
            if isinstance(val, torch.Tensor):
                if (idx := _get_idx(int(val.shape[0]))) is None:
                    return False
                _gather_rows_in_place(val, idx)
        paf = cache.get("precomputed_audio_feats")
        if isinstance(paf, dict):
            for pv in paf.values():
                if (idx := _get_idx(int(pv.shape[0]))) is None:
                    return False
                _gather_rows_in_place(pv, idx)
        for kv_pair in cache.get("cross_kv") or ():
            if kv_pair is None:
                continue
            k_t, v_t = kv_pair
            if (idx := _get_idx(int(k_t.shape[0]))) is None:
                return False
            _gather_rows_in_place(k_t, idx)
            _gather_rows_in_place(v_t, idx)
    lstm_h = cache.get("lstm_hidden")
    if lstm_h is not None:
        idx = _get_idx(int(lstm_h[0].shape[1]))
        if idx is None:
            return False
        _gather_rows_in_place(lstm_h[0], idx, batch_dim=1)
        _gather_rows_in_place(lstm_h[1], idx, batch_dim=1)
    for list_key in _STREAM_STATE_KEYS:
        entries = cache.get(list_key)
        if not isinstance(entries, list):
            continue
        for ent in entries:
            if ent is None:
                continue
            if not isinstance(ent, dict):
                return False
            if "state" in ent and isinstance(ent["state"], torch.Tensor):
                idx = _get_idx(int(ent["state"].shape[0]))
                if idx is None:
                    return False
                _gather_rows_in_place(ent["state"], idx)
            elif "step_of_slot" in ent:
                kk = "k_buf" if "k_buf" in ent else "k"
                vk = "v_buf" if "v_buf" in ent else "v"
                idx = _get_idx(int(ent[kk].shape[0]))
                if idx is None:
                    return False
                _gather_rows_in_place(ent[kk], idx)
                _gather_rows_in_place(ent[vk], idx)
            else:
                return False
    for mem_key in ("memory_state", "mem_state"):
        mem_s = cache.get(mem_key)
        if isinstance(mem_s, dict) and mem_s.get("static", False):
            for mk in ("prev_h", "prev_aud", "k_buf", "v_buf", "arrow_buf"):
                mv = mem_s.get(mk)
                if isinstance(mv, torch.Tensor):
                    if int(mv.shape[0]) != batch_cap:
                        return False
                    _gather_rows_in_place(mv, idx_b)
    return True


__all__ = ["copy_cache_into_static", "gather_static_cache_rows_in_place"]
