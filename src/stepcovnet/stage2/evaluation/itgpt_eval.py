"""Sliding-window batched evaluation helpers for sequence/ITGPT models."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, datasets
from stepcovnet.stage2.evaluation import eval_common


def _as_contig_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    if arr.flags.c_contiguous and arr.flags.writeable:
        return torch.from_numpy(arr).to(device)
    return torch.from_numpy(np.array(arr, copy=True, order="C")).to(device)


def _launch_itgpt_window_batch(
    model: nn.Module,
    prev_chunk: np.ndarray,
    aux_chunk: np.ndarray,
    aud_chunk: np.ndarray | None,
    valid_chunk: np.ndarray | None,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    cf_chunk: np.ndarray | None = None,
    ct_chunk: np.ndarray | None = None,
    cv_chunk: np.ndarray | None = None,
) -> torch.Tensor:
    prev_t = _as_contig_tensor(prev_chunk, device)
    aux_t = _as_contig_tensor(aux_chunk, device)
    valid_t = (
        _as_contig_tensor(valid_chunk, device) if valid_chunk is not None else None
    )
    aud_t = (
        eval_common.to_audio_tensor(aud_chunk, device, amp_dtype)
        if aud_chunk is not None
        else None
    )
    cand_kw: dict[str, torch.Tensor] = {}
    if cf_chunk is not None and ct_chunk is not None and cv_chunk is not None:
        cand_kw["motif_cand_feats"] = _as_contig_tensor(cf_chunk, device)
        cand_kw["motif_cand_targets"] = _as_contig_tensor(ct_chunk, device)
        cand_kw["motif_cand_valid"] = _as_contig_tensor(cv_chunk, device)
    with runtime.autocast_context(device, amp_dtype):
        out = model(
            prev_t,
            aux_t,
            step_audio=aud_t,
            valid_mask=valid_t,
            audio_valid_mask=valid_t,
            return_future=False,
            **cand_kw,
        )
    return out["logits"]


def run_itgpt_windows_batched(
    model: nn.Module,
    prev_wins: np.ndarray,
    aux_wins: np.ndarray,
    aud_wins: np.ndarray | None,
    *,
    ctx: int,
    device: torch.device,
    pad_to_ctx: bool,
    amp_dtype: torch.dtype | None,
    cand_feats_wins: np.ndarray | None = None,
    cand_targets_wins: np.ndarray | None = None,
    cand_valid_wins: np.ndarray | None = None,
    batch_size: int = 16,
    tpu_window_batch_size: int = 32,
    valid_wins: np.ndarray | None = None,
) -> np.ndarray:
    """Run a batch of ITGPT forward windows ``(W, win_len, ...)``."""
    n_wins, win_len = int(prev_wins.shape[0]), int(prev_wins.shape[1])
    if n_wins == 0 or win_len == 0:
        return np.zeros((n_wins, win_len, constants.N_ARROW_CLASSES), dtype=np.float32)

    valid_np: np.ndarray | None = (
        np.asarray(valid_wins, dtype=bool) if valid_wins is not None else None
    )
    prev_arr = prev_wins
    aux_arr = aux_wins
    aud_arr = aud_wins
    cf_arr = cand_feats_wins
    ct_arr = cand_targets_wins
    cv_arr = cand_valid_wins
    if pad_to_ctx:
        if valid_np is None:
            mask_arr = np.zeros((n_wins, ctx), dtype=bool)
            mask_arr[:, :win_len] = True
            valid_np = mask_arr
        if win_len < ctx:
            pad = ctx - win_len
            prev_arr = np.pad(
                prev_wins,
                ((0, 0), (0, pad)),
                constant_values=constants.START_TOKEN_ID,
            )
            aux_arr = np.pad(aux_wins, ((0, 0), (0, pad), (0, 0)), constant_values=0.0)
            aud_arr = (
                np.pad(
                    aud_wins,
                    ((0, 0), (0, pad)) + ((0, 0),) * (aud_wins.ndim - 2),
                    constant_values=0.0,
                )
                if aud_wins is not None
                else None
            )
            if cf_arr is not None:
                cf_arr = np.pad(
                    cf_arr, ((0, 0), (0, pad), (0, 0), (0, 0)), constant_values=0.0
                )
            if ct_arr is not None:
                ct_arr = np.pad(
                    ct_arr, ((0, 0), (0, pad), (0, 0), (0, 0)), constant_values=0
                )
            if cv_arr is not None:
                cv_arr = np.pad(
                    cv_arr, ((0, 0), (0, pad), (0, 0)), constant_values=False
                )

    eff_bs = (
        max(1, int(tpu_window_batch_size)) if pad_to_ctx else max(1, int(batch_size))
    )
    out_logits = np.zeros(
        (n_wins, win_len, constants.N_ARROW_CLASSES), dtype=np.float32
    )
    for start in range(0, n_wins, eff_bs):
        end = min(n_wins, start + eff_bs)
        actual = end - start
        pad_b = (eff_bs - actual) if (pad_to_ctx and actual < eff_bs) else 0

        prev_chunk = prev_arr[start:end]
        aux_chunk = aux_arr[start:end]
        valid_chunk = valid_np[start:end] if valid_np is not None else None
        aud_chunk = aud_arr[start:end] if aud_arr is not None else None
        cf_chunk = cf_arr[start:end] if cf_arr is not None else None
        ct_chunk = ct_arr[start:end] if ct_arr is not None else None
        cv_chunk = cv_arr[start:end] if cv_arr is not None else None

        if pad_b > 0:
            prev_chunk = eval_common.pad_batch_axis(
                prev_chunk, pad_b, constant_values=constants.START_TOKEN_ID
            )
            aux_chunk = eval_common.pad_batch_axis(
                aux_chunk, pad_b, constant_values=0.0
            )
            assert valid_chunk is not None
            valid_chunk = eval_common.pad_batch_axis(
                valid_chunk, pad_b, constant_values=False
            )
            if aud_chunk is not None:
                aud_chunk = eval_common.pad_batch_axis(
                    aud_chunk, pad_b, constant_values=0.0
                )
            if cf_chunk is not None:
                cf_chunk = eval_common.pad_batch_axis(
                    cf_chunk, pad_b, constant_values=0.0
                )
            if ct_chunk is not None:
                ct_chunk = eval_common.pad_batch_axis(
                    ct_chunk, pad_b, constant_values=0
                )
            if cv_chunk is not None:
                cv_chunk = eval_common.pad_batch_axis(
                    cv_chunk, pad_b, constant_values=False
                )

        logits_dev = _launch_itgpt_window_batch(
            model,
            prev_chunk,
            aux_chunk,
            aud_chunk,
            valid_chunk,
            device=device,
            amp_dtype=amp_dtype,
            cf_chunk=cf_chunk,
            ct_chunk=ct_chunk,
            cv_chunk=cv_chunk,
        )
        out_logits[start:end] = (
            logits_dev[:actual, :win_len].float().detach().cpu().numpy()
        )
    return out_logits


def run_itgpt_window(
    model: nn.Module,
    prev_win: np.ndarray,
    aux_win: np.ndarray,
    aud_win: np.ndarray | None,
    *,
    ctx: int,
    device: torch.device,
    pad_to_ctx: bool,
    amp_dtype: torch.dtype | None,
    cand_feats_win: np.ndarray | None = None,
    cand_targets_win: np.ndarray | None = None,
    cand_valid_win: np.ndarray | None = None,
) -> np.ndarray:
    """Run one ITGPT forward window, optionally right-padding to static ``ctx``.

    Args:
        model: Selection ITGPT model in eval mode.
        prev_win: Token array ``(win_len,)``.
        aux_win: Auxiliary feature array ``(win_len, aux_dim)``.
        aud_win: Optional step audio array ``(win_len, ...)``.
        ctx: Static context window length for TPU compilation reuse.
        device: Target compute device.
        pad_to_ctx: Right-pad shorter windows to ``ctx`` with ``valid_mask``.
        amp_dtype: Optional autocast dtype for inference.
        cand_feats_win: Optional Motif v3 candidate features ``(win_len, K, D)``.
        cand_targets_win: Optional Motif v3 K4 targets ``(win_len, K, 4)``.
        cand_valid_win: Optional Motif v3 validity mask ``(win_len, K)``.

    Returns:
        Float32 array of logits ``(win_len, 256)``.
    """
    return run_itgpt_windows_batched(
        model,
        prev_win[np.newaxis, :],
        aux_win[np.newaxis, :, :],
        aud_win[np.newaxis] if aud_win is not None else None,
        ctx=ctx,
        device=device,
        pad_to_ctx=pad_to_ctx,
        amp_dtype=amp_dtype,
        cand_feats_wins=(
            cand_feats_win[np.newaxis] if cand_feats_win is not None else None
        ),
        cand_targets_wins=(
            cand_targets_win[np.newaxis] if cand_targets_win is not None else None
        ),
        cand_valid_wins=(
            cand_valid_win[np.newaxis] if cand_valid_win is not None else None
        ),
        batch_size=1,
        tpu_window_batch_size=1,
    )[0]


def predict_itgpt_chart_batch(
    model: nn.Module,
    prev_seqs: np.ndarray,
    aux_seqs: np.ndarray,
    step_audio_full: np.ndarray | None,
    *,
    ctx: int,
    device: torch.device,
    pad_to_ctx: bool,
    amp_dtype: torch.dtype | None,
    cand_feats_seqs: np.ndarray | None = None,
    cand_targets_seqs: np.ndarray | None = None,
    cand_valid_seqs: np.ndarray | None = None,
    window_batch_size: int = 16,
    tpu_window_batch_size: int = 32,
    full_left_context: bool = False,
) -> np.ndarray:
    """Run teacher-forced ITGPT inference on ``B`` aligned chart views ``(B, N, ...)``."""
    b_cnt, n_steps = int(prev_seqs.shape[0]), int(prev_seqs.shape[1])
    aud_seqs = (
        np.broadcast_to(step_audio_full[np.newaxis], (b_cnt, *step_audio_full.shape))
        if step_audio_full is not None
        else None
    )
    if n_steps <= ctx:
        return run_itgpt_windows_batched(
            model,
            prev_seqs,
            aux_seqs,
            aud_seqs,
            ctx=ctx,
            device=device,
            pad_to_ctx=pad_to_ctx,
            amp_dtype=amp_dtype,
            cand_feats_wins=cand_feats_seqs,
            cand_targets_wins=cand_targets_seqs,
            cand_valid_wins=cand_valid_seqs,
            batch_size=max(b_cnt, int(window_batch_size)),
            tpu_window_batch_size=tpu_window_batch_size,
        )

    windows = compute_itgpt_sliding_windows(
        n_steps, ctx, full_left_context=full_left_context
    )
    prev_wins = np.concatenate([prev_seqs[:, s:e] for s, e, _ in windows], axis=0)
    aux_wins = np.concatenate([aux_seqs[:, s:e] for s, e, _ in windows], axis=0)
    aud_wins = (
        np.concatenate([aud_seqs[:, s:e] for s, e, _ in windows], axis=0)
        if aud_seqs is not None
        else None
    )
    cf_wins = (
        np.concatenate([cand_feats_seqs[:, s:e] for s, e, _ in windows], axis=0)
        if cand_feats_seqs is not None
        else None
    )
    ct_wins = (
        np.concatenate([cand_targets_seqs[:, s:e] for s, e, _ in windows], axis=0)
        if cand_targets_seqs is not None
        else None
    )
    cv_wins = (
        np.concatenate([cand_valid_seqs[:, s:e] for s, e, _ in windows], axis=0)
        if cand_valid_seqs is not None
        else None
    )
    win_logits = run_itgpt_windows_batched(
        model,
        prev_wins,
        aux_wins,
        aud_wins,
        ctx=ctx,
        device=device,
        pad_to_ctx=pad_to_ctx,
        amp_dtype=amp_dtype,
        cand_feats_wins=cf_wins,
        cand_targets_wins=ct_wins,
        cand_valid_wins=cv_wins,
        batch_size=window_batch_size,
        tpu_window_batch_size=tpu_window_batch_size,
    )
    all_logits = np.zeros((b_cnt, n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
    for w_idx, (start, end, write_from) in enumerate(windows):
        sl_start = w_idx * b_cnt
        sl_end = sl_start + b_cnt
        all_logits[:, start + write_from : end] = win_logits[
            sl_start:sl_end, write_from:
        ]
    return all_logits


def compute_itgpt_sliding_windows(
    n_steps: int, ctx: int, *, full_left_context: bool = False
) -> list[tuple[int, int, int]]:
    """Return overlapping ``(start, end, write_from)`` sliding windows for ``n_steps``."""
    if n_steps <= ctx:
        return [(0, n_steps, 0)] if n_steps > 0 else []
    windows: list[tuple[int, int, int]] = []
    stride = max(1, ctx // 2)
    pos = 0
    while True:
        if full_left_context:
            end = min(n_steps, ctx if pos == 0 else pos + stride)
            start = max(0, end - ctx)
            write_from = 0 if pos == 0 else (pos - start)
            windows.append((start, end, write_from))
            if end == n_steps:
                break
            pos = end
        else:
            end = min(n_steps, pos + ctx)
            start = max(0, end - ctx)
            write_from = 0 if pos == 0 else (pos - start)
            windows.append((start, end, write_from))
            if end == n_steps:
                break
            pos = start + stride
    return windows


def dispatch_itgpt_charts_window_batched(
    eval_model: nn.Module,
    non_empty: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    eval_amp: torch.dtype | None,
    window_batch_size: int,
    pad_to_ctx: bool,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    full_left_context: bool = False,
) -> None:
    """Pack ITGPT sliding windows across charts into ``(win_bs, ctx)`` batches."""
    if not non_empty:
        return

    ds = experiment.dataset
    mc = experiment.model
    ctx = int(ds.context_len)
    win_bs = max(1, int(window_batch_size))
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)
    modes: tuple[int, ...] = constants.MIRROR_MODES if k4_tta else (0,)
    m_cnt = len(modes)

    use_async_tpu = runtime.is_tpu_device(device)
    n_bufs = 2 if use_async_tpu else 1
    prev_bufs = [np.empty((win_bs, ctx), dtype=np.int64) for _ in range(n_bufs)]
    aux_bufs = [
        np.empty((win_bs, ctx, ds.aux_dim), dtype=np.float32) for _ in range(n_bufs)
    ]
    valid_bufs = [np.empty((win_bs, ctx), dtype=bool) for _ in range(n_bufs)]
    aud_bufs: list[np.ndarray] | None = None
    cand_bufs: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]] | None = None
    buf_idx = 0
    pending_meta: list[tuple[int, int, int, int, int, int]] = []
    in_flight: tuple[torch.Tensor, list[tuple[int, int, int, int, int, int]]] | None = (
        None
    )
    active_logits: dict[int, tuple[int, datasets.SelectionChart, np.ndarray]] = {}
    rem_windows: dict[int, int] = {}
    next_finalize_pos = 0

    def _drain_logits(
        logits_dev: torch.Tensor,
        meta_list: list[tuple[int, int, int, int, int, int]],
    ) -> None:
        nonlocal next_finalize_pos
        win_logits = logits_dev[: len(meta_list), :ctx].float().detach().cpu().numpy()
        for slot, (c_pos, m_i, s0, s1, write_from, win_len) in enumerate(meta_list):
            active_logits[c_pos][2][m_i, s0 + write_from : s1] = win_logits[
                slot, write_from:win_len
            ]
            rem_windows[c_pos] -= 1
        while (
            next_finalize_pos in active_logits and rem_windows[next_finalize_pos] == 0
        ):
            orig_idx_fin, chart_fin, mode_arr = active_logits.pop(next_finalize_pos)
            rem_windows.pop(next_finalize_pos)
            final_logits = eval_common.finalize_mode_logits(
                mode_arr,
                modes,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
            )
            on_chart_logits(orig_idx_fin, chart_fin, final_logits, mode_arr[0])
            next_finalize_pos += 1

    def _flush_pending() -> None:
        nonlocal buf_idx, in_flight
        cnt = len(pending_meta)
        if cnt == 0:
            return
        p_b, a_b, v_b = prev_bufs[buf_idx], aux_bufs[buf_idx], valid_bufs[buf_idx]
        aud_b = aud_bufs[buf_idx] if aud_bufs is not None else None
        cf_b, ct_b, cv_b = (
            (cand_bufs[0][buf_idx], cand_bufs[1][buf_idx], cand_bufs[2][buf_idx])
            if cand_bufs is not None
            else (None, None, None)
        )
        if pad_to_ctx and cnt < win_bs:
            p_b[cnt:], a_b[cnt:], v_b[cnt:] = constants.START_TOKEN_ID, 0.0, False
            if aud_b is not None:
                aud_b[cnt:] = 0.0
            if cf_b is not None and ct_b is not None and cv_b is not None:
                cf_b[cnt:], ct_b[cnt:], cv_b[cnt:] = 0.0, 0, False
        bsl = slice(None) if pad_to_ctx else slice(0, cnt)
        pass_valid = None if (not pad_to_ctx and bool(np.all(v_b[:cnt]))) else v_b[bsl]
        launched = _launch_itgpt_window_batch(
            eval_model,
            p_b[bsl],
            a_b[bsl],
            aud_b[bsl] if aud_b is not None else None,
            pass_valid,
            device=device,
            amp_dtype=eval_amp,
            cf_chunk=cf_b[bsl] if cf_b is not None else None,
            ct_chunk=ct_b[bsl] if ct_b is not None else None,
            cv_chunk=cv_b[bsl] if cv_b is not None else None,
        )
        meta_copy = list(pending_meta)
        pending_meta.clear()
        if use_async_tpu:
            prev_in_flight, in_flight = in_flight, (launched, meta_copy)
            buf_idx ^= 1
            if prev_in_flight is not None:
                _drain_logits(*prev_in_flight)
        else:
            _drain_logits(launched, meta_copy)

    eval_model.eval()
    try:
        for c_pos, (c_idx, chart) in enumerate(non_empty):
            n, c_seed = int(chart.n_steps), int(seed) + int(c_idx)
            windows = compute_itgpt_sliding_windows(
                n, ctx, full_left_context=full_left_context
            )
            active_logits[c_pos] = (
                c_idx,
                chart,
                np.empty((m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32),
            )
            rem_windows[c_pos] = m_cnt * len(windows)
            aud_full = eval_common.gather_itgpt_step_audio(
                chart,
                ds,
                mc=mc,
                audio_corruption=audio_corruption,
                corruption_seed=c_seed,
            )
            if aud_full is not None and aud_bufs is None:
                aud_bufs = [
                    np.empty((win_bs, ctx, *aud_full.shape[1:]), dtype=aud_full.dtype)
                    for _ in range(n_bufs)
                ]
            for m_i, mode_m in enumerate(modes):
                codes_m = chart.get_mirrored_arrow_codes(mode_m)
                prev_seq = np.empty((n,), dtype=np.int64)
                prev_seq[0] = constants.START_TOKEN_ID
                if n > 1:
                    prev_seq[1:] = codes_m[:-1]
                aux_seq = datasets.build_aux_features(
                    chart,
                    ds,
                    mirror_mode=mode_m,
                    audio_corruption=audio_corruption,
                    corruption_seed=c_seed,
                )
                cands: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
                if include_motif_v3:
                    cf, ct, cv = chart.get_motif_v3_candidates(
                        ds,
                        mirror_mode=mode_m,
                        top_k=motif_v3_k,
                        audio_corruption=audio_corruption,
                        corruption_seed=c_seed,
                    )
                    assert cf is not None and ct is not None and cv is not None
                    cands = (cf, ct, cv)
                    if cand_bufs is None:
                        cand_bufs = (
                            [
                                np.empty((win_bs, ctx, *cf.shape[1:]), dtype=cf.dtype)
                                for _ in range(n_bufs)
                            ],
                            [
                                np.empty((win_bs, ctx, *ct.shape[1:]), dtype=ct.dtype)
                                for _ in range(n_bufs)
                            ],
                            [
                                np.empty((win_bs, ctx, *cv.shape[1:]), dtype=bool)
                                for _ in range(n_bufs)
                            ],
                        )
                for s0, s1, write_from in windows:
                    slot, win_len = len(pending_meta), s1 - s0
                    p_b, a_b, v_b = (
                        prev_bufs[buf_idx],
                        aux_bufs[buf_idx],
                        valid_bufs[buf_idx],
                    )
                    p_b[slot, :win_len], a_b[slot, :win_len], v_b[slot, :win_len] = (
                        prev_seq[s0:s1],
                        aux_seq[s0:s1],
                        True,
                    )
                    if win_len < ctx:
                        (
                            p_b[slot, win_len:],
                            a_b[slot, win_len:],
                            v_b[slot, win_len:],
                        ) = constants.START_TOKEN_ID, 0.0, False
                    if aud_full is not None and aud_bufs is not None:
                        aud_bufs[buf_idx][slot, :win_len] = aud_full[s0:s1]
                        if win_len < ctx:
                            aud_bufs[buf_idx][slot, win_len:] = 0.0
                    if cands is not None and cand_bufs is not None:
                        for c_arr_b, c_src, pad_val in zip(
                            cand_bufs, cands, (0.0, 0, False), strict=True
                        ):
                            c_arr_b[buf_idx][slot, :win_len] = c_src[s0:s1]
                            if win_len < ctx:
                                c_arr_b[buf_idx][slot, win_len:] = pad_val
                    pending_meta.append((c_pos, m_i, s0, s1, write_from, win_len))
                    if len(pending_meta) == win_bs:
                        _flush_pending()
        _flush_pending()
        if in_flight is not None:
            last_pair, in_flight = in_flight, None
            _drain_logits(*last_pair)
    finally:
        in_flight = None
        pending_meta.clear()
        active_logits.clear()
        rem_windows.clear()


__all__ = [
    "run_itgpt_windows_batched",
    "run_itgpt_window",
    "predict_itgpt_chart_batch",
    "compute_itgpt_sliding_windows",
    "dispatch_itgpt_charts_window_batched",
]
