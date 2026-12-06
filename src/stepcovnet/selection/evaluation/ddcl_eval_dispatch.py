"""DDCL unfolded packed chart evaluation and flattened dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet.selection import config, constants, datasets
from stepcovnet.selection.evaluation import ddcl_eval_chunks, eval_common


def eval_ddcl_unfolded_packed_charts(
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
    modes: tuple[int, ...],
    chunk_rows: int,
    step_bs: int,
    include_motif_v3: bool,
    motif_v3_k: int,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    ddcl_target_steps: int,
) -> list[tuple[int, datasets.SelectionChart]]:
    """Pack unfolded multi-target DDCL anchors across charts up to ``anchor_bs``."""
    ds = experiment.dataset
    mc = experiment.model
    ctx = int(ds.context_len)
    k_steps = int(ds.ddcl_audio_steps)
    k_tgt = min(max(1, int(ddcl_target_steps)), ctx)
    if k_tgt <= 1:
        fallback: list[tuple[int, datasets.SelectionChart]] = []
        for c_idx, chart in non_empty:
            payload = ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
                c_idx,
                chart,
                experiment,
                modes=modes,
                device=device,
                eval_amp=eval_amp,
                audio_corruption=audio_corruption,
                seed=seed,
                include_motif_v3=include_motif_v3,
                motif_v3_k=motif_v3_k,
            )
            if payload is None:
                fallback.append((c_idx, chart))
                continue
            eval_ddcl_unfolded_chart(
                eval_model,
                payload,
                ctx=ctx,
                k_steps=k_steps,
                step_bs=step_bs,
                modes=modes,
                device=device,
                eval_amp=eval_amp,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                on_chart_logits=on_chart_logits,
                ddcl_target_steps=ddcl_target_steps,
            )
        return fallback

    m_cnt = len(modes)
    anchor_bs = ddcl_eval_chunks.resolve_ddcl_unfold_anchor_batch_size(
        device, chunk_rows, m_cnt, model_config=mc, k_eff=k_tgt
    )
    offsets = torch.arange(-k_tgt + 1, 1, device=device, dtype=torch.long)

    pending_fallback: list[tuple[int, datasets.SelectionChart]] = []
    active_charts: dict[
        int, tuple[int, datasets.SelectionChart, int, int, int, np.ndarray]
    ] = {}
    rem_anchors: dict[int, int] = {}

    prev_chunks: list[torch.Tensor] = []
    aux_chunks: list[torch.Tensor] = []
    past_aud_chunks: list[torch.Tensor] = []
    fut_aud_chunks: list[torch.Tensor] = []
    fut_rhy_chunks: list[torch.Tensor] = []
    cf_chunks: list[torch.Tensor] = []
    ct_chunks: list[torch.Tensor] = []
    cv_chunks: list[torch.Tensor] = []
    slice_meta: list[tuple[int, int, int]] = []
    pending_anchors = 0

    def _repeat_modes_cat(chunks: list[torch.Tensor], total_b: int) -> torch.Tensor:
        cat = torch.cat(chunks, dim=0).contiguous()
        if m_cnt == 1:
            return cat
        return (
            cat.unsqueeze(0)
            .expand(m_cnt, *cat.shape)
            .reshape(m_cnt * total_b, *cat.shape[1:])
        )

    def _flush() -> None:
        nonlocal pending_anchors
        total_b = pending_anchors
        if total_b == 0:
            return
        prev_cat = torch.cat(prev_chunks, dim=1)
        prev_t = prev_cat.reshape(m_cnt * total_b, *prev_cat.shape[2:]).contiguous()
        aux_cat = torch.cat(aux_chunks, dim=1)
        aux_t = aux_cat.reshape(m_cnt * total_b, *aux_cat.shape[2:]).contiguous()

        kwargs: dict[str, Any] = {"target_steps": k_tgt}
        if past_aud_chunks and fut_aud_chunks:
            kwargs["past_audio"] = _repeat_modes_cat(past_aud_chunks, total_b)
            kwargs["future_audio"] = _repeat_modes_cat(fut_aud_chunks, total_b)
        if fut_rhy_chunks:
            kwargs["future_rhythm"] = _repeat_modes_cat(fut_rhy_chunks, total_b)
        if cf_chunks and ct_chunks and cv_chunks:
            cf_cat = torch.cat(cf_chunks, dim=1)
            ct_cat = torch.cat(ct_chunks, dim=1)
            cv_cat = torch.cat(cv_chunks, dim=1)
            kwargs["motif_cand_feats"] = cf_cat.reshape(
                m_cnt * total_b, *cf_cat.shape[2:]
            ).contiguous()
            kwargs["motif_cand_targets"] = ct_cat.reshape(
                m_cnt * total_b, *ct_cat.shape[2:]
            ).contiguous()
            kwargs["motif_cand_valid"] = cv_cat.reshape(
                m_cnt * total_b, *cv_cat.shape[2:]
            ).contiguous()

        chunk_logits = eval_common.resolve_facade_hook(
            "_eval_ddcl_device_batch", ddcl_eval_chunks.eval_ddcl_device_batch
        )(eval_model, prev_t, aux_t, kwargs, device, eval_amp).reshape(
            m_cnt, total_b, k_tgt, constants.N_ARROW_CLASSES
        )

        col0 = 0
        for c_pos, local_a0, local_a1 in slice_meta:
            orig_idx, chart_fin, n, full_blocks, rem, mode_arr = active_charts[c_pos]
            s_len = local_a1 - local_a0
            for loc_i in range(s_len):
                global_a = local_a0 + loc_i
                col = col0 + loc_i
                if global_a < full_blocks:
                    dst0 = global_a * k_tgt
                    mode_arr[:, dst0 : dst0 + k_tgt] = chunk_logits[:, col]
                else:
                    mode_arr[:, n - rem : n] = chunk_logits[:, col, -rem:]
            col0 += s_len
            rem_anchors[c_pos] -= s_len
            if rem_anchors[c_pos] == 0:
                active_charts.pop(c_pos)
                rem_anchors.pop(c_pos)
                final_logits = eval_common.finalize_mode_logits(
                    mode_arr,
                    modes,
                    k4_tta=k4_tta,
                    k4_tta_blend_mode=k4_tta_blend_mode,
                    k4_tta_keep_step0=k4_tta_keep_step0,
                )
                on_chart_logits(orig_idx, chart_fin, final_logits, mode_arr[0])

        prev_chunks.clear()
        aux_chunks.clear()
        past_aud_chunks.clear()
        fut_aud_chunks.clear()
        fut_rhy_chunks.clear()
        cf_chunks.clear()
        ct_chunks.clear()
        cv_chunks.clear()
        slice_meta.clear()
        pending_anchors = 0

    for c_pos, (c_idx, chart) in enumerate(non_empty):
        payload = ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
            c_idx,
            chart,
            experiment,
            modes=modes,
            device=device,
            eval_amp=eval_amp,
            audio_corruption=audio_corruption,
            seed=seed,
            include_motif_v3=include_motif_v3,
            motif_v3_k=motif_v3_k,
        )
        if payload is None:
            pending_fallback.append((c_idx, chart))
            continue
        n = int(payload["n_steps"])
        if n < k_tgt or n <= 1:
            eval_ddcl_unfolded_chart(
                eval_model,
                payload,
                ctx=ctx,
                k_steps=k_steps,
                step_bs=step_bs,
                modes=modes,
                device=device,
                eval_amp=eval_amp,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                on_chart_logits=on_chart_logits,
                ddcl_target_steps=ddcl_target_steps,
            )
            del payload
            continue

        prev_wins_m = [p.unfold(0, ctx, 1) for p in payload["pad_prev"]]
        aux_wins_m = [a.unfold(0, ctx, 1).movedim(-1, 1) for a in payload["pad_aux"]]
        pad_aud_left = payload["pad_aud_left"]
        pad_aud_right = payload["pad_aud_right"]
        past_aud_all = (
            pad_aud_left.unfold(0, k_steps, 1).movedim(-1, 1)
            if pad_aud_left is not None
            else None
        )
        fut_aud_all = (
            torch.flip(pad_aud_right.unfold(0, k_steps, 1).movedim(-1, 1), dims=(1,))
            if pad_aud_right is not None
            else None
        )
        pad_rhy_right = payload["pad_rhy_right"]
        fut_rhy_all = (
            torch.flip(pad_rhy_right.unfold(0, k_steps, 1).movedim(-1, 1), dims=(1,))
            if pad_rhy_right is not None
            else None
        )
        cf_list = payload["cf"]
        ct_list = payload["ct"]
        cv_list = payload["cv"]

        full_blocks = n // k_tgt
        rem = n % k_tgt
        anchors = [(j + 1) * k_tgt - 1 for j in range(full_blocks)] + (
            [n - 1] if rem > 0 else []
        )
        mode_arr = np.empty((m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32)
        active_charts[c_pos] = (c_idx, chart, n, full_blocks, rem, mode_arr)
        rem_anchors[c_pos] = len(anchors)

        s0 = 0
        total_anchors = len(anchors)
        while s0 < total_anchors:
            take = min(total_anchors - s0, anchor_bs - pending_anchors)
            s1 = s0 + take
            a_chunk = anchors[s0:s1]
            a_idx = torch.tensor(a_chunk, device=device, dtype=torch.long)
            t_grid = a_idx.unsqueeze(1) + offsets.unsqueeze(0)

            prev_chunks.append(torch.stack([pw[a_idx] for pw in prev_wins_m], dim=0))
            aux_chunks.append(torch.stack([aw[a_idx] for aw in aux_wins_m], dim=0))
            if past_aud_all is not None and fut_aud_all is not None:
                past_aud_chunks.append(past_aud_all[t_grid])
                fut_aud_chunks.append(fut_aud_all[t_grid])
            if fut_rhy_all is not None:
                fut_rhy_chunks.append(fut_rhy_all[t_grid])
            if cf_list is not None and ct_list is not None and cv_list is not None:
                cf_chunks.append(torch.stack([t[t_grid] for t in cf_list], dim=0))
                ct_chunks.append(torch.stack([t[t_grid] for t in ct_list], dim=0))
                cv_chunks.append(torch.stack([t[t_grid] for t in cv_list], dim=0))

            slice_meta.append((c_pos, s0, s1))
            pending_anchors += take
            s0 = s1
            if pending_anchors >= anchor_bs:
                _flush()

        del prev_wins_m, aux_wins_m, past_aud_all, fut_aud_all, fut_rhy_all, payload

    _flush()
    return pending_fallback


def eval_ddcl_unfolded_chart(
    eval_model: nn.Module,
    payload: dict[str, Any],
    *,
    ctx: int,
    k_steps: int,
    step_bs: int,
    modes: tuple[int, ...],
    device: torch.device,
    eval_amp: torch.dtype | None,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    ddcl_target_steps: int = 1,
) -> None:
    """Evaluate one device-resident O(N) DDCL chart payload via chunked ``unfold``."""
    n = int(payload["n_steps"])
    m_cnt = len(modes)
    mode_arr = np.empty((m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32)

    prev_wins_m = [p.unfold(0, ctx, 1) for p in payload["pad_prev"]]
    aux_wins_m = [a.unfold(0, ctx, 1).movedim(-1, 1) for a in payload["pad_aux"]]
    pad_aud_left = payload["pad_aud_left"]
    pad_aud_right = payload["pad_aud_right"]
    past_aud_all = (
        pad_aud_left.unfold(0, k_steps, 1).movedim(-1, 1)
        if pad_aud_left is not None
        else None
    )
    fut_aud_all = (
        torch.flip(pad_aud_right.unfold(0, k_steps, 1).movedim(-1, 1), dims=(1,))
        if pad_aud_right is not None
        else None
    )
    pad_rhy_right = payload["pad_rhy_right"]
    fut_rhy_all = (
        torch.flip(pad_rhy_right.unfold(0, k_steps, 1).movedim(-1, 1), dims=(1,))
        if pad_rhy_right is not None
        else None
    )
    cf_list = payload["cf"]
    ct_list = payload["ct"]
    cv_list = payload["cv"]

    k_tgt = max(1, int(ddcl_target_steps))
    k_eff = min(k_tgt, n, ctx)
    if k_eff > 1 and n > 1:
        full_blocks = n // k_eff
        rem = n % k_eff
        anchors = [(j + 1) * k_eff - 1 for j in range(full_blocks)] + (
            [n - 1] if rem > 0 else []
        )
        anchor_bs = max(1, min(step_bs, max(32, step_bs // k_eff)))
        offsets = torch.arange(-k_eff + 1, 1, device=device, dtype=torch.long)
        for a0 in range(0, len(anchors), anchor_bs):
            a1 = min(len(anchors), a0 + anchor_bs)
            a_chunk = anchors[a0:a1]
            b_a = len(a_chunk)
            a_idx = torch.tensor(a_chunk, device=device, dtype=torch.long)
            t_grid = a_idx.unsqueeze(1) + offsets.unsqueeze(0)  # (b_a, k_eff)

            prev_t = (
                prev_wins_m[0][a_idx].contiguous()
                if m_cnt == 1
                else torch.cat([pw[a_idx] for pw in prev_wins_m], dim=0).contiguous()
            )
            aux_t = (
                aux_wins_m[0][a_idx].contiguous()
                if m_cnt == 1
                else torch.cat([aw[a_idx] for aw in aux_wins_m], dim=0).contiguous()
            )
            kwargs = ddcl_eval_chunks.build_unfolded_chunk_kwargs(
                idx_sel=t_grid,
                batch_n=b_a,
                m_cnt=m_cnt,
                past_aud_all=past_aud_all,
                fut_aud_all=fut_aud_all,
                fut_rhy_all=fut_rhy_all,
                cf_list=cf_list,
                ct_list=ct_list,
                cv_list=cv_list,
                target_steps=k_eff,
            )
            chunk_logits = eval_common.resolve_facade_hook(
                "_eval_ddcl_device_batch", ddcl_eval_chunks.eval_ddcl_device_batch
            )(eval_model, prev_t, aux_t, kwargs, device, eval_amp).reshape(
                m_cnt, b_a, k_eff, constants.N_ARROW_CLASSES
            )
            for loc_i in range(b_a):
                global_a = a0 + loc_i
                if global_a < full_blocks:
                    dst0 = global_a * k_eff
                    mode_arr[:, dst0 : dst0 + k_eff] = chunk_logits[:, loc_i]
                else:
                    mode_arr[:, n - rem : n] = chunk_logits[:, loc_i, -rem:]
    else:
        for s0 in range(0, n, step_bs):
            s1 = min(n, s0 + step_bs)
            seg_len = s1 - s0
            prev_t = (
                prev_wins_m[0][s0:s1].contiguous()
                if m_cnt == 1
                else torch.cat([pw[s0:s1] for pw in prev_wins_m], dim=0).contiguous()
            )
            aux_t = (
                aux_wins_m[0][s0:s1].contiguous()
                if m_cnt == 1
                else torch.cat([aw[s0:s1] for aw in aux_wins_m], dim=0).contiguous()
            )
            kwargs = ddcl_eval_chunks.build_unfolded_chunk_kwargs(
                idx_sel=slice(s0, s1),
                batch_n=seg_len,
                m_cnt=m_cnt,
                past_aud_all=past_aud_all,
                fut_aud_all=fut_aud_all,
                fut_rhy_all=fut_rhy_all,
                cf_list=cf_list,
                ct_list=ct_list,
                cv_list=cv_list,
                target_steps=None,
            )
            chunk_logits = eval_common.resolve_facade_hook(
                "_eval_ddcl_device_batch", ddcl_eval_chunks.eval_ddcl_device_batch
            )(eval_model, prev_t, aux_t, kwargs, device, eval_amp)
            mode_arr[:, s0:s1] = chunk_logits.reshape(
                m_cnt, seg_len, constants.N_ARROW_CLASSES
            )

    final_logits = eval_common.finalize_mode_logits(
        mode_arr,
        modes,
        k4_tta=k4_tta,
        k4_tta_blend_mode=k4_tta_blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
    )
    on_chart_logits(int(payload["c_idx"]), payload["chart"], final_logits, mode_arr[0])


def dispatch_ddcl_charts_flattened(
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
    use_tpu: bool,
    ddcl_batch_size: int | None,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    ema_swapper: eval_common.EmaParamSwapper | None = None,
    on_ema_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ]
    | None = None,
    ddcl_target_steps: int = 1,
    _use_unfold_path: bool | None = None,
) -> None:
    """Pack DDCL steps across charts into flat step-row batches and emit logits.

    When ``ema_swapper`` and ``on_ema_chart_logits`` are provided, each
    step-row chunk (or compact O(N) chart payload on the CUDA ``unfold`` path)
    is built and copied onto ``device`` once and evaluated under both live and
    EMA parameters via bounded-memory super-chunks.
    """
    if not non_empty:
        return

    ds = experiment.dataset
    mc = experiment.model
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)
    modes: tuple[int, ...] = constants.MIRROR_MODES if k4_tta else (0,)
    m_cnt = len(modes)
    chunk_rows = eval_common.resolve_ddcl_eval_batch_size(
        device, ddcl_batch_size, model_config=mc
    )
    step_bs = max(1, chunk_rows // m_cnt)
    target_rows = m_cnt * step_bs
    has_dual_ema = ema_swapper is not None and on_ema_chart_logits is not None
    max_cache_bytes = eval_common.resolve_facade_hook(
        "_resolve_dual_ema_cache_bytes", eval_common.resolve_dual_ema_cache_bytes
    )(device)
    use_unfold = (
        (device.type == "cuda" and not use_tpu)
        if _use_unfold_path is None
        else bool(_use_unfold_path)
    )

    eval_model.eval()
    if use_unfold:
        ctx = int(ds.context_len)
        k_steps = int(ds.ddcl_audio_steps)
        if not has_dual_ema and min(max(1, int(ddcl_target_steps)), ctx) > 1:
            pending_fallback = eval_ddcl_unfolded_packed_charts(
                eval_model,
                non_empty,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                eval_amp=eval_amp,
                modes=modes,
                chunk_rows=chunk_rows,
                step_bs=step_bs,
                include_motif_v3=include_motif_v3,
                motif_v3_k=motif_v3_k,
                on_chart_logits=on_chart_logits,
                ddcl_target_steps=ddcl_target_steps,
            )
            if not pending_fallback:
                return
            non_empty = pending_fallback
        else:
            pending_gpu_charts: list[dict[str, Any]] = []
            pending_fallback = []
            pending_bytes = 0

            def _flush_pending_gpu_ema() -> None:
                nonlocal pending_bytes
                if not pending_gpu_charts:
                    return
                assert ema_swapper is not None and on_ema_chart_logits is not None
                with ema_swapper:
                    for p_payload in pending_gpu_charts:
                        eval_ddcl_unfolded_chart(
                            eval_model,
                            p_payload,
                            ctx=ctx,
                            k_steps=k_steps,
                            step_bs=step_bs,
                            modes=modes,
                            device=device,
                            eval_amp=eval_amp,
                            k4_tta=k4_tta,
                            k4_tta_blend_mode=k4_tta_blend_mode,
                            k4_tta_keep_step0=k4_tta_keep_step0,
                            on_chart_logits=on_ema_chart_logits,
                            ddcl_target_steps=ddcl_target_steps,
                        )
                pending_gpu_charts.clear()
                pending_bytes = 0

            for c_idx, chart in non_empty:
                payload = ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
                    c_idx,
                    chart,
                    experiment,
                    modes=modes,
                    device=device,
                    eval_amp=eval_amp,
                    audio_corruption=audio_corruption,
                    seed=seed,
                    include_motif_v3=include_motif_v3,
                    motif_v3_k=motif_v3_k,
                )
                if payload is None:
                    pending_fallback.append((c_idx, chart))
                    continue
                eval_ddcl_unfolded_chart(
                    eval_model,
                    payload,
                    ctx=ctx,
                    k_steps=k_steps,
                    step_bs=step_bs,
                    modes=modes,
                    device=device,
                    eval_amp=eval_amp,
                    k4_tta=k4_tta,
                    k4_tta_blend_mode=k4_tta_blend_mode,
                    k4_tta_keep_step0=k4_tta_keep_step0,
                    on_chart_logits=on_chart_logits,
                    ddcl_target_steps=ddcl_target_steps,
                )
                if has_dual_ema:
                    pending_bytes += ddcl_eval_chunks.estimate_ddcl_payload_bytes(
                        payload
                    )
                    pending_gpu_charts.append(payload)
                    if pending_bytes >= max_cache_bytes:
                        _flush_pending_gpu_ema()

            if has_dual_ema:
                _flush_pending_gpu_ema()
            if not pending_fallback:
                return
            non_empty = pending_fallback

    active_logits: dict[int, np.ndarray] = {}
    ema_active_logits: dict[int, np.ndarray] = {}
    pending_ema: list[
        tuple[
            list[tuple[int, int, datasets.SelectionChart, int, int]],
            int,
            int,
            torch.Tensor,
            torch.Tensor,
            dict[str, Any],
        ]
    ] = []
    pending_bytes = 0

    def _flush_pending_ema() -> None:
        nonlocal pending_bytes
        if not pending_ema:
            return
        assert ema_swapper is not None and on_ema_chart_logits is not None
        with ema_swapper:
            for (
                p_segs,
                p_actual_rows,
                p_chunk_steps,
                p_prev_t,
                p_aux_t,
                p_kw,
            ) in pending_ema:
                ema_flat = eval_common.resolve_facade_hook(
                    "_eval_ddcl_device_batch", ddcl_eval_chunks.eval_ddcl_device_batch
                )(eval_model, p_prev_t, p_aux_t, p_kw, device, eval_amp)[:p_actual_rows]
                ddcl_eval_chunks.record_ddcl_chunk_logits(
                    ema_flat,
                    p_segs,
                    p_chunk_steps,
                    modes,
                    ema_active_logits,
                    k4_tta=k4_tta,
                    k4_tta_blend_mode=k4_tta_blend_mode,
                    k4_tta_keep_step0=k4_tta_keep_step0,
                    on_chart_logits=on_ema_chart_logits,
                )
        pending_ema.clear()
        pending_bytes = 0

    chunk_iter = ddcl_eval_chunks.iter_ddcl_eval_chunks(
        non_empty,
        experiment,
        modes=modes,
        step_bs=step_bs,
        target_rows=target_rows,
        use_tpu=use_tpu,
        audio_corruption=audio_corruption,
        seed=seed,
        include_motif_v3=include_motif_v3,
        motif_v3_k=motif_v3_k,
    )
    chunk_stream = (
        eval_common.prefetch_iter(chunk_iter, maxsize=2)
        if device.type == "cuda"
        else chunk_iter
    )
    for chunk_segs, chunk_steps, actual_rows, merged_batch in chunk_stream:
        prev_t, aux_t, model_kw = ddcl_eval_chunks.ddcl_batch_to_device(
            merged_batch, device, eval_amp
        )
        flat_logits = eval_common.resolve_facade_hook(
            "_eval_ddcl_device_batch", ddcl_eval_chunks.eval_ddcl_device_batch
        )(eval_model, prev_t, aux_t, model_kw, device, eval_amp)[:actual_rows]
        ddcl_eval_chunks.record_ddcl_chunk_logits(
            flat_logits,
            chunk_segs,
            chunk_steps,
            modes,
            active_logits,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            on_chart_logits=on_chart_logits,
        )
        if has_dual_ema:
            pending_bytes += ddcl_eval_chunks.estimate_ddcl_device_batch_bytes(
                prev_t, aux_t, model_kw
            )
            pending_ema.append(
                (chunk_segs, actual_rows, chunk_steps, prev_t, aux_t, model_kw)
            )
            if pending_bytes >= max_cache_bytes:
                _flush_pending_ema()

    if has_dual_ema:
        _flush_pending_ema()


__all__ = [
    "eval_ddcl_unfolded_packed_charts",
    "eval_ddcl_unfolded_chart",
    "dispatch_ddcl_charts_flattened",
]
