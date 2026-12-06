"""DDCL GPU chunk packing, payload building, and device-batch evaluation."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.selection import config, constants, datasets
from stepcovnet.selection.evaluation import eval_common


def ddcl_batch_to_device(
    batch: dict[str, np.ndarray],
    device: torch.device,
    eval_amp: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Move one DDCL NumPy evaluation batch onto ``device``."""
    prev_t = torch.from_numpy(batch["prev_tokens"]).to(device)
    aux_t = torch.from_numpy(batch["aux"]).to(device)
    kwargs: dict[str, Any] = {}
    if "past_audio" in batch:
        kwargs["past_audio"] = eval_common.to_audio_tensor(
            batch["past_audio"], device, eval_amp
        )
        kwargs["future_audio"] = eval_common.to_audio_tensor(
            batch["future_audio"], device, eval_amp
        )
    if "future_rhythm" in batch:
        kwargs["future_rhythm"] = torch.from_numpy(batch["future_rhythm"]).to(device)
    if "motif_cand_feats" in batch:
        kwargs["motif_cand_feats"] = torch.from_numpy(batch["motif_cand_feats"]).to(
            device
        )
        kwargs["motif_cand_targets"] = torch.from_numpy(batch["motif_cand_targets"]).to(
            device
        )
        kwargs["motif_cand_valid"] = torch.from_numpy(batch["motif_cand_valid"]).to(
            device
        )
    return prev_t, aux_t, kwargs


def eval_ddcl_device_batch(
    model: nn.Module,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    kwargs: dict[str, Any],
    device: torch.device,
    eval_amp: torch.dtype | None,
) -> np.ndarray:
    """Execute one device-resident DDCL mini-batch forward returning float32 logits."""
    with runtime.autocast_context(device, eval_amp):
        out = model(prev_t, aux_t, **kwargs)
    return out["logits"].float().detach().cpu().numpy()


def estimate_ddcl_device_batch_bytes(
    prev_t: torch.Tensor, aux_t: torch.Tensor, kwargs: dict[str, Any]
) -> int:
    """Estimate total device memory bytes of one device-resident DDCL batch."""
    total = (
        prev_t.numel() * prev_t.element_size() + aux_t.numel() * aux_t.element_size()
    )
    for val in kwargs.values():
        if isinstance(val, torch.Tensor):
            total += val.numel() * val.element_size()
    return total


def run_ddcl_step_batch(
    model: nn.Module,
    batch: dict[str, np.ndarray],
    device: torch.device,
    eval_amp: torch.dtype | None,
) -> np.ndarray:
    """Execute one DDCL mini-batch forward pass returning float32 logits."""
    prev_t, aux_t, kwargs = ddcl_batch_to_device(batch, device, eval_amp)
    return eval_common.resolve_facade_hook(
        "_eval_ddcl_device_batch", eval_ddcl_device_batch
    )(model, prev_t, aux_t, kwargs, device, eval_amp)


def record_ddcl_chunk_logits(
    flat_logits: np.ndarray,
    chunk_segs: Sequence[tuple[int, int, datasets.SelectionChart, int, int]],
    chunk_steps: int,
    modes: tuple[int, ...],
    active_logits: dict[int, np.ndarray],
    *,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
) -> None:
    """Scatter flat chunk logits into per-chart buffers and emit completed charts."""
    m_cnt = len(modes)
    logits_by_mode = flat_logits.reshape(m_cnt, chunk_steps, constants.N_ARROW_CLASSES)
    step_off = 0
    for chart_pos, c_idx, chart, s0, s1 in chunk_segs:
        seg_len = s1 - s0
        n = int(chart.n_steps)
        buf = active_logits.get(chart_pos)
        if buf is None:
            buf = np.empty((m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32)
            active_logits[chart_pos] = buf
        buf[:, s0:s1] = logits_by_mode[:, step_off : step_off + seg_len]
        step_off += seg_len
        if s1 == n:
            mode_arr = active_logits.pop(chart_pos)
            final_logits = eval_common.finalize_mode_logits(
                mode_arr,
                modes,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
            )
            on_chart_logits(c_idx, chart, final_logits, mode_arr[0])


def iter_ddcl_eval_chunks(
    non_empty: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    modes: tuple[int, ...],
    step_bs: int,
    target_rows: int,
    use_tpu: bool,
    audio_corruption: str,
    seed: int,
    include_motif_v3: bool,
    motif_v3_k: int,
) -> Iterator[
    tuple[
        list[tuple[int, int, datasets.SelectionChart, int, int]],
        int,
        int,
        dict[str, np.ndarray],
    ]
]:
    """Yield merged DDCL NumPy step-row chunks for sequential or prefetched eval."""
    ds = experiment.dataset
    mc = experiment.model
    m_cnt = len(modes)
    cur_pos = 0
    cur_step = 0
    while cur_pos < len(non_empty):
        rem = step_bs
        chunk_steps = 0
        chunk_segs: list[tuple[int, int, datasets.SelectionChart, int, int]] = []
        while rem > 0 and cur_pos < len(non_empty):
            c_idx, chart = non_empty[cur_pos]
            n = int(chart.n_steps)
            take = min(rem, n - cur_step)
            chunk_segs.append((cur_pos, c_idx, chart, cur_step, cur_step + take))
            cur_step += take
            chunk_steps += take
            rem -= take
            if cur_step >= n:
                cur_pos += 1
                cur_step = 0

        actual_rows = m_cnt * chunk_steps
        batch_rows = (
            target_rows if (use_tpu and actual_rows < target_rows) else actual_rows
        )
        zero_copy = m_cnt == 1 and len(chunk_segs) == 1 and batch_rows == actual_rows
        merged_batch: dict[str, np.ndarray] | None = None

        for m_i, mode_m in enumerate(modes):
            row_base = m_i * chunk_steps
            step_off = 0
            for _, c_idx, chart, s0, s1 in chunk_segs:
                seg_len = s1 - s0
                seg_dict = datasets.build_ddcl_step_examples(
                    chart,
                    np.arange(s0, s1, dtype=np.int64),
                    ds,
                    mirror_mode=mode_m,
                    audio_corruption=audio_corruption,
                    corruption_seed=int(seed) + c_idx,
                    include_future_rhythm=mc.use_ddcl_future_rhythm,
                    include_motif_v3=include_motif_v3,
                    motif_v3_top_k=motif_v3_k,
                )
                if zero_copy:
                    merged_batch = seg_dict
                    break
                if merged_batch is None:
                    merged_batch = {
                        k: np.empty((batch_rows, *v.shape[1:]), dtype=v.dtype)
                        for k, v in seg_dict.items()
                    }
                r0 = row_base + step_off
                r1 = r0 + seg_len
                for k, v in seg_dict.items():
                    merged_batch[k][r0:r1] = v
                step_off += seg_len

        assert merged_batch is not None
        if batch_rows > actual_rows:
            for arr in merged_batch.values():
                arr[actual_rows:batch_rows] = arr[actual_rows - 1 : actual_rows]
        yield chunk_segs, chunk_steps, actual_rows, merged_batch


def estimate_ddcl_payload_bytes(payload: dict[str, Any]) -> int:
    """Estimate total device memory bytes of one compact O(N) DDCL GPU chart payload."""
    total = 0
    for key in ("pad_prev", "pad_aux", "cf", "ct", "cv"):
        vals = payload.get(key)
        if vals is not None:
            for t in vals:
                total += int(t.numel() * t.element_size())
    for key in ("pad_aud_left", "pad_aud_right", "pad_rhy_right"):
        t = payload.get(key)
        if t is not None:
            total += int(t.numel() * t.element_size())
    return total


def build_ddcl_gpu_chart_payload(
    c_idx: int,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    modes: tuple[int, ...],
    device: torch.device,
    eval_amp: torch.dtype | None,
    audio_corruption: str,
    seed: int,
    include_motif_v3: bool,
    motif_v3_k: int,
) -> dict[str, Any] | None:
    """Prepare and move compact O(N) DDCL chart tensors onto ``device`` once."""
    ds = experiment.dataset
    mc = experiment.model
    n = int(chart.n_steps)
    ctx = int(ds.context_len)
    k_steps = int(ds.ddcl_audio_steps)

    pad_aud_left: torch.Tensor | None = None
    pad_aud_right: torch.Tensor | None = None
    if ds.audio_feature_type != constants.AUDIO_TYPE_NONE:
        idx_all = np.arange(n, dtype=np.int64)
        all_step_audio, needed_sorted, gathered, _, _ = (
            datasets._prepare_ddcl_chart_audio(
                chart,
                idx_all,
                ds,
                k_steps,
                pool_ddcl_mert=True,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
            )
        )
        if all_step_audio is None:
            if (
                gathered is not None
                and needed_sorted is not None
                and len(needed_sorted) == n
                and int(needed_sorted[0]) == 0
                and int(needed_sorted[-1]) == n - 1
            ):
                all_step_audio = gathered
            else:
                return None
        aud_t = eval_common.to_audio_tensor(all_step_audio, device, eval_amp)
        if k_steps > 1:
            pad_tail = (0, 0) * (aud_t.ndim - 1)
            pad_aud_left = nn_func.pad(aud_t, (*pad_tail, k_steps - 1, 0), value=0)
            pad_aud_right = nn_func.pad(aud_t, (*pad_tail, 0, k_steps - 1), value=0)
        else:
            pad_aud_left = aud_t
            pad_aud_right = aud_t

    pad_rhy_right: torch.Tensor | None = None
    if mc.use_ddcl_future_rhythm:
        rhy_np = np.stack(
            [chart.delta_beat_prev, chart.delta_beat_next, chart.beat_phase],
            axis=-1,
        ).astype(np.float32, copy=False)
        rhy_t = torch.from_numpy(np.ascontiguousarray(rhy_np)).to(device)
        pad_rhy_right = (
            nn_func.pad(rhy_t, (0, 0, 0, k_steps - 1), value=0.0)
            if k_steps > 1
            else rhy_t
        )

    pad_prev_list: list[torch.Tensor] = []
    pad_aux_list: list[torch.Tensor] = []
    cf_list: list[torch.Tensor] = []
    ct_list: list[torch.Tensor] = []
    cv_list: list[torch.Tensor] = []
    for mode_m in modes:
        prev_seq = np.array(
            chart.get_mirrored_prev_tokens(mode_m), dtype=np.int64, copy=True
        )
        prev_t = torch.from_numpy(prev_seq).to(device)
        pad_prev_list.append(
            nn_func.pad(prev_t, (ctx - 1, 0), value=constants.BLANK_TOKEN_ID)
            if ctx > 1
            else prev_t
        )
        aux_seq = np.ascontiguousarray(
            datasets.build_aux_features(
                chart,
                ds,
                mirror_mode=mode_m,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
            ),
            dtype=np.float32,
        )
        aux_t = torch.from_numpy(aux_seq).to(device)
        pad_aux_list.append(
            nn_func.pad(aux_t, (0, 0, ctx - 1, 0), value=0.0) if ctx > 1 else aux_t
        )
        if include_motif_v3:
            cf, ct, cv = chart.get_motif_v3_candidates(
                ds,
                mirror_mode=mode_m,
                top_k=motif_v3_k,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
            )
            cf_list.append(
                torch.from_numpy(np.ascontiguousarray(cf, dtype=np.float32)).to(device)
            )
            ct_list.append(
                torch.from_numpy(np.ascontiguousarray(ct, dtype=np.int64)).to(device)
            )
            cv_list.append(
                torch.from_numpy(np.ascontiguousarray(cv, dtype=np.bool_)).to(device)
            )

    return {
        "c_idx": c_idx,
        "chart": chart,
        "n_steps": n,
        "pad_prev": pad_prev_list,
        "pad_aux": pad_aux_list,
        "pad_aud_left": pad_aud_left,
        "pad_aud_right": pad_aud_right,
        "pad_rhy_right": pad_rhy_right,
        "cf": cf_list if include_motif_v3 else None,
        "ct": ct_list if include_motif_v3 else None,
        "cv": cv_list if include_motif_v3 else None,
    }


def build_unfolded_chunk_kwargs(
    *,
    idx_sel: Any,
    batch_n: int,
    m_cnt: int,
    past_aud_all: torch.Tensor | None,
    fut_aud_all: torch.Tensor | None,
    fut_rhy_all: torch.Tensor | None,
    cf_list: list[torch.Tensor] | None,
    ct_list: list[torch.Tensor] | None,
    cv_list: list[torch.Tensor] | None,
    target_steps: int | None = None,
) -> dict[str, Any]:
    """Assemble device tensor kwargs for one contiguous or anchor-gathered chunk."""
    kwargs: dict[str, Any] = {}
    if target_steps is not None:
        kwargs["target_steps"] = int(target_steps)

    def _repeat_modes(tensor: torch.Tensor) -> torch.Tensor:
        if m_cnt == 1:
            return tensor
        return (
            tensor.unsqueeze(0)
            .expand(m_cnt, *tensor.shape)
            .reshape(m_cnt * batch_n, *tensor.shape[1:])
        )

    if past_aud_all is not None and fut_aud_all is not None:
        kwargs["past_audio"] = _repeat_modes(past_aud_all[idx_sel].contiguous())
        kwargs["future_audio"] = _repeat_modes(fut_aud_all[idx_sel].contiguous())
    if fut_rhy_all is not None:
        kwargs["future_rhythm"] = _repeat_modes(fut_rhy_all[idx_sel].contiguous())
    if cf_list is not None and ct_list is not None and cv_list is not None:
        kwargs["motif_cand_feats"] = (
            cf_list[0][idx_sel]
            if m_cnt == 1
            else torch.cat([t[idx_sel] for t in cf_list], dim=0)
        )
        kwargs["motif_cand_targets"] = (
            ct_list[0][idx_sel]
            if m_cnt == 1
            else torch.cat([t[idx_sel] for t in ct_list], dim=0)
        )
        kwargs["motif_cand_valid"] = (
            cv_list[0][idx_sel]
            if m_cnt == 1
            else torch.cat([t[idx_sel] for t in cv_list], dim=0)
        )
    return kwargs


def resolve_effective_ddcl_target_steps(
    requested: int,
    experiment: config.SelectionExperimentConfig,
    device: torch.device,
) -> int:
    """Return effective DDCL multi-target steps, auto-scaling pure-LSTM DDCL.

    Args:
        requested: Explicit target steps (``> 0`` wins; ``0`` enables auto).
        experiment: Experiment config matching the model.
        device: Target compute device (TPU always resolves to ``1``).
    """
    if int(requested) > 0:
        return int(requested)
    if (
        experiment.model.model_type not in constants.DDCL_MODEL_TYPES
        or runtime.is_tpu_device(device)
    ):
        return 1
    trained_t = max(1, int(experiment.dataset.ddcl_target_steps))
    if trained_t <= 1 or int(experiment.model.ddcl_attn_layers) > 0:
        return trained_t
    return min(64, max(trained_t, int(experiment.dataset.context_len) // 4))


def resolve_ddcl_unfold_anchor_batch_size(
    device: torch.device,
    chunk_rows: int,
    m_cnt: int,
    *,
    model_config: config.SelectionModelConfig | None = None,
    k_eff: int = 8,
) -> int:
    """Resolve packed anchor-batch budget for unfolded multi-target DDCL eval."""
    target_total_rows = max(1, min(chunk_rows, max(256, chunk_rows // 2)))
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            total_mem = int(torch.cuda.get_device_properties(device).total_memory)
        except (RuntimeError, TypeError, AttributeError):
            total_mem = 12 * 1024**3
        has_attn = model_config is not None and int(model_config.ddcl_attn_layers) > 0
        if total_mem < 16 * 1024**3 or has_attn:
            target_total_rows = min(target_total_rows, 256)
        if total_mem < 10 * 1024**3:
            target_total_rows = min(target_total_rows, 128)
    if int(k_eff) > 8:
        target_total_rows = min(
            target_total_rows, max(16, (target_total_rows * 8) // int(k_eff))
        )
    return max(1, target_total_rows // max(1, m_cnt))


__all__ = [
    "ddcl_batch_to_device",
    "eval_ddcl_device_batch",
    "estimate_ddcl_device_batch_bytes",
    "run_ddcl_step_batch",
    "record_ddcl_chunk_logits",
    "iter_ddcl_eval_chunks",
    "estimate_ddcl_payload_bytes",
    "build_ddcl_gpu_chart_payload",
    "build_unfolded_chunk_kwargs",
    "resolve_effective_ddcl_target_steps",
    "resolve_ddcl_unfold_anchor_batch_size",
]
