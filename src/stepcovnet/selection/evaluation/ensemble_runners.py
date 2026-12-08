"""Fused and per-member CUDA Graph / dynamic step runner initialization."""

from __future__ import annotations

import gc
import warnings
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from stepcovnet.selection import config
from stepcovnet.selection import meta_stacker as meta_stacker_mod
from stepcovnet.selection.evaluation import (
    ensemble_prepare,
    member_prefill_inplace,
    static_runners,
)
from stepcovnet.selection.evaluation import fused_runner as fused_runner_mod


def _init_cache_from_ms(
    ms: dict[str, Any],
    *,
    batch_size: int,
    bucket_len: int,
    valid_pad_t: torch.Tensor | None = None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
    static_cache: bool,
    use_unique_rows: bool = False,
) -> dict[str, Any]:
    """Build padded member cache from prefilled member GPU inputs ``ms``."""
    if (
        use_unique_rows
        and not static_cache
        and valid_pad_t is None
        and ms.get("unique_inv_idx") is not None
    ):
        return fused_runner_mod.init_member_cache_padded(
            ms["model"],
            ms["ds"],
            ms["mc"],
            batch_size=int(ms["unique_count"]),
            bucket_len=bucket_len,
            valid_pad_t=ms["unique_valid_pad_t"],
            aux_pad_t=ms["unique_aux_pad_t"],
            pre_audio_ctx=ms["unique_pre_audio_ctx"],
            pre_biaudio_ctx=ms["unique_pre_biaudio_ctx"],
            ddc_pre_step_mert=ms["unique_ddc_pre_step_mert"],
            ddcl_pre_audio_feats=ms["unique_ddcl_pre_audio_feats"],
            device=device,
            amp_dtype=amp_dtype,
            act_dtype=act_dtype,
            static_cache=False,
        )
    return fused_runner_mod.init_member_cache_padded(
        ms["model"],
        ms["ds"],
        ms["mc"],
        batch_size=batch_size,
        bucket_len=bucket_len,
        valid_pad_t=ms["valid_pad_t"] if valid_pad_t is None else valid_pad_t,
        aux_pad_t=ms["aux_pad_t"],
        pre_audio_ctx=ms["pre_audio_ctx"],
        pre_biaudio_ctx=ms["pre_biaudio_ctx"],
        ddc_pre_step_mert=ms["ddc_pre_step_mert"],
        ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
        device=device,
        amp_dtype=amp_dtype,
        act_dtype=act_dtype,
        static_cache=static_cache,
    )


def setup_ensemble_runners(
    prep: ensemble_prepare.EnsembleBatchPrep,
    *,
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    weights: Sequence[float],
    blend_mode: str,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    device: torch.device,
    compile_step: bool,
    compile_step_inductor: bool,
) -> tuple[fused_runner_mod.FusedEnsembleStepRunner | None, bool]:
    """Initialize either a fused CUDA Graph ensemble runner or per-member runners."""
    m_cnt = len(loaded_models)
    fused_runner: fused_runner_mod.FusedEnsembleStepRunner | None = None
    used_fused_hit = False

    if compile_step and device.type == "cuda" and m_cnt > 1:
        gru_w = getattr(getattr(meta_stacker, "seq_gru", None), "weight_ih_l0", None)
        fused_rkey = (
            prep.b_cnt,
            prep.bucket_len,
            tuple(id(m) for m, _ in loaded_models),
            (
                (
                    id(meta_stacker),
                    int(getattr(meta_stacker, "_apply_version", 0)),
                    int(gru_w.data_ptr()) if isinstance(gru_w, torch.Tensor) else 0,
                )
                if meta_stacker is not None
                else 0
            ),
            tuple(float(w) for w in weights),
            str(blend_mode),
            prep.amp_dtype,
            prep.aux_dims_by_grp,
            prep.v3_specs_by_grp,
            tuple(prep.member_aux_gidx),
            tuple(prep.member_v3_gidx),
            bool(compile_step_inductor),
            bool(prep.weight_int8),
        )
        cached_fused = static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.get(fused_rkey)
        if cached_fused is not None:
            stream_ok = True
            hit_gpu_cache: dict[str, dict[Any, Any]] = {}
            for mi, mp in enumerate(prep.member_prepared):
                ms = fused_runner_mod.prefill_member_gpu_inputs(
                    mp,
                    b_cnt=prep.b_cnt,
                    max_n=prep.max_n,
                    bucket_len=prep.bucket_len,
                    device=device,
                    amp_dtype=prep.amp_dtype,
                    act_dtype=prep.act_dtype,
                    expand_to_batch=False,
                    include_unique=True,
                    shared_gpu_cache=hit_gpu_cache,
                )
                ok_m = member_prefill_inplace.copy_ms_into_static_cache(
                    cached_fused.member_caches[mi],
                    ms,
                    batch_size=prep.b_cnt,
                    bucket_len=prep.bucket_len,
                    act_dtype=prep.act_dtype,
                    device=device,
                    amp_dtype=prep.amp_dtype,
                )
                del ms
                fused_runner_mod.trim_cuda_prefill_pool_if_high(device)
                if not ok_m:
                    stream_ok = False
                    break
            hit_gpu_cache.clear()
            del hit_gpu_cache
            if stream_ok:
                if cached_fused.meta_hidden_buf is not None:
                    cached_fused.meta_hidden_buf.zero_()
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[fused_rkey] = (
                    static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(fused_rkey)
                )
                fused_runner = cached_fused
                used_fused_hit = True
                static_runners.STATIC_STEP_RUNNER_STATS["hits"] += m_cnt
            else:
                cached_fused = None
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(fused_rkey, None)
                gc.collect()
                torch.cuda.empty_cache()

        if fused_runner is None:
            static_runners.evict_stale_fused_runners(
                fused_rkey, loaded_models, device=device
            )
            fused_runner_mod.guard_cuda_vram_headroom(
                loaded_models,
                b_cnt=prep.b_cnt,
                bucket_len=prep.bucket_len,
                device=device,
                active_fused_key=fused_rkey,
            )
            fresh_caches_list: list[dict[str, Any]] = []
            cap_gpu_cache: dict[str, dict[Any, Any]] = {}
            for mp in prep.member_prepared:
                ms = fused_runner_mod.prefill_member_gpu_inputs(
                    mp,
                    b_cnt=prep.b_cnt,
                    max_n=prep.max_n,
                    bucket_len=prep.bucket_len,
                    device=device,
                    amp_dtype=prep.amp_dtype,
                    act_dtype=prep.act_dtype,
                    expand_to_batch=True,
                    include_unique=False,
                    shared_gpu_cache=cap_gpu_cache,
                )
                fresh_caches_list.append(
                    _init_cache_from_ms(
                        ms,
                        batch_size=prep.b_cnt,
                        bucket_len=prep.bucket_len,
                        device=device,
                        amp_dtype=prep.amp_dtype,
                        act_dtype=prep.act_dtype,
                        static_cache=True,
                    )
                )
                del ms
                fused_runner_mod.trim_cuda_prefill_pool_if_high(device)
            cap_gpu_cache.clear()
            del cap_gpu_cache
            try:
                fused_runner = fused_runner_mod.FusedEnsembleStepRunner(
                    models_list=[mp["model"] for mp in prep.member_prepared],
                    member_caches=fresh_caches_list,
                    member_aux_gidx=prep.member_aux_gidx,
                    member_v3_gidx=prep.member_v3_gidx,
                    aux_dims_by_grp=prep.aux_dims_by_grp,
                    v3_specs_by_grp=prep.v3_specs_by_grp,
                    weights=weights,
                    blend_mode=blend_mode,
                    meta_stacker=meta_stacker,
                    tail_dim=int(prep.cpu_tail_np.shape[1]),
                    batch_size=prep.b_cnt,
                    bucket_len=prep.bucket_len,
                    device=device,
                    amp_dtype=prep.amp_dtype,
                    act_dtype=prep.act_dtype,
                    use_compile=bool(compile_step_inductor),
                    compile_member_mask=None,
                )
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[fused_rkey] = fused_runner
                static_runners.STATIC_STEP_RUNNER_STATS["captures"] += m_cnt
                del fresh_caches_list
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"Fused ensemble CUDAGraph setup failed; falling back to per-member runners: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
                fused_runner = None
    else:
        if compile_step and device.type == "cuda":
            static_runners.evict_stale_fused_runners(None, loaded_models, device=device)
            static_runners.evict_stale_static_runners(
                loaded_models,
                b_cnt=prep.b_cnt,
                bucket_len=prep.bucket_len,
                device=device,
            )
            fused_runner_mod.guard_cuda_vram_headroom(
                loaded_models,
                b_cnt=prep.b_cnt,
                bucket_len=prep.bucket_len,
                device=device,
            )

    if fused_runner is None:
        if compile_step and device.type == "cuda" and m_cnt > 1:
            static_runners.evict_stale_fused_runners(None, loaded_models, device=device)
            static_runners.evict_stale_static_runners(
                loaded_models,
                b_cnt=prep.b_cnt,
                bucket_len=prep.bucket_len,
                device=device,
            )
            fused_runner_mod.guard_cuda_vram_headroom(
                loaded_models,
                b_cnt=prep.b_cnt,
                bucket_len=prep.bucket_len,
                device=device,
            )
        fb_gpu_cache: dict[str, dict[Any, Any]] = {}
        for mp in prep.member_prepared:
            will_compile_member = bool(compile_step and device.type == "cuda")
            ms = fused_runner_mod.prefill_member_gpu_inputs(
                mp,
                b_cnt=prep.b_cnt,
                max_n=prep.max_n,
                bucket_len=prep.bucket_len,
                device=device,
                amp_dtype=prep.amp_dtype,
                act_dtype=prep.act_dtype,
                expand_to_batch=True,
                include_unique=will_compile_member,
                shared_gpu_cache=fb_gpu_cache,
            )
            mdl_m = ms["model"]
            ds_m = ms["ds"]
            runner_m: static_runners.StaticMemberStepRunner | None = None
            dyn_cache_m: dict[str, Any] | None = None
            if will_compile_member:
                try:
                    use_compile_member = True
                    cand_rkey = (
                        prep.b_cnt,
                        prep.bucket_len,
                        prep.amp_dtype,
                        ms["include_motif_v3"],
                        ms["cand_slots"] if ms["include_motif_v3"] else 0,
                        ms["cand_dim"] if ms["include_motif_v3"] else 0,
                        use_compile_member,
                        int(ds_m.context_len),
                        bool(prep.weight_int8),
                    )
                    per_model_cache = static_runners.STATIC_STEP_RUNNER_CACHE.get(mdl_m)
                    if per_model_cache is None:
                        per_model_cache = {}
                        static_runners.STATIC_STEP_RUNNER_CACHE[mdl_m] = per_model_cache
                    cached_runner = per_model_cache.get(cand_rkey)
                    if cached_runner is not None:
                        fresh_inputs = _init_cache_from_ms(
                            ms,
                            batch_size=prep.b_cnt,
                            bucket_len=prep.bucket_len,
                            device=device,
                            amp_dtype=prep.amp_dtype,
                            act_dtype=prep.act_dtype,
                            static_cache=False,
                            use_unique_rows=True,
                        )
                        if cached_runner.reset_for_song(
                            fresh_inputs, src_row_index=ms.get("unique_inv_idx")
                        ):
                            runner_m = cached_runner
                            static_runners.STATIC_STEP_RUNNER_STATS["hits"] += 1
                    if runner_m is None:
                        if any(k != cand_rkey for k in per_model_cache):
                            per_model_cache.clear()
                        fresh_cache = _init_cache_from_ms(
                            ms,
                            batch_size=prep.b_cnt,
                            bucket_len=prep.bucket_len,
                            device=device,
                            amp_dtype=prep.amp_dtype,
                            act_dtype=prep.act_dtype,
                            static_cache=True,
                        )
                        runner_m = static_runners.StaticMemberStepRunner(
                            mdl_m,
                            batch_size=prep.b_cnt,
                            bucket_len=prep.bucket_len,
                            device=device,
                            amp_dtype=prep.amp_dtype,
                            act_dtype=prep.act_dtype,
                            aux_dim=ds_m.aux_dim,
                            include_motif_v3=ms["include_motif_v3"],
                            cand_slots=ms["cand_slots"],
                            cand_dim=ms["cand_dim"],
                            init_cache=fresh_cache,
                            use_compile=use_compile_member,
                        )
                        per_model_cache[cand_rkey] = runner_m
                        static_runners.STATIC_STEP_RUNNER_STATS["captures"] += 1
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(
                        f"CUDAGraph step runner setup failed for {type(mdl_m).__name__}; "
                        f"falling back to eager static decoding: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    runner_m = None
            if runner_m is None:
                dyn_cache_m = _init_cache_from_ms(
                    ms,
                    batch_size=prep.b_cnt,
                    bucket_len=prep.max_n,
                    valid_pad_t=ms["valid_pad_t"][:, : prep.max_n],
                    device=device,
                    amp_dtype=prep.amp_dtype,
                    act_dtype=prep.act_dtype,
                    static_cache=False,
                )
            mp["runner"] = runner_m
            mp["dyn_cache"] = dyn_cache_m
            del ms
            fused_runner_mod.trim_cuda_prefill_pool_if_high(device)
        fb_gpu_cache.clear()
        del fb_gpu_cache
    return fused_runner, used_fused_hit


__all__ = ["setup_ensemble_runners"]
