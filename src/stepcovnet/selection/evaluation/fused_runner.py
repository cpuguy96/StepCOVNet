"""Fused homogeneous ensemble step runner and CUDA VRAM headroom management."""

from __future__ import annotations

import contextlib
import gc
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import config, constants, models
from stepcovnet.selection import meta_stacker as meta_stacker_mod
from stepcovnet.selection.evaluation import eval_common, freerun_state, static_runners


class FusedEnsembleStepRunner:
    """Single fused CUDAGraph runner executing all M ensemble members + combiner."""

    def __init__(
        self,
        *,
        models_list: Sequence[nn.Module],
        member_caches: list[dict[str, Any]],
        member_aux_gidx: Sequence[int],
        member_v3_gidx: Sequence[int | None],
        aux_dims_by_grp: Sequence[int],
        v3_specs_by_grp: Sequence[tuple[int, int]],
        weights: Sequence[float],
        blend_mode: str,
        meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
        tail_dim: int,
        batch_size: int,
        bucket_len: int,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        act_dtype: torch.dtype,
        use_compile: bool = False,
        compile_member_mask: Sequence[bool] | None = None,
    ) -> None:
        self.models_list = list(models_list)
        self.member_caches = list(member_caches)
        self.member_aux_gidx = list(member_aux_gidx)
        self.member_v3_gidx = list(member_v3_gidx)
        self.batch_size = int(batch_size)
        self.bucket_len = int(bucket_len)
        self.device = device
        self.amp_dtype = amp_dtype
        self.act_dtype = act_dtype
        self.use_compile = bool(use_compile)
        self.compile_member_mask = (
            [bool(v) for v in compile_member_mask]
            if compile_member_mask is not None
            else None
        )
        self.meta_stacker = meta_stacker

        m_cnt = len(self.models_list)
        self.step_idx_t = torch.zeros((), device=device, dtype=torch.long)
        self.prev_tok_buf = torch.full(
            (self.batch_size, 1),
            constants.BLANK_TOKEN_ID,
            device=device,
            dtype=torch.long,
        )
        self.aux_step_bufs = [
            torch.zeros((self.batch_size, 1, int(adim)), device=device, dtype=act_dtype)
            for adim in aux_dims_by_grp
        ]
        self.cf_bufs = [
            torch.zeros(
                (self.batch_size, 1, int(slots), int(cdim)),
                device=device,
                dtype=act_dtype,
            )
            for slots, cdim in v3_specs_by_grp
        ]
        self.ct_bufs = [
            torch.zeros(
                (self.batch_size, 1, int(slots), 4),
                device=device,
                dtype=torch.long,
            )
            for slots, _cdim in v3_specs_by_grp
        ]
        self.cv_bufs = [
            torch.zeros(
                (self.batch_size, 1, int(slots)),
                device=device,
                dtype=torch.bool,
            )
            for slots, _cdim in v3_specs_by_grp
        ]
        self.logits_stack = torch.zeros(
            (self.batch_size, m_cnt, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        self.ens_logits_out = torch.empty(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        self._host_ens_logits = static_runners.alloc_pinned_host_pair(
            (self.batch_size, constants.N_ARROW_CLASSES), torch.float32
        )
        self.weights_t = torch.tensor(weights, device=device, dtype=torch.float32).view(
            1, m_cnt, 1
        )
        self._host_prev_tok = static_runners.alloc_pinned_host_pair(
            (self.batch_size, 1), torch.long
        )
        self._host_aux = [
            static_runners.alloc_pinned_host_pair(
                (self.batch_size, 1, int(adim)), torch.float32
            )
            for adim in aux_dims_by_grp
        ]
        self._host_cf = [
            static_runners.alloc_pinned_host_pair(
                (self.batch_size, 1, int(slots), int(cdim)), torch.float32
            )
            for slots, cdim in v3_specs_by_grp
        ]
        self._host_ct = [
            static_runners.alloc_pinned_host_pair(
                (self.batch_size, 1, int(slots), 4), torch.long
            )
            for slots, _cdim in v3_specs_by_grp
        ]
        self._host_cv = [
            static_runners.alloc_pinned_host_pair(
                (self.batch_size, 1, int(slots)), torch.bool
            )
            for slots, _cdim in v3_specs_by_grp
        ]

        self.legal_buf: torch.Tensor | None = None
        self.crossed_buf: torch.Tensor | None = None
        self.tail_buf: torch.Tensor | None = None
        self.meta_hidden_buf: torch.Tensor | None = None
        self._host_legal: tuple[torch.Tensor, np.ndarray] | None = None
        self._host_crossed: tuple[torch.Tensor, np.ndarray] | None = None
        self._host_tail: tuple[torch.Tensor, np.ndarray] | None = None
        w_t: torch.Tensor | None = None
        nk_onehot: torch.Tensor | None = None
        act_frac: torch.Tensor | None = None
        rank_norm: torch.Tensor | None = None
        if meta_stacker is not None:
            meta_stacker = meta_stacker.to(device)
            meta_stacker.eval()
            self.meta_stacker = meta_stacker
            w_t, nk_onehot, act_frac, rank_norm = meta_stacker._ensure_gpu_meta_buffers(
                device, weights
            )
            self.legal_buf = torch.ones(
                (self.batch_size, constants.N_ARROW_CLASSES),
                device=device,
                dtype=torch.bool,
            )
            self.crossed_buf = torch.zeros(
                (self.batch_size, constants.N_ARROW_CLASSES),
                device=device,
                dtype=torch.float32,
            )
            self.tail_buf = torch.zeros(
                (self.batch_size, int(tail_dim)),
                device=device,
                dtype=torch.float32,
            )
            self._host_legal = static_runners.alloc_pinned_host_pair(
                (self.batch_size, constants.N_ARROW_CLASSES), torch.bool
            )
            self._host_crossed = static_runners.alloc_pinned_host_pair(
                (self.batch_size, constants.N_ARROW_CLASSES), torch.float32
            )
            self._host_tail = static_runners.alloc_pinned_host_pair(
                (self.batch_size, int(tail_dim)), torch.float32
            )
            gru_layers = int(meta_stacker.seq_gru.num_layers)
            gru_hidden = int(meta_stacker.seq_gru.hidden_size)
            self.meta_hidden_buf = torch.zeros(
                (gru_layers, self.batch_size, gru_hidden),
                device=device,
                dtype=torch.float32,
            )

        compiled_member_fns: list[Callable[[], torch.Tensor]] = []
        cm = (
            static_runners.inductor_freezing_context()
            if self.use_compile
            else contextlib.nullcontext()
        )
        with torch.no_grad(), cm:
            for mi in range(m_cnt):
                m_ref = self.models_list[mi]
                c_ref = self.member_caches[mi]
                aux_ref = self.aux_step_bufs[self.member_aux_gidx[mi]]
                vg = self.member_v3_gidx[mi]
                cf_ref = self.cf_bufs[vg] if vg is not None else None
                ct_ref = self.ct_bufs[vg] if vg is not None else None
                cv_ref = self.cv_bufs[vg] if vg is not None else None
                tok_ref = self.prev_tok_buf
                step_ref = self.step_idx_t

                def _make_member_fn(
                    m_obj: nn.Module = m_ref,
                    c_obj: dict[str, Any] = c_ref,
                    t_buf: torch.Tensor = tok_ref,
                    a_buf: torch.Tensor = aux_ref,
                    s_buf: torch.Tensor = step_ref,
                    cf_b: torch.Tensor | None = cf_ref,
                    ct_b: torch.Tensor | None = ct_ref,
                    cv_b: torch.Tensor | None = cv_ref,
                ) -> Callable[[], torch.Tensor]:
                    def _step() -> torch.Tensor:
                        kw: dict[str, Any] = {"step_idx": s_buf}
                        if cf_b is not None:
                            kw["motif_cand_feats"] = cf_b
                            kw["motif_cand_targets"] = ct_b
                            kw["motif_cand_valid"] = cv_b
                        with runtime.autocast_context(device, amp_dtype):
                            out, _ = cast(Any, m_obj).forward_step(
                                t_buf, a_buf, c_obj, **kw
                            )
                        lt = out["logits"]
                        return lt[:, -1] if lt.ndim == 3 else lt

                    return _step

                raw_m_fn = _make_member_fn()
                compile_mi = self.use_compile and (
                    self.compile_member_mask is None
                    or bool(self.compile_member_mask[mi])
                )
                if compile_mi:
                    # Warm eval-only materialized parameter caches (e.g. K4 linear/head)
                    # before Dynamo traces so compiled graphs treat them as constants.
                    self.step_idx_t.fill_(0)
                    raw_m_fn()
                    try:
                        c_m_fn = torch.compile(
                            raw_m_fn, mode="default", fullgraph=False
                        )
                    except Exception:  # noqa: BLE001
                        c_m_fn = raw_m_fn
                else:
                    c_m_fn = raw_m_fn
                compiled_member_fns.append(c_m_fn)

            logits_stack_ref = self.logits_stack
            weights_t_ref = self.weights_t
            ms_ref = self.meta_stacker
            legal_ref = self.legal_buf
            crossed_ref = self.crossed_buf
            tail_ref = self.tail_buf
            hid_ref = self.meta_hidden_buf

            def _raw_tail() -> torch.Tensor:
                if ms_ref is not None:
                    assert (
                        w_t is not None
                        and nk_onehot is not None
                        and act_frac is not None
                        and rank_norm is not None
                        and legal_ref is not None
                        and crossed_ref is not None
                        and tail_ref is not None
                        and hid_ref is not None
                    )
                    out_l, next_h = ms_ref._refine_step_logits_from_gpu_inputs(
                        logits_stack_ref,
                        w_t=w_t,
                        nk_onehot=nk_onehot,
                        act_frac=act_frac,
                        rank_norm=rank_norm,
                        legal_t=legal_ref,
                        crossed_full=crossed_ref,
                        cpu_tail_t=tail_ref,
                        hidden_t=hid_ref,
                    )
                    hid_ref.copy_(next_h)
                    return out_l
                if blend_mode == "logits":
                    return torch.sum(logits_stack_ref * weights_t_ref, dim=1)
                probs_m = torch.softmax(logits_stack_ref, dim=-1)
                blended_p = torch.sum(probs_m * weights_t_ref, dim=1).clamp(min=1e-12)
                return torch.log(blended_p)

            self._tail_fn = _raw_tail
            self._fuse_tail_in_graph = True

            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(4):
                    self.step_idx_t.fill_(0)
                    for mi_g, cfn in enumerate(compiled_member_fns):
                        step_l = cfn()
                        self.logits_stack[:, mi_g, :].copy_(
                            step_l if step_l.dtype == torch.float32 else step_l.float()
                        )
                    if self._fuse_tail_in_graph:
                        self.ens_logits_out.copy_(_raw_tail())
            torch.cuda.current_stream(device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                for mi_g, cfn in enumerate(compiled_member_fns):
                    step_l = cfn()
                    self.logits_stack[:, mi_g, :].copy_(
                        step_l if step_l.dtype == torch.float32 else step_l.float()
                    )
                if self._fuse_tail_in_graph:
                    self.ens_logits_out.copy_(_raw_tail())
            side.synchronize()
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.current_stream(device).synchronize()

        for mc_cache in self.member_caches:
            static_runners.reset_static_mutable_state(
                mc_cache, batch_size=self.batch_size
            )
        if self.meta_hidden_buf is not None:
            self.meta_hidden_buf.zero_()
        self._graph = graph

    def reset_for_song(self, fresh_caches: Sequence[dict[str, Any]]) -> bool:
        """Update static member buffers and reset mutable recurrent/KV/meta states."""
        if len(fresh_caches) != len(self.member_caches):
            return False
        for dst_c, fresh_c in zip(self.member_caches, fresh_caches, strict=True):
            if not static_runners.copy_static_song_cache_inputs(
                dst_c, fresh_c, batch_size=self.batch_size
            ):
                return False
        if self.meta_hidden_buf is not None:
            self.meta_hidden_buf.zero_()
        return True

    def run_step(
        self,
        t_idx: int,
        prev_tok_step_np: np.ndarray,
        aux_np_by_grp: Sequence[np.ndarray],
        v3_np_by_grp: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        legal_np: np.ndarray,
        crossed_np: np.ndarray,
        tail_np: np.ndarray,
    ) -> torch.Tensor:
        """Copy per-step inputs via pinned host buffers and replay fused graph."""
        self.step_idx_t.fill_(t_idx)
        pt_t, pt_np = self._host_prev_tok
        np.copyto(pt_np, prev_tok_step_np)
        self.prev_tok_buf.copy_(pt_t, non_blocking=True)
        for gi, aux_np in enumerate(aux_np_by_grp):
            a_t, a_np = self._host_aux[gi]
            np.copyto(a_np, aux_np)
            self.aux_step_bufs[gi].copy_(a_t, non_blocking=True)
        for gi, (cf_np, ct_np, cv_np) in enumerate(v3_np_by_grp):
            cf_t, cf_dst = self._host_cf[gi]
            ct_t, ct_dst = self._host_ct[gi]
            cv_t, cv_dst = self._host_cv[gi]
            np.copyto(cf_dst, cf_np)
            np.copyto(ct_dst, ct_np)
            np.copyto(cv_dst, cv_np)
            self.cf_bufs[gi].copy_(cf_t, non_blocking=True)
            self.ct_bufs[gi].copy_(ct_t, non_blocking=True)
            self.cv_bufs[gi].copy_(cv_t, non_blocking=True)
        if self.meta_stacker is not None:
            assert (
                self.legal_buf is not None
                and self.crossed_buf is not None
                and self.tail_buf is not None
                and self._host_legal is not None
                and self._host_crossed is not None
                and self._host_tail is not None
            )
            leg_t, leg_dst = self._host_legal
            cr_t, cr_dst = self._host_crossed
            tl_t, tl_dst = self._host_tail
            np.copyto(leg_dst, legal_np)
            np.copyto(cr_dst, crossed_np)
            np.copyto(tl_dst, tail_np)
            self.legal_buf.copy_(leg_t, non_blocking=True)
            self.crossed_buf.copy_(cr_t, non_blocking=True)
            self.tail_buf.copy_(tl_t, non_blocking=True)
        self._graph.replay()
        if not self._fuse_tail_in_graph:
            with torch.no_grad():
                self.ens_logits_out.copy_(self._tail_fn())
        return self.ens_logits_out

    def read_ens_logits_numpy(self) -> np.ndarray:
        """Copy ``ens_logits_out`` into a reusable pinned CPU buffer and return its NumPy view.

        Returns:
            Float32 NumPy view of shape ``(batch_size, 256)`` backed by pinned host memory.
        """
        host_t, host_np = self._host_ens_logits
        host_t.copy_(self.ens_logits_out)
        return host_np


def guard_cuda_vram_headroom(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    *,
    b_cnt: int,
    bucket_len: int,
    device: torch.device,
    min_free_gb: float = 1.0,
    max_reserved_frac: float = 0.85,
) -> bool:
    """Flush stale runners and inactive CUDA pools before WDDM shared-RAM spillover."""
    snap = eval_common.resolve_facade_hook(
        "_cuda_vram_snapshot", static_runners.cuda_vram_snapshot
    )(device)
    if snap is None:
        return False
    _alloc_gb, reserved_gb, free_gb, total_gb = snap
    over_reserved = total_gb > 0.0 and (reserved_gb / total_gb) > max_reserved_frac
    if free_gb >= min_free_gb and not over_reserved:
        return False

    static_runners.evict_stale_static_runners(
        loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    static_runners.STATIC_STEP_RUNNER_STATS["vram_guard_flushes"] += 1
    snap_after = eval_common.resolve_facade_hook(
        "_cuda_vram_snapshot", static_runners.cuda_vram_snapshot
    )(device)
    free_after = snap_after[2] if snap_after is not None else free_gb
    print(
        f"[VRAM GUARD] low VRAM before (B={b_cnt}, L={bucket_len}): "
        f"free {free_gb:.2f}G -> {free_after:.2f}G / {total_gb:.2f}G "
        f"(reserved={reserved_gb:.2f}G)",
        flush=True,
    )
    if free_after < min_free_gb * 0.5:
        print(
            f"[PERF WARNING] WDDM VRAM spillover risk: "
            f"free={free_after:.2f}G/{total_gb:.2f}G after cache flush",
            flush=True,
        )
    return True


def init_member_cache_padded(
    model: nn.Module,
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    batch_size: int,
    bucket_len: int,
    valid_pad_t: torch.Tensor,
    aux_pad_t: torch.Tensor,
    pre_audio_ctx: torch.Tensor | None,
    pre_biaudio_ctx: torch.Tensor | None,
    ddc_pre_step_mert: torch.Tensor | None,
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
    static_cache: bool,
) -> dict[str, Any]:
    """Initialize member free-run cache padded to ``bucket_len``."""
    cache_model: Any = model
    with runtime.autocast_context(device, amp_dtype):
        if mc.model_type in constants.DDCL_MODEL_TYPES:
            paf_pad = (
                {
                    pk: cast(
                        torch.Tensor, static_runners.pad_time_tensor(pv, bucket_len)
                    ).to(act_dtype)
                    for pk, pv in ddcl_pre_audio_feats.items()
                }
                if ddcl_pre_audio_feats is not None
                else None
            )
            bi_pad = static_runners.pad_time_tensor(pre_biaudio_ctx, bucket_len)
            if bi_pad is not None:
                bi_pad = bi_pad.to(act_dtype)
            kw_ddcl: dict[str, Any] = {
                "precomputed_audio_feats": paf_pad,
                "biaudio_ctx": bi_pad,
                "max_cache_len": int(ds.context_len),
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_ddcl["static_cache"] = True
                kw_ddcl["max_steps"] = bucket_len
            return cache_model.init_freerun_cache(batch_size, **kw_ddcl)

        if mc.model_type == constants.MODEL_TYPE_DDC:
            sme_pad = static_runners.pad_time_tensor(ddc_pre_step_mert, bucket_len)
            if sme_pad is not None:
                sme_pad = sme_pad.to(act_dtype)
            bi_pad = static_runners.pad_time_tensor(pre_biaudio_ctx, bucket_len)
            if bi_pad is not None:
                bi_pad = bi_pad.to(act_dtype)
            kw_ddc: dict[str, Any] = {
                "step_mert_emb": sme_pad,
                "biaudio_ctx": bi_pad,
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_ddc["static_cache"] = True
                kw_ddc["max_steps"] = bucket_len
            return cache_model.init_freerun_cache(batch_size, **kw_ddc)

        actx_pad = static_runners.pad_time_tensor(pre_audio_ctx, bucket_len)
        bi_pad = static_runners.pad_time_tensor(pre_biaudio_ctx, bucket_len)
        if isinstance(model, models.ItgptSelectionModel):
            kw_it: dict[str, Any] = {
                "audio_ctx": actx_pad,
                "audio_valid_mask": valid_pad_t,
                "biaudio_ctx": bi_pad,
                "max_cache_len": int(ds.context_len),
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_it["static_cache"] = True
                kw_it["max_steps"] = bucket_len
            return model.init_freerun_cache(batch_size, **kw_it)

        aux_padded = cast(
            torch.Tensor, static_runners.pad_time_tensor(aux_pad_t, bucket_len)
        )
        kw_k4: dict[str, Any] = {
            "audio_ctx": actx_pad,
            "biaudio_ctx": bi_pad,
            "valid_mask": valid_pad_t,
            "audio_valid_mask": valid_pad_t,
            "max_cache_len": int(ds.context_len),
            "dtype": act_dtype,
        }
        if static_cache:
            kw_k4["static_cache"] = True
            kw_k4["max_steps"] = bucket_len
        return cache_model.init_freerun_cache(aux_padded, **kw_k4)


def max_identical_run(codes: np.ndarray) -> int:
    """Return longest contiguous run of identical arrow codes in ``codes``."""
    if codes.size == 0:
        return 0
    best = 1
    cur = 1
    prev = int(codes[0])
    for val in codes[1:].tolist():
        if val == prev:
            cur += 1
            if cur > best:
                best = cur
        else:
            prev = val
            cur = 1
    return best


def log_ensemble_collapse_diagnostic(
    *,
    codes: np.ndarray,
    max_run: int,
    ens_nonfinite: bool,
    member_prepared: Sequence[dict[str, Any]],
    diag_member_tops: Sequence[Sequence[int]],
    diag_member_stds: Sequence[Sequence[float]],
    fused: bool = False,
) -> None:
    """Emit per-member logit collapse summary when an ensemble chart degenerates."""
    uniq_vals, uniq_cnts = np.unique(codes, return_counts=True)
    top_idx = int(np.argmax(uniq_cnts))
    top_code = int(uniq_vals[top_idx])
    top_cnt = int(uniq_cnts[top_idx])
    member_parts: list[str] = []
    for mi, mp in enumerate(member_prepared):
        mode_tag = (
            "fused" if fused else ("graph" if mp["runner"] is not None else "dyn")
        )
        tops = diag_member_tops[mi]
        stds = diag_member_stds[mi]
        uniq_a = len(set(tops)) if tops else 0
        top_a = max(set(tops), key=tops.count) if tops else -1
        mean_s = (sum(stds) / float(len(stds))) if stds else 0.0
        member_parts.append(
            f"{mi}:{type(mp['model']).__name__}[{mode_tag}]"
            f"(uniq_argmax={uniq_a},top_argmax={top_a},mean_std={mean_s:.3f})"
        )
    print(
        f"[COLLAPSE DIAGNOSTIC] song_steps={int(codes.size)} uniq={int(uniq_vals.size)} "
        f"top_code={top_code}({top_cnt}) max_run={max_run} ens_nonfinite={ens_nonfinite} "
        f"members=[{', '.join(member_parts)}]",
        flush=True,
    )


def prefill_member_gpu_inputs(
    mp: dict[str, Any],
    *,
    b_cnt: int,
    max_n: int,
    bucket_len: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
) -> dict[str, Any]:
    """Prefill one ensemble member's padded GPU inputs with no grad or dangling temps."""
    mdl: nn.Module = mp["model"]
    ds: config.SelectionDatasetConfig = mp["ds"]
    mc: config.SelectionModelConfig = mp["mc"]
    proxies: list[freerun_state.FreeRunChartState] = mp["proxies"]
    can_fast = bool(mp["can_fast"])
    use_ddc_step_mert = bool(mp["use_ddc_step_mert"])
    use_step_audio = bool(mp["use_step_audio"])

    valid_np = np.zeros((b_cnt, bucket_len), dtype=bool)
    aux_pad_np = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
    for b, px in enumerate(proxies):
        valid_np[b, : px.n_steps] = True
        aux_pad_np[b, : px.n_steps] = px.aux_base
    valid_pad_t = torch.from_numpy(valid_np).to(device)
    aux_pad_t = torch.from_numpy(aux_pad_np).to(device)

    pre_audio_ctx: torch.Tensor | None = None
    pre_biaudio_ctx: torch.Tensor | None = None
    ddc_pre_step_mert: torch.Tensor | None = None
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    valid_mask_max: torch.Tensor | None = (
        valid_pad_t[:, :max_n] if any(px.n_steps < max_n for px in proxies) else None
    )

    if can_fast:
        with torch.no_grad():
            if mc.model_type == constants.MODEL_TYPE_DDC:
                if (
                    use_ddc_step_mert
                    and proxies[0].step_audio_full is not None
                    and hasattr(mdl, "encode_step_mert")
                ):
                    a_sh = proxies[0].step_audio_full.shape[1:]
                    sm_np = np.zeros(
                        (b_cnt, max_n, *a_sh), dtype=proxies[0].step_audio_full.dtype
                    )
                    for b, px in enumerate(proxies):
                        assert px.step_audio_full is not None
                        sm_np[b, : px.n_steps] = px.step_audio_full
                    with runtime.autocast_context(device, amp_dtype):
                        aud_t_tmp = eval_common.to_audio_tensor(
                            sm_np, device, amp_dtype
                        )
                        ddc_pre_step_mert = cast(Any, mdl).encode_step_mert(
                            aud_t_tmp, act_dtype
                        )
                        del aud_t_tmp
                    del sm_np
                if mc.use_biaudio_encoder and isinstance(mdl, models.DdcSelectionModel):
                    with runtime.autocast_context(device, amp_dtype):
                        if ddc_pre_step_mert is not None:
                            pre_biaudio_ctx = mdl.encode_biaudio_context(
                                aux_pad_t,
                                step_mert_emb=ddc_pre_step_mert,
                                valid_mask=valid_mask_max,
                            )
                        else:
                            pre_biaudio_ctx = mdl.encode_biaudio_context(
                                aux_pad_t, valid_mask=valid_mask_max
                            )
            elif mc.model_type in constants.DDCL_MODEL_TYPES:
                has_audio = proxies[0].step_audio_full is not None
                if hasattr(mdl, "precompute_freerun_audio_features") and (
                    has_audio or mc.use_ddcl_future_rhythm
                ):
                    tail_shape = (
                        proxies[0].step_audio_full.shape[1:]
                        if proxies[0].step_audio_full is not None
                        else ()
                    )
                    aud_dtype = (
                        proxies[0].step_audio_full.dtype
                        if proxies[0].step_audio_full is not None
                        else np.float32
                    )
                    px_for_ddcl = sorted(proxies, key=lambda p: p.n_steps, reverse=True)
                    paf_sorted = freerun_state.precompute_ddcl_chunked_audio(
                        mdl,
                        px_for_ddcl,
                        device=device,
                        amp_dtype=amp_dtype,
                        has_audio=has_audio,
                        use_future_rhythm=bool(mc.use_ddcl_future_rhythm),
                        k_steps=int(ds.ddcl_audio_steps),
                        tail_shape=tail_shape,
                        aud_dtype=aud_dtype,
                        chunk_steps=128,
                    )
                    inv_perm = torch.empty((b_cnt,), device=device, dtype=torch.long)
                    for sorted_i, px in enumerate(px_for_ddcl):
                        inv_perm[px.orig_idx] = sorted_i
                    ddcl_pre_audio_feats = {
                        pk: pv[inv_perm] for pk, pv in paf_sorted.items()
                    }
                    del paf_sorted, inv_perm
                if mc.use_biaudio_encoder and hasattr(mdl, "encode_biaudio_context"):
                    with runtime.autocast_context(device, amp_dtype):
                        pre_biaudio_ctx = cast(Any, mdl).encode_biaudio_context(
                            aux_pad_t, valid_mask=valid_mask_max
                        )
            else:
                px_sorted = sorted(proxies, key=lambda p: p.n_steps, reverse=True)
                pa_s, pbi_s, _, _ = freerun_state.precompute_seq_audio_and_biaudio(
                    mdl,
                    px_sorted,
                    ds,
                    mc,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_step_audio=use_step_audio,
                    chunk_steps=512,
                )
                inv_perm = torch.empty((b_cnt,), device=device, dtype=torch.long)
                for sorted_i, px in enumerate(px_sorted):
                    inv_perm[px.orig_idx] = sorted_i
                pre_audio_ctx = pa_s[inv_perm] if pa_s is not None else None
                pre_biaudio_ctx = pbi_s[inv_perm] if pbi_s is not None else None
                del pa_s, pbi_s, inv_perm

    return {
        "model": mdl,
        "ds": ds,
        "mc": mc,
        "can_fast": can_fast,
        "include_motif_v3": bool(mp["include_motif_v3"]),
        "cand_slots": int(mp["cand_slots"]),
        "cand_dim": int(mp["cand_dim"]),
        "valid_pad_t": valid_pad_t,
        "aux_pad_t": aux_pad_t,
        "pre_audio_ctx": pre_audio_ctx,
        "pre_biaudio_ctx": pre_biaudio_ctx,
        "ddc_pre_step_mert": ddc_pre_step_mert,
        "ddcl_pre_audio_feats": ddcl_pre_audio_feats,
    }


def trim_cuda_prefill_pool_if_high(
    device: torch.device, max_frac: float = 0.65
) -> None:
    """Release inactive PyTorch caching-allocator blocks during multi-model prefill."""
    snap = eval_common.resolve_facade_hook(
        "_cuda_vram_snapshot", static_runners.cuda_vram_snapshot
    )(device)
    if snap is not None and snap[3] > 0.0 and snap[1] > max_frac * snap[3]:
        torch.cuda.empty_cache()


__all__ = [
    "FusedEnsembleStepRunner",
    "guard_cuda_vram_headroom",
    "init_member_cache_padded",
    "max_identical_run",
    "log_ensemble_collapse_diagnostic",
    "prefill_member_gpu_inputs",
    "trim_cuda_prefill_pool_if_high",
]
