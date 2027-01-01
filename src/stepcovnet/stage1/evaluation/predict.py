"""Batched length-bucketed onset and hold-event prediction orchestrator."""

from __future__ import annotations

import concurrent.futures
import threading
import typing
import weakref

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import beat_hmm, constants, datasets
from stepcovnet.stage1.evaluation import forward, shared_prefix, song_cache, types

as_predictor = forward.as_predictor
difficulty_source = forward.difficulty_source
prepare_eval_tensor_inputs = forward.prepare_eval_tensor_inputs
predict_chart_slots = forward.predict_chart_slots
resolve_self_cond_args = forward.resolve_self_cond_args
supports_draft_probs = forward.supports_draft_probs
supports_subslot_offset = forward.supports_subslot_offset
supports_beat_card = forward.supports_beat_card
forward_aux_with_self_cond = forward.forward_aux_with_self_cond

__all__ = [
    "as_predictor",
    "difficulty_source",
    "forward_aux_with_self_cond",
    "predict_chart_slots",
    "predict_charts_slots_and_holds",
    "prepare_eval_tensor_inputs",
    "resolve_self_cond_args",
    "should_drop_eval_page_cache",
    "supports_beat_card",
    "supports_draft_probs",
    "supports_subslot_offset",
]


_EVAL_SCAN_LOCK = threading.Lock()
_EVAL_SCAN_REVERSED: weakref.WeakKeyDictionary[
    ddcl_dataset_cache.LazyMertBeatCache, bool
] = weakref.WeakKeyDictionary()


def _resolve_cuda_val_budgets(
    target_device: torch.device,
    *,
    cuda_total_vram_gib: float | None = None,
) -> tuple[int, int]:
    """Return ``(chunk_token_budget, suffix_token_budget)`` for CUDA eval.

    Under ``torch.no_grad()`` with training state resident:
    ``<= 10.5 GiB`` / unknown (RTX 2080) -> ``(1024, 2560)``,
    ``10.5–16.5 GiB`` (T4) -> ``(1536, 3072)``,
    ``16.5–30.0 GiB`` (L4) -> ``(2048, 4096)``,
    ``> 30.0 GiB`` (A100) -> ``(4096, 8192)``.
    """
    if target_device.type != "cuda":
        return 1024, 2560
    vram_gib = cuda_total_vram_gib
    if vram_gib is None and torch.cuda.is_available():
        try:
            vram_gib = float(
                torch.cuda.get_device_properties(target_device).total_memory
            ) / float(1024**3)
        except (AssertionError, RuntimeError, TypeError, ValueError):
            vram_gib = None
    if vram_gib is None or vram_gib <= 10.5:
        return 1024, 2560
    if vram_gib <= 16.5:
        return 1536, 3072
    if vram_gib <= 30.0:
        return 2048, 4096
    return 4096, 8192


def should_drop_eval_page_cache(
    device_type: str,
    n_unique_songs: int,
    host_ram_gib: float | None,
    *,
    lazy_cache_max_songs: int = 0,
    has_ssd_cache: bool = False,
) -> bool:
    """Return True if eval blocks should emit ``POSIX_FADV_DONTNEED`` after scoring.

    Derives the warm retention limit directly from
    ``ddcl_dataset_cache.val_lazy_cache_cap`` (and the active
    ``LazyMertBeatCache.max_songs`` when larger) so eval page-cache eviction
    never drifts from validation LRU sizing.
    """
    if device_type == "xla":
        return False
    if device_type == "cuda" and (host_ram_gib is None or host_ram_gib >= 24.0):
        warm_cap = ddcl_dataset_cache.val_lazy_cache_cap(
            host_ram_gib, has_ssd_cache=bool(has_ssd_cache)
        )
        if int(lazy_cache_max_songs) > 0:
            warm_cap = max(warm_cap, int(lazy_cache_max_songs))
        if int(n_unique_songs) <= warm_cap:
            return False
    return True


def predict_charts_slots_and_holds(
    model: nn.Module | types.SlotPredictor,
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int = constants.MAX_BEATS,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    include_hold_probs: bool = False,
    hold_forward_fn: typing.Callable[
        [dict[str, torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ]
    | None = None,
    beat_vocab_blend_weight: float = 0.0,
    beat_vocab_temp: float = 1.0,
    beat_hmm_alpha: float = 0.0,
    beat_hmm_gamma: float = 0.15,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    beat_hmm_gamma_min: float | None = None,
    beat_hmm_gamma_max: float | None = None,
    beat_card_weight: float = 0.0,
    self_cond_passes: int = 1,
    self_cond_mask_ratio: float = 0.0,
    self_cond_blend: float = 1.0,
    out_aux: dict[str, list[np.ndarray]] | None = None,
    shared_inputs_cache: (
        dict[
            tuple[typing.Any, ...],
            tuple[dict[str, torch.Tensor], torch.Tensor, tuple[typing.Any, ...]],
        ]
        | None
    ) = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]:
    """Run single-pass or iterative length-bucketed inference for onset/hold probs.

    Args:
        model: PyTorch placement model (raw or compiled) or :class:`SlotPredictor`.
        charts: Charts to score.
        max_beats: Pad cap used at train time.
        difficulty_source: Optional override for chart difficulty conditioning.
        device: Optional inference device override.
        amp_dtype: Optional autocast dtype.
        batch_size: Maximum charts per length-bucketed forward pass for
            ``nn.Module`` models (non-module ``SlotPredictor`` falls back to 1).
        pad_buckets: Optional static pad bucket lengths (e.g. for TPU).
        include_hold_probs: When True and the model supports ``hold_event_head``,
            invoke ``forward_with_hold_probs`` once to collect onset,
            ``hold_start``, and ``hold_end`` probabilities together.
        hold_forward_fn: Optional compiled ``forward_with_hold_probs`` callable.
        beat_vocab_blend_weight: Optional decode-time beat-vocab log-odds blend
            weight (``0.0`` disables and leaves standard eval unchanged).
        beat_vocab_temp: Positive softmax temperature used when
            ``beat_vocab_blend_weight > 0.0``.
        beat_hmm_alpha: Optional Soft Forward-Backward HMM marginal blend weight
            in ``[0, 1]`` (``0.0`` disables).
        beat_hmm_gamma: Non-negative transition prior weight for HMM decoding.
        beat_hmm_params: Optional ``(vocab_patterns, log_uni, log_trans)`` mined
            from the training split (required when ``beat_hmm_alpha > 0.0``).
        beat_hmm_gamma_min: Optional lower dynamic HMM transition exponent bound.
        beat_hmm_gamma_max: Optional upper dynamic HMM transition exponent bound.
        beat_card_weight: Non-negative log-emission weight on
            ``log_softmax(beat_card_logits)`` inside HMM decoding (``0.0``
            disables).
        self_cond_passes: Number of eval refinement passes (default ``1`` preserves
            exact baseline behavior; ``>= 2`` passes audio-gated ``draft_probs``
            iteratively to ``forward_with_aux``).
        self_cond_mask_ratio: Fraction in ``[0, 1)`` of highest-entropy active
            beats masked out between iterative passes (``0.0`` keeps all active).
        self_cond_blend: Logit blend weight in ``[0, 1]`` between Pass-1 logits
            and final Pass-K logits (default ``1.0`` uses Pass-K logits directly).
        out_aux: Optional dictionary populated in-place with auxiliary per-chart
            lists (``"beat_transition_probs"`` and/or ``"subslot_offset"`` when
            emitted by the model).

    Returns:
        Tuple ``(onset_preds, hold_start_preds, hold_end_preds)`` aligned with
        ``charts`` (with hold lists set to ``None`` when unavailable or
        ``include_hold_probs=False``).

    Raises:
        ValueError: If decoding hyperparameters or model capabilities are invalid.
    """
    blend_w = float(beat_vocab_blend_weight)
    blend_temp = float(beat_vocab_temp)
    if blend_temp <= 0.0:
        raise ValueError(f"beat_vocab_temp must be > 0, got {beat_vocab_temp}")
    hmm_alpha = float(beat_hmm_alpha)
    hmm_gamma = float(beat_hmm_gamma)
    if not 0.0 <= hmm_alpha <= 1.0:
        raise ValueError(f"beat_hmm_alpha must be in [0, 1], got {beat_hmm_alpha}")
    if hmm_gamma < 0.0:
        raise ValueError(f"beat_hmm_gamma must be >= 0, got {beat_hmm_gamma}")
    beat_hmm.resolve_gamma_bounds(beat_hmm_gamma_min, beat_hmm_gamma_max)
    card_w = beat_hmm.validate_beat_card_weight(beat_card_weight)
    if hmm_alpha > 0.0 and beat_hmm_params is None:
        raise ValueError(
            "beat_hmm_params (mined strictly from train split) must be provided "
            "when beat_hmm_alpha > 0"
        )
    sc_passes, sc_mask_ratio, sc_blend = forward.resolve_self_cond_args(
        self_cond_passes, self_cond_mask_ratio, self_cond_blend
    )
    if not charts:
        return [], None, None
    if not isinstance(model, nn.Module):
        if blend_w > 0.0:
            raise ValueError(
                "beat_vocab_blend_weight > 0 requires an nn.Module placement model"
            )
        if sc_passes > 1:
            raise ValueError(
                "self_cond_passes >= 2 requires an nn.Module placement model"
            )
        predictor = forward.as_predictor(model, device=device, amp_dtype=amp_dtype)
        preds = [
            forward.predict_chart_slots(
                predictor,
                chart,
                max_beats=max_beats,
                pad_buckets=pad_buckets,
            )
            for chart in charts
        ]
        if hmm_alpha > 0.0 and beat_hmm_params is not None:
            preds = beat_hmm.blend_chart_prob_predictions(
                charts,
                preds,
                *beat_hmm_params,
                gamma=hmm_gamma,
                alpha=hmm_alpha,
                gamma_min=beat_hmm_gamma_min,
                gamma_max=beat_hmm_gamma_max,
            )
        return preds, None, None

    unwrapped = getattr(model, "_orig_mod", model)
    diff_src = (
        str(difficulty_source)
        if difficulty_source is not None
        else forward.difficulty_source(model)
    )
    resolved_hold_fn = (
        hold_forward_fn
        if hold_forward_fn is not None
        else getattr(unwrapped, "forward_with_hold_probs", None)
    )
    has_hold = bool(
        include_hold_probs
        and bool(getattr(unwrapped, "hold_event_head", False))
        and callable(resolved_hold_fn)
    )
    has_trans_head = bool(getattr(unwrapped, "beat_transition_head", False))
    need_dyn_hmm = bool(
        hmm_alpha > 0.0
        and beat_hmm_gamma_min is not None
        and beat_hmm_gamma_max is not None
        and has_trans_head
    )
    want_trans_aux = bool(has_trans_head and (need_dyn_hmm or out_aux is not None))
    has_subslot_head = forward.supports_subslot_offset(unwrapped)
    want_subslot_aux = bool(has_subslot_head and out_aux is not None)
    has_card_head = forward.supports_beat_card(unwrapped)
    want_card_aux = bool(
        has_card_head and ((hmm_alpha > 0.0 and card_w > 0.0) or out_aux is not None)
    )
    has_hold_dur_head = bool(
        getattr(unwrapped, "use_hold_duration_head", False)
        or getattr(unwrapped, "hold_dur_head", None) is not None
    )
    want_hold_dur_aux = bool(has_hold_dur_head and out_aux is not None)
    want_jump_aux = bool(
        getattr(unwrapped, "jump_event_head", False) and out_aux is not None
    )
    need_aux = bool(
        blend_w > 0.0
        or want_trans_aux
        or want_subslot_aux
        or want_card_aux
        or want_hold_dur_aux
        or want_jump_aux
        or sc_passes > 1
    )
    forward_aux_fn = getattr(unwrapped, "forward_with_aux", None) if need_aux else None
    vocab_patterns = (
        getattr(unwrapped, "beat_vocab_patterns", None) if blend_w > 0.0 else None
    )
    if sc_passes > 1 and not forward.supports_draft_probs(forward_aux_fn):
        raise ValueError(
            "self_cond_passes >= 2 requires a model with forward_with_aux(..., draft_probs=...)"
        )
    if blend_w > 0.0 and (
        not callable(forward_aux_fn) or not isinstance(vocab_patterns, torch.Tensor)
    ):
        raise ValueError(
            "beat_vocab_blend_weight > 0 requires a model with beat_vocab_size > 0 "
            "and forward_with_aux"
        )
    if device is not None:
        target_device = runtime.resolve_device(device)
    else:
        first_param = next(unwrapped.parameters(), None)
        target_device = (
            first_param.device if first_param is not None else torch.device("cpu")
        )

    eff_bs = max(1, int(batch_size))
    n_charts = len(charts)
    n_unique_songs = len({chart.song_key for chart in charts})
    host_ram_gib = (
        runtime.get_system_ram_gib() if target_device.type == "cuda" else None
    )
    chunk_token_budget, suffix_token_budget = _resolve_cuda_val_budgets(target_device)
    if (
        any(datasets.is_lazy_chart(chart) for chart in charts)
        and target_device.type != "xla"
    ):
        song_groups: dict[str, list[int]] = {}
        for idx, chart in enumerate(charts):
            song_groups.setdefault(chart.song_key, []).append(idx)
        # Sort songs by (max padded length, max n_beats) descending before
        # chunking into lazy blocks so same-length singletons batch on GPU and
        # adjacent blocks have balanced GPU compute vs disk-prefetch byte volume.
        song_lists = sorted(
            song_groups.values(),
            key=lambda group: (
                max(
                    datasets.pad_length(
                        charts[idx].n_beats, max_beats, pad_buckets=pad_buckets
                    )
                    for idx in group
                ),
                max(charts[idx].n_beats for idx in group),
            ),
            reverse=True,
        )
        if target_device.type == "cuda":
            if host_ram_gib is None or host_ram_gib < 24.0:
                lazy_block_songs = max(1, min(eff_bs, 2))
            elif chunk_token_budget <= 1536:
                lazy_block_songs = max(1, min(eff_bs, 4))
            else:
                lazy_block_songs = max(eff_bs, 8)
        else:
            lazy_block_songs = 16
        lazy_cache_max_songs = 0
        # Keep active + prefetched next block (2 * lazy_block_songs) within the
        # lazy LRU capacity so lookahead prefetch never evicts the active block.
        lazy_caches: list[ddcl_dataset_cache.LazyMertBeatCache] = []
        seen_cache_ids: set[int] = set()
        n_lazy = 0
        n_ssd_backed = 0
        for ch in charts:
            if not datasets.is_lazy_chart(ch):
                continue
            n_lazy += 1
            c_cache, _, c_ssd_path, _ = ddcl_dataset_cache.extract_lazy_chart_meta(ch)
            if c_ssd_path is not None:
                n_ssd_backed += 1
            if c_cache is not None and id(c_cache) not in seen_cache_ids:
                seen_cache_ids.add(id(c_cache))
                lazy_caches.append(c_cache)
        ch_cache = lazy_caches[0] if len(lazy_caches) == 1 else None
        # Only advertise SSD backing when every lazy chart is SSD-backed so
        # mixed RAM/SSD splits never overstate safe OS page-cache retention.
        has_ssd_cache = n_lazy > 0 and n_ssd_backed == n_lazy
        max_caps = [int(c.max_songs) for c in lazy_caches if c.max_songs > 0]
        if max_caps:
            lazy_cache_max_songs = min(max_caps)
            lazy_block_songs = min(lazy_block_songs, max(1, lazy_cache_max_songs // 2))
        index_blocks = [
            [
                idx
                for group in song_lists[start : start + lazy_block_songs]
                for idx in group
            ]
            for start in range(0, len(song_lists), lazy_block_songs)
        ]
    else:
        ch_cache = None
        has_ssd_cache = False
        lazy_cache_max_songs = 0
        index_blocks = [list(range(n_charts))]

    drop_eval_pages = should_drop_eval_page_cache(
        target_device.type,
        n_unique_songs,
        host_ram_gib,
        lazy_cache_max_songs=lazy_cache_max_songs,
        has_ssd_cache=has_ssd_cache,
    )
    if len(index_blocks) > 1 and ch_cache is not None and not drop_eval_pages:
        # Ping-pong block order across repeated eval passes on the same lazy
        # cache so the tail kept warm in Linux's clean OS page cache is hit
        # first on the next pass instead of suffering 0%-hit sequential LRU thrash.
        try:
            with _EVAL_SCAN_LOCK:
                reverse_scan = bool(_EVAL_SCAN_REVERSED.get(ch_cache, False))
                _EVAL_SCAN_REVERSED[ch_cache] = not reverse_scan
        except TypeError:
            reverse_scan = False
        if reverse_scan:
            index_blocks.reverse()

    onset_out: list[np.ndarray | None] = [None] * n_charts
    hs_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts) if has_hold else None
    )
    he_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts) if has_hold else None
    )
    trans_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_trans_aux and callable(forward_aux_fn)
        else None
    )
    subslot_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_subslot_aux and callable(forward_aux_fn)
        else None
    )
    card_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_card_aux and callable(forward_aux_fn)
        else None
    )
    hdur_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_hold_dur_aux and callable(forward_aux_fn)
        else None
    )
    jump_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_jump_aux and callable(forward_aux_fn)
        else None
    )

    was_training = model.training
    model.eval()
    has_lazy_blocks = (
        len(index_blocks) > 1
        and target_device.type != "xla"
        and any(datasets.is_lazy_chart(chart) for chart in charts)
    )
    eval_prefetch_workers = (
        4
        if (
            target_device.type == "cuda"
            and host_ram_gib is not None
            and host_ram_gib >= 40.0
        )
        else (2 if target_device.type == "cuda" else 1)
    )
    eval_executor: concurrent.futures.ThreadPoolExecutor | None = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=eval_prefetch_workers,
            thread_name_prefix="itgpt-eval-prefetch",
        )
        if has_lazy_blocks
        else None
    )
    pending_prefetches: list[concurrent.futures.Future[None]] = []
    try:
        with torch.no_grad():
            for block_idx, block_chart_indices in enumerate(index_blocks):
                if pending_prefetches:
                    for fut in pending_prefetches:
                        fut.result()
                    pending_prefetches.clear()
                if eval_executor is not None and block_idx + 1 < len(index_blocks):
                    protected_keys, next_warm_charts = (
                        shared_prefix.select_eval_prefetch_charts(
                            charts,
                            block_chart_indices,
                            index_blocks[block_idx + 1],
                        )
                    )
                    for warm_ch in next_warm_charts:
                        pending_prefetches.append(
                            eval_executor.submit(
                                shared_prefix.warm_eval_charts,
                                [warm_ch],
                                protected_keys=protected_keys,
                            )
                        )
                block_charts_all = [charts[i] for i in block_chart_indices]
                song_tensor_cache: shared_prefix.SongEvalTensorCache | None = (
                    shared_prefix.SongEvalTensorCache(
                        block_charts_all,
                        max_beats=max_beats,
                        target_device=target_device,
                        amp_dtype=amp_dtype,
                    )
                    if target_device.type != "xla"
                    and len(block_chart_indices) > 1
                    and shared_inputs_cache is None
                    else None
                )
                try:
                    buckets: dict[tuple[int, bool], list[int]] = {}
                    for idx in block_chart_indices:
                        chart = charts[idx]
                        padded = datasets.pad_length(
                            chart.n_beats, max_beats, pad_buckets=pad_buckets
                        )
                        has_act = chart.beat_activations is not None
                        buckets.setdefault((padded, has_act), []).append(idx)
                    for (padded_len, _has_act), bucket_indices in sorted(
                        buckets.items(), key=lambda kv: kv[0], reverse=True
                    ):
                        if target_device.type != "xla" and len(bucket_indices) > 1:
                            audio_groups: dict[tuple[typing.Any, ...], list[int]] = {}
                            for chart_i in bucket_indices:
                                ch = charts[chart_i]
                                ak = (
                                    int(ch.n_beats),
                                    shared_prefix.chart_audio_identity(ch),
                                    song_cache.chart_transient_identity(ch),
                                    shared_prefix.array_buffer_identity(
                                        ch.beat_activations
                                    ),
                                    shared_prefix.array_buffer_identity(
                                        getattr(ch, "struct_bar", None)
                                    ),
                                )
                                audio_groups.setdefault(ak, []).append(chart_i)
                            shared_groups = [
                                grp for grp in audio_groups.values() if len(grp) > 1
                            ]
                            singleton_indices = [
                                grp[0] for grp in audio_groups.values() if len(grp) == 1
                            ]
                            sub_batches = list(shared_groups)
                            unshared_singletons: list[int] = []
                            for s_idx in singleton_indices:
                                if (
                                    song_tensor_cache is not None
                                    and song_tensor_cache.is_shared_audio(charts[s_idx])
                                ):
                                    sub_batches.append([s_idx])
                                else:
                                    unshared_singletons.append(s_idx)
                            if unshared_singletons:
                                sub_batches.append(unshared_singletons)
                        else:
                            sub_batches = [bucket_indices]

                        for sub_indices in sub_batches:
                            sub_charts_all = [charts[i] for i in sub_indices]
                            shares_prefix = shared_prefix.can_share_song_audio_prefix(
                                model,
                                sub_charts_all,
                                forward_aux_fn=forward_aux_fn,
                                has_hold=has_hold,
                                resolved_hold_fn=resolved_hold_fn,
                                sc_passes=sc_passes,
                            )

                            def _store_slice(
                                chunk_indices: list[int],
                                mask_t: torch.Tensor,
                                probs_np: np.ndarray,
                                hs_np: np.ndarray | None,
                                he_np: np.ndarray | None,
                                trans_np: np.ndarray | None,
                                subslot_np: np.ndarray | None,
                                card_np: np.ndarray | None,
                                hdur_np: np.ndarray | None = None,
                                jump_np: np.ndarray | None = None,
                            ) -> None:
                                nonlocal \
                                    hs_out, \
                                    he_out, \
                                    trans_out, \
                                    subslot_out, \
                                    card_out, \
                                    hdur_out, \
                                    jump_out
                                if hs_np is None or he_np is None:
                                    hs_out = None
                                    he_out = None
                                if trans_np is None:
                                    trans_out = None
                                if subslot_np is None:
                                    subslot_out = None
                                if card_np is None:
                                    card_out = None
                                if hdur_np is None:
                                    hdur_out = None
                                if jump_np is None:
                                    jump_out = None
                                for row_idx, chart_idx in enumerate(chunk_indices):
                                    n_real = int(mask_t[row_idx].sum().item())
                                    onset_out[chart_idx] = probs_np[row_idx, :n_real]
                                    if hs_out is not None and hs_np is not None:
                                        hs_out[chart_idx] = hs_np[row_idx, :n_real]
                                    if he_out is not None and he_np is not None:
                                        he_out[chart_idx] = he_np[row_idx, :n_real]
                                    if trans_out is not None and trans_np is not None:
                                        trans_out[chart_idx] = trans_np[
                                            row_idx, :n_real
                                        ]
                                    if (
                                        subslot_out is not None
                                        and subslot_np is not None
                                    ):
                                        subslot_out[chart_idx] = subslot_np[
                                            row_idx, :n_real
                                        ]
                                    if card_out is not None and card_np is not None:
                                        card_out[chart_idx] = card_np[row_idx, :n_real]
                                    if hdur_out is not None and hdur_np is not None:
                                        hdur_out[chart_idx] = hdur_np[row_idx, :n_real]
                                    if jump_out is not None and jump_np is not None:
                                        jump_out[chart_idx] = jump_np[row_idx, :n_real]

                            if shares_prefix:
                                suffix_bs = (
                                    max(
                                        1,
                                        min(eff_bs, suffix_token_budget // padded_len),
                                    )
                                    if target_device.type == "cuda"
                                    and padded_len > 0
                                    and eff_bs * padded_len > suffix_token_budget
                                    else eff_bs
                                )
                                extra_aux_buf: dict[str, np.ndarray] = {}
                                for (
                                    s_start,
                                    s_end,
                                    mask_t,
                                    probs_np,
                                    hs_np,
                                    he_np,
                                    trans_np,
                                    subslot_np,
                                    card_np,
                                    hdur_np,
                                ) in shared_prefix.score_shared_prefix_charts(
                                    model,
                                    sub_charts_all,
                                    max_beats=max_beats,
                                    padded_len=padded_len,
                                    diff_src=diff_src,
                                    target_device=target_device,
                                    amp_dtype=amp_dtype,
                                    has_hold=has_hold,
                                    want_trans_probs=trans_out is not None,
                                    want_subslot_offsets=subslot_out is not None,
                                    want_card_logits=card_out is not None,
                                    want_hold_dur_logits=hdur_out is not None,
                                    want_jump_probs=jump_out is not None,
                                    extra_aux_out=extra_aux_buf,
                                    blend_w=blend_w,
                                    blend_temp=blend_temp,
                                    vocab_patterns=vocab_patterns,
                                    sc_passes=sc_passes,
                                    sc_mask_ratio=sc_mask_ratio,
                                    sc_blend=sc_blend,
                                    suffix_chunk_bs=suffix_bs,
                                    shared_inputs_cache=shared_inputs_cache,
                                    song_tensor_cache=song_tensor_cache,
                                ):
                                    _store_slice(
                                        sub_indices[s_start:s_end],
                                        mask_t,
                                        probs_np,
                                        hs_np,
                                        he_np,
                                        trans_np,
                                        subslot_np,
                                        card_np,
                                        hdur_np,
                                        extra_aux_buf.pop("jump_probs", None),
                                    )
                                if song_tensor_cache is not None:
                                    song_tensor_cache.release_charts(sub_charts_all)
                                continue

                            if (
                                target_device.type == "cuda"
                                and padded_len > 0
                                and eff_bs * padded_len > chunk_token_budget
                            ):
                                chunk_bs = max(
                                    1, min(eff_bs, chunk_token_budget // padded_len)
                                )
                            else:
                                chunk_bs = eff_bs
                            for start in range(0, len(sub_indices), chunk_bs):
                                chunk_indices = sub_indices[start : start + chunk_bs]
                                chunk_charts = [charts[i] for i in chunk_indices]
                                extra_aux_buf = {}
                                (
                                    mask_t,
                                    probs_np,
                                    hs_np,
                                    he_np,
                                    trans_np,
                                    subslot_np,
                                    card_np,
                                    hdur_np,
                                ) = shared_prefix.score_bucket_chunk(
                                    model,
                                    chunk_charts,
                                    max_beats=max_beats,
                                    padded_len=padded_len,
                                    diff_src=diff_src,
                                    target_device=target_device,
                                    amp_dtype=amp_dtype,
                                    need_aux=need_aux,
                                    forward_aux_fn=forward_aux_fn,
                                    has_hold=has_hold,
                                    resolved_hold_fn=resolved_hold_fn,
                                    want_trans_probs=trans_out is not None,
                                    want_subslot_offsets=subslot_out is not None,
                                    want_card_logits=card_out is not None,
                                    want_hold_dur_logits=hdur_out is not None,
                                    want_jump_probs=jump_out is not None,
                                    extra_aux_out=extra_aux_buf,
                                    blend_w=blend_w,
                                    blend_temp=blend_temp,
                                    vocab_patterns=vocab_patterns,
                                    sc_passes=sc_passes,
                                    sc_mask_ratio=sc_mask_ratio,
                                    sc_blend=sc_blend,
                                    song_tensor_cache=song_tensor_cache,
                                )
                                _store_slice(
                                    chunk_indices,
                                    mask_t,
                                    probs_np,
                                    hs_np,
                                    he_np,
                                    trans_np,
                                    subslot_np,
                                    card_np,
                                    hdur_np,
                                    extra_aux_buf.pop("jump_probs", None),
                                )
                                if song_tensor_cache is not None:
                                    song_tensor_cache.release_charts(chunk_charts)
                finally:
                    if song_tensor_cache is not None:
                        song_tensor_cache.clear()
                if drop_eval_pages:
                    ddcl_dataset_cache.advise_charts_dontneed(block_charts_all)
    finally:
        for fut in pending_prefetches:
            fut.cancel()
        if eval_executor is not None:
            eval_executor.shutdown(wait=True, cancel_futures=True)
        if was_training:
            model.train()

    final_onset = [typing.cast(np.ndarray, arr) for arr in onset_out]
    final_trans = (
        [typing.cast(np.ndarray, arr) for arr in trans_out]
        if trans_out is not None and all(arr is not None for arr in trans_out)
        else None
    )
    final_subslot = (
        [typing.cast(np.ndarray, arr) for arr in subslot_out]
        if subslot_out is not None and all(arr is not None for arr in subslot_out)
        else None
    )
    final_card = (
        [typing.cast(np.ndarray, arr) for arr in card_out]
        if card_out is not None and all(arr is not None for arr in card_out)
        else None
    )
    final_hdur = (
        [typing.cast(np.ndarray, arr) for arr in hdur_out]
        if hdur_out is not None and all(arr is not None for arr in hdur_out)
        else None
    )
    final_jump = (
        [typing.cast(np.ndarray, arr) for arr in jump_out]
        if jump_out is not None and all(arr is not None for arr in jump_out)
        else None
    )
    if out_aux is not None:
        if final_trans is not None:
            out_aux["beat_transition_probs"] = final_trans
        if final_subslot is not None:
            out_aux["subslot_offset"] = final_subslot
        if final_card is not None:
            out_aux["beat_card_logits"] = final_card
        if final_hdur is not None:
            out_aux["hold_dur_logits"] = final_hdur
        if final_jump is not None:
            out_aux["jump_probs"] = final_jump
    if hmm_alpha > 0.0 and beat_hmm_params is not None:
        final_onset = beat_hmm.blend_chart_prob_predictions(
            charts,
            final_onset,
            *beat_hmm_params,
            gamma=hmm_gamma,
            alpha=hmm_alpha,
            same_pattern_probs=final_trans,
            gamma_min=beat_hmm_gamma_min,
            gamma_max=beat_hmm_gamma_max,
            beat_card_logits=final_card,
            beat_card_weight=card_w,
        )
    final_hs = (
        [typing.cast(np.ndarray, arr) for arr in hs_out] if hs_out is not None else None
    )
    final_he = (
        [typing.cast(np.ndarray, arr) for arr in he_out] if he_out is not None else None
    )
    return final_onset, final_hs, final_he
