"""Batched and single-chart ensemble autoregressive generation."""

from __future__ import annotations

import gc
import warnings
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import config, constants, datasets, hold_state, models, motif
from stepcovnet.selection import meta_stacker as meta_stacker_mod
from stepcovnet.selection.evaluation import (
    ensemble_member,
    eval_common,
    freerun_state,
    sampling,
    static_runners,
)
from stepcovnet.selection.evaluation import fused_runner as fused_runner_mod


@torch.inference_mode()
def generate_charts_ensemble_autoregressive_batched(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants_per_chart: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.07,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    seeds: Sequence[int] | None = None,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_rate_control: bool = False,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None = None,
    compile_step: bool = True,
    compile_step_inductor: bool = False,
) -> list[np.ndarray]:
    """Autoregressively decode multiple charts simultaneously with a weighted ensemble.

    Reuses precomputed per-chart auxiliary features, motif indices, audio pooling,
    and GPU forward passes across ensemble members sharing configs, using static-
    bucketed CUDA Graph step runners on CUDA for minimal dispatch overhead.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        chart_variants_per_chart: Outer sequence of length ``B`` (charts), inner
            sequence of length ``M`` (aligned variants matching ``loaded_models``).
        weights: Normalized positive model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"`` (used when ``meta_stacker`` is None).
        device: Compute device.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve unclipped note-kind marginals before
            within-kind ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes.
        enforce_validity: Enforce 4-panel StepMania hold-state validity mask.
        repetition_penalty_base: N-gram repetition penalty base.
        hold_chain_penalty: Logit penalty curbing ``<= 0.5``-beat alternating
            hold-chain loops (``<= 0`` disables).
        crossover_penalty: Optional additive logit penalty on
            crossover-completing single steps (``<= 0`` disables).
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps (``<= 0`` disables).
        seeds: Optional per-chart sampling RNG seeds (defaults to ``seed + i``).
        seed: Base sampling RNG seed used when ``seeds`` is None.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates.
        meta_stacker: Optional trained :class:`CausalEnsembleMetaStacker`.
        compile_step: When True on CUDA, capture static-bucket CUDA Graphs
            (with ``torch.compile`` where beneficial) per member.
        compile_step_inductor: When True alongside ``compile_step=True``,
            Inductor-compile ensemble members and combiner inside the fused
            CUDAGraph (amortized for buckets with ``>= 8`` super-batches).

    Returns:
        List of generated int64 arrow code arrays aligned with
        ``chart_variants_per_chart``.
    """
    cache_mode = sampling.validate_freerun_cache_mode(freerun_cache_mode)
    if blend_mode not in sampling.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {sampling.VALID_ENSEMBLE_BLEND_MODES}, got {blend_mode!r}"
        )
    m_cnt = len(loaded_models)
    if m_cnt == 0 or len(weights) != m_cnt:
        raise ValueError("loaded_models and weights must be non-empty of equal length")
    if meta_stacker is not None and meta_stacker.n_models != m_cnt:
        raise ValueError(
            f"meta_stacker expects {meta_stacker.n_models} models, got {m_cnt}"
        )
    n_total = len(chart_variants_per_chart)
    if n_total == 0:
        return []
    for cv in chart_variants_per_chart:
        if len(cv) != m_cnt:
            raise ValueError(
                f"Expected {m_cnt} chart variants per chart, got {len(cv)}"
            )
    resolved_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(seed) + i for i in range(n_total)]
    )
    if len(resolved_seeds) != n_total:
        raise ValueError(
            f"seeds length ({len(resolved_seeds)}) must match charts ({n_total})"
        )

    results: list[np.ndarray | None] = [None] * n_total
    nonempty_orig: list[int] = []
    for idx, variants in enumerate(chart_variants_per_chart):
        if variants[0].n_steps <= 0:
            results[idx] = np.zeros(0, dtype=np.int64)
        else:
            nonempty_orig.append(idx)
    if not nonempty_orig:
        return [np.zeros(0, dtype=np.int64) for _ in range(n_total)]

    real_n_total = n_total
    real_nonempty = list(nonempty_orig)
    shortest_orig = real_nonempty[0]
    amp_dtype = eval_common.resolve_facade_hook(
        "_resolve_eval_amp_dtype", eval_common.resolve_eval_amp_dtype
    )(device, precision)
    act_dtype = amp_dtype if amp_dtype is not None else torch.float32
    max_n = max(chart_variants_per_chart[i][0].n_steps for i in real_nonempty)
    b_raw = len(real_nonempty)
    batch_bucket = (
        16 if b_raw <= 16 else (32 if b_raw <= 32 else ((b_raw + 15) // 16) * 16)
    )
    bucket_len = 1024 if max_n <= 1024 else max(2048, ((max_n + 511) // 512) * 512)
    if compile_step and device.type == "cuda":
        max_warm_len = max(2048, 2 * bucket_len)
        max_warm_b = (
            max(32, 2 * batch_bucket) if compile_step_inductor else batch_bucket
        )
        model_ids_t = tuple(id(m) for m, _ in loaded_models)
        fused_warm = [
            (int(k[1]), int(k[0]))
            for k in static_runners.FUSED_ENSEMBLE_RUNNER_CACHE
            if b_raw <= int(k[0]) <= max_warm_b
            and max_n <= int(k[1]) <= max_warm_len
            and k[2] == model_ids_t
            and len(k) >= 12
            and bool(k[-1]) == bool(compile_step_inductor)
        ]
        if fused_warm:
            bucket_len, batch_bucket = min(fused_warm)
        else:
            first_cache = static_runners.STATIC_STEP_RUNNER_CACHE.get(
                loaded_models[0][0]
            )
            if first_cache:
                warm_candidates = [
                    (int(k[1]), int(k[0]))
                    for k in first_cache
                    if b_raw <= int(k[0]) <= max_warm_b
                    and max_n <= int(k[1]) <= max_warm_len
                ]
                if warm_candidates:
                    warm_len, warm_b = min(warm_candidates)
                    if all(
                        (
                            not (
                                m_cache := static_runners.STATIC_STEP_RUNNER_CACHE.get(
                                    mdl_chk
                                )
                            )
                        )
                        or any(
                            int(k[0]) == warm_b and int(k[1]) == warm_len
                            for k in m_cache
                        )
                        for mdl_chk, _ in loaded_models
                    ):
                        bucket_len, batch_bucket = warm_len, warm_b
        if b_raw < batch_bucket:
            shortest_orig = min(
                real_nonempty,
                key=lambda idx: chart_variants_per_chart[idx][0].n_steps,
            )
            pad_cnt = batch_bucket - b_raw
            chart_variants_per_chart = [
                *chart_variants_per_chart,
                *([chart_variants_per_chart[shortest_orig]] * pad_cnt),
            ]
            resolved_seeds = [*resolved_seeds, *([0] * pad_cnt)]
            nonempty_orig = [
                *nonempty_orig,
                *range(real_n_total, real_n_total + pad_cnt),
            ]
            results.extend([None] * pad_cnt)

    b_cnt = len(nonempty_orig)

    # Deduplicate heavy CPU preprocessing across ensemble members and identical charts.
    chart_content_keys: dict[int, tuple[Any, ...]] = {}
    for orig_i in real_nonempty:
        ch0 = chart_variants_per_chart[orig_i][0]
        chart_content_keys[orig_i] = (
            ch0.audio_path,
            ch0.n_steps,
            ch0.difficulty,
            int(ch0.meter),
            round(float(ch0.bpm), 4),
            ch0.times_sec.tobytes(),
            ch0.beats.tobytes(),
        )
    aux_base_cache: dict[tuple[Any, ...], np.ndarray] = {}
    motif_idx_cache: dict[tuple[Any, ...], motif.CausalMotifIndex] = {}
    step_audio_cache: dict[tuple[Any, ...], np.ndarray] = {}
    rhythm_cache: dict[tuple[Any, ...], np.ndarray] = {}

    def _aux_spec_key(
        ds: config.SelectionDatasetConfig, chart_obj: datasets.SelectionChart
    ) -> tuple[Any, ...]:
        audio_arr = (
            chart_obj.load_song_audio()
            if ds.audio_feature_type != constants.AUDIO_TYPE_NONE
            else None
        )
        audio_id = id(audio_arr) if audio_arr is not None else 0
        return (
            datasets._aux_cache_key(ds, 0),
            str(ds.audio_feature_type),
            audio_id if str(ds.audio_feature_type) != constants.AUDIO_TYPE_NONE else 0,
        )

    member_prepared: list[dict[str, Any]] = []
    all_use_fast_step = True

    for mi, (mdl, exp) in enumerate(loaded_models):
        mdl.eval()
        ds = exp.dataset
        mc = exp.model
        use_ddc_step_mert = bool(
            mc.model_type == constants.MODEL_TYPE_DDC
            and mc.use_ddc_step_mert
            and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
        )
        use_step_audio = ds.audio_feature_type != constants.AUDIO_TYPE_NONE and (
            mc.model_type != constants.MODEL_TYPE_DDC or use_ddc_step_mert
        )
        include_motif_v3 = config.uses_motif_v3(ds, mc)
        motif_v3_k = config.effective_motif_top_k(ds, mc)
        cand_slots = config.effective_motif_v3_num_candidates(ds, mc)
        cand_dim = config.effective_motif_v3_cand_dim(ds, mc)

        proxies: list[freerun_state.FreeRunChartState] = []
        aux_key_per_b: list[tuple[Any, ...]] = []
        motif_idxs: list[motif.CausalMotifIndex | None] = []
        for b, orig_i in enumerate(nonempty_orig):
            cache_orig_i = shortest_orig if orig_i >= real_n_total else orig_i
            ck = chart_content_keys[cache_orig_i]
            ch = chart_variants_per_chart[orig_i][mi]
            n_s = ch.n_steps
            ax_key = (ck, _aux_spec_key(ds, ch))
            aux_key_per_b.append(ax_key)
            if ax_key not in aux_base_cache:
                aux_base_cache[ax_key] = datasets.build_aux_features(
                    ch, ds, mirror_mode=0
                )
            aux_b = aux_base_cache[ax_key]

            step_aud: np.ndarray | None = None
            if use_step_audio:
                is_pooled = (
                    (
                        mc.model_type in constants.DDCL_MODEL_TYPES
                        and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
                    )
                    or use_ddc_step_mert
                    or eval_common.resolve_facade_hook(
                        "_should_pool_seq_mert", eval_common.should_pool_seq_mert
                    )(mc, ds)
                )
                song_arr = ch.load_song_audio()
                assert song_arr is not None
                sa_key = (
                    ck,
                    id(song_arr),
                    "pooled" if is_pooled else "raw",
                    int(ds.audio_radius),
                )
                if sa_key not in step_audio_cache:
                    if is_pooled:
                        step_audio_cache[sa_key] = ch.get_ddcl_mert_pooled(
                            radius=ds.audio_radius
                        )
                    else:
                        step_audio_cache[sa_key] = datasets.gather_step_audio_windows(
                            song_arr, ch.times_sec, radius=ds.audio_radius
                        )
                step_aud = step_audio_cache[sa_key]

            fut_r: np.ndarray | None = None
            if (
                mc.model_type in constants.DDCL_MODEL_TYPES
                and mc.use_ddcl_future_rhythm
            ):
                rk = (ck, int(ds.ddcl_audio_steps))
                if rk not in rhythm_cache:
                    rhythm_cache[rk] = datasets.build_ddcl_future_rhythm(
                        ch, np.arange(n_s, dtype=np.int64), int(ds.ddcl_audio_steps)
                    )
                fut_r = rhythm_cache[rk]

            if ds.use_motif_input or ds.motif_slice is not None or include_motif_v3:
                m_top = motif_v3_k if include_motif_v3 else ds.active_motif_top_k
                song_arr_m = ch.load_song_audio()
                audio_id_m = id(song_arr_m) if song_arr_m is not None else 0
                mk = (
                    ck,
                    audio_id_m,
                    float(ds.motif_min_lag_beats),
                    float(ds.motif_min_sim),
                    int(m_top),
                    float(ds.active_motif_fallback_min_lag_beats or 0.0),
                )
                if mk not in motif_idx_cache:
                    motif_idx_cache[mk] = ch.get_motif_index(
                        min_lag_beats=ds.motif_min_lag_beats,
                        min_sim=ds.motif_min_sim,
                        top_k=m_top,
                        fallback_min_lag_beats=ds.active_motif_fallback_min_lag_beats,
                    )
                m_idx_obj: motif.CausalMotifIndex | None = motif_idx_cache[mk]
            else:
                m_idx_obj = None
            motif_idxs.append(m_idx_obj)
            px = ensemble_member.make_single_freerun_proxy(
                ch, aux_b, step_aud, ddcl_future_rhythm=fut_r
            )
            px.orig_idx = b
            proxies.append(px)

        can_fast = cache_mode == "auto" and (
            (
                mc.model_type == constants.MODEL_TYPE_DDC
                and isinstance(mdl, models.DdcSelectionModel)
            )
            or sampling.supports_incremental_freerun_cache(mdl)
        )
        if not can_fast:
            all_use_fast_step = False

        member_prepared.append(
            {
                "model": mdl,
                "exp": exp,
                "ds": ds,
                "mc": mc,
                "can_fast": can_fast,
                "use_ddc_step_mert": use_ddc_step_mert,
                "use_step_audio": use_step_audio,
                "proxies": proxies,
                "aux_key_per_b": aux_key_per_b,
                "motif_idxs": motif_idxs,
                "runner": None,
                "dyn_cache": None,
                "include_motif_v3": include_motif_v3,
                "motif_v3_k": motif_v3_k,
                "cand_slots": cand_slots,
                "cand_dim": cand_dim,
                "aux_step_np": np.zeros((b_cnt, 1, ds.aux_dim), dtype=np.float32),
                "cf_np": np.zeros((b_cnt, 1, cand_slots, cand_dim), dtype=np.float32)
                if include_motif_v3
                else None,
                "ct_np": np.zeros((b_cnt, 1, cand_slots, 4), dtype=np.int64)
                if include_motif_v3
                else None,
                "cv_np": np.zeros((b_cnt, 1, cand_slots), dtype=bool)
                if include_motif_v3
                else None,
            }
        )

    # Fallback path when any member cannot use incremental freerun caching.
    if not all_use_fast_step:
        for orig_i in real_nonempty:
            results[orig_i] = generate_chart_ensemble_autoregressive(
                loaded_models,
                chart_variants_per_chart[orig_i],
                weights,
                blend_mode=blend_mode,
                device=device,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=repetition_penalty_base,
                hold_chain_penalty=hold_chain_penalty,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                seed=resolved_seeds[orig_i],
                precision=precision,
                freerun_cache_mode=cache_mode,
                note_kind_rate_control=note_kind_rate_control,
                meta_stacker=meta_stacker,
                compile_step=False,
            )
        return [
            r if r is not None else np.zeros(0, dtype=np.int64)
            for r in results[:real_n_total]
        ]

    reported_nonfinite_members: set[int] = set()
    reported_ens_nonfinite = False
    ref_charts = [chart_variants_per_chart[i][0] for i in nonempty_orig]
    real_b_cnt = len(real_nonempty)
    diag_b_idx = max(range(real_b_cnt), key=lambda bi: ref_charts[bi].n_steps)
    diag_n_steps = int(ref_charts[diag_b_idx].n_steps)
    diag_member_tops: list[list[int]] = [[] for _ in member_prepared]
    diag_member_stds: list[list[float]] = [[] for _ in member_prepared]
    n_steps_arr = np.asarray(
        [ref_charts[b].n_steps if b < real_b_cnt else 0 for b in range(b_cnt)],
        dtype=np.int64,
    )
    generated_lists: list[list[int]] = [[] for _ in range(real_b_cnt)]
    consec_du_hists: list[list[int]] = [[0] for _ in range(real_b_cnt)]
    rngs = [
        np.random.default_rng(resolved_seeds[nonempty_orig[b]])
        for b in range(real_b_cnt)
    ]
    rate_ctrls = [
        sampling.NoteKindRateController.for_difficulty(ch.difficulty)
        if (note_kind_rate_control and not greedy)
        else None
        for ch in ref_charts[:real_b_cnt]
    ]
    holding_mat = np.zeros((b_cnt, constants.N_PANELS), dtype=np.float32)
    last_active_mat = np.zeros((real_b_cnt, constants.N_PANELS), dtype=np.float64)
    has_active_mat = np.zeros((real_b_cnt, constants.N_PANELS), dtype=bool)
    foot_states = [hold_state.FootStanceState() for _ in range(real_b_cnt)]
    prev_tok_np = np.full((b_cnt, 1), constants.START_TOKEN_ID, dtype=np.int64)
    prev_tok_np[real_b_cnt:, 0] = constants.BLANK_TOKEN_ID

    # Pre-extract padded per-step metadata arrays for meta_stacker / rate_ctrl.
    db_prev_pad = np.zeros((b_cnt, max_n), dtype=np.float32)
    db_next_pad = np.zeros((b_cnt, max_n), dtype=np.float32)
    beats_pad = np.zeros((b_cnt, max_n), dtype=np.float64)
    times_pad = np.zeros((b_cnt, max_n), dtype=np.float64)
    diff_onehot = np.zeros((b_cnt, len(constants.DIFFICULTY_LABELS)), dtype=np.float32)
    for b in range(real_b_cnt):
        ch = ref_charts[b]
        ns = ch.n_steps
        db_prev_pad[b, :ns] = ch.delta_beat_prev
        db_next_pad[b, :ns] = ch.delta_beat_next
        beats_pad[b, :ns] = ch.beats
        times_pad[b, :ns] = ch.times_sec
        d_idx = meta_stacker_mod.difficulty_to_index(ch.difficulty)
        d_idx = min(max(d_idx, 0), len(constants.DIFFICULTY_LABELS) - 1)
        diff_onehot[b, d_idx] = 1.0
    inv_log1p_max_beats = 1.0 / float(meta_stacker_mod._LOG1P_MAX_BEATS)
    db_prev_norm_pad = (
        np.log1p(np.clip(db_prev_pad, 0.0, float(constants.MAX_DELTA_BEATS)))
        * inv_log1p_max_beats
    ).astype(np.float32)
    db_next_norm_pad = (
        np.log1p(np.clip(db_next_pad, 0.0, float(constants.MAX_DELTA_BEATS)))
        * inv_log1p_max_beats
    ).astype(np.float32)
    n_steps_real = n_steps_arr[:real_b_cnt]
    n_steps_denom = np.maximum(1, n_steps_real - 1).astype(np.float32)
    n_steps_gt1 = n_steps_real > 1
    cpu_tail_np = np.zeros(
        (b_cnt, 3 + constants.N_PANELS + len(constants.DIFFICULTY_LABELS)),
        dtype=np.float32,
    )
    cpu_tail_np[:, 3 + constants.N_PANELS :] = diff_onehot

    if meta_stacker is not None:
        meta_stacker = meta_stacker.to(device)
        meta_stacker.eval()
    meta_hidden: torch.Tensor | None = None
    weights_t = torch.tensor(weights, device=device, dtype=torch.float32).view(
        1, m_cnt, 1
    )
    logits_stack = torch.empty(
        (b_cnt, m_cnt, constants.N_ARROW_CLASSES), device=device, dtype=torch.float32
    )

    # Pre-group ensemble members once so the per-step loop performs zero key hashing.
    aux_groups: list[dict[str, Any]] = []
    aux_group_map: dict[tuple[Any, ...], int] = {}
    v3_groups: list[dict[str, Any]] = []
    v3_group_map: dict[tuple[Any, ...], int] = {}
    member_aux_gidx: list[int] = []
    member_v3_gidx: list[int | None] = []
    need_any_rec = False
    need_any_foot = False

    for mp in member_prepared:
        ds = mp["ds"]
        hold_sl = ds.hold_state_slice
        rec_sl = ds.panel_recency_slice
        mot_sl = ds.motif_slice
        foot_sl = ds.foot_stance_slice
        if rec_sl is not None:
            need_any_rec = True
        if foot_sl is not None:
            need_any_foot = True
        mot_ids = tuple(
            id(m_idx) if mot_sl is not None else 0 for m_idx in mp["motif_idxs"]
        )
        ag_key = (
            tuple(mp["aux_key_per_b"]),
            mot_ids,
            float(ds.motif_min_sim) if mot_sl is not None else 0.0,
            int(ds.motif_version) if mot_sl is not None else 0,
            int(ds.aux_dim),
        )
        ag_idx = aux_group_map.get(ag_key)
        if ag_idx is None:
            ag_idx = len(aux_groups)
            aux_group_map[ag_key] = ag_idx
            aux_groups.append(
                {
                    "aux_bases_b": [aux_base_cache[ak] for ak in mp["aux_key_per_b"]],
                    "hold_sl": hold_sl,
                    "rec_sl": rec_sl,
                    "mot_sl": mot_sl,
                    "foot_sl": foot_sl,
                    "motif_idxs": list(mp["motif_idxs"]),
                    "motif_min_sim": float(ds.motif_min_sim),
                    "motif_version": int(ds.motif_version),
                    "aux_step_np": mp["aux_step_np"],
                }
            )
        member_aux_gidx.append(ag_idx)

        if (
            mp["include_motif_v3"]
            and mp["cf_np"] is not None
            and mp["ct_np"] is not None
            and mp["cv_np"] is not None
        ):
            vg_key = (
                tuple(id(m_idx) for m_idx in mp["motif_idxs"]),
                float(ds.motif_min_sim),
                bool(ds.use_motif_v3_prev_cont),
                bool(ds.use_motif_v3_rhythm_context),
                int(mp["cand_slots"]),
                int(mp["cand_dim"]),
            )
            vg_idx = v3_group_map.get(vg_key)
            if vg_idx is None:
                vg_idx = len(v3_groups)
                v3_group_map[vg_key] = vg_idx
                v3_groups.append(
                    {
                        "motif_idxs": list(mp["motif_idxs"]),
                        "motif_min_sim": float(ds.motif_min_sim),
                        "use_prev_cont": bool(ds.use_motif_v3_prev_cont),
                        "use_rhythm_context": bool(ds.use_motif_v3_rhythm_context),
                        "cf_np": mp["cf_np"],
                        "ct_np": mp["ct_np"],
                        "cv_np": mp["cv_np"],
                    }
                )
            member_v3_gidx.append(vg_idx)
        else:
            member_v3_gidx.append(None)

    need_legal_mask = bool(meta_stacker is not None or enforce_validity)
    need_crossed_mask = bool(meta_stacker is not None or crossover_penalty > 0.0)
    legal_np = np.ones((b_cnt, constants.N_ARROW_CLASSES), dtype=bool)
    crossed_full_np = np.zeros((b_cnt, constants.N_ARROW_CLASSES), dtype=np.float32)

    fused_runner: fused_runner_mod.FusedEnsembleStepRunner | None = None
    used_fused_hit = False
    member_static_inputs: list[dict[str, Any]] = []
    aux_dims_by_grp = tuple(int(g["aux_step_np"].shape[-1]) for g in aux_groups)
    v3_specs_by_grp = tuple(
        (int(g["cf_np"].shape[2]), int(g["cf_np"].shape[3])) for g in v3_groups
    )

    if compile_step and device.type == "cuda" and m_cnt > 1:
        fused_rkey = (
            b_cnt,
            bucket_len,
            tuple(id(m) for m, _ in loaded_models),
            id(meta_stacker) if meta_stacker is not None else 0,
            tuple(float(w) for w in weights),
            str(blend_mode),
            amp_dtype,
            aux_dims_by_grp,
            v3_specs_by_grp,
            tuple(member_aux_gidx),
            tuple(member_v3_gidx),
            bool(compile_step_inductor),
        )
        cached_fused = static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.get(fused_rkey)
        if cached_fused is not None:
            stream_ok = True
            for mi, mp in enumerate(member_prepared):
                ms = fused_runner_mod.prefill_member_gpu_inputs(
                    mp,
                    b_cnt=b_cnt,
                    max_n=max_n,
                    bucket_len=bucket_len,
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                )
                fresh_m = fused_runner_mod.init_member_cache_padded(
                    ms["model"],
                    ms["ds"],
                    ms["mc"],
                    batch_size=b_cnt,
                    bucket_len=bucket_len,
                    valid_pad_t=ms["valid_pad_t"],
                    aux_pad_t=ms["aux_pad_t"],
                    pre_audio_ctx=ms["pre_audio_ctx"],
                    pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                    ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                    ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                    static_cache=False,
                )
                ok_m = static_runners.copy_static_song_cache_inputs(
                    cached_fused.member_caches[mi], fresh_m, batch_size=b_cnt
                )
                del fresh_m, ms
                fused_runner_mod.trim_cuda_prefill_pool_if_high(device)
                if not ok_m:
                    stream_ok = False
                    break
            if stream_ok:
                if cached_fused.meta_hidden_buf is not None:
                    cached_fused.meta_hidden_buf.zero_()
                fused_runner = cached_fused
                used_fused_hit = True
                static_runners.STATIC_STEP_RUNNER_STATS["hits"] += m_cnt
            else:
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
                gc.collect()
                torch.cuda.empty_cache()

        if fused_runner is None:
            static_runners.evict_stale_fused_runners(
                fused_rkey, loaded_models, device=device
            )
            fused_runner_mod.guard_cuda_vram_headroom(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
            for mp in member_prepared:
                member_static_inputs.append(
                    fused_runner_mod.prefill_member_gpu_inputs(
                        mp,
                        b_cnt=b_cnt,
                        max_n=max_n,
                        bucket_len=bucket_len,
                        device=device,
                        amp_dtype=amp_dtype,
                        act_dtype=act_dtype,
                    )
                )
                fused_runner_mod.trim_cuda_prefill_pool_if_high(device)
            try:
                fresh_caches_list = [
                    fused_runner_mod.init_member_cache_padded(
                        ms["model"],
                        ms["ds"],
                        ms["mc"],
                        batch_size=b_cnt,
                        bucket_len=bucket_len,
                        valid_pad_t=ms["valid_pad_t"],
                        aux_pad_t=ms["aux_pad_t"],
                        pre_audio_ctx=ms["pre_audio_ctx"],
                        pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                        ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                        ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                        device=device,
                        amp_dtype=amp_dtype,
                        act_dtype=act_dtype,
                        static_cache=True,
                    )
                    for ms in member_static_inputs
                ]
                fused_runner = fused_runner_mod.FusedEnsembleStepRunner(
                    models_list=[ms["model"] for ms in member_static_inputs],
                    member_caches=fresh_caches_list,
                    member_aux_gidx=member_aux_gidx,
                    member_v3_gidx=member_v3_gidx,
                    aux_dims_by_grp=aux_dims_by_grp,
                    v3_specs_by_grp=v3_specs_by_grp,
                    weights=weights,
                    blend_mode=blend_mode,
                    meta_stacker=meta_stacker,
                    tail_dim=int(cpu_tail_np.shape[1]),
                    batch_size=b_cnt,
                    bucket_len=bucket_len,
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                    use_compile=bool(compile_step_inductor),
                    compile_member_mask=None,
                )
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[fused_rkey] = fused_runner
                static_runners.STATIC_STEP_RUNNER_STATS["captures"] += m_cnt
                del fresh_caches_list
                member_static_inputs.clear()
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
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
            fused_runner_mod.guard_cuda_vram_headroom(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
        for mp in member_prepared:
            member_static_inputs.append(
                fused_runner_mod.prefill_member_gpu_inputs(
                    mp,
                    b_cnt=b_cnt,
                    max_n=max_n,
                    bucket_len=bucket_len,
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                )
            )
            fused_runner_mod.trim_cuda_prefill_pool_if_high(device)

    if fused_runner is None:
        if compile_step and device.type == "cuda" and m_cnt > 1:
            static_runners.evict_stale_fused_runners(None, loaded_models, device=device)
            static_runners.evict_stale_static_runners(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
            fused_runner_mod.guard_cuda_vram_headroom(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
        for ms, mp in zip(member_static_inputs, member_prepared, strict=True):
            mdl_m = ms["model"]
            ds_m = ms["ds"]
            mc_m = ms["mc"]
            runner_m: static_runners.StaticMemberStepRunner | None = None
            dyn_cache_m: dict[str, Any] | None = None
            if compile_step and device.type == "cuda":
                try:
                    use_compile_member = True
                    cand_rkey = (
                        b_cnt,
                        bucket_len,
                        amp_dtype,
                        ms["include_motif_v3"],
                        ms["cand_slots"] if ms["include_motif_v3"] else 0,
                        ms["cand_dim"] if ms["include_motif_v3"] else 0,
                        use_compile_member,
                        int(ds_m.context_len),
                    )
                    per_model_cache = static_runners.STATIC_STEP_RUNNER_CACHE.get(mdl_m)
                    if per_model_cache is None:
                        per_model_cache = {}
                        static_runners.STATIC_STEP_RUNNER_CACHE[mdl_m] = per_model_cache
                    cached_runner = per_model_cache.get(cand_rkey)
                    if cached_runner is not None:
                        fresh_inputs = fused_runner_mod.init_member_cache_padded(
                            mdl_m,
                            ds_m,
                            mc_m,
                            batch_size=b_cnt,
                            bucket_len=bucket_len,
                            valid_pad_t=ms["valid_pad_t"],
                            aux_pad_t=ms["aux_pad_t"],
                            pre_audio_ctx=ms["pre_audio_ctx"],
                            pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                            ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                            ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                            device=device,
                            amp_dtype=amp_dtype,
                            act_dtype=act_dtype,
                            static_cache=False,
                        )
                        if cached_runner.reset_for_song(fresh_inputs):
                            runner_m = cached_runner
                            static_runners.STATIC_STEP_RUNNER_STATS["hits"] += 1
                    if runner_m is None:
                        if any(k != cand_rkey for k in per_model_cache):
                            per_model_cache.clear()
                        fresh_cache = fused_runner_mod.init_member_cache_padded(
                            mdl_m,
                            ds_m,
                            mc_m,
                            batch_size=b_cnt,
                            bucket_len=bucket_len,
                            valid_pad_t=ms["valid_pad_t"],
                            aux_pad_t=ms["aux_pad_t"],
                            pre_audio_ctx=ms["pre_audio_ctx"],
                            pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                            ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                            ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                            device=device,
                            amp_dtype=amp_dtype,
                            act_dtype=act_dtype,
                            static_cache=True,
                        )
                        runner_m = static_runners.StaticMemberStepRunner(
                            mdl_m,
                            batch_size=b_cnt,
                            bucket_len=bucket_len,
                            device=device,
                            amp_dtype=amp_dtype,
                            act_dtype=act_dtype,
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
                dyn_cache_m = fused_runner_mod.init_member_cache_padded(
                    mdl_m,
                    ds_m,
                    mc_m,
                    batch_size=b_cnt,
                    bucket_len=max_n,
                    valid_pad_t=ms["valid_pad_t"][:, :max_n],
                    aux_pad_t=ms["aux_pad_t"],
                    pre_audio_ctx=ms["pre_audio_ctx"],
                    pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                    ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                    ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                    static_cache=False,
                )
            mp["runner"] = runner_m
            mp["dyn_cache"] = dyn_cache_m

    member_static_inputs.clear()
    for t in range(max_n):
        active_mask = t < n_steps_arr
        is_last_arr = np.asarray(n_steps_arr - 1 == t, dtype=bool)
        prev_tok_step_np = np.where(
            active_mask[:, None], prev_tok_np, constants.BLANK_TOKEN_ID
        )

        rec_feats_b = (
            [
                hold_state.panel_recency_features(
                    last_active_mat[b], has_active_mat[b], float(beats_pad[b, t])
                )
                if active_mask[b]
                else None
                for b in range(real_b_cnt)
            ]
            if need_any_rec
            else None
        )
        foot_feats_b = (
            [
                hold_state.foot_stance_features(foot_states[b])
                if active_mask[b]
                else None
                for b in range(real_b_cnt)
            ]
            if need_any_foot
            else None
        )

        aux_np_by_grp: list[np.ndarray] = []
        for grp in aux_groups:
            aux_step_np = grp["aux_step_np"]
            aux_bases_b = grp["aux_bases_b"]
            hold_sl = grp["hold_sl"]
            rec_sl = grp["rec_sl"]
            mot_sl = grp["mot_sl"]
            foot_sl = grp["foot_sl"]
            m_idxs = grp["motif_idxs"]
            mot_sim = grp["motif_min_sim"]
            mot_ver = grp["motif_version"]
            for b in range(real_b_cnt):
                if not active_mask[b]:
                    aux_step_np[b, 0].fill(0.0)
                    continue
                row = aux_step_np[b, 0]
                row[:] = aux_bases_b[b][t]
                if hold_sl is not None:
                    row[hold_sl[0] : hold_sl[1]] = holding_mat[b]
                if rec_sl is not None and rec_feats_b is not None:
                    rf = rec_feats_b[b]
                    assert rf is not None
                    row[rec_sl[0] : rec_sl[1]] = rf
                if mot_sl is not None:
                    m_idx = m_idxs[b]
                    if m_idx is not None:
                        row[mot_sl[0] : mot_sl[1]] = motif.motif_features_for_step(
                            t,
                            generated_lists[b],
                            m_idx,
                            min_sim=mot_sim,
                            version=mot_ver,
                        )
                if foot_sl is not None and foot_feats_b is not None:
                    ff = foot_feats_b[b]
                    assert ff is not None
                    row[foot_sl[0] : foot_sl[1]] = ff
            aux_np_by_grp.append(aux_step_np)

        v3_np_by_grp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for grp in v3_groups:
            cf_np = grp["cf_np"]
            ct_np = grp["ct_np"]
            cv_np = grp["cv_np"]
            m_idxs = grp["motif_idxs"]
            mot_sim = grp["motif_min_sim"]
            use_pc = grp["use_prev_cont"]
            use_rc = grp["use_rhythm_context"]
            cv_np[:real_b_cnt].fill(False)
            for b in range(real_b_cnt):
                if not active_mask[b]:
                    continue
                m_idx = m_idxs[b]
                if m_idx is not None:
                    cf_np[b, 0], ct_np[b, 0], cv_np[b, 0] = (
                        motif.motif_v3_candidates_for_step(
                            t,
                            generated_lists[b],
                            m_idx,
                            min_sim=mot_sim,
                            include_prev_cont=use_pc,
                            include_rhythm_context=use_rc,
                            beats=ref_charts[b].beats,
                            consec_du=consec_du_hists[b],
                        )
                    )
            v3_np_by_grp.append((cf_np, ct_np, cv_np))

        if need_legal_mask or need_crossed_mask:
            for b in range(real_b_cnt):
                if not active_mask[b]:
                    if need_legal_mask:
                        legal_np[b].fill(True)
                    if need_crossed_mask:
                        crossed_full_np[b].fill(0.0)
                    continue
                if need_legal_mask:
                    legal_np[b] = hold_state.valid_action_mask(
                        holding_mat[b], is_last_step=bool(is_last_arr[b])
                    )
                if need_crossed_mask:
                    meta_stacker_mod.fill_step_crossed_row(
                        crossed_full_np[b],
                        foot_states[b],
                        float(beats_pad[b, t]),
                        float(times_pad[b, t]),
                    )

        if fused_runner is not None:
            if meta_stacker is not None:
                cpu_tail_np[:real_b_cnt, 0] = np.where(
                    n_steps_gt1, float(t) / n_steps_denom, 0.0
                )
                cpu_tail_np[:, 1] = db_prev_norm_pad[:, t]
                cpu_tail_np[:, 2] = db_next_norm_pad[:, t]
                cpu_tail_np[:real_b_cnt, 3 : 3 + constants.N_PANELS] = holding_mat[
                    :real_b_cnt
                ]
            ens_logits_t = fused_runner.run_step(
                t,
                prev_tok_step_np,
                aux_np_by_grp,
                v3_np_by_grp,
                legal_np=legal_np,
                crossed_np=crossed_full_np,
                tail_np=cpu_tail_np,
            )
            diag_logits_src = fused_runner.logits_stack
        else:
            prev_tok_t = torch.from_numpy(prev_tok_step_np).to(device)
            aux_t_by_grp = [
                torch.from_numpy(arr).to(device=device, dtype=act_dtype)
                for arr in aux_np_by_grp
            ]
            v3_t_by_grp = [
                (
                    torch.from_numpy(cf_arr).to(device=device, dtype=act_dtype),
                    torch.from_numpy(ct_arr).to(device),
                    torch.from_numpy(cv_arr).to(device),
                )
                for cf_arr, ct_arr, cv_arr in v3_np_by_grp
            ]

            for mi, mp in enumerate(member_prepared):
                aux_t = aux_t_by_grp[member_aux_gidx[mi]]
                vg_idx = member_v3_gidx[mi]
                if vg_idx is not None:
                    cf_t, ct_t, cv_t = v3_t_by_grp[vg_idx]
                else:
                    cf_t = ct_t = cv_t = None

                runner = mp["runner"]
                if runner is not None:
                    step_l = runner.run_step(
                        t, prev_tok_t, aux_t, cf_t=cf_t, ct_t=ct_t, cv_t=cv_t
                    )
                else:
                    dyn_c = mp["dyn_cache"]
                    assert dyn_c is not None
                    skw: dict[str, Any] = {"step_idx": t}
                    if cf_t is not None:
                        skw["motif_cand_feats"] = cf_t
                        skw["motif_cand_targets"] = ct_t
                        skw["motif_cand_valid"] = cv_t
                    with runtime.autocast_context(device, amp_dtype):
                        out, next_c = cast(Any, mp["model"]).forward_step(
                            prev_tok_t, aux_t, dyn_c, **skw
                        )
                    mp["dyn_cache"] = next_c
                    out_l = out["logits"]
                    step_l = out_l[:, -1] if out_l.ndim == 3 else out_l
                logits_stack[:, mi, :].copy_(
                    step_l if step_l.dtype == torch.float32 else step_l.float()
                )

            if meta_stacker is not None:
                progress_arr = np.where(
                    n_steps_arr > 1,
                    float(t) / np.maximum(1, n_steps_arr - 1),
                    0.0,
                ).astype(np.float32)
                cpu_tail_np[:real_b_cnt, 0] = np.where(
                    n_steps_gt1, float(t) / n_steps_denom, 0.0
                )
                cpu_tail_np[:, 1] = db_prev_norm_pad[:, t]
                cpu_tail_np[:, 2] = db_next_norm_pad[:, t]
                cpu_tail_np[:real_b_cnt, 3 : 3 + constants.N_PANELS] = holding_mat[
                    :real_b_cnt
                ]
                ens_logits_t, meta_hidden = meta_stacker.refine_step_logits_batched(
                    logits_stack,
                    weights=weights,
                    holding=holding_mat,
                    is_last_step=is_last_arr,
                    progress=progress_arr,
                    delta_beat_prev=db_prev_pad[:, t],
                    delta_beat_next=db_next_pad[:, t],
                    diff_onehot=diff_onehot,
                    foot_states=foot_states,
                    step_beats=beats_pad[:, t],
                    step_times_sec=times_pad[:, t],
                    hidden=meta_hidden,
                    precomputed_legal_np=legal_np,
                    precomputed_crossed_np=crossed_full_np,
                    precomputed_tail_np=cpu_tail_np,
                )
            elif blend_mode == "logits":
                ens_logits_t = torch.sum(logits_stack * weights_t, dim=1)
            else:
                probs_m = torch.softmax(logits_stack, dim=-1)
                blended_p = torch.sum(probs_m * weights_t, dim=1).clamp(min=1e-12)
                ens_logits_t = torch.log(blended_p)
            diag_logits_src = logits_stack

        if t % 64 == 0 and t < diag_n_steps:
            diag_row = diag_logits_src[diag_b_idx]
            tops_row = diag_row.argmax(dim=-1).tolist()
            stds_row = diag_row.std(dim=-1).tolist()
            for mi_d, (top_v, std_v) in enumerate(zip(tops_row, stds_row, strict=True)):
                diag_member_tops[mi_d].append(int(top_v))
                diag_member_stds[mi_d].append(float(std_v))

        ens_logits_np = ens_logits_t.float().detach().cpu().numpy()
        if not np.isfinite(ens_logits_np[:real_b_cnt]).all():
            if not reported_ens_nonfinite:
                reported_ens_nonfinite = True
                static_runners.STATIC_STEP_RUNNER_STATS["nonfinite_events"] += 1
                print(
                    f"[NUMERICAL WARNING] non-finite ens_logits_t "
                    f"(meta_stacker={meta_stacker is not None}) at t={t} "
                    f"(B={b_cnt}, L={bucket_len})",
                    flush=True,
                )
                bad_rows = [
                    b
                    for b in range(real_b_cnt)
                    if not np.isfinite(ens_logits_np[b]).all()
                ]
                tail_ok = bool(np.isfinite(cpu_tail_np[:real_b_cnt]).all())
                crossed_ok = bool(np.isfinite(crossed_full_np[:real_b_cnt]).all())
                logits_ok = bool(
                    torch.isfinite(diag_logits_src[:real_b_cnt]).all().item()
                )
                hid_ok = (
                    bool(torch.isfinite(fused_runner.meta_hidden_buf).all().item())
                    if (
                        fused_runner is not None
                        and fused_runner.meta_hidden_buf is not None
                    )
                    else True
                )
                eager_ok: bool | None = None
                if (
                    meta_stacker is not None
                    and fused_runner is not None
                    and meta_stacker._gpu_weights_t is not None
                    and meta_stacker._gpu_note_kind_onehot is not None
                    and meta_stacker._gpu_active_panel_frac is not None
                    and meta_stacker._gpu_rank_norm is not None
                    and fused_runner.legal_buf is not None
                    and fused_runner.crossed_buf is not None
                    and fused_runner.tail_buf is not None
                    and fused_runner.meta_hidden_buf is not None
                ):
                    eager_out, _ = meta_stacker._refine_step_logits_from_gpu_inputs(
                        fused_runner.logits_stack,
                        w_t=meta_stacker._gpu_weights_t,
                        nk_onehot=meta_stacker._gpu_note_kind_onehot,
                        act_frac=meta_stacker._gpu_active_panel_frac,
                        rank_norm=meta_stacker._gpu_rank_norm,
                        legal_t=fused_runner.legal_buf,
                        crossed_full=fused_runner.crossed_buf,
                        cpu_tail_t=fused_runner.tail_buf,
                        hidden_t=torch.zeros_like(fused_runner.meta_hidden_buf),
                    )
                    eager_ok = bool(torch.isfinite(eager_out[:real_b_cnt]).all().item())
                print(
                    f"[NUMERICAL DIAG] bad_rows={bad_rows} tail_ok={tail_ok} "
                    f"crossed_ok={crossed_ok} logits_ok={logits_ok} hid_ok={hid_ok} "
                    f"eager_ok={eager_ok} hit={used_fused_hit} "
                    f"compile={bool(compile_step_inductor)}",
                    flush=True,
                )
            for mi_chk, mp_chk in enumerate(member_prepared):
                if mi_chk in reported_nonfinite_members:
                    continue
                if not torch.isfinite(diag_logits_src[:, mi_chk, :]).all():
                    reported_nonfinite_members.add(mi_chk)
                    mode_tag = (
                        "fused"
                        if fused_runner is not None
                        else ("graph" if mp_chk["runner"] is not None else "dyn")
                    )
                    print(
                        f"[NUMERICAL WARNING] non-finite logits from member {mi_chk} "
                        f"({type(mp_chk['model']).__name__}) at t={t} "
                        f"(B={b_cnt}, L={bucket_len}, mode={mode_tag})",
                        flush=True,
                    )

        for b in range(real_b_cnt):
            if not active_mask[b]:
                continue
            ch = ref_charts[b]
            row_logits = ens_logits_np[b]
            rc = rate_ctrls[b]
            if rc is not None:
                row_logits = rc.apply(
                    row_logits,
                    holding=holding_mat[b],
                    delta_beat_next=float(ch.delta_beat_next[t]),
                )
            code = sampling.finalize_step_choice(
                row_logits,
                generated=generated_lists[b],
                holding=holding_mat[b],
                is_last_step=bool(is_last_arr[b]),
                rng=rngs[b],
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=repetition_penalty_base,
                beats=ch.beats,
                t_idx=t,
                hold_chain_penalty=hold_chain_penalty,
                foot_state=foot_states[b],
                times_sec=ch.times_sec,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                precomputed_legal_mask=legal_np[b] if enforce_validity else None,
                precomputed_crossed_mask=crossed_full_np[b]
                if crossover_penalty > 0.0
                else None,
            )
            generated_lists[b].append(code)
            prev_tok_np[b, 0] = code
            if rc is not None:
                rc.update(code)
            consec_du_hists[b].append(
                motif.update_consec_du(consec_du_hists[b][-1], code)
            )
            holding_mat[b] = hold_state.update_hold_state(holding_mat[b], code)
            last_active_mat[b], has_active_mat[b] = (
                hold_state.update_panel_recency_state(
                    last_active_mat[b],
                    has_active_mat[b],
                    code,
                    float(ch.beats[t]),
                )
            )
            foot_states[b] = hold_state.update_foot_stance_state(
                foot_states[b],
                code,
                float(ch.beats[t]),
                float(ch.times_sec[t]),
            )

    for b, orig_i in enumerate(real_nonempty):
        results[orig_i] = np.asarray(generated_lists[b], dtype=np.int64)
    for orig_i in real_nonempty:
        cand_codes = results[orig_i]
        if cand_codes is None or cand_codes.size < 50:
            continue
        uniq_n = int(np.unique(cand_codes).size)
        run_n = fused_runner_mod.max_identical_run(cand_codes)
        if uniq_n <= 2 or run_n >= 40:
            fused_runner_mod.log_ensemble_collapse_diagnostic(
                codes=cand_codes,
                max_run=run_n,
                ens_nonfinite=reported_ens_nonfinite,
                member_prepared=member_prepared,
                diag_member_tops=diag_member_tops,
                diag_member_stds=diag_member_stds,
                fused=(fused_runner is not None),
            )
            break
    return [
        r if r is not None else np.zeros(0, dtype=np.int64)
        for r in results[:real_n_total]
    ]


@torch.inference_mode()
def generate_chart_ensemble_autoregressive(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants: Sequence[datasets.SelectionChart],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.07,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_rate_control: bool = False,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None = None,
    compile_step: bool = False,
) -> np.ndarray:
    """Autoregressively decode one chart with a weighted multi-model ensemble.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        chart_variants: Aligned :class:`SelectionChart` instances per model.
        weights: Normalized model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve unclipped note-kind marginals before
            applying ``top_p`` within each kind during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes.
        enforce_validity: Enforce 4-panel StepMania hold-state validity mask.
        repetition_penalty_base: N-gram repetition penalty base.
        hold_chain_penalty: Logit penalty curbing ``<= 0.5``-beat alternating
            hold-chain loops (``<= 0`` disables).
        crossover_penalty: Optional additive logit penalty on
            crossover-completing single steps (``<= 0`` disables).
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps (``<= 0`` disables).
        seed: Sampling RNG seed.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates to avoid zero-hold/zero-jump lock-in.
        meta_stacker: Optional trained :class:`CausalEnsembleMetaStacker` that
            replaces ``blend_selection_logits`` with causal Top-K residual
            refinement per step.

    Returns:
        Generated int64 arrow codes of shape ``(N,)``.

    Raises:
        ValueError: If ``meta_stacker`` expects a different number of models.
    """
    cache_mode = sampling.validate_freerun_cache_mode(freerun_cache_mode)
    if meta_stacker is not None and meta_stacker.n_models != len(loaded_models):
        raise ValueError(
            f"meta_stacker expects {meta_stacker.n_models} models, "
            f"got {len(loaded_models)}"
        )
    if compile_step and cache_mode == "auto":
        return generate_charts_ensemble_autoregressive_batched(
            loaded_models,
            [chart_variants],
            weights,
            blend_mode=blend_mode,
            device=device,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            seeds=[seed],
            precision=precision,
            freerun_cache_mode=cache_mode,
            note_kind_rate_control=note_kind_rate_control,
            meta_stacker=meta_stacker,
            compile_step=True,
        )[0]
    ref_chart = chart_variants[0]
    n = ref_chart.n_steps
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    states = [
        ensemble_member.init_ensemble_member_state(
            mdl,
            exp,
            ch,
            device=device,
            precision=precision,
            freerun_cache_mode=cache_mode,
        )
        for (mdl, exp), ch in zip(loaded_models, chart_variants, strict=True)
    ]
    rng = np.random.default_rng(int(seed))
    rate_ctrl = (
        sampling.NoteKindRateController.for_difficulty(ref_chart.difficulty)
        if (note_kind_rate_control and not greedy)
        else None
    )
    generated: list[int] = []
    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
    last_active_beat = np.zeros((constants.N_PANELS,), dtype=np.float64)
    has_active = np.zeros((constants.N_PANELS,), dtype=bool)
    foot_state = hold_state.FootStanceState()
    meta_hidden: torch.Tensor | None = None

    for t in range(n):
        step_logits = [
            ensemble_member.step_ensemble_member_logits(
                st,
                t,
                generated=generated,
                holding=holding,
                last_active_beat=last_active_beat,
                has_active=has_active,
                device=device,
                foot_state=foot_state,
            )
            for st in states
        ]
        if meta_stacker is not None:
            progress = float(t) / float(max(1, n - 1)) if n > 1 else 0.0
            ens_logits, meta_hidden = meta_stacker.refine_step_logits(
                step_logits,
                weights=weights,
                holding=holding,
                is_last_step=(t == n - 1),
                progress=progress,
                delta_beat_prev=float(ref_chart.delta_beat_prev[t]),
                delta_beat_next=float(ref_chart.delta_beat_next[t]),
                difficulty=ref_chart.difficulty,
                foot_state=foot_state,
                step_beat=float(ref_chart.beats[t]),
                step_time_sec=float(ref_chart.times_sec[t]),
                hidden=meta_hidden,
                device=device,
            )
        else:
            ens_logits = sampling.blend_selection_logits(
                step_logits, weights, mode=blend_mode
            )
        if rate_ctrl is not None:
            ens_logits = rate_ctrl.apply(
                ens_logits,
                holding=holding,
                delta_beat_next=float(ref_chart.delta_beat_next[t]),
            )
        code = sampling.finalize_step_choice(
            ens_logits,
            generated=generated,
            holding=holding,
            is_last_step=(t == n - 1),
            rng=rng,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            beats=ref_chart.beats,
            t_idx=t,
            hold_chain_penalty=hold_chain_penalty,
            foot_state=foot_state,
            times_sec=ref_chart.times_sec,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
        )
        generated.append(code)
        if rate_ctrl is not None:
            rate_ctrl.update(code)
        holding = hold_state.update_hold_state(holding, code)
        last_active_beat, has_active = hold_state.update_panel_recency_state(
            last_active_beat, has_active, code, float(ref_chart.beats[t])
        )
        foot_state = hold_state.update_foot_stance_state(
            foot_state, code, float(ref_chart.beats[t]), float(ref_chart.times_sec[t])
        )
    return np.asarray(generated, dtype=np.int64)


__all__ = [
    "generate_charts_ensemble_autoregressive_batched",
    "generate_chart_ensemble_autoregressive",
]
