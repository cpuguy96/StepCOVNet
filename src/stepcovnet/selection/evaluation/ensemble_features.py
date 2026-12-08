"""CPU feature deduplication and grouping across ensemble members."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from torch import nn

from stepcovnet.selection import config, constants, datasets, models, motif
from stepcovnet.selection.datasets import aux_features
from stepcovnet.selection.evaluation import (
    ensemble_member,
    eval_common,
    freerun_state,
    sampling,
)


def aux_spec_key(
    ds: config.SelectionDatasetConfig, chart_obj: datasets.SelectionChart
) -> tuple[Any, ...]:
    """Return deduplication key for chart auxiliary feature construction."""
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


def build_member_prepared(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants_per_chart: Sequence[Sequence[datasets.SelectionChart]],
    *,
    real_nonempty: Sequence[int],
    nonempty_orig: Sequence[int],
    real_n_total: int,
    shortest_orig: int,
    cache_mode: str,
) -> tuple[list[dict[str, Any]], dict[tuple[Any, ...], np.ndarray], bool]:
    """Deduplicate CPU feature extraction and prepare per-member evaluation state."""
    b_cnt = len(nonempty_orig)
    chart_content_keys: dict[int, tuple[Any, ...]] = {}
    times_bytes_by_chart: dict[int, bytes] = {}
    timing_keys: dict[int, tuple[Any, ...]] = {}
    seen_chart_objs: dict[int, tuple[tuple[Any, ...], bytes, tuple[Any, ...]]] = {}
    for orig_i in real_nonempty:
        ch0 = chart_variants_per_chart[orig_i][0]
        cached_keys = seen_chart_objs.get(id(ch0))
        if cached_keys is None:
            t_bytes = ch0.times_sec.tobytes()
            b_bytes = ch0.beats.tobytes()
            ck = (
                ch0.audio_path,
                ch0.n_steps,
                ch0.difficulty,
                int(ch0.meter),
                round(float(ch0.bpm), 4),
                t_bytes,
                b_bytes,
            )
            tk = (ch0.n_steps, round(float(ch0.bpm), 4), t_bytes, b_bytes)
            cached_keys = (ck, t_bytes, tk)
            seen_chart_objs[id(ch0)] = cached_keys
        (
            chart_content_keys[orig_i],
            times_bytes_by_chart[orig_i],
            timing_keys[orig_i],
        ) = cached_keys

    aux_base_cache: dict[tuple[Any, ...], np.ndarray] = {}
    frame_norms_cache: dict[int, np.ndarray | None] = {}
    motif_idx_cache: dict[tuple[Any, ...], motif.CausalMotifIndex] = {}
    step_audio_cache: dict[tuple[Any, ...], np.ndarray] = {}
    rhythm_cache: dict[tuple[Any, ...], np.ndarray] = {}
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
        include_motif_v3 = config.uses_motif_v3(ds, mc)
        motif_v3_k = config.effective_motif_top_k(ds, mc)
        cand_slots = config.effective_motif_v3_num_candidates(ds, mc)
        cand_dim = config.effective_motif_v3_cand_dim(ds, mc)
        base_aux_key = datasets._aux_cache_key(ds, 0)
        ds_audio_type = str(ds.audio_feature_type)
        has_ds_audio = ds_audio_type != constants.AUDIO_TYPE_NONE

        proxies: list[freerun_state.FreeRunChartState] = []
        aux_key_per_b: list[tuple[Any, ...]] = []
        motif_idxs: list[motif.CausalMotifIndex | None] = []
        for b, orig_i in enumerate(nonempty_orig):
            cache_orig_i = shortest_orig if orig_i >= real_n_total else orig_i
            ck = chart_content_keys[cache_orig_i]
            t_bytes = times_bytes_by_chart[cache_orig_i]
            tk = timing_keys[cache_orig_i]
            ch = chart_variants_per_chart[orig_i][mi]
            n_s = ch.n_steps
            song_arr = (
                ch.load_song_audio()
                if (
                    has_ds_audio
                    or use_step_audio
                    or ds.use_motif_input
                    or ds.motif_slice is not None
                    or include_motif_v3
                )
                else None
            )
            audio_id = id(song_arr) if song_arr is not None else 0
            ax_key = (
                ck,
                (base_aux_key, ds_audio_type, audio_id if has_ds_audio else 0),
            )
            aux_key_per_b.append(ax_key)
            if ax_key not in aux_base_cache:
                norms: np.ndarray | None = None
                if (
                    ds.use_mert_accent_input
                    and song_arr is not None
                    and (
                        ch._mert_accent_cache is None
                        or ch._mert_accent_cache[0] != int(ds.audio_radius)
                    )
                ):
                    if audio_id not in frame_norms_cache:
                        seen_times: set[int] = set()
                        group_charts: list[datasets.SelectionChart] = []
                        for idx in real_nonempty:
                            for ch_j in chart_variants_per_chart[idx]:
                                if ch_j.load_song_audio() is song_arr:
                                    t_id = id(ch_j.times_sec)
                                    if t_id not in seen_times:
                                        seen_times.add(t_id)
                                        group_charts.append(ch_j)
                        frame_norms_cache[audio_id] = (
                            aux_features._compute_group_frame_norms(
                                song_arr, group_charts or [ch]
                            )
                        )
                    norms = frame_norms_cache[audio_id]
                aux_base_cache[ax_key] = datasets.build_aux_features(
                    ch,
                    ds,
                    mirror_mode=0,
                    skip_dynamic_cols=True,
                    precomputed_frame_norms=norms,
                )
            aux_b = aux_base_cache[ax_key]

            step_aud: np.ndarray | None = None
            if use_step_audio:
                assert song_arr is not None
                sa_key = (
                    t_bytes,
                    audio_id,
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
                rk = (tk, int(ds.ddcl_audio_steps))
                if rk not in rhythm_cache:
                    rhythm_cache[rk] = datasets.build_ddcl_future_rhythm(
                        ch, np.arange(n_s, dtype=np.int64), int(ds.ddcl_audio_steps)
                    )
                fut_r = rhythm_cache[rk]

            if ds.use_motif_input or ds.motif_slice is not None or include_motif_v3:
                m_top = motif_v3_k if include_motif_v3 else ds.active_motif_top_k
                mk = (
                    ck,
                    audio_id,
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
    return member_prepared, aux_base_cache, all_use_fast_step


def build_member_feature_groups(
    member_prepared: Sequence[dict[str, Any]],
    aux_base_cache: dict[tuple[Any, ...], np.ndarray],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[int],
    list[int | None],
    bool,
    bool,
]:
    """Deduplicate per-step auxiliary and motif-v3 feature specs across members."""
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

    return (
        aux_groups,
        v3_groups,
        member_aux_gidx,
        member_v3_gidx,
        need_any_rec,
        need_any_foot,
    )


__all__ = [
    "aux_spec_key",
    "build_member_feature_groups",
    "build_member_prepared",
]
