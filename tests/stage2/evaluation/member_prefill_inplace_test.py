from __future__ import annotations

from typing import Any, cast

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import (
    ensemble_prepare,
    freerun_state,
    member_prefill,
    member_prefill_inplace,
    static_runners,
)


def _mk_chart(
    n_steps: int, offset_t: float, song_aud: np.ndarray
) -> datasets.SelectionChart:
    times = np.linspace(offset_t, offset_t + 2.5, n_steps, dtype=np.float64)
    beats = times * 2.0
    return datasets.SelectionChart(
        song_key="pack/p3_song",
        difficulty="Challenge",
        meter=10,
        bpm=120.0,
        density=4.0,
        times_sec=times,
        beats=beats,
        arrow_codes=np.zeros((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="p3.ogg",
        _song_audio_loader=lambda: song_aud,
    )


def test_p3_ddcl_chunk_parity_shared_gpu_tensors_and_inplace_hit_copy() -> None:
    """Verify P3 chunk_steps=512 parity, shared GPU H2D tensors, and graph=HIT in-place copy."""
    rng = np.random.default_rng(19)
    song_aud = rng.standard_normal((800, 8)).astype(np.float32)
    dev = torch.device("cpu")
    ch_a = _mk_chart(200, 0.2, song_aud)
    ch_b = _mk_chart(150, 0.4, song_aud)

    # 1) DDCL chunk_steps=512 vs 128 parity + shared GPU cache + in-place graph=HIT copy.
    exp_ddcl = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
            ddcl_audio_steps=2,
            context_len=16,
            use_mert_accent_input=True,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            lstm_units=16,
            lstm_layers=1,
            fc_dims=(32, 16),
            mert_dim=8,
            ddcl_mert_hidden_dim=16,
            use_ddcl_future_rhythm=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            biaudio_dim=16,
        ),
        run=config.SelectionRunConfig(),
    )
    torch.manual_seed(31)
    m_ddcl1 = models.build_selection_model(exp_ddcl).eval()
    m_ddcl2 = models.build_selection_model(exp_ddcl).eval()
    prep_d = ensemble_prepare.prepare_ensemble_batch(
        [(m_ddcl1, exp_ddcl), (m_ddcl2, exp_ddcl)],
        [[ch_a, ch_a], [ch_b, ch_b]],
        [0.5, 0.5],
        blend_mode="logits",
        device=dev,
        seeds=[1, 2],
        seed=1,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep_d is not None
    tail_sh = prep_d.member_prepared[0]["proxies"][0].step_audio_full.shape[1:]
    p128 = freerun_state.precompute_ddcl_chunked_audio(
        m_ddcl1,
        prep_d.member_prepared[0]["proxies"],
        device=dev,
        amp_dtype=None,
        has_audio=True,
        use_future_rhythm=True,
        k_steps=2,
        tail_shape=tail_sh,
        aud_dtype=np.float32,
        chunk_steps=128,
    )
    p512 = freerun_state.precompute_ddcl_chunked_audio(
        m_ddcl1,
        prep_d.member_prepared[0]["proxies"],
        device=dev,
        amp_dtype=None,
        has_audio=True,
        use_future_rhythm=True,
        k_steps=2,
        tail_shape=tail_sh,
        aud_dtype=np.float32,
        chunk_steps=512,
    )
    assert set(p128.keys()) == set(p512.keys())
    for k in p128:
        max_diff = float(torch.max(torch.abs(p128[k] - p512[k])).item())
        assert max_diff == 0.0, (k, max_diff)

    shared_cache: dict[str, dict[object, object]] = {}
    ms0 = member_prefill.prefill_member_gpu_inputs(
        prep_d.member_prepared[0],
        b_cnt=2,
        max_n=200,
        bucket_len=256,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        expand_to_batch=False,
        include_unique=True,
        shared_gpu_cache=shared_cache,
    )
    ms1 = member_prefill.prefill_member_gpu_inputs(
        prep_d.member_prepared[1],
        b_cnt=2,
        max_n=200,
        bucket_len=256,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        expand_to_batch=False,
        include_unique=True,
        shared_gpu_cache=shared_cache,
    )
    assert ms0["unique_aux_pad_t"] is ms1["unique_aux_pad_t"]
    assert ms0["unique_valid_pad_t"] is ms1["unique_valid_pad_t"]

    ms_init = member_prefill.prefill_member_gpu_inputs(
        prep_d.member_prepared[0],
        b_cnt=2,
        max_n=200,
        bucket_len=256,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        expand_to_batch=True,
        include_unique=False,
    )
    ref_cache = member_prefill.init_member_cache_padded(
        m_ddcl1,
        exp_ddcl.dataset,
        exp_ddcl.model,
        batch_size=2,
        bucket_len=256,
        valid_pad_t=ms_init["valid_pad_t"],
        aux_pad_t=ms_init["aux_pad_t"],
        pre_audio_ctx=ms_init["pre_audio_ctx"],
        pre_biaudio_ctx=ms_init["pre_biaudio_ctx"],
        ddc_pre_step_mert=ms_init["ddc_pre_step_mert"],
        ddcl_pre_audio_feats=ms_init["ddcl_pre_audio_feats"],
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        static_cache=True,
    )
    dst_cache = member_prefill.init_member_cache_padded(
        m_ddcl1,
        exp_ddcl.dataset,
        exp_ddcl.model,
        batch_size=2,
        bucket_len=256,
        valid_pad_t=torch.zeros_like(ms_init["valid_pad_t"]),
        aux_pad_t=torch.zeros_like(ms_init["aux_pad_t"]),
        pre_audio_ctx=None,
        pre_biaudio_ctx=torch.zeros_like(ms_init["pre_biaudio_ctx"]),
        ddc_pre_step_mert=None,
        ddcl_pre_audio_feats={
            k: torch.zeros_like(v) for k, v in ms_init["ddcl_pre_audio_feats"].items()
        },
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        static_cache=True,
    )
    assert member_prefill_inplace.copy_ms_into_static_cache(
        dst_cache, ms0, batch_size=2, bucket_len=256, act_dtype=torch.float32
    )
    for pk in ref_cache["precomputed_audio_feats"]:
        assert torch.equal(
            dst_cache["precomputed_audio_feats"][pk],
            ref_cache["precomputed_audio_feats"][pk],
        )
    assert torch.equal(dst_cache["biaudio_ctx"], ref_cache["biaudio_ctx"])

    # 2) Also verify K4-ITGPT in-place copy_ms_into_static_cache parity + step output.
    exp_it = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
            context_len=16,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            mert_dim=8,
            use_mert_attack_sustain=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            biaudio_dim=16,
        ),
        run=config.SelectionRunConfig(),
    )
    torch.manual_seed(41)
    m_it = models.build_selection_model(exp_it).eval()
    prep_it = ensemble_prepare.prepare_ensemble_batch(
        [(m_it, exp_it)],
        [[ch_a], [ch_b]],
        [1.0],
        blend_mode="logits",
        device=dev,
        seeds=[1, 2],
        seed=1,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep_it is not None
    ms_it = member_prefill.prefill_member_gpu_inputs(
        prep_it.member_prepared[0],
        b_cnt=2,
        max_n=200,
        bucket_len=256,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        expand_to_batch=True,
        include_unique=True,
    )
    ref_it = member_prefill.init_member_cache_padded(
        m_it,
        exp_it.dataset,
        exp_it.model,
        batch_size=2,
        bucket_len=256,
        valid_pad_t=ms_it["valid_pad_t"],
        aux_pad_t=ms_it["aux_pad_t"],
        pre_audio_ctx=ms_it["pre_audio_ctx"],
        pre_biaudio_ctx=ms_it["pre_biaudio_ctx"],
        ddc_pre_step_mert=None,
        ddcl_pre_audio_feats=None,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        static_cache=True,
    )
    dst_it = member_prefill.init_member_cache_padded(
        m_it,
        exp_it.dataset,
        exp_it.model,
        batch_size=2,
        bucket_len=256,
        valid_pad_t=torch.zeros_like(ms_it["valid_pad_t"]),
        aux_pad_t=torch.zeros_like(ms_it["aux_pad_t"]),
        pre_audio_ctx=torch.zeros_like(ms_it["pre_audio_ctx"]),
        pre_biaudio_ctx=torch.zeros_like(ms_it["pre_biaudio_ctx"]),
        ddc_pre_step_mert=None,
        ddcl_pre_audio_feats=None,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        static_cache=True,
    )
    assert member_prefill_inplace.copy_ms_into_static_cache(
        dst_it, ms_it, batch_size=2, bucket_len=256, act_dtype=torch.float32
    )
    static_runners.reset_static_mutable_state(ref_it, batch_size=2)
    tok = torch.full((2, 1), constants.START_TOKEN_ID, dtype=torch.long)
    aux_s = torch.zeros((2, 1, exp_it.dataset.aux_dim), dtype=torch.float32)
    out_ref, _ = cast(Any, m_it).forward_step(tok, aux_s, ref_it, step_idx=0)
    out_dst, _ = cast(Any, m_it).forward_step(tok, aux_s, dst_it, step_idx=0)
    assert torch.equal(out_dst["logits"], out_ref["logits"])

    # 3) Also verify DDC with use_ddc_step_mert + shared_gpu_cache + in-place copy.
    ch_d1 = _mk_chart(40, 0.2, song_aud)
    ch_d2 = _mk_chart(30, 0.4, song_aud)
    exp_ddc = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
            context_len=16,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=16,
            lstm_layers=1,
            mert_dim=8,
            use_ddc_step_mert=True,
            ddc_step_mert_dim=8,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            biaudio_dim=16,
        ),
        run=config.SelectionRunConfig(),
    )
    torch.manual_seed(51)
    m_ddc1 = models.build_selection_model(exp_ddc).eval()
    m_ddc2 = models.build_selection_model(exp_ddc).eval()
    prep_ddc = ensemble_prepare.prepare_ensemble_batch(
        [(m_ddc1, exp_ddc), (m_ddc2, exp_ddc)],
        [[ch_d1, ch_d1], [ch_d2, ch_d2]],
        [0.5, 0.5],
        blend_mode="logits",
        device=dev,
        seeds=[1, 2],
        seed=1,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep_ddc is not None
    ddc_shared: dict[str, dict[object, object]] = {}
    ms_d0 = member_prefill.prefill_member_gpu_inputs(
        prep_ddc.member_prepared[0],
        b_cnt=2,
        max_n=40,
        bucket_len=64,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        expand_to_batch=False,
        include_unique=True,
        shared_gpu_cache=ddc_shared,
    )
    ms_d1 = member_prefill.prefill_member_gpu_inputs(
        prep_ddc.member_prepared[1],
        b_cnt=2,
        max_n=40,
        bucket_len=64,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        expand_to_batch=False,
        include_unique=True,
        shared_gpu_cache=ddc_shared,
    )
    assert ms_d0["unique_aux_pad_t"] is ms_d1["unique_aux_pad_t"]
    assert "aud" in ddc_shared and len(ddc_shared["aud"]) == 1
    dst_ddc = member_prefill.init_member_cache_padded(
        m_ddc1,
        exp_ddc.dataset,
        exp_ddc.model,
        batch_size=2,
        bucket_len=64,
        valid_pad_t=torch.zeros((2, 64), dtype=torch.bool),
        aux_pad_t=torch.zeros((2, 40, exp_ddc.dataset.aux_dim), dtype=torch.float32),
        pre_audio_ctx=None,
        pre_biaudio_ctx=torch.zeros_like(ms_d0["unique_pre_biaudio_ctx"]),
        ddc_pre_step_mert=torch.zeros_like(ms_d0["unique_ddc_pre_step_mert"]),
        ddcl_pre_audio_feats=None,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        static_cache=True,
    )
    assert member_prefill_inplace.copy_ms_into_static_cache(
        dst_ddc, ms_d0, batch_size=2, bucket_len=64, act_dtype=torch.float32
    )
    assert torch.equal(
        dst_ddc["step_mert_emb"][:, :40], ms_d0["unique_ddc_pre_step_mert"]
    )


def test_p3_inplace_hit_copy_itgpt_k4_gla_and_k4_deltanet_parity() -> None:
    """Verify ``copy_ms_into_static_cache`` bit-exact parity for ITGPT, K4_GLA, and K4_DELTANET."""
    rng = np.random.default_rng(29)
    song_aud = rng.standard_normal((800, 8)).astype(np.float32)
    dev = torch.device("cpu")
    ch_a = _mk_chart(40, 0.2, song_aud)
    ch_b = _mk_chart(30, 0.4, song_aud)

    specs = [
        (
            constants.MODEL_TYPE_ITGPT,
            {
                "d_model": 16,
                "n_heads": 2,
                "n_audio_layers": 1,
                "n_pre_cross_layers": 1,
                "n_cross_layers": 1,
                "n_post_cross_layers": 1,
                "use_aligned_audio_fusion": True,
                "use_causal_song_memory": False,
            },
        ),
        (
            constants.MODEL_TYPE_ITGPT,
            {
                "d_model": 16,
                "n_heads": 2,
                "n_audio_layers": 1,
                "n_pre_cross_layers": 1,
                "n_cross_layers": 1,
                "n_post_cross_layers": 1,
                "use_aligned_audio_fusion": True,
                "use_causal_song_memory": True,
                "causal_song_memory_dim": 8,
            },
        ),
        (
            constants.MODEL_TYPE_K4_GLA,
            {
                "d_model": 16,
                "n_heads": 2,
                "n_audio_layers": 1,
                "n_layers": 2,
                "gla_chunk_size": 8,
                "k4_gla_cross_every": 1,
                "use_aligned_audio_fusion": True,
                "use_causal_song_memory": True,
                "causal_song_memory_dim": 8,
            },
        ),
        (
            constants.MODEL_TYPE_K4_DELTANET,
            {
                "d_model": 16,
                "n_heads": 2,
                "n_audio_layers": 1,
                "n_layers": 2,
                "gla_chunk_size": 8,
                "k4_gla_cross_every": 1,
                "use_aligned_audio_fusion": True,
                "use_causal_song_memory": True,
                "causal_song_memory_dim": 8,
            },
        ),
    ]
    for seed_i, (model_type, extra_mc) in enumerate(specs):
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=1,
                context_len=16,
            ),
            model=config.SelectionModelConfig(
                model_type=model_type,
                mert_dim=8,
                use_mert_attack_sustain=True,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                biaudio_dim=16,
                **extra_mc,
            ),
            run=config.SelectionRunConfig(),
        )
        torch.manual_seed(60 + seed_i)
        mdl = models.build_selection_model(exp).eval()
        # Include a duplicate chart row so unique_inv_idx is exercised too.
        prep = ensemble_prepare.prepare_ensemble_batch(
            [(mdl, exp)],
            [[ch_a], [ch_b], [ch_a]],
            [1.0],
            blend_mode="logits",
            device=dev,
            seeds=[1, 2, 3],
            seed=1,
            precision="fp32",
            cache_mode="auto",
            meta_stacker=None,
            compile_step=False,
            compile_step_inductor=False,
        )
        assert prep is not None
        ms = member_prefill.prefill_member_gpu_inputs(
            prep.member_prepared[0],
            b_cnt=3,
            max_n=40,
            bucket_len=64,
            device=dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            expand_to_batch=True,
            include_unique=True,
        )
        ref_c = member_prefill.init_member_cache_padded(
            mdl,
            exp.dataset,
            exp.model,
            batch_size=3,
            bucket_len=64,
            valid_pad_t=ms["valid_pad_t"],
            aux_pad_t=ms["aux_pad_t"],
            pre_audio_ctx=ms["pre_audio_ctx"],
            pre_biaudio_ctx=ms["pre_biaudio_ctx"],
            ddc_pre_step_mert=None,
            ddcl_pre_audio_feats=None,
            device=dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            static_cache=True,
        )
        # Initialize dst_c from zeroed inputs of matching shapes, then copy in-place.
        dst_c = member_prefill.init_member_cache_padded(
            mdl,
            exp.dataset,
            exp.model,
            batch_size=3,
            bucket_len=64,
            valid_pad_t=torch.zeros_like(ms["valid_pad_t"]),
            aux_pad_t=torch.zeros_like(ms["aux_pad_t"]),
            pre_audio_ctx=torch.zeros_like(ms["pre_audio_ctx"]),
            pre_biaudio_ctx=torch.zeros_like(ms["pre_biaudio_ctx"]),
            ddc_pre_step_mert=None,
            ddcl_pre_audio_feats=None,
            device=dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            static_cache=True,
        )
        assert member_prefill_inplace.copy_ms_into_static_cache(
            dst_c, ms, batch_size=3, bucket_len=64, act_dtype=torch.float32
        ), model_type
        for k in (
            "audio_ctx",
            "audio_ctx_mem",
            "b_ctx_mem",
            "aligned_audio_delta",
            "biaudio_delta",
            "mem_mask",
            "mem_mask_streams",
            "mem_bias_streams",
        ):
            rv = ref_c.get(k)
            dv = dst_c.get(k)
            if rv is None:
                assert dv is None, (model_type, k)
            else:
                assert isinstance(dv, torch.Tensor)
                if k in ("aligned_audio_delta", "biaudio_delta"):
                    assert torch.equal(dv[:, :40], rv[:, :40]), (model_type, k)
                else:
                    assert torch.equal(dv, rv), (model_type, k)
        for (rk, rv), (dk, dv) in zip(
            ref_c.get("cross_kv", []), dst_c.get("cross_kv", []), strict=True
        ):
            assert torch.equal(dk, rk), model_type
            assert torch.equal(dv, rv), model_type

        static_runners.reset_static_mutable_state(ref_c, batch_size=3)
        tok = torch.full((3, 1), constants.START_TOKEN_ID, dtype=torch.long)
        aux_s = torch.zeros((3, 1, exp.dataset.aux_dim), dtype=torch.float32)
        out_ref, _ = cast(Any, mdl).forward_step(tok, aux_s, ref_c, step_idx=0)
        out_dst, _ = cast(Any, mdl).forward_step(tok, aux_s, dst_c, step_idx=0)
        assert torch.equal(out_dst["logits"], out_ref["logits"]), model_type


def test_member_prefill_inplace_edge_and_mismatch_paths() -> None:
    # _copy_unpadded_into_static guards
    dst_3d = torch.zeros((2, 4, 2))
    assert not member_prefill_inplace._copy_unpadded_into_static(
        torch.zeros((2,)), torch.zeros((2,)), None
    )
    assert not member_prefill_inplace._copy_unpadded_into_static(
        dst_3d, torch.zeros((2, 5, 2)), None
    )
    assert not member_prefill_inplace._copy_unpadded_into_static(
        dst_3d, torch.zeros((3, 2, 2)), None
    )
    assert not member_prefill_inplace._copy_unpadded_into_static(
        dst_3d, torch.zeros((3, 2, 2)), torch.tensor([0])
    )
    assert member_prefill_inplace._copy_unpadded_into_static(
        dst_3d, torch.zeros((2, 0, 2)), None
    )
    assert not member_prefill_inplace._copy_opt_unpadded({"k": dst_3d}, "k", None, None)

    # _copy_seq_cache_in_place error & fallback branches
    class _AlignedNoHelper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.aligned_audio_norm = torch.nn.Identity()
            self.aligned_audio_proj = torch.nn.Identity()
            self.aligned_audio_gate = torch.tensor(1.0)
            self.aligned_audio_drop = torch.nn.Identity()
            self.biaudio_gate = torch.tensor(1.0)
            self.biaudio_proj = torch.nn.Identity()
            self.biaudio_drop = torch.nn.Identity()

    mdl_no_p = _AlignedNoHelper()
    u_actx = torch.ones((2, 3, 2))
    u_bi = torch.ones((2, 3, 2))
    u_valid = torch.ones((2, 3), dtype=torch.bool)
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"audio_ctx": torch.zeros((2, 2, 2))},
        {"model": mdl_no_p, "unique_pre_audio_ctx": u_actx},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"audio_ctx_mem": torch.zeros((2, 4, 2))},
        {"model": mdl_no_p, "unique_pre_audio_ctx": None},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"b_ctx_mem": torch.zeros((2, 4, 2))},
        {"model": mdl_no_p, "unique_pre_biaudio_ctx": None},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"aligned_audio_delta": torch.zeros((2, 4, 2))},
        {"model": mdl_no_p, "unique_pre_audio_ctx": None},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert member_prefill_inplace._copy_seq_cache_in_place(
        {"aligned_audio_delta": torch.zeros((2, 4, 2))},
        {"model": mdl_no_p, "unique_pre_audio_ctx": u_actx},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"aligned_audio_delta": torch.zeros((2, 4, 3))},
        {"model": mdl_no_p, "unique_pre_audio_ctx": u_actx},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"biaudio_delta": torch.zeros((2, 4, 2))},
        {"model": mdl_no_p, "unique_pre_biaudio_ctx": None},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"biaudio_delta": torch.zeros((2, 4, 3))},
        {"model": mdl_no_p, "unique_pre_biaudio_ctx": u_bi},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"mem_mask": torch.zeros((3, 1, 1, 3), dtype=torch.bool)},
        {"model": mdl_no_p, "unique_valid_pad_t": u_valid},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {
            "mem_mask_streams": torch.zeros((2, 1, 1, 3), dtype=torch.bool),
            "mem_bias_streams": torch.zeros((2, 1, 1, 5)),
        },
        {"model": mdl_no_p, "unique_valid_pad_t": u_valid},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )
    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"cross_kv": [(torch.zeros((2, 1, 4, 2)), torch.zeros((2, 1, 4, 2)))]},
        {"model": mdl_no_p, "unique_pre_audio_ctx": None},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )

    class _CrossLayer:
        def precompute_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x, x

    class _CrossModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cross_layers = [_CrossLayer()]

    assert not member_prefill_inplace._copy_seq_cache_in_place(
        {"cross_kv": [(torch.zeros((3, 4, 2)), torch.zeros((3, 4, 2)))]},
        {"model": _CrossModel(), "unique_pre_audio_ctx": u_actx},
        bucket_len=4,
        act_dtype=torch.float32,
        inv_idx=None,
    )

    # copy_ms_into_static_cache mismatches for DDCL / DDC / seq + param-free model
    mc_ddcl = config.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_DDCL)
    mc_ddc = config.SelectionModelConfig(model_type=constants.MODEL_TYPE_DDC)
    mc_it = config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT)
    assert not member_prefill_inplace.copy_ms_into_static_cache(
        {"precomputed_audio_feats": {"a": dst_3d}},
        {"mc": mc_ddcl, "model": torch.nn.Identity()},
        batch_size=2,
        bucket_len=4,
        act_dtype=torch.float32,
    )
    assert not member_prefill_inplace.copy_ms_into_static_cache(
        {"precomputed_audio_feats": {"a": dst_3d}},
        {
            "mc": mc_ddcl,
            "model": torch.nn.Identity(),
            "unique_ddcl_pre_audio_feats": {"b": dst_3d},
        },
        batch_size=2,
        bucket_len=4,
        act_dtype=torch.float32,
    )
    assert not member_prefill_inplace.copy_ms_into_static_cache(
        {"precomputed_audio_feats": {"a": dst_3d}},
        {
            "mc": mc_ddcl,
            "model": torch.nn.Identity(),
            "unique_ddcl_pre_audio_feats": {"a": torch.zeros((3, 4, 2))},
        },
        batch_size=2,
        bucket_len=4,
        act_dtype=torch.float32,
    )
    assert not member_prefill_inplace.copy_ms_into_static_cache(
        {"biaudio_ctx": dst_3d},
        {"mc": mc_ddcl, "model": torch.nn.Identity()},
        batch_size=2,
        bucket_len=4,
        act_dtype=torch.float32,
    )
    assert not member_prefill_inplace.copy_ms_into_static_cache(
        {"step_mert_emb": dst_3d},
        {"mc": mc_ddc, "model": torch.nn.Identity()},
        batch_size=2,
        bucket_len=4,
        act_dtype=torch.float32,
    )
    assert not member_prefill_inplace.copy_ms_into_static_cache(
        {"biaudio_ctx": dst_3d},
        {"mc": mc_ddc, "model": torch.nn.Identity()},
        batch_size=2,
        bucket_len=4,
        act_dtype=torch.float32,
    )
    assert not member_prefill_inplace.copy_ms_into_static_cache(
        {"audio_ctx": dst_3d},
        {
            "mc": mc_it,
            "model": torch.nn.Identity(),
            "unique_pre_audio_ctx": torch.zeros((3, 4, 2)),
        },
        batch_size=2,
        bucket_len=4,
        act_dtype=torch.float32,
    )

    # init_member_cache_padded static_cache=False branches
    class _StubInit(torch.nn.Module):
        def init_freerun_cache(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"kw": _kw}

    ds = config.SelectionDatasetConfig(training_index_path="idx.json")
    stub = _StubInit()
    r_ddcl = member_prefill_inplace.init_member_cache_padded(
        stub,
        ds,
        mc_ddcl,
        batch_size=2,
        bucket_len=4,
        valid_pad_t=torch.ones((2, 4), dtype=torch.bool),
        aux_pad_t=torch.zeros((2, 4, 2)),
        pre_audio_ctx=None,
        pre_biaudio_ctx=None,
        ddc_pre_step_mert=None,
        ddcl_pre_audio_feats=None,
        device=torch.device("cpu"),
        amp_dtype=None,
        act_dtype=torch.float32,
        static_cache=False,
    )
    assert "static_cache" not in r_ddcl["kw"]
    r_ddc = member_prefill_inplace.init_member_cache_padded(
        stub,
        ds,
        mc_ddc,
        batch_size=2,
        bucket_len=4,
        valid_pad_t=torch.ones((2, 4), dtype=torch.bool),
        aux_pad_t=torch.zeros((2, 4, 2)),
        pre_audio_ctx=None,
        pre_biaudio_ctx=None,
        ddc_pre_step_mert=None,
        ddcl_pre_audio_feats=None,
        device=torch.device("cpu"),
        amp_dtype=None,
        act_dtype=torch.float32,
        static_cache=False,
    )
    assert "static_cache" not in r_ddc["kw"]
    r_k4 = member_prefill_inplace.init_member_cache_padded(
        stub,
        ds,
        config.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
        batch_size=2,
        bucket_len=4,
        valid_pad_t=torch.ones((2, 4), dtype=torch.bool),
        aux_pad_t=torch.zeros((2, 4, 2)),
        pre_audio_ctx=None,
        pre_biaudio_ctx=None,
        ddc_pre_step_mert=None,
        ddcl_pre_audio_feats=None,
        device=torch.device("cpu"),
        amp_dtype=None,
        act_dtype=torch.float32,
        static_cache=False,
    )
    assert "static_cache" not in r_k4["kw"]

    # Cover _copy_unpadded_into_static l_src == l_dst (132->134), biaudio_delta mismatch (213), explicit device (272)
    class _BiModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.biaudio_gate = torch.tensor(1.0)
            self.biaudio_proj = torch.nn.Identity()
            self.biaudio_drop = torch.nn.Identity()

    dst_bia = torch.zeros((2, 4, 4))
    assert not member_prefill_inplace.copy_ms_into_static_cache(
        {
            "b_ctx_mem": torch.zeros((2, 4, 4)),
            "biaudio_delta": torch.zeros((1, 4, 4)),
        },
        {
            "mc": mc_it,
            "model": _BiModel(),
            "unique_pre_biaudio_ctx": dst_bia,
        },
        batch_size=2,
        bucket_len=4,
        act_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert member_prefill_inplace._copy_unpadded_into_static(
        torch.zeros((2, 4, 2)), torch.ones((2, 4, 2)), None
    )
