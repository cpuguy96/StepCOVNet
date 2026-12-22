from __future__ import annotations

from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import (
    ensemble_prepare,
    member_prefill,
)


def _toy_chart(n_steps: int) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=f"pack/mp_{n_steps}",
        difficulty="Hard",
        meter=8,
        bpm=130.0,
        density=3.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
        _song_audio_loader=lambda: np.zeros((20, 4), dtype=np.float32),
    )


def test_prefill_member_gpu_inputs_ddc_mert_unsorted_seq_and_cache_hits() -> None:
    dev = torch.device("cpu")
    ds_m = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=1,
        context_len=6,
    )
    # 1) DDC with step_mert + biaudio + shared_gpu_cache hit + can_fast=False
    mc_ddc = config.SelectionModelConfig(
        model_type=constants.MODEL_TYPE_DDC,
        lstm_units=8,
        lstm_layers=1,
        mert_dim=4,
        use_ddc_step_mert=True,
        ddc_step_mert_dim=4,
        use_biaudio_encoder=True,
        biaudio_layers=1,
        biaudio_dim=16,
    )
    exp_ddc = config.SelectionExperimentConfig(
        dataset=ds_m, model=mc_ddc, run=config.SelectionRunConfig()
    )
    m_ddc = models.build_selection_model(exp_ddc).eval()
    ch_s, ch_l = _toy_chart(3), _toy_chart(5)
    with mock.patch.object(
        datasets.SelectionChart,
        "get_ddcl_mert_pooled",
        side_effect=lambda self, **_kw: np.zeros(
            (self.n_steps, 3, 4), dtype=np.float32
        ),
        autospec=True,
    ):
        prep_ddc = ensemble_prepare.prepare_ensemble_batch(
            [(m_ddc, exp_ddc)],
            [[ch_s], [ch_l], [ch_s]],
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
    assert prep_ddc is not None
    shared_c: dict[str, dict[object, object]] = {}
    ms1 = member_prefill.prefill_member_gpu_inputs(
        prep_ddc.member_prepared[0],
        b_cnt=3,
        max_n=5,
        bucket_len=8,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        shared_gpu_cache=shared_c,
    )
    ms2 = member_prefill.prefill_member_gpu_inputs(
        prep_ddc.member_prepared[0],
        b_cnt=3,
        max_n=5,
        bucket_len=8,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        shared_gpu_cache=shared_c,
    )
    assert ms1["ddc_pre_step_mert"] is not None
    assert ms2["ddc_pre_step_mert"] is not None

    # DDC without step_mert + biaudio (line 155)
    mc_ddc_nom = config.SelectionModelConfig(
        model_type=constants.MODEL_TYPE_DDC,
        lstm_units=8,
        lstm_layers=1,
        use_biaudio_encoder=True,
        biaudio_layers=1,
        biaudio_dim=16,
    )
    exp_ddc_nom = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=mc_ddc_nom,
        run=config.SelectionRunConfig(),
    )
    m_ddc_nom = models.build_selection_model(exp_ddc_nom).eval()
    prep_nom = ensemble_prepare.prepare_ensemble_batch(
        [(m_ddc_nom, exp_ddc_nom)],
        [[ch_s]],
        [1.0],
        blend_mode="logits",
        device=dev,
        seeds=[1],
        seed=1,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep_nom is not None
    ms_nom = member_prefill.prefill_member_gpu_inputs(
        prep_nom.member_prepared[0],
        b_cnt=1,
        max_n=3,
        bucket_len=4,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
    )
    assert ms_nom["pre_biaudio_ctx"] is not None

    # can_fast=False skips precompute block (105->254)
    mp_slow = {**prep_nom.member_prepared[0], "can_fast": False}
    ms_slow = member_prefill.prefill_member_gpu_inputs(
        mp_slow,
        b_cnt=1,
        max_n=3,
        bucket_len=4,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
    )
    assert ms_slow["pre_biaudio_ctx"] is None

    # 2) Unsorted sequence model (ch_s then ch_l) hits inv_perm path (lines 218-224, 246-251)
    # Also run DDC with shared_gpu_cache=None (covers 138->140, 145) and dup inv_cache hit (269->273, 272)
    with mock.patch.object(
        datasets.SelectionChart,
        "get_ddcl_mert_pooled",
        side_effect=lambda self, **_kw: np.zeros(
            (self.n_steps, 3, 4), dtype=np.float32
        ),
        autospec=True,
    ):
        prep_ddc_noc = ensemble_prepare.prepare_ensemble_batch(
            [(m_ddc, exp_ddc)],
            [[ch_s], [ch_l]],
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
    assert prep_ddc_noc is not None
    assert (
        member_prefill.prefill_member_gpu_inputs(
            prep_ddc_noc.member_prepared[0],
            b_cnt=2,
            max_n=5,
            bucket_len=8,
            device=dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            shared_gpu_cache=None,
        )["ddc_pre_step_mert"]
        is not None
    )
    mc_it = config.SelectionModelConfig(
        model_type=constants.MODEL_TYPE_ITGPT,
        d_model=16,
        n_heads=2,
        n_audio_layers=0,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
        use_biaudio_encoder=True,
        biaudio_layers=1,
        biaudio_dim=16,
    )
    exp_it = config.SelectionExperimentConfig(
        dataset=exp_ddc_nom.dataset, model=mc_it, run=config.SelectionRunConfig()
    )
    m_it = models.build_selection_model(exp_it).eval()
    prep_it = ensemble_prepare.prepare_ensemble_batch(
        [(m_it, exp_it)],
        [[ch_s], [ch_l]],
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
    # Reverse proxies order so px_sorted != identity (forces 218-224, 246-251)
    prep_it2 = ensemble_prepare.prepare_ensemble_batch(
        [(m_it, exp_it)],
        [[ch_s], [ch_l]],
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
    assert prep_it2 is not None
    mp_it = dict(prep_it2.member_prepared[0])
    p0, p1 = mp_it["proxies"]
    p0_new = type(p0)(
        **{**p0.__dict__, "orig_idx": 0, "n_steps": 3, "aux_base": p0.aux_base[:3]}
    )
    p1_new = type(p1)(**{**p1.__dict__, "orig_idx": 1, "n_steps": 5})
    mp_it["proxies"] = [p0_new, p1_new]
    ms_it = member_prefill.prefill_member_gpu_inputs(
        mp_it,
        b_cnt=2,
        max_n=5,
        bucket_len=8,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
    )
    assert ms_it["pre_biaudio_ctx"] is not None
    # Duplicate charts with shared_gpu_cache populate then hit inv_cache (269->273, 272)
    prep_dup = ensemble_prepare.prepare_ensemble_batch(
        [(m_it, exp_it)],
        [[ch_s], [ch_s]],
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
    assert prep_dup is not None
    dup_cache: dict[str, dict[object, object]] = {}
    for _ in range(2):
        ms_d = member_prefill.prefill_member_gpu_inputs(
            prep_dup.member_prepared[0],
            b_cnt=2,
            max_n=3,
            bucket_len=4,
            device=dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            shared_gpu_cache=dup_cache,
        )
        assert ms_d["unique_inv_idx"] is not None
