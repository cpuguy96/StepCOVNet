from __future__ import annotations

import types
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, hold_state, models
from stepcovnet.stage2.evaluation import (
    ensemble_prepare,
)
from stepcovnet.stage2.evaluation import (
    hold_lookahead_batched as hlb,
)


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="pack/hlb",
        difficulty="Hard",
        meter=8,
        bpm=130.0,
        density=3.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_batched_vram_budget_chunking_and_mixed_horizons() -> None:
    # _resolve_max_active_beams: override + simulated CUDA error + non-empty return
    assert hlb._resolve_max_active_beams(torch.device("cpu"), override=8) == 8
    fake_cuda = types.SimpleNamespace(type="cuda", index=0)
    with (
        mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
        mock.patch(
            "torch.cuda.mem_get_info",
            side_effect=RuntimeError("no mem"),
            autospec=True,
        ),
    ):
        assert hlb._resolve_max_active_beams(fake_cuda) > 0  # type: ignore[arg-type]

    # _chunk_trig_specs_by_beam_budget splits specs exceeding budget
    spec = (
        0,
        2,
        4,
        True,
        0.0,
        np.zeros(256),
        np.ones(256, dtype=bool),
        np.array([64]),
        None,
    )
    chunks = hlb._chunk_trig_specs_by_beam_budget(
        [spec, spec, spec], max_active_beams=8
    )
    assert len(chunks) == 3
    chunks_fit = hlb._chunk_trig_specs_by_beam_budget([spec, spec], max_active_beams=32)
    assert len(chunks_fit) == 1
    assert hlb._chunk_trig_specs_by_beam_budget([], max_active_beams=8) == [[]]

    # resolve_batched_lookahead_choices with mixed horizons (chart 0: h=2, chart 1: h=1) & non-triggered row
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )
    mdl = models.build_selection_model(exp).eval()
    ch_a, ch_b = _toy_chart(5), _toy_chart(5)
    prep = ensemble_prepare.prepare_ensemble_batch(
        [(mdl, exp)],
        [[ch_a], [ch_b]],
        [1.0],
        blend_mode="logits",
        device=torch.device("cpu"),
        seeds=[1, 2],
        seed=1,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep is not None
    c0 = mdl.init_freerun_cache(2, max_cache_len=6, static_cache=False)  # type: ignore[operator]
    prep.member_prepared[0]["dyn_cache"] = c0
    ens_l = np.full((2, 256), -5.0, dtype=np.float32)
    ens_l[0, 64] = 2.0
    ens_l[0, 128] = 1.9
    ens_l[1, 64] = 2.0
    ens_l[1, 128] = 1.9
    decs = hlb.resolve_batched_lookahead_choices(
        prep,
        0,
        ens_logits_np=ens_l,
        active_mask=np.array([True, True]),
        is_last_arr=np.array([False, False]),
        generated_lists=[[], []],
        consec_du_hists=[[0], [0]],
        holding_mat=np.zeros((2, 4), dtype=np.float32),
        last_active_mat=np.zeros((2, 4), dtype=np.float64),
        has_active_mat=np.zeros((2, 4), dtype=bool),
        foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
        rate_ctrls=[None, None],
        legal_np=np.ones((2, 256), dtype=bool),
        crossed_full_np=np.zeros((2, 256), dtype=np.float32),
        meta_hidden_next=None,
        weights=[1.0],
        weights_t=torch.tensor([[[1.0]]]),
        blend_mode="logits",
        meta_stacker=None,
        device=torch.device("cpu"),
        need_crossed_mask=False,
        hold_lookahead=2,
        mbr_beam=2,
        mbr_use_marginal=True,
        hold_lookahead_margin=0.0,
        diverse_hold_states=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=1.0,
        row_decoding=[{"hold_lookahead": 2}, {"hold_lookahead": 1}],
    )
    assert set(decs.keys()) == {0, 1}

    # Margin gate suppresses lookahead (covers 708->595)
    ens_gap = np.full((2, 256), -10.0, dtype=np.float32)
    ens_gap[:, 64] = 5.0
    ens_gap[:, 128] = -5.0
    decs_empty = hlb.resolve_batched_lookahead_choices(
        prep,
        0,
        ens_logits_np=ens_gap,
        active_mask=np.array([True, True]),
        is_last_arr=np.array([False, False]),
        generated_lists=[[], []],
        consec_du_hists=[[0], [0]],
        holding_mat=np.zeros((2, 4), dtype=np.float32),
        last_active_mat=np.zeros((2, 4), dtype=np.float64),
        has_active_mat=np.zeros((2, 4), dtype=bool),
        foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
        rate_ctrls=[None, None],
        legal_np=np.ones((2, 256), dtype=bool),
        crossed_full_np=np.zeros((2, 256), dtype=np.float32),
        meta_hidden_next=None,
        weights=[1.0],
        weights_t=torch.tensor([[[1.0]]]),
        blend_mode="logits",
        meta_stacker=None,
        device=torch.device("cpu"),
        need_crossed_mask=False,
        hold_lookahead=2,
        mbr_beam=2,
        mbr_use_marginal=True,
        hold_lookahead_margin=0.1,
        diverse_hold_states=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=1.0,
    )
    assert decs_empty == {}

    # Triggered chart with varying chart lengths (chart 0 shorter than chart 1 -> hits shrink lines 263-289)
    ch_short2 = _toy_chart(2)
    ch_long2 = _toy_chart(6)
    prep_v = ensemble_prepare.prepare_ensemble_batch(
        [(mdl, exp)],
        [[ch_long2], [ch_short2]],
        [1.0],
        blend_mode="logits",
        device=torch.device("cpu"),
        seeds=[1, 2],
        seed=1,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep_v is not None
    prep_v.member_prepared[0]["dyn_cache"] = mdl.init_freerun_cache(
        2, max_cache_len=6, static_cache=False
    )  # type: ignore[operator]
    decs_v = hlb.resolve_batched_lookahead_choices(
        prep_v,
        0,
        ens_logits_np=ens_l,
        active_mask=np.array([True, True]),
        is_last_arr=np.array([False, False]),
        generated_lists=[[], []],
        consec_du_hists=[[0], [0]],
        holding_mat=np.zeros((2, 4), dtype=np.float32),
        last_active_mat=np.zeros((2, 4), dtype=np.float64),
        has_active_mat=np.zeros((2, 4), dtype=bool),
        foot_states=[hold_state.FootStanceState(), hold_state.FootStanceState()],
        rate_ctrls=[None, None],
        legal_np=np.ones((2, 256), dtype=bool),
        crossed_full_np=np.zeros((2, 256), dtype=np.float32),
        meta_hidden_next=None,
        weights=[1.0],
        weights_t=torch.tensor([[[1.0]]]),
        blend_mode="logits",
        meta_stacker=None,
        device=torch.device("cpu"),
        need_crossed_mask=False,
        hold_lookahead=3,
        mbr_beam=2,
        mbr_use_marginal=True,
        hold_lookahead_margin=0.0,
        diverse_hold_states=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=1.0,
    )
    assert set(decs_v.keys()) == {0, 1}

    # Identity survival path (473): mbr_beam=2 keeps surv_parent == [0, 1]
    class _IdentityBeamModel(torch.nn.Module):
        def forward_step(
            self,
            tok: torch.Tensor,
            _aux: torch.Tensor,
            cache: dict[str, object],
            **_kw: object,
        ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
            lg = torch.full((tok.shape[0], 1, 256), -10.0)
            for bi in range(tok.shape[0]):
                lg[bi, 0, int(tok[bi, 0].item())] = 5.0
            return {"logits": lg}, cache

    prep_id = ensemble_prepare.prepare_ensemble_batch(
        [(_IdentityBeamModel(), exp)],
        [[ch_long2]],
        [1.0],
        blend_mode="logits",
        device=torch.device("cpu"),
        seeds=[1],
        seed=1,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep_id is not None
    prep_id.member_prepared[0]["dyn_cache"] = {"c": 1}
    decs_id = hlb.resolve_batched_lookahead_choices(
        prep_id,
        0,
        ens_logits_np=ens_l[:1],
        active_mask=np.array([True]),
        is_last_arr=np.array([False]),
        generated_lists=[[]],
        consec_du_hists=[[0]],
        holding_mat=np.zeros((1, 4), dtype=np.float32),
        last_active_mat=np.zeros((1, 4), dtype=np.float64),
        has_active_mat=np.zeros((1, 4), dtype=bool),
        foot_states=[hold_state.FootStanceState()],
        rate_ctrls=[None],
        legal_np=np.ones((1, 256), dtype=bool),
        crossed_full_np=np.zeros((1, 256), dtype=np.float32),
        meta_hidden_next=None,
        weights=[1.0],
        weights_t=torch.tensor([[[1.0]]]),
        blend_mode="logits",
        meta_stacker=None,
        device=torch.device("cpu"),
        need_crossed_mask=False,
        hold_lookahead=3,
        mbr_beam=2,
        mbr_use_marginal=False,
        hold_lookahead_margin=0.0,
        diverse_hold_states=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=1.0,
    )
    assert set(decs_id.keys()) == {0}
