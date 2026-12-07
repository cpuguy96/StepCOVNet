from __future__ import annotations

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, hold_state, models
from stepcovnet.selection.evaluation import (
    ensemble_prepare,
    ensemble_runners,
    ensemble_step,
    sampling,
)


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    """Create a tiny synthetic chart for single-step decoding verification."""
    return datasets.SelectionChart(
        song_key="pack/ens_step_song",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_public_all_exports_only() -> None:
    """``ensemble_step.__all__`` exports public symbols only."""
    assert ensemble_step.__all__
    assert all(not s.startswith("_") for s in ensemble_step.__all__)
    for sym in ensemble_step.__all__:
        assert hasattr(ensemble_step, sym), sym


def test_step_aux_run_and_advance_state() -> None:
    """Run one complete CPU ensemble step via ``ensemble_step`` helpers."""
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )
    m1 = models.build_selection_model(exp).eval()
    m2 = models.build_selection_model(exp).eval()
    dev = torch.device("cpu")
    ch = _toy_chart(5)

    prep = ensemble_prepare.prepare_ensemble_batch(
        [(m1, exp), (m2, exp)],
        [[ch, ch]],
        [0.5, 0.5],
        blend_mode="logits",
        device=dev,
        seeds=[7],
        seed=7,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep is not None
    ensemble_runners.setup_ensemble_runners(
        prep,
        loaded_models=[(m1, exp), (m2, exp)],
        weights=[0.5, 0.5],
        blend_mode="logits",
        meta_stacker=None,
        device=dev,
        compile_step=False,
        compile_step_inductor=False,
    )

    b_cnt = prep.b_cnt
    legal_np = np.ones((b_cnt, constants.N_ARROW_CLASSES), dtype=bool)
    crossed_np = np.zeros((b_cnt, constants.N_ARROW_CLASSES), dtype=np.float32)
    holding_mat = np.zeros((b_cnt, constants.N_PANELS), dtype=np.float32)
    last_active = np.zeros((prep.real_b_cnt, constants.N_PANELS), dtype=np.float64)
    has_active = np.zeros((prep.real_b_cnt, constants.N_PANELS), dtype=bool)
    foot_states = [hold_state.FootStanceState() for _ in range(prep.real_b_cnt)]
    prev_tok_np = np.full((b_cnt, 1), constants.START_TOKEN_ID, dtype=np.int64)
    generated_lists: list[list[int]] = [[] for _ in range(prep.real_b_cnt)]
    consec_du_hists: list[list[int]] = [[0] for _ in range(prep.real_b_cnt)]

    active_mask = np.array([True])
    is_last_arr = np.array([False])
    aux_by_grp, v3_by_grp = ensemble_step.build_step_aux_and_v3_inputs(
        prep,
        0,
        active_mask=active_mask,
        is_last_arr=is_last_arr,
        generated_lists=generated_lists,
        consec_du_hists=consec_du_hists,
        holding_mat=holding_mat,
        last_active_mat=last_active,
        has_active_mat=has_active,
        foot_states=foot_states,
        legal_np=legal_np,
        crossed_full_np=crossed_np,
        need_legal_mask=True,
        need_crossed_mask=False,
    )
    weights_t = torch.tensor([0.5, 0.5], dtype=torch.float32).view(1, 2, 1)
    logits_stack = torch.empty(
        (b_cnt, 2, constants.N_ARROW_CLASSES), dtype=torch.float32
    )
    ens_t, _, _ = ensemble_step.run_ensemble_step_logits(
        prep,
        0,
        fused_runner=None,
        prev_tok_step_np=prev_tok_np,
        aux_np_by_grp=aux_by_grp,
        v3_np_by_grp=v3_by_grp,
        legal_np=legal_np,
        crossed_full_np=crossed_np,
        holding_mat=holding_mat,
        is_last_arr=is_last_arr,
        foot_states=foot_states,
        logits_stack=logits_stack,
        weights=[0.5, 0.5],
        weights_t=weights_t,
        blend_mode="logits",
        meta_stacker=None,
        meta_hidden=None,
        device=dev,
    )
    ens_np = ens_t.detach().cpu().numpy()
    assert np.isfinite(ens_np).all()

    ensemble_step.sample_step_and_advance_state(
        prep,
        0,
        ens_logits_np=ens_np,
        active_mask=active_mask,
        is_last_arr=is_last_arr,
        rngs=[np.random.default_rng(7)],
        rate_ctrls=[None],
        generated_lists=generated_lists,
        prev_tok_np=prev_tok_np,
        consec_du_hists=consec_du_hists,
        holding_mat=holding_mat,
        last_active_mat=last_active,
        has_active_mat=has_active,
        foot_states=foot_states,
        legal_np=legal_np,
        crossed_full_np=crossed_np,
        greedy=True,
        temperature=1.0,
        top_p=0.9,
        kind_preserving_top_p=True,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.07,
        hold_chain_penalty=sampling.DEFAULT_HOLD_CHAIN_PENALTY,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
    )
    assert len(generated_lists[0]) == 1

    # Verify per-row decoding overrides (note_kind_temperature + s1_hold_prior_*).
    gen_ovr = [[]]
    prev_ovr = np.full((b_cnt, 1), constants.START_TOKEN_ID, dtype=np.int64)
    hold_ovr = np.zeros((b_cnt, constants.N_PANELS), dtype=np.float32)
    la_ovr = np.zeros((prep.real_b_cnt, constants.N_PANELS), dtype=np.float64)
    ha_ovr = np.zeros((prep.real_b_cnt, constants.N_PANELS), dtype=bool)
    fs_ovr = [hold_state.FootStanceState() for _ in range(prep.real_b_cnt)]
    prep.ref_charts[0].s1_hold_start_probs = np.full((5,), 0.8, dtype=np.float32)
    ensemble_step.sample_step_and_advance_state(
        prep,
        0,
        ens_logits_np=ens_np,
        active_mask=active_mask,
        is_last_arr=is_last_arr,
        rngs=[np.random.default_rng(13)],
        rate_ctrls=[None],
        generated_lists=gen_ovr,
        prev_tok_np=prev_ovr,
        consec_du_hists=[[0]],
        holding_mat=hold_ovr,
        last_active_mat=la_ovr,
        has_active_mat=ha_ovr,
        foot_states=fs_ovr,
        legal_np=legal_np,
        crossed_full_np=crossed_np,
        greedy=False,
        temperature=1.0,
        top_p=0.95,
        kind_preserving_top_p=True,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.07,
        hold_chain_penalty=sampling.DEFAULT_HOLD_CHAIN_PENALTY,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        row_decoding=[
            {
                "greedy": False,
                "note_kind_temperature": 0.55,
                "s1_hold_prior_alpha": 1.2,
                "s1_hold_prior_center": 0.15,
            }
        ],
    )
    assert len(gen_ovr[0]) == 1
