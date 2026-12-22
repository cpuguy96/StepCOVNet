from __future__ import annotations

import types
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, hold_state, models
from stepcovnet.stage2.evaluation import (
    ensemble_generate,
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


def test_batched_ensemble_generate_motif_v3_matches_single_chart_parity() -> None:
    """Batched ``motif_v3_batch`` path matches single-chart scalar path bit-for-bit."""
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
            motif_min_lag_beats=0.5,
            motif_min_sim=0.0,
            use_motif_v3_prev_cont=True,
            use_motif_v3_rhythm_context=True,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
        ),
        run=config.SelectionRunConfig(),
    )
    torch.manual_seed(101)
    m1 = models.build_selection_model(exp).eval()
    m2 = models.build_selection_model(exp).eval()
    dev = torch.device("cpu")
    ch_a = _toy_chart(14)
    ch_b = _toy_chart(10)
    # Give charts valid mock audio_path? No, audio_type=NONE uses fallback motif index,
    # so attach explicit precomputed motif indices to exercise real candidate rows.
    rng = np.random.default_rng(42)
    for ch in (ch_a, ch_b):
        ns = ch.n_steps
        c_idx = np.full((ns, 4), -1, dtype=np.int64)
        for t in range(1, ns):
            c_idx[t] = rng.integers(0, t, size=4)
        c_sim = rng.uniform(0.5, 1.0, size=(ns, 4)).astype(np.float32)
        c_lag = rng.uniform(0.5, 8.0, size=(ns, 4)).astype(np.float32)
        from stepcovnet.stage2 import motif_index

        m_obj = motif_index.CausalMotifIndex(
            match_idx=c_idx[:, 0],
            match_sim=c_sim[:, 0],
            match_beat_lag=c_lag[:, 0],
            cand_idx=c_idx,
            cand_sim=c_sim,
            cand_beat_lag=c_lag,
        )
        ch.get_motif_index = mock.create_autospec(  # type: ignore[method-assign]
            ch.get_motif_index, return_value=m_obj
        )

    batched = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        [(m1, exp), (m2, exp)],
        [[ch_a, ch_a], [ch_b, ch_b]],
        [0.5, 0.5],
        device=dev,
        greedy=True,
        seeds=[7, 11],
        precision="fp32",
    )
    single_a = ensemble_generate.generate_chart_ensemble_autoregressive(
        [(m1, exp), (m2, exp)],
        [ch_a, ch_a],
        [0.5, 0.5],
        device=dev,
        greedy=True,
        seed=7,
        precision="fp32",
    )
    single_b = ensemble_generate.generate_chart_ensemble_autoregressive(
        [(m1, exp), (m2, exp)],
        [ch_b, ch_b],
        [0.5, 0.5],
        device=dev,
        greedy=True,
        seed=11,
        precision="fp32",
    )
    np.testing.assert_array_equal(batched[0], single_a)
    np.testing.assert_array_equal(batched[1], single_b)


def test_ensemble_step_nonfinite_and_collapse_diagnostics() -> None:
    """Cover ``report_nonfinite_step_diagnostics`` and ``log_collapse_diagnostics_if_needed``."""
    from stepcovnet.stage2.evaluation import fused_runner as fused_runner_mod

    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC, lstm_units=8, lstm_layers=1
        ),
        run=config.SelectionRunConfig(),
    )
    m1 = models.build_selection_model(exp).eval()
    ch = _toy_chart(60)
    prep = ensemble_prepare.prepare_ensemble_batch(
        [(m1, exp)],
        [[ch]],
        [1.0],
        blend_mode="logits",
        device=torch.device("cpu"),
        seeds=[0],
        seed=0,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep is not None
    prep.member_prepared[0]["runner"] = None
    nan_logits = np.full((1, constants.N_ARROW_CLASSES), np.nan, dtype=np.float32)
    diag_t = torch.full((1, 1, constants.N_ARROW_CLASSES), float("nan"))
    reported_m: set[int] = set()
    flagged = ensemble_step.report_nonfinite_step_diagnostics(
        prep,
        0,
        ens_logits_np=nan_logits,
        diag_logits_src=diag_t,
        crossed_full_np=np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
        fused_runner=None,
        meta_stacker=None,
        used_fused_hit=False,
        compile_step_inductor=False,
        reported_ens_nonfinite=False,
        reported_nonfinite_members=reported_m,
    )
    assert flagged is True
    assert 0 in reported_m

    # Calling again skips duplicate warning logs cleanly.
    flagged2 = ensemble_step.report_nonfinite_step_diagnostics(
        prep,
        1,
        ens_logits_np=nan_logits,
        diag_logits_src=diag_t,
        crossed_full_np=np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
        fused_runner=None,
        meta_stacker=None,
        used_fused_hit=False,
        compile_step_inductor=False,
        reported_ens_nonfinite=True,
        reported_nonfinite_members=reported_m,
    )
    assert flagged2 is True

    # Collapse diagnostics triggers when generated chart repeats identical token >= 40 times.
    prep.results[0] = np.full(60, 64, dtype=np.int64)
    with mock.patch.object(
        fused_runner_mod, "log_ensemble_collapse_diagnostic", autospec=True
    ) as spy_log:
        ensemble_step.log_collapse_diagnostics_if_needed(
            prep,
            reported_ens_nonfinite=True,
            diag_member_tops=[[]],
            diag_member_stds=[[]],
            fused=None,
        )
    assert spy_log.call_count == 1
    # Cover meta_stacker eager diag check inside report_nonfinite_step_diagnostics (lines 363-374)
    # and runner.run_step path (line 256)
    from stepcovnet.stacking import meta_stacker as ms_mod

    ms_one = ms_mod.CausalEnsembleMetaStacker(n_models=1).eval()
    ms_one._ensure_gpu_meta_buffers(torch.device("cpu"), [1.0])
    fake_fr = types.SimpleNamespace(
        logits_stack=torch.zeros((1, 1, constants.N_ARROW_CLASSES)),
        legal_buf=torch.ones((1, constants.N_ARROW_CLASSES), dtype=torch.bool),
        crossed_buf=torch.zeros((1, constants.N_ARROW_CLASSES)),
        tail_buf=torch.zeros((1, 12)),
        meta_hidden_buf=torch.zeros(
            (ms_one.seq_gru.num_layers, 1, ms_one.seq_gru.hidden_size)
        ),
    )
    assert (
        ensemble_step.report_nonfinite_step_diagnostics(
            prep,
            0,
            ens_logits_np=nan_logits,
            diag_logits_src=torch.zeros((1, 1, constants.N_ARROW_CLASSES)),
            crossed_full_np=np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
            fused_runner=fake_fr,  # type: ignore[arg-type]
            meta_stacker=ms_one,
            used_fused_hit=True,
            compile_step_inductor=False,
            reported_ens_nonfinite=False,
            reported_nonfinite_members=set(),
        )
        is True
    )
    # Diverse chart (>=50) skips collapse diagnostic (498->492)
    prep.results[0] = np.arange(60, dtype=np.int64) % constants.N_ARROW_CLASSES
    with mock.patch.object(
        fused_runner_mod, "log_ensemble_collapse_diagnostic", autospec=True
    ) as spy_log2:
        ensemble_step.log_collapse_diagnostics_if_needed(
            prep,
            reported_ens_nonfinite=False,
            diag_member_tops=[[]],
            diag_member_stds=[[]],
            fused=None,
        )
    assert spy_log2.call_count == 0
    # runner.run_step path (line 256)
    prep.member_prepared[0]["runner"] = types.SimpleNamespace(
        run_step=lambda *_a, **_kw: torch.zeros((1, constants.N_ARROW_CLASSES))
    )
    ens_r, _, _ = ensemble_step.run_ensemble_step_logits(
        prep,
        0,
        fused_runner=None,
        prev_tok_step_np=np.full((1, 1), constants.START_TOKEN_ID, dtype=np.int64),
        aux_np_by_grp=[np.zeros((1, 1, exp.dataset.aux_dim), dtype=np.float32)],
        v3_np_by_grp=[],
        legal_np=np.ones((1, constants.N_ARROW_CLASSES), dtype=bool),
        crossed_full_np=np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
        holding_mat=np.zeros((1, constants.N_PANELS), dtype=np.float32),
        is_last_arr=np.array([False]),
        foot_states=[hold_state.FootStanceState()],
        logits_stack=torch.empty((1, 1, constants.N_ARROW_CLASSES)),
        weights=[1.0],
        weights_t=torch.tensor([[[1.0]]]),
        blend_mode="logits",
        meta_stacker=None,
        meta_hidden=None,
        device=torch.device("cpu"),
    )
    assert ens_r.shape == (1, constants.N_ARROW_CLASSES)
    # Fused runner fast path (lines 221-230)
    fake_fused = types.SimpleNamespace(
        logits_stack=torch.zeros((1, 1, constants.N_ARROW_CLASSES)),
        run_step=lambda *_a, **_kw: torch.zeros((1, constants.N_ARROW_CLASSES)),
    )
    ens_f, stack_f, _ = ensemble_step.run_ensemble_step_logits(
        prep,
        0,
        fused_runner=fake_fused,  # type: ignore[arg-type]
        prev_tok_step_np=np.full((1, 1), constants.START_TOKEN_ID, dtype=np.int64),
        aux_np_by_grp=[np.zeros((1, 1, exp.dataset.aux_dim), dtype=np.float32)],
        v3_np_by_grp=[],
        legal_np=np.ones((1, constants.N_ARROW_CLASSES), dtype=bool),
        crossed_full_np=np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
        holding_mat=np.zeros((1, constants.N_PANELS), dtype=np.float32),
        is_last_arr=np.array([False]),
        foot_states=[hold_state.FootStanceState()],
        logits_stack=torch.empty((1, 1, constants.N_ARROW_CLASSES)),
        weights=[1.0],
        weights_t=torch.tensor([[[1.0]]]),
        blend_mode="logits",
        meta_stacker=None,
        meta_hidden=None,
        device=torch.device("cpu"),
    )
    assert ens_f.shape == (1, constants.N_ARROW_CLASSES)
    assert stack_f is fake_fused.logits_stack
