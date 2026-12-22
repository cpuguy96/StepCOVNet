from __future__ import annotations

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, hold_state, models
from stepcovnet.stage2.evaluation import ensemble_member
from stepcovnet.stage2.evaluation import hold_lookahead_single as hls_s


def test_single_lookahead_margin_skip_meta_and_v3_restore() -> None:
    ds = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=6,
        use_motif_input=True,
        motif_version=3,
        motif_top_k=1,
    )
    mc = config.SelectionModelConfig(
        model_type=constants.MODEL_TYPE_ITGPT,
        d_model=16,
        n_heads=2,
        n_audio_layers=0,
        n_pre_cross_layers=1,
        n_cross_layers=0,
        n_post_cross_layers=1,
        use_motif_v3_attention=True,
    )
    exp = config.SelectionExperimentConfig(
        dataset=ds, model=mc, run=config.SelectionRunConfig()
    )
    mdl = models.build_selection_model(exp).eval()
    ch = datasets.SelectionChart(
        song_key="pack/hls_s",
        difficulty="Hard",
        meter=8,
        bpm=130.0,
        density=3.0,
        times_sec=np.linspace(0.0, 1.0, 5, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, 5, dtype=np.float64),
        arrow_codes=np.ones((5,), dtype=np.int64),
        delta_beat_prev=np.full((5,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((5,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((5,), dtype=np.float32),
        hold_states=np.zeros((5, 4), dtype=np.float32),
        audio_path="",
    )
    from stepcovnet.stage2 import motif

    m_idx = motif.CausalMotifIndex(
        match_idx=np.full((5,), -1, dtype=np.int64),
        match_sim=np.zeros((5,), dtype=np.float32),
        match_beat_lag=np.zeros((5,), dtype=np.float32),
        cand_idx=np.full((5, 1), -1, dtype=np.int64),
        cand_sim=np.zeros((5, 1), dtype=np.float32),
        cand_beat_lag=np.zeros((5, 1), dtype=np.float32),
    )
    ch._motif_index_cache = (
        (
            ds.motif_min_lag_beats,
            ds.motif_min_sim,
            ds.motif_top_k,
            None,
            motif.DEFAULT_MOTIF_FALLBACK_MIN_SIM,
        ),
        m_idx,
    )
    st = ensemble_member.init_ensemble_member_state(
        mdl, exp, ch, device=torch.device("cpu"), freerun_cache_mode="auto"
    )
    # 1) Margin gate skips -> returns None (line 167)
    ens_gap = np.full(256, -10.0, dtype=np.float32)
    ens_gap[64] = 5.0
    ens_gap[128] = -5.0
    assert (
        hls_s.resolve_single_lookahead_choice(
            [st],
            0,
            ens_logits=ens_gap,
            ref_chart=ch,
            generated=[],
            holding=np.zeros(4, dtype=np.float32),
            last_active_beat=np.zeros(4, dtype=np.float64),
            has_active=np.zeros(4, dtype=bool),
            foot_state=hold_state.FootStanceState(),
            rate_ctrl=None,
            meta_hidden_next=None,
            weights=[1.0],
            blend_mode="logits",
            meta_stacker=None,
            device=torch.device("cpu"),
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
        is None
    )

    # 2) Triggered with meta_stacker + motif_v3 restores cand_*_hist cleanly (lines 284, 396, 398, 400)
    from stepcovnet.stacking import meta_stacker as ms_mod

    ms_net = ms_mod.CausalEnsembleMetaStacker(n_models=1).eval()
    ens_close = np.full(256, -5.0, dtype=np.float32)
    ens_close[64] = 2.0
    ens_close[128] = 1.9
    choice = hls_s.resolve_single_lookahead_choice(
        [st],
        0,
        ens_logits=ens_close,
        ref_chart=ch,
        generated=[],
        holding=np.zeros(4, dtype=np.float32),
        last_active_beat=np.zeros(4, dtype=np.float64),
        has_active=np.zeros(4, dtype=bool),
        foot_state=hold_state.FootStanceState(),
        rate_ctrl=None,
        meta_hidden_next=None,
        weights=[1.0],
        blend_mode="logits",
        meta_stacker=ms_net,
        device=torch.device("cpu"),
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
    )
    assert choice is not None
