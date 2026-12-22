from __future__ import annotations

import numpy as np

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import ensemble_features


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    """Create a tiny synthetic chart for CPU feature deduplication tests."""
    return datasets.SelectionChart(
        song_key="pack/ens_feat_song",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_public_all_exports_only() -> None:
    """``ensemble_features.__all__`` exports public symbols only."""
    assert ensemble_features.__all__
    assert all(not s.startswith("_") for s in ensemble_features.__all__)
    for sym in ensemble_features.__all__:
        assert hasattr(ensemble_features, sym), sym


def test_build_member_prepared_and_feature_grouping() -> None:
    """Verify identical ensemble member configs deduplicate into one aux group."""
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
    ch = _toy_chart(4)

    prepared, aux_cache, all_fast = ensemble_features.build_member_prepared(
        [(m1, exp), (m2, exp)],
        [[ch, ch]],
        real_nonempty=[0],
        nonempty_orig=[0],
        real_n_total=1,
        shortest_orig=0,
        cache_mode="auto",
    )
    assert all_fast
    assert len(prepared) == 2

    aux_groups, v3_groups, member_aux_gidx, member_v3_gidx, _, _ = (
        ensemble_features.build_member_feature_groups(prepared, aux_cache)
    )
    assert len(aux_groups) == 1
    assert len(v3_groups) == 0
    assert member_aux_gidx == [0, 0]
    assert member_v3_gidx == [None, None]


def test_build_member_prepared_skip_dynamic_step_parity_and_shared_norms() -> None:
    """Free-run ``build_member_prepared`` shares song frame norms and matches step tensors bit-exact."""
    from unittest import mock

    import torch

    from stepcovnet.stage2 import hold_state, motif_audio
    from stepcovnet.stage2.datasets import aux_features
    from stepcovnet.stage2.evaluation import ensemble_prepare, ensemble_step

    rng = np.random.default_rng(77)
    song_aud = rng.standard_normal((1200, 16)).astype(np.float16)

    def _mk_chart(n_steps: int, offset_t: float) -> datasets.SelectionChart:
        times = np.linspace(offset_t, offset_t + 3.0, n_steps, dtype=np.float64)
        beats = times * 2.0
        return datasets.SelectionChart(
            song_key="pack/shared_song",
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
            audio_path="shared.ogg",
            _song_audio_loader=lambda: song_aud,
        )

    ch_a = _mk_chart(12, 0.5)
    ch_b = _mk_chart(10, 1.0)
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=8,
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            motif_version=2,
            motif_top_k=4,
            motif_min_lag_beats=0.5,
            motif_min_sim=0.0,
            use_foot_stance_input=True,
            use_sustain_to_next_input=True,
            use_future_rhythm_lookahead=True,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )
    m1 = models.build_selection_model(exp).eval()
    orig_norms_fn = motif_audio.compute_song_frame_norms
    with mock.patch.object(
        motif_audio,
        "compute_song_frame_norms",
        side_effect=orig_norms_fn,
        autospec=True,
    ) as norm_spy:
        prep = ensemble_prepare.prepare_ensemble_batch(
            [(m1, exp)],
            [[ch_a], [ch_b]],
            [1.0],
            blend_mode="logits",
            device=torch.device("cpu"),
            seeds=[7, 11],
            seed=7,
            precision="fp32",
            cache_mode="auto",
            meta_stacker=None,
            compile_step=False,
            compile_step_inductor=False,
        )
    assert prep is not None
    # Two charts sharing one song audio array trigger compute_song_frame_norms at most once.
    assert norm_spy.call_count <= 1

    # Compare step-loop aux_step_np tensors against full build_aux_features(skip_dynamic_cols=False).
    ch_a_ref = _mk_chart(12, 0.5)
    ch_b_ref = _mk_chart(10, 1.0)
    full_a = aux_features.build_aux_features(
        ch_a_ref, exp.dataset, skip_dynamic_cols=False
    )
    full_b = aux_features.build_aux_features(
        ch_b_ref, exp.dataset, skip_dynamic_cols=False
    )
    prep_full = ensemble_prepare.prepare_ensemble_batch(
        [(m1, exp)],
        [[ch_a_ref], [ch_b_ref]],
        [1.0],
        blend_mode="logits",
        device=torch.device("cpu"),
        seeds=[7, 11],
        seed=7,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep_full is not None
    prep_full.aux_groups[0]["aux_bases_b"] = [full_a, full_b]

    for p_cur in (prep, prep_full):
        p_cur.generated_codes_pad.fill(-1)
    gen_lists = [
        [1, 4, 16, 64, 1, 0, 4, 16, 64, 1, 4, 16][:12],
        [1, 4, 16, 64, 1, 4, 16, 64, 1, 4],
    ]
    holding = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    la = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    ha = np.array(
        [[True, False, False, False], [False, True, False, False]], dtype=bool
    )
    fs = [hold_state.FootStanceState(), hold_state.FootStanceState()]
    legal = np.ones((2, constants.N_ARROW_CLASSES), dtype=bool)
    crossed = np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32)
    for t in range(10):
        aux_skip, _ = ensemble_step.build_step_aux_and_v3_inputs(
            prep,
            t,
            active_mask=np.array([True, True]),
            is_last_arr=np.array([False, False]),
            generated_lists=[g[:t] for g in gen_lists],
            consec_du_hists=[[0] * (t + 1), [0] * (t + 1)],
            holding_mat=holding,
            last_active_mat=la,
            has_active_mat=ha,
            foot_states=fs,
            legal_np=legal,
            crossed_full_np=crossed,
            need_legal_mask=False,
            need_crossed_mask=False,
        )
        aux_ref, _ = ensemble_step.build_step_aux_and_v3_inputs(
            prep_full,
            t,
            active_mask=np.array([True, True]),
            is_last_arr=np.array([False, False]),
            generated_lists=[g[:t] for g in gen_lists],
            consec_du_hists=[[0] * (t + 1), [0] * (t + 1)],
            holding_mat=holding,
            last_active_mat=la,
            has_active_mat=ha,
            foot_states=fs,
            legal_np=legal,
            crossed_full_np=crossed,
            need_legal_mask=False,
            need_crossed_mask=False,
        )
        np.testing.assert_array_equal(aux_skip[0], aux_ref[0])


def test_ensemble_features_aux_spec_key_and_raw_step_audio() -> None:
    """Cover ``aux_spec_key`` with audio and raw non-pooled ``gather_step_audio_windows``."""
    rng = np.random.default_rng(1)
    song_aud = rng.standard_normal((200, 8)).astype(np.float32)
    ch = datasets.SelectionChart(
        song_key="pack/raw_aud",
        difficulty="Challenge",
        meter=10,
        bpm=120.0,
        density=4.0,
        times_sec=np.linspace(0.1, 0.5, 4, dtype=np.float64),
        beats=np.linspace(0.2, 1.0, 4, dtype=np.float64),
        arrow_codes=np.ones((4,), dtype=np.int64),
        delta_beat_prev=np.full((4,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((4,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((4,), dtype=np.float32),
        hold_states=np.zeros((4, 4), dtype=np.float32),
        audio_path="a.ogg",
        _song_audio_loader=lambda: song_aud,
    )
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=0,
            cnn_hidden=8,
            mert_dim=8,
            use_rvq=False,
        ),
        run=config.SelectionRunConfig(),
    )
    key = ensemble_features.aux_spec_key(exp.dataset, ch)
    assert key[2] != 0
    mdl = models.build_selection_model(exp).eval()
    prepared, _, _ = ensemble_features.build_member_prepared(
        [(mdl, exp)],
        [[ch]],
        real_nonempty=[0],
        nonempty_orig=[0],
        real_n_total=1,
        shortest_orig=0,
        cache_mode="auto",
    )
    assert len(prepared) == 1
    # cache_mode="off" sets all_use_fast_step=False (line 245)
    _, _, all_fast_off = ensemble_features.build_member_prepared(
        [(mdl, exp)],
        [[ch]],
        real_nonempty=[0],
        nonempty_orig=[0],
        real_n_total=1,
        shortest_orig=0,
        cache_mode="off",
    )
    assert all_fast_off is False
    # Different song_arr across charts covers 158->157
    other_aud = rng.standard_normal((200, 8)).astype(np.float32)
    ch_other = datasets.SelectionChart(
        song_key="pack/other_aud",
        difficulty="Challenge",
        meter=10,
        bpm=120.0,
        density=4.0,
        times_sec=np.linspace(0.1, 0.5, 4, dtype=np.float64),
        beats=np.linspace(0.2, 1.0, 4, dtype=np.float64),
        arrow_codes=np.ones((4,), dtype=np.int64),
        delta_beat_prev=np.full((4,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((4,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((4,), dtype=np.float32),
        hold_states=np.zeros((4, 4), dtype=np.float32),
        audio_path="b.ogg",
        _song_audio_loader=lambda: other_aud,
    )
    ds_acc = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=2,
        context_len=6,
        use_mert_accent_input=True,
    )
    exp_acc = config.SelectionExperimentConfig(
        dataset=ds_acc, model=exp.model, run=exp.run
    )
    m_acc = models.build_selection_model(exp_acc).eval()
    prep_acc, _, _ = ensemble_features.build_member_prepared(
        [(m_acc, exp_acc)],
        [[ch], [ch_other]],
        real_nonempty=[0, 1],
        nonempty_orig=[0, 1],
        real_n_total=2,
        shortest_orig=0,
        cache_mode="auto",
    )
    assert len(prep_acc) == 1
