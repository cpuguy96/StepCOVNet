import json
import pathlib

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import constants as s2_const
from stepcovnet.stage2 import losses_jump_ctx, trainers_loss_tail, trainers_step
from stepcovnet.stage2.datasets import sequence_batch


def _code(pattern: str) -> int:
    digits = np.array([int(ch) for ch in pattern], dtype=s2_const.ARROW_TO_DIGITS.dtype)
    matches = np.flatnonzero(np.all(digits == s2_const.ARROW_TO_DIGITS, axis=-1))
    assert matches.size == 1
    return int(matches[0])


def test_jump_context_bonus_and_ce_weights() -> None:
    l_c = _code("1000")
    j_c = _code("1001")
    targets = torch.tensor([[j_c, j_c, l_c, j_c, -100]], dtype=torch.long)
    # 0: downbeat jump (bp=0.02); 1: stream-entry jump (prev=1.0, next=0.25);
    # 2: non-jump downbeat; 3: interior non-downbeat jump (prev=0.25, next=0.25, bp=0.5);
    # 4: ignored
    aux = torch.tensor(
        [
            [
                [0.25, 0.25, 0.02],
                [1.00, 0.25, 0.50],
                [1.00, 0.25, 0.95],
                [0.25, 0.25, 0.50],
                [1.00, 0.25, 0.00],
            ]
        ],
        dtype=torch.float32,
    )
    bonus = losses_jump_ctx.compute_stage2_jump_context_bonus(
        targets,
        aux,
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
        use_beat_phase=True,
    )
    torch.testing.assert_close(bonus, torch.tensor([[1.5, 2.0, 0.0, 0.0, 0.0]]))

    # Repeated call hits cached LUT; use_beat_phase=False skips col 2
    bonus_no_bp = losses_jump_ctx.compute_stage2_jump_context_bonus(
        targets,
        aux[..., :2],
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
        use_beat_phase=False,
    )
    torch.testing.assert_close(bonus_no_bp, torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0]]))

    # High beat_phase >= 0.92 counts as downbeat
    aux_hi = aux.clone()
    aux_hi[0, 0, 2] = 0.95
    bonus_hi = losses_jump_ctx.compute_stage2_jump_context_bonus(
        targets,
        aux_hi,
        stream_entry_jump_weight=0.0,
        downbeat_jump_weight=1.5,
        use_beat_phase=True,
    )
    torch.testing.assert_close(bonus_hi, torch.tensor([[1.5, 0.0, 0.0, 0.0, 0.0]]))

    logits = torch.zeros((1, 5, s2_const.N_ARROW_CLASSES), dtype=torch.float32)
    lp = torch.log_softmax(logits.reshape(-1, s2_const.N_ARROW_CLASSES), dim=-1)
    ce_bonus = losses_jump_ctx.jump_context_bonus_ce_from_log_probs(
        lp,
        targets,
        aux,
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
    )
    # 4 valid tokens, total bonus = 3.5, uniform NLL = log(256)
    expected = (3.5 / 4.0) * float(np.log(s2_const.N_ARROW_CLASSES))
    assert float(ce_bonus.item()) == pytest.approx(expected, rel=1e-5)


def test_run_config_validates_p3_hooks() -> None:
    rc_def = s2_cfg.SelectionRunConfig()
    assert rc_def.stage1_grid_drop_prob == 0.0
    assert rc_def.stream_entry_jump_weight == 0.0
    assert rc_def.downbeat_jump_weight == 0.0

    with pytest.raises(ValueError, match="stage1_grid_drop_prob"):
        s2_cfg.SelectionRunConfig(stage1_grid_drop_prob=1.0)
    with pytest.raises(ValueError, match="stage1_grid_drop_prob"):
        s2_cfg.SelectionRunConfig(stage1_grid_drop_prob=float("nan"))
    with pytest.raises(ValueError, match="stream_entry_jump_weight"):
        s2_cfg.SelectionRunConfig(stream_entry_jump_weight=-0.1)
    with pytest.raises(ValueError, match="stream_entry_jump_weight"):
        s2_cfg.SelectionRunConfig(stream_entry_jump_weight=float("inf"))
    with pytest.raises(ValueError, match="downbeat_jump_weight"):
        s2_cfg.SelectionRunConfig(downbeat_jump_weight=-0.1)
    with pytest.raises(ValueError, match="downbeat_jump_weight"):
        s2_cfg.SelectionRunConfig(downbeat_jump_weight=float("nan"))


def test_select_grid_drop_kept_rel_and_refresh_aux() -> None:
    l_c, d_c, hs_c, he_c, j_c = (
        _code("1000"),
        _code("0100"),
        _code("2000"),
        _code("3000"),
        _code("1001"),
    )
    # Short / disabled -> None
    assert (
        sequence_batch._select_grid_drop_kept_rel(
            np.array([l_c, d_c], dtype=np.int64), 0, 2, 0.5, np.random.default_rng(0)
        )
        is None
    )
    # No eligible interior tokens (holds, jumps, out-of-range)
    t_prot = np.array([l_c, hs_c, 256, he_c, j_c, d_c], dtype=np.int64)
    assert (
        sequence_batch._select_grid_drop_kept_rel(
            t_prot, 0, 6, 0.99, np.random.default_rng(1)
        )
        is None
    )
    # Tiny drop_prob -> None
    t_nd = np.array([l_c, d_c, l_c, d_c, l_c], dtype=np.int64)
    assert (
        sequence_batch._select_grid_drop_kept_rel(
            t_nd, 0, 5, 1e-9, np.random.default_rng(2)
        )
        is None
    )
    # Active hold protects tap at idx 2 even though it's a pure tap
    t_mix = np.array([l_c, d_c, l_c, j_c, hs_c, d_c, l_c], dtype=np.int64)
    active_hold = np.array([False, False, True, False, False, False, False])
    kept = sequence_batch._select_grid_drop_kept_rel(
        t_mix,
        0,
        7,
        0.999999,
        np.random.default_rng(3),
        active_hold_mask=active_hold,
    )
    assert kept is not None
    # Indices 1 and 5 dropped; 0, 2 (active hold), 3 (jump), 4 (hold start), 6 kept!
    assert kept.tolist() == [0, 2, 3, 4, 6]

    # End-to-end sample_sequence_batch with ALL dynamic aux features enabled
    from stepcovnet.stage2 import datasets as s2_ds

    codes = np.array([l_c, d_c, l_c, d_c, j_c, l_c, d_c, l_c], dtype=np.int64)
    beats = np.arange(8, dtype=np.float64) * 0.5
    times = np.arange(8, dtype=np.float64) * 0.25
    chart = s2_ds.SelectionChart(
        song_key="pack/s",
        audio_path="",
        difficulty="challenge",
        meter=10,
        bpm=120.0,
        arrow_codes=codes,
        beats=beats,
        times_sec=times,
        delta_beat_prev=np.full(8, 0.5, dtype=np.float32),
        delta_beat_next=np.full(8, 0.5, dtype=np.float32),
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((8, 4), dtype=np.float32),
        density=4.0,
    )
    ds_cfg = s2_cfg.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="none",
        context_len=8,
        batch_size=1,
        mirror_augment=False,
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_difficulty_input=True,
        use_density_input=True,
        use_foot_stance_input=True,
        use_future_rhythm_lookahead=True,
    )
    batch = sequence_batch.sample_sequence_batch(
        [chart],
        ds_cfg,
        np.random.default_rng(7),
        include_step_audio=False,
        stage1_dt_jitter_sec=0.01,
        stage1_grid_drop_prob=0.999999,
    )
    valid_n = int(batch["valid_mask"][0].sum())
    # Boundaries (0, 7) + jump (4) survive; pure interior taps dropped
    assert valid_n == 3
    assert batch["targets"][0, :valid_n].tolist() == [l_c, j_c, l_c]
    # prev_tokens strictly mirrors kept targets with START_TOKEN_ID at 0
    assert batch["prev_tokens"][0, :valid_n].tolist() == [
        s2_const.START_TOKEN_ID,
        l_c,
        j_c,
    ]
    # Zeroed padding beyond valid_n
    assert not bool(batch["valid_mask"][0, valid_n:].any())
    assert int(batch["targets"][0, valid_n:].max()) == -100
    assert np.all(batch["prev_tokens"][0, valid_n:] == s2_const.BLANK_TOKEN_ID)
    # Merged dt_prev/dt_next across dropped steps matches diff of kept beats
    assert batch["aux"][0, 0, 1] == pytest.approx(2.0)
    assert batch["aux"][0, 1, 0] == pytest.approx(2.0)

    # Also cover all-False and all-True column offset branches in _refresh_dropped_aux_columns
    ds_off = s2_cfg.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="none",
        use_beat_phase=False,
        use_hold_state_input=False,
        use_panel_recency_input=False,
        use_difficulty_input=False,
        use_density_input=False,
        use_mert_accent_input=False,
        use_motif_input=False,
        use_foot_stance_input=False,
        use_sustain_to_next_input=False,
        use_future_rhythm_lookahead=False,
    )
    aux_off = np.zeros((3, ds_off.aux_dim), dtype=np.float32)
    sequence_batch._refresh_dropped_aux_columns(
        aux_off,
        np.array([l_c, j_c, l_c], dtype=np.int64),
        np.array([0.0, 2.0, 3.5], dtype=np.float64),
        np.array([0.0, 1.0, 1.75], dtype=np.float64),
        ds_off,
        bound_prev_b=0.5,
        bound_next_b=0.5,
        octave_scale=1.0,
    )
    assert aux_off[0, 1] == pytest.approx(2.0)

    ds_on = s2_cfg.SelectionDatasetConfig(
        training_index_path="",
        audio_feature_type="mert",
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_difficulty_input=True,
        use_density_input=True,
        use_mert_accent_input=True,
        use_motif_input=True,
        motif_version=3,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
        use_future_rhythm_lookahead=True,
    )
    aux_on = np.zeros((3, ds_on.aux_dim), dtype=np.float32)
    sequence_batch._refresh_dropped_aux_columns(
        aux_on,
        np.array([l_c, j_c, l_c], dtype=np.int64),
        np.array([0.0, 2.0, 3.5], dtype=np.float64),
        np.array([0.0, 1.0, 1.75], dtype=np.float64),
        ds_on,
        bound_prev_b=0.5,
        bound_next_b=0.5,
        octave_scale=1.0,
    )
    assert aux_on[1, 0] == pytest.approx(2.0)


def test_loss_tail_and_step_wire_jump_context_weights() -> None:
    j_c = _code("1001")
    l_c = _code("1000")
    targets = torch.tensor([[j_c, l_c]], dtype=torch.long)
    aux = torch.tensor([[[1.0, 0.25, 0.0], [0.25, 0.25, 0.5]]], dtype=torch.float32)
    logits = torch.zeros((1, 2, s2_const.N_ARROW_CLASSES), dtype=torch.float32)

    base_l, _ = trainers_loss_tail.compute_loss_tail(
        logits,
        targets,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.0,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.0,
    )
    w_l, _ = trainers_loss_tail.compute_loss_tail(
        logits,
        targets,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.0,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.0,
        aux_t=aux,
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
    )
    assert float(w_l.item()) > float(base_l.item())

    # Fused R-Drop path
    logits_cat = torch.cat([logits, logits], dim=0)
    targets_cat = torch.cat([targets, targets], dim=0)
    aux_cat = torch.cat([aux, aux], dim=0)
    rf_base, _ = trainers_loss_tail.compute_fused_rdrop_loss_tail(
        logits_cat,
        targets_cat,
        targets,
        None,
        0.5,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.0,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.0,
    )
    rf_w, _ = trainers_loss_tail.compute_fused_rdrop_loss_tail(
        logits_cat,
        targets_cat,
        targets,
        None,
        0.5,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.0,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.0,
        aux_t=aux_cat,
        stream_entry_jump_weight=2.0,
        downbeat_jump_weight=1.5,
    )
    assert float(rf_w.item()) > float(rf_base.item())

    # DDCL shape slicing: 1D (B,) and 2D (B, K) targets against (B, T, F) aux
    aux_ddcl = torch.tensor(
        [[[0.25, 0.25, 0.5], [1.0, 0.25, 0.0], [1.0, 0.25, 0.0]]], dtype=torch.float32
    )
    assert trainers_step._slice_aux_for_targets(
        aux_ddcl, torch.tensor([j_c]), is_ddcl=True
    ).shape == (1, 3)
    assert trainers_step._slice_aux_for_targets(
        aux_ddcl, torch.tensor([[j_c, l_c]]), is_ddcl=True
    ).shape == (1, 2, 3)

    # End-to-end trainers_step.compute_batch_losses for both rdrop=0 and rdrop>0
    class _Dummy(nn.Module):
        def forward(self, prev, aux_in, **kwargs):
            del aux_in, kwargs
            bsz, seq_len = prev.shape
            return {
                "logits": torch.zeros(
                    (bsz, seq_len, s2_const.N_ARROW_CLASSES), dtype=torch.float32
                )
            }

    prev = torch.tensor([[s2_const.START_TOKEN_ID, j_c]], dtype=torch.long)
    mc = s2_cfg.SelectionModelConfig(model_type="ddc_lstm")
    for rdw in (0.0, 0.5):
        rc = s2_cfg.SelectionRunConfig(
            rdrop_kl_weight=rdw,
            fuse_rdrop_batch=True,
            stream_entry_jump_weight=2.0,
            downbeat_jump_weight=1.5,
        )
        loss_val, _ = trainers_step.compute_batch_losses(
            _Dummy(),
            is_ddcl=False,
            is_itgpt=False,
            prev_t=prev,
            aux_t=aux,
            step_aux_t=aux,
            targets_t=targets,
            ddcl_kwargs={},
            valid_t=None,
            aud_t=None,
            teacher_probs_t=None,
            motif_cand_kwargs={},
            future_targets_t=None,
            logit_bias_t=None,
            mc_cfg=mc,
            run_cfg=rc,
            global_step=1,
            total_opt_steps=10,
            loss_tail_fn=trainers_loss_tail.compute_loss_tail,
            rdrop_tail_fn=trainers_loss_tail.compute_rdrop_tail,
            rdrop_w=rdw,
            k4_mirror=None,
            rdrop_rng=np.random.default_rng(0),
            use_beat_phase=True,
        )
        assert float(loss_val.item()) > float(np.log(s2_const.N_ARROW_CLASSES))


def test_p3_canary_config_loads_cleanly() -> None:
    cfg_path = pathlib.Path(
        "configs/stage2/k4_deltanet_muq_512d12l_hdur_p3_s1grid_streamjmp_multigenre_l4.json"
    )
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    exp = s2_cfg.SelectionExperimentConfig.from_dict(raw)
    assert exp.run.train_ss_prob == pytest.approx(0.18)
    assert exp.run.jump_phrase_ss_boost == pytest.approx(0.25)
    assert exp.run.stage1_dt_jitter_sec == pytest.approx(0.015)
    assert exp.run.stage1_grid_drop_prob == pytest.approx(0.04)
    assert exp.run.stream_entry_jump_weight == pytest.approx(0.75)
    assert exp.run.downbeat_jump_weight == pytest.approx(0.5)
