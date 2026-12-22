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
    with pytest.raises(ValueError, match="stream_entry_jump_weight"):
        s2_cfg.SelectionRunConfig(stream_entry_jump_weight=-0.1)
    with pytest.raises(ValueError, match="downbeat_jump_weight"):
        s2_cfg.SelectionRunConfig(downbeat_jump_weight=-0.1)


def test_apply_stage1_grid_drop_aux_behaviors() -> None:
    l_c, d_c, hs_c, he_c, j_c = (
        _code("1000"),
        _code("0100"),
        _code("2000"),
        _code("3000"),
        _code("1001"),
    )
    aux_base = np.zeros((6, 3), dtype=np.float32)
    aux_base[:, 0] = 0.5
    aux_base[:, 1] = 0.5

    # Short sequence / drop_prob == 0 -> no-op
    t_short = np.array([l_c, d_c], dtype=np.int64)
    a_short = aux_base[:2].copy()
    sequence_batch._apply_stage1_grid_drop_aux(
        t_short, a_short, 2, 0.5, np.random.default_rng(0)
    )
    assert t_short.tolist() == [l_c, d_c]

    # No eligible interior tokens (all hold/jump)
    t_prot = np.array([l_c, hs_c, he_c, j_c, d_c], dtype=np.int64)
    a_prot = aux_base[:5].copy()
    sequence_batch._apply_stage1_grid_drop_aux(
        t_prot, a_prot, 5, 0.99, np.random.default_rng(1)
    )
    assert t_prot.tolist() == [l_c, hs_c, he_c, j_c, d_c]

    # Tiny drop_prob triggers no-drop exit
    t_nd = np.array([l_c, d_c, l_c, d_c, l_c], dtype=np.int64)
    a_nd = aux_base[:5].copy()
    sequence_batch._apply_stage1_grid_drop_aux(
        t_nd, a_nd, 5, 1e-9, np.random.default_rng(2)
    )
    assert t_nd.tolist() == [l_c, d_c, l_c, d_c, l_c]

    # Drops two adjacent interior pure taps while protecting boundaries & jump, merges dt
    # (and keeps an adjacent pair [j_c, hs_c] to exercise b - a == 1)
    t_mix = np.array([l_c, d_c, l_c, j_c, hs_c, d_c, l_c], dtype=np.int64)
    a_mix = np.zeros((7, 3), dtype=np.float32)
    a_mix[:, 0] = 0.5
    a_mix[:, 1] = 0.5
    sequence_batch._apply_stage1_grid_drop_aux(
        t_mix, a_mix, 7, 0.999999, np.random.default_rng(3)
    )
    assert t_mix[0] == l_c
    assert t_mix[1] == -100
    assert t_mix[2] == -100
    assert t_mix[3] == j_c
    assert t_mix[4] == hs_c
    assert t_mix[5] == -100
    assert t_mix[6] == l_c
    assert a_mix[0, 1] == pytest.approx(1.5)
    assert a_mix[3, 0] == pytest.approx(1.5)
    assert a_mix[4, 1] == pytest.approx(1.0)
    assert a_mix[6, 0] == pytest.approx(1.0)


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
    assert exp.run.stream_entry_jump_weight == pytest.approx(2.0)
    assert exp.run.downbeat_jump_weight == pytest.approx(1.5)
