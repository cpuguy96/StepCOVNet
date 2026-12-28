from __future__ import annotations

import math
import random

import pytest
import torch

from stepcovnet.stage1 import config, losses
from stepcovnet.stage1.trainers import intro_aug, loss_step, step_exec


def _make_batch(
    batch_size: int = 2,
    n_beats: int = 96,
    *,
    transient_dim: int = 84,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    audio = (
        torch.arange(batch_size * n_beats, dtype=torch.float32).view(
            batch_size, n_beats, 1, 1
        )
        + 1.0
    )
    transient = torch.zeros(
        (batch_size, n_beats, 4, transient_dim), dtype=torch.float32
    )
    beat_act = torch.ones((batch_size, n_beats, 4, 2), dtype=torch.float32)
    struct_bar = torch.ones((batch_size, n_beats, 14), dtype=torch.float32)
    mask = torch.ones((batch_size, n_beats), dtype=torch.float32)
    if batch_size > 1:
        mask[1, 80:] = 0.0
    slots = torch.zeros((batch_size, n_beats, 48), dtype=torch.float32)
    slots[0, 16:80, 0] = 1.0
    if batch_size > 1:
        slots[1, 20:76, 0] = 1.0
    hold_slots = torch.zeros((batch_size, n_beats, 48, 2), dtype=torch.float32)
    hold_slots[0, 16, 0, 0] = 1.0
    teacher_probs = torch.full((batch_size, n_beats, 48), 0.25, dtype=torch.float32)
    teacher_mask = mask.clone()
    subslot_offsets = torch.full((batch_size, n_beats, 48), 0.1, dtype=torch.float32)
    hold_dur_targets = torch.full((batch_size, n_beats, 48), 2, dtype=torch.int64)
    song_progress = torch.ones((batch_size, n_beats, 2), dtype=torch.float32) * 0.5
    difficulty = torch.ones((batch_size, 1), dtype=torch.float32)
    inputs = {
        "audio": audio,
        "transient": transient,
        "beat_act": beat_act,
        "struct_bar": struct_bar,
        "beat_mask": mask.bool(),
        "mask": mask.clone(),
        "song_progress": song_progress,
        "difficulty": difficulty,
        "bpm": torch.full((batch_size, 1), 150.0, dtype=torch.float32),
    }
    return (
        inputs,
        slots,
        mask,
        hold_slots,
        teacher_probs,
        teacher_mask,
        subslot_offsets,
        hold_dur_targets,
    )


def test_apply_intro_crop_aug_validation_and_noop_paths() -> None:
    inputs, slots, mask, hs, tp, tm, off, hdur = _make_batch()
    with pytest.raises(ValueError, match="intro_crop_prob"):
        intro_aug.apply_intro_crop_aug(inputs, slots, mask, prob=-0.1)
    with pytest.raises(ValueError, match="bar_align"):
        intro_aug.apply_intro_crop_aug(inputs, slots, mask, prob=0.5, bar_align=0)
    with pytest.raises(ValueError, match="min_remaining_beats"):
        intro_aug.apply_intro_crop_aug(
            inputs, slots, mask, prob=0.5, min_remaining_beats=0
        )
    with pytest.raises(ValueError, match="crop_shifts length"):
        intro_aug.apply_intro_crop_aug(inputs, slots, mask, crop_shifts=[4])

    # Eval mode / prob=0 / empty batch / zero shifts return identical references.
    out_eval = intro_aug.apply_intro_crop_aug(
        inputs, slots, mask, prob=1.0, training=False
    )
    assert out_eval[0] is inputs
    out_zero = intro_aug.apply_intro_crop_aug(inputs, slots, mask, prob=0.0)
    assert out_zero[0] is inputs
    empty_in = {"audio": torch.zeros((0, 0, 1, 1))}
    empty_s = torch.zeros((0, 0, 48))
    empty_m = torch.zeros((0, 0))
    assert (
        intro_aug.apply_intro_crop_aug(empty_in, empty_s, empty_m, prob=1.0)[0]
        is empty_in
    )
    out_zshift = intro_aug.apply_intro_crop_aug(inputs, slots, mask, crop_shifts=[0, 0])
    assert out_zshift[0] is inputs

    # Too-short chart with prob=1.0 produces zero shift (no-op).
    short_m = torch.zeros((1, 64), dtype=torch.float32)
    short_m[0, :64] = 1.0
    short_in = {"audio": torch.ones((1, 64, 1, 1))}
    short_s = torch.zeros((1, 64, 48))
    assert (
        intro_aug.apply_intro_crop_aug(
            short_in, short_s, short_m, prob=1.0, max_beats=32, min_remaining_beats=64
        )[0]
        is short_in
    )
    # Random sampling branch with prob=1.0 and enough beats crops bar-aligned shift.
    gen = torch.Generator().manual_seed(7)
    r_in, r_s, r_m, *_ = intro_aug.apply_intro_crop_aug(
        inputs,
        slots,
        mask,
        hold_slots=hs,
        teacher_probs=tp,
        teacher_mask=tm,
        subslot_offsets=off,
        hold_dur_targets=hdur,
        prob=1.0,
        max_beats=32,
        min_remaining_beats=64,
        generator=gen,
    )
    cropped_len_0 = int(r_m[0].sum().item())
    assert cropped_len_0 < 96
    assert (96 - cropped_len_0) % 4 == 0
    assert r_in["audio"].shape == inputs["audio"].shape


def test_apply_intro_crop_aug_shifts_tensors_and_recomputes_density() -> None:
    inputs, slots, mask, hs, tp, tm, off, hdur = _make_batch()
    # Row 0 shifts by 16 (valid 96 -> 80); Row 1 shifts by 0 (kept untouched).
    (
        out_in,
        out_slots,
        out_mask,
        out_hs,
        out_tp,
        out_tm,
        out_off,
        out_hdur,
    ) = intro_aug.apply_intro_crop_aug(
        inputs,
        slots,
        mask,
        hold_slots=hs,
        teacher_probs=tp,
        teacher_mask=tm,
        subslot_offsets=off,
        hold_dur_targets=hdur,
        difficulty_is_density=True,
        crop_shifts=[16, 0],
    )
    # Row 0 beat 0 now contains original beat 16 (value 17.0) and original beat-16 onset!
    assert float(out_in["audio"][0, 0, 0, 0]) == pytest.approx(17.0)
    assert float(out_in["audio"][0, 80, 0, 0]) == pytest.approx(0.0)
    assert float(out_slots[0, 0, 0]) == pytest.approx(1.0)
    assert int(out_mask[0].sum().item()) == 80
    assert bool(out_in["beat_mask"][0, 79]) is True
    assert bool(out_in["beat_mask"][0, 80]) is False
    # Song progress recomputed to 0.0 at new beat 0 and 0.0 on padded tail.
    assert float(out_in["song_progress"][0, 0, 0]) == pytest.approx(0.0)
    assert float(out_in["song_progress"][0, 79, 0]) == pytest.approx(1.0)
    assert float(out_in["song_progress"][0, 80, 0]) == pytest.approx(0.0)
    # Row 0 density recomputed: 64 notes over 80 valid beats = 0.80.
    assert float(out_in["difficulty"][0, 0]) == pytest.approx(64.0 / 80.0)
    # Row 1 untouched.
    assert float(out_in["audio"][1, 0, 0, 0]) == float(inputs["audio"][1, 0, 0, 0])
    assert out_hs is not None and float(out_hs[0, 0, 0, 0]) == pytest.approx(1.0)
    assert out_tp is not None and float(out_tp[0, 80, 0]) == pytest.approx(0.0)
    assert out_tm is not None and float(out_tm[0, 80]) == pytest.approx(0.0)
    assert out_off is not None and float(out_off[0, 80, 0]) == pytest.approx(0.0)
    assert out_hdur is not None and int(out_hdur[0, 79, 0]) == 2
    assert int(out_hdur[0, 80, 0]) == -100

    # Shift >= n_beats guard (via direct helper) fills entire row.
    all_pad = intro_aug._left_crop_tensor(torch.ones((1, 4, 2)), [8], fill_value=0)
    assert float(all_pad.abs().sum()) == 0.0


def test_compute_audible_intro_beat_weights_and_combine() -> None:
    inputs, slots, mask, *_ = _make_batch(transient_dim=84)
    # Beats 0..7 silent (rms_log=0), beats 8..15 loud (rms_log=0.6 > 0.1186), first GT at beat 16.
    inputs["transient"][0, 8:16, :, 44] = 0.6
    # Row 1: first GT at beat 20, beats 0..19 loud.
    inputs["transient"][1, :20, :, 44] = 0.5

    with pytest.raises(ValueError, match="audible_intro_neg_weight"):
        intro_aug.compute_audible_intro_beat_weights(
            inputs, slots, mask, neg_weight=1.5
        )
    with pytest.raises(ValueError, match="audible_intro_max_beats"):
        intro_aug.compute_audible_intro_beat_weights(inputs, slots, mask, max_beats=-1)
    with pytest.raises(ValueError, match="audible_intro_rel_db"):
        intro_aug.compute_audible_intro_beat_weights(inputs, slots, mask, rel_db=1.0)

    assert (
        intro_aug.compute_audible_intro_beat_weights(
            inputs, slots, mask, neg_weight=1.0
        )
        is None
    )
    assert (
        intro_aug.compute_audible_intro_beat_weights(
            inputs, slots, mask, neg_weight=0.1, max_beats=0
        )
        is None
    )

    w = intro_aug.compute_audible_intro_beat_weights(
        inputs, slots, mask, neg_weight=0.1, max_beats=16, rel_db=-18.0
    )
    assert w is not None
    # Row 0: silent 0..7 stay 1.0, loud 8..15 downweighted to 0.1, >=16 stay 1.0.
    assert torch.allclose(w[0, :8], torch.ones(8))
    assert torch.allclose(w[0, 8:16], torch.full((8,), 0.1))
    assert torch.allclose(w[0, 16:], torch.ones(80))
    # Row 1: loud 0..15 downweighted to 0.1, beats 16..19 capped by max_beats=16 stay 1.0.
    assert torch.allclose(w[1, :16], torch.full((16,), 0.1))
    assert torch.allclose(w[1, 16:], torch.ones(80))

    # 44.1 kHz spectral48 + stems48 + accomp_hpss48 (88/92 channels -> channel 44).
    for tr_dim in (88, 92):
        in_d, s_d, m_d, *_ = _make_batch(transient_dim=tr_dim)
        in_d["transient"][0, 8:16, :, 44] = 0.6
        w_d = intro_aug.compute_audible_intro_beat_weights(
            in_d, s_d, m_d, neg_weight=0.15, max_beats=16
        )
        assert w_d is not None
        assert torch.allclose(w_d[0, :8], torch.ones(8))
        assert torch.allclose(w_d[0, 8:16], torch.full((8,), 0.15))

    # 22kHz spectral48 (32/56 channels -> channel 28).
    in_22k, s22, m22, *_ = _make_batch(transient_dim=56)
    in_22k["transient"][0, :16, :, 28] = 0.4
    w22 = intro_aug.compute_audible_intro_beat_weights(
        in_22k, s22, m22, neg_weight=0.2, max_beats=16
    )
    assert w22 is not None and float(w22[0, 0]) == pytest.approx(0.2)

    # Fallback without spectral48 transient uses non-zero audio mask.
    in_no_tr = {"audio": inputs["audio"].clone()}
    in_no_tr["audio"][0, :4] = 0.0
    w_fb = intro_aug.compute_audible_intro_beat_weights(
        in_no_tr, slots, mask, neg_weight=0.25, max_beats=16
    )
    assert w_fb is not None
    assert torch.allclose(w_fb[0, :4], torch.ones(4))
    assert torch.allclose(w_fb[0, 4:16], torch.full((12,), 0.25))

    # combine_beat_loss_weights covers all 4 None/Tensor branches.
    t1 = torch.full((2, 4), 2.0)
    t2 = torch.full((2, 4), 0.5)
    assert intro_aug.combine_beat_loss_weights(None, None) is None
    assert intro_aug.combine_beat_loss_weights(t1, None) is t1
    assert intro_aug.combine_beat_loss_weights(None, t2) is t2
    assert torch.allclose(
        intro_aug.combine_beat_loss_weights(t1, t2),  # type: ignore[arg-type]
        torch.ones((2, 4)),
    )


def test_config_and_step_exec_wire_intro_augmentations() -> None:
    # Config validation
    with pytest.raises(ValueError, match="audible_intro_rel_db"):
        config.ItgptRunConfig(audible_intro_rel_db=2.0)
    with pytest.raises(ValueError, match="audible_intro_rel_db"):
        config.ItgptRunConfig(audible_intro_rel_db=math.nan)

    exp_cfg = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(training_index_path="dummy.json"),
        run=config.ItgptRunConfig(
            intro_crop_prob=1.0,
            intro_crop_max_beats=16,
            audible_intro_neg_weight=0.1,
            audible_intro_max_beats=16,
            audible_intro_rel_db=-18.0,
        ),
    )
    flags = loss_step.compute_loss_flags(exp_cfg)
    assert flags.intro_crop_prob == pytest.approx(1.0)
    assert flags.intro_crop_max_beats == 16
    assert flags.audible_intro_neg_weight == pytest.approx(0.1)

    # End-to-end compute_batch_loss: verify audible_intro_neg_weight actually reduces loss!
    inputs, slots, mask, *_ = _make_batch(batch_size=1, n_beats=96, transient_dim=84)
    inputs["transient"][0, :16, :, 44] = 0.8

    # Constant logits = +2.0 so negative beats (0..15) incur high BCE loss.
    def _const_logits(inp: dict[str, torch.Tensor], **_kw: object) -> torch.Tensor:
        bsz = int(inp["audio"].shape[0])
        return torch.full((bsz, 96, 48), 2.0, dtype=torch.float32)

    crit = losses.ItgptPlacementLoss(normalize_by_valid_beats=True)
    callables = loss_step.CompiledStepCallables(
        eval_model=torch.nn.Identity(),
        forward_logits_fn=_const_logits,
        forward_aux_fn=lambda inp, **_kw: (_const_logits(inp), None),
        forward_hold_fn=None,
        loss_from_outputs_fn=lambda logits_x, _aux, s, m, _hs, _tp=None, _tm=None, blw=None, **_kw: (
            crit(logits_x, s, m, beat_loss_weights=blw)
        ),
        rdrop_tail_fn=lambda l1, l2, loss1, loss2, m, **_kw: 0.5 * (loss1 + loss2),
        forward_and_loss_fn=None,
        self_cond_step_fn=None,
        val_criterion_fn=crit,
    )
    base_flags = loss_step.compute_loss_flags(
        config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="dummy.json"),
            run=config.ItgptRunConfig(audible_intro_neg_weight=1.0),
        )
    )
    down_flags = loss_step.compute_loss_flags(
        config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="dummy.json"),
            run=config.ItgptRunConfig(
                intro_crop_prob=0.0,
                audible_intro_neg_weight=0.0,
                audible_intro_max_beats=16,
            ),
        )
    )
    crop_flags = loss_step.compute_loss_flags(
        config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="dummy.json"),
            run=config.ItgptRunConfig(
                intro_crop_prob=1.0,
                intro_crop_max_beats=16,
                audible_intro_neg_weight=0.0,
                audible_intro_max_beats=16,
                rdrop_kl_weight=0.5,
            ),
        )
    )
    dev = torch.device("cpu")
    loss_base = step_exec.compute_batch_loss(
        inputs=inputs,
        slots=slots,
        mask=mask,
        hold_slots=None,
        teacher_probs=None,
        teacher_mask=None,
        flags=base_flags,
        callables=callables,
        buffers={"grid_w_3d_buf": crit._grid_weights_3d},
        target_device=dev,
        is_tpu=False,
        amp_dtype=None,
        self_cond_rng=random.Random(42),
        forward_and_loss_holder=[None],
        training=True,
    )
    loss_down = step_exec.compute_batch_loss(
        inputs=inputs,
        slots=slots,
        mask=mask,
        hold_slots=None,
        teacher_probs=None,
        teacher_mask=None,
        flags=down_flags,
        callables=callables,
        buffers={"grid_w_3d_buf": crit._grid_weights_3d},
        target_device=dev,
        is_tpu=False,
        amp_dtype=None,
        self_cond_rng=random.Random(42),
        forward_and_loss_holder=[None],
        training=True,
    )
    assert float(loss_down) < float(loss_base)
    # R-Drop + intro_crop_prob=1.0 path executes cleanly too.
    loss_rdrop = step_exec.compute_batch_loss(
        inputs=inputs,
        slots=slots,
        mask=mask,
        hold_slots=None,
        teacher_probs=None,
        teacher_mask=None,
        flags=crop_flags,
        callables=callables,
        buffers={"grid_w_3d_buf": crit._grid_weights_3d},
        target_device=dev,
        is_tpu=False,
        amp_dtype=None,
        self_cond_rng=random.Random(42),
        forward_and_loss_holder=[None],
        training=True,
    )
    assert math.isfinite(float(loss_rdrop))

    # Minimal inputs (no transient/beat_act/struct_bar/song_progress/beat_mask)
    # on both non-TPU and TPU paths exercises optional-key and dynamic-mark skips.
    min_inputs = {"audio": inputs["audio"].clone()}
    cropped_min, *_ = intro_aug.apply_intro_crop_aug(
        min_inputs,
        slots,
        mask,
        prob=1.0,
        max_beats=16,
        difficulty_is_density=False,
        generator=torch.Generator().manual_seed(7),
    )
    assert set(cropped_min.keys()) == {"audio"}
    with_mask_key = {
        "audio": inputs["audio"].clone(),
        "mask": mask.clone(),
    }
    cropped_mask, *_ = intro_aug.apply_intro_crop_aug(
        with_mask_key,
        slots,
        mask,
        prob=1.0,
        max_beats=16,
        difficulty_is_density=False,
        crop_shifts=[8],
    )
    assert cropped_mask["mask"].shape == mask.shape
    min_flags = loss_step.compute_loss_flags(
        config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="dummy.json"),
            run=config.ItgptRunConfig(intro_crop_prob=1.0, intro_crop_max_beats=16),
        )
    )
    for tpu_flag in (False, True):
        loss_min = step_exec.compute_batch_loss(
            inputs={"audio": inputs["audio"].clone()},
            slots=slots,
            mask=mask,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=min_flags,
            callables=callables,
            buffers={"grid_w_3d_buf": crit._grid_weights_3d},
            target_device=dev,
            is_tpu=tpu_flag,
            amp_dtype=None,
            self_cond_rng=random.Random(42),
            forward_and_loss_holder=[None],
            training=True,
        )
        assert math.isfinite(float(loss_min))
