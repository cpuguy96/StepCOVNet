from __future__ import annotations

import pytest
import torch

from stepcovnet.slot48 import stems48
from stepcovnet.stage1 import config, constants
from stepcovnet.stage1.trainers import tempo_octave_aug


def _make_batch(
    *,
    bpm: float = 160.0,
    density: float = 2.0,
    n_beats: int = 8,
    max_beats: int = 12,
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
    audio = torch.zeros((1, max_beats, 48, 8), dtype=torch.float32)
    for b in range(n_beats):
        audio[0, b] = float(b + 1)
    transient = torch.zeros((1, max_beats, 48, transient_dim), dtype=torch.float32)
    imp_ch = stems48.impulse_channels_for_transient_dim(transient_dim)[0]
    # Place a sharp impulse on beat 0 slot 12 (16th) and sustained energy on ch 0.
    transient[0, :n_beats, :, 0] = 2.0
    transient[0, 0, 12, imp_ch] = 9.0

    slots = torch.zeros((1, max_beats, 48), dtype=torch.float32)
    # 16th-note stream {0, 12, 24, 36} on every valid beat.
    slots[0, :n_beats, list(constants.INDICES_16TH)] = 1.0

    mask = torch.zeros((1, max_beats), dtype=torch.float32)
    mask[0, :n_beats] = 1.0

    hold_slots = torch.zeros((1, max_beats, 48, 2), dtype=torch.float32)
    hold_slots[0, 1, 12, 0] = 1.0

    teacher_probs = torch.full((1, max_beats, 48), 0.0, dtype=torch.float32)
    teacher_probs[0, 0, 12] = 0.8
    teacher_probs[0, 0, 13] = 0.5
    teacher_mask = mask.clone()

    subslot_offsets = torch.zeros((1, max_beats, 48), dtype=torch.float32)
    subslot_offsets[0, 0, 12] = 0.4

    hold_dur = torch.full((1, max_beats, 48), -100, dtype=torch.long)
    hold_dur[0, 1, 12] = 3

    inputs = {
        "audio": audio,
        "transient": transient,
        "bpm": torch.tensor([[bpm]], dtype=torch.float32),
        "difficulty": torch.tensor([[density]], dtype=torch.float32),
        "song_progress": torch.linspace(0.0, 1.0, max_beats)
        .view(1, max_beats, 1)
        .repeat(1, 1, 2),
        "beat_mask": mask.clone(),
    }
    return (
        inputs,
        slots,
        mask,
        hold_slots,
        teacher_probs,
        teacher_mask,
        subslot_offsets,
        hold_dur,
    )


def test_tempo_octave_half_maps_16ths_to_32nds_and_preserves_impulses() -> None:
    (
        inputs,
        slots,
        mask,
        hold_slots,
        tprobs,
        tmask,
        offsets,
        hdur,
    ) = _make_batch(bpm=160.0, density=2.0, n_beats=8, max_beats=12, transient_dim=84)

    (
        out_in,
        out_slots,
        out_mask,
        out_hold,
        out_tprobs,
        out_tmask,
        out_off,
        out_hdur,
    ) = tempo_octave_aug.apply_tempo_octave_aug(
        inputs,
        slots,
        mask,
        hold_slots=hold_slots,
        teacher_probs=tprobs,
        teacher_mask=tmask,
        subslot_offsets=offsets,
        hold_dur_targets=hdur,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_HALF],
    )

    assert out_in["audio"].shape == inputs["audio"].shape
    assert float(out_in["bpm"][0, 0].item()) == pytest.approx(80.0)
    assert float(out_in["difficulty"][0, 0].item()) == pytest.approx(4.0)
    assert int(out_mask[0].sum().item()) == 4
    assert torch.equal(out_in["beat_mask"], out_mask)
    assert out_tmask is not None and int(out_tmask[0].sum().item()) == 4

    # 16th-note stream {0,12,24,36} on 2 adjacent beats becomes 32nd-note stream!
    expected_32nd_stream = sorted(
        set(constants.INDICES_16TH) | set(constants.INDICES_32ND)
    )
    active_b0 = torch.nonzero(out_slots[0, 0] > 0.5, as_tuple=False).view(-1).tolist()
    assert active_b0 == expected_32nd_stream
    # Hold on old beat 1 slot 12 maps to new beat 0 slot 30 (a 32nd slot!).
    assert out_hold is not None and float(out_hold[0, 0, 30, 0].item()) == 1.0
    # Noisy-OR teacher probability at slot 6: 1 - (1 - 0.8)*(1 - 0.5) = 0.90.
    assert out_tprobs is not None and float(
        out_tprobs[0, 0, 6].item()
    ) == pytest.approx(0.90, abs=1e-5)
    # Impulse peak on beat 0 slot 12 survives max-pooling at beat 0 slot 6.
    imp_ch = stems48.impulse_channels_for_transient_dim(84)[0]
    assert float(out_in["transient"][0, 0, 6, imp_ch].item()) == pytest.approx(9.0)
    # Hold-duration buckets are ignored (-100) on octave-shifted charts.
    assert out_hdur is not None and bool((out_hdur == -100).all().item())
    assert out_off is not None and float(out_off[0, 0, 6].item()) == pytest.approx(0.1)


def test_tempo_octave_double_is_exact_inverse_of_half_on_even_slots() -> None:
    (
        inputs,
        slots,
        mask,
        hold_slots,
        tprobs,
        tmask,
        offsets,
        hdur,
    ) = _make_batch(bpm=160.0, density=2.0, n_beats=6, max_beats=12, transient_dim=48)

    # First halve 160 -> 80 BPM (6 -> 3 beats, 16ths -> 32nds).
    half_out = tempo_octave_aug.apply_tempo_octave_aug(
        inputs,
        slots,
        mask,
        hold_slots=hold_slots,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_HALF],
    )
    # Then double 80 -> 160 BPM (3 -> 6 beats, 32nds -> 16ths).
    rt_in, rt_slots, rt_mask, rt_hold, _, _, _, _ = (
        tempo_octave_aug.apply_tempo_octave_aug(
            half_out[0],
            half_out[1],
            half_out[2],
            hold_slots=half_out[3],
            prob=1.0,
            modes=[tempo_octave_aug.OCTAVE_MODE_DOUBLE],
        )
    )
    assert float(rt_in["bpm"][0, 0].item()) == pytest.approx(160.0)
    assert float(rt_in["difficulty"][0, 0].item()) == pytest.approx(2.0)
    assert torch.equal(rt_mask, mask)
    assert torch.equal(rt_slots, slots)
    assert rt_hold is not None and torch.equal(rt_hold, hold_slots)
    # Impulse peak on beat 0 slot 12 returns cleanly to beat 0 slot 12.
    imp_ch = stems48.impulse_channels_for_transient_dim(48)[0]
    assert float(rt_in["transient"][0, 0, 12, imp_ch].item()) == pytest.approx(9.0)


def test_tempo_octave_prob_and_bpm_gating_and_config_validation() -> None:
    inputs, slots, mask, *_ = _make_batch(
        bpm=180.0, density=4.0, n_beats=8, max_beats=8
    )
    # 2 * density = 8.0 > MAX_DENSITY (6.0), so 0.5x must be skipped automatically.
    gen = torch.Generator().manual_seed(0)
    out_in, out_slots, *_ = tempo_octave_aug.apply_tempo_octave_aug(
        inputs,
        slots,
        mask,
        prob=1.0,
        difficulty_is_density=True,
        generator=gen,
    )
    assert float(out_in["bpm"][0, 0].item()) == pytest.approx(180.0)
    assert torch.equal(out_slots, slots)

    # Low BPM (80 BPM) doubles automatically when prob=1.0.
    slow_in, slow_slots, slow_mask, *_ = _make_batch(
        bpm=80.0, density=2.0, n_beats=4, max_beats=10
    )
    dbl_in, _, dbl_mask, *_ = tempo_octave_aug.apply_tempo_octave_aug(
        slow_in,
        slow_slots,
        slow_mask,
        prob=1.0,
        generator=torch.Generator().manual_seed(1),
    )
    assert float(dbl_in["bpm"][0, 0].item()) == pytest.approx(160.0)
    assert int(dbl_mask[0].sum().item()) == 8

    # Eval mode leaves tensors untouched.
    eval_in, eval_slots, *_ = tempo_octave_aug.apply_tempo_octave_aug(
        slow_in, slow_slots, slow_mask, prob=1.0, training=False
    )
    assert eval_in is slow_in and eval_slots is slow_slots

    # Config validation checks.
    cfg = config.ItgptModelConfig(
        tempo_octave_aug_prob=0.35,
        tempo_octave_half_min_bpm=120.0,
        tempo_octave_double_max_bpm=125.0,
    )
    assert cfg.tempo_octave_aug_prob == 0.35
    with pytest.raises(ValueError, match="tempo_octave_aug_prob"):
        config.ItgptModelConfig(tempo_octave_aug_prob=1.5)
