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
    # Single-occupied even slot 12 (offset 0.4) halves to 0.5 * 0.4 = 0.2 (not 0.1!).
    assert out_off is not None and float(out_off[0, 0, 6].item()) == pytest.approx(0.2)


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


def test_tempo_octave_4ch_hold_slots_double_and_half_exact_spans() -> None:
    """Verify 2x and 0.5x keep active_hold continuous with zero hs/active self-bleed."""
    inputs, slots, mask, _, _, _, _, _ = _make_batch(
        bpm=80.0, density=2.0, n_beats=4, max_beats=8, transient_dim=84
    )
    hold4 = torch.zeros((1, 8, 48, 4), dtype=torch.float32)
    # Beat 0: hold from slot 0 to slot 24 (active strictly on 1..23); jump at slot 36.
    hold4[0, 0, 0, 0] = 1.0
    hold4[0, 0, 24, 1] = 1.0
    hold4[0, 0, 1:24, 2] = 1.0
    hold4[0, 0, 36, 3] = 1.0
    # Beat 1: 1-slot hold from slot 12 to slot 13 (active empty on orig, 1 odd slot on 2x).
    hold4[0, 1, 12, 0] = 1.0
    hold4[0, 1, 13, 1] = 1.0

    # 2x double: [0, 24] -> [0, 48] (entire beat 0 slots 1..47 active; beat 1 slot 0 = he).
    _, _, _, dbl_hold, _, _, _, _ = tempo_octave_aug.apply_tempo_octave_aug(
        inputs,
        slots,
        mask,
        hold_slots=hold4,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_DOUBLE],
    )
    assert dbl_hold is not None
    assert float(dbl_hold[0, 0, 0, 0].item()) == 1.0
    assert float(dbl_hold[0, 1, 0, 1].item()) == 1.0
    # Zero sawtooth: ALL slots 1..47 (both even AND odd!) on beat 0 must be active.
    assert bool((dbl_hold[0, 0, 1:48, 2] == 1.0).all().item())
    assert float(dbl_hold[0, 0, 0, 2].item()) == 0.0
    assert float(dbl_hold[0, 1, 0, 2].item()) == 0.0
    # Jump at beat 0 slot 36 maps to beat 1 slot 24 (even slot only).
    assert float(dbl_hold[0, 1, 24, 3].item()) == 1.0
    # 1-slot hold [b1 s12, b1 s13] -> [b2 s24, b2 s26], with active_hold at odd slot 25!
    assert float(dbl_hold[0, 2, 24, 0].item()) == 1.0
    assert float(dbl_hold[0, 2, 25, 2].item()) == 1.0
    assert float(dbl_hold[0, 2, 26, 1].item()) == 1.0

    # 0.5x halve on the same hold4: [0, 24] -> [0, 12] (active strictly 1..11, NOT 0 or 12!).
    # Collapsed 1-slot hold [b1 s12, b1 s13] -> cleared cleanly (no hs==he degenerate hold).
    inputs_fast, _, mask_fast, _, _, _, _, _ = _make_batch(
        bpm=160.0, density=2.0, n_beats=4, max_beats=8, transient_dim=84
    )
    _, _, _, half_hold, _, _, _, _ = tempo_octave_aug.apply_tempo_octave_aug(
        inputs_fast,
        slots,
        mask_fast,
        hold_slots=hold4,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_HALF],
    )
    assert half_hold is not None
    assert float(half_hold[0, 0, 0, 0].item()) == 1.0
    assert float(half_hold[0, 0, 12, 1].item()) == 1.0
    # Strictly inside (0, 12): NO active bleed on hs=0 or he=12!
    assert float(half_hold[0, 0, 0, 2].item()) == 0.0
    assert float(half_hold[0, 0, 12, 2].item()) == 0.0
    assert bool((half_hold[0, 0, 1:12, 2] == 1.0).all().item())
    # Degenerate 1-slot hold at beat 1 slots (12, 13) -> beat 0 slot 30 is cleared.
    assert float(half_hold[0, 0, 30, 0].item()) == 0.0
    assert float(half_hold[0, 0, 30, 1].item()) == 0.0
    assert float(half_hold[0, 0, 30, 2].item()) == 0.0


def test_tempo_octave_half_subslot_offsets_and_beat_act_impulses() -> None:
    """Verify 0.5x subslot_offsets (even, odd, paired) and sharp beat_act impulses."""
    inputs, slots, mask, _, _, _, _, _ = _make_batch(
        bpm=160.0, density=2.0, n_beats=4, max_beats=8, transient_dim=84
    )
    slots.zero_()
    offsets = torch.zeros_like(slots)
    # Even-only occupied pair (2s=4, 2s+1=5): offset 0.30 -> 0.15 at slot 2.
    slots[0, 0, 4] = 1.0
    offsets[0, 0, 4] = 0.30
    # Odd-only occupied pair (2s=8, 2s+1=9): offset -0.20 -> 0.5 + 0.5*(-0.20) = 0.40 at slot 4.
    slots[0, 0, 9] = 1.0
    offsets[0, 0, 9] = -0.20
    # Both occupied pair (2s=12, 2s+1=13): avg(0.5*0.2, 0.5 + 0.5*(-0.4)) = avg(0.1, 0.3) = 0.2.
    slots[0, 0, 12] = 1.0
    slots[0, 0, 13] = 1.0
    offsets[0, 0, 12] = 0.20
    offsets[0, 0, 13] = -0.40

    beat_act = torch.zeros((1, 8, 48, 2), dtype=torch.float32)
    beat_act[0, 0, 0, 0] = 1.0
    beat_act[0, 0, 0, 1] = 0.9
    inputs["beat_act"] = beat_act

    out_in, _, _, _, _, _, out_off, _ = tempo_octave_aug.apply_tempo_octave_aug(
        inputs,
        slots,
        mask,
        subslot_offsets=offsets,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_HALF],
    )
    assert out_off is not None
    assert float(out_off[0, 0, 2].item()) == pytest.approx(0.15, abs=1e-5)
    assert float(out_off[0, 0, 4].item()) == pytest.approx(0.40, abs=1e-5)
    assert float(out_off[0, 0, 6].item()) == pytest.approx(0.20, abs=1e-5)
    # Impulse beat_act peak survives 0.5x max-pooling without 0.5x attenuation.
    assert float(out_in["beat_act"][0, 0, 0, 0].item()) == pytest.approx(1.0)
    assert float(out_in["beat_act"][0, 0, 0, 1].item()) == pytest.approx(0.9)

    # 2x double keeps beat_act impulse crisp on even slot 0 (not smeared onto slot 1).
    dbl_in, *_ = tempo_octave_aug.apply_tempo_octave_aug(
        inputs,
        slots,
        mask,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_DOUBLE],
    )
    assert float(dbl_in["beat_act"][0, 0, 0, 0].item()) == pytest.approx(1.0)
    assert float(dbl_in["beat_act"][0, 0, 1, 0].item()) == pytest.approx(0.0)


class _SyncCounter(torch.overrides.TorchFunctionMode):
    """Count tensor-to-host sync ops (.item, .tolist, .cpu, __bool__) on tensors."""

    def __init__(self, watched_tensors: tuple[torch.Tensor, ...]) -> None:
        super().__init__()
        self._watched_ids = {id(t) for t in watched_tensors}
        self.sync_calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (
            torch.Tensor.item,
            torch.Tensor.tolist,
            torch.Tensor.__bool__,
            torch.Tensor.cpu,
        ):
            self.sync_calls += 1
        return func(*args, **kwargs)


def test_tempo_octave_aug_avoids_per_sample_host_syncs() -> None:
    """No D2H syncs when no sample triggers, and zero .item() syncs on active aug."""
    inputs, slots, mask, hold_slots, tprobs, tmask, offsets, hdur = _make_batch(
        bpm=160.0, density=2.0, n_beats=8, max_beats=12, transient_dim=84
    )
    # 4-ch hold_slots triggering collapsed 1-slot hold check in _halve_hold_slots_row.
    hold4 = torch.zeros((1, 12, 48, 4), dtype=torch.float32)
    hold4[0, 1, 12, 0] = 1.0
    hold4[0, 1, 13, 1] = 1.0

    # Find a seed where u >= 0.05 so no sample is selected.
    skip_gen = torch.Generator().manual_seed(0)
    with _SyncCounter((mask, inputs["bpm"], inputs["difficulty"])) as counter:
        out_in, out_slots, *_ = tempo_octave_aug.apply_tempo_octave_aug(
            inputs,
            slots,
            mask,
            hold_slots=hold4,
            teacher_probs=tprobs,
            teacher_mask=tmask,
            subslot_offsets=offsets,
            hold_dur_targets=hdur,
            prob=0.05,
            generator=skip_gen,
        )
    assert out_in is inputs and out_slots is slots
    # Only the CPU rand(B, 2).tolist() is allowed; zero syncs on input/mask/bpm tensors.
    assert counter.sync_calls == 1

    # Active half/double with modes=None: at most 1 batched cpu/tolist per needed tensor
    # (u_vals + valid_counts + bpm_cpu + diff_cpu), zero per-sample .item() or bool().
    item_calls = 0
    orig_item = torch.Tensor.item
    orig_bool = torch.Tensor.__bool__

    def _count_item(self_t: torch.Tensor) -> int | float | bool:
        nonlocal item_calls
        item_calls += 1
        return orig_item(self_t)

    def _count_bool(self_t: torch.Tensor) -> bool:
        nonlocal item_calls
        item_calls += 1
        return orig_bool(self_t)

    from unittest import mock

    with (
        mock.patch.object(torch.Tensor, "item", _count_item),
        mock.patch.object(torch.Tensor, "__bool__", _count_bool),
    ):
        _, _, _, out_h, _, out_tm, _, _ = tempo_octave_aug.apply_tempo_octave_aug(
            inputs,
            slots,
            mask,
            hold_slots=hold4,
            teacher_probs=tprobs,
            teacher_mask=tmask,
            subslot_offsets=offsets,
            hold_dur_targets=hdur,
            prob=1.0,
            generator=torch.Generator().manual_seed(0),
        )
    assert item_calls == 0
    assert out_h is not None and float(out_h[0, 0, 30, 0].item()) == 0.0
    assert out_tm is not None and int(out_tm[0].sum().item()) == 4


def test_tempo_octave_edge_branches() -> None:
    """Cover remaining validation, empty, 2-ch hold, struct_bar, BPM, and mask branches."""
    import pytest

    inputs, slots, mask, _, _, _, _, _ = _make_batch(
        bpm=120.0, density=2.0, n_beats=4, max_beats=8, transient_dim=84
    )
    # Invalid prob (421), modes length mismatch (455), invalid mode value (461).
    with pytest.raises(ValueError, match="tempo_octave_aug_prob"):
        tempo_octave_aug.apply_tempo_octave_aug(inputs, slots, mask, prob=1.5)
    with pytest.raises(ValueError, match="modes length"):
        tempo_octave_aug.apply_tempo_octave_aug(
            inputs, slots, mask, prob=1.0, modes=[0, 1]
        )
    with pytest.raises(ValueError, match="Invalid octave mode"):
        tempo_octave_aug.apply_tempo_octave_aug(
            inputs, slots, mask, prob=1.0, modes=[99]
        )

    # Empty batch / max_t < 2 (438) & all-identity modes (464).
    empty_in = {"audio": torch.zeros((0, 4, 24, 8), dtype=torch.float32)}
    assert (
        tempo_octave_aug.apply_tempo_octave_aug(
            empty_in,
            torch.zeros((0, 4, 48)),
            torch.zeros((0, 4)),
            prob=1.0,
        )[0]
        is empty_in
    )
    assert (
        tempo_octave_aug.apply_tempo_octave_aug(
            inputs, slots, mask, prob=1.0, modes=[0]
        )[0]
        is inputs
    )

    # Random sampling returning no candidates (485) & all-identity due to ineligible BPM (538).
    g_no = torch.Generator().manual_seed(0)
    assert (
        tempo_octave_aug.apply_tempo_octave_aug(
            inputs, slots, mask, prob=1e-9, generator=g_no
        )[0]
        is inputs
    )
    ineligible_in = {**inputs, "bpm": torch.tensor([[122.0]], dtype=torch.float32)}
    assert (
        tempo_octave_aug.apply_tempo_octave_aug(
            ineligible_in,
            slots,
            mask,
            prob=1.0,
            half_min_bpm=200.0,
            double_max_bpm=50.0,
        )[0]
        is ineligible_in
    )

    # Per-beat BPM tensor (508-509, 520, 300-314), 2-channel hold_slots (183-190),
    # struct_bar (594-603, 661-664), beat_mask & mask keys (695-702),
    # integer audio row (54), and BPM=0 per-beat fallback (289).
    per_beat_in = {
        "audio": torch.ones((1, 8, 24, 8), dtype=torch.int32),
        "bpm": torch.full((1, 8), 122.0, dtype=torch.float32),
        "difficulty": torch.tensor([[1.0]], dtype=torch.float32),
        "struct_bar": torch.ones((1, 8, 4), dtype=torch.float32),
        "beat_mask": mask.clone(),
        "mask": mask.clone(),
    }
    hold2 = torch.zeros((1, 8, 48, 2), dtype=torch.float32)
    hold2[0, 0, 0, 0] = 1.0
    hold2[0, 0, 1, 1] = 1.0
    tempo_octave_aug.apply_tempo_octave_aug(
        per_beat_in,
        slots,
        mask,
        hold_slots=hold2,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_HALF],
    )
    tempo_octave_aug.apply_tempo_octave_aug(
        per_beat_in,
        slots,
        mask,
        hold_slots=hold2,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_DOUBLE],
    )
    # Random selection with per-beat BPM, including all-zero BPM fallback (289) and missing bpm (522).
    tempo_octave_aug.apply_tempo_octave_aug(
        {**per_beat_in, "bpm": torch.zeros((1, 8), dtype=torch.float32)},
        slots,
        mask,
        prob=1.0,
    )
    no_bpm_in = {k: v for k, v in inputs.items() if k != "bpm"}
    tempo_octave_aug.apply_tempo_octave_aug(no_bpm_in, slots, mask, prob=1.0)
    # Half/double with n_valid=1 (572, 639 with max_t=1? n_valid=0 skips both!).
    zero_mask = torch.zeros_like(mask)
    tempo_octave_aug.apply_tempo_octave_aug(
        inputs, slots, zero_mask, prob=1.0, modes=[tempo_octave_aug.OCTAVE_MODE_HALF]
    )
    tempo_octave_aug.apply_tempo_octave_aug(
        inputs, slots, zero_mask, prob=1.0, modes=[tempo_octave_aug.OCTAVE_MODE_DOUBLE]
    )
    # Random tie choosing DOUBLE when both half and double are eligible (347).
    tempo_octave_aug.apply_tempo_octave_aug(
        {**inputs, "bpm": torch.tensor([[122.0]], dtype=torch.float32)},
        slots,
        mask,
        prob=1.0,
        half_min_bpm=100.0,
        double_max_bpm=150.0,
        generator=torch.Generator().manual_seed(1),
    )
    # Impulse indices out-of-bounds skipped (58->60, 106->109) + 0-beat internal helpers (46, 86, 121, 140, 158, 234, 259, 274).
    tr_bad = torch.ones((1, 8, 24, 1), dtype=torch.float32)
    tempo_octave_aug.apply_tempo_octave_aug(
        {**inputs, "transient": tr_bad},
        slots,
        mask,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_HALF],
    )
    tempo_octave_aug.apply_tempo_octave_aug(
        {**inputs, "transient": tr_bad},
        slots,
        mask,
        prob=1.0,
        modes=[tempo_octave_aug.OCTAVE_MODE_DOUBLE],
    )
    # Direct boundary check for zero-beat rows via single-valid-beat half mode (n_half=0).
    one_mask = torch.zeros_like(mask)
    one_mask[0, 0] = 1.0
    assert (
        tempo_octave_aug.apply_tempo_octave_aug(
            inputs, slots, one_mask, prob=1.0, modes=[tempo_octave_aug.OCTAVE_MODE_HALF]
        )[0]["audio"].shape
        == inputs["audio"].shape
    )
    # Scalar 0-D bpm (281-282, 297).
    tempo_octave_aug.apply_tempo_octave_aug(
        {**per_beat_in, "bpm": torch.tensor([120.0], dtype=torch.float32)},
        slots,
        mask,
        prob=1.0,
    )
    # Double mode with teacher_probs, teacher_mask, subslot_offsets, hold_dur_targets,
    # difficulty_is_density=False, and batch with mixed identity + half (567, 669..693).
    tprobs = torch.full((2, 8, 48), 0.1, dtype=torch.float32)
    tmask = torch.ones((2, 8), dtype=torch.float32)
    offsets = torch.full((2, 8, 48), 0.1, dtype=torch.float32)
    hdur = torch.zeros((2, 8, 48), dtype=torch.long)
    in2 = {
        "audio": torch.ones((2, 8, 24, 8), dtype=torch.float32),
        "difficulty": torch.tensor([[1.0], [1.0]], dtype=torch.float32),
    }
    tempo_octave_aug.apply_tempo_octave_aug(
        in2,
        torch.zeros((2, 8, 48), dtype=torch.float32),
        torch.ones((2, 8), dtype=torch.float32),
        teacher_probs=tprobs,
        teacher_mask=tmask,
        subslot_offsets=offsets,
        hold_dur_targets=hdur,
        prob=1.0,
        difficulty_is_density=False,
        modes=[
            tempo_octave_aug.OCTAVE_MODE_IDENTITY,
            tempo_octave_aug.OCTAVE_MODE_DOUBLE,
        ],
    )
    # Random sampling with low probability where one row is skipped (332).
    tempo_octave_aug.apply_tempo_octave_aug(
        in2,
        torch.zeros((2, 8, 48), dtype=torch.float32),
        torch.ones((2, 8), dtype=torch.float32),
        prob=0.5,
        generator=torch.Generator().manual_seed(2),
    )
    # Cover out-of-bounds impulse_indices (56->58, 102->105), 1-ch hold_slots (151->181),
    # 1-beat double hold_slots (202->204), 0-valid-beat _scale_bpm_row (283->294, 290->294),
    # and half mode with no hold_slots / no bpm / difficulty_is_density=False (597->601, 601->605).
    from unittest import mock

    from stepcovnet.slot48 import stems48

    with mock.patch.object(
        stems48,
        "impulse_channels_for_transient_dim",
        return_value=(999,),
        autospec=True,
    ):
        tr_4d = torch.ones((1, 8, 24, 2), dtype=torch.float32)
        tempo_octave_aug.apply_tempo_octave_aug(
            {**in2, "audio": in2["audio"][:1], "transient": tr_4d},
            torch.zeros((1, 8, 48), dtype=torch.float32),
            torch.ones((1, 8), dtype=torch.float32),
            hold_slots=torch.zeros((1, 8, 48, 1), dtype=torch.float32),
            prob=1.0,
            modes=[tempo_octave_aug.OCTAVE_MODE_HALF],
            difficulty_is_density=False,
        )
        tempo_octave_aug.apply_tempo_octave_aug(
            {**in2, "audio": in2["audio"][:1], "transient": tr_4d},
            torch.zeros((1, 8, 48), dtype=torch.float32),
            torch.ones((1, 8), dtype=torch.float32),
            prob=1.0,
            modes=[tempo_octave_aug.OCTAVE_MODE_DOUBLE],
            difficulty_is_density=False,
        )
    # Random sampling with 1-D bpm tensor and 0.5x/2x tie logic + positive per-beat BPM median (270).
    tempo_octave_aug.apply_tempo_octave_aug(
        {
            "audio": torch.ones((2, 8, 24, 8), dtype=torch.float32),
            "bpm": torch.tensor([120.0, 120.0], dtype=torch.float32),
        },
        torch.zeros((2, 8, 48), dtype=torch.float32),
        torch.ones((2, 8), dtype=torch.float32),
        prob=0.5,
        half_min_bpm=100.0,
        double_max_bpm=150.0,
        generator=torch.Generator().manual_seed(0),
    )
    tempo_octave_aug.apply_tempo_octave_aug(
        {
            "audio": torch.ones((2, 8, 24, 8), dtype=torch.float32),
            "bpm": torch.full((2, 8), 122.0, dtype=torch.float32),
        },
        torch.zeros((2, 8, 48), dtype=torch.float32),
        torch.ones((2, 8), dtype=torch.float32),
        prob=1.0,
        half_min_bpm=100.0,
        double_max_bpm=150.0,
        generator=torch.Generator().manual_seed(0),
    )
