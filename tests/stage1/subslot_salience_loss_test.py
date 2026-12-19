from __future__ import annotations

import json
import pathlib
import random
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import (
    config,
    constants,
    datasets,
    evaluation,
    loss_weights,
    losses,
    timing_losses,
    trainers,
)
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import loss_step, model_builder, step_exec


def _make_synthetic_chart(
    *,
    song_key: str,
    n_beats: int = 16,
    meter: int = 8,
    step_slots: list[tuple[int, int]] | None = None,
) -> ddcl_datasets.DdclChart:
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    if step_slots is not None:
        for beat_idx, slot_idx in step_slots:
            slots[beat_idx, slot_idx] = 1.0
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="medium",
        meter=meter,
        beat_audio=np.full(
            (
                n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            ),
            0.25,
            dtype=np.float32,
        ),
        stream=np.full((n_beats, ddcl_constants.STREAM_DIM), 130.0, dtype=np.float32),
        slots=slots,
        memlen=0,
    )


def test_timing_local_ce_monotonic_shift_gradients_and_dense_mask() -> None:
    targets = torch.zeros((1, 3, constants.N_SLOTS), dtype=torch.float32)
    # Isolated positive at beat 1, slot 12 (flat index 60).
    targets[0, 1, 12] = 1.0
    mask = torch.ones((1, 3), dtype=torch.float32)

    # Monotonic loss increase as smooth impulse shifts 0 -> 1 -> 2 -> 4 slots away.
    losses_by_shift: list[float] = []
    for shift in (0, 1, 2, 4):
        logits = torch.full((1, 3, constants.N_SLOTS), -6.0, dtype=torch.float32)
        for offset in range(-4, 5):
            logits[0, 1, 12 + offset] = 6.0 - 2.0 * abs(offset - shift)
        val = float(
            timing_losses.compute_timing_local_ce_loss(logits, targets, mask).item()
        )
        losses_by_shift.append(val)
    assert (
        losses_by_shift[0]
        < losses_by_shift[1]
        < losses_by_shift[2]
        < losses_by_shift[3]
    )
    assert losses_by_shift[0] < 0.3

    # Sharp impulse: centered << 4-slot-shifted.
    centered_imp = torch.full((1, 3, constants.N_SLOTS), -5.0, dtype=torch.float32)
    centered_imp[0, 1, 12] = 5.0
    shifted4_imp = torch.full((1, 3, constants.N_SLOTS), -5.0, dtype=torch.float32)
    shifted4_imp[0, 1, 16] = 5.0
    l_centered = float(
        timing_losses.compute_timing_local_ce_loss(centered_imp, targets, mask).item()
    )
    l_shifted4 = float(
        timing_losses.compute_timing_local_ce_loss(shifted4_imp, targets, mask).item()
    )
    assert l_centered < 1e-3
    assert l_shifted4 > 9.0
    assert l_centered < l_shifted4

    # Gradients: center pushed up (grad < 0), ±4 neighbors pushed down (grad > 0), ±5 zero.
    logits_g = torch.zeros(
        (1, 3, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
    )
    loss_g = timing_losses.compute_timing_local_ce_loss(logits_g, targets, mask)
    loss_g.backward()
    assert logits_g.grad is not None
    assert float(logits_g.grad[0, 1, 12].item()) < 0.0
    for delta in (-4, -3, -2, -1, 1, 2, 3, 4):
        assert float(logits_g.grad[0, 1, 12 + delta].item()) > 0.0
    assert float(logits_g.grad[0, 1, 7].item()) == 0.0
    assert float(logits_g.grad[0, 1, 17].item()) == 0.0

    # Dense stream (positives within ±4 slots, including cross-beat) -> exact 0.0 loss & grad.
    dense_targets = torch.zeros_like(targets)
    dense_targets[0, 0, 46] = 1.0
    dense_targets[0, 1, 1] = 1.0  # 3 slots after (0, 46)
    dense_targets[0, 1, 4] = 1.0  # 3 slots after (1, 1)
    dense_targets[0, 2, 10] = 1.0
    dense_targets[0, 2, 14] = 1.0  # 4 slots after (2, 10)
    logits_dense = torch.randn(
        (1, 3, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
    )
    dense_loss = timing_losses.compute_timing_local_ce_loss(
        logits_dense, dense_targets, mask
    )
    assert float(dense_loss.item()) == 0.0
    dense_loss.backward()
    assert logits_dense.grad is not None
    assert float(logits_dense.grad.abs().sum().item()) == 0.0

    # Empty targets -> exact 0.0.
    empty_loss = timing_losses.compute_timing_local_ce_loss(
        logits_dense.detach(), torch.zeros_like(targets), mask
    )
    assert float(empty_loss.item()) == 0.0


def test_timing_local_ce_beat_mask_invariance_at_boundaries() -> None:
    torch.manual_seed(17)
    base_logits = torch.randn((2, 3, constants.N_SLOTS), dtype=torch.float32)
    base_targets = torch.zeros((2, 3, constants.N_SLOTS), dtype=torch.float32)
    base_targets[0, 0, 0] = 1.0  # start boundary
    base_targets[0, 2, 47] = 1.0  # end boundary
    base_targets[1, 1, 24] = 1.0
    base_mask = torch.ones((2, 3), dtype=torch.float32)

    pad_logits = torch.cat(
        [
            base_logits,
            torch.randn((2, 2, constants.N_SLOTS), dtype=torch.float32) * 8.0,
        ],
        dim=1,
    ).requires_grad_(True)
    pad_targets = torch.cat(
        [base_targets, torch.ones((2, 2, constants.N_SLOTS), dtype=torch.float32)],
        dim=1,
    )
    pad_mask = torch.cat(
        [base_mask, torch.zeros((2, 2), dtype=torch.float32)],
        dim=1,
    )

    ref_loss = timing_losses.compute_timing_local_ce_loss(
        base_logits, base_targets, base_mask
    )
    pad_loss = timing_losses.compute_timing_local_ce_loss(
        pad_logits, pad_targets, pad_mask
    )
    torch.testing.assert_close(pad_loss, ref_loss, atol=1e-6, rtol=1e-6)
    pad_loss.backward()
    assert pad_logits.grad is not None
    assert float(pad_logits.grad[:, 3:].abs().sum().item()) == 0.0


def test_micro_neighbor_neg_weights_and_32nd_subdiv_dice() -> None:
    targets = torch.zeros((1, 3, constants.N_SLOTS), dtype=torch.float32)
    # Positive at beat 1, slot 0 -> boosts beat 0 slots (46, 47) and beat 1 slots (1, 2).
    targets[0, 1, 0] = 1.0
    # Positive at beat 2, slot 12 and adjacent micro-neighbor slot 13 -> positives stay 1.0.
    targets[0, 2, 12] = 1.0
    targets[0, 2, 13] = 1.0

    w_micro = loss_weights.subdivision_confusion_neg_weights(
        targets, neg_weight=1.0, micro_neighbor_neg_weight=2.25
    )
    for b_idx, s_idx in ((0, 46), (0, 47), (1, 1), (1, 2)):
        assert float(w_micro[0, b_idx, s_idx].item()) == pytest.approx(2.25)
    for b_idx, s_idx in ((0, 45), (1, 0), (1, 3), (2, 12), (2, 13)):
        assert float(w_micro[0, b_idx, s_idx].item()) == pytest.approx(1.0)
    # Neighbors of beat 2 (12, 13): 10, 11, 14, 15 get 2.25; 9, 16 stay 1.0.
    for s_idx in (10, 11, 14, 15):
        assert float(w_micro[0, 2, s_idx].item()) == pytest.approx(2.25)
    for s_idx in (9, 16):
        assert float(w_micro[0, 2, s_idx].item()) == pytest.approx(1.0)

    # Combined conf_weight=1.5 and micro=2.25 takes maximum rather than multiplying.
    targets_comb = torch.zeros((1, 1, constants.N_SLOTS), dtype=torch.float32)
    targets_comb[0, 0, 16] = (
        1.0  # 24th -> conf boosts 12, 15; micro boosts 14, 15, 17, 18.
    )
    w_comb = loss_weights.subdivision_confusion_neg_weights(
        targets_comb, neg_weight=1.5, micro_neighbor_neg_weight=2.25
    )
    assert float(w_comb[0, 0, 12].item()) == pytest.approx(1.5)
    assert float(w_comb[0, 0, 15].item()) == pytest.approx(2.25)
    assert float(w_comb[0, 0, 17].item()) == pytest.approx(2.25)
    assert float(w_comb[0, 0, 16].item()) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        loss_weights.subdivision_confusion_neg_weights(
            targets, micro_neighbor_neg_weight=0.9
        )

    # Unbatched 2D (T, 48) input flattens uniformly across beats while 1D (48,) stays 1D.
    w_2d = loss_weights.subdivision_confusion_neg_weights(
        targets[0], neg_weight=1.0, micro_neighbor_neg_weight=2.25
    )
    assert torch.equal(w_2d, w_micro[0])
    t_1d = torch.zeros((constants.N_SLOTS,), dtype=torch.float32)
    t_1d[0] = 1.0
    w_1d = loss_weights.subdivision_confusion_neg_weights(
        t_1d, neg_weight=1.0, micro_neighbor_neg_weight=2.25
    )
    assert float(w_1d[1].item()) == pytest.approx(2.25)
    assert float(w_1d[47].item()) == pytest.approx(1.0)

    # Beat-mask leak regression: padded-beat targets must not leak across beat boundary
    # into valid beat T-1 slots (46, 47) under micro_neighbor_neg_weight > 1.0.
    torch.manual_seed(23)
    leak_logits = torch.randn((1, 3, constants.N_SLOTS), dtype=torch.float32)
    leak_mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    leak_t_dirty = torch.zeros((1, 3, constants.N_SLOTS), dtype=torch.float32)
    leak_t_dirty[0, 0, 12] = 1.0
    leak_t_dirty[0, 2, 0] = 1.0  # padded beat positive at slot 0
    leak_t_clean = leak_t_dirty.clone()
    leak_t_clean[0, 2, 0] = 0.0
    crit_micro = losses.ItgptPlacementLoss(
        micro_neighbor_neg_weight=2.0, normalize_by_valid_beats=True
    )
    loss_dirty = crit_micro(leak_logits, leak_t_dirty, leak_mask)
    loss_clean = crit_micro(leak_logits, leak_t_clean, leak_mask)
    loss_unpadded = crit_micro(
        leak_logits[:, :2], leak_t_clean[:, :2], leak_mask[:, :2]
    )
    assert torch.equal(loss_dirty, loss_clean)
    assert torch.equal(loss_dirty, loss_unpadded)

    # 32nd-note group inside compute_subdiv_grouped_dice_loss & ItgptPlacementLoss.
    probs = torch.full((1, 2, constants.N_SLOTS), 0.25, dtype=torch.float32)
    t32 = torch.zeros_like(probs)
    t32[0, 0, 6] = 1.0  # INDICES_32ND = (6, 18, 30, 42)
    mask = torch.ones((1, 2), dtype=torch.float32)

    assert float(
        loss_weights.compute_subdiv_grouped_dice_loss(
            probs, t32, mask, include_32nd=False
        ).item()
    ) == pytest.approx(0.0)
    d32 = float(
        loss_weights.compute_subdiv_grouped_dice_loss(
            probs, t32, mask, include_32nd=True
        ).item()
    )
    # 8 observations across 2 beats * 4 slots: sum(p)=2.0, sum(y)=1.0, inter=0.25
    expected_d32 = 1.0 - (2.0 * 0.25 + 1.0) / (2.0 + 1.0 + 1.0)
    assert d32 == pytest.approx(expected_d32, rel=1e-6, abs=1e-6)

    logits_32 = torch.zeros(
        (1, 2, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
    )
    crit_no32 = losses.ItgptPlacementLoss(
        dice_loss_weight=1.0,
        dice_slot_scope=constants.DICE_SLOT_SCOPE_SUBDIV_GROUPED,
        include_32nd_in_subdiv_dice=False,
    )
    crit_with32 = losses.ItgptPlacementLoss(
        dice_loss_weight=1.0,
        dice_slot_scope=constants.DICE_SLOT_SCOPE_SUBDIV_GROUPED,
        include_32nd_in_subdiv_dice=True,
    )
    assert float(crit_with32.get_buffer("dice_slot_mask")[6].item()) == 1.0
    assert float(crit_no32.get_buffer("dice_slot_mask")[6].item()) == 0.0
    l_no32 = crit_no32(logits_32, t32, mask)
    l_with32 = crit_with32(logits_32, t32, mask)
    assert float((l_with32 - l_no32).item()) == pytest.approx(
        1.0 - (2.0 * 0.5 + 1.0) / (4.0 + 1.0 + 1.0), abs=1e-6
    )


def test_relative_density_loss_and_low_density_pos_boost_scaling() -> None:
    # 3 charts: sparse (true_d=0.25 -> clamped to 0.5), mid (1.0), dense (4.0).
    probs = torch.zeros((3, 4, constants.N_SLOTS), dtype=torch.float32)
    targets = torch.zeros((3, 4, constants.N_SLOTS), dtype=torch.float32)
    mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Chart 0: 1 step over 4 valid beats -> true_d = 0.25; pred_d = 0.50 -> rel_err = 0.25 / 0.5 = 0.5.
    targets[0, 0, 0] = 1.0
    probs[0, 0, 0] = 0.5
    probs[0, 1, 0] = 0.5
    probs[0, 2, 0] = 0.5
    probs[0, 3, 0] = 0.5
    # Chart 1: 4 steps over 4 valid beats -> true_d = 1.0; pred_d = 1.0 -> rel_err = 0.0.
    targets[1, :, 0] = 1.0
    probs[1, :, 0] = 1.0
    # Chart 2: 8 steps over 2 valid beats -> true_d = 4.0; pred_d = 5.0 -> rel_err = 1.0 / 4.0 = 0.25.
    # Also put garbage in padded beats (cols 2, 3) to assert mask invariance.
    targets[2, :2, :4] = 1.0
    targets[2, 2:, :] = 1.0
    probs[2, :2, :5] = 1.0
    probs[2, 2:, :] = 0.9

    rel_loss = loss_weights.compute_relative_density_loss(
        probs, targets, mask, beta=0.05, min_density=0.5
    )
    # smooth_l1(|e|, 0, beta=0.05) = |e| - 0.025 for |e| >= 0.05
    expected = ((0.5 - 0.025) + 0.0 + (0.25 - 0.025)) / 3.0
    assert float(rel_loss.item()) == pytest.approx(expected, abs=1e-6)

    with pytest.raises(ValueError):
        loss_weights.compute_relative_density_loss(
            probs, targets, mask, min_density=0.0
        )

    # Low-density pos_boost exact scaling: 1 + boost * clamp(2.0 - dens, 0.0, 1.5).
    boost = 1.2
    densities = torch.tensor([[0.25], [1.0], [2.5]], dtype=torch.float32)
    logits = torch.full((3, 2, constants.N_SLOTS), -1.0, dtype=torch.float32)
    t_boost = torch.zeros_like(logits)
    t_boost[:, 0, 0] = 1.0
    m_boost = torch.ones((3, 2), dtype=torch.float32)

    crit_boost = losses.ItgptPlacementLoss(low_density_pos_boost=boost)
    actual = crit_boost(logits, t_boost, m_boost, chart_density=densities)

    expected_mults = torch.tensor(
        [
            1.0 + boost * 1.5,  # dens=0.25 -> 2.0-0.25=1.75 clamped to 1.5
            1.0 + boost * 1.0,  # dens=1.0 -> 2.0-1.0=1.0
            1.0,  # dens=2.5 -> 2.0-2.5=-0.5 clamped to 0.0
        ],
        dtype=torch.float32,
    ).reshape(3, 1, 1)
    manual_bce = loss_weights.bce_with_logits_elem(
        logits, t_boost, pos_weight=expected_mults
    )
    grid_w_3d = crit_boost.get_buffer("_grid_weights_3d")
    manual_loss = (manual_bce * grid_w_3d).mean()
    torch.testing.assert_close(actual, manual_loss, atol=1e-6, rtol=1e-6)

    # Fallback when chart_density=None computes density from targets & mask.
    fallback_loss = crit_boost(logits, t_boost, m_boost)
    # Here each row has 1 step / 2 beats = 0.5 -> 2.0 - 0.5 = 1.5 for all 3 rows.
    manual_fb = (
        loss_weights.bce_with_logits_elem(logits, t_boost, pos_weight=1.0 + boost * 1.5)
        * grid_w_3d
    ).mean()
    torch.testing.assert_close(fallback_loss, manual_fb, atol=1e-6, rtol=1e-6)


def test_chart_weights_determinism_and_density_subdiv_sampling() -> None:
    # Chart 0: very low density (0.125), no 24ths -> weight 1.0
    c_sparse = _make_synthetic_chart(
        song_key="pack/sparse", n_beats=8, step_slots=[(0, 0)]
    )
    # Chart 1: mid density (1.0), no 24ths -> weight 2.0
    c_mid = _make_synthetic_chart(
        song_key="pack/mid",
        n_beats=8,
        step_slots=[(i, 0) for i in range(8)],
    )
    # Chart 2: mid density (1.0) AND 24th-rich -> weight 4.0
    c_mid_24 = _make_synthetic_chart(
        song_key="pack/mid24",
        n_beats=8,
        step_slots=[(0, 8), (1, 16), (2, 32), (3, 40), (4, 0), (5, 0), (6, 0), (7, 0)],
    )
    # Chart 3: high density (4.0), no 24ths -> weight 1.0
    c_dense = _make_synthetic_chart(
        song_key="pack/dense",
        n_beats=8,
        step_slots=[(b, s) for b in range(8) for s in (0, 12, 24, 36)],
    )
    charts = [c_sparse, c_mid, c_mid_24, c_dense]

    weights = datasets.compute_density_subdiv_chart_weights(charts)
    np.testing.assert_allclose(weights, np.array([1.0, 2.0, 4.0, 1.0]))

    # Determinism & upweighting for both bs=1 and bs=2 (and song_locality_songs > 0).
    for batch_size, locality in ((1, 0), (2, 0), (2, 2)):
        ds_a = datasets.ItgptRandomChartDataset(
            charts,
            max_beats=64,
            seed=1234,
            batch_size=batch_size,
            difficulty_source=constants.DIFFICULTY_SOURCE_DENSITY,
            song_locality_songs=locality,
            chart_weights=weights,
        )
        ds_b = datasets.ItgptRandomChartDataset(
            charts,
            max_beats=64,
            seed=1234,
            batch_size=batch_size,
            difficulty_source=constants.DIFFICULTY_SOURCE_DENSITY,
            song_locality_songs=locality,
            chart_weights=weights,
        )
        it_a, it_b = iter(ds_a), iter(ds_b)
        dens_counts: dict[float, int] = {}
        for _ in range(200):
            inp_a, slots_a, mask_a = next(it_a)
            inp_b, slots_b, mask_b = next(it_b)
            assert torch.equal(inp_a["difficulty"], inp_b["difficulty"])
            assert torch.equal(slots_a, slots_b)
            assert torch.equal(mask_a, mask_b)
            for row_idx in range(batch_size):
                has_24th = bool(
                    slots_a[row_idx, :, constants.INDICES_24TH].sum().item() > 0
                )
                key = round(float(inp_a["difficulty"][row_idx, 0].item()), 3)
                tag = (key, has_24th)
                dens_counts[tag] = dens_counts.get(tag, 0) + 1  # type: ignore[index]
        # c_mid_24 (dens=1.0, has_24th=True, w=4) must appear substantially more than c_sparse (0.125, False, w=1).
        assert dens_counts[(1.0, True)] > dens_counts[(0.125, False)] * 2  # type: ignore[index]

    # Backward compatibility: chart_weights=None matches default uniform dataset bit-exact.
    ds_unif_a = datasets.ItgptRandomChartDataset(
        charts, max_beats=64, seed=77, batch_size=2
    )
    ds_unif_b = datasets.ItgptRandomChartDataset(
        charts, max_beats=64, seed=77, batch_size=2, chart_weights=None
    )
    for _ in range(10):
        b_a = next(iter(ds_unif_a))
        b_b = next(iter(ds_unif_b))
        assert torch.equal(b_a[1], b_b[1])

    for bad_w in (
        [1.0, 2.0],
        [-1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [np.nan, 1.0, 1.0, 1.0],
    ):
        with pytest.raises(ValueError):
            datasets.ItgptRandomChartDataset(
                charts, max_beats=64, seed=1, chart_weights=bad_w
            )


def test_default_zero_backward_compat_and_config_roundtrip() -> None:
    default_run = config.ItgptRunConfig()
    assert default_run.timing_local_ce_weight == 0.0
    assert default_run.micro_neighbor_neg_weight == 1.0
    assert default_run.include_32nd_in_subdiv_dice is False
    assert default_run.relative_density_loss_weight == 0.0
    assert default_run.low_density_pos_boost == 0.0
    assert default_run.density_subdiv_chart_sampling is False

    exp_full = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            max_beats=64,
            difficulty_source=constants.DIFFICULTY_SOURCE_DENSITY,
        ),
        model=config.ItgptModelConfig(
            d_model=16, n_heads=2, n_enc_layers=1, cnn_hidden=4
        ),
        run=config.ItgptRunConfig(
            timing_local_ce_weight=0.15,
            micro_neighbor_neg_weight=1.75,
            include_32nd_in_subdiv_dice=True,
            relative_density_loss_weight=0.25,
            low_density_pos_boost=0.5,
            density_subdiv_chart_sampling=True,
        ),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = pathlib.Path(tmpdir) / "tier_c.json"
        cfg_path.write_text(json.dumps(exp_full.as_dict()), encoding="utf-8")
        loaded = config.ItgptExperimentConfig.from_json(cfg_path)
    assert loaded.run.timing_local_ce_weight == pytest.approx(0.15)
    assert loaded.run.micro_neighbor_neg_weight == pytest.approx(1.75)
    assert loaded.run.include_32nd_in_subdiv_dice is True
    assert loaded.run.relative_density_loss_weight == pytest.approx(0.25)
    assert loaded.run.low_density_pos_boost == pytest.approx(0.5)
    assert loaded.run.density_subdiv_chart_sampling is True

    for bad_kw in (
        {"timing_local_ce_weight": -0.1},
        {"micro_neighbor_neg_weight": 0.9},
        {"relative_density_loss_weight": -0.1},
        {"low_density_pos_boost": -0.1},
    ):
        with pytest.raises(ValueError):
            config.ItgptRunConfig(**bad_kw)  # type: ignore[arg-type]

    # Bit-exact loss & grad backward compatibility for default vs explicit zero/off args.
    torch.manual_seed(99)
    logits_a = torch.randn(
        (2, 8, constants.N_SLOTS), dtype=torch.float32, requires_grad=True
    )
    logits_b = logits_a.detach().clone().requires_grad_(True)
    targets = (torch.rand((2, 8, constants.N_SLOTS)) > 0.92).float()
    mask = torch.ones((2, 8), dtype=torch.float32)

    crit_def = losses.ItgptPlacementLoss(
        dice_loss_weight=0.1,
        dice_slot_scope=constants.DICE_SLOT_SCOPE_SUBDIV_GROUPED,
    )
    crit_exp = losses.ItgptPlacementLoss(
        dice_loss_weight=0.1,
        dice_slot_scope=constants.DICE_SLOT_SCOPE_SUBDIV_GROUPED,
        micro_neighbor_neg_weight=1.0,
        include_32nd_in_subdiv_dice=False,
        relative_density_loss_weight=0.0,
        low_density_pos_boost=0.0,
    )
    loss_a = crit_def(logits_a, targets, mask)
    loss_b = crit_exp(logits_b, targets, mask)
    assert torch.equal(loss_a, loss_b)
    loss_a.backward()
    loss_b.backward()
    assert logits_a.grad is not None and logits_b.grad is not None
    assert torch.equal(logits_a.grad, logits_b.grad)

    # Verify step_exec wiring respects difficulty_source="density" vs "meter".
    chart = _make_synthetic_chart(
        song_key="pack/step", n_beats=6, meter=12, step_slots=[(0, 0), (1, 8)]
    )
    for diff_src in (
        constants.DIFFICULTY_SOURCE_DENSITY,
        constants.DIFFICULTY_SOURCE_METER,
    ):
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                max_beats=64,
                difficulty_source=diff_src,
            ),
            model=config.ItgptModelConfig(
                d_model=16, n_heads=2, n_enc_layers=1, cnn_hidden=4, dropout_rate=0.0
            ),
            run=config.ItgptRunConfig(
                timing_local_ce_weight=0.2,
                micro_neighbor_neg_weight=1.5,
                relative_density_loss_weight=0.3,
                low_density_pos_boost=0.6,
            ),
        )
        mdl = model_builder.build_model(exp)
        crit = models.ItgptPlacementLoss(
            micro_neighbor_neg_weight=exp.run.micro_neighbor_neg_weight,
            relative_density_loss_weight=exp.run.relative_density_loss_weight,
            low_density_pos_boost=exp.run.low_density_pos_boost,
        )
        flags = loss_step.compute_loss_flags(exp)
        assert flags.use_low_density_pos_boost is (
            diff_src == constants.DIFFICULTY_SOURCE_DENSITY
        )
        bufs = loss_step.build_criterion_buffers(crit, mdl)
        callables = loss_step.build_step_callables(
            mdl,
            crit,
            flags,
            target_device=torch.device("cpu"),
            eval_model=mdl,
            forward_logits_fn=mdl.forward_logits,
            forward_aux_fn=mdl.forward_with_aux,
            forward_hold_fn=None,
            buffers=bufs,
        )
        inputs, b_slots, b_mask = datasets.pack_chart_tensors(
            chart, max_beats=64, difficulty_source=diff_src
        )
        step_l = step_exec.compute_batch_loss(
            inputs=inputs,
            slots=b_slots,
            mask=b_mask,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags,
            callables=callables,
            buffers=bufs,
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=[callables.forward_and_loss_fn],
        )
        assert torch.isfinite(step_l)
        step_l.backward()


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_tier_c_subslot_salience_fullgraph_compile_parity(backend: str) -> None:
    torch.manual_seed(42)
    criterion = losses.ItgptPlacementLoss(
        label_smoothing=0.02,
        dice_loss_weight=0.08,
        dice_slot_scope=constants.DICE_SLOT_SCOPE_SUBDIV_GROUPED,
        normalize_by_valid_beats=True,
        subdiv_confusion_neg_weight=1.5,
        micro_neighbor_neg_weight=2.0,
        include_32nd_in_subdiv_dice=True,
        relative_density_loss_weight=0.4,
        low_density_pos_boost=0.8,
    )

    def _combined_loss(
        logits_arg: torch.Tensor,
        targets_arg: torch.Tensor,
        mask_arg: torch.Tensor,
        dens_arg: torch.Tensor,
    ) -> torch.Tensor:
        return criterion(
            logits_arg,
            targets_arg,
            mask_arg,
            grid_weights_3d=criterion.get_buffer("_grid_weights_3d"),
            slot_pos_weights_3d=criterion.get_buffer("_slot_pos_weights_3d"),
            dice_slot_mask_3d=criterion.get_buffer("_dice_slot_mask_3d"),
            soft_ece_centers_2d=criterion.get_buffer("_soft_ece_centers_2d"),
            chart_density=dens_arg,
        ) + 0.25 * timing_losses.compute_timing_local_ce_loss(
            logits_arg, targets_arg, mask_arg
        )

    compiled_fn = torch.compile(_combined_loss, backend=backend, fullgraph=True)

    logits_eager = (torch.randn((2, 8, constants.N_SLOTS)) * 1.5).requires_grad_(True)
    logits_comp = logits_eager.detach().clone().requires_grad_(True)
    targets = torch.zeros((2, 8, constants.N_SLOTS), dtype=torch.float32)
    targets[0, 0, 0] = 1.0
    targets[0, 1, 8] = 1.0
    targets[0, 2, 6] = 1.0  # 32nd
    targets[1, 3, 12] = 1.0
    targets[1, 4, 15] = 1.0
    mask = torch.ones((2, 8), dtype=torch.float32)
    mask[:, 6:] = 0.0
    chart_density = torch.tensor([[0.5], [1.5]], dtype=torch.float32)

    eager_val = _combined_loss(logits_eager, targets, mask, chart_density)
    comp_val = compiled_fn(logits_comp, targets, mask, chart_density)
    torch.testing.assert_close(comp_val, eager_val, atol=1e-5, rtol=1e-5)

    eager_val.backward()
    comp_val.backward()
    assert logits_eager.grad is not None and logits_comp.grad is not None
    torch.testing.assert_close(
        logits_comp.grad, logits_eager.grad, atol=1e-5, rtol=1e-5
    )


def test_train_placement_end_to_end_with_spec2b_options() -> None:
    c_mid_24 = _make_synthetic_chart(
        song_key="pack/e2e_mid24",
        n_beats=6,
        step_slots=[(0, 8), (1, 16), (2, 0), (3, 24)],
    )
    c_dense = _make_synthetic_chart(
        song_key="pack/e2e_dense",
        n_beats=6,
        step_slots=[(b, s) for b in range(6) for s in (0, 12, 24, 36)],
    )
    report = evaluation.Slot48EvalReport(
        f1_at_05=0.5,
        f1_max=0.6,
        best_threshold=0.5,
        null_f1_at_05=0.1,
        n_charts=2,
        n_beats=6,
        counts_at_05=evaluation.Slot48Counts(1, 0, 1),
    )
    captured_weights: list[np.ndarray | None] = []
    orig_build_dl = datasets.build_dataloader

    def _spy_build_dataloader(*args, **kwargs):
        captured_weights.append(kwargs.get("chart_weights"))
        return orig_build_dl(*args, **kwargs)

    with tempfile.TemporaryDirectory() as tmp:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json",
                max_beats=64,
                batch_size=1,
                difficulty_source=constants.DIFFICULTY_SOURCE_DENSITY,
            ),
            model=config.ItgptModelConfig(
                model_arch="itgpt",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
            ),
            run=config.ItgptRunConfig(
                epoch=1,
                steps_per_epoch=2,
                validation_steps=1,
                eval_slot_f1_every=1,
                dice_loss_weight=0.06,
                dice_slot_scope=constants.DICE_SLOT_SCOPE_SUBDIV_GROUPED,
                timing_local_ce_weight=0.2,
                micro_neighbor_neg_weight=1.75,
                include_32nd_in_subdiv_dice=True,
                relative_density_loss_weight=0.3,
                low_density_pos_boost=0.5,
                density_subdiv_chart_sampling=True,
                callback_root_dir=str(pathlib.Path(tmp) / "callbacks"),
                model_output_dir=str(pathlib.Path(tmp) / "out"),
                model_name="toy_spec2b",
            ),
        )
        with (
            mock.patch.object(
                datasets,
                "load_split_charts",
                return_value=[c_mid_24, c_dense],
                autospec=True,
            ),
            mock.patch.object(
                datasets,
                "build_dataloader",
                side_effect=_spy_build_dataloader,
                autospec=True,
            ),
            mock.patch.object(
                evaluation, "evaluate_slot48", return_value=report, autospec=True
            ),
        ):
            mdl = trainers.train_placement(exp, device="cpu")
        assert mdl is not None
        assert len(captured_weights) == 2
        assert captured_weights[0] is not None
        np.testing.assert_allclose(captured_weights[0], np.array([4.0, 1.0]))
        assert captured_weights[1] is None
