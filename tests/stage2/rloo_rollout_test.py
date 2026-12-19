from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import constants, playability, rloo_rollout
from stepcovnet.stage2.models.families import gla as gla_model
from stepcovnet.stage2.models.families import k4_itgpt_model


def _build_tiny_model(family: str) -> torch.nn.Module:
    torch.manual_seed(0)
    if family == "k4_itgpt":
        model: torch.nn.Module = k4_itgpt_model.K4StreamItgptSelectionModel(
            aux_dim=8,
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=16,
            d_model=32,
            n_heads=4,
            stream_heads=2,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            ff_mult=2,
            dropout=0.0,
            use_rvq=False,
        )
    else:
        model = gla_model.K4StreamGlaSelectionModel(
            aux_dim=8,
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=16,
            d_model=32,
            n_heads=4,
            stream_heads=2,
            n_layers=2,
            gla_chunk_size=8,
            local_every=2,
            ff_mult=2,
            dropout=0.0,
            use_rvq=False,
            use_deltanet=True,
        )
    model.eval()
    return model


@pytest.mark.parametrize("family", ["k4_itgpt", "k4_deltanet"])
def test_sample_legal_rollouts_zero_violations(family: str) -> None:
    model = _build_tiny_model(family)
    aux = torch.randn(2, 12, 8)
    vm = torch.ones(2, 12, dtype=torch.bool)
    vm[1, 9:] = False
    gen = torch.Generator().manual_seed(7)
    actions, logp, roll_vm = rloo_rollout.sample_legal_rollouts(
        model, aux, valid_mask=vm, group_size=4, seq_len=12, temp=1.0, generator=gen
    )
    assert actions.shape == (2, 4, 12)
    assert logp.shape == (2, 4, 12)
    assert roll_vm.shape == (2, 4, 12)
    assert torch.isfinite(logp).all()
    assert rloo_rollout.count_hold_violations(actions, roll_vm) == 0


def test_rloo_kl_loss_init_zero_kl_and_equal_rewards_zero_pg() -> None:
    logp_pi = torch.full((2, 4, 8), -1.5, requires_grad=True)
    logp_ref = logp_pi.detach().clone()
    rewards = torch.full((2, 4), 0.5)
    vm = torch.ones(2, 4, 8, dtype=torch.bool)
    ce = torch.tensor(0.8, requires_grad=True)

    loss, stats = rloo_rollout.rloo_kl_loss(
        logp_pi, logp_ref, rewards, vm, ce, beta_kl=0.05, lambda_ce=0.10
    )
    assert torch.isfinite(loss)
    assert stats["kl"].item() == pytest.approx(0.0, abs=1e-7)
    assert stats["pg"].item() == pytest.approx(0.0, abs=1e-7)
    assert stats["active_groups"].item() == pytest.approx(0.0, abs=1e-7)
    loss.backward()
    assert logp_pi.grad is not None
    assert torch.isfinite(logp_pi.grad).all()
    assert torch.max(torch.abs(logp_pi.grad)).item() == pytest.approx(0.0, abs=1e-7)

    with pytest.raises(ValueError, match="group_size >= 2"):
        rloo_rollout.rloo_kl_loss(
            logp_pi[:, :1], logp_ref[:, :1], rewards[:, :1], vm[:, :1], ce
        )


def test_score_rollout_rewards_matches_analyze_choreography() -> None:
    seq = [1, 1, 5, 64, 0, 1]
    actions = torch.tensor([[seq]], dtype=torch.long)
    targets = torch.tensor([seq], dtype=torch.long)
    beats = torch.tensor([[0.0, 0.25, 0.5, 1.0, 1.5, 2.0]])
    times = beats * 0.5
    valid = torch.ones((1, 1, 6), dtype=torch.bool)
    r = rloo_rollout.score_rollout_rewards(actions, targets, beats, times, valid)
    ana = playability.analyze_choreography(
        seq, beats=beats[0].numpy(), times=times[0].numpy()
    )
    expected_pen = (int(ana["n_doublesteps"]) + int(ana["n_jacks"])) / 6.0
    expected_r = 0.45 + 0.30 + 0.15 - 0.10 * expected_pen
    assert r.shape == (1, 1)
    assert r.item() == pytest.approx(expected_r, abs=1e-5)


def test_compute_ece_15bin_matches_reference_and_rollback_guard() -> None:
    torch.manual_seed(123)
    logits = torch.randn(64, 8)
    targets = torch.randint(0, 8, (64,))
    ece = rloo_rollout.compute_ece_15bin(logits, targets, n_bins=15)

    probs = torch.softmax(logits, dim=-1).numpy()
    confs = probs.max(axis=-1)
    preds = probs.argmax(axis=-1)
    correct = (preds == targets.numpy()).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    ref_ece = 0.0
    for i in range(15):
        m = (
            (confs >= edges[i]) & (confs <= edges[i + 1])
            if i == 0
            else (confs > edges[i]) & (confs <= edges[i + 1])
        )
        if np.any(m):
            ref_ece += abs(correct[m].mean() - confs[m].mean()) * (m.sum() / 64.0)
    assert ece == pytest.approx(ref_ece, abs=1e-6)
    assert rloo_rollout.compute_ece_15bin(logits, torch.full_like(targets, -100)) == 0.0

    base = {"ece": 0.0100, "nll": 1.0000}
    ok, reasons = rloo_rollout.check_rollback_guard(
        {"ece": 0.0104, "nll": 1.0002, "viol": 0.0}, base
    )
    assert ok and reasons == []
    bad, reasons = rloo_rollout.check_rollback_guard(
        {"ece": 0.0106, "nll": 1.0004, "viol": 1.0}, base
    )
    assert not bad
    assert set(reasons) == {"delta_ece", "delta_nll", "hold_viol"}
