from __future__ import annotations

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import constants, playability
from stepcovnet.stage2.models.families import gla as gla_model
from stepcovnet.stage2.models.families import k4_itgpt_model
from stepcovnet.stage2.rloo import rollout as rloo_rollout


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


def test_rloo_rollout_audio_chunk_batch_and_edge_cases() -> None:
    from unittest import mock

    from stepcovnet.stage2 import config, datasets

    model = _build_tiny_model("k4_itgpt")
    with pytest.raises(ValueError, match="group_size"):
        rloo_rollout.sample_legal_rollouts(model, torch.randn(1, 4, 8), group_size=0)

    # score_rollout_rewards with 2D valid, numpy beats/times, and all-masked row.
    acts = torch.tensor([[[1, 4]], [[1, 4]]], dtype=torch.long)
    tgts = torch.tensor([[1, 4], [-100, -100]], dtype=torch.long)
    vm_2d = torch.ones((2, 2), dtype=torch.bool)
    rew = rloo_rollout.score_rollout_rewards(
        acts,
        tgts,
        np.array([[0.0, 0.5], [0.0, 0.5]], dtype=np.float64),
        np.array([[0.0, 0.25], [0.0, 0.25]], dtype=np.float64),
        vm_2d,
    )
    assert rew.shape == (2, 1)
    assert float(rew[1, 0].item()) == 0.0
    rew_none = rloo_rollout.score_rollout_rewards(acts, tgts, None, None, vm_2d)
    assert rew_none.shape == (2, 1)

    # count_hold_violations skips empty valid slice.
    assert (
        rloo_rollout.count_hold_violations(
            torch.zeros((1, 1, 2), dtype=torch.long),
            torch.zeros((1, 1, 2), dtype=torch.bool),
        )
        == 0
    )

    # compute_ece_15bin with explicit valid_mask.
    ece_m = rloo_rollout.compute_ece_15bin(
        torch.randn(4, 8),
        torch.randint(0, 8, (4,)),
        valid_mask=torch.tensor([True, True, False, False]),
    )
    assert 0.0 <= ece_m <= 1.0

    # load_step_audio: none, pooled MERT, missing song audio, and raw audio windows.
    ch = datasets.SelectionChart(
        song_key="final_data/rloo",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64),
        beats=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        arrow_codes=np.array([1, 4, 16, 64], dtype=np.int64),
        delta_beat_prev=np.full(4, 0.5, dtype=np.float32),
        delta_beat_next=np.full(4, 0.5, dtype=np.float32),
        beat_phase=np.zeros(4, dtype=np.float32),
        hold_states=np.zeros((4, 4), dtype=np.float32),
        audio_path="",
    )
    ds_none = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        batch_size=2,
        context_len=2,
    )
    assert rloo_rollout.load_step_audio(ch, ds_none, 0, 2, pool_step_mert=False) is None

    ds_mert = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=1,
        batch_size=2,
        context_len=2,
    )
    with mock.patch.object(
        ch,
        "get_ddcl_mert_pooled",
        return_value=np.zeros((4, 2, 4), dtype=np.float32),
        autospec=True,
    ):
        aud_p = rloo_rollout.load_step_audio(ch, ds_mert, 0, 2, pool_step_mert=True)
        assert aud_p is not None and aud_p.shape == (2, 2, 4)
    with mock.patch.object(ch, "load_song_audio", return_value=None, autospec=True):
        assert (
            rloo_rollout.load_step_audio(ch, ds_mert, 0, 2, pool_step_mert=False)
            is None
        )
    with mock.patch.object(
        ch,
        "load_song_audio",
        return_value=np.zeros((100, 4), dtype=np.float32),
        autospec=True,
    ):
        aud_w = rloo_rollout.load_step_audio(ch, ds_mert, 0, 2, pool_step_mert=False)
        assert aud_w is not None and aud_w.shape[0] == 2

    # sample_rloo_chunk_batch covers start == 0, start > 0, and step_audio.
    with mock.patch.object(
        rloo_rollout,
        "load_step_audio",
        return_value=np.zeros((2, 3), dtype=np.float32),
        autospec=True,
    ):
        batch = rloo_rollout.sample_rloo_chunk_batch(
            [ch],
            ds_mert,
            np.random.default_rng(1),
            chart_weights=np.array([1.0]),
            pool_step_mert=False,
        )
    assert "step_audio" in batch and batch["step_audio"].shape == (2, 2, 3)
    # Explicitly guarantee start > 0 branch (ctx=2 < n=8).
    ch_long = datasets.SelectionChart(
        song_key="final_data/rloo_long",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.arange(8, dtype=np.float64) * 0.25,
        beats=np.arange(8, dtype=np.float64) * 0.5,
        arrow_codes=np.array([1, 4, 16, 64, 1, 4, 16, 64], dtype=np.int64),
        delta_beat_prev=np.full(8, 0.5, dtype=np.float32),
        delta_beat_next=np.full(8, 0.5, dtype=np.float32),
        beat_phase=np.zeros(8, dtype=np.float32),
        hold_states=np.zeros((8, 4), dtype=np.float32),
        audio_path="",
    )
    ds_short_ctx = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        batch_size=8,
        context_len=2,
        mirror_augment=False,
    )
    batch_s = rloo_rollout.sample_rloo_chunk_batch(
        [ch_long],
        ds_short_ctx,
        np.random.default_rng(42),
        chart_weights=np.array([1.0]),
        pool_step_mert=False,
    )
    assert np.any(batch_s["prev_tokens"][:, 0] != constants.START_TOKEN_ID)

    # Also cover start == 0 (ctx >= n) and mirror_augment=False.
    ds_full = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        batch_size=1,
        context_len=8,
        mirror_augment=False,
    )
    batch_full = rloo_rollout.sample_rloo_chunk_batch(
        [ch],
        ds_full,
        np.random.default_rng(0),
        chart_weights=np.array([1.0]),
        pool_step_mert=False,
    )
    assert int(batch_full["prev_tokens"][0, 0]) == constants.START_TOKEN_ID
