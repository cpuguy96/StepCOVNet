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


def test_resolve_teacher_bundle_path(tmp_path) -> None:
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    npz_path = single_dir / "teacher.npz"
    npz_path.write_bytes(b"npz")
    assert rloo_rollout.resolve_teacher_bundle_path(npz_path) == npz_path
    assert rloo_rollout.resolve_teacher_bundle_path(single_dir) == npz_path

    pt_dir = tmp_path / "pt_only"
    pt_dir.mkdir()
    pt_path = pt_dir / "teacher.pt"
    pt_path.write_bytes(b"pt")
    assert rloo_rollout.resolve_teacher_bundle_path(pt_dir) == pt_path

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="not found"):
        rloo_rollout.resolve_teacher_bundle_path(tmp_path / "missing.npz")
    with pytest.raises(FileNotFoundError, match="No .npz or .pt"):
        rloo_rollout.resolve_teacher_bundle_path(empty_dir)

    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    (multi_dir / "a.npz").write_bytes(b"a")
    (multi_dir / "b.npz").write_bytes(b"b")
    with pytest.raises(ValueError, match="Multiple teacher KD bundles"):
        rloo_rollout.resolve_teacher_bundle_path(multi_dir)


def test_note_kind_marginal_kl_falsification() -> None:
    tap_idxs = list(constants.NOTE_KIND_CLASS_INDICES[0])
    jump_idxs = list(constants.NOTE_KIND_CLASS_INDICES[1])
    assert len(tap_idxs) >= 2 and len(jump_idxs) >= 1

    base_p = torch.full((2, 4, constants.N_ARROW_CLASSES), 1e-4, dtype=torch.float32)
    base_p[..., tap_idxs[0]] = 0.60
    base_p[..., tap_idxs[1]] = 0.20
    base_p[..., jump_idxs[0]] = 0.15
    base_p = base_p / base_p.sum(dim=-1, keepdim=True)
    ref_logits = base_p.log()

    # Step-0 bit-exact zero (with None mask, explicit mask, and 5-class inputs).
    kl_zero = rloo_rollout.note_kind_marginal_kl(ref_logits, ref_logits)
    assert kl_zero.item() == 0.0
    vm = torch.ones((2, 4), dtype=torch.bool)
    vm[1, 2:] = False
    kl_zero_m = rloo_rollout.note_kind_marginal_kl(
        ref_logits, ref_logits, valid_mask=vm
    )
    assert kl_zero_m.item() == 0.0
    ref_kind_lp = rloo_rollout.aggregate_note_kind_log_probs(
        torch.log_softmax(ref_logits, dim=-1)
    )
    assert (
        rloo_rollout.note_kind_marginal_kl_from_log_probs(
            ref_kind_lp, ref_kind_lp, valid_mask=vm
        ).item()
        == 0.0
    )

    # Pure intra-kind shift (tap[0] -> tap[1], kind marginals unchanged): zero penalty.
    intra_p = base_p.clone()
    shift = intra_p[..., tap_idxs[0]] * 0.5
    intra_p[..., tap_idxs[0]] -= shift
    intra_p[..., tap_idxs[1]] += shift
    intra_logits = intra_p.log().detach().requires_grad_(True)
    kl_intra = rloo_rollout.note_kind_marginal_kl(
        intra_logits, ref_logits, valid_mask=vm
    )
    assert kl_intra.item() == pytest.approx(0.0, abs=1e-6)
    kl_intra.backward()
    assert intra_logits.grad is not None
    assert torch.max(torch.abs(intra_logits.grad)).item() < 1e-6

    # Cross-kind drift > 0.5% (+0.02 jump, -0.02 tap): opposing gradient on marginals.
    drift_p = base_p.clone()
    drift_p[..., tap_idxs[0]] -= 0.02
    drift_p[..., jump_idxs[0]] += 0.02
    drift_logits = drift_p.log().detach().requires_grad_(True)
    kl_drift = rloo_rollout.note_kind_marginal_kl(
        drift_logits, ref_logits, valid_mask=vm
    )
    assert kl_drift.item() > 1e-4
    kl_drift.backward()
    assert drift_logits.grad is not None
    # Positive grad opposes upward drift on jump; negative grad opposes drop on tap.
    assert float(drift_logits.grad[0, 0, jump_idxs[0]].item()) > 0.0
    assert float(drift_logits.grad[0, 0, tap_idxs[0]].item()) < 0.0

    # Extreme masked logits remain NaN-free.
    extreme = torch.full((1, 2, constants.N_ARROW_CLASSES), -1e9)
    extreme[..., tap_idxs[0]] = 0.0
    assert torch.isfinite(rloo_rollout.note_kind_marginal_kl(extreme, extreme))


def test_trrd_soft_kd_loss_step0_exact_and_edge_cases() -> None:
    torch.manual_seed(5)
    n_cls = constants.N_ARROW_CLASSES
    ref_logits = torch.randn(2, 6, n_cls)
    pi_logits = ref_logits.clone().requires_grad_(True)
    teacher_probs = torch.softmax(torch.randn(2, 6, n_cls), dim=-1)
    vm = torch.ones((2, 6), dtype=torch.bool)
    vm[1, 4:] = False

    for temp in (1.0, 1.5):
        kd_kl, stats = rloo_rollout.trrd_soft_kd_loss(
            pi_logits,
            teacher_probs,
            ref_logits=ref_logits,
            valid_mask=vm,
            temperature=temp,
            mix_alpha=0.5,
        )
        assert kd_kl.item() >= 0.0 and torch.isfinite(kd_kl)
        assert stats["trrd_delta_kl"].item() == 0.0
        assert stats["teacher_cov"].item() == pytest.approx(1.0, abs=1e-6)

    # Zero-mass teacher rows masked out cleanly; valid_mask=None path works.
    partial_tp = teacher_probs.clone()
    partial_tp[0, 0].zero_()
    kd_part, st_part = rloo_rollout.trrd_soft_kd_loss(
        pi_logits,
        partial_tp,
        ref_logits=None,
        valid_mask=None,
        temperature=1.0,
        mix_alpha=1.0,
    )
    assert torch.isfinite(kd_part)
    assert st_part["trrd_delta_kl"].item() == pytest.approx(
        st_part["kd_kl"].item(), abs=1e-7
    )
    assert st_part["teacher_cov"].item() == pytest.approx(11.0 / 12.0, abs=1e-6)

    # Gradient drives student toward p_mix (zero when student == p_mix).
    p_ref = torch.softmax(ref_logits, dim=-1)
    p_mix = 0.5 * teacher_probs + 0.5 * p_ref
    at_mix = p_mix.log().detach().requires_grad_(True)
    kd_at_mix, _ = rloo_rollout.trrd_soft_kd_loss(
        at_mix, teacher_probs, ref_logits=ref_logits, valid_mask=vm, mix_alpha=0.5
    )
    assert kd_at_mix.item() == pytest.approx(0.0, abs=1e-5)
    kd_at_mix.backward()
    assert at_mix.grad is not None
    assert torch.max(torch.abs(at_mix.grad)).item() < 1e-5

    with pytest.raises(ValueError, match="temperature"):
        rloo_rollout.trrd_soft_kd_loss(pi_logits, teacher_probs, temperature=0.0)
    with pytest.raises(ValueError, match="mix_alpha"):
        rloo_rollout.trrd_soft_kd_loss(pi_logits, teacher_probs, mix_alpha=1.5)


def test_trrd_soft_kd_loss_low_temperature_logspace_no_underflow() -> None:
    n_cls = constants.N_ARROW_CLASSES
    # Row 0: clear argmax at class 3; Row 1: tied argmax at 1 & 4; Row 2: zero mass.
    tp = torch.zeros((1, 3, n_cls), dtype=torch.float32)
    tp[0, 0, 3] = 0.6
    tp[0, 0, 7] = 0.4
    tp[0, 1, 1] = 0.5
    tp[0, 1, 4] = 0.5

    for temp in (0.01, 0.001):
        z_s = torch.zeros((1, 3, n_cls), dtype=torch.float32, requires_grad=True)
        kd_kl, stats = rloo_rollout.trrd_soft_kd_loss(
            z_s, tp, ref_logits=None, valid_mask=None, temperature=temp, mix_alpha=1.0
        )
        assert torch.isfinite(kd_kl)
        assert stats["teacher_cov"].item() == pytest.approx(2.0 / 3.0, abs=1e-6)
        kd_kl.backward()
        assert z_s.grad is not None and torch.isfinite(z_s.grad).all()
        # Argmax row targets class 3 (negative grad), not all-zero underflow.
        assert float(z_s.grad[0, 0, 3].item()) < 0.0
        # Tied row puts equal probability on classes 1 and 4 -> identical negative grad.
        assert float(z_s.grad[0, 1, 1].item()) == pytest.approx(
            float(z_s.grad[0, 1, 4].item()), abs=1e-6
        )
        assert float(z_s.grad[0, 1, 1].item()) < 0.0
        # Zero-mass teacher row contributes zero gradient.
        assert float(z_s.grad[0, 2].abs().max().item()) == 0.0


def test_rloo_kl_loss_with_kind_kl_and_kd_loss() -> None:
    logp_pi = torch.full((2, 4, 8), -1.5, requires_grad=True)
    logp_ref = logp_pi.detach().clone()
    rewards = torch.full((2, 4), 0.5)
    vm = torch.ones(2, 4, 8, dtype=torch.bool)
    ce = torch.tensor(0.2)
    kind_kl = torch.tensor(0.3)
    kd_loss = torch.tensor(0.4)

    base_loss, _ = rloo_rollout.rloo_kl_loss(logp_pi, logp_ref, rewards, vm, ce)
    zero_w_loss, zero_w_stats = rloo_rollout.rloo_kl_loss(
        logp_pi,
        logp_ref,
        rewards,
        vm,
        ce,
        kind_kl=kind_kl,
        kind_kl_weight=0.0,
        kd_loss=kd_loss,
        lambda_kd=0.0,
    )
    assert zero_w_loss.item() == pytest.approx(base_loss.item(), abs=1e-7)
    assert zero_w_stats["kind_kl"].item() == pytest.approx(0.3, abs=1e-6)
    assert zero_w_stats["kd_kl"].item() == pytest.approx(0.4, abs=1e-6)

    comb_loss, _ = rloo_rollout.rloo_kl_loss(
        logp_pi,
        logp_ref,
        rewards,
        vm,
        ce,
        kind_kl=kind_kl,
        kind_kl_weight=0.5,
        kd_loss=kd_loss,
        lambda_kd=0.25,
    )
    assert comb_loss.item() == pytest.approx(base_loss.item() + 0.15 + 0.10, abs=1e-6)

    with pytest.raises(ValueError, match="kind_kl_weight"):
        rloo_rollout.rloo_kl_loss(
            logp_pi, logp_ref, rewards, vm, ce, kind_kl_weight=-0.1
        )
    with pytest.raises(ValueError, match="lambda_kd"):
        rloo_rollout.rloo_kl_loss(logp_pi, logp_ref, rewards, vm, ce, lambda_kd=-0.1)


def test_sample_rloo_chunk_batch_with_teacher_bundle() -> None:
    from stepcovnet.stage2 import config, datasets
    from stepcovnet.stage2.datasets import teacher_kd

    ch_a = datasets.SelectionChart(
        song_key="final_data/a",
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
    ch_b = datasets.SelectionChart(
        song_key="final_data/unmatched",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=ch_a.times_sec.copy(),
        beats=ch_a.beats.copy(),
        arrow_codes=ch_a.arrow_codes.copy(),
        delta_beat_prev=ch_a.delta_beat_prev.copy(),
        delta_beat_next=ch_a.delta_beat_next.copy(),
        beat_phase=ch_a.beat_phase.copy(),
        hold_states=ch_a.hold_states.copy(),
        audio_path="",
    )
    probs = np.zeros((4, 256), dtype=np.float16)
    probs[:, 1] = np.float16(0.75)
    probs[:, 4] = np.float16(0.25)
    bundle = teacher_kd.TeacherKdBundle(
        charts={
            ("final_data/a", "hard"): teacher_kd.TeacherChartDistribution(
                n_steps=4, probs=probs
            )
        }
    )
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        batch_size=2,
        context_len=4,
        mirror_augment=True,
    )
    batch = rloo_rollout.sample_rloo_chunk_batch(
        [ch_a],
        ds_cfg,
        np.random.default_rng(0),
        chart_weights=np.array([1.0]),
        pool_step_mert=False,
        teacher_bundle=bundle,
    )
    assert batch["teacher_probs"].shape == (2, 4, 256)
    np.testing.assert_allclose(batch["teacher_probs"].sum(axis=-1), 1.0, atol=1e-5)

    batch_un = rloo_rollout.sample_rloo_chunk_batch(
        [ch_b],
        ds_cfg,
        np.random.default_rng(0),
        chart_weights=np.array([1.0]),
        pool_step_mert=False,
        teacher_bundle=bundle,
    )
    assert float(batch_un["teacher_probs"].sum()) == 0.0

    bad_bundle = teacher_kd.TeacherKdBundle(
        charts={
            ("final_data/a", "hard"): teacher_kd.TeacherChartDistribution(
                n_steps=2, probs=probs[:2]
            )
        }
    )
    with pytest.raises(ValueError, match="KD step count mismatch"):
        rloo_rollout.sample_rloo_chunk_batch(
            [ch_a],
            ds_cfg,
            np.random.default_rng(0),
            chart_weights=np.array([1.0]),
            pool_step_mert=False,
            teacher_bundle=bad_bundle,
        )
