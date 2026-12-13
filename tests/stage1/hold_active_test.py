from __future__ import annotations

import pytest
import torch

from stepcovnet.stage1 import config, losses
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import encoders
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import loss_step, model_builder


def test_hold_event_head_active_hold_step0_parity_and_residuals() -> None:
    """active_hold_head=True has step-0 zero-init parity and structured residuals."""
    torch.manual_seed(7)
    head = encoders.ItgptHoldEventHead(
        d_model=64, n_slots=48, temporal_conv=True, active_hold_head=True
    )
    h = torch.randn(2, 6, 64)
    hs, he, active, delta = head.forward_full(h)
    assert hs.shape == (2, 6, 48)
    assert he.shape == (2, 6, 48)
    assert active is not None and active.shape == (2, 6, 48)
    assert delta.shape == (2, 6, 48)
    # Step-0 zero-init parity: slot_delta must be exact zero at init.
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-7)

    # Backwards-compatible forward() returns 3-tuple matching forward_full().
    hs2, he2, delta2 = head(h)
    assert torch.allclose(hs, hs2)
    assert torch.allclose(he, he2)
    assert torch.allclose(delta, delta2)

    # Verify interior suppression & cross-beat release-edge mechanics.
    assert head.active_suppress_gate is not None
    assert head.release_boost_gate is not None
    with torch.no_grad():
        head.active_suppress_gate.bias.fill_(2.0)
        head.release_boost_gate.bias.fill_(0.0)
        head.active_hold_head.weight.zero_()  # type: ignore[union-attr]
        head.active_hold_head.bias.fill_(10.0)  # type: ignore[union-attr]
        head.hold_end_head.weight.zero_()
        head.hold_end_head.bias.fill_(-10.0)
    _, _, _, delta_sup = head.forward_full(h)
    # High active_hold + low hold_end -> negative suppression residual (~-2.0).
    assert float(delta_sup.mean()) < -1.9

    # Now drop active_hold from beat 0 slot 47 (high) to beat 1 slot 0 (low):
    # cross-beat release_edge should fire strongly at (beat=1, slot=0).
    with torch.no_grad():
        head.active_suppress_gate.bias.zero_()
        head.release_boost_gate.bias.fill_(3.0)
    # Build synthetic h with beat 0 producing high active_hold and beat 1 producing low.
    h_edge = torch.zeros(1, 2, 64)
    h_edge[0, 0, :] = 1.0
    h_edge[0, 1, :] = -1.0
    with torch.no_grad():
        # Set proj + active_hold_head so beat 0 -> +10 logit and beat 1 -> -10 logit.
        head.proj.weight.zero_()
        head.proj.bias.zero_()
        head.proj.weight[0, 0] = 5.0
        if head.temporal_conv is not None:
            head.temporal_conv.weight.zero_()
            head.temporal_conv.bias.zero_()
        head.active_hold_head.weight.zero_()  # type: ignore[union-attr]
        head.active_hold_head.weight[:, 0] = 10.0  # type: ignore[union-attr]
        head.active_hold_head.bias.fill_(-5.0)  # type: ignore[union-attr]
    _, _, act_edge, delta_rel = head.forward_full(h_edge)
    assert float(torch.sigmoid(act_edge[0, 0, 47])) > 0.99  # type: ignore[index]
    assert float(torch.sigmoid(act_edge[0, 1, 0])) < 0.01  # type: ignore[index]
    # Beat 1 slot 0 gets the cross-beat release_edge boost (~+3.0), while beat 1 slot 1 gets ~0.
    assert float(delta_rel[0, 1, 0]) > 2.5
    assert float(delta_rel[0, 1, 1]) < 0.05


def test_compute_hold_active_loss_gradients_and_validation() -> None:
    """compute_hold_active_loss supervises channel 2 with masking and validates input."""
    logits = torch.zeros(2, 4, 48, requires_grad=True)
    hold_targets = torch.zeros(2, 4, 48, 4)
    hold_targets[0, 1:3, 0, 2] = 1.0
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    loss = losses.compute_hold_active_loss(
        logits, hold_targets, mask, pos_weight=2.5, dice_weight=0.2
    )
    assert torch.isfinite(loss) and float(loss) > 0.0
    loss.backward()
    assert logits.grad is not None
    # Masked-out beat must receive exact zero gradient.
    assert float(logits.grad[0, 3].abs().max()) == 0.0
    assert float(logits.grad[0, 1].abs().max()) > 0.0

    with pytest.raises(ValueError, match=">= 3 channels"):
        losses.compute_hold_active_loss(logits.detach(), torch.zeros(2, 4, 48, 2), mask)


@pytest.mark.parametrize("arch", ["unet_deltanet", "stage1_axial_2d"])
def test_stage1_families_stems48_and_hold_active_roundtrip(arch: str) -> None:
    """UNet-DeltaNet and Axial2D support transient_dim=56 + hold_active_head end-to-end."""
    exp_cfg = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="data/dummy_index.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch=arch,
            d_model=64,
            n_heads=4,
            n_enc_layers=2,
            hold_event_head=True,
            hold_event_temporal_conv=True,
            hold_active_head=True,
            use_transient_stream=True,
            transient_dim=56,
            use_audio_context=True,
        ),
        run=config.ItgptRunConfig(
            epoch=2,
            hold_event_loss_weight=0.25,
            hold_active_loss_weight=0.25,
            hold_active_pos_weight=2.5,
        ),
    )
    model = model_builder.build_model(exp_cfg, feature_dim=32)
    m_cfg = model.model_config()
    assert m_cfg["transient_dim"] == 56
    assert m_cfg["hold_active_head"] is True

    # Verify load/reconstruction round-trip via arch_families.build_arch_model.
    cfg_copy = dict(m_cfg)
    arch_name = str(cfg_copy.pop("arch"))
    rebuilt = arch_families.build_arch_model(arch_name, **cfg_copy)
    rebuilt.load_state_dict(model.state_dict())

    inputs = {
        "audio": torch.randn(1, 8, 48, 32),
        "bpm": torch.tensor([[140.0]]),
        "difficulty": torch.tensor([[1.2]]),
        "beat_mask": torch.ones(1, 8),
        "transient": torch.randn(1, 8, 48, 56),
    }
    logits, aux = rebuilt.forward_with_aux(inputs)
    assert logits.shape == (1, 8, 48)
    assert aux is not None and "active_hold_logits" in aux
    assert aux["active_hold_logits"].shape == (1, 8, 48)

    flags = loss_step.compute_loss_flags(exp_cfg)
    assert flags.use_hold_active is True
    assert flags.include_hold_context_targets is True
    assert flags.needs_hold_targets is True


def test_hold_active_head_validation_errors() -> None:
    """Config rejects hold_active_head without hold_event_head or loss without head."""
    with pytest.raises(ValueError, match="hold_event_head=True"):
        config.ItgptModelConfig(hold_event_head=False, hold_active_head=True)

    bad_exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(training_index_path="data/dummy_index.json"),
        model=config.ItgptModelConfig(hold_event_head=True, hold_active_head=False),
        run=config.ItgptRunConfig(hold_active_loss_weight=0.25),
    )
    with pytest.raises(ValueError, match="model.hold_active_head=True"):
        loss_step.compute_loss_flags(bad_exp)


def test_trainer_loss_step_backprops_active_hold_and_gates() -> None:
    """build_step_callables wires hold_active loss and backprops into sustain gates."""
    torch.manual_seed(11)
    exp_cfg = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="data/dummy_index.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch="unet_deltanet",
            d_model=64,
            n_heads=4,
            n_enc_layers=2,
            hold_event_head=True,
            hold_event_temporal_conv=True,
            hold_active_head=True,
            use_transient_stream=True,
            transient_dim=56,
            use_audio_context=True,
        ),
        run=config.ItgptRunConfig(
            epoch=2,
            hold_event_loss_weight=0.25,
            hold_active_loss_weight=0.25,
            hold_active_pos_weight=2.5,
        ),
    )
    model = model_builder.build_model(exp_cfg, feature_dim=32)
    criterion = models.ItgptPlacementLoss()
    flags = loss_step.compute_loss_flags(exp_cfg)
    buffers = loss_step.build_criterion_buffers(criterion, model)
    callables = loss_step.build_step_callables(
        model,
        criterion,
        flags,
        target_device=torch.device("cpu"),
        eval_model=model,
        forward_logits_fn=model,
        forward_aux_fn=model.forward_with_aux,
        forward_hold_fn=None,
        buffers=buffers,
    )
    inputs = {
        "audio": torch.randn(2, 6, 48, 32),
        "bpm": torch.tensor([[130.0], [150.0]]),
        "difficulty": torch.tensor([[1.0], [1.4]]),
        "beat_mask": torch.ones(2, 6),
        "transient": torch.randn(2, 6, 48, 56),
    }
    slots = torch.zeros(2, 6, 48)
    slots[:, :, 0] = 1.0
    mask = torch.ones(2, 6)
    hold_t_a = torch.zeros(2, 6, 48, 4)
    hold_t_a[0, 1:4, :, 2] = 1.0
    hold_t_a[0, 1, 0, 0] = 1.0
    hold_t_a[0, 4, 0, 1] = 1.0
    hold_t_b = hold_t_a.clone()
    hold_t_b[0, 1:4, :, 2] = 0.0

    logits, aux = model.forward_with_aux(inputs)
    loss_a = callables.loss_from_outputs_fn(logits, aux, slots, mask, hold_t_a)
    loss_b = callables.loss_from_outputs_fn(logits, aux, slots, mask, hold_t_b)
    assert torch.isfinite(loss_a) and torch.isfinite(loss_b)
    assert abs(float(loss_a.item()) - float(loss_b.item())) > 1e-3

    loss_a.backward()
    head = model.hold_event
    assert head is not None and head.active_hold_head is not None
    assert head.active_suppress_gate is not None and head.release_boost_gate is not None
    assert head.active_hold_head.weight.grad is not None
    assert float(head.active_hold_head.weight.grad.abs().max()) > 0.0
    assert head.active_suppress_gate.bias.grad is not None
    assert float(head.active_suppress_gate.bias.grad.abs().max()) > 0.0
    assert head.release_boost_gate.bias.grad is not None
    assert float(head.release_boost_gate.bias.grad.abs().max()) > 0.0
