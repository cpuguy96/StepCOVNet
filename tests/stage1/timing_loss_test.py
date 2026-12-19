from __future__ import annotations

import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import config, constants, losses, trainers
from stepcovnet.stage1.evaluation import types as eval_types


def _make_synthetic_chart(
    *,
    song_key: str = "bundle/timing_song",
    n_beats: int = 8,
) -> ddcl_datasets.DdclChart:
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    slots[1, 12] = 1.0
    slots[2, 24] = 1.0
    slots[3, 36] = 1.0
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="challenge",
        meter=10,
        beat_audio=np.full((n_beats, 24, 16), 0.25, dtype=np.float16),
        stream=np.full((n_beats, ddcl_constants.STREAM_DIM), 140.0, dtype=np.float32),
        slots=slots,
        memlen=0,
    )


def test_timing_kernel_dice_shift_monotonicity_and_exact_match() -> None:
    targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
    targets[0, 1, 12] = 1.0
    mask = torch.ones((1, 4), dtype=torch.float32)

    exact_logits = torch.full((1, 4, constants.N_SLOTS), -12.0, dtype=torch.float32)
    exact_logits[0, 1, 12] = 12.0

    shift1_logits = torch.full((1, 4, constants.N_SLOTS), -12.0, dtype=torch.float32)
    shift1_logits[0, 1, 13] = 12.0

    shift6_logits = torch.full((1, 4, constants.N_SLOTS), -12.0, dtype=torch.float32)
    shift6_logits[0, 1, 18] = 12.0

    loss_exact = float(
        losses.compute_timing_kernel_dice_loss(exact_logits, targets, mask).item()
    )
    loss_shift1 = float(
        losses.compute_timing_kernel_dice_loss(shift1_logits, targets, mask).item()
    )
    loss_shift6 = float(
        losses.compute_timing_kernel_dice_loss(shift6_logits, targets, mask).item()
    )

    assert 0.60 < loss_exact < 0.65
    assert loss_exact < loss_shift1 < loss_shift6
    assert loss_shift6 > 0.99


def test_timing_emd_shift_monotonicity_and_zero_target_safety() -> None:
    targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
    targets[0, 0, 2] = 1.0  # quarter-beat window 0 (slots 0..11)
    mask = torch.ones((1, 4), dtype=torch.float32)

    exact_logits = torch.full((1, 4, constants.N_SLOTS), -12.0, dtype=torch.float32)
    exact_logits[0, 0, 2] = 12.0

    shift1_logits = torch.full((1, 4, constants.N_SLOTS), -12.0, dtype=torch.float32)
    shift1_logits[0, 0, 3] = 12.0

    shift6_logits = torch.full((1, 4, constants.N_SLOTS), -12.0, dtype=torch.float32)
    shift6_logits[0, 0, 8] = 12.0

    loss_exact = float(
        losses.compute_timing_emd_loss(exact_logits, targets, mask).item()
    )
    loss_shift1 = float(
        losses.compute_timing_emd_loss(shift1_logits, targets, mask).item()
    )
    loss_shift6 = float(
        losses.compute_timing_emd_loss(shift6_logits, targets, mask).item()
    )

    assert loss_exact < 1e-3
    assert loss_exact < loss_shift1 < loss_shift6

    empty_targets = torch.zeros_like(targets)
    empty_loss = losses.compute_timing_emd_loss(shift1_logits, empty_targets, mask)
    assert torch.isfinite(empty_loss)
    assert float(empty_loss.item()) == 0.0


def test_timing_peak_sharpness_gradient_and_isolation_rules() -> None:
    targets = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
    targets[0, 0, 12] = 1.0  # strictly isolated positive
    targets[0, 1, 4] = 1.0  # adjacent pair -> must NOT be penalized
    targets[0, 1, 5] = 1.0
    mask = torch.ones((1, 2), dtype=torch.float32)

    # Violating peak sharpness on isolated slot (0, 12): neighbor 13 higher than center 12.
    logits = torch.full((1, 2, constants.N_SLOTS), -6.0, dtype=torch.float32)
    logits[0, 0, 12] = 0.0  # p_c = 0.5
    logits[0, 0, 13] = 1.0  # p_r ~ 0.731
    # Adjacent pair on beat 1 where neighbor 4 < 5 -> ignored because non-isolated.
    logits[0, 1, 4] = -1.0
    logits[0, 1, 5] = 2.0
    logits = logits.detach().clone().requires_grad_(True)

    loss = losses.compute_timing_peak_sharpness_loss(logits, targets, mask, margin=0.05)
    assert float(loss.item()) > 0.2
    loss.backward()
    assert logits.grad is not None
    # Center slot pushed UP (negative loss grad), higher neighbor pushed DOWN (positive loss grad).
    assert float(logits.grad[0, 0, 12].item()) < 0.0
    assert float(logits.grad[0, 0, 13].item()) > 0.0
    # Non-isolated pair receives zero gradient.
    assert float(logits.grad[0, 1, 4].item()) == 0.0
    assert float(logits.grad[0, 1, 5].item()) == 0.0

    # When peak already exceeds neighbors by >= margin, loss and grads are zero.
    sharp_logits = torch.full((1, 2, constants.N_SLOTS), -6.0, dtype=torch.float32)
    sharp_logits[0, 0, 12] = 3.0
    sharp_logits = sharp_logits.detach().clone().requires_grad_(True)
    sharp_loss = losses.compute_timing_peak_sharpness_loss(
        sharp_logits, targets, mask, margin=0.05
    )
    assert float(sharp_loss.item()) == 0.0
    sharp_loss.backward()
    assert sharp_logits.grad is not None
    assert float(sharp_logits.grad.abs().sum().item()) == 0.0

    # Safe zero divisor when no isolated positives exist.
    no_iso_targets = torch.zeros_like(targets)
    no_iso_targets[0, 1, 4] = 1.0
    no_iso_targets[0, 1, 5] = 1.0
    zero_loss = losses.compute_timing_peak_sharpness_loss(
        logits.detach(), no_iso_targets, mask
    )
    assert torch.isfinite(zero_loss)
    assert float(zero_loss.item()) == 0.0


@pytest.mark.parametrize(
    "loss_fn",
    [
        losses.compute_timing_kernel_dice_loss,
        losses.compute_timing_emd_loss,
        losses.compute_timing_peak_sharpness_loss,
    ],
)
def test_timing_losses_beat_mask_invariance(loss_fn) -> None:
    torch.manual_seed(13)
    base_logits = torch.randn((2, 4, constants.N_SLOTS), dtype=torch.float32)
    base_targets = torch.zeros((2, 4, constants.N_SLOTS), dtype=torch.float32)
    base_targets[0, 0, 0] = 1.0
    base_targets[0, 3, 47] = 1.0
    base_targets[1, 1, 24] = 1.0
    base_mask = torch.ones((2, 4), dtype=torch.float32)

    # 1. Padding extra beats with beat_mask == 0 yields identical loss and zero masked grads.
    pad_logits = torch.cat(
        [
            base_logits,
            torch.randn((2, 4, constants.N_SLOTS), dtype=torch.float32) * 5.0,
        ],
        dim=1,
    ).requires_grad_(True)
    pad_targets = torch.cat(
        [base_targets, torch.ones((2, 4, constants.N_SLOTS), dtype=torch.float32)],
        dim=1,
    )
    pad_mask = torch.cat(
        [base_mask, torch.zeros((2, 4), dtype=torch.float32)],
        dim=1,
    )

    ref_val = loss_fn(base_logits, base_targets, base_mask)
    pad_val = loss_fn(pad_logits, pad_targets, pad_mask)
    torch.testing.assert_close(pad_val, ref_val, atol=1e-6, rtol=1e-6)

    pad_val.backward()
    assert pad_logits.grad is not None
    assert float(pad_logits.grad[:, 4:].abs().sum().item()) == 0.0

    # 2. Mutating logits/targets inside beat_mask == 0 does not change the loss.
    mut_logits = pad_logits.detach().clone()
    mut_logits[:, 4:] = -mut_logits[:, 4:] + 3.0
    mut_targets = pad_targets.clone()
    mut_targets[:, 4:] = 0.0
    mut_val = loss_fn(mut_logits, mut_targets, pad_mask)
    torch.testing.assert_close(mut_val, ref_val, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_timing_losses_fullgraph_compile_and_parity(backend: str) -> None:
    torch.manual_seed(29)
    bsz, n_beats = 2, 16
    logits_eager = (
        torch.randn((bsz, n_beats, constants.N_SLOTS)) * 1.5
    ).requires_grad_(True)
    logits_comp = logits_eager.detach().clone().requires_grad_(True)
    targets = torch.zeros((bsz, n_beats, constants.N_SLOTS), dtype=torch.float32)
    targets[0, 0, 0] = 1.0
    targets[0, 2, 12] = 1.0
    targets[1, 1, 8] = 1.0
    targets[1, 5, 36] = 1.0
    mask = torch.ones((bsz, n_beats), dtype=torch.float32)
    mask[:, 12:] = 0.0

    def _combined_timing_loss(
        x_logits: torch.Tensor,
        x_targets: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> torch.Tensor:
        return (
            0.35 * losses.compute_timing_kernel_dice_loss(x_logits, x_targets, x_mask)
            + 0.25 * losses.compute_timing_emd_loss(x_logits, x_targets, x_mask)
            + 0.20
            * losses.compute_timing_peak_sharpness_loss(x_logits, x_targets, x_mask)
        )

    eager_val = _combined_timing_loss(logits_eager, targets, mask)
    eager_val.backward()

    torch._dynamo.reset()
    explain_out = torch._dynamo.explain(_combined_timing_loss)(
        logits_comp, targets, mask
    )
    assert explain_out.graph_count == 1
    assert explain_out.break_reasons == []

    torch._dynamo.reset()
    compiled_fn = torch.compile(_combined_timing_loss, backend=backend, fullgraph=True)

    def _forbid_item(self_t: torch.Tensor) -> float:
        del self_t
        raise AssertionError("Compiled timing loss must not call .item()")

    with mock.patch.object(torch.Tensor, "item", new=_forbid_item):
        comp_val = compiled_fn(logits_comp, targets, mask)
    comp_val.backward()

    torch.testing.assert_close(comp_val, eager_val, atol=1e-5, rtol=1e-5)
    assert logits_eager.grad is not None and logits_comp.grad is not None
    torch.testing.assert_close(
        logits_comp.grad, logits_eager.grad, atol=1e-5, rtol=1e-5
    )


def test_timing_loss_validation_errors() -> None:
    logits = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
    targets = torch.zeros_like(logits)
    mask = torch.ones((1, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="length 2"):
        losses.compute_timing_kernel_dice_loss(logits, targets, mask, weights=(1.0,))
    with pytest.raises(ValueError, match="non-negative"):
        losses.compute_timing_kernel_dice_loss(
            logits, targets, mask, weights=(-0.1, 0.5)
        )
    with pytest.raises(ValueError, match="divisible by 4"):
        losses.compute_timing_emd_loss(
            torch.zeros((1, 2, 10), dtype=torch.float32),
            torch.zeros((1, 2, 10), dtype=torch.float32),
            mask,
        )
    with pytest.raises(ValueError, match="margin must be >= 0"):
        losses.compute_timing_peak_sharpness_loss(logits, targets, mask, margin=-0.01)


def test_timing_loss_config_roundtrip_and_validation() -> None:
    default_run = config.ItgptRunConfig()
    assert default_run.timing_kernel_dice_weight == 0.0
    assert default_run.timing_emd_loss_weight == 0.0
    assert default_run.timing_peak_sharpness_weight == 0.0

    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(training_index_path="train.json"),
        run=config.ItgptRunConfig(
            timing_kernel_dice_weight=0.15,
            timing_emd_loss_weight=0.25,
            timing_peak_sharpness_weight=0.10,
        ),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = pathlib.Path(tmpdir) / "timing_cfg.json"
        cfg_path.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
        loaded = config.ItgptExperimentConfig.from_json(cfg_path)
        assert loaded.run.timing_kernel_dice_weight == pytest.approx(0.15)
        assert loaded.run.timing_emd_loss_weight == pytest.approx(0.25)
        assert loaded.run.timing_peak_sharpness_weight == pytest.approx(0.10)

        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key in (
            "timing_kernel_dice_weight",
            "timing_emd_loss_weight",
            "timing_peak_sharpness_weight",
        ):
            raw["run"].pop(key)
        legacy_path = pathlib.Path(tmpdir) / "legacy_cfg.json"
        legacy_path.write_text(json.dumps(raw), encoding="utf-8")
        legacy_loaded = config.ItgptExperimentConfig.from_json(legacy_path)
        assert legacy_loaded.run.timing_kernel_dice_weight == 0.0
        assert legacy_loaded.run.timing_emd_loss_weight == 0.0
        assert legacy_loaded.run.timing_peak_sharpness_weight == 0.0

    with pytest.raises(ValueError):
        config.ItgptRunConfig(timing_kernel_dice_weight=-0.01)
    with pytest.raises(ValueError):
        config.ItgptRunConfig(timing_emd_loss_weight=-0.01)
    with pytest.raises(ValueError):
        config.ItgptRunConfig(timing_peak_sharpness_weight=-0.01)


def test_train_placement_timing_losses_default_noop_and_active(
    capsys: pytest.CaptureFixture[str],
) -> None:
    charts = [_make_synthetic_chart(song_key=f"bundle/s_{i}") for i in range(2)]
    report = mock.create_autospec(eval_types.Slot48EvalReport, instance=True)
    report.f1_at_05 = 0.5
    report.f1_max = 0.55
    report.best_threshold = 0.5
    report.as_dict.return_value = {"f1_at_05": 0.5, "f1_max": 0.55}

    def _run_once(
        tmpdir: str,
        name: str,
        *,
        kd_w: float,
        emd_w: float,
        sharp_w: float,
    ) -> tuple[float, float]:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                audio_feature_type="mert",
                n_frames_per_beat=24,
                max_beats=constants.CHUNK_ALIGN,
                batch_size=1,
            ),
            model=config.ItgptModelConfig(
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
            ),
            run=config.ItgptRunConfig(
                epoch=1,
                steps_per_epoch=2,
                validation_steps=1,
                seed=42,
                resume=False,
                callback_root_dir="",
                model_output_dir=str(pathlib.Path(tmpdir) / name),
                model_name=name,
                timing_kernel_dice_weight=kd_w,
                timing_emd_loss_weight=emd_w,
                timing_peak_sharpness_weight=sharp_w,
            ),
        )
        capsys.readouterr()
        with (
            mock.patch(
                "stepcovnet.stage1.trainers.datasets.load_split_charts",
                return_value=charts,
                autospec=True,
            ),
            mock.patch(
                "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                return_value=report,
                autospec=True,
            ),
            mock.patch(
                "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                side_effect=lambda r, *, weights: {
                    **r.as_dict(),
                    "weights": weights,
                },
                autospec=True,
            ),
        ):
            trainers.train_placement(exp, device="cpu")
        captured = capsys.readouterr().out
        train_loss_val = float(
            next(
                tok.split("=", 1)[1]
                for line in captured.splitlines()
                if "[ep 001/001]" in line
                for tok in line.split()
                if tok.startswith("loss=")
            )
        )
        last_ckpt = pc.load_state_payload(
            pathlib.Path(tmpdir) / name / trainers.LAST_CHECKPOINT_FILENAME
        )
        return train_loss_val, float(last_ckpt["val_loss"])

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        mock.patch.object(
            losses,
            "compute_timing_kernel_dice_loss",
            autospec=True,
            wraps=losses.compute_timing_kernel_dice_loss,
        ) as spy_kd,
        mock.patch.object(
            losses,
            "compute_timing_emd_loss",
            autospec=True,
            wraps=losses.compute_timing_emd_loss,
        ) as spy_emd,
        mock.patch.object(
            losses,
            "compute_timing_peak_sharpness_loss",
            autospec=True,
            wraps=losses.compute_timing_peak_sharpness_loss,
        ) as spy_sharp,
    ):
        base_train_loss, base_val_loss = _run_once(
            tmpdir, "base", kd_w=0.0, emd_w=0.0, sharp_w=0.0
        )
        assert spy_kd.call_count == 0
        assert spy_emd.call_count == 0
        assert spy_sharp.call_count == 0

        active_train_loss, active_val_loss = _run_once(
            tmpdir, "active", kd_w=0.25, emd_w=0.25, sharp_w=0.25
        )
        assert spy_kd.call_count == 2
        assert spy_emd.call_count == 2
        assert spy_sharp.call_count == 2
        assert active_train_loss > base_train_loss
        assert active_val_loss != base_val_loss
