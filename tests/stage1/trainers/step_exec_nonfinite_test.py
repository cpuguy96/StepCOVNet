from __future__ import annotations

import math
import random
import unittest
from unittest import mock

import torch
from torch import nn

from stepcovnet.stage1 import config
from stepcovnet.stage1.trainers import loss_step, step_exec


class _ToyLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.weight).sum()


class _FakeEma:
    def __init__(self) -> None:
        self.updates = 0

    def update(self, _model: nn.Module) -> None:
        self.updates += 1


class _NonFiniteGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: object, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return x * 1.0

    @staticmethod
    def backward(ctx: object, grad_out: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return torch.full_like(grad_out, float("nan"))


def _dummy_batch() -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    return (
        {"audio": torch.ones(1, 2, 2, dtype=torch.float32)},
        torch.zeros(1, 2, 48, dtype=torch.float32),
        torch.ones(1, 2, dtype=torch.bool),
    )


def _run_with_loss_fn(
    loss_fn: object,
    *,
    steps_per_epoch: int,
    clipnorm: float,
) -> tuple[float, torch.Tensor, torch.Tensor, int]:
    model = _ToyLinear()
    w0 = model.weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    ema = _FakeEma()
    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="training_index.json", data_root="."
        )
    )
    flags = loss_step.compute_loss_flags(exp)
    noop = lambda *a, **kw: torch.zeros(())  # noqa: E731
    callables = loss_step.CompiledStepCallables(
        eval_model=model,
        forward_logits_fn=noop,
        forward_aux_fn=noop,
        forward_hold_fn=noop,
        loss_from_outputs_fn=noop,
        rdrop_tail_fn=noop,
        forward_and_loss_fn=noop,
        self_cond_step_fn=noop,
        val_criterion_fn=noop,
    )
    train_iter = iter([_dummy_batch() for _ in range(steps_per_epoch)])
    with mock.patch.object(
        step_exec,
        "compute_batch_loss",
        side_effect=lambda **_kw: loss_fn(model),  # type: ignore[operator],
        autospec=True,
    ):
        mean_loss, _, _, _, _, _ = step_exec.run_train_epoch(
            epoch_num=1,
            steps_per_epoch=steps_per_epoch,
            train_iter=train_iter,
            raw_model=model,
            optimizer=opt,
            scaler=None,
            ema=ema,
            experiment=exp,
            flags=flags,
            callables=callables,
            buffers={},
            forward_and_loss_holder=[callables.forward_and_loss_fn],
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            audio_dtype=None,
            use_grad_scaler=False,
            silence_neg_prob=0.0,
            silence_rng=random.Random(0),
            self_cond_rng=random.Random(0),
            grad_accum=1,
            clipnorm=clipnorm,
            tpu_sync_every=1,
            global_step=0,
        )
    return mean_loss, w0, model.weight.detach().clone(), ema.updates


class StepExecNonFiniteTest(unittest.TestCase):
    def test_nonfinite_grad_skips_step_and_marks_epoch_nan(self) -> None:
        """Finite forward loss + NaN backward grad must skip step and flag NaN epoch."""

        def _bad_grad(model: _ToyLinear) -> torch.Tensor:
            out = _NonFiniteGradFn.apply(model.weight)
            assert isinstance(out, torch.Tensor)
            return out.sum().abs()

        for clipnorm in (1.0, 0.0):
            mean_loss, w0, w1, ema_updates = _run_with_loss_fn(
                _bad_grad, steps_per_epoch=2, clipnorm=clipnorm
            )
            self.assertTrue(
                math.isnan(mean_loss),
                f"expected NaN epoch loss for clipnorm={clipnorm}",
            )
            torch.testing.assert_close(w1, w0)
            self.assertEqual(ema_updates, 0)

    def test_nonfinite_loss_with_zero_clipnorm_skips_step(self) -> None:
        """NaN forward loss with clipnorm=0.0 must still skip optimizer/EMA updates."""

        def _nan_loss(model: _ToyLinear) -> torch.Tensor:
            return model.weight.sum() * float("nan")

        mean_loss, w0, w1, ema_updates = _run_with_loss_fn(
            _nan_loss, steps_per_epoch=2, clipnorm=0.0
        )
        self.assertTrue(math.isnan(mean_loss))
        torch.testing.assert_close(w1, w0)
        self.assertEqual(ema_updates, 0)

    def test_single_bad_step_in_twenty_preserves_finite_weights_and_loss(self) -> None:
        """One NaN grad out of 20 steps (5% <= 10%) skips only that step."""
        calls = {"n": 0}

        def _mostly_good(model: _ToyLinear) -> torch.Tensor:
            calls["n"] += 1
            if calls["n"] == 1:
                out = _NonFiniteGradFn.apply(model.weight)
                assert isinstance(out, torch.Tensor)
                return out.sum().abs()
            return (model.weight**2).sum()

        mean_loss, w0, w1, ema_updates = _run_with_loss_fn(
            _mostly_good, steps_per_epoch=20, clipnorm=1.0
        )
        self.assertTrue(math.isfinite(mean_loss))
        self.assertTrue(bool(torch.isfinite(w1).all().item()))
        self.assertFalse(bool(torch.equal(w1, w0)))
        self.assertEqual(ema_updates, 19)


if __name__ == "__main__":
    unittest.main()
