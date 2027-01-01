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

    def test_zero_sync_cuda_nonfinite_helpers_and_device_skip_path(self) -> None:
        """Device-side fused found_inf + EMA step_finite skips bad steps without .item()."""
        from stepcovnet import runtime

        model = _ToyLinear()
        fake_cuda = torch.device("cuda", 0)
        cpu = torch.device("cpu")

        class _FakeFusedOpt(torch.optim.SGD):
            def __init__(self, params: object, *, fused: bool = True) -> None:
                super().__init__(params, lr=0.1)  # type: ignore[arg-type]
                for g in self.param_groups:
                    g["fused"] = fused
                self._step_supports_amp_scaling = True
                self.grad_scale: torch.Tensor | None = None
                self.found_inf: torch.Tensor | None = None
                self.seen_found_inf: list[float] = []

            def step(self, closure: object = None) -> None:  # type: ignore[override]
                assert self.grad_scale is not None
                assert float(self.grad_scale.item()) == 1.0
                assert self.found_inf is not None
                fi = float(self.found_inf.item())
                self.seen_found_inf.append(fi)
                if fi == 0.0:
                    super().step(closure)  # type: ignore[arg-type]

        fused_opt = _FakeFusedOpt(model.parameters(), fused=True)
        nonfused_opt = _FakeFusedOpt(model.parameters(), fused=False)
        self.assertTrue(
            step_exec.supports_zero_sync_cuda_nonfinite_step(
                fused_opt, fake_cuda, use_grad_scaler=False, is_tpu=False
            )
        )
        self.assertFalse(
            step_exec.supports_zero_sync_cuda_nonfinite_step(
                fused_opt, cpu, use_grad_scaler=False, is_tpu=False
            )
        )
        self.assertFalse(
            step_exec.supports_zero_sync_cuda_nonfinite_step(
                fused_opt, fake_cuda, use_grad_scaler=True, is_tpu=False
            )
        )
        self.assertFalse(
            step_exec.supports_zero_sync_cuda_nonfinite_step(
                nonfused_opt, fake_cuda, use_grad_scaler=False, is_tpu=False
            )
        )

        class _KwEma:
            def update(self, _m: nn.Module, **_kw: object) -> None:
                pass

        class _NamedEma:
            def update(
                self, _m: nn.Module, *, step_finite: torch.Tensor | None = None
            ) -> None:
                del step_finite

        class _BadSigEma:
            update = 42

        self.assertTrue(step_exec._ema_accepts_step_finite(None))
        self.assertTrue(step_exec._ema_accepts_step_finite(runtime.ModelEMA(model)))
        self.assertFalse(step_exec._ema_accepts_step_finite(_FakeEma()))
        self.assertTrue(step_exec._ema_accepts_step_finite(_KwEma()))
        self.assertTrue(step_exec._ema_accepts_step_finite(_NamedEma()))
        self.assertFalse(step_exec._ema_accepts_step_finite(_BadSigEma()))

        # Exercise run_train_epoch zero-sync branch end-to-end on CPU via helper patch.
        ema_real = runtime.ModelEMA(model, momentum=0.5)
        w0 = model.weight.detach().clone()
        sh0 = ema_real.shadow["weight"].detach().clone()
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
        step_calls = {"n": 0}

        def _one_bad_one_good(**_kw: object) -> torch.Tensor:
            step_calls["n"] += 1
            if step_calls["n"] == 1:
                out = _NonFiniteGradFn.apply(model.weight)
                assert isinstance(out, torch.Tensor)
                return out.sum().abs()
            return (model.weight**2).sum()

        with (
            mock.patch.object(
                step_exec,
                "supports_zero_sync_cuda_nonfinite_step",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                step_exec,
                "compute_batch_loss",
                side_effect=_one_bad_one_good,
                autospec=True,
            ),
        ):
            mean_loss, _, _, _, _, _ = step_exec.run_train_epoch(
                epoch_num=1,
                steps_per_epoch=2,
                train_iter=iter([_dummy_batch(), _dummy_batch()]),
                raw_model=model,
                optimizer=fused_opt,
                scaler=None,
                ema=ema_real,
                experiment=exp,
                flags=flags,
                callables=callables,
                buffers={},
                forward_and_loss_holder=[callables.forward_and_loss_fn],
                target_device=cpu,
                is_tpu=False,
                amp_dtype=None,
                audio_dtype=None,
                use_grad_scaler=False,
                silence_neg_prob=0.0,
                silence_rng=random.Random(0),
                self_cond_rng=random.Random(0),
                grad_accum=1,
                clipnorm=1.0,
                tpu_sync_every=1,
                global_step=0,
            )

        # 1/2 steps bad (>10%) => NaN epoch loss; step 1 skipped, step 2 applied!
        self.assertTrue(math.isnan(mean_loss))
        self.assertEqual(fused_opt.seen_found_inf, [1.0, 0.0])
        # Matches PyTorch GradScaler contract: attributes deleted, not left as None.
        self.assertFalse(hasattr(fused_opt, "grad_scale"))
        self.assertFalse(hasattr(fused_opt, "found_inf"))
        self.assertFalse(bool(torch.equal(model.weight.detach(), w0)))
        self.assertFalse(bool(torch.equal(ema_real.shadow["weight"], sh0)))
        torch.testing.assert_close(
            ema_real.shadow["weight"], 0.5 * sh0 + 0.5 * model.weight.detach()
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA fused AdamW")
    def test_cuda_real_fused_adamw_and_ema_zero_sync_skip(self) -> None:
        """Real CUDA AdamW(fused=True) + ModelEMA skips non-finite steps with zero CUDA sync."""
        from stepcovnet import runtime

        dev = torch.device("cuda", 0)
        net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2)).to(dev)
        opt = torch.optim.AdamW(
            net.parameters(), lr=1e-2, weight_decay=0.05, fused=True
        )
        ema_real = runtime.ModelEMA(net, momentum=0.9)
        w0 = [p.detach().clone() for p in net.parameters()]
        sh0 = {k: v.detach().clone() for k, v in ema_real.shadow.items()}
        for p in net.parameters():
            p.grad = torch.full_like(p, float("nan"))
        ones = torch.ones((), device=dev, dtype=torch.float32)
        bad = torch.ones((), device=dev, dtype=torch.float32)
        step_fin = torch.tensor(False, device=dev)
        torch.cuda.set_sync_debug_mode("error")
        try:
            opt.grad_scale = ones  # type: ignore[attr-defined]
            opt.found_inf = bad  # type: ignore[attr-defined]
            opt.step()
            delattr(opt, "grad_scale")
            delattr(opt, "found_inf")
            ema_real.update(net, step_finite=step_fin)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        for p, orig in zip(net.parameters(), w0, strict=True):
            torch.testing.assert_close(p.detach(), orig)
        for k, orig_sh in sh0.items():
            torch.testing.assert_close(ema_real.shadow[k], orig_sh)


if __name__ == "__main__":
    unittest.main()
