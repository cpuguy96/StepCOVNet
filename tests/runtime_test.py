"""Tests for shared runtime device, AMP, XLA/TPU helpers, and state utils."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

import torch

from stepcovnet import runtime


class RuntimeTests(unittest.TestCase):
    """Tests for PyTorch/XLA, native torch_tpu, AMP, and CPU state helpers."""

    def test_is_tpu_and_xla_device(self) -> None:
        """Identify TPU and XLA devices accurately."""
        cpu = torch.device("cpu")
        cuda = torch.device("cuda")
        self.assertFalse(runtime.is_xla_device(cpu))
        self.assertFalse(runtime.is_tpu_device(cpu))
        self.assertFalse(runtime.is_tpu_device(cuda))

        fake_tpu = mock.Mock(spec=torch.device)
        fake_tpu.type = "tpu"
        fake_xla = mock.Mock(spec=torch.device)
        fake_xla.type = "xla"
        self.assertTrue(runtime.is_tpu_device(fake_tpu))
        self.assertFalse(runtime.is_xla_device(fake_tpu))
        self.assertTrue(runtime.is_tpu_device(fake_xla))
        self.assertTrue(runtime.is_xla_device(fake_xla))

    def test_is_native_tpu_available_and_synchronize_use_torch_accelerator(
        self,
    ) -> None:
        """Native TPU availability and sync use torch.accelerator instead of internal tpu API."""
        fake_tpu_mod = mock.Mock()
        fake_tpu_mod.is_available.side_effect = RuntimeError("internal only")
        fake_tpu_mod.synchronize.side_effect = RuntimeError("internal only")
        fake_acc = mock.Mock()
        fake_acc.is_available.return_value = True
        fake_acc.current_accelerator.return_value = types.SimpleNamespace(type="tpu")
        fake_tpu_dev = mock.Mock(spec=torch.device)
        fake_tpu_dev.type = "tpu"
        with (
            mock.patch.object(torch, "tpu", fake_tpu_mod, create=True),
            mock.patch.object(torch, "accelerator", fake_acc, create=True),
        ):
            self.assertTrue(runtime.is_native_tpu_available())
            fake_tpu_mod.is_available.assert_not_called()
            runtime.synchronize(fake_tpu_dev)
            fake_acc.synchronize.assert_called_once_with()
            fake_tpu_mod.synchronize.assert_not_called()

    def test_resolve_amp_dtype_tpu_and_xla(self) -> None:
        """Both native TPU and XLA default to bfloat16 unless precision is fp32."""
        fake_tpu = mock.Mock(spec=torch.device)
        fake_tpu.type = "tpu"
        fake_xla = mock.Mock(spec=torch.device)
        fake_xla.type = "xla"
        for dev in (fake_tpu, fake_xla):
            for mode in ("auto", "bf16", "fp16"):
                self.assertEqual(runtime.resolve_amp_dtype(mode, dev), torch.bfloat16)
            self.assertIsNone(runtime.resolve_amp_dtype("fp32", dev))

    def test_prepare_model_for_tpu_wraps_layernorm_without_changing_state_dict(
        self,
    ) -> None:
        """TPU LayerNorm wrapper preserves state_dict keys and runs bf16 cleanly."""
        net = torch.nn.Sequential(
            torch.nn.Linear(8, 8),
            torch.nn.LayerNorm(8),
        )
        orig_keys = list(net.state_dict().keys())
        fake_tpu = mock.Mock(spec=torch.device)
        fake_tpu.type = "tpu"

        runtime.prepare_model_for_tpu(net, fake_tpu)
        runtime.prepare_model_for_tpu(net, fake_tpu)  # idempotent
        self.assertEqual(list(net.state_dict().keys()), orig_keys)

        ln = net[1]
        assert isinstance(ln, torch.nn.LayerNorm)
        x_bf16 = torch.randn((2, 4, 8), dtype=torch.bfloat16)
        out = ln(x_bf16)
        self.assertEqual(out.dtype, torch.bfloat16)
        expected = torch.nn.functional.layer_norm(
            x_bf16.float(), ln.normalized_shape, ln.weight, ln.bias, ln.eps
        ).to(torch.bfloat16)
        torch.testing.assert_close(out, expected)

    def test_resolve_device_xla_and_tpu_with_mocked_torch_xla(self) -> None:
        """Resolve explicit xla/tpu strings via mocked torch_xla module."""
        fake_xla = mock.Mock(spec=torch.device)
        fake_xla.type = "xla"
        fake_xla_mod = types.ModuleType("torch_xla")
        fake_xla_mod.device = mock.Mock(return_value=fake_xla)  # type: ignore[attr-defined]
        fake_xla_mod.sync = mock.Mock()  # type: ignore[attr-defined]
        fake_core_mod = types.ModuleType("torch_xla.core")
        fake_xm_mod = types.ModuleType("torch_xla.core.xla_model")
        fake_xm_mod.optimizer_step = mock.Mock()  # type: ignore[attr-defined]

        with (
            mock.patch.object(runtime, "is_native_tpu_available", return_value=False),
            mock.patch.object(
                runtime.importlib.util,
                "find_spec",
                side_effect=lambda name: object() if name == "torch_xla" else None,
            ),
            mock.patch.dict(
                sys.modules,
                {
                    "torch_xla": fake_xla_mod,
                    "torch_xla.core": fake_core_mod,
                    "torch_xla.core.xla_model": fake_xm_mod,
                },
            ),
            mock.patch.dict(os.environ, {"PJRT_DEVICE": "TPU"}, clear=False),
        ):
            self.assertIs(runtime.resolve_device("xla"), fake_xla)
            self.assertIs(runtime.resolve_device("tpu"), fake_xla)
            self.assertTrue(runtime.is_xla_available())

            opt = mock.Mock(spec=torch.optim.Optimizer)
            runtime.optimizer_step(opt, fake_xla, barrier=False)
            fake_xm_mod.optimizer_step.assert_called_once_with(opt, barrier=False)

            runtime.mark_step(fake_xla)
            fake_xla_mod.sync.assert_called_once()

    def test_autocast_context_passes_tpu_and_xla_device_type(self) -> None:
        """Verify autocast_context forwards tpu/xla device_type cleanly."""
        fake_xla = mock.Mock(spec=torch.device)
        fake_xla.type = "xla"
        with mock.patch("torch.amp.autocast") as mock_ac:
            with runtime.autocast_context(fake_xla, torch.bfloat16):
                pass
            mock_ac.assert_called_once_with(device_type="xla", dtype=torch.bfloat16)

        fake_tpu = mock.Mock(spec=torch.device)
        fake_tpu.type = "tpu"
        with mock.patch("torch.amp.autocast") as mock_ac:
            with runtime.autocast_context(fake_tpu, torch.bfloat16):
                pass
            mock_ac.assert_called_once_with(device_type="tpu", dtype=torch.bfloat16)

    def test_to_cpu_state_detaches_nested_tensors(self) -> None:
        """Convert nested tensor containers to detached CPU copies."""
        t = torch.nn.Parameter(torch.ones((2, 3), dtype=torch.bfloat16))
        out = runtime.to_cpu_state({"w": t, "pair": (t, [t, 42]), "scalar": "ok"})
        self.assertEqual(out["scalar"], "ok")
        self.assertIsInstance(out["w"], torch.Tensor)
        self.assertFalse(out["w"].requires_grad)
        self.assertEqual(out["pair"][1][1], 42)
        self.assertFalse(out["pair"][0].requires_grad)

    def test_mark_step_and_optimizer_step_synchronize_native_tpu(self) -> None:
        """Verify mark_step and barrier=True optimizer_step synchronize native TPU."""
        fake_tpu = mock.Mock(spec=torch.device)
        fake_tpu.type = "tpu"
        opt = mock.Mock(spec=torch.optim.Optimizer)

        with mock.patch.object(runtime, "synchronize") as mock_sync:
            runtime.mark_step(fake_tpu)
            mock_sync.assert_called_once_with(fake_tpu)

            mock_sync.reset_mock()
            runtime.optimizer_step(opt, fake_tpu, barrier=True)
            opt.step.assert_called_once_with()
            mock_sync.assert_called_once_with(fake_tpu)

            mock_sync.reset_mock()
            opt.step.reset_mock()
            runtime.optimizer_step(opt, fake_tpu, barrier=False)
            opt.step.assert_called_once_with()
            mock_sync.assert_not_called()

    def test_is_native_tpu_available_sets_defer_and_fuse_default(self) -> None:
        """Enabling torch_tpu defaults TORCH_TPU_DEFER_AND_FUSE=1 without overriding."""
        fake_tpu_mod = types.ModuleType("torch_tpu")
        clean_env = {
            k: v for k, v in os.environ.items() if k != "TORCH_TPU_DEFER_AND_FUSE"
        }

        def _fake_hasattr(obj: object, name: str) -> bool:
            if obj is torch and name == "tpu":
                return False
            return hasattr(obj, name)

        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(
                runtime.importlib.util, "find_spec", return_value=object()
            ),
            mock.patch.dict(sys.modules, {"torch_tpu": fake_tpu_mod}),
            mock.patch.object(runtime, "hasattr", _fake_hasattr, create=True),
        ):
            runtime.is_native_tpu_available()
            self.assertEqual(os.environ.get("TORCH_TPU_DEFER_AND_FUSE"), "1")

        with (
            mock.patch.dict(
                os.environ, {**clean_env, "TORCH_TPU_DEFER_AND_FUSE": "0"}, clear=True
            ),
            mock.patch.object(
                runtime.importlib.util, "find_spec", return_value=object()
            ),
            mock.patch.dict(sys.modules, {"torch_tpu": fake_tpu_mod}),
            mock.patch.object(runtime, "hasattr", _fake_hasattr, create=True),
        ):
            runtime.is_native_tpu_available()
            self.assertEqual(os.environ.get("TORCH_TPU_DEFER_AND_FUSE"), "0")


if __name__ == "__main__":
    unittest.main()
