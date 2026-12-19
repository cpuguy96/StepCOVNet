from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import types
import unittest
from unittest import mock

import torch

from stepcovnet import runtime


@contextlib.contextmanager
def _patch_sys_modules(overrides: dict[str, object]):
    """Patch only the given ``sys.modules`` keys without evicting lazy C++ imports."""
    sentinel = object()
    previous = {k: sys.modules.get(k, sentinel) for k in overrides}
    try:
        sys.modules.update(overrides)  # type: ignore[arg-type]
        yield
    finally:
        for k, prev in previous.items():
            if prev is sentinel:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev  # type: ignore[assignment]


class RuntimeTests(unittest.TestCase):
    """Tests for PyTorch/XLA, native torch_tpu, AMP, and CPU state helpers."""

    def test_is_tpu_and_xla_device(self) -> None:
        """Identify TPU and XLA devices accurately."""
        cpu = torch.device("cpu")
        cuda = torch.device("cuda")
        self.assertFalse(runtime.is_xla_device(cpu))
        self.assertFalse(runtime.is_tpu_device(cpu))
        self.assertFalse(runtime.is_tpu_device(cuda))

        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        fake_xla = mock.create_autospec(torch.device, instance=True)
        fake_xla.type = "xla"
        self.assertTrue(runtime.is_tpu_device(fake_tpu))
        self.assertFalse(runtime.is_xla_device(fake_tpu))
        self.assertTrue(runtime.is_tpu_device(fake_xla))
        self.assertTrue(runtime.is_xla_device(fake_xla))

    def test_is_native_tpu_available_and_synchronize_use_torch_accelerator(
        self,
    ) -> None:
        """Native TPU availability and sync use torch.accelerator instead of internal tpu API."""

        def _tpu_is_available() -> bool:
            return False

        def _tpu_synchronize() -> None:
            return None

        fake_tpu_mod = types.SimpleNamespace(
            is_available=mock.create_autospec(
                _tpu_is_available, side_effect=RuntimeError("internal only")
            ),
            synchronize=mock.create_autospec(
                _tpu_synchronize, side_effect=RuntimeError("internal only")
            ),
        )
        fake_acc = mock.create_autospec(torch.accelerator)
        fake_acc.is_available.return_value = True
        fake_acc.current_accelerator.return_value = types.SimpleNamespace(type="tpu")
        fake_tpu_dev = mock.create_autospec(torch.device, instance=True)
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
        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        fake_xla = mock.create_autospec(torch.device, instance=True)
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
        fake_tpu = mock.create_autospec(torch.device, instance=True)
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
        fake_xla = mock.create_autospec(torch.device, instance=True)
        fake_xla.type = "xla"

        def _xla_device() -> torch.device:
            return fake_xla

        def _xla_sync() -> None:
            return None

        def _xla_optimizer_step(
            optimizer: torch.optim.Optimizer, *, barrier: bool = False
        ) -> None:
            del optimizer, barrier

        fake_xla_mod = types.ModuleType("torch_xla")
        fake_xla_mod.device = mock.create_autospec(_xla_device, return_value=fake_xla)  # type: ignore[attr-defined]
        fake_xla_mod.sync = mock.create_autospec(_xla_sync)  # type: ignore[attr-defined]
        fake_core_mod = types.ModuleType("torch_xla.core")
        fake_xm_mod = types.ModuleType("torch_xla.core.xla_model")
        fake_xm_mod.optimizer_step = mock.create_autospec(_xla_optimizer_step)  # type: ignore[attr-defined]

        with (
            mock.patch.object(
                runtime, "is_native_tpu_available", return_value=False, autospec=True
            ),
            mock.patch.object(
                runtime.importlib.util,
                "find_spec",
                side_effect=lambda name: object() if name == "torch_xla" else None,
                autospec=True,
            ),
            _patch_sys_modules(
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

            opt = mock.create_autospec(torch.optim.Optimizer, instance=True)
            runtime.optimizer_step(opt, fake_xla, barrier=False)
            fake_xm_mod.optimizer_step.assert_called_once_with(opt, barrier=False)

            runtime.mark_step(fake_xla)
            fake_xla_mod.sync.assert_called_once()

    def test_autocast_context_passes_tpu_and_xla_device_type(self) -> None:
        """Verify autocast_context forwards tpu/xla device_type cleanly."""
        fake_xla = mock.create_autospec(torch.device, instance=True)
        fake_xla.type = "xla"
        with mock.patch("torch.amp.autocast", autospec=True) as mock_ac:
            with runtime.autocast_context(fake_xla, torch.bfloat16):
                pass
            mock_ac.assert_called_once_with(device_type="xla", dtype=torch.bfloat16)

        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        with mock.patch("torch.amp.autocast", autospec=True) as mock_ac:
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
        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        opt = mock.create_autospec(torch.optim.Optimizer, instance=True)

        with mock.patch.object(runtime, "synchronize", autospec=True) as mock_sync:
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

    def test_is_native_tpu_available_leaves_defer_and_fuse_opt_in(self) -> None:
        """is_native_tpu_available leaves experimental TORCH_TPU_DEFER_AND_FUSE opt-in."""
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
                runtime.importlib.util,
                "find_spec",
                return_value=object(),
                autospec=True,
            ),
            _patch_sys_modules({"torch_tpu": fake_tpu_mod}),
            mock.patch.object(runtime, "hasattr", _fake_hasattr, create=True),
        ):
            runtime.is_native_tpu_available()
            self.assertNotIn("TORCH_TPU_DEFER_AND_FUSE", os.environ)

        with (
            mock.patch.dict(
                os.environ, {**clean_env, "TORCH_TPU_DEFER_AND_FUSE": "1"}, clear=True
            ),
            mock.patch.object(
                runtime.importlib.util,
                "find_spec",
                return_value=object(),
                autospec=True,
            ),
            _patch_sys_modules({"torch_tpu": fake_tpu_mod}),
            mock.patch.object(runtime, "hasattr", _fake_hasattr, create=True),
        ):
            runtime.is_native_tpu_available()
            self.assertEqual(os.environ.get("TORCH_TPU_DEFER_AND_FUSE"), "1")

    def test_format_perf_meta_and_steady_lines(self) -> None:
        """Format startup [perf-meta] and epoch-2 [perf-steady] lines cleanly."""
        fake_cuda = mock.create_autospec(torch.device, instance=True)
        fake_cuda.type = "cuda"
        fake_cuda.index = 0
        with mock.patch.object(
            torch.cuda, "get_device_name", return_value="NVIDIA L4", autospec=True
        ):
            meta = runtime.format_perf_meta_line(
                stage="itgpt",
                device=fake_cuda,
                amp_dtype=torch.bfloat16,
                compiled=True,
                batch_size=8,
                steps_per_epoch=50,
                n_params=12345,
            )
        self.assertIn("[perf-meta]", meta)
        self.assertIn("stage=itgpt", meta)
        self.assertIn("device=cuda", meta)
        self.assertIn("gpu_name=NVIDIA_L4", meta)
        self.assertIn("amp=bf16", meta)
        self.assertIn("compile=true", meta)
        self.assertIn("steps_per_epoch=50", meta)

        steady = runtime.format_steady_perf_line(
            epoch_num=2,
            gpu_s=25.0,
            steps_per_epoch=50,
            batch_size=8,
            gpu_util_pct=82.0,
            gpu_mem_pct=41.0,
        )
        self.assertIn("[perf-steady]", steady)
        self.assertIn("ep=2", steady)
        self.assertIn("ms_per_step=500.0", steady)
        self.assertIn("samples_per_s=16.0", steady)
        self.assertIn("gpu_util_pct=82", steady)
        self.assertIn("gpu_mem_pct=41", steady)

    def test_query_cuda_utilization_and_sampler(self) -> None:
        """Query nvidia-smi utilization on CUDA and stay no-op on CPU."""
        cpu_dev = torch.device("cpu")
        self.assertEqual(runtime.query_cuda_utilization(cpu_dev), (None, None))
        with runtime.GpuUtilSampler(cpu_dev, enabled=True) as cpu_sampler:
            self.assertIsNone(cpu_sampler.peak_gpu_util_pct)

        fake_cuda = mock.create_autospec(torch.device, instance=True)
        fake_cuda.type = "cuda"
        fake_cuda.index = 0
        proc_ok = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout="74, 38\n", stderr=""
        )
        with mock.patch.object(subprocess, "run", return_value=proc_ok, autospec=True):
            self.assertEqual(runtime.query_cuda_utilization(fake_cuda), (74.0, 38.0))

        with mock.patch.object(
            runtime,
            "query_cuda_utilization",
            return_value=(64.0, 29.0),
            autospec=True,
        ):
            with runtime.GpuUtilSampler(
                fake_cuda,
                enabled=True,
                initial_delay_s=0.0,
                interval_s=0.0,
                max_samples=2,
            ) as sampler:
                sampler._stop_event.wait(0.05)
            self.assertEqual(sampler.peak_gpu_util_pct, 64.0)
            self.assertEqual(sampler.peak_mem_util_pct, 29.0)

    def test_collect_epoch_perf_warnings_covers_gt60_and_sub60_roofline(self) -> None:
        """Emit [PERF WARNING]s for >60s CUDA, fp32, uncompiled, <50% util, val>gpu, data stall, and TPU."""
        fake_cuda = mock.create_autospec(torch.device, instance=True)
        fake_cuda.type = "cuda"
        warned: set[str] = set()
        msgs = runtime.collect_epoch_perf_warnings(
            epoch_num=2,
            device=fake_cuda,
            data_s=40.0,
            gpu_s=65.0,
            val_s=70.0,
            steps_per_epoch=50,
            amp_dtype=None,
            compiled=False,
            should_eval=True,
            gpu_util_pct=25.0,
            warned_flags=warned,
        )
        joined = "\n".join(msgs)
        self.assertIn("CPU data stall", joined)
        self.assertIn("> 15%", joined)
        self.assertIn("validation 70.0s > GPU train 65.0s", joined)
        self.assertIn("CUDA steady-state GPU time 65.0s > 60.0s", joined)
        self.assertIn("running in fp32", joined)
        self.assertIn("uncompiled eager", joined)
        self.assertIn("low CUDA GPU utilization 25% < 75%", joined)

        # Sub-30% data stall (20% > 15%) and 57% GPU util (<75%) both warn.
        mid_msgs = runtime.collect_epoch_perf_warnings(
            epoch_num=2,
            device=fake_cuda,
            data_s=40.0,
            gpu_s=160.0,
            val_s=10.0,
            steps_per_epoch=50,
            amp_dtype=torch.bfloat16,
            compiled=True,
            should_eval=True,
            gpu_util_pct=57.0,
            warned_flags=set(),
        )
        mid_joined = "\n".join(mid_msgs)
        self.assertIn("CPU data stall 40.0s/200.0s (20.0% > 15%", mid_joined)
        self.assertIn("low CUDA GPU utilization 57% < 75%", mid_joined)

        # Sub-second val jitter (0.08s > 0.05s on tiny CPU smoke tests) must not warn.
        subsec_msgs = runtime.collect_epoch_perf_warnings(
            epoch_num=2,
            device=torch.device("cpu"),
            data_s=0.01,
            gpu_s=0.05,
            val_s=0.08,
            steps_per_epoch=4,
            amp_dtype=None,
            compiled=False,
            should_eval=True,
            warned_flags=set(),
        )
        self.assertEqual(subsec_msgs, [])

        # Once-per-run flags do not repeat on epoch 3
        msgs_ep3 = runtime.collect_epoch_perf_warnings(
            epoch_num=3,
            device=fake_cuda,
            data_s=1.0,
            gpu_s=65.0,
            val_s=70.0,
            steps_per_epoch=50,
            amp_dtype=None,
            compiled=False,
            should_eval=True,
            warned_flags=warned,
        )
        self.assertEqual(msgs_ep3, [])

        # TPU remat cliff warning works without CUDA warnings
        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        tpu_msgs = runtime.collect_epoch_perf_warnings(
            epoch_num=2,
            device=fake_tpu,
            data_s=0.1,
            gpu_s=120.0,
            val_s=10.0,
            steps_per_epoch=50,
            amp_dtype=None,
            compiled=False,
            should_eval=True,
            warned_flags=set(),
        )
        self.assertEqual(len(tpu_msgs), 1)
        self.assertIn("TPU steady-state step time 120.0s > 110.0s", tpu_msgs[0])


if __name__ == "__main__":
    unittest.main()
