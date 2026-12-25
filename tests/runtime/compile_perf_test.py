from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from stepcovnet import runtime
from stepcovnet.runtime import compile as compile_mod
from stepcovnet.runtime import perf as perf_mod
from tools.ci import audit_train_log_perf


def test_configure_inductor_cache_env_sets_defaults_without_clobbering(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enable FX/autograd caches and create cache dir when unset."""
    monkeypatch.delenv("TORCHINDUCTOR_FX_GRAPH_CACHE", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_AUTOGRAD_CACHE", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    target = tmp_path / "inductor_cache"

    resolved = compile_mod.configure_inductor_cache_env(str(target))
    assert resolved == str(target)
    assert target.is_dir()
    assert os_env("TORCHINDUCTOR_FX_GRAPH_CACHE") == "1"
    assert os_env("TORCHINDUCTOR_AUTOGRAD_CACHE") == "1"
    assert os_env("TORCHINDUCTOR_CACHE_DIR") == str(target)


def test_configure_inductor_cache_env_respects_existing_overrides(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep caller-supplied Inductor cache env overrides untouched."""
    existing = str(tmp_path / "custom_cache")
    monkeypatch.setenv("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
    monkeypatch.setenv("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", existing)

    resolved = compile_mod.configure_inductor_cache_env(str(tmp_path / "ignored"))
    assert resolved == existing
    assert os_env("TORCHINDUCTOR_FX_GRAPH_CACHE") == "0"
    assert os_env("TORCHINDUCTOR_AUTOGRAD_CACHE") == "0"


def os_env(name: str) -> str:
    """Return environment variable value by name."""
    import os  # noqa: PLC0415

    return os.environ[name]


def test_configure_inductor_for_host_sets_cache_and_disables_layout_opt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configure Inductor FX cache, autograd cache, and dynamic-safe layout opt."""
    monkeypatch.delenv("TORCHINDUCTOR_FX_GRAPH_CACHE", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_AUTOGRAD_CACHE", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_LAYOUT_OPTIMIZATION", raising=False)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "icache"))

    fake_cfg = SimpleNamespace(
        compile_threads=8,
        fx_graph_cache=False,
        autograd_cache=False,
        layout_optimization=True,
        triton=SimpleNamespace(mix_order_reduction=True),
    )
    with mock.patch.object(
        runtime, "get_system_ram_gib", return_value=16.0, autospec=True
    ):
        threads = compile_mod.configure_inductor_for_host(inductor_config=fake_cfg)

    assert threads == 2
    assert fake_cfg.compile_threads == 2
    assert fake_cfg.fx_graph_cache is True
    assert fake_cfg.autograd_cache is True
    assert fake_cfg.layout_optimization is False
    assert fake_cfg.triton.mix_order_reduction is False


def test_eager_compile_scope_bypasses_and_restores_compiled_execution() -> None:
    """Force eager execution inside eager_compile_scope and restore compile after."""
    seen_compiling: list[bool] = []

    @torch.compile(backend="eager")
    def fn(x: torch.Tensor) -> torch.Tensor:
        seen_compiling.append(bool(torch.compiler.is_compiling()))
        return x + 1.0

    try:
        torch._dynamo.reset()
        x = torch.ones(2, 4)
        _ = fn(x)
        with runtime.eager_compile_scope(enabled=True):
            _ = fn(x)
        _ = fn(x)
        assert seen_compiling == [True, False, True]
    finally:
        torch._dynamo.reset()


def test_mark_dynamic_dims_skips_compiling_and_tpu() -> None:
    """Skip mark_dynamic_dims on None, compiling traces, and XLA/TPU tensors."""
    t = torch.zeros(4, 16)
    with mock.patch.object(
        torch._dynamo, "maybe_mark_dynamic", autospec=True
    ) as mark_mock:
        compile_mod.mark_dynamic_dims(None, (0, 1))
        compile_mod.mark_dynamic_dims(t, (0, -1, 5))
    assert [c.args for c in mark_mock.call_args_list] == [(t, 0), (t, 1)]

    with (
        mock.patch.object(
            torch.compiler, "is_compiling", return_value=True, autospec=True
        ),
        mock.patch.object(
            torch._dynamo, "maybe_mark_dynamic", autospec=True
        ) as mark_mock,
    ):
        compile_mod.mark_dynamic_dims(t, (0, 1))
    mark_mock.assert_not_called()

    fake_tpu = mock.create_autospec(torch.Tensor, instance=True)
    fake_tpu.device = SimpleNamespace(type="xla")
    fake_tpu.ndim = 2
    with mock.patch.object(
        torch._dynamo, "maybe_mark_dynamic", autospec=True
    ) as mark_mock:
        compile_mod.mark_dynamic_dims(fake_tpu, (0, 1))
    mark_mock.assert_not_called()


def test_collect_epoch_perf_warnings_respects_steady_epoch() -> None:
    """Defer CUDA steady-state perf warnings to steady_epoch when requested."""
    seen: set[str] = set()
    cuda_dev = torch.device("cuda", 0)
    ep2_msgs = perf_mod.collect_epoch_perf_warnings(
        epoch_num=2,
        device=cuda_dev,
        data_s=1.0,
        gpu_s=185.0,
        val_s=28.0,
        steps_per_epoch=200,
        amp_dtype=torch.bfloat16,
        compiled=True,
        gpu_util_pct=92.0,
        warned_flags=seen,
        steady_epoch=3,
    )
    assert ep2_msgs == []
    assert seen == set()

    ep3_msgs = perf_mod.collect_epoch_perf_warnings(
        epoch_num=3,
        device=cuda_dev,
        data_s=1.0,
        gpu_s=68.0,
        val_s=9.0,
        steps_per_epoch=200,
        amp_dtype=torch.bfloat16,
        compiled=True,
        gpu_util_pct=92.0,
        warned_flags=seen,
        steady_epoch=3,
    )
    assert len(ep3_msgs) == 1
    assert "epoch 3: CUDA steady-state GPU time 68.0s > 60.0s" in ep3_msgs[0]


def test_audit_train_log_perf_exempts_ep2_cuda_compile_settle(
    tmp_path: pathlib.Path,
) -> None:
    """Pass strict audit when Ep 2 compiled CUDA settles to <=60s by Ep 3+."""
    log_path = tmp_path / "train.log"
    log_path.write_text(
        "\n".join(
            [
                "[perf-meta] stage=itgpt_placement device=cuda amp=bf16 compile=true batch_size=4 steps_per_epoch=70 params=2000000",
                "[ep 001/003] loss=0.30000 val_loss=0.25000 lr=1.00e-04 (590.00s data=2.00s gpu=585.00s val=3.00s)",
                "[ep 002/003] loss=0.20000 val_loss=0.18000 val_slot_f1=0.7000 lr=2.00e-04 (196.00s data=1.00s gpu=185.00s val=10.00s)",
                "[perf-steady] ep=2 gpu_s=185.00 steps=70 ms_per_step=2642.9 samples_per_s=1.5 gpu_util_pct=88 gpu_mem_pct=65",
                "[ep 003/003] loss=0.16000 val_loss=0.15000 val_slot_f1=0.7500 lr=1.50e-04 (69.00s data=1.00s gpu=59.00s val=9.00s)",
                "[perf-steady] ep=3 gpu_s=59.00 steps=70 ms_per_step=842.9 samples_per_s=4.7 gpu_util_pct=98 gpu_mem_pct=70",
            ]
        ),
        encoding="utf-8",
    )
    report = audit_train_log_perf.audit_train_log_perf(log_path)
    assert report["status"] == "PASS"
    assert report["reasons"] == []
    assert report["median_steady_gpu_s"] == pytest.approx(59.0)


def test_collect_epoch_perf_warnings_flags_cuda_vram_spillover() -> None:
    """Emit mechanical VRAM spillover warning at >=88% reserved VRAM and log vram=."""
    line = perf_mod.format_steady_perf_line(
        epoch_num=3,
        gpu_s=58.0,
        steps_per_epoch=500,
        batch_size=4,
        gpu_util_pct=94.0,
        gpu_mem_pct=42.0,
        peak_vram_gib=6.10,
        total_vram_gib=8.00,
    )
    assert "vram=6.10/8.00GiB(76%)" in line

    seen: set[str] = set()
    ok_msgs = perf_mod.collect_epoch_perf_warnings(
        epoch_num=3,
        device=torch.device("cuda", 0),
        data_s=1.0,
        gpu_s=55.0,
        val_s=5.0,
        steps_per_epoch=500,
        amp_dtype=torch.float16,
        compiled=True,
        gpu_util_pct=92.0,
        warned_flags=seen,
        steady_epoch=3,
        peak_vram_gib=6.10,
        total_vram_gib=8.00,
    )
    assert ok_msgs == []

    spill_msgs = perf_mod.collect_epoch_perf_warnings(
        epoch_num=4,
        device=torch.device("cuda", 0),
        data_s=1.0,
        gpu_s=55.0,
        val_s=5.0,
        steps_per_epoch=500,
        amp_dtype=torch.float16,
        compiled=True,
        gpu_util_pct=92.0,
        warned_flags=seen,
        steady_epoch=3,
        peak_vram_gib=7.68,
        total_vram_gib=8.00,
    )
    assert len(spill_msgs) == 1
    assert "WDDM/VRAM spillover risk" in spill_msgs[0]
    assert "96% >= 88%" in spill_msgs[0]


def test_no_mock_patch_dict_on_sys_modules_in_tests() -> None:
    """Forbid ``mock.patch.dict(sys.modules, ...)`` across ``tests/``.

    ``unittest.mock.patch.dict`` snapshots all of ``sys.modules`` and deletes
    any lazily imported PyTorch/C++ modules on exit (e.g.
    ``torch.ao.quantization.fx._decomposed`` / ``torch._inductor.test_operators``),
    causing subsequent ``torch.compile`` tests in the same xdist worker to crash
    with ``Only a single TORCH_LIBRARY can be used to register the namespace``.
    Use ``monkeypatch.setitem(sys.modules, ...)`` or a targeted key-restoring
    context manager instead.
    """
    tests_root = pathlib.Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for py_path in sorted(tests_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            is_patch_dict = (
                isinstance(func, ast.Attribute) and func.attr == "patch"
            ) or (isinstance(func, ast.Attribute) and func.attr == "dict")
            if not is_patch_dict:
                continue
            arg0 = node.args[0]
            is_sys_mods = (
                isinstance(arg0, ast.Constant) and arg0.value == "sys.modules"
            ) or (
                isinstance(arg0, ast.Attribute)
                and arg0.attr == "modules"
                and isinstance(arg0.value, ast.Name)
                and arg0.value.id == "sys"
            )
            if is_sys_mods:
                offenders.append(
                    f"{py_path.relative_to(tests_root.parent).as_posix()}:{node.lineno}"
                )
            # Also forbid mutating torch.* entries in sys.modules (e.g.
            # monkeypatch.setitem(sys.modules, "torch._inductor.config", fake)):
            # lazy submodule imports capture the fake object in module globals
            # permanently, crashing downstream torch.compile tests in the worker.
            is_torch_sys_mod_mut = (
                isinstance(func, ast.Attribute)
                and func.attr in ("setitem", "delitem")
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Attribute)
                and node.args[0].attr == "modules"
                and isinstance(node.args[0].value, ast.Name)
                and node.args[0].value.id == "sys"
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and (
                    node.args[1].value == "torch"
                    or node.args[1].value.startswith("torch.")
                )
            )
            if is_torch_sys_mod_mut:
                offenders.append(
                    f"{py_path.relative_to(tests_root.parent).as_posix()}:{node.lineno} (torch sys.modules mutation)"
                )
    assert offenders == [], (
        "Never use mock.patch.dict(sys.modules, ...) or mutate torch.* entries in "
        f"sys.modules (patch real module attributes via monkeypatch.setattr instead): {offenders}"
    )
