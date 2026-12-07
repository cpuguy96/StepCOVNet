from __future__ import annotations

from unittest import mock

import pytest
import torch

from stepcovnet.itgpt.arch_families import common
from stepcovnet.itgpt.trainers import eval_hooks


def test_drop_path_uses_non_persistent_keep_prob_buffer_and_preserves_state_dict() -> (
    None
):
    """DropPath keeps state_dict empty and matches reference stochastic depth math."""
    dp_zero = common.DropPath(0.0)
    dp_a = common.DropPath(0.10)
    dp_b = common.DropPath(0.14)

    assert dp_zero.state_dict() == {}
    assert dp_a.state_dict() == {}
    assert dict(dp_a.named_buffers())["_keep_prob"].item() == pytest.approx(0.90)
    assert dict(dp_b.named_buffers())["_keep_prob"].item() == pytest.approx(0.86)

    x = torch.randn(4, 8, 16)
    dp_a.eval()
    torch.testing.assert_close(dp_a(x), x)

    dp_a.train()
    torch.manual_seed(1234)
    out = dp_a(x)

    torch.manual_seed(1234)
    keep_prob = 1.0 - 0.10
    expected_mask = (torch.rand((4, 1, 1), dtype=torch.float32) < keep_prob).to(
        x.dtype
    ) / keep_prob
    torch.testing.assert_close(out, x * expected_mask)


def test_drop_path_nonzero_rates_share_compiled_graph_without_recompile() -> None:
    """Distinct nonzero DropPath probabilities share one compiled Dynamo graph."""
    dp_a = common.DropPath(0.05)
    dp_b = common.DropPath(0.14)
    dp_a.train()
    dp_b.train()

    recompiles: list[int] = []

    def fn(mod: common.DropPath, x: torch.Tensor) -> torch.Tensor:
        return mod(x)

    try:
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="eager")
        with (
            mock.patch.object(torch, "rand", return_value=torch.full((4, 1, 1), 0.5)),
            torch.no_grad(),
        ):
            x = torch.ones(4, 10, 8)
            out_a = compiled(dp_a, x)
            before_count = torch._dynamo.utils.counters["frames"]["total"]
            out_b = compiled(dp_b, x)
            after_count = torch._dynamo.utils.counters["frames"]["total"]
            recompiles.append(after_count - before_count)

        torch.testing.assert_close(out_a, x / 0.95, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_b, x / 0.86, atol=1e-5, rtol=1e-5)
        assert recompiles == [0]
    finally:
        torch._dynamo.reset()


def test_log_epoch_diagnostics_defers_compiled_cuda_warnings_to_ep3(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Emit [perf-steady] on Ep 2 & 3 while deferring compiled CUDA warnings to Ep 3."""
    warned: set[str] = set()
    cuda_dev = torch.device("cuda", 0)

    eval_hooks.log_epoch_diagnostics(
        epoch_num=2,
        total_epochs=5,
        mean_train_loss=0.25,
        mean_val_loss=0.20,
        slot_f1_log_str=" val_slot_f1=0.7200",
        current_lr=2e-4,
        elapsed=215.0,
        data_s=1.0,
        gpu_s=185.0,
        val_s=29.0,
        steps_per_epoch=70,
        batch_size=4,
        target_device=cuda_dev,
        amp_dtype=torch.bfloat16,
        is_compiled=True,
        peak_gpu_util_pct=88.0,
        peak_mem_util_pct=65.0,
        warned_flags=warned,
    )
    ep2_out = capsys.readouterr().out
    assert "[perf-steady] ep=2 " in ep2_out
    assert "[PERF WARNING]" not in ep2_out

    eval_hooks.log_epoch_diagnostics(
        epoch_num=3,
        total_epochs=5,
        mean_train_loss=0.18,
        mean_val_loss=0.16,
        slot_f1_log_str="",
        current_lr=1.8e-4,
        elapsed=62.0,
        data_s=0.5,
        gpu_s=58.0,
        val_s=3.5,
        steps_per_epoch=70,
        batch_size=4,
        target_device=cuda_dev,
        amp_dtype=torch.bfloat16,
        is_compiled=True,
        peak_gpu_util_pct=99.0,
        peak_mem_util_pct=70.0,
        warned_flags=warned,
    )
    ep3_out = capsys.readouterr().out
    assert "[perf-steady] ep=3 " in ep3_out
    assert "[PERF WARNING]" not in ep3_out

    eval_hooks.log_epoch_diagnostics(
        epoch_num=3,
        total_epochs=5,
        mean_train_loss=0.18,
        mean_val_loss=0.16,
        slot_f1_log_str="",
        current_lr=1.8e-4,
        elapsed=72.0,
        data_s=0.5,
        gpu_s=68.0,
        val_s=3.5,
        steps_per_epoch=70,
        batch_size=4,
        target_device=cuda_dev,
        amp_dtype=torch.bfloat16,
        is_compiled=True,
        peak_gpu_util_pct=99.0,
        peak_mem_util_pct=70.0,
        warned_flags=warned,
    )
    ep3_slow_out = capsys.readouterr().out
    assert "[PERF WARNING] epoch 3: CUDA steady-state GPU time 68.0s > 60.0s" in (
        ep3_slow_out
    )
