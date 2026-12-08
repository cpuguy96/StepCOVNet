from __future__ import annotations

from unittest import mock

import torch

from stepcovnet.e2e_eval import stage2_packing


def test_should_compile_step_inductor_ensemble_break_even() -> None:
    """Break-even scales with ``ensemble_size`` while keeping single-model & tiny batches eager."""
    # Single-model requires >= 4096 steps when total_steps is provided.
    assert not stage2_packing.should_compile_step_inductor(
        1024, 3, ensemble_size=1, total_steps=2453
    )
    assert stage2_packing.should_compile_step_inductor(
        1024, 4, ensemble_size=1, total_steps=4096
    )
    # 10-model OOD L=1024 (2453 * 4 = 9812 >= 8192) compiles; L=1536 singleton stays eager.
    assert stage2_packing.should_compile_step_inductor(
        1024, 3, ensemble_size=10, total_steps=2453
    )
    assert not stage2_packing.should_compile_step_inductor(
        1024, 3, ensemble_size=10, total_steps=2000
    )
    assert not stage2_packing.should_compile_step_inductor(
        1536, 1, ensemble_size=10, total_steps=1535
    )


def test_resolve_stage2_batch_size_supports_bucket_24() -> None:
    """Auto Stage-2 batch size uses 24 for 17..24 charts on >= 7.5 GiB CUDA."""
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(
            torch.cuda, "mem_get_info", return_value=(7 * 1024**3, 8 * 1024**3)
        ),
    ):
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 16) == 16
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 20) == 24
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 24) == 24
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 25) == 32
