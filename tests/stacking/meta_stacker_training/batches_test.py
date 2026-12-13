from __future__ import annotations

import inspect

from stepcovnet.stacking.meta_stacker_training import batches


def test_batch_packing_entrypoints_exposed() -> None:
    assert callable(batches.pack_meta_stacker_batches)
    assert callable(batches.pack_gpu_batches)
    sig = inspect.signature(batches.pack_meta_stacker_batches)
    assert "items" in sig.parameters
