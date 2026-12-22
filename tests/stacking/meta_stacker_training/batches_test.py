from __future__ import annotations

import inspect

import numpy as np
import torch

from stepcovnet.stacking.meta_stacker_training import batches
from stepcovnet.stage2 import constants


def _make_item(n_steps: int, *, with_tw: bool = True) -> dict[str, np.ndarray]:
    k_val, f_cand, f_step = 4, 6, 5
    item: dict[str, np.ndarray] = {
        "base_lp_topk": np.zeros((n_steps, k_val), dtype=np.float32),
        "cand_xf": np.zeros((n_steps, k_val, f_cand), dtype=np.float32),
        "step_xf": np.zeros((n_steps, f_step), dtype=np.float32),
        "cand_valid": np.ones((n_steps, k_val), dtype=bool),
        "base_lp_full": np.zeros(
            (n_steps, constants.N_ARROW_CLASSES), dtype=np.float32
        ),
        "top_idx": np.zeros((n_steps, k_val), dtype=np.int64),
        "targets": np.full((n_steps,), 64, dtype=np.int64),
    }
    if with_tw:
        item["traj_weights"] = np.ones((n_steps,), dtype=np.float32)
    return item


def test_batch_packing_entrypoints_exposed() -> None:
    assert callable(batches.pack_meta_stacker_batches)
    assert callable(batches.pack_gpu_batches)
    sig = inspect.signature(batches.pack_meta_stacker_batches)
    assert "items" in sig.parameters


def test_pack_meta_stacker_gpu_and_val_batches_incl_empty() -> None:
    dev = torch.device("cpu")
    items = [_make_item(3, with_tw=True), _make_item(1, with_tw=False)]
    packed = batches.pack_meta_stacker_batches(
        items, top_k=4, f_cand=6, f_step=5, eff_bs=2, device=dev
    )
    assert len(packed) == 1
    assert packed[0][0].shape == (2, 3, 4)

    gpu_items = [
        batches.item_to_device_tensors(_make_item(0), device=dev),
        batches.item_to_device_tensors(_make_item(2), device=dev),
    ]
    gpacked = batches.pack_gpu_batches(
        gpu_items, top_k=4, f_cand=6, f_step=5, eff_bs=2, device=dev
    )
    assert len(gpacked) == 1
    assert gpacked[0][6][0].tolist() == [-100, -100]

    assert batches.pack_val_batches([], top_k=4, f_cand=6, f_step=5, device=dev) == []
    val_packed = batches.pack_val_batches(
        [_make_item(0), _make_item(2)], top_k=4, f_cand=6, f_step=5, device=dev
    )
    assert len(val_packed) == 1
    assert val_packed[0][6] == [(0, 0), (1, 2)]
