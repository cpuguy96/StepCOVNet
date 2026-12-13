from __future__ import annotations

import inspect

from stepcovnet.stacking.meta_stacker_training import loop


def test_train_meta_stacker_fold_signature() -> None:
    sig = inspect.signature(loop.train_meta_stacker_fold)
    assert "train_items" in sig.parameters
    assert "val_items" in sig.parameters
