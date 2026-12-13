from __future__ import annotations

import inspect

from stepcovnet.stage1.datasets import random_dataset


def test_random_dataset_and_loader_exports() -> None:
    assert callable(random_dataset.build_dataloader)
    assert callable(random_dataset.batch_generator)
    sig = inspect.signature(random_dataset.ItgptRandomChartDataset.__init__)
    assert "charts" in sig.parameters
