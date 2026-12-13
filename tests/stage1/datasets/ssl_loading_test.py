from __future__ import annotations

from stepcovnet.stage1 import config
from stepcovnet.stage1.datasets import ssl_loading


def test_resolve_secondary_and_tertiary_feature_dims() -> None:
    cfg = config.ItgptDatasetConfig(training_index_path="idx.json")
    assert ssl_loading.resolve_secondary_feature_dim([], cfg) == 0
    assert ssl_loading.resolve_tertiary_feature_dim([], cfg) == 0
