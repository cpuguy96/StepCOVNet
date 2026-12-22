from __future__ import annotations

import pytest

from stepcovnet.slot48 import dataset_config


def test_ddcl_dataset_config_normalizes_and_validates() -> None:
    cfg = dataset_config.DdclDatasetConfig(
        training_index_path="idx.json",
        include_bundles=["  fraxtil  "],
        exclude_difficulties=[" Edit "],
        extra_sources=[["extra.json", ""]],
    )
    assert cfg.include_bundles == ["fraxtil"]
    assert cfg.exclude_difficulties == ["edit"]
    assert cfg.extra_sources == [["extra.json", ""]]


def test_ddcl_dataset_config_rejects_bad_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        dataset_config.DdclDatasetConfig(training_index_path="idx.json", batch_size=0)


def test_ddcl_dataset_config_allows_empty_struct_bar_suffix() -> None:
    cfg = dataset_config.DdclDatasetConfig(
        training_index_path="idx.json",
        struct_bar_cache_suffix="",
    )
    assert cfg.struct_bar_cache_suffix == ""
