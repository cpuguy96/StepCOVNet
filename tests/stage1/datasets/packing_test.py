from __future__ import annotations

from stepcovnet.stage1.datasets import packing


def test_pad_length_and_tpu_buckets() -> None:
    buckets = packing.resolve_tpu_pad_buckets(1024)
    assert buckets[-1] == 1024
    assert packing.pad_length(100, 1024) >= 100
    assert packing.pad_length(100, 1024, pad_buckets=buckets) == 384
