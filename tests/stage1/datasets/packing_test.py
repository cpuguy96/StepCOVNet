from __future__ import annotations

import pytest

from stepcovnet.stage1 import constants
from stepcovnet.stage1.datasets import packing


def test_pad_length_and_tpu_buckets() -> None:
    buckets = packing.resolve_tpu_pad_buckets(1024)
    assert buckets[-1] == 1024
    assert packing.pad_length(100, 1024) >= 100
    assert packing.pad_length(100, 1024, pad_buckets=buckets) == 384


def test_pad_length_custom_align_and_validation() -> None:
    assert packing.pad_length(1, 1024, pad_align=32) == 32
    assert packing.pad_length(130, 1024, pad_align=32) == 160
    assert packing.pad_length(160, 1024, pad_align=32) == 160
    assert packing.pad_length(161, 1024, pad_align=32) == 192
    assert packing.pad_length(161, 1024, pad_align=64) == 192
    assert packing.pad_length(193, 1024, pad_align=32) == 224
    assert packing.pad_length(193, 1024, pad_align=64) == 256
    with pytest.raises(ValueError, match="pad_align"):
        packing.pad_length(100, 1024, pad_align=0)


def test_resolve_stage1_pad_align_across_families() -> None:
    for arch in constants.MODEL_ARCHES:
        assert packing.resolve_stage1_pad_align(arch, is_tpu=True) == 64
    assert packing.resolve_stage1_pad_align(constants.MODEL_ARCH_ITGPT) == 64
    assert packing.resolve_stage1_pad_align(constants.MODEL_ARCH_ITGPT_V2) == 64
    for arch in (
        constants.MODEL_ARCH_UNET_DELTANET,
        constants.MODEL_ARCH_UNET_BIGLA,
        constants.MODEL_ARCH_CONFORMER,
        constants.MODEL_ARCH_BIGLA_CONFORMER,
        constants.MODEL_ARCH_DELTANET_CONFORMER,
        constants.MODEL_ARCH_STAGE1_AXIAL_2D,
        constants.MODEL_ARCH_STAGE1_SELECTIVE_SSM,
        constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU,
    ):
        assert packing.resolve_stage1_pad_align(arch) == 32
