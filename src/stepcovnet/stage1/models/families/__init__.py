"""Orthogonal Stage-1 placement model families with mask-safe audio context."""

from __future__ import annotations

from stepcovnet.stage1.models.families import (
    attention_blocks,
    axial2d,
    base_model,
    common,
    conformer_blocks,
    conformer_families,
    itgpt_v2,
    registry,
    selective_ssm,
    ssm_ops,
    subbeat_encoder,
    unet_bigru,
    unet_hybrid,
)
from stepcovnet.stage1.models.families.attention_blocks import (
    AdaLNZeroTransformerBlock,
    MaskedHierarchicalAttnBlock,
    MaskedMultiHeadSelfAttention,
)
from stepcovnet.stage1.models.families.axial2d import (
    Axial2DBlock,
    LocalGridWindowAttention,
    PhaseAlignedBarConv,
    Stage1Axial2DNet,
)
from stepcovnet.stage1.models.families.base_model import BaseStage1PlacementModel
from stepcovnet.stage1.models.families.common import (
    ARCH_BIGLA_CONFORMER,
    ARCH_CONFORMER,
    ARCH_DELTANET_CONFORMER,
    ARCH_ITGPT_V2,
    ARCH_STAGE1_AXIAL_2D,
    ARCH_STAGE1_SELECTIVE_SSM,
    ARCH_SUBBEAT_UNET_BIGRU,
    ARCH_UNET_BIGLA,
    ARCH_UNET_DELTANET,
    SUPPORTED_ARCHES,
    DropPath,
    MaskedConvHead,
    MaskedDilatedConvBlock,
    ScalarCondEncoder,
    ZeroInitFiLM,
    build_sdpa_mask,
    depthwise_conv1d,
    expand_beat_mask,
    fp32_linear,
    init_linear_or_conv,
)
from stepcovnet.stage1.models.families.conformer_blocks import (
    AdaLNZeroBiDeltaBlock,
    AdaLNZeroBiGLABlock,
    AdaLNZeroConformerBlock,
    BaseAdaLNZeroBiConformerBlock,
    ConformerConvModule,
    build_bigla_conformer_blocks,
)
from stepcovnet.stage1.models.families.conformer_families import (
    BaseConformerFamily,
    Stage1BiGLAConformer,
    Stage1Conformer,
    Stage1DeltaConformer,
)
from stepcovnet.stage1.models.families.itgpt_v2 import ItgptPlacementV2
from stepcovnet.stage1.models.families.registry import (
    ARCH_REGISTRY,
    STAGE1_ARCH_FAMILIES,
    build_arch_model,
)
from stepcovnet.stage1.models.families.selective_ssm import (
    AdaLNZeroBiSSMBlock,
    Stage1SelectiveSSM,
)
from stepcovnet.stage1.models.families.ssm_ops import (
    SelectiveSSM,
    bidirectional_selective_ssm_forward,
    chunked_diagonal_ssm_scan,
    selective_ssm_recurrent_ref,
)
from stepcovnet.stage1.models.families.subbeat_encoder import (
    SubBeatSkipHead,
    TransientSubBeatEncoder,
)
from stepcovnet.stage1.models.families.unet_bigru import (
    BaseSubBeatUNetFamily,
    Stage1SubBeatUNetBiGRU,
)
from stepcovnet.stage1.models.families.unet_hybrid import (
    BaseHybridUNetMixer,
    Stage1HybridUNetBiGLA,
    Stage1HybridUNetDeltaNet,
)

# Legacy private aliases preserved outside __all__ for existing internal callers/tests.
_init_linear_or_conv = common.init_linear_or_conv
_fp32_linear = common.fp32_linear
_depthwise_conv1d = common.depthwise_conv1d
_expand_beat_mask = common.expand_beat_mask
_build_sdpa_mask = common.build_sdpa_mask
_ScalarCondEncoder = common.ScalarCondEncoder
_ZeroInitFiLM = common.ZeroInitFiLM
_MaskedDilatedConvBlock = common.MaskedDilatedConvBlock
_MaskedConvHead = common.MaskedConvHead
_TransientSubBeatEncoder = subbeat_encoder.TransientSubBeatEncoder
_SubBeatSkipHead = subbeat_encoder.SubBeatSkipHead
_MaskedMultiHeadSelfAttention = attention_blocks.MaskedMultiHeadSelfAttention
_MaskedHierarchicalAttnBlock = attention_blocks.MaskedHierarchicalAttnBlock
_AdaLNZeroTransformerBlock = attention_blocks.AdaLNZeroTransformerBlock
_ConformerConvModule = conformer_blocks.ConformerConvModule
_AdaLNZeroConformerBlock = conformer_blocks.AdaLNZeroConformerBlock
_BaseAdaLNZeroBiConformerBlock = conformer_blocks.BaseAdaLNZeroBiConformerBlock
_AdaLNZeroBiGLABlock = conformer_blocks.AdaLNZeroBiGLABlock
_AdaLNZeroBiDeltaBlock = conformer_blocks.AdaLNZeroBiDeltaBlock
_build_bigla_conformer_blocks = conformer_blocks.build_bigla_conformer_blocks
_BaseStage1PlacementModel = base_model.BaseStage1PlacementModel
_BaseSubBeatUNetFamily = unet_bigru.BaseSubBeatUNetFamily
_BaseHybridUNetMixer = unet_hybrid.BaseHybridUNetMixer
_BaseConformerFamily = conformer_families.BaseConformerFamily
_LocalGridWindowAttention = axial2d.LocalGridWindowAttention
_PhaseAlignedBarConv = axial2d.PhaseAlignedBarConv
_Axial2DBlock = axial2d.Axial2DBlock
_chunked_diagonal_ssm_scan = ssm_ops.chunked_diagonal_ssm_scan
_SelectiveSSM = ssm_ops.SelectiveSSM
_bidirectional_selective_ssm_forward = ssm_ops.bidirectional_selective_ssm_forward
_AdaLNZeroBiSSMBlock = selective_ssm.AdaLNZeroBiSSMBlock

__all__ = [
    "common",
    "subbeat_encoder",
    "attention_blocks",
    "conformer_blocks",
    "base_model",
    "itgpt_v2",
    "unet_bigru",
    "unet_hybrid",
    "conformer_families",
    "axial2d",
    "ssm_ops",
    "selective_ssm",
    "registry",
    "init_linear_or_conv",
    "ARCH_ITGPT_V2",
    "ARCH_SUBBEAT_UNET_BIGRU",
    "ARCH_CONFORMER",
    "ARCH_BIGLA_CONFORMER",
    "ARCH_DELTANET_CONFORMER",
    "ARCH_UNET_BIGLA",
    "ARCH_UNET_DELTANET",
    "ARCH_STAGE1_AXIAL_2D",
    "ARCH_STAGE1_SELECTIVE_SSM",
    "SUPPORTED_ARCHES",
    "fp32_linear",
    "depthwise_conv1d",
    "expand_beat_mask",
    "build_sdpa_mask",
    "DropPath",
    "ScalarCondEncoder",
    "ZeroInitFiLM",
    "MaskedDilatedConvBlock",
    "MaskedConvHead",
    "TransientSubBeatEncoder",
    "SubBeatSkipHead",
    "MaskedMultiHeadSelfAttention",
    "MaskedHierarchicalAttnBlock",
    "AdaLNZeroTransformerBlock",
    "ConformerConvModule",
    "AdaLNZeroConformerBlock",
    "BaseAdaLNZeroBiConformerBlock",
    "AdaLNZeroBiGLABlock",
    "AdaLNZeroBiDeltaBlock",
    "build_bigla_conformer_blocks",
    "BaseStage1PlacementModel",
    "ItgptPlacementV2",
    "BaseSubBeatUNetFamily",
    "Stage1SubBeatUNetBiGRU",
    "BaseHybridUNetMixer",
    "Stage1HybridUNetBiGLA",
    "Stage1HybridUNetDeltaNet",
    "BaseConformerFamily",
    "Stage1Conformer",
    "Stage1BiGLAConformer",
    "Stage1DeltaConformer",
    "LocalGridWindowAttention",
    "PhaseAlignedBarConv",
    "Axial2DBlock",
    "Stage1Axial2DNet",
    "selective_ssm_recurrent_ref",
    "chunked_diagonal_ssm_scan",
    "SelectiveSSM",
    "bidirectional_selective_ssm_forward",
    "AdaLNZeroBiSSMBlock",
    "Stage1SelectiveSSM",
    "ARCH_REGISTRY",
    "STAGE1_ARCH_FAMILIES",
    "build_arch_model",
]
