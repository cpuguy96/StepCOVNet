"""Shared PyTorch neural network building blocks used across Stage-1 and Stage-2."""

from __future__ import annotations

from stepcovnet.nn.deltanet import (
    ChunkedGatedDeltaNet,
    bidirectional_gated_deltanet_forward,
    gated_deltanet_recurrent_ref,
)
from stepcovnet.nn.gla import (
    ChunkedGatedLinearAttention,
    bidirectional_chunked_gla_forward,
)
from stepcovnet.nn.norms import ItgptRmsNorm, RmsNorm
from stepcovnet.nn.transformer import (
    ItgptEncoderBlock,
    ItgptFFN,
    ItgptMultiHeadSelfAttention,
    ItgptNormlessEncoderBlock,
)

__all__ = [
    "ChunkedGatedDeltaNet",
    "ChunkedGatedLinearAttention",
    "ItgptEncoderBlock",
    "ItgptFFN",
    "ItgptMultiHeadSelfAttention",
    "ItgptNormlessEncoderBlock",
    "ItgptRmsNorm",
    "RmsNorm",
    "bidirectional_chunked_gla_forward",
    "bidirectional_gated_deltanet_forward",
    "gated_deltanet_recurrent_ref",
]
