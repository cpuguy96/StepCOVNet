"""4th and 5th selection model families: GLA Hybrid and K4 Regular-Rep GLA.

Provides:
- :class:`K4EquivariantLinear`: Exact Klein-4 regular-representation layer.
- :class:`K4EquivariantHead`: Orbit-shared 256-class output head with exact
  Klein-4 stabilizer averaging (100 orbits -> ~2.56x head parameter sharing).
- :class:`ChunkedGatedLinearAttention`: Pure-PyTorch chunked GLA (Yang et al.,
  ICML 2024) using midpoint-anchored ``2D`` matmuls, non-positive ``logsigmoid``
  gates, max 5D tensors, and ``float32`` state scans (CPU/CUDA/TPU ``bf16`` safe).
- :class:`LocalCausalAttentionBlock`: Sliding-window causal self-attention +
  FiLM + SiLU FFN block.
- :class:`GlaHybridSelectionModel`: 2:1 GLA/LocalAttn sequence selection model
  matching the :class:`stepcovnet.selection.models.ItgptSelectionModel` forward
  contract cleanly with ``BiAudio``, ``MotifV3``, and ``FullSongCausalMemory``.
- :class:`K4StreamGlaSelectionModel`: 5th orthogonal family operating on 4
  exact Klein-4 regular-representation streams ``(B, L, 4, D_g)`` with
  cross-stream :class:`K4EquivariantLinear` FFNs and :class:`K4EquivariantHead`.
"""

from __future__ import annotations

from stepcovnet.selection.gla_model.base import (
    _BaseGlaSelectionModel as _BaseGlaSelectionModel,
)
from stepcovnet.selection.gla_model.blocks import (
    LocalCausalAttentionBlock as LocalCausalAttentionBlock,
)
from stepcovnet.selection.gla_model.blocks import (
    _CausalHybridBlock as _CausalHybridBlock,
)
from stepcovnet.selection.gla_model.blocks import (
    _K4HybridBlock as _K4HybridBlock,
)
from stepcovnet.selection.gla_model.blocks import (
    _LocalCausalAttention as _LocalCausalAttention,
)
from stepcovnet.selection.gla_model.blocks import (
    _resolve_divisor_heads as _resolve_divisor_heads,
)
from stepcovnet.selection.gla_model.blocks import (
    build_aux_k4_perm_table as build_aux_k4_perm_table,
)
from stepcovnet.selection.gla_model.blocks import (
    build_cand_k4_perm_table as build_cand_k4_perm_table,
)
from stepcovnet.selection.gla_model.hybrid import (
    GlaHybridSelectionModel as GlaHybridSelectionModel,
)
from stepcovnet.selection.gla_model.k4_stream import (
    K4StreamGlaSelectionModel as K4StreamGlaSelectionModel,
)
from stepcovnet.selection.gla_model.layers import (
    ChunkedGatedLinearAttention as ChunkedGatedLinearAttention,
)
from stepcovnet.selection.gla_model.layers import (
    K4EquivariantHead as K4EquivariantHead,
)
from stepcovnet.selection.gla_model.layers import (
    K4EquivariantLinear as K4EquivariantLinear,
)
from stepcovnet.selection.gla_model.layers import (
    _chunked_gla_scan as _chunked_gla_scan,
)
from stepcovnet.selection.gla_model.layers import (
    bidirectional_chunked_gla_forward as bidirectional_chunked_gla_forward,
)

__all__ = [
    "ChunkedGatedLinearAttention",
    "GlaHybridSelectionModel",
    "K4EquivariantHead",
    "K4EquivariantLinear",
    "K4StreamGlaSelectionModel",
    "LocalCausalAttentionBlock",
    "_BaseGlaSelectionModel",
    "_CausalHybridBlock",
    "_K4HybridBlock",
    "_LocalCausalAttention",
    "_chunked_gla_scan",
    "_resolve_divisor_heads",
    "bidirectional_chunked_gla_forward",
    "build_aux_k4_perm_table",
    "build_cand_k4_perm_table",
]
