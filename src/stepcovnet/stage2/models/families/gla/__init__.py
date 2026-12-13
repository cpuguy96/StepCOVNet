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
  matching the :class:`stepcovnet.stage2.models.ItgptSelectionModel` forward
  contract cleanly with ``BiAudio``, ``MotifV3``, and ``FullSongCausalMemory``.
- :class:`K4StreamGlaSelectionModel`: 5th orthogonal family operating on 4
  exact Klein-4 regular-representation streams ``(B, L, 4, D_g)`` with
  cross-stream :class:`K4EquivariantLinear` FFNs and :class:`K4EquivariantHead`.
"""

from __future__ import annotations

from stepcovnet.stage2.models.families.gla.base import (
    _BaseGlaSelectionModel as _BaseGlaSelectionModel,
)
from stepcovnet.stage2.models.families.gla.blocks import (
    LocalCausalAttentionBlock,
    build_aux_k4_perm_table,
    build_cand_k4_perm_table,
)
from stepcovnet.stage2.models.families.gla.blocks import (
    _CausalHybridBlock as _CausalHybridBlock,
)
from stepcovnet.stage2.models.families.gla.blocks import (
    _K4HybridBlock as _K4HybridBlock,
)
from stepcovnet.stage2.models.families.gla.blocks import (
    _LocalCausalAttention as _LocalCausalAttention,
)
from stepcovnet.stage2.models.families.gla.blocks import (
    _resolve_divisor_heads as _resolve_divisor_heads,
)
from stepcovnet.stage2.models.families.gla.hybrid import GlaHybridSelectionModel
from stepcovnet.stage2.models.families.gla.k4_stream import K4StreamGlaSelectionModel
from stepcovnet.stage2.models.families.gla.layers import (
    ChunkedGatedLinearAttention,
    K4EquivariantHead,
    K4EquivariantLinear,
    K4EquivariantPanelRollHead,
    bidirectional_chunked_gla_forward,
)
from stepcovnet.stage2.models.families.gla.layers import (
    _chunked_gla_scan as _chunked_gla_scan,
)

__all__ = [
    "ChunkedGatedLinearAttention",
    "GlaHybridSelectionModel",
    "K4EquivariantHead",
    "K4EquivariantLinear",
    "K4EquivariantPanelRollHead",
    "K4StreamGlaSelectionModel",
    "LocalCausalAttentionBlock",
    "bidirectional_chunked_gla_forward",
    "build_aux_k4_perm_table",
    "build_cand_k4_perm_table",
]
