"""PyTorch step selection models: DDC LSTM, DDCL ConvLSTM, and ITGPT Transformer."""

from __future__ import annotations

from stepcovnet import runtime  # noqa: F401
from stepcovnet.stage2.models.baselines.ddc import DdcSelectionModel
from stepcovnet.stage2.models.baselines.ddcl import DdclSelectionModel
from stepcovnet.stage2.models.baselines.ddcl_branches import (
    BidirectionalAudioRhythmEncoder,
)
from stepcovnet.stage2.models.baselines.ddcl_branches import (
    _DdclFutureRhythmBranch as _DdclFutureRhythmBranch,
)
from stepcovnet.stage2.models.baselines.ddcl_branches import (
    _DdclStepCnnEncoder as _DdclStepCnnEncoder,
)
from stepcovnet.stage2.models.baselines.ddcl_branches import (
    _DdclStepMelBranch as _DdclStepMelBranch,
)
from stepcovnet.stage2.models.baselines.ddcl_branches import (
    _DdclStepMertBranch as _DdclStepMertBranch,
)
from stepcovnet.stage2.models.baselines.ddcl_branches import (
    _precompute_ddcl_audio_features as _precompute_ddcl_audio_features,
)
from stepcovnet.stage2.models.baselines.itgpt import ItgptSelectionModel
from stepcovnet.stage2.models.baselines.itgpt_attention import (
    _CrossAttentionBlock as _CrossAttentionBlock,
)
from stepcovnet.stage2.models.baselines.itgpt_attention import (
    _t5_relative_position_bucket as _t5_relative_position_bucket,
)
from stepcovnet.stage2.models.baselines.itgpt_attention import (
    _tpu_or_sdpa_attention as _tpu_or_sdpa_attention,
)
from stepcovnet.stage2.models.baselines.itgpt_attention import (
    static_kv_step_attention as static_kv_step_attention,
)
from stepcovnet.stage2.models.baselines.itgpt_audio import (
    CosineResidualVectorQuantizer,
    ItgptSelectionAudioEncoder,
)
from stepcovnet.stage2.models.baselines.itgpt_audio import (
    _AttentionPool as _AttentionPool,
)
from stepcovnet.stage2.models.baselines.itgpt_blocks import (
    _RHYTHM_BUCKET_BOUNDARIES as _RHYTHM_BUCKET_BOUNDARIES,
)
from stepcovnet.stage2.models.baselines.itgpt_blocks import (
    _BucketedAuxEncoder as _BucketedAuxEncoder,
)
from stepcovnet.stage2.models.baselines.itgpt_blocks import (
    _FiLMLayer as _FiLMLayer,
)
from stepcovnet.stage2.models.baselines.itgpt_blocks import (
    _FiLMTransformerBlock as _FiLMTransformerBlock,
)
from stepcovnet.stage2.models.causal_memory import FullSongCausalMemoryHead
from stepcovnet.stage2.models.common import (
    _init_module as _init_module,
)
from stepcovnet.stage2.models.common import (
    _make_arrow_head as _make_arrow_head,
)
from stepcovnet.stage2.models.common import (
    _match_audio_dtype as _match_audio_dtype,
)
from stepcovnet.stage2.models.common import (
    _run_lstm as _run_lstm,
)
from stepcovnet.stage2.models.common import (
    _select_step_slice as _select_step_slice,
)
from stepcovnet.stage2.models.common import (
    _slice_mem_state as _slice_mem_state,
)
from stepcovnet.stage2.models.factory import (
    build_selection_model,
    is_attention_seq_model,
    is_selection_checkpoint,
    load_selection_checkpoint,
    save_selection_checkpoint,
)
from stepcovnet.stage2.models.motif_v3_head import MotifV3CandidateHead
from stepcovnet.stage2.models.seq_base import (
    _BaseSeqSelectionModel as _BaseSeqSelectionModel,
)

__all__ = [
    "BidirectionalAudioRhythmEncoder",
    "CosineResidualVectorQuantizer",
    "DdcSelectionModel",
    "DdclSelectionModel",
    "FullSongCausalMemoryHead",
    "ItgptSelectionAudioEncoder",
    "ItgptSelectionModel",
    "MotifV3CandidateHead",
    "build_selection_model",
    "is_attention_seq_model",
    "is_selection_checkpoint",
    "load_selection_checkpoint",
    "save_selection_checkpoint",
]
