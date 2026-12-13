"""Dataset loading, step-audio gathering, and batch samplers for step selection."""

from __future__ import annotations

from stepcovnet.stage2.datasets.audio import (
    _SongAudioCache as _SongAudioCache,
)
from stepcovnet.stage2.datasets.audio import (
    concat_dual_ssl_arrays,
    corrupt_step_audio,
    gather_ddcl_mert_pooled_windows,
    gather_step_audio_windows,
)
from stepcovnet.stage2.datasets.aux_features import (
    _aux_cache_key as _aux_cache_key,
)
from stepcovnet.stage2.datasets.aux_features import (
    build_aux_features,
    precompute_selection_aux,
)
from stepcovnet.stage2.datasets.chart import SelectionChart, chart_sampling_weights
from stepcovnet.stage2.datasets.ddcl_context import (
    _fill_ddcl_future_rhythm as _fill_ddcl_future_rhythm,
)
from stepcovnet.stage2.datasets.ddcl_context import (
    _fill_ddcl_history_ctx as _fill_ddcl_history_ctx,
)
from stepcovnet.stage2.datasets.ddcl_context import (
    _prepare_ddcl_chart_audio as _prepare_ddcl_chart_audio,
)
from stepcovnet.stage2.datasets.ddcl_context import (
    _resolve_ddcl_v3_meta as _resolve_ddcl_v3_meta,
)
from stepcovnet.stage2.datasets.ddcl_context import (
    _sample_ddcl_grouped_indices as _sample_ddcl_grouped_indices,
)
from stepcovnet.stage2.datasets.ddcl_context import (
    build_ddcl_future_rhythm,
)
from stepcovnet.stage2.datasets.ddcl_multi_target_batch import (
    _fill_ddcl_multi_target_examples as _fill_ddcl_multi_target_examples,
)
from stepcovnet.stage2.datasets.ddcl_multi_target_batch import (
    sample_ddcl_multi_target_batch,
)
from stepcovnet.stage2.datasets.ddcl_step_batch import (
    _fill_ddcl_step_examples as _fill_ddcl_step_examples,
)
from stepcovnet.stage2.datasets.ddcl_step_batch import (
    build_ddcl_step_examples,
    sample_ddcl_batch,
)
from stepcovnet.stage2.datasets.loader import (
    _compute_chart_beats as _compute_chart_beats,
)
from stepcovnet.stage2.datasets.loader import (
    _filter_index_entries as _filter_index_entries,
)
from stepcovnet.stage2.datasets.loader import (
    _limit_songs as _limit_songs,
)
from stepcovnet.stage2.datasets.loader import (
    _make_song_audio_loader as _make_song_audio_loader,
)
from stepcovnet.stage2.datasets.loader import (
    load_selection_split,
)
from stepcovnet.stage2.datasets.sequence_batch import sample_sequence_batch
from stepcovnet.stage2.datasets.teacher_kd import (
    TeacherChartDistribution,
    TeacherKdBundle,
    gather_teacher_probs,
    load_teacher_kd_bundle,
    slice_teacher_probs,
)
from stepcovnet.stage2.datasets.teacher_kd import (
    _expand_teacher_probs as _expand_teacher_probs,
)

__all__ = [
    "SelectionChart",
    "TeacherChartDistribution",
    "TeacherKdBundle",
    "build_aux_features",
    "build_ddcl_future_rhythm",
    "build_ddcl_step_examples",
    "chart_sampling_weights",
    "concat_dual_ssl_arrays",
    "corrupt_step_audio",
    "gather_ddcl_mert_pooled_windows",
    "gather_step_audio_windows",
    "gather_teacher_probs",
    "load_selection_split",
    "load_teacher_kd_bundle",
    "precompute_selection_aux",
    "sample_ddcl_batch",
    "sample_ddcl_multi_target_batch",
    "sample_sequence_batch",
    "slice_teacher_probs",
]
