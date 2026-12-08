"""Dataset loading, step-audio gathering, and batch samplers for step selection."""

from __future__ import annotations

from stepcovnet.selection.datasets.audio import (
    _SongAudioCache as _SongAudioCache,
)
from stepcovnet.selection.datasets.audio import (
    concat_dual_ssl_arrays as concat_dual_ssl_arrays,
)
from stepcovnet.selection.datasets.audio import (
    corrupt_step_audio as corrupt_step_audio,
)
from stepcovnet.selection.datasets.audio import (
    gather_ddcl_mert_pooled_windows as gather_ddcl_mert_pooled_windows,
)
from stepcovnet.selection.datasets.audio import (
    gather_step_audio_windows as gather_step_audio_windows,
)
from stepcovnet.selection.datasets.aux_features import (
    _aux_cache_key as _aux_cache_key,
)
from stepcovnet.selection.datasets.aux_features import (
    build_aux_features as build_aux_features,
)
from stepcovnet.selection.datasets.aux_features import (
    precompute_selection_aux as precompute_selection_aux,
)
from stepcovnet.selection.datasets.chart import (
    SelectionChart as SelectionChart,
)
from stepcovnet.selection.datasets.chart import (
    chart_sampling_weights as chart_sampling_weights,
)
from stepcovnet.selection.datasets.ddcl_context import (
    _fill_ddcl_future_rhythm as _fill_ddcl_future_rhythm,
)
from stepcovnet.selection.datasets.ddcl_context import (
    _fill_ddcl_history_ctx as _fill_ddcl_history_ctx,
)
from stepcovnet.selection.datasets.ddcl_context import (
    _prepare_ddcl_chart_audio as _prepare_ddcl_chart_audio,
)
from stepcovnet.selection.datasets.ddcl_context import (
    _resolve_ddcl_v3_meta as _resolve_ddcl_v3_meta,
)
from stepcovnet.selection.datasets.ddcl_context import (
    _sample_ddcl_grouped_indices as _sample_ddcl_grouped_indices,
)
from stepcovnet.selection.datasets.ddcl_context import (
    build_ddcl_future_rhythm as build_ddcl_future_rhythm,
)
from stepcovnet.selection.datasets.ddcl_multi_target_batch import (
    _fill_ddcl_multi_target_examples as _fill_ddcl_multi_target_examples,
)
from stepcovnet.selection.datasets.ddcl_multi_target_batch import (
    sample_ddcl_multi_target_batch as sample_ddcl_multi_target_batch,
)
from stepcovnet.selection.datasets.ddcl_step_batch import (
    _fill_ddcl_step_examples as _fill_ddcl_step_examples,
)
from stepcovnet.selection.datasets.ddcl_step_batch import (
    build_ddcl_step_examples as build_ddcl_step_examples,
)
from stepcovnet.selection.datasets.ddcl_step_batch import (
    sample_ddcl_batch as sample_ddcl_batch,
)
from stepcovnet.selection.datasets.loader import (
    _compute_chart_beats as _compute_chart_beats,
)
from stepcovnet.selection.datasets.loader import (
    _filter_index_entries as _filter_index_entries,
)
from stepcovnet.selection.datasets.loader import (
    _limit_songs as _limit_songs,
)
from stepcovnet.selection.datasets.loader import (
    _make_song_audio_loader as _make_song_audio_loader,
)
from stepcovnet.selection.datasets.loader import (
    load_selection_split as load_selection_split,
)
from stepcovnet.selection.datasets.sequence_batch import (
    sample_sequence_batch as sample_sequence_batch,
)
from stepcovnet.selection.datasets.teacher_kd import (
    TeacherChartDistribution as TeacherChartDistribution,
)
from stepcovnet.selection.datasets.teacher_kd import (
    TeacherKdBundle as TeacherKdBundle,
)
from stepcovnet.selection.datasets.teacher_kd import (
    _expand_teacher_probs as _expand_teacher_probs,
)
from stepcovnet.selection.datasets.teacher_kd import (
    gather_teacher_probs as gather_teacher_probs,
)
from stepcovnet.selection.datasets.teacher_kd import (
    load_teacher_kd_bundle as load_teacher_kd_bundle,
)
from stepcovnet.selection.datasets.teacher_kd import (
    slice_teacher_probs as slice_teacher_probs,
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
