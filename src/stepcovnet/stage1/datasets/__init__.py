"""Stage-1 placement datasets, packing, SSL loading, and song-cache prefetching."""

from __future__ import annotations

from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.stage1.datasets import packing, prefetch, random_dataset, ssl_loading
from stepcovnet.stage1.datasets.packing import (
    DELTANET_PAD_ALIGN,
    TPU_STATIC_PAD_BUCKETS,
    compute_subslot_offset_targets,
    pack_chart,
    pack_chart_tensors,
    pack_charts_numpy,
    pack_charts_tensors,
    pad_length,
    resolve_stage1_pad_align,
    resolve_tpu_pad_buckets,
    sample_weight,
)
from stepcovnet.stage1.datasets.prefetch import (
    apply_source_max_weight_caps,
    compute_acoustic_balanced_chart_weights,
    compute_density_subdiv_chart_weights,
    is_lazy_chart,
    is_song_warm,
    resolve_song_prefetch_workers,
    warm_chart_song,
)
from stepcovnet.stage1.datasets.random_dataset import (
    ItgptRandomChartDataset,
    batch_generator,
    build_dataloader,
)
from stepcovnet.stage1.datasets.ssl_loading import (
    load_split_charts,
    resolve_secondary_feature_dim,
    resolve_ssl_feature_layout,
    resolve_tertiary_feature_dim,
)

corrupt_chart_audio = slot48_eval.corrupt_chart_audio
_pack_charts_numpy = pack_charts_numpy
_is_lazy_chart = is_lazy_chart
_warm_chart_song = warm_chart_song
_is_song_warm = is_song_warm
_resolve_song_prefetch_workers = resolve_song_prefetch_workers
_dual_ssl_ssd_cache_path = ssl_loading._dual_ssl_ssd_cache_path
_make_lazy_dual_ssl_loader = ssl_loading._make_lazy_dual_ssl_loader
_load_transient_or_spectral48_array = ssl_loading._load_transient_or_spectral48_array

__all__ = [
    "DELTANET_PAD_ALIGN",
    "ItgptRandomChartDataset",
    "TPU_STATIC_PAD_BUCKETS",
    "apply_source_max_weight_caps",
    "batch_generator",
    "build_dataloader",
    "compute_acoustic_balanced_chart_weights",
    "compute_density_subdiv_chart_weights",
    "compute_subslot_offset_targets",
    "corrupt_chart_audio",
    "is_lazy_chart",
    "is_song_warm",
    "load_split_charts",
    "pack_chart",
    "pack_chart_tensors",
    "pack_charts_numpy",
    "pack_charts_tensors",
    "packing",
    "pad_length",
    "prefetch",
    "random_dataset",
    "resolve_secondary_feature_dim",
    "resolve_song_prefetch_workers",
    "resolve_ssl_feature_layout",
    "resolve_stage1_pad_align",
    "resolve_tertiary_feature_dim",
    "resolve_tpu_pad_buckets",
    "sample_weight",
    "ssl_loading",
    "warm_chart_song",
]
