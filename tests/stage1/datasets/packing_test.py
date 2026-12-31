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


def test_pad_length_bucket_ceiling_and_subslot_edge_cases() -> None:
    import numpy as np

    from stepcovnet.dataset_prep import models as prep_models
    from stepcovnet.slot48 import datasets as ddcl_datasets

    assert packing.pad_length(100, 1024, pad_buckets=[16, 32]) == 32
    assert packing.pad_length(100, 1024, pad_buckets=[0]) == 128

    slots = np.zeros((4, 48), dtype=np.float32)
    base = ddcl_datasets.DdclChart(
        song_key="p/s",
        difficulty="easy",
        meter=5,
        beat_audio=np.zeros((4, 4, 4), dtype=np.float16),
        stream=np.full((4, 2), 120.0, dtype=np.float32),
        slots=slots,
        memlen=0,
        offset_sec=0.0,
        bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        gt_times_sec=np.array([100.0], dtype=np.float64),  # out of range
    )
    assert packing.compute_subslot_offset_targets(base).sum() == 0.0

    # In-range onset on inactive slot (pos_mask all False)
    inactive = ddcl_datasets.DdclChart(
        song_key="p/s2",
        difficulty="easy",
        meter=5,
        beat_audio=np.zeros((4, 4, 4), dtype=np.float16),
        stream=np.full((4, 2), 120.0, dtype=np.float32),
        slots=slots,
        memlen=0,
        offset_sec=0.0,
        bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        gt_times_sec=np.array([0.0], dtype=np.float64),
    )
    assert packing.compute_subslot_offset_targets(inactive).sum() == 0.0

    # Empty beats returned from times_to_beats_array
    from unittest import mock

    with mock.patch.object(
        packing.ddcl_slots,
        "times_to_beats_array",
        return_value=np.empty((0,), dtype=np.float64),
        autospec=True,
    ):
        assert packing.compute_subslot_offset_targets(inactive).sum() == 0.0


def test_pack_charts_validation_optional_sidecars_and_errors() -> None:
    import concurrent.futures
    import dataclasses

    import numpy as np
    import torch

    from stepcovnet.slot48 import datasets as ddcl_datasets

    base = ddcl_datasets.DdclChart(
        song_key="p/a",
        difficulty="hard",
        meter=8,
        beat_audio=np.ones((4, 4, 4), dtype=np.float16),
        stream=np.full((4, 2), 120.0, dtype=np.float32),
        slots=np.zeros((4, 48), dtype=np.float32),
        memlen=0,
    )
    with pytest.raises(ValueError, match="charts must be non-empty"):
        packing.pack_charts_numpy([], max_beats=64)
    with pytest.raises(ValueError, match="difficulty_source"):
        packing.pack_charts_numpy([base], max_beats=64, difficulty_source="bad")
    with pytest.raises(ValueError, match="teacher_probs length"):
        packing.pack_charts_numpy([base], max_beats=64, teacher_probs=[])

    zero_ch = dataclasses.replace(
        base,
        beat_audio=np.empty((0, 4, 4), dtype=np.float16),
        stream=np.empty((0, 2), dtype=np.float32),
        slots=np.empty((0, 48), dtype=np.float32),
    )
    tr_ok = np.ones((4, 4, 3), dtype=np.float32)
    tr_empty = np.empty((0, 4, 3), dtype=np.float32)
    sb_ok = np.ones((4, 5), dtype=np.float32)
    sb_empty = np.empty((0, 5), dtype=np.float32)
    hd_ok = np.full((4, 48), 2, dtype=np.int64)
    c_full = dataclasses.replace(
        base,
        transient_features=tr_ok,
        struct_bar=sb_ok,
        hold_dur_slots=hd_ok,
    )
    c_empty_sc = dataclasses.replace(
        base,
        transient_features=tr_empty,
        struct_bar=sb_empty,
    )
    inp, _, _, hold_t = packing.pack_charts_numpy(
        [c_full, c_empty_sc, zero_ch],
        max_beats=64,
        include_hold_targets=True,
        include_hold_context_targets=True,
        include_hold_dur_targets=True,
        teacher_probs=[None, np.empty((0, 48), dtype=np.float16), None],
    )
    assert "_hold_dur_targets" in inp
    assert hold_t.shape[-1] == 4
    assert int(inp["_hold_dur_targets"][0, 0, 0]) == 2

    # struct_bar shape mismatch
    c_bad_sb = dataclasses.replace(base, struct_bar=np.ones((4, 7), dtype=np.float32))
    with pytest.raises(ValueError, match="struct_bar shape"):
        packing.pack_charts_numpy([c_full, c_bad_sb], max_beats=64)

    # Parallel audio copy with a 0-beat chart and a full-length chart
    c_big1 = dataclasses.replace(
        base, beat_audio=np.ones((64, 48, 3072), dtype=np.float16)
    )
    c_big0 = dataclasses.replace(
        base,
        beat_audio=np.empty((0, 48, 3072), dtype=np.float16),
        stream=np.empty((0, 2), dtype=np.float32),
        slots=np.empty((0, 48), dtype=np.float32),
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        par_inp, _, _ = packing.pack_charts_numpy(
            [c_big1, c_big0], max_beats=64, padded_beats=64, copy_executor=pool
        )
    assert par_inp["audio"].shape == (2, 64, 48, 3072)

    # Non-contiguous tensor audio_buffer falls through cleanly
    nc_buf = torch.zeros((4, 16), dtype=torch.uint8).t()
    assert not nc_buf.is_contiguous()
    inp_t, _, _ = packing.pack_charts_tensors([base], max_beats=64, audio_buffer=nc_buf)
    assert inp_t["audio"].shape == (1, 64, 4, 4)


def test_pack_charts_numpy_resolves_lazy_transient_once_per_chart() -> None:
    import numpy as np

    from stepcovnet.slot48 import datasets as ddcl_datasets

    calls = [0, 0]
    tr_a = np.full((4, 48, 4), 1.0, dtype=np.float16)
    tr_b = np.full((4, 48, 4), 2.0, dtype=np.float16)

    def _mk_chart(idx: int, arr: np.ndarray) -> ddcl_datasets.DdclChart:
        def _loader() -> np.ndarray:
            calls[idx] += 1
            return arr

        return ddcl_datasets.DdclChart(
            song_key=f"pack/s{idx}",
            difficulty="hard",
            meter=8,
            beat_audio=np.ones((4, 24, 4), dtype=np.float16),
            stream=np.full((4, 2), 120.0, dtype=np.float32),
            slots=np.zeros((4, 48), dtype=np.float32),
            memlen=0,
            transient_features=np.empty((0, 0, 0), dtype=np.float16),
            _transient_loader=_loader,
        )

    c0 = _mk_chart(0, tr_a)
    c1 = _mk_chart(1, tr_b)
    inp, _, _ = packing.pack_charts_numpy([c0, c1], max_beats=8, padded_beats=8)
    assert calls == [1, 1]
    np.testing.assert_array_equal(inp["transient"][0, :4], tr_a)
    np.testing.assert_array_equal(inp["transient"][1, :4], tr_b)


def test_pack_charts_compact_uint8_int8_bit_exact_parity() -> None:
    import dataclasses

    import numpy as np

    from stepcovnet.dataset_prep import models as prep_models
    from stepcovnet.slot48 import datasets as ddcl_datasets

    slots_f32 = np.zeros((4, 48), dtype=np.float32)
    slots_f32[0, 0] = 1.0
    slots_f32[2, 24] = 1.0
    hs_f32 = np.zeros((4, 48), dtype=np.float32)
    hs_f32[0, 0] = 1.0
    he_f32 = np.zeros((4, 48), dtype=np.float32)
    he_f32[2, 24] = 1.0
    act_f32 = np.zeros((4, 48), dtype=np.float32)
    act_f32[0, 1:] = 1.0
    jmp_f32 = np.zeros((4, 48), dtype=np.float32)
    jmp_f32[3, 12] = 1.0
    hd_i64 = np.full((4, 48), -100, dtype=np.int64)
    hd_i64[0, 0] = 3

    chart_f32 = ddcl_datasets.DdclChart(
        song_key="pack/parity",
        difficulty="hard",
        meter=10,
        beat_audio=np.ones((4, 4, 4), dtype=np.float16),
        stream=np.full((4, 2), 120.0, dtype=np.float32),
        slots=slots_f32,
        memlen=0,
        offset_sec=0.0,
        bpm_segments=(prep_models.BpmSegment(start_beat=0.0, bpm=120.0),),
        gt_times_sec=np.array([0.002, 1.25], dtype=np.float64),
        hold_start_slots=hs_f32,
        hold_end_slots=he_f32,
        active_hold_slots=act_f32,
        jump_slots=jmp_f32,
        hold_dur_slots=hd_i64,
    )
    chart_compact = dataclasses.replace(
        chart_f32,
        slots=slots_f32.astype(np.uint8),
        hold_start_slots=hs_f32.astype(np.uint8),
        hold_end_slots=he_f32.astype(np.uint8),
        active_hold_slots=act_f32.astype(np.uint8),
        jump_slots=jmp_f32.astype(np.uint8),
        hold_dur_slots=hd_i64.astype(np.int8),
    )

    inp_f, s_f, m_f, h_f = packing.pack_charts_numpy(
        [chart_f32],
        max_beats=64,
        difficulty_source="density",
        include_hold_context_targets=True,
        include_subslot_offsets=True,
        include_hold_dur_targets=True,
    )
    inp_c, s_c, m_c, h_c = packing.pack_charts_numpy(
        [chart_compact],
        max_beats=64,
        difficulty_source="density",
        include_hold_context_targets=True,
        include_subslot_offsets=True,
        include_hold_dur_targets=True,
    )
    np.testing.assert_array_equal(s_c, s_f)
    np.testing.assert_array_equal(m_c, m_f)
    np.testing.assert_array_equal(h_c, h_f)
    assert h_c.dtype == np.float32
    assert s_c.dtype == np.float32
    assert inp_c["_hold_dur_targets"].dtype == np.int64
    np.testing.assert_array_equal(
        inp_c["_hold_dur_targets"], inp_f["_hold_dur_targets"]
    )
    np.testing.assert_array_equal(inp_c["difficulty"], inp_f["difficulty"])
    np.testing.assert_array_equal(inp_c["_subslot_offsets"], inp_f["_subslot_offsets"])
