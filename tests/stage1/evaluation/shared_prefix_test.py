from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import shared_prefix


def _make_chart(
    *,
    song_key: str = "pack/s1",
    n_beats: int = 8,
    meter: int = 5,
    audio: np.ndarray | None = None,
    transient: np.ndarray | None = None,
    beat_act: np.ndarray | None = None,
    struct_bar: np.ndarray | None = None,
) -> ddcl_datasets.DdclChart:
    arr = audio if audio is not None else np.ones((n_beats, 24, 4), dtype=np.float32)
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="hard",
        meter=meter,
        beat_audio=arr,
        stream=np.full((n_beats, 2), 120.0, dtype=np.float32),
        slots=np.zeros((n_beats, 48), dtype=np.float32),
        memlen=0,
        transient_features=transient,
        beat_activations=beat_act,
        struct_bar=struct_bar,
    )


class _PrefixModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def encode_audio_prefix(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        audio = inputs["audio"]
        nz = audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
        bm = inputs.get("beat_mask")
        out: dict[str, torch.Tensor] = {"audio_nonzero": nz}
        if bm is not None:
            out["beat_mask"] = bm
        return out

    def forward_from_audio_prefix(
        self,
        prefix: dict[str, torch.Tensor],
        *,
        bpm: torch.Tensor,
        difficulty: torch.Tensor,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del bpm, difficulty
        bsz = int(draft_probs.shape[0]) if draft_probs is not None else 2
        seq = int(prefix["audio_nonzero"].shape[1])
        logits = torch.zeros((bsz, seq, constants.N_SLOTS), dtype=torch.float32)
        if draft_probs is not None:
            logits = logits + draft_probs * 0.1
        return logits, {
            "hold_start_logits": torch.zeros_like(logits),
            "hold_end_logits": torch.zeros_like(logits),
            "beat_transition_logits": torch.zeros((bsz, seq), dtype=torch.float32),
            "subslot_offset": torch.zeros_like(logits),
            "beat_card_logits": torch.zeros((bsz, seq, 4), dtype=torch.float32),
            "hold_dur_logits": torch.zeros((bsz, seq, constants.N_SLOTS, 8)),
            "jump_logits": torch.zeros_like(logits),
        }


def test_pack_scalar_cond_tensors_shapes() -> None:
    charts = [
        types.SimpleNamespace(
            meter=5,
            n_beats=0,
            slots=np.zeros((0, 48), dtype=np.float32),
            difficulty="hard",
            stream=np.zeros((0, 2), dtype=np.float32),
        )
    ]
    t0, t1, flag = shared_prefix.pack_scalar_cond_tensors(
        charts,  # type: ignore[arg-type]
        padded_len=8,
        diff_src=constants.DIFFICULTY_SOURCE_DENSITY,
        device=torch.device("cpu"),
    )
    assert t0.shape == (1, 1)
    assert t1.shape == (1, 1)
    assert flag is True


def test_warm_and_select_eval_prefetch_and_audio_identity() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        src_file = pathlib.Path(tmpdir) / "src.ogg"
        src_file.write_bytes(b"abc")
        cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=2)

        def _make_lazy(
            sk: str,
            n_beats: int,
            *,
            with_defaults: bool = True,
            with_cache: bool = True,
        ) -> ddcl_datasets.DdclChart:
            arr = np.zeros((n_beats, 24, 4), dtype=np.float16)

            def _load(a: np.ndarray = arr) -> np.ndarray:
                return a

            def _load_no_def() -> np.ndarray:
                return arr

            loader = _load if with_defaults else _load_no_def
            if with_cache:
                loader._lazy_cache = cache  # type: ignore[attr-defined]
            loader._lazy_song_key = sk  # type: ignore[attr-defined]
            loader._lazy_source_paths = (src_file,)  # type: ignore[attr-defined]
            return ddcl_datasets.DdclChart(
                song_key=sk,
                difficulty="hard",
                meter=8,
                beat_audio=np.empty((0, 24, 4), dtype=np.float16),
                stream=np.full((n_beats, 2), 120.0, dtype=np.float32),
                slots=np.zeros((n_beats, 48), dtype=np.float32),
                memlen=0,
                _beat_audio_loader=loader,
            )

        c_curr = _make_lazy("s1", 4)
        c_same = _make_lazy("s1", 6)
        c_nocache = _make_lazy("s2", 4, with_defaults=False, with_cache=False)
        c_next = _make_lazy("s3", 8)
        c_next_b = _make_lazy("s4", 8)

        # audio identities
        assert shared_prefix.chart_audio_identity(c_curr)[0] == "lazy"
        assert shared_prefix.chart_audio_identity(c_nocache)[0] == "lazy_song"
        assert shared_prefix.chart_audio_identity(_make_chart())[0] == "eager"

        # select_eval_prefetch_charts skips curr_keys and ch_cache=None
        prot, to_warm = shared_prefix.select_eval_prefetch_charts(
            [c_curr, c_same, c_nocache, c_next, c_next_b],
            [0],
            [1, 2, 3, 4],
        )
        assert "s1" in prot
        assert len(to_warm) == 1  # max_songs=2, curr_keys=1

        # warm_eval_charts advises source_paths when ssd_path is None & prioritizes keys
        with mock.patch.object(
            ddcl_dataset_cache, "advise_file_willneed", autospec=True
        ) as spy_advise:
            shared_prefix.warm_eval_charts([c_next], protected_keys=prot)
            spy_advise.assert_called_once_with(src_file)


def test_can_share_prefix_and_buffer_mismatches() -> None:
    audio = np.ones((8, 24, 4), dtype=np.float32)
    c1 = _make_chart(audio=audio, transient=np.zeros((8, 2), dtype=np.float32))
    c2 = _make_chart(audio=audio.astype(np.float16), transient=None)
    c_diff_tr = _make_chart(audio=audio, transient=None)
    c_diff_tr2 = _make_chart(audio=audio, transient=np.ones((8, 2), dtype=np.float32))
    mdl = _PrefixModel()
    assert not shared_prefix.can_share_song_audio_prefix(
        mdl,
        [c1],
        forward_aux_fn=None,
        has_hold=False,
        resolved_hold_fn=None,
        sc_passes=1,
    )
    assert not shared_prefix.can_share_song_audio_prefix(
        mdl,
        [c1, c2],
        forward_aux_fn=None,
        has_hold=False,
        resolved_hold_fn=None,
        sc_passes=1,
    )
    assert not shared_prefix.can_share_song_audio_prefix(
        mdl,
        [c1, c_diff_tr],
        forward_aux_fn=None,
        has_hold=False,
        resolved_hold_fn=None,
        sc_passes=1,
    )
    assert not shared_prefix.can_share_song_audio_prefix(
        mdl,
        [c1, c_diff_tr2],
        forward_aux_fn=None,
        has_hold=False,
        resolved_hold_fn=None,
        sc_passes=1,
    )

    class _PlainModule(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    assert not shared_prefix.can_share_song_audio_prefix(
        _PlainModule(),
        [c1, dataclasses.replace(c1, meter=6)],
        forward_aux_fn=None,
        has_hold=False,
        resolved_hold_fn=None,
        sc_passes=1,
    )
    c1_dup = dataclasses.replace(c1, difficulty="medium", meter=6)
    wrapped = types.SimpleNamespace(_orig_mod=mdl)
    assert not shared_prefix.can_share_song_audio_prefix(
        wrapped,  # type: ignore[arg-type]
        [c1, c1_dup],
        forward_aux_fn=None,
        has_hold=False,
        resolved_hold_fn=None,
        sc_passes=1,
    )
    assert not shared_prefix.can_share_song_audio_prefix(
        mdl,
        [c1, c1_dup],
        forward_aux_fn=lambda x: x,
        has_hold=False,
        resolved_hold_fn=None,
        sc_passes=1,
    )
    assert not shared_prefix.can_share_song_audio_prefix(
        mdl,
        [c1, c1_dup],
        forward_aux_fn=None,
        has_hold=True,
        resolved_hold_fn=lambda x: x,
        sc_passes=1,
    )
    assert shared_prefix.can_share_song_audio_prefix(
        mdl,
        [c1, c1_dup],
        forward_aux_fn=None,
        has_hold=False,
        resolved_hold_fn=None,
        sc_passes=2,
    )

    # decode_logits_and_aux_to_numpy missing beat_vocab_logits raises
    with pytest.raises(ValueError, match="beat_vocab_logits"):
        shared_prefix.decode_logits_and_aux_to_numpy(
            torch.zeros((1, 4, 48)),
            {},
            audio_nz_mask=torch.ones((1, 4), dtype=torch.bool),
            has_hold=False,
            want_trans_probs=False,
            want_subslot_offsets=False,
            want_card_logits=False,
            blend_w=0.5,
            blend_temp=1.0,
            vocab_patterns=torch.zeros((2, 48)),
        )


def test_score_shared_prefix_and_bucket_chunk_self_cond_paths() -> None:
    audio = np.ones((8, 24, 4), dtype=np.float32)
    c1 = _make_chart(audio=audio)
    c2 = dataclasses.replace(c1, difficulty="medium", meter=6)
    mdl = _PrefixModel()

    # score_shared_prefix_charts with sc_passes=2
    extra: dict[str, np.ndarray] = {}
    rows = list(
        shared_prefix.score_shared_prefix_charts(
            mdl,
            [c1, c2],
            max_beats=64,
            padded_len=64,
            diff_src=constants.DIFFICULTY_SOURCE_METER,
            target_device=torch.device("cpu"),
            amp_dtype=None,
            has_hold=True,
            want_trans_probs=True,
            want_subslot_offsets=True,
            want_card_logits=True,
            want_hold_dur_logits=True,
            want_jump_probs=True,
            extra_aux_out=extra,
            blend_w=0.0,
            blend_temp=1.0,
            vocab_patterns=None,
            sc_passes=2,
            sc_mask_ratio=0.0,
            sc_blend=1.0,
            suffix_chunk_bs=2,
        )
    )
    assert len(rows) == 1
    assert "jump_probs" in extra

    # score_bucket_chunk shared-prefix branch: sc_passes=1 and sc_passes=2
    for passes in (1, 2):
        extra_b: dict[str, np.ndarray] = {}
        out = shared_prefix.score_bucket_chunk(
            mdl,
            [c1, c2],
            max_beats=64,
            padded_len=64,
            diff_src=constants.DIFFICULTY_SOURCE_METER,
            target_device=torch.device("cpu"),
            amp_dtype=None,
            need_aux=True,
            forward_aux_fn=None,
            has_hold=True,
            resolved_hold_fn=None,
            want_trans_probs=True,
            want_subslot_offsets=True,
            want_card_logits=True,
            want_hold_dur_logits=True,
            want_jump_probs=True,
            extra_aux_out=extra_b,
            blend_w=0.0,
            blend_temp=1.0,
            vocab_patterns=None,
            sc_passes=passes,
            sc_mask_ratio=0.0,
            sc_blend=1.0,
        )
        assert out[1].shape == (2, 64, constants.N_SLOTS)
        assert "jump_probs" in extra_b


def test_song_eval_tensor_cache_lazy_transient_no_eager_load() -> None:
    from stepcovnet.stage1.evaluation import song_cache

    audio = np.ones((8, 24, 4), dtype=np.float32)
    tr_arr = np.full((8, 48, 4), 2.0, dtype=np.float16)
    cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=2)
    calls = 0

    def _load_tr(n_beats: int) -> np.ndarray:
        nonlocal calls
        calls += 1
        return cache.get_or_load("s1", lambda: tr_arr)[:n_beats]

    _load_tr._lazy_cache = cache  # type: ignore[attr-defined]
    _load_tr._lazy_song_key = "s1"  # type: ignore[attr-defined]
    _load_tr._lazy_source_paths = ()  # type: ignore[attr-defined]

    def _make_lazy_tr(meter: int, loader_fn=_load_tr) -> ddcl_datasets.DdclChart:
        return ddcl_datasets.DdclChart(
            song_key="pack/s1",
            difficulty="hard" if meter == 8 else "medium",
            meter=meter,
            beat_audio=audio,
            stream=np.full((8, 2), 120.0, dtype=np.float32),
            slots=np.zeros((8, 48), dtype=np.float32),
            memlen=0,
            transient_features=np.empty((0, 0, 0), dtype=np.float16),
            _transient_loader=lambda _fn=loader_fn: _fn(8),
        )

    c1 = _make_lazy_tr(8)
    c2 = _make_lazy_tr(6)
    assert song_cache.chart_transient_identity(c1) == (
        "lazy_transient",
        id(cache),
        "s1",
    )

    # Plain lazy loader without metadata uses lazy_transient_fn identity.
    def _plain_loader() -> np.ndarray:
        return tr_arr

    c_plain = ddcl_datasets.DdclChart(
        song_key="pack/plain",
        difficulty="hard",
        meter=8,
        beat_audio=audio,
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
        transient_features=np.empty((0, 0, 0), dtype=np.float16),
        _transient_loader=_plain_loader,
    )
    assert song_cache.chart_transient_identity(c_plain) == (
        "lazy_transient_fn",
        id(_plain_loader),
    )

    # Eager & None identities.
    c_none = _make_chart(audio=audio, transient=None)
    assert song_cache.chart_transient_identity(c_none) is None
    c_eager = _make_chart(audio=audio, transient=tr_arr)
    assert song_cache.chart_transient_identity(c_eager)[0] == "eager_transient"  # type: ignore[index]

    # __init__ must NOT materialize lazy transient loaders.
    sc = song_cache.SongEvalTensorCache(
        [c1, c2], max_beats=16, target_device=torch.device("cpu"), amp_dtype=None
    )
    assert calls == 0
    # Packing uploads once and reuses across c1 and c2 WITHOUT re-invoking loader.
    inp1 = sc.pack_single_chart_inputs(
        c1, padded_len=8, diff_src=constants.DIFFICULTY_SOURCE_METER
    )
    assert inp1 is not None and "transient" in inp1[0]
    assert calls == 1
    inp2 = sc.pack_single_chart_inputs(
        c2, padded_len=8, diff_src=constants.DIFFICULTY_SOURCE_METER
    )
    assert inp2 is not None and "transient" in inp2[0]
    assert calls == 1
    torch.testing.assert_close(inp1[0]["transient"], inp2[0]["transient"])

    # release_charts decrements and frees without invoking loader.
    sc.release_charts([c1])
    assert calls == 1
    sc.release_charts([c2])
    assert calls == 1
    sc.clear()

    # Unshared transient fallback + None-return guard in _get_transient_base.
    c_single_1 = ddcl_datasets.DdclChart(
        song_key="pack/u",
        difficulty="hard",
        meter=8,
        beat_audio=audio,
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
        transient_features=tr_arr,
    )
    c_single_2 = _make_chart(audio=audio, transient=None)
    sc_u = song_cache.SongEvalTensorCache(
        [c_single_1, c_single_2],
        max_beats=16,
        target_device=torch.device("cpu"),
        amp_dtype=None,
    )
    inp_u = sc_u.pack_single_chart_inputs(
        c_single_1, padded_len=8, diff_src=constants.DIFFICULTY_SOURCE_METER
    )
    assert inp_u is not None and "transient" in inp_u[0]
    sc_u.release_charts([c_single_1, c_single_2])

    # Unshared zero-beat transient (n_tr == 0), rep_chart returning None, and shorter duplicate sidecar.
    c_zero_tr = ddcl_datasets.DdclChart(
        song_key="pack/z",
        difficulty="hard",
        meter=8,
        beat_audio=audio,
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
        transient_features=np.empty((0, 48, 4), dtype=np.float16),
    )
    ba = np.ones((8, 24, 2), dtype=np.float32)
    c_ba1 = _make_chart(audio=audio, beat_act=ba)
    c_ba2 = _make_chart(audio=audio, beat_act=ba, meter=6)
    c_none_a = _make_lazy_tr(8, loader_fn=lambda: tr_arr)
    c_none_b = _make_lazy_tr(6, loader_fn=lambda: None)
    # Force same lazy transient key with a loader returning None on rep_chart.
    c_none_a._transient_loader = lambda: None
    c_none_b._transient_loader = lambda: tr_arr
    c_none_b._transient_loader._lazy_cache = cache  # type: ignore[attr-defined]
    c_none_b._transient_loader._lazy_song_key = "s_none"  # type: ignore[attr-defined]
    c_none_a._transient_loader._lazy_cache = cache  # type: ignore[attr-defined]
    c_none_a._transient_loader._lazy_song_key = "s_none"  # type: ignore[attr-defined]
    sc_edge = song_cache.SongEvalTensorCache(
        [c_zero_tr, c_ba1, c_ba2, c_none_a, c_none_b],
        max_beats=16,
        target_device=torch.device("cpu"),
        amp_dtype=None,
    )
    inp_z = sc_edge.pack_single_chart_inputs(
        c_zero_tr, padded_len=8, diff_src=constants.DIFFICULTY_SOURCE_METER
    )
    assert inp_z is not None and "transient" in inp_z[0]
    inp_none_b = sc_edge.pack_single_chart_inputs(
        c_none_b, padded_len=8, diff_src=constants.DIFFICULTY_SOURCE_METER
    )
    assert inp_none_b is not None and "transient" in inp_none_b[0]
    # Also cover lazy chart returning None inside pack_single_chart_inputs (307->324).
    inp_none_a = sc_edge.pack_single_chart_inputs(
        c_none_a, padded_len=8, diff_src=constants.DIFFICULTY_SOURCE_METER
    )
    assert inp_none_a is not None and "transient" not in inp_none_a[0]
    sc_edge.release_charts([c_zero_tr, c_ba1, c_ba2, c_none_a, c_none_b])

    # score_shared_prefix_charts skips shared_inputs_cache for lazy transient charts.
    shared_cache: dict = {}
    mdl = _PrefixModel()
    c_lazy_sp = _make_lazy_tr(8, loader_fn=lambda _nb: tr_arr)
    c_lazy_sp2 = _make_lazy_tr(6, loader_fn=lambda _nb: tr_arr)
    rows = list(
        shared_prefix.score_shared_prefix_charts(
            mdl,
            [c_lazy_sp, c_lazy_sp2],
            max_beats=8,
            padded_len=8,
            diff_src=constants.DIFFICULTY_SOURCE_METER,
            target_device=torch.device("cpu"),
            amp_dtype=None,
            has_hold=False,
            want_trans_probs=False,
            want_subslot_offsets=False,
            want_card_logits=False,
            want_hold_dur_logits=False,
            blend_w=0.0,
            blend_temp=1.0,
            vocab_patterns=None,
            sc_passes=1,
            sc_mask_ratio=0.0,
            sc_blend=1.0,
            suffix_chunk_bs=2,
            shared_inputs_cache=shared_cache,
        )
    )
    assert len(rows) == 1
    assert shared_cache == {}


def test_select_eval_prefetch_warms_full_next_block_and_dedups_willneed() -> None:
    """select_eval_prefetch_charts warms all next-block songs up to LRU max_songs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = pathlib.Path(tmpdir)
        cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=72)
        charts: list[ddcl_datasets.DdclChart] = []

        def _make_lazy(
            sk: str, n_beats: int, ssd_path: pathlib.Path
        ) -> ddcl_datasets.DdclChart:
            arr = np.zeros((n_beats, 24, 4), dtype=np.float16)

            def _load(a: np.ndarray = arr) -> np.ndarray:
                return a

            _load._lazy_cache = cache  # type: ignore[attr-defined]
            _load._lazy_song_key = sk  # type: ignore[attr-defined]
            _load._lazy_ssd_path = ssd_path  # type: ignore[attr-defined]
            return ddcl_datasets.DdclChart(
                song_key=sk,
                difficulty="hard",
                meter=8,
                beat_audio=np.empty((0, 24, 4), dtype=np.float16),
                stream=np.full((n_beats, 2), 120.0, dtype=np.float32),
                slots=np.zeros((n_beats, 48), dtype=np.float32),
                memlen=0,
                _beat_audio_loader=_load,
            )

        # 8 songs in current block + 8 songs (2 difficulties each) in next block.
        for i in range(8):
            p = root / f"curr_{i}.npy"
            p.write_bytes(b"c")
            charts.append(_make_lazy(f"curr_{i}", 16, p))
        next_paths: list[pathlib.Path] = []
        for i in range(8):
            p = root / f"next_{i}.npy"
            p.write_bytes(b"n")
            next_paths.append(p)
            charts.append(_make_lazy(f"next_{i}", 12, p))
            charts.append(_make_lazy(f"next_{i}", 20, p))
        # Also include a chart referencing a curr_keys song and one with a missing SSD file.
        curr0_path = root / "curr_0.npy"
        charts.append(_make_lazy("curr_0", 16, curr0_path))
        missing_path = root / "missing_next.npy"
        charts.append(_make_lazy("next_missing", 14, missing_path))
        charts.append(_make_lazy("next_missing", 18, missing_path))

        curr_indices = list(range(8))
        next_indices = list(range(8, len(charts)))
        with mock.patch.object(
            ddcl_dataset_cache, "advise_file_willneed", autospec=True
        ) as spy_advise:
            prot, to_warm = shared_prefix.select_eval_prefetch_charts(
                charts, curr_indices, next_indices
            )

        assert prot == {f"curr_{i}" for i in range(8)}
        # All 9 next-block songs warmed (not truncated at +4), picking longest chart.
        assert len(to_warm) == 9
        assert {c.song_key for c in to_warm} == {
            *(f"next_{i}" for i in range(8)),
            "next_missing",
        }
        by_key = {c.song_key: c.n_beats for c in to_warm}
        assert all(by_key[f"next_{i}"] == 20 for i in range(8))
        assert by_key["next_missing"] == 18
        # advise_file_willneed called once per unique existing next-block SSD file.
        advised = [call.args[0] for call in spy_advise.call_args_list]
        assert advised == next_paths


def test_decode_logits_and_aux_to_numpy_fused_parity_non_aliasing_and_fallback() -> (
    None
):
    """Fused (probs, hs, he) D2H matches sigmoid exactly, avoids aliasing, and falls back."""
    torch.manual_seed(7)
    logits = torch.randn(2, 4, constants.N_SLOTS, dtype=torch.bfloat16)
    hs_logits = torch.randn(2, 4, constants.N_SLOTS, dtype=torch.bfloat16) * 2.0 + 1.0
    he_logits = torch.randn(2, 4, constants.N_SLOTS, dtype=torch.bfloat16) * 2.0 - 1.0
    nz = torch.ones(2, 4, dtype=torch.bool)
    probs_np, hs_np, he_np, *_ = shared_prefix.decode_logits_and_aux_to_numpy(
        logits,
        {"hold_start_logits": hs_logits, "hold_end_logits": he_logits},
        audio_nz_mask=nz,
        has_hold=True,
        want_trans_probs=False,
        want_subslot_offsets=False,
        want_card_logits=False,
        blend_w=0.0,
        blend_temp=1.0,
        vocab_patterns=None,
    )
    assert hs_np is not None and he_np is not None
    np.testing.assert_allclose(probs_np, torch.sigmoid(logits).float().numpy(), atol=0)
    np.testing.assert_allclose(hs_np, torch.sigmoid(hs_logits).float().numpy(), atol=0)
    np.testing.assert_allclose(he_np, torch.sigmoid(he_logits).float().numpy(), atol=0)
    assert not np.shares_memory(probs_np, hs_np)
    assert not np.shares_memory(probs_np, he_np)
    assert not np.shares_memory(hs_np, he_np)

    # Partial hold (missing hold_end_logits) and mismatched shape use unstacked fallback.
    p_part, hs_part, he_part, *_ = shared_prefix.decode_logits_and_aux_to_numpy(
        logits,
        {"hold_start_logits": hs_logits},
        audio_nz_mask=nz,
        has_hold=True,
        want_trans_probs=False,
        want_subslot_offsets=False,
        want_card_logits=False,
        blend_w=0.0,
        blend_temp=1.0,
        vocab_patterns=None,
    )
    assert hs_part is not None and he_part is None
    np.testing.assert_allclose(p_part, probs_np, atol=0)
    np.testing.assert_allclose(hs_part, hs_np, atol=0)

    he_short = he_logits[:, :2, :]
    _, hs_mm, he_mm, *_ = shared_prefix.decode_logits_and_aux_to_numpy(
        logits,
        {"hold_start_logits": hs_logits, "hold_end_logits": he_short},
        audio_nz_mask=nz,
        has_hold=True,
        want_trans_probs=False,
        want_subslot_offsets=False,
        want_card_logits=False,
        blend_w=0.0,
        blend_temp=1.0,
        vocab_patterns=None,
    )
    assert hs_mm is not None and he_mm is not None
    assert he_mm.shape == (2, 2, constants.N_SLOTS)


if __name__ == "__main__":
    unittest.main()
