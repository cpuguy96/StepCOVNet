from __future__ import annotations

import os
import pathlib
import tempfile
import threading
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import predict, types
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.models.families import (
    axial2d,
    conformer_families,
    itgpt_v2,
    selective_ssm,
    unet_bigru,
    unet_hybrid,
)


def _mini_chart(*, n_beats: int = 8) -> ddcl_datasets.DdclChart:
    """Create a tiny synthetic chart."""
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[0, 0] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 120.0
    return ddcl_datasets.DdclChart(
        song_key="pack/song",
        difficulty="easy",
        meter=6,
        beat_audio=np.zeros(
            (
                n_beats,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            ),
            dtype=np.float32,
        ),
        stream=stream,
        slots=slots,
        memlen=0,
    )


class _DummySlotHoldModel(nn.Module):
    """Minimal placement model exposing ``forward_with_hold_probs``."""

    difficulty_source = constants.DIFFICULTY_SOURCE_METER
    hold_event_head = True

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        audio = inputs["audio"]
        return torch.full(
            (int(audio.shape[0]), int(audio.shape[1]), constants.N_SLOTS),
            0.3,
            dtype=torch.float32,
            device=audio.device,
        )

    def forward_with_hold_probs(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = self.forward(inputs)
        hs = torch.full_like(probs, 0.2)
        he = torch.full_like(probs, 0.1)
        return probs, hs, he


def test_public_all_exports_only() -> None:
    """``predict.__all__`` contains only public symbols."""
    assert predict.__all__
    assert all(not name.startswith("_") for name in predict.__all__)


def test_predict_chart_slots_and_holds_batching() -> None:
    """Test ``predict_chart_slots`` and ``predict_charts_slots_and_holds``."""
    model = _DummySlotHoldModel()
    c1 = _mini_chart(n_beats=6)
    c2 = _mini_chart(n_beats=10)

    single = predict.predict_chart_slots(model, c1, max_beats=16)
    assert single.shape == (6, constants.N_SLOTS)
    assert np.allclose(single, 0.3)

    onsets, hs, he = predict.predict_charts_slots_and_holds(
        model, [c1, c2], max_beats=16, batch_size=2, include_hold_probs=True
    )
    assert [arr.shape for arr in onsets] == [
        (6, constants.N_SLOTS),
        (10, constants.N_SLOTS),
    ]
    assert hs is not None and he is not None
    assert np.allclose(hs[0], 0.2)
    assert np.allclose(he[1], 0.1)


def test_self_cond_validation_and_wrapper_resolution() -> None:
    """Check argument validation and ``supports_draft_probs``."""
    assert predict.resolve_self_cond_args(2, 0.25, 0.5) == (2, 0.25, 0.5)
    with pytest.raises(ValueError, match="self_cond_passes"):
        predict.resolve_self_cond_args(0, 0.0, 1.0)
    assert predict.supports_draft_probs(lambda x, draft_probs=None: x)
    assert not predict.supports_draft_probs(lambda x: x)
    assert isinstance(
        predict.as_predictor(_DummySlotHoldModel()), types.TorchSlotPredictor
    )


def _mert_chart(
    beat_audio: np.ndarray,
    *,
    meter: int,
    difficulty: str,
    transient: np.ndarray | None = None,
) -> ddcl_datasets.DdclChart:
    """Create a synthetic MERT DdclChart sharing ``beat_audio``."""
    n_beats = int(beat_audio.shape[0])
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 1] = 140.0
    return ddcl_datasets.DdclChart(
        song_key="pack/shared",
        difficulty=difficulty,
        meter=meter,
        beat_audio=beat_audio,
        stream=stream,
        slots=slots,
        memlen=0,
        transient_features=transient,
    )


def test_prepare_eval_tensor_inputs_casts_to_target_dtypes() -> None:
    """``prepare_eval_tensor_inputs`` casts audio to ``amp_dtype`` and others to fp32."""
    inputs_t = {
        "audio": torch.ones((1, 4, 24, 8), dtype=torch.float32),
        "bpm": torch.tensor([[120.0]], dtype=torch.float64),
        "difficulty": torch.tensor([[8.0]], dtype=torch.float64),
        "beat_mask": torch.ones((1, 4), dtype=torch.float32),
    }
    prepared = predict.prepare_eval_tensor_inputs(
        inputs_t, torch.device("cpu"), torch.float16
    )
    assert prepared["audio"].dtype == torch.float16
    assert prepared["bpm"].dtype == torch.float32
    assert prepared["difficulty"].dtype == torch.float32


@pytest.mark.parametrize("self_cond_prob", [0.0, 0.5])
def test_shared_audio_prefix_parity_bigla_conformer(self_cond_prob: float) -> None:
    """Shared B=1 audio prefix matches unshared B=1 calls and runs prefix once."""
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    n_beats = 12
    n_frames = 24
    feat_dim = 16
    beat_audio = rng.standard_normal((n_beats, n_frames, feat_dim)).astype(np.float32)
    transient = rng.standard_normal((n_beats, 48, 32)).astype(np.float32)
    model = conformer_families.Stage1BiGLAConformer(
        d_model=16,
        n_heads=4,
        n_layers=2,
        d_skip=8,
        conformer_interval=2,
        gla_chunk_size=4,
        n_frames_per_beat=n_frames,
        feature_dim=feat_dim,
        hold_event_head=True,
        subslot_offset_head=True,
        use_transient_stream=True,
        beat_transition_head=True,
        self_cond_prob=self_cond_prob,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    charts = [
        _mert_chart(beat_audio, meter=2, difficulty="beginner", transient=transient),
        _mert_chart(beat_audio, meter=6, difficulty="medium", transient=transient),
        _mert_chart(beat_audio, meter=11, difficulty="challenge", transient=transient),
    ]

    aux_ref: dict[str, list[np.ndarray]] = {}
    p_ref, hs_ref, he_ref = predict.predict_charts_slots_and_holds(
        model,
        charts,
        max_beats=64,
        batch_size=1,
        include_hold_probs=True,
        out_aux=aux_ref,
    )

    prefix_calls = 0
    orig_encode = model.encode_audio_prefix

    def _counting_encode(inputs: dict[str, torch.Tensor]):
        nonlocal prefix_calls
        prefix_calls += 1
        assert int(inputs["audio"].shape[0]) == 1
        return orig_encode(inputs)

    model.encode_audio_prefix = _counting_encode  # type: ignore[method-assign]
    aux_shared: dict[str, list[np.ndarray]] = {}
    p_shared, hs_shared, he_shared = predict.predict_charts_slots_and_holds(
        model,
        charts,
        max_beats=64,
        batch_size=3,
        include_hold_probs=True,
        out_aux=aux_shared,
    )

    assert prefix_calls == 1
    assert hs_ref is not None and hs_shared is not None
    assert he_ref is not None and he_shared is not None
    for idx in range(len(charts)):
        np.testing.assert_allclose(p_shared[idx], p_ref[idx], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(hs_shared[idx], hs_ref[idx], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(he_shared[idx], he_ref[idx], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            aux_shared["subslot_offset"][idx],
            aux_ref["subslot_offset"][idx],
            atol=1e-5,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            aux_shared["beat_transition_probs"][idx],
            aux_ref["beat_transition_probs"][idx],
            atol=1e-5,
            rtol=1e-5,
        )


def test_shared_audio_prefix_parity_ssm_and_itgpt() -> None:
    """Shared B=1 audio prefix matches baseline for SelectiveSSM and ItgptPlacement."""
    torch.manual_seed(1)
    rng = np.random.default_rng(11)
    beat_audio = rng.standard_normal((10, 24, 16)).astype(np.float32)
    charts = [
        _mert_chart(beat_audio, meter=3, difficulty="easy"),
        _mert_chart(beat_audio, meter=10, difficulty="hard"),
    ]
    ssm = selective_ssm.Stage1SelectiveSSM(
        d_model=16,
        n_heads=4,
        n_layers=2,
        d_skip=8,
        ssm_chunk_size=4,
        feature_dim=16,
        hold_event_head=True,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    itgpt_m = models.ItgptPlacementModel(
        d_model=16,
        n_heads=4,
        n_enc_layers=1,
        audio_feature_type="mert",
        n_frames_per_beat=24,
        feature_dim=16,
        max_beats=64,
        hold_event_head=True,
        dropout_rate=0.0,
    ).eval()
    for mdl in (ssm, itgpt_m):
        p_ref, hs_ref, _ = predict.predict_charts_slots_and_holds(
            mdl, charts, max_beats=64, batch_size=1, include_hold_probs=True
        )
        p_sh, hs_sh, _ = predict.predict_charts_slots_and_holds(
            mdl, charts, max_beats=64, batch_size=2, include_hold_probs=True
        )
        assert hs_ref is not None and hs_sh is not None
        for idx in range(len(charts)):
            np.testing.assert_allclose(p_sh[idx], p_ref[idx], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(hs_sh[idx], hs_ref[idx], atol=1e-5, rtol=1e-5)


def test_shared_audio_prefix_skips_when_hold_fwd_patched() -> None:
    """Instance-patched forward_with_hold_probs bypasses prefix sharing cleanly."""
    torch.manual_seed(2)
    rng = np.random.default_rng(12)
    beat_audio = rng.standard_normal((10, 24, 16)).astype(np.float32)
    charts = [
        _mert_chart(beat_audio, meter=3, difficulty="easy"),
        _mert_chart(beat_audio, meter=10, difficulty="hard"),
    ]
    itgpt_m = models.ItgptPlacementModel(
        d_model=16,
        n_heads=4,
        n_enc_layers=1,
        audio_feature_type="mert",
        n_frames_per_beat=24,
        feature_dim=16,
        max_beats=64,
        hold_event_head=True,
        dropout_rate=0.0,
    ).eval()
    orig_hold = itgpt_m.forward_with_hold_probs
    with mock.patch.object(
        itgpt_m,
        "forward_with_hold_probs",
        wraps=orig_hold,
        autospec=True,
    ) as spy_hold:
        predict.predict_charts_slots_and_holds(
            itgpt_m, charts, max_beats=64, batch_size=2, include_hold_probs=True
        )
        assert spy_hold.call_count == 1


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: unet_hybrid.Stage1HybridUNetDeltaNet(
            d_sub24=16,
            d_sub6=16,
            d_beat=16,
            n_heads=4,
            n_layers=2,
            conformer_interval=2,
            gla_chunk_size=4,
            n_frames_per_beat=24,
            feature_dim=16,
            hold_event_head=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
            self_cond_prob=0.5,
            dropout_rate=0.0,
            drop_path_rate=0.0,
        ),
        lambda: axial2d.Stage1Axial2DNet(
            d_model=16,
            n_heads=4,
            n_layers=2,
            d_skip=8,
            n_frames_per_beat=24,
            feature_dim=16,
            hold_event_head=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
            self_cond_prob=0.5,
            dropout_rate=0.0,
            drop_path_rate=0.0,
        ),
        lambda: unet_bigru.Stage1SubBeatUNetBiGRU(
            d_sub24=16,
            d_sub6=16,
            d_beat=16,
            gru_layers=1,
            n_frames_per_beat=24,
            feature_dim=16,
            hold_event_head=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
            dropout_rate=0.0,
        ),
        lambda: itgpt_v2.ItgptPlacementV2(
            d_model=16,
            n_heads=4,
            n_enc_layers=1,
            d_skip=8,
            n_frames_per_beat=24,
            feature_dim=16,
            hold_event_head=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
            self_cond_prob=0.5,
            dropout_rate=0.0,
            drop_path_rate=0.0,
        ),
    ],
)
def test_shared_audio_prefix_parity_unet_axial_and_v2(model_factory) -> None:
    """Shared B=1 audio prefix runs once and matches B=1 unshared predictions."""
    torch.manual_seed(3)
    rng = np.random.default_rng(13)
    n_beats = 64
    beat_audio = rng.standard_normal((n_beats, 24, 16)).astype(np.float32)
    transient = rng.standard_normal((n_beats, 48, 32)).astype(np.float32)
    mdl = model_factory().eval()
    charts = [
        _mert_chart(beat_audio, meter=2, difficulty="beginner", transient=transient),
        _mert_chart(beat_audio, meter=6, difficulty="medium", transient=transient),
        _mert_chart(beat_audio, meter=11, difficulty="challenge", transient=transient),
    ]
    p_ref, hs_ref, he_ref = predict.predict_charts_slots_and_holds(
        mdl, charts, max_beats=64, batch_size=1, include_hold_probs=True
    )
    prefix_calls = 0
    orig_encode = mdl.encode_audio_prefix

    def _counting_encode(inputs: dict[str, torch.Tensor]):
        nonlocal prefix_calls
        prefix_calls += 1
        assert int(inputs["audio"].shape[0]) == 1
        return orig_encode(inputs)

    mdl.encode_audio_prefix = _counting_encode  # type: ignore[method-assign]
    p_sh, hs_sh, he_sh = predict.predict_charts_slots_and_holds(
        mdl, charts, max_beats=64, batch_size=3, include_hold_probs=True
    )
    assert prefix_calls == 1
    assert hs_ref is not None and hs_sh is not None
    assert he_ref is not None and he_sh is not None
    for idx in range(len(charts)):
        np.testing.assert_allclose(p_sh[idx], p_ref[idx], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(hs_sh[idx], hs_ref[idx], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(he_sh[idx], he_ref[idx], atol=1e-5, rtol=1e-5)


def test_lazy_eval_prefetch_and_posix_fadvise_dontneed() -> None:
    """Lazy multi-block val eval prefetches next block and calls POSIX_FADV_DONTNEED."""
    rng = np.random.default_rng(23)
    mdl = conformer_families.Stage1BiGLAConformer(
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_skip=8,
        conformer_interval=2,
        gla_chunk_size=4,
        n_frames_per_beat=24,
        feature_dim=16,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    n_songs = 18  # >16 so CPU lazy_block_songs=16 creates 2 blocks
    cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=24)
    load_counts: dict[str, int] = {}
    eager_charts: list[ddcl_datasets.DdclChart] = []
    lazy_charts: list[ddcl_datasets.DdclChart] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for s_idx in range(n_songs):
            sk = f"pack/val_song_{s_idx}"
            nb = 12
            arr = rng.standard_normal((nb, 24, 16)).astype(np.float16)
            ssd_path = tmp / f"val_{s_idx}.npy"
            np.save(ssd_path, arr)
            slots = np.zeros((nb, constants.N_SLOTS), dtype=np.float32)
            stream = np.zeros((nb, ddcl_constants.STREAM_DIM), dtype=np.float32)
            stream[:, 1] = 135.0

            def _make_loader(
                _sk: str = sk,
                _p: pathlib.Path = ssd_path,
                _nb: int = nb,
            ):
                def _load_full() -> np.ndarray:
                    load_counts[_sk] = load_counts.get(_sk, 0) + 1
                    return np.load(_p, mmap_mode="r")

                def _resolve() -> np.ndarray:
                    return cache.get_or_load(_sk, _load_full)[:_nb]

                _resolve._lazy_cache = cache  # type: ignore[attr-defined]
                _resolve._lazy_song_key = _sk  # type: ignore[attr-defined]
                _resolve._lazy_ssd_path = _p  # type: ignore[attr-defined]
                return _resolve

            eager_charts.append(
                ddcl_datasets.DdclChart(
                    song_key=sk,
                    difficulty="hard",
                    meter=8,
                    beat_audio=arr,
                    stream=stream,
                    slots=slots,
                    memlen=0,
                )
            )
            lazy_charts.append(
                ddcl_datasets.DdclChart(
                    song_key=sk,
                    difficulty="hard",
                    meter=8,
                    beat_audio=np.empty(0, dtype=np.float16),
                    stream=stream,
                    slots=slots,
                    memlen=0,
                    _beat_audio_loader=_make_loader(),
                )
            )

        eager_preds, _, _ = predict.predict_charts_slots_and_holds(
            mdl, eager_charts, max_beats=64, batch_size=2
        )
        fadvise_events: list[int] = []
        real_fadvise = getattr(os, "posix_fadvise", None)
        if real_fadvise is not None:

            def _spy_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
                fadvise_events.append(advice)
                real_fadvise(fd, offset, length, advice)

            with mock.patch(
                "os.posix_fadvise", side_effect=_spy_fadvise, autospec=True
            ):
                lazy_preds, _, _ = predict.predict_charts_slots_and_holds(
                    mdl, lazy_charts, max_beats=64, batch_size=2
                )
            assert fadvise_events.count(os.POSIX_FADV_DONTNEED) >= n_songs
            assert os.POSIX_FADV_WILLNEED in fadvise_events
        else:
            lazy_preds, _, _ = predict.predict_charts_slots_and_holds(
                mdl, lazy_charts, max_beats=64, batch_size=2
            )

        assert load_counts == {f"pack/val_song_{i}": 1 for i in range(n_songs)}
        for ep, lp in zip(eager_preds, lazy_preds, strict=True):
            np.testing.assert_allclose(lp, ep, atol=1e-5, rtol=1e-5)
        assert not any(
            t.name.startswith("itgpt-eval-prefetch") and t.is_alive()
            for t in threading.enumerate()
        )


def test_shared_inputs_cache_reuses_packed_prefix_tensors_with_exact_parity() -> None:
    torch.manual_seed(11)
    rng = np.random.default_rng(19)
    n_beats = 48
    beat_audio = rng.standard_normal((n_beats, 24, 16)).astype(np.float16)
    transient = rng.standard_normal((n_beats, 48, 32)).astype(np.float32)
    mdl_a = axial2d.Stage1Axial2DNet(
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_skip=8,
        n_frames_per_beat=24,
        feature_dim=16,
        hold_event_head=True,
        use_transient_stream=True,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    mdl_b = axial2d.Stage1Axial2DNet(
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_skip=8,
        n_frames_per_beat=24,
        feature_dim=16,
        hold_event_head=True,
        use_transient_stream=True,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    charts = [
        _mert_chart(beat_audio, meter=2, difficulty="beginner", transient=transient),
        _mert_chart(beat_audio, meter=6, difficulty="medium", transient=transient),
        _mert_chart(beat_audio, meter=11, difficulty="challenge", transient=transient),
    ]
    ref_a, _, _ = predict.predict_charts_slots_and_holds(
        mdl_a, charts, max_beats=64, batch_size=3, include_hold_probs=True
    )
    ref_b, _, _ = predict.predict_charts_slots_and_holds(
        mdl_b, charts, max_beats=64, batch_size=3, include_hold_probs=True
    )
    shared_cache: dict = {}
    with mock.patch.object(
        predict.datasets,
        "pack_charts_tensors",
        wraps=predict.datasets.pack_charts_tensors,
        autospec=True,
    ) as pack_spy:
        got_a, _, _ = predict.predict_charts_slots_and_holds(
            mdl_a,
            charts,
            max_beats=64,
            batch_size=3,
            include_hold_probs=True,
            shared_inputs_cache=shared_cache,
        )
        got_b, _, _ = predict.predict_charts_slots_and_holds(
            mdl_b,
            charts,
            max_beats=64,
            batch_size=3,
            include_hold_probs=True,
            shared_inputs_cache=shared_cache,
        )
    assert pack_spy.call_count == 1
    assert len(shared_cache) == 1
    for ra, ga, rb, gb in zip(ref_a, got_a, ref_b, got_b, strict=True):
        np.testing.assert_array_equal(ga, ra)
        np.testing.assert_array_equal(gb, rb)


def test_shared_inputs_cache_prevents_id_aba_collision_across_ephemeral_arrays() -> (
    None
):
    import gc

    torch.manual_seed(23)
    rng = np.random.default_rng(29)
    n_beats = 48
    mdl = axial2d.Stage1Axial2DNet(
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_skip=8,
        n_frames_per_beat=24,
        feature_dim=16,
        hold_event_head=True,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()

    audio_1 = rng.standard_normal((n_beats, 24, 16)).astype(np.float16)
    charts_1 = [
        _mert_chart(audio_1, meter=2, difficulty="beginner"),
        _mert_chart(audio_1, meter=11, difficulty="challenge"),
    ]
    shared_cache: dict = {}
    out_1, _, _ = predict.predict_charts_slots_and_holds(
        mdl, charts_1, max_beats=64, batch_size=2, shared_inputs_cache=shared_cache
    )
    # Drop caller refs to ephemeral member-1 arrays and force GC.
    del audio_1, charts_1
    gc.collect()

    # Allocate a brand-new array with identical shape/dtype and run again;
    # strong refs in shared_cache must prevent id() reuse / stale cache hits.
    audio_2 = rng.standard_normal((n_beats, 24, 16)).astype(np.float16) + np.float16(
        2.5
    )
    charts_2 = [
        _mert_chart(audio_2, meter=2, difficulty="beginner"),
        _mert_chart(audio_2, meter=11, difficulty="challenge"),
    ]
    ref_2, _, _ = predict.predict_charts_slots_and_holds(
        mdl, charts_2, max_beats=64, batch_size=2
    )
    got_2, _, _ = predict.predict_charts_slots_and_holds(
        mdl, charts_2, max_beats=64, batch_size=2, shared_inputs_cache=shared_cache
    )
    assert len(shared_cache) == 2
    for r2, g2, g1 in zip(ref_2, got_2, out_1, strict=True):
        np.testing.assert_array_equal(g2, r2)
        assert not np.allclose(g2, g1, atol=1e-4)


def test_predict_clamps_lazy_block_songs_to_avoid_small_lru_thrashing() -> None:
    """When val LRU cache is small (max_songs=2), each song loads at most once."""
    rng = np.random.default_rng(123)
    mdl = conformer_families.Stage1BiGLAConformer(
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_skip=8,
        conformer_interval=2,
        gla_chunk_size=4,
        n_frames_per_beat=24,
        feature_dim=16,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=2)
    load_counts: dict[str, int] = {}
    charts: list[ddcl_datasets.DdclChart] = []
    for s_idx in range(6):
        sk = f"pack/small_lru_{s_idx}"
        nb = 10 + s_idx
        arr = rng.standard_normal((nb, 24, 16)).astype(np.float16)
        slots = np.zeros((nb, constants.N_SLOTS), dtype=np.float32)
        stream = np.zeros((nb, ddcl_constants.STREAM_DIM), dtype=np.float32)
        stream[:, 1] = 135.0
        for diff, meter in (("easy", 4), ("hard", 9)):

            def _make_loader(_sk: str = sk, _arr: np.ndarray = arr, _nb: int = nb):
                def _load_full() -> np.ndarray:
                    load_counts[_sk] = load_counts.get(_sk, 0) + 1
                    return _arr.copy()

                def _resolve() -> np.ndarray:
                    return cache.get_or_load(_sk, _load_full)[:_nb]

                _resolve._lazy_cache = cache  # type: ignore[attr-defined]
                _resolve._lazy_song_key = _sk  # type: ignore[attr-defined]
                return _resolve

            charts.append(
                ddcl_datasets.DdclChart(
                    song_key=sk,
                    difficulty=diff,
                    meter=meter,
                    beat_audio=np.empty(0, dtype=np.float16),
                    stream=stream,
                    slots=slots,
                    memlen=0,
                    _beat_audio_loader=_make_loader(),
                )
            )
    preds, _, _ = predict.predict_charts_slots_and_holds(
        mdl, charts, max_beats=64, batch_size=4
    )
    assert len(preds) == len(charts)
    assert load_counts == {f"pack/small_lru_{i}": 1 for i in range(6)}


def test_predict_charts_applies_beat_hmm_for_slot_predictor() -> None:
    chart = _mini_chart(n_beats=4)

    class _ZeroSlotPredictor:
        def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
            del verbose
            audio = np.asarray(inputs["audio"], dtype=np.float32)  # type: ignore[index]
            out = np.full(
                (audio.shape[0], audio.shape[1], constants.N_SLOTS),
                0.5,
                dtype=np.float32,
            )
            return out

    # Non-zero beat audio so beat_hmm does not gate it off.
    chart_nz = ddcl_datasets.DdclChart(
        song_key=chart.song_key,
        difficulty=chart.difficulty,
        meter=chart.meter,
        beat_audio=np.ones_like(chart.beat_audio),
        stream=chart.stream,
        slots=chart.slots,
        memlen=0,
    )
    vocab = np.zeros((2, constants.N_SLOTS), dtype=np.float64)
    vocab[1, 0] = 1.0  # strong quarter-note pattern
    log_uni = np.log(np.array([0.05, 0.95], dtype=np.float64))
    log_trans = np.log(np.array([[0.1, 0.9], [0.05, 0.95]], dtype=np.float64))
    hmm_params = (vocab, log_uni, log_trans)

    raw_preds, _, _ = predict.predict_charts_slots_and_holds(
        _ZeroSlotPredictor(),
        [chart_nz],
        max_beats=64,
        beat_hmm_alpha=0.0,
    )
    hmm_preds, _, _ = predict.predict_charts_slots_and_holds(
        _ZeroSlotPredictor(),
        [chart_nz],
        max_beats=64,
        beat_hmm_alpha=0.5,
        beat_hmm_gamma=1.0,
        beat_hmm_params=hmm_params,
    )
    assert float(hmm_preds[0][0, 0]) > float(raw_preds[0][0, 0]) + 0.05


def test_predict_charts_validation_errors_and_aux_hdur_branches() -> None:
    import pytest

    chart = _mini_chart(n_beats=4)

    class _SimplePred:
        def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
            del verbose
            audio = np.asarray(inputs["audio"], dtype=np.float32)  # type: ignore[index]
            return np.zeros(
                (audio.shape[0], audio.shape[1], constants.N_SLOTS), dtype=np.float32
            )

    assert predict.predict_charts_slots_and_holds(_SimplePred(), []) == ([], None, None)

    with pytest.raises(ValueError, match="beat_hmm_alpha"):
        predict.predict_charts_slots_and_holds(
            _SimplePred(), [chart], beat_hmm_alpha=1.5
        )
    with pytest.raises(ValueError, match="beat_hmm_gamma"):
        predict.predict_charts_slots_and_holds(
            _SimplePred(), [chart], beat_hmm_gamma=-0.1
        )
    with pytest.raises(ValueError, match="beat_hmm_params"):
        predict.predict_charts_slots_and_holds(
            _SimplePred(), [chart], beat_hmm_alpha=0.5
        )
    with pytest.raises(ValueError, match="nn.Module"):
        predict.predict_charts_slots_and_holds(
            _SimplePred(), [chart], beat_vocab_blend_weight=0.5
        )
    with pytest.raises(ValueError, match="nn.Module"):
        predict.predict_charts_slots_and_holds(
            _SimplePred(), [chart], self_cond_passes=2
        )

    class _NoVocabModule(torch.nn.Module):
        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            audio = inputs["audio"]
            return torch.zeros((audio.shape[0], audio.shape[1], constants.N_SLOTS))

    with pytest.raises(ValueError, match="beat_vocab_size"):
        predict.predict_charts_slots_and_holds(
            _NoVocabModule(), [chart], beat_vocab_blend_weight=0.5
        )

    # Model with hold_dur_head emitting hold_dur_logits + None branch
    class _HdurModule(torch.nn.Module):
        use_hold_duration_head = True

        def __init__(self, emit_hdur: bool) -> None:
            super().__init__()
            self.emit_hdur = emit_hdur
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            audio = inputs["audio"]
            return torch.zeros((audio.shape[0], audio.shape[1], constants.N_SLOTS))

        def forward_with_aux(
            self, inputs: dict[str, torch.Tensor]
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            audio = inputs["audio"]
            logits = torch.zeros((audio.shape[0], audio.shape[1], constants.N_SLOTS))
            aux: dict[str, torch.Tensor] = {}
            if self.emit_hdur:
                aux["hold_dur_logits"] = torch.zeros(
                    (audio.shape[0], audio.shape[1], constants.N_SLOTS, 8)
                )
            return logits, aux

    out_aux: dict[str, list[np.ndarray]] = {}
    predict.predict_charts_slots_and_holds(
        _HdurModule(True), [chart], max_beats=64, out_aux=out_aux
    )
    assert "hold_dur_logits" in out_aux

    out_aux_none: dict[str, list[np.ndarray]] = {}
    predict.predict_charts_slots_and_holds(
        _HdurModule(False), [chart], max_beats=64, out_aux=out_aux_none
    )
    assert "hold_dur_logits" not in out_aux_none

    # Model with jump_event_head emitting jump_logits and omitting it
    class _JumpModule(torch.nn.Module):
        jump_event_head = True

        def __init__(self, emit_jump: bool) -> None:
            super().__init__()
            self.emit_jump = emit_jump
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            audio = inputs["audio"]
            return torch.zeros((audio.shape[0], audio.shape[1], constants.N_SLOTS))

        def forward_with_aux(
            self, inputs: dict[str, torch.Tensor]
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            audio = inputs["audio"]
            logits = torch.zeros((audio.shape[0], audio.shape[1], constants.N_SLOTS))
            aux = {"jump_logits": logits.clone()} if self.emit_jump else {}
            return logits, aux

    j_aux: dict[str, list[np.ndarray]] = {}
    predict.predict_charts_slots_and_holds(
        _JumpModule(True), [chart], max_beats=64, out_aux=j_aux
    )
    assert "jump_probs" in j_aux
    j_none: dict[str, list[np.ndarray]] = {}
    predict.predict_charts_slots_and_holds(
        _JumpModule(False), [chart], max_beats=64, out_aux=j_none
    )
    assert "jump_probs" not in j_none


def test_predict_charts_cuda_grouping_and_lazy_prefetch_cancel() -> None:
    import pytest

    if torch.cuda.is_available():
        rng = np.random.default_rng(7)
        audio_shared = rng.standard_normal((8, 24, 16)).astype(np.float16)
        audio_solo = rng.standard_normal((8, 24, 16)).astype(np.float16)
        c1 = _mert_chart(audio_shared, meter=4, difficulty="easy")
        c2 = _mert_chart(audio_shared, meter=8, difficulty="hard")
        c3 = _mert_chart(audio_solo, meter=6, difficulty="medium")
        mdl = (
            axial2d.Stage1Axial2DNet(
                d_model=16,
                n_heads=4,
                n_layers=1,
                d_skip=8,
                n_frames_per_beat=24,
                feature_dim=16,
                dropout_rate=0.0,
                drop_path_rate=0.0,
            )
            .cuda()
            .eval()
        )
        # Triggers CUDA audio_groups (shared + singleton) + padded_len >= 512 clamp
        preds, _, _ = predict.predict_charts_slots_and_holds(
            mdl, [c1, c2, c3], max_beats=512, batch_size=2, pad_buckets=[512]
        )
        assert len(preds) == 3
        # Shared-only (no singletons) also covers should_drop_eval_page_cache == False
        preds_s, _, _ = predict.predict_charts_slots_and_holds(
            mdl, [c1, c2], max_beats=64, batch_size=2
        )
        assert len(preds_s) == 2

        # Lazy charts on CUDA with small host RAM and one chart lacking LRU cache
        rng_l = rng
        lazy_charts = []
        for idx in range(3):
            sk = f"pack/cuda_lazy_{idx}"
            arr = rng_l.standard_normal((8, 24, 16)).astype(np.float16)

            def _make_loader(_arr: np.ndarray = arr, _sk: str = sk):
                def _resolve() -> np.ndarray:
                    return _arr

                _resolve._lazy_song_key = _sk  # type: ignore[attr-defined]
                return _resolve

            lazy_charts.append(
                ddcl_datasets.DdclChart(
                    song_key=sk,
                    difficulty="easy",
                    meter=4,
                    beat_audio=np.empty(0, dtype=np.float16),
                    stream=np.full(
                        (8, ddcl_constants.STREAM_DIM), 120.0, dtype=np.float32
                    ),
                    slots=np.zeros((8, constants.N_SLOTS), dtype=np.float32),
                    memlen=0,
                    _beat_audio_loader=_make_loader(),
                )
            )
        with mock.patch.object(
            predict.runtime, "get_system_ram_gib", return_value=16.0, autospec=True
        ):
            preds_l, _, _ = predict.predict_charts_slots_and_holds(
                mdl, [c1] + lazy_charts, max_beats=64, batch_size=4
            )
            assert len(preds_l) == 4
            # Also cover lazy block where no chart exposes a positive-max_songs LRU cache (301->310)
            # and should_drop_eval_page_cache returns False (615->382)
            with mock.patch.object(
                predict,
                "should_drop_eval_page_cache",
                return_value=False,
                autospec=True,
            ):
                preds_ln, _, _ = predict.predict_charts_slots_and_holds(
                    mdl, lazy_charts, max_beats=64, batch_size=4
                )
                assert len(preds_ln) == 3

    # Trigger pending_prefetch.cancel() and empty next_warm_charts on CPU
    cache2 = ddcl_dataset_cache.LazyMertBeatCache(max_songs=1)
    lazy_cpu = []
    for idx in range(3):
        sk = f"pack/cancel_{idx}"
        arr = np.zeros((4, 24, 16), dtype=np.float16)

        def _make_loader2(_arr: np.ndarray = arr, _sk: str = sk):
            def _resolve() -> np.ndarray:
                return _arr

            _resolve._lazy_cache = cache2  # type: ignore[attr-defined]
            _resolve._lazy_song_key = _sk  # type: ignore[attr-defined]
            return _resolve

        lazy_cpu.append(
            ddcl_datasets.DdclChart(
                song_key=sk,
                difficulty="easy",
                meter=4,
                beat_audio=np.empty(0, dtype=np.float16),
                stream=np.full((4, ddcl_constants.STREAM_DIM), 120.0, dtype=np.float32),
                slots=np.zeros((4, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
                _beat_audio_loader=_make_loader2(),
            )
        )

    class _BoomModule(torch.nn.Module):
        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            del inputs
            raise RuntimeError("boom")

    with (
        mock.patch.object(
            predict.shared_prefix,
            "select_eval_prefetch_charts",
            return_value=(frozenset(), []),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        predict.predict_charts_slots_and_holds(
            _BoomModule(), lazy_cpu, max_beats=64, batch_size=1
        )

    with (
        mock.patch.object(
            predict.shared_prefix,
            "select_eval_prefetch_charts",
            return_value=(frozenset(), [lazy_cpu[1]]),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        predict.predict_charts_slots_and_holds(
            _BoomModule(), lazy_cpu, max_beats=64, batch_size=1
        )


def test_predict_charts_cuda_grouping_lazy_block_and_chunking() -> None:
    """Cover CUDA-only branches (291, 408-433, 558) safely under CPU-only CI."""

    class _FakeCudaModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def eval(self) -> _FakeCudaModel:
            return self

        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            b, t = inputs["audio"].shape[:2]
            return torch.zeros((b, t, constants.N_SLOTS), dtype=torch.float32)

    orig_tensor_to = torch.Tensor.to
    orig_mod_to = torch.nn.Module.to
    shared_audio = np.zeros((512, 4), dtype=np.float32)
    unique_audio = np.ones((512, 4), dtype=np.float32)

    def _mk_chart(key: str, audio: np.ndarray, *, lazy: bool = False):
        if lazy:
            return ddcl_datasets.DdclChart(
                song_key=key,
                difficulty="easy",
                meter=4,
                beat_audio=np.empty(0, dtype=np.float16),
                stream=np.full((4, ddcl_constants.STREAM_DIM), 120.0, dtype=np.float32),
                slots=np.zeros((4, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
                _beat_audio_loader=lambda: np.zeros((4, 4), dtype=np.float32),
            )
        return ddcl_datasets.DdclChart(
            song_key=key,
            difficulty="easy",
            meter=4,
            beat_audio=audio,
            stream=np.full((512, ddcl_constants.STREAM_DIM), 120.0, dtype=np.float32),
            slots=np.zeros((512, constants.N_SLOTS), dtype=np.float32),
            memlen=0,
        )

    charts_shared = [
        _mk_chart("s1", shared_audio),
        _mk_chart("s1", shared_audio),
        _mk_chart("s2", unique_audio),
    ]
    charts_lazy = [_mk_chart("l1", shared_audio, lazy=True)]

    def _strip_dev_t(self_t: torch.Tensor, *args: object, **kw: object) -> torch.Tensor:
        clean = {k: v for k, v in kw.items() if k not in ("device", "non_blocking")}
        return orig_tensor_to(self_t, *args, **clean)  # type: ignore[arg-type]

    def _strip_dev_m(self_m: torch.nn.Module, *args: object, **kw: object):
        return orig_mod_to(self_m)

    with (
        mock.patch.object(torch.Tensor, "to", new=_strip_dev_t),
        mock.patch.object(torch.nn.Module, "to", new=_strip_dev_m),
        mock.patch.object(
            predict.runtime, "get_system_ram_gib", return_value=32.0, autospec=True
        ),
        mock.patch.object(
            predict.shared_prefix,
            "can_share_song_audio_prefix",
            return_value=False,
            autospec=True,
        ),
    ):
        preds_shared = predict.predict_charts_slots_and_holds(
            _FakeCudaModel(),
            charts_shared,
            device=torch.device("cuda", 0),
            max_beats=512,
            batch_size=4,
            pad_buckets=(512,),
        )
        assert len(preds_shared[0]) == 3
        preds_all_shared = predict.predict_charts_slots_and_holds(
            _FakeCudaModel(),
            charts_shared[:2],
            device=torch.device("cuda", 0),
            max_beats=512,
            batch_size=4,
            pad_buckets=(512,),
        )
        assert len(preds_all_shared[0]) == 2
        preds_lazy = predict.predict_charts_slots_and_holds(
            _FakeCudaModel(),
            charts_lazy,
            device=torch.device("cuda", 0),
            max_beats=64,
            batch_size=2,
        )
        assert len(preds_lazy[0]) == 1


def test_predict_charts_grouping_does_not_materialize_lazy_transient() -> None:
    class _AudioOnlyModel(torch.nn.Module):
        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            b, t = inputs["audio"].shape[:2]
            return torch.zeros((b, t, constants.N_SLOTS), dtype=torch.float32)

    cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=2)
    tr_arr = np.ones((4, 48, 4), dtype=np.float16)
    tr_calls = 0

    def _tr_loader() -> np.ndarray:
        nonlocal tr_calls
        tr_calls += 1
        return cache.get_or_load("s_grp", lambda: tr_arr)

    _tr_loader._lazy_cache = cache  # type: ignore[attr-defined]
    _tr_loader._lazy_song_key = "s_grp"  # type: ignore[attr-defined]
    _tr_loader._lazy_source_paths = ()  # type: ignore[attr-defined]

    audio = np.ones((4, 24, 4), dtype=np.float32)
    c1 = ddcl_datasets.DdclChart(
        song_key="pack/s_grp",
        difficulty="hard",
        meter=8,
        beat_audio=audio,
        stream=np.full((4, ddcl_constants.STREAM_DIM), 120.0, dtype=np.float32),
        slots=np.zeros((4, constants.N_SLOTS), dtype=np.float32),
        memlen=0,
        transient_features=np.empty((0, 0, 0), dtype=np.float16),
        _transient_loader=_tr_loader,
    )
    c2 = ddcl_datasets.DdclChart(
        song_key="pack/s_grp",
        difficulty="medium",
        meter=6,
        beat_audio=audio,
        stream=np.full((4, ddcl_constants.STREAM_DIM), 120.0, dtype=np.float32),
        slots=np.zeros((4, constants.N_SLOTS), dtype=np.float32),
        memlen=0,
        transient_features=np.empty((0, 0, 0), dtype=np.float16),
        _transient_loader=_tr_loader,
    )
    # Verify bucket grouping itself triggers ZERO _transient_loader calls.
    calls_at_can_share: list[int] = []
    real_can_share = predict.shared_prefix.can_share_song_audio_prefix

    def _spy_can_share(*args: object, **kwargs: object) -> bool:
        if not calls_at_can_share:
            calls_at_can_share.append(tr_calls)
        return real_can_share(*args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(
        predict.shared_prefix,
        "can_share_song_audio_prefix",
        side_effect=_spy_can_share,
        autospec=True,
    ):
        preds, _, _ = predict.predict_charts_slots_and_holds(
            _AudioOnlyModel(), [c1, c2], max_beats=64, batch_size=2
        )
    assert len(preds) == 2
    assert calls_at_can_share == [0]
    # Also directly verify bucket identity helper never invokes _transient_loader.
    tr_calls = 0
    assert predict.song_cache.chart_transient_identity(c1) == (
        "lazy_transient",
        id(cache),
        "s_grp",
    )
    assert tr_calls == 0
