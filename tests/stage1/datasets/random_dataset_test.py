from __future__ import annotations

import concurrent.futures
import inspect

import numpy as np
import pytest
import torch

from stepcovnet.slot48 import dataset_cache
from stepcovnet.stage1.datasets import random_dataset
from stepcovnet.stage1.models import families as arch_families


def test_random_dataset_and_loader_exports() -> None:
    assert callable(random_dataset.build_dataloader)
    assert callable(random_dataset.batch_generator)
    sig = inspect.signature(random_dataset.ItgptRandomChartDataset.__init__)
    assert "charts" in sig.parameters


def test_pack_batch_with_overlap_schedules_lookahead_before_awaiting_songs() -> None:
    events: list[str] = []

    def _make_chart(song_key: str) -> dataset_cache.DdclChart:
        ch = dataset_cache.DdclChart(
            song_key=song_key,
            difficulty="hard",
            meter=8,
            beat_audio=np.zeros((0,), dtype=np.float16),
            stream=np.full((4, 2), 140.0, dtype=np.float32),
            slots=np.zeros((4, 48), dtype=np.float32),
            memlen=0,
        )

        def _load() -> np.ndarray:
            events.append(f"load:{song_key}")
            return np.ones((4, 4, 4), dtype=np.float16)

        ch._beat_audio_loader = _load
        return ch

    charts = [_make_chart("b/s0"), _make_chart("b/s1")]
    ds = random_dataset.ItgptRandomChartDataset(
        charts, max_beats=64, seed=0, batch_size=2
    )
    in_flight: dict[str, concurrent.futures.Future[None]] = {}
    warmed: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        ds._pack_batch_with_overlap(
            [0, 1],
            pool,
            in_flight,
            warmed,
            on_ready_to_pack=lambda: events.append("lookahead"),
        )
    assert "lookahead" in events
    assert events.index("lookahead") < events.index("load:b/s0")


def _make_synth_chart(
    song_key: str, n_beats: int, *, n_frames: int = 4, feat_dim: int = 8
) -> dataset_cache.DdclChart:
    return dataset_cache.DdclChart(
        song_key=song_key,
        difficulty="hard",
        meter=10,
        beat_audio=np.full((n_beats, n_frames, feat_dim), 0.25, dtype=np.float16),
        stream=np.full((n_beats, 2), 140.0, dtype=np.float32),
        slots=np.zeros((n_beats, 48), dtype=np.float32),
        memlen=0,
    )


def test_tight_bucketing_reduces_pad_waste_and_validates_args() -> None:
    lengths = (
        [170] * 4
        + [210] * 8
        + [240] * 12
        + [275] * 12
        + [310] * 12
        + [345] * 8
        + [410] * 4
    )
    charts = [_make_synth_chart(f"s/{i}", nb) for i, nb in enumerate(lengths)]

    def _measure_waste(pad_align: int, bucket_width: int, steps: int = 800) -> float:
        it = iter(
            random_dataset.build_dataloader(
                charts,
                max_beats=1024,
                seed=7,
                batch_size=4,
                pad_align=pad_align,
                bucket_width=bucket_width,
            )
        )
        real_beats = 0.0
        padded_beats = 0.0
        for _ in range(steps):
            b_in, _, b_mask = next(it)
            seq_len = int(b_in["audio"].shape[1])
            assert seq_len % pad_align == 0
            assert torch.isfinite(b_in["audio"]).all()
            real_beats += float(b_mask.sum().item())
            padded_beats += float(b_mask.shape[0] * seq_len)
        return 1.0 - (real_beats / padded_beats)

    legacy_waste = _measure_waste(pad_align=64, bucket_width=128)
    tight64_waste = _measure_waste(pad_align=64, bucket_width=64)
    tight32_waste = _measure_waste(pad_align=32, bucket_width=32)
    assert tight64_waste < legacy_waste - 0.03
    assert tight32_waste < tight64_waste - 0.02
    assert tight32_waste < 0.09

    with pytest.raises(ValueError, match="pad_align"):
        random_dataset.ItgptRandomChartDataset(
            charts[:2], max_beats=256, seed=0, batch_size=2, pad_align=0
        )
    with pytest.raises(ValueError, match="bucket_width"):
        random_dataset.ItgptRandomChartDataset(
            charts[:2], max_beats=256, seed=0, batch_size=2, bucket_width=0
        )


def test_tight_bucketing_preserves_uniform_sampling_and_avoids_dups() -> None:
    lengths = [160, 175, 220, 225, 280, 285, 340, 350, 355, 500, 620, 740]
    charts = [_make_synth_chart(f"s/{i}", nb) for i, nb in enumerate(lengths)]
    ds_loc = random_dataset.ItgptRandomChartDataset(
        charts,
        max_beats=1024,
        seed=11,
        batch_size=4,
        pad_align=32,
        song_locality_songs=12,
    )
    rng = np.random.default_rng(11)
    counts = np.zeros(len(charts), dtype=np.int64)
    dup_batches = 0
    n_epochs = 400
    for _ in range(n_epochs):
        batches = ds_loc._build_locality_block_batches(list(range(len(charts))), rng)
        for batch in batches:
            assert len(batch) == 4
            if len(set(batch)) < 4:
                dup_batches += 1
            for idx in batch:
                counts[idx] += 1
    assert dup_batches == 0
    rel_err = np.abs(counts / float(n_epochs) - 1.0)
    assert float(rel_err.max()) < 0.12

    ds_iid = random_dataset.ItgptRandomChartDataset(
        charts,
        max_beats=1024,
        seed=23,
        batch_size=4,
        pad_align=32,
    )
    assert ds_iid.bucket_width == 32
    assert len(set(ds_iid._chart_to_bucket)) > 4


def test_unet_deltanet_handles_32_aligned_non_64_multiple_without_nans() -> None:
    model = arch_families.build_arch_model(
        "unet_deltanet",
        d_beat=32,
        n_heads=4,
        n_layers=2,
        cnn_hidden=8,
        audio_feature_type="mert",
        n_frames_per_beat=48,
        feature_dim=16,
        dropout_rate=0.0,
        gla_chunk_size=32,
    )
    model.train()
    charts = [
        _make_synth_chart("s/0", 130, n_frames=48, feat_dim=16),
        _make_synth_chart("s/1", 150, n_frames=48, feat_dim=16),
    ]
    loader = random_dataset.build_dataloader(
        charts,
        max_beats=1024,
        seed=0,
        batch_size=2,
        pad_align=32,
    )
    inputs, slots, mask = next(iter(loader))
    inputs["audio"] = inputs["audio"].float()
    assert int(inputs["audio"].shape[1]) == 160
    assert int(inputs["audio"].shape[1]) % 64 != 0
    logits = model.forward_logits(inputs)
    assert tuple(logits.shape) == (2, 160, 48)
    assert torch.isfinite(logits).all()
    for row in range(2):
        row_len = int(mask[row].sum().item())
        assert row_len in (130, 150)
        assert torch.all(inputs["audio"][row, :row_len] == 0.25)
        assert torch.all(inputs["audio"][row, row_len:] == 0)
    loss = ((logits - slots) ** 2 * mask.unsqueeze(-1)).sum() / mask.sum().clamp_min(1)
    loss.backward()
    assert torch.isfinite(loss)
    grad_ok = all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    assert grad_ok


def test_random_dataset_weights_locality_lookahead_and_dataloader_branches() -> None:
    c0 = _make_synth_chart("s/0", 4)
    c1 = _make_synth_chart("s/1", 100)
    c2 = _make_synth_chart("s/2", 4)

    with pytest.raises(ValueError, match="difficulty_source"):
        random_dataset.ItgptRandomChartDataset(
            [c0], max_beats=64, seed=0, difficulty_source="bad"
        )
    with pytest.raises(ValueError, match="teacher_probs_per_chart"):
        random_dataset.ItgptRandomChartDataset(
            [c0], max_beats=64, seed=0, teacher_probs_per_chart=[]
        )
    with pytest.raises(ValueError, match="num_workers"):
        random_dataset.build_dataloader([c0], max_beats=64, seed=0, num_workers=-1)

    # Zero-weight bucket alongside positive-weight bucket hits b_sum==0 and b_cdf is None
    ds_w = random_dataset.ItgptRandomChartDataset(
        [c0, c1, c2],
        max_beats=128,
        seed=5,
        batch_size=2,
        chart_weights=[0.0, 1.0, 0.0],
        song_locality_songs=2,
    )
    assert ds_w._bucket_cdfs[0] is None
    rng = np.random.default_rng(5)
    # Build locality batches when rel_sum==0.0 (only zero-weight charts)
    _ = ds_w._build_locality_block_batches([0, 2], rng)
    # Carry-only merge (all buckets smaller than batch_size)
    ds_big_bs = random_dataset.ItgptRandomChartDataset(
        [c0, c1], max_beats=128, seed=1, batch_size=3, song_locality_songs=2
    )
    batches = ds_big_bs._build_locality_block_batches([0, 1], np.random.default_rng(0))
    assert batches and len(batches[0]) == 3

    # Clear _song_mean_w_by_chart to test fallback branch in _build_locality_block_batches
    ds_w._song_mean_w_by_chart = None
    _ = ds_w._build_locality_block_batches([1], rng)

    # Eager song locality iterator for batch_size=1 and batch_size=2
    it1 = iter(
        random_dataset.ItgptRandomChartDataset(
            [c0, c2], max_beats=64, seed=0, batch_size=1, song_locality_songs=1
        )
    )
    assert next(it1)[0]["audio"].shape[0] == 1
    it2 = iter(
        random_dataset.ItgptRandomChartDataset(
            [c0, c2], max_beats=64, seed=0, batch_size=2, song_locality_songs=1
        )
    )
    assert next(it2)[0]["audio"].shape[0] == 2

    # 0-beat chart with reuse_audio_buffers=True skips ring allocation
    c_zero = dataset_cache.DdclChart(
        song_key="s/zero",
        difficulty="easy",
        meter=4,
        beat_audio=np.empty((0, 4, 8), dtype=np.float16),
        stream=np.empty((0, 2), dtype=np.float32),
        slots=np.empty((0, 48), dtype=np.float32),
        memlen=0,
    )
    ds_z = random_dataset.ItgptRandomChartDataset(
        [c_zero], max_beats=64, seed=0, reuse_audio_buffers=True
    )
    assert ds_z._pack_indices([0])[0]["audio"].shape[0] == 1

    # Schedule lookahead limits and allow_next_block_load=False
    in_flight: dict[str, concurrent.futures.Future[None]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        f1 = pool.submit(lambda: None)
        f1.result()
        in_flight["already"] = f1
        ds_w._schedule_lookahead_songs(
            pool,
            in_flight,
            curr_remaining_batches=[[0]],
            next_batches=[[1]],
            warmed_block_keys=set(),
            warmed_next_keys=set(),
            advised_next=set(),
            allow_next_block_load=False,
            lookahead_limit=1,
            curr_reps=[("p0", c0, None, None), ("p2", c2, None, None)],
            next_reps=[("p1", c1, None, None)],
            protected_keys=frozenset({"p0"}),
        )
        # Re-run with allow_next_block_load=False and high limit
        ds_w._schedule_lookahead_songs(
            pool,
            in_flight,
            curr_remaining_batches=[],
            next_batches=[],
            warmed_block_keys={"p0"},
            warmed_next_keys=set(),
            advised_next=set(),
            allow_next_block_load=False,
            lookahead_limit=4,
            curr_reps=[],
            next_reps=[("p1", c1, None, None)],
            protected_keys=frozenset(),
        )
        # Re-run with allow_next_block_load=True and rep_cache_next=None while protected non-empty
        ds_w._schedule_lookahead_songs(
            pool,
            in_flight,
            curr_remaining_batches=[],
            next_batches=[],
            warmed_block_keys={"p0"},
            warmed_next_keys=set(),
            advised_next=set(),
            allow_next_block_load=True,
            lookahead_limit=4,
            curr_reps=[],
            next_reps=[("p1", c1, None, None)],
            protected_keys=frozenset({"p0"}),
        )

    # build_dataloader with num_workers > 0 constructs persistent DataLoader
    dl = random_dataset.build_dataloader([c0], max_beats=64, seed=0, num_workers=1)
    assert dl.num_workers == 1
    assert dl.persistent_workers is True

    # Force b_cdf is None branch in __iter__ with batch_size=2
    ds_bc = random_dataset.ItgptRandomChartDataset(
        [c0, c2], max_beats=64, seed=0, batch_size=2, chart_weights=[1.0, 1.0]
    )
    ds_bc._bucket_cdfs = [None for _ in ds_bc._bucket_cdfs]
    assert next(iter(ds_bc))[0]["audio"].shape[0] == 2

    # Force lookahead_limit=1 with 1 PENDING (undone) future already in_flight (hits lines 520 & 548)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        f_pending: concurrent.futures.Future[None] = concurrent.futures.Future()
        ds_w._schedule_lookahead_songs(
            pool,
            {"other": f_pending},
            curr_remaining_batches=[],
            next_batches=[],
            warmed_block_keys=set(),
            warmed_next_keys=set(),
            advised_next=set(),
            allow_next_block_load=True,
            lookahead_limit=1,
            curr_reps=[("p0", c0, None, None)],
            next_reps=[("p1", c1, None, None)],
            protected_keys=frozenset({"p0"}),
        )
        import types

        fake_cache = types.SimpleNamespace(max_songs=8, contains=lambda _k: False)
        ds_w._schedule_lookahead_songs(
            pool,
            {},
            curr_remaining_batches=[],
            next_batches=[],
            warmed_block_keys={"p0"},
            warmed_next_keys=set(),
            advised_next=set(),
            allow_next_block_load=True,
            lookahead_limit=1,
            curr_reps=[],
            next_reps=[
                ("p1", c1, fake_cache, None),
                ("p2", c2, fake_cache, None),
            ],
            protected_keys=frozenset(),
        )
        f_pending.set_result(None)
    # padded_beats=0 hits need_bytes == 0 (269->313)
    ds_z._pack_indices([0], padded_beats=0)
    # Verify eager _iter_song_locality yields full batch_size=2 batches without private patches
    ds_fin = random_dataset.ItgptRandomChartDataset(
        [c0, c2], max_beats=64, seed=0, batch_size=2, song_locality_songs=1
    )
    assert next(iter(ds_fin))[0]["audio"].shape[0] == 2
