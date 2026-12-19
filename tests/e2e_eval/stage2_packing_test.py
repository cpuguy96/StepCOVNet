from __future__ import annotations

from unittest import mock

import torch

from stepcovnet.e2e_eval import stage2_packing


def test_should_compile_step_inductor_ensemble_break_even() -> None:
    """Compile overhead scales with ensemble_size so sub-4096 step buckets stay eager."""
    assert not stage2_packing.should_compile_step_inductor(
        1024, 3, ensemble_size=1, total_steps=2453
    )
    assert stage2_packing.should_compile_step_inductor(
        1024, 4, ensemble_size=1, total_steps=4096
    )
    # 10-model OOD L=1024 (2453 steps) stays eager because compile cost scales with ensemble_size.
    assert not stage2_packing.should_compile_step_inductor(
        1024, 3, ensemble_size=10, total_steps=2453
    )
    assert stage2_packing.should_compile_step_inductor(
        1024, 7, ensemble_size=10, total_steps=5064
    )
    assert not stage2_packing.should_compile_step_inductor(
        1536, 1, ensemble_size=10, total_steps=1535
    )


def test_resolve_stage2_batch_size_supports_bucket_24() -> None:
    """Auto Stage-2 batch size uses 24 for 17..24 charts on >= 7.5 GiB CUDA."""
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(7 * 1024**3, 8 * 1024**3),
            autospec=True,
        ),
    ):
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 16) == 16
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 20) == 24
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 24) == 24
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 25) == 32


def _mk_phase2_item(
    key: str, n_charts: int, n_onsets: int
) -> tuple[object, dict[str, object], dict[str, list[object]]]:
    import numpy as np

    from stepcovnet import beat_tracking
    from stepcovnet.e2e_eval import types

    t_seq = np.linspace(1.0, 20.0, n_onsets, dtype=np.float64)
    bt = np.arange(0.0, 21.0, 0.5, dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=bt, downbeat_times=bt[::4], bpm=120.0, tracker="oracle"
    )
    charts = tuple(
        types.E2eChartGroundTruth(
            song_key=key,
            normalized_id=key,
            difficulty=f"d{i}",
            meter=5 + i,
            gt_times_sec=t_seq,
            gt_arrow_codes=np.ones(n_onsets, dtype=np.int64),
            n_gt_beats=max(1, int(bt.size - 1)),
            target_density=float(n_onsets) / float(max(1, int(bt.size - 1))),
            gt_beats=np.zeros(n_onsets, dtype=np.float64),
        )
        for i in range(n_charts)
    )
    song = types.E2eSongGroup(
        song_key=key,
        normalized_id=key,
        audio_path=f"{key}.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=charts,
    )
    return (song, {"e2e": grid}, {"e2e": [t_seq for _ in charts]})


def test_group_phase2_superbatches_coalesces_sweet3_and_orders_for_warm_reuse() -> None:
    """CUDA coalescing merges singleton 1536/2048 bins into 3072 and backfills free slots."""
    items = [
        *[_mk_phase2_item(f"s1024_{i:02d}", 1, 600 + 18 * i) for i in range(20)],
        *[_mk_phase2_item(f"s1536_{i:02d}", 1, 1100 + 40 * i) for i in range(9)],
        _mk_phase2_item("s2048_00", 1, 1904),
        _mk_phase2_item("s3072_00", 2, 2613),
    ]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(7 * 1024**3, 8 * 1024**3),
            autospec=True,
        ),
    ):
        groups = stage2_packing.group_phase2_superbatches(
            items,  # type: ignore[arg-type]
            modes=("e2e",),
            n_seeds=1,
            stage2_batch_size=0,
            device=torch.device("cuda"),
        )
    # 4 singleton buckets (20@1024, 9@1536, 1@2048, 2@3072) coalesce into
    # 2 full 16-chart superbatches ordered [3072, 1024] for warm graph reuse.
    assert len(groups) == 2
    assert [g[0] for g in groups] == [3072, 1024]
    counts = [sum(len(s.charts) for s, _g, _o in g[2]) for g in groups]
    assert counts == [16, 16]
    # Shortest 16 songs remain in the L=1024 bin while longest 4 moved into L=3072.
    max_n_short = max(len(arr) for _s, _g, o in groups[1][2] for arr in o["e2e"])
    assert max_n_short == 600 + 18 * 15


def test_group_phase2_superbatches_coalesces_cute_and_keeps_cpu_unmerged() -> None:
    """Cute-like 15@1024 + 15@1536 coalesces to 30@1536 on CUDA, stays separate on CPU."""
    items = [
        *[_mk_phase2_item(f"c1024_{i:02d}", 5, 650 + 20 * i) for i in range(15)],
        *[_mk_phase2_item(f"c1536_{i:02d}", 5, 1300 + 50 * i) for i in range(3)],
    ]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(7 * 1024**3, 8 * 1024**3),
            autospec=True,
        ),
    ):
        cuda_groups = stage2_packing.group_phase2_superbatches(
            items,  # type: ignore[arg-type]
            modes=("e2e",),
            n_seeds=1,
            stage2_batch_size=0,
            device=torch.device("cuda"),
        )
    assert [g[0] for g in cuda_groups] == [1536, 1024, 1024]
    assert [sum(len(s.charts) for s, _g, _o in g[2]) for g in cuda_groups] == [
        30,
        30,
        30,
    ]

    cpu_groups = stage2_packing.group_phase2_superbatches(
        items,  # type: ignore[arg-type]
        modes=("e2e",),
        n_seeds=1,
        stage2_batch_size=32,
        device=torch.device("cpu"),
    )
    assert [g[0] for g in cpu_groups] == [1024, 1024, 1024, 1536]


def test_set_arrow_model_device_cpu_evicts_fused_and_static_runners() -> None:
    """Offloading Stage-2 to CPU evicts only owned fused and per-model CUDA runners."""
    from stepcovnet.stage2.evaluation import static_runners

    mod = torch.nn.Linear(4, 4)
    other_mod = torch.nn.Linear(4, 4)

    class _Member:
        def __init__(self, m: torch.nn.Module) -> None:
            self.model = m

    class _Wrapper:
        def __init__(self, m: torch.nn.Module) -> None:
            self.members = (_Member(m),)
            self.meta_stacker = None

    wrapper = _Wrapper(mod)
    owned_key = ("test_fused_owned", 1024, (id(mod),))
    other_key = ("test_fused_other", 1024, (id(other_mod),))
    prev_evictions = static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
    static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[owned_key] = object()  # type: ignore[assignment]
    static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[other_key] = object()  # type: ignore[assignment]
    static_runners.STATIC_STEP_RUNNER_CACHE[mod] = {(4, 1024): object()}  # type: ignore[assignment]
    try:
        moved = stage2_packing.set_arrow_model_device(wrapper, "cpu")
        assert moved is True
        assert owned_key not in static_runners.FUSED_ENSEMBLE_RUNNER_CACHE
        assert other_key in static_runners.FUSED_ENSEMBLE_RUNNER_CACHE
        assert not static_runners.STATIC_STEP_RUNNER_CACHE.get(mod)
        assert (
            static_runners.STATIC_STEP_RUNNER_STATS["evictions"] == prev_evictions + 2
        )
    finally:
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(owned_key, None)
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(other_key, None)
        static_runners.STATIC_STEP_RUNNER_CACHE.pop(mod, None)
        static_runners.STATIC_STEP_RUNNER_STATS["evictions"] = prev_evictions


def test_devices_match_treats_unindexed_cuda_as_wildcard() -> None:
    """Unindexed ``torch.device('cuda')`` matches indexed ``cuda:0`` without churn."""
    assert stage2_packing._devices_match(torch.device("cuda", 0), torch.device("cuda"))
    assert stage2_packing._devices_match(torch.device("cuda"), torch.device("cuda", 0))
    assert not stage2_packing._devices_match(
        torch.device("cuda", 0), torch.device("cuda", 1)
    )
    assert not stage2_packing._devices_match(torch.device("cpu"), torch.device("cuda"))


def test_evict_arrow_cuda_runners_resets_compiler_on_constrained_gpu_leak() -> None:
    """On <=10.5 GiB GPUs, evicting compiled fused runners resets Inductor if >=0.4G lingers."""
    from stepcovnet.stage2.evaluation import static_runners

    mod = torch.nn.Linear(4, 4)
    owned_key = ("test_compiled_leak", 1024, (id(mod),))

    class _CompiledRunner:
        use_compile = True

    prev_evictions = static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
    static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[owned_key] = _CompiledRunner()  # type: ignore[assignment]
    try:
        with (
            mock.patch.object(
                stage2_packing,
                "_resolve_modules_cuda_device",
                return_value=torch.device("cuda", 0),
                autospec=True,
            ),
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(torch.cuda, "empty_cache", autospec=True),
            mock.patch.object(
                static_runners, "_has_vram_headroom", return_value=True, autospec=True
            ),
            mock.patch.object(
                static_runners,
                "cuda_vram_snapshot",
                return_value=(0.56, 0.80, 5.5, 8.0),
                autospec=True,
            ),
            mock.patch.object(torch.compiler, "reset", autospec=True) as mock_reset,
        ):
            evicted = stage2_packing._evict_arrow_cuda_runners(mod)
        assert evicted == 1
        mock_reset.assert_called_once()
    finally:
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(owned_key, None)
        static_runners.STATIC_STEP_RUNNER_STATS["evictions"] = prev_evictions


def test_release_hdemucs_cuda_cache_clears_model_and_sep_cache() -> None:
    """Releasing HDemucs cache after Phase-1 drops cached stem model references."""
    from stepcovnet.slot48 import stems48

    stems48._HDEMUCS_CACHE["cuda:0"] = torch.nn.Linear(2, 2)
    try:
        cleared = stage2_packing.release_hdemucs_cuda_cache()
        assert cleared >= 1
        assert not stems48._HDEMUCS_CACHE
    finally:
        stems48._HDEMUCS_CACHE.clear()


def test_group_phase2_superbatches_emits_oversize_before_packed_on_cuda() -> None:
    """On CUDA, emit oversize (cap=32) groups before packed (n=24) groups per bucket_len."""
    items = [
        _mk_phase2_item("s1024_pack_a", 1, 500),
        _mk_phase2_item("s1024_pack_b", 1, 700),
        _mk_phase2_item("s1024_over", 5, 800),
        _mk_phase2_item("s1536_pack_a", 1, 1200),
        _mk_phase2_item("s1536_pack_b", 1, 1300),
        _mk_phase2_item("s1536_over", 5, 1400),
        _mk_phase2_item("s2048_pack_a", 1, 1700),
        _mk_phase2_item("s2048_pack_b", 1, 1800),
        _mk_phase2_item("s2048_over", 5, 1900),
    ]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(7 * 1024**3, 8 * 1024**3),
            autospec=True,
        ),
    ):
        cuda_groups = stage2_packing.group_phase2_superbatches(
            items,  # type: ignore[arg-type]
            modes=("e2e",),
            n_seeds=2,
            stage2_batch_size=0,
            device=torch.device("cuda"),
            n_variants=6,
        )
    # Within each bucket_len (1024, 1536, 2048), the 5-chart oversize song (60 flat)
    # must precede the packed 2x1-chart group (24 flat) to avoid (24,L)->(32,L) churn.
    by_len_flats: dict[int, list[int]] = {}
    for bl, _cap, sb in cuda_groups:
        n_flat = sum(len(s.charts) * 12 for s, _g, _o in sb)  # type: ignore[attr-defined]
        by_len_flats.setdefault(bl, []).append(n_flat)
    assert by_len_flats == {
        1024: [60, 24],
        1536: [60, 24],
        2048: [60, 24],
    }

    cpu_groups = stage2_packing.group_phase2_superbatches(
        items,  # type: ignore[arg-type]
        modes=("e2e",),
        n_seeds=2,
        stage2_batch_size=32,
        device=torch.device("cpu"),
        n_variants=6,
    )
    cpu_by_len_flats: dict[int, list[int]] = {}
    for bl, _cap, sb in cpu_groups:
        n_flat = sum(len(s.charts) * 12 for s, _g, _o in sb)  # type: ignore[attr-defined]
        cpu_by_len_flats.setdefault(bl, []).append(n_flat)
    assert cpu_by_len_flats == {
        1024: [24, 60],
        1536: [24, 60],
        2048: [24, 60],
    }


def test_group_phase2_superbatches_orders_small_oversize_run_descending_on_cuda() -> (
    None
):
    """Small non-Inductor CUDA runs with an oversize song at max_len reuse one graph."""
    items = [
        _mk_phase2_item("s1024_pack", 2, 700),
        _mk_phase2_item("s1536_over", 5, 1300),
    ]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(7 * 1024**3, 8 * 1024**3),
            autospec=True,
        ),
    ):
        groups = stage2_packing.group_phase2_superbatches(
            items,  # type: ignore[arg-type]
            modes=("e2e",),
            n_seeds=2,
            stage2_batch_size=0,
            device=torch.device("cuda"),
            n_variants=4,
        )
    assert [g[0] for g in groups] == [1536, 1024]
