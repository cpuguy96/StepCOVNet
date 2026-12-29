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


def test_coalesce_oversize_groups_pairs_remainder_songs_and_guards_edges() -> None:
    """Pair adjacent remainder-bearing oversize songs to eliminate half-empty B=16 passes."""
    # id_mg-like: 4x 80-flat + 1x 48-flat (all mod 32 != 0) + 1x 64-flat (exact) at L=1024,
    # plus 1x 80-flat at L=1536, plus 1x 80-flat pair that stays unpaired on CPU.
    items = [
        _mk_phase2_item("s80_a", 5, 400),
        _mk_phase2_item("s80_b", 5, 450),
        _mk_phase2_item("s64_exact", 4, 480),
        _mk_phase2_item("s48_rem", 3, 500),
        _mk_phase2_item("s80_c", 5, 520),
        _mk_phase2_item("s80_d", 5, 540),
        _mk_phase2_item("s1536_only", 5, 1100),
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
            n_variants=8,
        )
    # L=1024: (80+80=160), (48+80=128), (64 exact), (80 leftover) -> 12 full B=32 + 1 B=16
    # vs unmerged 3+3+2+2+3+3 = 16 chunks. L=1536 stays separate.
    l1024_flats = sorted(
        sum(len(s.charts) * 16 for s, _g, _o in sb)  # type: ignore[attr-defined]
        for bl, _cap, sb in cuda_groups
        if bl == 1024
    )
    assert l1024_flats == [64, 80, 128, 160]
    l1536_flats = [
        sum(len(s.charts) * 16 for s, _g, _o in sb)  # type: ignore[attr-defined]
        for bl, _cap, sb in cuda_groups
        if bl == 1536
    ]
    assert l1536_flats == [80]

    # CPU keeps every oversize song separate (exact parity with packable coalescing).
    cpu_groups = stage2_packing.group_phase2_superbatches(
        items,  # type: ignore[arg-type]
        modes=("e2e",),
        n_seeds=2,
        stage2_batch_size=32,
        device=torch.device("cpu"),
        n_variants=8,
    )
    assert len(cpu_groups) == 7

    # Direct guard branches: cap <= 0 and non-strict chunk reduction skip merge.
    p_a = _mk_phase2_item("g_a", 5, 400)
    p_b = _mk_phase2_item("g_b", 5, 420)
    zero_cap = [(1024, 0, 80, 400, [p_a]), (1024, 0, 80, 420, [p_b])]
    assert stage2_packing._coalesce_oversize_groups(zero_cap) == zero_cap  # type: ignore[arg-type]
    # 20 + 20 = 40 with cap=32 -> ceil(40/32)=2 == 1+1 (no strict reduction).
    no_gain = [(1024, 32, 52, 400, [p_a]), (1024, 32, 52, 420, [p_b])]
    # 52 + 52 = 104 with cap=32 -> ceil(104/32)=4 == 2+2 (no strict reduction).
    assert stage2_packing._coalesce_oversize_groups(no_gain) == no_gain  # type: ignore[arg-type]


def test_stage2_packing_remaining_branches() -> None:
    from stepcovnet.stage2.evaluation import static_runners

    # set_onset_model_device: None, nn.Module, empty models tuple, .model, .to() callable.
    stage2_packing.set_onset_model_device(None, "cpu")
    lin = torch.nn.Linear(2, 2)
    stage2_packing.set_onset_model_device(lin, "cpu")
    stage2_packing.set_onset_model_device(type("_W", (), {"model": lin})(), "cpu")
    stage2_packing.set_onset_model_device(
        type("_E", (), {"models": (lin,), "members": ()})(), "cpu"
    )
    called_to: list[object] = []
    stage2_packing.set_onset_model_device(
        type("_To", (), {"to": lambda _s, t: called_to.append(t)})(), "cpu"
    )
    assert called_to == ["cpu"]
    # Object with no model/models/members/to is a no-op.
    stage2_packing.set_onset_model_device(object(), "cpu")

    # _move_module_if_needed when parameter sits on another device.
    class _FakeParamModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moved_to: list[torch.device] = []
            self.p = torch.nn.Parameter(torch.zeros(2))

        def to(self, *args: object, **_kw: object) -> _FakeParamModule:  # type: ignore[override]
            self.moved_to.append(args[0])  # type: ignore[arg-type]
            return self

    fake_m = _FakeParamModule()
    assert stage2_packing._move_module_if_needed(fake_m, torch.device("cuda", 0))
    assert fake_m.moved_to == [torch.device("cuda", 0)]

    # _collect_arrow_modules: None, nn.Module, meta_stacker, tuple(nn.Module, ...).
    assert stage2_packing._collect_arrow_modules(None) == []
    assert stage2_packing._collect_arrow_modules(lin) == [lin]
    meta = torch.nn.Linear(2, 2)
    ens_meta = type("_EM", (), {"members": (lin,), "meta_stacker": meta})()
    assert stage2_packing._collect_arrow_modules(ens_meta) == [lin, meta]
    assert stage2_packing._collect_arrow_modules((lin, object())) == [lin]

    # _fused_entry_references_modules: runner.models_list (tuple, non-matching & direct), key[3] tuple.
    m_id = id(lin)
    other_lin = torch.nn.Linear(2, 2)
    r_list = type("_RL", (), {"models_list": [(other_lin, 1), (lin, 1), object()]})()
    assert stage2_packing._fused_entry_references_modules("k", r_list, {m_id})
    r_nomatch = type("_RLN", (), {"models_list": [(other_lin, 1)]})()
    assert not stage2_packing._fused_entry_references_modules("k", r_nomatch, {m_id})
    assert stage2_packing._fused_entry_references_modules(
        ("a", 1, (), (m_id,)), object(), {m_id}
    )
    assert not stage2_packing._fused_entry_references_modules(
        "not_tuple", object(), {m_id}
    )
    assert not stage2_packing._fused_entry_references_modules(
        ("a", 1, (), ()), object(), {m_id}
    )

    # _resolve_modules_cuda_device detects CUDA tensor.
    cuda_t = torch.nn.Parameter(torch.zeros(1))
    with mock.patch.object(
        torch.Tensor,
        "device",
        new_callable=mock.PropertyMock,
        return_value=torch.device("cuda", 0),
    ):
        assert stage2_packing._resolve_modules_cuda_device([lin]) == torch.device(
            "cuda", 0
        )
    _ = cuda_t

    # _evict_arrow_cuda_runners: empty runner cache + pop returning None + non-leaking compiled runner.
    k_none = ("test_pop_none", 1024, (id(lin),))

    class _FakeDict(dict):  # type: ignore[type-arg]
        def pop(self, k: object, d: object = None) -> object:
            super().pop(k, d)
            return None

    fake_cache = _FakeDict({k_none: type("_R", (), {"use_compile": True})()})
    prev_ev = static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
    with (
        mock.patch.object(static_runners, "FUSED_ENSEMBLE_RUNNER_CACHE", fake_cache),
        mock.patch.object(static_runners, "STATIC_STEP_RUNNER_CACHE", {}),
    ):
        assert stage2_packing._evict_arrow_cuda_runners(lin) == 0
    static_runners.STATIC_STEP_RUNNER_STATS["evictions"] = prev_ev

    k_comp = ("test_comp_ok", 1024, (id(lin),))
    static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k_comp] = type(  # type: ignore[assignment]
        "_RC", (), {"use_compile": True}
    )()
    try:
        with (
            mock.patch.object(
                torch.Tensor,
                "device",
                new_callable=mock.PropertyMock,
                return_value=torch.device("cuda", 0),
            ),
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(torch.cuda, "empty_cache", autospec=True),
            mock.patch.object(
                torch.cuda,
                "mem_get_info",
                return_value=(10 * 1024**3, 16 * 1024**3),
                autospec=True,
            ),
            mock.patch.object(
                torch.cuda,
                "memory_reserved",
                return_value=0,
                autospec=True,
            ),
            mock.patch.object(
                static_runners,
                "cuda_vram_snapshot",
                return_value=(0.1, 0.2, 10.0, 16.0),
                autospec=True,
            ),
            mock.patch.object(torch.compiler, "reset", autospec=True) as mock_reset,
        ):
            assert stage2_packing._evict_arrow_cuda_runners(lin) == 1
            mock_reset.assert_not_called()
    finally:
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(k_comp, None)
        static_runners.STATIC_STEP_RUNNER_STATS["evictions"] = prev_ev

    # set_arrow_model_device: None, non-device target, nn.Module, tuple, ensemble + meta_stacker.
    assert stage2_packing.set_arrow_model_device(None, "cpu") is False
    assert stage2_packing.set_arrow_model_device(lin, 123) is False
    assert stage2_packing.set_arrow_model_device(lin, "cpu") is False
    assert stage2_packing.set_arrow_model_device((lin,), "cpu") is False

    class _MetaStacker(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.ensured: list[torch.device] = []

        def ensure_eval_on_device(self, dev: torch.device) -> None:
            self.ensured.append(dev)

    ms = _MetaStacker()
    fm = _FakeParamModule()
    ens_ms = type("_EMS", (), {"members": (fm,), "meta_stacker": ms})()
    assert (
        stage2_packing.set_arrow_model_device(ens_ms, torch.device("cuda", 0)) is True
    )
    assert ms.ensured == [torch.device("cuda", 0)]

    # meta_stacker with no parameters/buffers skips ensure_eval_on_device.
    class _EmptyMetaStacker(torch.nn.Module):
        def ensure_eval_on_device(self, dev: torch.device) -> None:
            raise AssertionError(dev)

    ens_ms_empty = type(
        "_EMSE",
        (),
        {"members": (torch.nn.Module(),), "meta_stacker": _EmptyMetaStacker()},
    )()
    assert (
        stage2_packing.set_arrow_model_device(ens_ms_empty, torch.device("cuda", 0))
        is False
    )
    # meta_stacker already on target device (both ensure_eval_on_device and plain).
    assert stage2_packing.set_arrow_model_device(ens_ms, torch.device("cpu")) is False
    ms_cpu = torch.nn.Linear(2, 2)
    ens_ms_cpu = type("_EMSC", (), {"members": (lin,), "meta_stacker": ms_cpu})()
    assert (
        stage2_packing.set_arrow_model_device(ens_ms_cpu, torch.device("cpu")) is False
    )
    ms2 = _FakeParamModule()
    ens_ms2 = type("_EMS2", (), {"members": (lin,), "meta_stacker": ms2})()
    with mock.patch.object(
        torch.Tensor,
        "device",
        new_callable=mock.PropertyMock,
        return_value=torch.device("cuda", 0),
    ):
        assert stage2_packing.set_arrow_model_device(ens_ms2, "cpu") is True

    # release_beat_this_cuda_cache skips non-cache_clear attrs.
    with mock.patch.object(
        stage2_packing.beat_this_model, "load_cached_bundle", object()
    ):
        stage2_packing.release_beat_this_cuda_cache()

    # resolve_stage2_batch_size: <7.5 GiB fallback and RuntimeError fallback.
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(2 * 1024**3, 4 * 1024**3),
            autospec=True,
        ),
    ):
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 20) == 16
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            side_effect=RuntimeError("no gpu"),
            autospec=True,
        ),
    ):
        assert stage2_packing.resolve_stage2_batch_size(0, "cuda", 20) == 16

    # _padded_batch_bucket >32 and _estimate_bin_step_cost zero guard.
    assert stage2_packing._padded_batch_bucket(40) == 48
    assert stage2_packing._estimate_bin_step_cost(0, 10, 1024) == 0.0

    # _coalesce_packable_bins: zero/full hi, non-improving pair (gain<=best_gain), backfill draining lo_bin to 0.
    it_a = (4, 100, 0, object())
    it_b = (4, 50, 1, object())
    it_c = (4, 50, 2, object())
    bins = [
        [1024, 16, 0, []],
        [2048, 16, 12, [(12, 200, 3, object())]],
        [1024, 16, 8, [it_a, it_b]],
        [1024, 16, 4, [it_c]],
    ]
    out_bins = stage2_packing._coalesce_packable_bins(bins)
    assert all(b[2] > 0 for b in out_bins)
    # Non-improving Pass 1 pair (tiny lo into high-cost hi) hits gain <= best_gain,
    # and Pass 2 drains single-item lo_bin completely (rem_flat == 0).
    bins_drain = [
        [2048, 16, 12, [(12, 200, 0, object())]],
        [1024, 16, 4, [(4, 50, 1, object())]],
    ]
    drained = stage2_packing._coalesce_packable_bins(bins_drain)
    assert len(drained) == 1 and drained[0][2] == 16
    # Pass 2 drains a lo_bin to rem_flat == 0 after a longer hi_bin steals its first item.
    bins_two_stage_drain = [
        [3072, 16, 12, [(12, 300, 0, object())]],
        [2048, 16, 12, [(12, 200, 1, object())]],
        [1024, 16, 8, [(4, 100, 2, object()), (4, 50, 3, object())]],
    ]
    drained2 = stage2_packing._coalesce_packable_bins(bins_two_stage_drain)
    assert len(drained2) == 2 and all(b[2] == 16 for b in drained2)
    # Truly non-improving Pass 1 (cost_after > cost_before) because lo_flat bumps padded batch bucket.
    bins_no_gain = [
        [2048, 32, 16, [(16, 200, 0, object())]],
        [1024, 32, 1, [(1, 10, 1, object())]],
    ]
    kept_bins = stage2_packing._coalesce_packable_bins(bins_no_gain)
    assert len(kept_bins) == 2

    # _maybe_order_for_warm_graph_reuse guards: single distinct len, max_len > 3072,
    # inductor-scale steps, and mismatched batch buckets.
    g_same = [(1024, 16, 8, 100, []), (1024, 16, 8, 100, [])]
    assert (
        stage2_packing._maybe_order_for_warm_graph_reuse(g_same, has_oversize=False)
        == g_same
    )
    g_huge = [(3584, 16, 8, 100, []), (1024, 16, 8, 100, [])]
    assert (
        stage2_packing._maybe_order_for_warm_graph_reuse(g_huge, has_oversize=False)
        == g_huge
    )
    g_ind = [(1536, 16, 8, 5000, []), (1024, 16, 8, 100, [])]
    assert (
        stage2_packing._maybe_order_for_warm_graph_reuse(g_ind, has_oversize=False)
        == g_ind
    )
    g_bb = [(1536, 32, 8, 100, []), (1024, 32, 24, 100, [])]
    assert (
        stage2_packing._maybe_order_for_warm_graph_reuse(g_bb, has_oversize=False)
        == g_bb
    )

    # _order_bucket_lens_with_oversize guards: >3072, inductor steps, bb mismatch.
    assert stage2_packing._order_bucket_lens_with_oversize(
        [1024, 3584], [(1024, 16, 8, 100, [])], {3584: [(3584, 16, 20, 100, [])]}
    ) == [1024, 3584]
    assert stage2_packing._order_bucket_lens_with_oversize(
        [1024, 1536], [(1024, 16, 8, 5000, [])], {1536: [(1536, 16, 20, 100, [])]}
    ) == [1024, 1536]
    assert stage2_packing._order_bucket_lens_with_oversize(
        [1024, 1536], [(1024, 32, 24, 100, [])], {1536: [(1536, 16, 8, 100, [])]}
    ) == [1024, 1536]
    # Second entry with same bucket_len and smaller bb hits bb <= prev_bb.
    assert stage2_packing._order_bucket_lens_with_oversize(
        [1024, 1536],
        [(1024, 32, 24, 100, []), (1024, 16, 8, 100, [])],
        {1536: [(1536, 32, 24, 100, [])]},
    ) == [1536, 1024]

    # Exact-fit bin packing (slack == 0).
    exact_items = [
        _mk_phase2_item("ex1", 8, 500),
        _mk_phase2_item("ex2", 8, 500),
    ]
    exact_groups = stage2_packing.group_phase2_superbatches(
        exact_items,  # type: ignore[arg-type]
        modes=("e2e",),
        n_seeds=1,
        stage2_batch_size=16,
        device=torch.device("cpu"),
    )
    assert len(exact_groups) == 1

    # resolve_arrow_ensemble_size when members has no __len__.
    assert (
        stage2_packing.resolve_arrow_ensemble_size(type("_N", (), {"members": 42})())
        == 1
    )

    # should_compile_step_inductor with total_steps != None and min_total_steps=0.
    assert stage2_packing.should_compile_step_inductor(
        1024, 4, total_steps=10, min_total_steps=0
    )
    assert not stage2_packing.should_compile_step_inductor(
        1024, 2, total_steps=10, min_total_steps=0
    )
