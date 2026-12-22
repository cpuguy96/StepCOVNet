import pytest
import torch

from stepcovnet.stage2.evaluation import hold_lookahead_runner_pool as pool


def test_sync_gc_empty_cache_skips_safely_on_cpu_only_torch_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    pool._sync_gc_empty_cache(torch.device("cuda:0"))
    assert calls == []


def test_sync_gc_empty_cache_propagates_real_cuda_runtime_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _boom_sync(_d: object = None) -> None:
        raise RuntimeError("cuda sync fault")

    monkeypatch.setattr(torch.cuda, "synchronize", _boom_sync)
    with pytest.raises(RuntimeError, match="cuda sync fault"):
        pool._sync_gc_empty_cache(torch.device("cuda:0"))

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)

    def _boom_empty() -> None:
        raise RuntimeError("cuda empty_cache fault")

    monkeypatch.setattr(torch.cuda, "empty_cache", _boom_empty)
    with pytest.raises(RuntimeError, match="cuda empty_cache fault"):
        pool._sync_gc_empty_cache(torch.device("cuda:0"))


def test_runner_pool_eviction_capture_hits_and_gather_simulated_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    from unittest import mock

    from stepcovnet.stage2 import config, constants
    from stepcovnet.stage2.evaluation import (
        hold_lookahead_runner as runner_mod,
    )
    from stepcovnet.stage2.evaluation import (
        hold_lookahead_state,
        static_runners,
    )

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def init_freerun_cache(self, *_a: object, **_kw: object) -> dict[str, object]:
            return {"pos_offset": 0, "max_cache_len": 4}

        def forward_step(
            self,
            tok: torch.Tensor,
            _aux: torch.Tensor,
            cache: dict[str, object],
            **_kw: object,
        ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
            return {"logits": torch.zeros((tok.shape[0], 1, 256))}, cache

    class _FakeRunner:
        def __init__(
            self, mdl: torch.nn.Module, load_ok: bool = True, gather_ok: bool = True
        ) -> None:
            self.model = mdl
            self.cache: dict[str, object] = {"pos_offset": 0, "max_cache_len": 4}
            self._load_ok = load_ok
            self._gather_ok = gather_ok

        def load_from_cache(self, *_a: object, **_kw: object) -> bool:
            return self._load_ok

        def gather_rows(self, *_a: object, **_kw: object) -> bool:
            return self._gather_ok

    mdl = _FakeModel()
    ds = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=4,
    )
    mc = config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT)
    exp = config.SelectionExperimentConfig(
        dataset=ds, model=mc, run=config.SelectionRunConfig()
    )
    mp = {"model": mdl, "ds": ds, "mc": mc, "exp": exp}
    src_c: dict[str, object] = {"pos_offset": 0, "max_cache_len": 4}
    fake_cuda = types.SimpleNamespace(type="cuda", index=0)

    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    runner_mod.LOOKAHEAD_STEP_RUNNER_CACHE.clear()
    try:
        # Invalid mp -> None
        assert (
            pool.get_or_create_lookahead_runner(
                {},
                src_c,
                n_beams=2,
                bucket_len=8,
                device=fake_cuda,
                amp_dtype=None,
                act_dtype=torch.float32,  # type: ignore[arg-type]
            )
            is None
        )
        # Hard low VRAM fallback -> None
        with mock.patch.object(
            static_runners,
            "cuda_vram_snapshot",
            return_value=(7.5, 7.6, 0.1, 8.0),
            autospec=True,
        ):
            assert (
                pool.get_or_create_lookahead_runner(
                    mp,
                    src_c,
                    n_beams=2,
                    bucket_len=8,
                    device=fake_cuda,
                    amp_dtype=None,
                    act_dtype=torch.float32,  # type: ignore[arg-type]
                )
                is None
            )
        # Capture success + warm hit + evict_single + evict_lookahead_runners(min_bucket_len)
        from stepcovnet.stage2.evaluation import member_prefill_inplace

        created = _FakeRunner(mdl)
        orig_zeros = torch.zeros
        orig_ones = torch.ones
        with (
            mock.patch.object(
                static_runners,
                "cuda_vram_snapshot",
                return_value=(1.0, 2.0, 5.0, 8.0),
                autospec=True,
            ),
            mock.patch.object(
                member_prefill_inplace,
                "init_member_cache_padded",
                return_value=dict(src_c),
                autospec=True,
            ),
            mock.patch(
                "torch.zeros",
                lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
            ),
            mock.patch(
                "torch.ones",
                lambda shape, **kw: orig_ones(shape, dtype=kw.get("dtype")),
            ),
        ):
            with mock.patch.object(
                runner_mod,
                "StaticLookaheadStepRunner",
                return_value=created,
                autospec=True,
            ):
                r1 = pool.get_or_create_lookahead_runner(
                    mp,
                    src_c,
                    n_beams=2,
                    bucket_len=8,
                    device=fake_cuda,
                    amp_dtype=None,
                    act_dtype=torch.float32,  # type: ignore[arg-type]
                )
                assert r1 is created
                # Warm hit
                r2 = pool.get_or_create_lookahead_runner(
                    mp,
                    src_c,
                    n_beams=2,
                    bucket_len=8,
                    device=fake_cuda,
                    amp_dtype=None,
                    act_dtype=torch.float32,  # type: ignore[arg-type]
                )
                assert r2 is created
                # Evict smaller bucket
                assert (
                    pool.evict_lookahead_runners(
                        [mdl], min_bucket_len=16, device=fake_cuda
                    )
                    == 1
                )  # type: ignore[arg-type]
                # Evict single (miss then hit)
                assert not pool.evict_single_lookahead_runner(created, device=fake_cuda)  # type: ignore[arg-type]
                runner_mod.LOOKAHEAD_STEP_RUNNER_CACHE[mdl] = {(4, (8, "k")): created}  # type: ignore[assignment]
                assert pool.evict_single_lookahead_runner(created, device=fake_cuda)  # type: ignore[arg-type]
            # Cache cap eviction + init failure fallback
            runner_mod.LOOKAHEAD_STEP_RUNNER_CACHE[mdl] = {
                (4, (16, "k1")): _FakeRunner(mdl),  # type: ignore[dict-item]
                (4, (16, "k2")): _FakeRunner(mdl),  # type: ignore[dict-item]
                (4, (16, "k3")): _FakeRunner(mdl),  # type: ignore[dict-item]
            }
            with mock.patch.object(
                runner_mod,
                "StaticLookaheadStepRunner",
                side_effect=RuntimeError("cap fail"),
                autospec=True,
            ):
                assert (
                    pool.get_or_create_lookahead_runner(
                        mp,
                        src_c,
                        n_beams=2,
                        bucket_len=8,
                        device=fake_cuda,
                        amp_dtype=None,
                        act_dtype=torch.float32,  # type: ignore[arg-type]
                    )
                    is None
                )
        # init_member_cache_padded raising -> _allocate_static_cache_from_src returns None -> fallback
        with (
            mock.patch.object(
                static_runners,
                "cuda_vram_snapshot",
                return_value=(1.0, 2.0, 5.0, 8.0),
                autospec=True,
            ),
            mock.patch.object(
                member_prefill_inplace,
                "init_member_cache_padded",
                side_effect=RuntimeError("alloc fail"),
                autospec=True,
            ),
            mock.patch(
                "torch.zeros",
                lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
            ),
            mock.patch(
                "torch.ones",
                lambda shape, **kw: orig_ones(shape, dtype=kw.get("dtype")),
            ),
        ):
            assert (
                pool.get_or_create_lookahead_runner(
                    mp,
                    src_c,
                    n_beams=2,
                    bucket_len=8,
                    device=fake_cuda,
                    amp_dtype=None,
                    act_dtype=torch.float32,  # type: ignore[arg-type]
                )
                is None
            )
        # gather_lookahead_active_caches with active runner (success and failure fallback)
        mc_k4 = config.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT)
        mp_k4 = {
            "model": mdl,
            "ds": ds,
            "mc": mc_k4,
            "exp": config.SelectionExperimentConfig(
                dataset=ds, model=mc_k4, run=config.SelectionRunConfig()
            ),
        }
        r_ok = _FakeRunner(mdl, gather_ok=True)
        r_bad = _FakeRunner(mdl, gather_ok=False)
        with mock.patch.object(
            hold_lookahead_state,
            "gather_freerun_cache",
            return_value={"g": 1},
            autospec=True,
        ):
            cs_ok, mh_ok = pool.gather_lookahead_active_caches(
                [mp_k4],
                [r_ok.cache],
                torch.zeros((1, 2, 3)),
                [0, 1],
                n_prev=2,
                active_runners=[r_ok],  # type: ignore[list-item]
                device=torch.device("cpu"),
                member_indices=[0],
            )
            assert cs_ok[0] is r_ok.cache and mh_ok is not None
            runners_bad: list[object] = [r_bad]
            cs_bad, _ = pool.gather_lookahead_active_caches(
                [mp_k4],
                [r_bad.cache],
                None,
                [0, 1],
                n_prev=2,
                active_runners=runners_bad,  # type: ignore[arg-type]
                device=torch.device("cpu"),
                member_indices=None,
            )
            assert cs_bad[0] == {"g": 1} and runners_bad[0] is None
            # Cover _cache_signature & _allocate_static_cache_from_src mem fallback keys (63->65, 66->68, 128->130, 131->133)
            # plus evict_single no-op (224->226) and soft-VRAM eviction recovering >= _HARD_CAPTURE_FREE_GB (298->302)
            # and prepare_lookahead_beam_caches runner load hit / non-k4 gather (401->405, 485->489, 490->501)
            mem_src: dict[str, object] = {
                "pos_offset": 0,
                "max_cache_len": 4,
                "audio_ctx_mem": torch.zeros((1, 4, 2)),
                "b_ctx_mem": torch.zeros((1, 4, 2)),
            }
            direct_src: dict[str, object] = {
                "pos_offset": 0,
                "max_cache_len": 4,
                "audio_ctx": torch.zeros((1, 4, 2)),
                "biaudio_ctx": torch.zeros((1, 4, 2)),
            }
            assert pool._cache_signature(
                mem_src,
                device=torch.device("cpu"),
                bucket_len=4,
                max_cache_len=4,
                amp_dtype=None,
                act_dtype=torch.float32,
                aux_dim=2,
                include_motif_v3=False,
                cand_slots=0,
                cand_dim=0,
                use_compile=False,
            )
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    side_effect=[(7.0, 7.2, 0.4, 8.0), (1.0, 2.0, 5.0, 8.0)],
                    autospec=True,
                ),
                mock.patch.object(
                    member_prefill_inplace,
                    "init_member_cache_padded",
                    return_value=dict(mem_src),
                    autospec=True,
                ),
                mock.patch.object(
                    runner_mod,
                    "StaticLookaheadStepRunner",
                    return_value=created,
                    autospec=True,
                ),
                mock.patch(
                    "torch.zeros",
                    lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
                ),
                mock.patch(
                    "torch.ones",
                    lambda shape, **kw: orig_ones(shape, dtype=kw.get("dtype")),
                ),
            ):
                assert (
                    pool.get_or_create_lookahead_runner(
                        mp,
                        mem_src,
                        n_beams=2,
                        bucket_len=8,
                        device=fake_cuda,
                        amp_dtype=None,
                        act_dtype=torch.float32,  # type: ignore[arg-type]
                    )
                    is created
                )
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(1.0, 2.0, 5.0, 8.0),
                    autospec=True,
                ),
                mock.patch.object(
                    member_prefill_inplace,
                    "init_member_cache_padded",
                    return_value=dict(direct_src),
                    autospec=True,
                ),
                mock.patch.object(
                    runner_mod,
                    "StaticLookaheadStepRunner",
                    return_value=created,
                    autospec=True,
                ),
                mock.patch(
                    "torch.zeros",
                    lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
                ),
                mock.patch(
                    "torch.ones",
                    lambda shape, **kw: orig_ones(shape, dtype=kw.get("dtype")),
                ),
            ):
                assert (
                    pool.get_or_create_lookahead_runner(
                        mp,
                        direct_src,
                        n_beams=2,
                        bucket_len=8,
                        device=fake_cuda,
                        amp_dtype=None,
                        act_dtype=torch.float32,  # type: ignore[arg-type]
                    )
                    is created
                )
            # Evict runner cache cap (lines 288-290): fill with >= _MAX_RUNNERS_PER_MODEL entries of larger bucket
            runner_mod.LOOKAHEAD_STEP_RUNNER_CACHE[mdl] = {
                (4, (16, f"cap_{i}")): _FakeRunner(mdl)  # type: ignore[dict-item]
                for i in range(pool._MAX_RUNNERS_PER_MODEL + 1)
            }
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(1.0, 2.0, 5.0, 8.0),
                    autospec=True,
                ),
                mock.patch.object(
                    member_prefill_inplace,
                    "init_member_cache_padded",
                    return_value=dict(src_c),
                    autospec=True,
                ),
                mock.patch.object(
                    runner_mod,
                    "StaticLookaheadStepRunner",
                    return_value=created,
                    autospec=True,
                ),
                mock.patch(
                    "torch.zeros",
                    lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
                ),
                mock.patch(
                    "torch.ones",
                    lambda shape, **kw: orig_ones(shape, dtype=kw.get("dtype")),
                ),
            ):
                assert (
                    pool.get_or_create_lookahead_runner(
                        mp,
                        src_c,
                        n_beams=2,
                        bucket_len=8,
                        device=fake_cuda,
                        amp_dtype=None,
                        act_dtype=torch.float32,  # type: ignore[arg-type]
                    )
                    is created
                )
            # prepare_lookahead_beam_caches with non-k4 member + runner reuse (401->405)
            # and gather_lookahead_active_caches with non-k4 and r_obj=None (485->489, 490->501)
            orig_to = torch.Tensor.to
            with (
                mock.patch.object(
                    pool,
                    "get_or_create_lookahead_runner",
                    return_value=created,
                    autospec=True,
                ),
                mock.patch.object(
                    torch.Tensor,
                    "to",
                    lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
                ),
                mock.patch(
                    "torch.empty",
                    lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
                ),
            ):
                bc_p, _mh_p, ar_p = pool.init_lookahead_beam_caches_and_runners(
                    [mp],
                    [src_c],
                    None,
                    [0, 0],
                    device=fake_cuda,  # type: ignore[arg-type]
                    step_idx=0,
                    bucket_len=8,
                    amp_dtype=None,
                    act_dtype=torch.float32,
                    member_indices=None,
                    enable_runners=True,
                    peak_beams=2,
                    use_compile=False,
                )
                assert len(bc_p) == 1 and ar_p[0] is created
            runners_mix: list[object] = [None, r_ok, r_ok]
            cs_mix, _ = pool.gather_lookahead_active_caches(
                [mp, mp_k4, mp_k4],
                [src_c, r_ok.cache, r_ok.cache],
                None,
                [0, 1],
                n_prev=2,
                active_runners=runners_mix,  # type: ignore[arg-type]
                device=torch.device("cpu"),
                member_indices=None,
            )
            assert len(cs_mix) == 3
            # evict_single_lookahead_runner with per_model non-empty & non-matching (224->226)
            runner_mod.LOOKAHEAD_STEP_RUNNER_CACHE[mdl] = {
                (4, (8, "other")): _FakeRunner(mdl)  # type: ignore[dict-item]
            }
            assert not pool.evict_single_lookahead_runner(created, device=fake_cuda)  # type: ignore[arg-type]
    finally:
        runner_mod.LOOKAHEAD_STEP_RUNNER_CACHE.clear()
