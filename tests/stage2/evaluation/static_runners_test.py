from __future__ import annotations

import unittest
import weakref
from typing import cast
from unittest import mock

import torch

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.evaluation import static_runners


class StaticRunnersTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in static_runners.__all__))
        for sym in static_runners.__all__:
            self.assertTrue(hasattr(static_runners, sym), sym)

    def test_tensor_padding_stats_and_eviction(self) -> None:
        with static_runners.inductor_freezing_context():
            t = torch.ones((1, 3, 2), dtype=torch.float32)
            padded = static_runners.pad_time_tensor(t, 5)
            assert padded is not None
            self.assertEqual(tuple(padded.shape), (1, 5, 2))
            dst = torch.zeros((1, 5, 2), dtype=torch.float32)
            static_runners.copy_padded_time_tensor(dst, t)
            self.assertEqual(float(dst[:, :3].sum()), 6.0)

        cache = {
            "prefill_snapshot": {
                "lstm": (torch.ones((1, 2, 2)), torch.ones((1, 2, 2)))
            },
            "lstm_hidden": (
                torch.zeros((2, 2, 2), dtype=torch.float32),
                torch.zeros((2, 2, 2), dtype=torch.float32),
            ),
        }
        static_runners.reset_static_mutable_state(cache, batch_size=2)
        self.assertEqual(float(cache["lstm_hidden"][0].sum()), 0.0)

        fresh = {
            "prefill_snapshot": {
                "lstm": (torch.full((1, 2, 2), 2.0), torch.full((1, 2, 2), 3.0))
            }
        }
        static_runners.copy_static_song_cache_inputs(cache, fresh, batch_size=2)
        self.assertEqual(float(cache["prefill_snapshot"]["lstm"][0].sum()), 4.0)

        stats = static_runners.get_static_step_runner_stats()
        self.assertIn("hits", stats)
        self.assertIsNone(static_runners.cuda_vram_snapshot(torch.device("cpu")))

        mdl = torch.nn.Linear(2, 2)
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="idx.json"),
            model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {
            (1, 8, torch.float32, False, 0, 1, False, 4): cast(
                static_runners.StaticMemberStepRunner, object()
            )
        }
        try:
            evicted = static_runners.evict_stale_static_runners(
                [(mdl, exp)], b_cnt=2, bucket_len=16, device=torch.device("cpu")
            )
            self.assertEqual(evicted, 1)
        finally:
            static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

        self.assertEqual(
            static_runners.evict_stale_fused_runners(
                None, [(mdl, exp)], device=torch.device("cpu")
            ),
            0,
        )
        host_t, host_arr = static_runners.alloc_pinned_host_pair((2, 4), torch.float32)
        self.assertEqual(tuple(host_t.shape), (2, 4))
        self.assertEqual(host_arr.shape, (2, 4))

    def test_evict_stale_fused_runners_lru2_and_vram_headroom(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="idx.json"),
            model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        mdl = torch.nn.Linear(2, 2)

        class _CompiledRunner:
            use_compile = True

        r1 = _CompiledRunner()
        r2 = _CompiledRunner()
        r1_ref = weakref.ref(r1)
        k1 = (32, 1024, (id(mdl),))
        k2 = (16, 1024, (id(mdl),))
        k_same_bucket = (8, 1024, (id(mdl),))
        k_asc_bucket = (32, 1536, (id(mdl),))
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k1] = r1
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = r2
        del r1, r2
        try:
            ref_dead_before_gc: list[bool] = []

            def _spy_gc() -> int:
                ref_dead_before_gc.append(r1_ref() is None)
                return 0

            # With ample VRAM headroom (free >= 3.5 GB, reserved <= 65%) and non-smaller
            # bucket_len, keeps LRU-2, drops popped ref BEFORE gc.collect(), and skips reset.
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(1.5, 2.0, 4.5, 8.0),
                    autospec=True,
                ),
                mock.patch("gc.collect", side_effect=_spy_gc, autospec=True),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted = static_runners.evict_stale_fused_runners(
                    k_same_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted, 1)
            self.assertEqual(ref_dead_before_gc, [True])
            self.assertNotIn(k1, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE)
            self.assertIn(k2, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE)
            mock_reset.assert_not_called()

            # Ascending bucket_len (1024 -> 1536) always evicts smaller 1024 runner
            # even with high VRAM headroom, while still skipping torch.compiler.reset().
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(1.5, 2.0, 4.5, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted_asc = static_runners.evict_stale_fused_runners(
                    k_asc_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted_asc, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_not_called()

            # Cross-suite descending bucket_len (2048 -> 1024) also evicts stale long-seq
            # graph immediately even with high VRAM headroom so multi-suite runs keep headroom.
            k_prev_long = (13, 2048, (id(mdl),))
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k_prev_long] = _CompiledRunner()
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(1.5, 2.0, 4.5, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted_desc = static_runners.evict_stale_fused_runners(
                    k_same_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted_desc, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_not_called()

            # Under tight GPU VRAM (< 3.5 GB free), evicts even same-bucket LRU.
            # Only calls torch.compiler.reset() when critically low (< 1.0 GB or > 85%).
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = _CompiledRunner()
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(4.5, 5.2, 1.8, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted_mid = static_runners.evict_stale_fused_runners(
                    k_same_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted_mid, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_not_called()

            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = _CompiledRunner()
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(6.5, 7.2, 0.5, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted_low = static_runners.evict_stale_fused_runners(
                    k_same_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted_low, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_called_once()

            # Full flush (active_key=None) with empty loaded_models on constrained <=10.5 GB GPU
            # resets Inductor when compiled memory remains allocated (>=0.4 GB) even with >=1.0 GB free.
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = _CompiledRunner()
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(1.2, 2.0, 4.5, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted_all = static_runners.evict_stale_fused_runners(
                    None, [], device=torch.device("cuda"), evict_static=False
                )
            self.assertEqual(evicted_all, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_called_once()

            # Negative guards: never trigger constrained_compiled_leak reset when
            # loaded_models remain resident, GPU >10.5 GB, alloc <0.4 GB, or non-compiled runner.
            for label, runner_obj, models_arg, snap_val in (
                ("live_models", _CompiledRunner(), [(mdl, exp)], (1.2, 2.0, 4.5, 8.0)),
                ("large_gpu", _CompiledRunner(), [], (1.2, 2.0, 18.0, 24.0)),
                ("low_alloc", _CompiledRunner(), [], (0.2, 1.0, 6.0, 8.0)),
                ("non_compiled", object(), [], (1.2, 2.0, 4.5, 8.0)),
            ):
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = runner_obj
                with (
                    mock.patch.object(
                        static_runners,
                        "cuda_vram_snapshot",
                        return_value=snap_val,
                        autospec=True,
                    ),
                    mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                    mock.patch("torch.cuda.empty_cache", autospec=True),
                ):
                    evicted_guard = static_runners.evict_stale_fused_runners(
                        None,
                        models_arg,
                        device=torch.device("cuda"),
                        evict_static=False,
                    )
                self.assertEqual(evicted_guard, 1, msg=label)
                mock_reset.assert_not_called()
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()

    def test_evict_stale_fused_runners_does_not_double_count_static_evictions(
        self,
    ) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="idx.json"),
            model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        mdl = torch.nn.Linear(2, 2)
        k_s1 = (1, 8, torch.float32, False, 0, 1, False, 4)
        k_s2 = (2, 16, torch.float32, False, 0, 1, False, 4)
        k_f1 = (32, 1024, (id(mdl),))
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
        static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)
        try:
            # Mixed eviction: 1 fused + 2 static -> total 3, stats delta must be 3 (not 5).
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k_f1] = object()
            static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {
                k_s1: cast(static_runners.StaticMemberStepRunner, object()),
                k_s2: cast(static_runners.StaticMemberStepRunner, object()),
            }
            before = static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
            evicted = static_runners.evict_stale_fused_runners(
                None, [(mdl, exp)], device=torch.device("cpu")
            )
            self.assertEqual(evicted, 3)
            self.assertEqual(
                static_runners.STATIC_STEP_RUNNER_STATS["evictions"] - before, 3
            )

            # Static-only eviction: 0 fused + 2 static -> delta must be 2 (not 4).
            static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {
                k_s1: cast(static_runners.StaticMemberStepRunner, object()),
                k_s2: cast(static_runners.StaticMemberStepRunner, object()),
            }
            before_static_only = static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
            with mock.patch("gc.collect", autospec=True, return_value=0) as mock_gc:
                evicted_static = static_runners.evict_stale_fused_runners(
                    None, [(mdl, exp)], device=torch.device("cpu")
                )
            self.assertEqual(evicted_static, 2)
            self.assertEqual(
                static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
                - before_static_only,
                2,
            )
            mock_gc.assert_called_once()
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

    def test_evict_stale_static_runners_guards_cuda_empty_cache(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="idx.json"),
            model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        mdl = torch.nn.Linear(2, 2)
        static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {
            (1, 8, torch.float32, False, 0, 1, False, 4): cast(
                static_runners.StaticMemberStepRunner, object()
            )
        }
        try:
            with (
                mock.patch(
                    "torch.cuda.is_available", autospec=True, return_value=False
                ),
                mock.patch("torch.cuda.empty_cache", autospec=True) as mock_empty,
            ):
                evicted = static_runners.evict_stale_static_runners(
                    [(mdl, exp)], b_cnt=2, bucket_len=16, device=torch.device("cuda")
                )
            self.assertEqual(evicted, 1)
            mock_empty.assert_not_called()
        finally:
            static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

    def test_padding_reset_copy_and_runner_edge_cases(self) -> None:
        import contextlib
        import types

        import torch._inductor as inductor_pkg

        # inductor_freezing_context exception fallback
        def _boom_patch(**_kw: object) -> object:
            raise RuntimeError("no inductor")

        with (
            mock.patch.object(
                inductor_pkg,
                "config",
                types.SimpleNamespace(patch=_boom_patch),
            ),
            static_runners.inductor_freezing_context(),
        ):
            pass

        # pad_time_tensor & copy_padded_time_tensor branches
        self.assertIsNone(static_runners.pad_time_tensor(None, 4))
        t_eq = torch.ones((1, 4, 2))
        self.assertEqual(
            tuple(static_runners.pad_time_tensor(t_eq, 4).shape), (1, 4, 2)
        )  # type: ignore[union-attr]
        t_long = torch.arange(6, dtype=torch.float32).view(1, 6, 1)
        self.assertEqual(
            tuple(static_runners.pad_time_tensor(t_long, 3).shape),
            (1, 3, 1),  # type: ignore[union-attr]
        )
        t_empty = torch.zeros((1, 0, 2))
        self.assertEqual(
            tuple(static_runners.pad_time_tensor(t_empty, 3).shape),
            (1, 3, 2),  # type: ignore[union-attr]
        )
        dst = torch.full((1, 4, 2), 9.0)
        static_runners.copy_padded_time_tensor(dst, None)
        self.assertEqual(float(dst.sum()), 0.0)
        static_runners.copy_padded_time_tensor(dst, t_empty)
        self.assertEqual(float(dst.sum()), 0.0)

        # reset_static_mutable_state: b4 LSTM, KV caches w/ prefill_snap, memory_state
        kv_k = torch.ones((2, 1, 4, 2))
        kv_v = torch.ones((2, 1, 4, 2))
        kv_sos = torch.zeros((4,), dtype=torch.long)
        cache: dict[str, object] = {
            "prefill_snapshot": {
                "lstm": (torch.full((1, 4, 2), 2.0), torch.full((1, 4, 2), 3.0)),
                "attn_kv": [
                    None,
                    (torch.full((1, 1, 2, 2), 5.0), torch.full((1, 1, 2, 2), 6.0)),
                ],
                "prefix_len": 2,
            },
            "lstm_hidden": (torch.zeros((1, 8, 2)), torch.zeros((1, 8, 2))),
            "pre_states": [None, "not_a_dict", {"state": torch.ones((2, 2))}, {}],
            "attn_kv_caches": [
                {
                    "k": torch.ones((2, 1, 4, 2)),
                    "v": torch.ones((2, 1, 4, 2)),
                    "step_of_slot": torch.zeros((4,), dtype=torch.long),
                },
                {"k_buf": kv_k, "v_buf": kv_v, "step_of_slot": kv_sos},
            ],
            "memory_state": {
                "has_null_slot0": True,
                "prev_h": torch.ones((2, 2)),
                "k_buf": torch.ones((2, 1, 4, 2)),
                "v_buf": torch.ones((2, 1, 4, 2)),
                "arrow_buf": torch.zeros((2, 4), dtype=torch.long),
            },
            "mem_state": {
                "has_null_slot0": False,
                "prev_h": torch.ones((2, 2)),
                "arrow_buf": torch.ones((2, 4), dtype=torch.long),
            },
        }
        static_runners.reset_static_mutable_state(cache, batch_size=2)
        self.assertEqual(float(cache["lstm_hidden"][0][0, 0, 0]), 2.0)  # type: ignore[index]
        self.assertEqual(kv_sos[:2].tolist(), [0, 1])
        self.assertEqual(float(kv_k[0, 0, 0, 0]), 5.0)
        self.assertEqual(
            int(cache["memory_state"]["arrow_buf"][0, 0]), constants.N_ARROW_CLASSES
        )  # type: ignore[index]
        self.assertEqual(int(cache["mem_state"]["arrow_buf"][0, 0]), 0)  # type: ignore[index]
        # No prefill snapshot branch
        static_runners.reset_static_mutable_state(
            {"lstm_hidden": (torch.ones((1, 2, 2)), torch.ones((1, 2, 2)))},
            batch_size=2,
        )

        # copy_static_song_cache_inputs & _copy_static_tensor_maybe_indexed branches
        a = torch.ones((2, 4))
        b = torch.zeros((2, 4))
        self.assertTrue(static_runners._copy_static_tensor_maybe_indexed(a, a, None))
        self.assertFalse(
            static_runners._copy_static_tensor_maybe_indexed(
                a, torch.zeros((3, 4)), None
            )
        )
        self.assertTrue(
            static_runners._copy_static_tensor_maybe_indexed(
                b,
                torch.arange(12, dtype=torch.float32).view(3, 4),
                torch.tensor([2, 0]),
            )
        )
        self.assertFalse(
            static_runners._copy_static_tensor_maybe_indexed(
                b, torch.zeros((3, 5)), torch.tensor([0, 1])
            )
        )
        self.assertFalse(
            static_runners.copy_static_song_cache_inputs(
                {"audio_ctx": a}, {}, batch_size=2
            )
        )
        self.assertFalse(
            static_runners.copy_static_song_cache_inputs(
                {"audio_ctx": a}, {"audio_ctx": torch.zeros((3, 4))}, batch_size=2
            )
        )
        self.assertFalse(
            static_runners.copy_static_song_cache_inputs(
                {"precomputed_audio_feats": {"x": a}}, {}, batch_size=2
            )
        )
        self.assertFalse(
            static_runners.copy_static_song_cache_inputs(
                {"precomputed_audio_feats": {"x": a}},
                {"precomputed_audio_feats": {"y": a}},
                batch_size=2,
            )
        )
        self.assertFalse(
            static_runners.copy_static_song_cache_inputs(
                {"precomputed_audio_feats": {"x": a}},
                {"precomputed_audio_feats": {"x": torch.zeros((3, 4))}},
                batch_size=2,
            )
        )
        self.assertTrue(
            static_runners.copy_static_song_cache_inputs(
                {"precomputed_audio_feats": {"x": b}},
                {"precomputed_audio_feats": {"x": a}},
                batch_size=2,
            )
        )
        self.assertFalse(
            static_runners.copy_static_song_cache_inputs(
                {"cross_kv": [(a, a)]}, {"cross_kv": [(a, a), (a, a)]}, batch_size=2
            )
        )
        self.assertFalse(
            static_runners.copy_static_song_cache_inputs(
                {"cross_kv": [(a, a)]},
                {"cross_kv": [(torch.zeros((3, 4)), a)]},
                batch_size=2,
            )
        )
        self.assertTrue(
            static_runners.copy_static_song_cache_inputs(
                {"cross_kv": [(b, b)]}, {"cross_kv": [(a, a)]}, batch_size=2
            )
        )

        # StaticMemberStepRunner simulated CUDA capture + compile failure + run_step
        class _FakeModel(torch.nn.Module):
            def forward_step(
                self,
                tok: torch.Tensor,
                _aux: torch.Tensor,
                _cache: dict[str, object],
                **_kw: object,
            ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
                return (
                    {
                        "logits": torch.zeros(
                            (tok.shape[0], 1, constants.N_ARROW_CLASSES)
                        )
                    },
                    _cache,
                )

        class _FakeStream:
            def __init__(self, device: object = None) -> None:
                self.device = device

            def wait_stream(self, _other: object) -> None:
                pass

            def synchronize(self) -> None:
                pass

        class _FakeGraph:
            def __init__(self) -> None:
                self.replayed = 0

            def replay(self) -> None:
                self.replayed += 1

        fake_cur = _FakeStream()
        mdl = _FakeModel()
        with (
            mock.patch("torch.cuda.Stream", _FakeStream),
            mock.patch(
                "torch.cuda.current_stream",
                return_value=fake_cur,
                autospec=True,
            ),
            mock.patch(
                "torch.cuda.stream",
                lambda _s: contextlib.nullcontext(),
            ),
            mock.patch("torch.cuda.CUDAGraph", _FakeGraph),
            mock.patch(
                "torch.cuda.graph",
                lambda _g, stream=None: contextlib.nullcontext(),
            ),
            mock.patch(
                "torch.compile",
                side_effect=RuntimeError("no compile"),
                autospec=True,
            ),
        ):
            runner = static_runners.StaticMemberStepRunner(
                mdl,
                batch_size=2,
                bucket_len=4,
                device=torch.device("cpu"),
                amp_dtype=None,
                act_dtype=torch.float32,
                aux_dim=3,
                include_motif_v3=True,
                cand_slots=2,
                cand_dim=4,
                init_cache={},
                use_compile=True,
            )
        self.assertTrue(runner.reset_for_song({}))
        tok = torch.zeros((2, 1), dtype=torch.long)
        aux = torch.zeros((2, 1, 3), dtype=torch.float64)
        cf = torch.zeros((2, 1, 2, 4), dtype=torch.float64)
        ct = torch.zeros((2, 1, 2, 4), dtype=torch.long)
        cv = torch.zeros((2, 1, 2), dtype=torch.bool)
        out_cg = runner.run_step(0, tok, aux, cf_t=cf, ct_t=ct, cv_t=cv)
        self.assertEqual(tuple(out_cg.shape), (2, constants.N_ARROW_CLASSES))
        runner._graph = None
        out_eager = runner.run_step(1, tok, aux)
        self.assertEqual(tuple(out_eager.shape), (2, constants.N_ARROW_CLASSES))

        # No-motif + use_compile=False (covers 320->324, 339->344)
        with (
            mock.patch("torch.cuda.Stream", _FakeStream),
            mock.patch(
                "torch.cuda.current_stream", return_value=fake_cur, autospec=True
            ),
            mock.patch("torch.cuda.stream", lambda _s: contextlib.nullcontext()),
            mock.patch("torch.cuda.CUDAGraph", _FakeGraph),
            mock.patch(
                "torch.cuda.graph", lambda _g, stream=None: contextlib.nullcontext()
            ),
        ):
            runner_plain = static_runners.StaticMemberStepRunner(
                mdl,
                batch_size=2,
                bucket_len=4,
                device=torch.device("cpu"),
                amp_dtype=None,
                act_dtype=torch.float32,
                aux_dim=3,
                include_motif_v3=False,
                cand_slots=0,
                cand_dim=0,
                init_cache={},
                use_compile=False,
            )
        self.assertEqual(runner_plain.batch_size, 2)

        # evict_stale_static_runners with device=cuda + is_available()=True (475)
        static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {(1, 4): runner_plain}
        try:
            with (
                mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
                mock.patch("torch.cuda.empty_cache", autospec=True) as spy_ec,
            ):
                self.assertEqual(
                    static_runners.evict_stale_static_runners(
                        [
                            (
                                mdl,
                                config.SelectionExperimentConfig(
                                    dataset=config.SelectionDatasetConfig(
                                        training_index_path="i.json"
                                    ),
                                    model=config.SelectionModelConfig(
                                        model_type=constants.MODEL_TYPE_ITGPT
                                    ),
                                    run=config.SelectionRunConfig(),
                                ),
                            )
                        ],
                        b_cnt=99,
                        bucket_len=99,
                        device=torch.device("cuda"),
                    ),
                    1,
                )
                spy_ec.assert_called_once()
        finally:
            static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)
        # evict_stale_fused_runners with None entry (546->550)
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[(1, 4, "none")] = None
        try:
            self.assertEqual(
                static_runners.evict_stale_fused_runners(
                    None, [], device=torch.device("cpu"), evict_static=False
                ),
                0,
            )
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()

        # cuda_vram_snapshot success + RuntimeError + _key_bucket_len + critical CUDA reset guard
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.memory_allocated", return_value=1024**3, autospec=True
            ),
            mock.patch(
                "torch.cuda.memory_reserved", return_value=2 * 1024**3, autospec=True
            ),
            mock.patch(
                "torch.cuda.mem_get_info",
                return_value=(4 * 1024**3, 8 * 1024**3),
                autospec=True,
            ),
        ):
            self.assertEqual(
                static_runners.cuda_vram_snapshot(torch.device("cuda")),
                (1.0, 2.0, 4.0, 8.0),
            )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.memory_allocated",
                side_effect=RuntimeError("boom"),
                autospec=True,
            ),
        ):
            self.assertIsNone(static_runners.cuda_vram_snapshot(torch.device("cuda")))

        self.assertIsNone(static_runners._key_bucket_len(("only",)))
        self.assertIsNone(static_runners._key_bucket_len(("a", "not_int")))

        class _Compiled:
            use_compile = True

        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[(1, 16, ("k",))] = _Compiled()
        try:
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(6.5, 7.2, 0.5, 8.0),
                    autospec=True,
                ),
                mock.patch(
                    "torch.cuda.is_available", return_value=False, autospec=True
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True) as mock_empty,
            ):
                static_runners.evict_stale_fused_runners(
                    (1, 32, ("new",)), [], device=torch.device("cuda")
                )
            mock_reset.assert_called_once()
            mock_empty.assert_not_called()
            # Also cover CUDA empty_cache paths (lines 562, 571) under CPU-only CI
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[(1, 16, ("k2",))] = _Compiled()
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(6.5, 7.2, 0.5, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
                mock.patch("torch.compiler.reset", autospec=True),
                mock.patch("torch.cuda.empty_cache", autospec=True) as mock_empty2,
            ):
                static_runners.evict_stale_fused_runners(
                    (1, 32, ("new",)), [], device=torch.device("cuda")
                )
            self.assertEqual(mock_empty2.call_count, 2)
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
