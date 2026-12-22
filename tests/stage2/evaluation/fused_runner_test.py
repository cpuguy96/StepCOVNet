from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, evaluation, models
from stepcovnet.stage2.evaluation import ensemble_features, fused_runner, static_runners


class FusedRunnerTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in fused_runner.__all__))
        for sym in fused_runner.__all__:
            self.assertTrue(hasattr(fused_runner, sym), sym)

    def test_run_helpers_and_cache_padded(self) -> None:
        codes = np.array([1, 2, 2, 2, 3], dtype=np.int64)
        self.assertEqual(fused_runner.max_identical_run(codes), 3)
        self.assertEqual(
            fused_runner.max_identical_run(np.array([1, 1, 2, 2], dtype=np.int64)), 2
        )
        self.assertEqual(
            fused_runner.max_identical_run(np.array([], dtype=np.int64)), 0
        )

        dev = torch.device("cpu")
        self.assertFalse(
            fused_runner.guard_cuda_vram_headroom([], b_cnt=1, bucket_len=8, device=dev)
        )
        fused_runner.trim_cuda_prefill_pool_if_high(dev)

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        valid_pad_t = torch.ones((1, 8), dtype=torch.long)
        aux_pad_t = torch.zeros((1, 8, 2), dtype=torch.float32)
        cache = fused_runner.init_member_cache_padded(
            mdl,
            exp.dataset,
            exp.model,
            batch_size=1,
            bucket_len=8,
            valid_pad_t=valid_pad_t,
            aux_pad_t=aux_pad_t,
            pre_audio_ctx=None,
            pre_biaudio_ctx=None,
            ddc_pre_step_mert=None,
            ddcl_pre_audio_feats=None,
            device=dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            static_cache=True,
        )
        self.assertIsInstance(cache, dict)

        fused_runner.log_ensemble_collapse_diagnostic(
            codes=np.array([1, 1, 2, 3], dtype=np.int64),
            max_run=2,
            ens_nonfinite=False,
            member_prepared=[
                {
                    "key": "m0",
                    "mc": exp.model,
                    "ds": exp.dataset,
                    "runner": None,
                    "model": mdl,
                }
            ],
            diag_member_tops=[[1, 1]],
            diag_member_stds=[[0.5, 0.4]],
            fused=False,
        )

    def test_prefill_member_gpu_inputs_deduplicates_duplicate_variants(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT,
                d_model=32,
                n_heads=4,
                n_audio_layers=0,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
                use_biaudio_encoder=True,
                biaudio_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        ch_a = datasets.SelectionChart(
            song_key="pack/a",
            difficulty="Challenge",
            meter=10,
            bpm=140.0,
            density=4.0,
            times_sec=np.linspace(0.0, 0.8, 5, dtype=np.float64),
            beats=np.linspace(0.0, 1.5, 5, dtype=np.float64),
            arrow_codes=np.ones((5,), dtype=np.int64),
            delta_beat_prev=np.full((5,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((5,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((5,), dtype=np.float32),
            hold_states=np.zeros((5, 4), dtype=np.float32),
            audio_path="",
        )
        ch_b = datasets.SelectionChart(
            song_key="pack/b",
            difficulty="Hard",
            meter=8,
            bpm=120.0,
            density=3.0,
            times_sec=np.linspace(0.0, 0.6, 3, dtype=np.float64),
            beats=np.linspace(0.0, 1.0, 3, dtype=np.float64),
            arrow_codes=np.ones((3,), dtype=np.int64),
            delta_beat_prev=np.full((3,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((3,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((3,), dtype=np.float32),
            hold_states=np.zeros((3, 4), dtype=np.float32),
            audio_path="",
        )
        # 4 rows across 2 unique charts (simulating seeds/sweeps/padding).
        prepared, _, _ = ensemble_features.build_member_prepared(
            [(mdl, exp)],
            [[ch_a], [ch_b], [ch_a], [ch_b]],
            real_nonempty=[0, 1, 2, 3],
            nonempty_orig=[0, 1, 2, 3],
            real_n_total=4,
            shortest_orig=1,
            cache_mode="auto",
        )
        seen_batches: list[int] = []
        orig_biaudio = mdl.encode_biaudio_context

        def _spy_biaudio(aux, *args, **kwargs):
            seen_batches.append(int(aux.shape[0]))
            return orig_biaudio(aux, *args, **kwargs)

        with mock.patch.object(
            mdl, "encode_biaudio_context", side_effect=_spy_biaudio, autospec=True
        ):
            ms = fused_runner.prefill_member_gpu_inputs(
                prepared[0],
                b_cnt=4,
                max_n=5,
                bucket_len=8,
                device=torch.device("cpu"),
                amp_dtype=None,
                act_dtype=torch.float32,
            )
        self.assertEqual(seen_batches, [2])
        self.assertEqual(ms["unique_count"], 2)
        self.assertEqual(ms["unique_inv_idx"].tolist(), [0, 1, 0, 1])
        self.assertEqual(tuple(ms["pre_biaudio_ctx"].shape[:2]), (4, 5))
        torch.testing.assert_close(ms["pre_biaudio_ctx"][0], ms["pre_biaudio_ctx"][2])
        torch.testing.assert_close(ms["pre_biaudio_ctx"][1], ms["pre_biaudio_ctx"][3])

        # Indexed copy_static_song_cache_inputs must match full-batch cache init.
        full_cache = fused_runner.init_member_cache_padded(
            mdl,
            exp.dataset,
            exp.model,
            batch_size=4,
            bucket_len=8,
            valid_pad_t=ms["valid_pad_t"],
            aux_pad_t=ms["aux_pad_t"],
            pre_audio_ctx=ms["pre_audio_ctx"],
            pre_biaudio_ctx=ms["pre_biaudio_ctx"],
            ddc_pre_step_mert=None,
            ddcl_pre_audio_feats=None,
            device=torch.device("cpu"),
            amp_dtype=None,
            act_dtype=torch.float32,
            static_cache=True,
        )
        dst_cache = fused_runner.init_member_cache_padded(
            mdl,
            exp.dataset,
            exp.model,
            batch_size=4,
            bucket_len=8,
            valid_pad_t=torch.zeros_like(ms["valid_pad_t"]),
            aux_pad_t=torch.zeros_like(ms["aux_pad_t"]),
            pre_audio_ctx=None,
            pre_biaudio_ctx=torch.zeros_like(ms["pre_biaudio_ctx"]),
            ddc_pre_step_mert=None,
            ddcl_pre_audio_feats=None,
            device=torch.device("cpu"),
            amp_dtype=None,
            act_dtype=torch.float32,
            static_cache=True,
        )
        u_cache = fused_runner.init_member_cache_padded(
            mdl,
            exp.dataset,
            exp.model,
            batch_size=2,
            bucket_len=8,
            valid_pad_t=ms["unique_valid_pad_t"],
            aux_pad_t=ms["unique_aux_pad_t"],
            pre_audio_ctx=ms["unique_pre_audio_ctx"],
            pre_biaudio_ctx=ms["unique_pre_biaudio_ctx"],
            ddc_pre_step_mert=None,
            ddcl_pre_audio_feats=None,
            device=torch.device("cpu"),
            amp_dtype=None,
            act_dtype=torch.float32,
            static_cache=False,
        )
        ok = static_runners.copy_static_song_cache_inputs(
            dst_cache,
            u_cache,
            batch_size=4,
            src_row_index=ms["unique_inv_idx"],
        )
        self.assertTrue(ok)
        torch.testing.assert_close(
            dst_cache["biaudio_delta"], full_cache["biaudio_delta"]
        )
        torch.testing.assert_close(dst_cache["b_ctx_mem"], full_cache["b_ctx_mem"])

    def test_guard_cuda_vram_headroom_evicts_non_active_fused_runners(self) -> None:
        k_old = (32, 1024, (1,))
        k_active = (32, 1536, (1,))
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k_old] = object()
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k_active] = object()
        try:
            with (
                mock.patch.object(
                    evaluation,
                    "_cuda_vram_snapshot",
                    side_effect=[
                        (5.8, 6.2, 0.7, 8.0),
                        (3.2, 3.6, 3.3, 8.0),
                    ],
                    autospec=True,
                ),
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                flushed = fused_runner.guard_cuda_vram_headroom(
                    [],
                    b_cnt=32,
                    bucket_len=1536,
                    device=torch.device("cuda"),
                    active_fused_key=k_active,
                )
            self.assertTrue(flushed)
            self.assertNotIn(k_old, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE)
            self.assertIn(k_active, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE)
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()

    def test_trim_cuda_prefill_pool_if_high_respects_gib_units_and_cuda_guard(
        self,
    ) -> None:
        gib = 1024**3
        cuda_dev = torch.device("cuda")
        cases = [
            # (total_gb, reserved_gb, expect_empty_cache)
            # 8.0 GiB <= 10.5 GiB clamps eff_frac to 0.55 (4.4 GiB < 4.6 GiB <= 5.2 GiB).
            (8.0, 4.6, True),
            # 22.5 GiB (L4) > 10.5 GiB respects max_frac=0.65 (12.375 < 13.5 <= 14.625).
            (22.5, 13.5, False),
            (22.5, 15.0, True),
            # 40.0 GiB (A100) > 10.5 GiB respects max_frac=0.65 (22.0 < 24.0 <= 26.0).
            (40.0, 24.0, False),
        ]
        for total_gb, reserved_gb, expect_trim in cases:
            free_bytes = int((total_gb - reserved_gb) * gib)
            total_bytes = int(total_gb * gib)
            reserved_bytes = int(reserved_gb * gib)
            with (
                mock.patch("torch.cuda.is_available", autospec=True, return_value=True),
                mock.patch(
                    "torch.cuda.memory_allocated",
                    autospec=True,
                    return_value=int(reserved_bytes * 0.5),
                ),
                mock.patch(
                    "torch.cuda.memory_reserved",
                    autospec=True,
                    return_value=reserved_bytes,
                ),
                mock.patch(
                    "torch.cuda.mem_get_info",
                    autospec=True,
                    return_value=(free_bytes, total_bytes),
                ),
                mock.patch("torch.cuda.empty_cache", autospec=True) as mock_empty,
            ):
                fused_runner.trim_cuda_prefill_pool_if_high(cuda_dev, max_frac=0.65)
            self.assertEqual(
                mock_empty.called,
                expect_trim,
                msg=f"total={total_gb}GiB reserved={reserved_gb}GiB",
            )

        # Even if reserved exceeds threshold, skip empty_cache when CUDA is unavailable.
        with (
            mock.patch(
                "torch.cuda.is_available",
                autospec=True,
                side_effect=[True, False],
            ),
            mock.patch(
                "torch.cuda.memory_allocated", autospec=True, return_value=4 * gib
            ),
            mock.patch(
                "torch.cuda.memory_reserved", autospec=True, return_value=6 * gib
            ),
            mock.patch(
                "torch.cuda.mem_get_info",
                autospec=True,
                return_value=(2 * gib, 8 * gib),
            ),
            mock.patch("torch.cuda.empty_cache", autospec=True) as mock_empty,
        ):
            fused_runner.trim_cuda_prefill_pool_if_high(cuda_dev, max_frac=0.65)
        mock_empty.assert_not_called()

    def test_fused_ensemble_step_runner_simulated_cuda_capture_and_replay(
        self,
    ) -> None:
        import contextlib
        import types

        class _FakeMember(torch.nn.Module):
            def forward_step(
                self,
                tok: torch.Tensor,
                _aux: torch.Tensor,
                cache: dict[str, object],
                **_kw: object,
            ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
                return (
                    {
                        "logits": torch.zeros(
                            (tok.shape[0], 1, constants.N_ARROW_CLASSES)
                        )
                    },
                    cache,
                )

        class _FakeStream:
            def __init__(self, device: object = None) -> None:
                self.device = device

            def wait_stream(self, _other: object) -> None:
                pass

            def wait_event(self, _ev: object) -> None:
                pass

            def synchronize(self) -> None:
                pass

        class _FakeEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                self.enable_timing = enable_timing

            def record(self, _stream: object = None) -> None:
                pass

        class _FakeGraph:
            def __init__(self) -> None:
                self.replays = 0

            def replay(self) -> None:
                self.replays += 1

        m1, m2 = _FakeMember(), _FakeMember()
        fake_cuda = types.SimpleNamespace(type="cuda", index=0)
        orig_to = torch.Tensor.to
        orig_zeros = torch.zeros
        orig_ones = torch.ones
        orig_full = torch.full
        orig_tensor = torch.tensor
        with (
            mock.patch("torch.cuda.Stream", _FakeStream),
            mock.patch("torch.cuda.Event", _FakeEvent),
            mock.patch(
                "torch.cuda.current_stream", return_value=_FakeStream(), autospec=True
            ),
            mock.patch("torch.cuda.stream", lambda _s: contextlib.nullcontext()),
            mock.patch("torch.cuda.CUDAGraph", _FakeGraph),
            mock.patch(
                "torch.cuda.graph", lambda _g, stream=None: contextlib.nullcontext()
            ),
            mock.patch(
                "torch.compile", side_effect=RuntimeError("no compile"), autospec=True
            ),
            mock.patch.object(
                static_runners,
                "cuda_vram_snapshot",
                return_value=(1.0, 2.0, 4.0, 8.0),
                autospec=True,
            ),
            mock.patch(
                "torch.zeros",
                lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
            ),
            mock.patch("torch.full", lambda shape, fill, **_kw: orig_full(shape, fill)),
            mock.patch(
                "torch.empty",
                lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
            ),
            mock.patch(
                "torch.tensor",
                lambda data, **kw: orig_tensor(data, dtype=kw.get("dtype")),
            ),
            mock.patch.object(
                torch.Tensor,
                "to",
                lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
            ),
        ):
            runner = fused_runner.FusedEnsembleStepRunner(
                models_list=[m1, m2],
                member_caches=[{}, {}],
                member_aux_gidx=[0, 0],
                member_v3_gidx=[0, None],
                aux_dims_by_grp=[2],
                v3_specs_by_grp=[(2, 3)],
                weights=[0.5, 0.5],
                blend_mode="probs",
                meta_stacker=None,
                tail_dim=4,
                batch_size=2,
                bucket_len=4,
                device=fake_cuda,  # type: ignore[arg-type]
                amp_dtype=None,
                act_dtype=torch.float32,
                use_compile=True,
                compile_member_mask=[True, False],
            )
        self.assertFalse(runner.reset_for_song([{}]))
        self.assertTrue(runner.reset_for_song([{}, {}]))
        runner.member_caches[0]["audio_ctx"] = torch.zeros((2, 4, 2))
        self.assertFalse(
            runner.reset_for_song([{"audio_ctx": torch.zeros((9, 4, 2))}, {}])
        )
        runner.member_caches[0].pop("audio_ctx", None)
        out = runner.run_step(
            0,
            np.zeros((2, 1), dtype=np.int64),
            [np.zeros((2, 1, 2), dtype=np.float32)],
            [
                (
                    np.zeros((2, 1, 2, 3), dtype=np.float32),
                    np.zeros((2, 1, 2, 4), dtype=np.int64),
                    np.zeros((2, 1, 2), dtype=bool),
                )
            ],
            legal_np=np.ones((2, constants.N_ARROW_CLASSES), dtype=bool),
            crossed_np=np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
            tail_np=np.zeros((2, 4), dtype=np.float32),
        )
        self.assertEqual(tuple(out.shape), (2, constants.N_ARROW_CLASSES))
        self.assertEqual(
            runner.read_ens_logits_numpy().shape, (2, constants.N_ARROW_CLASSES)
        )
        # Non-fused tail fallback branch
        runner._fuse_tail_in_graph = False
        out_nf = runner.run_step(
            1,
            np.zeros((2, 1), dtype=np.int64),
            [np.zeros((2, 1, 2), dtype=np.float32)],
            [
                (
                    np.zeros((2, 1, 2, 3), dtype=np.float32),
                    np.zeros((2, 1, 2, 4), dtype=np.int64),
                    np.zeros((2, 1, 2), dtype=bool),
                )
            ],
            legal_np=np.ones((2, constants.N_ARROW_CLASSES), dtype=bool),
            crossed_np=np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
            tail_np=np.zeros((2, 4), dtype=np.float32),
        )
        self.assertEqual(tuple(out_nf.shape), (2, constants.N_ARROW_CLASSES))

        # Meta-stacker + auto VRAM stream cap + low-free after warning
        from stepcovnet.stacking import meta_stacker as ms_mod

        ms_net = ms_mod.CausalEnsembleMetaStacker(n_models=2).eval()
        orig_arange = torch.arange
        with (
            mock.patch("torch.cuda.Stream", _FakeStream),
            mock.patch("torch.cuda.Event", _FakeEvent),
            mock.patch(
                "torch.cuda.current_stream", return_value=_FakeStream(), autospec=True
            ),
            mock.patch("torch.cuda.stream", lambda _s: contextlib.nullcontext()),
            mock.patch("torch.cuda.CUDAGraph", _FakeGraph),
            mock.patch(
                "torch.cuda.graph", lambda _g, stream=None: contextlib.nullcontext()
            ),
            mock.patch(
                "torch.compile", side_effect=RuntimeError("no compile"), autospec=True
            ),
            mock.patch.object(
                static_runners,
                "cuda_vram_snapshot",
                return_value=(1.0, 2.0, 1.0, 8.0),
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
            mock.patch(
                "torch.full",
                lambda shape, fill, **kw: orig_full(shape, fill, dtype=kw.get("dtype")),
            ),
            mock.patch(
                "torch.empty",
                lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
            ),
            mock.patch(
                "torch.tensor",
                lambda data, **kw: orig_tensor(data, dtype=kw.get("dtype")),
            ),
            mock.patch(
                "torch.arange",
                lambda *a, **kw: orig_arange(*a, dtype=kw.get("dtype")),
            ),
            mock.patch.object(
                torch.Tensor,
                "to",
                lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
            ),
            mock.patch.object(
                ms_mod.CausalEnsembleMetaStacker,
                "ensure_eval_on_device",
                return_value=ms_net,
                autospec=True,
            ),
        ):
            runner_ms = fused_runner.FusedEnsembleStepRunner(
                models_list=[m1, m2],
                member_caches=[{}, {}],
                member_aux_gidx=[0, 0],
                member_v3_gidx=[None, None],
                aux_dims_by_grp=[2],
                v3_specs_by_grp=[],
                weights=[0.5, 0.5],
                blend_mode="logits",
                meta_stacker=ms_net,
                tail_dim=int(ms_net.cpu_tail_dim)
                if hasattr(ms_net, "cpu_tail_dim")
                else 12,
                batch_size=2,
                bucket_len=4,
                device=fake_cuda,  # type: ignore[arg-type]
                amp_dtype=None,
                act_dtype=torch.float32,
                use_compile=True,
                num_streams=2,
            )
            self.assertEqual(runner_ms.batch_size, 2)
            # Also exercise meta_stacker run_step + reset_for_song
            runner_ms.reset_for_song([{}, {}])
            runner_ms.run_step(
                0,
                np.zeros((2, 1), dtype=np.int64),
                [np.zeros((2, 1, 2), dtype=np.float32)],
                [],
                legal_np=np.ones((2, constants.N_ARROW_CLASSES), dtype=bool),
                crossed_np=np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
                tail_np=np.zeros(
                    (
                        2,
                        int(ms_net.cpu_tail_dim)
                        if hasattr(ms_net, "cpu_tail_dim")
                        else 12,
                    ),
                    dtype=np.float32,
                ),
            )
        gib = 1024**3
        with (
            mock.patch(
                "torch.cuda.is_available",
                side_effect=[True, False, False],
                autospec=True,
            ),
            mock.patch(
                "torch.cuda.memory_allocated", return_value=5 * gib, autospec=True
            ),
            mock.patch(
                "torch.cuda.memory_reserved", return_value=6 * gib, autospec=True
            ),
            mock.patch(
                "torch.cuda.mem_get_info",
                return_value=(int(0.2 * gib), 8 * gib),
                autospec=True,
            ),
            mock.patch("torch.cuda.empty_cache", autospec=True),
        ):
            self.assertTrue(
                fused_runner.guard_cuda_vram_headroom(
                    [], b_cnt=2, bucket_len=8, device=torch.device("cuda")
                )
            )
        # Healthy VRAM returns False (469) & low VRAM with is_available=True calls empty_cache (484)
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.memory_allocated", return_value=1 * gib, autospec=True
            ),
            mock.patch(
                "torch.cuda.memory_reserved", return_value=1 * gib, autospec=True
            ),
            mock.patch(
                "torch.cuda.mem_get_info",
                return_value=(5 * gib, 8 * gib),
                autospec=True,
            ),
        ):
            self.assertFalse(
                fused_runner.guard_cuda_vram_headroom(
                    [], b_cnt=2, bucket_len=8, device=torch.device("cuda")
                )
            )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.memory_allocated", return_value=5 * gib, autospec=True
            ),
            mock.patch(
                "torch.cuda.memory_reserved", return_value=6 * gib, autospec=True
            ),
            mock.patch(
                "torch.cuda.mem_get_info",
                return_value=(int(0.2 * gib), 8 * gib),
                autospec=True,
            ),
            mock.patch("torch.cuda.empty_cache", autospec=True) as spy_empty,
        ):
            self.assertTrue(
                fused_runner.guard_cuda_vram_headroom(
                    [], b_cnt=2, bucket_len=8, device=torch.device("cuda")
                )
            )
            spy_empty.assert_called_once()
        # Non-meta logits blend + single stream (m_cnt=1)
        with (
            mock.patch("torch.cuda.Stream", _FakeStream),
            mock.patch("torch.cuda.Event", _FakeEvent),
            mock.patch(
                "torch.cuda.current_stream", return_value=_FakeStream(), autospec=True
            ),
            mock.patch("torch.cuda.stream", lambda _s: contextlib.nullcontext()),
            mock.patch("torch.cuda.CUDAGraph", _FakeGraph),
            mock.patch(
                "torch.cuda.graph", lambda _g, stream=None: contextlib.nullcontext()
            ),
            mock.patch(
                "torch.zeros",
                lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
            ),
            mock.patch("torch.full", lambda shape, fill, **_kw: orig_full(shape, fill)),
            mock.patch(
                "torch.empty",
                lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
            ),
            mock.patch(
                "torch.tensor",
                lambda data, **kw: orig_tensor(data, dtype=kw.get("dtype")),
            ),
            mock.patch.object(
                torch.Tensor,
                "to",
                lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
            ),
        ):
            runner_lg = fused_runner.FusedEnsembleStepRunner(
                models_list=[m1],
                member_caches=[{}],
                member_aux_gidx=[0],
                member_v3_gidx=[None],
                aux_dims_by_grp=[2],
                v3_specs_by_grp=[],
                weights=[1.0],
                blend_mode="logits",
                meta_stacker=None,
                tail_dim=4,
                batch_size=2,
                bucket_len=4,
                device=fake_cuda,  # type: ignore[arg-type]
                amp_dtype=None,
                act_dtype=torch.float32,
                use_compile=False,
            )
            self.assertEqual(runner_lg.batch_size, 2)


if __name__ == "__main__":
    unittest.main()
