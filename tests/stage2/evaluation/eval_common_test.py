from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.evaluation import eval_common


class EvalCommonTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in eval_common.__all__))
        for sym in eval_common.__all__:
            self.assertTrue(hasattr(eval_common, sym), sym)

    def test_tensor_helpers_and_ratio(self) -> None:
        cpu = torch.device("cpu")
        self.assertIsNone(eval_common.resolve_eval_amp_dtype(cpu, "auto"))
        arr = np.ones((2, 3), dtype=np.float32)
        t = eval_common.to_audio_tensor(arr, cpu, None)
        self.assertEqual(tuple(t.shape), (2, 3))
        padded = eval_common.pad_batch_axis(arr, 4, constant_values=0)
        self.assertEqual(padded.shape, (6, 3))

        self.assertEqual(eval_common.safe_ratio(3.0, 6.0), 0.5)
        self.assertEqual(eval_common.safe_ratio(3.0, 0.0), 0.0)
        self.assertGreater(eval_common.resolve_dual_ema_cache_bytes(cpu), 0)
        self.assertEqual(
            eval_common.resolve_ddcl_eval_batch_size(cpu, None),
            eval_common.DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE,
        )
        self.assertEqual(
            list(eval_common.prefetch_iter([1, 2, 3], maxsize=2)), [1, 2, 3]
        )

    def test_should_pool_swapper_and_finalize_mode_logits(self) -> None:
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            use_mert_attack_sustain=True,
        )
        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
        )
        self.assertTrue(eval_common.should_pool_seq_mert(mc, ds))

        mdl = torch.nn.Linear(3, 2)
        ema = runtime.ModelEMA(mdl, momentum=0.9)
        with eval_common.EmaParamSwapper(mdl, ema) as swapper:
            swapper.restore_raw()
            swapper.swap_to_ema()

        mode_arr = np.zeros((1, 4, constants.N_ARROW_CLASSES), dtype=np.float32)
        final_logits = eval_common.finalize_mode_logits(
            mode_arr,
            (0,),
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
        )
        self.assertEqual(final_logits.shape, (4, constants.N_ARROW_CLASSES))

        self.assertEqual(
            eval_common.resolve_facade_hook("safe_ratio", eval_common.safe_ratio),
            eval_common.safe_ratio,
        )

    def test_eval_common_cuda_tpu_prefetch_and_foreach_copy_branches(self) -> None:
        import types
        from unittest import mock

        # TPU bf16 cast inside to_audio_tensor
        with mock.patch.object(
            eval_common.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            t_tpu = eval_common.to_audio_tensor(
                np.ones((2, 2), dtype=np.float32),
                torch.device("cpu"),
                torch.bfloat16,
            )
            self.assertEqual(t_tpu.dtype, torch.bfloat16)

        # resolve_dual_ema_cache_bytes CUDA success & error fallback
        fake_cuda = types.SimpleNamespace(type="cuda")
        with mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=types.SimpleNamespace(total_memory=32 * (1024**3)),
            autospec=True,
        ):
            self.assertEqual(
                eval_common.resolve_dual_ema_cache_bytes(fake_cuda),  # type: ignore[arg-type]
                eval_common.DUAL_EMA_MAX_CUDA_CACHE_BYTES,
            )
        with mock.patch.object(
            torch.cuda,
            "get_device_properties",
            side_effect=RuntimeError("no cuda"),
            autospec=True,
        ):
            self.assertEqual(
                eval_common.resolve_dual_ema_cache_bytes(fake_cuda),  # type: ignore[arg-type]
                eval_common.DUAL_EMA_CUDA_CACHE_BYTES,
            )

        # prefetch_iter maxsize=0, early close (stop_event), and exception propagation
        self.assertEqual(list(eval_common.prefetch_iter([1, 2], maxsize=0)), [1, 2])
        it = eval_common.prefetch_iter(range(100), maxsize=1)
        self.assertEqual(next(it), 0)
        it.close()

        def _boom():
            yield 1
            raise ValueError("prefetch boom")

        with self.assertRaises(ValueError):
            list(eval_common.prefetch_iter(_boom(), maxsize=1))

        # resolve_ddcl_eval_batch_size CUDA with non-k4 and k4 low/very-low/error VRAM
        self.assertEqual(
            eval_common.resolve_ddcl_eval_batch_size(
                fake_cuda,  # type: ignore[arg-type]
                None,
                model_config=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL
                ),
            ),
            eval_common.DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE,
        )
        mc_k4_attn = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL, ddcl_attn_layers=1
        )
        with mock.patch.object(
            torch.cuda, "is_available", return_value=True, autospec=True
        ):
            with mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=types.SimpleNamespace(total_memory=8 * (1024**3)),
                autospec=True,
            ):
                self.assertEqual(
                    eval_common.resolve_ddcl_eval_batch_size(
                        fake_cuda,
                        None,
                        model_config=mc_k4_attn,  # type: ignore[arg-type]
                    ),
                    eval_common.K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE,
                )
            with mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=types.SimpleNamespace(total_memory=16 * (1024**3)),
                autospec=True,
            ):
                self.assertEqual(
                    eval_common.resolve_ddcl_eval_batch_size(
                        fake_cuda,
                        None,
                        model_config=mc_k4_attn,  # type: ignore[arg-type]
                    ),
                    eval_common.K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE,
                )
            with mock.patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=RuntimeError("boom"),
                autospec=True,
            ):
                self.assertEqual(
                    eval_common.resolve_ddcl_eval_batch_size(
                        fake_cuda,
                        None,
                        model_config=mc_k4_attn,  # type: ignore[arg-type]
                    ),
                    eval_common.K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE,
                )
        # gather_itgpt_step_audio with raw window (should_pool_seq_mert=False)
        from stepcovnet.stage2 import datasets  # noqa: PLC0415

        ch = datasets.SelectionChart(
            song_key="s_ec",
            difficulty="Hard",
            meter=8,
            bpm=120.0,
            density=2.0,
            times_sec=np.array([0.0, 0.5], dtype=np.float64),
            beats=np.array([0.0, 1.0], dtype=np.float64),
            arrow_codes=np.array([1, 4], dtype=np.int64),
            delta_beat_prev=np.array([0.5, 0.5], dtype=np.float32),
            delta_beat_next=np.array([0.5, 0.5], dtype=np.float32),
            beat_phase=np.zeros((2,), dtype=np.float32),
            hold_states=np.zeros((2, 4), dtype=np.float32),
            audio_path="",
        )
        ch._song_audio_loader = lambda: np.zeros((10, 4), dtype=np.float32)
        ds_mert = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
        )
        mc_nopool = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            use_mert_attack_sustain=False,
        )
        raw_aud = eval_common.gather_itgpt_step_audio(ch, ds_mert, mc=mc_nopool)
        self.assertIsNotNone(raw_aud)
        # to_audio_tensor read-only array copy + non-contiguous + dtype branches
        ro = np.ones((2, 2), dtype=np.float32)
        ro.setflags(write=False)
        self.assertEqual(
            tuple(eval_common.to_audio_tensor(ro, torch.device("cpu"), None).shape),
            (2, 2),
        )
        non_c = np.arange(12, dtype=np.float32).reshape(3, 4).T
        self.assertFalse(non_c.flags.c_contiguous)
        t_nc = eval_common.to_audio_tensor(non_c, torch.device("cpu"), None)
        np.testing.assert_array_equal(t_nc.numpy(), non_c)
        f16 = np.ones((2, 2), dtype=np.float16)
        t_f16_fp32 = eval_common.to_audio_tensor(f16, torch.device("cpu"), None)
        self.assertEqual(t_f16_fp32.dtype, torch.float32)
        t_f16_amp = eval_common.to_audio_tensor(f16, torch.device("cpu"), torch.float16)
        self.assertEqual(t_f16_amp.dtype, torch.float16)
        # resolve_dual_ema_cache_bytes missing/non-cuda + prefetch_iter empty wait
        self.assertEqual(list(eval_common.prefetch_iter([1], maxsize=1)), [1])
        # foreach_copy_pairs empty, single pair, multi-pair success, and RuntimeError fallback
        eval_common.foreach_copy_pairs([], [])
        ds1, ss1 = torch.zeros(2), torch.ones(2)
        eval_common.foreach_copy_pairs([ds1], [ss1])
        torch.testing.assert_close(ds1, ss1)
        d1b, d2b = torch.zeros(2), torch.zeros(2)
        s1b, s2b = torch.ones(2), torch.full((2,), 3.0)
        eval_common.foreach_copy_pairs([d1b, d2b], [s1b, s2b])
        torch.testing.assert_close(d1b, s1b)
        torch.testing.assert_close(d2b, s2b)

        class _NoForeachTensor(torch.Tensor):
            @classmethod
            def __torch_function__(
                cls,
                func: object,
                types_arg: tuple[type, ...],
                args: tuple[object, ...] = (),
                kwargs: dict[str, object] | None = None,
            ) -> object:
                if getattr(func, "__name__", "") == "_foreach_copy_":
                    raise RuntimeError("no foreach")
                return super().__torch_function__(
                    func,  # type: ignore[arg-type]
                    types_arg,
                    args,
                    kwargs,
                )

        d1c = torch.zeros(2).as_subclass(_NoForeachTensor)
        d2c = torch.zeros(2).as_subclass(_NoForeachTensor)
        eval_common.foreach_copy_pairs([d1c, d2c], [s1b, s2b])
        torch.testing.assert_close(d1c.as_subclass(torch.Tensor), s1b)
        torch.testing.assert_close(d2c.as_subclass(torch.Tensor), s2b)
        # resolve_ddcl_eval_batch_size explicit override (199) + k4 high VRAM (>=20 GiB -> 217->219)
        self.assertEqual(
            eval_common.resolve_ddcl_eval_batch_size(torch.device("cpu"), 7), 7
        )
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=types.SimpleNamespace(total_memory=40 * (1024**3)),
                autospec=True,
            ),
        ):
            self.assertEqual(
                eval_common.resolve_ddcl_eval_batch_size(
                    fake_cuda,  # type: ignore[arg-type]
                    None,
                    model_config=mc_k4_attn,
                ),
                eval_common.DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE,
            )
            self.assertEqual(
                eval_common.resolve_ddcl_eval_batch_size(
                    fake_cuda,  # type: ignore[arg-type]
                    None,
                    model_config=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_K4_DDCL,
                        ddcl_attn_layers=0,
                        lstm_units=128,
                    ),
                ),
                eval_common.DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE,
            )
        # gather_itgpt_step_audio with pooled attack/sustain (line 79)
        mc_pool = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT, use_mert_attack_sustain=True
        )
        with mock.patch.object(
            datasets.SelectionChart,
            "get_step_mert_attack_sustain",
            return_value=np.zeros((2, 2, 4), dtype=np.float32),
            autospec=True,
        ):
            pooled_aud = eval_common.gather_itgpt_step_audio(ch, ds_mert, mc=mc_pool)
            self.assertIsNotNone(pooled_aud)
        # prefetch_iter hits queue.Full branch when consumer pauses (lines 150-151)
        import threading
        import time

        produced = threading.Event()

        def _gen_items() -> object:
            yield 0
            produced.set()
            yield 1
            yield 2

        it_full = eval_common.prefetch_iter(_gen_items(), maxsize=1)
        first_item = next(it_full)
        self.assertTrue(produced.wait(timeout=2.0))
        time.sleep(0.15)
        self.assertEqual([first_item, *list(it_full)], [0, 1, 2])

        # EmaParamSwapper skips missing shadow param
        mdl = torch.nn.Linear(3, 2)
        ema = runtime.ModelEMA(mdl, momentum=0.9)
        ema.shadow.pop("bias", None)
        sw = eval_common.EmaParamSwapper(mdl, ema)
        sw.swap_to_ema()
        sw.swap_to_ema()
        sw.release()


if __name__ == "__main__":
    unittest.main()
