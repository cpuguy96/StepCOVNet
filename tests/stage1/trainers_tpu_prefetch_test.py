from __future__ import annotations

import contextlib
import pathlib
import tempfile
import threading
import time
import unittest
import warnings
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, evaluation, losses, trainers
from tests.stage1._trainers_test_helpers import (
    _mock_report,
    _synthetic_chart,
)


class ItgptTrainersTpuPrefetchTest(unittest.TestCase):
    """Tests for ITGPT threaded prefetch and TPU eval batch bucketing."""

    def test_fp32_losses_emit_no_non_leaf_grad_warning(self) -> None:
        batch, seq, slots = 2, 8, constants.N_SLOTS
        base = torch.randn(batch, seq, slots, dtype=torch.float32, requires_grad=True)
        logits = base * 0.5
        base2 = torch.randn(batch, seq, slots, dtype=torch.float32, requires_grad=True)
        logits2 = base2 * 0.5
        targets = torch.zeros(batch, seq, slots, dtype=torch.float32)
        targets[:, 0, 0] = 1.0
        mask = torch.ones(batch, seq, dtype=torch.float32)

        beat_base = torch.randn(batch, seq, dtype=torch.float32, requires_grad=True)
        beat_active_logit = beat_base * 0.5
        beat_cnt_base = torch.randn(batch, seq, dtype=torch.float32, requires_grad=True)
        beat_count_pred = beat_cnt_base * 0.5

        hs_base = torch.randn(
            batch, seq, slots, dtype=torch.float32, requires_grad=True
        )
        hs_logits = hs_base * 0.5
        he_base = torch.randn(
            batch, seq, slots, dtype=torch.float32, requires_grad=True
        )
        he_logits = he_base * 0.5
        hold_targets = torch.zeros(batch, seq, slots, 2, dtype=torch.float32)

        loss_fn = losses.ItgptPlacementLoss(
            dice_loss_weight=0.2,
            chart_density_loss_weight=0.1,
            beat_count_loss_weight=0.1,
            soft_ece_loss_weight=0.1,
        )
        teacher_probs = torch.full((batch, seq, slots), 0.25, dtype=torch.float16)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            main_loss = loss_fn(logits, targets, mask)
            kd_loss = losses.compute_kd_bernoulli_loss(
                logits, teacher_probs, mask, temperature=1.5
            )
            aux_loss = losses.compute_beat_aux_loss(
                beat_active_logit,
                beat_count_pred,
                targets,
                mask,
            )
            hold_loss = losses.compute_hold_event_loss(
                hs_logits,
                he_logits,
                hold_targets,
                mask,
            )
            rdrop_loss = losses.compute_bernoulli_rdrop_kl(logits, logits2, mask)
            total = main_loss + kd_loss + aux_loss + hold_loss + rdrop_loss
            total.backward()

        grad_warnings = [
            str(w.message) for w in caught if ".grad attribute" in str(w.message)
        ]
        self.assertEqual(grad_warnings, [])

    def test_tpu_rdrop_clones_chunk_views_to_owned_storage(self) -> None:
        charts = [_synthetic_chart(n_beats=6) for _ in range(2)]
        report = _mock_report(0.50, 0.55)
        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        cpu_dev = torch.device("cpu")
        orig_to = torch.nn.Module.to
        orig_move_batch = trainers._move_batch
        orig_zeros = torch.zeros

        def _cpu_to(self_mod, *args, **kwargs):
            new_args = [cpu_dev if a is fake_tpu else a for a in args]
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_to(self_mod, *new_args, **kwargs)

        def _tpu_sim_move_batch(batch, device, *, audio_dtype=None):
            target = cpu_dev if device is fake_tpu else device
            return orig_move_batch(batch, target, audio_dtype=audio_dtype)

        def _cpu_zeros(*args, **kwargs):
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_zeros(*args, **kwargs)

        pair_storage_ptrs: list[int] = []
        pair_storages: list[torch.UntypedStorage] = []
        observed_loss_checks = 0
        observed_rdrop_checks = 0

        def _assert_owned_tensor(tensor: torch.Tensor) -> None:
            self.assertTrue(tensor.is_contiguous())
            self.assertEqual(
                tensor.untyped_storage().nbytes(),
                tensor.numel() * tensor.element_size(),
            )
            self.assertNotIn(tensor.untyped_storage().data_ptr(), pair_storage_ptrs)

        def _inspect_tpu_compile(fn, target_device):
            fn_name = getattr(fn, "__name__", "")
            if fn_name == "forward_with_aux":

                def _wrapped_forward(inputs_arg):
                    logits_out, aux_out = fn(inputs_arg)
                    logits_storage = logits_out.untyped_storage()
                    pair_storages.append(logits_storage)
                    pair_storage_ptrs.append(logits_storage.data_ptr())
                    if aux_out is not None:
                        for aux_val in aux_out.values():
                            aux_storage = aux_val.untyped_storage()
                            pair_storages.append(aux_storage)
                            pair_storage_ptrs.append(aux_storage.data_ptr())
                    return logits_out, aux_out

                return _wrapped_forward
            if fn_name == "_rdrop_step_tail":

                def _wrapped_rdrop(l1, l2, loss1, loss2, mask_arg, *args, **kwargs):
                    nonlocal observed_rdrop_checks
                    _assert_owned_tensor(l1)
                    _assert_owned_tensor(l2)
                    self.assertNotEqual(
                        l1.untyped_storage().data_ptr(),
                        l2.untyped_storage().data_ptr(),
                    )
                    observed_rdrop_checks += 1
                    return fn(l1, l2, loss1, loss2, mask_arg, *args, **kwargs)

                return _wrapped_rdrop
            return fn

        orig_criterion_forward = losses.ItgptPlacementLoss.forward
        orig_beat_aux_loss = losses.compute_beat_aux_loss

        def _spy_criterion_forward(self_crit, logits_arg, *args, **kwargs):
            nonlocal observed_loss_checks
            _assert_owned_tensor(logits_arg)
            if logits_arg.requires_grad:
                observed_loss_checks += 1
            return orig_criterion_forward(self_crit, logits_arg, *args, **kwargs)

        def _spy_beat_aux_loss(beat_act, beat_cnt, *args, **kwargs):
            _assert_owned_tensor(beat_act)
            _assert_owned_tensor(beat_cnt)
            return orig_beat_aux_loss(beat_act, beat_cnt, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    beat_aux_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_slot_f1_every=1,
                    beat_aux_loss_weight=0.1,
                    rdrop_kl_weight=0.5,
                    model_output_dir=str(pathlib.Path(tmpdir) / "tpu_rdrop_owned"),
                ),
            )
            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=fake_tpu, autospec=True
                ),
                mock.patch.object(
                    runtime,
                    "prepare_model_for_tpu",
                    side_effect=lambda m, d: m,
                    autospec=True,
                ),
                mock.patch.object(
                    runtime,
                    "compile_for_device",
                    side_effect=lambda m, d, **kw: m,
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "_compile_tpu_callable",
                    side_effect=_inspect_tpu_compile,
                    autospec=True,
                ),
                mock.patch.object(
                    losses.ItgptPlacementLoss,
                    "forward",
                    autospec=True,
                    side_effect=_spy_criterion_forward,
                ),
                mock.patch.object(
                    losses,
                    "compute_beat_aux_loss",
                    side_effect=_spy_beat_aux_loss,
                    autospec=True,
                ),
                mock.patch.object(
                    runtime,
                    "autocast_context",
                    side_effect=lambda d, dt: (
                        torch.amp.autocast("cpu", dtype=dt)
                        if dt is not None
                        else contextlib.nullcontext()
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    runtime,
                    "optimizer_step",
                    side_effect=lambda opt, d, **kw: opt.step(),
                    autospec=True,
                ),
                mock.patch.object(runtime, "mark_step", autospec=True),
                mock.patch.object(runtime, "synchronize", autospec=True),
                mock.patch.object(
                    torch.nn.Module, "to", autospec=True, side_effect=_cpu_to
                ),
                mock.patch.object(
                    trainers,
                    "_move_batch",
                    side_effect=_tpu_sim_move_batch,
                    autospec=True,
                ),
                mock.patch.object(
                    torch, "zeros", side_effect=_cpu_zeros, autospec=True
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=charts,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                    autospec=True,
                ),
            ):
                trainers.train_placement(experiment, device="tpu")

        self.assertEqual(observed_loss_checks, 2)
        self.assertEqual(observed_rdrop_checks, 1)

    def test_threaded_prefetch_iter_and_zero_worker_train_placement(self) -> None:
        produced: list[int] = []
        second_yield_gate = threading.Event()

        def _slow_source():
            for idx in range(5):
                produced.append(idx)
                yield idx
                if idx == 2:
                    second_yield_gate.set()

        prefetch = trainers._ThreadedPrefetchIter(_slow_source(), max_prefetch=2)
        try:
            self.assertEqual(next(prefetch), 0)
            self.assertTrue(second_yield_gate.wait(timeout=2.0))
            time.sleep(0.05)
            # With item 0 consumed and max_prefetch=2, at most items 1,2 (+blocked 3) run ahead.
            self.assertLessEqual(len(produced), 4)
            remaining = list(prefetch)
            self.assertEqual(remaining, [1, 2, 3, 4])
            with self.assertRaises(StopIteration):
                next(prefetch)
        finally:
            prefetch.close()
        self.assertFalse(prefetch._thread.is_alive())

        # Exception raised in source iterator propagates cleanly to next().
        def _failing_source():
            yield 10
            raise RuntimeError("prefetch boom")

        failing = trainers._ThreadedPrefetchIter(_failing_source(), max_prefetch=1)
        try:
            self.assertEqual(next(failing), 10)
            with self.assertRaisesRegex(RuntimeError, "prefetch boom"):
                next(failing)
        finally:
            failing.close()

        # Early close cleanly terminates daemon prefetcher on infinite iterators.
        def _infinite_source():
            idx = 0
            while True:
                yield idx
                idx += 1

        early = trainers._ThreadedPrefetchIter(_infinite_source(), max_prefetch=2)
        self.assertEqual(next(early), 0)
        early.close()
        self.assertFalse(early._thread.is_alive())

        # train_placement wraps train_iter with _ThreadedPrefetchIter when workers == 0.
        charts = [_synthetic_chart(n_beats=6) for _ in range(2)]
        report = _mock_report(0.50, 0.55)
        closed_instances: list[trainers._ThreadedPrefetchIter] = []
        orig_close = trainers._ThreadedPrefetchIter.close

        def _spy_close(self_pref):
            closed_instances.append(self_pref)
            return orig_close(self_pref)

        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    max_beats=constants.CHUNK_ALIGN,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_slot_f1_every=1,
                    model_output_dir=str(pathlib.Path(tmpdir) / "cpu_prefetch"),
                ),
            )
            with (
                mock.patch.object(
                    trainers._ThreadedPrefetchIter,
                    "close",
                    autospec=True,
                    side_effect=_spy_close,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=charts,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                    autospec=True,
                ),
            ):
                trainers.train_placement(experiment, device="cpu")

        self.assertEqual(len(closed_instances), 1)
        self.assertFalse(closed_instances[0]._thread.is_alive())

    def test_tpu_eval_batch_size_8_compact_buckets_and_kd_only_no_grad_warning(
        self,
    ) -> None:

        self.assertEqual(
            trainers.datasets.resolve_tpu_pad_buckets(1024), (384, 512, 1024)
        )
        bigla_exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="m.json"),
            model=config.ItgptModelConfig(
                model_arch="bigla_conformer",
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                gla_chunk_size=32,
            ),
        )
        built = trainers.build_model(bigla_exp)
        self.assertEqual(built.gla_chunk_size, 32)

        n_beats = 10
        charts = [
            ddcl_datasets.DdclChart(
                song_key=f"bundle/tpu_kd_{i}",
                difficulty="hard",
                meter=8 + i,
                beat_audio=np.full((n_beats, 24, 16), 0.25, dtype=np.float16),
                stream=np.full(
                    (n_beats, ddcl_constants.STREAM_DIM), 140.0, dtype=np.float32
                ),
                slots=np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
            )
            for i in range(2)
        ]
        charts[0].slots[0, 0] = 1.0
        charts[1].slots[1, 12] = 1.0
        report = _mock_report(0.55, 0.60)

        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        cpu_dev = torch.device("cpu")
        orig_to = torch.nn.Module.to
        orig_tensor_to = torch.Tensor.to
        orig_move_batch = trainers._move_batch
        orig_zeros = torch.zeros

        def _cpu_to(self_mod, *args, **kwargs):
            new_args = [cpu_dev if a is fake_tpu else a for a in args]
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_to(self_mod, *new_args, **kwargs)

        def _cpu_tensor_to(self_tensor, *args, **kwargs):
            new_args = [cpu_dev if a is fake_tpu else a for a in args]
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_tensor_to(self_tensor, *new_args, **kwargs)

        def _tpu_sim_move_batch(batch, device, *, audio_dtype=None):
            target = cpu_dev if device is fake_tpu else device
            return orig_move_batch(batch, target, audio_dtype=audio_dtype)

        def _cpu_zeros(*args, **kwargs):
            if kwargs.get("device") is fake_tpu:
                kwargs["device"] = cpu_dev
            return orig_zeros(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            kd_npz = pathlib.Path(tmpdir) / "teacher_probs.npz"
            teacher_preds = [
                np.full((n_beats, constants.N_SLOTS), 0.1, dtype=np.float32),
                np.full((n_beats, constants.N_SLOTS), 0.2, dtype=np.float32),
            ]
            evaluation.save_val_probs_npz(kd_npz, charts, teacher_preds)

            experiment = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    max_beats=1024,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    model_arch="itgpt_v2",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    eval_slot_f1_every=1,
                    rdrop_kl_weight=0.0,
                    kd_teacher_probs_path=str(kd_npz),
                    kd_loss_weight=0.25,
                    model_output_dir=str(pathlib.Path(tmpdir) / "tpu_kd_only"),
                ),
            )
            compiled_names: list[str] = []

            def _spy_tpu_compile(fn, target_device):
                compiled_names.append(getattr(fn, "__name__", ""))
                if getattr(fn, "__name__", "") == "_loss_from_outputs":

                    def _check_loss(
                        logits_arg,
                        aux_arg,
                        slots_arg,
                        mask_arg,
                        hold_arg,
                        tp_arg,
                        tm_arg,
                        *args,
                        **kwargs,
                    ):
                        self.assertEqual(logits_arg.shape[0], 1)
                        return fn(
                            logits_arg,
                            aux_arg,
                            slots_arg,
                            mask_arg,
                            hold_arg,
                            tp_arg,
                            tm_arg,
                            *args,
                            **kwargs,
                        )

                    return _check_loss
                return fn

            with (
                warnings.catch_warnings(record=True) as caught,
                mock.patch.object(
                    runtime, "resolve_device", return_value=fake_tpu, autospec=True
                ),
                mock.patch.object(
                    runtime,
                    "prepare_model_for_tpu",
                    side_effect=lambda m, d: m,
                    autospec=True,
                ),
                mock.patch.object(
                    runtime,
                    "compile_for_device",
                    side_effect=lambda m, d, **kw: m,
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "_compile_tpu_callable",
                    side_effect=_spy_tpu_compile,
                    autospec=True,
                ),
                mock.patch.object(
                    runtime,
                    "autocast_context",
                    side_effect=lambda d, dt: (
                        torch.amp.autocast("cpu", dtype=dt)
                        if dt is not None
                        else contextlib.nullcontext()
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    runtime,
                    "optimizer_step",
                    side_effect=lambda opt, d, **kw: opt.step(),
                    autospec=True,
                ),
                mock.patch.object(runtime, "mark_step", autospec=True),
                mock.patch.object(runtime, "synchronize", autospec=True),
                mock.patch.object(
                    torch.nn.Module, "to", autospec=True, side_effect=_cpu_to
                ),
                mock.patch.object(torch.Tensor, "to", new=_cpu_tensor_to),
                mock.patch.object(
                    trainers,
                    "_move_batch",
                    side_effect=_tpu_sim_move_batch,
                    autospec=True,
                ),
                mock.patch.object(
                    torch, "zeros", side_effect=_cpu_zeros, autospec=True
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=charts,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.evaluate_slot48",
                    return_value=report,
                    autospec=True,
                ) as spy_eval,
                mock.patch(
                    "stepcovnet.stage1.trainers.evaluation.report_as_dict",
                    side_effect=lambda r, *, weights: {
                        **r.as_dict(),
                        "weights": weights,
                    },
                    autospec=True,
                ),
            ):
                warnings.simplefilter("always", UserWarning)
                trainers.train_placement(experiment, device="tpu")

        grad_warnings = [
            str(w.message) for w in caught if ".grad attribute" in str(w.message)
        ]
        self.assertEqual(grad_warnings, [])
        self.assertIn("forward_logits", compiled_names)
        self.assertIn("_loss_from_outputs", compiled_names)
        self.assertIn("_forward_and_loss", compiled_names)
        self.assertNotIn("_rdrop_step_tail", compiled_names)
        self.assertTrue(
            all(
                call.kwargs.get("batch_size") == 8
                and call.kwargs.get("pad_buckets") == (384, 512, 1024)
                for call in spy_eval.call_args_list
            )
        )


if __name__ == "__main__":
    unittest.main()
