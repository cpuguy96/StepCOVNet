from __future__ import annotations

import contextlib
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, trainers
from tests.stage1._trainers_test_helpers import (
    _mock_report,
    _synthetic_chart,
)


class ItgptTrainersTpuSyncTest(unittest.TestCase):
    """Tests for ITGPT TPU sync cadence, fp32 loss leaves, and TPU R-Drop clone parity."""

    def test_wave2_build_save_load_roundtrip_and_wave1_ckpt_compat(self) -> None:
        mert_chart = ddcl_datasets.DdclChart(
            song_key="bundle/mert_wave2",
            difficulty="hard",
            meter=8,
            beat_audio=np.random.default_rng(11)
            .normal(0.0, 1.0, size=(24, constants.CNN_FRAMES_OUT, 16))
            .astype(np.float32),
            stream=np.tile(np.array([[8.0, 145.0]], dtype=np.float32), (24, 1)),
            slots=np.eye(24, constants.N_SLOTS, dtype=np.float32),
            hold_start_slots=np.zeros((24, constants.N_SLOTS), dtype=np.float32),
            hold_end_slots=np.zeros((24, constants.N_SLOTS), dtype=np.float32),
            memlen=0,
        )
        batched, _, _ = trainers.datasets.pack_chart_tensors(
            mert_chart, max_beats=constants.CHUNK_ALIGN
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            for arch_name in (
                "itgpt_v2",
                "conformer",
                "bigla_conformer",
                "deltanet_conformer",
            ):
                with self.subTest(arch=arch_name):
                    extra_cfg: dict[str, object] = (
                        {"chunk_phase_aug_max_shift": 15}
                        if arch_name == "itgpt_v2"
                        else {}
                    )
                    exp = config.ItgptExperimentConfig(
                        dataset=config.ItgptDatasetConfig(
                            training_index_path="missing.json",
                            audio_feature_type="mert",
                            n_frames_per_beat=constants.CNN_FRAMES_OUT,
                            max_beats=constants.CHUNK_ALIGN,
                        ),
                        model=config.ItgptModelConfig(
                            model_arch=arch_name,
                            d_model=16,
                            n_heads=2,
                            n_enc_layers=2,
                            cnn_hidden=4,
                            dropout_rate=0.0,
                            drop_path_rate=0.0,
                            subbeat_skip_dim=16,
                            subbeat_skip_multiscale=True,
                            subbeat_skip_film=True,
                            **extra_cfg,  # type: ignore[arg-type]
                        ),
                    )
                    model = trainers.build_model(exp, feature_dim=16)
                    model.eval()
                    ckpt = pathlib.Path(tmpdir) / f"{arch_name}_wave2.pt"
                    trainers.save_checkpoint(model, ckpt)
                    reloaded = trainers.load_placement_model(ckpt, device="cpu")
                    reloaded.eval()
                    cfg = reloaded.model_config()
                    self.assertEqual(cfg["d_skip"], 16)
                    self.assertTrue(cfg["subbeat_skip_multiscale"])
                    self.assertTrue(cfg["subbeat_skip_film"])
                    if arch_name == "itgpt_v2":
                        self.assertEqual(cfg["chunk_phase_aug_max_shift"], 15)
                    with torch.no_grad():
                        out_a, _ = model.forward_with_aux(batched)
                        out_b, _ = reloaded.forward_with_aux(batched)
                    np.testing.assert_allclose(out_a.numpy(), out_b.numpy(), atol=1e-5)

                    # Simulated Wave-1 checkpoint without Wave-2 keys in model_config.
                    wave1_exp = config.ItgptExperimentConfig(
                        dataset=exp.dataset,
                        model=config.ItgptModelConfig(
                            model_arch=arch_name,
                            d_model=16,
                            n_heads=2,
                            n_enc_layers=2,
                            cnn_hidden=4,
                            dropout_rate=0.0,
                            drop_path_rate=0.0,
                        ),
                    )
                    wave1_model = trainers.build_model(wave1_exp, feature_dim=16)
                    wave1_model.eval()
                    wave1_ckpt = pathlib.Path(tmpdir) / f"{arch_name}_wave1.pt"
                    trainers.save_checkpoint(wave1_model, wave1_ckpt)
                    payload = torch.load(
                        wave1_ckpt, map_location="cpu", weights_only=False
                    )
                    for k in (
                        "chunk_phase_aug_max_shift",
                        "subbeat_skip_multiscale",
                        "subbeat_skip_film",
                    ):
                        payload["model_config"].pop(k, None)
                    torch.save(payload, wave1_ckpt)
                    wave1_reloaded = trainers.load_placement_model(
                        wave1_ckpt, device="cpu"
                    )
                    wave1_reloaded.eval()
                    with torch.no_grad():
                        w_a, _ = wave1_model.forward_with_aux(batched)
                        w_b, _ = wave1_reloaded.forward_with_aux(batched)
                    np.testing.assert_allclose(w_a.numpy(), w_b.numpy(), atol=1e-5)

            # Warm-starting Wave-1 checkpoint into self_cond_prob > 0.0 skips
            # missing draft_proj cleanly via _OPTIONAL_WARMSTART_PREFIXES.
            w1_itgpt = trainers.build_model(
                config.ItgptExperimentConfig(
                    dataset=config.ItgptDatasetConfig(
                        training_index_path="missing.json",
                        audio_feature_type="mert",
                        n_frames_per_beat=constants.CNN_FRAMES_OUT,
                        max_beats=constants.CHUNK_ALIGN,
                    ),
                    model=config.ItgptModelConfig(
                        model_arch="itgpt_v2",
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=2,
                        cnn_hidden=4,
                    ),
                ),
                feature_dim=16,
            )
            w1_ckpt = pathlib.Path(tmpdir) / "warm_src.pt"
            trainers.save_checkpoint(w1_itgpt, w1_ckpt, extra={"epoch": 3})
            sc_target = trainers.build_model(
                config.ItgptExperimentConfig(
                    dataset=w1_itgpt.model_config()  # type: ignore[arg-type]
                    and config.ItgptDatasetConfig(
                        training_index_path="missing.json",
                        audio_feature_type="mert",
                        n_frames_per_beat=constants.CNN_FRAMES_OUT,
                        max_beats=constants.CHUNK_ALIGN,
                    ),
                    model=config.ItgptModelConfig(
                        model_arch="itgpt_v2",
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=2,
                        cnn_hidden=4,
                        self_cond_prob=0.5,
                        self_cond_dropout=0.15,
                    ),
                ),
                feature_dim=16,
            )
            loaded_ep = trainers._load_init_weights(sc_target, w1_ckpt)
            self.assertEqual(loaded_ep, 3)

            # gla_chunk_size wiring on unet_bigla + unsupported self_cond guard.
            unet_cfg = config.ItgptExperimentConfig(
                dataset=w1_itgpt.model_config()  # type: ignore[arg-type]
                and config.ItgptDatasetConfig(
                    training_index_path="missing.json",
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    max_beats=constants.CHUNK_ALIGN,
                ),
                model=config.ItgptModelConfig(
                    model_arch="unet_bigla",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=2,
                    cnn_hidden=4,
                    gla_chunk_size=32,
                    self_cond_prob=1.0,
                    self_cond_dropout=0.40,
                ),
            )
            unet_m = trainers.build_model(unet_cfg, feature_dim=16)
            self.assertEqual(unet_m.model_config()["gla_chunk_size"], 32)
            with self.assertRaises(ValueError):
                trainers.build_model(
                    config.ItgptExperimentConfig(
                        dataset=unet_cfg.dataset,
                        model=config.ItgptModelConfig(
                            model_arch="itgpt",
                            d_model=16,
                            n_heads=2,
                            n_enc_layers=1,
                            self_cond_prob=0.5,
                        ),
                    ),
                    feature_dim=16,
                )

            # Trainer-driven 2-pass self-conditioning (rdrop=0 and rdrop>0) with
            # MaskGIT entropy remasking + masked-beat loss weight mutates draft_proj.
            for rdrop_w in (0.0, 0.25):
                out_sc = pathlib.Path(tmpdir) / f"sc_rdrop_{rdrop_w}"
                sc_run_exp = config.ItgptExperimentConfig(
                    dataset=config.ItgptDatasetConfig(
                        training_index_path="missing.json",
                        audio_feature_type="mert",
                        n_frames_per_beat=constants.CNN_FRAMES_OUT,
                        max_beats=constants.CHUNK_ALIGN,
                        batch_size=1,
                    ),
                    model=config.ItgptModelConfig(
                        model_arch="unet_bigla",
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=1,
                        cnn_hidden=4,
                        dropout_rate=0.0,
                        self_cond_prob=1.0,
                        self_cond_dropout=0.0,
                        self_cond_mask_top_ratio=0.35,
                    ),
                    run=config.ItgptRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        validation_steps=1,
                        learning_rate=1e-2,
                        rdrop_kl_weight=rdrop_w,
                        self_cond_masked_loss_weight=1.5,
                        model_output_dir=str(out_sc),
                        callback_root_dir="",
                        resume=False,
                    ),
                )
                with mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[mert_chart],
                    autospec=True,
                ):
                    trained_sc = trainers.train_placement(sc_run_exp, device="cpu")
                assert trained_sc.draft_proj is not None
                self.assertGreater(
                    float(trained_sc.draft_proj.weight.abs().max().item()), 1e-6
                )

            # Train-only vocab mining + vocab/cardinality heads + checkpoint reload.
            rare_chart = ddcl_datasets.DdclChart(
                song_key="bundle/val_rare",
                difficulty="hard",
                meter=10,
                beat_audio=np.random.default_rng(99)
                .normal(0.0, 1.0, size=(12, constants.CNN_FRAMES_OUT, 16))
                .astype(np.float32),
                stream=np.tile(np.array([[10.0, 150.0]], dtype=np.float32), (12, 1)),
                slots=np.eye(12, constants.N_SLOTS, k=10, dtype=np.float32),
                hold_start_slots=np.zeros((12, constants.N_SLOTS), dtype=np.float32),
                hold_end_slots=np.zeros((12, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
            )
            out_voc = pathlib.Path(tmpdir) / "vocab_run"
            voc_exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path="missing.json",
                    audio_feature_type="mert",
                    n_frames_per_beat=constants.CNN_FRAMES_OUT,
                    max_beats=constants.CHUNK_ALIGN,
                    batch_size=1,
                ),
                model=config.ItgptModelConfig(
                    model_arch="unet_bigla",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    beat_vocab_size=6,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    learning_rate=1e-2,
                    beat_vocab_loss_weight=0.25,
                    beat_vocab_consistency_weight=0.10,
                    beat_cardinality_loss_weight=0.15,
                    model_output_dir=str(out_voc),
                    callback_root_dir="",
                    resume=False,
                ),
            )
            with mock.patch(
                "stepcovnet.stage1.trainers.datasets.load_split_charts",
                side_effect=lambda _ds, split: (
                    [mert_chart] if split == "train" else [rare_chart]
                ),
                autospec=True,
            ):
                trained_v = trainers.train_placement(voc_exp, device="cpu")
            expected_v = trainers.losses.mine_beat_vocab_patterns([mert_chart], 6)
            assert trained_v.beat_vocab_patterns is not None
            torch.testing.assert_close(trained_v.beat_vocab_patterns, expected_v)
            assert trained_v.vocab_head is not None and trained_v.card_head is not None
            self.assertEqual(trained_v.vocab_head.out_features, 8)
            self.assertEqual(trained_v.card_head.out_features, 6)

            reloaded_v = trainers.load_placement_model(
                out_voc / trainers.LAST_CHECKPOINT_FILENAME, device="cpu"
            )
            assert reloaded_v.beat_vocab_patterns is not None
            torch.testing.assert_close(reloaded_v.beat_vocab_patterns, expected_v)

            # Moonshot #5: beat_transition_head + focal_gamma + transition_upweight + repeat_kl.
            out_m5 = pathlib.Path(tmpdir) / "moonshot5_run"
            m5_exp = config.ItgptExperimentConfig(
                dataset=voc_exp.dataset,
                model=config.ItgptModelConfig(
                    model_arch="deltanet_conformer",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    gla_chunk_size=16,
                    beat_vocab_size=6,
                    beat_transition_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    learning_rate=1e-2,
                    beat_vocab_loss_weight=0.25,
                    beat_vocab_consistency_weight=0.10,
                    beat_cardinality_loss_weight=0.15,
                    beat_transition_loss_weight=0.20,
                    beat_vocab_focal_gamma=1.0,
                    beat_transition_upweight=0.35,
                    beat_repeat_kl_weight=0.10,
                    model_output_dir=str(out_m5),
                    callback_root_dir="",
                    resume=False,
                ),
            )
            with mock.patch(
                "stepcovnet.stage1.trainers.datasets.load_split_charts",
                side_effect=lambda _ds, split: (
                    [mert_chart] if split == "train" else [rare_chart]
                ),
                autospec=True,
            ):
                trained_m5 = trainers.train_placement(m5_exp, device="cpu")
            assert trained_m5.trans_head is not None
            self.assertGreater(
                float(trained_m5.trans_head.weight.abs().max().item()), 1e-6
            )
            reloaded_m5 = trainers.load_placement_model(
                out_m5 / trainers.LAST_CHECKPOINT_FILENAME, device="cpu"
            )
            self.assertTrue(reloaded_m5.model_config()["beat_transition_head"])

            # Compatibility validation guards for Moonshot #5 flags.
            for bad_model_kw, bad_run_kw in (
                (
                    {"model_arch": "itgpt", "beat_transition_head": True},
                    {},
                ),
                (
                    {"model_arch": "unet_bigla", "beat_vocab_size": 0},
                    {"beat_transition_loss_weight": 0.2},
                ),
                (
                    {"model_arch": "unet_bigla", "beat_vocab_size": 0},
                    {"beat_vocab_focal_gamma": 1.0},
                ),
                (
                    {"model_arch": "unet_bigla", "beat_vocab_size": 0},
                    {"beat_transition_upweight": 0.35},
                ),
                (
                    {"model_arch": "unet_bigla", "beat_vocab_size": 0},
                    {"beat_repeat_kl_weight": 0.1},
                ),
            ):
                bad_exp = config.ItgptExperimentConfig(
                    dataset=voc_exp.dataset,
                    model=config.ItgptModelConfig(
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=1,
                        **bad_model_kw,  # type: ignore[arg-type]
                    ),
                    run=config.ItgptRunConfig(
                        epoch=1,
                        steps_per_epoch=1,
                        validation_steps=1,
                        model_output_dir=str(pathlib.Path(tmpdir) / "bad_m5"),
                        callback_root_dir="",
                        resume=False,
                        **bad_run_kw,  # type: ignore[arg-type]
                    ),
                )
                with (
                    mock.patch(
                        "stepcovnet.stage1.trainers.datasets.load_split_charts",
                        return_value=[mert_chart],
                        autospec=True,
                    ),
                    self.assertRaises(ValueError),
                ):
                    trainers.train_placement(bad_exp, device="cpu")

            with self.assertRaises(ValueError):
                trainers.build_model(
                    config.ItgptExperimentConfig(
                        dataset=voc_exp.dataset,
                        model=config.ItgptModelConfig(
                            model_arch="itgpt",
                            d_model=16,
                            n_heads=2,
                            n_enc_layers=1,
                            beat_vocab_size=6,
                        ),
                    ),
                    feature_dim=16,
                )

    def test_should_tpu_sync_step_and_batched_tpu_sync_cadence(self) -> None:
        self.assertTrue(trainers._should_tpu_sync_step(1, 6, 1))
        self.assertFalse(trainers._should_tpu_sync_step(1, 6, 4))
        self.assertFalse(trainers._should_tpu_sync_step(3, 6, 4))
        self.assertTrue(trainers._should_tpu_sync_step(4, 6, 4))
        self.assertFalse(trainers._should_tpu_sync_step(5, 6, 4))
        # Epoch boundary forces a sync even when step_idx is not divisible.
        self.assertTrue(trainers._should_tpu_sync_step(6, 6, 4))

        charts = [_synthetic_chart(n_beats=6) for _ in range(3)]
        report = _mock_report(0.50, 0.55)
        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        cpu_dev = torch.device("cpu")
        orig_to = torch.nn.Module.to
        orig_move_batch = trainers._move_batch
        orig_zeros = torch.zeros
        aug_call_devices: list[torch.device] = []
        orig_aug = trainers._apply_silence_negative_aug_impl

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

        def _spy_aug(inputs, slots, mask, *args, **kwargs):
            aug_call_devices.append(slots.device)
            for v in inputs.values():
                if isinstance(v, torch.Tensor):
                    aug_call_devices.append(v.device)
            return orig_aug(inputs, slots, mask, *args, **kwargs)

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
                    steps_per_epoch=3,
                    eval_slot_f1_every=1,
                    use_ema=True,
                    rdrop_kl_weight=0.5,
                    silence_negative_prob=0.5,
                    tpu_sync_every_steps=2,
                    model_output_dir=str(pathlib.Path(tmpdir) / "tpu_batched"),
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
                    side_effect=lambda fn, d: fn,
                    autospec=True,
                ) as spy_tpu_fn,
                mock.patch.object(
                    trainers,
                    "_apply_silence_negative_aug_impl",
                    side_effect=_spy_aug,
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
                ) as spy_opt,
                mock.patch.object(runtime, "mark_step", autospec=True) as spy_mark_step,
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

        # Forward, loss tail, R-Drop tail, and validation criterion are compiled on TPU.
        self.assertGreaterEqual(spy_tpu_fn.call_count, 3)
        compiled_fn_names = [
            getattr(call.args[0], "__name__", "") for call in spy_tpu_fn.call_args_list
        ]
        self.assertIn("forward_logits", compiled_fn_names)
        self.assertIn("_loss_from_outputs", compiled_fn_names)
        self.assertIn("_rdrop_step_tail", compiled_fn_names)
        # Silence-negative augmentation ran strictly on CPU before _move_batch.
        self.assertGreaterEqual(len(aug_call_devices), 3)
        self.assertTrue(all(dev == cpu_dev for dev in aug_call_devices))
        # 3 batches with tpu_sync_every_steps=2 -> syncs on step 1 and step 2 (epoch end).
        self.assertEqual(spy_opt.call_count, 3)
        self.assertTrue(
            all(call.kwargs["barrier"] is False for call in spy_opt.call_args_list)
        )
        self.assertEqual(spy_mark_step.call_count, 2)


if __name__ == "__main__":
    unittest.main()
