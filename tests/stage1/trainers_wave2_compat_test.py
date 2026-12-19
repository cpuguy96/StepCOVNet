from __future__ import annotations

import pathlib
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_tracking, generator, runtime
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, evaluation, trainers
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models
from tests.stage1._trainers_test_helpers import (
    _synthetic_chart,
)


class ItgptTrainersWave2CompatTest(unittest.TestCase):
    """Tests for ITGPT Wave 2 build/save/load roundtrip and Wave 1 ckpt compatibility."""

    def test_all_stage1_arch_families_train_save_load_compile_and_downstream_parity(
        self,
    ) -> None:
        mert_chart = ddcl_datasets.DdclChart(
            song_key="bundle/mert_arch",
            difficulty="hard",
            meter=8,
            beat_audio=np.random.default_rng(7)
            .normal(0.0, 1.0, size=(8, constants.CNN_FRAMES_OUT, 16))
            .astype(np.float16),
            stream=np.tile(np.array([[8.0, 145.0]], dtype=np.float32), (8, 1)),
            slots=np.eye(8, constants.N_SLOTS, dtype=np.float32),
            hold_start_slots=np.zeros((8, constants.N_SLOTS), dtype=np.float32),
            hold_end_slots=np.zeros((8, constants.N_SLOTS), dtype=np.float32),
            memlen=0,
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.linspace(0.0, 3.5, num=8, dtype=np.float64),
            downbeat_times=np.array([0.0, 1.5], dtype=np.float64),
            bpm=145.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )

        # Reject legacy 'itgpt' when use_audio_context=True.
        bad_legacy_ctx = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="missing.json",
                audio_feature_type="mert",
                n_frames_per_beat=constants.CNN_FRAMES_OUT,
                max_beats=constants.CHUNK_ALIGN,
            ),
            model=config.ItgptModelConfig(
                model_arch="itgpt",
                use_audio_context=True,
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
            ),
        )
        with self.assertRaises(ValueError):
            trainers.build_model(bad_legacy_ctx, feature_dim=16)

        cases: list[tuple[str, dict[str, object]]] = [
            (
                "itgpt_v2",
                {
                    "use_audio_context": True,
                    "use_subbeat_skip": True,
                    "drop_path_rate": 0.1,
                    "use_rope": True,
                    "use_abs_pos": True,
                },
            ),
            (
                "subbeat_unet_bigru",
                {
                    "use_audio_context": True,
                    "n_bigru_layers": 2,
                    "gru_hidden": 16,
                },
            ),
            (
                "conformer",
                {
                    "use_audio_context": True,
                    "use_subbeat_skip": False,
                    "drop_path_rate": 0.05,
                },
            ),
            (
                "bigla_conformer",
                {
                    "use_audio_context": True,
                    "use_subbeat_skip": True,
                    "conformer_interval": 2,
                },
            ),
            (
                "unet_bigla",
                {
                    "use_audio_context": True,
                    "conformer_interval": 2,
                    "self_cond_prob": 0.5,
                    "self_cond_dropout": 0.15,
                },
            ),
            (
                "unet_deltanet",
                {
                    "use_audio_context": True,
                    "conformer_interval": 2,
                    "gla_chunk_size": 32,
                    "self_cond_prob": 0.5,
                    "self_cond_dropout": 0.0,
                    "self_cond_mask_top_ratio": 0.35,
                },
            ),
        ]

        for arch_name, model_overrides in cases:
            with self.subTest(arch=arch_name), tempfile.TemporaryDirectory() as tmpdir:
                out_dir = pathlib.Path(tmpdir) / f"out_{arch_name}"
                experiment = config.ItgptExperimentConfig(
                    dataset=config.ItgptDatasetConfig(
                        training_index_path=str(pathlib.Path(tmpdir) / "missing.json"),
                        audio_feature_type="mert",
                        n_frames_per_beat=constants.CNN_FRAMES_OUT,
                        max_beats=constants.CHUNK_ALIGN,
                        batch_size=1,
                    ),
                    model=config.ItgptModelConfig(
                        model_arch=arch_name,
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=2,
                        cnn_hidden=4,
                        dropout_rate=0.0,
                        beat_aux_head=True,
                        use_song_progress=True,
                        hold_event_head=True,
                        **model_overrides,  # type: ignore[arg-type]
                    ),
                    run=config.ItgptRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        validation_steps=1,
                        learning_rate=1e-3,
                        eval_slot_f1_every=1,
                        beat_aux_loss_weight=0.1,
                        hold_event_loss_weight=0.1,
                        silence_negative_prob=0.5,
                        model_output_dir=str(out_dir),
                        callback_root_dir="",
                        model_name=f"test_{arch_name}",
                        resume=False,
                    ),
                )

                # Verify compile_placement_blocks works cleanly across all families.
                uncompiled = trainers.build_model(experiment, feature_dim=16)
                self.assertIsInstance(
                    uncompiled, arch_families._BaseStage1PlacementModel
                )
                with mock.patch.object(
                    torch.nn.Module, "compile", autospec=True
                ) as spy_compile:
                    trainers.compile_placement_blocks(uncompiled)
                self.assertGreater(spy_compile.call_count, 0)

                with mock.patch(
                    "stepcovnet.stage1.trainers.datasets.load_split_charts",
                    return_value=[mert_chart],
                    autospec=True,
                ):
                    trained = trainers.train_placement(experiment, device="cpu")

                best_ckpt = out_dir / trainers.BEST_SLOT_F1_CHECKPOINT_FILENAME
                self.assertTrue(best_ckpt.is_file())
                self.assertTrue(stage1_inference.is_itgpt_checkpoint(best_ckpt))
                reloaded = stage1_inference.load_onset_model_auto(
                    best_ckpt, device=torch.device("cpu")
                )
                self.assertTrue(generator._is_itgpt_placement_model(reloaded))
                self.assertEqual(reloaded.model_config()["arch"], arch_name)

                # Eval + raw-audio beat_tracking parity.
                probs_trained, hs_t, he_t = evaluation.predict_charts_slots_and_holds(
                    trained,
                    [mert_chart],
                    max_beats=constants.CHUNK_ALIGN,
                    include_hold_probs=True,
                )
                probs_reloaded, hs_r, he_r = evaluation.predict_charts_slots_and_holds(
                    reloaded,
                    [mert_chart],
                    max_beats=constants.CHUNK_ALIGN,
                    include_hold_probs=True,
                )
                np.testing.assert_allclose(
                    probs_trained[0], probs_reloaded[0], atol=1e-5
                )
                assert hs_t is not None and hs_r is not None
                assert he_t is not None and he_r is not None
                np.testing.assert_allclose(hs_t[0], hs_r[0], atol=1e-5)
                np.testing.assert_allclose(he_t[0], he_r[0], atol=1e-5)

                onsets = stage1_inference.predict_itgpt_onsets_for_mert(
                    "song",
                    mert_chart.beat_audio.astype(np.float32),
                    grid,
                    reloaded,
                    difficulty="hard",
                    target_density=1.0,
                    meter=8,
                    threshold=0.0,
                    max_beats=constants.CHUNK_ALIGN,
                    device=torch.device("cpu"),
                    align_downbeat=False,
                )
                self.assertGreater(onsets.size, 0)

    def test_silence_negative_aug_preserves_beat_mask_on_real_zeroed_beats(
        self,
    ) -> None:
        chart = _synthetic_chart(n_beats=10)
        chart_with_holds = ddcl_datasets.DdclChart(
            song_key=chart.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            beat_audio=np.ones_like(chart.beat_audio),
            stream=chart.stream,
            slots=np.ones_like(chart.slots),
            hold_start_slots=np.ones_like(chart.slots),
            hold_end_slots=np.ones_like(chart.slots),
            memlen=0,
        )
        inputs, slots, mask, hold_slots = trainers.datasets.pack_chart_tensors(
            chart_with_holds,
            max_beats=constants.CHUNK_ALIGN,
            include_hold_targets=True,
        )
        saw_full = False
        saw_span = False
        for seed in range(12):
            updated, new_slots, new_holds = (
                trainers._apply_silence_negative_aug_with_holds(
                    inputs,
                    slots,
                    hold_slots,
                    mask,
                    random.Random(seed),
                    1.0,
                )
            )
            # beat_mask in inputs must remain 1.0 on all 10 real beats and 0.0 on padding,
            # even when real beats' audio and targets were zeroed out!
            np.testing.assert_array_equal(updated["beat_mask"][0, :10].numpy(), 1.0)
            np.testing.assert_array_equal(updated["beat_mask"][0, 10:].numpy(), 0.0)
            zeroed_beats = updated["audio"][0, :10].abs().sum(dim=(1, 2, 3)) < 1e-6
            n_zeroed = int(zeroed_beats.sum().item())
            self.assertGreaterEqual(n_zeroed, 4)
            assert new_holds is not None
            self.assertLess(float(new_slots[0, :10][zeroed_beats].abs().sum()), 1e-6)
            self.assertLess(float(new_holds[0, :10][zeroed_beats].abs().sum()), 1e-6)
            if n_zeroed == 10:
                saw_full = True
            else:
                saw_span = True
        self.assertTrue(saw_full)
        self.assertTrue(saw_span)

    def test_compile_placement_blocks_caps_inductor_on_low_ram_and_skips_tpu(
        self,
    ) -> None:
        model = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            feature_dim=16,
        )
        # TPU/XLA device must never trigger torch.compile(dynamic=True) / Inductor.
        with (
            mock.patch.object(
                runtime, "is_tpu_device", return_value=True, autospec=True
            ),
            mock.patch.object(torch.nn.Module, "compile", autospec=True) as spy_compile,
        ):
            trainers.compile_placement_blocks(model)
        self.assertEqual(spy_compile.call_count, 0)

        # Constrained <=20 GiB host bounds TorchInductor compile_threads to <= 2.
        import torch._inductor.config as inductor_config  # noqa: PLC0415

        orig_threads = inductor_config.compile_threads
        try:
            inductor_config.compile_threads = 24
            with mock.patch.object(
                runtime, "get_system_ram_gib", return_value=15.0, autospec=True
            ):
                effective = runtime.configure_inductor_for_host()
            self.assertEqual(effective, 2)
            self.assertEqual(inductor_config.compile_threads, 2)
        finally:
            inductor_config.compile_threads = orig_threads


if __name__ == "__main__":
    unittest.main()
