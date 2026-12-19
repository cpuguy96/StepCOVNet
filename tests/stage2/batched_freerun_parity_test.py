from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    models,
)
from stepcovnet.stage2 import eval as selection_eval
from tests.stage2._fixtures import (
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class BatchedFreerunAndInferenceParityTest(unittest.TestCase):
    """Exact parity tests for batched free-run decoding, batched K4-TTA, and AMP."""

    def test_eval_amp_dtype_resolution(self) -> None:
        """Verify CPU/exact defaults stay fp32 while CUDA auto resolves bf16/fp16."""

        cpu = torch.device("cpu")
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cpu, None))
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cpu, "auto"))
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cpu, "fp32"))

        cuda = torch.device("cuda:0")
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cuda, None))
        self.assertIsNone(evaluation._resolve_eval_amp_dtype(cuda, "fp32"))
        with (
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(8, 9), autospec=True
            ),
            mock.patch.object(
                torch.cuda, "is_bf16_supported", return_value=True, autospec=True
            ),
        ):
            self.assertEqual(
                evaluation._resolve_eval_amp_dtype(cuda, "auto"), torch.bfloat16
            )
        with mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(7, 5), autospec=True
        ):
            self.assertEqual(
                evaluation._resolve_eval_amp_dtype(cuda, "auto"), torch.float16
            )

    def test_batched_freerun_and_k4_tta_exact_parity_all_models(self) -> None:
        """Verify batched free-run & batched K4-TTA match batch=1 across DDC/DDCL/ITGPT."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=32,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            specs = [
                (
                    "ddc_batched",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_dim=16,
                        ddc_step_mert_dropout=0.0,
                    ),
                ),
                (
                    "ddcl_batched",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=32,
                        lstm_layers=1,
                        lstm_dropout=0.0,
                        fc_dims=(32, 32),
                        fc_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=16,
                        use_ddcl_future_rhythm=True,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
                (
                    "itgpt_short_batched",
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=True,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
                (
                    "itgpt_long_batched",
                    dataclasses.replace(
                        base_ds,
                        context_len=10,
                        batch_size=2,
                        use_motif_v3_prev_cont=True,
                    ),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=True,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
            ]
            for name, ds_cfg, mc_cfg in specs:
                with self.subTest(model=name):
                    exp = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / name),
                        ),
                    )
                    torch.manual_seed(42)
                    trained = models.build_selection_model(exp)
                    loaded_exp = exp
                    trained.eval()
                    if name == "ddc_batched":
                        (root / name).mkdir(parents=True, exist_ok=True)
                        models.save_selection_checkpoint(
                            trained, loaded_exp, root / name / "best.pt"
                        )
                    val_ch = datasets.load_selection_split(
                        loaded_exp.dataset, split="val"
                    )[0]
                    # Heterogeneous lengths (incl. zero-length + unaligned sizes)
                    # to exercise padding, descending shrinking, and mixed ITGPT.
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                    ]
                    dev = torch.device("cpu")

                    # 1. Greedy & stochastic batched free-run == single-chart AR.
                    for greedy in (True, False):
                        ref_seqs = [
                            evaluation.generate_chart_autoregressive(
                                trained,
                                ch,
                                loaded_exp,
                                device=dev,
                                greedy=greedy,
                                enforce_validity=True,
                                repetition_penalty_base=1.07,
                                seed=100 + idx,
                                precision="fp32",
                            )
                            for idx, ch in enumerate(mixed_charts)
                        ]
                        bat_seqs = evaluation.generate_charts_autoregressive_batched(
                            trained,
                            mixed_charts,
                            loaded_exp,
                            device=dev,
                            batch_size=3,
                            greedy=greedy,
                            enforce_validity=True,
                            repetition_penalty_base=1.07,
                            seed=100,
                            precision="fp32",
                        )
                        for r_seq, b_seq in zip(ref_seqs, bat_seqs, strict=True):
                            np.testing.assert_array_equal(b_seq, r_seq)

                    # 2. evaluate_freerun_charts batch_size=32 vs batch_size=1 parity.
                    fr_ref = evaluation.evaluate_freerun_charts(
                        trained,
                        mixed_charts,
                        loaded_exp,
                        device=dev,
                        batch_size=1,
                        greedy=True,
                        enforce_validity=True,
                        seed=77,
                        precision="auto",
                    )
                    fr_bat = evaluation.evaluate_freerun_charts(
                        trained,
                        mixed_charts,
                        loaded_exp,
                        device=dev,
                        batch_size=32,
                        greedy=True,
                        enforce_validity=True,
                        seed=77,
                        precision="auto",
                    )
                    self.assertEqual(fr_bat["hard_validity"], 1.0)
                    for key in fr_ref:
                        self.assertAlmostEqual(
                            fr_bat[key], fr_ref[key], places=6, msg=key
                        )

                    # 3. Batched K4-TTA & sliding-window ITGPT <= 1e-5 vs single-mode.
                    for blend_mode in ("probs", "logits"):
                        for keep0 in (False, True):
                            bat_k4 = evaluation.predict_chart_logits_k4_tta(
                                trained,
                                val_ch,
                                loaded_exp,
                                device=dev,
                                blend_mode=blend_mode,
                                keep_step0=keep0,
                                ddcl_batch_size=16,
                                itgpt_window_batch_size=2,
                                precision="fp32",
                            )
                            per_mode = [
                                hold_state.mirror_class_distribution(
                                    evaluation.predict_chart_logits(
                                        trained,
                                        val_ch,
                                        loaded_exp,
                                        device=dev,
                                        mirror_mode=m,
                                        ddcl_batch_size=16,
                                        itgpt_window_batch_size=1,
                                        precision="fp32",
                                    ),
                                    m,
                                )
                                for m in constants.MIRROR_MODES
                            ]
                            ref_k4 = evaluation.blend_selection_logits(
                                per_mode,
                                evaluation.normalize_ensemble_weights(4, None),
                                mode=blend_mode,
                            )
                            if keep0:
                                ref_k4[0] = per_mode[0][0]
                            np.testing.assert_allclose(
                                bat_k4, ref_k4, atol=1e-5, rtol=1e-5
                            )

                    # 4. CLI smoke check with --diagnose_freerun --freerun_batch_size.
                    if name == "ddc_batched":
                        out_json = root / "cli_eval.json"
                        rc = selection_eval.main(
                            [
                                "--checkpoint",
                                str(root / name / "best.pt"),
                                "--split",
                                "val",
                                "--device",
                                "cpu",
                                "--precision",
                                "auto",
                                "--freerun_batch_size",
                                "4",
                                "--diagnose_freerun",
                                "--freerun_greedy",
                                "--output_json",
                                str(out_json),
                            ]
                        )
                        self.assertEqual(rc, 0)
                        rep = json.loads(out_json.read_text(encoding="utf-8"))
                        self.assertEqual(
                            rep["freerun_constrained"]["hard_validity"], 1.0
                        )


if __name__ == "__main__":
    unittest.main()
