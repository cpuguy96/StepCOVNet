from __future__ import annotations

import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, evaluation, models, trainers
from tests.stage2.selection_test import (
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


def _spy_itgpt_calls(
    mod: torch.nn.Module,
    recorded: list[tuple[tuple[int, ...], np.ndarray | None]],
) -> Any:
    """Wrap ``mod.forward`` to capture ``prev_tokens.shape`` and ``valid_mask``."""
    orig = mod.forward

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        prev_t = args[0]
        vm = kwargs.get("valid_mask")
        recorded.append(
            (
                tuple(int(d) for d in prev_t.shape),
                vm.detach().cpu().numpy().copy() if vm is not None else None,
            )
        )
        return orig(*args, **kwargs)

    return _wrapped


class TpuItgptStaticEvalBatchTest(unittest.TestCase):
    """Verify static ``(tpu_bs, ctx)`` TPU ITGPT eval shapes and <=1e-5 parity."""

    def test_tpu_itgpt_static_batch8_parity_and_call_counts(self) -> None:
        """Check static (8, ctx) forward shapes, valid_mask dummy rows, and <=1e-5 parity."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_prev_cont=True,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            mc_cfg = config.SelectionModelConfig(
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
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
            )
            out_dir = root / "itgpt_tpu"
            trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg,
                    model=mc_cfg,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=51,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            m_eval, exp_eval, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            m_eval.eval()
            val_ch = datasets.load_selection_split(exp_eval.dataset, split="val")[0]
            dev = torch.device("cpu")

            # 1) Single-chart predict_chart_logits & predict_chart_logits_k4_tta (n=24, ctx=16 -> 2 windows).
            ref_single = evaluation.predict_chart_logits(
                m_eval,
                val_ch,
                exp_eval,
                device=dev,
                precision="fp32",
                itgpt_window_batch_size=1,
            )
            for keep0 in (False, True):
                ref_k4 = evaluation.predict_chart_logits_k4_tta(
                    m_eval,
                    val_ch,
                    exp_eval,
                    device=dev,
                    keep_step0=keep0,
                    precision="fp32",
                    itgpt_window_batch_size=1,
                )
                tpu_calls_s: list[tuple[tuple[int, ...], np.ndarray | None]] = []
                tpu_calls_k4: list[tuple[tuple[int, ...], np.ndarray | None]] = []
                with mock.patch.object(
                    evaluation.runtime,
                    "is_tpu_device",
                    return_value=True,
                    autospec=True,
                ):
                    if not keep0:
                        with mock.patch.object(
                            m_eval,
                            "forward",
                            side_effect=_spy_itgpt_calls(m_eval, tpu_calls_s),
                            autospec=True,
                        ):
                            tpu_single = evaluation.predict_chart_logits(
                                m_eval,
                                val_ch,
                                exp_eval,
                                device=dev,
                                precision="fp32",
                                tpu_itgpt_window_batch_size=8,
                            )
                        self.assertEqual([s for s, _ in tpu_calls_s], [(8, 16)])
                        vm_s = tpu_calls_s[0][1]
                        assert vm_s is not None
                        self.assertTrue(bool(vm_s[:2].all()))
                        self.assertFalse(bool(vm_s[2:].any()))
                        np.testing.assert_allclose(
                            tpu_single, ref_single, atol=1e-5, rtol=1e-5
                        )

                    with mock.patch.object(
                        m_eval,
                        "forward",
                        side_effect=_spy_itgpt_calls(m_eval, tpu_calls_k4),
                        autospec=True,
                    ):
                        tpu_k4 = evaluation.predict_chart_logits_k4_tta(
                            m_eval,
                            val_ch,
                            exp_eval,
                            device=dev,
                            keep_step0=keep0,
                            precision="fp32",
                            tpu_itgpt_window_batch_size=8,
                        )
                # 4 modes * 2 windows = 8 -> exactly 1 static (8, 16) forward pass!
                self.assertEqual([s for s, _ in tpu_calls_k4], [(8, 16)])
                np.testing.assert_allclose(tpu_k4, ref_k4, atol=1e-5, rtol=1e-5)

            # 2) Multi-chart heterogeneous evaluate_selection_charts parity + static (8, 16).
            mixed_charts = [
                _slice_selection_chart(val_ch, 10),  # < ctx (1 window)
                _slice_selection_chart(val_ch, 24),  # > ctx (2 windows)
                _slice_selection_chart(val_ch, 0),  # empty
                _slice_selection_chart(val_ch, 16),  # == ctx (1 window)
                _slice_selection_chart(val_ch, 21),  # > ctx (2 windows)
            ]  # 6 windows/mode -> 6 (k4=False) or 24 (k4=True)
            for use_k4, keep0, blend_m, corr in (
                (False, False, "probs", constants.GROUNDING_NONE),
                (False, False, "probs", constants.GROUNDING_SHUFFLE),
                (True, False, "probs", constants.GROUNDING_NONE),
                (True, True, "logits", constants.GROUNDING_NONE),
            ):
                with self.subTest(k4_tta=use_k4, keep0=keep0, blend=blend_m, corr=corr):
                    rep_ref = evaluation.evaluate_selection_charts(
                        m_eval,
                        mixed_charts,
                        exp_eval,
                        device=dev,
                        audio_corruption=corr,
                        seed=88,
                        k4_tta=use_k4,
                        k4_tta_blend_mode=blend_m,
                        k4_tta_keep_step0=keep0,
                        precision="fp32",
                        eval_chart_batch_size=1,
                        tpu_itgpt_window_batch_size=1,
                    )
                    eval_calls: list[tuple[tuple[int, ...], np.ndarray | None]] = []
                    with (
                        mock.patch.object(
                            evaluation.runtime,
                            "is_tpu_device",
                            return_value=True,
                            autospec=True,
                        ),
                        mock.patch.object(
                            evaluation.runtime,
                            "compile_for_device",
                            side_effect=lambda mod, *_a, **_kw: mod,
                            autospec=True,
                        ),
                        mock.patch.object(
                            m_eval,
                            "forward",
                            side_effect=_spy_itgpt_calls(m_eval, eval_calls),
                            autospec=True,
                        ),
                    ):
                        rep_tpu = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            audio_corruption=corr,
                            seed=88,
                            k4_tta=use_k4,
                            k4_tta_blend_mode=blend_m,
                            k4_tta_keep_step0=keep0,
                            precision="fp32",
                            eval_chart_batch_size=16,
                            tpu_itgpt_window_batch_size=8,
                        )
                    expected_calls = 3 if use_k4 else 1
                    self.assertEqual(
                        [s for s, _ in eval_calls], [(8, 16)] * expected_calls
                    )
                    if not use_k4:
                        vm0 = eval_calls[0][1]
                        assert vm0 is not None
                        # Row 0 has len=10 (<16), rows 6-7 are dummy (all False).
                        self.assertTrue(bool(vm0[0, :10].all()))
                        self.assertFalse(bool(vm0[0, 10:].any()))
                        self.assertFalse(bool(vm0[6:].any()))
                    for sec in ("micro", "macro"):
                        for k, ref_v in rep_ref[sec].items():
                            if isinstance(ref_v, int):
                                self.assertEqual(rep_tpu[sec][k], ref_v)
                            else:
                                tol = (
                                    max(1e-5, 1e-5 * abs(ref_v)) if k == "ppl" else 1e-5
                                )
                                self.assertAlmostEqual(
                                    rep_tpu[sec][k], ref_v, delta=tol
                                )


if __name__ == "__main__":
    unittest.main()
