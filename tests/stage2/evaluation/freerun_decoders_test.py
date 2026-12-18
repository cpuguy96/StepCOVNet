from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import freerun_decoders, freerun_state


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_dec",
        difficulty="Hard",
        meter=8,
        bpm=130.0,
        density=3.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class FreerunDecodersTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in freerun_decoders.__all__))
        for sym in freerun_decoders.__all__:
            self.assertTrue(hasattr(freerun_decoders, sym), sym)

    def test_ddc_ddcl_and_itgpt_batch_decoders(self) -> None:
        dev = torch.device("cpu")
        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        )
        specs = [
            (
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=8,
                    lstm_layers=1,
                ),
                freerun_decoders.decode_freerun_ddc_batch,
                {"use_ddc_step_mert": False},
            ),
            (
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=8,
                    lstm_layers=1,
                    convlstm_filters=(4, 4),
                ),
                freerun_decoders.decode_freerun_ddcl_batch,
                {},
            ),
            (
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                ),
                freerun_decoders.decode_freerun_itgpt_batch,
                {"use_step_audio": False},
            ),
        ]
        for mc, fn, extra in specs:
            exp = config.SelectionExperimentConfig(
                dataset=ds, model=mc, run=config.SelectionRunConfig()
            )
            mdl = models.build_selection_model(exp).eval()
            ch = _toy_chart(4)
            st = freerun_state.prepare_freerun_chart_state(
                0,
                ch,
                ds,
                mc,
                use_step_audio=False,
                use_ddc_step_mert=False,
                include_motif_v3=False,
                motif_v3_k=1,
                cand_slots=1,
                cand_dim=1,
                seed=7,
                exact_seed=None,
                note_kind_rate_control=False,
            )
            fn(
                mdl,
                [st],
                ds,
                mc,
                device=dev,
                amp_dtype=None,
                include_motif_v3=False,
                greedy=True,
                temperature=1.0,
                top_p=0.9,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                hold_chain_penalty=0.0,
                crossover_penalty=0.0,
                doublestep_penalty=0.0,
                freerun_cache_mode="auto",
                **extra,
            )
            self.assertEqual(len(st.generated), 4)

    def test_cached_ddcl_and_itgpt_forward_s1_jump_prior_parity(self) -> None:
        dev = torch.device("cpu")
        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        )
        specs = [
            (
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=8,
                    lstm_layers=1,
                    convlstm_filters=(4, 4),
                ),
                freerun_decoders.decode_freerun_ddcl_batch,
            ),
            (
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                ),
                freerun_decoders.decode_freerun_itgpt_batch,
            ),
        ]
        for mc, fn in specs:
            torch.manual_seed(11)
            exp = config.SelectionExperimentConfig(
                dataset=ds, model=mc, run=config.SelectionRunConfig()
            )
            mdl = models.build_selection_model(exp).eval()
            results: dict[str, list[int]] = {}
            for alpha in (0.0, 25.0):
                ch = _toy_chart(4)
                ch.s1_jump_probs = np.ones((4,), dtype=np.float32)
                st = freerun_state.prepare_freerun_chart_state(
                    0,
                    ch,
                    ds,
                    mc,
                    use_step_audio=False,
                    use_ddc_step_mert=False,
                    include_motif_v3=False,
                    motif_v3_k=1,
                    cand_slots=1,
                    cand_dim=1,
                    seed=7,
                )
                extra = (
                    {"use_step_audio": False}
                    if mc.model_type == constants.MODEL_TYPE_ITGPT
                    else {}
                )
                fn(
                    mdl,
                    [st],
                    ds,
                    mc,
                    device=dev,
                    amp_dtype=None,
                    include_motif_v3=False,
                    greedy=True,
                    temperature=1.0,
                    top_p=0.9,
                    kind_preserving_top_p=True,
                    hold_start_bias=0.0,
                    enforce_validity=False,
                    repetition_penalty_base=1.0,
                    hold_chain_penalty=0.0,
                    crossover_penalty=0.0,
                    doublestep_penalty=0.0,
                    s1_jump_prior_alpha=alpha,
                    s1_jump_prior_center=0.0,
                    freerun_cache_mode="auto",
                    **extra,
                )
                results[f"auto_{alpha}"] = list(st.generated)
            self.assertNotEqual(
                results["auto_25.0"],
                results["auto_0.0"],
                f"Cached decoder ignored s1_jump_prior for {mc.model_type}",
            )
            self.assertTrue(
                all(constants.IS_JUMP_CLASS[c] for c in results["auto_25.0"]),
                f"Expected jump classes under strong s1_jump_prior_alpha, got {results['auto_25.0']}",
            )
            if mc.model_type == constants.MODEL_TYPE_ITGPT:
                ch_off = _toy_chart(4)
                ch_off.s1_jump_probs = np.ones((4,), dtype=np.float32)
                st_off = freerun_state.prepare_freerun_chart_state(
                    0,
                    ch_off,
                    ds,
                    mc,
                    use_step_audio=False,
                    use_ddc_step_mert=False,
                    include_motif_v3=False,
                    motif_v3_k=1,
                    cand_slots=1,
                    cand_dim=1,
                    seed=7,
                )
                fn(
                    mdl,
                    [st_off],
                    ds,
                    mc,
                    device=dev,
                    amp_dtype=None,
                    include_motif_v3=False,
                    greedy=True,
                    temperature=1.0,
                    top_p=0.9,
                    kind_preserving_top_p=True,
                    hold_start_bias=0.0,
                    enforce_validity=False,
                    repetition_penalty_base=1.0,
                    hold_chain_penalty=0.0,
                    crossover_penalty=0.0,
                    doublestep_penalty=0.0,
                    s1_jump_prior_alpha=25.0,
                    s1_jump_prior_center=0.0,
                    freerun_cache_mode="off",
                    use_step_audio=False,
                )
                self.assertEqual(results["auto_25.0"], list(st_off.generated))


if __name__ == "__main__":
    unittest.main()
