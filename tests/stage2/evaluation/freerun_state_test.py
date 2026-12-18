from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets
from stepcovnet.stage2.evaluation import freerun_state


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_fr_state",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class FreerunStateTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in freerun_state.__all__))
        for sym in freerun_state.__all__:
            self.assertTrue(hasattr(freerun_state, sym), sym)

    def test_prepare_step_and_commit_state(self) -> None:
        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        )
        ch = _toy_chart(5)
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
            seed=42,
            exact_seed=None,
            note_kind_rate_control=True,
        )
        self.assertEqual(st.n_steps, 5)
        st.cand_feats_hist = np.zeros((5, 2, 3), dtype=np.float32)
        st.cand_targets_hist = np.zeros((5, 2, 4), dtype=np.int64)
        st.cand_valid_hist = np.ones((5, 2), dtype=bool)
        cand_kw = freerun_state.freerun_motif_cand_kwargs(
            [st], 1, 0, device=torch.device("cpu"), keep_time_dim=True
        )
        self.assertIn("motif_cand_feats", cand_kw)

        freerun_state.step_freerun_aux_and_cands(st, 0, ds, include_motif_v3=False)
        logits_np = np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32)
        logits_np[0, 1] = 3.0
        freerun_state.commit_freerun_step_choices(
            [st],
            logits_np,
            1,
            0,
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
            prev_hist=None,
            prev_tokens=None,
        )
        self.assertEqual(len(st.generated), 1)
        freerun_state.advance_freerun_state(st, 4, 1)
        self.assertEqual(st.last_active_beat.shape, (4,))

    def test_commit_freerun_step_choices_applies_motif_prior(self) -> None:
        from stepcovnet.stage2 import motif  # noqa: PLC0415

        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        )
        ch = _toy_chart(4)
        ch.motif_prior_alpha = 6.0
        ch.motif_prior_min_sim = 0.78
        m_idx = motif.CausalMotifIndex(
            match_idx=np.array([-1, -1, 0, 1], dtype=np.int64),
            match_sim=np.array([0.0, 0.0, 0.99, 0.99], dtype=np.float32),
            match_beat_lag=np.zeros((4,), dtype=np.float32),
            cand_idx=np.array([[-1], [-1], [0], [1]], dtype=np.int64),
            cand_sim=np.array([[0.0], [0.0], [0.99], [0.99]], dtype=np.float32),
            cand_beat_lag=np.zeros((4, 1), dtype=np.float32),
        )
        ch._motif_index_cache = (
            (4.0, 0.78, 4, None, motif.DEFAULT_MOTIF_FALLBACK_MIN_SIM),
            m_idx,
        )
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
            seed=42,
        )
        # Generated [64 (1000), 16 (0100)]: at t=2, j=0 (code 64) matches at sim=0.99;
        # raw logits slightly prefer code 4 (0010) over 64 (1000) unless motif bonus applies.
        freerun_state.advance_freerun_state(st, 64, 0)
        freerun_state.advance_freerun_state(st, 16, 1)
        logits_np = np.full((1, constants.N_ARROW_CLASSES), -5.0, dtype=np.float32)
        logits_np[0, 64] = 2.0
        logits_np[0, 4] = 2.5
        freerun_state.commit_freerun_step_choices(
            [st],
            logits_np,
            1,
            2,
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
        )
        self.assertEqual(st.generated[2], 64)


if __name__ == "__main__":
    unittest.main()
