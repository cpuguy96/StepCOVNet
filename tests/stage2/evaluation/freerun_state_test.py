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

    def test_freerun_state_audio_v3_hold_dur_and_precompute_branches(self) -> None:
        from unittest import mock

        from stepcovnet.stage2 import models, motif

        dev = torch.device("cpu")
        ds_full = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
            context_len=8,
            ddcl_audio_steps=2,
            use_panel_recency_input=True,
            use_foot_stance_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=2,
            use_motif_v3_prev_cont=True,
            use_motif_v3_rhythm_context=True,
        )
        mc_ddcl = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            lstm_units=8,
            lstm_layers=1,
            mert_dim=4,
            ddcl_mert_hidden_dim=8,
            use_ddcl_future_rhythm=True,
        )
        ch = _toy_chart(5)
        ch._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
        ch.s1_hold_start_probs = np.full((5,), 0.8, dtype=np.float32)
        ch_short = _toy_chart(3)
        ch_short._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
        m_idx = motif.CausalMotifIndex(
            match_idx=np.array([-1, -1, 0, 1, 2], dtype=np.int64),
            match_sim=np.array([0.0, 0.0, 0.9, 0.9, 0.9], dtype=np.float32),
            match_beat_lag=np.zeros((5,), dtype=np.float32),
            cand_idx=np.zeros((5, 2), dtype=np.int64),
            cand_sim=np.full((5, 2), 0.9, dtype=np.float32),
            cand_beat_lag=np.ones((5, 2), dtype=np.float32),
        )
        m_idx_short = motif.CausalMotifIndex(
            match_idx=np.array([-1, -1, 0], dtype=np.int64),
            match_sim=np.array([0.0, 0.0, 0.9], dtype=np.float32),
            match_beat_lag=np.zeros((3,), dtype=np.float32),
            cand_idx=np.zeros((3, 2), dtype=np.int64),
            cand_sim=np.full((3, 2), 0.9, dtype=np.float32),
            cand_beat_lag=np.ones((3, 2), dtype=np.float32),
        )
        with (
            mock.patch.object(
                datasets.SelectionChart,
                "get_ddcl_mert_pooled",
                side_effect=lambda self, **_kw: np.zeros(
                    (self.n_steps, 3, 4), dtype=np.float32
                ),
                autospec=True,
            ),
            mock.patch.object(
                datasets.SelectionChart,
                "get_motif_index",
                side_effect=lambda self, **_kw: (
                    m_idx if self.n_steps == 5 else m_idx_short
                ),
                autospec=True,
            ),
        ):
            st_long = freerun_state.prepare_freerun_chart_state(
                0,
                ch,
                ds_full,
                mc_ddcl,
                use_step_audio=True,
                use_ddc_step_mert=False,
                include_motif_v3=True,
                motif_v3_k=2,
                cand_slots=config.effective_motif_v3_num_candidates(ds_full, mc_ddcl),
                cand_dim=config.effective_motif_v3_cand_dim(ds_full, mc_ddcl),
                seed=1,
                crossover_deadband=0.5,
                s1_hold_rate_control=0.5,
                s1_hold_rc_gate=0.1,
            )
            st_short = freerun_state.prepare_freerun_chart_state(
                1,
                ch_short,
                ds_full,
                mc_ddcl,
                use_step_audio=True,
                use_ddc_step_mert=False,
                include_motif_v3=True,
                motif_v3_k=2,
                cand_slots=config.effective_motif_v3_num_candidates(ds_full, mc_ddcl),
                cand_dim=config.effective_motif_v3_cand_dim(ds_full, mc_ddcl),
                seed=1,
            )
        st_short.step_audio_full = np.zeros((3, 3, 4), dtype=np.float32)

        # Raw window audio path (use_step_audio=True, non-pooled)
        mc_it_raw = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            mert_dim=4,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            biaudio_dim=16,
        )
        ds_raw = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
            context_len=8,
            use_motif_input=True,
            motif_version=2,
        )
        with (
            mock.patch.object(
                freerun_state.eval_common,
                "should_pool_seq_mert",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                datasets.SelectionChart,
                "get_motif_index",
                return_value=m_idx,
                autospec=True,
            ),
        ):
            st_raw = freerun_state.prepare_freerun_chart_state(
                0,
                ch,
                ds_raw,
                mc_it_raw,
                use_step_audio=True,
                use_ddc_step_mert=False,
                include_motif_v3=False,
                motif_v3_k=1,
                cand_slots=1,
                cand_dim=1,
                seed=1,
            )
        self.assertIsNotNone(st_raw.step_audio_full)
        freerun_state.step_freerun_aux_and_cands(
            st_raw, 0, ds_raw, include_motif_v3=False
        )

        # step_freerun_aux_and_cands with all slices + motif_v3
        freerun_state.step_freerun_aux_and_cands(
            st_long, 0, ds_full, include_motif_v3=True
        )
        # Hold start (code=128 -> digit 2 on panel 0) with/without hold_dur_probs, then release (192 -> digit 3)
        hd_row = np.full((8,), 1.0 / 8.0, dtype=np.float32)
        freerun_state.advance_freerun_state(st_long, 128, 0, hold_dur_probs_row=hd_row)
        self.assertTrue(bool(st_long.active_hold_dur_valid[0]))
        prev_hist = np.zeros((1, 6), dtype=np.int64)
        prev_tok = np.zeros((1,), dtype=np.int64)
        freerun_state.commit_freerun_step_choices(
            [st_long],
            np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
            1,
            1,
            greedy=False,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_dur_decode_weight=0.5,
            hold_dur_probs_np=hd_row[None, :],
            prev_hist=prev_hist,
            prev_tokens=prev_tok,
        )
        freerun_state.advance_freerun_state(st_long, 192, 2, hold_dur_probs_row=None)
        freerun_state.advance_freerun_state(st_long, 128, 3, hold_dur_probs_row=None)
        self.assertFalse(bool(st_long.active_hold_dur_valid[0]))
        # Cover hold_sl branch (line 180) and precompute_ddcl_chunked_audio audio-only/no-rhythm/no-audio edges
        ds_hold = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            use_hold_state_input=True,
        )
        st_hold = freerun_state.prepare_freerun_chart_state(
            0,
            ch,
            ds_hold,
            mc_ddcl,
            use_step_audio=False,
            use_ddc_step_mert=False,
            include_motif_v3=False,
            motif_v3_k=1,
            cand_slots=1,
            cand_dim=1,
            seed=1,
        )
        freerun_state.step_freerun_aux_and_cands(
            st_hold, 0, ds_hold, include_motif_v3=False
        )

        # precompute_ddcl_chunked_audio: MERT preproject + shared_aud_cache hit + k_steps=1 + generic branch
        exp_mert = config.SelectionExperimentConfig(
            dataset=ds_full, model=mc_ddcl, run=config.SelectionRunConfig()
        )
        m_ddcl = models.build_selection_model(exp_mert).eval()
        shared: dict[object, object] = {}
        out1 = freerun_state.precompute_ddcl_chunked_audio(
            m_ddcl,
            [st_long, st_short],
            device=dev,
            amp_dtype=None,
            has_audio=True,
            use_future_rhythm=True,
            k_steps=2,
            tail_shape=(3, 4),
            aud_dtype=np.float32,
            chunk_steps=2,
            shared_aud_cache=shared,
        )
        self.assertIn("rhythm_feat", out1)
        out2 = freerun_state.precompute_ddcl_chunked_audio(
            m_ddcl,
            [st_long, st_short],
            device=dev,
            amp_dtype=None,
            has_audio=True,
            use_future_rhythm=True,
            k_steps=2,
            tail_shape=(3, 4),
            aud_dtype=np.float32,
            chunk_steps=2,
            shared_aud_cache=shared,
        )
        self.assertIn("rhythm_feat", out2)

        # Generic (non-preproject) branch + k_steps=1 + no-audio + no-rhythm + equal-len
        class _GenericDdcl(torch.nn.Module):
            def precompute_freerun_audio_features(
                self, **_kw: object
            ) -> dict[str, torch.Tensor]:
                seq = _kw.get("past_audio_seq")
                if isinstance(seq, torch.Tensor):
                    return {"f": torch.zeros((seq.shape[0], seq.shape[1], 2))}
                fr = _kw.get("future_rhythm_seq")
                assert isinstance(fr, torch.Tensor)
                return {"r": torch.zeros((fr.shape[0], fr.shape[1], 2))}

        out_gen = freerun_state.precompute_ddcl_chunked_audio(
            _GenericDdcl(),
            [st_long, st_short],
            device=dev,
            amp_dtype=None,
            has_audio=True,
            use_future_rhythm=True,
            k_steps=1,
            tail_shape=(3, 4),
            aud_dtype=np.float32,
            chunk_steps=2,
        )
        self.assertEqual(out_gen["f"].shape, (2, 5, 2))
        out_gen_noaud = freerun_state.precompute_ddcl_chunked_audio(
            _GenericDdcl(),
            [st_long, st_long],
            device=dev,
            amp_dtype=None,
            has_audio=False,
            use_future_rhythm=True,
            k_steps=1,
            tail_shape=(3, 4),
            aud_dtype=np.float32,
            chunk_steps=2,
        )
        self.assertEqual(out_gen_noaud["r"].shape, (2, 5, 2))
        out_gen_norhy = freerun_state.precompute_ddcl_chunked_audio(
            _GenericDdcl(),
            [st_long, st_long],
            device=dev,
            amp_dtype=None,
            has_audio=True,
            use_future_rhythm=False,
            k_steps=1,
            tail_shape=(3, 4),
            aud_dtype=np.float32,
            chunk_steps=2,
        )
        self.assertEqual(out_gen_norhy["f"].shape, (2, 5, 2))
        out_pre_norhy = freerun_state.precompute_ddcl_chunked_audio(
            m_ddcl,
            [st_long, st_long],
            device=dev,
            amp_dtype=None,
            has_audio=True,
            use_future_rhythm=False,
            k_steps=2,
            tail_shape=(3, 4),
            aud_dtype=np.float32,
            chunk_steps=2,
        )
        self.assertIn("past_feat", out_pre_norhy)

        # resolve_ddcl_audio_chunk_steps with simulated CUDA <=10.5 GiB, >10.5 GiB, and exception
        import types

        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=types.SimpleNamespace(total_memory=24 * 1024**3),
                autospec=True,
            ),
        ):
            self.assertGreaterEqual(
                freerun_state.resolve_ddcl_audio_chunk_steps(
                    2, 2, (3, 4), device=torch.device("cuda"), amp_dtype=torch.float16
                ),
                8,
            )

        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=types.SimpleNamespace(total_memory=8 * 1024**3),
                autospec=True,
            ),
        ):
            self.assertGreaterEqual(
                freerun_state.resolve_ddcl_audio_chunk_steps(
                    2, 2, (3, 4), device=torch.device("cuda"), amp_dtype=torch.float16
                ),
                8,
            )
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=RuntimeError("boom"),
                autospec=True,
            ),
        ):
            self.assertGreaterEqual(
                freerun_state.resolve_ddcl_audio_chunk_steps(
                    2, 2, (3, 4), device=torch.device("cuda")
                ),
                8,
            )

        # precompute_seq_audio_and_biaudio chunked audio + chunked biaudio + shared_aud_cache + pre_aux_pad_t
        class _SeqStub(torch.nn.Module):
            def encode_audio_context(
                self, aud: torch.Tensor, _aux: torch.Tensor, valid_mask: object = None
            ) -> tuple[torch.Tensor, None]:
                return torch.zeros((aud.shape[0], aud.shape[1], 4)), None

            def encode_biaudio_context(
                self,
                aux: torch.Tensor,
                audio_ctx: object = None,
                valid_mask: object = None,
            ) -> torch.Tensor:
                return torch.zeros((aux.shape[0], aux.shape[1], 4))

        seq_shared: dict[object, object] = {}
        st_raw_s = freerun_state.FreeRunChartState(
            **{
                **st_raw.__dict__,
                "n_steps": 3,
                "step_audio_full": np.zeros((3, 3, 4), dtype=np.float32),
                "aux_base": st_raw.aux_base[:3],
            }
        )
        ac1, bc1, aux_p, vm_p = freerun_state.precompute_seq_audio_and_biaudio(
            _SeqStub(),
            [st_raw, st_raw_s],
            ds_raw,
            mc_it_raw,
            device=dev,
            amp_dtype=None,
            use_step_audio=True,
            chunk_steps=2,
            shared_aud_cache=seq_shared,
            biaudio_chunk_size=1,
        )
        assert ac1 is not None and bc1 is not None and vm_p is not None
        ac2, bc2, _, _ = freerun_state.precompute_seq_audio_and_biaudio(
            _SeqStub(),
            [st_raw, st_raw_s],
            ds_raw,
            mc_it_raw,
            device=dev,
            amp_dtype=None,
            use_step_audio=True,
            chunk_steps=2,
            pre_aux_pad_t=aux_p,
            pre_valid_pad_t=vm_p,
            shared_aud_cache=seq_shared,
            biaudio_chunk_size=1,
        )
        assert ac2 is not None and bc2 is not None


if __name__ == "__main__":
    unittest.main()
