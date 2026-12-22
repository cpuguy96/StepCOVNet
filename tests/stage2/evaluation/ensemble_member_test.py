from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, hold_state, models
from stepcovnet.stage2.evaluation import ensemble_member


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_mem",
        difficulty="Hard",
        meter=8,
        bpm=132.0,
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


class EnsembleMemberTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ensemble_member.__all__))
        for sym in ensemble_member.__all__:
            self.assertTrue(hasattr(ensemble_member, sym), sym)

    def test_init_and_step_member_logits(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        ch = _toy_chart(4)
        dev = torch.device("cpu")

        proxy = ensemble_member.make_single_freerun_proxy(
            ch, np.zeros((4, 2), dtype=np.float32), None, ddcl_future_rhythm=None
        )
        self.assertEqual(proxy.n_steps, 4)

        state = ensemble_member.init_ensemble_member_state(mdl, exp, ch, device=dev)
        self.assertIsNone(
            ensemble_member.precompute_biaudio_context(
                mdl,
                exp.model,
                exp.dataset,
                state.aux_base,
                None,
                step_audio=None,
                n_steps=4,
                device=dev,
            )
        )
        logits = ensemble_member.step_ensemble_member_logits(
            state,
            0,
            generated=[],
            holding=np.zeros(4, dtype=bool),
            last_active_beat=np.zeros(4, dtype=np.float64),
            has_active=np.zeros(4, dtype=bool),
            device=dev,
            foot_state=hold_state.FootStanceState(),
        )
        self.assertEqual(logits.shape, (constants.N_ARROW_CLASSES,))

    def test_member_ddc_ddcl_itgpt_k4_audio_biaudio_cache_and_v3(self) -> None:
        from unittest import mock

        from stepcovnet.stage2 import motif

        dev = torch.device("cpu")
        ch = _toy_chart(4)
        ch._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
        ch_empty = _toy_chart(0)
        ds_av3 = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
            context_len=3,
            ddcl_audio_steps=2,
            use_panel_recency_input=True,
            use_foot_stance_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=2,
        )
        m_idx = motif.CausalMotifIndex(
            match_idx=np.full((4,), -1, dtype=np.int64),
            match_sim=np.zeros((4,), dtype=np.float32),
            match_beat_lag=np.zeros((4,), dtype=np.float32),
            cand_idx=np.full((4, 2), -1, dtype=np.int64),
            cand_sim=np.zeros((4, 2), dtype=np.float32),
            cand_beat_lag=np.zeros((4, 2), dtype=np.float32),
        )
        zeros_h = np.zeros(4, dtype=np.float32)
        zeros_lb = np.zeros(4, dtype=np.float64)
        zeros_ha = np.zeros(4, dtype=bool)
        fs = hold_state.FootStanceState()

        with (
            mock.patch.object(
                datasets.SelectionChart,
                "get_ddcl_mert_pooled",
                return_value=np.zeros((4, 3, 4), dtype=np.float32),
                autospec=True,
            ),
            mock.patch.object(
                datasets.SelectionChart,
                "get_motif_index",
                return_value=m_idx,
                autospec=True,
            ),
        ):
            # DDC with step_mert + biaudio + motif_v3 (auto and off)
            mc_ddc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
                mert_dim=4,
                use_ddc_step_mert=True,
                ddc_step_mert_dim=4,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                biaudio_dim=16,
                use_motif_v3_attention=True,
            )
            exp_ddc = config.SelectionExperimentConfig(
                dataset=ds_av3, model=mc_ddc, run=config.SelectionRunConfig()
            )
            m_ddc = models.build_selection_model(exp_ddc).eval()
            self.assertIsNone(
                ensemble_member.precompute_biaudio_context(
                    m_ddc,
                    mc_ddc,
                    ds_av3,
                    np.zeros((0, ds_av3.aux_dim), dtype=np.float32),
                    None,
                    n_steps=0,
                    device=dev,
                )
            )
            self.assertIsNotNone(
                ensemble_member.precompute_biaudio_context(
                    m_ddc,
                    mc_ddc,
                    ds_av3,
                    np.zeros((4, ds_av3.aux_dim), dtype=np.float32),
                    None,
                    step_audio=torch.zeros((1, 4, 3, 4), dtype=torch.float32),
                    n_steps=4,
                    device=dev,
                )
            )
            for mode in ("auto", "off"):
                st_d = ensemble_member.init_ensemble_member_state(
                    m_ddc, exp_ddc, ch, device=dev, freerun_cache_mode=mode
                )
                lg = ensemble_member.step_ensemble_member_logits(
                    st_d,
                    0,
                    generated=[],
                    holding=zeros_h,
                    last_active_beat=zeros_lb,
                    has_active=zeros_ha,
                    device=dev,
                    foot_state=fs,
                )
                self.assertEqual(lg.shape, (constants.N_ARROW_CLASSES,))

            # DDCL with future_rhythm + biaudio + motif_v3 (auto cached & off uncached)
            mc_ddcl = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
                mert_dim=4,
                ddcl_mert_hidden_dim=8,
                use_ddcl_future_rhythm=True,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                biaudio_dim=16,
                use_motif_v3_attention=True,
            )
            exp_ddcl = config.SelectionExperimentConfig(
                dataset=ds_av3, model=mc_ddcl, run=config.SelectionRunConfig()
            )
            m_ddcl = models.build_selection_model(exp_ddcl).eval()
            self.assertIsNone(
                ensemble_member.precompute_biaudio_context(
                    m_ddcl,
                    mc_ddcl,
                    ds_av3,
                    np.zeros((4, ds_av3.aux_dim), dtype=np.float32),
                    None,
                    n_steps=4,
                    device=dev,
                )
            )
            for mode in ("auto", "off"):
                st_dl = ensemble_member.init_ensemble_member_state(
                    m_ddcl, exp_ddcl, ch, device=dev, freerun_cache_mode=mode
                )
                lg = ensemble_member.step_ensemble_member_logits(
                    st_dl,
                    0,
                    generated=[],
                    holding=zeros_h,
                    last_active_beat=zeros_lb,
                    has_active=zeros_ha,
                    device=dev,
                    foot_state=fs,
                )
                self.assertEqual(lg.shape, (constants.N_ARROW_CLASSES,))

            # ITGPT auto (cached) & off (uncached, both short with pre_audio_ctx and long without)
            mc_it = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                mert_dim=4,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                biaudio_dim=16,
                use_motif_v3_attention=True,
            )
            exp_it = config.SelectionExperimentConfig(
                dataset=ds_av3, model=mc_it, run=config.SelectionRunConfig()
            )
            m_it = models.build_selection_model(exp_it).eval()
            # Long chart (> ctx=3) hits precompute_biaudio_context return None and uncached step_audio
            self.assertIsNone(
                ensemble_member.precompute_biaudio_context(
                    m_it,
                    mc_it,
                    ds_av3,
                    np.zeros((4, ds_av3.aux_dim), dtype=np.float32),
                    None,
                    n_steps=4,
                    device=dev,
                )
            )
            for mode in ("auto", "off"):
                st_i = ensemble_member.init_ensemble_member_state(
                    m_it, exp_it, ch, device=dev, freerun_cache_mode=mode
                )
                lg = ensemble_member.step_ensemble_member_logits(
                    st_i,
                    0,
                    generated=[],
                    holding=zeros_h,
                    last_active_beat=zeros_lb,
                    has_active=zeros_ha,
                    device=dev,
                    foot_state=fs,
                )
                self.assertEqual(lg.shape, (constants.N_ARROW_CLASSES,))

            # Short ITGPT off (n=2 <= ctx=3 -> pre_audio_ctx + pre_biaudio_ctx)
            ds_short = config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=1,
                context_len=6,
                use_panel_recency_input=True,
                use_foot_stance_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=2,
            )
            exp_it_s = config.SelectionExperimentConfig(
                dataset=ds_short, model=mc_it, run=config.SelectionRunConfig()
            )
            with mock.patch.object(
                ensemble_member.eval_common,
                "should_pool_seq_mert",
                return_value=False,
                autospec=True,
            ):
                st_is = ensemble_member.init_ensemble_member_state(
                    m_it, exp_it_s, ch, device=dev, freerun_cache_mode="off"
                )
            lg_is = ensemble_member.step_ensemble_member_logits(
                st_is,
                0,
                generated=[],
                holding=zeros_h,
                last_active_beat=zeros_lb,
                has_active=zeros_ha,
                device=dev,
                foot_state=fs,
            )
            self.assertEqual(lg_is.shape, (constants.N_ARROW_CLASSES,))

            # Empty chart init
            ch_empty._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
            st_emp = ensemble_member.init_ensemble_member_state(
                m_it, exp_it_s, ch_empty, device=dev
            )
            self.assertEqual(st_emp.chart.n_steps, 0)

            # K4-ITGPT auto (non-ItgptSelectionModel init_freerun_cache branch)
            mc_k4 = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=0,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
            )
            ds_none = config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            )
            exp_k4 = config.SelectionExperimentConfig(
                dataset=ds_none, model=mc_k4, run=config.SelectionRunConfig()
            )
            m_k4 = models.build_selection_model(exp_k4).eval()
            st_k4 = ensemble_member.init_ensemble_member_state(
                m_k4, exp_k4, ch, device=dev, freerun_cache_mode="auto"
            )
            lg_k4 = ensemble_member.step_ensemble_member_logits(
                st_k4,
                0,
                generated=[],
                holding=zeros_h,
                last_active_beat=zeros_lb,
                has_active=zeros_ha,
                device=dev,
                foot_state=fs,
            )
            self.assertEqual(lg_k4.shape, (constants.N_ARROW_CLASSES,))
            # DDCL without future rhythm / without biaudio / with precomputed audio in uncached step (566, 570->594, 594->603, 603->618)
            mc_ddcl_plain = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
                mert_dim=4,
                ddcl_mert_hidden_dim=8,
                use_ddcl_future_rhythm=False,
                use_biaudio_encoder=False,
            )
            exp_ddcl_p = config.SelectionExperimentConfig(
                dataset=ds_none, model=mc_ddcl_plain, run=config.SelectionRunConfig()
            )
            m_ddcl_p = models.build_selection_model(exp_ddcl_p).eval()
            for mode_p in ("auto", "off"):
                st_dp = ensemble_member.init_ensemble_member_state(
                    m_ddcl_p, exp_ddcl_p, ch, device=dev, freerun_cache_mode=mode_p
                )
                lg_dp = ensemble_member.step_ensemble_member_logits(
                    st_dp,
                    0,
                    generated=[],
                    holding=zeros_h,
                    last_active_beat=zeros_lb,
                    has_active=zeros_ha,
                    device=dev,
                    foot_state=fs,
                )
                self.assertEqual(lg_dp.shape, (constants.N_ARROW_CLASSES,))
            # Uncached DDCL step with ddcl_pre_audio_feats from auto init (line 566)
            st_dl_pre = ensemble_member.init_ensemble_member_state(
                m_ddcl, exp_ddcl, ch, device=dev, freerun_cache_mode="auto"
            )
            st_dl_pre.use_freerun_cache = False
            st_dl_pre.freerun_cache = None
            lg_pre = ensemble_member.step_ensemble_member_logits(
                st_dl_pre,
                0,
                generated=[],
                holding=zeros_h,
                last_active_beat=zeros_lb,
                has_active=zeros_ha,
                device=dev,
                foot_state=fs,
            )
            self.assertEqual(lg_pre.shape, (constants.N_ARROW_CLASSES,))
            # ITGPT uncached step without motif_v3 (634->649) and cache_mode="off" on K4 (300->360)
            st_k4_off = ensemble_member.init_ensemble_member_state(
                m_k4, exp_k4, ch, device=dev, freerun_cache_mode="off"
            )
            lg_k4_off = ensemble_member.step_ensemble_member_logits(
                st_k4_off,
                0,
                generated=[],
                holding=zeros_h,
                last_active_beat=zeros_lb,
                has_active=zeros_ha,
                device=dev,
                foot_state=fs,
            )
            self.assertEqual(lg_k4_off.shape, (constants.N_ARROW_CLASSES,))
            # Non-DDC/DDCL/SEQ_ATTN model_type skips all cache init branches (300->360)
            import types

            exp_other = types.SimpleNamespace(
                dataset=ds_none,
                model=types.SimpleNamespace(model_type="unknown_type"),
                run=config.SelectionRunConfig(),
            )
            st_other = ensemble_member.init_ensemble_member_state(
                torch.nn.Identity(),
                exp_other,  # type: ignore[arg-type]
                ch,
                device=dev,
                freerun_cache_mode="off",
            )
            self.assertFalse(st_other.use_freerun_cache)


if __name__ == "__main__":
    unittest.main()
