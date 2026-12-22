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

    def test_decoders_audio_v3_mixed_len_and_hold_dur_branches(self) -> None:
        from unittest import mock

        from stepcovnet.stage2 import motif

        dev = torch.device("cpu")
        ds_av3 = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=1,
            context_len=3,
            ddcl_audio_steps=2,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=2,
        )

        def _mk_states(
            mc: config.SelectionModelConfig, n_long: int = 5
        ) -> list[freerun_state.FreeRunChartState]:
            ch_l = _toy_chart(n_long)
            ch_s = _toy_chart(2)
            ch_l._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
            ch_s._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
            m_l = motif.CausalMotifIndex(
                match_idx=np.full((n_long,), -1, dtype=np.int64),
                match_sim=np.zeros((n_long,), dtype=np.float32),
                match_beat_lag=np.zeros((n_long,), dtype=np.float32),
                cand_idx=np.full((n_long, 2), -1, dtype=np.int64),
                cand_sim=np.zeros((n_long, 2), dtype=np.float32),
                cand_beat_lag=np.zeros((n_long, 2), dtype=np.float32),
            )
            m_s = motif.CausalMotifIndex(
                match_idx=np.full((2,), -1, dtype=np.int64),
                match_sim=np.zeros((2,), dtype=np.float32),
                match_beat_lag=np.zeros((2,), dtype=np.float32),
                cand_idx=np.full((2, 2), -1, dtype=np.int64),
                cand_sim=np.zeros((2, 2), dtype=np.float32),
                cand_beat_lag=np.zeros((2, 2), dtype=np.float32),
            )
            cdim = config.effective_motif_v3_cand_dim(ds_av3, mc)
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
                        m_l if self.n_steps == n_long else m_s
                    ),
                    autospec=True,
                ),
            ):
                s_l = freerun_state.prepare_freerun_chart_state(
                    0,
                    ch_l,
                    ds_av3,
                    mc,
                    use_step_audio=True,
                    use_ddc_step_mert=(mc.model_type == constants.MODEL_TYPE_DDC),
                    include_motif_v3=True,
                    motif_v3_k=2,
                    cand_slots=2,
                    cand_dim=cdim,
                    seed=1,
                )
                s_s = freerun_state.prepare_freerun_chart_state(
                    1,
                    ch_s,
                    ds_av3,
                    mc,
                    use_step_audio=True,
                    use_ddc_step_mert=(mc.model_type == constants.MODEL_TYPE_DDC),
                    include_motif_v3=True,
                    motif_v3_k=2,
                    cand_slots=2,
                    cand_dim=cdim,
                    seed=2,
                )
            return [s_l, s_s]

        # DDC with step_mert + biaudio + motif_v3 + mixed length + hold_dur_decode_weight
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
            use_hold_duration_head=True,
        )
        m_ddc = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_av3, model=mc_ddc, run=config.SelectionRunConfig()
            )
        ).eval()
        mb_ddc = _mk_states(mc_ddc, 4)
        freerun_decoders.decode_freerun_ddc_batch(
            m_ddc,
            mb_ddc,
            ds_av3,
            mc_ddc,
            device=dev,
            amp_dtype=None,
            use_ddc_step_mert=True,
            include_motif_v3=True,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_dur_decode_weight=0.5,
            freerun_cache_mode="auto",
        )
        self.assertEqual([len(s.generated) for s in mb_ddc], [4, 2])

        # DDC cache_mode="off" (no pre_step_mert, biaudio uses raw step_audio)
        mb_ddc_off = _mk_states(mc_ddc, 3)
        freerun_decoders.decode_freerun_ddc_batch(
            m_ddc,
            mb_ddc_off,
            ds_av3,
            mc_ddc,
            device=dev,
            amp_dtype=None,
            use_ddc_step_mert=True,
            include_motif_v3=True,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            freerun_cache_mode="off",
        )
        self.assertEqual([len(s.generated) for s in mb_ddc_off], [3, 2])
        # Direct _extract_hold_dur_probs_np (2D & 3D) + DDC mem_state shrink (123, 132)
        self.assertEqual(
            freerun_decoders._extract_hold_dur_probs_np(
                {"hold_dur_logits": torch.zeros((2, 1, 8))}, 0.5
            ).shape,  # type: ignore[union-attr]
            (2, 8),
        )
        self.assertEqual(
            freerun_decoders._extract_hold_dur_probs_np(
                {"hold_dur_logits": torch.zeros((2, 8))}, 0.5
            ).shape,  # type: ignore[union-attr]
            (2, 8),
        )

        class _MemDdc(torch.nn.Module):
            def forward(
                self,
                prev_t: torch.Tensor,
                _aux: torch.Tensor,
                hidden: object = None,
                **_kw: object,
            ) -> dict[str, object]:
                b = int(prev_t.shape[0])
                return {
                    "logits": torch.zeros((b, 1, constants.N_ARROW_CLASSES)),
                    "hidden": (torch.zeros((1, b, 4)), torch.zeros((1, b, 4))),
                    "memory_state": (torch.zeros((b, 2)),),
                }

        mb_mem = _mk_states(
            config.SelectionModelConfig(model_type=constants.MODEL_TYPE_DDC), 3
        )
        freerun_decoders.decode_freerun_ddc_batch(
            _MemDdc(),
            mb_mem,
            ds_av3,
            config.SelectionModelConfig(model_type=constants.MODEL_TYPE_DDC),
            device=dev,
            amp_dtype=None,
            use_ddc_step_mert=False,
            include_motif_v3=False,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            freerun_cache_mode="off",
        )
        self.assertEqual([len(s.generated) for s in mb_mem], [3, 2])

        # DDCL auto (mixed + biaudio + future_rhythm + motif_v3) & off (raw audio)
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
        m_ddcl = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_av3, model=mc_ddcl, run=config.SelectionRunConfig()
            )
        ).eval()
        mb_ddcl = _mk_states(mc_ddcl, 4)
        freerun_decoders.decode_freerun_ddcl_batch(
            m_ddcl,
            mb_ddcl,
            ds_av3,
            mc_ddcl,
            device=dev,
            amp_dtype=None,
            include_motif_v3=True,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            freerun_cache_mode="auto",
        )
        self.assertEqual([len(s.generated) for s in mb_ddcl], [4, 2])

        mb_ddcl_off = _mk_states(mc_ddcl, 3)
        freerun_decoders.decode_freerun_ddcl_batch(
            m_ddcl,
            mb_ddcl_off,
            ds_av3,
            mc_ddcl,
            device=dev,
            amp_dtype=None,
            include_motif_v3=True,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            freerun_cache_mode="off",
        )
        self.assertEqual([len(s.generated) for s in mb_ddcl_off], [3, 2])

        # ITGPT auto (mixed + audio + motif_v3), off short (precompute audio), off long (windowed audio)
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
        m_it = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_av3, model=mc_it, run=config.SelectionRunConfig()
            )
        ).eval()
        for mode, n_l in (("auto", 4), ("off", 3), ("off", 4)):
            mb_it = _mk_states(mc_it, n_l)
            freerun_decoders.decode_freerun_itgpt_batch(
                m_it,
                mb_it,
                ds_av3,
                mc_it,
                device=dev,
                amp_dtype=None,
                use_step_audio=True,
                include_motif_v3=True,
                greedy=True,
                temperature=1.0,
                top_p=0.9,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                freerun_cache_mode=mode,
            )
            self.assertEqual([len(s.generated) for s in mb_it], [n_l, 2])
        # Equal-length DDCL (auto, valid_t=None) & ITGPT (auto, valid_pad_t=None)
        # + DDCL cache_mode="off" with no audio and no future_rhythm
        mb_ddcl_eq = _mk_states(mc_ddcl, 2)
        freerun_decoders.decode_freerun_ddcl_batch(
            m_ddcl,
            mb_ddcl_eq,
            ds_av3,
            mc_ddcl,
            device=dev,
            amp_dtype=None,
            include_motif_v3=True,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            freerun_cache_mode="auto",
        )
        self.assertEqual([len(s.generated) for s in mb_ddcl_eq], [2, 2])
        mb_it_eq = _mk_states(mc_it, 2)
        freerun_decoders.decode_freerun_itgpt_batch(
            m_it,
            mb_it_eq,
            ds_av3,
            mc_it,
            device=dev,
            amp_dtype=None,
            use_step_audio=True,
            include_motif_v3=True,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            freerun_cache_mode="off",
        )
        self.assertEqual([len(s.generated) for s in mb_it_eq], [2, 2])
        # DDCL cache_mode="audio" (pre_audio_feats non-None in uncached loop -> 386)
        mb_ddcl_pf = _mk_states(mc_ddcl, 2)
        freerun_decoders.decode_freerun_ddcl_batch(
            m_ddcl,
            mb_ddcl_pf,
            ds_av3,
            mc_ddcl,
            device=dev,
            amp_dtype=None,
            include_motif_v3=True,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            freerun_cache_mode="audio",
        )
        self.assertEqual([len(s.generated) for s in mb_ddcl_pf], [2, 2])
        # DDCL cache_mode="off" with NO audio and NO future_rhythm (361->365, 374->367, 390->397, 397->405, 405->412)
        ds_noaud = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=4,
            ddcl_audio_steps=2,
        )
        mc_ddcl_na = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            lstm_units=8,
            lstm_layers=1,
            convlstm_filters=(4, 4),
            use_ddcl_future_rhythm=False,
        )
        m_ddcl_na = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_noaud, model=mc_ddcl_na, run=config.SelectionRunConfig()
            )
        ).eval()
        ch_na = _toy_chart(2)
        st_na = freerun_state.prepare_freerun_chart_state(
            0,
            ch_na,
            ds_noaud,
            mc_ddcl_na,
            use_step_audio=False,
            use_ddc_step_mert=False,
            include_motif_v3=False,
            motif_v3_k=1,
            cand_slots=1,
            cand_dim=1,
            seed=1,
        )
        freerun_decoders.decode_freerun_ddcl_batch(
            m_ddcl_na,
            [st_na],
            ds_noaud,
            mc_ddcl_na,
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
            freerun_cache_mode="off",
        )
        self.assertEqual(len(st_na.generated), 2)


if __name__ == "__main__":
    unittest.main()
