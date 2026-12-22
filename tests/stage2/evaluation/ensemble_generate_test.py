from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import ensemble_generate


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_ens_gen",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class EnsembleGenerateTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ensemble_generate.__all__))
        for sym in ensemble_generate.__all__:
            self.assertTrue(hasattr(ensemble_generate, sym), sym)

    def test_single_and_batched_ensemble_generation(self) -> None:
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
        m1 = models.build_selection_model(exp).eval()
        m2 = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        ch = _toy_chart(4)

        codes_single = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp), (m2, exp)],
            [ch, ch],
            [0.6, 0.4],
            device=dev,
            greedy=True,
            seed=42,
        )
        self.assertEqual(codes_single.shape, (4,))

        codes_batched = (
            ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                [(m1, exp), (m2, exp)],
                [[ch, ch]],
                [0.6, 0.4],
                device=dev,
                greedy=True,
                seeds=[42],
            )
        )
        self.assertEqual(len(codes_batched), 1)
        self.assertEqual(codes_batched[0].shape, (4,))

    def test_s1_hold_rate_control_parity_zero_gt_leakage_and_validity(self) -> None:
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
        torch.manual_seed(0)
        m1 = models.build_selection_model(exp).eval()
        m2 = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        n_steps = 12
        ch_a = _toy_chart(n_steps)
        ch_a.s1_hold_start_probs = np.array(
            [0.0, 0.35, 0.0, 0.35] * 3, dtype=np.float32
        )
        ch_b = _toy_chart(n_steps)
        ch_b.s1_hold_start_probs = ch_a.s1_hold_start_probs.copy()
        # Mutate GT arrow_codes completely to verify zero GT leakage.
        ch_b.arrow_codes = np.full((n_steps,), 128, dtype=np.int64)

        base_codes = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp), (m2, exp)],
            [[ch_a, ch_a]],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            seeds=[17],
        )
        zero_codes = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp), (m2, exp)],
            [[ch_a, ch_a]],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            s1_hold_rate_control=0.0,
            s1_hold_rc_gate=0.0,
            seeds=[17],
        )
        np.testing.assert_array_equal(zero_codes[0], base_codes[0])

        single_base = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp), (m2, exp)],
            [ch_a, ch_a],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            seed=17,
        )
        single_zero = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp), (m2, exp)],
            [ch_a, ch_a],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            s1_hold_rate_control=0.0,
            s1_hold_rc_gate=0.0,
            seed=17,
        )
        np.testing.assert_array_equal(single_zero, single_base)

        # Enabled S1 hold rate control ignores GT arrow_codes and preserves validity.
        s1_codes_a = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp), (m2, exp)],
            [[ch_a, ch_a]],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            s1_hold_rate_control=1.0,
            s1_hold_rc_gate=0.05,
            seeds=[17],
        )
        s1_codes_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp), (m2, exp)],
            [[ch_b, ch_b]],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            s1_hold_rate_control=1.0,
            s1_hold_rc_gate=0.05,
            seeds=[17],
        )
        np.testing.assert_array_equal(s1_codes_a[0], s1_codes_b[0])

        from stepcovnet.stage2 import hold_state

        holding = np.zeros(constants.N_PANELS, dtype=np.float32)
        for idx, code in enumerate(s1_codes_a[0]):
            legal = hold_state.valid_action_mask(
                holding, is_last_step=(idx == n_steps - 1)
            )
            self.assertTrue(bool(legal[int(code)]))
            holding = hold_state.update_hold_state(holding, int(code))

    def test_batched_ensemble_forwards_weight_int8_to_prepare(self) -> None:
        from unittest import mock  # noqa: PLC0415

        from stepcovnet.stage2.evaluation import ensemble_prepare  # noqa: PLC0415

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
        m1 = models.build_selection_model(exp).eval()
        ch = _toy_chart(4)
        seen_weight_int8: list[bool] = []
        orig_prepare = ensemble_prepare.prepare_ensemble_batch

        def _spy_prepare(*args: object, **kwargs: object) -> object:
            seen_weight_int8.append(bool(kwargs.get("weight_int8", False)))
            return orig_prepare(*args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(
            ensemble_prepare,
            "prepare_ensemble_batch",
            side_effect=_spy_prepare,
            autospec=True,
        ):
            ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                [(m1, exp)],
                [[ch]],
                [1.0],
                device=torch.device("cpu"),
                greedy=True,
                weight_int8=True,
                compile_step=False,
            )
        self.assertEqual(seen_weight_int8, [True])

    def test_single_chart_ensemble_applies_motif_prior_parity(self) -> None:
        from stepcovnet.stage2 import motif  # noqa: PLC0415

        class _MotifToyModel(torch.nn.Module):
            supports_freerun_cache = True

            def __init__(self) -> None:
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def init_freerun_cache(
                self, aux: torch.Tensor, **_kw: object
            ) -> dict[str, object]:
                return {"audio_ctx": torch.zeros((int(aux.shape[0]), 1, 2))}

            def forward_step(
                self,
                prev_token: torch.Tensor,
                aux_step: torch.Tensor,
                cache: dict[str, object],
                *,
                step_idx: int = 0,
                **_kw: object,
            ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
                _ = aux_step
                b = int(prev_token.shape[0])
                logits = torch.full(
                    (b, constants.N_ARROW_CLASSES), -5.0, dtype=torch.float32
                )
                if step_idx == 0:
                    logits[:, 64] = 3.0
                elif step_idx == 1:
                    logits[:, 16] = 3.0
                else:
                    logits[:, 64] = 2.0
                    logits[:, 4] = 2.5
                return {"logits": logits}, dict(cache)

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
            ),
            run=config.SelectionRunConfig(),
        )
        m1 = _MotifToyModel().eval()
        n_steps = 4
        m_idx = motif.CausalMotifIndex(
            match_idx=np.array([-1, -1, 0, 1], dtype=np.int64),
            match_sim=np.array([0.0, 0.0, 0.99, 0.99], dtype=np.float32),
            match_beat_lag=np.zeros((n_steps,), dtype=np.float32),
            cand_idx=np.array([[-1], [-1], [0], [1]], dtype=np.int64),
            cand_sim=np.array([[0.0], [0.0], [0.99], [0.99]], dtype=np.float32),
            cand_beat_lag=np.zeros((n_steps, 1), dtype=np.float32),
        )

        def _make_ch(alpha: float) -> datasets.SelectionChart:
            ch = _toy_chart(n_steps)
            ch.motif_prior_alpha = alpha
            ch.motif_prior_min_sim = 0.78
            ch._motif_index_cache = (
                (4.0, 0.78, 4, None, motif.DEFAULT_MOTIF_FALLBACK_MIN_SIM),
                m_idx,
            )
            return ch

        ch_off = _make_ch(0.0)
        ch_on = _make_ch(6.0)
        base_s = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch_off],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            compile_step=False,
        )
        motif_s = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch_on],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            compile_step=False,
        )
        motif_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp)],
            [[ch_on]],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            compile_step=False,
        )[0]
        self.assertEqual(int(base_s[2]), 4)
        self.assertEqual(int(motif_s[2]), 64)
        np.testing.assert_array_equal(motif_s, motif_b)

    def test_batched_ensemble_validation_and_empty_charts(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC, lstm_units=8, lstm_layers=1
            ),
            run=config.SelectionRunConfig(),
        )
        m1 = models.build_selection_model(exp).eval()
        ch = _toy_chart(4)
        with self.assertRaises(ValueError):
            ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                [(m1, exp)],
                [[ch]],
                [1.0],
                device=torch.device("cpu"),
                per_chart_decoding=[{}, {}],
            )
        out_empty = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp)], [], [1.0], device=torch.device("cpu")
        )
        self.assertEqual(out_empty, [])

        # Single-chart empty, compile_step=True delegation, and meta_stacker mismatch
        self.assertEqual(
            ensemble_generate.generate_chart_ensemble_autoregressive(
                [(m1, exp)], [_toy_chart(0)], [1.0], device=torch.device("cpu")
            ).size,
            0,
        )
        delegated = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch],
            [1.0],
            device=torch.device("cpu"),
            compile_step=True,
            freerun_cache_mode="auto",
        )
        self.assertEqual(delegated.shape, (4,))
        # Direct call with _batched_fn provided covers ensemble_generate_single.py:161->167
        from stepcovnet.stage2.evaluation import ensemble_generate_single

        delegated_direct = ensemble_generate_single.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch],
            [1.0],
            device=torch.device("cpu"),
            compile_step=True,
            freerun_cache_mode="auto",
            _batched_fn=ensemble_generate.generate_charts_ensemble_autoregressive_batched,
        )
        self.assertEqual(delegated_direct.shape, (4,))
        from stepcovnet.stacking import meta_stacker as ms_mod

        ms_bad = ms_mod.CausalEnsembleMetaStacker(n_models=2)
        with self.assertRaises(ValueError):
            ensemble_generate.generate_chart_ensemble_autoregressive(
                [(m1, exp)],
                [ch],
                [1.0],
                device=torch.device("cpu"),
                meta_stacker=ms_bad,
            )

        # Single-chart with matching meta_stacker + serial fallback via ensemble_generate_single
        ms_one = ms_mod.CausalEnsembleMetaStacker(n_models=1).eval()
        single_ms = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch],
            [1.0],
            device=torch.device("cpu"),
            meta_stacker=ms_one,
            compile_step=False,
        )
        self.assertEqual(single_ms.shape, (4,))
        # Force serial fallback path inside generate_charts_ensemble_autoregressive_batched
        from unittest import mock  # noqa: PLC0415

        from stepcovnet.stage2.evaluation import ensemble_prepare  # noqa: PLC0415

        orig_prep = ensemble_prepare.prepare_ensemble_batch

        def _prep_serial(*a: object, **kw: object) -> object:
            res = orig_prep(*a, **kw)  # type: ignore[arg-type]
            if res is not None:
                res.all_use_fast_step = False
            return res

        with mock.patch.object(
            ensemble_prepare,
            "prepare_ensemble_batch",
            side_effect=_prep_serial,
            autospec=True,
        ):
            serial_out = (
                ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                    [(m1, exp)],
                    [[ch]],
                    [1.0],
                    device=torch.device("cpu"),
                    greedy=True,
                    per_chart_decoding=[{"temperature": 0.9}],
                    compile_step=False,
                )
            )
        self.assertEqual(len(serial_out), 1)
        self.assertEqual(serial_out[0].shape, (4,))
        # All-empty charts -> prep is None path (line 214)
        all_empty = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp)], [[_toy_chart(0)]], [1.0], device=torch.device("cpu")
        )
        self.assertEqual(len(all_empty), 1)
        self.assertEqual(all_empty[0].size, 0)

    def test_s2a_kind_pool_weight_serial_and_batched_parity(self) -> None:
        torch.manual_seed(0)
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
        m1 = models.build_selection_model(exp).eval()
        ch = _toy_chart(6)
        # Strong hold-start posterior on every step so pooling shifts tap -> hold-start.
        post = np.full((6, 5), -10.0, dtype=np.float32)
        post[:, 1] = -0.001
        post[:, 4] = 8.0
        ch.stage2a_posteriors = post

        base_s = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            s2a_kind_pool_weight=0.0,
        )
        pool_s = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            s2a_kind_pool_weight=0.9,
        )
        pool_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp)],
            [[ch]],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            s2a_kind_pool_weight=0.9,
        )[0]
        np.testing.assert_array_equal(pool_s, pool_b)
        self.assertFalse(np.array_equal(base_s, pool_s))

        # Cover s2a_logodds_beta in serial + batched (including beta==0 and missing posteriors).
        lo_s = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            s2a_logodds_beta=0.5,
        )
        ch_nopost = _toy_chart(6)
        lo_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp)],
            [[ch], [ch_nopost], [ch]],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            per_chart_decoding=[
                {"s2a_logodds_beta": 0.5, "s2a_kind_pool_weight": 0.5},
                {"s2a_logodds_beta": 0.5, "s2a_kind_pool_weight": 0.0},
                {"s2a_logodds_beta": 0.0, "s2a_kind_pool_weight": 0.0},
            ],
        )
        self.assertEqual(lo_s.shape, (6,))
        self.assertEqual(len(lo_b), 3)

        # Cover stage1_aux_mode="stage2a" and "probs_only" in serial and batched meta-stacker.
        from stepcovnet.stacking import meta_stacker as ms_mod  # noqa: PLC0415

        ms_s2a = ms_mod.CausalEnsembleMetaStacker(
            n_models=1, stage1_aux_mode="stage2a"
        ).eval()
        with self.assertRaises(ValueError):
            ensemble_generate.generate_chart_ensemble_autoregressive(
                [(m1, exp)],
                [ch_nopost],
                [1.0],
                device=torch.device("cpu"),
                meta_stacker=ms_s2a,
                compile_step=False,
            )
        with self.assertRaises(ValueError):
            ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                [(m1, exp)],
                [[ch_nopost]],
                [1.0],
                device=torch.device("cpu"),
                meta_stacker=ms_s2a,
                compile_step=False,
            )
        out_s2a_s = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            meta_stacker=ms_s2a,
            compile_step=False,
        )
        out_s2a_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp)],
            [[ch], [_toy_chart(0)]],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            meta_stacker=ms_s2a,
            compile_step=False,
        )
        np.testing.assert_array_equal(out_s2a_s, out_s2a_b[0])
        self.assertEqual(out_s2a_b[1].size, 0)

        ms_probs = ms_mod.CausalEnsembleMetaStacker(
            n_models=1, stage1_aux_mode="jump_hold"
        ).eval()
        ch_aux = _toy_chart(6)
        ch_aux.s1_jump_probs = np.full((6,), 0.2, dtype=np.float32)
        ch_aux.s1_hold_start_probs = np.full((6,), 0.3, dtype=np.float32)
        ch_aux.s1_hold_end_probs = np.full((6,), 0.1, dtype=np.float32)
        out_p_s = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp)],
            [ch_aux],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            meta_stacker=ms_probs,
            compile_step=False,
        )
        out_p_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp)],
            [[ch_aux], [ch_nopost]],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            meta_stacker=ms_probs,
            compile_step=False,
        )
        np.testing.assert_array_equal(out_p_s, out_p_b[0])
        self.assertEqual(out_p_b[1].shape, (6,))


if __name__ == "__main__":
    unittest.main()
