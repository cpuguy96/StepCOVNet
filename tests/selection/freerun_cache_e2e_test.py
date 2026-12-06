"""End-to-end free-run cache parity & validity tests across all 7 families."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    evaluation,
    hold_state,
    models,
)
from tests.selection._freerun_cache_helpers import (
    _ALL_SEVEN_FAMILIES,
    _EXACT_AUTO_MATCH_FAMILIES,
    _LONG_TEST_SEEDS,
    _SHORT_TEST_SEEDS,
    _assert_freerun_parity,
    _build_model_and_exp,
    _make_ds_cfg,
    _make_model_cfg,
    _make_synthetic_chart,
)


class FreerunCacheE2ETest(unittest.TestCase):
    """End-to-end free-run cache parity & validity tests across all 7 families."""

    def test_invalid_freerun_cache_mode_raises(self) -> None:
        """Invalid freerun_cache_mode raises ValueError in all public entrypoints."""
        model, exp = _build_model_and_exp(
            constants.MODEL_TYPE_GLA, context_len=8, seed=11
        )
        chart = _make_synthetic_chart(6, seed=12, song_key="test/invalid")
        cpu = torch.device("cpu")
        with self.assertRaises(ValueError):
            evaluation.generate_charts_autoregressive_batched(
                model, [chart], exp, device=cpu, freerun_cache_mode="bogus"
            )
        with self.assertRaises(ValueError):
            evaluation.generate_chart_autoregressive(
                model, chart, exp, device=cpu, freerun_cache_mode="bogus"
            )
        with self.assertRaises(ValueError):
            evaluation.evaluate_freerun_charts(
                model, [chart], exp, device=cpu, freerun_cache_mode="bogus"
            )
        with self.assertRaises(ValueError):
            evaluation.generate_chart_ensemble_autoregressive(
                [(model, exp)], [chart], [1.0], device=cpu, freerun_cache_mode="bogus"
            )
        with self.assertRaises(ValueError):
            evaluation._init_ensemble_member_state(
                model, exp, chart, device=cpu, freerun_cache_mode="bogus"
            )

    def test_short_mixed_lengths_all_seven_families(self) -> None:
        """n <= ctx ([12, 8, 5], ctx=16): exact==off across all 7; auto==off on 5."""
        lengths = [12, 8, 5]
        charts = [
            _make_synthetic_chart(n, seed=100 + i, song_key=f"short/c{i}")
            for i, n in enumerate(lengths)
        ]
        cpu = torch.device("cpu")
        for model_type in _ALL_SEVEN_FAMILIES:
            with self.subTest(model_type=model_type):
                model, exp = _build_model_and_exp(
                    model_type, context_len=16, seed=_SHORT_TEST_SEEDS[model_type]
                )
                off_codes = evaluation.generate_charts_autoregressive_batched(
                    model,
                    charts,
                    exp,
                    device=cpu,
                    batch_size=3,
                    greedy=True,
                    enforce_validity=True,
                    freerun_cache_mode="off",
                )
                exact_codes = evaluation.generate_charts_autoregressive_batched(
                    model,
                    charts,
                    exp,
                    device=cpu,
                    batch_size=3,
                    greedy=True,
                    enforce_validity=True,
                    freerun_cache_mode="exact",
                )
                auto_codes = evaluation.generate_charts_autoregressive_batched(
                    model,
                    charts,
                    exp,
                    device=cpu,
                    batch_size=3,
                    greedy=True,
                    enforce_validity=True,
                    freerun_cache_mode="auto",
                )
                for c_idx, (chart, c_off, c_exact, c_auto) in enumerate(
                    zip(charts, off_codes, exact_codes, auto_codes, strict=True)
                ):
                    self.assertEqual(int(c_auto.shape[0]), chart.n_steps)
                    _assert_freerun_parity(
                        c_exact,
                        c_off,
                        model_type=model_type,
                        err_msg=f"{model_type} short exact!=off chart {c_idx}",
                    )
                    if model_type in _EXACT_AUTO_MATCH_FAMILIES:
                        _assert_freerun_parity(
                            c_auto,
                            c_off,
                            model_type=model_type,
                            err_msg=f"{model_type} short auto!=off chart {c_idx}",
                        )
                    erg = hold_state.compute_sequence_ergonomics(
                        c_auto, chart.delta_beat_prev
                    )
                    self.assertEqual(int(erg["n_violations"]), 0)

                eval_res = evaluation.evaluate_freerun_charts(
                    model,
                    charts,
                    exp,
                    device=cpu,
                    batch_size=2,
                    greedy=True,
                    enforce_validity=True,
                    freerun_cache_mode="auto",
                )
                self.assertEqual(eval_res["hard_validity"], 1.0)
                self.assertEqual(eval_res["n_violations"], 0.0)

    def test_long_mixed_lengths_and_single_vs_batched_parity(self) -> None:
        """n > ctx ([22, 17, 9], ctx=8): auto validity & single==batched parity."""
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            lengths = [22, 17, 9]
            charts = [
                _make_synthetic_chart(n, seed=300 + i, song_key=f"long/c{i}")
                for i, n in enumerate(lengths)
            ]
            cpu = torch.device("cpu")
            for model_type in _ALL_SEVEN_FAMILIES:
                with self.subTest(model_type=model_type):
                    model, exp = _build_model_and_exp(
                        model_type, context_len=8, seed=_LONG_TEST_SEEDS[model_type]
                    )
                    for greedy in (True, False):
                        batched = evaluation.generate_charts_autoregressive_batched(
                            model,
                            charts,
                            exp,
                            device=cpu,
                            batch_size=2,
                            greedy=greedy,
                            enforce_validity=True,
                            seed=42,
                            freerun_cache_mode="auto",
                        )
                        for c_idx, (chart, b_codes) in enumerate(
                            zip(charts, batched, strict=True)
                        ):
                            self.assertEqual(int(b_codes.shape[0]), chart.n_steps)
                            self.assertGreater(int(b_codes.shape[0]), 0)
                            erg = hold_state.compute_sequence_ergonomics(
                                b_codes, chart.delta_beat_prev
                            )
                            self.assertEqual(
                                int(erg["n_violations"]),
                                0,
                                f"{model_type} greedy={greedy} chart={c_idx} had violations",
                            )
                            single = evaluation.generate_chart_autoregressive(
                                model,
                                chart,
                                exp,
                                device=cpu,
                                greedy=greedy,
                                enforce_validity=True,
                                seed=42 + c_idx,
                                freerun_cache_mode="auto",
                            )
                            _assert_freerun_parity(
                                b_codes,
                                single,
                                model_type=model_type,
                                err_msg=(
                                    f"{model_type} greedy={greedy} chart {c_idx}: "
                                    "batched != single in auto mode"
                                ),
                            )
        finally:
            torch.set_num_threads(prev_threads)

    def test_ensemble_freerun_cache_parity_and_validity(self) -> None:
        """Ensemble auto/exact/off parity, non-writable MERT safety, and validity."""
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cpu = torch.device("cpu")
            # 1. Short chart (n=12 <= ctx=16): exact-auto heterogeneous ensemble
            # matches exact/off bit-for-bit and emits no non-writable numpy warning.
            short_chart = _make_synthetic_chart(12, seed=501, song_key="ens/short")
            short_mert = short_chart.load_song_audio()
            assert short_mert is not None
            short_mert.setflags(write=False)

            exact_fams = (
                constants.MODEL_TYPE_DDC,
                constants.MODEL_TYPE_K4_ITGPT,
                constants.MODEL_TYPE_K4_GLA,
            )
            exact_members = [
                _build_model_and_exp(
                    mt, context_len=16, seed=_SHORT_TEST_SEEDS[mt] + 10
                )
                for mt in exact_fams
            ]
            weights = [0.25, 0.45, 0.30]
            charts_short = [short_chart] * len(exact_members)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for greedy in (True, False):
                    codes_off = evaluation.generate_chart_ensemble_autoregressive(
                        exact_members,
                        charts_short,
                        weights,
                        blend_mode="probs",
                        device=cpu,
                        greedy=greedy,
                        enforce_validity=True,
                        seed=77,
                        freerun_cache_mode="off",
                    )
                    codes_exact = evaluation.generate_chart_ensemble_autoregressive(
                        exact_members,
                        charts_short,
                        weights,
                        blend_mode="probs",
                        device=cpu,
                        greedy=greedy,
                        enforce_validity=True,
                        seed=77,
                        freerun_cache_mode="exact",
                    )
                    codes_auto = evaluation.generate_chart_ensemble_autoregressive(
                        exact_members,
                        charts_short,
                        weights,
                        blend_mode="probs",
                        device=cpu,
                        greedy=greedy,
                        enforce_validity=True,
                        seed=77,
                        freerun_cache_mode="auto",
                    )
                    np.testing.assert_array_equal(codes_exact, codes_off)
                    np.testing.assert_array_equal(codes_auto, codes_off)
                    erg = hold_state.compute_sequence_ergonomics(
                        codes_auto, short_chart.delta_beat_prev
                    )
                    self.assertEqual(int(erg["n_violations"]), 0)
            non_writable_warns = [
                w for w in caught if "NumPy array is not writeable" in str(w.message)
            ]
            self.assertEqual(non_writable_warns, [])

            # 2. Frontier 3-family ensemble (K4-DDCL + K4-ITGPT + K4-GLA) on both
            # short (n=12 <= ctx=16) and long (n=22 > ctx=8) charts, plus 1-member
            # parity against solo generate_chart_autoregressive(..., "auto").
            frontier_fams = (
                constants.MODEL_TYPE_K4_DDCL,
                constants.MODEL_TYPE_K4_ITGPT,
                constants.MODEL_TYPE_K4_GLA,
            )
            for label, n_steps, ctx_len in (("short", 12, 16), ("long", 22, 8)):
                with self.subTest(regime=label):
                    ch = _make_synthetic_chart(
                        n_steps, seed=600 + n_steps, song_key=f"ens/{label}"
                    )
                    members = [
                        _build_model_and_exp(
                            mt,
                            context_len=ctx_len,
                            seed=(
                                _SHORT_TEST_SEEDS[mt]
                                if label == "short"
                                else _LONG_TEST_SEEDS[mt]
                            ),
                        )
                        for mt in frontier_fams
                    ]
                    charts_v = [ch] * len(members)
                    for greedy in (True, False):
                        ens_codes = evaluation.generate_chart_ensemble_autoregressive(
                            members,
                            charts_v,
                            [0.45, 0.35, 0.20],
                            blend_mode="probs",
                            device=cpu,
                            greedy=greedy,
                            enforce_validity=True,
                            seed=91,
                            freerun_cache_mode="auto",
                        )
                        self.assertEqual(int(ens_codes.shape[0]), n_steps)
                        erg = hold_state.compute_sequence_ergonomics(
                            ens_codes, ch.delta_beat_prev
                        )
                        self.assertEqual(int(erg["n_violations"]), 0)

                    # Exact vs off parity on K4-DDCL+K4-ITGPT+K4-GLA.
                    off_c = evaluation.generate_chart_ensemble_autoregressive(
                        members,
                        charts_v,
                        [0.45, 0.35, 0.20],
                        blend_mode="probs",
                        device=cpu,
                        greedy=True,
                        enforce_validity=True,
                        seed=91,
                        freerun_cache_mode="off",
                    )
                    exact_c = evaluation.generate_chart_ensemble_autoregressive(
                        members,
                        charts_v,
                        [0.45, 0.35, 0.20],
                        blend_mode="probs",
                        device=cpu,
                        greedy=True,
                        enforce_validity=True,
                        seed=91,
                        freerun_cache_mode="exact",
                    )
                    # All 3 frontier members are K4-equivariant, so step-0 ties can
                    # flip the whole sequence to a K4 mirror across BLAS/Python builds.
                    _assert_freerun_parity(
                        exact_c,
                        off_c,
                        model_type=frontier_fams[0],
                        err_msg=f"{label} K4 ensemble exact != off",
                    )

                    # Each member as a 1-model ensemble matches solo freerun auto mode.
                    for mt, (mdl, exp) in zip(frontier_fams, members, strict=True):
                        solo_auto = evaluation.generate_chart_autoregressive(
                            mdl,
                            ch,
                            exp,
                            device=cpu,
                            greedy=True,
                            enforce_validity=True,
                            seed=42,
                            repetition_penalty_base=1.0,
                            freerun_cache_mode="auto",
                        )
                        ens_single = evaluation.generate_chart_ensemble_autoregressive(
                            [(mdl, exp)],
                            [ch],
                            [1.0],
                            device=cpu,
                            greedy=True,
                            enforce_validity=True,
                            seed=42,
                            repetition_penalty_base=1.0,
                            freerun_cache_mode="auto",
                        )
                        _assert_freerun_parity(
                            ens_single,
                            solo_auto,
                            model_type=mt,
                            err_msg=f"{label} 1-member ensemble != solo auto for {mt}",
                        )
        finally:
            torch.set_num_threads(prev_threads)

    def test_k4_ddcl_with_attn_uses_blank_prefill_incremental_auto_cache(self) -> None:
        """k4_ddcl with ddcl_attn_layers>0 uses BLANK-prefill KV caching in auto."""
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cpu = torch.device("cpu")
            # ddcl_attn_layers == 0 keeps incremental caching enabled.
            torch.manual_seed(700)
            ds0 = _make_ds_cfg(context_len=16)
            mc0 = _make_model_cfg(constants.MODEL_TYPE_K4_DDCL)
            mc0_no_attn = config.SelectionModelConfig(
                **{**mc0.__dict__, "ddcl_attn_layers": 0}
            )
            exp0 = config.SelectionExperimentConfig(
                dataset=ds0, model=mc0_no_attn, run=config.SelectionRunConfig()
            )
            mdl0 = models.build_selection_model(exp0).eval()
            self.assertTrue(getattr(mdl0, "supports_freerun_cache", False))
            self.assertTrue(evaluation._supports_incremental_freerun_cache(mdl0))

            # ddcl_attn_layers > 0 uses BLANK-prefill causal KV cache (exact when <= ctx).
            for label, n_steps, ctx_len in (("short", 12, 16), ("long", 22, 8)):
                with self.subTest(regime=label):
                    mdl_attn, exp_attn = _build_model_and_exp(
                        constants.MODEL_TYPE_K4_DDCL,
                        context_len=ctx_len,
                        seed=710 + n_steps,
                    )
                    self.assertTrue(getattr(mdl_attn, "supports_freerun_cache", False))
                    self.assertTrue(
                        evaluation._supports_incremental_freerun_cache(mdl_attn)
                    )
                    chart = _make_synthetic_chart(
                        n_steps, seed=720 + n_steps, song_key=f"k4attn/{label}"
                    )
                    batched_off = evaluation.generate_charts_autoregressive_batched(
                        mdl_attn,
                        [chart],
                        exp_attn,
                        device=cpu,
                        batch_size=1,
                        greedy=True,
                        enforce_validity=True,
                        freerun_cache_mode="off",
                    )[0]
                    batched_exact = evaluation.generate_charts_autoregressive_batched(
                        mdl_attn,
                        [chart],
                        exp_attn,
                        device=cpu,
                        batch_size=1,
                        greedy=True,
                        enforce_validity=True,
                        freerun_cache_mode="exact",
                    )[0]
                    batched_auto = evaluation.generate_charts_autoregressive_batched(
                        mdl_attn,
                        [chart],
                        exp_attn,
                        device=cpu,
                        batch_size=1,
                        greedy=True,
                        enforce_validity=True,
                        freerun_cache_mode="auto",
                    )[0]
                    solo_auto = evaluation.generate_chart_autoregressive(
                        mdl_attn,
                        chart,
                        exp_attn,
                        device=cpu,
                        greedy=True,
                        enforce_validity=True,
                        freerun_cache_mode="auto",
                    )
                    ens_off = evaluation.generate_chart_ensemble_autoregressive(
                        [(mdl_attn, exp_attn)],
                        [chart],
                        [1.0],
                        device=cpu,
                        greedy=True,
                        enforce_validity=True,
                        repetition_penalty_base=1.0,
                        freerun_cache_mode="off",
                    )
                    ens_auto = evaluation.generate_chart_ensemble_autoregressive(
                        [(mdl_attn, exp_attn)],
                        [chart],
                        [1.0],
                        device=cpu,
                        greedy=True,
                        enforce_validity=True,
                        repetition_penalty_base=1.0,
                        freerun_cache_mode="auto",
                    )
                    _assert_freerun_parity(
                        batched_exact,
                        batched_off,
                        model_type=constants.MODEL_TYPE_K4_DDCL,
                        err_msg=f"{label} k4_ddcl attn exact != off",
                    )
                    self.assertEqual(
                        int(
                            hold_state.compute_sequence_ergonomics(
                                batched_auto, chart.delta_beat_prev
                            )["n_violations"]
                        ),
                        0,
                    )
                    _assert_freerun_parity(
                        solo_auto,
                        batched_auto,
                        model_type=constants.MODEL_TYPE_K4_DDCL,
                        err_msg=f"{label} k4_ddcl attn solo auto != batched auto",
                    )
                    _assert_freerun_parity(
                        ens_auto,
                        batched_auto,
                        model_type=constants.MODEL_TYPE_K4_DDCL,
                        err_msg=f"{label} k4_ddcl attn ens auto != batched auto",
                    )
                    if n_steps <= ctx_len:
                        _assert_freerun_parity(
                            batched_auto,
                            batched_off,
                            model_type=constants.MODEL_TYPE_K4_DDCL,
                            err_msg=f"{label} k4_ddcl attn short auto != off",
                        )
                        _assert_freerun_parity(
                            ens_auto,
                            ens_off,
                            model_type=constants.MODEL_TYPE_K4_DDCL,
                            err_msg=f"{label} k4_ddcl attn short ensemble auto != off",
                        )
        finally:
            torch.set_num_threads(prev_threads)

    def test_per_chart_decoding_matches_scalar_ensemble_batched(self) -> None:
        """Packed heterogeneous per_chart_decoding matches separate scalar runs bit-exact."""
        m1, exp1 = _build_model_and_exp(
            constants.MODEL_TYPE_GLA, context_len=8, seed=101
        )
        m2, exp2 = _build_model_and_exp(
            constants.MODEL_TYPE_K4_GLA, context_len=8, seed=202
        )
        loaded_models = [(m1, exp1), (m2, exp2)]
        weights = [0.5, 0.5]
        cpu = torch.device("cpu")
        c0 = _make_synthetic_chart(12, seed=301, song_key="pack/a")
        c1 = _make_synthetic_chart(12, seed=302, song_key="pack/b")
        variants = [[c0, c0], [c1, c1]]
        ovrs = [
            {
                "greedy": False,
                "temperature": 0.9,
                "top_p": 0.9,
                "hold_start_bias": 0.0,
                "crossover_penalty": 1.0,
                "doublestep_penalty": 3.0,
                "note_kind_rate_control": True,
            },
            {
                "greedy": False,
                "temperature": 1.1,
                "top_p": 0.95,
                "hold_start_bias": 0.5,
                "crossover_penalty": 0.0,
                "doublestep_penalty": 3.0,
                "note_kind_rate_control": True,
            },
        ]
        packed = evaluation.generate_charts_ensemble_autoregressive_batched(
            loaded_models,
            variants,
            weights,
            device=cpu,
            seeds=[42, 42],
            compile_step=False,
            per_chart_decoding=ovrs,
        )
        for idx, ov in enumerate(ovrs):
            ref = evaluation.generate_charts_ensemble_autoregressive_batched(
                loaded_models,
                [variants[idx]],
                weights,
                device=cpu,
                seeds=[42],
                compile_step=False,
                greedy=bool(ov["greedy"]),
                temperature=float(ov["temperature"]),
                top_p=float(ov["top_p"]),
                hold_start_bias=float(ov["hold_start_bias"]),
                crossover_penalty=float(ov["crossover_penalty"]),
                doublestep_penalty=float(ov["doublestep_penalty"]),
                note_kind_rate_control=bool(ov["note_kind_rate_control"]),
            )[0]
            self.assertTrue(
                np.array_equal(packed[idx], ref),
                f"mismatch at row {idx}: packed={packed[idx]} ref={ref}",
            )


if __name__ == "__main__":
    unittest.main()
