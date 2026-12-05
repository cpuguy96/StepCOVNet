"""End-to-end evaluation.py parity & validity tests for PR #40 across all 7 families."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    models,
)

_ALL_SEVEN_FAMILIES = (
    constants.MODEL_TYPE_DDC,
    constants.MODEL_TYPE_DDCL,
    constants.MODEL_TYPE_K4_DDCL,
    constants.MODEL_TYPE_ITGPT,
    constants.MODEL_TYPE_K4_ITGPT,
    constants.MODEL_TYPE_GLA,
    constants.MODEL_TYPE_K4_GLA,
)

_EXACT_AUTO_MATCH_FAMILIES = (
    constants.MODEL_TYPE_DDC,
    constants.MODEL_TYPE_ITGPT,
    constants.MODEL_TYPE_K4_ITGPT,
    constants.MODEL_TYPE_GLA,
    constants.MODEL_TYPE_K4_GLA,
)

_K4_EQUIVARIANT_FAMILIES = frozenset(
    {
        constants.MODEL_TYPE_K4_DDCL,
        constants.MODEL_TYPE_K4_ITGPT,
        constants.MODEL_TYPE_K4_GLA,
    }
)


def _assert_freerun_parity(
    actual: np.ndarray,
    desired: np.ndarray,
    *,
    model_type: str,
    err_msg: str,
) -> None:
    if model_type in _K4_EQUIVARIANT_FAMILIES and any(
        np.array_equal(actual, constants.MIRROR_TABLES[m, desired])
        for m in constants.MIRROR_MODES
    ):
        return
    np.testing.assert_array_equal(actual, desired, err_msg=err_msg)


_SHORT_TEST_SEEDS = {
    constants.MODEL_TYPE_DDC: 200,
    constants.MODEL_TYPE_DDCL: 201,
    constants.MODEL_TYPE_K4_DDCL: 202,
    constants.MODEL_TYPE_ITGPT: 203,
    constants.MODEL_TYPE_K4_ITGPT: 204,
    constants.MODEL_TYPE_GLA: 205,
    # Seed 220 avoids step-0 K4 mirror logit ties (< 5e-7) so argmax is unique.
    constants.MODEL_TYPE_K4_GLA: 220,
}

_LONG_TEST_SEEDS = {
    constants.MODEL_TYPE_DDC: 400,
    constants.MODEL_TYPE_DDCL: 401,
    # Deterministic seeds avoiding step-0 K4 mirror logit/argsort ties across batch sizes.
    constants.MODEL_TYPE_K4_DDCL: 408,
    constants.MODEL_TYPE_ITGPT: 403,
    constants.MODEL_TYPE_K4_ITGPT: 400,
    constants.MODEL_TYPE_GLA: 405,
    constants.MODEL_TYPE_K4_GLA: 402,
}


def _make_ds_cfg(context_len: int) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=2,
        context_len=context_len,
        ddcl_audio_steps=4,
        ddcl_target_steps=4,
        mirror_augment=True,
        mirror_modes=(0,),
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_density_input=True,
        use_difficulty_input=True,
        use_mert_accent_input=True,
        use_motif_input=True,
        motif_version=3,
        use_motif_v3_prev_cont=True,
        use_motif_v3_rhythm_context=True,
        use_future_rhythm_lookahead=True,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
    )


def _make_model_cfg(model_type: str) -> config.SelectionModelConfig:
    if model_type == constants.MODEL_TYPE_DDC:
        return config.SelectionModelConfig(
            model_type=model_type,
            mert_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=32,
            dropout_rate=0.0,
            audio_dropout=0.0,
            lstm_units=32,
            lstm_layers=1,
            use_ddc_step_mert=True,
            ddc_step_mert_dim=16,
        )
    if model_type in constants.DDCL_MODEL_TYPES:
        return config.SelectionModelConfig(
            model_type=model_type,
            mert_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=32,
            dropout_rate=0.0,
            audio_dropout=0.0,
            lstm_units=32,
            lstm_layers=1,
            use_ddcl_future_rhythm=True,
            ddcl_attn_layers=2 if model_type == constants.MODEL_TYPE_K4_DDCL else 0,
            ddcl_attn_heads=2,
            use_k4_equivariant_head=(model_type == constants.MODEL_TYPE_K4_DDCL),
        )
    return config.SelectionModelConfig(
        model_type=model_type,
        mert_dim=16,
        use_motif_v3_attention=True,
        use_motif_v3_pointer_copy=True,
        use_biaudio_encoder=True,
        biaudio_layers=1,
        use_causal_song_memory=True,
        causal_song_memory_dim=32,
        dropout_rate=0.0,
        audio_dropout=0.0,
        d_model=64,
        n_heads=4,
        n_audio_layers=1,
        n_layers=3,
        gla_chunk_size=4,
        gla_local_window=4,
        gla_local_every=3,
        k4_gla_cross_every=1 if model_type == constants.MODEL_TYPE_K4_GLA else 0,
        n_pre_cross_layers=2,
        n_cross_layers=1,
        n_post_cross_layers=1,
        use_rvq=False,
        use_aligned_audio_fusion=True,
        use_factored_step_input=True,
        use_itgpt_aux_head_skip=True,
        itgpt_aux_head_skip_dim=32,
        use_mert_attack_sustain=True,
        use_abs_pos=False,
        prophetnet_horizons=1,
        use_k4_equivariant_head=(model_type != constants.MODEL_TYPE_GLA),
    )


def _make_synthetic_chart(
    n_steps: int, *, seed: int, song_key: str
) -> datasets.SelectionChart:
    rng = np.random.default_rng(seed)
    times_sec = (np.arange(n_steps, dtype=np.float32) + 1.0) * 0.25
    beats = (np.arange(n_steps, dtype=np.float32) + 1.0) * 0.5
    arrow_codes = rng.integers(
        0, constants.N_ARROW_CLASSES, size=n_steps, dtype=np.int64
    )
    delta_prev = np.full(n_steps, 0.5, dtype=np.float32)
    delta_next = np.full(n_steps, 0.5, dtype=np.float32)
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    hold_states = np.zeros((n_steps, 4), dtype=np.float32)
    n_frames = max(64, int(np.ceil(float(times_sec[-1]) * 75.0)) + 16)
    song_mert = rng.standard_normal((n_frames, 16)).astype(np.float32)
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=times_sec,
        beats=beats,
        arrow_codes=arrow_codes,
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        hold_states=hold_states,
        audio_path="",
        _song_audio_loader=lambda frames=song_mert: frames,
    )


def _build_model_and_exp(
    model_type: str, context_len: int, *, seed: int
) -> tuple[torch.nn.Module, config.SelectionExperimentConfig]:
    torch.manual_seed(seed)
    ds_cfg = _make_ds_cfg(context_len=context_len)
    mc = _make_model_cfg(model_type)
    exp = config.SelectionExperimentConfig(
        dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
    )
    model = models.build_selection_model(exp).eval()
    return model, exp


class FreerunCacheE2ETest(unittest.TestCase):
    """End-to-end free-run cache validation, bit-parity, and batched determinism."""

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

    def test_k4_ddcl_with_attn_disables_incremental_auto_cache(self) -> None:
        """k4_ddcl with ddcl_attn_layers>0 uses exact left-padded windows in auto."""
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

            # ddcl_attn_layers > 0 disables incremental auto stepping across all paths.
            for label, n_steps, ctx_len in (("short", 12, 16), ("long", 22, 8)):
                with self.subTest(regime=label):
                    mdl_attn, exp_attn = _build_model_and_exp(
                        constants.MODEL_TYPE_K4_DDCL,
                        context_len=ctx_len,
                        seed=710 + n_steps,
                    )
                    self.assertFalse(getattr(mdl_attn, "supports_freerun_cache", True))
                    self.assertFalse(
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
                        freerun_cache_mode="off",
                    )
                    ens_auto = evaluation.generate_chart_ensemble_autoregressive(
                        [(mdl_attn, exp_attn)],
                        [chart],
                        [1.0],
                        device=cpu,
                        greedy=True,
                        enforce_validity=True,
                        freerun_cache_mode="auto",
                    )
                    _assert_freerun_parity(
                        batched_exact,
                        batched_off,
                        model_type=constants.MODEL_TYPE_K4_DDCL,
                        err_msg=f"{label} k4_ddcl attn exact != off",
                    )
                    _assert_freerun_parity(
                        batched_auto,
                        batched_off,
                        model_type=constants.MODEL_TYPE_K4_DDCL,
                        err_msg=f"{label} k4_ddcl attn auto != off",
                    )
                    _assert_freerun_parity(
                        solo_auto,
                        batched_off,
                        model_type=constants.MODEL_TYPE_K4_DDCL,
                        err_msg=f"{label} k4_ddcl attn solo auto != off",
                    )
                    _assert_freerun_parity(
                        ens_auto,
                        ens_off,
                        model_type=constants.MODEL_TYPE_K4_DDCL,
                        err_msg=f"{label} k4_ddcl attn ensemble auto != off",
                    )
        finally:
            torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    unittest.main()
