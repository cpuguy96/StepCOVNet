"""End-to-end evaluation.py parity & validity tests for PR #40 across all 7 families."""

from __future__ import annotations

import unittest
import warnings
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    meta_stacker,
    models,
    motif,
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

    def test_static_cache_and_song_reset_parity_across_all_families(self) -> None:
        """Static freerun caches (+0-D tensor step_idx & song reset) match dynamic."""
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cpu = torch.device("cpu")
            families = (
                (constants.MODEL_TYPE_DDC, 0),
                (constants.MODEL_TYPE_DDCL, 0),
                (constants.MODEL_TYPE_K4_DDCL, 0),
                (constants.MODEL_TYPE_K4_DDCL, 2),
                (constants.MODEL_TYPE_ITGPT, 0),
                (constants.MODEL_TYPE_K4_ITGPT, 0),
                (constants.MODEL_TYPE_K4_GLA, 0),
            )
            bucket_len = 24
            bsz = 2
            n_roll = 10

            def _make_inputs(
                mdl_i: torch.nn.Module,
                ds_i: config.SelectionDatasetConfig,
                mc_i: config.SelectionModelConfig,
                song_seed: int,
            ) -> dict[str, object]:
                rng = np.random.default_rng(song_seed)
                n_s = 12
                aux_pad = torch.from_numpy(
                    rng.standard_normal((bsz, n_s, ds_i.aux_dim)).astype(np.float32)
                )
                valid_pad = torch.ones((bsz, bucket_len), dtype=torch.bool)
                valid_pad[:, n_s:] = False
                pre_audio = None
                pre_biaudio = None
                ddc_sme = None
                ddcl_paf = None
                mdl_any: Any = mdl_i
                if mc_i.model_type in constants.DDCL_MODEL_TYPES:
                    k_s = int(ds_i.ddcl_audio_steps)
                    sa = rng.standard_normal((bsz, n_s, 3, 16)).astype(np.float32)
                    fr = rng.standard_normal((bsz, n_s, k_s, 3)).astype(np.float32)
                    mb = [
                        evaluation._FreeRunChartState(
                            orig_idx=bi,
                            chart=_make_synthetic_chart(
                                n_s, seed=song_seed + bi, song_key=f"s{song_seed}_{bi}"
                            ),
                            n_steps=n_s,
                            aux_base=aux_pad[bi].numpy(),
                            step_audio_full=sa[bi],
                            motif_idx=None,
                            holding=np.zeros(4, dtype=np.float32),
                            last_active_beat=np.zeros(4, dtype=np.float64),
                            has_active=np.zeros(4, dtype=bool),
                            foot_state=hold_state.FootStanceState(),
                            generated=[],
                            rng=np.random.default_rng(1),
                            aux_hist=np.zeros((n_s, ds_i.aux_dim), dtype=np.float32),
                            cand_feats_hist=None,
                            cand_targets_hist=None,
                            cand_valid_hist=None,
                            ddcl_future_rhythm=fr[bi],
                        )
                        for bi in range(bsz)
                    ]
                    ddcl_paf = evaluation._precompute_ddcl_chunked_audio(
                        mdl_i,
                        mb,
                        device=cpu,
                        amp_dtype=None,
                        has_audio=True,
                        use_future_rhythm=True,
                        k_steps=k_s,
                        tail_shape=(3, 16),
                        aud_dtype=np.float32,
                        chunk_steps=8,
                    )
                    if mc_i.use_biaudio_encoder:
                        pre_biaudio = mdl_any.encode_biaudio_context(aux_pad)
                elif mc_i.model_type == constants.MODEL_TYPE_DDC:
                    sm_t = torch.from_numpy(
                        rng.standard_normal((bsz, n_s, 5, 16)).astype(np.float32)
                    )
                    ddc_sme = mdl_any.encode_step_mert(sm_t, torch.float32)
                    pre_biaudio = mdl_any.encode_biaudio_context(
                        aux_pad, step_mert_emb=ddc_sme
                    )
                else:
                    aud_t = torch.from_numpy(
                        rng.standard_normal((bsz, n_s, 5, 16)).astype(np.float32)
                    )
                    pre_audio, _ = mdl_any.encode_audio_context(aud_t, aux_pad)
                    if mc_i.use_biaudio_encoder:
                        pre_biaudio = mdl_any.encode_biaudio_context(
                            aux_pad, audio_ctx=pre_audio
                        )
                return {
                    "valid_pad_t": valid_pad,
                    "aux_pad_t": aux_pad,
                    "pre_audio_ctx": pre_audio,
                    "pre_biaudio_ctx": pre_biaudio,
                    "ddc_pre_step_mert": ddc_sme,
                    "ddcl_pre_audio_feats": ddcl_paf,
                }

            def _compare_roll(
                mdl_i: torch.nn.Module,
                ds_i: config.SelectionDatasetConfig,
                mc_i: config.SelectionModelConfig,
                mt_i: str,
                attn_i: int,
                dyn_c: dict[str, object],
                stat_c: dict[str, object],
                r_seed: int,
            ) -> None:
                cand_slots = config.effective_motif_v3_num_candidates(ds_i, mc_i)
                cand_dim = config.effective_motif_v3_cand_dim(ds_i, mc_i)
                rng_r = np.random.default_rng(r_seed)
                max_diff = 0.0
                mdl_any: Any = mdl_i
                for t_i in range(n_roll):
                    tok = torch.from_numpy(
                        rng_r.integers(
                            0, constants.N_ARROW_CLASSES, size=(bsz, 1), dtype=np.int64
                        )
                    )
                    ax = torch.from_numpy(
                        rng_r.standard_normal((bsz, 1, ds_i.aux_dim)).astype(np.float32)
                    )
                    cf = torch.from_numpy(
                        rng_r.standard_normal((bsz, 1, cand_slots, cand_dim)).astype(
                            np.float32
                        )
                    )
                    ct = torch.from_numpy(
                        rng_r.integers(
                            0, 5, size=(bsz, 1, cand_slots, 4), dtype=np.int64
                        )
                    )
                    cv = torch.ones((bsz, 1, cand_slots), dtype=torch.bool)
                    with torch.no_grad():
                        o_d, dyn_c = mdl_any.forward_step(
                            tok,
                            ax,
                            dyn_c,
                            step_idx=t_i,
                            motif_cand_feats=cf,
                            motif_cand_targets=ct,
                            motif_cand_valid=cv,
                        )
                        o_s, stat_c = mdl_any.forward_step(
                            tok,
                            ax,
                            stat_c,
                            step_idx=torch.tensor(t_i, dtype=torch.long),
                            motif_cand_feats=cf,
                            motif_cand_targets=ct,
                            motif_cand_valid=cv,
                        )
                    ld = (
                        o_d["logits"][:, -1]
                        if o_d["logits"].ndim == 3
                        else o_d["logits"]
                    )
                    ls = (
                        o_s["logits"][:, -1]
                        if o_s["logits"].ndim == 3
                        else o_s["logits"]
                    )
                    max_diff = max(max_diff, float((ld - ls).abs().max().item()))
                self.assertLess(
                    max_diff, 1e-5, f"{mt_i}(attn={attn_i}) max_diff={max_diff}"
                )

            for idx, (mt, attn_layers) in enumerate(families):
                with self.subTest(model_type=mt, attn_layers=attn_layers):
                    torch.manual_seed(900 + idx)
                    ds = _make_ds_cfg(context_len=12)
                    mc = _make_model_cfg(mt)
                    if mt == constants.MODEL_TYPE_K4_DDCL:
                        mc = config.SelectionModelConfig(
                            **{**mc.__dict__, "ddcl_attn_layers": attn_layers}
                        )
                    exp = config.SelectionExperimentConfig(
                        dataset=ds, model=mc, run=config.SelectionRunConfig()
                    )
                    mdl = models.build_selection_model(exp).eval()

                    in1 = _make_inputs(mdl, ds, mc, 1000 + idx)
                    dyn1 = evaluation._init_member_cache_padded(
                        mdl,
                        ds,
                        mc,
                        batch_size=bsz,
                        bucket_len=bucket_len,
                        device=cpu,
                        amp_dtype=None,
                        act_dtype=torch.float32,
                        static_cache=False,
                        **in1,  # type: ignore[arg-type]
                    )
                    stat = evaluation._init_member_cache_padded(
                        mdl,
                        ds,
                        mc,
                        batch_size=bsz,
                        bucket_len=bucket_len,
                        device=cpu,
                        amp_dtype=None,
                        act_dtype=torch.float32,
                        static_cache=True,
                        **in1,  # type: ignore[arg-type]
                    )
                    _compare_roll(mdl, ds, mc, mt, attn_layers, dyn1, stat, 5000 + idx)

                    # Song-2 reset via _copy_static_song_cache_inputs must restore parity.
                    in2 = _make_inputs(mdl, ds, mc, 2000 + idx)
                    dyn2 = evaluation._init_member_cache_padded(
                        mdl,
                        ds,
                        mc,
                        batch_size=bsz,
                        bucket_len=bucket_len,
                        device=cpu,
                        amp_dtype=None,
                        act_dtype=torch.float32,
                        static_cache=False,
                        **in2,  # type: ignore[arg-type]
                    )
                    fresh_in2 = evaluation._init_member_cache_padded(
                        mdl,
                        ds,
                        mc,
                        batch_size=bsz,
                        bucket_len=bucket_len,
                        device=cpu,
                        amp_dtype=None,
                        act_dtype=torch.float32,
                        static_cache=False,
                        **in2,  # type: ignore[arg-type]
                    )
                    self.assertTrue(
                        evaluation._copy_static_song_cache_inputs(
                            stat, fresh_in2, batch_size=bsz
                        )
                    )
                    _compare_roll(mdl, ds, mc, mt, attn_layers, dyn2, stat, 6000 + idx)
        finally:
            torch.set_num_threads(prev_threads)

    def test_batched_ensemble_matches_serial_with_meta_stacker_and_distinct_backbones(
        self,
    ) -> None:
        """Batched ensemble matches serial across mixed lengths, seeds, meta_stacker & audio_ids."""
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cpu = torch.device("cpu")
            fams = (
                constants.MODEL_TYPE_DDC,
                constants.MODEL_TYPE_K4_DDCL,
                constants.MODEL_TYPE_K4_ITGPT,
                constants.MODEL_TYPE_K4_GLA,
            )
            members = [
                _build_model_and_exp(mt, context_len=12, seed=810 + i)
                for i, mt in enumerate(fams)
            ]
            # Deliberately give member 0 vs 1..3 distinct audio arrays to cover audio_id cache key.
            charts_by_song: list[list[datasets.SelectionChart]] = []
            for s_idx, n_s in enumerate((14, 9, 11)):
                c_a = _make_synthetic_chart(
                    n_s, seed=3100 + s_idx, song_key=f"ens_b/{s_idx}"
                )
                rng_b = np.random.default_rng(4100 + s_idx)
                alt_audio = rng_b.standard_normal(c_a.load_song_audio().shape).astype(
                    np.float32
                )  # type: ignore[union-attr]
                c_b = datasets.SelectionChart(
                    song_key=c_a.song_key,
                    difficulty=c_a.difficulty,
                    meter=c_a.meter,
                    bpm=c_a.bpm,
                    density=c_a.density,
                    times_sec=c_a.times_sec,
                    beats=c_a.beats,
                    arrow_codes=c_a.arrow_codes,
                    delta_beat_prev=c_a.delta_beat_prev,
                    delta_beat_next=c_a.delta_beat_next,
                    beat_phase=c_a.beat_phase,
                    hold_states=c_a.hold_states,
                    audio_path="",
                    _song_audio_loader=lambda frames=alt_audio: frames,
                )
                charts_by_song.append([c_a, c_b, c_a, c_a])

            torch.manual_seed(999)
            ms = meta_stacker.CausalEnsembleMetaStacker(
                n_models=len(members),
                top_k=16,
                seq_dim=16,
                model_families=fams,
                weights=(0.25, 0.25, 0.25, 0.25),
            ).eval()
            seeds = [101, 102, 103]

            for greedy in (True, False):
                with self.subTest(greedy=greedy):
                    batched = (
                        evaluation.generate_charts_ensemble_autoregressive_batched(
                            members,
                            charts_by_song,
                            [0.25, 0.25, 0.25, 0.25],
                            device=cpu,
                            greedy=greedy,
                            temperature=0.9,
                            top_p=0.95,
                            enforce_validity=True,
                            crossover_penalty=1.0,
                            doublestep_penalty=3.0,
                            note_kind_rate_control=not greedy,
                            seeds=seeds,
                            meta_stacker=ms,
                            compile_step=False,
                        )
                    )
                    for i, variants in enumerate(charts_by_song):
                        serial = evaluation.generate_chart_ensemble_autoregressive(
                            members,
                            variants,
                            [0.25, 0.25, 0.25, 0.25],
                            device=cpu,
                            greedy=greedy,
                            temperature=0.9,
                            top_p=0.95,
                            enforce_validity=True,
                            crossover_penalty=1.0,
                            doublestep_penalty=3.0,
                            note_kind_rate_control=not greedy,
                            seed=seeds[i],
                            meta_stacker=ms,
                            compile_step=False,
                        )
                        np.testing.assert_array_equal(batched[i], serial)
        finally:
            torch.set_num_threads(prev_threads)

    def test_incremental_update_consec_du_matches_causal_counts(self) -> None:
        """motif.update_consec_du matches motif._causal_consec_du_counts exactly."""
        rng = np.random.default_rng(77)
        codes = rng.integers(0, constants.N_ARROW_CLASSES, size=64, dtype=np.int64)
        batch_counts = motif._causal_consec_du_counts(codes, int(codes.size))
        cur = 0
        inc_counts: list[int] = []
        for code in codes:
            inc_counts.append(min(cur, 3))
            cur = motif.update_consec_du(cur, int(code))
        np.testing.assert_array_equal(
            np.asarray(inc_counts, dtype=np.int64), batch_counts
        )

    def test_doublestep_penalty_exact_masking_and_noop(self) -> None:
        """_apply_doublestep_penalty targets only hold-coincident doublesteps."""
        rng = np.random.default_rng(123)
        logits = rng.standard_normal(constants.N_ARROW_CLASSES).astype(np.float32)
        ds_state = hold_state.FootStanceState(
            last_foot="L",
            foot_l_panel=0,
            foot_r_panel=3,
            held_owner=((3, "R"),),
            prev_panel=0,
        )
        out = evaluation._apply_doublestep_penalty(logits, ds_state, penalty=3.0)
        diffs = logits - out

        # Single presses on panels != 0 leaving panel 3 held are penalized by 3.0.
        for code in (16, 4, 32, 8):  # D-tap, U-tap, D-hold, U-hold
            self.assertAlmostEqual(float(diffs[code]), 3.0, places=5)

        # Release-before/on-step, same-panel repeat, jumps, and release-only stay untouched.
        for code in (
            19,
            7,
            64,
            128,
            80,
            3,
            0,
        ):  # 19=0103, 7=0013, 64=1000, 80=1100, 3=0003
            self.assertAlmostEqual(float(diffs[code]), 0.0, places=5)

        # No-ops: disabled penalty, empty holds, or held panel owned by last_foot.
        self.assertIs(
            evaluation._apply_doublestep_penalty(logits, ds_state, penalty=0.0), logits
        )
        no_hold_state = hold_state.FootStanceState(
            last_foot="L", foot_l_panel=0, foot_r_panel=3, held_owner=(), prev_panel=0
        )
        self.assertIs(
            evaluation._apply_doublestep_penalty(logits, no_hold_state, penalty=3.0),
            logits,
        )
        same_foot_hold = hold_state.FootStanceState(
            last_foot="L",
            foot_l_panel=0,
            foot_r_panel=3,
            held_owner=((0, "L"),),
            prev_panel=0,
        )
        self.assertIs(
            evaluation._apply_doublestep_penalty(logits, same_foot_hold, penalty=3.0),
            logits,
        )

    def test_doublestep_penalty_klein4_mirror_equivariance(self) -> None:
        """_apply_doublestep_penalty commutes identically with all 4 Klein-4 mirrors."""
        rng = np.random.default_rng(456)
        logits = rng.standard_normal(constants.N_ARROW_CLASSES).astype(np.float32)
        states = (
            hold_state.FootStanceState(
                last_foot="L",
                foot_l_panel=0,
                foot_r_panel=3,
                held_owner=((3, "R"),),
                prev_panel=0,
            ),
            hold_state.FootStanceState(
                last_foot="R",
                foot_l_panel=2,
                foot_r_panel=1,
                held_owner=((2, "L"),),
                prev_panel=1,
            ),
            hold_state.FootStanceState(
                last_foot="L",
                foot_l_panel=2,
                foot_r_panel=0,
                held_owner=((0, "R"),),
                prev_panel=2,
            ),
        )
        for st in states:
            orig_out = evaluation._apply_doublestep_penalty(logits, st, penalty=3.0)
            for mode in range(4):
                p_perm = constants.MIRROR_PANEL_PERMS[mode]
                a_perm = constants.MIRROR_TABLES[mode]
                swap_lr = mode in (1, 3)

                def _swap_foot(f: str | None, *, do_swap: bool = swap_lr) -> str | None:
                    if not do_swap or f not in ("L", "R"):
                        return f
                    return "R" if f == "L" else "L"

                mir_l = st.foot_r_panel if swap_lr else st.foot_l_panel
                mir_r = st.foot_l_panel if swap_lr else st.foot_r_panel
                mir_st = hold_state.FootStanceState(
                    last_foot=_swap_foot(st.last_foot),
                    foot_l_panel=int(p_perm[mir_l]) if mir_l is not None else None,
                    foot_r_panel=int(p_perm[mir_r]) if mir_r is not None else None,
                    held_owner=tuple(
                        sorted(
                            (int(p_perm[p_h]), _swap_foot(owner) or owner)
                            for p_h, owner in st.held_owner
                        )
                    ),
                    prev_panel=(
                        int(p_perm[st.prev_panel])
                        if st.prev_panel is not None
                        else None
                    ),
                )
                mir_logits = hold_state.mirror_class_distribution(logits, mode)
                mir_out = evaluation._apply_doublestep_penalty(
                    mir_logits, mir_st, penalty=3.0
                )
                np.testing.assert_allclose(mir_out[a_perm], orig_out, atol=1e-6)

    def test_evict_stale_static_runners_keeps_only_active_shape(self) -> None:
        """_evict_stale_static_runners keeps only the active `(b_cnt, bucket_len)` entry."""
        mdl = torch.nn.Linear(4, 4)
        exp = config.SelectionExperimentConfig(
            dataset=_make_ds_cfg(16),
            model=_make_model_cfg(constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        key_old_b8 = (8, 1024, torch.bfloat16, True, 4, 8, True, 16)
        key_old_b16 = (16, 1024, torch.bfloat16, True, 4, 8, True, 16)
        key_active = (16, 2048, torch.bfloat16, True, 4, 8, True, 16)
        try:
            evaluation._STATIC_STEP_RUNNER_CACHE[mdl] = {
                key_old_b8: Any,  # type: ignore[dict-item]
                key_old_b16: Any,  # type: ignore[dict-item]
                key_active: Any,  # type: ignore[dict-item]
            }
            evicted = evaluation._evict_stale_static_runners(
                [(mdl, exp)],
                b_cnt=16,
                bucket_len=2048,
                device=torch.device("cpu"),
            )
            self.assertEqual(evicted, 2)
            self.assertEqual(
                list(evaluation._STATIC_STEP_RUNNER_CACHE[mdl].keys()), [key_active]
            )
        finally:
            evaluation._STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

    def test_guard_cuda_vram_headroom_and_reset_static_mutable_state(self) -> None:
        """_guard_cuda_vram_headroom evicts on low VRAM; _reset_static_mutable_state scrubs cache."""
        mdl = torch.nn.Linear(4, 4)
        exp = config.SelectionExperimentConfig(
            dataset=_make_ds_cfg(16),
            model=_make_model_cfg(constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        key_stale = (16, 1024, torch.bfloat16, True, 4, 8, True, 16)
        flushes_before = evaluation.get_static_step_runner_stats()["vram_guard_flushes"]
        try:
            evaluation._STATIC_STEP_RUNNER_CACHE[mdl] = {key_stale: Any}  # type: ignore[dict-item]
            with mock.patch.object(
                evaluation,
                "_cuda_vram_snapshot",
                return_value=(3.5, 6.0, 2.59, 8.59),
            ):
                triggered = evaluation._guard_cuda_vram_headroom(
                    [(mdl, exp)], b_cnt=16, bucket_len=2048, device=torch.device("cuda")
                )
            self.assertFalse(triggered)
            self.assertIn(key_stale, evaluation._STATIC_STEP_RUNNER_CACHE[mdl])

            with mock.patch.object(
                evaluation,
                "_cuda_vram_snapshot",
                side_effect=[(5.2, 7.8, 0.70, 8.59), (4.0, 4.5, 4.09, 8.59)],
            ):
                triggered = evaluation._guard_cuda_vram_headroom(
                    [(mdl, exp)], b_cnt=16, bucket_len=2048, device=torch.device("cuda")
                )
            self.assertTrue(triggered)
            self.assertEqual(evaluation._STATIC_STEP_RUNNER_CACHE[mdl], {})
            self.assertEqual(
                evaluation.get_static_step_runner_stats()["vram_guard_flushes"],
                flushes_before + 1,
            )
        finally:
            evaluation._STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

        ph = torch.ones((1, 4, 8), dtype=torch.float32)
        pc = torch.full((1, 4, 8), 2.0, dtype=torch.float32)
        dst_cache: dict[str, Any] = {
            "prefill_snapshot": {"lstm": (ph, pc)},
            "lstm_hidden": (
                torch.zeros((1, 8, 8), dtype=torch.float32),
                torch.zeros((1, 8, 8), dtype=torch.float32),
            ),
            "layer_states": [{"state": torch.ones((2, 4), dtype=torch.float32)}],
            "attn_kv_caches": [
                {
                    "k": torch.ones((2, 1, 4, 4)),
                    "v": torch.ones((2, 1, 4, 4)),
                    "step_of_slot": torch.tensor([0, 1, -1, -1], dtype=torch.long),
                }
            ],
            "memory_state": {
                "prev_h": torch.ones((2, 4)),
                "arrow_buf": torch.ones((2, 4)),
            },
        }
        evaluation._reset_static_mutable_state(dst_cache, batch_size=2)
        torch.testing.assert_close(dst_cache["lstm_hidden"][0], ph.repeat(1, 2, 1))
        torch.testing.assert_close(dst_cache["lstm_hidden"][1], pc.repeat(1, 2, 1))
        self.assertEqual(float(dst_cache["layer_states"][0]["state"].abs().sum()), 0.0)
        self.assertEqual(float(dst_cache["attn_kv_caches"][0]["k"].abs().sum()), 0.0)
        self.assertEqual(
            dst_cache["attn_kv_caches"][0]["step_of_slot"].tolist(), [-1, -1, -1, -1]
        )
        self.assertEqual(float(dst_cache["memory_state"]["prev_h"].abs().sum()), 0.0)
        self.assertEqual(float(dst_cache["memory_state"]["arrow_buf"].abs().sum()), 0.0)

    def test_pos_cache_is_bounded_across_distinct_lengths(self) -> None:
        """Attention _pos_cache stays bounded (<= 2) across varying sequence lengths."""
        film_blk = models._FiLMTransformerBlock(
            d_model=16, n_heads=2, dropout=0.0, is_causal=False, use_film=False
        ).eval()
        cross_blk = models._CrossAttentionBlock(
            d_model=16, n_heads=2, dropout=0.0, use_rel_pos_bias=True
        ).eval()
        for seq_len in (8, 12, 16, 20):
            x = torch.zeros((1, seq_len, 16), dtype=torch.float32)
            film_blk(x)
            cross_blk(x, x)
            self.assertLessEqual(len(film_blk._pos_cache), 2)
            self.assertLessEqual(len(cross_blk._pos_cache), 2)

    def test_valid_action_mask_lut_matches_reference(self) -> None:
        """O(1) valid_action_mask LUT matches per-panel StepMania hold validity rules."""
        digits = constants.ARROW_TO_DIGITS
        for hold_bits in range(16):
            holding = np.array(
                [(hold_bits >> col) & 1 for col in range(constants.N_PANELS)],
                dtype=np.float32,
            )
            for is_last_step in (False, True):
                for allow_empty in (False, True):
                    expected = np.ones((constants.N_ARROW_CLASSES,), dtype=bool)
                    for col in range(constants.N_PANELS):
                        col_d = digits[:, col]
                        if holding[col] > 0.5:
                            expected &= (
                                (col_d == 3)
                                if is_last_step
                                else ((col_d == 0) | (col_d == 3))
                            )
                        else:
                            expected &= (
                                ((col_d == 0) | (col_d == 1))
                                if is_last_step
                                else ((col_d == 0) | (col_d == 1) | (col_d == 2))
                            )
                    if not allow_empty:
                        ne = expected.copy()
                        ne[0] = False
                        if np.any(ne):
                            expected = ne
                    actual = hold_state.valid_action_mask(
                        holding, is_last_step=is_last_step, allow_empty=allow_empty
                    )
                    np.testing.assert_array_equal(actual, expected)

    def test_fused_ensemble_step_runner_matches_unfused_on_cuda(self) -> None:
        """Single fused CUDAGraph ensemble runner matches unfused CUDA parity & reuses hits."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        cuda = torch.device("cuda")
        fams = (constants.MODEL_TYPE_ITGPT, constants.MODEL_TYPE_K4_DDCL)
        members_cpu = [
            _build_model_and_exp(mt, context_len=12, seed=910 + i)
            for i, mt in enumerate(fams)
        ]
        members = [(m.to(cuda).eval(), exp) for m, exp in members_cpu]
        torch.manual_seed(777)
        ms = (
            meta_stacker.CausalEnsembleMetaStacker(
                n_models=len(members),
                top_k=16,
                seq_dim=16,
                model_families=fams,
                weights=(0.5, 0.5),
            )
            .to(cuda)
            .eval()
        )
        c1 = _make_synthetic_chart(12, seed=5100, song_key="fused/a")
        c2 = _make_synthetic_chart(14, seed=5101, song_key="fused/b")
        try:
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            unfused_1 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c1, c1]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=False,
            )
            caps_before = evaluation.get_static_step_runner_stats()["captures"]
            hits_before = evaluation.get_static_step_runner_stats()["hits"]
            fused_1 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c1, c1]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            caps_after = evaluation.get_static_step_runner_stats()["captures"]
            self.assertGreaterEqual(caps_after - caps_before, 2)
            _assert_freerun_parity(
                fused_1[0],
                unfused_1[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="fused vs unfused CUDAGraph parity mismatch on song 1",
            )
            fused_2 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c2, c2]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            unfused_2 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c2, c2]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=False,
            )
            hits_after = evaluation.get_static_step_runner_stats()["hits"]
            self.assertGreaterEqual(hits_after - hits_before, 2)
            self.assertTrue(
                all(
                    not runner._fuse_tail_in_graph
                    for runner in evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.values()
                )
            )
            _assert_freerun_parity(
                fused_2[0],
                unfused_2[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="fused reset_for_song parity mismatch on song 2",
            )
            # Clear B=16, capture B=32 (17 charts), verify eager reuses B=32 for B_raw=18
            # (same bucket=32) but re-captures exact B=16 for B_raw=3 instead of padding up.
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            fused_b32 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c1, c1] for _ in range(17)],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            self.assertEqual(len(fused_b32), 17)
            caps_mid = evaluation.get_static_step_runner_stats()["captures"]
            hits_mid = evaluation.get_static_step_runner_stats()["hits"]
            fused_b18 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c2, c2] if idx % 2 == 0 else [c1, c1] for idx in range(18)],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            stats_b18 = evaluation.get_static_step_runner_stats()
            self.assertEqual(stats_b18["captures"], caps_mid)
            self.assertGreaterEqual(stats_b18["hits"] - hits_mid, 2)
            _assert_freerun_parity(
                fused_b18[0],
                unfused_2[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="warm-B32 reuse parity mismatch on B_raw=18",
            )
            small_inputs = [[c2, c2], [c1, c1], [c2, c2]]
            fused_b3 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                small_inputs,
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            stats_end = evaluation.get_static_step_runner_stats()
            self.assertGreater(stats_end["captures"], caps_mid)
            self.assertIn(
                16, {int(k[0]) for k in evaluation._FUSED_ENSEMBLE_RUNNER_CACHE}
            )
            for idx_b, (got_arr, exp_arr) in enumerate(
                zip(fused_b3, [unfused_2[0], unfused_1[0], unfused_2[0]], strict=True)
            ):
                _assert_freerun_parity(
                    got_arr,
                    exp_arr,
                    model_type=constants.MODEL_TYPE_ITGPT,
                    err_msg=f"eager B=16 parity mismatch at index {idx_b}",
                )
            # Under compile_step_inductor=True, meta_stacker still stays outside CUDAGraph
            # (_fuse_tail_in_graph=False) and warm B=48 is reused for B_raw=17 (bucket=32).
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            with mock.patch("torch.compile", side_effect=lambda fn, **kw: fn):
                fused_b48 = evaluation.generate_charts_ensemble_autoregressive_batched(
                    members,
                    [[c1, c1] for _ in range(33)],
                    [0.5, 0.5],
                    device=cuda,
                    greedy=True,
                    meta_stacker=ms,
                    precision="fp32",
                    compile_step=True,
                    compile_step_inductor=True,
                )
                self.assertEqual(len(fused_b48), 33)
                self.assertTrue(
                    all(
                        not runner._fuse_tail_in_graph
                        for runner in evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.values()
                    )
                )
                caps_48 = evaluation.get_static_step_runner_stats()["captures"]
                hits_48 = evaluation.get_static_step_runner_stats()["hits"]
                fused_b17 = evaluation.generate_charts_ensemble_autoregressive_batched(
                    members,
                    [[c2, c2] for _ in range(17)],
                    [0.5, 0.5],
                    device=cuda,
                    greedy=True,
                    meta_stacker=ms,
                    precision="fp32",
                    compile_step=True,
                    compile_step_inductor=True,
                )
            stats_48 = evaluation.get_static_step_runner_stats()
            self.assertEqual(stats_48["captures"], caps_48)
            self.assertGreaterEqual(stats_48["hits"] - hits_48, 2)
            _assert_freerun_parity(
                fused_b17[0],
                unfused_2[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="warm-B48 Inductor reuse parity mismatch on B_raw=17",
            )
        finally:
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()

    def test_meta_stacker_single_step_gemm_gru_matches_sequence_gru(self) -> None:
        """Pure-GEMM T=1 GRU eval path matches nn.GRU sequence forward on CPU and CUDA."""
        devs = [torch.device("cpu")]
        if torch.cuda.is_available():
            devs.append(torch.device("cuda"))
        for dev in devs:
            torch.manual_seed(2026)
            ms = (
                meta_stacker.CausalEnsembleMetaStacker(
                    n_models=3,
                    top_k=12,
                    seq_dim=32,
                    model_families=("itgpt_transformer", "k4_ddcl", "k4_gla"),
                    weights=(0.4, 0.35, 0.25),
                )
                .to(dev)
                .eval()
            )
            bsz, seq_len, top_k = 4, 8, 12
            base_lp = torch.randn(
                (bsz, seq_len, top_k), device=dev, dtype=torch.float32
            )
            cand_xf = torch.randn(
                (bsz, seq_len, top_k, ms.n_cand_feats), device=dev, dtype=torch.float32
            )
            step_xf = torch.randn(
                (bsz, seq_len, ms.n_step_feats), device=dev, dtype=torch.float32
            )
            cand_valid = torch.ones((bsz, seq_len, top_k), device=dev, dtype=torch.bool)
            cand_valid[:, :, -1] = False
            with torch.inference_mode():
                seq_out = ms.forward(
                    base_lp, cand_xf, step_xf, cand_valid_mask=cand_valid
                )
                hid: torch.Tensor | None = None
                step_outs: list[torch.Tensor] = []
                for t in range(seq_len):
                    d_t, hid = ms.forward_step(
                        base_lp[:, t, :],
                        cand_xf[:, t, :, :],
                        step_xf[:, t, :],
                        hidden=hid,
                        cand_valid_mask=cand_valid[:, t, :],
                    )
                    step_outs.append(d_t)
                stacked = torch.stack(step_outs, dim=1)
            torch.testing.assert_close(stacked, seq_out, atol=1e-5, rtol=1e-5)

    def test_sample_from_logits_and_pinned_host_pair_parity(self) -> None:
        """Vectorized note-kind sampling matches sum reference & pinned staging works."""
        logits = np.linspace(-2.0, 2.0, constants.N_ARROW_CLASSES, dtype=np.float32)
        logits[1] = 4.5
        kind_src = np.exp(logits.astype(np.float64))
        kind_src /= kind_src.sum()
        expected_kp = np.array(
            [kind_src[list(idx)].sum() for idx in constants.NOTE_KIND_CLASS_INDICES]
        )
        np.testing.assert_allclose(
            evaluation._NOTE_KIND_MASK_MAT @ kind_src, expected_kp, atol=1e-12
        )
        for temp in (1.0, 0.85):
            for kp in (True, False):
                rng_a = np.random.default_rng(123)
                rng_b = np.random.default_rng(123)
                a = evaluation._sample_from_logits(
                    logits,
                    rng_a,
                    greedy=False,
                    temperature=temp,
                    top_p=0.95,
                    kind_preserving_top_p=kp,
                )
                b = evaluation._sample_from_logits(
                    logits,
                    rng_b,
                    greedy=False,
                    temperature=temp,
                    top_p=0.95,
                    kind_preserving_top_p=kp,
                )
                self.assertEqual(a, b)
                self.assertGreaterEqual(a, 0)
                self.assertLess(a, constants.N_ARROW_CLASSES)
        self.assertEqual(
            evaluation._sample_from_logits(
                logits, np.random.default_rng(0), greedy=True
            ),
            1,
        )
        t_host, arr_view = evaluation._alloc_pinned_host_pair((4, 8), torch.float32)
        self.assertEqual(arr_view.shape, (4, 8))
        arr_view[2, 3] = 7.5
        self.assertAlmostEqual(float(t_host[2, 3].item()), 7.5)


if __name__ == "__main__":
    unittest.main()
