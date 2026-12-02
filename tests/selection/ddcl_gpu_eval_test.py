"""Unit tests for PR #41: GPU-side unfold DDCL validation & low-VRAM cap."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    models,
    trainers,
)
from stepcovnet.selection import (
    eval as selection_eval,
)


def _make_chart(
    song_key: str,
    n_steps: int,
    seed: int,
    *,
    song_audio: np.ndarray | None = None,
    difficulty: str = "hard",
) -> datasets.SelectionChart:
    """Create a synthetic SelectionChart with causal states & optional audio."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0.2, 0.2 * n_steps, n_steps, dtype=np.float64)
    beats = times * 2.0
    taps = np.array([1, 4, 16, 64, 5, 17], dtype=np.int64)
    codes = rng.choice(taps, size=n_steps).astype(np.int64)
    dp = np.full((n_steps,), 0.5, dtype=np.float32)
    dp[0] = 0.0
    dn = np.full((n_steps,), 0.5, dtype=np.float32)
    dn[-1] = 0.0
    bp = np.mod(beats, 1.0).astype(np.float32)
    hs = hold_state.compute_causal_hold_states(codes)
    pr = hold_state.compute_causal_panel_recency(codes, beats)
    fs = hold_state.compute_causal_foot_stance(codes, beats, times)
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=8,
        bpm=120.0,
        density=2.5,
        times_sec=times,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=dp,
        delta_beat_next=dn,
        beat_phase=bp,
        hold_states=hs,
        audio_path="",
        panel_recency=pr,
        foot_stance=fs,
        _song_audio_loader=(
            (lambda a=song_audio: a) if song_audio is not None else None
        ),
    )


def _make_ddcl_exp(
    *,
    model_type: str = constants.MODEL_TYPE_DDCL,
    audio_feature_type: str = constants.AUDIO_TYPE_MERT,
    audio_radius: int = 3,
    context_len: int = 8,
    ddcl_audio_steps: int = 4,
    mert_dim: int = 16,
    use_cnn_audio: bool = False,
    use_future_rhythm: bool = True,
    use_biaudio: bool = True,
    use_motif_v3: bool = True,
    use_causal_song_memory: bool = True,
    ddcl_attn_layers: int = 0,
    ddcl_attn_heads: int = 8,
) -> config.SelectionExperimentConfig:
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=audio_feature_type,
        audio_radius=audio_radius,
        context_len=context_len,
        ddcl_audio_steps=ddcl_audio_steps,
        ddcl_target_steps=1,
        mirror_augment=True,
        mirror_modes=(0,),
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_density_input=True,
        use_difficulty_input=True,
        use_mert_accent_input=(audio_feature_type == constants.AUDIO_TYPE_MERT),
        use_motif_input=use_motif_v3,
        motif_version=3 if use_motif_v3 else 1,
        use_motif_v3_prev_cont=use_motif_v3,
        use_motif_v3_rhythm_context=use_motif_v3,
        use_future_rhythm_lookahead=use_future_rhythm,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
    )
    lstm_units = 128 if model_type == constants.MODEL_TYPE_K4_DDCL else 32
    fc_dims = (64, 32) if model_type == constants.MODEL_TYPE_K4_DDCL else (32, 16)
    mc = config.SelectionModelConfig(
        model_type=model_type,
        lstm_units=lstm_units,
        lstm_layers=2,
        lstm_dropout=0.0,
        fc_dims=fc_dims,
        fc_dropout=0.0,
        use_cnn_audio=use_cnn_audio,
        use_ddcl_future_rhythm=use_future_rhythm,
        use_ddcl_target_aux_skip=True,
        ddcl_target_aux_skip_dim=8,
        mert_dim=mert_dim,
        ddcl_mert_hidden_dim=16,
        use_biaudio_encoder=use_biaudio,
        biaudio_layers=1,
        use_motif_v3_attention=use_motif_v3,
        use_motif_v3_pointer_copy=use_motif_v3,
        motif_v3_dim=16,
        use_causal_song_memory=use_causal_song_memory,
        causal_song_memory_dim=16,
        ddcl_attn_layers=ddcl_attn_layers,
        ddcl_attn_heads=ddcl_attn_heads,
        dropout_rate=0.0,
    )
    return config.SelectionExperimentConfig(
        dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
    )


def _run_dispatch_with_capture(
    model: torch.nn.Module,
    charts: list[datasets.SelectionChart],
    exp: config.SelectionExperimentConfig,
    *,
    use_unfold: bool,
    k4_tta: bool,
    audio_corruption: str = constants.GROUNDING_NONE,
    ddcl_batch_size: int = 16,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, list[torch.Tensor]]]:
    """Run _dispatch_ddcl_charts_flattened while capturing input mini-batches."""
    final_out: list[np.ndarray | None] = [None] * len(charts)
    m0_out: list[np.ndarray | None] = [None] * len(charts)
    captured: dict[str, list[torch.Tensor]] = {}
    orig_eval_batch = evaluation._eval_ddcl_device_batch

    def _wrapped_eval_batch(
        eval_m: torch.nn.Module,
        prev_t: torch.Tensor,
        aux_t: torch.Tensor,
        kwargs: dict[str, object],
        dev: torch.device,
        eval_amp: torch.dtype | None,
    ) -> np.ndarray:
        captured.setdefault("prev_tokens", []).append(prev_t.detach().cpu().clone())
        captured.setdefault("aux", []).append(aux_t.detach().cpu().clone())
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                captured.setdefault(k, []).append(v.detach().cpu().clone())
        return orig_eval_batch(eval_m, prev_t, aux_t, kwargs, dev, eval_amp)

    def _on_chart(
        c_idx: int,
        _ch: datasets.SelectionChart,
        final_lg: np.ndarray,
        m0_lg: np.ndarray,
    ) -> None:
        final_out[c_idx] = final_lg
        m0_out[c_idx] = m0_lg

    non_empty = [(i, ch) for i, ch in enumerate(charts) if ch.n_steps > 0]
    with mock.patch.object(
        evaluation, "_eval_ddcl_device_batch", side_effect=_wrapped_eval_batch
    ):
        evaluation._dispatch_ddcl_charts_flattened(
            model,
            non_empty,
            exp,
            device=torch.device("cpu"),
            audio_corruption=audio_corruption,
            seed=42,
            k4_tta=k4_tta,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=True,
            eval_amp=None,
            use_tpu=False,
            ddcl_batch_size=ddcl_batch_size,
            on_chart_logits=_on_chart,
            _use_unfold_path=use_unfold,
        )
    return (
        [a for a in final_out if a is not None],
        [a for a in m0_out if a is not None],
        captured,
    )


class DdclGpuEvalTest(unittest.TestCase):
    """Verify bit-exact GPU unfold DDCL validation, EMA super-chunks, & VRAM cap."""

    def test_ddcl_unfold_input_and_output_parity_mert_all_features(self) -> None:
        """Unfold path matches legacy inputs and logits < 1e-5 across corruptions."""
        torch.manual_seed(4101)
        exp = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_DDCL,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            context_len=8,
            ddcl_audio_steps=4,
        )
        model = models.build_selection_model(exp).eval()
        rng = np.random.default_rng(7)
        # Mixed lengths: n < k_steps (3), n < ctx (6), n == ctx (8), n > step_bs (15).
        lengths = [3, 6, 8, 15]
        charts = [
            _make_chart(
                f"s_{i}",
                ln,
                100 + i,
                song_audio=rng.normal(0.0, 1.0, size=(100, 16)).astype(np.float32),
            )
            for i, ln in enumerate(lengths)
        ]
        # Force ddcl_batch_size=16 with m_cnt=4 -> step_bs=4 (< chart lengths 6, 8, 15).
        for corr in (
            constants.GROUNDING_NONE,
            constants.GROUNDING_SHUFFLE,
            constants.GROUNDING_ZEROS,
        ):
            fin_u, m0_u, cap_u = _run_dispatch_with_capture(
                model,
                charts,
                exp,
                use_unfold=True,
                k4_tta=True,
                audio_corruption=corr,
                ddcl_batch_size=16,
            )
            # Also test single-chart chunking vs legacy single-chunk parity on inputs.
            fin_l, m0_l, _ = _run_dispatch_with_capture(
                model,
                charts,
                exp,
                use_unfold=False,
                k4_tta=True,
                audio_corruption=corr,
                ddcl_batch_size=16,
            )
            for a, b in zip(fin_u, fin_l, strict=True):
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)
            for a, b in zip(m0_u, m0_l, strict=True):
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)

            # Verify input tensor parity directly per chart with ddcl_batch_size=1024
            # (so both paths evaluate 1 full chart per batch in identical mode order).
            for ch_one in charts:
                fin_1u, _, cap_1u = _run_dispatch_with_capture(
                    model,
                    [ch_one],
                    exp,
                    use_unfold=True,
                    k4_tta=True,
                    audio_corruption=corr,
                    ddcl_batch_size=1024,
                )
                fin_1l, _, cap_1l = _run_dispatch_with_capture(
                    model,
                    [ch_one],
                    exp,
                    use_unfold=False,
                    k4_tta=True,
                    audio_corruption=corr,
                    ddcl_batch_size=1024,
                )
                self.assertEqual(set(cap_1u.keys()), set(cap_1l.keys()))
                for key in cap_1u:
                    t_u = torch.cat(cap_1u[key], dim=0)
                    t_l = torch.cat(cap_1l[key], dim=0)
                    self.assertEqual(t_u.shape, t_l.shape)
                    if t_u.dtype.is_floating_point:
                        self.assertLessEqual(
                            float((t_u - t_l).abs().max().item()), 1e-6
                        )
                    else:
                        self.assertTrue(torch.equal(t_u, t_l))
                self.assertLessEqual(float(np.max(np.abs(fin_1u[0] - fin_1l[0]))), 1e-5)

    def test_k4_ddcl_attn_unfold_parity_and_low_vram_batch_cap(self) -> None:
        """K4StreamDdclSelectionModel w/ ddcl_attn_layers=2 parity & <20GiB cap."""
        torch.manual_seed(4102)
        exp = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            context_len=8,
            ddcl_audio_steps=4,
            ddcl_attn_layers=2,
            ddcl_attn_heads=8,
        )
        model = models.build_selection_model(exp).eval()
        rng = np.random.default_rng(19)
        charts = [
            _make_chart(
                f"k4_{i}",
                ln,
                200 + i,
                song_audio=rng.normal(0.0, 1.0, size=(80, 16)).astype(np.float32),
            )
            for i, ln in enumerate([5, 11])
        ]
        fin_u, m0_u, _ = _run_dispatch_with_capture(
            model, charts, exp, use_unfold=True, k4_tta=False, ddcl_batch_size=4
        )
        fin_l, m0_l, _ = _run_dispatch_with_capture(
            model, charts, exp, use_unfold=False, k4_tta=False, ddcl_batch_size=4
        )
        for a, b in zip(fin_u, fin_l, strict=True):
            self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)
        for a, b in zip(m0_u, m0_l, strict=True):
            self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)

        # Verify #1249 low-VRAM (<20 GiB) cap for k4_ddcl with ddcl_attn_layers > 0.
        cuda_dev = torch.device("cuda", 0)
        mc_no_attn = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            lstm_units=128,
            ddcl_attn_layers=0,
        )
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=types.SimpleNamespace(total_memory=15 * (1024**3)),
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=exp.model
                ),
                256,
            )
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=mc_no_attn
                ),
                1024,
            )
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, 512, model_config=exp.model
                ),
                512,
            )
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=types.SimpleNamespace(total_memory=40 * (1024**3)),
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_eval_batch_size(
                    cuda_dev, None, model_config=exp.model
                ),
                1024,
            )

    def test_dual_ema_unfold_superchunks_parity(self) -> None:
        """evaluate_selection_charts_with_ema matches exact between unfold & legacy."""
        torch.manual_seed(4103)
        exp = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_DDCL,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            context_len=8,
            ddcl_audio_steps=4,
        )
        model = models.build_selection_model(exp).eval()
        ema = runtime.ModelEMA(model, momentum=0.9)
        for p in model.parameters():
            with torch.no_grad():
                p.add_(0.05)

        rng = np.random.default_rng(29)
        charts = [
            _make_chart(
                f"ema_{i}",
                ln,
                300 + i,
                song_audio=rng.normal(0.0, 1.0, size=(100, 16)).astype(np.float32),
                difficulty="hard" if i % 2 == 0 else "medium",
            )
            for i, ln in enumerate([4, 8, 13, 19])
        ]

        orig_dispatch = evaluation._dispatch_ddcl_charts_flattened
        with (
            mock.patch.object(
                evaluation, "_resolve_dual_ema_cache_bytes", return_value=4096
            ),
            mock.patch.object(
                evaluation,
                "_dispatch_ddcl_charts_flattened",
                side_effect=functools.partial(orig_dispatch, _use_unfold_path=True),
            ),
        ):
            raw_u, ema_u = evaluation.evaluate_selection_charts_with_ema(
                model,
                charts,
                exp,
                ema=ema,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=8,
            )

        with (
            mock.patch.object(
                evaluation, "_resolve_dual_ema_cache_bytes", return_value=4096
            ),
            mock.patch.object(
                evaluation,
                "_dispatch_ddcl_charts_flattened",
                side_effect=functools.partial(orig_dispatch, _use_unfold_path=False),
            ),
        ):
            raw_l, ema_l = evaluation.evaluate_selection_charts_with_ema(
                model,
                charts,
                exp,
                ema=ema,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=8,
            )

        for rep_u, rep_l in ((raw_u, raw_l), (ema_u, ema_l)):
            for k in ("loss", "top1_acc", "hold_acc", "jump_acc", "arrow_dist_match"):
                self.assertAlmostEqual(
                    float(rep_u["micro"][k]), float(rep_l["micro"][k]), places=5
                )
            for k in ("loss", "top1_acc", "hold_acc"):
                self.assertAlmostEqual(
                    float(rep_u["macro"][k]), float(rep_l["macro"][k]), places=5
                )

    def test_ddcl_unfold_parity_audio_none_and_mel(self) -> None:
        """Unfold path matches legacy across AUDIO_TYPE_NONE and AUDIO_TYPE_MEL."""
        torch.manual_seed(4104)
        exp_none = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_DDCL,
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
            ddcl_audio_steps=4,
            use_future_rhythm=True,
        )
        m_none = models.build_selection_model(exp_none).eval()
        charts_none = [
            _make_chart(f"none_{i}", ln, 400 + i) for i, ln in enumerate([3, 9])
        ]
        fin_nu, m0_nu, _ = _run_dispatch_with_capture(
            m_none,
            charts_none,
            exp_none,
            use_unfold=True,
            k4_tta=False,
            ddcl_batch_size=4,
        )
        fin_nl, m0_nl, _ = _run_dispatch_with_capture(
            m_none,
            charts_none,
            exp_none,
            use_unfold=False,
            k4_tta=False,
            ddcl_batch_size=4,
        )
        for a, b in zip(fin_nu + m0_nu, fin_nl + m0_nl, strict=True):
            self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)

        for use_cnn in (False, True):
            torch.manual_seed(4105 + int(use_cnn))
            exp_mel = _make_ddcl_exp(
                model_type=constants.MODEL_TYPE_DDCL,
                audio_feature_type=constants.AUDIO_TYPE_MEL,
                audio_radius=3,
                context_len=6,
                ddcl_audio_steps=4,
                use_cnn_audio=use_cnn,
                use_future_rhythm=True,
            )
            m_mel = models.build_selection_model(exp_mel).eval()
            rng = np.random.default_rng(37 + int(use_cnn))
            charts_mel = [
                _make_chart(
                    f"mel_{i}",
                    ln,
                    500 + i,
                    song_audio=rng.normal(
                        0.0,
                        1.0,
                        size=(250, constants.MEL_N_MELS, constants.MEL_N_CHANNELS),
                    ).astype(np.float32),
                )
                for i, ln in enumerate([3, 9])
            ]
            fin_mu, m0_mu, _ = _run_dispatch_with_capture(
                m_mel,
                charts_mel,
                exp_mel,
                use_unfold=True,
                k4_tta=True,
                ddcl_batch_size=16,
            )
            fin_ml, m0_ml, _ = _run_dispatch_with_capture(
                m_mel,
                charts_mel,
                exp_mel,
                use_unfold=False,
                k4_tta=True,
                ddcl_batch_size=16,
            )
            for a, b in zip(fin_mu + m0_mu, fin_ml + m0_ml, strict=True):
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-5)

    def test_multi_target_ddcl_target_steps_and_trainer_forwarding(self) -> None:
        """PR #42: ddcl_target_steps=4/8 unfold parity & in-loop trainer forwarding."""
        self.assertEqual(
            inspect.signature(evaluation.evaluate_selection_charts)
            .parameters["ddcl_target_steps"]
            .default,
            1,
        )
        self.assertEqual(
            inspect.signature(evaluation.evaluate_selection_charts_with_ema)
            .parameters["ddcl_target_steps"]
            .default,
            1,
        )

        lengths = [3, 8, 11, 19]
        rng = np.random.default_rng(77)
        for model_type, attn_layers in (
            (constants.MODEL_TYPE_DDCL, 0),
            (constants.MODEL_TYPE_K4_DDCL, 2),
        ):
            torch.manual_seed(4201 + attn_layers)
            exp = _make_ddcl_exp(
                model_type=model_type,
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=12,
                ddcl_audio_steps=4,
                ddcl_attn_layers=attn_layers,
                ddcl_attn_heads=8,
            )
            model = models.build_selection_model(exp).eval()
            charts = [
                _make_chart(
                    f"mt_{model_type}_{i}",
                    ln,
                    600 + i,
                    song_audio=rng.normal(0.0, 1.0, size=(120, 16)).astype(np.float32),
                )
                for i, ln in enumerate(lengths)
            ]

            for k_tgt in (4, 8):
                out_list: list[np.ndarray | None] = [None] * len(charts)

                def _on_mt(
                    c_idx: int,
                    _ch: datasets.SelectionChart,
                    final_lg: np.ndarray,
                    _m0: np.ndarray,
                    dst: list[np.ndarray | None] = out_list,
                ) -> None:
                    dst[c_idx] = final_lg

                evaluation._dispatch_ddcl_charts_flattened(
                    model,
                    [(i, ch) for i, ch in enumerate(charts)],
                    exp,
                    device=torch.device("cpu"),
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=42,
                    k4_tta=False,
                    k4_tta_blend_mode="probs",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=32,
                    on_chart_logits=_on_mt,
                    ddcl_target_steps=k_tgt,
                    _use_unfold_path=True,
                )
                for ch, got in zip(charts, out_list, strict=True):
                    assert got is not None
                    n = int(ch.n_steps)
                    self.assertEqual(got.shape, (n, constants.N_ARROW_CLASSES))
                    self.assertTrue(np.all(np.isfinite(got)))

                    # Compare against manual direct model(..., target_steps=k_eff) calls.
                    k_eff = min(k_tgt, n, exp.dataset.context_len)
                    full_blocks = n // k_eff
                    rem = n % k_eff
                    anchors = [(j + 1) * k_eff - 1 for j in range(full_blocks)] + (
                        [n - 1] if rem > 0 else []
                    )
                    manual = np.empty((n, constants.N_ARROW_CLASSES), dtype=np.float32)
                    with torch.no_grad():
                        for g_i, anch in enumerate(anchors):
                            t_grid = np.arange(
                                anch - k_eff + 1, anch + 1, dtype=np.int64
                            )
                            hist_d = datasets.build_ddcl_step_examples(
                                ch,
                                np.array([anch], dtype=np.int64),
                                exp.dataset,
                                mirror_mode=0,
                                include_future_rhythm=True,
                                include_motif_v3=True,
                                motif_v3_top_k=config.effective_motif_top_k(
                                    exp.dataset, exp.model
                                ),
                            )
                            step_d = datasets.build_ddcl_step_examples(
                                ch,
                                t_grid,
                                exp.dataset,
                                mirror_mode=0,
                                include_future_rhythm=True,
                                include_motif_v3=True,
                                motif_v3_top_k=config.effective_motif_top_k(
                                    exp.dataset, exp.model
                                ),
                            )
                            pred = (
                                model(
                                    torch.from_numpy(hist_d["prev_tokens"]),
                                    torch.from_numpy(hist_d["aux"]),
                                    past_audio=torch.from_numpy(
                                        step_d["past_audio"]
                                    ).unsqueeze(0),
                                    future_audio=torch.from_numpy(
                                        step_d["future_audio"]
                                    ).unsqueeze(0),
                                    future_rhythm=torch.from_numpy(
                                        step_d["future_rhythm"]
                                    ).unsqueeze(0),
                                    motif_cand_feats=torch.from_numpy(
                                        step_d["motif_cand_feats"]
                                    ).unsqueeze(0),
                                    motif_cand_targets=torch.from_numpy(
                                        step_d["motif_cand_targets"]
                                    ).unsqueeze(0),
                                    motif_cand_valid=torch.from_numpy(
                                        step_d["motif_cand_valid"]
                                    ).unsqueeze(0),
                                    target_steps=k_eff,
                                )["logits"][0]
                                .numpy()
                                .astype(np.float32)
                            )
                            if g_i < full_blocks:
                                manual[g_i * k_eff : (g_i + 1) * k_eff] = pred
                            else:
                                manual[n - rem : n] = pred[-rem:]
                    self.assertLessEqual(float(np.max(np.abs(got - manual))), 1e-5)

        # Dual-EMA parity at ddcl_target_steps=4 with k4_tta=True.
        ema = runtime.ModelEMA(model, momentum=0.9)
        orig_dispatch = evaluation._dispatch_ddcl_charts_flattened
        with mock.patch.object(
            evaluation,
            "_dispatch_ddcl_charts_flattened",
            side_effect=functools.partial(orig_dispatch, _use_unfold_path=True),
        ):
            raw_mt, ema_mt = evaluation.evaluate_selection_charts_with_ema(
                model,
                charts,
                exp,
                ema=ema,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=8,
                ddcl_target_steps=4,
            )
        self.assertTrue(np.isfinite(raw_mt["micro"]["loss"]))
        self.assertTrue(np.isfinite(ema_mt["micro"]["loss"]))

        # Verify trainers.train_selection forwards ddcl_target_steps=ds.ddcl_target_steps.
        seen_target_steps: list[int] = []
        orig_eval_fn = evaluation.evaluate_selection_charts
        orig_ema_fn = evaluation.evaluate_selection_charts_with_ema

        def _spy_eval(*args: object, **kwargs: object) -> dict[str, object]:
            seen_target_steps.append(int(kwargs.get("ddcl_target_steps", -1)))
            return orig_eval_fn(*args, **kwargs)  # type: ignore[arg-type]

        def _spy_ema(
            *args: object, **kwargs: object
        ) -> tuple[dict[str, object], dict[str, object]]:
            seen_target_steps.append(int(kwargs.get("ddcl_target_steps", -1)))
            return orig_ema_fn(*args, **kwargs)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmpdir:
            tr_ds = dataclasses.replace(exp.dataset, ddcl_target_steps=4, batch_size=4)
            tr_exp = config.SelectionExperimentConfig(
                dataset=tr_ds,
                model=exp.model,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    model_output_dir=str(pathlib.Path(tmpdir) / "mt_run"),
                    log_dir=str(pathlib.Path(tmpdir) / "mt_logs"),
                    use_ema=True,
                    eval_ema_from_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                ),
            )
            with (
                mock.patch.object(
                    datasets,
                    "load_selection_split",
                    side_effect=[charts[:2], charts[2:]],
                ),
                mock.patch.object(
                    evaluation, "evaluate_selection_charts", side_effect=_spy_eval
                ),
                mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts_with_ema",
                    side_effect=_spy_ema,
                ),
            ):
                trainers.train_selection(tr_exp, device="cpu")
        self.assertEqual(seen_target_steps, [4])

    def test_packed_unfold_ddcl_cross_chart_batching_parity(self) -> None:
        """Cross-chart anchor packing matches un-packed unfold & direct model calls."""
        lengths = [3, 7, 10, 15, 17]
        rng = np.random.default_rng(177)
        for model_type, attn_layers in (
            (constants.MODEL_TYPE_DDCL, 0),
            (constants.MODEL_TYPE_K4_DDCL, 2),
        ):
            torch.manual_seed(5301 + attn_layers)
            exp = _make_ddcl_exp(
                model_type=model_type,
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=12,
                ddcl_audio_steps=4,
                ddcl_attn_layers=attn_layers,
                ddcl_attn_heads=8,
            )
            model = models.build_selection_model(exp).eval()
            charts = [
                _make_chart(
                    f"packed_{model_type}_{i}",
                    ln,
                    700 + i,
                    song_audio=rng.normal(0.0, 1.0, size=(120, 16)).astype(np.float32),
                )
                for i, ln in enumerate(lengths)
            ]
            pairs = [(i, ch) for i, ch in enumerate(charts)]

            for k4_tta in (False, True):
                packed_out: list[np.ndarray | None] = [None] * len(charts)
                ref_out: list[np.ndarray | None] = [None] * len(charts)

                def _collector(
                    dst: list[np.ndarray | None],
                ):
                    def _cb(
                        ch_idx: int,
                        _ch: datasets.SelectionChart,
                        final_lg: np.ndarray,
                        _m0: np.ndarray,
                    ) -> None:
                        dst[ch_idx] = final_lg

                    return _cb

                # Small ddcl_batch_size forces cross-chart packing and multiple flushes.
                evaluation._dispatch_ddcl_charts_flattened(
                    model,
                    pairs,
                    exp,
                    device=torch.device("cpu"),
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=42,
                    k4_tta=k4_tta,
                    k4_tta_blend_mode="probs",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8 if k4_tta else 4,
                    on_chart_logits=_collector(packed_out),
                    ddcl_target_steps=4,
                    _use_unfold_path=True,
                )
                evaluation._dispatch_ddcl_charts_flattened(
                    model,
                    pairs,
                    exp,
                    device=torch.device("cpu"),
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=42,
                    k4_tta=False,
                    k4_tta_blend_mode="probs",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=1024,
                    on_chart_logits=_collector(ref_out),
                    ddcl_target_steps=4,
                    _use_unfold_path=True,
                )
                for c_idx, got in enumerate(packed_out):
                    assert got is not None
                    if not k4_tta:
                        ref = ref_out[c_idx]
                        assert ref is not None
                        np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)
                    self.assertEqual(
                        got.shape, (lengths[c_idx], constants.N_ARROW_CLASSES)
                    )
                    self.assertTrue(np.all(np.isfinite(got)))

                # Verify K4-TTA packed output matches un-packed per-chart unfold.
                if k4_tta:
                    modes = constants.MIRROR_MODES
                    for c_idx, ch in enumerate(charts):
                        payload = evaluation._build_ddcl_gpu_chart_payload(
                            c_idx,
                            ch,
                            exp,
                            modes=modes,
                            device=torch.device("cpu"),
                            eval_amp=None,
                            audio_corruption=constants.GROUNDING_NONE,
                            seed=42,
                            include_motif_v3=True,
                            motif_v3_k=config.effective_motif_top_k(
                                exp.dataset, exp.model
                            ),
                        )
                        assert payload is not None
                        unpacked: list[np.ndarray] = []
                        evaluation._eval_ddcl_unfolded_chart(
                            model,
                            payload,
                            ctx=exp.dataset.context_len,
                            k_steps=exp.dataset.ddcl_audio_steps,
                            step_bs=256,
                            modes=modes,
                            device=torch.device("cpu"),
                            eval_amp=None,
                            k4_tta=True,
                            k4_tta_blend_mode="probs",
                            k4_tta_keep_step0=True,
                            on_chart_logits=lambda _i, _c, lg, _m0, dst=unpacked: (
                                dst.append(lg)
                            ),
                            ddcl_target_steps=4,
                        )
                        expected = unpacked[0]
                        got = packed_out[c_idx]
                        assert got is not None
                        np.testing.assert_allclose(got, expected, atol=1e-4, rtol=1e-4)

        # Verify <10 GiB CUDA caps all DDCL models (including lstm_units=1024) to 128 rows.
        props_8g = mock.Mock(total_memory=8 * 1024**3)
        mc_1024 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            lstm_units=1024,
            ddcl_attn_layers=0,
        )
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                torch.cuda, "get_device_properties", return_value=props_8g
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_unfold_anchor_batch_size(
                    torch.device("cuda"), 1024, 4, model_config=mc_1024
                ),
                32,
            )
        self.assertEqual(
            evaluation._resolve_ddcl_unfold_anchor_batch_size(
                torch.device("cpu"), 1024, 1, k_eff=8
            ),
            4
            * evaluation._resolve_ddcl_unfold_anchor_batch_size(
                torch.device("cpu"), 1024, 1, k_eff=32
            ),
        )

    def test_resolve_effective_ddcl_target_steps_and_trainer_eval_wiring(
        self,
    ) -> None:
        """Shared resolve_effective_ddcl_target_steps wires cleanly into train/eval."""
        fn = evaluation.resolve_effective_ddcl_target_steps
        cuda_dev = torch.device("cuda", 0)
        base_lstm = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            context_len=512,
            ddcl_attn_layers=0,
        )
        self.assertEqual(
            fn(
                0,
                dataclasses.replace(
                    base_lstm,
                    dataset=dataclasses.replace(base_lstm.dataset, ddcl_target_steps=8),
                ),
                cuda_dev,
            ),
            64,
        )
        self.assertEqual(
            fn(
                0,
                dataclasses.replace(
                    base_lstm,
                    dataset=dataclasses.replace(
                        base_lstm.dataset, context_len=384, ddcl_target_steps=8
                    ),
                    model=dataclasses.replace(base_lstm.model, ddcl_attn_layers=2),
                ),
                cuda_dev,
            ),
            8,
        )
        self.assertEqual(fn(0, base_lstm, cuda_dev), 1)
        self.assertEqual(
            fn(
                0,
                dataclasses.replace(
                    base_lstm,
                    dataset=dataclasses.replace(base_lstm.dataset, ddcl_target_steps=8),
                    model=dataclasses.replace(
                        base_lstm.model, model_type=constants.MODEL_TYPE_K4_ITGPT
                    ),
                ),
                cuda_dev,
            ),
            1,
        )
        self.assertEqual(fn(16, base_lstm, cuda_dev), 16)

        rng = np.random.default_rng(123)
        charts = [
            _make_chart(
                f"wire_{i}",
                10,
                900 + i,
                song_audio=rng.normal(0.0, 1.0, size=(80, 16)).astype(np.float32),
            )
            for i in range(4)
        ]

        # 1) Verify trainers.train_selection forwards 64 for pure-LSTM (ctx=256, t=8)
        #    and forwards 8 for ddcl_attn_layers=2.
        for attn_layers, expected_t in ((0, 64), (2, 8)):
            exp = _make_ddcl_exp(
                model_type=constants.MODEL_TYPE_K4_DDCL,
                context_len=256,
                ddcl_audio_steps=4,
                ddcl_attn_layers=attn_layers,
                ddcl_attn_heads=8,
            )
            tr_ds = dataclasses.replace(exp.dataset, ddcl_target_steps=8, batch_size=4)
            seen_target_steps: list[int] = []
            orig_eval_fn = evaluation.evaluate_selection_charts

            def _spy_eval(
                *args: object,
                dst: list[int] = seen_target_steps,
                orig_fn: object = orig_eval_fn,
                **kwargs: object,
            ) -> dict[str, object]:
                dst.append(int(kwargs.get("ddcl_target_steps", -1)))
                return orig_fn(*args, **kwargs)  # type: ignore[operator]

            with tempfile.TemporaryDirectory() as tmpdir:
                tr_exp = config.SelectionExperimentConfig(
                    dataset=tr_ds,
                    model=exp.model,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        model_output_dir=str(pathlib.Path(tmpdir) / "run"),
                        log_dir=str(pathlib.Path(tmpdir) / "logs"),
                        use_ema=False,
                        eval_every_epochs=1,
                        mixed_precision=False,
                    ),
                )
                with (
                    mock.patch.object(
                        datasets,
                        "load_selection_split",
                        side_effect=[charts[:2], charts[2:]],
                    ),
                    mock.patch.object(
                        evaluation, "evaluate_selection_charts", side_effect=_spy_eval
                    ),
                ):
                    trainers.train_selection(tr_exp, device="cpu")
            self.assertEqual(seen_target_steps, [expected_t])

        # 2) Verify selection_eval._evaluate_loaded_model + evaluate_selection_charts_k4_and_m0
        #    + diagnose_selection_grounding forward resolved ddcl_target_steps=4 (ctx=16, t=4 -> 4).
        eval_exp = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_DDCL,
            context_len=256,
            ddcl_audio_steps=4,
            ddcl_attn_layers=0,
        )
        eval_exp = dataclasses.replace(
            eval_exp,
            dataset=dataclasses.replace(eval_exp.dataset, ddcl_target_steps=8),
        )
        mdl = models.build_selection_model(eval_exp).eval()
        seen_k4_m0: list[int] = []
        seen_grounding: list[int] = []
        orig_k4_m0 = evaluation.evaluate_selection_charts_k4_and_m0
        orig_grounding = evaluation.diagnose_selection_grounding

        def _spy_k4_m0(*args: object, **kwargs: object) -> object:
            seen_k4_m0.append(int(kwargs.get("ddcl_target_steps", -1)))
            return orig_k4_m0(*args, **kwargs)  # type: ignore[arg-type]

        def _spy_grounding(*args: object, **kwargs: object) -> dict[str, object]:
            seen_grounding.append(int(kwargs.get("ddcl_target_steps", -1)))
            return orig_grounding(*args, **kwargs)  # type: ignore[arg-type]

        with (
            mock.patch.object(
                evaluation,
                "evaluate_selection_charts_k4_and_m0",
                side_effect=_spy_k4_m0,
            ),
            mock.patch.object(
                evaluation,
                "diagnose_selection_grounding",
                side_effect=_spy_grounding,
            ),
        ):
            rep = selection_eval._evaluate_loaded_model(
                mdl,
                charts[:2],
                eval_exp,
                checkpoint_label="wire_test.pt",
                checkpoint_extra={},
                split="val",
                device=torch.device("cpu"),
                seed=42,
                precision="fp32",
                diagnose_grounding=True,
                diagnose_freerun=False,
                freerun_batch_size=8,
                freerun_greedy=False,
                freerun_rep_penalty=0.0,
                k4_tta=True,
                k4_tta_blend_mode="probs",
                k4_tta_keep_step0=False,
                corpus_breakdown=False,
            )
        self.assertTrue(np.isfinite(rep["eval"]["micro"]["loss"]))
        self.assertEqual(seen_k4_m0, [64])
        self.assertEqual(seen_grounding, [64])


if __name__ == "__main__":
    unittest.main()
