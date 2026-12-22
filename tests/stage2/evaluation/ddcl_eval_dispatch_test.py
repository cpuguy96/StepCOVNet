from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import ddcl_eval_dispatch


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_disp",
        difficulty="Hard",
        meter=8,
        bpm=128.0,
        density=3.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.full((n_steps,), 4, dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class DdclEvalDispatchTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ddcl_eval_dispatch.__all__))
        for sym in ddcl_eval_dispatch.__all__:
            self.assertTrue(hasattr(ddcl_eval_dispatch, sym), sym)

    def test_flattened_and_unfolded_dispatch(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                ddcl_target_steps=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        charts = [(0, _toy_chart(5)), (1, _toy_chart(6))]

        out_flat: dict[int, np.ndarray] = {}
        ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
            mdl,
            charts,
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            ddcl_batch_size=8,
            on_chart_logits=lambda idx, _c, fin, _m0: out_flat.__setitem__(idx, fin),
            use_tpu=False,
            ddcl_target_steps=4,
        )
        self.assertEqual(set(out_flat.keys()), {0, 1})
        self.assertEqual(out_flat[0].shape, (5, constants.N_ARROW_CLASSES))
        self.assertEqual(out_flat[1].shape, (6, constants.N_ARROW_CLASSES))

    def test_unfolded_packed_charts_k1_k2_k4_tta_and_mert_branches(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                ddcl_target_steps=2,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        charts = [(0, _toy_chart(5)), (1, _toy_chart(1))]
        # k_tgt == 1 path
        out_k1: dict[int, np.ndarray] = {}
        fb1 = ddcl_eval_dispatch.eval_ddcl_unfolded_packed_charts(
            mdl,
            charts[:1],
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            modes=(0,),
            chunk_rows=4,
            step_bs=4,
            include_motif_v3=False,
            motif_v3_k=1,
            on_chart_logits=lambda i, _c, fin, _m0: out_k1.__setitem__(i, fin),
            ddcl_target_steps=1,
        )
        self.assertEqual(fb1, [])
        self.assertEqual(out_k1[0].shape, (5, constants.N_ARROW_CLASSES))

        # k_tgt == 2 path with k4_tta=True (m_cnt=4), short chart (n=1 < k_tgt), and remainder flush
        out_k2: dict[int, np.ndarray] = {}
        fb2 = ddcl_eval_dispatch.eval_ddcl_unfolded_packed_charts(
            mdl,
            charts,
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=True,
            k4_tta_blend_mode="probs",
            k4_tta_keep_step0=True,
            eval_amp=None,
            modes=(0, 1, 2, 3),
            chunk_rows=2,
            step_bs=2,
            include_motif_v3=False,
            motif_v3_k=1,
            on_chart_logits=lambda i, _c, fin, _m0: out_k2.__setitem__(i, fin),
            ddcl_target_steps=2,
        )
        self.assertEqual(fb2, [])
        self.assertEqual(out_k2[0].shape, (5, constants.N_ARROW_CLASSES))
        self.assertEqual(out_k2[1].shape, (1, constants.N_ARROW_CLASSES))

    def test_unfolded_packed_and_single_chart_audio_motif_ema_and_fallbacks(
        self,
    ) -> None:
        from unittest import mock

        from stepcovnet.stage2.evaluation import ddcl_eval_chunks

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                ddcl_audio_steps=2,
                ddcl_target_steps=2,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        ch = _toy_chart(5)

        # Empty input early return
        ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
            mdl,
            [],
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            use_tpu=False,
            ddcl_batch_size=8,
            on_chart_logits=lambda *_a: None,
        )

        # Synthetic payload carrying audio, future_rhythm, and motif_v3 tensors
        def _mk_payload(c_idx: int, n_steps: int, m_cnt: int) -> dict[str, object]:
            ctx, ks = 8, 2
            return {
                "c_idx": c_idx,
                "chart": _toy_chart(n_steps),
                "n_steps": n_steps,
                "pad_prev": [
                    torch.zeros((n_steps + ctx - 1,), dtype=torch.long)
                    for _ in range(m_cnt)
                ],
                "pad_aux": [
                    torch.zeros((n_steps + ctx - 1, exp.dataset.aux_dim))
                    for _ in range(m_cnt)
                ],
                "pad_aud_left": torch.zeros((n_steps + ks - 1, 2)),
                "pad_aud_right": torch.zeros((n_steps + ks - 1, 2)),
                "pad_rhy_right": torch.zeros((n_steps + ks - 1, 2)),
                "cf": [torch.zeros((n_steps, 2, 3)) for _ in range(m_cnt)],
                "ct": [
                    torch.zeros((n_steps, 2, 4), dtype=torch.long) for _ in range(m_cnt)
                ],
                "cv": [
                    torch.zeros((n_steps, 2), dtype=torch.bool) for _ in range(m_cnt)
                ],
            }

        def _fake_eval(
            _m: object,
            prev_t: torch.Tensor,
            _aux: object,
            kw: dict[str, object],
            *_a: object,
        ) -> np.ndarray:
            ts = int(kw.get("target_steps") or 1)
            return np.zeros(
                (prev_t.shape[0] * ts, constants.N_ARROW_CLASSES), dtype=np.float32
            )

        # eval_ddcl_unfolded_packed_charts: k_tgt=1 fallback + k_tgt=2 audio/rhy/v3 + flush
        with (
            mock.patch.object(
                ddcl_eval_chunks,
                "build_ddcl_gpu_chart_payload",
                side_effect=[None, _mk_payload(1, 5, 1), None],
                autospec=True,
            ),
            mock.patch.object(
                ddcl_eval_chunks,
                "eval_ddcl_device_batch",
                side_effect=_fake_eval,
                autospec=True,
            ),
        ):
            fb_k1 = ddcl_eval_dispatch.eval_ddcl_unfolded_packed_charts(
                mdl,
                [(0, ch)],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
                modes=(0,),
                chunk_rows=4,
                step_bs=4,
                include_motif_v3=True,
                motif_v3_k=2,
                on_chart_logits=lambda *_a: None,
                ddcl_target_steps=1,
            )
            self.assertEqual(len(fb_k1), 1)
            out_av3: dict[int, np.ndarray] = {}
            fb_k2 = ddcl_eval_dispatch.eval_ddcl_unfolded_packed_charts(
                mdl,
                [(1, ch), (2, ch)],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
                modes=(0,),
                chunk_rows=10,
                step_bs=10,
                include_motif_v3=True,
                motif_v3_k=2,
                on_chart_logits=lambda i, _c, fin, _m0: out_av3.__setitem__(i, fin),
                ddcl_target_steps=2,
            )
            self.assertEqual(len(fb_k2), 1)
            self.assertEqual(out_av3[1].shape, (5, constants.N_ARROW_CLASSES))

        # eval_ddcl_unfolded_chart with k_eff=2 (m_cnt=1 and m_cnt=4 with remainder)
        with mock.patch.object(
            ddcl_eval_chunks,
            "eval_ddcl_device_batch",
            side_effect=_fake_eval,
            autospec=True,
        ):
            for modes in ((0,), (0, 1, 2, 3)):
                got: dict[int, np.ndarray] = {}
                ddcl_eval_dispatch.eval_ddcl_unfolded_chart(
                    mdl,
                    _mk_payload(0, 5, len(modes)),
                    ctx=8,
                    k_steps=2,
                    step_bs=4,
                    modes=modes,
                    device=dev,
                    eval_amp=None,
                    k4_tta=len(modes) == 4,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    on_chart_logits=lambda i, _c, fin, _m0, out=got: out.__setitem__(
                        i, fin
                    ),
                    ddcl_target_steps=2,
                )
                self.assertEqual(got[0].shape, (5, constants.N_ARROW_CLASSES))

        # dispatch_ddcl_charts_flattened with _use_unfold_path=True (no EMA w/ no fallback, and w/ EMA + fallback)
        import contextlib

        ema_ctx = contextlib.nullcontext()
        out_live: dict[int, np.ndarray] = {}
        out_ema: dict[int, np.ndarray] = {}
        with (
            mock.patch.object(
                ddcl_eval_chunks,
                "eval_ddcl_device_batch",
                side_effect=_fake_eval,
                autospec=True,
            ),
            mock.patch.object(
                ddcl_eval_dispatch.eval_common,
                "resolve_dual_ema_cache_bytes",
                return_value=1,
                autospec=True,
            ),
        ):
            # packed path with zero fallback -> returns early at line 509
            ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                mdl,
                [(0, ch)],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
                use_tpu=False,
                ddcl_batch_size=8,
                on_chart_logits=lambda i, _c, fin, _m0: out_live.__setitem__(i, fin),
                ddcl_target_steps=2,
                _use_unfold_path=True,
            )
            self.assertIn(0, out_live)

            # unfold path with dual EMA, one fallback chart, and max_cache_bytes=1 flush
            out_live.clear()
            with mock.patch.object(
                ddcl_eval_chunks,
                "build_ddcl_gpu_chart_payload",
                side_effect=[_mk_payload(0, 5, 1), None],
                autospec=True,
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch), (1, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda i, _c, fin, _m0: out_live.__setitem__(
                        i, fin
                    ),
                    ema_swapper=ema_ctx,  # type: ignore[arg-type]
                    on_ema_chart_logits=lambda i, _c, fin, _m0: out_ema.__setitem__(
                        i, fin
                    ),
                    ddcl_target_steps=2,
                    _use_unfold_path=True,
                )
            self.assertEqual(set(out_live.keys()), {0, 1})
            self.assertEqual(set(out_ema.keys()), {0, 1})

            # unfold path with dual EMA and NO fallback -> returns early at line 583
            out_live.clear()
            out_ema.clear()
            with mock.patch.object(
                ddcl_eval_chunks,
                "build_ddcl_gpu_chart_payload",
                return_value=_mk_payload(0, 5, 1),
                autospec=True,
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda i, _c, fin, _m0: out_live.__setitem__(
                        i, fin
                    ),
                    ema_swapper=ema_ctx,  # type: ignore[arg-type]
                    on_ema_chart_logits=lambda i, _c, fin, _m0: out_ema.__setitem__(
                        i, fin
                    ),
                    ddcl_target_steps=1,
                    _use_unfold_path=True,
                )
            self.assertEqual(set(out_live.keys()), {0})
            self.assertEqual(set(out_ema.keys()), {0})

        # unfold path with dual EMA and pending_bytes < max_cache_bytes (covers 572->541, 578, 674)
        out_live.clear()
        out_ema.clear()
        with (
            mock.patch.object(
                ddcl_eval_chunks,
                "eval_ddcl_device_batch",
                side_effect=_fake_eval,
                autospec=True,
            ),
            mock.patch.object(
                ddcl_eval_dispatch.eval_common,
                "resolve_dual_ema_cache_bytes",
                return_value=10**9,
                autospec=True,
            ),
            mock.patch.object(
                ddcl_eval_chunks,
                "build_ddcl_gpu_chart_payload",
                return_value=None,
                autospec=True,
            ),
        ):
            ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                mdl,
                [(0, ch)],
                exp,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=False,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
                use_tpu=False,
                ddcl_batch_size=8,
                on_chart_logits=lambda i, _c, fin, _m0: out_live.__setitem__(i, fin),
                ema_swapper=ema_ctx,  # type: ignore[arg-type]
                on_ema_chart_logits=lambda i, _c, fin, _m0: out_ema.__setitem__(i, fin),
                ddcl_target_steps=1,
                _use_unfold_path=True,
            )
        self.assertEqual(set(out_live.keys()), {0})
        self.assertEqual(set(out_ema.keys()), {0})

        # Additional edge branches: packed m_cnt>1 (106), packed fallback (510), no-EMA unfold (572->541, 580->582),
        # _flush_pending_ema empty (603), fallback dual-EMA max_cache_bytes=1 flush (674),
        # unfold dual-EMA flush when pending_bytes >= max_cache_bytes (578)
        out_p4: dict[int, np.ndarray] = {}
        exp_rhy = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                ddcl_target_steps=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
                use_ddcl_future_rhythm=True,
            ),
            run=config.SelectionRunConfig(),
        )
        with mock.patch.object(
            ddcl_eval_chunks,
            "eval_ddcl_device_batch",
            side_effect=_fake_eval,
            autospec=True,
        ):
            ddcl_eval_dispatch.eval_ddcl_unfolded_packed_charts(
                mdl,
                [(0, ch)],
                exp_rhy,
                device=dev,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                k4_tta=True,
                k4_tta_blend_mode="logits",
                k4_tta_keep_step0=True,
                eval_amp=None,
                modes=(0, 1, 2, 3),
                chunk_rows=8,
                step_bs=8,
                include_motif_v3=False,
                motif_v3_k=1,
                on_chart_logits=lambda i, _c, fin, _m0: out_p4.__setitem__(i, fin),
                ddcl_target_steps=2,
            )
            self.assertEqual(set(out_p4.keys()), {0})
            out_fb_ema: dict[int, np.ndarray] = {}
            with (
                mock.patch.object(
                    ddcl_eval_dispatch.eval_common,
                    "resolve_dual_ema_cache_bytes",
                    return_value=1,
                    autospec=True,
                ),
                mock.patch.object(
                    ddcl_eval_chunks,
                    "build_ddcl_gpu_chart_payload",
                    return_value=None,
                    autospec=True,
                ),
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda *_a: None,
                    ema_swapper=ema_ctx,  # type: ignore[arg-type]
                    on_ema_chart_logits=lambda i, _c, fin, _m0: out_fb_ema.__setitem__(
                        i, fin
                    ),
                    ddcl_target_steps=1,
                    _use_unfold_path=True,
                )
            self.assertEqual(set(out_fb_ema.keys()), {0})
            with (
                mock.patch.object(
                    ddcl_eval_dispatch.eval_common,
                    "resolve_dual_ema_cache_bytes",
                    return_value=1,
                    autospec=True,
                ),
                mock.patch.object(
                    ddcl_eval_dispatch,
                    "eval_ddcl_unfolded_packed_charts",
                    return_value=[(0, ch)],
                    autospec=True,
                ),
                mock.patch.object(
                    ddcl_eval_chunks,
                    "iter_ddcl_eval_chunks",
                    return_value=iter([]),
                    autospec=True,
                ),
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda *_a: None,
                    ema_swapper=ema_ctx,  # type: ignore[arg-type]
                    on_ema_chart_logits=lambda *_a: None,
                    ddcl_target_steps=2,
                    _use_unfold_path=True,
                )
            # Non-EMA unfold with valid payload hits 572->541 and 580->582
            out_noema: dict[int, np.ndarray] = {}
            with mock.patch.object(
                ddcl_eval_chunks,
                "build_ddcl_gpu_chart_payload",
                return_value=_mk_payload(0, 5, 1),
                autospec=True,
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda i, _c, fin, _m0: out_noema.__setitem__(
                        i, fin
                    ),
                    ddcl_target_steps=1,
                    _use_unfold_path=True,
                )
            self.assertEqual(set(out_noema.keys()), {0})
            # Packed path with pending fallback (510) and no dual EMA
            out_pfb: dict[int, np.ndarray] = {}
            with mock.patch.object(
                ddcl_eval_dispatch,
                "eval_ddcl_unfolded_packed_charts",
                return_value=[(0, ch)],
                autospec=True,
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda i, _c, fin, _m0: out_pfb.__setitem__(i, fin),
                    ddcl_target_steps=2,
                    _use_unfold_path=True,
                )
            self.assertEqual(set(out_pfb.keys()), {0})
            # Dual-EMA fallback with 0 chunks hits _flush_pending_ema empty (603)
            with (
                mock.patch.object(
                    ddcl_eval_chunks,
                    "build_ddcl_gpu_chart_payload",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    ddcl_eval_chunks,
                    "iter_ddcl_eval_chunks",
                    return_value=iter([]),
                    autospec=True,
                ),
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda *_a: None,
                    ema_swapper=ema_ctx,  # type: ignore[arg-type]
                    on_ema_chart_logits=lambda *_a: None,
                    ddcl_target_steps=1,
                    _use_unfold_path=True,
                )
            # Dual-EMA fallback max_cache_bytes flush (674) via large batch bytes estimate
            out_fb_ema2: dict[int, np.ndarray] = {}
            with (
                mock.patch.object(
                    ddcl_eval_chunks,
                    "build_ddcl_gpu_chart_payload",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    ddcl_eval_chunks,
                    "estimate_ddcl_device_batch_bytes",
                    return_value=10**12,
                    autospec=True,
                ),
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda *_a: None,
                    ema_swapper=ema_ctx,  # type: ignore[arg-type]
                    on_ema_chart_logits=lambda i, _c, fin, _m0: out_fb_ema2.__setitem__(
                        i, fin
                    ),
                    ddcl_target_steps=1,
                    _use_unfold_path=True,
                )
            self.assertEqual(set(out_fb_ema2.keys()), {0})
            # Dual-EMA unfold with pending_bytes >= max_cache_bytes hits 578
            out_ema_f: dict[int, np.ndarray] = {}
            with (
                mock.patch.object(
                    ddcl_eval_chunks,
                    "build_ddcl_gpu_chart_payload",
                    return_value=_mk_payload(0, 5, 1),
                    autospec=True,
                ),
                mock.patch.object(
                    ddcl_eval_chunks,
                    "estimate_ddcl_payload_bytes",
                    return_value=10**12,
                    autospec=True,
                ),
            ):
                ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
                    mdl,
                    [(0, ch)],
                    exp,
                    device=dev,
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=0,
                    k4_tta=False,
                    k4_tta_blend_mode="logits",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8,
                    on_chart_logits=lambda *_a: None,
                    ema_swapper=ema_ctx,  # type: ignore[arg-type]
                    on_ema_chart_logits=lambda i, _c, fin, _m0: out_ema_f.__setitem__(
                        i, fin
                    ),
                    ddcl_target_steps=1,
                    _use_unfold_path=True,
                )
            self.assertEqual(set(out_ema_f.keys()), {0})


if __name__ == "__main__":
    unittest.main()
