from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import beat_grid, regularize
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import inference
from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import audio_cache, decoding, ensemble, loaders
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models


class InferenceTest(unittest.TestCase):
    def test_public_only_all_exports_and_compat(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in inference.__all__))
        for sym in inference.__all__:
            self.assertTrue(hasattr(inference, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in beat_tracking.__all__))
        self.assertTrue(hasattr(inference, "predict_itgpt_onsets_for_mert"))
        self.assertFalse(hasattr(beat_tracking, "librosa"))

    def test_phase_alignment_and_predict_onsets_for_mert(self) -> None:
        bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.5, 2.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert = np.zeros((8, 24, 16), dtype=np.float32)
        trim_s, pad_l, aligned_g, shift_s = inference.compute_downbeat_phase_adjustment(
            8, grid
        )
        self.assertEqual(trim_s, 1)
        self.assertEqual(pad_l, 0)
        self.assertEqual(aligned_g.n_beats, 7)
        self.assertIsNone(shift_s)

        aligned_mert, aligned_g2, _ = inference.align_inputs_to_downbeat_phase(
            mert, grid
        )
        self.assertEqual(aligned_mert.shape[0], aligned_g2.n_beats)

        # Noisy intro downbeat at beat 0 overturned by >=2x body consensus at mod 4 == 2
        bt_long = np.arange(0.0, 20.0, 0.5, dtype=np.float64)
        noisy_db = np.concatenate([[bt_long[0]], bt_long[6::4]])
        grid_noisy = beat_grid.BeatGrid(
            beat_times=bt_long,
            downbeat_times=noisy_db,
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_n, pad_n, aligned_n, min_t_n = inference.compute_downbeat_phase_adjustment(
            len(bt_long), grid_noisy
        )
        self.assertEqual(trim_n, 0)
        self.assertEqual(pad_n, 2)
        self.assertEqual(aligned_n.n_beats, len(bt_long) + 2)
        self.assertIsNotNone(min_t_n)
        # pad_grid.anchor_time_sec matches grid_noisy.anchor_time_sec exactly!
        self.assertAlmostEqual(
            aligned_n.anchor_time_sec, grid_noisy.anchor_time_sec, places=6
        )

        # Unmatched early bogus db0 before bt[0] is ignored -> cleanly trims 1 beat
        bt_shift = 0.5 + bt_long
        grid_early_bogus = beat_grid.BeatGrid(
            beat_times=bt_shift,
            downbeat_times=np.concatenate([[0.01], bt_shift[1::4]]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_eb, pad_eb, aligned_eb, min_t_eb = (
            inference.compute_downbeat_phase_adjustment(len(bt_shift), grid_early_bogus)
        )
        self.assertEqual((trim_eb, pad_eb), (1, 0))
        self.assertIsNone(min_t_eb)
        self.assertAlmostEqual(aligned_eb.anchor_time_sec, float(bt_shift[1]), places=6)

        # Noisy db0 at idx 1 overturned by consensus phase 3 -> blocks trim, left-pads 1
        grid_ov1 = beat_grid.BeatGrid(
            beat_times=bt_long,
            downbeat_times=np.concatenate([[bt_long[1]], bt_long[7::4]]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_ov1, pad_ov1, g_ov1, _ = inference.compute_downbeat_phase_adjustment(
            len(bt_long), grid_ov1
        )
        self.assertEqual((trim_ov1, pad_ov1), (0, 1))
        self.assertAlmostEqual(
            g_ov1.anchor_time_sec, grid_ov1.anchor_time_sec, places=6
        )

        # Variable-tempo grid where prepending pad fast beats would flip global median:
        # local-IBI tolerance guarantees pad_grid.anchor_time_sec == grid.anchor_time_sec
        bt_var = np.array(
            [0.0, 0.25, 0.5, 0.75, 1.75, 2.75, 3.75, 4.75], dtype=np.float64
        )
        grid_var = beat_grid.BeatGrid(
            beat_times=bt_var,
            downbeat_times=np.array([3.90], dtype=np.float64),
            bpm=60.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_v, pad_v, g_var, _ = inference.compute_downbeat_phase_adjustment(
            len(bt_var), grid_var
        )
        self.assertEqual((trim_v, pad_v), (0, 2))
        self.assertAlmostEqual(g_var.anchor_time_sec, 3.90, places=6)
        self.assertAlmostEqual(
            g_var.anchor_time_sec, grid_var.anchor_time_sec, places=6
        )

        # Noisy db0 at idx 1 overturned by consensus phase 0 -> clean no-op
        grid_ov0 = beat_grid.BeatGrid(
            beat_times=bt_long,
            downbeat_times=np.concatenate([[bt_long[1]], bt_long[4::4]]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_ov0, pad_ov0, g_ov0, _ = inference.compute_downbeat_phase_adjustment(
            len(bt_long), grid_ov0
        )
        self.assertEqual((trim_ov0, pad_ov0), (0, 0))
        self.assertIs(g_ov0, grid_ov0)

        # All unmatched/non-finite downbeats (dom_phase is None) -> clean no-op
        grid_bogus = beat_grid.BeatGrid(
            beat_times=bt_long,
            downbeat_times=np.array([np.nan, 999.0]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_b, pad_b, g_b, _ = inference.compute_downbeat_phase_adjustment(
            len(bt_long), grid_bogus
        )
        self.assertEqual((trim_b, pad_b), (0, 0))
        self.assertIs(g_b, grid_bogus)

        # Truncated n_beats < grid.n_beats ignores tail DBs for phase vote, while
        # preserving full consensus downbeats on trimmed/padded grids when rem != 0
        grid_trunc = beat_grid.BeatGrid(
            beat_times=bt_long,
            downbeat_times=np.concatenate([[bt_long[0], bt_long[4]], bt_long[22::4]]),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_tr, pad_tr, g_tr, _ = inference.compute_downbeat_phase_adjustment(
            16, grid_trunc
        )
        self.assertEqual((trim_tr, pad_tr), (0, 0))
        self.assertIs(g_tr, grid_trunc)

        grid_trunc_nz = beat_grid.BeatGrid(
            beat_times=bt_long,
            downbeat_times=bt_long[2::4],
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_tz, pad_tz, g_tz, _ = inference.compute_downbeat_phase_adjustment(
            16, grid_trunc_nz
        )
        self.assertEqual((trim_tz, pad_tz), (2, 0))
        self.assertEqual(g_tz.downbeat_times.size, bt_long[2::4].size)
        self.assertAlmostEqual(
            g_tz.anchor_time_sec, grid_trunc_nz.anchor_time_sec, places=6
        )

        # Boundary tail DB closer to bt[n_beats] than bt[n_beats - 1] stays excluded
        # from prefix voting (prefix-only bt[:20] would falsely match 19.33 to idx=19
        # within 0.35s, giving phase 3 a 4th vote and overturning dom_phase 1 -> 3!)
        bt_shift_tail = np.concatenate(
            [
                np.arange(0, 20, dtype=np.float64) * 1.0,
                19.5 + np.arange(0, 20, dtype=np.float64) * 0.5,
            ]
        )
        grid_bnd = beat_grid.BeatGrid(
            beat_times=bt_shift_tail,
            downbeat_times=np.array(
                [5.0, 7.0, 11.0, 15.0, 19.33, 20.0, 22.0], dtype=np.float64
            ),
            bpm=60.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        trim_bnd, pad_bnd, g_bnd, _ = inference.compute_downbeat_phase_adjustment(
            20, grid_bnd
        )
        self.assertEqual((trim_bnd, pad_bnd), (0, 3))
        self.assertAlmostEqual(g_bnd.anchor_time_sec, 5.0, places=6)
        self.assertEqual(g_bnd.downbeat_times.size, 3)

        mdl = arch_families.build_arch_model(
            arch_families.ARCH_CONFORMER,
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            cond_dim=8,
            d_skip=4,
            feature_dim=16,
            use_transient_stream=False,
        ).eval()
        times = inference.predict_itgpt_onsets_for_mert(
            "toy_song",
            mert,
            grid,
            mdl,
            difficulty="Challenge",
            target_density=4.0,
            meter=10,
            threshold=0.5,
            max_beats=None,
            device=torch.device("cpu"),
        )
        self.assertEqual(times.ndim, 1)

    def test_sample_hold_probs_at_times_and_model_support(self) -> None:
        bt = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        self.assertEqual(
            inference.sample_hold_probs_at_times(
                np.zeros((5, 48), dtype=np.float32),
                grid,
                np.zeros((0,), dtype=np.float64),
            ).size,
            0,
        )
        hs = np.zeros((5, 48), dtype=np.float32)
        hs[1, 24] = 0.72  # beat 1.5 -> t=0.75s
        hs[2, 0] = (
            0.88  # boundary wrap near beat 2 -> t=1.0s (via radius=1 on bi=1,si=47->bi=2,si=0)
        )
        sampled = inference.sample_hold_probs_at_times(
            hs, grid, np.array([0.755, 0.999], dtype=np.float64), slot_radius=1
        )
        np.testing.assert_allclose(
            sampled, np.array([0.72, 0.88], dtype=np.float32), atol=1e-5
        )

        class _NoHold(nn.Module):
            pass

        class _WithHold(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.hold_event_head = nn.Linear(2, 2)

        class _CompiledWrap:
            def __init__(self, mod: nn.Module) -> None:
                self._orig_mod = mod

        no_hold = _NoHold()
        with_hold = _WithHold()
        self.assertFalse(onset_models.onset_model_supports_hold_probs(no_hold))
        self.assertTrue(onset_models.onset_model_supports_hold_probs(with_hold))
        ens = onset_models.OnsetEnsembleModelWrapper(
            models=(no_hold, with_hold), weights=(0.5, 0.5)
        )
        self.assertTrue(onset_models.onset_model_supports_hold_probs(ens))
        self.assertFalse(
            onset_models.onset_model_supports_hold_probs(_CompiledWrap(no_hold))
        )

    def test_predict_itgpt_pack_out_hold_probs_and_query_times(self) -> None:
        bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert = np.zeros((8, 24, 16), dtype=np.float32)
        mdl = arch_families.build_arch_model(
            arch_families.ARCH_CONFORMER,
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            cond_dim=8,
            d_skip=4,
            feature_dim=16,
            use_transient_stream=False,
        ).eval()

        # Attach a minimal hold_event_head so predict_charts_slots_and_holds returns hs_b.
        class _HoldHeadWrap(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner
                self.hold_event_head = nn.Linear(4, 4)
                self.n_frames_per_beat = 24
                self.max_beats = 128
                self.audio_feature_type = "mert"

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                return self.inner(inputs)

            def forward_with_hold_probs(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                probs = self.inner(inputs)
                hs = torch.full_like(probs, 0.42)
                he = torch.zeros_like(probs)
                return probs, hs, he

        wrapped = _HoldHeadWrap(mdl)
        presets = (
            onset_models.DifficultyPreset(
                name="hard",
                meter=8,
                target_density=2.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        query_t = np.array([0.5, 1.0, 1.5], dtype=np.float64)
        out_hp: dict[str, np.ndarray] = {}
        out_sp: dict[str, np.ndarray] = {}
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {24: mert}, {("mert", 24): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
        ):
            onsets_by_diff, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                wrapped,
                difficulties=presets,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                out_hold_probs=out_hp,
                out_slot_probs=out_sp,
                query_times_by_difficulty={"hard": query_t},
            )
        np.testing.assert_allclose(onsets_by_diff["hard"], query_t)
        self.assertIn("hard", out_hp)
        self.assertEqual(out_hp["hard"].shape, (3,))
        np.testing.assert_allclose(
            out_hp["hard"], np.full((3,), 0.42, dtype=np.float32), atol=1e-4
        )
        self.assertIn("hard", out_sp)
        self.assertEqual(out_sp["hard"].shape, (3,))
        self.assertTrue(np.all((out_sp["hard"] >= 0.0) & (out_sp["hard"] <= 1.0)))

        # Verify single-chart out_slot_probs silence-filter re-alignment.
        single_hp: dict[str, np.ndarray] = {}
        single_sp: dict[str, np.ndarray] = {}
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {24: mert}, {("mert", 24): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                decoding.onset_envelope,
                "load_audio_rms_envelope",
                return_value=np.ones((4,), dtype=np.float32),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_onsets_for_mert",
                side_effect=lambda *_a, **kw: (
                    kw["out_hold_probs"].__setitem__(
                        "hold_start_probs", np.array([0.1, 0.8, 0.3], dtype=np.float32)
                    ),
                    kw["out_slot_probs"].__setitem__(
                        "slot_probs", np.array([0.52, 0.95, 0.61], dtype=np.float32)
                    ),
                    np.array([0.5, 1.0, 1.5], dtype=np.float64),
                )[-1],
                autospec=True,
            ),
            mock.patch.object(
                decoding.onset_envelope,
                "filter_silent_onsets",
                return_value=np.array([1.0], dtype=np.float64),
                autospec=True,
            ),
            mock.patch.object(
                decoding.onset_envelope,
                "audible_mask_for_times",
                return_value=np.array([False, True, False], dtype=bool),
                autospec=True,
            ),
        ):
            filtered_t, _ = inference.predict_itgpt_onsets_from_audio(
                "dummy.ogg",
                wrapped,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=True,
                out_hold_probs=single_hp,
                out_slot_probs=single_sp,
            )
        np.testing.assert_allclose(filtered_t, np.array([1.0]))
        np.testing.assert_allclose(
            single_hp["hold_start_probs"], np.array([0.8], dtype=np.float32)
        )
        np.testing.assert_allclose(
            single_sp["slot_probs"], np.array([0.95], dtype=np.float32)
        )

    def test_dual_ssl_48f_composite_key_ensemble_lookup(self) -> None:
        bt = np.arange(0.0, 2.5, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )

        class _MemberModel(nn.Module):
            def __init__(
                self, sfx: str, sec_sfx: str, nf: int, expected_dim: int, val: float
            ) -> None:
                super().__init__()
                self.mert_cache_suffix = sfx
                self.secondary_mert_cache_suffix = sec_sfx
                self.n_frames_per_beat = nf
                self.expected_dim = expected_dim
                self.val = val
                self.max_beats = 64

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                audio = inputs["audio"]
                assert int(audio.shape[2]) == self.n_frames_per_beat
                assert int(audio.shape[3]) == self.expected_dim
                out = torch.zeros(
                    (audio.shape[0], audio.shape[1], 48), dtype=torch.float32
                )
                out[:, :, 0] = self.val
                return out

        m_dual48 = _MemberModel(".mert.npy", ".muq.npy", 48, 20, 0.9)
        m_single24 = _MemberModel(".mert.npy", "", 24, 8, 0.3)
        ens = onset_models.OnsetEnsembleModelWrapper(
            models=(m_dual48, m_single24), weights=(0.75, 0.25)
        )
        mert_48_dual = np.ones((4, 48, 20), dtype=np.float32)
        mert_24_single = np.ones((4, 24, 8), dtype=np.float32)
        out_sp: dict[str, np.ndarray] = {}
        times = inference.predict_itgpt_onsets_for_mert(
            "dual_song",
            mert_48_dual,
            grid,
            ens,
            difficulty="Challenge",
            target_density=2.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            beat_mert_by_n_frames={48: mert_48_dual, 24: mert_24_single},
            beat_mert_by_suffix_n_frames={
                (".mert.npy+.muq.npy", 48): mert_48_dual,
                (".mert.npy", 24): mert_24_single,
            },
            out_slot_probs=out_sp,
        )
        # Weighted blend: 0.75 * 0.9 + 0.25 * 0.3 = 0.75 >= 0.5 on slot 0.
        self.assertEqual(times.size, 4)
        np.testing.assert_allclose(
            out_sp["slot_probs"], np.full((4,), 0.75, dtype=np.float32), atol=1e-5
        )

    def test_shift_tta_edge_clamping_batched_call_and_default_off(self) -> None:
        bt = np.arange(0.0, 2.5, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )

        class _ShiftEquivariant48(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_frames_per_beat = 48
                self.max_beats = 64
                self.use_transient_stream = True
                self.hold_event_head = nn.Linear(2, 2)

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                # Output slot probs equal channel-0 of audio + transient.
                return inputs["audio"][:, :, :, 0] + inputs["transient"][:, :, :, 0]

            def forward_with_hold_probs(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                probs = self.forward(inputs)
                return probs, probs * 0.5, torch.zeros_like(probs)

        mdl = _ShiftEquivariant48()
        mert = np.zeros((4, 48, 4), dtype=np.float32)
        mert[:, np.arange(48), 0] = np.linspace(0.05, 0.40, 48, dtype=np.float32)
        mert[:, 24, 0] = 0.45  # interior peak
        mert[:, 0, 0] = 0.35  # boundary slot 0
        mert[:, 47, 0] = 0.25  # boundary slot 47
        transient = np.zeros((4, 48, 32), dtype=np.float32)
        transient[:, 24, 0] = 0.40  # total at slot 24 = 0.85

        # Default OFF: single predict_chart_slots call, zero shift-TTA overhead.
        with mock.patch.object(
            ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            wraps=ensemble.itgpt_eval.predict_charts_slots_and_holds,
            autospec=True,
        ) as spy_batched:
            times_off = inference.predict_itgpt_onsets_for_mert(
                "tta_song",
                mert,
                grid,
                mdl,
                difficulty="Hard",
                target_density=2.0,
                meter=9,
                threshold=0.5,
                max_beats=64,
                device=torch.device("cpu"),
                align_downbeat=False,
                beat_transient=transient,
                s1_shift_tta=False,
            )
            self.assertEqual(spy_batched.call_count, 0)

        # Shift TTA ON: single batched call with batch_size=3 and edge clamping.
        out_hp: dict[str, np.ndarray] = {}
        out_sp: dict[str, np.ndarray] = {}
        with mock.patch.object(
            ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            wraps=ensemble.itgpt_eval.predict_charts_slots_and_holds,
            autospec=True,
        ) as spy_batched:
            times_on = inference.predict_itgpt_onsets_for_mert(
                "tta_song",
                mert,
                grid,
                mdl,
                difficulty="Hard",
                target_density=2.0,
                meter=9,
                threshold=0.5,
                max_beats=64,
                device=torch.device("cpu"),
                align_downbeat=False,
                beat_transient=transient,
                out_hold_probs=out_hp,
                out_slot_probs=out_sp,
                s1_shift_tta=True,
            )
            self.assertEqual(spy_batched.call_count, 1)
            charts_arg = spy_batched.call_args[0][1]
            self.assertEqual(len(charts_arg), 3)
            self.assertEqual(spy_batched.call_args.kwargs["batch_size"], 3)
            # Check edge-clamped shifts on beat_audio and transient_features:
            # delta = -1 -> idx [1, 2, ..., 47, 47]
            np.testing.assert_allclose(charts_arg[0].beat_audio[:, 0], mert[:, 1])
            np.testing.assert_allclose(charts_arg[0].beat_audio[:, -1], mert[:, -1])
            np.testing.assert_allclose(
                charts_arg[0].transient_features[:, 0], transient[:, 1]
            )
            # delta = +1 -> idx [0, 0, 1, ..., 46]
            np.testing.assert_allclose(charts_arg[2].beat_audio[:, 0], mert[:, 0])
            np.testing.assert_allclose(charts_arg[2].beat_audio[:, -1], mert[:, -2])
            np.testing.assert_allclose(
                charts_arg[2].transient_features[:, -1], transient[:, -2]
            )

        # Shift-equivariant interior peak at slot 24 unshifts cleanly to 0.85!
        np.testing.assert_allclose(times_on, times_off)
        np.testing.assert_allclose(
            out_sp["slot_probs"], np.full((4,), 0.85, dtype=np.float32), atol=1e-5
        )
        np.testing.assert_allclose(
            out_hp["hold_start_probs"],
            np.full((4,), 0.425, dtype=np.float32),
            atol=1e-5,
        )

        # Non-equivariant blend check: p_{-1}, p_0, p_{+1} weights 0.25/0.50/0.25.
        p_m = np.zeros((2, 48), dtype=np.float32)
        p_0 = np.zeros((2, 48), dtype=np.float32)
        p_p = np.zeros((2, 48), dtype=np.float32)
        # Peak shifted to slot 23 in p_{-1} and slot 25 in p_{+1} -> unshifts to 24!
        p_m[:, 23] = 0.80
        p_0[:, 24] = 0.60
        p_p[:, 25] = 0.40
        blended = decoding._blend_shift_tta_probs(p_m, p_0, p_p, slot_shift=1)
        self.assertAlmostEqual(
            float(blended[0, 24]), 0.25 * 0.80 + 0.50 * 0.60 + 0.25 * 0.40, places=5
        )
        # Forward from predict_itgpt_onsets_from_audio forwards s1_shift_tta=True.
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {48: mert}, {(".mert.npy", 48): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=transient,
                autospec=True,
            ),
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_charts_slots_and_holds",
                wraps=ensemble.itgpt_eval.predict_charts_slots_and_holds,
                autospec=True,
            ) as spy_from_audio,
        ):
            t_audio, _ = inference.predict_itgpt_onsets_from_audio(
                "dummy.ogg",
                mdl,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                s1_shift_tta=True,
            )
            self.assertEqual(spy_from_audio.call_count, 1)
            self.assertEqual(len(spy_from_audio.call_args[0][1]), 3)
            self.assertGreater(t_audio.size, 0)

        # Pack mode + 24f MERT + 48f transient scaling (slot_shift=2, tr_shift=2).
        mert24 = np.zeros((4, 24, 4), dtype=np.float32)
        mert24[:, 12, 0] = 0.50

        class _PackModel24(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_frames_per_beat = 24
                self.max_beats = 64
                self.use_transient_stream = True

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                out = torch.zeros(
                    (inputs["audio"].shape[0], inputs["audio"].shape[1], 48),
                    dtype=torch.float32,
                )
                out[:, :, ::2] = inputs["audio"][:, :, :, 0]
                out = out + inputs["transient"][:, :, :, 0]
                return out

        mdl24 = _PackModel24()
        presets = (
            onset_models.DifficultyPreset(
                name="easy",
                meter=4,
                target_density=0.5,
                allowed_slots=onset_models.SLOTS_16TH,
            ),
            onset_models.DifficultyPreset(
                name="hard",
                meter=9,
                target_density=2.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        out_pack_sp: dict[str, np.ndarray] = {}
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert24, {24: mert24}, {(".mert.npy", 24): mert24}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=transient,
                autospec=True,
            ),
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_charts_slots_and_holds",
                wraps=ensemble.itgpt_eval.predict_charts_slots_and_holds,
                autospec=True,
            ) as spy_pack,
        ):
            pack_onsets, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                mdl24,
                difficulties=presets,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                out_slot_probs=out_pack_sp,
                s1_shift_tta=True,
            )
            self.assertEqual(spy_pack.call_count, 1)
            pack_charts = spy_pack.call_args[0][1]
            self.assertEqual(len(pack_charts), 6)  # 3 shifts * 2 presets
            self.assertEqual(spy_pack.call_args.kwargs["batch_size"], 6)
            # 24f MERT shifted by -1 -> frame 12 moves to 11; 48f transient shifted by -2 -> slot 24 moves to 22.
            np.testing.assert_allclose(pack_charts[0].beat_audio[:, 11, 0], 0.50)
            np.testing.assert_allclose(
                pack_charts[0].transient_features[:, 22, 0], 0.40
            )
            self.assertGreater(pack_onsets["hard"].size, 0)
            np.testing.assert_allclose(
                out_pack_sp["hard"], np.full((4,), 0.90, dtype=np.float32), atol=1e-5
            )

    def test_subslot_offset_24f_48f_tta_ensemble_and_zero_parity(self) -> None:
        bt = np.arange(0.0, 2.0, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )

        class _SubslotToy(nn.Module):
            def __init__(
                self,
                *,
                n_frames_per_beat: int,
                subslot_offset_head: bool,
                offset_val: float,
            ) -> None:
                super().__init__()
                self.n_frames_per_beat = n_frames_per_beat
                self.max_beats = 64
                self.subslot_offset_head = subslot_offset_head
                self._offset_val = float(offset_val)

            def _slot_signal(self, audio: torch.Tensor, ch: int) -> torch.Tensor:
                vals = audio[:, :, :, ch]
                if self.n_frames_per_beat == 24:
                    out = torch.zeros(
                        (audio.shape[0], audio.shape[1], 48), dtype=torch.float32
                    )
                    out[:, :, ::2] = vals
                    return out
                return vals

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                sig = self._slot_signal(inputs["audio"], 0)
                return torch.sigmoid(sig * 15.0 - 10.0)

            def forward_with_aux(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
                sig = self._slot_signal(inputs["audio"], 0)
                logits = sig * 15.0 - 10.0
                if not self.subslot_offset_head:
                    return logits, None
                off = self._slot_signal(inputs["audio"], 1) * self._offset_val
                return logits, {"subslot_offset": off}

        mert24 = np.zeros((4, 24, 4), dtype=np.float32)
        mert24[:, 6, 0] = 1.0
        mert24[:, 6, 1] = 1.0
        mert48 = np.zeros((4, 48, 4), dtype=np.float32)
        mert48[:, 12, 0] = 1.0
        mert48[:, 12, 1] = 1.0
        m_no_head = _SubslotToy(
            n_frames_per_beat=48, subslot_offset_head=False, offset_val=0.4
        )
        m_48 = _SubslotToy(
            n_frames_per_beat=48, subslot_offset_head=True, offset_val=0.8
        )  # clamped to +0.5
        m_24 = _SubslotToy(
            n_frames_per_beat=24, subslot_offset_head=True, offset_val=-0.3
        )

        # Baseline: model without head even if scale=1.0 matches scale=0.0 exactly.
        base_times = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert48,
            grid,
            m_no_head,
            difficulty="Hard",
            target_density=1.0,
            meter=9,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            subslot_offset_scale=1.0,
        )
        zero_scale_48 = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert48,
            grid,
            m_48,
            difficulty="Hard",
            target_density=1.0,
            meter=9,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            subslot_offset_scale=0.0,
        )
        np.testing.assert_array_equal(base_times, zero_scale_48)

        # 48f bounded clamp (+0.8 -> +0.5 slot = +0.5 * 0.5 / 48).
        beat_dur = 0.5
        shifted_48 = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert48,
            grid,
            m_48,
            difficulty="Hard",
            target_density=1.0,
            meter=9,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            subslot_offset_scale=1.0,
        )
        np.testing.assert_allclose(
            shifted_48, base_times + 0.5 * beat_dur / 48.0, atol=1e-6
        )

        # 24f also shifts in 48-slot units (-0.3 * beat_dur / 48), NOT beat_dur / 24!
        shifted_24 = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert24,
            grid,
            m_24,
            difficulty="Hard",
            target_density=1.0,
            meter=9,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            subslot_offset_scale=1.0,
        )
        np.testing.assert_allclose(
            shifted_24, base_times - 0.3 * beat_dur / 48.0, atol=1e-6
        )

        # s1_shift_tta=True + subslot_offset_scale=1.0 blends subslot_offset too.
        shifted_tta = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert24,
            grid,
            m_24,
            difficulty="Hard",
            target_density=1.0,
            meter=9,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            s1_shift_tta=True,
            subslot_offset_scale=1.0,
        )
        np.testing.assert_allclose(shifted_tta, shifted_24, atol=1e-6)

        # Heterogeneous ensemble: average over offset-capable members (m_48=+0.5, m_24=-0.3 -> +0.1).
        ens = onset_models.OnsetEnsembleModelWrapper(
            models=(m_no_head, m_48, m_24), weights=(0.5, 0.25, 0.25)
        )
        ens_times = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert48,
            grid,
            ens,
            difficulty="Hard",
            target_density=1.0,
            meter=9,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            beat_mert_by_n_frames={48: mert48, 24: mert24},
            subslot_offset_scale=1.0,
        )
        np.testing.assert_allclose(
            ens_times, base_times + 0.1 * beat_dur / 48.0, atol=1e-6
        )

        # from_audio and pack_from_audio forwarding.
        presets = (
            onset_models.DifficultyPreset(
                name="hard",
                meter=9,
                target_density=1.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert24, {24: mert24}, {(".mert.npy", 24): mert24}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
        ):
            audio_onsets, _ = inference.predict_itgpt_onsets_from_audio(
                "dummy.ogg",
                m_24,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                subslot_offset_scale=1.0,
            )
            pack_onsets, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                m_24,
                difficulties=presets,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                subslot_offset_scale=1.0,
            )
        np.testing.assert_allclose(audio_onsets, shifted_24, atol=1e-6)
        np.testing.assert_allclose(pack_onsets["hard"], shifted_24, atol=1e-6)

    def test_bar_phase_tta_trim_unslice_symmetry_and_s1_decode_knobs(self) -> None:
        # 1) base_pad > 0 case: db0_idx=5 -> rem=1 -> base_pad=3.
        bt_9 = np.arange(9, dtype=np.float64) * 0.5
        grid_pad = beat_grid.BeatGrid(
            beat_times=bt_9,
            downbeat_times=np.array([2.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert_9 = np.ones((9, 24, 4), dtype=np.float32)

        class _BarPhaseToy(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_frames_per_beat = 24
                self.max_beats = 64
                self.hold_event_head = nn.Linear(2, 2)
                self.subslot_offset_head = True
                vocab = torch.zeros((2, 48), dtype=torch.float32)
                vocab[1, 0] = 1.0
                self.register_buffer("beat_vocab_patterns", vocab)

            def _phase_probs(self, audio: torch.Tensor) -> torch.Tensor:
                bsz, t_len = int(audio.shape[0]), int(audio.shape[1])
                idx = torch.arange(t_len, device=audio.device)[None, :]
                is_downbeat = ((idx % 4) == 0).to(dtype=torch.float32)
                has_audio = (audio.abs().amax(dim=(2, 3)) > 0).to(dtype=torch.float32)
                base = (0.45 + 0.20 * is_downbeat) * has_audio
                out = torch.zeros((bsz, t_len, 48), dtype=torch.float32)
                out[:, :, 0] = base
                return out

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                return self._phase_probs(inputs["audio"])

            def forward_with_hold_probs(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                probs = self._phase_probs(inputs["audio"])
                return probs, probs * 0.5, torch.zeros_like(probs)

            def forward_with_aux(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                probs = self._phase_probs(inputs["audio"])
                logits = torch.logit(torch.clamp(probs, 1e-4, 1.0 - 1e-4))
                bv_logits = torch.zeros((probs.shape[0], probs.shape[1], 2))
                bv_logits[:, :, 1] = 4.0
                return logits, {
                    "hold_start_logits": torch.logit(
                        torch.clamp(probs * 0.5, 1e-4, 1.0 - 1e-4)
                    ),
                    "hold_end_logits": torch.full_like(logits, -4.0),
                    "subslot_offset": probs * 0.4,
                    "beat_vocab_logits": bv_logits,
                }

        mdl = _BarPhaseToy()

        # Default OFF: spy_batched not called when hold/subslot/blend/hmm are off.
        with mock.patch.object(
            ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            wraps=ensemble.itgpt_eval.predict_charts_slots_and_holds,
            autospec=True,
        ) as spy_off:
            base_times = inference.predict_itgpt_onsets_for_mert(
                "bp",
                mert_9,
                grid_pad,
                mdl,
                difficulty="Hard",
                target_density=1.0,
                meter=9,
                threshold=0.5,
                max_beats=64,
                device=torch.device("cpu"),
                s1_bar_phase_tta=False,
            )
            self.assertEqual(spy_off.call_count, 0)
            # Only beats aligned to idx%4==0 exceed 0.5 (0.65 > 0.5 vs 0.45 < 0.5).
            self.assertEqual(base_times.size, 2)

        # s1_bar_phase_tta=True with base_pad=3: charts get left_pad = 3 + k leading zeros.
        with mock.patch.object(
            ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            wraps=ensemble.itgpt_eval.predict_charts_slots_and_holds,
            autospec=True,
        ) as spy_on:
            tta_pad_times = inference.predict_itgpt_onsets_for_mert(
                "bp",
                mert_9,
                grid_pad,
                mdl,
                difficulty="Hard",
                target_density=1.0,
                meter=9,
                threshold=0.49,
                max_beats=64,
                device=torch.device("cpu"),
                s1_bar_phase_tta=True,
            )
            self.assertEqual(spy_on.call_count, 1)
            charts_arg = spy_on.call_args[0][1]
            self.assertEqual(len(charts_arg), 4)
            self.assertEqual(spy_on.call_args.kwargs["batch_size"], 4)
            for k in range(4):
                self.assertEqual(charts_arg[k].n_beats, 9 + 3 + k)
                np.testing.assert_array_equal(charts_arg[k].beat_audio[: 3 + k], 0.0)
                np.testing.assert_array_equal(charts_arg[k].beat_audio[3 + k :], mert_9)
            # 4-phase average on every nonzero beat: 0.45 + 0.20/4 = 0.50 > 0.49!
            self.assertEqual(tta_pad_times.size, 9)

        # 2) Verify exact averaging for probs, hold_start_probs, and subslot_offset.
        bt_4 = np.arange(4, dtype=np.float64) * 0.5
        grid_4 = beat_grid.BeatGrid(
            beat_times=bt_4,
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert_4 = np.ones((4, 24, 4), dtype=np.float32)
        out_hp: dict[str, np.ndarray] = {}
        out_sp: dict[str, np.ndarray] = {}
        times_sym = inference.predict_itgpt_onsets_for_mert(
            "bp4",
            mert_4,
            grid_4,
            mdl,
            difficulty="Hard",
            target_density=1.0,
            meter=9,
            threshold=0.49,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            out_hold_probs=out_hp,
            out_slot_probs=out_sp,
            s1_bar_phase_tta=True,
            subslot_offset_scale=1.0,
        )
        # Averaged across k=0..3: probs=0.50, hs=0.25, subslot_offset=0.20 (clamped <= 0.5).
        np.testing.assert_allclose(
            out_sp["slot_probs"], np.full((4,), 0.50, dtype=np.float32), atol=1e-4
        )
        np.testing.assert_allclose(
            out_hp["hold_start_probs"], np.full((4,), 0.25, dtype=np.float32), atol=1e-4
        )
        np.testing.assert_allclose(times_sym, bt_4 + 0.20 * 0.5 / 48.0, atol=1e-5)

        # 3) Truncated edge case (n_beats == max_beats) must not raise shape mismatch.
        trunc_times = inference.predict_itgpt_onsets_for_mert(
            "bp_trunc",
            mert_4,
            grid_4,
            mdl,
            difficulty="Hard",
            target_density=1.0,
            meter=9,
            threshold=0.49,
            max_beats=4,
            device=torch.device("cpu"),
            align_downbeat=False,
            s1_bar_phase_tta=True,
        )
        self.assertEqual(trunc_times.size, 4)

        # 4) Pack mode + combined s1_bar_phase_tta + s1_shift_tta (4 * 3 * 2 = 24 charts).
        presets = (
            onset_models.DifficultyPreset(
                name="easy",
                meter=4,
                target_density=0.5,
                allowed_slots=onset_models.SLOTS_16TH,
            ),
            onset_models.DifficultyPreset(
                name="hard",
                meter=9,
                target_density=2.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert_4, {24: mert_4}, {(".mert.npy", 24): mert_4}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_charts_slots_and_holds",
                wraps=ensemble.itgpt_eval.predict_charts_slots_and_holds,
                autospec=True,
            ) as spy_pack,
        ):
            pack_res, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                mdl,
                difficulties=presets,
                beat_grid=grid_4,
                device=torch.device("cpu"),
                filter_silence=False,
                s1_shift_tta=True,
                s1_bar_phase_tta=True,
                s1_beat_vocab_blend_weight=0.25,
            )
            self.assertEqual(spy_pack.call_count, 1)
            self.assertEqual(len(spy_pack.call_args[0][1]), 24)
            self.assertEqual(spy_pack.call_args.kwargs["batch_size"], 24)
            self.assertAlmostEqual(
                spy_pack.call_args.kwargs["beat_vocab_blend_weight"], 0.25
            )
            self.assertGreater(pack_res["hard"].size, 0)

        # 5) Forwarding s1_beat_vocab_blend_weight and s1_beat_hmm_alpha + validation.
        vocab_np = np.zeros((2, 48), dtype=np.float64)
        vocab_np[1, 0] = 1.0
        log_uni = np.log(np.array([0.4, 0.6], dtype=np.float64))
        log_trans = np.log(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64))
        with mock.patch.object(
            ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            wraps=ensemble.itgpt_eval.predict_charts_slots_and_holds,
            autospec=True,
        ) as spy_hmm:
            hmm_times = inference.predict_itgpt_onsets_for_mert(
                "bp_hmm",
                mert_4,
                grid_4,
                mdl,
                difficulty="Hard",
                target_density=1.0,
                meter=9,
                threshold=0.5,
                max_beats=64,
                device=torch.device("cpu"),
                align_downbeat=False,
                s1_beat_vocab_blend_weight=0.2,
                s1_beat_hmm_alpha=0.3,
                beat_hmm_params=(vocab_np, log_uni, log_trans),
            )
            self.assertEqual(spy_hmm.call_count, 1)
            self.assertAlmostEqual(
                spy_hmm.call_args.kwargs["beat_vocab_blend_weight"], 0.2
            )
            self.assertAlmostEqual(spy_hmm.call_args.kwargs["beat_hmm_alpha"], 0.3)
            self.assertGreater(hmm_times.size, 0)

        with self.assertRaises(ValueError):
            inference.predict_itgpt_onsets_for_mert(
                "bad",
                mert_4,
                grid_4,
                mdl,
                difficulty="Hard",
                target_density=1.0,
                meter=9,
                threshold=0.5,
                max_beats=64,
                device=torch.device("cpu"),
                s1_beat_vocab_blend_weight=-0.1,
            )
        with self.assertRaises(ValueError):
            inference.predict_itgpt_onsets_for_mert(
                "bad",
                mert_4,
                grid_4,
                mdl,
                difficulty="Hard",
                target_density=1.0,
                meter=9,
                threshold=0.5,
                max_beats=64,
                device=torch.device("cpu"),
                s1_beat_hmm_alpha=1.5,
            )

    def test_density_clamp_band_silence_guardrail_and_gap4_nms(self) -> None:
        n_beats = 10
        bt = np.arange(n_beats, dtype=np.float64) * 0.5
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.arange(0, n_beats, 4, dtype=np.float64) * 0.5,
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert = np.zeros((n_beats, 24, 16), dtype=np.float32)

        # Build an over-dense probability grid: 26 active slots vs target_n_steps=20 (1.3x).
        over_probs = np.full((n_beats, 48), 0.02, dtype=np.float32)
        slots_cycle = [0, 8, 12, 16, 24, 32, 36, 40]
        assigned = 0
        for b in range(n_beats):
            for s in slots_cycle:
                if assigned < 26:
                    over_probs[b, s] = 0.51 + 0.015 * float(assigned)
                    assigned += 1
        # Add a high-prob disallowed slot (not in SLOTS_16TH_24TH) to verify masking.
        over_probs[0, 1] = 0.99

        # (a) 0.0 defaults = bit-exact no-op parity.
        base_times = inference.decode_probs_with_fallback(
            over_probs,
            grid,
            threshold=0.5,
            allowed_slots=onset_models.SLOTS_16TH_24TH,
            min_time_sec=None,
            fallback_top_k=False,
            target_n_steps=20,
            subslot_offsets=None,
            subslot_offset_scale=0.0,
        )
        noop_times = inference.decode_probs_with_fallback(
            over_probs,
            grid,
            threshold=0.5,
            allowed_slots=onset_models.SLOTS_16TH_24TH,
            min_time_sec=None,
            fallback_top_k=False,
            target_n_steps=20,
            subslot_offsets=None,
            subslot_offset_scale=0.0,
            s1_density_clamp_band=0.0,
            s1_density_clamp_max_shift=0.8,
            s1_gap4_nms_prob_cap=0.0,
        )
        np.testing.assert_array_equal(base_times, noop_times)
        self.assertEqual(base_times.size, 26)

        # (b1) Over-dense chart (1.3x target=20) shifts down into [0.96*20, 1.04*20].
        clamped_down = inference.decode_probs_with_fallback(
            over_probs,
            grid,
            threshold=0.5,
            allowed_slots=onset_models.SLOTS_16TH_24TH,
            min_time_sec=None,
            fallback_top_k=False,
            target_n_steps=20,
            subslot_offsets=None,
            subslot_offset_scale=0.0,
            s1_density_clamp_band=0.04,
            s1_density_clamp_max_shift=0.8,
        )
        self.assertGreaterEqual(clamped_down.size, int(np.ceil(0.96 * 20)))
        self.assertLessEqual(clamped_down.size, int(np.floor(1.04 * 20)))

        # (b2) Under-dense chart (12 active + 10 sub-threshold 0.38..0.48) shifts up.
        under_probs = np.full((n_beats, 48), 0.02, dtype=np.float32)
        assigned = 0
        for b in range(n_beats):
            for s in slots_cycle:
                if assigned < 12:
                    under_probs[b, s] = 0.75
                elif assigned < 22:
                    under_probs[b, s] = 0.38 + 0.01 * float(assigned - 12)
                assigned += 1
        clamped_up = inference.decode_probs_with_fallback(
            under_probs,
            grid,
            threshold=0.5,
            allowed_slots=onset_models.SLOTS_16TH_24TH,
            min_time_sec=None,
            fallback_top_k=False,
            target_n_steps=20,
            subslot_offsets=None,
            subslot_offset_scale=0.0,
            s1_density_clamp_band=0.04,
            s1_density_clamp_max_shift=0.8,
        )
        self.assertGreaterEqual(clamped_up.size, int(np.ceil(0.96 * 20)))
        self.assertLessEqual(clamped_up.size, int(np.floor(1.04 * 20)))

        # Boundary check: when |b| hits max_shift without reaching target, stops at boundary.
        extreme_under = np.full((n_beats, 48), 0.02, dtype=np.float32)
        extreme_under[0, 0] = 0.60
        extreme_under[0, 12] = 0.20
        clamped_bound = inference.decode_probs_with_fallback(
            extreme_under,
            grid,
            threshold=0.5,
            allowed_slots=onset_models.SLOTS_16TH_24TH,
            min_time_sec=None,
            fallback_top_k=False,
            target_n_steps=20,
            subslot_offsets=None,
            subslot_offset_scale=0.0,
            s1_density_clamp_band=0.04,
            s1_density_clamp_max_shift=0.8,
        )
        self.assertEqual(clamped_bound.size, 1)

        # (c) Critical silence guardrail: max(probs) < 0.05 AND (0 active & max < 0.15).
        silent_low = np.full((n_beats, 48), 0.03, dtype=np.float32)
        silent_mid = np.full((n_beats, 48), 0.12, dtype=np.float32)
        for silent_probs in (silent_low, silent_mid):
            with mock.patch.object(
                ensemble.itgpt_eval,
                "predict_chart_slots",
                return_value=silent_probs,
                autospec=True,
            ):
                zeros_times = inference.predict_itgpt_onsets_for_mert(
                    "silent_song",
                    mert,
                    grid,
                    object(),
                    difficulty="Challenge",
                    target_density=2.0,
                    meter=10,
                    threshold=0.5,
                    max_beats=64,
                    device=torch.device("cpu"),
                    fallback_top_k=False,
                    align_downbeat=False,
                    s1_density_clamp_band=0.04,
                    s1_density_clamp_max_shift=0.8,
                )
            self.assertEqual(zeros_times.size, 0)

        # (d) gap=4 intra-beat NMS suppresses weaker slot ONLY when prob < cap.
        nms_probs = np.zeros((1, 48), dtype=np.float32)
        # Beat 0:
        # - pair (8, 12): 0.90 vs 0.60 (< 0.75) -> 12 suppressed
        nms_probs[0, 8] = 0.90
        nms_probs[0, 12] = 0.60
        # - pair (32, 36): 0.90 vs 0.80 (>= 0.75) -> both kept
        nms_probs[0, 32] = 0.90
        nms_probs[0, 36] = 0.80
        # - gap=8 (0, 8): 0.55 vs 0.90 -> 0 kept (gap != 4)
        nms_probs[0, 0] = 0.55
        nms_times = inference.decode_probs_with_fallback(
            nms_probs,
            grid,
            threshold=0.5,
            allowed_slots=onset_models.SLOTS_16TH_24TH,
            min_time_sec=None,
            fallback_top_k=False,
            target_n_steps=4,
            subslot_offsets=None,
            subslot_offset_scale=0.0,
            s1_gap4_nms_prob_cap=0.75,
        )
        expected_times = np.array(
            [0.0, (8.0 / 48.0) * 0.5, (32.0 / 48.0) * 0.5, (36.0 / 48.0) * 0.5],
            dtype=np.float64,
        )
        np.testing.assert_allclose(nms_times, expected_times, atol=1e-7)

        # Chain (8, 12, 16) with 0.65, 0.60, 0.55 (< 0.75): 12 suppressed, 8 & 16 kept.
        chain_probs = np.zeros((1, 48), dtype=np.float32)
        chain_probs[0, 8] = 0.65
        chain_probs[0, 12] = 0.60
        chain_probs[0, 16] = 0.55
        chain_times = inference.decode_probs_with_fallback(
            chain_probs,
            grid,
            threshold=0.5,
            allowed_slots=onset_models.SLOTS_16TH_24TH,
            min_time_sec=None,
            fallback_top_k=False,
            target_n_steps=2,
            subslot_offsets=None,
            subslot_offset_scale=0.0,
            s1_gap4_nms_prob_cap=0.75,
        )
        np.testing.assert_allclose(
            chain_times,
            np.array([(8.0 / 48.0) * 0.5, (16.0 / 48.0) * 0.5], dtype=np.float64),
            atol=1e-7,
        )

        # Validation errors for invalid clamp / NMS parameters.
        for bad_kw in (
            {"s1_density_clamp_band": -0.05},
            {"s1_density_clamp_max_shift": -0.1},
            {"s1_gap4_nms_prob_cap": 1.2},
            {"s1_gap4_nms_prob_cap": -0.1},
        ):
            with self.assertRaises(ValueError):
                inference.predict_itgpt_onsets_for_mert(
                    "bad_clamp",
                    mert,
                    grid,
                    object(),
                    difficulty="Hard",
                    target_density=1.0,
                    meter=9,
                    threshold=0.5,
                    max_beats=64,
                    device=torch.device("cpu"),
                    **bad_kw,
                )

    def test_beat_this_activations_e2e_tta_mixed_ensemble_and_zero_duplicate(
        self,
    ) -> None:
        """Verify E2E Stage-1 wiring, TTA trim/pad & shift parity, mixed ensemble, and 0 duplicate Beat This!."""
        # Pickup beat at 0.0 (9 beats, downbeat starts at 0.5 -> trim_start=1 in align_downbeat -> 8 beats).
        bt = np.arange(9, dtype=np.float64) * 0.5
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.5, 2.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        mert24 = np.zeros((9, 24, 8), dtype=np.float32)
        mert48 = np.zeros((9, 48, 8), dtype=np.float32)
        mert24[:, 12, 0] = 0.5
        mert48[:, 24, 0] = 0.5

        m_act_48 = arch_families.build_arch_model(
            "conformer",
            d_model=16,
            n_heads=2,
            n_layers=1,
            dropout_rate=0.0,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=48,
            feature_dim=8,
            use_beat_this_activations=True,
            use_audio_context=False,
        ).eval()
        m_act_48.max_beats = 16
        m_plain_24 = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=16,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=24,
            feature_dim=8,
            use_beat_this_activations=False,
        ).eval()
        mixed_ens = onset_models.OnsetEnsembleModelWrapper(
            models=(m_act_48, m_plain_24), weights=(0.6, 0.4)
        )

        # Build 50 Hz Beat This! logits -> 9 beats -> phase1_cache without duplicate forward pass.
        beat_logits = torch.full((300,), -8.0, dtype=torch.float32)
        db_logits = torch.full((300,), -8.0, dtype=torch.float32)
        for idx in range(0, 250, 25):
            beat_logits[idx] = 4.0
        db_logits[25] = 4.0
        db_logits[125] = 4.0
        db_logits[225] = 4.0

        seen_charts_by_model: list[tuple[bool, list[object]]] = []
        orig_predict_batch = ensemble.itgpt_eval.predict_charts_slots_and_holds

        def _spy_predict_batch(model, charts, **kw):
            seen_charts_by_model.append(
                (bool(getattr(model, "use_beat_this_activations", False)), list(charts))
            )
            return orig_predict_batch(model, charts, **kw)

        presets = (
            onset_models.DifficultyPreset(
                name="hard",
                meter=9,
                target_density=1.5,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        with (
            mock.patch.object(
                regularize.backends.beat_this_model.librosa,
                "load",
                return_value=(np.zeros(44100 * 5, dtype=np.float32), 22050),
                autospec=True,
            ),
            mock.patch.object(
                regularize.backends.beat_this_model,
                "predict_logits_from_waveform",
                return_value=(beat_logits, db_logits),
                autospec=True,
            ) as mock_bt_logits,
            mock.patch.object(
                audio_cache.beat_this_model,
                "predict_frame_activations_from_audio",
                side_effect=AssertionError("must reuse phase1_cache['beat_this_act']"),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(
                    mert48,
                    {48: mert48, 24: mert24},
                    {
                        (".mert_l2_6_10_16.npy", 48): mert48,
                        (".mert_l2_6_10_16.npy", 24): mert24,
                    },
                ),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_charts_slots_and_holds",
                side_effect=_spy_predict_batch,
                autospec=True,
            ),
            onset_models.song_phase1_cache_scope(),
        ):
            _ = regularize.estimate_beats(
                "tta_song.ogg",
                tracker="beat_this",
                device="cpu",
                regularize_tempo=False,
            )
            pack_out, _ = inference.predict_itgpt_pack_from_audio(
                "tta_song.ogg",
                mixed_ens,
                difficulties=presets,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                s1_shift_tta=True,
                s1_bar_phase_tta=True,
            )
        self.assertEqual(mock_bt_logits.call_count, 1)
        self.assertIn("hard", pack_out)
        self.assertEqual(len(seen_charts_by_model), 2)

        act_flag_0, act_charts = seen_charts_by_model[0]
        act_flag_1, plain_charts = seen_charts_by_model[1]
        self.assertTrue(act_flag_0)
        self.assertFalse(act_flag_1)
        # 4 bar phases * 3 intra-beat shifts * 1 preset = 12 charts.
        self.assertEqual(len(act_charts), 12)
        self.assertEqual(len(plain_charts), 12)
        self.assertTrue(all(c.beat_activations is None for c in plain_charts))
        self.assertTrue(all(c.beat_activations is not None for c in act_charts))

        # Verify trim_start=1 + bar_phase left_pad + intra-beat shift parity against beat_audio.
        # Phase k=0, delta=-1 -> index 0; k=0, delta=0 -> index 1; k=0, delta=+1 -> index 2.
        # Phase k=2, delta=0 -> index 2*3 + 1 = 7 (left-padded by 2 zeroed beats -> 4 + 2 = 6 beats).
        c_k0_m1 = act_charts[0]
        c_k0_0 = act_charts[1]
        c_k0_p1 = act_charts[2]
        c_k2_0 = act_charts[7]
        self.assertEqual(c_k0_0.beat_activations.shape, (8, 48, 2))
        self.assertEqual(c_k2_0.beat_activations.shape, (10, 48, 2))
        self.assertEqual(float(np.abs(c_k2_0.beat_activations[:2]).sum()), 0.0)
        np.testing.assert_allclose(c_k2_0.beat_activations[2:], c_k0_0.beat_activations)
        np.testing.assert_allclose(
            c_k0_m1.beat_activations,
            decoding._shift_intra_beat_frames(c_k0_0.beat_activations, -1),
        )
        np.testing.assert_allclose(
            c_k0_p1.beat_activations,
            decoding._shift_intra_beat_frames(c_k0_0.beat_activations, +1),
        )

        # Also verify single-chart predict_itgpt_onsets_from_audio passes beat_activations cleanly.
        single_seen: list[object] = []

        def _spy_single(model, synth_chart, **_kw):
            single_seen.append(synth_chart)
            return np.zeros((synth_chart.n_beats, 48), dtype=np.float32)

        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(
                    mert48,
                    {48: mert48},
                    {(".mert_l2_6_10_16.npy", 48): mert48},
                ),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                audio_cache.beat_this_model,
                "predict_frame_activations_from_audio",
                return_value=np.full((300, 2), 0.3, dtype=np.float32),
                autospec=True,
            ),
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_chart_slots",
                side_effect=_spy_single,
                autospec=True,
            ),
        ):
            _times, _ = inference.predict_itgpt_onsets_from_audio(
                "single_act.ogg",
                m_act_48,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
            )
        self.assertEqual(len(single_seen), 1)
        assert single_seen[0].beat_activations is not None
        self.assertEqual(single_seen[0].beat_activations.shape, (8, 48, 2))
        np.testing.assert_allclose(single_seen[0].beat_activations, 0.3, atol=1e-5)

    def test_decoupled_hold_weights_parity_and_separation(self) -> None:
        bt = np.arange(0.0, 2.5, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )

        class _MemberWithOffsetAndHold(nn.Module):
            def __init__(
                self, slot_val: float, hold_val: float, off_val: float
            ) -> None:
                super().__init__()
                self.slot_val = float(slot_val)
                self.hold_val = float(hold_val)
                self.off_val = float(off_val)
                self.n_frames_per_beat = 24
                self.max_beats = 64
                self.audio_feature_type = "mert"
                self.hold_event_head = nn.Linear(2, 2)
                self.subslot_offset_head = True
                self.calls = 0

            def _slot_logits(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                self.calls += 1
                b_sz, n_b = int(inputs["audio"].shape[0]), int(inputs["audio"].shape[1])
                logits = torch.full((b_sz, n_b, 48), -20.0, dtype=torch.float32)
                logits[:, :, 0] = float(np.log(self.slot_val / (1.0 - self.slot_val)))
                return logits

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                return torch.sigmoid(self._slot_logits(inputs))

            def forward_with_aux(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                logits = self._slot_logits(inputs)
                hs_logit_val = float(np.log(self.hold_val / (1.0 - self.hold_val)))
                hs_logits = torch.full_like(logits, hs_logit_val)
                off = torch.full_like(logits, self.off_val)
                return logits, {
                    "hold_start_logits": hs_logits,
                    "hold_end_logits": torch.zeros_like(logits),
                    "subslot_offset": off,
                }

            def forward_with_hold_probs(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                logits, aux = self.forward_with_aux(inputs)
                return (
                    torch.sigmoid(logits),
                    torch.sigmoid(aux["hold_start_logits"]),
                    torch.zeros_like(logits),
                )

        mert24 = np.ones((4, 24, 8), dtype=np.float32)
        presets = (
            onset_models.DifficultyPreset(
                name="challenge",
                meter=10,
                target_density=1.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )

        # (a) hold_weights=None is bit-exact identical to hold_weights=weights.
        m_a0 = _MemberWithOffsetAndHold(0.85, 0.15, +0.4)
        m_b0 = _MemberWithOffsetAndHold(0.35, 0.90, -0.2)
        ens_none = onset_models.OnsetEnsembleModelWrapper(
            models=(m_a0, m_b0), weights=(0.75, 0.25), hold_weights=None
        )
        ens_same = onset_models.OnsetEnsembleModelWrapper(
            models=(m_a0, m_b0), weights=(0.75, 0.25), hold_weights=(0.75, 0.25)
        )
        hp_none: dict[str, np.ndarray] = {}
        hp_same: dict[str, np.ndarray] = {}
        sp_none: dict[str, np.ndarray] = {}
        sp_same: dict[str, np.ndarray] = {}
        t_none = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert24,
            grid,
            ens_none,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            out_hold_probs=hp_none,
            out_slot_probs=sp_none,
            subslot_offset_scale=1.0,
        )
        t_same = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert24,
            grid,
            ens_same,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            out_hold_probs=hp_same,
            out_slot_probs=sp_same,
            subslot_offset_scale=1.0,
        )
        np.testing.assert_array_equal(t_none, t_same)
        np.testing.assert_array_equal(
            hp_none["hold_start_probs"], hp_same["hold_start_probs"]
        )
        np.testing.assert_array_equal(sp_none["slot_probs"], sp_same["slot_probs"])

        # (b) Decoupled weights=[1, 0] + hold_weights=[0, 1] separates slot/offset vs hold.
        m_a = _MemberWithOffsetAndHold(0.88, 0.12, +0.4)
        m_b = _MemberWithOffsetAndHold(0.20, 0.91, -0.4)
        ens_decoupled = onset_models.OnsetEnsembleModelWrapper(
            models=(m_a, m_b), weights=(1.0, 0.0), hold_weights=(0.0, 1.0)
        )
        hp_dec: dict[str, np.ndarray] = {}
        sp_dec: dict[str, np.ndarray] = {}
        t_dec = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert24,
            grid,
            ens_decoupled,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            out_hold_probs=hp_dec,
            out_slot_probs=sp_dec,
            subslot_offset_scale=1.0,
        )
        self.assertEqual(m_a.calls, 1)
        self.assertEqual(m_b.calls, 1)
        np.testing.assert_allclose(sp_dec["slot_probs"], 0.88, atol=1e-6)
        np.testing.assert_allclose(hp_dec["hold_start_probs"], 0.91, atol=1e-6)
        np.testing.assert_allclose(t_dec, bt[:4] + 0.4 * 0.5 / 48.0, atol=1e-6)

        # When out_hold_probs is None, weight=0.0 hold-only member is skipped cleanly.
        m_a.calls = 0
        m_b.calls = 0
        t_no_hp = inference.predict_itgpt_onsets_for_mert(
            "s",
            mert24,
            grid,
            ens_decoupled,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            out_hold_probs=None,
            subslot_offset_scale=1.0,
        )
        self.assertEqual(m_a.calls, 1)
        self.assertEqual(m_b.calls, 0)
        np.testing.assert_array_equal(t_no_hp, t_dec)

        # Same parity and separation for predict_itgpt_pack_from_audio.
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert24, {24: mert24}, {(".mert.npy", 24): mert24}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
        ):
            pack_hp_none: dict[str, np.ndarray] = {}
            pack_hp_same: dict[str, np.ndarray] = {}
            pack_none, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                ens_none,
                difficulties=presets,
                beat_grid=grid,
                device="cpu",
                filter_silence=False,
                out_hold_probs=pack_hp_none,
                subslot_offset_scale=1.0,
            )
            pack_same, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                ens_same,
                difficulties=presets,
                beat_grid=grid,
                device="cpu",
                filter_silence=False,
                out_hold_probs=pack_hp_same,
                subslot_offset_scale=1.0,
            )
            np.testing.assert_array_equal(
                pack_none["challenge"], pack_same["challenge"]
            )
            np.testing.assert_array_equal(
                pack_hp_none["challenge"], pack_hp_same["challenge"]
            )

            m_a.calls = 0
            m_b.calls = 0
            pack_hp_dec: dict[str, np.ndarray] = {}
            pack_sp_dec: dict[str, np.ndarray] = {}
            pack_dec, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                ens_decoupled,
                difficulties=presets,
                beat_grid=grid,
                device="cpu",
                filter_silence=False,
                out_hold_probs=pack_hp_dec,
                out_slot_probs=pack_sp_dec,
                subslot_offset_scale=1.0,
            )
            self.assertEqual(m_a.calls, 1)
            self.assertEqual(m_b.calls, 1)
            np.testing.assert_allclose(pack_sp_dec["challenge"], 0.88, atol=1e-6)
            np.testing.assert_allclose(pack_hp_dec["challenge"], 0.91, atol=1e-6)
            np.testing.assert_allclose(
                pack_dec["challenge"], bt[:4] + 0.4 * 0.5 / 48.0, atol=1e-6
            )

    def test_s1_quiet_rel_db_gate_and_legacy_parity(self) -> None:
        bt = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )

        class _QuietTestModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_frames_per_beat = 24
                self.max_beats = 64
                self.mert_dim = 8
                self.hold_event_head = True

            def _logits(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor]:
                audio = inputs["audio"]
                bsz, nb = int(audio.shape[0]), int(audio.shape[1])
                logits = torch.full((bsz, nb, 48), -8.0, dtype=torch.float32)
                # Activate slot 0 on beats 1, 3, 5 (times 0.5, 1.5, 2.5).
                logits[:, 1, 0] = 2.0
                logits[:, 3, 0] = 0.4
                logits[:, 5, 0] = 3.0
                hold_logits = torch.zeros((bsz, nb, 48), dtype=torch.float32)
                hold_logits[:, 1, 0] = -1.0
                hold_logits[:, 3, 0] = 2.0
                hold_logits[:, 5, 0] = 1.5
                return logits, hold_logits

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                logits, _ = self._logits(inputs)
                return torch.sigmoid(logits)

            def forward_with_aux(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                logits, hold_logits = self._logits(inputs)
                return logits, {
                    "hold_start_logits": hold_logits,
                    "hold_end_logits": torch.zeros_like(logits),
                }

            def forward_with_hold_probs(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                logits, hold_logits = self._logits(inputs)
                return (
                    torch.sigmoid(logits),
                    torch.sigmoid(hold_logits),
                    torch.zeros_like(logits),
                )

        model = _QuietTestModel()
        mert = np.zeros((len(bt), 24, 8), dtype=np.float32)
        presets = [
            onset_models.DifficultyPreset(
                name="challenge",
                meter=10,
                target_density=1.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            )
        ]

        # Build an RMS envelope with loud regions at 0.5s & 2.5s and a -25 dB
        # quiet gap at 1.5s that is still > -50 dBFS (defeating legacy filter).
        t_rms = np.linspace(0.0, 3.0, 129, dtype=np.float64)
        rms = np.where((t_rms >= 1.0) & (t_rms <= 2.0), 0.028, 0.5).astype(np.float64)
        ref_rms = float(np.percentile(rms, 95))
        rms_env = (rms, t_rms, ref_rms)

        with self.assertRaises(ValueError):
            inference.validate_s1_quiet_gate(1.0, 0.25)
        with self.assertRaises(ValueError):
            inference.validate_s1_quiet_gate(-18.0, -0.05)

        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {24: mert}, {(".mert.npy", 24): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                decoding.onset_envelope,
                "load_audio_rms_envelope",
                return_value=rms_env,
                autospec=True,
            ) as mock_rms_load,
        ):
            # 1) Legacy parity when s1_quiet_rel_db=None: keeps all 3 onsets.
            hp_legacy: dict[str, np.ndarray] = {}
            sp_legacy: dict[str, np.ndarray] = {}
            t_legacy, _ = inference.predict_itgpt_onsets_from_audio(
                "dummy.ogg",
                model,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=True,
                out_hold_probs=hp_legacy,
                out_slot_probs=sp_legacy,
                s1_quiet_rel_db=None,
            )
            t_mert_direct = inference.predict_itgpt_onsets_for_mert(
                "dummy",
                mert,
                grid,
                model,
                difficulty="generated",
                target_density=2.0,
                meter=10,
                threshold=0.5,
                max_beats=None,
                device=torch.device("cpu"),
                s1_quiet_rel_db=None,
            )
            np.testing.assert_array_equal(t_legacy, t_mert_direct)
            np.testing.assert_allclose(t_legacy, np.array([0.5, 1.5, 2.5]))
            self.assertEqual(mock_rms_load.call_count, 1)

            # 2) Opt-in s1_quiet_rel_db=-18.0 cuts 1.5s FP and keeps probs aligned
            #    with zero extra RMS audio loads.
            mock_rms_load.reset_mock()
            hp_gated: dict[str, np.ndarray] = {}
            sp_gated: dict[str, np.ndarray] = {}
            t_gated, _ = inference.predict_itgpt_onsets_from_audio(
                "dummy.ogg",
                model,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=True,
                out_hold_probs=hp_gated,
                out_slot_probs=sp_gated,
                s1_quiet_rel_db=-18.0,
                s1_quiet_window_sec=0.25,
            )
            self.assertEqual(mock_rms_load.call_count, 1)
            np.testing.assert_allclose(t_gated, np.array([0.5, 2.5]))
            np.testing.assert_allclose(
                hp_gated["hold_start_probs"],
                hp_legacy["hold_start_probs"][[0, 2]],
            )
            np.testing.assert_allclose(
                sp_gated["slot_probs"],
                sp_legacy["slot_probs"][[0, 2]],
            )

            # 3) predict_itgpt_pack_from_audio legacy parity + gated alignment.
            mock_rms_load.reset_mock()
            pack_hp_leg: dict[str, np.ndarray] = {}
            pack_sp_leg: dict[str, np.ndarray] = {}
            pack_leg, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                model,
                difficulties=presets,
                beat_grid=grid,
                device="cpu",
                filter_silence=True,
                out_hold_probs=pack_hp_leg,
                out_slot_probs=pack_sp_leg,
                s1_quiet_rel_db=None,
            )
            np.testing.assert_allclose(pack_leg["challenge"], np.array([0.5, 1.5, 2.5]))
            self.assertEqual(mock_rms_load.call_count, 1)

            mock_rms_load.reset_mock()
            pack_hp_gate: dict[str, np.ndarray] = {}
            pack_sp_gate: dict[str, np.ndarray] = {}
            pack_gate, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                model,
                difficulties=presets,
                beat_grid=grid,
                device="cpu",
                filter_silence=True,
                out_hold_probs=pack_hp_gate,
                out_slot_probs=pack_sp_gate,
                s1_quiet_rel_db=-18.0,
                s1_quiet_window_sec=0.25,
            )
            self.assertEqual(mock_rms_load.call_count, 1)
            np.testing.assert_allclose(pack_gate["challenge"], np.array([0.5, 2.5]))
            np.testing.assert_allclose(
                pack_hp_gate["challenge"],
                pack_hp_leg["challenge"][[0, 2]],
            )
            np.testing.assert_allclose(
                pack_sp_gate["challenge"],
                pack_sp_leg["challenge"][[0, 2]],
            )

        # 4) Direct predict_itgpt_onsets_for_mert with rms_env also honors gate.
        hp_mert: dict[str, np.ndarray] = {}
        sp_mert: dict[str, np.ndarray] = {}
        t_mert_gated = inference.predict_itgpt_onsets_for_mert(
            "dummy",
            mert,
            grid,
            model,
            difficulty="generated",
            target_density=2.0,
            meter=10,
            threshold=0.5,
            max_beats=None,
            device=torch.device("cpu"),
            out_hold_probs=hp_mert,
            out_slot_probs=sp_mert,
            s1_quiet_rel_db=-18.0,
            s1_quiet_window_sec=0.25,
            rms_env=rms_env,
        )
        np.testing.assert_allclose(t_mert_gated, np.array([0.5, 2.5]))
        np.testing.assert_allclose(
            hp_mert["hold_start_probs"], hp_legacy["hold_start_probs"][[0, 2]]
        )
        np.testing.assert_allclose(
            sp_mert["slot_probs"], sp_legacy["slot_probs"][[0, 2]]
        )

    def test_hold_end_probs_filters_to_calibrated_members_only(self) -> None:
        import json
        import pathlib
        import tempfile

        bt = np.arange(0.0, 2.5, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert = np.zeros((4, 24, 16), dtype=np.float32)

        class _CalibratedHoldWrap(nn.Module):
            def __init__(
                self,
                *,
                hs_val: float,
                he_val: float,
                end_active_loss_weight: float,
            ) -> None:
                super().__init__()
                self.hold_event_head = nn.Linear(4, 4)
                self.n_frames_per_beat = 24
                self.max_beats = 64
                self.audio_feature_type = "mert"
                self.hs_val = float(hs_val)
                self.he_val = float(he_val)
                self.run_config = {
                    "hold_event_end_active_loss_weight": float(end_active_loss_weight)
                }

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                ref_t = inputs.get("audio")
                if ref_t is None:
                    ref_t = inputs["beat_audio"]
                b, n_b = ref_t.shape[:2]
                out = torch.zeros((b, n_b, 48), dtype=torch.float32)
                out[:, :, 0] = 0.9
                return out

            def forward_with_hold_probs(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                probs = self.forward(inputs)
                hs = torch.full_like(probs, self.hs_val)
                he = torch.full_like(probs, self.he_val)
                return probs, hs, he

        m_w16 = _CalibratedHoldWrap(
            hs_val=0.20, he_val=0.50, end_active_loss_weight=0.0
        )
        m_w17_a = _CalibratedHoldWrap(
            hs_val=0.60, he_val=0.80, end_active_loss_weight=0.5
        )
        m_w17_b = _CalibratedHoldWrap(
            hs_val=0.80, he_val=0.92, end_active_loss_weight=0.5
        )
        ens_mixed = onset_models.OnsetEnsembleModelWrapper(
            models=(m_w16, m_w17_a, m_w17_b),
            weights=(0.6, 0.1, 0.3),
        )
        self.assertTrue(onset_models.onset_model_supports_hold_end_probs(ens_mixed))

        out_hp: dict[str, np.ndarray] = {}
        times = inference.predict_itgpt_onsets_for_mert(
            "he_song",
            mert,
            grid,
            ens_mixed,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            out_hold_probs=out_hp,
        )
        self.assertEqual(times.shape, (4,))
        # hold_start_probs blends all 3 members; hold_end_probs restricts to w17_a & w17_b.
        expected_hs = 0.6 * 0.20 + 0.1 * 0.60 + 0.3 * 0.80
        expected_he = (0.1 * 0.80 + 0.3 * 0.92) / 0.4
        np.testing.assert_allclose(out_hp["hold_start_probs"], expected_hs, atol=1e-5)
        np.testing.assert_allclose(out_hp["hold_end_probs"], expected_he, atol=1e-5)

        # Pack helper populates out_hold_end_probs strictly from calibrated members.
        presets = (
            onset_models.DifficultyPreset(
                name="challenge",
                meter=10,
                target_density=1.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        pack_hp: dict[str, np.ndarray] = {}
        pack_he: dict[str, np.ndarray] = {}
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {24: mert}, {(".mert_l2_6_10_16.npy", 24): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
        ):
            inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                ens_mixed,
                difficulties=presets,
                beat_grid=grid,
                device="cpu",
                filter_silence=False,
                out_hold_probs=pack_hp,
                out_hold_end_probs=pack_he,
                query_times_by_difficulty={"challenge": times},
            )
        np.testing.assert_allclose(pack_hp["challenge"], expected_hs, atol=1e-5)
        np.testing.assert_allclose(pack_he["challenge"], expected_he, atol=1e-5)

        # If ZERO members have hold_event_end_active_loss_weight > 0, omit hold_end_probs.
        ens_w16_only = onset_models.OnsetEnsembleModelWrapper(
            models=(m_w16,),
            weights=(1.0,),
        )
        self.assertFalse(onset_models.onset_model_supports_hold_end_probs(ens_w16_only))
        hp_w16: dict[str, np.ndarray] = {}
        inference.predict_itgpt_onsets_for_mert(
            "he_song_w16",
            mert,
            grid,
            ens_w16_only,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            out_hold_probs=hp_w16,
        )
        self.assertIn("hold_start_probs", hp_w16)
        self.assertNotIn("hold_end_probs", hp_w16)

        # Standalone out_hold_end_probs on predict_itgpt_onsets_from_audio + silence gate.
        rms_times = np.linspace(0.0, 2.0, 81, dtype=np.float64)
        rms = np.where((rms_times >= 0.35) & (rms_times <= 0.65), 0.01, 0.5).astype(
            np.float64
        )
        ref_rms = float(np.percentile(rms, 95))
        audio_he_only: dict[str, np.ndarray] = {}
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {24: mert}, {(".mert_l2_6_10_16.npy", 24): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                decoding.onset_envelope,
                "load_audio_rms_envelope",
                return_value=(rms, rms_times, ref_rms),
                autospec=True,
            ),
        ):
            filtered_t, _ = inference.predict_itgpt_onsets_from_audio(
                "dummy.ogg",
                ens_mixed,
                beat_grid=grid,
                device="cpu",
                threshold=0.5,
                max_beats=64,
                filter_silence=True,
                out_hold_end_probs=audio_he_only,
                s1_quiet_rel_db=-18.0,
                s1_quiet_window_sec=0.10,
            )
        self.assertEqual(filtered_t.shape, (3,))
        self.assertIn("hold_end_probs", audio_he_only)
        self.assertEqual(audio_he_only["hold_end_probs"].shape, (3,))
        np.testing.assert_allclose(
            audio_he_only["hold_end_probs"], expected_he, atol=1e-5
        )

        # load_onset_model_auto reads sibling config.json for hold_event_end_active_loss_weight.
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp) / "w17_run"
            run_dir.mkdir()
            ckpt = run_dir / "best_slot_f1.pt"
            ckpt.write_bytes(b"stub")
            (run_dir / "config.json").write_text(
                json.dumps({"run": {"hold_event_end_active_loss_weight": 0.5}}),
                encoding="utf-8",
            )
            stub_mod = _CalibratedHoldWrap(
                hs_val=0.5, he_val=0.7, end_active_loss_weight=0.0
            )
            stub_mod.run_config = {}
            with (
                mock.patch.object(
                    stage1_inference,
                    "is_itgpt_checkpoint",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    loaders.itgpt_trainers,
                    "load_placement_model",
                    return_value=stub_mod,
                    autospec=True,
                ),
            ):
                loaded_mod = onset_models.load_onset_model_auto(ckpt, device="cpu")
            self.assertAlmostEqual(
                onset_models.resolve_member_hold_end_active_loss_weight(loaded_mod),
                0.5,
            )

    def test_hold_end_pool_prefers_balanced_neg_weight_members(self) -> None:
        bt = np.arange(0.0, 2.5, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        mert = np.zeros((4, 24, 16), dtype=np.float32)

        class _HeWrap(nn.Module):
            def __init__(self, *, he_val: float, loss_w: float, neg_w: float) -> None:
                super().__init__()
                self.hold_event_head = nn.Linear(4, 4)
                self.n_frames_per_beat = 24
                self.max_beats = 64
                self.audio_feature_type = "mert"
                self.he_val = float(he_val)
                self.run_config = {
                    "hold_event_end_active_loss_weight": float(loss_w),
                    "hold_event_end_active_neg_weight": float(neg_w),
                }

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                ref_t = inputs.get("audio")
                if ref_t is None:
                    ref_t = inputs["beat_audio"]
                b, n_b = ref_t.shape[:2]
                out = torch.zeros((b, n_b, 48), dtype=torch.float32)
                out[:, :, 0] = 0.9
                return out

            def forward_with_hold_probs(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                probs = self.forward(inputs)
                return (
                    probs,
                    torch.full_like(probs, 0.5),
                    torch.full_like(probs, self.he_val),
                )

        m_old = _HeWrap(he_val=0.90, loss_w=0.5, neg_w=1.0)
        m_bal_a = _HeWrap(he_val=0.40, loss_w=0.5, neg_w=4.0)
        m_bal_b = _HeWrap(he_val=0.60, loss_w=0.5, neg_w=4.0)
        self.assertEqual(
            onset_models.resolve_member_hold_end_active_neg_weight(m_old), 1.0
        )
        self.assertEqual(
            onset_models.resolve_member_hold_end_active_neg_weight(m_bal_a), 4.0
        )
        self.assertEqual(
            onset_models.resolve_member_hold_end_active_neg_weight(object()), 1.0
        )

        def _pool_single(ens: onset_models.OnsetEnsembleModelWrapper) -> np.ndarray:
            out_hp: dict[str, np.ndarray] = {}
            inference.predict_itgpt_onsets_for_mert(
                "he_pool_song",
                mert,
                grid,
                ens,
                difficulty="Challenge",
                target_density=1.0,
                meter=10,
                threshold=0.5,
                max_beats=64,
                device=torch.device("cpu"),
                align_downbeat=False,
                out_hold_probs=out_hp,
            )
            return out_hp["hold_end_probs"]

        # Balanced members exist -> pool only them (renormalised 0.2/0.3 weights).
        ens_mixed = onset_models.OnsetEnsembleModelWrapper(
            models=(m_old, m_bal_a, m_bal_b), weights=(0.5, 0.2, 0.3)
        )
        expected_bal = (0.2 * 0.40 + 0.3 * 0.60) / 0.5
        np.testing.assert_allclose(_pool_single(ens_mixed), expected_bal, atol=1e-5)

        # Pack path pools identically.
        presets = (
            onset_models.DifficultyPreset(
                name="challenge",
                meter=10,
                target_density=1.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        pack_he: dict[str, np.ndarray] = {}
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {24: mert}, {(".mert_l2_6_10_16.npy", 24): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
        ):
            inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                ens_mixed,
                difficulties=presets,
                beat_grid=grid,
                device="cpu",
                filter_silence=False,
                out_hold_end_probs=pack_he,
            )
        np.testing.assert_allclose(pack_he["challenge"], expected_bal, atol=1e-5)

        # No balanced members -> backward compatible mean over all calibrated members.
        m_old_b = _HeWrap(he_val=0.70, loss_w=0.5, neg_w=1.0)
        ens_old = onset_models.OnsetEnsembleModelWrapper(
            models=(m_old, m_old_b), weights=(0.25, 0.75)
        )
        np.testing.assert_allclose(
            _pool_single(ens_old), 0.25 * 0.90 + 0.75 * 0.70, atol=1e-5
        )

        # A balanced member with zero hold weight must not trigger the filter.
        ens_zero_hw = onset_models.OnsetEnsembleModelWrapper(
            models=(m_old, m_bal_a),
            weights=(0.5, 0.5),
            hold_weights=(1.0, 0.0),
        )
        np.testing.assert_allclose(_pool_single(ens_zero_hw), 0.90, atol=1e-5)

    def test_load_onset_model_auto_attaches_hold_end_neg_weight_from_config(
        self,
    ) -> None:
        import json
        import pathlib
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp) / "w18_run"
            run_dir.mkdir()
            ckpt = run_dir / "best_slot_f1.pt"
            ckpt.write_bytes(b"stub")
            (run_dir / "config.json").write_text(
                json.dumps(
                    {
                        "run": {
                            "hold_event_end_active_loss_weight": 0.5,
                            "hold_event_end_active_neg_weight": 4.0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            stub_mod = nn.Linear(2, 2)
            with (
                mock.patch.object(
                    stage1_inference,
                    "is_itgpt_checkpoint",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    loaders.itgpt_trainers,
                    "load_placement_model",
                    return_value=stub_mod,
                    autospec=True,
                ),
            ):
                loaded = onset_models.load_onset_model_auto(ckpt, device="cpu")
            self.assertEqual(
                onset_models.resolve_member_hold_end_active_neg_weight(loaded), 4.0
            )
            self.assertAlmostEqual(
                onset_models.resolve_member_hold_end_active_loss_weight(loaded), 0.5
            )

    def test_resolve_pack_inference_batch_size_caps_constrained_cuda_vram(self):
        cuda_dev = torch.device("cuda", 0)
        cpu_dev = torch.device("cpu")
        # CPU and high-VRAM GPUs keep full pack batching.
        self.assertEqual(
            ensemble._resolve_pack_inference_batch_size(
                5, 513, cpu_dev, total_vram_bytes=8 * 1024**3
            ),
            5,
        )
        self.assertEqual(
            ensemble._resolve_pack_inference_batch_size(
                5, 513, cuda_dev, total_vram_bytes=24 * 1024**3
            ),
            5,
        )
        # Constrained <=10 GiB GPUs cap batch_size by beat budget.
        self.assertEqual(
            ensemble._resolve_pack_inference_batch_size(
                5, 513, cuda_dev, total_vram_bytes=8 * 1024**3
            ),
            1,
        )
        self.assertEqual(
            ensemble._resolve_pack_inference_batch_size(
                5, 400, cuda_dev, total_vram_bytes=8 * 1024**3
            ),
            2,
        )
        self.assertEqual(
            ensemble._resolve_pack_inference_batch_size(
                5, 180, cuda_dev, total_vram_bytes=8 * 1024**3
            ),
            5,
        )

    def test_make_shared_inputs_cache_bounds_constrained_cuda_vram(self):
        cuda_dev = torch.device("cuda", 0)
        cpu_dev = torch.device("cpu")
        constrained = ensemble.make_shared_inputs_cache(
            cuda_dev, total_vram_bytes=10 * 1024**3
        )
        constrained[("sig_a",)] = "val_a"
        constrained[("sig_b",)] = "val_b"
        self.assertEqual(list(constrained.keys()), [("sig_b",)])
        constrained.update({("sig_c",): "val_c", ("sig_d",): "val_d"})
        self.assertEqual(list(constrained.keys()), [("sig_d",)])
        constrained.setdefault(("sig_e",), "val_e")
        self.assertEqual(list(constrained.keys()), [("sig_e",)])
        constrained |= {("sig_f",): "val_f"}
        self.assertEqual(list(constrained.keys()), [("sig_f",)])

        large = ensemble.make_shared_inputs_cache(
            cuda_dev, total_vram_bytes=24 * 1024**3
        )
        large[("sig_a",)] = "val_a"
        large[("sig_b",)] = "val_b"
        self.assertEqual(len(large), 2)

        cpu_cache = ensemble.make_shared_inputs_cache(
            cpu_dev, total_vram_bytes=8 * 1024**3
        )
        cpu_cache[("sig_a",)] = "val_a"
        cpu_cache[("sig_b",)] = "val_b"
        self.assertEqual(len(cpu_cache), 2)


if __name__ == "__main__":
    unittest.main()
