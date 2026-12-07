from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import beat_grid, inference, onset_models
from stepcovnet.itgpt import arch_families


class InferenceTest(unittest.TestCase):
    def test_public_only_all_exports_and_compat(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in inference.__all__))
        for sym in inference.__all__:
            self.assertTrue(hasattr(inference, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in beat_tracking.__all__))
        self.assertTrue(hasattr(beat_tracking, "_predict_itgpt_onsets_for_mert"))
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
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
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
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
            ),
            mock.patch.object(
                inference.onset_envelope,
                "load_audio_rms_envelope",
                return_value=np.ones((4,), dtype=np.float32),
            ),
            mock.patch.object(
                beat_tracking,
                "_predict_itgpt_onsets_for_mert",
                side_effect=lambda *_a, **kw: (
                    kw["out_hold_probs"].__setitem__(
                        "hold_start_probs", np.array([0.1, 0.8, 0.3], dtype=np.float32)
                    ),
                    kw["out_slot_probs"].__setitem__(
                        "slot_probs", np.array([0.52, 0.95, 0.61], dtype=np.float32)
                    ),
                    np.array([0.5, 1.0, 1.5], dtype=np.float64),
                )[-1],
            ),
            mock.patch.object(
                inference.onset_envelope,
                "filter_silent_onsets",
                return_value=np.array([1.0], dtype=np.float64),
            ),
            mock.patch.object(
                inference.onset_envelope,
                "audible_mask_for_times",
                return_value=np.array([False, True, False], dtype=bool),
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


if __name__ == "__main__":
    unittest.main()
