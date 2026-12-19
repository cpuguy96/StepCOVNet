from __future__ import annotations

import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.beat_tracking import beat_grid, regularize
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import audio_cache, loaders


class _DummyMertModel(torch.nn.Module):
    def model_config(self) -> dict[str, object]:
        return {
            "arch": "conformer",
            "mert_layers": [2, 6, 10, 16],
            "mert_cache_suffix": ".mert.npy",
            "use_transient_stream": False,
        }


class OnsetModelsTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in onset_models.__all__))
        for sym in onset_models.__all__:
            self.assertTrue(hasattr(onset_models, sym), sym)

    def test_weights_decode_suffix_and_transient_check(self) -> None:
        self.assertEqual(
            onset_models.normalize_onset_weights(2, [3.0, 1.0]), (0.75, 0.25)
        )
        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        probs = np.zeros((3, 48), dtype=np.float32)
        probs[:, 0] = 0.9
        times = onset_models.decode_itgpt_slots_to_times(
            probs, grid, threshold=0.5, allowed_slots=onset_models.SLOTS_8TH
        )
        self.assertGreaterEqual(times.size, 2)

        mdl = _DummyMertModel()
        self.assertFalse(onset_models.single_needs_spectral48_transient(mdl))
        self.assertFalse(onset_models.needs_spectral48_transient(mdl))
        self.assertEqual(
            onset_models.resolve_member_mert_suffix(mdl, ".mert.npy"), ".mert.npy"
        )

        with tempfile.TemporaryDirectory() as tmp:
            bad_ckpt = pathlib.Path(tmp) / "not_itgpt.pt"
            torch.save({"model_state": {}}, bad_ckpt)
            self.assertFalse(onset_models.is_itgpt_checkpoint(bad_ckpt))

    def test_secondary_suffix_and_prepare_dual_ssl_48f(self) -> None:
        class _Member(torch.nn.Module):
            def __init__(
                self,
                sfx: str,
                sec_sfx: str,
                nf: int,
                *,
                preserve_primary_layers: bool = False,
            ) -> None:
                super().__init__()
                self.mert_cache_suffix = sfx
                self.secondary_mert_cache_suffix = sec_sfx
                self.n_frames_per_beat = nf
                self.preserve_primary_layers = preserve_primary_layers

        m_single = _Member(".mert_a.npy", "", 24)
        m_dual = _Member(".mert_b.npy", ".muq.npy", 48)
        m_packed = _Member(".mert_4d.npy", ".muq.npy", 48, preserve_primary_layers=True)
        self.assertEqual(
            onset_models.resolve_member_secondary_mert_suffix(m_single), ""
        )
        self.assertEqual(
            onset_models.resolve_member_secondary_mert_suffix(m_dual), ".muq.npy"
        )
        self.assertEqual(
            onset_models.resolve_member_ssl_cache_key(m_single, ".fallback.npy"),
            ".mert_a.npy",
        )
        self.assertEqual(
            onset_models.resolve_member_ssl_cache_key(m_dual, ".fallback.npy"),
            ".mert_b.npy+.muq.npy",
        )

        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        arrays = {
            ".mert_a.npy": np.full((200, 8), 1.0, dtype=np.float32),
            ".mert_b.npy": np.full((200, 10), 2.0, dtype=np.float32),
            ".mert_4d.npy": np.full((200, 4, 6), 3.0, dtype=np.float32),
            ".muq.npy": np.full((200, 12), 4.0, dtype=np.float32),
        }
        ens = onset_models.OnsetEnsembleModelWrapper(
            models=(m_dual, m_single, m_packed), weights=(0.5, 0.25, 0.25)
        )
        with tempfile.TemporaryDirectory() as tmp:
            audio_path = pathlib.Path(tmp) / "song.wav"
            audio_path.write_bytes(b"RIFF")
            for sfx, arr in arrays.items():
                np.save(audio_path.with_suffix(sfx), arr)
            with unittest.mock.patch.object(
                audio_cache.ddcl_features,
                "load_mert_features",
                wraps=audio_cache.ddcl_features.load_mert_features,
                autospec=True,
            ) as spy_load:
                primary, by_nf, by_sfx_nf = (
                    onset_models.prepare_beat_ssl_for_onset_model(
                        str(audio_path),
                        grid,
                        ens,
                        mert_layers=(2, 6, 10, 16),
                        mert_cache_suffix=".default.npy",
                        device="cpu",
                        use_mert_cache=False,
                    )
                )
            load_calls = [
                str(call.kwargs["cache_suffix"]) for call in spy_load.call_args_list
            ]

        self.assertEqual(
            sorted(load_calls),
            [".mert_4d.npy", ".mert_a.npy", ".mert_b.npy", ".muq.npy"],
        )
        self.assertEqual(primary.shape, (4, 48, 22))
        np.testing.assert_allclose(primary[..., :10], 2.0)
        np.testing.assert_allclose(primary[..., 10:], 4.0)
        self.assertIn(48, by_nf)
        self.assertEqual(by_sfx_nf[(".mert_b.npy+.muq.npy", 48)].shape, (4, 48, 22))
        self.assertEqual(by_sfx_nf[(".mert_a.npy", 24)].shape, (4, 24, 8))
        packed = by_sfx_nf[(".mert_4d.npy+.muq.npy", 48)]
        self.assertEqual(packed.shape, (4, 48, 4 * 6 + 12))
        np.testing.assert_allclose(packed[..., :24], 3.0)
        np.testing.assert_allclose(packed[..., 24:], 4.0)

    def test_decode_subslot_offsets_bounded_clamping_and_zero_scale(self) -> None:
        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        probs = np.zeros((3, 48), dtype=np.float32)
        probs[0, 12] = 0.9
        probs[1, 24] = 0.8
        probs[2, 36] = 0.7

        base_times = onset_models.decode_itgpt_slots_to_times(
            probs, grid, threshold=0.5, use_slot_centers=False
        )
        offsets = np.zeros((3, 48), dtype=np.float32)
        offsets[0, 12] = 0.25  # +0.25 slot
        offsets[1, 24] = -2.0  # clamped to -0.5 slot
        offsets[2, 36] = np.nan  # non-finite falls back to 0.0

        # scale=0.0 preserves exact baseline even when subslot_offsets is provided.
        zero_scale_times = onset_models.decode_itgpt_slots_to_times(
            probs,
            grid,
            threshold=0.5,
            use_slot_centers=False,
            subslot_offsets=offsets,
            subslot_offset_scale=0.0,
        )
        np.testing.assert_array_equal(zero_scale_times, base_times)

        shifted_times = onset_models.decode_itgpt_slots_to_times(
            probs,
            grid,
            threshold=0.5,
            use_slot_centers=False,
            subslot_offsets=offsets,
            subslot_offset_scale=1.0,
        )
        beat_dur = 0.5
        expected = np.array(
            [
                0.0 + (12.0 + 0.25) * beat_dur / 48.0,
                0.5 + (24.0 - 0.5) * beat_dur / 48.0,
                1.0 + 36.0 * beat_dur / 48.0,
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(shifted_times, expected, atol=1e-7)

        with self.assertRaises(ValueError):
            onset_models.decode_itgpt_slots_to_times(
                probs,
                grid,
                subslot_offsets=offsets,
                subslot_offset_scale=-0.1,
            )
        with self.assertRaises(ValueError):
            onset_models.decode_itgpt_slots_to_times(
                probs,
                grid,
                subslot_offsets=np.zeros((2, 48), dtype=np.float32),
                subslot_offset_scale=1.0,
            )

        class _OffsetMod(torch.nn.Module):
            def __init__(self, enabled: bool) -> None:
                super().__init__()
                self.subslot_offset_head = enabled

        m_off = _OffsetMod(False)
        m_on = _OffsetMod(True)
        self.assertFalse(onset_models.onset_model_supports_subslot_offset(m_off))
        self.assertTrue(onset_models.onset_model_supports_subslot_offset(m_on))
        self.assertFalse(
            onset_models.onset_model_supports_subslot_offset(
                types.SimpleNamespace(subslot_offset_head=True)
            )
        )
        ens = onset_models.OnsetEnsembleModelWrapper(
            models=(m_off, m_on), weights=(0.5, 0.5)
        )
        self.assertTrue(onset_models.onset_model_supports_subslot_offset(ens))

    def test_extract_optional_beat_this_act_noop_for_existing_models(self) -> None:
        """Models without use_beat_this_activations=True return None with zero extra work."""

        class _Member(torch.nn.Module):
            def __init__(self, nf: int, *, use_act: bool = False) -> None:
                super().__init__()
                self.n_frames_per_beat = nf
                self.use_beat_this_activations = use_act

        m_off_24 = _Member(24, use_act=False)
        m_off_48 = _Member(48, use_act=False)
        m_mock = types.SimpleNamespace(
            n_frames_per_beat=24, use_beat_this_activations=object()
        )
        ens_off = onset_models.OnsetEnsembleModelWrapper(
            models=(m_off_24, m_off_48, m_mock), weights=(0.4, 0.4, 0.2)
        )
        self.assertFalse(onset_models.single_needs_beat_this_activations(m_off_24))
        self.assertFalse(onset_models.single_needs_beat_this_activations(m_mock))
        self.assertFalse(onset_models.needs_beat_this_activations(ens_off))

        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        with (
            mock.patch.object(
                ddcl_features,
                "load_beat_this_activations",
                side_effect=AssertionError("should not load sibling activations"),
                autospec=True,
            ),
            mock.patch.object(
                audio_cache.beat_this_model,
                "predict_frame_activations_from_audio",
                side_effect=AssertionError("should not run Beat This! fallback"),
                autospec=True,
            ),
        ):
            self.assertIsNone(
                onset_models.extract_optional_beat_this_act(
                    "nonexistent.ogg", grid, m_off_24, device="cpu"
                )
            )
            self.assertIsNone(
                onset_models.extract_optional_beat_this_act(
                    "nonexistent.ogg", grid, ens_off, device="cpu"
                )
            )

    def test_extract_optional_beat_this_act_sources_mixed_and_silence_isolation(
        self,
    ) -> None:
        """Verify sibling .beat_this_act.npy, phase1_cache reuse, fallback, and song isolation."""

        class _Member(torch.nn.Module):
            def __init__(self, nf: int, *, use_act: bool) -> None:
                super().__init__()
                self.n_frames_per_beat = nf
                self.use_beat_this_activations = use_act

        m_on_24 = _Member(24, use_act=True)
        m_on_48 = _Member(48, use_act=True)
        m_off_12 = _Member(12, use_act=False)
        mixed_ens = onset_models.OnsetEnsembleModelWrapper(
            models=(m_on_24, m_off_12, m_on_48), weights=(0.4, 0.2, 0.4)
        )
        self.assertTrue(onset_models.needs_beat_this_activations(mixed_ens))

        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        # (i) Sibling .beat_this_act.npy path for mixed 24f + 48f ensemble.
        with tempfile.TemporaryDirectory() as tmp:
            audio_path = pathlib.Path(tmp) / "song.wav"
            audio_path.write_bytes(b"RIFF")
            src_act = np.stack(
                [
                    np.linspace(0.0, 1.0, 200, dtype=np.float32),
                    np.full((200,), 0.25, dtype=np.float32),
                ],
                axis=-1,
            )
            np.save(
                audio_path.with_suffix(ddcl_constants.BEAT_THIS_ACT_CACHE_SUFFIX),
                src_act,
            )
            with mock.patch.object(
                audio_cache.beat_this_model,
                "predict_frame_activations_from_audio",
                side_effect=AssertionError(
                    "sibling .beat_this_act.npy should avoid fallback"
                ),
                autospec=True,
            ):
                out_sib = onset_models.extract_optional_beat_this_act(
                    str(audio_path), grid, mixed_ens, device="cpu"
                )
        assert out_sib is not None
        self.assertEqual(sorted(out_sib.keys()), [24, 48])
        self.assertNotIn(12, out_sib)
        for nf in (24, 48):
            expected = ddcl_features.beats_to_beat_activations_tensor(
                src_act, grid.beat_times_with_end, n_frames=nf
            )
            self.assertEqual(out_sib[nf].shape, (4, nf, 2))
            self.assertEqual(out_sib[nf].dtype, np.float32)
            np.testing.assert_allclose(out_sib[nf], expected, atol=1e-6)

        # (ii) Phase-1 cache populated once by estimate_beats_beat_this (0 duplicate Beat This! call).
        beat_logits = torch.full((200,), -10.0, dtype=torch.float32)
        db_logits = torch.full((200,), -10.0, dtype=torch.float32)
        for idx in (0, 25, 50, 75, 100):
            beat_logits[idx] = 6.0
        db_logits[0] = 6.0
        db_logits[100] = 6.0
        expected_probs = (
            torch.sigmoid(torch.stack([beat_logits, db_logits], dim=-1))
            .numpy()
            .astype(np.float32)
        )

        with (
            mock.patch.object(
                regularize.backends.beat_this_model.librosa,
                "load",
                return_value=(np.zeros(44100 * 4, dtype=np.float32), 22050),
                autospec=True,
            ),
            mock.patch.object(
                regularize.backends.beat_this_model,
                "predict_logits_from_waveform",
                return_value=(beat_logits, db_logits),
                autospec=True,
            ) as mock_logits,
            mock.patch.object(
                audio_cache.beat_this_model,
                "predict_frame_activations_from_audio",
                side_effect=AssertionError(
                    "phase1_cache hit should avoid duplicate Beat This! call"
                ),
                autospec=True,
            ),
            onset_models.song_phase1_cache_scope(),
        ):
            est_grid = regularize.estimate_beats_beat_this(
                "cached_song.ogg", device="cpu"
            )
            cache = onset_models.get_active_phase1_audio_cache()
            assert cache is not None
            self.assertIn("cached_song.ogg", cache["beat_this_act"])
            np.testing.assert_allclose(
                cache["beat_this_act"]["cached_song.ogg"], expected_probs, atol=1e-6
            )
            out_cached = onset_models.extract_optional_beat_this_act(
                "cached_song.ogg", est_grid, mixed_ens, device="cpu"
            )
        self.assertEqual(mock_logits.call_count, 1)
        assert out_cached is not None
        for nf in (24, 48):
            np.testing.assert_allclose(
                out_cached[nf],
                ddcl_features.beats_to_beat_activations_tensor(
                    expected_probs, est_grid.beat_times_with_end, n_frames=nf
                ),
                atol=1e-6,
            )

        # (iii) Fallback path (e.g. ORACLE_GRID without Phase-1 Beat This! run) + song/silence isolation.
        song_fallback = np.full((200, 2), 0.7, dtype=np.float32)
        silence_fallback = np.zeros((200, 2), dtype=np.float32)
        with mock.patch.object(
            audio_cache.beat_this_model,
            "predict_frame_activations_from_audio",
            side_effect=[song_fallback, silence_fallback],
            autospec=True,
        ) as mock_fb:
            with onset_models.song_phase1_cache_scope():
                out_fb = onset_models.extract_optional_beat_this_act(
                    "unseen_song.ogg", grid, m_on_24, device="cpu"
                )
                # Second lookup for same song inside scope hits phase1_cache without re-running Beat This!.
                out_fb_2 = onset_models.extract_optional_beat_this_act(
                    "unseen_song.ogg", grid, m_on_48, device="cpu"
                )
            # New scope for silent audio never reuses stale cache from unseen_song.ogg.
            with onset_models.song_phase1_cache_scope():
                out_sil = onset_models.extract_optional_beat_this_act(
                    "silence.ogg", grid, m_on_24, device="cpu"
                )
        self.assertEqual(mock_fb.call_count, 2)
        assert out_fb is not None and out_fb_2 is not None and out_sil is not None
        self.assertAlmostEqual(float(out_fb[24][0, 0, 0]), 0.7, places=5)
        self.assertAlmostEqual(float(out_fb_2[48][0, 0, 0]), 0.7, places=5)
        self.assertEqual(float(np.abs(out_sil[24]).sum()), 0.0)

    def test_normalize_onset_hold_weights_and_loader(self) -> None:
        class _HoldMod(torch.nn.Module):
            def __init__(self, with_hold: bool) -> None:
                super().__init__()
                if with_hold:
                    self.hold_event_head = torch.nn.Linear(2, 2)

        m_no = _HoldMod(False)
        m_h1 = _HoldMod(True)
        m_h2 = _HoldMod(True)

        self.assertIsNone(onset_models.normalize_onset_hold_weights((m_no, m_h1), None))
        # Non-hold-capable member is zeroed out and active hold-capable weights renormalize.
        self.assertEqual(
            onset_models.normalize_onset_hold_weights(
                (m_no, m_h1, m_h2), [0.5, 0.1, 0.4]
            ),
            (0.0, 0.2, 0.8),
        )
        for bad_hw in ([0.5], [-0.1, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]):
            with self.assertRaises(ValueError):
                onset_models.normalize_onset_hold_weights((m_no, m_h1, m_h2), bad_hw)

        ens_disabled = onset_models.OnsetEnsembleModelWrapper(
            models=(m_no, m_h1), weights=(0.5, 0.5), hold_weights=(1.0, 0.0)
        )
        self.assertFalse(onset_models.onset_model_supports_hold_probs(ens_disabled))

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
                side_effect=[m_h1, m_h2],
                autospec=True,
            ),
        ):
            ens = onset_models.load_onset_models_auto(
                ["a.pt", "b.pt"],
                weights=[1.0, 0.0],
                hold_weights=[0.0, 2.0],
                device="cpu",
            )
        self.assertIsInstance(ens, onset_models.OnsetEnsembleModelWrapper)
        self.assertEqual(ens.weights, (1.0, 0.0))
        self.assertEqual(ens.hold_weights, (0.0, 1.0))
        self.assertTrue(onset_models.onset_model_supports_hold_probs(ens))

        with self.assertRaises(ValueError):
            onset_models.load_onset_models_auto(
                ["a.pt", "b.pt"], hold_weights=[1.0], device="cpu"
            )

    def test_prepare_beat_ssl_for_onset_model_fp16_pre_reduction_parity(self) -> None:
        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        rng = np.random.default_rng(77)
        mert_4d = rng.standard_normal((250, 4, 16)).astype(np.float32)
        muq_2d = rng.standard_normal((250, 12)).astype(np.float32)

        class _DualMember:
            def __init__(self) -> None:
                self.n_frames_per_beat = 48
                self.mert_cache_suffix = ".mert_4d.npy"
                self.secondary_mert_cache_suffix = ".muq.npy"

        ens = onset_models.OnsetEnsembleModelWrapper(
            models=(_DualMember(),), weights=(1.0,)
        )
        with mock.patch.object(
            stage1_inference,
            "load_or_extract_mert_for_audio",
            side_effect=lambda _ap, **kw: (
                mert_4d if kw["mert_cache_suffix"] == ".mert_4d.npy" else muq_2d
            ),
            autospec=True,
        ):
            p32, _, _ = onset_models.prepare_beat_ssl_for_onset_model(
                "dummy.ogg",
                grid,
                ens,
                mert_layers=(2, 6, 10, 16),
                mert_cache_suffix=".mert_4d.npy",
                device="cpu",
                use_mert_cache=True,
                out_dtype=np.float32,
            )
            p16, _, _ = onset_models.prepare_beat_ssl_for_onset_model(
                "dummy.ogg",
                grid,
                ens,
                mert_layers=(2, 6, 10, 16),
                mert_cache_suffix=".mert_4d.npy",
                device="cpu",
                use_mert_cache=True,
                out_dtype=np.float16,
            )
        self.assertEqual(p16.dtype, np.float16)
        np.testing.assert_array_equal(p16, p32.astype(np.float16))

    def test_prepare_beat_ssl_for_onset_model_3d_plus_3d_same_layers_parity(
        self,
    ) -> None:
        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        rng = np.random.default_rng(88)
        prim_4d = rng.standard_normal((250, 4, 8)).astype(np.float32)
        sec_4d = rng.standard_normal((250, 4, 6)).astype(np.float32)

        class _Member:
            def __init__(self, preserve: bool) -> None:
                self.n_frames_per_beat = 24
                self.mert_cache_suffix = ".prim_4d.npy"
                self.secondary_mert_cache_suffix = ".sec_4d.npy"
                self.preserve_primary_layers = preserve

        for preserve in (False, True):
            ens = onset_models.OnsetEnsembleModelWrapper(
                models=(_Member(preserve),), weights=(1.0,)
            )
            with mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                side_effect=lambda _ap, **kw: (
                    prim_4d if kw["mert_cache_suffix"] == ".prim_4d.npy" else sec_4d
                ),
                autospec=True,
            ):
                fused, _, _ = onset_models.prepare_beat_ssl_for_onset_model(
                    "dummy.ogg",
                    grid,
                    ens,
                    mert_layers=(2, 6, 10, 16),
                    mert_cache_suffix=".prim_4d.npy",
                    device="cpu",
                    use_mert_cache=True,
                    out_dtype=np.float16,
                )
            ref_prim = ddcl_features.beats_to_mert_tensor(
                prim_4d, grid.beat_times_with_end, n_frames=24
            )
            ref_sec = ddcl_features.beats_to_mert_tensor(
                sec_4d, grid.beat_times_with_end, n_frames=24
            )
            ref_fused = ddcl_features.fuse_beat_ssl_tensors(
                ref_prim,
                ref_sec,
                dtype=np.float16,
                preserve_primary_layers=preserve,
            )
            self.assertEqual(fused.shape, ref_fused.shape)
            self.assertEqual(fused.ndim, 4)
            np.testing.assert_array_equal(fused, ref_fused)

    def test_prepare_beat_ssl_preserve_fp16_and_memoizes_beat_sync(self) -> None:
        import pathlib
        import tempfile

        grid = beat_grid.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        rng = np.random.default_rng(123)
        prim = rng.standard_normal((250, 8)).astype(np.float16)
        sec = rng.standard_normal((250, 6)).astype(np.float16)
        tert = rng.standard_normal((250, 4)).astype(np.float16)

        class _SslMember:
            def __init__(self, sfx: str, sec_sfx: str, tert_sfx: str) -> None:
                self.n_frames_per_beat = 48
                self.mert_cache_suffix = sfx
                self.secondary_mert_cache_suffix = sec_sfx
                self.tertiary_mert_cache_suffix = tert_sfx
                self.preserve_primary_layers = True

        ens = onset_models.OnsetEnsembleModelWrapper(
            models=(
                _SslMember(".omar_rq.npy", ".muq.npy", ".mert_t.npy"),
                _SslMember(".omar_rq.npy", ".muq.npy", ""),
            ),
            weights=(0.5, 0.5),
        )
        with tempfile.TemporaryDirectory() as tmp:
            audio_p = pathlib.Path(tmp) / "song.ogg"
            audio_p.write_bytes(b"")
            np.save(audio_p.with_suffix(".omar_rq.npy"), prim)
            np.save(audio_p.with_suffix(".muq.npy"), sec)
            np.save(audio_p.with_suffix(".mert_t.npy"), tert)

            loaded_fp16 = onset_models.load_or_extract_mert_for_audio(
                str(audio_p),
                mert_cache_suffix=".omar_rq.npy",
                preserve_fp16=True,
                use_mert_cache=False,
            )
            self.assertEqual(loaded_fp16.dtype, np.float16)

            loaded_fp32 = onset_models.load_or_extract_mert_for_audio(
                str(audio_p),
                mert_cache_suffix=".omar_rq.npy",
                preserve_fp16=False,
                use_mert_cache=False,
            )
            self.assertEqual(loaded_fp32.dtype, np.float32)

            real_b2m = ddcl_features.beats_to_mert_tensor
            calls = {"n": 0}

            def _counting_b2m(*args: object, **kwargs: object) -> np.ndarray:
                calls["n"] += 1
                return real_b2m(*args, **kwargs)  # type: ignore[arg-type]

            with mock.patch.object(
                ddcl_features,
                "beats_to_mert_tensor",
                side_effect=_counting_b2m,
                autospec=True,
            ):
                p16, _, by16 = onset_models.prepare_beat_ssl_for_onset_model(
                    str(audio_p),
                    grid,
                    ens,
                    mert_layers=(2, 6, 10, 16),
                    mert_cache_suffix=".omar_rq.npy",
                    device="cpu",
                    use_mert_cache=False,
                    out_dtype=np.float16,
                )
            p32, _, by32 = onset_models.prepare_beat_ssl_for_onset_model(
                str(audio_p),
                grid,
                ens,
                mert_layers=(2, 6, 10, 16),
                mert_cache_suffix=".omar_rq.npy",
                device="cpu",
                use_mert_cache=False,
                out_dtype=np.float32,
            )
            # 3 unique suffixes synced once each (not 5 calls across Tri + Dual).
            self.assertEqual(calls["n"], 3)
            self.assertEqual(p16.dtype, np.float16)
            for key in by16:
                np.testing.assert_array_equal(by16[key], by32[key].astype(np.float16))
            np.testing.assert_array_equal(p16, p32.astype(np.float16))


if __name__ == "__main__":
    unittest.main()
