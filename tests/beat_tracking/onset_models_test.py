from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.beat_tracking import beat_grid, onset_models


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
                onset_models.ddcl_features,
                "load_mert_features",
                wraps=onset_models.ddcl_features.load_mert_features,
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


if __name__ == "__main__":
    unittest.main()
