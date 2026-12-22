from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import zero_training


def _make_synthetic_chart(
    song_key: str,
    *,
    meter: int,
    slots: np.ndarray,
    n_frames: int = 4,
    feat_dim: int = 2,
) -> ddcl_datasets.DdclChart:
    """Create a minimal DdclChart for CPU unit tests.

    Args:
        song_key: Chart song identifier.
        meter: Integer difficulty meter.
        slots: Ground-truth slot matrix ``(n_beats, 48)``.
        n_frames: Frames per beat for synthetic features.
        feat_dim: Feature width per frame.

    Returns:
        Synthetic :class:`DdclChart` instance.
    """
    n_beats = int(slots.shape[0])
    beat_audio = np.zeros((n_beats, n_frames, feat_dim), dtype=np.float32)
    stream = np.tile(np.array([[float(meter), 120.0]], dtype=np.float32), (n_beats, 1))
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="challenge",
        meter=meter,
        beat_audio=beat_audio,
        stream=stream,
        slots=slots.astype(np.float32),
        memlen=15,
    )


class ZeroTrainingTests(unittest.TestCase):
    """CPU unit tests for soup averaging, ensembling, LOSO thresholds, and TTA."""

    def test_average_state_dicts_computes_mean_and_checks_compatibility(self) -> None:
        """Float tensors average cleanly; key/shape mismatches raise ValueError."""
        sd1 = {
            "w": torch.tensor([1.0, 3.0], dtype=torch.float32),
            "buf": torch.tensor([7], dtype=torch.int64),
        }
        sd2 = {
            "w": torch.tensor([3.0, 5.0], dtype=torch.float32),
            "buf": torch.tensor([99], dtype=torch.int64),
        }
        avg = zero_training.average_state_dicts([sd1, sd2])
        self.assertTrue(torch.allclose(avg["w"], torch.tensor([2.0, 4.0])))
        self.assertEqual(int(avg["buf"].item()), 7)

        with self.assertRaises(ValueError):
            zero_training.average_state_dicts([])
        with self.assertRaises(ValueError):
            zero_training.average_state_dicts([sd1, {"w": sd1["w"]}])
        with self.assertRaises(ValueError):
            zero_training.average_state_dicts(
                [sd1, {"w": torch.zeros(3), "buf": sd1["buf"]}]
            )

    def test_ensemble_probs_prob_and_logit_modes(self) -> None:
        """Prob and logit ensembling produce distinct expected outputs."""
        p1 = [np.array([[0.2, 0.9]], dtype=np.float32)]
        p2 = [np.array([[0.8, 0.9]], dtype=np.float32)]

        prob_out = zero_training.ensemble_probs([p1, p2], mode="prob")
        self.assertEqual(len(prob_out), 1)
        np.testing.assert_allclose(
            prob_out[0], np.array([[0.5, 0.9]], dtype=np.float32)
        )

        logit_out = zero_training.ensemble_probs([p1, p2], mode="logit")
        np.testing.assert_allclose(
            logit_out[0], np.array([[0.5, 0.9]], dtype=np.float32), atol=1e-6
        )

        # Asymmetric values differ between prob mean and logit mean.
        a = [np.array([[0.1, 0.5]], dtype=np.float32)]
        b = [np.array([[0.9, 0.9]], dtype=np.float32)]
        prob_ab = zero_training.ensemble_probs([a, b], mode="prob")[0]
        logit_ab = zero_training.ensemble_probs([a, b], mode="logit")[0]
        self.assertGreater(abs(float(prob_ab[0, 1]) - float(logit_ab[0, 1])), 1e-3)

    def test_section_index_matches_diagnostics_boundaries(self) -> None:
        """Verify intro/body/outro slices for lengths 10, 37, and 100."""
        for n_beats in (10, 37, 100):
            idx = zero_training.section_index(n_beats)
            i1 = min(n_beats, max(1, int(0.1 * n_beats)))
            i2 = min(n_beats, max(i1, int(0.9 * n_beats)))
            self.assertEqual(idx.shape, (n_beats,))
            self.assertTrue(np.all(idx[:i1] == 0))
            self.assertTrue(np.all(idx[i1:i2] == 1))
            self.assertTrue(np.all(idx[i2:] == 2))

    def test_fit_loso_group_thresholds_picks_group_thresholds_without_leakage(
        self,
    ) -> None:
        """LOSO fitting learns distinct group thresholds and never leaks held-out song."""
        charts: list[ddcl_datasets.DdclChart] = []
        probs: list[np.ndarray] = []
        # All 3 songs have high-prob false positives in intro (0.60 on negatives)
        # and low-prob true positives in body (0.35 on positives).
        for idx, song in enumerate(("pack/s0", "pack/s1", "pack/s2")):
            slots = np.zeros((10, 48), dtype=np.float32)
            p = np.zeros((10, 48), dtype=np.float32)
            # Beat 0 (intro): true step at slot 0 (prob 0.85), decoy FP at slot 1 (prob 0.60)
            slots[0, 0] = 1.0
            p[0, 0] = 0.85
            p[0, 1] = 0.60
            # Beats 1..8 (body): true step at slot 0 (prob 0.35)
            slots[1:9, 0] = 1.0
            p[1:9, 0] = 0.35
            # Held-out song test: put a decoy in song 0 body that would prefer thr=0.70 if leaked
            if idx == 0:
                p[1:9, 2] = 0.60
            charts.append(_make_synthetic_chart(song, meter=10, slots=slots))
            probs.append(p)

        bins = zero_training.fit_loso_group_thresholds(
            charts, probs, zero_training.group_section
        )
        # For song 0: train songs 1 & 2 teach intro thr ~= 0.65-0.70 (drops slot 1 FP)
        # and body thr ~= 0.30-0.35 (keeps body slot 0 TP at 0.35, AND keeps non-leaked
        # song 0 decoy FP at 0.60 because held-out song 0 wasn't used to pick body thr!).
        self.assertEqual(float(bins[0][0, 0]), 1.0)
        self.assertEqual(float(bins[0][0, 1]), 0.0)
        self.assertEqual(float(bins[0][1, 0]), 1.0)
        self.assertEqual(float(bins[0][1, 2]), 1.0)

    def test_shift_mert_frames_shifts_with_edge_padding(self) -> None:
        """Shift +k and -k move along flattened sub-beat axis and edge-pad cleanly."""
        raw = np.arange(2 * 4 * 1, dtype=np.float32).reshape(2, 4, 1)
        chart = ddcl_datasets.DdclChart(
            song_key="pack/s",
            difficulty="challenge",
            meter=8,
            beat_audio=raw,
            stream=np.zeros((2, 2), dtype=np.float32),
            slots=np.zeros((2, 48), dtype=np.float32),
            memlen=15,
        )

        pos = zero_training.shift_mert_frames(chart, 1)
        np.testing.assert_allclose(
            pos.beat_audio.reshape(-1),
            np.array([0, 0, 1, 2, 3, 4, 5, 6], dtype=np.float32),
        )

        neg = zero_training.shift_mert_frames(chart, -2)
        np.testing.assert_allclose(
            neg.beat_audio.reshape(-1),
            np.array([2, 3, 4, 5, 6, 7, 7, 7], dtype=np.float32),
        )

        zero = zero_training.shift_mert_frames(chart, 0)
        np.testing.assert_allclose(zero.beat_audio, raw)

    def test_zero_training_validation_and_error_paths(self) -> None:
        import pathlib
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            p = pathlib.Path(tmpdir) / "bad.pt"
            torch.save("not-a-dict", p)
            with (
                mock.patch.object(
                    zero_training.trainers,
                    "load_placement_model",
                    return_value=torch.nn.Linear(1, 1),
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                zero_training.soup_model([p, p])
            p_raw = pathlib.Path(tmpdir) / "raw_sd.pt"
            torch.save({"a": torch.zeros(1)}, p_raw)
            with (
                mock.patch.object(
                    zero_training.trainers,
                    "load_placement_model",
                    return_value=torch.nn.Linear(1, 1),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                zero_training.soup_model([p_raw, p_raw])
            # Valid 2-ckpt soup with "state_dict" wrapper
            m_lin = torch.nn.Linear(2, 2)
            p_ok = pathlib.Path(tmpdir) / "ok.pt"
            torch.save({"state_dict": m_lin.state_dict()}, p_ok)
            with mock.patch.object(
                zero_training.trainers,
                "load_placement_model",
                return_value=torch.nn.Linear(2, 2),
                autospec=True,
            ):
                souped = zero_training.soup_model([p_ok, p_ok], device="cpu")
                self.assertFalse(souped.training)
                souped_1 = zero_training.soup_model([p_ok], device="cpu")
                self.assertFalse(souped_1.training)

        self.assertEqual(
            zero_training.group_meter_bucket(
                _make_synthetic_chart(
                    "p/s", meter=8, slots=np.zeros((2, 48), dtype=np.float32)
                )
            ),
            "<=8",
        )
        self.assertEqual(
            len(
                zero_training.group_section_by_meter(
                    _make_synthetic_chart(
                        "p/s", meter=8, slots=np.zeros((2, 48), dtype=np.float32)
                    )
                )
            ),
            2,
        )
        # Missing group in held-out fold exercises `tuples is None: continue`
        c_a = _make_synthetic_chart(
            "p/a", meter=8, slots=np.zeros((2, 48), dtype=np.float32)
        )
        c_b = _make_synthetic_chart(
            "p/b", meter=12, slots=np.zeros((2, 48), dtype=np.float32)
        )
        out_loso = zero_training.fit_loso_group_thresholds(
            [c_a, c_b],
            [np.zeros((2, 48)), np.zeros((2, 48))],
            lambda ch: "g_a" if ch.song_key == "p/a" else "g_b",
        )
        self.assertEqual(len(out_loso), 2)
        # 2D beat_audio raises ValueError in shift_mert_frames
        c_2d = _make_synthetic_chart(
            "p/s", meter=8, slots=np.zeros((2, 48), dtype=np.float32)
        )
        c_2d.beat_audio = np.ones((2, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            zero_training.shift_mert_frames(c_2d, 1)

        with self.assertRaises(ValueError):
            zero_training.soup_model([])
        with self.assertRaises(ValueError):
            zero_training.ensemble_probs([])
        with self.assertRaises(ValueError):
            zero_training.ensemble_probs([[np.zeros((2, 48))]], mode="bad")
        with self.assertRaises(ValueError):
            zero_training.ensemble_probs(
                [[np.zeros((2, 48))], [np.zeros((2, 48)), np.zeros((2, 48))]]
            )

        self.assertEqual(zero_training.section_index(0).shape, (0,))
        c = _make_synthetic_chart(
            "p/s", meter=8, slots=np.zeros((4, 48), dtype=np.float32)
        )
        with self.assertRaises(ValueError):
            zero_training.fit_loso_group_thresholds([c], [], lambda x: "g")
        self.assertEqual(
            zero_training.fit_loso_group_thresholds([], [], lambda x: "g"), []
        )
        with self.assertRaises(ValueError):
            zero_training.fit_loso_group_thresholds(
                [c], [np.zeros((4, 48))], lambda x: ["a"]
            )
        with self.assertRaises(ValueError):
            zero_training.fit_loso_group_thresholds(
                [c], [np.zeros((2, 48))], lambda x: "g"
            )
        # Empty grid defaults to [0.5]
        res = zero_training.fit_loso_group_thresholds(
            [c], [np.zeros((4, 48))], lambda x: "g", grid=[]
        )
        self.assertEqual(len(res), 1)
