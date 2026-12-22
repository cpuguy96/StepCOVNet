from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.slot48 import features, slots


def _constant_bpm(bpm: float = 120.0) -> list[prep_models.BpmSegment]:
    return [prep_models.BpmSegment(start_beat=0.0, bpm=bpm)]


class DdclSlotsTest(unittest.TestCase):
    def test_beat_time_round_trip_120bpm(self):
        segments = _constant_bpm(120.0)
        for beat in (0.0, 0.5, 1.0, 8.0):
            time_sec = slots.beat_to_time_sec(beat, 0.0, segments)
            recovered = slots.time_to_beat(time_sec, 0.0, segments)
            self.assertAlmostEqual(recovered, beat, places=6)
        self.assertAlmostEqual(slots.beat_to_time_sec(1.0, 0.0, segments), 0.5)

    def test_offset_shifts_time(self):
        segments = _constant_bpm(60.0)
        self.assertAlmostEqual(slots.beat_to_time_sec(0.0, 0.25, segments), -0.25)
        self.assertAlmostEqual(slots.time_to_beat(-0.25, 0.25, segments), 0.0)

    def test_slot_index_and_matrix(self):
        self.assertEqual(slots.slot_index(0.0), 0)
        self.assertEqual(slots.slot_index(0.5), 24)
        self.assertEqual(slots.slot_index(1.0), 0)
        segments = _constant_bpm(120.0)
        # 120 BPM: beat 0 at t=0, beat 0.5 at t=0.25, beat 1 at t=0.5.
        matrix = slots.times_to_slot_matrix(
            np.array([0.0, 0.25, 0.5]),
            0.0,
            segments,
        )
        self.assertEqual(matrix.shape, (2, 48))
        self.assertEqual(float(matrix[0, 0]), 1.0)
        self.assertEqual(float(matrix[0, 24]), 1.0)
        self.assertEqual(float(matrix[1, 0]), 1.0)

    def test_slot_index_and_matrix_just_below_beat_boundary(self):
        # Beats in [k - 1e-9, k) snap beat_idx up to k; slot_index must also yield 0 (not 47).
        beat_near_4 = 4.0 - 5e-10
        self.assertEqual(slots.slot_index(beat_near_4), 0)
        # 130 BPM: beat 4 is at t = 4 * 60 / 130; nudge -2e-10 s so times_to_beats_array < 4.0
        segments = _constant_bpm(130.0)
        t_near_4 = 4.0 * 60.0 / 130.0 - 2e-10
        matrix = slots.times_to_slot_matrix(np.array([0.0, t_near_4]), 0.0, segments)
        self.assertEqual(matrix.shape, (5, 48))
        self.assertEqual(float(matrix[4, 0]), 1.0)
        self.assertEqual(float(matrix[4, 47]), 0.0)
        ev_matrix = slots.event_times_to_slot_matrix(
            np.array([t_near_4]), 0.0, segments, n_beats=5
        )
        self.assertEqual(float(ev_matrix[4, 0]), 1.0)
        self.assertEqual(float(ev_matrix[4, 47]), 0.0)

    def test_upsample_rhythm_bits_matches_ddcl_util(self):
        # label_to_vect_dict("1010", force_max_len=48) places 1s at 0,24.
        pattern = slots.upsample_rhythm_bits([1, 0, 1, 0], n_slots=48)
        self.assertEqual(int(pattern[0]), 1)
        self.assertEqual(int(pattern[12]), 0)
        self.assertEqual(int(pattern[24]), 1)
        self.assertEqual(int(pattern[36]), 0)
        empty = slots.upsample_rhythm_bits([], n_slots=48)
        self.assertEqual(int(empty.sum()), 0)

    def test_stream_features_meter_and_bpm(self):
        segments = [
            prep_models.BpmSegment(start_beat=0.0, bpm=120.0),
            prep_models.BpmSegment(start_beat=2.0, bpm=180.0),
        ]
        stream = slots.stream_features(4, meter=9, segments=segments)
        self.assertEqual(stream.shape, (4, 2))
        self.assertTrue(np.all(stream[:, 0] == 9.0))
        self.assertAlmostEqual(float(stream[0, 1]), 120.0)
        self.assertAlmostEqual(float(stream[2, 1]), 180.0)

    def test_occupied_center_times_stay_inside_20ms(self):
        segments = _constant_bpm(120.0)
        times = np.array([0.0, 0.25, 0.5])
        matrix = slots.times_to_slot_matrix(times, 0.0, segments)
        decoded = slots.occupied_center_times(matrix, 0.0, segments)
        self.assertEqual(decoded.shape, times.shape)
        self.assertTrue(np.all(np.abs(decoded - times) <= 0.02))
        empty = slots.occupied_center_times(
            np.zeros((2, 48), dtype=np.float32),
            0.0,
            segments,
        )
        self.assertEqual(empty.size, 0)

    def test_rejects_empty_times(self):
        with self.assertRaises(ValueError):
            slots.times_to_slot_matrix(np.array([]), 0.0, _constant_bpm())
        with self.assertRaises(ValueError):
            slots.beat_to_time_sec(0.0, 0.0, [])


class DdclFeaturesTest(unittest.TestCase):
    def test_resample_and_windows(self):
        spec = np.arange(20 * 4 * 3, dtype=np.float32).reshape(20, 4, 3)
        window = features.resample_beat_audio(
            spec, 0.0, 0.1, n_frames=8, frame_rate=100
        )
        self.assertEqual(window.shape, (8, 4, 3))
        np.testing.assert_array_equal(window[0], spec[0])
        beat_times = np.array([0.0, 0.05, 0.10], dtype=np.float64)
        stacked = features.beats_to_audio_tensor(spec, beat_times, n_frames=4)
        self.assertEqual(stacked.shape, (2, 4, 4, 3))
        scored = features.zscore_beats(stacked)
        self.assertEqual(scored.shape, stacked.shape)
        windows = features.causal_windows(stacked, memlen=1, reverse=False)
        self.assertEqual(windows.shape, (2, 2, 4, 4, 3))
        backward = features.causal_windows(stacked, memlen=1, reverse=True)
        self.assertEqual(backward.shape, windows.shape)
        for beat_idx in range(stacked.shape[0]):
            np.testing.assert_array_equal(
                features.window_at_beat(stacked, 1, beat_idx, reverse=False),
                windows[beat_idx],
            )
            np.testing.assert_array_equal(
                features.window_at_beat(stacked, 1, beat_idx, reverse=True),
                backward[beat_idx],
            )

    def test_resample_rejects_bad_rank(self):
        with self.assertRaises(ValueError):
            features.resample_beat_audio(np.zeros((10, 80)), 0.0, 0.1)

    def test_vectorized_beat_audio_and_activations_match_per_beat(self):
        rng = np.random.default_rng(7)
        spec = rng.standard_normal((120, 8, 3)).astype(np.float32)
        act = rng.random((60, 2), dtype=np.float32)
        beat_times = np.array([-0.1, 0.0, 0.37, 0.37, 0.91, 1.5], dtype=np.float64)

        got_audio = features.beats_to_audio_tensor(spec, beat_times, n_frames=12)
        exp_audio = np.stack(
            [
                features.resample_beat_audio(
                    spec, float(beat_times[i]), float(beat_times[i + 1]), n_frames=12
                )
                for i in range(beat_times.size - 1)
            ],
            axis=0,
        ).astype(np.float32)
        np.testing.assert_array_equal(got_audio, exp_audio)

        got_act = features.beats_to_beat_activations_tensor(
            act, beat_times, n_frames=12
        )
        exp_act = np.stack(
            [
                features.resample_beat_activations(
                    act, float(beat_times[i]), float(beat_times[i + 1]), n_frames=12
                )
                for i in range(beat_times.size - 1)
            ],
            axis=0,
        ).astype(np.float32)
        np.testing.assert_allclose(got_act, exp_act, rtol=1e-6, atol=1e-6)


class DdclSlotsCanonicalAndEdgeTest(unittest.TestCase):
    def _canonical_ladder(self) -> list[prep_models.TimingSegment]:
        return [
            prep_models.TimingSegment(start_beat=0.0, start_time_sec=0.0, bpm=120.0),
            prep_models.TimingSegment(start_beat=2.0, start_time_sec=1.0, bpm=240.0),
        ]

    def test_canonical_timing_ladder_round_trip_and_arrays(self) -> None:
        segs = self._canonical_ladder()
        self.assertAlmostEqual(slots.beat_to_time_sec(3.0, 0.0, segs), 1.25)
        self.assertAlmostEqual(slots.time_to_beat(1.25, 0.0, segs), 3.0)
        self.assertEqual(slots.times_to_beats_array(np.array([]), 0.0, segs).size, 0)
        self.assertEqual(
            slots.times_to_beats_array(np.array([]), 0.0, _constant_bpm()).size, 0
        )
        np.testing.assert_allclose(
            slots.times_to_beats_array(np.array([0.0, 1.0, 1.25]), 0.0, segs),
            [0.0, 2.0, 3.0],
        )
        matrix = slots.times_to_slot_matrix(np.array([0.0, 1.25]), 0.0, segs)
        decoded = slots.occupied_center_times(matrix, 0.0, segs)
        self.assertEqual(decoded.shape, (2,))
        bt = slots.beat_times_sec(3, 0.0, segs)
        np.testing.assert_allclose(bt, [0.0, 0.5, 1.0, 1.25])

    def test_legacy_and_canonical_validation_errors(self) -> None:
        bad_mixed = [
            prep_models.TimingSegment(start_beat=0.0, start_time_sec=0.0, bpm=120.0),
            prep_models.BpmSegment(start_beat=1.0, bpm=150.0),
        ]
        with self.assertRaises(TypeError):
            slots.beat_to_time_sec(1.0, 0.0, bad_mixed)
        with self.assertRaises(ValueError):
            slots.beat_to_time_sec(
                1.0,
                0.0,
                [prep_models.TimingSegment(0.0, 0.0, 0.0)],
            )
        with self.assertRaises(ValueError):
            slots.beat_to_time_sec(1.0, 0.0, [prep_models.BpmSegment(0.0, 0.0)])
        with self.assertRaises(ValueError):
            slots.beat_to_time_sec(
                4.0,
                0.0,
                [
                    prep_models.BpmSegment(0.0, 120.0),
                    prep_models.BpmSegment(1.0, 0.0),
                ],
            )
        self.assertAlmostEqual(
            slots.beat_to_time_sec(
                3.0,
                0.0,
                [
                    prep_models.BpmSegment(0.0, 120.0),
                    prep_models.BpmSegment(1.0, 240.0),
                    prep_models.BpmSegment(2.0, 120.0),
                ],
            ),
            1.25,
        )
        with self.assertRaises(ValueError):
            slots.time_to_beat(1.0, 0.0, [])
        with self.assertRaises(ValueError):
            slots.time_to_beat(1.0, 0.0, [prep_models.BpmSegment(0.0, 0.0)])
        with self.assertRaises(ValueError):
            slots.time_to_beat(
                1.0,
                0.0,
                [
                    prep_models.BpmSegment(0.0, 120.0),
                    prep_models.BpmSegment(1.0, 0.0),
                ],
            )
        self.assertAlmostEqual(
            slots.time_to_beat(
                1.25,
                0.0,
                [
                    prep_models.BpmSegment(0.0, 120.0),
                    prep_models.BpmSegment(1.0, 240.0),
                    prep_models.BpmSegment(2.0, 120.0),
                ],
            ),
            3.0,
        )
        with self.assertRaises(ValueError):
            slots.times_to_beats_array(np.array([0.0]), 0.0, [])
        with self.assertRaises(ValueError):
            slots.bpm_at_beat(0.0, [])
        with self.assertRaises(ValueError):
            slots.upsample_rhythm_bits([1, 0], n_slots=0)
        # len(bits) > n_slots exercises stride < 1 clamping.
        dense = slots.upsample_rhythm_bits([1, 0, 1, 1, 0, 1], n_slots=4)
        self.assertEqual(dense.shape, (4,))
        with self.assertRaises(ValueError):
            slots.slot_index(0.5, n_slots=0)
        self.assertGreaterEqual(slots.slot_index(-0.25), 0)
        # Canonical negative start_beat exercises negative beat_idx skip.
        neg_canon = [
            prep_models.TimingSegment(start_beat=-2.0, start_time_sec=0.0, bpm=120.0),
            prep_models.TimingSegment(start_beat=0.0, start_time_sec=1.0, bpm=120.0),
        ]
        m_neg = slots.times_to_slot_matrix(np.array([0.0, 1.5]), 0.0, neg_canon)
        self.assertEqual(m_neg.shape, (2, 48))
        ev_oob = slots.event_times_to_slot_matrix(
            np.array([99.0]), 0.0, _constant_bpm(), n_beats=2
        )
        self.assertEqual(float(ev_oob.sum()), 0.0)
        with self.assertRaises(ValueError):
            slots.occupied_center_times(np.zeros((2,)), 0.0, _constant_bpm())
        with self.assertRaises(ValueError):
            slots.beat_times_sec(0, 0.0, _constant_bpm())
        bt_legacy = slots.beat_times_sec(2, 0.0, _constant_bpm())
        np.testing.assert_allclose(bt_legacy, [0.0, 0.5, 1.0])
        with self.assertRaises(ValueError):
            slots.stream_features(0, 5, _constant_bpm())
        # Legacy beat_to_time_sec & time_to_beat across a BPM change.
        segs_leg = [
            prep_models.BpmSegment(start_beat=0.0, bpm=120.0),
            prep_models.BpmSegment(start_beat=2.0, bpm=240.0),
        ]
        self.assertAlmostEqual(slots.beat_to_time_sec(3.0, 0.0, segs_leg), 1.25)
        self.assertAlmostEqual(slots.time_to_beat(1.25, 0.0, segs_leg), 3.0)
        # Legacy exact beat time beyond last BPM segment returns cursor.
        self.assertAlmostEqual(slots.time_to_beat(0.0, 0.0, segs_leg), 0.0)


if __name__ == "__main__":
    unittest.main()
