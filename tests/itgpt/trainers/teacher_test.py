"""Public-API tests for stepcovnet.itgpt.trainers.teacher."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.itgpt.trainers import teacher


class TeacherTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in teacher.__all__))
        for sym in teacher.__all__:
            self.assertTrue(hasattr(teacher, sym), sym)

    def test_load_teacher_probs_bundle_and_align(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = pathlib.Path(tmp) / "teacher.npz"
            probs = np.ones((5, 48), dtype=np.float16) * 0.25
            np.savez(
                npz_path,
                onset_probs=probs,
                song_keys=np.array(["pack/song_a", "pack/song_b"]),
                difficulties=np.array(["Challenge", "Hard"]),
                meters=np.array([10, 8], dtype=np.int64),
                n_beats=np.array([2, 3], dtype=np.int64),
            )
            bundle = teacher.load_teacher_probs_bundle(npz_path)
            self.assertEqual(bundle[("pack/song_a", "challenge", 10)].shape, (2, 48))

            class _FakeChart:
                def __init__(self, sk: str, d: str, m: int) -> None:
                    self.song_key = sk
                    self.difficulty = d
                    self.meter = m

            aligned, matched = teacher.align_teacher_probs_to_charts(
                [
                    _FakeChart("pack/song_a", "challenge", 10),  # type: ignore[list-item]
                    _FakeChart("pack/missing", "easy", 2),  # type: ignore[list-item]
                ],
                bundle,
            )
            self.assertEqual(matched, 1)
            self.assertIsNotNone(aligned[0])
            self.assertIsNone(aligned[1])
