from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.stage1.trainers import teacher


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

    def test_load_teacher_probs_bundle_errors_and_3d_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(FileNotFoundError):
                teacher.load_teacher_probs_bundle(root / "missing.npz")

            # Missing onset_probs / probs key (44).
            no_probs = root / "no_probs.npz"
            np.savez(no_probs, n_beats=np.array([2], dtype=np.int64))
            with self.assertRaisesRegex(ValueError, "onset_probs"):
                teacher.load_teacher_probs_bundle(no_probs)

            # Missing required metadata key (49).
            no_meta = root / "no_meta.npz"
            np.savez(
                no_meta,
                probs=np.zeros((2, 48), dtype=np.float16),
                n_beats=np.array([2], dtype=np.int64),
            )
            with self.assertRaisesRegex(ValueError, "missing required key"):
                teacher.load_teacher_probs_bundle(no_meta)

            # Invalid ndim (84).
            bad_dim = root / "bad_dim.npz"
            np.savez(
                bad_dim,
                probs=np.zeros((2,), dtype=np.float16),
                song_keys=np.array(["s"]),
                difficulties=np.array(["Hard"]),
                meters=np.array([8], dtype=np.int64),
                n_beats=np.array([2], dtype=np.int64),
            )
            with self.assertRaisesRegex(ValueError, "2D or 3D"):
                teacher.load_teacher_probs_bundle(bad_dim)

            # 3D padded schema (74-82).
            p3d = root / "t3d.npz"
            np.savez(
                p3d,
                probs=np.ones((2, 4, 48), dtype=np.float16),
                song_keys=np.array(["s1", "s2"]),
                difficulties=np.array(["Hard", "Easy"]),
                meters=np.array([8, 3], dtype=np.int64),
                n_beats=np.array([2, 3], dtype=np.int64),
            )
            b3d = teacher.load_teacher_probs_bundle(p3d)
            self.assertEqual(b3d[("s1", "hard", 8)].shape, (2, 48))
            self.assertEqual(b3d[("s2", "easy", 3)].shape, (3, 48))
