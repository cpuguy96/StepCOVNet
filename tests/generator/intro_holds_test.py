from __future__ import annotations

import unittest

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import intro_holds
from stepcovnet.selection import hold_state


def _make_grid(
    n_beats: int = 32, bpm: float = 80.0, offset: float = 0.04
) -> beat_tracking.BeatGrid:
    ibi = 60.0 / bpm
    beats = np.array([offset + i * ibi for i in range(n_beats)], dtype=np.float64)
    return beat_tracking.BeatGrid(
        beat_times=beats,
        downbeat_times=beats[::4],
        bpm=bpm,
        tracker="oracle",
    )


def _rows_to_codes(
    rows: list[tuple[str, str]], grid: beat_tracking.BeatGrid
) -> tuple[np.ndarray, np.ndarray]:
    char_to_digit = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 2}
    times = np.array([float(t) for t, _ in rows], dtype=np.float64)
    beats = grid.times_to_beats(times)
    codes = []
    for _, r in rows:
        d = [char_to_digit[c] for c in r]
        codes.append(d[0] * 64 + d[1] * 16 + d[2] * 4 + d[3])
    return np.asarray(codes, dtype=np.int64), np.diff(beats, prepend=beats[0])


class IntroHoldsTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in intro_holds.__all__))
        for sym in intro_holds.__all__:
            self.assertTrue(hasattr(intro_holds, sym), sym)

    def test_noop_when_intro_too_short(self) -> None:
        grid = _make_grid()
        body = [("3.040000", "0100"), ("3.790000", "0010")]  # beat 4 < 8
        t_rms = np.linspace(0.0, 20.0, 200)
        rms = np.ones_like(t_rms) * 0.4
        out = intro_holds.prepend_intro_holds_to_rows(
            body, beat_grid=grid, difficulty="Challenge", rms_env=(rms, t_rms, 0.4)
        )
        self.assertEqual(out, body)

    def test_noop_when_intro_is_genuinely_silent(self) -> None:
        grid = _make_grid()
        t_rms = np.linspace(0.0, 24.0, 240)
        rms = np.where(t_rms < 11.8, 0.01, 0.40)  # -32 dB intro vs 0.40 ref
        body = [("12.040000", "0100"), ("12.790000", "0010")]  # beat 16 drop
        out = intro_holds.prepend_intro_holds_to_rows(
            body, beat_grid=grid, difficulty="Challenge", rms_env=(rms, t_rms, 0.40)
        )
        self.assertEqual(out, body)

    def test_audible_chord_intro_adds_valid_holds_without_altering_body(self) -> None:
        grid = _make_grid()
        t_rms = np.linspace(0.0, 24.0, 480)
        # Audible synth chords decaying every 4 beats (beats 0, 4, 8, 12 at 0.75s/beat)
        rms = np.full_like(t_rms, 0.03)
        for beat in (0.0, 4.0, 8.0, 12.0):
            t0 = 0.04 + beat * 0.75
            rms = np.where((t_rms >= t0) & (t_rms <= t0 + 1.4), 0.25, rms)
        rms = np.where(t_rms >= 12.0, 0.40, rms)

        body = [("12.040000", "0100"), ("12.415000", "0001"), ("12.790000", "1000")]
        counts = {}
        for diff in ("Beginner", "Easy", "Medium", "Hard", "Challenge"):
            out = intro_holds.prepend_intro_holds_to_rows(
                body, beat_grid=grid, difficulty=diff, rms_env=(rms, t_rms, 0.40)
            )
            # Body rows strictly preserved bit-for-bit at the tail
            self.assertEqual(out[-len(body) :], body)
            added = out[: -len(body)]
            self.assertTrue(len(added) > 0)
            self.assertEqual(len(added) % 2, 0)
            # All intro releases occur strictly before the drop (12.04s)
            self.assertTrue(all(float(t) < 12.04 for t, _ in added))
            # Zero hold-state grammar violations
            codes, db = _rows_to_codes(out, grid)
            erg = hold_state.compute_sequence_ergonomics(codes, db)
            self.assertEqual(int(round(float(erg["n_violations"]))), 0)
            # Last intro hold release panel does not equal body[0] panel (col 1 = 'D')
            last_hold_start_row = added[-2][1]
            self.assertNotEqual(last_hold_start_row, "0200")
            counts[diff] = len(added) // 2

        self.assertEqual(counts["Beginner"], 2)
        self.assertEqual(counts["Challenge"], 4)
        self.assertLessEqual(counts["Beginner"], counts["Easy"])
        self.assertLessEqual(counts["Easy"], counts["Challenge"])


if __name__ == "__main__":
    unittest.main()
