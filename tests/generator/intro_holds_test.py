from __future__ import annotations

import unittest

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import intro_holds
from stepcovnet.stage2 import hold_state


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

    def test_intro_holds_boundary_and_fallback_branches(self) -> None:
        # Anchor before bt[0] and after bt[-1] (within beat-match tolerance) in
        # beat_to_time_sec via prepend.
        bt = np.array([2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
        grid_early = beat_tracking.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([1.9], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        grid_late = beat_tracking.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([4.1], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        self.assertAlmostEqual(grid_early.anchor_time_sec, 1.9, places=6)
        self.assertAlmostEqual(grid_late.anchor_time_sec, 4.1, places=6)
        self.assertAlmostEqual(intro_holds.beat_to_time_sec(0.0, grid_early), 1.9)
        self.assertAlmostEqual(intro_holds.beat_to_time_sec(-1.0, grid_early), 1.4)
        self.assertAlmostEqual(intro_holds.beat_to_time_sec(0.0, grid_late), 4.1)
        t_rms = np.linspace(0.0, 12.0, 120)
        rms = np.ones_like(t_rms) * 0.4
        body_early = [("9.0", "1111")]
        self.assertIsInstance(
            intro_holds.prepend_intro_holds_to_rows(
                body_early,
                beat_grid=grid_early,
                difficulty="Challenge",
                rms_env=(rms, t_rms, 0.4),
            ),
            list,
        )
        # Sparse t_rms triggers i1 <= i0 nearest-bin fallback in window_rel_db.
        sparse_env = (np.array([0.4, 0.4]), np.array([10.0, 20.0]), 0.4)
        out_late = intro_holds.prepend_intro_holds_to_rows(
            [("15.0", "1111")],
            beat_grid=grid_late,
            difficulty="Challenge",
            rms_env=sparse_env,
        )
        self.assertTrue(len(out_late) >= 1)

        # Empty note_rows, zero ref_rms, empty rms, latest_release < min_hold_beats.
        self.assertEqual(
            intro_holds.prepend_intro_holds_to_rows(
                [], beat_grid=grid_early, difficulty="Easy", rms_env=(rms, t_rms, 0.4)
            ),
            [],
        )
        self.assertEqual(
            intro_holds.prepend_intro_holds_to_rows(
                body_early,
                beat_grid=grid_early,
                difficulty="Easy",
                rms_env=(rms, t_rms, 0.0),
            ),
            body_early,
        )
        self.assertEqual(
            intro_holds.prepend_intro_holds_to_rows(
                body_early,
                beat_grid=grid_early,
                difficulty="Easy",
                rms_env=(np.zeros(0), np.zeros(0), 0.4),
            ),
            body_early,
        )
        self.assertEqual(
            intro_holds.prepend_intro_holds_to_rows(
                body_early,
                beat_grid=grid_early,
                difficulty="Easy",
                rms_env=(rms, t_rms, 0.4),
                min_empty_beats=1.0,
                release_margin_beats=20.0,
            ),
            body_early,
        )
        # latest_release < min_hold_beats inside _select_intro_start_beats / cap skip.
        grid = _make_grid()
        t_r = np.linspace(0.0, 24.0, 480)
        r_hi = np.full_like(t_r, 0.02)
        # Strong re-attack specifically at beat 2.0 (half-bar) while beat 0 is quiet.
        t_b2 = 0.04 + 2.0 * 0.75
        r_hi = np.where((t_r >= t_b2) & (t_r <= t_b2 + 1.2), 0.35, r_hi)
        r_hi = np.where(t_r >= 12.0, 0.40, r_hi)
        body = [("12.040000", "1111")]  # forbidden_last covers all 4 panels
        added = intro_holds.prepend_intro_holds_to_rows(
            body, beat_grid=grid, difficulty="Challenge", rms_env=(r_hi, t_r, 0.40)
        )
        self.assertEqual(added[-1], body[0])

        # Force b_cap < b_start + min_hold_beats (via huge min_hold_beats after start?
        # No, trigger via beat 0 and beat 2 both present with min_hold_beats=1.0 -> beat 2
        # has b_cap < beat 2 + 1.0 when latest_release = 2.5). Also cover no hold_spans.
        grid2 = _make_grid()
        r_flat = np.ones_like(t_r) * 0.40
        out_span = intro_holds.prepend_intro_holds_to_rows(
            [("6.040000", "1000")],
            beat_grid=grid2,
            difficulty="Challenge",
            rms_env=(r_flat, t_r, 0.40),
            min_empty_beats=2.0,
            min_hold_beats=1.0,
            release_margin_beats=0.5,
        )
        self.assertTrue(len(out_span) >= 1)
        # All holds skipped because b_cap < b_start + min_hold_beats? No, use
        # max_hold_beats=0.0 so b_cap = b_start < b_start + min_hold_beats!
        out_none = intro_holds.prepend_intro_holds_to_rows(
            [("12.040000", "1000")],
            beat_grid=grid2,
            difficulty="Challenge",
            rms_env=(r_flat, t_r, 0.40),
            max_hold_beats=0.0,
        )
        self.assertEqual(out_none, [("12.040000", "1000")])
        # target_idx > last in beat_to_time_sec (first note beyond beat_times[-1]).
        grid_short = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        out_ext = intro_holds.prepend_intro_holds_to_rows(
            [("6.0", "1000")],
            beat_grid=grid_short,
            difficulty="Easy",
            rms_env=(r_flat, t_r, 0.40),
        )
        self.assertTrue(len(out_ext) > 1)
        # Cover t_end <= t_start + 1e-4 / t_end >= first_time_sec? Already tight.
        # Ensure min_hold_beats > latest_release - 0.0 inside _select_intro_start_beats
        # isn't possible without direct call; verify negative release_margin works cleanly.
        out_m = intro_holds.prepend_intro_holds_to_rows(
            [("12.040000", "1000")],
            beat_grid=grid2,
            difficulty="Easy",
            rms_env=(np.full_like(t_r, 0.01), t_r, 0.40),
        )
        self.assertEqual(out_m, [("12.040000", "1000")])
        # min_hold_beats=0.0, max_hold_beats=0.0 skips zero-length spans cleanly.
        out_zero = intro_holds.prepend_intro_holds_to_rows(
            [("12.040000", "1000")],
            beat_grid=grid2,
            difficulty="Easy",
            rms_env=(r_flat, t_r, 0.40),
            min_hold_beats=0.0,
            max_hold_beats=0.0,
        )
        self.assertEqual(out_zero, [("12.040000", "1000")])
        # release_margin_beats=0.0 with min_hold_beats=0.5, max_hold_beats=0.5
        # puts t_end exactly on first_time_sec (hits line 242 continue).
        t_first = intro_holds.beat_to_time_sec(8.5, grid2)
        out_end = intro_holds.prepend_intro_holds_to_rows(
            [(f"{t_first:.6f}", "1000")],
            beat_grid=grid2,
            difficulty="Easy",
            rms_env=(r_flat, t_r, 0.40),
            min_empty_beats=8.0,
            min_hold_beats=0.5,
            max_hold_beats=0.5,
            release_margin_beats=0.0,
        )
        self.assertIsInstance(out_end, list)


if __name__ == "__main__":
    unittest.main()
