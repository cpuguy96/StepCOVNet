from __future__ import annotations

import unittest

from stepcovnet.selection import playability


def _code(left: int = 0, down: int = 0, up: int = 0, right: int = 0) -> int:
    return left * 64 + down * 16 + up * 4 + right


class PlayabilityTest(unittest.TestCase):
    def test_clean_alternation_crossover_and_candle(self) -> None:
        # L -> D -> R -> U -> L:
        # - L(0), D(1), R(3) is a candle (0, 1, 3) and lands L on R (crossover).
        # - R(3), U(2), L(0) is a second candle (3, 2, 0) recovering cleanly.
        codes = [
            _code(left=1),
            _code(down=1),
            _code(right=1),
            _code(up=1),
            _code(left=1),
        ]
        beats = [0.0, 0.25, 0.5, 0.75, 1.0]
        res = playability.analyze_choreography(codes, beats=beats)
        self.assertEqual(res["n_steps"], 5)
        self.assertEqual(res["n_doublesteps"], 0)
        self.assertEqual(res["doublestep_rate"], 0.0)
        self.assertEqual(res["n_candles"], 2)
        self.assertAlmostEqual(float(res["candle_rate"]), 2.0 / 3.0)
        self.assertEqual(res["n_crossovers"], 2)  # step 2 (L on R) + step 3 (R on U)
        self.assertAlmostEqual(float(res["crossover_rate"]), 2.0 / 5.0)
        self.assertEqual(res["n_footswitches"], 0)
        self.assertEqual(res["n_jacks"], 0)

    def test_hold_forced_doublestep_and_hand(self) -> None:
        # Step 0: Hold Left(0) -> L pinned
        # Step 1: Tap Down(1) -> R steps
        # Step 2: Tap Up(2) -> R must doublestep because L is holding Left(0)
        # Step 3: Jump Down+Up while still holding Left(0) -> Jump + Hand!
        # Step 4: Release Left(0)
        codes = [
            _code(left=2),
            _code(down=1),
            _code(up=1),
            _code(down=1, up=1),
            _code(left=3),
        ]
        beats = [0.0, 0.5, 1.0, 1.5, 2.0]
        times = [0.0, 0.25, 0.5, 0.75, 1.0]
        res = playability.analyze_choreography(codes, beats=beats, times=times)
        self.assertEqual(res["n_doublesteps"], 1)
        self.assertAlmostEqual(float(res["doublestep_rate"]), 0.5)
        self.assertEqual(res["n_jumps"], 1)
        self.assertEqual(res["n_hands"], 1)
        self.assertAlmostEqual(float(res["jump_rate"]), 1.0 / 5.0)
        self.assertAlmostEqual(float(res["hand_rate"]), 1.0 / 5.0)

    def test_footswitch_vs_jack_timing_and_panel_rules(self) -> None:
        # Center panel Down->Down at 0.5 beats = footswitch (L -> R -> L -> R).
        footswitch_codes = [
            _code(left=1),
            _code(down=1),
            _code(down=1),
            _code(right=1),
        ]
        fs_res = playability.analyze_choreography(
            footswitch_codes, beats=[0.0, 0.5, 1.0, 1.5]
        )
        self.assertEqual(fs_res["n_footswitches"], 1)
        self.assertEqual(fs_res["n_jacks"], 0)
        self.assertEqual(fs_res["n_doublesteps"], 0)

        # Outer panel Left->Left and fast center 16th repeat -> jacks.
        jack_codes = [
            _code(left=1),
            _code(left=1),
            _code(down=1),
            _code(down=1),
        ]
        jack_res = playability.analyze_choreography(
            jack_codes, beats=[0.0, 0.5, 1.0, 1.25]
        )
        self.assertEqual(jack_res["n_jacks"], 2)
        self.assertEqual(jack_res["n_footswitches"], 0)

        # Times-only fast repeat on center panel also registers as jack.
        times_jack = playability.analyze_choreography(
            [_code(down=1), _code(down=1)], times=[0.0, 0.10]
        )
        self.assertEqual(times_jack["n_jacks"], 1)

        # No timing provided -> center repeat defaults to footswitch.
        untimed_fs = playability.analyze_choreography([_code(up=1), _code(up=1)])
        self.assertEqual(untimed_fs["n_footswitches"], 1)

    def test_hold_duration_distribution_and_edge_cases(self) -> None:
        codes = [
            _code(left=2),  # start hold 1 at beat 0.0 / t=0.0
            _code(right=1),
            _code(left=3, down=2),  # end hold 1 at beat 1.0 / t=0.5; start hold 2
            _code(down=3),  # end hold 2 at beat 3.5 / t=1.75
            _code(up=2),  # unterminated hold
            _code(right=3),  # unmatched release
        ]
        beats = [0.0, 0.5, 1.0, 3.5, 4.0, 4.5]
        times = [0.0, 0.25, 0.5, 1.75, 2.0, 2.25]
        dist = playability.compute_hold_duration_distribution(
            codes, beats=beats, times=times
        )
        self.assertEqual(dist["n_completed_holds"], 2)
        self.assertEqual(dist["n_unterminated_holds"], 1)
        self.assertEqual(dist["n_unmatched_releases"], 1)
        self.assertEqual(dist["steps"]["min"], 1.0)
        self.assertEqual(dist["steps"]["max"], 2.0)
        self.assertAlmostEqual(dist["beats"]["mean"], 1.75)
        self.assertEqual(dist["beats"]["buckets"]["0.5-1.0"], 1)
        self.assertEqual(dist["beats"]["buckets"]["2.0-4.0"], 1)
        self.assertAlmostEqual(dist["seconds"]["min"], 0.5)
        self.assertAlmostEqual(dist["seconds"]["max"], 1.25)

    def test_confusion_counts_and_combined_analyze_playability(self) -> None:
        gt = [
            _code(left=2),  # hold_start, single
            _code(down=1),  # tap, single
            _code(left=1, right=1),  # tap, jump
            _code(left=3),  # other (release), other
        ]
        pred = [
            _code(left=1),  # hold_start -> tap confusion; single -> single
            _code(down=2),  # tap -> hold_start confusion; single -> single
            _code(left=1),  # jump -> single confusion; tap -> tap
            _code(left=1, right=1),  # other -> jump confusion; other -> tap
        ]
        report = playability.analyze_playability(
            pred, gt, beats=[0.0, 0.5, 1.0, 1.5], times=[0.0, 0.25, 0.5, 0.75]
        )
        conf = report["confusion"]
        self.assertEqual(conf["n_steps"], 4)
        self.assertEqual(conf["exact_match"], 0)
        hs = conf["hold_start_vs_tap"]
        self.assertEqual(hs["gt_hold_start_pred_tap"], 1)
        self.assertEqual(hs["gt_tap_pred_hold_start"], 1)
        self.assertEqual(hs["gt_tap_pred_tap"], 1)
        self.assertEqual(hs["gt_other_pred_tap"], 1)

        js = conf["jump_vs_single"]
        self.assertEqual(js["gt_single_pred_single"], 2)
        self.assertEqual(js["gt_jump_pred_single"], 1)
        self.assertEqual(js["gt_other_pred_jump"], 1)

    def test_empty_and_validation_errors(self) -> None:
        empty = playability.analyze_choreography([])
        self.assertEqual(empty["n_steps"], 0)
        self.assertEqual(empty["doublestep_rate"], 0.0)
        empty_holds = playability.compute_hold_duration_distribution([])
        self.assertEqual(empty_holds["steps"]["count"], 0)

        with self.assertRaises(ValueError):
            playability.analyze_choreography([256])
        with self.assertRaises(ValueError):
            playability.analyze_choreography([1, 2], beats=[0.0])
        with self.assertRaises(ValueError):
            playability.compute_note_confusion([1], [1, 2])


if __name__ == "__main__":
    unittest.main()
