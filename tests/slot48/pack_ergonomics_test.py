from __future__ import annotations

import pytest

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models
from stepcovnet.slot48 import pack_ergonomics


def _make_pack(
    charts: list[models.ParsedChart],
    *,
    bpm: float = 120.0,
    bundle: str = "test_pack",
    song_id: str = "test_song",
    valid_timing: bool = True,
) -> models.ParsedSongPack:
    timing = [models.TimingSegment(0.0, 0.0, bpm)] if valid_timing else []
    bpm_segs = [models.BpmSegment(0.0, bpm)] if valid_timing else []
    return models.ParsedSongPack(
        schema_version=prep_constants.SCHEMA_VERSION,
        normalized_bundle=bundle,
        normalized_id=song_id,
        source_pack_relpath=f"{bundle}/{song_id}",
        source_simfile=f"{song_id}.sm",
        metadata=models.SimfileMetadata(
            title=song_id,
            artist="Artist",
            subtitle="",
            music_filename=f"{song_id}.wav",
            offset_sec=0.0,
            initial_bpm=bpm,
            bpm_segments=bpm_segs,
            selectable=True,
            timing_segments=timing,
        ),
        charts=charts,
        default_chart_index=0,
        available_charts=[],
        audio_filename=f"{song_id}.wav",
        audio_source="music_tag",
        audio_resolved_relpath=f"{song_id}.wav",
        warnings=[],
    )


def _make_chart(
    difficulty: str,
    meter: int,
    times: list[float],
    rows: list[str],
    *,
    credit: str = "Charter A",
    num_steps_override: int | None = None,
) -> models.ParsedChart:
    return models.ParsedChart(
        summary=models.ChartSummary(
            stepstype="dance-single",
            difficulty=difficulty,
            difficulty_kind="standard",
            meter=meter,
            chart_name="",
            credit=credit,
            num_steps=len(times) if num_steps_override is None else num_steps_override,
        ),
        times_sec=times,
        arrow_rows=rows,
        column_codes=[int(r, 4) for r in rows],
    )


@pytest.mark.parametrize(
    ("bpm", "expected"),
    [
        (88.0, "lt_105"),
        (104.9, "lt_105"),
        (105.0, "105_145"),
        (140.0, "105_145"),
        (145.0, "145_185"),
        (184.9, "145_185"),
        (185.0, "ge_185"),
        (220.0, "ge_185"),
    ],
)
def test_classify_bpm_bucket(bpm: float, expected: str) -> None:
    assert pack_ergonomics.classify_bpm_bucket(bpm) == expected


def test_classify_non_finite_raises() -> None:
    with pytest.raises(ValueError, match="bpm"):
        pack_ergonomics.classify_bpm_bucket(float("nan"))
    with pytest.raises(ValueError, match="hold_start_rate"):
        pack_ergonomics.classify_hold_style(float("inf"))


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (0.0, "low_lt6"),
        (0.059, "low_lt6"),
        (0.06, "med_6_15"),
        (0.149, "med_6_15"),
        (0.15, "high_ge15"),
        (0.35, "high_ge15"),
    ],
)
def test_classify_hold_style(rate: float, expected: str) -> None:
    assert pack_ergonomics.classify_hold_style(rate) == expected


def test_normalize_charter_key() -> None:
    assert pack_ergonomics.normalize_charter_key("Ben Speirs!") == "ben_speirs"
    assert pack_ergonomics.normalize_charter_key("みく_P!") == "みく_p"
    assert pack_ergonomics.normalize_charter_key("   ") == "unknown"
    assert pack_ergonomics.normalize_charter_key("!!!") == "unknown"


def test_analyze_chart_ergonomics_empty_tail_only_and_no_timing() -> None:
    empty_ch = _make_chart("hard", 8, [], [])
    pack = _make_pack([empty_ch], valid_timing=False)
    ergo = pack_ergonomics.analyze_chart_ergonomics(empty_ch, pack.metadata)
    assert ergo.num_steps == 0
    assert ergo.num_press_rows == 0
    assert ergo.first_note_beat is None

    # Release-only chart ("3000" only) has num_press_rows == 0
    tail_only_ch = _make_chart("hard", 8, [0.5, 1.0], ["3000", "0300"])
    ergo_tail = pack_ergonomics.analyze_chart_ergonomics(tail_only_ch, pack.metadata)
    assert ergo_tail.num_steps == 2
    assert ergo_tail.num_press_rows == 0
    assert ergo_tail.hand_press_rate == 0.0

    # Hold tails ("3000") must NOT dilute press-row denominators!
    ch = _make_chart(
        "hard",
        9,
        [0.5, 0.75, 1.0, 1.25],
        ["2000", "3000", "1001", "3000"],
    )
    pack_bad_t = _make_pack([ch], bpm=0.0, valid_timing=False)
    ergo2 = pack_ergonomics.analyze_chart_ergonomics(ch, pack_bad_t.metadata)
    assert ergo2.num_steps == 4
    assert ergo2.num_press_rows == 2
    assert ergo2.first_note_beat is None
    assert ergo2.hold_start_rate == pytest.approx(0.5)
    assert ergo2.jump_rate == pytest.approx(0.5)


def test_analyze_chart_ergonomics_overlapping_jacks_and_24th_vs_32nd_separation() -> (
    None
):
    # At 60 BPM (1.0s/beat):
    # - 1.00, 1.025, 1.050: beat fracs 0.00, 0.025, 0.050 (neither triplet nor 32nd),
    #   with single->jump overlap (1000->1100) and jumpjack (1100->1100) at 25ms (<100ms).
    # - 2.00 + 1/12: exact 24th triplet.
    # - 3.00 + 0.140: late 32nd (0.015 from 0.125 vs 0.027 from 1/6).
    times = [
        1.00,
        1.025,
        1.050,
        2.00 + (1.0 / 12.0),
        3.00 + 0.140,
    ]
    rows = ["1000", "1100", "1100", "0010", "0001"]
    ch = _make_chart("challenge", 12, times, rows)
    pack = _make_pack([ch], bpm=60.0)
    ergo = pack_ergonomics.analyze_chart_ergonomics(ch, pack.metadata)
    assert ergo.num_press_rows == 5
    assert ergo.fast_jack_100ms_rate == pytest.approx(2.0 / 5.0)
    assert ergo.triplet_step_rate == pytest.approx(1.0 / 5.0)
    assert ergo.subdiv32_step_rate == pytest.approx(1.0 / 5.0)


def test_evaluate_pad_legality_clean_5diff_subset_and_custom_ignored() -> None:
    # 120 BPM => 0.5s/beat. Build 24 press rows starting at beat 2 (immediate intro)
    # including 24th/12th triplets and odd 32nds.
    times_chal = [1.0 + 0.5 * k for k in range(16)] + [
        10.0 + (0.5 / 12.0),  # 24th (1/12 beat)
        10.0 + (0.5 / 3.0),  # 12th (1/3 beat)
        11.0 + 0.0625,  # 32nd (1/8 beat)
        11.0 + 0.1875,  # 32nd (3/8 beat)
        12.0,
        12.5,
        13.0,
        13.5,
    ]
    rows_chal = [
        "1000"
        if i % 4 == 0
        else ("0100" if i % 4 == 1 else ("0010" if i % 4 == 2 else "0001"))
        for i in range(len(times_chal))
    ]
    rows_chal[0] = "2000"
    rows_chal[1] = "3001"
    rows_chal[2] = "1001"

    charts = [
        _make_chart(diff, meter, times_chal[:10], rows_chal[:10], credit="")
        for diff, meter in [("beginner", 2), ("easy", 4), ("medium", 6), ("hard", 8)]
    ]
    charts.append(
        _make_chart("challenge", 11, times_chal, rows_chal, credit="Ben Speirs")
    )
    # Edit, custom non-standard, and empty-array charts must be ignored
    charts.append(_make_chart("edit", 20, [0.1, 0.15], ["1111", "1111"]))
    charts.append(_make_chart("custom", 15, [0.1, 0.15], ["1111", "1111"]))
    charts.append(_make_chart("hard", 8, [], [], num_steps_override=5))
    pack = _make_pack(charts, bpm=120.0)
    passed, reasons, div = pack_ergonomics.evaluate_pad_legality(pack)

    assert passed is True
    assert reasons == ()
    assert div.has_full_5diffs is True
    assert div.has_multi_diff_ge3 is True
    assert div.is_single_diff is False
    assert div.n_standard_diffs == 5
    assert div.charter == "ben_speirs"
    assert div.is_immediate_intro is True
    assert div.first_note_beat == pytest.approx(2.0)
    assert div.has_triplets is True
    assert div.has_32nds is True
    assert div.bpm_bucket == "105_145"

    # Subset index filter evaluates only chart 0 (beginner, no credit)
    ok_sub, _, div_sub = pack_ergonomics.evaluate_pad_legality(
        pack, included_chart_indices=[0]
    )
    assert ok_sub is True
    assert div_sub.n_standard_diffs == 1
    assert div_sub.is_single_diff is True
    assert div_sub.charter == "unknown"

    # Duplicate "hard" charts still count as 1 unique standard difficulty
    dup_hard_pack = _make_pack(
        [
            _make_chart("hard", 8, [1.0, 1.5], ["1000", "0100"], credit="A"),
            _make_chart("hard", 9, [1.0, 1.5], ["0010", "0001"], credit="B"),
        ]
    )
    ok_dh, _, div_dh = pack_ergonomics.evaluate_pad_legality(dup_hard_pack)
    assert ok_dh is True
    assert div_dh.n_standard_diffs == 1
    assert div_dh.is_single_diff is True

    # Non-finite ergonomics thresholds fail loud; NaN song BPM falls back safely
    with pytest.raises(ValueError, match="max_hand_rate"):
        pack_ergonomics.evaluate_pad_legality(dup_hard_pack, max_hand_rate=float("nan"))
    inf_pack = _make_pack(
        [_make_chart("hard", 8, [1.0, 1.5], ["1000", "0100"])], bpm=float("inf")
    )
    ok_inf, _, div_inf = pack_ergonomics.evaluate_pad_legality(inf_pack)
    assert ok_inf is True
    assert div_inf.bpm_bucket == "lt_105"
    assert div_inf.first_note_beat is None


def test_evaluate_pad_legality_rejects_keyboard_hands_jacks_dumps_and_empty() -> None:
    pack_empty = _make_pack(
        [
            _make_chart("edit", 10, [0.5, 1.0], ["1000", "0100"], credit=""),
            _make_chart("hard", 8, [0.5, 1.0], ["3000", "0300"], credit=""),
        ]
    )
    ok_e, reasons_e, div_e = pack_ergonomics.evaluate_pad_legality(pack_empty)
    assert not ok_e
    assert reasons_e == ("no_valid_charts",)
    assert div_e.n_standard_diffs == 0
    assert div_e.charter == "unknown"

    times_kb = [5.0 + 0.05 * k for k in range(20)]
    rows_kb = ["1111", "1110"] + ["1000"] * 18
    ch_kb = _make_chart("challenge", 19, times_kb, rows_kb, credit="")
    pack_kb = _make_pack([ch_kb], bpm=190.0)
    ok_kb, reasons_kb, div_kb = pack_ergonomics.evaluate_pad_legality(pack_kb)
    assert not ok_kb
    assert set(reasons_kb) == {
        "extreme_single_meter",
        "keyboard_hands",
        "keyboard_fast_jacks",
        "keyboard_dumpstream",
    }
    assert div_kb.is_single_diff is True
    assert div_kb.is_immediate_intro is False
    assert div_kb.charter == "unknown"
    assert div_kb.bpm_bucket == "ge_185"


def test_select_single_diff_overflow_keys_hash_unbiased() -> None:
    # Unequal pack sizes (10 in a_pack vs 3 in z_pack) verify round-robin exhaustion
    keys = [f"a_pack/s{i}" for i in range(10)] + [f"z_pack/s{i}" for i in range(3)]
    # n_multi_diff=20, cap=0.20 => max_allowed = floor(20 * 0.2 / 0.8) = 5 kept, 8 dropped
    overflow = pack_ergonomics.select_single_diff_overflow_keys(
        keys, n_multi_diff=20, max_single_diff_share=0.20
    )
    kept = set(keys) - overflow
    assert len(kept) == 5
    # Pack-stratified round-robin keeps 2-3 from a_pack and 2-3 from z_pack!
    assert sum(1 for k in kept if k.startswith("a_pack/")) >= 2
    assert sum(1 for k in kept if k.startswith("z_pack/")) >= 2

    assert (
        pack_ergonomics.select_single_diff_overflow_keys(
            ["a/s1", "a/s2"], n_multi_diff=10, max_single_diff_share=0.20
        )
        == set()
    )
    with pytest.raises(ValueError, match="max_single_diff_share"):
        pack_ergonomics.select_single_diff_overflow_keys(["a"], 5, 1.0)
    with pytest.raises(ValueError, match="max_single_diff_share"):
        pack_ergonomics.select_single_diff_overflow_keys(["a"], 5, -0.1)
    with pytest.raises(ValueError, match="max_single_diff_share"):
        pack_ergonomics.select_single_diff_overflow_keys(["a"], 5, float("nan"))


def test_classify_pack_flux_offsets_incl_non_finite() -> None:
    assert pack_ergonomics.classify_pack_flux_offsets([0.0, 1.0]) == (
        None,
        None,
        "insufficient_data",
    )
    # NaN / Inf values must be ignored before counting >= 3 finite samples
    assert pack_ergonomics.classify_pack_flux_offsets(
        [float("nan"), float("inf"), 0.0, 0.5]
    ) == (None, None, "insufficient_data")
    med_n, iqr_n, cls_n = pack_ergonomics.classify_pack_flux_offsets([0.0, 0.5, 1.0])
    assert (
        cls_n == "null_0ms"
        and med_n == pytest.approx(0.5)
        and iqr_n == pytest.approx(0.5)
    )
    med_i, _, cls_i = pack_ergonomics.classify_pack_flux_offsets([8.5, 9.0, 9.5])
    assert cls_i == "itg2_minus9ms" and med_i == pytest.approx(9.0)
    _, _, cls_d = pack_ergonomics.classify_pack_flux_offsets([-20.0, 0.0, 25.0])
    assert cls_d == "drifting_or_misaligned"
