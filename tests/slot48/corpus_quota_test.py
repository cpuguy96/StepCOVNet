from __future__ import annotations

import collections

import pytest

from stepcovnet.slot48 import corpus_quota


def _make_record(
    bundle: str,
    song_id: str,
    *,
    split: str = "train",
    charter: str = "alice",
    genre_bucket: str = "electronic_itg",
    diffs: tuple[str, ...] = ("beginner", "easy", "medium", "hard", "challenge"),
    missing_features: tuple[str, ...] = (),
    sample_weight: float = 1.0,
) -> corpus_quota.UnifiedSongRecord:
    return corpus_quota.UnifiedSongRecord(
        source_label="s",
        data_root="data/s",
        split=split,
        bundle=bundle,
        song_id=song_id,
        title=song_id,
        artist="Artist",
        charter=charter,
        genre_bucket=genre_bucket,
        n_charts=len(diffs),
        difficulties=diffs,
        total_steps=100,
        sample_weight=sample_weight,
        initial_bpm=128.0,
        bpm_bucket="105_145",
        first_note_beat=2.0,
        is_immediate_intro=True,
        mean_hold_start_rate=0.05,
        hold_style_bucket="low_lt6",
        mean_jump_rate=0.04,
        has_triplets=False,
        has_32nds=False,
        missing_features=missing_features,
    )


def _group_max_share(
    groups: list[str], weights: list[float], *, skip: str = ""
) -> float:
    totals: dict[str, float] = collections.defaultdict(float)
    n = float(len(weights))
    for grp, w in zip(groups, weights, strict=True):
        if grp != skip:
            totals[grp] += w / n
    return max(totals.values(), default=0.0)


def test_compute_capped_song_weights_exact_waterfilling_counterexamples() -> None:
    # 1. Exact feasible 20 packs (19x10 + 1x1) at cap=0.05 -> exact 0.050000
    p1 = [f"p{i}" for i in range(19) for _ in range(10)] + ["p19"]
    w1 = corpus_quota.compute_capped_song_weights(
        p1, ["unknown"] * len(p1), max_pack_share=0.05
    )
    assert sum(w1) / len(w1) == pytest.approx(1.0, abs=1e-9)
    assert _group_max_share(p1, w1) == pytest.approx(0.05, abs=1e-6)

    # 2. Genuinely stressed coupled 21 packs x 13 charters (p0=29.4% raw, c0=29.4% raw)
    p2 = ["p0"] * 40 + [f"p{i}" for i in range(1, 20) for _ in range(5)] + ["p20"]
    c2 = ["c0"] * 40 + [f"c{(i % 12) + 1}" for i in range(len(p2) - 40)]
    w2 = corpus_quota.compute_capped_song_weights(
        p2, c2, max_pack_share=0.05, max_charter_share=0.08
    )
    assert sum(w2) / len(w2) == pytest.approx(1.0, abs=1e-9)
    assert _group_max_share(p2, w2) <= 0.05 + 1e-6
    assert _group_max_share(c2, w2) <= 0.08 + 1e-6

    # 3. 90% unknown charters + 10% alice at cap=0.08 -> alice capped cleanly at 0.08
    p3 = [f"p{i}" for i in range(100)]
    c3 = ["alice"] * 10 + ["unknown"] * 90
    w3 = corpus_quota.compute_capped_song_weights(
        p3, c3, max_pack_share=0.05, max_charter_share=0.08
    )
    assert _group_max_share(c3, w3, skip="unknown") == pytest.approx(0.08, abs=1e-6)

    # 4. Genre balancing + max_weight_ratio + coupled pack/charter caps
    packs = ["pack_big"] * 10 + [f"pack_{i}" for i in range(5) for _ in range(2)]
    charters = ["ch_big"] * 12 + ["ch_a"] * 4 + ["ch_b"] * 2 + ["unknown"] * 2
    genres = ["electronic_itg"] * 10 + ["pop_vocaloid_anime"] * 10
    w4 = corpus_quota.compute_capped_song_weights(
        packs,
        charters,
        max_pack_share=0.25,
        max_charter_share=0.40,
        genre_buckets=genres,
        target_genre_shares=corpus_quota.GENRE_BUCKET_TARGETS,
        max_weight_ratio=4.0,
    )
    assert _group_max_share(packs, w4) <= 0.25 + 1e-6
    assert _group_max_share(charters, w4, skip="unknown") <= 0.40 + 1e-6

    # 5. 19 known-charter packs + 1 unknown pack at pack_cap=0.05, charter_cap=0.04:
    #    unknown_pack_budget bounds unknown mass to 0.05 so p0 stays at 0.05 (no blowup!)
    p_unk = ["p0"] * 10 + [f"p{i}" for i in range(1, 20)]
    c_unk = ["unknown"] * 10 + [f"c{i}" for i in range(1, 20)]
    w_unk = corpus_quota.compute_capped_song_weights(
        p_unk, c_unk, max_pack_share=0.05, max_charter_share=0.04, strict_caps=True
    )
    assert _group_max_share(p_unk, w_unk) == pytest.approx(0.05, abs=1e-6)
    assert _group_max_share(c_unk, w_unk, skip="unknown") == pytest.approx(
        0.05, abs=1e-6
    )

    # 6. Jointly infeasible pack + charter caps: pack_a & pack_b hold only c0 (cap 0.08)
    #    while remaining 18 packs can absorb at most 18 * 0.05 = 0.90 (< 0.92).
    p_inf = ["pack_a"] * 10 + ["pack_b"] * 10 + [f"p{i}" for i in range(18)]
    c_inf = ["c0"] * 20 + [f"c{i + 1}" for i in range(18)]
    with pytest.warns(UserWarning, match="did not jointly converge"):
        w_inf = corpus_quota.compute_capped_song_weights(
            p_inf, c_inf, max_pack_share=0.05, max_charter_share=0.08
        )
    assert _group_max_share(p_inf, w_inf) <= 0.05 + 1e-6
    with pytest.raises(ValueError, match="did not jointly converge"):
        corpus_quota.compute_capped_song_weights(
            p_inf,
            c_inf,
            max_pack_share=0.05,
            max_charter_share=0.08,
            strict_caps=True,
        )

    # 7. Extreme finite genre shares (overflow/underflow safe) + max_weight_ratio + max_iters=1
    w_extreme_hi = corpus_quota.compute_capped_song_weights(
        ["p1", "p2"],
        ["unknown", "unknown"],
        max_pack_share=1.0,
        genre_buckets=["electronic_itg", "hiphop_rnb_funk"],
        target_genre_shares={"electronic_itg": 1e308, "hiphop_rnb_funk": 1e308},
    )
    assert w_extreme_hi == pytest.approx([1.0, 1.0])
    w_extreme_lo = corpus_quota.compute_capped_song_weights(
        ["p1", "p2"],
        ["unknown", "unknown"],
        max_pack_share=1.0,
        genre_buckets=["electronic_itg", "hiphop_rnb_funk"],
        target_genre_shares={"electronic_itg": 1e-300, "hiphop_rnb_funk": 1e300},
        max_weight_ratio=4.0,
    )
    assert sum(w_extreme_lo) / len(w_extreme_lo) == pytest.approx(1.0, abs=1e-6)
    assert max(w_extreme_lo) / min(w_extreme_lo) == pytest.approx(4.0, abs=1e-6)
    w_ratio = corpus_quota.compute_capped_song_weights(
        ["p1", "p2", "p3", "p4", "p5"],
        ["unknown"] * 5,
        max_pack_share=1.0,
        genre_buckets=["electronic_itg"] * 4 + ["hiphop_rnb_funk"],
        target_genre_shares={"electronic_itg": 0.1, "hiphop_rnb_funk": 0.9},
        max_weight_ratio=2.0,
    )
    assert max(w_ratio) / min(w_ratio) == pytest.approx(2.0, abs=1e-6)
    w_one = corpus_quota.compute_capped_song_weights(
        p2, c2, max_pack_share=0.05, max_charter_share=0.08, max_iters=1
    )
    assert sum(w_one) / len(w_one) == pytest.approx(1.0, abs=1e-6)
    assert _group_max_share(p2, w_one) <= 0.05 + 1e-6
    w_exact_floor = corpus_quota.compute_capped_song_weights(
        ["big"] * 10 + ["small"], ["unknown"] * 11, max_pack_share=0.50
    )
    assert _group_max_share(["big"] * 10 + ["small"], w_exact_floor) == pytest.approx(
        0.50, abs=1e-6
    )

    # Empty and unmapped genres
    assert corpus_quota.compute_capped_song_weights([], []) == []
    assert corpus_quota.compute_capped_song_weights(
        ["p1", "p2"],
        ["unknown", "unknown"],
        max_pack_share=0.5,
        genre_buckets=["unassigned", "unassigned"],
        target_genre_shares=corpus_quota.GENRE_BUCKET_TARGETS,
    ) == pytest.approx([1.0, 1.0])


def test_compute_capped_song_weights_validation_errors() -> None:
    with pytest.raises(ValueError, match="same length"):
        corpus_quota.compute_capped_song_weights(["p1"], ["c1", "c2"])
    with pytest.raises(ValueError, match="genre_buckets"):
        corpus_quota.compute_capped_song_weights(["p1"], ["c1"], genre_buckets=[])
    with pytest.raises(ValueError, match="max_pack_share"):
        corpus_quota.compute_capped_song_weights(["p1"], ["c1"], max_pack_share=0.0)
    with pytest.raises(ValueError, match="max_pack_share"):
        corpus_quota.compute_capped_song_weights(
            ["p1"], ["c1"], max_pack_share=float("nan")
        )
    with pytest.raises(ValueError, match="max_charter_share"):
        corpus_quota.compute_capped_song_weights(["p1"], ["c1"], max_charter_share=1.5)
    with pytest.raises(ValueError, match="max_charter_share"):
        corpus_quota.compute_capped_song_weights(
            ["p1"], ["c1"], max_charter_share=float("inf")
        )
    with pytest.raises(ValueError, match="max_weight_ratio"):
        corpus_quota.compute_capped_song_weights(["p1"], ["c1"], max_weight_ratio=0.5)
    with pytest.raises(ValueError, match="max_weight_ratio"):
        corpus_quota.compute_capped_song_weights(
            ["p1"], ["c1"], max_weight_ratio=float("nan")
        )
    with pytest.raises(ValueError, match="max_iters"):
        corpus_quota.compute_capped_song_weights(["p1"], ["c1"], max_iters=0)
    with pytest.raises(ValueError, match="strictly positive"):
        corpus_quota.compute_capped_song_weights(
            ["p1"],
            ["c1"],
            genre_buckets=["electronic_itg"],
            target_genre_shares={"electronic_itg": 0.0},
        )
    with pytest.raises(ValueError, match="finite"):
        corpus_quota.compute_capped_song_weights(
            ["p1"],
            ["c1"],
            genre_buckets=["electronic_itg"],
            target_genre_shares={"electronic_itg": float("inf")},
        )


def test_compute_and_format_quota_dashboard_all_branches() -> None:
    recs = [
        # 5 diffs incl. non-standard "custom" -> only 4 standard diffs (NOT full-5diff, YES multi>=3)
        _make_record(
            "pack_a",
            "s1",
            charter="alice",
            genre_bucket="electronic_itg",
            diffs=("beginner", "easy", "medium", "hard", "custom"),
            missing_features=(".mert_l2_6_10_16.npy",),
        ),
        # All 5 standard diffs
        _make_record(
            "pack_b",
            "s2",
            charter="unknown",
            genre_bucket="unassigned",
            diffs=("beginner", "easy", "medium", "hard", "challenge"),
        ),
        _make_record("pack_b", "v1", split="val", charter="unknown"),
    ]
    dash = corpus_quota.compute_quota_dashboard(
        recs, target_songs=10, checked_features=True
    )
    assert dash.train_songs == 2
    assert dash.val_songs == 1
    assert dash.n_known_charters == 1
    assert dash.full_5diff_share == pytest.approx(0.5)
    assert dash.multi_diff_ge3_share == pytest.approx(1.0)
    assert dash.missing_feature_counts[".mert_l2_6_10_16.npy"] == 1

    formatted = corpus_quota.format_quota_dashboard(dash)
    assert "multi>=3=100.0% (target >=80%)" in formatted
    assert "Genre buckets:" in formatted
    assert "electronic_itg=1(50.0% vs 35%)" in formatted
    assert "unassigned=1(50.0%)" in formatted
    assert "Top charters (raw->weighted): alice:" in formatted
    assert "Canonical 8-feature parity: missing=" in formatted
    assert "[QUOTA SHORTFALL] Train is 8 songs short of target (2 / 10;" in formatted

    met_dash = corpus_quota.compute_quota_dashboard(recs, target_songs=2)
    assert "[QUOTA SHORTFALL]" not in corpus_quota.format_quota_dashboard(met_dash)

    no_tgt_dash = corpus_quota.compute_quota_dashboard(recs, target_songs=0)
    assert "[QUOTA SHORTFALL]" not in corpus_quota.format_quota_dashboard(no_tgt_dash)

    empty_dash = corpus_quota.compute_quota_dashboard([], checked_features=True)
    assert empty_dash.train_songs == 0
    assert "100% complete" in corpus_quota.format_quota_dashboard(empty_dash)
