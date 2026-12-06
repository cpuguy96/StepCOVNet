import dataclasses
import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, e2e_eval, generator
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import config as sel_config
from stepcovnet.selection import constants as sel_constants
from stepcovnet.selection import models as sel_models


def _make_chart_pack(
    *,
    bundle: str,
    song_id: str,
    bpm: float = 120.0,
    charts_spec: list[tuple[str, int, list[float], list[str]]],
) -> prep_models.ParsedSongPack:
    charts = []
    for diff, meter, times, rows in charts_spec:
        codes = [int(r, 4) for r in rows]
        charts.append(
            prep_models.ParsedChart(
                summary=prep_models.ChartSummary(
                    stepstype="dance-single",
                    difficulty=diff,
                    difficulty_kind="standard",
                    meter=meter,
                    chart_name="",
                    credit="",
                    num_steps=len(codes),
                ),
                times_sec=times,
                arrow_rows=rows,
                column_codes=codes,
            )
        )
    return prep_models.ParsedSongPack(
        schema_version=1,
        normalized_bundle=bundle,
        normalized_id=song_id,
        source_pack_relpath=f"{bundle}/{song_id}",
        source_simfile=f"{song_id}.sm",
        metadata=prep_models.SimfileMetadata(
            title=song_id,
            artist="Test",
            subtitle="",
            music_filename=f"{song_id}.ogg",
            offset_sec=0.0,
            initial_bpm=bpm,
            bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=bpm)],
            selectable=True,
        ),
        charts=charts,
        default_chart_index=len(charts) - 1,
        available_charts=[],
        audio_filename=f"{song_id}.ogg",
        audio_source="music_tag",
        audio_resolved_relpath=f"{song_id}.ogg",
        warnings=[],
    )


def _write_temp_manifest(
    root: pathlib.Path,
    *,
    manifest_name: str,
    songs: list[tuple[str, str, list[tuple[str, int, list[float], list[str]]]]],
) -> pathlib.Path:
    entries: list[training_index.TrainingIndexEntry] = []
    for bundle, song_id, charts_spec in songs:
        song_dir = root / bundle / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        audio_rel = f"{bundle}/{song_id}/{song_id}.ogg"
        chart_rel = f"{bundle}/{song_id}/{song_id}.chart.json"
        (root / audio_rel).write_bytes(b"OggS")
        pack = _make_chart_pack(bundle=bundle, song_id=song_id, charts_spec=charts_spec)
        (root / chart_rel).write_text(
            json.dumps(pack.as_dict(), indent=2), encoding="utf-8"
        )
        for c_idx, (diff, meter, times, _rows) in enumerate(charts_spec):
            entries.append(
                training_index.TrainingIndexEntry(
                    split=training_index.SPLIT_VAL,
                    normalized_bundle=bundle,
                    normalized_id=song_id,
                    chart_index=c_idx,
                    output_relpath=f"{bundle}/{song_id}",
                    difficulty=diff,
                    meter=meter,
                    num_steps=len(times),
                    audio_relpath=audio_rel,
                    chart_relpath=chart_rel,
                )
            )
    idx = training_index.TrainingIndex(
        schema_version=1,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.2,
        created_at="2026-12-05T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 0, "val": len(songs)},
            rows={"train": 0, "val": len(entries)},
        ),
        entries=entries,
    )
    idx_path = root / manifest_name
    idx_path.write_text(json.dumps(dataclasses.asdict(idx), indent=2), encoding="utf-8")
    return idx_path


def _tiny_arrow_wrapper() -> generator.SelectionArrowModelWrapper:
    exp = sel_config.SelectionExperimentConfig(
        dataset=sel_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="none",
            context_len=8,
        ),
        model=sel_config.SelectionModelConfig(
            model_type=sel_constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            dropout_rate=0.0,
            use_abs_pos=False,
        ),
        run=sel_config.SelectionRunConfig(),
    )
    return generator.SelectionArrowModelWrapper(
        model=sel_models.build_selection_model(exp).eval(),
        experiment=exp,
    )


def test_max_same_panel_streak_cases() -> None:
    assert e2e_eval.max_same_panel_streak(np.zeros((0,), dtype=np.int64)) == 0
    # Alternating L, D, U, R -> codes 64, 16, 4, 1
    alt = np.array([64, 16, 4, 1], dtype=np.int64)
    assert e2e_eval.max_same_panel_streak(alt) == 1
    # 3 consecutive Left presses then Jump (L+R = 65) then 7 consecutive Right presses
    seq = np.array([64, 64, 64, 65, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    assert e2e_eval.max_same_panel_streak(seq) == 7


def test_jsd_similarity_from_counts() -> None:
    a = np.array([10.0, 20.0, 30.0])
    assert e2e_eval.jsd_similarity_from_counts(a, a) == pytest.approx(1.0)
    b = np.array([60.0, 0.0, 0.0])
    c = np.array([0.0, 60.0, 0.0])
    assert e2e_eval.jsd_similarity_from_counts(b, c) < 0.35
    assert e2e_eval.jsd_similarity_from_counts(np.zeros(3), np.zeros(3)) == 1.0
    assert e2e_eval.jsd_similarity_from_counts(np.zeros(3), a) == 0.0


def test_score_generated_chart_exact_mirrored_jitter_and_empty() -> None:
    gt_times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    gt_beats = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    # L tap (64), D hold start (32), D hold end (48), R tap (1)
    gt_codes = np.array([64, 32, 48, 1], dtype=np.int64)

    exact = e2e_eval.score_generated_chart(
        gt_times, gt_codes, gt_times, gt_codes, pred_beats=gt_beats, gt_beats=gt_beats
    )
    assert exact["ev_f1_20ms"] == pytest.approx(1.0)
    assert exact["matched_note_kind_acc"] == pytest.approx(1.0)
    assert exact["matched_exact_arrow_acc"] == pytest.approx(1.0)
    assert exact["matched_k4_arrow_acc"] == pytest.approx(1.0)
    assert exact["matched_hold_f1"] == pytest.approx(1.0)
    assert exact["n_violations"] == 0

    # Mirror L<->R (mode 1): R tap (1), D hold start (32), D hold end (48), L tap (64)
    # Use L/R hold start/end so every element differs from GT under L<->R mirror
    gt_lr = np.array([64, 128, 192, 1], dtype=np.int64)
    mirrored_lr = sel_constants.MIRROR_TABLES[1, gt_lr]
    mirrored = e2e_eval.score_generated_chart(
        gt_times,
        mirrored_lr,
        gt_times,
        gt_lr,
        pred_beats=gt_beats,
        gt_beats=gt_beats,
    )
    assert mirrored["matched_exact_arrow_acc"] == pytest.approx(0.0)
    assert mirrored["matched_k4_arrow_acc"] == pytest.approx(1.0)
    assert mirrored["matched_note_kind_acc"] == pytest.approx(1.0)

    # 35ms timing offset -> misses 20ms, matches 50ms
    jittered = e2e_eval.score_generated_chart(
        gt_times + 0.035, gt_codes, gt_times, gt_codes
    )
    assert jittered["ev_f1_20ms"] == pytest.approx(0.0)
    assert jittered["ev_f1_50ms"] == pytest.approx(1.0)

    # Empty prediction safety
    empty = e2e_eval.score_generated_chart(
        np.zeros((0,)), np.zeros((0,), dtype=np.int64), gt_times, gt_codes
    )
    assert empty["ev_f1_20ms"] == 0.0
    assert empty["n_pred_steps"] == 0

    # Violation + fast jack detection: orphaned hold end (3) and rapid same-panel taps
    bad_codes = np.array([192, 64, 64, 64], dtype=np.int64)
    bad_beats = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)
    bad = e2e_eval.score_generated_chart(
        gt_times, bad_codes, gt_times, gt_codes, pred_beats=bad_beats, gt_beats=gt_beats
    )
    assert bad["n_violations"] > 0
    assert bad["fast_jack_rate"] > 0.0


def test_compute_pack_monotonicity() -> None:
    mono_ok = e2e_eval.compute_pack_monotonicity(
        {
            "song_a": [(3, 0.5, 40), (6, 1.2, 95), (10, 2.5, 200)],
            "song_b": [(10, 2.0, 150)],
        }
    )
    assert mono_ok == {"n_pairs": 2, "n_monotonic": 2, "pack_monotonicity_rate": 1.0}

    mono_bad = e2e_eval.compute_pack_monotonicity(
        {"song_a": [(3, 0.5, 120), (6, 1.2, 80), (10, 2.5, 200)]}
    )
    assert mono_bad["n_pairs"] == 2
    assert mono_bad["n_monotonic"] == 1
    assert mono_bad["pack_monotonicity_rate"] == pytest.approx(0.5)


def _healthy_summary() -> dict[str, object]:
    return {
        "ev_f1_20ms": 0.85,
        "matched_note_kind_acc": 0.90,
        "note_kind_dist_match": 0.98,
        "arrow_dist_match": 0.97,
        "density_ratio": 1.0,
        "hold_start_rate": 0.04,
        "gt_hold_start_rate": 0.04,
        "jump_rate": 0.05,
        "gt_jump_rate": 0.05,
        "crossover_rate": 0.06,
        "gt_crossover_rate": 0.06,
        "jack_rate": 0.01,
        "gt_jack_rate": 0.01,
        "doublestep_rate": 0.001,
        "gt_doublestep_rate": 0.001,
        "fast_jack_rate": 0.005,
        "gt_fast_jack_rate": 0.005,
        "panel_entropy": 0.99,
        "gt_panel_entropy": 0.995,
        "n_violations": 0,
        "max_same_panel_streak": 3,
        "n_monotonicity_pairs": 4,
        "pack_monotonicity_rate": 1.0,
    }


@pytest.mark.parametrize(
    ("overrides", "expected_failure"),
    [
        ({"n_violations": 2}, "violations"),
        ({"doublestep_rate": 0.05, "gt_doublestep_rate": 0.002}, "doublestep"),
        ({"fast_jack_rate": 0.12, "gt_fast_jack_rate": 0.01}, "fast_jack"),
        ({"arrow_dist_match": 0.80}, "arrow_dist"),
        ({"panel_entropy": 0.60}, "panel_entropy"),
        ({"max_same_panel_streak": 8}, "streak"),
        ({"pack_monotonicity_rate": 0.50, "n_monotonicity_pairs": 4}, "monotonicity"),
    ],
)
def test_compute_e2e_score_guardrails(
    overrides: dict[str, object], expected_failure: str
) -> None:
    healthy = _healthy_summary()
    ok = e2e_eval.compute_e2e_score(healthy)
    assert ok["guardrails_pass"] is True
    assert ok["guardrail_failures"] == []
    assert 0.0 <= ok["e2e_score"] <= 1.0

    broken = dict(healthy)
    broken.update(overrides)
    res = e2e_eval.compute_e2e_score(broken)
    assert res["guardrails_pass"] is False
    assert expected_failure in res["guardrail_failures"]


def test_compute_e2e_score_streak_respects_gt_anchor() -> None:
    anchored = dict(_healthy_summary())
    anchored["gt_max_same_panel_streak"] = 8
    anchored["max_same_panel_streak"] = 7
    ok = e2e_eval.compute_e2e_score(anchored)
    assert ok["guardrails_pass"] is True

    anchored["max_same_panel_streak"] = 9
    bad = e2e_eval.compute_e2e_score(anchored)
    assert bad["guardrails_pass"] is False
    assert "streak" in bad["guardrail_failures"]


@pytest.mark.parametrize(
    ("mode_summaries", "expected_bottleneck"),
    [
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.55,
                    "alignment_quality": 0.92,
                    "playability_quality": 0.95,
                    "density_abs_err": 0.02,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.90,
                    "alignment_quality": 0.93,
                    "playability_quality": 0.95,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.94,
                    "playability_quality": 0.96,
                },
            },
            "beat_tracking",
        ),
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.65,
                    "alignment_quality": 0.92,
                    "playability_quality": 0.95,
                    "density_abs_err": 0.02,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.66,
                    "alignment_quality": 0.93,
                    "playability_quality": 0.95,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.94,
                    "playability_quality": 0.96,
                },
            },
            "stage1_placement",
        ),
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.95,
                    "alignment_quality": 0.95,
                    "playability_quality": 0.95,
                    "density_abs_err": 0.80,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.96,
                    "alignment_quality": 0.95,
                    "playability_quality": 0.95,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.96,
                    "playability_quality": 0.96,
                },
            },
            "density_calibration",
        ),
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.94,
                    "alignment_quality": 0.60,
                    "playability_quality": 0.65,
                    "density_abs_err": 0.01,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.95,
                    "alignment_quality": 0.62,
                    "playability_quality": 0.68,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.96,
                    "playability_quality": 0.96,
                },
            },
            "stage1_to_stage2_handoff",
        ),
        (
            {
                "e2e": {
                    "ev_f1_20ms": 0.94,
                    "alignment_quality": 0.60,
                    "playability_quality": 0.65,
                    "density_abs_err": 0.01,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.95,
                    "alignment_quality": 0.62,
                    "playability_quality": 0.66,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.64,
                    "playability_quality": 0.67,
                },
            },
            "stage2_or_post_decoding",
        ),
    ],
)
def test_compute_stage_attribution_routing(
    mode_summaries: dict[str, dict[str, float]], expected_bottleneck: str
) -> None:
    attr = e2e_eval.compute_stage_attribution(mode_summaries)
    assert attr["attribution_scope"] == "full_3mode"
    assert attr["primary_bottleneck"] == expected_bottleneck
    assert len(attr["ranked_bottlenecks"]) == 5

    e2e_only = e2e_eval.compute_stage_attribution({"e2e": mode_summaries["e2e"]})
    assert e2e_only["attribution_scope"] == "e2e_only"
    assert len(e2e_only["ranked_bottlenecks"]) == 3


def test_load_e2e_song_groups_dedup_and_filters() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx1 = _write_temp_manifest(
            root,
            manifest_name="idx1.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        ),
                        ("easy", 3, [0.5, 1.5], ["1000", "0001"]),
                    ],
                ),
                (
                    "pack_a",
                    "song_beta",
                    [("hard", 8, [0.5, 1.0, 1.5], ["1000", "0010", "0001"])],
                ),
            ],
        )
        # Second manifest duplicates song_alpha and adds song_gamma
        idx2 = _write_temp_manifest(
            root,
            manifest_name="idx2.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        ),
                        ("easy", 3, [0.5, 1.5], ["1000", "0001"]),
                    ],
                ),
                (
                    "pack_b",
                    "song_gamma",
                    [("medium", 6, [0.5, 1.0], ["1000", "0001"])],
                ),
            ],
        )

        groups = e2e_eval.load_e2e_song_groups([idx1, idx2], split="val")
        assert [g.song_key for g in groups] == [
            "pack_a/song_alpha",
            "pack_a/song_beta",
            "pack_b/song_gamma",
        ]
        # song_alpha charts sorted ascending by meter (easy=3, challenge=10) and deduped
        assert [c.difficulty for c in groups[0].charts] == ["easy", "challenge"]

        filtered = e2e_eval.load_e2e_song_groups(
            [idx1, idx2],
            split="val",
            exclude_normalized_ids={"song_beta"},
            difficulties={"challenge"},
            max_songs=1,
        )
        assert len(filtered) == 1
        assert filtered[0].song_key == "pack_a/song_alpha"
        assert [c.difficulty for c in filtered[0].charts] == ["challenge"]


def test_load_e2e_song_groups_excludes_bundles_diffs_and_negative_bpm() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx = _write_temp_manifest(
            root,
            manifest_name="idx.json",
            songs=[
                (
                    "pad_pack",
                    "song_ok",
                    [
                        ("challenge", 10, [0.5, 1.0], ["1000", "0001"]),
                        ("edit", 12, [0.5, 1.0], ["1000", "0001"]),
                    ],
                ),
                (
                    "mizuki_s_simfiles",
                    "song_kb",
                    [("challenge", 11, [0.5, 1.0], ["1000", "0001"])],
                ),
                (
                    "pad_pack",
                    "song_neg_bpm",
                    [("hard", 8, [0.5, 1.0], ["1000", "0001"])],
                ),
            ],
        )
        # Inject a negative later BPM segment into song_neg_bpm
        neg_chart_path = root / "pad_pack" / "song_neg_bpm" / "song_neg_bpm.chart.json"
        neg_doc = json.loads(neg_chart_path.read_text(encoding="utf-8"))
        neg_doc["metadata"]["bpm_segments"].append({"start_beat": 4.0, "bpm": -132.0})
        neg_chart_path.write_text(json.dumps(neg_doc, indent=2), encoding="utf-8")

        groups = e2e_eval.load_e2e_song_groups(
            [idx],
            split="val",
            exclude_bundles={"mizuki_s_simfiles"},
            exclude_difficulties={"edit"},
        )
        assert [g.song_key for g in groups] == ["pad_pack/song_ok"]
        assert [c.difficulty for c in groups[0].charts] == ["challenge"]


def test_evaluate_e2e_pipeline_3mode_and_stage1_cache() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx = _write_temp_manifest(
            root,
            manifest_name="idx.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        ("easy", 3, [0.5, 1.5], ["1000", "0001"]),
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        ),
                    ],
                )
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()
        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        cache_dir = root / "e2e_cache"

        def _fake_predict_pack(
            _audio_path: str,
            _onset_model: object,
            *,
            difficulties: tuple[beat_tracking.DifficultyPreset, ...] = (),
            beat_grid: beat_tracking.BeatGrid | None = None,
            **_kwargs: object,
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            out: dict[str, np.ndarray] = {}
            for preset in difficulties:
                out[preset.name] = (
                    np.array([0.5, 1.5], dtype=np.float64)
                    if preset.meter <= 4
                    else np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
                )
            return out, (beat_grid or fake_grid)

        def _fake_decode_pack(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for onsets, *_ in chart_specs:
                times = np.asarray(onsets, dtype=np.float64)
                codes = np.resize(np.array([64, 16, 4, 1], dtype=np.int64), times.size)
                out.append((times, codes))
            return out

        with (
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ) as mock_est,
            mock.patch.object(
                beat_tracking,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_predict_pack,
                autospec=True,
            ) as mock_pack,
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_decode_pack,
                autospec=True,
            ) as mock_decode,
        ):
            report1 = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e", "oracle_grid", "oracle_onsets"),
                cache_dir=cache_dir,
                onset_fingerprint="fp_v1",
                run_name="run_one",
            )
            assert report1["schema_version"] == e2e_eval.SCHEMA_VERSION
            assert report1["run_name"] == "run_one"
            assert set(report1["modes"].keys()) == {
                "e2e",
                "oracle_grid",
                "oracle_onsets",
            }
            e2e_m = report1["modes"]["e2e"]
            assert e2e_m["ev_f1_20ms"] == pytest.approx(1.0)
            assert e2e_m["pack_monotonicity_rate"] == pytest.approx(1.0)
            assert e2e_m["sm_tick_collisions"] == 0
            assert "pack_a/song_alpha" in e2e_m["per_song"]
            assert set(e2e_m["by_difficulty"].keys()) == {"easy", "challenge"}
            assert "pack_a" in e2e_m["by_bundle"]
            assert report1["perf_profile"]["status"] == "PASS"
            assert report1["attribution"]["attribution_scope"] == "full_3mode"
            assert len(e2e_m["worst_songs"]) == 1
            # 1 estimate_beats call + 1 batched predict_itgpt_pack_from_audio per Stage-1 mode (e2e, oracle_grid)
            # + 1 flattened decode_pack_arrows_for_onsets call covering all 3 modes (2 charts * 3 modes = 6 specs)
            assert mock_est.call_count == 1
            assert mock_pack.call_count == 2
            assert mock_decode.call_count == 1
            assert len(mock_decode.call_args.args[0]) == 6

            mock_est.reset_mock()
            mock_pack.reset_mock()
            mock_decode.reset_mock()

            # Second run with same cache_dir + onset_fingerprint must skip BeatGrid & Stage-1
            report2 = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e", "oracle_grid", "oracle_onsets"),
                cache_dir=cache_dir,
                onset_fingerprint="fp_v1",
                run_name="run_two",
            )
            assert mock_est.call_count == 0
            assert mock_pack.call_count == 0
            assert mock_decode.call_count == 1
            assert report2["cache_stats"]["hits"] == 5
            assert report2["cache_stats"]["misses"] == 0
            assert report2["perf_profile"]["cache_hit_pct"] == pytest.approx(100.0)


def test_sm_quantization_perf_profile_multiseed_silence_and_sweep() -> None:
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    clean_sm = e2e_eval.compute_sm_quantization_stats(
        np.array([0.0, 0.5, 1.0], dtype=np.float64), grid
    )
    assert clean_sm["sm_tick_collisions"] == 0
    assert clean_sm["sm_quant_mae_ms"] == pytest.approx(0.0)

    collide_sm = e2e_eval.compute_sm_quantization_stats(
        np.array([0.500, 0.501], dtype=np.float64), grid
    )
    assert collide_sm["sm_tick_collisions"] == 1
    assert (
        "sm_collisions"
        in e2e_eval.compute_e2e_score({**_healthy_summary(), "sm_tick_collisions": 1})[
            "guardrail_failures"
        ]
    )

    warn_prof = e2e_eval.build_perf_profile(
        total_eval_s=320.0,
        audio_load_s=120.0,
        beat_track_s=50.0,
        stage1_s=50.0,
        stage2_s=80.0,
        scoring_s=20.0,
        cache_hits=3,
        cache_misses=1,
    )
    assert warn_prof["status"] == "WARN"
    assert len(warn_prof["warnings"]) == 2
    assert warn_prof["cache_hit_pct"] == pytest.approx(75.0)

    with (
        mock.patch.object(
            beat_tracking,
            "_predict_itgpt_onsets_for_mert",
            return_value=np.array([0.5], dtype=np.float64),
            autospec=True,
        ),
        mock.patch.object(
            beat_tracking,
            "_needs_spectral48_transient",
            return_value=False,
            autospec=True,
        ),
    ):
        sil = e2e_eval.check_stage1_silence_fp(object(), threshold=0.5, device="cpu")
        assert sil["checked"] is True
        assert sil["silence_n_pred"] == 1
        assert sil["passed"] is False

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx = _write_temp_manifest(
            root,
            manifest_name="idx.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        )
                    ],
                )
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()

        def _seed_decode_pack(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *,
            selection_temperature: float = 1.0,
            selection_doublestep_penalty: float = 3.0,
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            assert selection_doublestep_penalty == pytest.approx(3.0)
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for onsets, *_ in chart_specs:
                times = np.asarray(onsets, dtype=np.float64)
                codes = (
                    np.array([64, 16, 4, 1], dtype=np.int64)
                    if selection_temperature < 0.9
                    else np.array([1, 4, 16, 64], dtype=np.int64)
                )
                out.append((times, codes[: times.size]))
            return out

        with (
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "predict_itgpt_pack_from_audio",
                return_value=({"challenge:10:0": np.array([0.5, 1.0, 1.5, 2.0])}, grid),
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_seed_decode_pack,
                autospec=True,
            ) as mock_decode,
        ):
            multi = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42, 123),
                check_silence_fp=False,
                cache_dir=root / "cache",
            )
            assert multi["modes"]["e2e"]["n_seeds"] == 2
            assert multi["modes"]["e2e"]["seeds"] == [42, 123]
            assert mock_decode.call_count == 1
            assert mock_decode.call_args.kwargs["seeds"] == [42, 123]
            assert len(mock_decode.call_args.args[0]) == 2

            sweep_reports = e2e_eval.evaluate_e2e_decoding_sweep(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                decoding_configs=[
                    e2e_eval.E2eDecodingConfig(selection_temperature=0.7),
                    e2e_eval.E2eDecodingConfig(selection_temperature=1.1),
                ],
                cache_dir=root / "cache",
                run_name_prefix="post",
            )
            assert len(sweep_reports) == 2
            assert [r["run_name"] for r in sweep_reports] == ["post_0", "post_1"]


def test_build_perf_profile_warns_on_slow_per_song_generation() -> None:
    prof = e2e_eval.build_perf_profile(
        total_eval_s=145.0,
        audio_load_s=2.0,
        beat_track_s=1.0,
        stage1_s=10.0,
        stage2_s=130.0,
        scoring_s=2.0,
        cache_hits=4,
        cache_misses=0,
        n_songs=4,
    )
    assert prof["status"] == "WARN"
    assert prof["gen_sec_per_song"] == pytest.approx(35.0)
    assert any("gen_sec_per_song>30s" in w for w in prof["warnings"])

    multi_pass = e2e_eval.build_perf_profile(
        total_eval_s=100.0,
        audio_load_s=2.0,
        beat_track_s=2.0,
        stage1_s=20.0,
        stage2_s=75.0,
        scoring_s=1.0,
        cache_hits=0,
        cache_misses=8,
        n_songs=4,
        n_stage1_passes=2,
        n_stage2_passes=3,
    )
    assert multi_pass["gen_sec_per_song"] == pytest.approx((10.0 + 25.0) / 4.0)
    assert multi_pass["status"] == "PASS"


def test_evaluate_e2e_two_phase_and_bucket_sort_ordering() -> None:
    """Both E2E evaluators finish all Stage-1 before Stage-2 and sort Phase 2 by bucket_len."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        long_times = [round(0.2 * (i + 1), 3) for i in range(1100)]
        long_rows = [["1000", "0100", "0010", "0001"][i % 4] for i in range(1100)]
        short_times = [0.5, 1.0, 1.5, 2.0]
        short_rows = ["1000", "0100", "0010", "0001"]
        idx = _write_temp_manifest(
            root,
            manifest_name="idx_order.json",
            songs=[
                ("pack_a", "song_long", [("challenge", 12, long_times, long_rows)]),
                ("pack_a", "song_short", [("challenge", 8, short_times, short_rows)]),
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        assert [g.song_key for g in groups] == ["pack_a/song_long", "pack_a/song_short"]

        arrow_model = _tiny_arrow_wrapper()
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 250.0, 0.5, dtype=np.float64),
            downbeat_times=np.arange(0.0, 250.0, 2.0, dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        events: list[tuple[str, str]] = []

        def _fake_s1(
            audio_path: str, *_args: object, **_kwargs: object
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            sid = pathlib.Path(audio_path).stem
            events.append(("s1", sid))
            if sid == "song_long":
                return {
                    "challenge:12:0": np.asarray(long_times, dtype=np.float64)
                }, grid
            return {"challenge:8:0": np.asarray(short_times, dtype=np.float64)}, grid

        def _fake_s2(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *,
            audio_path: str,
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            sid = pathlib.Path(audio_path).stem
            events.append(("s2", sid))
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for onsets, *_ in chart_specs:
                arr = np.asarray(onsets, dtype=np.float64)
                codes = np.array([1, 4, 16, 64] * ((arr.size + 3) // 4), dtype=np.int64)
                out.append((arr, codes[: arr.size]))
            return out

        with (
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_s1,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_s2,
                autospec=True,
            ),
        ):
            report = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                cache_dir=None,
            )
            assert report["n_songs"] == 2
            assert events == [
                ("s1", "song_long"),
                ("s1", "song_short"),
                ("s2", "song_short"),
                ("s2", "song_long"),
            ]

            events.clear()
            reports = e2e_eval.evaluate_e2e_decoding_sweep(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                decoding_configs=[
                    e2e_eval.E2eDecodingConfig(selection_temperature=0.8),
                    e2e_eval.E2eDecodingConfig(selection_temperature=1.0),
                ],
                modes=("e2e",),
                cache_dir=None,
                run_name_prefix="ord",
            )
            assert len(reports) == 2
            assert events[:2] == [("s1", "song_long"), ("s1", "song_short")]
            assert [sid for stage, sid in events[2:] if stage == "s2"] == [
                "song_short",
                "song_short",
                "song_long",
                "song_long",
            ]


def test_evaluate_e2e_live_telemetry_spike_quality_and_fail_fast(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live watchdog streams phase lines, flags >3x spikes & collapse, and supports fail-fast."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        times30 = [round(0.15 * (i + 1), 3) for i in range(30)]
        rows30 = [["1000", "0100", "0010", "0001"][i % 4] for i in range(30)]
        idx = _write_temp_manifest(
            root,
            manifest_name="idx_tele.json",
            songs=[
                ("pack_a", "song_1", [("challenge", 8, times30, rows30)]),
                ("pack_a", "song_2", [("challenge", 8, times30, rows30)]),
                ("pack_a", "song_3", [("challenge", 8, times30, rows30)]),
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 20.0, 0.5, dtype=np.float64),
            downbeat_times=np.arange(0.0, 20.0, 2.0, dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        base_clock = {"t": 0.0}

        def _fake_mono() -> float:
            base_clock["t"] += 0.01
            return base_clock["t"]

        def _fake_s1(
            _audio_path: str, *_args: object, **_kwargs: object
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            return {"challenge:8:0": np.asarray(times30, dtype=np.float64)}, grid

        def _fake_s2(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *,
            audio_path: str,
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            if "song_3" in audio_path:
                # 5.0s for 30 steps = 166.7ms/step >> max(25ms, 3 * warm_med)
                base_clock["t"] += 5.0
                bad_codes = np.full((30,), 64, dtype=np.int64)
                return [
                    (np.asarray(onsets, dtype=np.float64), bad_codes[: len(onsets)])
                    for onsets, *_ in chart_specs
                ]
            good_codes = np.array([1, 4, 16, 64] * 8, dtype=np.int64)
            return [
                (np.asarray(onsets, dtype=np.float64), good_codes[: len(onsets)])
                for onsets, *_ in chart_specs
            ]

        with (
            mock.patch.object(e2e_eval.time, "monotonic", side_effect=_fake_mono),
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_s1,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_s2,
                autospec=True,
            ),
        ):
            report = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                cache_dir=None,
                progress=True,
                stage2_batch_size=1,
            )
            out = capsys.readouterr().out
            assert "[e2e phase1 1/3]" in out
            assert "[e2e phase2 3/3]" in out
            assert "[PERF WARNING] Phase2 rate spike on pack_a/song_3" in out
            assert "[QUALITY WARNING] Phase2 anomaly on pack_a/song_3" in out
            wd = report["perf_profile"]["live_watchdog"]
            assert wd["slow_events"] == 1
            assert wd["quality_events"] == 1

            with pytest.raises(RuntimeError, match="E2E fail-fast aborted"):
                e2e_eval.evaluate_e2e_pipeline(
                    groups,
                    onset_model=object(),
                    arrow_model=arrow_model,
                    modes=("e2e",),
                    seeds=(42,),
                    check_silence_fp=False,
                    cache_dir=None,
                    progress=True,
                    stage2_batch_size=1,
                    max_sec_per_song=1.0,
                )


def test_evaluate_e2e_superbatch_cross_song_and_onset_offload() -> None:
    """Cross-song super-batching packs same-bucket songs & matches batch_size=1 parity."""
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        t8 = [round(0.4 * (i + 1), 3) for i in range(8)]
        r8 = ["1000", "0100", "0010", "0001"] * 2
        idx = _write_temp_manifest(
            root,
            manifest_name="idx_sb.json",
            songs=[
                ("pack_a", "sb_1", [("challenge", 8, t8, r8)]),
                ("pack_a", "sb_2", [("challenge", 8, t8, r8)]),
                ("pack_a", "sb_3", [("challenge", 8, t8, r8)]),
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 20.0, 0.5, dtype=np.float64),
            downbeat_times=np.arange(0.0, 20.0, 2.0, dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )

        # Verify OnsetEnsembleModelWrapper device helper moves all member modules cleanly.
        m0 = torch.nn.Linear(2, 2)
        m1 = torch.nn.Linear(2, 2)
        ens_wrap = beat_tracking.OnsetEnsembleModelWrapper(
            models=(m0, m1), weights=(0.5, 0.5)
        )
        e2e_eval._set_onset_model_device(ens_wrap, "cpu")
        assert m0.weight.device.type == "cpu" and m1.weight.device.type == "cpu"

        seen_calls: list[dict[str, object]] = []

        def _fake_s1(
            _audio_path: str, *_args: object, **_kwargs: object
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            return {"challenge:8:0": np.asarray(t8, dtype=np.float64)}, grid

        def _fake_s2(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *,
            audio_paths: list[str] | None = None,
            preloaded_audios: list[object] | None = None,
            seeds: list[int] | None = None,
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            seen_calls.append(
                {
                    "n": len(chart_specs),
                    "audio_paths": list(audio_paths)
                    if audio_paths is not None
                    else None,
                    "preloaded_len": (
                        len(preloaded_audios) if preloaded_audios is not None else None
                    ),
                    "seeds": list(seeds) if seeds is not None else None,
                }
            )
            codes = np.array([1, 4, 16, 64] * 2, dtype=np.int64)
            return [
                (np.asarray(onsets, dtype=np.float64), codes[: len(onsets)])
                for onsets, *_ in chart_specs
            ]

        with (
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_s1,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_s2,
                autospec=True,
            ),
        ):
            rep_sb = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=ens_wrap,
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                cache_dir=None,
                stage2_batch_size=32,
            )
            assert len(seen_calls) == 1
            assert seen_calls[0]["n"] == 3
            assert len(seen_calls[0]["audio_paths"]) == 3  # type: ignore[arg-type]
            assert seen_calls[0]["preloaded_len"] == 3
            assert seen_calls[0]["seeds"] == [42, 42, 42]

            seen_calls.clear()
            rep_single = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=ens_wrap,
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                cache_dir=None,
                stage2_batch_size=1,
            )
            assert len(seen_calls) == 3
            assert rep_sb["modes"]["e2e"]["e2e_score"] == pytest.approx(
                rep_single["modes"]["e2e"]["e2e_score"]
            )


def test_resolve_grid_target_density_scales_across_tempo_octaves() -> None:
    """Target density stays exact on matched grids and scales on octave mismatches."""
    bt_280 = np.arange(0.0, 20.0, 60.0 / 280.0, dtype=np.float64)
    bt_140 = np.arange(0.0, 20.0, 60.0 / 140.0, dtype=np.float64)
    ora_280 = beat_tracking.BeatGrid(
        beat_times=bt_280, downbeat_times=bt_280[::4], bpm=280.0, tracker="oracle"
    )
    act_140 = beat_tracking.BeatGrid(
        beat_times=bt_140, downbeat_times=bt_140[::4], bpm=140.0, tracker="beat_this"
    )
    # Matched grid leaves target_density untouched.
    assert e2e_eval._resolve_grid_target_density(
        1.15, oracle_grid=ora_280, active_grid=ora_280
    ) == pytest.approx(1.15)
    # Half-tempo active grid (140 vs 280 oracle) doubles target steps per active beat.
    assert e2e_eval._resolve_grid_target_density(
        1.15, oracle_grid=ora_280, active_grid=act_140
    ) == pytest.approx(2.30)
    # Double-tempo active grid halves target steps per active beat, clamped at [0.05, 4.0].
    assert e2e_eval._resolve_grid_target_density(
        2.0, oracle_grid=act_140, active_grid=ora_280
    ) == pytest.approx(1.0)


def test_group_phase2_superbatches_bfd_and_l2048_cap() -> None:
    """Best-Fit Decreasing packs non-adjacent small songs & caps L=2048 at B=32."""

    def _mk_item(
        key: str, n_charts: int, n_onsets: int
    ) -> tuple[
        e2e_eval.E2eSongGroup,
        dict[str, beat_tracking.BeatGrid],
        dict[str, list[np.ndarray]],
    ]:
        t_seq = np.linspace(1.0, 20.0, n_onsets, dtype=np.float64)
        bt = np.arange(0.0, 21.0, 0.5, dtype=np.float64)
        grid = beat_tracking.BeatGrid(
            beat_times=bt, downbeat_times=bt[::4], bpm=120.0, tracker="oracle"
        )
        charts = tuple(
            e2e_eval.E2eChartGroundTruth(
                song_key=key,
                normalized_id=key,
                difficulty=f"d{i}",
                meter=5 + i,
                gt_times_sec=t_seq,
                gt_arrow_codes=np.ones(n_onsets, dtype=np.int64),
                n_gt_beats=max(1, int(bt.size - 1)),
                target_density=float(n_onsets) / float(max(1, int(bt.size - 1))),
                gt_beats=np.zeros(n_onsets, dtype=np.float64),
            )
            for i in range(n_charts)
        )
        song = e2e_eval.E2eSongGroup(
            song_key=key,
            normalized_id=key,
            audio_path=f"{key}.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=charts,
        )
        return (song, {"e2e": grid}, {"e2e": [t_seq for _ in charts]})

    # Non-adjacent small songs interleaved with 30-chart songs must pack tightly,
    # and L=2048 gets cap=32 on >= 7.5 GiB CUDA (vs cap=16 for > 2048).
    items = [
        _mk_item("s30_a", 5, 100),  # 5 * 3 * 2 = 30
        _mk_item("s06_a", 1, 200),  # 1 * 3 * 2 = 6
        _mk_item("s30_b", 5, 300),  # 30
        _mk_item("s06_b", 1, 400),  # 6
        _mk_item("s12_a", 2, 500),  # 12
        _mk_item("s_l2048", 5, 1200),  # 30 at L=2048
        _mk_item("s_l2560", 5, 2200),  # 30 at L=2560
    ]
    sorted_items = sorted(
        items, key=lambda it: e2e_eval._song_stage2_sort_key(it[0], it[2])
    )
    with (
        mock.patch.object(e2e_eval.torch.cuda, "is_available", return_value=True),
        mock.patch.object(
            e2e_eval.torch.cuda, "mem_get_info", return_value=(7 * 1024**3, 8 * 1024**3)
        ),
    ):
        groups = e2e_eval._group_phase2_superbatches(
            sorted_items,
            modes=("e2e", "oracle_grid", "oracle_onsets"),
            n_seeds=2,
            stage2_batch_size=0,
            device="cuda",
        )
    summary = [(bl, cap, sorted(s[0].song_key for s in sb)) for bl, cap, sb in groups]
    assert summary == [
        (1024, 32, ["s30_a"]),
        (1024, 32, ["s30_b"]),
        (1024, 32, ["s06_a", "s06_b", "s12_a"]),
        (2048, 32, ["s_l2048"]),
        (2560, 16, ["s_l2560"]),
    ]
