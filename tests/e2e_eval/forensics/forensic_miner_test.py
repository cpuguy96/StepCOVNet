from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from stepcovnet import beat_tracking
from stepcovnet.core import ood_firewall
from stepcovnet.e2e_eval import dataset, stage1_cache
from stepcovnet.e2e_eval.forensics import forensic_miner


def _write_json(path: pathlib.Path, payload: dict[str, object]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _chart_pack(
    *,
    bundle: str,
    song_id: str,
    bpm: float,
    diff: str,
    meter: int,
    times_sec: np.ndarray,
    arrow_rows: list[str],
) -> dict[str, object]:
    n = int(times_sec.size)
    return {
        "schema_version": 1,
        "normalized_bundle": bundle,
        "normalized_id": song_id,
        "source_pack_relpath": bundle,
        "source_simfile": f"{song_id}.sm",
        "metadata": {
            "title": song_id,
            "artist": "Test",
            "subtitle": "",
            "music_filename": f"{song_id}.ogg",
            "offset_sec": 0.0,
            "initial_bpm": bpm,
            "bpm_segments": [{"start_beat": 0.0, "bpm": bpm}],
            "selectable": True,
            "timing_segments": [{"start_beat": 0.0, "start_time_sec": 0.0, "bpm": bpm}],
        },
        "charts": [
            {
                "summary": {
                    "stepstype": "dance-single",
                    "difficulty": diff,
                    "difficulty_kind": "standard",
                    "meter": meter,
                    "chart_name": "",
                    "credit": "",
                    "num_steps": n,
                },
                "times_sec": times_sec.tolist(),
                "arrow_rows": arrow_rows,
                "column_codes": [1] * n,
            }
        ],
        "default_chart_index": 0,
        "available_charts": [],
        "audio_filename": f"{song_id}.ogg",
        "audio_source": "test",
        "audio_resolved_relpath": f"{bundle}/{song_id}/{song_id}.ogg",
        "warnings": [],
    }


def _build_synthetic_id_fixture(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    data_dir = tmp_path / "data" / "id_pack"
    specs = [
        # Song A: 80 BPM, sparse beginner (eff_td < 0.40) -> 16 steps over 60 s.
        ("song_slow_beg", 80.0, "beginner", 2, np.linspace(1.0, 60.0, 16)),
        # Song B: 180 BPM, dense challenge (eff_td >= 2.80) -> 180 steps over 20 s.
        ("song_fast_chal", 180.0, "challenge", 13, np.linspace(0.5, 20.0, 180)),
        # Song C: 140 BPM, medium -> 60 steps over 25.7 s.
        ("song_mid_good", 140.0, "medium", 7, np.linspace(0.5, 25.7, 60)),
    ]
    entries: list[dict[str, object]] = []
    for idx, (sid, bpm, diff, meter, ts) in enumerate(specs):
        rel = f"itl_pack/{sid}/{sid}.chart.json"
        rows = ["1000"] * int(ts.size)
        _write_json(
            data_dir / rel,
            _chart_pack(
                bundle="itl_pack",
                song_id=sid,
                bpm=bpm,
                diff=diff,
                meter=meter,
                times_sec=ts,
                arrow_rows=rows,
            ),
        )
        entries.append(
            {
                "split": "val",
                "normalized_bundle": "itl_pack",
                "normalized_id": sid,
                "chart_index": 0,
                "output_relpath": f"itl_pack/{sid}",
                "difficulty": diff,
                "meter": meter,
                "num_steps": int(ts.size),
                "audio_relpath": f"itl_pack/{sid}/{sid}.ogg",
                "chart_relpath": rel,
            }
        )
        _ = idx
    idx_path = _write_json(
        data_dir / "training_index.json",
        {
            "schema_version": 1,
            "output_dir": str(data_dir),
            "split_policy": "stratified_song_v1",
            "split_seed": 42,
            "val_fraction": 0.2,
            "created_at": "2026-12-18T00:00:00Z",
            "counts": {
                "songs": {"train": 0, "val": len(entries)},
                "rows": {"train": 0, "val": len(entries)},
            },
            "entries": entries,
        },
    )

    groups = dataset.load_e2e_song_groups(
        training_index_paths=[str(idx_path)], split="val"
    )
    song_a = next(g for g in groups if g.song_key == "itl_pack/song_slow_beg")
    cache_dir = tmp_path / "experiments" / "e2e" / "_s1_cache"
    cache = stage1_cache.E2eStage1Cache(cache_dir, onset_fingerprint="fp_test")
    beat_times = np.arange(0.0, 62.0, 0.75, dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=beat_times[::4],
        bpm=80.0,
        tracker="auto",
    )
    cache.save_grid(
        song_key=song_a.song_key,
        beat_mode="e2e",
        beat_tracker="auto",
        snap_beats=True,
        grid=grid,
    )
    ch_a = song_a.charts[0]
    cache.save_onsets(
        ch_a.gt_times_sec + 0.25,
        song_key=song_a.song_key,
        difficulty=ch_a.difficulty,
        meter=ch_a.meter,
        target_density=ch_a.target_density,
        beat_mode="e2e",
        beat_times=beat_times,
    )

    eval_path = _write_json(
        tmp_path / "experiments" / "e2e" / "eval_e2e_allpad.json",
        {
            "run_name": "id_test_allpad",
            "n_songs": 3,
            "n_charts": 4,
            "metadata": {
                "training_index_paths": ["data/id_pack/training_index.json"],
                "split": "val",
                "exclude_bundles": [],
                "exclude_difficulties": [],
            },
            "decoding": {"beat_tracker": "auto", "snap_beats": True, "threshold": 0.5},
            "modes": {
                "e2e": {
                    "per_song": {
                        "itl_pack/song_slow_beg": {
                            "n_charts": 1,
                            "e2e_score": 0.70,
                            "ev_f1_20ms": 0.65,
                            "ev_f1_50ms": 0.70,
                            "density_ratio": 0.80,
                            "matched_note_kind_acc": 0.90,
                            "fast_jack_rate": 0.0,
                            "doublestep_rate": 0.0,
                            "n_violations": 0,
                        },
                        "itl_pack/song_fast_chal": {
                            "n_charts": 2,
                            "e2e_score": 0.80,
                            "ev_f1_20ms": 0.78,
                            "ev_f1_50ms": 0.80,
                            "density_ratio": 0.86,
                            "matched_note_kind_acc": 0.72,
                            "fast_jack_rate": 0.02,
                            "doublestep_rate": 0.0,
                            "n_violations": 0,
                        },
                        "itl_pack/song_mid_good": {
                            "n_charts": 1,
                            "e2e_score": 0.95,
                            "ev_f1_20ms": 0.94,
                            "ev_f1_50ms": 0.95,
                            "density_ratio": 1.00,
                            "matched_note_kind_acc": 0.90,
                            "fast_jack_rate": 0.0,
                            "doublestep_rate": 0.0,
                            "n_violations": 0,
                        },
                    },
                    "by_difficulty": {
                        "beginner": {
                            "n_charts": 1,
                            "ev_f1_20ms": 0.65,
                            "density_ratio": 0.80,
                            "matched_note_kind_acc": 0.90,
                            "fast_jack_rate": 0.0,
                        },
                        "challenge": {
                            "n_charts": 2,
                            "ev_f1_20ms": 0.78,
                            "density_ratio": 0.86,
                            "matched_note_kind_acc": 0.72,
                            "fast_jack_rate": 0.02,
                        },
                        "medium": {
                            "n_charts": 1,
                            "ev_f1_20ms": 0.94,
                            "density_ratio": 1.00,
                            "matched_note_kind_acc": 0.90,
                            "fast_jack_rate": 0.0,
                        },
                    },
                }
            },
        },
    )
    return eval_path, cache_dir, tmp_path


@pytest.mark.parametrize(
    ("eff_td", "expected"),
    [
        (None, "unknown"),
        (-0.5, "unknown"),
        (0.25, "<0.40"),
        (0.50, "0.40-0.80"),
        (1.00, "0.80-1.30"),
        (1.60, "1.30-2.00"),
        (2.40, "2.00-2.80"),
        (3.10, ">=2.80"),
    ],
)
def test_eff_td_bin_label(eff_td: float | None, expected: str) -> None:
    assert forensic_miner.eff_td_bin_label(eff_td) == expected


@pytest.mark.parametrize(
    ("bpm", "expected"),
    [
        (None, "unknown"),
        (0.0, "unknown"),
        (82.0, "<95"),
        (110.0, "95-125"),
        (140.0, "125-155"),
        (170.0, "155-185"),
        (196.0, ">=185"),
    ],
)
def test_bpm_regime_label(bpm: float | None, expected: str) -> None:
    assert forensic_miner.bpm_regime_label(bpm) == expected


def test_classify_deficit_type_covers_all_buckets() -> None:
    assert (
        forensic_miner.classify_deficit_type(
            {"s1_median_dt_ms": 250.0, "ev_f1_20ms": 0.8}
        )
        == "phrase_timing_error"
    )
    assert (
        forensic_miner.classify_deficit_type({"ev_f1_20ms": 0.70, "ev_f1_50ms": 0.82})
        == "phrase_timing_error"
    )
    assert (
        forensic_miner.classify_deficit_type({"density_ratio": 0.82}) == "density_under"
    )
    assert (
        forensic_miner.classify_deficit_type({"density_ratio": 1.18}) == "density_over"
    )
    assert (
        forensic_miner.classify_deficit_type({"matched_note_kind_acc": 0.70})
        == "hold_jump_kind_deficit"
    )
    assert (
        forensic_miner.classify_deficit_type({"fast_jack_rate": 0.08})
        == "playability_jack"
    )
    assert (
        forensic_miner.classify_deficit_type(
            {
                "s1_median_dt_ms": 0.0,
                "s1_p90_abs_dt_ms": 300.0,
                "ev_f1_20ms": 0.75,
                "ev_f1_50ms": 0.75,
            }
        )
        == "onset_recall_precision"
    )
    assert (
        forensic_miner.classify_deficit_type({"ev_f1_20ms": 0.75})
        == "onset_recall_precision"
    )
    assert (
        forensic_miner.classify_deficit_type(
            {"ev_f1_20ms": 0.90, "density_ratio": 1.0, "matched_note_kind_acc": 0.90}
        )
        == "style_gap"
    )


def test_mine_e2e_forensics_enriches_cache_and_computes_exact_headroom(
    tmp_path: pathlib.Path,
) -> None:
    eval_path, cache_dir, data_root = _build_synthetic_id_fixture(tmp_path)
    report = forensic_miner.mine_e2e_forensics(
        [eval_path],
        s1_cache_dir=cache_dir,
        data_root=data_root,
        bottom_k=50,
        ceiling_quantile=0.90,
        onset_fingerprint="fp_test",
    )
    assert report["schema_version"] == 1
    assert report["bottom_k"] == 3
    assert report["s1_cache"]["enabled"] is True
    assert report["s1_cache"]["grid_hits"] == 1
    assert report["s1_cache"]["onset_hits"] == 1

    summary = report["corpus_summary"]
    assert summary["median_e2e_score"] == pytest.approx(0.80)
    assert summary["ceiling_e2e_score"] == pytest.approx(0.95)
    assert summary["mean_e2e_score"] == pytest.approx((0.70 + 1.60 + 0.95) / 4.0)

    by_id = {c["cluster_id"]: c for c in report["clusters"]}
    assert "eff_td_bin:<0.40" in by_id
    assert by_id["eff_td_bin:<0.40"]["headroom_to_median_bps"] == pytest.approx(250.0)
    assert by_id["eff_td_bin:<0.40"]["headroom_to_ceiling_bps"] == pytest.approx(625.0)
    assert "deficit_type:phrase_timing_error" in by_id
    assert "eff_td_bin:>=2.80" in by_id
    assert by_id["eff_td_bin:>=2.80"]["headroom_to_ceiling_bps"] == pytest.approx(750.0)
    assert "bpm_regime:155-185" in by_id
    headrooms = [c["headroom_to_ceiling_bps"] for c in report["clusters"]]
    assert headrooms == sorted(headrooms, reverse=True)

    json_out = tmp_path / "out" / "forensic_targets.json"
    md_out = tmp_path / "out" / "forensic_targets.md"
    written_json, written_md = forensic_miner.write_forensic_outputs(
        report, json_out=json_out, md_out=md_out, top_n=5
    )
    assert json.loads(written_json.read_text(encoding="utf-8"))["schema_version"] == 1
    md_text = written_md.read_text(encoding="utf-8")
    assert "## Top Headroom Clusters" in md_text
    assert "## Difficulty Slices" in md_text


def test_mine_e2e_forensics_rejects_blind_ood_and_bad_args(
    tmp_path: pathlib.Path,
) -> None:
    ood_eval = _write_json(
        tmp_path / "eval_e2e_cute.json",
        {"run_name": "cute_test", "modes": {"e2e": {"per_song": {}}}},
    )
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        forensic_miner.mine_e2e_forensics([ood_eval])

    disguised_ood = _write_json(
        tmp_path / "eval_e2e_innocent.json",
        {
            "run_name": "champ_ood_multigenre",
            "modes": {"e2e": {"per_song": {"a/b": {"e2e_score": 0.5}}}},
        },
    )
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        forensic_miner.mine_e2e_forensics([disguised_ood])

    with pytest.raises(ValueError, match="at least one"):
        forensic_miner.mine_e2e_forensics([])
    with pytest.raises(ValueError, match="bottom_k"):
        forensic_miner.mine_e2e_forensics([disguised_ood], bottom_k=0)
    with pytest.raises(ValueError, match="ceiling_quantile"):
        forensic_miner.mine_e2e_forensics([disguised_ood], ceiling_quantile=1.5)


def test_mine_e2e_forensics_empty_records_zero_weights_and_no_diff_slices(
    tmp_path: pathlib.Path,
) -> None:
    empty_eval = _write_json(
        tmp_path / "eval_e2e_empty.json",
        {"run_name": "empty_id", "modes": {"e2e": {"per_song": {}}}},
    )
    with pytest.raises(ValueError, match="No song or chart records"):
        forensic_miner.mine_e2e_forensics([empty_eval])

    zero_w_eval = _write_json(
        tmp_path / "eval_e2e_zero.json",
        {
            "run_name": "zero_w_id",
            "modes": {
                "e2e": {
                    "per_song": {
                        "itl_pack/s0": {
                            "n_charts": 0,
                            "e2e_score": 0.5,
                            "ev_f1_20ms": 0.5,
                            "density_ratio": 1.0,
                            "matched_note_kind_acc": 0.8,
                        }
                    },
                    "by_difficulty": {"bad": "not-a-dict", "easy": {"n_charts": 0}},
                }
            },
        },
    )
    report = forensic_miner.mine_e2e_forensics([zero_w_eval])
    assert report["difficulty_slices"] == []
    md = forensic_miner.format_forensic_markdown(report)
    assert "## Difficulty Slices" not in md
