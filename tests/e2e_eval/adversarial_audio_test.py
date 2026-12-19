import dataclasses
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import adversarial_audio, runner, types


def _make_song(
    song_key: str,
    bpm: float = 120.0,
    density: float = 3.0,
    audio_path: str | None = None,
) -> types.E2eSongGroup:
    beat_times = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
    downbeat_times = np.array([0.5, 2.5], dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        bpm=bpm,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key=song_key,
        normalized_id=song_key.split("/")[-1],
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
        gt_arrow_codes=np.array([1, 2, 4, 8], dtype=np.int64),
        n_gt_beats=6,
        target_density=density,
        gt_beats=np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
    )
    return types.E2eSongGroup(
        song_key=song_key,
        normalized_id=song_key.split("/")[-1],
        audio_path=audio_path or f"in_memory://{song_key}.wav",
        oracle_grid=grid,
        gt_bpm=bpm,
        charts=(chart,),
    )


@pytest.mark.parametrize(
    "bad_suite",
    [
        "cute",
        "s1_mg_2fam_ood_cute",
        "sweet_arrows",
        "sweet_arrows_vol_3",
        "sweet3",
        "s1_canary_44k_ood_sweet3",
        "mg_ood",
        "mg_198",
        "mg198",
        "ood",
        "ood_multigenre",
        "eval_e2e_multigenre",
        "cute100",
        "ood198",
        "sweet_3",
        "sweetarrows",
        "mgood",
        "blind_mg",
        "blind_suite",
        "sweetArrows",
        "mgOod",
        "evalE2eMultigenre",
    ],
)
def test_firewall_rejects_blind_ood_suites(bad_suite: str) -> None:
    with pytest.raises(ValueError, match="Blind OOD firewall"):
        adversarial_audio.validate_id_only_suite(bad_suite)


@pytest.mark.parametrize(
    "ok_suite,ok_manifest",
    [
        ("allpad_mg_id_canary", "data/final_data/training_index.json"),
        ("mg_clean_val", "data/multigenre/training_index_clean.json"),
        ("allpad_good_mood", "data/literature_fraxtil_orig/training_index.json"),
        ("goodMoodGroove", "data/final_data/training_index.json"),
    ],
)
def test_firewall_allows_id_suites_and_manifests(
    ok_suite: str, ok_manifest: str
) -> None:
    adversarial_audio.validate_id_only_suite(
        ok_suite,
        song_groups=[_make_song("multigenre/clean_track")],
        training_index_paths=[ok_manifest],
    )


def test_firewall_rejects_blind_ood_manifest_and_song() -> None:
    with pytest.raises(ValueError, match="Blind OOD firewall"):
        adversarial_audio.validate_id_only_suite(
            "id_canary",
            training_index_paths=["data/ood_multigenre/training_index_clean.json"],
        )
    with pytest.raises(ValueError, match="Blind OOD firewall"):
        adversarial_audio.validate_id_only_suite(
            "id_canary",
            song_groups=[_make_song("fraxtil_s_cute_charts/song_a")],
        )
    with pytest.raises(ValueError, match="Blind OOD firewall"):
        adversarial_audio.validate_id_only_suite(
            "id_canary",
            song_groups=[
                _make_song(
                    "pack/song_b",
                    audio_path="/data/sweet_arrows_and_hella_steps_vol_3/b.ogg",
                )
            ],
        )


def test_select_stratified_canary_songs_balances_sources_and_is_deterministic() -> None:
    songs = (
        [
            _make_song(f"final_data/ap_{i:02d}", 100.0 + i * 8.0, 2.0 + i * 0.4)
            for i in range(12)
        ]
        + [
            _make_song(f"multigenre/mg_{i:02d}", 105.0 + i * 8.0, 2.2 + i * 0.4)
            for i in range(12)
        ]
        + [_make_song(f"other/ot_{i:02d}", 130.0, 3.5) for i in range(4)]
    )
    sel1 = adversarial_audio.select_stratified_canary_songs(songs, max_songs=16, seed=7)
    sel2 = adversarial_audio.select_stratified_canary_songs(songs, max_songs=16, seed=7)
    assert [s.song_key for s in sel1] == [s.song_key for s in sel2]
    assert len(sel1) == 16
    assert any(s.song_key.startswith("final_data/") for s in sel1)
    assert any(s.song_key.startswith("multigenre/") for s in sel1)
    assert (
        len(adversarial_audio.select_stratified_canary_songs(songs[:3], max_songs=16))
        == 3
    )
    with pytest.raises(ValueError, match="positive"):
        adversarial_audio.select_stratified_canary_songs(songs, max_songs=0)


def test_scorer_extract_metrics_and_breaches() -> None:
    nested = {
        "modes": {
            "e2e": {
                "ev_f1_20ms": 0.88,
                "matched_hold_f1": 0.75,
                "matched_jump_f1": 0.80,
                "density_ratio": 1.02,
            }
        }
    }
    base = adversarial_audio.extract_core_metrics(nested, mode="e2e")
    ok = adversarial_audio.score_transform_invariance(
        base, {**base, "ev_f1_20ms": 0.86, "density_ratio": 1.05}
    )
    assert ok["verdict"] == adversarial_audio.VERDICT_PASS
    assert ok["delta_ev20"] == pytest.approx(-0.02)
    assert ok["delta_density"] == pytest.approx(0.03)
    bad = adversarial_audio.score_transform_invariance(
        base,
        {
            "ev_f1_20ms": 0.70,
            "matched_hold_f1": 0.60,
            "matched_jump_f1": 0.65,
            "density_ratio": 1.25,
        },
    )
    assert bad["verdict"] == adversarial_audio.VERDICT_WARN
    assert len(bad["breaches"]) == 5
    assert any("invariance_score=" in b for b in bad["breaches"])


def test_run_gate_dry_run_and_warn_callback_and_temp_cleanup() -> None:
    songs, audio = adversarial_audio.build_synthetic_canary_songs(
        4, clip_sec=0.5, sample_rate=22050
    )
    report = adversarial_audio.run_adversarial_invariance_gate(
        songs, audio_by_song=audio, dry_run=True, max_songs=4
    )
    assert report["schema_version"] == 1
    assert report["firewall_checked"] is True
    assert report["synthetic_data_saved"] is False
    assert report["verdict"] == adversarial_audio.VERDICT_PASS
    assert len(report["transforms"]) == len(adversarial_audio.DEFAULT_TRANSFORM_SPECS)
    assert {t["family"] for t in report["transforms"]} == {
        "tempo_stretch",
        "pitch_shift",
        "sync_jitter",
        "bitrate_bandlimit",
        "stem_balance",
    }
    md = adversarial_audio.render_invariance_markdown(report)
    assert "Adversarial Audio Invariance Gate" in md
    assert "`PASS`" in md

    seen_shifts: list[float] = []

    def degrading_cb(
        sgs: list[types.E2eSongGroup],
        spec: adversarial_audio.AudioTransformSpec | None,
        _amap: dict[str, tuple[np.ndarray, int]],
    ) -> dict[str, float]:
        if spec is None:
            return {
                "ev_f1_20ms": 0.90,
                "matched_hold_f1": 0.80,
                "matched_jump_f1": 0.80,
                "density_ratio": 1.00,
            }
        if spec.name == "sync_plus_9ms":
            seen_shifts.append(float(sgs[0].charts[0].gt_times_sec[0]))
            return {
                "ev_f1_20ms": 0.70,
                "matched_hold_f1": 0.80,
                "matched_jump_f1": 0.80,
                "density_ratio": 1.00,
            }
        return {
            "ev_f1_20ms": 0.89,
            "matched_hold_f1": 0.79,
            "matched_jump_f1": 0.80,
            "density_ratio": 1.01,
        }

    warn_rep = adversarial_audio.run_adversarial_invariance_gate(
        songs,
        audio_by_song=audio,
        evaluator_fn=degrading_cb,
        transform_filter=["sync_jitter"],
        max_songs=4,
    )
    assert warn_rep["verdict"] == adversarial_audio.VERDICT_WARN
    assert warn_rep["worst_variant"] == "sync_plus_9ms"
    assert len(seen_shifts) == 1
    assert seen_shifts[0] > float(songs[0].charts[0].gt_times_sec[0])
    assert "## Breaches" in adversarial_audio.render_invariance_markdown(warn_rep)

    with pytest.raises(ValueError, match="No adversarial audio transforms"):
        adversarial_audio.run_adversarial_invariance_gate(
            songs, audio_by_song=audio, dry_run=True, transform_filter=["nope"]
        )
    with pytest.raises(ValueError, match="Provide evaluator_fn"):
        adversarial_audio.run_adversarial_invariance_gate(
            songs, audio_by_song=audio, dry_run=False
        )

    observed_paths: list[pathlib.Path] = []

    def fake_e2e(sgs, _onset, _arrow, **_kwargs):
        for s in sgs:
            p = pathlib.Path(s.audio_path)
            assert p.exists()
            observed_paths.append(p)
        return {
            "modes": {
                "e2e": {
                    "ev_f1_20ms": 0.90,
                    "matched_hold_f1": 0.80,
                    "matched_jump_f1": 0.80,
                    "density_ratio": 1.00,
                }
            }
        }

    with tempfile.TemporaryDirectory() as td:
        wav_path = pathlib.Path(td) / "base.wav"
        sf.write(str(wav_path), audio[songs[0].song_key][0], 22050)
        disk_song = dataclasses.replace(songs[0], audio_path=str(wav_path))
        with mock.patch.object(
            runner, "evaluate_e2e_pipeline", autospec=True, side_effect=fake_e2e
        ):
            real_rep = adversarial_audio.run_adversarial_invariance_gate(
                [disk_song],
                transform_filter=["sync_plus_9ms"],
                onset_model=object(),
                arrow_model=object(),
                clip_sec=0.4,
            )
        assert real_rep["verdict"] == adversarial_audio.VERDICT_PASS
        assert len(observed_paths) == 2
        assert observed_paths[0] == wav_path
        assert not observed_paths[1].exists()
