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


def _tone_and_impulse(
    sr: int = 22050, dur: float = 1.0, freq: float = 440.0
) -> np.ndarray:
    n = int(round(sr * dur))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    harm = 0.35 * np.sin(2.0 * np.pi * freq * t)
    perc = np.zeros_like(t)
    for idx in range(0, n, sr // 4):
        end = min(n, idx + 40)
        perc[idx:end] = 0.55 * np.hanning(max(1, end - idx))
    return (harm + perc).astype(np.float32)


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
            _make_song(
                f"final_data/ap_{i:02d}", bpm=100.0 + i * 8.0, density=2.0 + i * 0.4
            )
            for i in range(12)
        ]
        + [
            _make_song(
                f"multigenre/mg_{i:02d}", bpm=105.0 + i * 8.0, density=2.2 + i * 0.4
            )
            for i in range(12)
        ]
        + [_make_song(f"other/ot_{i:02d}", bpm=130.0, density=3.5) for i in range(4)]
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


def test_tempo_stretch_scales_duration_and_gt_inverse_rate() -> None:
    sr = 22050
    wav = _tone_and_impulse(sr=sr, dur=0.5)
    fast, scale_fast = adversarial_audio.apply_tempo_stretch(wav, sr, rate=1.03)
    slow, scale_slow = adversarial_audio.apply_tempo_stretch(wav, sr, rate=0.97)
    assert scale_fast == pytest.approx(1.0 / 1.03)
    assert scale_slow == pytest.approx(1.0 / 0.97)
    assert fast.shape == (int(round(len(wav) / 1.03)),)
    assert slow.shape == (int(round(len(wav) / 0.97)),)
    ident, sc_id = adversarial_audio.apply_tempo_stretch(wav, sr, rate=1.0)
    assert sc_id == 1.0
    assert np.allclose(ident, wav)
    stereo = np.stack([wav, wav * 0.5], axis=0)
    st_out, _ = adversarial_audio.apply_tempo_stretch(stereo, sr, rate=1.03)
    assert st_out.shape == (2, fast.shape[0])
    with pytest.raises(ValueError):
        adversarial_audio.apply_tempo_stretch(wav, sr, rate=0.0)


def test_pitch_shift_preserves_length_and_moves_spectral_peak() -> None:
    sr = 22050
    n = sr
    t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    up = adversarial_audio.apply_pitch_shift(sine, sr, n_steps=2.0)
    dn = adversarial_audio.apply_pitch_shift(sine, sr, n_steps=-2.0)
    assert up.shape == sine.shape
    assert dn.shape == sine.shape
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    peak_up = freqs[int(np.argmax(np.abs(np.fft.rfft(up))))]
    peak_dn = freqs[int(np.argmax(np.abs(np.fft.rfft(dn))))]
    assert peak_up == pytest.approx(440.0 * (2.0 ** (2.0 / 12.0)), rel=0.02)
    assert peak_dn == pytest.approx(440.0 * (2.0 ** (-2.0 / 12.0)), rel=0.02)
    assert np.allclose(adversarial_audio.apply_pitch_shift(sine, sr, n_steps=0.0), sine)
    short = sine[:512]
    assert adversarial_audio.apply_pitch_shift(short, sr, n_steps=2.0).shape == (512,)
    with pytest.raises(ValueError):
        adversarial_audio.apply_pitch_shift(sine, 0, n_steps=2.0)


def test_sync_jitter_matches_itg2_null_shift_convention() -> None:
    sr = 22050
    wav = np.zeros(sr, dtype=np.float32)
    impulse_idx = 5000
    wav[impulse_idx] = 0.9
    delayed, shift_pos = adversarial_audio.apply_sync_jitter(wav, sr, shift_ms=9.0)
    early, shift_neg = adversarial_audio.apply_sync_jitter(wav, sr, shift_ms=-9.0)
    expected_samples = int(round(0.009 * sr))
    assert shift_pos == pytest.approx(expected_samples / sr)
    assert shift_neg == pytest.approx(-expected_samples / sr)
    assert int(np.argmax(np.abs(delayed))) == impulse_idx + expected_samples
    assert int(np.argmax(np.abs(early))) == impulse_idx - expected_samples
    noop, shift_zero = adversarial_audio.apply_sync_jitter(wav, sr, shift_ms=0.0)
    assert shift_zero == 0.0
    assert np.allclose(noop, wav)
    with pytest.raises(ValueError):
        adversarial_audio.apply_sync_jitter(wav, -1, shift_ms=9.0)


def test_bitrate_bandlimit_attenuates_highs_and_is_seeded() -> None:
    sr = 22050
    t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    low = 0.3 * np.sin(2.0 * np.pi * 400.0 * t)
    high = 0.3 * np.sin(2.0 * np.pi * 9500.0 * t)
    mixed = low + high
    out1 = adversarial_audio.apply_bitrate_bandlimit(
        mixed, sr, cutoff_hz=4000.0, quant_bits=10, noise_db=-54.0, seed=123
    )
    out2 = adversarial_audio.apply_bitrate_bandlimit(
        mixed, sr, cutoff_hz=4000.0, quant_bits=10, noise_db=-54.0, seed=123
    )
    out3 = adversarial_audio.apply_bitrate_bandlimit(
        mixed, sr, cutoff_hz=4000.0, quant_bits=10, noise_db=-54.0, seed=456
    )
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, out3)
    freqs = np.fft.rfftfreq(len(mixed), 1.0 / sr)
    spec_in = np.abs(np.fft.rfft(mixed))
    spec_out = np.abs(np.fft.rfft(out1))
    assert (
        spec_out[np.argmin(np.abs(freqs - 9500.0))]
        < 0.2 * spec_in[np.argmin(np.abs(freqs - 9500.0))]
    )
    assert adversarial_audio.apply_bitrate_bandlimit(mixed[:10], sr).shape == (10,)
    with pytest.raises(ValueError):
        adversarial_audio.apply_bitrate_bandlimit(mixed, sr, quant_bits=2)


def test_stem_balance_tilts_harmonic_vs_percussive_energy() -> None:
    sr = 22050
    wav = _tone_and_impulse(sr=sr, dur=1.0, freq=440.0)
    harm_up = adversarial_audio.apply_stem_balance(
        wav, sr, harmonic_gain_db=6.0, percussive_gain_db=-6.0
    )
    perc_up = adversarial_audio.apply_stem_balance(
        wav, sr, harmonic_gain_db=-6.0, percussive_gain_db=6.0
    )
    assert harm_up.shape == wav.shape
    assert perc_up.shape == wav.shape
    assert float(np.sqrt(np.mean(harm_up[2000:4000] ** 2))) > float(
        np.sqrt(np.mean(perc_up[2000:4000] ** 2))
    )
    assert adversarial_audio.apply_stem_balance(wav[:32], sr).shape == (32,)
    with pytest.raises(ValueError):
        adversarial_audio.apply_stem_balance(wav, sr, kernel_size=1)


def test_transform_dispatch_song_gt_and_shape_safety() -> None:
    song = _make_song("final_data/a", bpm=120.0)
    moved = adversarial_audio.transform_song_group(
        song, time_scale=1.0 / 1.03, time_shift_sec=0.009, audio_path="tmp.wav"
    )
    assert moved.audio_path == "tmp.wav"
    assert moved.gt_bpm == pytest.approx(120.0 * 1.03)
    assert moved.oracle_grid.bpm == pytest.approx(120.0 * 1.03)
    np.testing.assert_allclose(
        moved.charts[0].gt_times_sec,
        song.charts[0].gt_times_sec / 1.03 + 0.009,
    )
    np.testing.assert_array_equal(
        moved.charts[0].gt_arrow_codes, song.charts[0].gt_arrow_codes
    )
    with pytest.raises(ValueError):
        adversarial_audio.transform_song_group(song, time_scale=0.0)
    with pytest.raises(ValueError, match="Unsupported transform family"):
        adversarial_audio.apply_audio_transform(
            np.zeros(64, dtype=np.float32),
            22050,
            adversarial_audio.AudioTransformSpec("bad", "unknown", {}),
        )
    with pytest.raises(ValueError, match="1D or 2D"):
        adversarial_audio.apply_sync_jitter(
            np.zeros((1, 2, 3), dtype=np.float32), 22050, shift_ms=9.0
        )


def test_scorer_extract_metrics_and_markdown_rendering() -> None:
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
    assert len(bad["breaches"]) == 4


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
        sf.write(str(wav_path), _tone_and_impulse(sr=22050, dur=0.5), 22050)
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
