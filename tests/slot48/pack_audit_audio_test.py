from __future__ import annotations

import pathlib

import numpy as np
import pytest
import soundfile as sf

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models
from stepcovnet.slot48 import pack_audit, pack_audit_audio


def _write_wav(
    path: pathlib.Path,
    *,
    sr: int = 44100,
    duration_sec: float = 6.0,
    beat_offset_sec: float = 0.0,
    stereo: bool = False,
    include_hf: bool = True,
    silent: bool = False,
) -> None:
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    y = np.zeros_like(t)
    if not silent:
        for k in range(int(duration_sec * 2)):
            idx = int(round((k * 0.5 + beat_offset_sec) * sr))
            if 0 <= idx < y.size - 200:
                env = np.exp(-np.arange(200, dtype=np.float32) / 35.0)
                y[idx : idx + 200] += (
                    0.5
                    * env
                    * np.sin(
                        2.0
                        * np.pi
                        * 2000.0
                        * np.arange(200, dtype=np.float32)
                        / float(sr)
                    )
                )
        y += 0.15 * np.sin(2.0 * np.pi * 2000.0 * t)
        if include_hf:
            y += 0.15 * np.sin(2.0 * np.pi * 15000.0 * t)
    arr = np.stack([y, y], axis=1) if stereo else y
    sf.write(str(path), arr.astype(np.float32), sr)


def _make_pack(
    times: list[float],
    *,
    bpm: float = 120.0,
    offset_sec: float = 0.0,
    diff: str = "hard",
) -> models.ParsedSongPack:
    return models.ParsedSongPack(
        schema_version=prep_constants.SCHEMA_VERSION,
        normalized_bundle="p",
        normalized_id="s",
        source_pack_relpath="p/s",
        source_simfile="s.sm",
        metadata=models.SimfileMetadata(
            title="S",
            artist="A",
            subtitle="",
            music_filename="s.wav",
            offset_sec=offset_sec,
            initial_bpm=bpm,
            bpm_segments=[models.BpmSegment(0.0, bpm)],
            selectable=True,
            timing_segments=[models.TimingSegment(0.0, 0.0, bpm)],
        ),
        charts=[
            models.ParsedChart(
                summary=models.ChartSummary(
                    stepstype="dance-single",
                    difficulty=diff,
                    difficulty_kind="standard",
                    meter=8,
                    chart_name="",
                    credit="",
                    num_steps=len(times),
                ),
                times_sec=times,
                arrow_rows=["1000"] * len(times),
                column_codes=[64] * len(times),
            )
        ],
        default_chart_index=0,
        available_charts=[],
        audio_filename="s.wav",
        audio_source="music_tag",
        audio_resolved_relpath="s.wav",
        warnings=[],
    )


def test_fast_audio_parity_with_reference_and_stereo_branches(
    tmp_path: pathlib.Path,
) -> None:
    wav_mono = tmp_path / "itg2.wav"
    wav_stereo = tmp_path / "stereo.wav"
    wav_lowsr = tmp_path / "lowsr.wav"
    wav_lowbw = tmp_path / "lowbw.wav"
    wav_silent = tmp_path / "silent.wav"
    _write_wav(wav_mono, beat_offset_sec=0.009)
    _write_wav(wav_stereo, beat_offset_sec=0.009, stereo=True)
    _write_wav(wav_lowsr, sr=22050, include_hf=False)
    _write_wav(wav_lowbw, include_hf=False)
    _write_wav(wav_silent, silent=True)

    pack = _make_pack([0.5 * k for k in range(1, 11)])
    ref_sr, ref_db, ref_ok = pack_audit.audit_audio_bandwidth(wav_mono)
    ref_flux = pack_audit.estimate_song_flux_peak_ms(wav_mono, pack)
    assert ref_flux is not None

    fast_mono = pack_audit_audio.audit_song_audio_fast(wav_mono, pack, need_flux=True)
    assert fast_mono is not None
    f_sr, f_db, f_ok, f_flux = fast_mono
    assert f_sr == ref_sr and f_ok == ref_ok
    assert f_db == pytest.approx(ref_db, abs=0.05)
    assert f_flux is not None and f_flux == pytest.approx(ref_flux, abs=0.25)

    # Stereo flux + stereo no-flux branches
    fast_st = pack_audit_audio.audit_song_audio_fast(wav_stereo, pack, need_flux=True)
    assert fast_st is not None and fast_st[2] is True and fast_st[3] is not None
    fast_st_nofl = pack_audit_audio.audit_song_audio_fast(
        wav_stereo, pack, need_flux=False
    )
    assert (
        fast_st_nofl is not None and fast_st_nofl[2] is True and fast_st_nofl[3] is None
    )

    # Low sample rate short-circuit & low bandwidth skips flux
    assert pack_audit_audio.audit_song_audio_fast(wav_lowsr, pack, need_flux=True) == (
        22050,
        -120.0,
        False,
        None,
    )
    res_lowbw = pack_audit_audio.audit_song_audio_fast(wav_lowbw, pack, need_flux=True)
    assert res_lowbw is not None and res_lowbw[2] is False and res_lowbw[3] is None
    res_sil = pack_audit_audio.audit_song_audio_fast(wav_silent, pack, need_flux=True)
    assert res_sil is not None and res_sil[2] is False and res_sil[3] is None


def test_pack_audit_audio_edge_cases_and_fallbacks(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unreadable / missing / zero-sr / sf.read error -> returns None for librosa fallback
    pack = _make_pack([0.5 * k for k in range(1, 11)])
    assert (
        pack_audit_audio.audit_song_audio_fast(
            tmp_path / "missing.wav", pack, need_flux=True
        )
        is None
    )

    wav = tmp_path / "ok.wav"
    _write_wav(wav)

    class _ZeroSrInfo:
        samplerate = 0
        duration = 0.0

    monkeypatch.setattr(pack_audit_audio.sf, "info", lambda *_a, **_k: _ZeroSrInfo())
    assert pack_audit_audio.audit_song_audio_fast(wav, pack, need_flux=True) is None
    monkeypatch.undo()

    monkeypatch.setattr(
        pack_audit_audio.sf,
        "read",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("decode err")),
    )
    assert pack_audit_audio.audit_song_audio_fast(wav, pack, need_flux=True) is None
    monkeypatch.undo()

    # Non-finite offset_sec / short chart / bad flux length / silent / short waveform
    assert (
        pack_audit_audio.extract_beat_times_for_flux(
            _make_pack([0.5 * k for k in range(1, 11)], offset_sec=float("nan"))
        )
        is None
    )
    assert pack_audit_audio.extract_beat_times_for_flux(_make_pack([1.0])) is None
    assert (
        pack_audit_audio.extract_beat_times_for_flux(
            _make_pack([0.5 * k for k in range(1, 11)], diff="edit")
        )
        is not None
    )
    assert (
        pack_audit_audio.compute_peak_from_flux(
            np.zeros(4),
            np.arange(4, dtype=np.float64),
            np.arange(10, dtype=np.float64),
            hop_sec=0.003,
        )
        is None
    )
    assert pack_audit_audio.compute_bandwidth_from_waveform(
        np.zeros(100, dtype=np.float32), src_sr=44100, loaded_sr=44100
    ) == (44100, -120.0, False)
    assert pack_audit_audio.compute_bandwidth_from_waveform(
        np.ones(4096, dtype=np.float32), src_sr=44100, loaded_sr=16000
    ) == (44100, -120.0, False)
    bt = np.arange(10, dtype=np.float64) * 0.5
    assert (
        pack_audit_audio.compute_flux_peak_from_waveform(
            np.zeros(100, dtype=np.float32), 44100, bt
        )
        is None
    )
    assert (
        pack_audit_audio.compute_flux_peak_from_waveform(
            np.zeros(4096, dtype=np.float32), 44100, bt
        )
        is None
    )
    # Near-silent DC waveform where all mel_sum == 0 hits pos.any() == False branch
    assert (
        pack_audit_audio.compute_flux_peak_from_waveform(
            np.full(4096, 1e-6, dtype=np.float32), 44100, bt
        )
        is None
    )
    # Finite float32 spike >= 1e20 overflows pow(2) -> must return None (never NaN!)
    spike = np.zeros(44100 * 6, dtype=np.float32)
    spike[1000] = 1e20
    assert pack_audit_audio.compute_flux_peak_from_waveform(spike, 44100, bt) is None
    assert pack_audit_audio.compute_flux_peak_from_waveform(spike, 0, bt) is None
    # All-NaN flux and non-finite hop_sec must return None
    assert (
        pack_audit_audio.compute_peak_from_flux(
            np.full(64, np.nan),
            np.arange(64, dtype=np.float64) * 0.003,
            bt,
            hop_sec=0.003,
        )
        is None
    )
    assert (
        pack_audit_audio.compute_peak_from_flux(
            np.ones(64), np.arange(64, dtype=np.float64) * 0.003, bt, hop_sec=0.0
        )
        is None
    )
    # Non-finite probe_duration_sec and inf info.duration handled without OverflowError
    assert (
        pack_audit_audio.audit_song_audio_fast(
            wav, pack, need_flux=True, probe_duration_sec=float("nan")
        )
        is None
    )

    class _InfDurInfo:
        samplerate = 44100
        duration = float("inf")

    monkeypatch.setattr(pack_audit_audio.sf, "info", lambda *_a, **_k: _InfDurInfo())
    res_inf = pack_audit_audio.audit_song_audio_fast(wav, pack, need_flux=True)
    assert res_inf is not None and res_inf[2] is True
    monkeypatch.undo()
    # Non-finite timing_segment start_time_sec returns None
    bad_seg_pack = _make_pack([0.5 * k for k in range(1, 11)])
    bad_seg_pack.metadata.timing_segments[0].start_time_sec = float("inf")
    assert pack_audit_audio.extract_beat_times_for_flux(bad_seg_pack) is None
