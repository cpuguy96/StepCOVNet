from __future__ import annotations

import base64
import os
import pathlib
import time

import pytest

from deploy.modal import app as modal_app
from deploy.modal import sync_weights, validation
from stepcovnet.generator import sm_format


def test_detect_audio_extension_and_validate_payload() -> None:
    assert validation.detect_audio_extension(b"OggS\x00\x02\x00\x00") == ".ogg"
    assert validation.detect_audio_extension(b"fLaC\x00\x00\x00\x22") == ".flac"
    assert validation.detect_audio_extension(b"RIFF\x24\x00\x00\x00WAVEfmt ") == ".wav"
    assert validation.detect_audio_extension(b"ID3\x03\x00\x00\x00") == ".mp3"
    assert validation.detect_audio_extension(b"\xff\xfb\x90\x64") == ".mp3"
    assert validation.detect_audio_extension(b"\x00\x00\x00\x18ftypM4A ") == ".m4a"
    assert validation.detect_audio_extension(b"<html>not audio</html>") is None
    assert validation.detect_audio_extension(b"ab") is None

    assert validation.validate_audio_payload(b"OggS" + b"\x00" * 32) == ".ogg"
    with pytest.raises(ValueError, match="empty"):
        validation.validate_audio_payload(b"")
    with pytest.raises(ValueError, match="exceeds max limit"):
        validation.validate_audio_payload(b"OggS" + b"\x00" * 32, max_bytes=16)
    with pytest.raises(ValueError, match="Unsupported audio format"):
        validation.validate_audio_payload(b"PK\x03\x04not-audio-bytes")


def test_verify_bearer_header_constant_time() -> None:
    assert validation.verify_bearer_header("Bearer secret123", "secret123") is True
    assert validation.verify_bearer_header("Bearer wrong", "secret123") is False
    assert validation.verify_bearer_header("Basic secret123", "secret123") is False
    assert validation.verify_bearer_header("Bearer ", "secret123") is False
    assert validation.verify_bearer_header(None, "secret123") is False
    assert validation.verify_bearer_header("Bearer secret123", "") is False


def test_sweep_expired_temp_uploads_removes_only_old_files(
    tmp_path: pathlib.Path,
) -> None:
    old_file = tmp_path / "old_job.mp3"
    fresh_file = tmp_path / "fresh_job.mp3"
    old_file.write_bytes(b"ID3old")
    fresh_file.write_bytes(b"ID3fresh")

    now = time.time()
    os.utime(old_file, (now - 3600, now - 3600))
    os.utime(fresh_file, (now - 60, now - 60))

    removed = validation.sweep_expired_temp_uploads(
        tmp_path, max_age_seconds=1800, now_ts=now
    )
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()


def test_collect_fast_checkpoint_entries_reads_manifest() -> None:
    entries = sync_weights.collect_fast_checkpoint_entries()
    rels = [rel for _, rel, _ in entries]
    assert any("stage1" in r and r.endswith(".pt") for r in rels)
    assert any("configs/stage1/" in r and r.endswith(".json") for r in rels)
    assert any("stage2/" in r for r in rels)
    assert any("stage2a/" in r for r in rels)


def test_probe_audio_duration_reads_real_sample_audio() -> None:
    sample_mp3 = (
        pathlib.Path(__file__).resolve().parents[2]
        / "web"
        / "public"
        / "samples"
        / "cyberpunk-moonlight.mp3"
    )
    dur = validation.probe_audio_duration(sample_mp3)
    assert 40.0 < dur < 60.0


def test_export_web_payload_uses_real_generator_pack_art() -> None:
    sample_mp3 = (
        pathlib.Path(__file__).resolve().parents[2]
        / "web"
        / "public"
        / "samples"
        / "cyberpunk-moonlight.mp3"
    )
    output_data = sm_format.OutputData(
        title="Test Export",
        bpm=140,
        notes={
            "Challenge": [
                ("0.500", "1000"),
                ("1.000", "0100"),
                ("1.500", "0010"),
                ("2.000", "0001"),
            ]
        },
    )
    payload = modal_app._export_web_payload(
        output_data=output_data,
        audio_path=sample_mp3,
        song_title="Test Export",
        original_filename="test.mp3",
        duration_sec=48.0,
        preset_version="test-v1",
    )
    assert "#BANNER:banner.png;" in payload["sm_text"]
    assert "#BACKGROUND:bg.png;" in payload["sm_text"]
    assert payload["banner_b64"] is not None
    assert payload["background_b64"] is not None
    assert base64.b64decode(payload["banner_b64"]).startswith(b"\x89PNG")
    assert base64.b64decode(payload["background_b64"]).startswith(b"\x89PNG")


def test_probe_audio_duration_ffprobe_fallback_handles_bad_and_valid_output(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_m4a = tmp_path / "track.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A not-libsndfile")

    class _Proc:
        def __init__(self, returncode: int, stdout: str) -> None:
            self.returncode = returncode
            self.stdout = stdout

    # Valid ffprobe numeric duration
    monkeypatch.setattr(
        validation.subprocess,
        "run",
        lambda *a, **kw: _Proc(0, "142.75\n"),
    )
    assert validation.probe_audio_duration(fake_m4a) == pytest.approx(142.75)

    # Corrupt / streamless "N/A" output must raise clean UserValidationError
    monkeypatch.setattr(
        validation.subprocess,
        "run",
        lambda *a, **kw: _Proc(0, "N/A\n"),
    )
    with pytest.raises(
        validation.UserValidationError, match="Unable to decode audio duration"
    ):
        validation.probe_audio_duration(fake_m4a)

    # Hung ffprobe timeout must also raise clean UserValidationError
    def _raise_timeout(*_a: object, **_kw: object) -> object:
        raise validation.subprocess.TimeoutExpired(cmd="ffprobe", timeout=15)

    monkeypatch.setattr(validation.subprocess, "run", _raise_timeout)
    with pytest.raises(
        validation.UserValidationError, match="Unable to decode audio duration"
    ):
        validation.probe_audio_duration(fake_m4a)
