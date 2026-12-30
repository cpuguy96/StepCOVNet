from __future__ import annotations

import pathlib
import subprocess
from unittest import mock

import librosa
import numpy as np
import pytest
import soundfile as sf

from stepcovnet import runtime
from stepcovnet.core import audio_io, subprocess_utils


def test_public_all_exports_and_runtime_reexports() -> None:
    assert audio_io.__all__
    for sym in audio_io.__all__:
        assert not sym.startswith("_")
        assert hasattr(audio_io, sym)
    assert runtime.load_audio is audio_io.load_audio
    assert runtime.decode_audio_ffmpeg is audio_io.decode_audio_ffmpeg
    assert runtime.probe_audio_duration is audio_io.probe_audio_duration
    assert runtime.transcode_to_wav_if_needed is audio_io.transcode_to_wav_if_needed


def test_load_audio_reads_native_wav_without_invoking_ffmpeg(
    tmp_path: pathlib.Path,
) -> None:
    wav_path = tmp_path / "tone.wav"
    sr = 22050
    t = np.linspace(0.0, 0.25, sr // 4, endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    sf.write(str(wav_path), tone, sr)

    with mock.patch.object(
        subprocess_utils,
        "run_hidden",
        side_effect=AssertionError("ffmpeg should not run on native WAV"),
        autospec=True,
    ):
        y, loaded_sr = audio_io.load_audio(wav_path, sr=16000, mono=True)
        y_off, sr_off = audio_io.load_audio(wav_path, sr=16000, mono=True, offset=0.05)
        dur = audio_io.probe_audio_duration(wav_path)
        passthrough = audio_io.transcode_to_wav_if_needed(
            wav_path, tmp_path / "unused.wav"
        )

    assert loaded_sr == 16000 and sr_off == 16000
    assert y.dtype == np.float32
    assert y.ndim == 1
    assert 3900 <= y.size <= 4100
    assert 3000 <= y_off.size <= 3300
    assert dur == pytest.approx(0.25, abs=0.02)
    assert passthrough == wav_path


def test_load_audio_falls_back_to_ffmpeg_for_m4a_mono_and_stereo(
    tmp_path: pathlib.Path,
) -> None:
    fake_m4a = tmp_path / "voice_memo.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A fake-aac-payload")

    mono_pcm = np.array([0.1, -0.2, 0.3, -0.4], dtype="<f4").tobytes()
    stereo_pcm = np.array([0.1, -0.1, 0.2, -0.2, 0.3, -0.3], dtype="<f4").tobytes()
    captured_cmds: list[list[str]] = []

    def _fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[object]:
        captured_cmds.append(list(cmd))
        if cmd[0] == "ffprobe":
            if "stream=sample_rate" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="\n48000\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="12.5\n", stderr="")
        if "-ac" in cmd and cmd[cmd.index("-ac") + 1] == "1":
            return subprocess.CompletedProcess(cmd, 0, stdout=mono_pcm, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=stereo_pcm, stderr=b"")

    with (
        mock.patch.object(
            librosa,
            "load",
            side_effect=sf.LibsndfileError(1, "Format not recognised."),
            autospec=True,
        ),
        mock.patch.object(
            subprocess_utils, "run_hidden", side_effect=_fake_run, autospec=True
        ),
    ):
        y_mono, sr_mono = audio_io.load_audio(
            fake_m4a, sr=22050, mono=True, duration=1.5
        )
        y_stereo, sr_stereo = audio_io.load_audio(fake_m4a, sr=None, mono=False)
        dur = audio_io.probe_audio_duration(fake_m4a)

    assert sr_mono == 22050
    np.testing.assert_allclose(y_mono, [0.1, -0.2, 0.3, -0.4], atol=1e-6)
    assert sr_stereo == 48000
    assert y_stereo.shape == (2, 3)
    np.testing.assert_allclose(y_stereo[0], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(y_stereo[1], [-0.1, -0.2, -0.3], atol=1e-6)
    assert dur == pytest.approx(12.5)
    ffmpeg_mono_cmd = next(
        cmd for cmd in captured_cmds if cmd[0] == "ffmpeg" and "-t" in cmd
    )
    assert "-map" in ffmpeg_mono_cmd
    assert ffmpeg_mono_cmd[ffmpeg_mono_cmd.index("-map") + 1] == "0:a:0"
    for flag in ("-vn", "-sn", "-dn"):
        assert flag in ffmpeg_mono_cmd
    assert ffmpeg_mono_cmd[ffmpeg_mono_cmd.index("-t") + 1] == "1.500000"
    assert ffmpeg_mono_cmd[ffmpeg_mono_cmd.index("-f") + 1] == "f32le"
    assert ffmpeg_mono_cmd[ffmpeg_mono_cmd.index("-acodec") + 1] == "pcm_f32le"
    assert ffmpeg_mono_cmd[ffmpeg_mono_cmd.index("-ar") + 1] == "22050"

    # Unmocked librosa.load on an unreadable .m4a bypasses deprecated audioread
    # directly via ffmpeg without emitting warnings.
    import warnings

    with (
        warnings.catch_warnings(record=True) as caught,
        mock.patch.object(
            subprocess_utils, "run_hidden", side_effect=_fake_run, autospec=True
        ),
    ):
        warnings.simplefilter("always")
        y_direct, sr_direct = audio_io.load_audio(
            fake_m4a, sr=22050, mono=True, offset=1.25, duration=1e-7
        )
    assert caught == []
    assert sr_direct == 22050
    np.testing.assert_allclose(y_direct, [0.1, -0.2, 0.3, -0.4], atol=1e-6)
    seek_cmd = captured_cmds[-1]
    assert seek_cmd[seek_cmd.index("-ss") + 1] == "1.250000"
    assert seek_cmd[seek_cmd.index("-t") + 1] == "0.000000100"

    # Leading-dash filenames resolve to absolute paths for ffmpeg, ffprobe, and transcode.
    dash_m4a = tmp_path / "-leading-dash.m4a"
    dash_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A ")
    seen_dash: list[list[str]] = []

    def _capture_dash(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[object]:
        seen_dash.append(list(cmd))
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout="44100\n", stderr="")
        if "-c:a" in cmd:
            sf.write(cmd[-1], np.zeros((256,), dtype=np.float32), 22050)
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=mono_pcm, stderr=b"")

    with mock.patch.object(
        subprocess_utils, "run_hidden", side_effect=_capture_dash, autospec=True
    ):
        audio_io.decode_audio_ffmpeg(dash_m4a, sr=None, mono=True)
        audio_io.transcode_to_wav_if_needed(dash_m4a, tmp_path / "-dash-out.wav")
    assert len(seen_dash) == 3
    assert seen_dash[0][0] == "ffprobe" and not seen_dash[0][-1].startswith("-")
    assert not seen_dash[1][seen_dash[1].index("-i") + 1].startswith("-")
    assert not seen_dash[2][seen_dash[2].index("-i") + 1].startswith("-")
    assert not seen_dash[2][-1].startswith("-")


def test_load_audio_valid_zero_frame_wav_avoids_ffmpeg_and_zero_duration(
    tmp_path: pathlib.Path,
) -> None:
    empty_wav = tmp_path / "zero_frames.wav"
    sf.write(str(empty_wav), np.empty((0,), dtype=np.float32), 22050)
    fake_m4a = tmp_path / "clip.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A ")

    with mock.patch.object(
        subprocess_utils,
        "run_hidden",
        side_effect=AssertionError("ffmpeg should not run on 0-frame WAV or dur=0"),
        autospec=True,
    ):
        y_empty, sr_empty = audio_io.load_audio(empty_wav, sr=22050, mono=True)
        passthrough = audio_io.transcode_to_wav_if_needed(
            empty_wav, tmp_path / "unused.wav"
        )
        y_z_mono, sr_z_mono = audio_io.decode_audio_ffmpeg(
            fake_m4a, sr=16000, mono=True, duration=0.0
        )
        y_z_stereo, sr_z_stereo = audio_io.decode_audio_ffmpeg(
            fake_m4a, sr=16000, mono=False, duration=0.0
        )
    assert y_empty.shape == (0,) and sr_empty == 22050
    assert passthrough == empty_wav
    assert y_z_mono.shape == (0,) and sr_z_mono == 16000
    assert y_z_stereo.shape == (2, 0) and sr_z_stereo == 16000


def test_decode_audio_ffmpeg_edge_cases_and_errors(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "does_not_exist.m4a"
    with pytest.raises(FileNotFoundError):
        audio_io.decode_audio_ffmpeg(missing, sr=22050)
    with pytest.raises(FileNotFoundError):
        audio_io.load_audio(missing, sr=22050)

    fake_m4a = tmp_path / "clip.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A ")

    with pytest.raises(ValueError, match="positive"):
        audio_io.decode_audio_ffmpeg(fake_m4a, sr=0)
    for bad_dur in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            audio_io.decode_audio_ffmpeg(fake_m4a, sr=22050, duration=bad_dur)
    for bad_off in (-0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            audio_io.decode_audio_ffmpeg(fake_m4a, sr=22050, offset=bad_off)

    # Non-finite PCM samples & trailing truncated bytes are sanitized cleanly.
    dirty_pcm = (
        np.array([0.5, float("nan"), float("inf"), -0.25], dtype="<f4").tobytes()
        + b"\x01\x02"
    )
    dirty_proc = subprocess.CompletedProcess(
        ["ffmpeg"], 0, stdout=dirty_pcm, stderr=b""
    )
    with mock.patch.object(
        subprocess_utils, "run_hidden", return_value=dirty_proc, autospec=True
    ):
        y_clean, _ = audio_io.decode_audio_ffmpeg(fake_m4a, sr=22050, mono=True)
    assert bool(np.all(np.isfinite(y_clean)))
    np.testing.assert_allclose(y_clean, [0.5, 0.0, 0.0, -0.25], atol=1e-6)

    # Mocked audioread NoBackendError falls back to ffmpeg cleanly.
    class _FakeNoBackendError(Exception):
        pass

    _FakeNoBackendError.__module__ = "audioread.exceptions"
    ok_pcm = np.array([0.2, -0.2], dtype="<f4").tobytes()
    with (
        mock.patch.object(
            librosa,
            "load",
            side_effect=_FakeNoBackendError("no backend"),
            autospec=True,
        ),
        mock.patch.object(
            subprocess_utils,
            "run_hidden",
            return_value=subprocess.CompletedProcess(
                ["ffmpeg"], 0, stdout=ok_pcm, stderr=b""
            ),
            autospec=True,
        ),
    ):
        y_ar, sr_ar = audio_io.load_audio(fake_m4a, sr=22050, mono=True)
    assert sr_ar == 22050
    np.testing.assert_allclose(y_ar, [0.2, -0.2], atol=1e-6)

    # Python 3.13 removed stdlib module error (by .name or message) falls back to ffmpeg.
    for py313_exc in (
        ModuleNotFoundError("No module named 'aifc'", name="aifc"),
        ImportError("cannot import 'audioop' on Python 3.13"),
    ):
        with (
            mock.patch.object(
                librosa,
                "load",
                side_effect=py313_exc,
                autospec=True,
            ),
            mock.patch.object(
                subprocess_utils,
                "run_hidden",
                return_value=subprocess.CompletedProcess(
                    ["ffmpeg"], 0, stdout=ok_pcm, stderr=b""
                ),
                autospec=True,
            ),
        ):
            y_py313, sr_py313 = audio_io.load_audio(fake_m4a, sr=22050, mono=True)
        assert sr_py313 == 22050
        np.testing.assert_allclose(y_py313, [0.2, -0.2], atol=1e-6)

    # Non-decode RuntimeError / ValueError / unrelated ImportError propagate directly.
    for non_decode_exc in (
        RuntimeError("soxr boom"),
        ValueError("invalid sr"),
        ImportError("cannot import unrelated_pkg"),
    ):
        with (
            mock.patch.object(
                librosa,
                "load",
                side_effect=non_decode_exc,
                autospec=True,
            ),
            mock.patch.object(
                subprocess_utils,
                "run_hidden",
                side_effect=AssertionError("ffmpeg should not mask non-decode errors"),
                autospec=True,
            ),
            pytest.raises(type(non_decode_exc)),
        ):
            audio_io.load_audio(fake_m4a, sr=22050, mono=True)

    # Empty PCM stdout returns properly shaped empty arrays.
    empty_proc = subprocess.CompletedProcess(["ffmpeg"], 0, stdout=b"", stderr=b"")
    with mock.patch.object(
        subprocess_utils, "run_hidden", return_value=empty_proc, autospec=True
    ):
        y_m, sr_m = audio_io.decode_audio_ffmpeg(fake_m4a, sr=16000, mono=True)
        y_s, sr_s = audio_io.decode_audio_ffmpeg(fake_m4a, sr=16000, mono=False)
    assert y_m.shape == (0,) and sr_m == 16000
    assert y_s.shape == (2, 0) and sr_s == 16000

    # Missing ffmpeg binary -> clear RuntimeError.
    with (
        mock.patch.object(
            subprocess_utils,
            "run_hidden",
            side_effect=FileNotFoundError("ffmpeg"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="ffmpeg is required"),
    ):
        audio_io.decode_audio_ffmpeg(fake_m4a, sr=22050)

    # Timeout -> clear RuntimeError.
    with (
        mock.patch.object(
            subprocess_utils,
            "run_hidden",
            side_effect=subprocess.TimeoutExpired(cmd="ffmpeg", timeout=5),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="Timed out decoding"),
    ):
        audio_io.decode_audio_ffmpeg(fake_m4a, sr=22050, timeout_s=5.0)

    # Non-zero exit -> clear RuntimeError including stderr detail.
    fail_proc = subprocess.CompletedProcess(
        ["ffmpeg"], 1, stdout=b"", stderr=b"moov atom not found\n"
    )
    with (
        mock.patch.object(
            subprocess_utils, "run_hidden", return_value=fail_proc, autospec=True
        ),
        pytest.raises(RuntimeError, match="moov atom not found"),
    ):
        audio_io.decode_audio_ffmpeg(fake_m4a, sr=22050)


def test_probe_helpers_handle_invalid_and_failed_ffprobe(
    tmp_path: pathlib.Path,
) -> None:
    missing = tmp_path / "missing.m4a"
    with mock.patch.object(
        subprocess_utils,
        "run_hidden",
        side_effect=AssertionError("ffprobe must not run for missing files"),
        autospec=True,
    ):
        assert audio_io.probe_audio_sample_rate(missing) is None
        assert audio_io.probe_audio_duration(missing) is None

    fake_m4a = tmp_path / "bad.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A ")

    for side_effect, return_val in (
        (OSError("missing"), None),
        (None, subprocess.CompletedProcess(["ffprobe"], 1, stdout="", stderr="")),
        (None, subprocess.CompletedProcess(["ffprobe"], 0, stdout="N/A\n", stderr="")),
        (
            None,
            subprocess.CompletedProcess(["ffprobe"], 0, stdout="0\ninf\n", stderr=""),
        ),
        (None, subprocess.CompletedProcess(["ffprobe"], 0, stdout="\n", stderr="")),
    ):
        with mock.patch.object(
            subprocess_utils,
            "run_hidden",
            side_effect=side_effect,
            return_value=return_val,
            autospec=True,
        ):
            assert audio_io.probe_audio_sample_rate(fake_m4a) is None
            assert audio_io.probe_audio_duration(fake_m4a) is None

    # Valid 0-frame WAV falls through sf.info (duration == 0.0) to ffprobe.
    zero_wav = tmp_path / "zero_dur.wav"
    sf.write(str(zero_wav), np.empty((0,), dtype=np.float32), 22050)
    with mock.patch.object(
        subprocess_utils,
        "run_hidden",
        return_value=subprocess.CompletedProcess(
            ["ffprobe"], 0, stdout="0\n", stderr=""
        ),
        autospec=True,
    ):
        assert audio_io.probe_audio_duration(zero_wav) is None


def test_transcode_to_wav_if_needed_for_m4a_and_errors(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        audio_io.transcode_to_wav_if_needed(
            tmp_path / "missing.m4a", tmp_path / "out.wav"
        )

    fake_m4a = tmp_path / "voice.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A ")
    dest_wav = tmp_path / "nested" / "decoded.wav"

    captured_transcode: list[list[str]] = []

    def _fake_transcode(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        captured_transcode.append(list(cmd))
        out_path = pathlib.Path(cmd[-1])
        sf.write(str(out_path), np.zeros((1024,), dtype=np.float32), 22050)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    with mock.patch.object(
        subprocess_utils, "run_hidden", side_effect=_fake_transcode, autospec=True
    ):
        result = audio_io.transcode_to_wav_if_needed(fake_m4a, dest_wav)
    assert result == dest_wav
    assert dest_wav.is_file()
    assert captured_transcode[0][captured_transcode[0].index("-map") + 1] == "0:a:0"
    assert captured_transcode[0][captured_transcode[0].index("-c:a") + 1] == "pcm_f32le"

    # Reject dest == src to avoid overwriting source audio in place.
    with pytest.raises(ValueError, match="must differ"):
        audio_io.transcode_to_wav_if_needed(fake_m4a, fake_m4a)

    # 0-frame WAV (>44 bytes with header metadata) is rejected and unlinked cleanly.
    empty_wav = tmp_path / "empty.wav"

    def _write_zero_frame_wav(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        out_path = pathlib.Path(cmd[-1])
        sf.write(str(out_path), np.empty((0,), dtype=np.float32), 22050)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    with (
        mock.patch.object(
            subprocess_utils,
            "run_hidden",
            side_effect=_write_zero_frame_wav,
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="empty decoded audio"),
    ):
        audio_io.transcode_to_wav_if_needed(fake_m4a, empty_wav)
    assert not empty_wav.exists()

    # Missing ffmpeg, timeout, and non-zero exit fail clearly.
    for effect, pattern in (
        (FileNotFoundError("ffmpeg"), "ffmpeg is required"),
        (subprocess.TimeoutExpired(cmd="ffmpeg", timeout=5), "Timed out transcoding"),
    ):
        with (
            mock.patch.object(
                subprocess_utils, "run_hidden", side_effect=effect, autospec=True
            ),
            pytest.raises(RuntimeError, match=pattern),
        ):
            audio_io.transcode_to_wav_if_needed(fake_m4a, tmp_path / "x.wav")

    with (
        mock.patch.object(
            subprocess_utils,
            "run_hidden",
            return_value=subprocess.CompletedProcess(
                ["ffmpeg"], 1, b"", b"invalid data"
            ),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="invalid data"),
    ):
        audio_io.transcode_to_wav_if_needed(fake_m4a, tmp_path / "y.wav")
