from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import librosa
import numpy as np
import soundfile as sf

from stepcovnet.core import constants, mel_onset


class MelOnsetTest(unittest.TestCase):
    def test_audio_to_spectrogram_silent_audio_is_finite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = pathlib.Path(tmp) / "silent.wav"
            sf.write(
                str(wav_path),
                np.zeros(constants.TARGET_SR, dtype=np.float32),
                constants.TARGET_SR,
            )
            spec = mel_onset.audio_to_spectrogram(str(wav_path))
            self.assertEqual(spec.shape[0], constants.N_MELS)
            self.assertTrue(np.all(np.isfinite(spec)))

    def test_onset_frame_count_avoids_full_melspectrogram_and_matches_shape(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = pathlib.Path(tmp) / "tone.wav"
            t = (
                np.arange(constants.TARGET_SR // 2, dtype=np.float32)
                / constants.TARGET_SR
            )
            sf.write(
                str(wav_path),
                0.5 * np.sin(2.0 * np.pi * 440.0 * t),
                constants.TARGET_SR,
            )
            expected_frames = int(
                mel_onset.audio_to_spectrogram(str(wav_path)).shape[1]
            )
            with mock.patch.object(
                librosa.feature,
                "melspectrogram",
                side_effect=AssertionError(
                    "onset_frame_count should not compute melspectrogram"
                ),
                autospec=True,
            ):
                count = mel_onset.onset_frame_count(str(wav_path))
            self.assertEqual(count, expected_frames)

    def test_resample_and_empty_audio_branches(self) -> None:
        tone_16k = np.sin(
            2.0 * np.pi * 440.0 * np.arange(1600, dtype=np.float32) / 16000.0
        )
        with mock.patch.object(
            librosa, "load", return_value=(tone_16k, 16000), autospec=True
        ):
            spec = mel_onset.audio_to_spectrogram("dummy.wav")
            self.assertEqual(spec.shape[0], constants.N_MELS)
            self.assertGreater(mel_onset.onset_frame_count("dummy.wav"), 0)

        empty = np.zeros((0,), dtype=np.float32)
        with mock.patch.object(
            librosa,
            "load",
            return_value=(empty, constants.TARGET_SR),
            autospec=True,
        ):
            spec_empty = mel_onset.audio_to_spectrogram("empty.wav")
            self.assertEqual(spec_empty.shape[0], constants.N_MELS)
            self.assertEqual(mel_onset.onset_frame_count("empty.wav"), 0)


if __name__ == "__main__":
    unittest.main()
