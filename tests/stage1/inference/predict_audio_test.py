from __future__ import annotations

import inspect

from stepcovnet.stage1.inference import predict_audio


def test_predict_audio_pack_signature_supports_difficulty_pack() -> None:
    sig = inspect.signature(predict_audio.predict_itgpt_pack_from_audio)
    assert "difficulties" in sig.parameters
    assert "s1_riff_boost" in sig.parameters
    assert "s1_vocal_boost" in sig.parameters
