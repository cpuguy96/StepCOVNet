from __future__ import annotations

import inspect

from stepcovnet.stage1.inference import predict_audio, predict_mert


def test_predict_mert_and_audio_entrypoints_exposed() -> None:
    assert callable(predict_mert.predict_itgpt_onsets_for_mert)
    assert callable(predict_audio.predict_itgpt_onsets_from_audio)
    assert callable(predict_audio.predict_itgpt_pack_from_audio)
    sig = inspect.signature(predict_mert.predict_itgpt_onsets_for_mert)
    assert "beat_mert" in sig.parameters
    assert "out_jump_probs" in sig.parameters
