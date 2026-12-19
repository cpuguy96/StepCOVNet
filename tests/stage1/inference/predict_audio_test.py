from __future__ import annotations

import inspect

from stepcovnet.stage1.inference import predict_audio


def test_predict_audio_pack_signature_supports_difficulty_pack() -> None:
    sig = inspect.signature(predict_audio.predict_itgpt_pack_from_audio)
    assert "difficulties" in sig.parameters
    assert "s1_riff_boost" in sig.parameters
    assert "s1_vocal_boost" in sig.parameters


def test_predict_itgpt_onsets_from_audio_forwards_out_jump_probs() -> None:
    from unittest import mock

    import numpy as np

    from stepcovnet.beat_tracking import beat_grid
    from stepcovnet.stage1.models.families import conformer_families

    grid = beat_grid.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.arange(0.0, 4.0, 2.0, dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    model = conformer_families.Stage1BiGLAConformer(
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_skip=8,
        conformer_interval=2,
        gla_chunk_size=4,
        n_frames_per_beat=24,
        feature_dim=8,
        hold_event_head=True,
        jump_event_head=True,
        dropout_rate=0.0,
        drop_path_rate=0.0,
    ).eval()
    fake_mert = np.zeros((1000, 8), dtype=np.float32)
    out_jump: dict[str, np.ndarray] = {}

    def _fake_slots(_model, synth_chart, **_kwargs) -> np.ndarray:
        probs = np.zeros((synth_chart.n_beats, 48), dtype=np.float32)
        probs[0, 0] = 0.9
        probs[2, 0] = 0.9
        return probs

    with (
        mock.patch.object(
            predict_audio.audio_cache,
            "load_or_extract_mert_for_audio",
            return_value=fake_mert,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.inference.load_or_extract_mert_for_audio",
            return_value=fake_mert,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.predict_mert.ensemble.itgpt_eval,
            "predict_chart_slots",
            side_effect=_fake_slots,
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.predict_mert.ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            autospec=True,
        ) as mock_pred,
    ):

        def _side_effect(_m, charts, **kwargs):
            out_aux = kwargs.get("out_aux")
            if out_aux is not None:
                out_aux["jump_probs"] = [
                    np.full((c.n_beats, 48), 0.77, dtype=np.float32) for c in charts
                ]
            return ([_fake_slots(_m, c) for c in charts], None, None)

        mock_pred.side_effect = _side_effect
        onsets, _ = predict_audio.predict_itgpt_onsets_from_audio(
            "nonexistent.wav",
            model,
            beat_grid=grid,
            device="cpu",
            filter_silence=False,
            out_jump_probs=out_jump,
        )
    assert onsets.size == 2
    assert "jump_probs" in out_jump
    np.testing.assert_allclose(
        out_jump["jump_probs"], np.array([0.77, 0.77], dtype=np.float32)
    )
