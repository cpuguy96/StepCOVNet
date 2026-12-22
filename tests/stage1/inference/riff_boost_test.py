import types
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import BeatGrid
from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import riff_boost


def _make_grid(n_beats: int = 8, bpm: float = 120.0) -> BeatGrid:
    beat_times = np.arange(n_beats, dtype=np.float64) * (60.0 / bpm)
    return BeatGrid(
        beat_times=beat_times,
        downbeat_times=beat_times[::4],
        bpm=float(bpm),
        tracker="librosa",
    )


class _ToyDualDensityModel(torch.nn.Module):
    """Toy placement model whose slot activation increases with density conditioning."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("_dummy", torch.zeros(1))
        self.n_frames_per_beat = 4
        self.max_beats = 64
        self.difficulty_source = "density"
        self.config = types.SimpleNamespace(
            n_frames_per_beat=4,
            max_beats=64,
            mert_dim=8,
            difficulty_source="density",
            use_transient=False,
            use_stems48=False,
            use_beat_this_act=False,
            hold_event_end_active_loss_weight=0.0,
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        audio = inputs["audio"]
        difficulty = inputs["difficulty"]
        b, t = int(audio.shape[0]), int(audio.shape[1])
        probs = torch.zeros((b, t, 48), dtype=torch.float32, device=audio.device)
        # Base steady quarter-note beat on slot 0 for beats 0..7
        probs[:, :, 0] = 0.95
        # Riff 16th slots on beats 4..5 trigger only strongly under elevated density
        for bi in range(b):
            d_val = float(difficulty[bi].reshape(-1)[0].item())
            if d_val >= 2.2:
                probs[bi, 4:6, 12] = 0.88
                probs[bi, 4:6, 24] = 0.88
                probs[bi, 4:6, 36] = 0.88
            else:
                probs[bi, 4:6, 12] = 0.42
                probs[bi, 4:6, 24] = 0.22
                probs[bi, 4:6, 36] = 0.22
        return probs


def test_public_only_all_exports() -> None:
    expected = {
        "apply_riff_boost_to_slot_probs",
        "resolve_riff_probe_density_and_meter",
        "validate_s1_riff_boost",
    }
    assert expected.issubset(set(riff_boost.__all__))
    assert expected.issubset(set(stage1_inference.__all__))


def test_validate_and_probe_resolution() -> None:
    assert riff_boost.validate_s1_riff_boost(0.0) == 0.0
    assert riff_boost.validate_s1_riff_boost(1.25) == 1.25
    with pytest.raises(ValueError, match="s1_riff_boost"):
        riff_boost.validate_s1_riff_boost(-0.1)
    with pytest.raises(ValueError, match="s1_riff_boost"):
        riff_boost.validate_s1_riff_boost(float("nan"))

    assert riff_boost.resolve_riff_probe_density_and_meter(0.45, 2) is None
    probe = riff_boost.resolve_riff_probe_density_and_meter(1.84, 11)
    assert probe == pytest.approx((3.036, 13))
    # Already at max ceiling -> returns None
    assert riff_boost.resolve_riff_probe_density_and_meter(3.2, 13) is None
    with pytest.raises(ValueError, match="shape"):
        riff_boost.apply_riff_boost_to_slot_probs(
            np.zeros((2, 48)), np.zeros((3, 48)), strength=1.0
        )


def test_dual_gate_preserves_flat_verses_and_boosts_riffs_and_breakdowns() -> None:
    base = np.array(
        [
            0.10,  # quiet noise / plain verse slot (low in both)
            0.18,  # mild elevation in high prob below hi_prob_floor -> stay suppressed
            0.22,  # strong riff 16th in high prob (0.90 >= 0.65) -> unlocked!
            0.38,  # borderline breakdown hit reinforced by high prob (0.72) -> boosted!
            0.85,  # already strong -> untouched
            0.60,  # lower in high prob -> never suppressed below base!
        ],
        dtype=np.float32,
    )
    high = np.array([0.15, 0.55, 0.90, 0.72, 0.92, 0.30], dtype=np.float32)

    noop = riff_boost.apply_riff_boost_to_slot_probs(base, high, strength=0.0)
    np.testing.assert_allclose(noop, base)

    out = riff_boost.apply_riff_boost_to_slot_probs(base, high, strength=1.0)
    assert out[0] == pytest.approx(0.10, abs=1e-6)
    assert out[1] == pytest.approx(0.18, abs=1e-6)
    assert out[2] == pytest.approx(0.90, abs=1e-5)
    assert out[3] == pytest.approx(0.6066667, abs=1e-4)
    assert out[4] >= 0.85
    assert out[5] == pytest.approx(0.60, abs=1e-6)


def test_pack_and_single_inference_apply_riff_boost_uniformly() -> None:
    grid = _make_grid(8, bpm=120.0)
    beat_mert = np.zeros((8, 4, 8), dtype=np.float32)
    presets = [
        onset_models.DifficultyPreset(
            "Beginner", 2, 0.3, allowed_slots=onset_models.SLOTS_8TH
        ),
        onset_models.DifficultyPreset(
            "Challenge", 11, 1.5, allowed_slots=onset_models.SLOTS_16TH_24TH
        ),
    ]
    model = _ToyDualDensityModel()
    with (
        mock.patch.object(
            beat_tracking.regularize,
            "estimate_beats",
            return_value=grid,
            autospec=True,
        ),
        mock.patch.object(
            onset_models,
            "prepare_beat_ssl_for_onset_model",
            return_value=(beat_mert, {4: beat_mert}, {}),
            autospec=True,
        ),
        mock.patch.object(
            onset_models,
            "extract_optional_spectral48",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            onset_models, "extract_optional_stems48", return_value=None, autospec=True
        ),
        mock.patch.object(
            onset_models,
            "extract_optional_beat_this_act",
            return_value=None,
            autospec=True,
        ),
    ):
        base_pack, _ = stage1_inference.predict_itgpt_pack_from_audio(
            "song.wav",
            model,
            difficulties=presets,
            beat_grid=grid,
            device="cpu",
            filter_silence=False,
            s1_riff_boost=0.0,
        )
        boost_pack, _ = stage1_inference.predict_itgpt_pack_from_audio(
            "song.wav",
            model,
            difficulties=presets,
            beat_grid=grid,
            device="cpu",
            filter_silence=False,
            s1_riff_boost=1.0,
        )
    # Beginner below min_base_density stays unchanged; Challenge gains riff hits!
    np.testing.assert_allclose(boost_pack["Beginner"], base_pack["Beginner"])
    assert len(base_pack["Challenge"]) == 8
    assert len(boost_pack["Challenge"]) > len(base_pack["Challenge"])

    single_base = stage1_inference.predict_itgpt_onsets_for_mert(
        "song",
        beat_mert,
        grid,
        model,
        difficulty="Challenge",
        target_density=1.5,
        meter=11,
        threshold=0.5,
        max_beats=64,
        device=torch.device("cpu"),
        align_downbeat=False,
        s1_riff_boost=0.0,
    )
    single_boost = stage1_inference.predict_itgpt_onsets_for_mert(
        "song",
        beat_mert,
        grid,
        model,
        difficulty="Challenge",
        target_density=1.5,
        meter=11,
        threshold=0.5,
        max_beats=64,
        device=torch.device("cpu"),
        align_downbeat=False,
        s1_riff_boost=1.0,
    )
    assert len(single_base) == 8
    assert len(single_boost) > len(single_base)
