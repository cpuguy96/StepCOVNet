"""Beat tracker backends (Beat This! and Librosa)."""

from __future__ import annotations

import librosa
import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.core import audio_cache, constants

__all__ = [
    "beat_this_available",
    "estimate_beats_beat_this",
    "estimate_beats_librosa",
]


def beat_this_available() -> bool:
    """Check whether Beat This! inference is available.

    Returns:
        Always ``True``, since Beat This! is built into StepCOVNet with no extra
        packages.
    """
    return True


def estimate_beats_beat_this(
    audio_path: str,
    *,
    device: str | torch.device = "auto",
    checkpoint_path: str = beat_this_model.DEFAULT_CHECKPOINT,
    float16: bool | None = None,
) -> beat_grid_mod.BeatGrid:
    """Estimate beats and downbeats using the built-in Beat This! model.

    Args:
        audio_path: Path to the input audio file.
        device: Target compute device (``"auto"``, ``"cuda"``, ``"mps"``, ``"cpu"``).
        checkpoint_path: Pretrained Beat This! checkpoint identifier, URL, or
            local file path (default ``"final0"``).
        float16: Enable fp16 autocast during transformer inference (defaults to
            ``True`` on CUDA and ``False`` elsewhere).

    Returns:
        :class:`BeatGrid` populated with neural beat and downbeat timestamps.

    Raises:
        ValueError: If fewer than two beats are detected or the checkpoint
            cannot be loaded.
    """
    resolved = runtime.resolve_device(None if device == "auto" else device)
    use_fp16 = (resolved.type == "cuda") if float16 is None else bool(float16)
    phase1_cache = audio_cache.get_active_phase1_audio_cache()
    pred_fn = beat_this_model.predict_beats_from_audio
    if (
        phase1_cache is not None
        and getattr(pred_fn, "__module__", "") == beat_this_model.__name__
    ):
        waveform, sr = runtime.load_mono_audio_cached(
            str(audio_path),
            sr=beat_this_model.BEAT_THIS_SR,
            load_fn=beat_this_model.librosa.load,
        )
        beat_logits, downbeat_logits = beat_this_model.predict_logits_from_waveform(
            waveform,
            int(sr),
            checkpoint_path=checkpoint_path,
            device=resolved,
            float16=use_fp16,
        )
        if checkpoint_path == beat_this_model.DEFAULT_CHECKPOINT:
            probs = torch.sigmoid(
                torch.stack([beat_logits.float(), downbeat_logits.float()], dim=-1)
            )
            phase1_cache["beat_this_act"][str(audio_path)] = (
                probs.detach().cpu().numpy().astype(np.float32)
            )
        raw_beats, raw_downbeats = beat_this_model.postprocess_minimal(
            beat_logits,
            downbeat_logits,
            fps=beat_this_model.BEAT_THIS_FPS,
            sub_frame=True,
        )
    else:
        raw_beats, raw_downbeats = pred_fn(
            str(audio_path),
            checkpoint_path=checkpoint_path,
            device=resolved,
            float16=use_fp16,
        )
    beats = beat_grid_mod.clean_beat_times(np.asarray(raw_beats, dtype=np.float64))
    downbeats = beat_grid_mod.clean_beat_times(
        np.asarray(raw_downbeats, dtype=np.float64)
    )
    if beats.size < 2:
        raise ValueError(
            f"beat_this detected fewer than 2 beats for {audio_path!r} (got {beats.size})."
        )
    return beat_grid_mod.BeatGrid(
        beat_times=beats,
        downbeat_times=downbeats,
        bpm=beat_grid_mod.robust_bpm_from_beats(beats),
        tracker=beat_grid_mod.TRACKER_BEAT_THIS,
    )


def estimate_beats_librosa(audio_path: str) -> beat_grid_mod.BeatGrid:
    """Estimate beats from raw audio using ``librosa.beat.beat_track``.

    Args:
        audio_path: Path to the input audio file.

    Returns:
        :class:`BeatGrid` populated with ``librosa`` beat timestamps.

    Raises:
        ValueError: If tempo or beats cannot be estimated.
    """
    y, sr = beat_grid_mod.load_mono_audio_cached(audio_path, sr=constants.TARGET_SR)
    tempo, beat_times = librosa.beat.beat_track(y=y, sr=sr, units="time")
    beats = beat_grid_mod.clean_beat_times(np.asarray(beat_times, dtype=np.float64))
    tempo_f = float(np.atleast_1d(tempo)[0])
    if beats.size < 2 or not (tempo_f > 0.0 and np.isfinite(tempo_f)):
        raise ValueError(
            f"librosa could not estimate a valid beat grid for {audio_path!r}."
        )
    median_ibi = float(np.median(np.diff(beats)))
    bpm = 60.0 / max(median_ibi, 1e-6)
    return beat_grid_mod.BeatGrid(
        beat_times=beats,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=bpm,
        tracker=beat_grid_mod.TRACKER_LIBROSA,
    )
