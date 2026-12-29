"""Beat tracker backends (Beat This!, Librosa, and steady-tempo fallback)."""

from __future__ import annotations

import librosa
import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.core import audio_cache, constants

DEFAULT_FALLBACK_BPM = 120.0
_MIN_FALLBACK_AUDIO_SEC = 0.25

__all__ = [
    "DEFAULT_FALLBACK_BPM",
    "beat_this_available",
    "estimate_beats_beat_this",
    "estimate_beats_fallback_grid",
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


def estimate_beats_fallback_grid(
    audio_path: str,
    *,
    fallback_bpm: float | None = None,
) -> beat_grid_mod.BeatGrid:
    """Build a steady tempo beat grid when neural and librosa trackers fail.

    Used strictly as a last-resort fallback in ``tracker="auto"`` mode for
    beatless, ambient, spoken, or very short clips so generation produces a
    playable chart instead of aborting.

    Args:
        audio_path: Path to the input audio file.
        fallback_bpm: Optional manual BPM override (used when finite and in
            ``[20, 400]``).

    Returns:
        Steady-tempo :class:`BeatGrid` anchored to the first audible onset.

    Raises:
        ValueError: If the audio duration is below ``0.25`` seconds.
    """
    y, sr = beat_grid_mod.load_mono_audio_cached(audio_path, sr=constants.TARGET_SR)
    duration_sec = float(y.size) / float(sr) if sr > 0 else 0.0
    if duration_sec < _MIN_FALLBACK_AUDIO_SEC:
        raise ValueError(
            f"Audio is too short ({duration_sec:.2f}s) to build a beat grid for {audio_path!r}."
        )

    onset_env: np.ndarray | None = None
    peak = 0.0
    try:
        onset_env = np.asarray(
            librosa.onset.onset_strength(y=y, sr=sr), dtype=np.float64
        ).reshape(-1)
        if onset_env.size > 0:
            peak = float(np.max(onset_env))
    except Exception:  # noqa: BLE001
        onset_env = None
        peak = 0.0
    peak_valid = bool(np.isfinite(peak) and peak > 1e-6)

    bpm = DEFAULT_FALLBACK_BPM
    if fallback_bpm is not None:
        cand = float(fallback_bpm)
        if np.isfinite(cand) and 20.0 <= cand <= 400.0:
            bpm = cand
    elif peak_valid:
        try:
            tempo_arr = librosa.feature.tempo(y=y, sr=sr)
            est = float(np.atleast_1d(tempo_arr)[0])
            if np.isfinite(est) and 40.0 <= est <= 240.0:
                bpm = est
        except Exception:  # noqa: BLE001
            bpm = DEFAULT_FALLBACK_BPM

    ibi = 60.0 / bpm
    anchor_sec = 0.0
    if peak_valid and onset_env is not None:
        first_idx = int(np.argmax(onset_env >= 0.2 * peak))
        cand_anchor = float(librosa.frames_to_time(first_idx, sr=sr))
        if cand_anchor >= 0.0 and cand_anchor + ibi <= duration_sec:
            anchor_sec = cand_anchor

    n_beats = max(2, int(np.ceil((duration_sec - anchor_sec) / ibi)))
    beats = anchor_sec + np.arange(n_beats, dtype=np.float64) * ibi
    downbeats = beats[::4]
    return beat_grid_mod.BeatGrid(
        beat_times=beats,
        downbeat_times=downbeats,
        bpm=bpm,
        tracker=beat_grid_mod.TRACKER_FALLBACK,
    )
