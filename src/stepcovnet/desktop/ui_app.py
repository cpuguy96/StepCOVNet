"""StepCOVNet Desktop Studio UI entrypoint (Tkinter retired in favor of WebView)."""

from __future__ import annotations

import atexit
import contextlib
import importlib
import os
import pathlib
import queue
import sys
from typing import Any

from stepcovnet.core import pretrained
from stepcovnet.desktop import window as desktop_window
from stepcovnet.generator import preset_loading
from stepcovnet.generator import presets as generator_presets

__all__ = [
    "AUDIO_TYPES",
    "MODEL_TYPES",
    "TXT_TYPES",
    "main",
    "select_initial_preset",
]

AUDIO_TYPES = [
    ("Audio files", "*.mp3 *.wav *.ogg *.flac *.m4a"),
    ("All files", "*.*"),
]
MODEL_TYPES = [
    ("PyTorch models", "*.pt"),
    ("All files", "*.*"),
]
TXT_TYPES = [
    ("Text files", "*.txt"),
    ("StepMania simfiles", "*.sm"),
    ("All files", "*.*"),
]

_LAZY_MODULES: dict[str, str] = {
    "beat_tracking": "stepcovnet.beat_tracking",
    "generator": "stepcovnet.generator",
    "stage1_inference": "stepcovnet.stage1.inference",
    "ui_runner": "stepcovnet.desktop.ui_runner",
}


def _require_module(alias: str) -> Any:
    """Return a lazily imported legacy UI generation module."""
    existing = globals().get(alias)
    if existing is not None:
        return existing
    mod = importlib.import_module(_LAZY_MODULES[alias])
    globals()[alias] = mod
    return mod


def __getattr__(name: str) -> Any:
    """Lazily resolve legacy UI runner modules and validation helpers."""
    if name in _LAZY_MODULES:
        return _require_module(name)
    if name == "_validate_inputs":
        fn = _require_module("ui_runner").validate_inputs
        globals()[name] = fn
        return fn
    if name == "_validate_advanced_options":
        fn = _require_module("ui_runner").validate_advanced_options
        globals()[name] = fn
        return fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _run_generation(
    audio_path: str,
    song_title: str,
    bpm: int | None,
    onset_model_path: str | None,
    arrow_model_path: str | None,
    output_path: str,
    use_post_processing: bool,
    result_queue: queue.Queue[Any],
    *,
    beat_tracker: str = "auto",
    snap_beats: bool = True,
    target_density: float = 2.0,
    threshold: float = 0.5,
    roll_threshold: float = 0.5,
    all_difficulties: bool = False,
    export_song_folder: bool = False,
    intro_notes: bool = False,
    intro_holds: bool = False,
    preset: str | None = None,
) -> None:
    """Load models, run generator, and write output onto ``result_queue``.

    Args:
        audio_path: Input audio file path.
        song_title: Song title metadata.
        bpm: Explicit BPM override or ``None`` for estimation.
        onset_model_path: Onset checkpoint path or ``None`` for default.
        arrow_model_path: Arrow checkpoint path or ``None`` for default.
        output_path: Destination chart file or export directory path.
        use_post_processing: Whether to enable legacy peak-picking post-processing.
        result_queue: Queue receiving ``("generation", success, value)`` tuples.
        beat_tracker: Beat tracker backend identifier.
        snap_beats: Whether to align beats to audio transients.
        target_density: Target steps per beat for ITGPT placement.
        threshold: Onset probability cutoff.
        roll_threshold: Roll promotion probability threshold in ``[0, 1]``
            (or ``> 1`` to disable rolls).
        all_difficulties: Whether to generate a full 5-difficulty pack.
        export_song_folder: Whether to copy audio alongside a ``.sm`` folder.
        intro_notes: Whether to step audible intros from bar 1.
        intro_holds: Whether to add soft acoustic holds in empty intros.
        preset: Optional generation preset name or manifest JSON path.
    """
    _require_module("ui_runner").run_generation(
        audio_path,
        song_title,
        bpm,
        onset_model_path,
        arrow_model_path,
        output_path,
        use_post_processing,
        result_queue,
        beat_tracker=beat_tracker,
        snap_beats=snap_beats,
        target_density=target_density,
        threshold=threshold,
        roll_threshold=roll_threshold,
        all_difficulties=all_difficulties,
        export_song_folder=export_song_folder,
        intro_notes=intro_notes,
        intro_holds=intro_holds,
        preset=preset,
        pretrained_mod=pretrained,
        beat_tracking_mod=_require_module("stage1_inference"),
        generator_mod=_require_module("generator"),
    )


def select_initial_preset(
    available_presets: list[str],
    default_preset: str,
) -> str:
    """Select the initial GUI preset preferring locally available checkpoints.

    Checks ``default_preset``, then ``"fast"`` (the standard portable desktop
    bundle), then any remaining presets before falling back to ``"custom"``.

    Args:
        available_presets: Sorted preset names discovered in ``configs/generation``.
        default_preset: Active default preset name from ``default.json``.

    Returns:
        Preset name whose checkpoints are available locally, or ``"custom"``.
    """
    candidates: list[str] = []
    for name in (default_preset, "fast", *available_presets):
        if name in available_presets and name not in candidates:
            candidates.append(name)
    for name in candidates:
        if preset_loading.preset_checkpoints_available(name):
            return name
    return generator_presets.CUSTOM_PRESET_NAME


_stdout_stderr_fallbacks: list[Any] = []


def _close_stdout_stderr_fallbacks() -> None:
    """Close file handles opened by ``_ensure_stdout_stderr_for_frozen``."""
    for f in _stdout_stderr_fallbacks:
        with contextlib.suppress(OSError):
            f.close()
    _stdout_stderr_fallbacks.clear()


def _ensure_stdout_stderr_for_frozen() -> None:
    """Replace ``None`` stdout/stderr in windowed executables with ``os.devnull``."""
    if sys.stdout is None:
        f = pathlib.Path(os.devnull).open("w")  # noqa: SIM115
        _stdout_stderr_fallbacks.append(f)
        sys.stdout = f
    if sys.stderr is None:
        f = pathlib.Path(os.devnull).open("w")  # noqa: SIM115
        _stdout_stderr_fallbacks.append(f)
        sys.stderr = f
    if _stdout_stderr_fallbacks:
        atexit.register(_close_stdout_stderr_fallbacks)


def main() -> int:
    """Launch the StepCOVNet Desktop Studio WebView application.

    Returns:
        Process exit code (``0`` after clean shutdown).
    """
    if sys.stdout is None or sys.stderr is None:
        _ensure_stdout_stderr_for_frozen()
    return desktop_window.launch_desktop_studio()
