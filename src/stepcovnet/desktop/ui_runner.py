"""Headless input validation and generation runner for the generator desktop UI."""

from __future__ import annotations

import pathlib
import queue
from typing import Any

from stepcovnet import beat_tracking, generator, runtime
from stepcovnet.core import pretrained
from stepcovnet.generator import preset_loading
from stepcovnet.generator import presets as generator_presets
from stepcovnet.stage1 import inference as stage1_inference


def validate_inputs(
    audio_path: str,
    song_title: str,
    bpm_str: str,
    onset_path: str,
    arrow_path: str,
    output_path: str,
) -> tuple[bool, str | tuple[str, str, int | None, str | None, str | None, str]]:
    """Validate UI inputs before launching generation."""
    audio_path = audio_path.strip()
    song_title = song_title.strip()
    bpm_str = bpm_str.strip()
    onset_path = onset_path.strip()
    arrow_path = arrow_path.strip()
    output_path = output_path.strip()

    if not audio_path:
        return (False, "Please select an audio file.")
    if not song_title:
        return (False, "Please enter a song title.")
    if not bpm_str:
        bpm_val = None
    else:
        try:
            bpm_val = int(bpm_str)
        except ValueError:
            return (False, "BPM must be an integer.")
        if bpm_val < 1 or bpm_val > 9999:
            return (False, "BPM must be between 1 and 9999.")
    if not output_path:
        return (False, "Please choose an output file.")

    return (
        True,
        (
            audio_path,
            song_title,
            bpm_val,
            onset_path if onset_path else None,
            arrow_path if arrow_path else None,
            output_path,
        ),
    )


def validate_advanced_options(
    beat_tracker: str,
    target_density_str: str,
    threshold_str: str,
) -> tuple[bool, str | tuple[str, float, float]]:
    """Validate beat tracker, ITGPT target density, and onset threshold inputs."""
    tracker = beat_tracker.strip() or beat_tracking.TRACKER_AUTO
    if tracker not in beat_tracking.VALID_TRACKERS:
        return (
            False,
            f"Beat tracker must be one of {', '.join(beat_tracking.VALID_TRACKERS)}.",
        )

    density_s = target_density_str.strip()
    if not density_s:
        target_density = 2.0
    else:
        try:
            target_density = float(density_s)
        except ValueError:
            return (False, "Target density must be a positive number.")
        if not (target_density > 0.0 and target_density <= 32.0):
            return (False, "Target density must be greater than 0 and at most 32.")

    thr_s = threshold_str.strip()
    if not thr_s:
        threshold = 0.5
    else:
        try:
            threshold = float(thr_s)
        except ValueError:
            return (False, "Onset threshold must be a number between 0 and 1.")
        if not (0.0 < threshold < 1.0):
            return (False, "Onset threshold must be strictly between 0 and 1.")

    return (True, (tracker, target_density, threshold))


def validate_roll_threshold(roll_threshold_str: str) -> tuple[bool, str | float]:
    """Validate optional roll promotion threshold (0-1, or >1 to disable)."""
    s = roll_threshold_str.strip()
    if not s:
        return (True, 0.5)
    try:
        val = float(s)
    except ValueError:
        return (
            False,
            "Roll threshold must be a number in [0, 1] (or > 1 to disable rolls).",
        )
    if val < 0.0:
        return (
            False,
            "Roll threshold must be >= 0 (use > 1 to disable rolls).",
        )
    return (True, val)


def run_generation(
    audio_path: str,
    song_title: str,
    bpm: int | None,
    onset_model_path: str | None,
    arrow_model_path: str | None,
    output_path: str,
    use_post_processing: bool,
    result_queue: queue.Queue[Any],
    *,
    beat_tracker: str = beat_tracking.TRACKER_AUTO,
    snap_beats: bool = True,
    target_density: float = 2.0,
    threshold: float = 0.5,
    roll_threshold: float = 0.5,
    all_difficulties: bool = False,
    export_song_folder: bool = False,
    intro_notes: bool = False,
    intro_holds: bool = False,
    preset: str | None = None,
    verify_preset_hashes: bool = False,
    pretrained_mod: Any = pretrained,
    beat_tracking_mod: Any = stage1_inference,
    generator_mod: Any = generator,
    presets_mod: Any = generator_presets,
    preset_loading_mod: Any = preset_loading,
) -> None:
    """Load models, run generation, write output, and push result onto ``result_queue``."""
    try:
        gen_kwargs: dict[str, Any] = {}
        active_preset = (preset or "").strip()
        use_preset = bool(
            active_preset and active_preset != presets_mod.CUSTOM_PRESET_NAME
        )
        if use_preset:
            loaded_preset = presets_mod.load_preset(active_preset)
            gen_kwargs = preset_loading_mod.preset_generate_kwargs(loaded_preset)
            device = runtime.resolve_device("auto")
            if onset_model_path:
                onset_path = pretrained_mod.resolve_onset_model_path(onset_model_path)
                onset_model = beat_tracking_mod.load_onset_model_auto(onset_path)
            else:
                onset_model = preset_loading_mod.load_preset_stage1_model(
                    loaded_preset,
                    device=device,
                    beat_tracking_mod=beat_tracking_mod,
                    verify_sha256=verify_preset_hashes,
                )
            if arrow_model_path:
                arrow_path = pretrained_mod.resolve_arrow_model_path(arrow_model_path)
                arrow_model = generator_mod.load_arrow_model_auto(arrow_path)
            else:
                arrow_model = preset_loading_mod.load_preset_stage2_model(
                    loaded_preset,
                    device=device,
                    generator_mod=generator_mod,
                    verify_sha256=verify_preset_hashes,
                )
        else:
            onset_path = pretrained_mod.resolve_onset_model_path(onset_model_path)
            arrow_path = pretrained_mod.resolve_arrow_model_path(arrow_model_path)
            onset_model = beat_tracking_mod.load_onset_model_auto(onset_path)
            arrow_model = generator_mod.load_arrow_model_auto(arrow_path)

        gen_kwargs.update(
            {
                "audio_path": audio_path,
                "song_title": song_title,
                "bpm": bpm,
                "onset_model": onset_model,
                "arrow_model": arrow_model,
                "use_post_processing": use_post_processing,
                "beat_tracker": beat_tracker,
                "snap_beats": snap_beats,
                "target_density": target_density,
                "threshold": threshold,
                "selection_roll_threshold": roll_threshold,
                "all_difficulties": all_difficulties,
                "intro_notes": intro_notes,
                "intro_holds": intro_holds,
            }
        )
        output_data = generator_mod.generate_output_data(**gen_kwargs)
        out_path = pathlib.Path(output_path)
        if export_song_folder:
            base_dir = out_path.parent if out_path.suffix else out_path
            exported = generator_mod.export_stepmania_song_folder(
                output_data,
                audio_path=audio_path,
                output_dir=base_dir,
            )
            result_queue.put(("generation", True, str(exported.song_dir)))
        else:
            if out_path.suffix.lower() == ".sm":
                content = output_data.generate_sm_output(
                    music_filename=pathlib.Path(audio_path).name
                )
            else:
                content = output_data.generate_txt_output()
            with out_path.open("w", encoding="utf-8") as f:
                f.write(content)
            result_queue.put(("generation", True, output_path))
    except Exception as e:  # noqa: BLE001
        result_queue.put(("generation", False, str(e)))


__all__ = [
    "run_generation",
    "validate_advanced_options",
    "validate_inputs",
    "validate_roll_threshold",
]
