"""Generates step chart data from audio using PyTorch StepCOVNet models."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from stepcovnet import beat_tracking as beat_tracking  # noqa: PLC0414
    from stepcovnet.core import multiscale_logmel as ddc_features  # noqa: F401
    from stepcovnet.generator.arrow_models import (
        SelectionArrowModelWrapper,
        SelectionEnsembleArrowModelWrapper,
        is_itgpt_placement_model,
        load_arrow_model_auto,
        load_arrow_models_auto,
        model_device,
        unpack_selection_arrow_ensemble,
        unpack_selection_arrow_model,
    )
    from stepcovnet.generator.intro_holds import (
        DEFAULT_INTRO_HOLD_MIN_REL_DB,
        DEFAULT_MAX_HOLD_BEATS,
        DEFAULT_MIN_EMPTY_BEATS,
        DEFAULT_MIN_HOLD_BEATS,
        DEFAULT_RELEASE_MARGIN_BEATS,
        prepend_intro_holds_to_rows,
    )
    from stepcovnet.generator.intro_notes import (
        DEFAULT_INTRO_MIN_EMPTY_BEATS,
        DEFAULT_INTRO_NOTES_MARGIN_BEATS,
        DEFAULT_INTRO_NOTES_MIN_REL_DB,
        detect_intro_onset_times,
        prepend_intro_onsets_to_pack,
    )
    from stepcovnet.generator.pack_decode import (
        decode_arrows_for_onsets,
        decode_pack_arrows_for_onsets,
    )
    from stepcovnet.generator.pipeline import (
        generate_output_data,
        predict_notes_for_onsets,
        safe_estimate_sample_preview,
    )
    from stepcovnet.generator.selection_audio import (
        PreloadedSelectionAudio,
        build_selection_chart_for_onsets,
        codes_to_note_rows,
        filter_nonzero_arrow_codes,
        load_selection_song_audio,
        load_selection_song_audio_map,
        preload_selection_audio_for_song,
        selection_audio_cache_key,
    )
    from stepcovnet.generator.selection_decode import (
        predict_selection_arrow_codes_for_onsets,
        predict_selection_arrows_for_onsets,
        predict_selection_ensemble_arrow_codes_for_onsets,
        predict_selection_ensemble_arrows_for_onsets,
        resolve_selection_precision_and_compile,
    )
    from stepcovnet.generator.sm_format import (
        SM_MEASURE_DIVISORS,
        SM_TICKS_PER_MEASURE,
        UNSAFE_PATH_CHARS_RE,
        OutputData,
        StepManiaFolderExport,
        export_stepmania_song_folder,
        format_sm_measures,
        int_to_base4_string,
        sanitize_sm_tag,
        sanitize_song_folder_name,
    )
    from stepcovnet.stage1 import inference as stage1_inference  # noqa: F401

# Maps exported attribute name -> (module_path, attr_name_or_None_for_module).
# Deferring these imports keeps submodule imports such as
# ``from stepcovnet.generator import presets`` zero-overhead (<5 ms) during
# Desktop Studio launch instead of loading PyTorch/Stage-1/Stage-2 eagerly.
_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "beat_tracking": ("stepcovnet.beat_tracking", None),
    "ddc_features": ("stepcovnet.core.multiscale_logmel", None),
    "stage1_inference": ("stepcovnet.stage1.inference", None),
    # arrow_models
    "SelectionArrowModelWrapper": (
        "stepcovnet.generator.arrow_models",
        "SelectionArrowModelWrapper",
    ),
    "SelectionEnsembleArrowModelWrapper": (
        "stepcovnet.generator.arrow_models",
        "SelectionEnsembleArrowModelWrapper",
    ),
    "is_itgpt_placement_model": (
        "stepcovnet.generator.arrow_models",
        "is_itgpt_placement_model",
    ),
    "load_arrow_model_auto": (
        "stepcovnet.generator.arrow_models",
        "load_arrow_model_auto",
    ),
    "load_arrow_models_auto": (
        "stepcovnet.generator.arrow_models",
        "load_arrow_models_auto",
    ),
    "model_device": ("stepcovnet.generator.arrow_models", "model_device"),
    "unpack_selection_arrow_ensemble": (
        "stepcovnet.generator.arrow_models",
        "unpack_selection_arrow_ensemble",
    ),
    "unpack_selection_arrow_model": (
        "stepcovnet.generator.arrow_models",
        "unpack_selection_arrow_model",
    ),
    # intro_holds
    "DEFAULT_INTRO_HOLD_MIN_REL_DB": (
        "stepcovnet.generator.intro_holds",
        "DEFAULT_INTRO_HOLD_MIN_REL_DB",
    ),
    "DEFAULT_MAX_HOLD_BEATS": (
        "stepcovnet.generator.intro_holds",
        "DEFAULT_MAX_HOLD_BEATS",
    ),
    "DEFAULT_MIN_EMPTY_BEATS": (
        "stepcovnet.generator.intro_holds",
        "DEFAULT_MIN_EMPTY_BEATS",
    ),
    "DEFAULT_MIN_HOLD_BEATS": (
        "stepcovnet.generator.intro_holds",
        "DEFAULT_MIN_HOLD_BEATS",
    ),
    "DEFAULT_RELEASE_MARGIN_BEATS": (
        "stepcovnet.generator.intro_holds",
        "DEFAULT_RELEASE_MARGIN_BEATS",
    ),
    "prepend_intro_holds_to_rows": (
        "stepcovnet.generator.intro_holds",
        "prepend_intro_holds_to_rows",
    ),
    # intro_notes
    "DEFAULT_INTRO_MIN_EMPTY_BEATS": (
        "stepcovnet.generator.intro_notes",
        "DEFAULT_INTRO_MIN_EMPTY_BEATS",
    ),
    "DEFAULT_INTRO_NOTES_MARGIN_BEATS": (
        "stepcovnet.generator.intro_notes",
        "DEFAULT_INTRO_NOTES_MARGIN_BEATS",
    ),
    "DEFAULT_INTRO_NOTES_MIN_REL_DB": (
        "stepcovnet.generator.intro_notes",
        "DEFAULT_INTRO_NOTES_MIN_REL_DB",
    ),
    "detect_intro_onset_times": (
        "stepcovnet.generator.intro_notes",
        "detect_intro_onset_times",
    ),
    "prepend_intro_onsets_to_pack": (
        "stepcovnet.generator.intro_notes",
        "prepend_intro_onsets_to_pack",
    ),
    # pack_decode
    "decode_arrows_for_onsets": (
        "stepcovnet.generator.pack_decode",
        "decode_arrows_for_onsets",
    ),
    "decode_pack_arrows_for_onsets": (
        "stepcovnet.generator.pack_decode",
        "decode_pack_arrows_for_onsets",
    ),
    # pipeline
    "generate_output_data": (
        "stepcovnet.generator.pipeline",
        "generate_output_data",
    ),
    "predict_notes_for_onsets": (
        "stepcovnet.generator.pipeline",
        "predict_notes_for_onsets",
    ),
    "safe_estimate_sample_preview": (
        "stepcovnet.generator.pipeline",
        "safe_estimate_sample_preview",
    ),
    # selection_audio
    "PreloadedSelectionAudio": (
        "stepcovnet.generator.selection_audio",
        "PreloadedSelectionAudio",
    ),
    "build_selection_chart_for_onsets": (
        "stepcovnet.generator.selection_audio",
        "build_selection_chart_for_onsets",
    ),
    "codes_to_note_rows": (
        "stepcovnet.generator.selection_audio",
        "codes_to_note_rows",
    ),
    "filter_nonzero_arrow_codes": (
        "stepcovnet.generator.selection_audio",
        "filter_nonzero_arrow_codes",
    ),
    "load_selection_song_audio": (
        "stepcovnet.generator.selection_audio",
        "load_selection_song_audio",
    ),
    "load_selection_song_audio_map": (
        "stepcovnet.generator.selection_audio",
        "load_selection_song_audio_map",
    ),
    "preload_selection_audio_for_song": (
        "stepcovnet.generator.selection_audio",
        "preload_selection_audio_for_song",
    ),
    "selection_audio_cache_key": (
        "stepcovnet.generator.selection_audio",
        "selection_audio_cache_key",
    ),
    # selection_decode
    "predict_selection_arrow_codes_for_onsets": (
        "stepcovnet.generator.selection_decode",
        "predict_selection_arrow_codes_for_onsets",
    ),
    "predict_selection_arrows_for_onsets": (
        "stepcovnet.generator.selection_decode",
        "predict_selection_arrows_for_onsets",
    ),
    "predict_selection_ensemble_arrow_codes_for_onsets": (
        "stepcovnet.generator.selection_decode",
        "predict_selection_ensemble_arrow_codes_for_onsets",
    ),
    "predict_selection_ensemble_arrows_for_onsets": (
        "stepcovnet.generator.selection_decode",
        "predict_selection_ensemble_arrows_for_onsets",
    ),
    "resolve_selection_precision_and_compile": (
        "stepcovnet.generator.selection_decode",
        "resolve_selection_precision_and_compile",
    ),
    # sm_format
    "SM_MEASURE_DIVISORS": (
        "stepcovnet.generator.sm_format",
        "SM_MEASURE_DIVISORS",
    ),
    "SM_TICKS_PER_MEASURE": (
        "stepcovnet.generator.sm_format",
        "SM_TICKS_PER_MEASURE",
    ),
    "UNSAFE_PATH_CHARS_RE": (
        "stepcovnet.generator.sm_format",
        "UNSAFE_PATH_CHARS_RE",
    ),
    "OutputData": ("stepcovnet.generator.sm_format", "OutputData"),
    "StepManiaFolderExport": (
        "stepcovnet.generator.sm_format",
        "StepManiaFolderExport",
    ),
    "export_stepmania_song_folder": (
        "stepcovnet.generator.sm_format",
        "export_stepmania_song_folder",
    ),
    "format_sm_measures": (
        "stepcovnet.generator.sm_format",
        "format_sm_measures",
    ),
    "int_to_base4_string": (
        "stepcovnet.generator.sm_format",
        "int_to_base4_string",
    ),
    "sanitize_sm_tag": ("stepcovnet.generator.sm_format", "sanitize_sm_tag"),
    "sanitize_song_folder_name": (
        "stepcovnet.generator.sm_format",
        "sanitize_song_folder_name",
    ),
}

# Non-__all__ compatibility aliases for legacy private callers and tests.
_LEGACY_PRIVATE_ALIASES: dict[str, str] = {
    "_SM_MEASURE_DIVISORS": "SM_MEASURE_DIVISORS",
    "_SM_TICKS_PER_MEASURE": "SM_TICKS_PER_MEASURE",
    "_UNSAFE_PATH_CHARS_RE": "UNSAFE_PATH_CHARS_RE",
    "_build_selection_chart_for_onsets": "build_selection_chart_for_onsets",
    "_codes_to_note_rows": "codes_to_note_rows",
    "_filter_nonzero_arrow_codes": "filter_nonzero_arrow_codes",
    "_format_sm_measures": "format_sm_measures",
    "_int_to_base4_string": "int_to_base4_string",
    "_is_itgpt_placement_model": "is_itgpt_placement_model",
    "_load_selection_song_audio": "load_selection_song_audio",
    "_load_selection_song_audio_map": "load_selection_song_audio_map",
    "_model_device": "model_device",
    "_predict_notes_for_onsets": "predict_notes_for_onsets",
    "_predict_selection_arrow_codes_for_onsets": (
        "predict_selection_arrow_codes_for_onsets"
    ),
    "_predict_selection_arrows_for_onsets": "predict_selection_arrows_for_onsets",
    "_predict_selection_ensemble_arrow_codes_for_onsets": (
        "predict_selection_ensemble_arrow_codes_for_onsets"
    ),
    "_predict_selection_ensemble_arrows_for_onsets": (
        "predict_selection_ensemble_arrows_for_onsets"
    ),
    "_resolve_selection_precision_and_compile": (
        "resolve_selection_precision_and_compile"
    ),
    "_safe_estimate_sample_preview": "safe_estimate_sample_preview",
    "_sanitize_sm_tag": "sanitize_sm_tag",
    "_selection_audio_cache_key": "selection_audio_cache_key",
    "_unpack_selection_arrow_ensemble": "unpack_selection_arrow_ensemble",
    "_unpack_selection_arrow_model": "unpack_selection_arrow_model",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve public generator exports and legacy private aliases."""
    canonical = _LEGACY_PRIVATE_ALIASES.get(name, name)
    spec = _LAZY_EXPORTS.get(canonical)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr_name = spec
    mod = importlib.import_module(mod_path)
    value = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    if canonical != name:
        globals()[canonical] = value
    return value


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy exports."""
    return sorted(set(globals()) | set(__all__) | set(_LEGACY_PRIVATE_ALIASES))


__all__ = [
    "DEFAULT_INTRO_HOLD_MIN_REL_DB",
    "DEFAULT_INTRO_MIN_EMPTY_BEATS",
    "DEFAULT_INTRO_NOTES_MARGIN_BEATS",
    "DEFAULT_INTRO_NOTES_MIN_REL_DB",
    "DEFAULT_MAX_HOLD_BEATS",
    "DEFAULT_MIN_EMPTY_BEATS",
    "DEFAULT_MIN_HOLD_BEATS",
    "DEFAULT_RELEASE_MARGIN_BEATS",
    "OutputData",
    "PreloadedSelectionAudio",
    "SM_MEASURE_DIVISORS",
    "SM_TICKS_PER_MEASURE",
    "SelectionArrowModelWrapper",
    "SelectionEnsembleArrowModelWrapper",
    "StepManiaFolderExport",
    "UNSAFE_PATH_CHARS_RE",
    "build_selection_chart_for_onsets",
    "codes_to_note_rows",
    "decode_arrows_for_onsets",
    "decode_pack_arrows_for_onsets",
    "detect_intro_onset_times",
    "export_stepmania_song_folder",
    "filter_nonzero_arrow_codes",
    "format_sm_measures",
    "generate_output_data",
    "int_to_base4_string",
    "is_itgpt_placement_model",
    "load_arrow_model_auto",
    "load_arrow_models_auto",
    "load_selection_song_audio",
    "load_selection_song_audio_map",
    "model_device",
    "predict_notes_for_onsets",
    "prepend_intro_holds_to_rows",
    "prepend_intro_onsets_to_pack",
    "predict_selection_arrow_codes_for_onsets",
    "predict_selection_arrows_for_onsets",
    "predict_selection_ensemble_arrow_codes_for_onsets",
    "predict_selection_ensemble_arrows_for_onsets",
    "preload_selection_audio_for_song",
    "resolve_selection_precision_and_compile",
    "safe_estimate_sample_preview",
    "sanitize_sm_tag",
    "sanitize_song_folder_name",
    "selection_audio_cache_key",
    "unpack_selection_arrow_ensemble",
    "unpack_selection_arrow_model",
]
