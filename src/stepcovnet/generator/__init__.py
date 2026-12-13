"""Generates step chart data from audio using PyTorch StepCOVNet models."""

from __future__ import annotations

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

# Non-__all__ compatibility aliases for legacy private callers and tests.
_SM_MEASURE_DIVISORS = SM_MEASURE_DIVISORS
_SM_TICKS_PER_MEASURE = SM_TICKS_PER_MEASURE
_UNSAFE_PATH_CHARS_RE = UNSAFE_PATH_CHARS_RE
_build_selection_chart_for_onsets = build_selection_chart_for_onsets
_codes_to_note_rows = codes_to_note_rows
_filter_nonzero_arrow_codes = filter_nonzero_arrow_codes
_format_sm_measures = format_sm_measures
_int_to_base4_string = int_to_base4_string
_is_itgpt_placement_model = is_itgpt_placement_model
_load_selection_song_audio = load_selection_song_audio
_load_selection_song_audio_map = load_selection_song_audio_map
_model_device = model_device
_predict_notes_for_onsets = predict_notes_for_onsets
_predict_selection_arrow_codes_for_onsets = predict_selection_arrow_codes_for_onsets
_predict_selection_arrows_for_onsets = predict_selection_arrows_for_onsets
_predict_selection_ensemble_arrow_codes_for_onsets = (
    predict_selection_ensemble_arrow_codes_for_onsets
)
_predict_selection_ensemble_arrows_for_onsets = (
    predict_selection_ensemble_arrows_for_onsets
)
_resolve_selection_precision_and_compile = resolve_selection_precision_and_compile
_safe_estimate_sample_preview = safe_estimate_sample_preview
_sanitize_sm_tag = sanitize_sm_tag
_selection_audio_cache_key = selection_audio_cache_key
_unpack_selection_arrow_ensemble = unpack_selection_arrow_ensemble
_unpack_selection_arrow_model = unpack_selection_arrow_model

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
