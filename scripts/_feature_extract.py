# Temporary compat shim while peer WIP touches extract_beat_sync_48slot_features.py and extract_transient_features.py.
"""Compat shim forwarding ``scripts._feature_extract`` to ``stepcovnet.dataset_prep.feature_extract``."""

from __future__ import annotations

from stepcovnet.dataset_prep import feature_extract

DEFAULT_AUDIO_EXTENSIONS = feature_extract.DEFAULT_AUDIO_EXTENSIONS
save_npy_atomic = feature_extract.save_npy_atomic
load_parsed_chart_json = feature_extract.load_parsed_chart_json
find_sibling_audio = feature_extract.find_sibling_audio
