"""Constants used throughout the stepcovnet project."""

from __future__ import annotations

import numpy as np

# Target sample rate (Hz) for audio loading and processing (e.g. spectrogram, BPM estimation)
TARGET_SR = 44100

# Onset frame spacing in seconds (10 ms at 44.1 kHz with default hop_length)
HOP_COEFF = 0.01

# Samples per dense-onset frame when using raw waveform input (441 @ 44.1 kHz, 10 ms hop)
WAVEFORM_SAMPLES_PER_FRAME = int(round(TARGET_SR * HOP_COEFF))

# Number of Mel bands to generate
N_MELS = 128

# MERT hidden-state width (m-a-p/MERT-v1-330M layer outputs)
MERT_HIDDEN_SIZE = 1024

# Arrow prediction: 4 panels, base-4 encoding -> 4^4 = 256 types
N_PANELS = 4
N_PANEL_STATES = 4
N_ARROW_TYPES = N_PANEL_STATES**N_PANELS
N_ARROW_CLASSES = N_ARROW_TYPES

# Class index used for padding / ignore in arrow labels (trainer, dataset, metrics)
ARROW_PADDING_CLASS = 0

# Maximum number of arrows (steps) per sequence; used for padding and XLA fixed shapes
MAX_STEPS = 2048


def _build_arrow_digits_table() -> np.ndarray:
    """Build ``(256, 4)`` base-4 digit lookup table for quaternary arrow codes."""
    codes = np.arange(N_ARROW_CLASSES, dtype=np.int64)
    return np.stack(
        [(codes // 64) % 4, (codes // 16) % 4, (codes // 4) % 4, codes % 4],
        axis=-1,
    )


ARROW_TO_DIGITS: np.ndarray = _build_arrow_digits_table()
