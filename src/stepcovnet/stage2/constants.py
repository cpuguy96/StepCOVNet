"""Constants and lookup tables for Stage-2 autoregressive step selection."""

from __future__ import annotations

import numpy as np

from stepcovnet.core import constants as core_constants

# 4 panels (Left, Down, Up, Right), 4 states each (0=empty, 1=tap, 2=hold, 3=release).
N_PANELS = core_constants.N_PANELS
N_PANEL_STATES = core_constants.N_PANEL_STATES
N_ARROW_CLASSES = core_constants.N_ARROW_CLASSES  # 256

# Special history tokens for autoregressive decoders.
START_TOKEN_ID = N_ARROW_CLASSES  # 256: start-of-chart token
BLANK_TOKEN_ID = N_ARROW_CLASSES + 1  # 257: masked/dropped history token
VOCAB_SIZE = N_ARROW_CLASSES + 2  # 258
BAG_OF_ARROWS_DIM = N_PANELS * N_PANEL_STATES + 1  # 17 (DDC §4.4: 16 + start flag)

# Supported model families.
MODEL_TYPE_DDC = "ddc_lstm"
MODEL_TYPE_DDCL = "ddcl_convlstm"
MODEL_TYPE_ITGPT = "itgpt_transformer"
MODEL_TYPE_GLA = "gla_hybrid"
MODEL_TYPE_K4_GLA = "k4_gla"
MODEL_TYPE_K4_DELTANET = "k4_deltanet"
MODEL_TYPE_K4_ITGPT = "k4_itgpt"
MODEL_TYPE_K4_DDCL = "k4_ddcl"
DDCL_MODEL_TYPES = (
    MODEL_TYPE_DDCL,
    MODEL_TYPE_K4_DDCL,
)
EXACT_K4_MODEL_TYPES = (
    MODEL_TYPE_K4_GLA,
    MODEL_TYPE_K4_DELTANET,
    MODEL_TYPE_K4_ITGPT,
    MODEL_TYPE_K4_DDCL,
)
VALID_MODEL_TYPES = (
    MODEL_TYPE_DDC,
    MODEL_TYPE_DDCL,
    MODEL_TYPE_ITGPT,
    MODEL_TYPE_GLA,
    MODEL_TYPE_K4_GLA,
    MODEL_TYPE_K4_DELTANET,
    MODEL_TYPE_K4_ITGPT,
    MODEL_TYPE_K4_DDCL,
)

# Supported audio representations.
AUDIO_TYPE_NONE = "none"
AUDIO_TYPE_MEL = "mel"
AUDIO_TYPE_MERT = "mert"
VALID_AUDIO_TYPES = (
    AUDIO_TYPE_NONE,
    AUDIO_TYPE_MEL,
    AUDIO_TYPE_MERT,
)

# Grounding corruption modes (mirroring Stage-1 M-grounding).
GROUNDING_NONE = "none"
GROUNDING_SHUFFLE = "shuffle"
GROUNDING_ZEROS = "zeros"
VALID_GROUNDING_MODES = (
    GROUNDING_NONE,
    GROUNDING_SHUFFLE,
    GROUNDING_ZEROS,
)

# Supported LR schedules.
LR_SCHEDULE_PLATEAU = "plateau"
LR_SCHEDULE_COSINE = "cosine"
LR_SCHEDULE_CONSTANT = "constant"
VALID_LR_SCHEDULES = (
    LR_SCHEDULE_PLATEAU,
    LR_SCHEDULE_COSINE,
    LR_SCHEDULE_CONSTANT,
)

# Mirror symmetries preserving 4-panel DDR/ITG technical patterns.
# 0: identity, 1: L<->R (0<->3), 2: D<->U (1<->2), 3: both (180-deg rotation).
MIRROR_MODES = (0, 1, 2, 3)
MIRROR_PANEL_PERMS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (3, 1, 2, 0),
    (0, 2, 1, 3),
    (3, 2, 1, 0),
)

# Audio window & context defaults from DDC / DDCL / ITGPT papers.
MEL_N_MELS = 80
MEL_N_CHANNELS = 3
MEL_HOP_SEC = 0.01
MERT_DIM = 1024
DDC_CONTEXT_LEN = 64
DDCL_CONTEXT_LEN = 64
DDCL_AUDIO_RADIUS = 7  # 15 frames (140 ms) centered on each step
DDCL_AUDIO_STEPS = 8  # 8 past + 8 future step windows in ConvLSTM branches
DDCL_FUTURE_RHYTHM_DIM = 3  # delta_beat_prev, delta_beat_next, beat_phase
MERT_ACCENT_DIM = 6  # norm, 2s contrast, attack diff/1-cos, sustain norm ratio/cos
SUSTAIN_TO_NEXT_DIM = 6  # mid cos, mid norm ratio, dt_next[t,t+1,t+2], fast_into_gap
FUTURE_RHYTHM_LOOKAHEAD_DIM = (
    8  # dt_next_3/4, max/min_dt_ahead_4, stream_ahead/behind_8, exit/enter_fast
)
LOCAL_AUDIO_SIM_DIM = (
    6  # cos_prev1_z, cos_prev1_raw, cos_prev2_z, cos_next1_z, l2_diff_z, sim_ema
)
DRUM_LOCAL_SIM_DIM = (
    6  # drum cos_prev1_z, cos_prev1_raw, cos_prev2_z, cos_next1_z, energy_z, sim_ema
)
CHROMA_CONTOUR_SIM_DIM = (
    6  # chroma cos_prev1_z, raw, prev2_z, next1_z, abs_dp_z, unsigned_mono_run
)
FOOT_STANCE_DIM = (
    15  # last_foot(3) + L_panel(4) + R_panel(4) + crossed + du + since_jmp/he
)
MOTIF_FEATURE_DIM = 40  # v1: 3 meta + 16 exact + 16 L<->R + 5 prev-1 flags
MOTIF_V2_FEATURE_DIM = (
    84  # v2: 44 audio-best (+4 prev-2) + 40 prev-aligned K4 candidate
)
MOTIF_V3_CAND_DIM = (
    55  # v3 per-cand: meta(4) + prev123 K4 masks/kind(18) + arrow[j](16) + next(17)
)
MOTIF_V3_RHYTHM_CONTEXT_DIM = (
    4  # v3+ per-cand gating cues: p12_same_m, p123_same_m, consec_du_match, same_bar
)
MOTIF_V3_CAND_PLUS_DIM = MOTIF_V3_CAND_DIM + MOTIF_V3_RHYTHM_CONTEXT_DIM
MOTIF_V3_PREV_CONT_SLOTS = 2  # appended top-2 j_{t-1}+1 continuation candidate rows
DEFAULT_MOTIF_TOP_K = 5
DEFAULT_MOTIF_V3_TOP_K = 8
VALID_MOTIF_VERSIONS = (1, 2, 3)
ITGPT_CONTEXT_LEN = 500
ITGPT_AUDIO_RADIUS = 10  # 21 frames (200 ms) centered on each step (ITGPT §5.4)
ITGPT_PROPHETNET_HORIZONS = 4  # t, t+1, t+2, t+3
MAX_DELTA_BEATS = 16.0
DIFFICULTY_LABELS = ("beginner", "easy", "medium", "hard", "challenge")


def _build_mirror_tables(digits: np.ndarray) -> np.ndarray:
    """Build ``(4, 256)`` permutation lookup table for all 4 mirror symmetries.

    Args:
        digits: Base-4 digit table of shape ``(256, 4)``.

    Returns:
        Integer permutation table ``(4, 256)`` mapping class index under each
        mirror mode ``(0=id, 1=L<->R, 2=D<->U, 3=both)``.
    """
    weights = np.array([64, 16, 4, 1], dtype=np.int64)
    tables = np.zeros((len(MIRROR_PANEL_PERMS), N_ARROW_CLASSES), dtype=np.int64)
    for mode_idx, col_order in enumerate(MIRROR_PANEL_PERMS):
        reordered = digits[:, col_order]
        tables[mode_idx] = (reordered * weights[np.newaxis, :]).sum(axis=-1)
    return tables


def _build_bag_of_arrows_table(digits: np.ndarray) -> np.ndarray:
    """Build ``(258, 17)`` float32 DDC bag-of-arrows lookup table.

    Codes ``0..255`` map to 16 one-hot panel-state features plus ``0.0`` start
    flag; ``START_TOKEN_ID`` maps to all zeros plus ``1.0`` start flag;
    ``BLANK_TOKEN_ID`` maps to all zeros.

    Args:
        digits: Base-4 digit table of shape ``(256, 4)``.

    Returns:
        Float32 lookup matrix of shape ``(258, 17)``.
    """
    table = np.zeros((VOCAB_SIZE, BAG_OF_ARROWS_DIM), dtype=np.float32)
    for code in range(N_ARROW_CLASSES):
        for panel in range(N_PANELS):
            state = int(digits[code, panel])
            table[code, panel * N_PANEL_STATES + state] = 1.0
    table[START_TOKEN_ID, -1] = 1.0
    return table


ARROW_TO_DIGITS: np.ndarray = core_constants.ARROW_TO_DIGITS
MIRROR_TABLES: np.ndarray = _build_mirror_tables(ARROW_TO_DIGITS)
BAG_OF_ARROWS_TABLE: np.ndarray = _build_bag_of_arrows_table(ARROW_TO_DIGITS)

N_NOTE_KINDS = 5
N_ACTIVE_NOTE_KINDS = N_NOTE_KINDS - 1  # single_tap, jump_or_hand, hold_start, hold_end
NOTE_KIND_NAMES: tuple[str, ...] = (
    "single_tap",
    "jump_or_hand",
    "hold_start",
    "hold_end",
    "empty",
)


def _build_arrow_note_kind_table(digits: np.ndarray) -> np.ndarray:
    """Partition all 256 arrow codes into 5 mutually exclusive note kinds.

    Args:
        digits: Base-4 digit table of shape ``(256, 4)``.

    Returns:
        Int64 array of shape ``(256,)`` mapping each arrow code to ``0..4``.
    """
    has_hs = np.any(digits == 2, axis=-1)
    has_he = np.any(digits == 3, axis=-1)
    n_tap = np.sum(digits == 1, axis=-1)
    kind = np.full((N_ARROW_CLASSES,), 4, dtype=np.int64)
    kind[(~has_hs) & (~has_he) & (n_tap == 1)] = 0
    kind[(~has_hs) & (~has_he) & (n_tap >= 2)] = 1
    kind[has_hs] = 2
    kind[(~has_hs) & has_he] = 3
    return kind


ARROW_TO_NOTE_KIND: np.ndarray = _build_arrow_note_kind_table(ARROW_TO_DIGITS)
NOTE_KIND_CLASS_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(int(idx) for idx in np.flatnonzero(np.equal(ARROW_TO_NOTE_KIND, kind_idx)))
    for kind_idx in range(N_NOTE_KINDS)
)

IS_HOLD_START_CLASS: np.ndarray = np.any(ARROW_TO_DIGITS == 2, axis=-1)
IS_HOLD_END_CLASS: np.ndarray = np.any(ARROW_TO_DIGITS == 3, axis=-1)
IS_HOLD_CLASS: np.ndarray = IS_HOLD_START_CLASS | IS_HOLD_END_CLASS
IS_STEP_CLASS: np.ndarray = ~IS_HOLD_CLASS
IS_SINGLE_TAP_CLASS: np.ndarray = IS_STEP_CLASS & (
    np.sum(ARROW_TO_DIGITS == 1, axis=-1) == 1
)
IS_JUMP_CLASS: np.ndarray = (
    np.sum((ARROW_TO_DIGITS == 1) | (ARROW_TO_DIGITS == 2), axis=-1) >= 2
)
