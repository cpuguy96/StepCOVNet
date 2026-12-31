"""Beat-level audible-drumless loss weighting and stems48 drum-channel dropout."""

from __future__ import annotations

import math

import torch

from stepcovnet.slot48 import accomp_hpss48, spectral48, stems48, superflux48

__all__ = [
    "DEFAULT_DRUMLESS_MAX_DRUM_RATIO",
    "DEFAULT_DRUMLESS_REL_DB",
    "DEFAULT_DRUM_DROPOUT_MAX_SPAN_BEATS",
    "DEFAULT_DRUM_DROPOUT_MIN_SPAN_BEATS",
    "DEFAULT_INTRO_MAX_BEATS",
    "apply_stems_drum_dropout_aug",
    "compute_drumless_beat_weights",
    "compute_intro_drumless_slot_weights",
]

DEFAULT_DRUMLESS_MAX_DRUM_RATIO: float = 0.15
DEFAULT_DRUMLESS_REL_DB: float = -18.0
DEFAULT_DRUM_DROPOUT_MIN_SPAN_BEATS: int = 8
DEFAULT_DRUM_DROPOUT_MAX_SPAN_BEATS: int = 64
DEFAULT_INTRO_MAX_BEATS: int = 16

_DB_BASE: float = 10.0
_DB_AMPLITUDE_DIVISOR: float = 20.0
_MASK_ACTIVE_THRESHOLD: float = 0.5
_FULL_CHART_DROPOUT_PROB: float = 0.5
_UNIT_WEIGHT: float = 1.0

_SPECTRAL48_22K_RMS_CH: int = 28
_SPECTRAL48_44K_RMS_CH: int = 44
_STEMS48_DRUM_RATIO_OFFSET: int = 5
_STEMS48_DRUM_CH_COUNT: int = stems48.STEMS48_CHANNELS_PER_STEM
_STEMS48_DRUM_SUBBAND_OFFSET: int = stems48.STEMS48_FEATURE_DIM
_STEMS48_DRUM_SUBBAND_COUNT: int = stems48.STEMS48_44K_DRUM_SUBBAND_CHANNELS

_TRANSIENT_22K_STEMS_DIM: int = (
    spectral48.SPECTRAL48_FEATURE_DIM + stems48.STEMS48_FEATURE_DIM
)
_TRANSIENT_44K_STEMS_DIM: int = (
    spectral48.SPECTRAL48_44K_FEATURE_DIM + stems48.STEMS48_44K_FEATURE_DIM
)
_TRANSIENT_44K_HPSS_DIM: int = (
    _TRANSIENT_44K_STEMS_DIM + accomp_hpss48.ACCOMP_HPSS48_FEATURE_DIM
)
_TRANSIENT_44K_SUPERFLUX_DIM: int = (
    _TRANSIENT_44K_HPSS_DIM + superflux48.SUPERFLUX48_FEATURE_DIM
)
_TRANSIENT_44K_STEMS_DIMS: frozenset[int] = frozenset(
    {
        _TRANSIENT_44K_STEMS_DIM,
        _TRANSIENT_44K_HPSS_DIM,
        _TRANSIENT_44K_SUPERFLUX_DIM,
    }
)


def _resolve_stems_layout(
    transient: torch.Tensor | None,
) -> tuple[int, int, tuple[tuple[int, int], ...]] | None:
    """Return ``(rms_ch, drum_ratio_ch, drum_slices)`` for stems-bearing transients."""
    if transient is None or transient.ndim != 4:
        return None
    dim = int(transient.shape[-1])
    if dim in _TRANSIENT_44K_STEMS_DIMS:
        base = spectral48.SPECTRAL48_44K_FEATURE_DIM
        return (
            _SPECTRAL48_44K_RMS_CH,
            base + _STEMS48_DRUM_RATIO_OFFSET,
            (
                (base, base + _STEMS48_DRUM_CH_COUNT),
                (
                    base + _STEMS48_DRUM_SUBBAND_OFFSET,
                    base + _STEMS48_DRUM_SUBBAND_OFFSET + _STEMS48_DRUM_SUBBAND_COUNT,
                ),
            ),
        )
    if dim == _TRANSIENT_22K_STEMS_DIM:
        base = spectral48.SPECTRAL48_FEATURE_DIM
        return (
            _SPECTRAL48_22K_RMS_CH,
            base + _STEMS48_DRUM_RATIO_OFFSET,
            ((base, base + _STEMS48_DRUM_CH_COUNT),),
        )
    return None


def compute_drumless_beat_weights(
    inputs: dict[str, torch.Tensor],
    mask: torch.Tensor,
    *,
    weight: float = _UNIT_WEIGHT,
    max_drum_ratio: float = DEFAULT_DRUMLESS_MAX_DRUM_RATIO,
    rel_db: float = DEFAULT_DRUMLESS_REL_DB,
) -> torch.Tensor | None:
    """Upweight loss symmetrically on valid audible drumless beats.

    Corrects training gradient imbalance between drum-heavy beats and drumless
    instrumental/vocal passages without altering label calibration: valid beats
    whose ``spectral48`` peak RMS exceeds ``rel_db`` and whose mean
    ``stems48`` drum RMS ratio falls below ``max_drum_ratio`` receive ``weight``
    on both positive and negative slots. Compile- and XLA/TPU-safe.

    Args:
        inputs: Model input dict containing optional ``"transient"`` tensor.
        mask: Valid-beat mask ``(B, T)``.
        weight: Beat loss multiplier ``>= 1.0`` (``1.0`` disables and returns
            ``None``).
        max_drum_ratio: Upper bound in ``(0.0, 1.0]`` on per-beat mean drum
            amplitude ratio.
        rel_db: Audibility floor in dB relative to song median RMS (``<= 0.0``).

    Returns:
        Float32 per-beat loss weights ``(B, T)``, or ``None`` when disabled or
        when ``inputs["transient"]`` lacks ``stems48`` channels.

    Raises:
        ValueError: If ``weight``, ``max_drum_ratio``, or ``rel_db`` are invalid.
    """
    w = float(weight)
    if not math.isfinite(w) or w < _UNIT_WEIGHT:
        raise ValueError(
            f"drumless_beat_loss_weight must be finite and >= 1.0, got {weight!r}"
        )
    max_dr = float(max_drum_ratio)
    if not math.isfinite(max_dr) or not (0.0 < max_dr <= _UNIT_WEIGHT):
        raise ValueError(
            f"drumless_max_drum_ratio must be in (0.0, 1.0], got {max_drum_ratio!r}"
        )
    db_f = float(rel_db)
    if not math.isfinite(db_f) or db_f > 0.0:
        raise ValueError(f"drumless_rel_db must be finite and <= 0.0, got {rel_db!r}")
    if w <= _UNIT_WEIGHT:
        return None

    transient = inputs.get("transient")
    layout = _resolve_stems_layout(transient)
    if layout is None or transient is None:
        return None
    n_beats = int(mask.shape[1])
    if int(mask.shape[0]) == 0 or n_beats == 0:
        return None

    rms_ch, drum_ratio_ch, _ = layout
    rms_thresh = math.log1p(_DB_BASE ** (db_f / _DB_AMPLITUDE_DIVISOR))
    valid_b = mask > _MASK_ACTIVE_THRESHOLD
    tr_slice = transient[:, :n_beats]
    beat_rms = tr_slice[:, :, :, rms_ch].float().amax(dim=-1)
    beat_drum_ratio = tr_slice[:, :, :, drum_ratio_ch].float().mean(dim=-1)
    audible_drumless = valid_b & (beat_rms > rms_thresh) & (beat_drum_ratio < max_dr)
    ones = torch.ones_like(mask, dtype=torch.float32)
    return torch.where(audible_drumless, ones * w, ones)


def apply_stems_drum_dropout_aug(
    inputs: dict[str, torch.Tensor],
    mask: torch.Tensor,
    *,
    prob: float = 0.0,
    training: bool = True,
    min_span_beats: int = DEFAULT_DRUM_DROPOUT_MIN_SPAN_BEATS,
    max_span_beats: int = DEFAULT_DRUM_DROPOUT_MAX_SPAN_BEATS,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Stochastically zero ``stems48`` drum channels during Stage-1 training.

    Regularizes against drum-channel shortcut reliance by zeroing only the
    ``stems48`` drum channels (6-ch drums on 22 kHz; 6-ch drums + 12-ch drum
    subbands on 44.1 kHz) across either the full chart or a contiguous
    multi-beat span, while leaving ``audio`` (SSL), ``spectral48``,
    ``bass``/``other``/``vocals``, and ``accomp_hpss48`` completely intact.
    Never mutates caller tensors in place.

    Args:
        inputs: Model input dict containing optional ``"transient"`` tensor.
        mask: Valid-beat mask ``(B, T)``.
        prob: Per-sample dropout probability in ``[0.0, 1.0]`` (``0.0`` disables).
        training: Only active when ``True``; returns ``inputs`` untouched in eval.
        min_span_beats: Minimum contiguous span length in beats (>= 1).
        max_span_beats: Maximum contiguous span length in beats (>= min_span_beats).
        generator: Optional CPU PyTorch RNG for deterministic sampling.

    Returns:
        Updated inputs dict (or original ``inputs`` when no sample is dropped).

    Raises:
        ValueError: If ``prob``, ``min_span_beats``, or ``max_span_beats`` are invalid.
    """
    prob_f = float(prob)
    if not math.isfinite(prob_f) or not (0.0 <= prob_f <= _UNIT_WEIGHT):
        raise ValueError(f"stems_drum_dropout_prob must be in [0.0, 1.0], got {prob!r}")
    min_sp = int(min_span_beats)
    max_sp = int(max_span_beats)
    if min_sp < 1 or max_sp < min_sp:
        raise ValueError(
            "min_span_beats must be >= 1 and <= max_span_beats, "
            f"got min={min_span_beats!r}, max={max_span_beats!r}"
        )
    if not training or prob_f <= 0.0:
        return inputs

    transient = inputs.get("transient")
    layout = _resolve_stems_layout(transient)
    if layout is None or transient is None:
        return inputs

    batch_size = int(mask.shape[0])
    n_beats = int(mask.shape[1])
    if batch_size == 0 or n_beats == 0:
        return inputs

    rand_sel = torch.rand((batch_size,), generator=generator).tolist()
    selected = [b for b, u_val in enumerate(rand_sel) if float(u_val) < prob_f]
    if not selected:
        return inputs

    _, _, drum_slices = layout
    valid_counts = (mask > _MASK_ACTIVE_THRESHOLD).sum(dim=1).detach().cpu().tolist()
    tr_out = transient.clone()
    for b_idx in selected:
        n_real = int(valid_counts[b_idx])
        if n_real <= 0:
            continue
        mode_u = float(torch.rand((), generator=generator).item())
        if n_real <= min_sp or mode_u < _FULL_CHART_DROPOUT_PROB:
            start = 0
            end = n_real
        else:
            hi_span = min(max_sp, max(min_sp, n_real // 2))
            span_len = int(
                torch.randint(min_sp, hi_span + 1, (), generator=generator).item()
            )
            start = int(
                torch.randint(0, n_real - span_len + 1, (), generator=generator).item()
            )
            end = start + span_len
        for ch_lo, ch_hi in drum_slices:
            tr_out[b_idx, start:end, :, ch_lo:ch_hi].zero_()

    return {**inputs, "transient": tr_out}


def compute_intro_drumless_slot_weights(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    mask: torch.Tensor,
    *,
    pos_weight: float = _UNIT_WEIGHT,
    uncharted_neg_weight: float = _UNIT_WEIGHT,
    max_beats: int = DEFAULT_INTRO_MAX_BEATS,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute melodic-intro positive and uncharted-intro negative BCE multipliers.

    Inside ``beat < max_beats`` on valid beats:

    - When ``pos_weight > 1.0`` and ``inputs["transient"]`` contains ``stems48``
      channels, returns a ``(B, T, 1)`` positive-class multiplier equal to
      ``pos_weight`` on beats whose mean ``stems48`` drum ``log_rms`` is
      strictly below the song's valid-beat median (computed via static
      ``sort`` + ``gather`` for ``torch.compile(fullgraph=True)`` and XLA/TPU
      safety).
    - When ``uncharted_neg_weight > 1.0``, returns a ``(B, T, 1)``
      negative-class multiplier equal to ``uncharted_neg_weight`` on valid
      intro beats strictly before the first ground-truth note.

    Zero leakage: uses only training audio stem energy and ground-truth masks.

    Args:
        inputs: Model input dict containing optional ``"transient"`` tensor.
        slots: Binary slot targets ``(B, T, 48)``.
        mask: Valid-beat mask ``(B, T)``.
        pos_weight: Positive-class BCE multiplier ``>= 1.0`` on low-drum-energy
            intro beats (``1.0`` disables).
        uncharted_neg_weight: Negative-class BCE multiplier ``>= 1.0`` on
            uncharted intro beats before the first GT note (``1.0`` disables).
        max_beats: Exclusive upper beat index eligible for intro weighting
            (``0`` disables both).

    Returns:
        Tuple ``(intro_pos_weight, intro_neg_weight)`` of optional ``(B, T, 1)``
        float32 tensors (``None`` for disabled components).

    Raises:
        ValueError: If ``pos_weight``, ``uncharted_neg_weight``, or ``max_beats``
            are invalid.
    """
    pos_w_f = float(pos_weight)
    if not math.isfinite(pos_w_f) or pos_w_f < _UNIT_WEIGHT:
        raise ValueError(
            f"intro_drumless_pos_weight must be finite and >= 1.0, got {pos_weight!r}"
        )
    neg_w_f = float(uncharted_neg_weight)
    if not math.isfinite(neg_w_f) or neg_w_f < _UNIT_WEIGHT:
        raise ValueError(
            "intro_uncharted_neg_weight must be finite and >= 1.0, "
            f"got {uncharted_neg_weight!r}"
        )
    if isinstance(max_beats, bool) or not isinstance(max_beats, int) or max_beats < 0:
        raise ValueError(
            f"intro_max_beats must be a non-negative int, got {max_beats!r}"
        )
    if (pos_w_f <= _UNIT_WEIGHT and neg_w_f <= _UNIT_WEIGHT) or max_beats == 0:
        return None, None
    if int(mask.shape[0]) == 0 or int(mask.shape[1]) == 0:
        return None, None

    n_beats = int(mask.shape[1])
    valid_b = mask > _MASK_ACTIVE_THRESHOLD
    beat_idx = torch.arange(n_beats, device=mask.device).unsqueeze(0)
    in_intro = valid_b & (beat_idx < max_beats)
    ones = torch.ones_like(mask, dtype=torch.float32)

    intro_pos_out: torch.Tensor | None = None
    if pos_w_f > _UNIT_WEIGHT:
        transient = inputs.get("transient")
        layout = _resolve_stems_layout(transient)
        if layout is not None and transient is not None:
            drum_rms_ch = layout[2][0][0]
            with torch.no_grad():
                beat_drum_rms = (
                    transient[:, :n_beats, :, drum_rms_ch].float().mean(dim=-1)
                )
                inf_val = torch.full_like(beat_drum_rms, float("inf"))
                masked_rms = torch.where(valid_b, beat_drum_rms, inf_val)
                sorted_rms, _ = torch.sort(masked_rms, dim=1)
                n_valid = valid_b.to(dtype=torch.int64).sum(dim=1)
                mid_idx = torch.clamp(
                    (n_valid - 1) // 2, min=0, max=n_beats - 1
                ).unsqueeze(1)
                song_med_rms = sorted_rms.gather(dim=1, index=mid_idx)
                low_drum_intro = in_intro & (beat_drum_rms < song_med_rms)
            intro_pos_out = torch.where(low_drum_intro, ones * pos_w_f, ones).unsqueeze(
                -1
            )

    intro_neg_out: torch.Tensor | None = None
    if neg_w_f > _UNIT_WEIGHT:
        with torch.no_grad():
            has_note = (slots > _MASK_ACTIVE_THRESHOLD).any(dim=-1) & valid_b
            seen_note = has_note.to(dtype=torch.int32).cumsum(dim=1) > 0
            uncharted_intro = in_intro & (~seen_note)
        intro_neg_out = torch.where(uncharted_intro, ones * neg_w_f, ones).unsqueeze(-1)

    return intro_pos_out, intro_neg_out
