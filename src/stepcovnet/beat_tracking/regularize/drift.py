"""Sustained local tempo-drift detection for beat-grid regularization."""

from __future__ import annotations

import numpy as np

SUSTAINED_DRIFT_TOL_SEC: float = 0.055
SUSTAINED_DRIFT_MIN_BEATS: int = 6
SMOOTH_DRIFT_MAX_STEP_FRAC: float = 0.35

__all__ = [
    "SMOOTH_DRIFT_MAX_STEP_FRAC",
    "SUSTAINED_DRIFT_MIN_BEATS",
    "SUSTAINED_DRIFT_TOL_SEC",
    "has_sustained_local_drift",
]


def has_sustained_local_drift(
    signed_residuals_sec: np.ndarray,
    *,
    drift_tol_sec: float = SUSTAINED_DRIFT_TOL_SEC,
    min_run_beats: int = SUSTAINED_DRIFT_MIN_BEATS,
    ibi_sec: float | None = None,
) -> bool:
    """Return True when residuals show ``>= min_run_beats`` sustained drift beats.

    Counts consecutive beats with ``abs(r) > drift_tol_sec`` that keep the same
    sign, or cross the ``±0.5 * ibi_sec`` wrap boundary smoothly in the same
    direction (``abs(wrap(r[i] - r[i-1])) <= 0.35 * ibi_sec``). Unlike
    ``np.unwrap``, a single spurious half-beat cannot latch onto subsequent
    inlier beats.
    """
    req = int(min_run_beats)
    if req < 1:
        raise ValueError(f"min_run_beats must be >= 1, got {min_run_beats}")
    resid = np.asarray(signed_residuals_sec, dtype=np.float64).reshape(-1)
    if resid.size < req:
        return False
    ibi = float(ibi_sec) if ibi_sec is not None and float(ibi_sec) > 0.0 else 0.0
    max_smooth_step = SMOOTH_DRIFT_MAX_STEP_FRAC * ibi
    tol = float(drift_tol_sec)
    run_len = 0
    run_sign = 0
    prev_val = 0.0
    for val in resid:
        val_f = float(val)
        if not (abs(val_f) > tol):
            run_len = 0
            run_sign = 0
            prev_val = val_f
            continue
        cur_sign = 1 if val_f > 0.0 else -1
        if run_len == 0:
            run_len = 1
            run_sign = cur_sign
        elif cur_sign == run_sign:
            run_len += 1
        elif ibi > 0.0:
            step = ((val_f - prev_val) + 0.5 * ibi) % ibi - 0.5 * ibi
            if abs(step) <= max_smooth_step and step * float(run_sign) > 0.0:
                run_len += 1
            else:
                run_len = 1
            run_sign = cur_sign
        else:
            run_len = 1
            run_sign = cur_sign
        prev_val = val_f
        if run_len >= req:
            return True
    return False
