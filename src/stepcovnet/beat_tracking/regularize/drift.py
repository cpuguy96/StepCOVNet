"""Sustained local tempo-drift detection for beat-grid regularization."""

from __future__ import annotations

import numpy as np

SUSTAINED_DRIFT_TOL_SEC: float = 0.055
SUSTAINED_DRIFT_MIN_BEATS: int = 6

__all__ = [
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
    """Return True when residuals show ``>= min_run_beats`` same-sign beats exceeding ``drift_tol_sec``.

    When ``ibi_sec`` is provided, residuals are phase-unwrapped modulo ``ibi_sec``
    so rapid ritardandos crossing ``±0.5 * ibi_sec`` never wrap sign and reset
    the sustained-drift run counter.
    """
    req = int(min_run_beats)
    if req < 1:
        raise ValueError(f"min_run_beats must be >= 1, got {min_run_beats}")
    resid = np.asarray(signed_residuals_sec, dtype=np.float64).reshape(-1)
    if resid.size < req:
        return False
    if ibi_sec is not None and float(ibi_sec) > 0.0:
        scale = 2.0 * np.pi / float(ibi_sec)
        resid = np.unwrap(resid * scale) / scale
    tol = float(drift_tol_sec)
    run_len = 0
    run_sign = 0
    for val in resid:
        if val > tol:
            cur_sign = 1
        elif val < -tol:
            cur_sign = -1
        else:
            run_len = 0
            run_sign = 0
            continue
        if cur_sign == run_sign:
            run_len += 1
        else:
            run_sign = cur_sign
            run_len = 1
        if run_len >= req:
            return True
    return False
