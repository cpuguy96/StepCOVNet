"""Pre-warm a portable generic-CPU Numba cache seed for librosa in CI/pytest."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import pathlib
from collections.abc import Sequence

# Deterministic timestamp applied to installed librosa `.py` sources so Numba's
# `(mtime, size)` cache stamp matches across fresh CI virtual environments.
FIXED_LIBROSA_MTIME: int = 1700000000
_WARM_SAMPLE_RATE: int = 22050
_WARM_DURATION_SECONDS: int = 2
_WARM_TONE_HZ: float = 440.0
_WARM_STRETCH_RATE: float = 1.03
_WARM_PITCH_STEPS: float = 1.0


def normalize_package_mtimes(
    package_dir: pathlib.Path,
    *,
    mtime: int = FIXED_LIBROSA_MTIME,
) -> int:
    """Normalize ``*.py`` mtimes under ``package_dir`` for deterministic Numba stamps.

    Args:
        package_dir: Root directory of an installed Python package (e.g. ``librosa``).
        mtime: POSIX epoch timestamp in seconds to apply.

    Returns:
        Number of Python files whose mtime was updated.
    """
    if not package_dir.is_dir():
        return 0
    updated = 0
    for py_path in sorted(package_dir.rglob("*.py")):
        if not py_path.is_file():
            continue
        st = py_path.stat()
        if int(st.st_mtime) != mtime:
            os.utime(py_path, (mtime, mtime))
            updated += 1
    return updated


def has_populated_numba_cache(cache_dir: pathlib.Path) -> bool:
    """Return True when ``cache_dir`` already contains compiled ``.nbi`` and ``.nbc`` files.

    Args:
        cache_dir: Candidate Numba cache directory.

    Returns:
        True if both index (``.nbi``) and data (``.nbc``) cache files are present.
    """
    if not cache_dir.is_dir():
        return False
    return any(cache_dir.rglob("*.nbi")) and any(cache_dir.rglob("*.nbc"))


def _resolve_librosa_package_dir() -> pathlib.Path | None:
    """Locate the installed ``librosa`` package directory without importing it."""
    spec = importlib.util.find_spec("librosa")
    if spec is None or not spec.submodule_search_locations:
        return None
    return pathlib.Path(next(iter(spec.submodule_search_locations)))


def warm_librosa_numba_kernels(
    cache_dir: pathlib.Path,
    *,
    librosa_dir: pathlib.Path | None = None,
    force: bool = False,
) -> bool:
    """Normalize librosa mtimes and compile its Numba kernels once into ``cache_dir``.

    Args:
        cache_dir: Destination directory for precompiled Numba ``.nbi``/``.nbc`` files.
        librosa_dir: Optional override path for the installed ``librosa`` package.
        force: Re-run warmup even when ``cache_dir`` already contains cache files.

    Returns:
        True when warmup ran to populate the cache, False on an existing cache hit.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir = _resolve_librosa_package_dir() if librosa_dir is None else librosa_dir
    if pkg_dir is not None:
        normalize_package_mtimes(pkg_dir)
    if not force and has_populated_numba_cache(cache_dir):
        return False

    os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)
    os.environ.setdefault("NUMBA_CPU_NAME", "generic")
    os.environ.setdefault("NUMBA_CPU_FEATURES", "")

    np = importlib.import_module("numpy")
    librosa = importlib.import_module("librosa")

    n_samples = _WARM_SAMPLE_RATE * _WARM_DURATION_SECONDS
    t = np.arange(n_samples, dtype=np.float32) / float(_WARM_SAMPLE_RATE)
    y = np.sin(2.0 * np.pi * _WARM_TONE_HZ * t).astype(np.float32)
    librosa.feature.melspectrogram(y=y, sr=_WARM_SAMPLE_RATE)
    onset_env = librosa.onset.onset_strength(y=y, sr=_WARM_SAMPLE_RATE)
    librosa.beat.beat_track(onset_envelope=onset_env, sr=_WARM_SAMPLE_RATE)
    librosa.onset.onset_detect(onset_envelope=onset_env, sr=_WARM_SAMPLE_RATE)
    librosa.effects.time_stretch(y, rate=_WARM_STRETCH_RATE)
    librosa.effects.pitch_shift(y, sr=_WARM_SAMPLE_RATE, n_steps=_WARM_PITCH_STEPS)
    librosa.decompose.hpss(librosa.stft(y))
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to normalize librosa mtimes and warm a Numba cache seed.

    Args:
        argv: Optional command-line argument list.

    Returns:
        Process exit code (``0`` on success).
    """
    parser = argparse.ArgumentParser(
        description="Normalize librosa mtimes and pre-warm a portable Numba cache seed."
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        required=True,
        help="Target directory for precompiled Numba .nbi/.nbc files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run kernel warmup even when the cache directory is already populated.",
    )
    args = parser.parse_args(argv)
    warmed = warm_librosa_numba_kernels(args.cache_dir, force=bool(args.force))
    status = "warmed" if warmed else "hit"
    print(f"[numba-cache] {status}: {args.cache_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
