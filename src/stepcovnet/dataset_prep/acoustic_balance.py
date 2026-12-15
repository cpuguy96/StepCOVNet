"""Unsupervised acoustic-embedding diversity audit and inverse-density weighting."""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import pathlib
from collections.abc import Sequence

import numpy as np

from stepcovnet.dataset_prep import models, training_index

__all__ = [
    "DEFAULT_ACOUSTIC_TEMPERATURE",
    "AcousticDiversityReport",
    "audit_corpus_acoustic_diversity",
    "compute_acoustic_density_weights",
    "extract_song_acoustic_signature",
    "main",
]

DEFAULT_ACOUSTIC_TEMPERATURE: float = 0.50
_DEFAULT_SIDECAR_CANDIDATES: tuple[str, ...] = (
    ".spectral48_44k.npy",
    ".spectral48.npy",
    ".stems48_44k.npy",
    ".stems48.npy",
)


@dataclasses.dataclass(frozen=True)
class AcousticDiversityReport:
    """Unsupervised corpus acoustic & tempo diversity audit.

    Attributes:
        total_songs: Unique songs audited.
        total_charts: Total charts across audited songs.
        songs_with_features: Songs with an acoustic sidecar loaded on disk.
        bpm_lt_100: Songs with initial BPM strictly below ``100.0``.
        bpm_100_130: Songs with initial BPM in ``[100.0, 130.0)``.
        bpm_130_160: Songs with initial BPM in ``[130.0, 160.0)``.
        bpm_ge_160: Songs with initial BPM ``>= 160.0``.
        effective_diversity_ratio: Participation ratio ``(sum rho_i)^2 / (N * sum rho_i^2)``
            or inverse-density concentration metric in ``(0, 1]`` where higher
            means more evenly spread across acoustic space.
        mean_cosine_sim: Mean pairwise cosine similarity among songs with features.
        weight_p95_over_p05: 95th-to-5th percentile weight ratio at ``power=0.5``.
    """

    total_songs: int
    total_charts: int
    songs_with_features: int
    bpm_lt_100: int
    bpm_100_130: int
    bpm_130_160: int
    bpm_ge_160: int
    effective_diversity_ratio: float
    mean_cosine_sim: float
    weight_p95_over_p05: float


def _l2_normalize_1d(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 1D vector (zeros stay zero)."""
    arr = np.nan_to_num(
        np.asarray(vec, dtype=np.float32).reshape(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32, copy=False)


def extract_song_acoustic_signature(
    *,
    beat_audio: np.ndarray | None = None,
    transient_features: np.ndarray | None = None,
    bpm: float = 120.0,
) -> np.ndarray:
    """Build an unsupervised L2-normalized song acoustic/style descriptor.

    Combines whichever audio representations are already available (SSL song
    mean embedding from ``beat_audio``, mean+std spectral/stem profile from
    ``transient_features``, and log-tempo ``log2(bpm / 120)``) without relying
    on human-entered ``#GENRE`` tags.

    Args:
        beat_audio: Optional beat-aligned SSL/mel array ``(T, F, D)`` or
            ``(T, F, H, C)``.
        transient_features: Optional beat-synced spectral48/stems48 sidecar
            ``(T, F_tr, C)``.
        bpm: Song tempo in BPM (used for a smooth log-tempo component).

    Returns:
        Unit-norm float32 1D acoustic descriptor vector.
    """
    parts: list[np.ndarray] = []
    if beat_audio is not None and beat_audio.size > 0:
        arr = np.asarray(beat_audio, dtype=np.float32)
        if arr.ndim >= 2:
            flat = arr.reshape(-1, arr.shape[-1])
            parts.append(_l2_normalize_1d(np.mean(flat, axis=0)))
    if transient_features is not None and transient_features.size > 0:
        tr = np.asarray(transient_features, dtype=np.float32)
        if tr.ndim >= 2:
            flat_tr = tr.reshape(-1, tr.shape[-1])
            tr_desc = np.concatenate(
                [np.mean(flat_tr, axis=0), np.std(flat_tr, axis=0)], axis=0
            )
            parts.append(_l2_normalize_1d(tr_desc))
    bpm_safe = max(30.0, min(400.0, float(bpm) if float(bpm) > 0.0 else 120.0))
    log_bpm = math.log2(bpm_safe / 120.0)
    # 2D smooth tempo encoding (weight 0.35 relative to unit acoustic blocks).
    tempo_vec = np.array(
        [0.35 * math.tanh(log_bpm), 0.35 * (1.0 - abs(math.tanh(log_bpm)))],
        dtype=np.float32,
    )
    parts.append(tempo_vec)
    return _l2_normalize_1d(np.concatenate(parts, axis=0))


def compute_acoustic_density_weights(
    embeddings: np.ndarray,
    *,
    power: float = 0.5,
    temperature: float = DEFAULT_ACOUSTIC_TEMPERATURE,
    max_weight_ratio: float = 4.0,
) -> np.ndarray:
    """Compute unsupervised inverse-density sampling weights in acoustic space.

    Standardizes non-constant feature dimensions across the corpus so strictly
    non-negative spectral/stem channels do not collapse onto a narrow cone, then
    estimates each song's local acoustic density via a dimension-normalized RBF
    kernel: ``rho_i = mean_j exp(-||z_i - z_j||^2 / (2 * D_eff * temperature))``.
    Crowded clusters (e.g., dense 150-180 BPM EDM/anime regions) receive high
    ``rho_i`` and lower weight; sparse, underrepresented acoustic styles
    receive low ``rho_i`` and higher weight ``w_i = rho_i ** (-power)``, capped
    so ``max(w)/min(w) <= max_weight_ratio`` and normalized to mean ``1.0``.

    Args:
        embeddings: 2D array of song acoustic descriptors ``(N, D)``.
        power: Tempering exponent in ``[0.0, 1.0]`` (``0.0`` uniform, ``0.5``
            square-root inverse density, ``1.0`` full inverse density).
        temperature: Positive RBF kernel bandwidth (default ``0.50``).
        max_weight_ratio: Maximum ratio between highest and lowest weights
            (``>= 1.0``).

    Returns:
        Float64 array of positive sampling weights with shape ``(N,)`` and
        mean ``1.0``.

    Raises:
        ValueError: If ``embeddings`` is empty/non-2D or parameters are invalid.
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] == 0 or emb.shape[1] == 0:
        raise ValueError(
            f"embeddings must be non-empty 2D (N, D), got shape {emb.shape}"
        )
    p = float(power)
    temp = float(temperature)
    ratio_cap = float(max_weight_ratio)
    if p < 0.0 or p > 1.0:
        raise ValueError(f"power must be in [0.0, 1.0], got {power}")
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if ratio_cap < 1.0:
        raise ValueError(f"max_weight_ratio must be >= 1.0, got {max_weight_ratio}")
    n_items = int(emb.shape[0])
    if p == 0.0 or n_items == 1:
        return np.ones((n_items,), dtype=np.float64)

    clean = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
    centered = clean - np.mean(clean, axis=0, keepdims=True)
    sq_norms = np.sum(centered * centered, axis=1, keepdims=True)
    mean_sq_norm = float(np.mean(sq_norms))
    if mean_sq_norm <= 1e-12:
        return np.ones((n_items,), dtype=np.float64)
    sq_dist = np.maximum(sq_norms + sq_norms.T - 2.0 * (centered @ centered.T), 0.0)
    kernel = np.exp(-sq_dist / (2.0 * mean_sq_norm * temp))
    rho = np.mean(kernel, axis=1).clip(min=1e-12)

    raw = rho ** (-p)
    min_w = float(np.min(raw))
    capped = np.minimum(raw, min_w * ratio_cap)
    return capped / max(float(np.mean(capped)), 1e-12)


def _load_first_available_sidecar(
    audio_path: pathlib.Path,
    suffixes: Sequence[str],
) -> np.ndarray | None:
    """Load the first existing acoustic sidecar array sibling to ``audio_path``."""
    for suffix in suffixes:
        cand = audio_path.with_suffix(suffix)
        if cand.is_file():
            try:
                return np.load(cand, allow_pickle=False)
            except (OSError, ValueError):
                continue
    return None


def audit_corpus_acoustic_diversity(
    training_index_paths: Sequence[str | pathlib.Path],
    *,
    split: str = "all",
    sidecar_suffixes: Sequence[str] = _DEFAULT_SIDECAR_CANDIDATES,
    temperature: float = DEFAULT_ACOUSTIC_TEMPERATURE,
) -> AcousticDiversityReport:
    """Audit tempo and unsupervised acoustic-embedding spread across manifests.

    Args:
        training_index_paths: One or more ``training_index.json`` files or
            prepared data roots.
        split: Split filter (``"all"``, ``"train"``, or ``"val"``).
        sidecar_suffixes: Candidate acoustic sidecar suffixes searched per song.
        temperature: Cosine kernel temperature for local density estimation.

    Returns:
        :class:`AcousticDiversityReport` with BPM bands and embedding spread.
    """
    split_filter = None if split == "all" else split
    songs_seen: dict[str, tuple[int, float, np.ndarray | None]] = {}

    for ref in training_index_paths:
        idx_path, _ = training_index.locate_training_index(str(ref))
        if idx_path is None:
            raise ValueError(f"training_index.json not found under {ref!r}")
        idx_obj = training_index.load_training_index(idx_path)
        data_root = training_index.resolve_output_dir(idx_obj, idx_path)

        charts_per_song: dict[str, int] = collections.Counter()
        entry_by_song: dict[str, training_index.TrainingIndexEntry] = {}
        for entry in idx_obj.entries:
            if split_filter is not None and entry.split != split_filter:
                continue
            key = training_index.song_key(entry.normalized_bundle, entry.normalized_id)
            charts_per_song[key] += 1
            entry_by_song.setdefault(key, entry)

        for key, entry in entry_by_song.items():
            if key in songs_seen:
                continue
            chart_path = models.chart_json_path(
                data_root, entry.normalized_bundle, entry.normalized_id
            )
            bpm_val = 0.0
            if chart_path.is_file():
                try:
                    raw_obj = json.loads(chart_path.read_text(encoding="utf-8"))
                    meta_obj = (
                        raw_obj.get("metadata", {}) if isinstance(raw_obj, dict) else {}
                    )
                    if isinstance(meta_obj, dict):
                        bpm_val = float(meta_obj.get("initial_bpm", 0.0) or 0.0)
                except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    print(f"WARN unreadable chart metadata {chart_path}: {exc}")
            audio_p = data_root / entry.audio_relpath
            sidecar = _load_first_available_sidecar(audio_p, sidecar_suffixes)
            sig = (
                extract_song_acoustic_signature(transient_features=sidecar, bpm=bpm_val)
                if sidecar is not None
                else None
            )
            songs_seen[key] = (int(charts_per_song[key]), bpm_val, sig)

    total_songs = len(songs_seen)
    total_charts = sum(item[0] for item in songs_seen.values())
    bpm_lt_100 = sum(1 for _, b, _ in songs_seen.values() if 0.0 < b < 100.0)
    bpm_100_130 = sum(1 for _, b, _ in songs_seen.values() if 100.0 <= b < 130.0)
    bpm_130_160 = sum(1 for _, b, _ in songs_seen.values() if 130.0 <= b < 160.0)
    bpm_ge_160 = sum(1 for _, b, _ in songs_seen.values() if b >= 160.0)

    sigs_by_dim: dict[int, list[np.ndarray]] = collections.defaultdict(list)
    for _, _, sig in songs_seen.values():
        if sig is not None:
            sigs_by_dim[int(sig.shape[0])].append(sig)
    songs_with_features = sum(len(v) for v in sigs_by_dim.values())

    mean_sim = 0.0
    eff_div = 1.0
    w_ratio = 1.0
    if sigs_by_dim:
        dominant_sigs = max(sigs_by_dim.values(), key=len)
        emb = np.stack(dominant_sigs, axis=0)
        if emb.shape[0] >= 2:
            sim = np.clip(emb @ emb.T, -1.0, 1.0)
            n_f = int(emb.shape[0])
            mean_sim = float((np.sum(sim) - float(n_f)) / float(n_f * (n_f - 1)))
            w = compute_acoustic_density_weights(
                emb, power=0.5, temperature=temperature, max_weight_ratio=4.0
            )
            p05 = max(float(np.percentile(w, 5)), 1e-8)
            p95 = float(np.percentile(w, 95))
            w_ratio = p95 / p05
            # Normalized inverse-squared-weight participation ratio in (0, 1].
            eff_div = float((np.sum(w) ** 2) / (float(n_f) * np.sum(w * w)))

    return AcousticDiversityReport(
        total_songs=total_songs,
        total_charts=total_charts,
        songs_with_features=songs_with_features,
        bpm_lt_100=bpm_lt_100,
        bpm_100_130=bpm_100_130,
        bpm_130_160=bpm_130_160,
        bpm_ge_160=bpm_ge_160,
        effective_diversity_ratio=eff_div,
        mean_cosine_sim=mean_sim,
        weight_p95_over_p05=w_ratio,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for unsupervised corpus acoustic diversity audit."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit unsupervised acoustic-embedding spread and tempo coverage "
            "across prepared StepCOVNet corpora (zero human genre tags)."
        )
    )
    parser.add_argument(
        "--training_index_paths",
        nargs="+",
        required=True,
        help="One or more training_index.json paths or prepared data roots.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("all", "train", "val"),
        default="all",
        help="Manifest split filter (default: all).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_ACOUSTIC_TEMPERATURE,
        help="Cosine RBF kernel temperature (default: 0.15).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for unsupervised corpus acoustic diversity audit."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    report = audit_corpus_acoustic_diversity(
        args.training_index_paths,
        split=args.split,
        temperature=float(args.temperature),
    )
    if args.json:
        print(json.dumps(dataclasses.asdict(report), indent=2))
        return 0
    n = max(1, report.total_songs)
    print(
        f"Corpus Acoustic Diversity Audit: {report.total_songs} songs, "
        f"{report.total_charts} charts ({report.songs_with_features} with sidecars)"
    )
    print(
        f"  BPM <100: {report.bpm_lt_100:4d} ({100.0 * report.bpm_lt_100 / n:4.1f}%) | "
        f"100-130: {report.bpm_100_130:4d} ({100.0 * report.bpm_100_130 / n:4.1f}%) | "
        f"130-160: {report.bpm_130_160:4d} ({100.0 * report.bpm_130_160 / n:4.1f}%) | "
        f"160+: {report.bpm_ge_160:4d} ({100.0 * report.bpm_ge_160 / n:4.1f}%)"
    )
    print(
        f"  Mean pairwise cosine sim: {report.mean_cosine_sim:.3f} | "
        f"Effective balance ratio: {report.effective_diversity_ratio:.3f} | "
        f"p95/p05 inverse-density weight ratio: {report.weight_p95_over_p05:.2f}x"
    )
    return 0
