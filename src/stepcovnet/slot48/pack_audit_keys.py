"""Protected-song dedup keys, full-file SHA-256, and ITG2-to-Null shift helpers."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import pathlib
import re
import unicodedata
from collections.abc import Sequence

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import feature_extract, models, training_index
from stepcovnet.slot48 import pack_ergonomics

__all__ = [
    "ITG2_SHIFT_SEC",
    "apply_itg2_to_null_shift_pack",
    "collect_protected_song_keys",
    "compute_file_sha256",
    "iter_protected_chart_paths",
    "matches_title_keys",
    "normalize_title_key",
    "record_title_keys",
    "save_clean_training_index",
]

_LOGGER = logging.getLogger(__name__)
ITG2_SHIFT_SEC: float = 0.009
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_BARE_TITLE_CROSS_ARTIST_MIN_LEN: int = 8


def _unicode_slug(text: str) -> str:
    """Return NFKC-normalized casefolded Unicode alphanumeric slug."""
    norm = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return _NON_WORD_RE.sub("", norm).replace("_", "")


def normalize_title_key(title: str, artist: str = "") -> tuple[str, str]:
    """Return canonical Unicode ``(title_slug, artist_title_slug)``.

    Preserves CJK and non-ASCII letters/digits via Unicode NFKC + casefold so
    Japanese, Korean, and accented titles never collapse to empty strings.

    Args:
        title: Song title string.
        artist: Song artist string.

    Returns:
        Tuple ``(title_slug, f"{artist_slug}::{title_slug}")``.
    """
    t_slug = _unicode_slug(title)
    a_slug = _unicode_slug(artist)
    return t_slug, f"{a_slug}::{t_slug}"


def compute_file_sha256(path: pathlib.Path) -> str:
    """Return full-file lowercase hex SHA-256 digest of ``path``.

    Args:
        path: File path to hash in 1 MiB streaming chunks.

    Returns:
        64-character hex SHA-256 digest string.
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_protected_chart_paths(
    ref_path: pathlib.Path,
    *,
    strict: bool = False,
) -> list[pathlib.Path]:
    """Return deduplicated chart JSON paths under ``ref_path``, incl. holdouts.

    Args:
        ref_path: Corpus root directory or explicit ``training_index*.json`` path.
        strict: When True, raise ``ValueError`` if an existing manifest fails
            to parse instead of silently falling back to ``rglob``.

    Returns:
        Ordered list of candidate ``*.chart.json`` paths.

    Raises:
        ValueError: When ``strict=True`` and the manifest cannot be parsed.
    """
    idx_path = ref_path if ref_path.is_file() else ref_path / "training_index.json"
    if idx_path.is_file():
        try:
            idx_obj = training_index.load_training_index(
                idx_path, include_holdouts=True
            )
            out_root = training_index.resolve_output_dir(idx_obj, idx_path)
            unique_rels = dict.fromkeys(
                e.chart_relpath for e in idx_obj.entries if e.chart_relpath
            )
            paths = [out_root / pathlib.Path(rel) for rel in unique_rels]
            if paths:
                return paths
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            if strict:
                raise ValueError(
                    f"Failed to load protected manifest {idx_path}: {exc}"
                ) from exc
            _LOGGER.warning(
                "Protected manifest %s unreadable (%s); falling back to rglob",
                idx_path,
                exc,
            )
    scan_root = ref_path.parent if ref_path.is_file() else ref_path
    return sorted(scan_root.rglob("*.chart.json"))


def _extract_chart_protected_keys(
    chart_path: pathlib.Path,
    *,
    strict: bool,
) -> tuple[str | None, tuple[str, str] | None, str | None]:
    """Read one protected chart JSON and hash its audio file if present."""
    try:
        raw = json.loads(chart_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        if strict:
            raise ValueError(
                f"Unreadable protected chart JSON {chart_path}: {exc}"
            ) from exc
        _LOGGER.warning("Skipping unreadable protected chart %s", chart_path)
        return None, None, None
    if not isinstance(raw, dict):
        if strict:
            raise ValueError(f"Protected chart JSON {chart_path} is not a JSON object")
        return None, None, None
    nid = str(raw.get("normalized_id", "") or "").strip().lower() or None
    meta = raw.get("metadata", {})
    title_artist: tuple[str, str] | None = None
    if isinstance(meta, dict):
        title_artist = (
            str(meta.get("title", "") or ""),
            str(meta.get("artist", "") or ""),
        )
    audio_sha: str | None = None
    audio_name = str(raw.get("audio_filename", "") or "")
    if audio_name:
        audio_p = chart_path.parent / pathlib.Path(audio_name).name
        if audio_p.is_file():
            audio_sha = compute_file_sha256(audio_p)
    return nid, title_artist, audio_sha


def collect_protected_song_keys(
    reference_roots: Sequence[str | pathlib.Path],
    *,
    strict: bool = False,
    workers: int = 1,
) -> tuple[set[str], set[str], set[str]]:
    """Collect ``(normalized_ids, title_keys, audio_sha256s)`` from reference corpora.

    Always preserves ``PERMANENT_HOLDOUT_NORMALIZED_IDS`` when loading manifests
    so permanent holdouts cannot leak through renamed audio/titles.

    Args:
        reference_roots: Directories or manifest paths of protected corpora.
        strict: When True, fail loud with ``FileNotFoundError`` / ``ValueError``
            on missing roots or unreadable protected JSON files instead of
            skipping them with a warning.
        workers: Thread worker count for parallel chart/audio hashing (``>= 1``).

    Returns:
        Tuple ``(protected_ids, protected_titles, protected_sha256s)``.

    Raises:
        FileNotFoundError: When ``strict=True`` and a protected root is missing.
        ValueError: When ``strict=True`` and a protected JSON is unreadable.
    """
    chart_paths: list[pathlib.Path] = []
    for ref in reference_roots:
        p = pathlib.Path(ref)
        if not p.exists():
            if strict:
                raise FileNotFoundError(f"Protected corpus root not found: {p}")
            _LOGGER.warning("Skipping missing protected corpus root: %s", p)
            continue
        chart_paths.extend(iter_protected_chart_paths(p, strict=strict))

    n_workers = max(1, int(workers))
    if n_workers > 1 and len(chart_paths) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            extracted = list(
                pool.map(
                    lambda cp: _extract_chart_protected_keys(cp, strict=strict),
                    chart_paths,
                )
            )
    else:
        extracted = [
            _extract_chart_protected_keys(cp, strict=strict) for cp in chart_paths
        ]

    ids: set[str] = set()
    titles: set[str] = set()
    hashes: set[str] = set()
    for nid, title_artist, audio_sha in extracted:
        if nid:
            ids.add(nid)
        if title_artist is not None:
            record_title_keys(title_artist[0], title_artist[1], titles)
        if audio_sha:
            hashes.add(audio_sha)
    return ids, titles, hashes


def record_title_keys(title: str, artist: str, title_keys: set[str]) -> None:
    """Record normalized title and artist-title dedup keys into ``title_keys``.

    Blank-artist entries with titles of ``>= 4`` characters or non-ASCII (e.g.,
    CJK/Vocaloid) scripts record an explicit ``"::{title_slug}"`` sentinel so
    artist-tagged re-encodes of blank-artist protected songs cannot leak while
    preserving cross-artist separation on short generic ASCII titles.

    Args:
        title: Song title string.
        artist: Song artist string.
        title_keys: Mutable set updated in place with dedup keys.
    """
    t_slug, at_slug = normalize_title_key(title, artist)
    if not t_slug:
        return
    a_slug = at_slug.split("::", 1)[0]
    if len(t_slug) >= 4:
        title_keys.add(t_slug)
    if a_slug:
        title_keys.add(at_slug)
    elif len(t_slug) >= 4 or any(ord(ch) > 127 for ch in t_slug):
        title_keys.add(f"::{t_slug}")


def matches_title_keys(
    title: str,
    artist: str,
    title_keys: set[str],
) -> bool:
    """Return True when ``(title, artist)`` matches ``title_keys``.

    Matches blank-artist protected sentinels (``"::{title_slug}"``) regardless
    of candidate artist, while requiring exact ``(artist, title)`` match on
    short generic titles (``< 8`` chars) when both songs carry artists.

    Args:
        title: Song title string.
        artist: Song artist string.
        title_keys: Set of normalized title and ``artist::title`` slugs.

    Returns:
        True if the song matches any title key.
    """
    t_slug, at_slug = normalize_title_key(title, artist)
    if not t_slug:
        return False
    if f"::{t_slug}" in title_keys:
        return True
    a_slug = at_slug.split("::", 1)[0]
    if a_slug and at_slug in title_keys:
        return True
    if not a_slug and len(t_slug) >= 4 and t_slug in title_keys:
        return True
    return len(t_slug) >= _BARE_TITLE_CROSS_ARTIST_MIN_LEN and t_slug in title_keys


def apply_itg2_to_null_shift_pack(
    chart_json_path: pathlib.Path,
    *,
    shift_sec: float = ITG2_SHIFT_SEC,
) -> None:
    """Shift a prepared ``*.chart.json`` from ITG2 (-9 ms) to Null (0 ms) in place.

    Args:
        chart_json_path: Path to prepared ``*.chart.json``.
        shift_sec: Positive shift in seconds (default ``0.009``).
    """
    pack = feature_extract.load_parsed_chart_json(chart_json_path)
    delta = float(shift_sec)
    pack.metadata.offset_sec = float(pack.metadata.offset_sec) - delta
    for seg in pack.metadata.timing_segments:
        seg.start_time_sec = float(seg.start_time_sec) + delta
    for ch in pack.charts:
        for c_seg in ch.timing_segments:
            c_seg.start_time_sec = float(c_seg.start_time_sec) + delta
        ch.times_sec = [float(t) + delta for t in ch.times_sec]
    payload = pack.as_dict()
    models.ParsedSongPack.from_dict(payload)
    tmp_path = chart_json_path.with_name(f"{chart_json_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(chart_json_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def save_clean_training_index(
    idx_obj: training_index.TrainingIndex,
    kept_song_keys: set[str],
    output_clean_index: pathlib.Path,
) -> bool:
    """Write ``training_index_clean.json`` for ``kept_song_keys``, skipping if empty.

    Args:
        idx_obj: Source training index object.
        kept_song_keys: Surviving ``song_key(bundle, id)`` identifiers.
        output_clean_index: Destination clean manifest path.

    Returns:
        True if written, False if skipped because 0 clean entries survived.
    """
    clean_entries = [
        e
        for e in idx_obj.entries
        if training_index.song_key(e.normalized_bundle, e.normalized_id)
        in kept_song_keys
        and int(e.num_steps) > 0
        and str(e.difficulty).strip().lower() in pack_ergonomics.STANDARD_DIFFICULTIES
    ]
    if not clean_entries:
        _LOGGER.warning(
            "Skipping empty clean index write at %s (0 songs kept)",
            output_clean_index,
        )
        return False
    clean_idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=idx_obj.output_dir,
        split_policy=idx_obj.split_policy,
        split_seed=idx_obj.split_seed,
        val_fraction=idx_obj.val_fraction,
        created_at=idx_obj.created_at,
        counts=training_index.counts_from_entries(clean_entries),
        entries=clean_entries,
    )
    training_index.save_training_index(clean_idx, output_clean_index)
    return True
