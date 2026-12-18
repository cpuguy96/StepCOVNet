"""Automated quality, bandwidth, Null/ITG2 sync, and zero-leakage pack audit."""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import pathlib
import re
from collections.abc import Sequence

import librosa
import numpy as np
import soundfile as sf

from stepcovnet.dataset_prep import (
    constants as prep_constants,
)
from stepcovnet.dataset_prep import (
    feature_extract,
    models,
    training_index,
)
from stepcovnet.slot48 import slots as slot48_slots
from stepcovnet.slot48 import spectral48

__all__ = [
    "ITG2_SHIFT_SEC",
    "PackSyncStats",
    "SongAuditResult",
    "apply_itg2_to_null_shift_pack",
    "audit_audio_bandwidth",
    "audit_prepared_corpus_packs",
    "collect_protected_song_keys",
    "estimate_song_flux_peak_ms",
    "normalize_title_key",
]

ITG2_SHIFT_SEC: float = 0.009
_TITLE_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclasses.dataclass(frozen=True)
class SongAuditResult:
    """Quality-gate audit outcome for one prepared song pack.

    Attributes:
        bundle: Normalized pack bundle name.
        song_id: Normalized song slug.
        title: Song display title.
        artist: Song artist.
        source_sr: Audio file sample rate in Hz (``0`` if unreadable).
        hf_ratio_db: ``14-16 kHz`` vs ``1-4 kHz`` median power ratio in dB.
        flux_peak_ms: Physical onset-flux peak residual vs beat grid in ms
            (positive = audio peak occurs after GT beat, e.g. ``+9 ms`` for ITG2).
        n_charts: Number of exported ``dance-single`` charts.
        min_meter: Minimum chart meter.
        max_meter: Maximum chart meter.
        rejected_reasons: Tuple of rejection reason codes (empty when clean).
    """

    bundle: str
    song_id: str
    title: str
    artist: str
    source_sr: int
    hf_ratio_db: float
    flux_peak_ms: float | None
    n_charts: int
    min_meter: int
    max_meter: int
    rejected_reasons: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class PackSyncStats:
    """Per-pack aggregate sync classification and retention summary.

    Attributes:
        bundle: Normalized pack bundle name.
        n_songs_total: Total songs inspected in this pack.
        n_songs_kept: Songs passing all gates (bandwidth, pad, dedup).
        n_songs_rejected: Songs failing one or more gates.
        median_flux_peak_ms: Pack median physical onset-flux peak in ms.
        iqr_flux_peak_ms: Pack interquartile range of flux peak in ms.
        sync_classification: One of ``"null_0ms"``, ``"itg2_minus9ms"``,
            ``"drifting_or_misaligned"``, or ``"insufficient_data"``.
        shifted_to_null: True if ``+0.009 s`` ITG2-to-Null conversion was applied.
    """

    bundle: str
    n_songs_total: int
    n_songs_kept: int
    n_songs_rejected: int
    median_flux_peak_ms: float | None
    iqr_flux_peak_ms: float | None
    sync_classification: str
    shifted_to_null: bool


def normalize_title_key(title: str, artist: str = "") -> tuple[str, str]:
    """Return canonical lowercase alphanumeric ``(title_slug, artist_title_slug)``."""
    t_slug = _TITLE_SLUG_RE.sub("", str(title or "").lower())
    a_slug = _TITLE_SLUG_RE.sub("", str(artist or "").lower())
    return t_slug, f"{a_slug}::{t_slug}"


def _file_sha256(path: pathlib.Path) -> str:
    """Return fast size + head/tail 64 KiB SHA-256 fingerprint of ``path``."""
    chunk_bytes = 65536
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    with path.open("rb") as fh:
        if size <= 2 * chunk_bytes:
            h.update(fh.read())
        else:
            h.update(fh.read(chunk_bytes))
            fh.seek(size - chunk_bytes)
            h.update(fh.read(chunk_bytes))
    return h.hexdigest()


def _iter_protected_chart_paths(ref_path: pathlib.Path) -> list[pathlib.Path]:
    """Return deduplicated chart JSON paths under ``ref_path``, preferring manifests."""
    idx_path = ref_path if ref_path.is_file() else ref_path / "training_index.json"
    if idx_path.is_file():
        try:
            idx_obj = training_index.load_training_index(idx_path)
            out_root = training_index.resolve_output_dir(idx_obj, idx_path)
            unique_rels = dict.fromkeys(
                e.chart_relpath for e in idx_obj.entries if e.chart_relpath
            )
            paths = [out_root / pathlib.Path(rel) for rel in unique_rels]
            if paths:
                return paths
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    scan_root = ref_path.parent if ref_path.is_file() else ref_path
    return sorted(scan_root.rglob("*.chart.json"))


def collect_protected_song_keys(
    reference_roots: Sequence[str | pathlib.Path],
) -> tuple[set[str], set[str], set[str]]:
    """Collect ``(normalized_ids, title_slugs, audio_sha256s)`` from reference corpora.

    Uses ``training_index.json`` when available (avoiding full directory walks
    over large feature caches) and falls back to ``*.chart.json`` discovery so
    new packs cannot leak songs already present in ``AllPAD``, ``OOD Cute``,
    ``OOD Sweet3``, or ``pad_expansion``.

    Args:
        reference_roots: Directories or manifest paths of protected corpora.

    Returns:
        Tuple ``(protected_ids, protected_titles, protected_sha256s)``.
    """
    ids: set[str] = set()
    titles: set[str] = set()
    hashes: set[str] = set()
    for ref in reference_roots:
        p = pathlib.Path(ref)
        if not p.exists():
            continue
        for chart_path in _iter_protected_chart_paths(p):
            try:
                raw = json.loads(chart_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            nid = str(raw.get("normalized_id", "") or "").strip().lower()
            if nid:
                ids.add(nid)
            meta = raw.get("metadata", {})
            if isinstance(meta, dict):
                t_slug, at_slug = normalize_title_key(
                    str(meta.get("title", "") or ""),
                    str(meta.get("artist", "") or ""),
                )
                if len(t_slug) >= 4:
                    titles.add(t_slug)
                if len(t_slug) >= 2 and len(at_slug) >= 6:
                    titles.add(at_slug)
            audio_name = str(raw.get("audio_filename", "") or "")
            if audio_name:
                audio_p = chart_path.parent / pathlib.Path(audio_name).name
                if audio_p.is_file():
                    hashes.add(_file_sha256(audio_p))
    return ids, titles, hashes


def audit_audio_bandwidth(
    audio_path: pathlib.Path,
    *,
    min_sr: int = 44100,
    min_hf_ratio_db: float = -48.0,
    probe_duration_sec: float = 20.0,
) -> tuple[int, float, bool]:
    """Measure source sample rate and ``14-16 kHz`` vs ``1-4 kHz`` energy ratio.

    Rejects low-sample-rate files (``< 44.1 kHz``) and heavily low-passed MP3s
    whose encoder cuts off above ``12-14 kHz``.

    Args:
        audio_path: Path to audio file.
        min_sr: Minimum acceptable source sample rate in Hz (default ``44100``).
        min_hf_ratio_db: Minimum acceptable ``14-16 kHz`` vs ``1-4 kHz`` median
            band power ratio in dB (default ``-48.0``).
        probe_duration_sec: Window length sampled from the middle of the track.

    Returns:
        Tuple ``(source_sr, hf_ratio_db, passed)``.
    """
    src_sr = 0
    total_dur = 0.0
    try:
        info = sf.info(str(audio_path))
        src_sr = int(info.samplerate)
        total_dur = float(info.duration)
    except (OSError, RuntimeError, ValueError):
        pass

    offset = (
        max(0.0, 0.5 * total_dur - 0.5 * probe_duration_sec) if total_dur > 0 else 0.0
    )
    try:
        y, loaded_sr = librosa.load(
            str(audio_path),
            sr=None,
            mono=True,
            offset=offset,
            duration=probe_duration_sec,
        )
    except (OSError, RuntimeError, ValueError):
        return src_sr, -120.0, False
    if src_sr <= 0:
        src_sr = int(loaded_sr)
    if y.size < 2048 or src_sr < int(min_sr):
        return src_sr, -120.0, False

    stft_pow = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=int(loaded_sr), n_fft=2048)
    mid_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
    hf_mask = (freqs >= 14000.0) & (freqs <= 16000.0)
    if not (np.any(mid_mask) and np.any(hf_mask)):
        return src_sr, -120.0, False
    mid_e = float(np.percentile(np.mean(stft_pow[mid_mask], axis=0), 75))
    hf_e = float(np.percentile(np.mean(stft_pow[hf_mask], axis=0), 75))
    if mid_e <= 1e-12:
        return src_sr, -120.0, False
    ratio_db = float(10.0 * np.log10(max(hf_e, 1e-15) / mid_e))
    return (
        src_sr,
        ratio_db,
        bool(src_sr >= int(min_sr) and ratio_db >= float(min_hf_ratio_db)),
    )


def estimate_song_flux_peak_ms(
    audio_path: pathlib.Path,
    pack: models.ParsedSongPack,
    *,
    max_window_ms: float = 35.0,
) -> float | None:
    """Estimate physical onset-flux peak offset relative to GT beat grid in ms.

    Positive values mean physical audio transients arrive *after* GT beats
    (e.g., ``+7..+12 ms`` for ITG2 ``-9 ms`` packs vs ``-1..+3 ms`` for Null).

    Args:
        audio_path: Song audio file path.
        pack: Parsed song pack with timing segments.
        max_window_ms: Half-window in milliseconds around each GT beat.

    Returns:
        Estimated peak offset in milliseconds, or ``None`` if timing is unusable.
    """
    segments = models.resolve_timing_segments(pack.metadata)
    if not segments or any(float(s.bpm) <= 0.0 for s in segments):
        return None
    max_time = 0.0
    for ch in pack.charts:
        if ch.times_sec:
            max_time = max(max_time, float(ch.times_sec[-1]))
    if max_time <= 2.0:
        return None
    n_beats = int(
        slot48_slots.time_to_beat(max_time, pack.metadata.offset_sec, segments)
    )
    if n_beats < 8:
        return None
    beat_times = np.array(
        [
            slot48_slots.beat_to_time_sec(float(b), pack.metadata.offset_sec, segments)
            for b in range(min(n_beats, 320))
        ],
        dtype=np.float64,
    )
    feats, f_times = spectral48.extract_spectral48_frame_features(
        audio_path, sr=spectral48.SPECTRAL48_SR, hop_length=64, device="cpu"
    )
    if feats.shape[0] < 16:
        return None
    # Sum sharp positive spectral-flux channels (8..15).
    flux = np.sum(feats[:, 8:16], axis=1).astype(np.float64)
    hop_ms = 1000.0 * 64.0 / float(spectral48.SPECTRAL48_SR)
    radius = max(1, int(round(float(max_window_ms) / hop_ms)))
    acc = np.zeros((2 * radius + 1,), dtype=np.float64)
    count = 0
    for bt in beat_times:
        c_idx = int(np.searchsorted(f_times, bt))
        if radius <= c_idx < flux.size - radius:
            acc += flux[c_idx - radius : c_idx + radius + 1]
            count += 1
    if count < 8 or float(np.max(acc)) <= 1e-8:
        return None
    peak_i = int(np.argmax(acc))
    frac = 0.0
    if 0 < peak_i < acc.size - 1:
        y0, y1, y2 = float(acc[peak_i - 1]), float(acc[peak_i]), float(acc[peak_i + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return float((peak_i - radius + frac) * hop_ms)


def apply_itg2_to_null_shift_pack(
    chart_json_path: pathlib.Path,
    *,
    shift_sec: float = ITG2_SHIFT_SEC,
) -> None:
    """Shift a prepared ``*.chart.json`` from ITG2 (-9 ms) to Null (0 ms) in place.

    Follows the exact verified conversion from ``EXP-20261209-05``:
    ``metadata.offset_sec -= shift_sec``, ``timing_segments[*].start_time_sec += shift_sec``,
    and ``charts[*].times_sec += shift_sec``.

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
    # Validate round-trip before overwriting.
    payload = pack.as_dict()
    models.ParsedSongPack.from_dict(payload)
    tmp_path = chart_json_path.with_suffix(".chart.json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(chart_json_path)


def audit_prepared_corpus_packs(
    data_root: str | pathlib.Path,
    *,
    protected_roots: Sequence[str | pathlib.Path] = (),
    min_sr: int = 44100,
    min_hf_ratio_db: float = -48.0,
    max_single_meter_only: int = 16,
    apply_sync_shift: bool = False,
    output_clean_index: pathlib.Path | None = None,
) -> tuple[list[PackSyncStats], list[SongAuditResult]]:
    """Run all 4 quality gates on a preprocessed multi-genre corpus root.

    Gates enforced:
        1. Pad-only ``dance-single`` charts (rejects empty charts or extreme
           stamina/keyboard-only single-chart meters ``> max_single_meter_only``).
        2. Full-bandwidth audio (``>= 44.1 kHz`` and ``14-16 kHz`` energy above
           ``min_hf_ratio_db``).
        3. Zero-leakage dedup against ``protected_roots`` AND internal dedup.
        4. Per-pack Null (``0 ms``) vs ITG2 (``-9 ms``) sync audit, optionally
           applying ``+0.009 s`` conversion to ITG2 packs and rejecting packs
           with misaligned/drifting sync (``|median| > 15 ms`` or ``IQR > 15 ms``).

    Args:
        data_root: Prepared corpus root containing ``training_index.json``.
        protected_roots: Protected corpora checked for zero song leakage.
        min_sr: Minimum audio sample rate in Hz.
        min_hf_ratio_db: Minimum ``14-16 kHz`` vs ``1-4 kHz`` ratio in dB.
        max_single_meter_only: Reject single-chart songs above this meter.
        apply_sync_shift: When True, shift ITG2 ``-9 ms`` packs to Null in place.
        output_clean_index: Optional path to write filtered ``training_index_clean.json``.

    Returns:
        Tuple ``(pack_stats, song_results)``.
    """
    root_p = pathlib.Path(data_root)
    idx_path, _ = training_index.locate_training_index(str(root_p))
    if idx_path is None:
        raise ValueError(f"training_index.json not found under {root_p}")
    idx_obj = training_index.load_training_index(idx_path)
    out_root = training_index.resolve_output_dir(idx_obj, idx_path)

    prot_ids, prot_titles, prot_hashes = collect_protected_song_keys(protected_roots)
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    seen_hashes: set[str] = set()

    entries_by_song: dict[str, list[training_index.TrainingIndexEntry]] = (
        collections.defaultdict(list)
    )
    for entry in idx_obj.entries:
        key = training_index.song_key(entry.normalized_bundle, entry.normalized_id)
        entries_by_song[key].append(entry)

    song_results: list[SongAuditResult] = []
    flux_by_bundle: dict[str, list[float]] = collections.defaultdict(list)
    chart_paths_by_bundle: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
    kept_song_keys: set[str] = set()

    for key, s_entries in sorted(entries_by_song.items()):
        first = s_entries[0]
        bundle = first.normalized_bundle
        nid = first.normalized_id
        chart_path = models.chart_json_path(out_root, bundle, nid)
        audio_path = out_root / first.audio_relpath
        reasons: list[str] = []

        if not chart_path.is_file() or not audio_path.is_file():
            reasons.append("missing_files")
            song_results.append(
                SongAuditResult(
                    bundle, nid, nid, "", 0, -120.0, None, 0, 0, 0, tuple(reasons)
                )
            )
            continue

        pack = feature_extract.load_parsed_chart_json(chart_path)
        title = pack.metadata.title
        artist = pack.metadata.artist
        t_slug, at_slug = normalize_title_key(title, artist)
        audio_sha = _file_sha256(audio_path)

        if (
            nid.lower() in prot_ids
            or (len(t_slug) >= 4 and t_slug in prot_titles)
            or (len(t_slug) >= 2 and len(at_slug) >= 6 and at_slug in prot_titles)
            or audio_sha in prot_hashes
        ):
            reasons.append("protected_overlap")
        elif (
            nid.lower() in seen_ids
            or (len(t_slug) >= 4 and t_slug in seen_titles)
            or (audio_sha in seen_hashes)
        ):
            reasons.append("internal_duplicate")

        meters = [int(c.summary.meter) for c in pack.charts if c.summary.num_steps > 0]
        if not meters:
            reasons.append("no_valid_charts")
        elif len(meters) == 1 and meters[0] > int(max_single_meter_only):
            reasons.append("extreme_single_meter")

        src_sr, hf_db, bw_ok = audit_audio_bandwidth(
            audio_path, min_sr=min_sr, min_hf_ratio_db=min_hf_ratio_db
        )
        if not bw_ok:
            reasons.append("low_bandwidth_audio")

        flux_ms = estimate_song_flux_peak_ms(audio_path, pack)
        if flux_ms is not None:
            flux_by_bundle[bundle].append(flux_ms)

        if not reasons:
            seen_ids.add(nid.lower())
            if len(t_slug) >= 4:
                seen_titles.add(t_slug)
            seen_hashes.add(audio_sha)
            kept_song_keys.add(key)
            chart_paths_by_bundle[bundle].append(chart_path)

        song_results.append(
            SongAuditResult(
                bundle=bundle,
                song_id=nid,
                title=title,
                artist=artist,
                source_sr=src_sr,
                hf_ratio_db=hf_db,
                flux_peak_ms=flux_ms,
                n_charts=len(meters),
                min_meter=min(meters) if meters else 0,
                max_meter=max(meters) if meters else 0,
                rejected_reasons=tuple(reasons),
            )
        )

    by_bundle: dict[str, list[SongAuditResult]] = collections.defaultdict(list)
    for res in song_results:
        by_bundle[res.bundle].append(res)

    pack_stats: list[PackSyncStats] = []
    rejected_bundles: set[str] = set()
    for bundle, items in sorted(by_bundle.items()):
        vals = flux_by_bundle.get(bundle, [])
        med: float | None = None
        iqr: float | None = None
        cls_name = "insufficient_data"
        shifted = False
        if len(vals) >= 3:
            arr = np.asarray(vals, dtype=np.float64)
            med = float(np.median(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            if iqr > 15.0 or med < -7.5 or med > 16.0:
                cls_name = "drifting_or_misaligned"
                rejected_bundles.add(bundle)
            elif med >= 4.0:
                cls_name = "itg2_minus9ms"
                if apply_sync_shift:
                    for cp in chart_paths_by_bundle.get(bundle, ()):
                        apply_itg2_to_null_shift_pack(cp, shift_sec=ITG2_SHIFT_SEC)
                    shifted = True
            else:
                cls_name = "null_0ms"
        n_kept = (
            0
            if bundle in rejected_bundles
            else sum(1 for x in items if not x.rejected_reasons)
        )
        pack_stats.append(
            PackSyncStats(
                bundle=bundle,
                n_songs_total=len(items),
                n_songs_kept=n_kept,
                n_songs_rejected=len(items) - n_kept,
                median_flux_peak_ms=med,
                iqr_flux_peak_ms=iqr,
                sync_classification=cls_name,
                shifted_to_null=shifted,
            )
        )

    if output_clean_index is not None:
        clean_entries = [
            e
            for e in idx_obj.entries
            if training_index.song_key(e.normalized_bundle, e.normalized_id)
            in kept_song_keys
            and e.normalized_bundle not in rejected_bundles
        ]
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

    return pack_stats, song_results
