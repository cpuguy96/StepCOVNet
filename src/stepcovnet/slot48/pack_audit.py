"""Automated quality, bandwidth, Null/ITG2 sync, and zero-leakage pack audit."""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import math
import pathlib
from collections.abc import Sequence

import librosa
import numpy as np
import soundfile as sf

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import feature_extract, models, training_index
from stepcovnet.slot48 import pack_audit_keys, pack_ergonomics, spectral48
from stepcovnet.slot48 import slots as slot48_slots

# Public key/dedup/shift API re-exported from pack_audit_keys.
ITG2_SHIFT_SEC = pack_audit_keys.ITG2_SHIFT_SEC
apply_itg2_to_null_shift_pack = pack_audit_keys.apply_itg2_to_null_shift_pack
collect_protected_song_keys = pack_audit_keys.collect_protected_song_keys
compute_file_sha256 = pack_audit_keys.compute_file_sha256
matches_title_keys = pack_audit_keys.matches_title_keys
normalize_title_key = pack_audit_keys.normalize_title_key
_LOGGER = logging.getLogger(__name__)
_iter_protected_chart_paths = pack_audit_keys.iter_protected_chart_paths
_file_sha256 = pack_audit_keys.compute_file_sha256

__all__ = [
    "ITG2_SHIFT_SEC",
    "PackSyncStats",
    "SongAuditResult",
    "apply_itg2_to_null_shift_pack",
    "audit_audio_bandwidth",
    "audit_prepared_corpus_packs",
    "collect_protected_song_keys",
    "compute_file_sha256",
    "estimate_song_flux_peak_ms",
    "matches_title_keys",
    "normalize_title_key",
]


@dataclasses.dataclass(frozen=True)
class SongAuditResult:
    """Quality-gate audit outcome for one prepared song pack.

    Attributes:
        bundle: Normalized pack bundle name.
        song_id: Normalized song slug.
        title: Song display title.
        artist: Song artist.
        source_sr: Audio file sample rate in Hz (``0`` if unreadable).
        hf_ratio_db: ``14-16 kHz`` vs ``1-4 kHz`` 75th-percentile power ratio in dB.
        flux_peak_ms: Physical onset-flux peak residual vs beat grid in ms
            (positive = audio peak occurs after GT beat, e.g. ``+9 ms`` for ITG2).
        n_charts: Number of valid standard ``dance-single`` charts (excl. ``edit``).
        min_meter: Minimum standard chart meter.
        max_meter: Maximum standard chart meter.
        rejected_reasons: Tuple of rejection reason codes (empty when clean).
        max_hand_press_rate: Max ``>= 3``-panel press fraction across charts.
        max_fast_jack_100ms_rate: Max ``< 100 ms`` overlapping-panel jack fraction.
        max_dump_sub80ms_rate: Max ``< 80 ms`` inter-step dumpstream fraction.
        diversity: Optional song-level choreography/tempo diversity summary.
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
    max_hand_press_rate: float = 0.0
    max_fast_jack_100ms_rate: float = 0.0
    max_dump_sub80ms_rate: float = 0.0
    diversity: pack_ergonomics.SongDiversityMetrics | None = None


@dataclasses.dataclass(frozen=True)
class PackSyncStats:
    """Per-pack aggregate sync classification and retention summary.

    Attributes:
        bundle: Normalized pack bundle name.
        n_songs_total: Total songs inspected in this pack.
        n_songs_kept: Songs passing all gates (bandwidth, pad, sync, dedup).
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


def audit_audio_bandwidth(
    audio_path: pathlib.Path,
    *,
    min_sr: int = 44100,
    min_hf_ratio_db: float = -48.0,
    probe_duration_sec: float = 20.0,
) -> tuple[int, float, bool]:
    """Measure source sample rate and ``14-16 kHz`` vs ``1-4 kHz`` 75th-pct ratio.

    Args:
        audio_path: Path to audio file.
        min_sr: Minimum acceptable source sample rate in Hz (default ``44100``).
        min_hf_ratio_db: Minimum acceptable ``14-16 kHz`` vs ``1-4 kHz`` 75th-
            percentile band power ratio in dB (default ``-48.0``).
        probe_duration_sec: Window length sampled from the middle of the track.

    Returns:
        Tuple ``(source_sr, hf_ratio_db, passed)``.
    """
    if not math.isfinite(float(min_hf_ratio_db)):
        raise ValueError(f"min_hf_ratio_db must be finite; got {min_hf_ratio_db}")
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
    if y.size < 2048 or src_sr < int(min_sr) or not bool(np.all(np.isfinite(y))):
        return src_sr, -120.0, False

    stft_pow = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=int(loaded_sr), n_fft=2048)
    mid_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
    hf_mask = (freqs >= 14000.0) & (freqs <= 16000.0)
    if not (np.any(mid_mask) and np.any(hf_mask)):
        return src_sr, -120.0, False
    mid_e = float(np.percentile(np.mean(stft_pow[mid_mask], axis=0), 75))
    hf_e = float(np.percentile(np.mean(stft_pow[hf_mask], axis=0), 75))
    if not (math.isfinite(mid_e) and math.isfinite(hf_e) and mid_e > 1e-12):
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

    Args:
        audio_path: Song audio file path.
        pack: Parsed song pack with timing segments.
        max_window_ms: Half-window in milliseconds around each GT beat.

    Returns:
        Estimated peak offset in milliseconds, or ``None`` if timing is unusable.
    """
    ref_chart = next(
        (
            c
            for c in pack.charts
            if c.times_sec
            and str(c.summary.difficulty or "").strip().lower()
            in pack_ergonomics.STANDARD_DIFFICULTIES
        ),
        None,
    ) or next((c for c in pack.charts if c.times_sec), None)
    segments = models.resolve_timing_segments(pack.metadata, ref_chart)
    if not segments or any(
        not (math.isfinite(float(s.bpm)) and float(s.bpm) > 0.0) for s in segments
    ):
        return None
    max_time = max(
        (float(ch.times_sec[-1]) for ch in pack.charts if ch.times_sec), default=0.0
    )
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
    flux = np.sum(feats[:, 8:16], axis=1).astype(np.float64)
    hop_sec = 64.0 / float(spectral48.SPECTRAL48_SR)
    hop_ms = 1000.0 * hop_sec
    radius = max(1, int(round(float(max_window_ms) / hop_ms)))
    offsets_sec = np.arange(-radius, radius + 1, dtype=np.float64) * hop_sec
    t_min = float(f_times[0]) + radius * hop_sec
    t_max = float(f_times[-1]) - radius * hop_sec
    acc = np.zeros((2 * radius + 1,), dtype=np.float64)
    count = 0
    for bt in beat_times:
        if t_min <= float(bt) <= t_max:
            acc += np.interp(float(bt) + offsets_sec, f_times, flux)
            count += 1
    if count < 8 or float(np.max(acc)) <= 1e-8:
        return None
    peak_i = int(np.argmax(acc))
    frac = 0.0
    if 0 < peak_i < acc.size - 1:
        y0, y1, y2 = float(acc[peak_i - 1]), float(acc[peak_i]), float(acc[peak_i + 1])
        denom = min(y0 - 2.0 * y1 + y2, -1e-12)
        frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return float((peak_i - radius + frac) * hop_ms)


def audit_prepared_corpus_packs(
    data_root: str | pathlib.Path,
    *,
    protected_roots: Sequence[str | pathlib.Path] = (),
    strict_protected_roots: bool = True,
    exclude_normalized_ids: Sequence[str] = (),
    min_sr: int = 44100,
    min_hf_ratio_db: float = -48.0,
    max_single_meter_only: int = 16,
    enforce_pad_ergonomics: bool = True,
    max_hand_rate: float = pack_ergonomics.DEFAULT_MAX_HAND_RATE,
    max_fast_jack_100ms_rate: float = pack_ergonomics.DEFAULT_MAX_FAST_JACK_100MS_RATE,
    max_dump_sub80ms_rate: float = pack_ergonomics.DEFAULT_MAX_DUMP_SUB80MS_RATE,
    max_song_sync_outlier_ms: float | None = 15.0,
    max_single_diff_share: float | None = None,
    apply_sync_shift: bool = False,
    output_clean_index: pathlib.Path | None = None,
) -> tuple[list[PackSyncStats], list[SongAuditResult]]:
    """Run quality, pad-ergonomics, bandwidth, sync, and dedup gates in 4 phases.

    Phase 1 checks files, permanent holdouts / protected overlaps, pad ergonomics,
    and audio bandwidth, measuring flux offsets strictly on clean Phase-1 songs
    so rejected tracks never pollute pack sync statistics. Phase 2 classifies
    pack sync and drops drifting bundles and per-song sync outliers before
    Phase 3 performs internal dedup and optional single-diff capping (so bad
    packs never poison clean copies in later packs). Phase 4 applies ``+9 ms``
    ITG2 shifts exclusively to final surviving songs.

    Args:
        data_root: Prepared corpus root containing ``training_index.json``.
        protected_roots: Protected corpora checked for zero song leakage.
        strict_protected_roots: When True, fail loud if any protected root is
            missing or unreadable.
        exclude_normalized_ids: Extra song slugs excluded alongside permanent
            holdouts.
        min_sr: Minimum audio sample rate in Hz.
        min_hf_ratio_db: Minimum ``14-16 kHz`` vs ``1-4 kHz`` ratio in dB.
        max_single_meter_only: Reject single-difficulty songs above this meter.
        enforce_pad_ergonomics: When True, enforce keyboard hands/jacks/dumps.
        max_hand_rate: Maximum ``>= 3``-panel simultaneous press fraction.
        max_fast_jack_100ms_rate: Maximum ``< 100 ms`` overlapping-panel jack rate.
        max_dump_sub80ms_rate: Maximum ``< 80 ms`` inter-step dump fraction.
        max_song_sync_outlier_ms: Reject kept songs deviating from pack median
            by more than this ms (``None``/``<= 0`` disables).
        max_single_diff_share: Optional cap in ``[0, 1)`` on single-diff share.
        apply_sync_shift: When True, shift surviving ITG2 songs to Null in place.
        output_clean_index: Optional path to write ``training_index_clean.json``.

    Returns:
        Tuple ``(pack_stats, song_results)``.
    """
    if not math.isfinite(float(min_hf_ratio_db)):
        raise ValueError(f"min_hf_ratio_db must be finite; got {min_hf_ratio_db}")
    if max_song_sync_outlier_ms is not None and not math.isfinite(
        float(max_song_sync_outlier_ms)
    ):
        raise ValueError(
            "max_song_sync_outlier_ms must be finite when provided; "
            f"got {max_song_sync_outlier_ms}"
        )
    root_p = pathlib.Path(data_root)
    idx_path, _ = training_index.locate_training_index(str(root_p))
    if idx_path is None:
        raise ValueError(f"training_index.json not found under {root_p}")
    idx_obj = training_index.load_training_index(idx_path, include_holdouts=True)
    out_root = training_index.resolve_output_dir(idx_obj, idx_path)

    prot_ids, prot_titles, prot_hashes = collect_protected_song_keys(
        protected_roots, strict=strict_protected_roots
    )
    prot_ids.update(
        str(s).strip().lower()
        for s in (
            *prep_constants.PERMANENT_HOLDOUT_NORMALIZED_IDS,
            *exclude_normalized_ids,
        )
        if str(s).strip()
    )

    entries_by_song: dict[str, list[training_index.TrainingIndexEntry]] = (
        collections.defaultdict(list)
    )
    for entry in idx_obj.entries:
        entries_by_song[
            training_index.song_key(entry.normalized_bundle, entry.normalized_id)
        ].append(entry)

    results_by_key: dict[str, SongAuditResult] = {}
    flux_by_bundle: dict[str, list[float]] = collections.defaultdict(list)
    chart_path_by_key: dict[str, pathlib.Path] = {}
    audio_sha_by_key: dict[str, str] = {}
    kept_song_keys: set[str] = set()

    # Phase 1: static file, protected-overlap, pad-ergonomics, and bandwidth gates.
    for key, s_entries in sorted(entries_by_song.items()):
        first = s_entries[0]
        bundle = first.normalized_bundle
        nid = first.normalized_id
        chart_path = (
            out_root / pathlib.Path(first.chart_relpath)
            if first.chart_relpath
            else models.chart_json_path(out_root, bundle, nid)
        )
        audio_path = out_root / first.audio_relpath
        reasons: list[str] = []

        if not chart_path.is_file() or not audio_path.is_file():
            results_by_key[key] = SongAuditResult(
                bundle, nid, nid, "", 0, -120.0, None, 0, 0, 0, ("missing_files",)
            )
            continue

        try:
            pack = feature_extract.load_parsed_chart_json(chart_path)
        except (OSError, ValueError, json.JSONDecodeError):
            results_by_key[key] = SongAuditResult(
                bundle, nid, nid, "", 0, -120.0, None, 0, 0, 0, ("corrupt_chart_json",)
            )
            continue
        title = pack.metadata.title
        artist = pack.metadata.artist
        audio_sha = compute_file_sha256(audio_path)

        if (
            nid.lower() in prot_ids
            or matches_title_keys(title, artist, prot_titles)
            or audio_sha in prot_hashes
        ):
            reasons.append("protected_overlap")

        _, pad_reasons, div = pack_ergonomics.evaluate_pad_legality(
            pack,
            max_hand_rate=max_hand_rate,
            max_fast_jack_100ms_rate=max_fast_jack_100ms_rate,
            max_dump_sub80ms_rate=max_dump_sub80ms_rate,
            max_single_meter_only=max_single_meter_only,
        )
        std_meters = [
            int(c.summary.meter)
            for c in pack.charts
            if c.summary.num_steps > 0
            and len(c.arrow_rows) > 0
            and len(c.times_sec) > 0
            and str(c.summary.difficulty or "").strip().lower()
            in pack_ergonomics.STANDARD_DIFFICULTIES
        ]
        if enforce_pad_ergonomics:
            reasons.extend(pad_reasons)
        elif not std_meters:
            reasons.append("no_valid_charts")
        elif div.n_standard_diffs == 1 and max(std_meters) > int(max_single_meter_only):
            reasons.append("extreme_single_meter")

        src_sr, hf_db, bw_ok = audit_audio_bandwidth(
            audio_path, min_sr=min_sr, min_hf_ratio_db=min_hf_ratio_db
        )
        if not bw_ok:
            reasons.append("low_bandwidth_audio")

        flux_ms: float | None = None
        if not reasons:
            flux_ms = estimate_song_flux_peak_ms(audio_path, pack)
            if flux_ms is not None:
                flux_by_bundle[bundle].append(flux_ms)
            kept_song_keys.add(key)
            chart_path_by_key[key] = chart_path
            audio_sha_by_key[key] = audio_sha

        results_by_key[key] = SongAuditResult(
            bundle=bundle,
            song_id=nid,
            title=title,
            artist=artist,
            source_sr=src_sr,
            hf_ratio_db=hf_db,
            flux_peak_ms=flux_ms,
            n_charts=div.n_standard_diffs,
            min_meter=min(std_meters) if std_meters else 0,
            max_meter=max(std_meters) if std_meters else 0,
            rejected_reasons=tuple(reasons),
            max_hand_press_rate=div.max_hand_press_rate,
            max_fast_jack_100ms_rate=div.max_fast_jack_100ms_rate,
            max_dump_sub80ms_rate=div.max_dump_sub80ms_rate,
            diversity=div,
        )

    keys_by_bundle: dict[str, list[str]] = collections.defaultdict(list)
    for key, res in results_by_key.items():
        keys_by_bundle[res.bundle].append(key)

    # Phase 2: pack-level sync classification & per-song outlier rejection.
    rejected_bundles: set[str] = set()
    bundle_sync: dict[str, tuple[float | None, float | None, str]] = {}
    outlier_tol = (
        float(max_song_sync_outlier_ms)
        if max_song_sync_outlier_ms is not None and float(max_song_sync_outlier_ms) > 0
        else None
    )
    for bundle, b_keys in sorted(keys_by_bundle.items()):
        med, iqr, cls_name = pack_ergonomics.classify_pack_flux_offsets(
            flux_by_bundle.get(bundle, ())
        )
        bundle_sync[bundle] = (med, iqr, cls_name)
        if cls_name == "drifting_or_misaligned":
            rejected_bundles.add(bundle)
            for key in b_keys:
                kept_song_keys.discard(key)
                res = results_by_key[key]
                results_by_key[key] = dataclasses.replace(
                    res, rejected_reasons=(*res.rejected_reasons, "pack_drifting_sync")
                )
        elif med is not None and outlier_tol is not None:
            for key in b_keys:
                res = results_by_key[key]
                if (
                    key in kept_song_keys
                    and res.flux_peak_ms is not None
                    and abs(res.flux_peak_ms - med) > outlier_tol
                ):
                    kept_song_keys.discard(key)
                    results_by_key[key] = dataclasses.replace(
                        res,
                        rejected_reasons=(*res.rejected_reasons, "song_sync_outlier"),
                    )

    # Phase 3: internal dedup (val before train, multi-diff preferred) & single-diff cap.
    seen_ids: set[str] = set()
    seen_title_keys: set[str] = set()
    seen_hashes: set[str] = set()
    ordered_survivors = sorted(
        kept_song_keys,
        key=lambda k: (
            0 if entries_by_song[k][0].split == training_index.SPLIT_VAL else 1,
            -results_by_key[k].n_charts,
            k,
        ),
    )
    for key in ordered_survivors:
        res = results_by_key[key]
        nid_l = res.song_id.lower()
        sha = audio_sha_by_key[key]
        is_dup = (
            nid_l in seen_ids
            or sha in seen_hashes
            or matches_title_keys(res.title, res.artist, seen_title_keys)
        )
        if is_dup:
            kept_song_keys.discard(key)
            results_by_key[key] = dataclasses.replace(
                res, rejected_reasons=(*res.rejected_reasons, "internal_duplicate")
            )
            continue
        seen_ids.add(nid_l)
        seen_hashes.add(sha)
        pack_audit_keys.record_title_keys(res.title, res.artist, seen_title_keys)

    if max_single_diff_share is not None:
        single_keys = [
            key for key in sorted(kept_song_keys) if results_by_key[key].n_charts == 1
        ]
        overflow = pack_ergonomics.select_single_diff_overflow_keys(
            single_keys,
            len(kept_song_keys) - len(single_keys),
            max_single_diff_share,
        )
        for key in sorted(overflow):
            kept_song_keys.discard(key)
            res = results_by_key[key]
            results_by_key[key] = dataclasses.replace(
                res,
                rejected_reasons=(*res.rejected_reasons, "single_diff_cap_exceeded"),
            )

    # Phase 4: apply ITG2 +9 ms shift strictly to final surviving kept songs.
    pack_stats: list[PackSyncStats] = []
    for bundle, b_keys in sorted(keys_by_bundle.items()):
        med, iqr, cls_name = bundle_sync[bundle]
        bundle_kept = [key for key in b_keys if key in kept_song_keys]
        shift_targets = [
            key for key in bundle_kept if results_by_key[key].flux_peak_ms is not None
        ]
        shifted = False
        if cls_name == "itg2_minus9ms" and apply_sync_shift and shift_targets:
            for key in shift_targets:
                apply_itg2_to_null_shift_pack(
                    chart_path_by_key[key], shift_sec=ITG2_SHIFT_SEC
                )
            shifted = True
        pack_stats.append(
            PackSyncStats(
                bundle=bundle,
                n_songs_total=len(b_keys),
                n_songs_kept=len(bundle_kept),
                n_songs_rejected=len(b_keys) - len(bundle_kept),
                median_flux_peak_ms=med,
                iqr_flux_peak_ms=iqr,
                sync_classification=cls_name,
                shifted_to_null=shifted,
            )
        )

    song_results = [results_by_key[key] for key in sorted(results_by_key)]

    if output_clean_index is not None:
        clean_entries = [
            e
            for e in idx_obj.entries
            if training_index.song_key(e.normalized_bundle, e.normalized_id)
            in kept_song_keys
            and int(e.num_steps) > 0
            and str(e.difficulty).strip().lower()
            in pack_ergonomics.STANDARD_DIFFICULTIES
        ]
        if clean_entries:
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
        else:
            _LOGGER.warning(
                "Skipping empty clean index write at %s (0 songs kept)",
                output_clean_index,
            )

    return pack_stats, song_results
