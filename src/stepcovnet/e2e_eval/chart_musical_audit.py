"""Automated musical, acoustic, and pad-playability audit for generated `.sm` packs.

Detects chart defects that aggregate onset-F1 benchmarks miss:
- Tempo-seam bridge glitches (short ``<= 4``-beat BPM dips) and half-time grids.
- Non-monotonic / duplicate pack ``#METER`` ratings.
- Frequency-band recall gaps (kick ``30-200 Hz``, mid/vocal ``200-3 kHz``,
  isolated high/hi-hat ``5-11 kHz``) and low energy-to-density correlation.
- Intro/outro timing gaps and quiet-section false notes.
- Stage-2 pad-playability anomalies (rapid single-tap jacks and rapid
  tap/jump overlaps below ``180 ms``).
"""

from __future__ import annotations

import collections
import dataclasses
import math
import pathlib
from typing import Any

import librosa
import numpy as np

from stepcovnet.beat_tracking import lattice_halftime, onset_envelope
from stepcovnet.core import sm_media_utils
from stepcovnet.dataset_prep import simfile_parser
from stepcovnet.e2e_eval import flavor_metrics, pack_feel_audit

__all__ = [
    "ChartMusicalAuditReport",
    "DEFAULT_MIN_ISOLATED_HIGH_ENERGY_FRAC",
    "audit_output_dir",
    "audit_simfile_path",
    "find_sibling_audio",
    "format_audit_report",
]

_AUDIO_EXTS: tuple[str, ...] = (".ogg", ".mp3", ".wav", ".flac", ".m4a")
_ACTIVE_NOTE_CHARS: str = "124"
DEFAULT_MIN_ISOLATED_HIGH_ENERGY_FRAC: float = 0.05
_SUB_TEMPO_HALFTIME_BPM: float = 60.0
_CANDIDATE_HALFTIME_BPM: float = 95.0
_ACOUSTIC_HALFTIME_MAX_BPM: float = 110.0
_LATE_START_GAP_SEC: float = 4.5
_MAX_TWO_PANEL_TRILL_PCT: float = 20.0
_STRAY_PACK_EXTS: frozenset[str] = frozenset({".json", ".log", ".tmp", ".bak"})
_MEDIA_REF_TAGS: tuple[str, ...] = (
    "BANNER",
    "BACKGROUND",
    "JACKET",
    "CDTITLE",
    "LYRICSPATH",
)


def _list_stray_files(folder: pathlib.Path) -> list[str]:
    if not folder.is_dir():
        return []
    return sorted(
        p.name
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in _STRAY_PACK_EXTS
    )


def _audit_pack_hygiene(sm_path: pathlib.Path) -> list[str]:
    """Flag duplicate Artist-Title prefixes, missing media refs, and stray files."""
    flags: list[str] = []
    try:
        raw_text = sm_path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return flags
    header = sm_media_utils.extract_sm_header(raw_text)
    title = sm_media_utils.extract_sm_tag(header, "TITLE")
    artist = sm_media_utils.extract_sm_tag(header, "ARTIST")
    if (
        title
        and artist
        and sm_media_utils.strip_redundant_artist_prefix(title, artist) != title
    ):
        flags.append(f"title_artist_prefix({title})")
    folder = sm_path.parent
    for tag in _MEDIA_REF_TAGS:
        val = sm_media_utils.extract_sm_tag(header, tag)
        if val and sm_media_utils.resolve_local_file(folder, val) is None:
            flags.append(f"missing_media({tag}:{val})")
    bgc = sm_media_utils.extract_sm_tag(header, "BGCHANGES")
    if bgc:
        seen_missing_bgc: set[str] = set()
        for _beat, fields in sm_media_utils.iter_bgchange_entries(bgc):
            fname = fields[1]
            fname_low = fname.lower()
            if (
                fname
                and fname_low != "-nosongbg-"
                and sm_media_utils.resolve_local_file(folder, fname) is None
                and fname_low not in seen_missing_bgc
            ):
                seen_missing_bgc.add(fname_low)
                flags.append(f"missing_media(BGCHANGES:{fname})")
    stray = _list_stray_files(folder)
    if stray:
        flags.append(f"stray_pack_files({','.join(stray)})")
    return flags


@dataclasses.dataclass(frozen=True)
class ChartMusicalAuditReport:
    """Structured musical and playability audit summary for one `.sm` simfile."""

    sm_path: str
    song_name: str
    audio_path: str | None
    bpms: tuple[tuple[float, float], ...]
    meters: tuple[int, ...]
    audited_difficulty: str
    n_rows: int
    jump_pct: float
    hold_pct: float
    triplet_count: int
    fast_single_jacks: int
    fast_single_jack_pct: float
    fast_jump_overlaps: int
    fast_jump_overlap_pct: float
    max_mid_gap_sec: float
    two_panel_trill_pct: float = 0.0
    kick_cov_pct: float | None = None
    mid_cov_pct: float | None = None
    isolated_high_cov_pct: float | None = None
    isolated_high_count: int = 0
    energy_density_corr: float | None = None
    intro_gap_sec: float | None = None
    outro_gap_sec: float | None = None
    quiet_note_count: int = 0
    intro_dropout_sec: float = 0.0
    mid_song_dropout_sec: float = 0.0
    max_jump_drought_sec: float = 0.0
    hard_start_lag_sec: float | None = None
    repeated_percussion_crossover_runs: int = 0
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return dataclasses.asdict(self)


def find_sibling_audio(
    sm_path: pathlib.Path,
    *,
    music_tag: str | None = None,
) -> pathlib.Path | None:
    """Locate the sibling audio file for ``sm_path`` if present."""
    parent = sm_path.parent
    if music_tag:
        cand = parent / music_tag.strip()
        if cand.is_file():
            return cand
    for ext in _AUDIO_EXTS:
        matches = sorted(parent.glob(f"*{ext}"))
        if matches:
            return matches[0]
    return None


def _parse_bpms(parsed: Any) -> list[tuple[float, float]]:
    """Extract sorted ``(beat, bpm)`` segments from a parsed simfile."""
    raw = getattr(parsed, "bpms", "") or ""
    out: list[tuple[float, float]] = []
    if isinstance(raw, str):
        for tok in raw.split(","):
            if "=" not in tok:
                continue
            b_s, v_s = tok.strip().split("=", 1)
            try:
                out.append((float(b_s), float(v_s)))
            except ValueError:
                continue
    elif hasattr(raw, "__iter__"):
        for item in raw:
            if hasattr(item, "beat") and hasattr(item, "value"):
                out.append((float(item.beat), float(item.value)))
            else:
                out.append((float(item[0]), float(item[1])))
    out.sort(key=lambda pair: pair[0])
    return out


def _extract_active_rows(
    parsed: Any,
    chart: Any,
) -> list[tuple[float, float, str]]:
    """Return sorted ``(beat, time_sec, arrow_row)`` for active note rows."""
    timed = simfile_parser.time_chart_notes(parsed, chart)
    by_beat: collections.OrderedDict[float, list[Any]] = collections.OrderedDict()
    for tn in timed:
        beat = float(tn.note.beat)
        if beat not in by_beat:
            by_beat[beat] = [float(tn.time), ["0", "0", "0", "0"]]
        col = int(tn.note.column)
        if 0 <= col < 4:
            by_beat[beat][1][col] = tn.note.note_type.value
    rows: list[tuple[float, float, str]] = []
    for beat, val in by_beat.items():
        row_str = "".join(val[1])
        if any(ch in _ACTIVE_NOTE_CHARS for ch in row_str):
            rows.append((beat, float(val[0]), row_str))
    rows.sort(key=lambda item: item[1])
    return rows


def _band_peaks(
    spec: np.ndarray,
    freqs: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    f_lo: float,
    f_hi: float,
    delta: float,
) -> np.ndarray:
    """Detect normalized spectral-flux peaks in ``[f_lo, f_hi]`` Hz."""
    if spec.ndim < 2 or spec.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    mask = (freqs >= float(f_lo)) & (freqs <= float(f_hi))
    if not bool(np.any(mask)):
        return np.zeros(0, dtype=np.float64)
    band_db = librosa.power_to_db(spec[mask] ** 2 + 1e-10)
    # ``spec`` is already STFT-centered; ``center=True`` (librosa's default) shifts
    # precomputed ``S`` right by ``n_fft // (2 * hop_length)`` (~40 ms at hop=220).
    env = librosa.onset.onset_strength(
        S=band_db, sr=sr, hop_length=hop_length, center=False
    )
    if env.size < 8:
        return np.zeros(0, dtype=np.float64)
    std = float(np.std(env))
    if std <= 1e-8:
        return np.zeros(0, dtype=np.float64)
    norm = (env - float(np.mean(env))) / std
    pks = librosa.util.peak_pick(
        norm,
        pre_max=3,
        post_max=3,
        pre_avg=5,
        post_avg=5,
        delta=float(delta),
        wait=5,
    )
    return np.asarray(pks, dtype=np.float64) * (float(hop_length) / float(sr))


def _coverage_pct(
    ref_times: np.ndarray,
    note_times: np.ndarray,
    *,
    tol_sec: float = 0.035,
) -> float:
    """Return percentage of ``ref_times`` covered within ``±tol_sec`` by ``note_times``."""
    if ref_times.size == 0 or note_times.size == 0:
        return 0.0
    hits = sum(
        1 for t in ref_times if float(np.min(np.abs(note_times - float(t)))) <= tol_sec
    )
    return 100.0 * float(hits) / float(ref_times.size)


def _audit_audio_alignment(
    audio_path: pathlib.Path,
    note_times: np.ndarray,
    *,
    primary_bpm: float | None = None,
    min_high_energy_frac: float = DEFAULT_MIN_ISOLATED_HIGH_ENERGY_FRAC,
) -> dict[str, Any]:
    """Compute acoustic coverage, intro/outro gaps, energy correlation, and half-time.

    Args:
        audio_path: Path to the song audio file.
        note_times: Sorted active note timestamps in seconds.
        primary_bpm: Optional initial simfile BPM used to acoustically verify
            ``<= 110 BPM`` grids via ``lattice_halftime``.
        min_high_energy_frac: Minimum ``5-11 kHz`` fraction of total STFT frame
            power required for an isolated high-band peak to be counted (filters
            sub-5% background shakers/shimmer). Must lie in ``[0.0, 1.0]``.

    Returns:
        Dictionary of acoustic coverage, timing gap, correlation, and half-time
        verification statistics.

    Raises:
        ValueError: If ``min_high_energy_frac`` is non-finite or outside ``[0, 1]``.
    """
    min_frac = float(min_high_energy_frac)
    if not math.isfinite(min_frac) or not (0.0 <= min_frac <= 1.0):
        raise ValueError(
            f"min_high_energy_frac must be finite in [0.0, 1.0], got {min_high_energy_frac!r}"
        )
    y, sr_raw = librosa.load(str(audio_path), sr=22050, mono=True)
    sr = int(sr_raw)
    hop = 220
    if y.size == 0 or sr <= 0:
        return {
            "kick_cov_pct": 0.0,
            "mid_cov_pct": 0.0,
            "isolated_high_cov_pct": 0.0,
            "isolated_high_count": 0,
            "energy_density_corr": 0.0,
            "intro_gap_sec": 0.0,
            "outro_gap_sec": 0.0,
            "quiet_note_count": 0,
            "is_acoustic_halftime": None,
        }
    audio_dur = float(len(y)) / float(sr)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    rms_t = np.arange(rms.size, dtype=np.float64) * (float(hop) / float(sr))
    rms_peak = float(np.max(rms)) if rms.size else 0.0
    rms_db = 20.0 * np.log10(rms / (rms_peak + 1e-10) + 1e-10)
    active = rms_t[rms_db > -25.0]
    first_snd = float(active[0]) if active.size else 0.0
    last_snd = float(active[-1]) if active.size else audio_dur

    intro_gap = float(note_times[0] - first_snd) if note_times.size else audio_dur
    outro_gap = float(last_snd - note_times[-1]) if note_times.size else audio_dur
    quiet_notes = (
        int(np.sum(np.interp(note_times, rms_t, rms_db) < -28.0))
        if note_times.size and rms_t.size
        else 0
    )

    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    kick_t = _band_peaks(
        spec, freqs, sr=sr, hop_length=hop, f_lo=30.0, f_hi=200.0, delta=1.2
    )
    mid_t = _band_peaks(
        spec, freqs, sr=sr, hop_length=hop, f_lo=200.0, f_hi=3000.0, delta=1.2
    )
    high_t = _band_peaks(
        spec, freqs, sr=sr, hop_length=hop, f_lo=5000.0, f_hi=11000.0, delta=1.0
    )
    high_iso = np.asarray(
        [
            t
            for t in high_t
            if (kick_t.size == 0 or float(np.min(np.abs(kick_t - t))) > 0.045)
            and (mid_t.size == 0 or float(np.min(np.abs(mid_t - t))) > 0.045)
        ],
        dtype=np.float64,
    )
    hi_mask = (freqs >= 5000.0) & (freqs <= 11000.0)
    if high_iso.size > 0 and bool(np.any(hi_mask)) and min_frac > 0.0:
        spec_pow = np.asarray(spec, dtype=np.float64) ** 2
        tot_e = np.sum(spec_pow, axis=0) + 1e-10
        hi_frac = np.sum(spec_pow[hi_mask], axis=0) / tot_e
        # Onset flux peaks land on the rising attack edge; measure the peak
        # high-band energy fraction over [f, f + 2] (~0..+20 ms) of each hit.
        hi_pad = np.pad(hi_frac, (0, 2), mode="edge")
        hi_frac_peak = np.fmax(hi_pad[:-2], np.fmax(hi_pad[1:-1], hi_pad[2:]))
        iso_frames = np.clip(
            np.round(high_iso * (float(sr) / float(hop))).astype(np.int64),
            0,
            spec.shape[1] - 1,
        )
        high_iso = high_iso[hi_frac_peak[iso_frames] >= min_frac]

    is_acoustic_halftime: bool | None = None
    if (
        primary_bpm is not None
        and math.isfinite(primary_bpm)
        and 0.0 < float(primary_bpm) <= _ACOUSTIC_HALFTIME_MAX_BPM
    ):
        if float(primary_bpm) < _SUB_TEMPO_HALFTIME_BPM:
            is_acoustic_halftime = True
        else:
            # Match lattice.py 44.1 kHz sample rate for onset_envelope fixed windows
            # and full-bandwidth > 2 kHz backbeat symmetry.
            y_ht, sr_ht_raw = librosa.load(str(audio_path), sr=44100, mono=True)
            sr_ht = int(sr_ht_raw)
            if y_ht.size > 0 and sr_ht > 0:
                env, env_times = onset_envelope.compute_attack_onset_envelope(
                    y_ht, sr_ht
                )
                if env_times.size >= 64:
                    is_acoustic_halftime = bool(
                        lattice_halftime.should_double_halftime_track(
                            float(primary_bpm), env, env_times, [], y_ht, sr_ht
                        )
                    )

    n_win = max(1, int(audio_dur // 4.0))
    win_rms: list[float] = []
    win_nps: list[float] = []
    for idx in range(n_win):
        t0, t1 = float(idx) * 4.0, float(idx + 1) * 4.0
        mask = (rms_t >= t0) & (rms_t < t1)
        if not bool(np.any(mask)):
            continue
        r_val = float(np.mean(rms_db[mask]))
        if r_val < -28.0:
            continue
        cnt = int(np.sum((note_times >= t0) & (note_times < t1)))
        win_rms.append(r_val)
        win_nps.append(float(cnt) / 4.0)
    if (
        len(win_rms) >= 5
        and float(np.std(win_rms)) > 1e-6
        and float(np.std(win_nps)) > 1e-6
    ):
        energy_corr = float(np.corrcoef(win_rms, win_nps)[0, 1])
    else:
        energy_corr = 0.0

    return {
        "kick_cov_pct": _coverage_pct(kick_t, note_times),
        "mid_cov_pct": _coverage_pct(mid_t, note_times),
        "isolated_high_cov_pct": _coverage_pct(high_iso, note_times),
        "isolated_high_count": int(high_iso.size),
        "energy_density_corr": energy_corr,
        "intro_gap_sec": intro_gap,
        "outro_gap_sec": outro_gap,
        "sustained_intro_gap_sec": (
            float(
                note_times[0] - pack_feel_audit.first_sustained_loud_sec(rms_db, rms_t)
            )
            if note_times.size
            else audio_dur
        ),
        "sustained_outro_gap_sec": (
            float(
                pack_feel_audit.last_sustained_loud_sec(rms_db, rms_t) - note_times[-1]
            )
            if note_times.size
            else audio_dur
        ),
        "quiet_note_count": quiet_notes,
        "is_acoustic_halftime": is_acoustic_halftime,
        "_rms_db": rms_db,
        "_rms_t": rms_t,
        "_spec": spec,
        "_freqs": freqs,
        "_sr": sr,
        "_hop": hop,
    }


def audit_simfile_path(
    sm_path: str | pathlib.Path,
    *,
    audio_path: str | pathlib.Path | None = None,
    difficulty: str = "Challenge",
    with_audio: bool = True,
    fast_jack_ms: float = 180.0,
    min_high_energy_frac: float = DEFAULT_MIN_ISOLATED_HIGH_ENERGY_FRAC,
) -> ChartMusicalAuditReport:
    """Audit one `.sm` simfile for tempo, meter, acoustic, and playability issues.

    Args:
        sm_path: Path to the `.sm` simfile to audit.
        audio_path: Optional explicit audio file path; auto-discovered when None.
        difficulty: Target difficulty name to audit (falls back to last chart).
        with_audio: When True, load sibling audio for acoustic band and half-time checks.
        fast_jack_ms: Inter-step interval threshold in ms for fast single-panel jacks
            and jump overlaps.
        min_high_energy_frac: Minimum ``5-11 kHz`` spectral power fraction for
            counting isolated high-band peaks.

    Returns:
        Structured :class:`ChartMusicalAuditReport` summarizing metrics and flags.
    """
    path = pathlib.Path(sm_path)
    parsed = simfile_parser.load_simfile_path(path, encodings=("utf-8",))
    bpms = _parse_bpms(parsed)
    meters = tuple(int(ch.meter or 0) for ch in parsed.charts)

    target_diff = difficulty.strip().lower()
    matching = [
        ch for ch in parsed.charts if (ch.difficulty or "").lower() == target_diff
    ]
    chart = matching[0] if matching else parsed.charts[-1]
    rows = _extract_active_rows(parsed, chart)
    note_times = np.asarray([r[1] for r in rows], dtype=np.float64)
    n_rows = len(rows)

    n_jumps = sum(
        1 for _, _, a in rows if sum(ch_c in _ACTIVE_NOTE_CHARS for ch_c in a) >= 2
    )
    n_holds = sum(1 for _, _, a in rows if any(ch_c in "24" for ch_c in a))
    n_triplets = sum(
        1
        for beat, _, _ in rows
        if abs((beat % 1.0) - (1.0 / 3.0)) < 0.02
        or abs((beat % 1.0) - (2.0 / 3.0)) < 0.02
    )

    fast_sec = float(fast_jack_ms) / 1000.0
    s2s_jacks = 0
    jump_overlaps = 0
    for idx in range(1, n_rows):
        dt = rows[idx][1] - rows[idx - 1][1]
        if dt >= fast_sec:
            continue
        c0 = {
            c for c, ch_c in enumerate(rows[idx - 1][2]) if ch_c in _ACTIVE_NOTE_CHARS
        }
        c1 = {c for c, ch_c in enumerate(rows[idx][2]) if ch_c in _ACTIVE_NOTE_CHARS}
        if not (c0 & c1):
            continue
        if len(c0) == 1 and len(c1) == 1:
            s2s_jacks += 1
        else:
            jump_overlaps += 1

    max_gap = float(np.max(np.diff(note_times))) if note_times.size > 1 else 0.0
    s2s_pct = 100.0 * float(s2s_jacks) / float(max(1, n_rows))
    jov_pct = 100.0 * float(jump_overlaps) / float(max(1, n_rows))
    row_codes = np.asarray(
        [
            sum(
                ({"1": 1, "2": 2, "3": 3, "4": 2}.get(ch_c, 0)) * (4 ** (3 - col))
                for col, ch_c in enumerate(row_str[:4])
            )
            for _, _, row_str in rows
        ],
        dtype=np.int64,
    )
    trill_pct = 100.0 * flavor_metrics.two_panel_trill_rate(row_codes)

    flags: list[str] = []
    flags.extend(_audit_pack_hygiene(path))
    if len(bpms) > 1:
        for idx in range(len(bpms) - 1):
            dur_beats = bpms[idx + 1][0] - bpms[idx][0]
            if dur_beats <= 4.0:
                flags.append(
                    f"short_bpm_seg({bpms[idx][0]:.0f}->{bpms[idx + 1][0]:.0f}@{bpms[idx][1]:.1f})"
                )
    primary_bpm = bpms[0][1] if bpms else None
    valid_bpm = (
        primary_bpm is not None and math.isfinite(primary_bpm) and primary_bpm > 0.0
    )
    if valid_bpm and primary_bpm is not None and primary_bpm > 220.0:
        flags.append(f"very_fast_grid({primary_bpm:.1f}bpm)")
    if len(meters) > 1 and any(
        meters[idx] >= meters[idx + 1] for idx in range(len(meters) - 1)
    ):
        flags.append(f"non_strict_meters({list(meters)})")
    if s2s_pct >= 3.0:
        flags.append(f"fast_single_jacks({s2s_jacks}/{n_rows}={s2s_pct:.1f}%)")
    if jov_pct >= 5.0:
        flags.append(f"fast_jump_overlaps({jump_overlaps}/{n_rows}={jov_pct:.1f}%)")
    if trill_pct >= _MAX_TWO_PANEL_TRILL_PCT:
        flags.append(f"two_panel_trill_collapse({trill_pct:.1f}%)")

    resolved_audio: pathlib.Path | None = None
    if with_audio:
        if audio_path is not None:
            cand = pathlib.Path(audio_path)
            resolved_audio = cand if cand.is_file() else None
        else:
            resolved_audio = find_sibling_audio(
                path, music_tag=getattr(parsed, "music", None)
            )

    audio_stats: dict[str, Any] = {}
    if resolved_audio is not None:
        audio_stats = _audit_audio_alignment(
            resolved_audio,
            note_times,
            primary_bpm=primary_bpm,
            min_high_energy_frac=min_high_energy_frac,
        )
        ht_flag = audio_stats.get("is_acoustic_halftime")
        if (
            valid_bpm
            and primary_bpm is not None
            and (
                ht_flag is True
                or (ht_flag is None and primary_bpm < _CANDIDATE_HALFTIME_BPM)
            )
        ):
            flags.append(f"half_time({primary_bpm:.1f}bpm)")
        sustained_intro = audio_stats.get("sustained_intro_gap_sec")
        sustained_outro = audio_stats.get("sustained_outro_gap_sec")
        if audio_stats["intro_gap_sec"] > _LATE_START_GAP_SEC or (
            sustained_intro is not None
            and float(sustained_intro)
            > pack_feel_audit.DEFAULT_LATE_START_SUSTAINED_SEC
        ):
            gap_rep = (
                float(sustained_intro)
                if (
                    sustained_intro is not None
                    and float(sustained_intro)
                    > pack_feel_audit.DEFAULT_LATE_START_SUSTAINED_SEC
                )
                else float(audio_stats["intro_gap_sec"])
            )
            flags.append(f"late_start(+{gap_rep:.1f}s)")
        if audio_stats["outro_gap_sec"] > 6.0 or (
            sustained_outro is not None
            and float(sustained_outro) > pack_feel_audit.DEFAULT_EARLY_END_GAP_SEC
        ):
            end_rep = (
                float(sustained_outro)
                if (
                    sustained_outro is not None
                    and float(sustained_outro)
                    > pack_feel_audit.DEFAULT_EARLY_END_GAP_SEC
                )
                else float(audio_stats["outro_gap_sec"])
            )
            flags.append(f"early_end(-{end_rep:.1f}s)")
        if audio_stats["quiet_note_count"] >= 3:
            flags.append(f"quiet_notes({audio_stats['quiet_note_count']})")
        if audio_stats["energy_density_corr"] < 0.35:
            flags.append(f"low_energy_corr({audio_stats['energy_density_corr']:.2f})")
        if (
            audio_stats["isolated_high_count"] >= 30
            and audio_stats["isolated_high_cov_pct"] < 20.0
        ):
            flags.append(
                f"low_high_band_cov({audio_stats['isolated_high_cov_pct']:.1f}%/{audio_stats['isolated_high_count']})"
            )
    elif (
        valid_bpm and primary_bpm is not None and primary_bpm < _CANDIDATE_HALFTIME_BPM
    ):
        flags.append(f"half_time({primary_bpm:.1f}bpm)")

    feel = pack_feel_audit.audit_chart_feel_defects(
        parsed,
        rows,
        difficulty=str(chart.difficulty),
        extract_rows_fn=_extract_active_rows,
        chart=chart,
        rms_db=audio_stats.get("_rms_db"),
        rms_t=audio_stats.get("_rms_t"),
        spec=audio_stats.get("_spec"),
        freqs=audio_stats.get("_freqs"),
        sr=int(audio_stats.get("_sr", 22050)),
        hop_length=int(audio_stats.get("_hop", 220)),
    )
    flags.extend(feel.flags)

    return ChartMusicalAuditReport(
        sm_path=str(path),
        song_name=path.parent.name,
        audio_path=str(resolved_audio) if resolved_audio is not None else None,
        bpms=tuple(bpms),
        meters=meters,
        audited_difficulty=str(chart.difficulty),
        n_rows=n_rows,
        jump_pct=100.0 * float(n_jumps) / float(max(1, n_rows)),
        hold_pct=100.0 * float(n_holds) / float(max(1, n_rows)),
        triplet_count=n_triplets,
        fast_single_jacks=s2s_jacks,
        fast_single_jack_pct=s2s_pct,
        fast_jump_overlaps=jump_overlaps,
        fast_jump_overlap_pct=jov_pct,
        max_mid_gap_sec=max_gap,
        two_panel_trill_pct=trill_pct,
        kick_cov_pct=audio_stats.get("kick_cov_pct"),
        mid_cov_pct=audio_stats.get("mid_cov_pct"),
        isolated_high_cov_pct=audio_stats.get("isolated_high_cov_pct"),
        isolated_high_count=int(audio_stats.get("isolated_high_count", 0)),
        energy_density_corr=audio_stats.get("energy_density_corr"),
        intro_gap_sec=audio_stats.get("intro_gap_sec"),
        outro_gap_sec=audio_stats.get("outro_gap_sec"),
        quiet_note_count=int(audio_stats.get("quiet_note_count", 0)),
        intro_dropout_sec=feel.intro_dropout_sec,
        mid_song_dropout_sec=feel.mid_song_dropout_sec,
        max_jump_drought_sec=feel.max_jump_drought_sec,
        hard_start_lag_sec=feel.hard_start_lag_sec,
        repeated_percussion_crossover_runs=feel.repeated_percussion_crossover_runs,
        flags=tuple(flags),
    )


def audit_output_dir(
    root_dir: str | pathlib.Path,
    *,
    difficulty: str = "Challenge",
    with_audio: bool = True,
    min_high_energy_frac: float = DEFAULT_MIN_ISOLATED_HIGH_ENERGY_FRAC,
) -> list[ChartMusicalAuditReport]:
    """Audit all `.sm` files recursively under ``root_dir``.

    Args:
        root_dir: Directory scanned recursively for `.sm` simfiles.
        difficulty: Target difficulty name to audit per simfile.
        with_audio: When True, include acoustic alignment and half-time checks.
        min_high_energy_frac: Minimum ``5-11 kHz`` spectral power fraction for
            counting isolated high-band peaks.

    Returns:
        List of :class:`ChartMusicalAuditReport` in sorted path order.
    """
    root = pathlib.Path(root_dir)
    sm_files = sorted(root.rglob("*.sm"))
    reports = [
        audit_simfile_path(
            sm,
            difficulty=difficulty,
            with_audio=with_audio,
            min_high_energy_frac=min_high_energy_frac,
        )
        for sm in sm_files
    ]
    if root.is_dir() and reports:
        root_resolved = root.resolve()
        # Attach stray files from intermediate pack directories (e.g., output/<Pack>/)
        # and root_dir once to the first report under each affected directory.
        attached_dirs: set[pathlib.Path] = {sm.parent.resolve() for sm in sm_files}
        for idx, (sm, rep) in enumerate(zip(sm_files, reports, strict=True)):
            cur = sm.parent.parent
            extra_flags: list[str] = []
            while True:
                cur_res = cur.resolve()
                if not cur_res.is_relative_to(root_resolved):
                    break
                if cur_res not in attached_dirs:
                    attached_dirs.add(cur_res)
                    stray = _list_stray_files(cur)
                    if stray:
                        rel_dir = cur_res.relative_to(root_resolved)
                        prefix = "" if str(rel_dir) == "." else f"{rel_dir.as_posix()}/"
                        extra_flags.append(
                            f"stray_pack_files({','.join(prefix + s for s in stray)})"
                        )
                if cur_res == root_resolved:
                    break
                cur = cur.parent
            if extra_flags:
                reports[idx] = dataclasses.replace(
                    rep, flags=(*rep.flags, *extra_flags)
                )
    return reports


def format_audit_report(reports: list[ChartMusicalAuditReport]) -> str:
    """Format a compact human-readable report table across audited simfiles."""
    lines: list[str] = [f"Audited {len(reports)} simfile(s):"]
    for rep in reports:
        b0 = rep.bpms[0][1] if rep.bpms else 0.0
        lines.append(
            f"  {rep.song_name:28s} | BPM={b0:5.1f}({len(rep.bpms)}seg) "
            f"| m={list(rep.meters)} | {rep.audited_difficulty} n={rep.n_rows:3d} "
            f"j={rep.jump_pct:4.1f}% h={rep.hold_pct:4.1f}% "
            f"s2s_jack={rep.fast_single_jack_pct:4.1f}% jmp_ov={rep.fast_jump_overlap_pct:4.1f}%"
        )
        if rep.kick_cov_pct is not None:
            lines.append(
                f"      cov[K={rep.kick_cov_pct:4.1f}% M={rep.mid_cov_pct:4.1f}% "
                f"H_iso={rep.isolated_high_cov_pct:4.1f}%({rep.isolated_high_count})] "
                f"energy_r={rep.energy_density_corr:.2f}"
            )
        if rep.flags:
            lines.append(f"      FLAGS: {', '.join(rep.flags)}")
    return "\n".join(lines)
