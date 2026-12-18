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
import pathlib
from typing import Any

import librosa
import numpy as np

from stepcovnet.dataset_prep import simfile_parser

__all__ = [
    "ChartMusicalAuditReport",
    "audit_output_dir",
    "audit_simfile_path",
    "find_sibling_audio",
    "format_audit_report",
]

_AUDIO_EXTS: tuple[str, ...] = (".ogg", ".mp3", ".wav", ".flac", ".m4a")
_ACTIVE_NOTE_CHARS: str = "124"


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
    kick_cov_pct: float | None = None
    mid_cov_pct: float | None = None
    isolated_high_cov_pct: float | None = None
    isolated_high_count: int = 0
    energy_density_corr: float | None = None
    intro_gap_sec: float | None = None
    outro_gap_sec: float | None = None
    quiet_note_count: int = 0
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
) -> dict[str, Any]:
    """Compute acoustic band coverage, intro/outro gaps, quiet notes, and energy correlation."""
    y, sr_raw = librosa.load(str(audio_path), sr=22050, mono=True)
    sr = int(sr_raw)
    hop = 220
    audio_dur = float(len(y)) / float(max(1, sr))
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
        "quiet_note_count": quiet_notes,
    }


def audit_simfile_path(
    sm_path: str | pathlib.Path,
    *,
    audio_path: str | pathlib.Path | None = None,
    difficulty: str = "Challenge",
    with_audio: bool = True,
    fast_jack_ms: float = 180.0,
) -> ChartMusicalAuditReport:
    """Audit a single `.sm` simfile for tempo, meter, acoustic, and playability issues."""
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

    flags: list[str] = []
    if len(bpms) > 1:
        for idx in range(len(bpms) - 1):
            dur_beats = bpms[idx + 1][0] - bpms[idx][0]
            if dur_beats <= 4.0:
                flags.append(
                    f"short_bpm_seg({bpms[idx][0]:.0f}->{bpms[idx + 1][0]:.0f}@{bpms[idx][1]:.1f})"
                )
    if bpms and bpms[0][1] < 95.0:
        flags.append(f"half_time({bpms[0][1]:.1f}bpm)")
    if bpms and bpms[0][1] > 220.0:
        flags.append(f"very_fast_grid({bpms[0][1]:.1f}bpm)")
    if len(meters) > 1 and any(
        meters[idx] >= meters[idx + 1] for idx in range(len(meters) - 1)
    ):
        flags.append(f"non_strict_meters({list(meters)})")
    if s2s_pct >= 3.0:
        flags.append(f"fast_single_jacks({s2s_jacks}/{n_rows}={s2s_pct:.1f}%)")
    if jov_pct >= 5.0:
        flags.append(f"fast_jump_overlaps({jump_overlaps}/{n_rows}={jov_pct:.1f}%)")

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
        audio_stats = _audit_audio_alignment(resolved_audio, note_times)
        if audio_stats["intro_gap_sec"] > 12.0:
            flags.append(f"late_start(+{audio_stats['intro_gap_sec']:.1f}s)")
        if audio_stats["outro_gap_sec"] > 6.0:
            flags.append(f"early_end(-{audio_stats['outro_gap_sec']:.1f}s)")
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
        kick_cov_pct=audio_stats.get("kick_cov_pct"),
        mid_cov_pct=audio_stats.get("mid_cov_pct"),
        isolated_high_cov_pct=audio_stats.get("isolated_high_cov_pct"),
        isolated_high_count=int(audio_stats.get("isolated_high_count", 0)),
        energy_density_corr=audio_stats.get("energy_density_corr"),
        intro_gap_sec=audio_stats.get("intro_gap_sec"),
        outro_gap_sec=audio_stats.get("outro_gap_sec"),
        quiet_note_count=int(audio_stats.get("quiet_note_count", 0)),
        flags=tuple(flags),
    )


def audit_output_dir(
    root_dir: str | pathlib.Path,
    *,
    difficulty: str = "Challenge",
    with_audio: bool = True,
) -> list[ChartMusicalAuditReport]:
    """Audit all `.sm` files recursively under ``root_dir``."""
    root = pathlib.Path(root_dir)
    sm_files = sorted(root.rglob("*.sm"))
    return [
        audit_simfile_path(sm, difficulty=difficulty, with_audio=with_audio)
        for sm in sm_files
    ]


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
