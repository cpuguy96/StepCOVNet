"""Eval-time adversarial audio invariance gate for ID canary subsets."""

from __future__ import annotations

import collections
import collections.abc as cabc
import dataclasses
import datetime
import math
import pathlib
import re
import tempfile
import time
from typing import Any

import numpy as np
import soundfile as sf

from stepcovnet.e2e_eval import runner, types
from stepcovnet.e2e_eval.forensics import adversarial_transforms

SCHEMA_VERSION = 1
DEFAULT_CANARY_SONGS = 16
VERDICT_PASS = "PASS"
VERDICT_WARN = "WARN"

AudioTransformSpec = adversarial_transforms.AudioTransformSpec
DEFAULT_SAMPLE_RATE = adversarial_transforms.DEFAULT_SAMPLE_RATE
DEFAULT_TRANSFORM_SPECS = adversarial_transforms.DEFAULT_TRANSFORM_SPECS
apply_audio_transform = adversarial_transforms.apply_audio_transform
apply_bitrate_bandlimit = adversarial_transforms.apply_bitrate_bandlimit
apply_pitch_shift = adversarial_transforms.apply_pitch_shift
apply_stem_balance = adversarial_transforms.apply_stem_balance
apply_sync_jitter = adversarial_transforms.apply_sync_jitter
apply_tempo_stretch = adversarial_transforms.apply_tempo_stretch
build_synthetic_canary_songs = adversarial_transforms.build_synthetic_canary_songs
transform_song_group = adversarial_transforms.transform_song_group

BLIND_OOD_SUITE_TOKENS = (
    "cute",
    "sweet_arrows",
    "sweet3",
    "mg_ood",
    "ood",
    "ood_multigenre",
    "eval_e2e_multigenre",
)
BLIND_OOD_BUNDLE_NAMES = (
    "fraxtil_s_cute_charts",
    "sweet_arrows_and_hella_steps_vol_1",
    "sweet_arrows_and_hella_steps_vol_2",
    "sweet_arrows_and_hella_steps_vol_3",
    "tsunamix_iii",
    "ood_multigenre",
)
_OOD_SUBSTRINGS = (
    *BLIND_OOD_SUITE_TOKENS[1:4],
    *BLIND_OOD_SUITE_TOKENS[5:],
    *BLIND_OOD_BUNDLE_NAMES,
)
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_OOD_TOKEN_RE = re.compile(
    r"(?:^|[^a-z])(?:"
    r"cute|sweet_?arrows|sweet_?3|mg_?ood|mg_?198|blind_?(?:mg|ood|suite)|ood"
    r")(?:$|[^a-z])"
)
_CORE_KEYS = ("ev_f1_20ms", "matched_hold_f1", "matched_jump_f1", "density_ratio")
type AudioMap = cabc.Mapping[str, tuple[np.ndarray, int]]
type EvalCallback = cabc.Callable[
    [cabc.Sequence[types.E2eSongGroup], AudioTransformSpec | None, AudioMap],
    cabc.Mapping[str, Any],
]


@dataclasses.dataclass(frozen=True)
class InvarianceThresholds:
    """Delta tolerances and weights for invariance gating.

    Attributes:
        max_ev20_drop: Max allowed drop in ``ev_f1_20ms``.
        max_hold_f1_drop: Max allowed drop in ``matched_hold_f1``.
        max_jump_f1_drop: Max allowed drop in ``matched_jump_f1``.
        max_abs_density_delta: Max allowed ``|delta_density|``.
        min_invariance_score: Minimum aggregate score for ``PASS``.
        weight_ev20: Penalty weight for ``ev_f1_20ms`` drops.
        weight_hold_f1: Penalty weight for ``matched_hold_f1`` drops.
        weight_jump_f1: Penalty weight for ``matched_jump_f1`` drops.
        weight_density: Penalty weight for ``|delta_density|``.
    """

    max_ev20_drop: float = 0.05
    max_hold_f1_drop: float = 0.08
    max_jump_f1_drop: float = 0.08
    max_abs_density_delta: float = 0.08
    min_invariance_score: float = 0.85
    weight_ev20: float = 0.45
    weight_hold_f1: float = 0.20
    weight_jump_f1: float = 0.20
    weight_density: float = 0.15


def validate_id_only_suite(
    suite_name: str,
    *,
    song_groups: cabc.Sequence[types.E2eSongGroup] = (),
    training_index_paths: cabc.Sequence[str | pathlib.Path] = (),
) -> None:
    """Hard-reject Blind OOD suites, manifests, and songs.

    Args:
        suite_name: Suite or run label to check.
        song_groups: Loaded songs validated on ``song_key`` and ``audio_path``.
        training_index_paths: Manifest paths validated against Blind OOD tokens.

    Raises:
        ValueError: If any Blind OOD token or bundle is detected.
    """
    checks = [
        ("suite", suite_name),
        *(("manifest", str(p)) for p in training_index_paths),
    ]
    for song in song_groups:
        checks.extend((("song_key", song.song_key), ("audio_path", song.audio_path)))
    for label, raw in checks:
        norm = _CAMEL_RE.sub(r"\1_\2", raw.strip()).lower().replace("\\", "/")
        if not norm:
            continue
        reason = next((p for p in _OOD_SUBSTRINGS if p in norm), None)
        if reason is None:
            m = _OOD_TOKEN_RE.search(norm)
            reason = m.group(0).strip("_-./ ") if m else None
        if reason is not None:
            raise ValueError(
                f"Blind OOD firewall rejected {label} {raw!r} (matched {reason!r}); "
                "adversarial invariance runs strictly on ID canary subsets."
            )


def select_stratified_canary_songs(
    song_groups: cabc.Sequence[types.E2eSongGroup],
    *,
    max_songs: int = DEFAULT_CANARY_SONGS,
    seed: int = 42,
) -> list[types.E2eSongGroup]:
    """Select a deterministic ID canary subset stratified by source, BPM, and density.

    Args:
        song_groups: Candidate ID songs.
        max_songs: Maximum songs to keep (default ``16``).
        seed: Fixed RNG seed for intra-bin ordering.

    Returns:
        Sorted list of selected ID canary songs.

    Raises:
        ValueError: If ``max_songs <= 0`` or any song triggers Blind OOD firewall.
    """
    if max_songs <= 0:
        raise ValueError(f"max_songs must be positive, got {max_songs}")
    validate_id_only_suite("id_canary_selection", song_groups=song_groups)
    ordered = sorted(song_groups, key=lambda s: s.song_key)
    if len(ordered) <= max_songs:
        return ordered
    buckets: dict[tuple[str, str, str], list[types.E2eSongGroup]] = (
        collections.defaultdict(list)
    )
    for s in ordered:
        probe = f"{s.song_key} {s.audio_path}".lower().replace("\\", "/")
        src = (
            "mg"
            if "multigenre" in probe
            else (
                "allpad"
                if any(t in probe for t in ("final_data", "fraxtil", "allpad"))
                else "other"
            )
        )
        bpm = "low" if s.gt_bpm < 120.0 else ("mid" if s.gt_bpm < 150.0 else "high")
        md = float(np.mean([c.target_density for c in s.charts])) if s.charts else 0.0
        dens = "low" if md < 3.0 else ("mid" if md < 5.0 else "high")
        buckets[(src, bpm, dens)].append(s)
    rng, keys = np.random.default_rng(int(seed)), sorted(buckets)
    for k in keys:
        items = buckets[k]
        buckets[k] = [items[int(i)] for i in rng.permutation(len(items))]
    selected: list[types.E2eSongGroup] = []
    r = 0
    while len(selected) < max_songs and any(r < len(buckets[k]) for k in keys):
        for k in keys:
            if r < len(buckets[k]) and len(selected) < max_songs:
                selected.append(buckets[k][r])
        r += 1
    return sorted(selected, key=lambda s: s.song_key)


def extract_core_metrics(
    report_or_metrics: cabc.Mapping[str, Any], *, mode: str = types.MODE_E2E
) -> dict[str, float]:
    """Return normalized core metrics from an ``e2e_eval`` report or flat dict."""
    modes = report_or_metrics.get("modes")
    src = modes[mode] if isinstance(modes, cabc.Mapping) else report_or_metrics
    return {k: float(src.get(k, 0.0)) for k in _CORE_KEYS}


def score_transform_invariance(
    baseline_metrics: cabc.Mapping[str, float],
    perturbed_metrics: cabc.Mapping[str, float],
    thresholds: InvarianceThresholds = InvarianceThresholds(),
) -> dict[str, Any]:
    """Score baseline-vs-perturbed deltas against tolerance ``thresholds``.

    Args:
        baseline_metrics: Baseline core metric dict.
        perturbed_metrics: Perturbed core metric dict.
        thresholds: Gate tolerances and score weights.

    Returns:
        Dict with ``delta_ev20``, ``delta_hold_f1``, ``delta_jump_f1``,
        ``delta_density``, ``invariance_score``, ``verdict``, and ``breaches``.
    """
    d_ev = float(perturbed_metrics["ev_f1_20ms"]) - float(
        baseline_metrics["ev_f1_20ms"]
    )
    d_h = float(perturbed_metrics["matched_hold_f1"]) - float(
        baseline_metrics["matched_hold_f1"]
    )
    d_j = float(perturbed_metrics["matched_jump_f1"]) - float(
        baseline_metrics["matched_jump_f1"]
    )
    d_d = float(perturbed_metrics["density_ratio"]) - float(
        baseline_metrics["density_ratio"]
    )
    breaches = [
        msg
        for hit, msg in (
            (
                -d_ev > thresholds.max_ev20_drop,
                f"delta_ev20={d_ev:+.4f} < -{thresholds.max_ev20_drop:.4f}",
            ),
            (
                -d_h > thresholds.max_hold_f1_drop,
                f"delta_hold_f1={d_h:+.4f} < -{thresholds.max_hold_f1_drop:.4f}",
            ),
            (
                -d_j > thresholds.max_jump_f1_drop,
                f"delta_jump_f1={d_j:+.4f} < -{thresholds.max_jump_f1_drop:.4f}",
            ),
            (
                abs(d_d) > thresholds.max_abs_density_delta,
                f"|delta_density|={abs(d_d):.4f} > {thresholds.max_abs_density_delta:.4f}",
            ),
        )
        if hit
    ]
    w = (
        thresholds.weight_ev20,
        thresholds.weight_hold_f1,
        thresholds.weight_jump_f1,
        thresholds.weight_density,
    )
    drop = (
        w[0] * max(0.0, -d_ev)
        + w[1] * max(0.0, -d_h)
        + w[2] * max(0.0, -d_j)
        + w[3] * abs(d_d)
    ) / max(sum(w), 1e-9)
    score = max(0.0, min(1.0, 1.0 - drop))
    if score < thresholds.min_invariance_score:
        breaches.append(
            f"invariance_score={score:.4f} < {thresholds.min_invariance_score:.4f}"
        )
    return {
        "delta_ev20": d_ev,
        "delta_hold_f1": d_h,
        "delta_jump_f1": d_j,
        "delta_density": d_d,
        "invariance_score": score,
        "verdict": VERDICT_PASS if not breaches else VERDICT_WARN,
        "breaches": breaches,
    }


def _dry_run_eval(
    songs: cabc.Sequence[types.E2eSongGroup],
    spec: AudioTransformSpec | None,
    audio_by_song: AudioMap,
) -> dict[str, float]:
    """Return deterministic baseline-calibrated metrics for ``--dry-run``."""
    del songs, spec
    ok = bool(audio_by_song) and all(
        math.isfinite(float(np.mean(w * w))) for w, _ in audio_by_song.values()
    )
    return {
        "ev_f1_20ms": 0.90 if ok else 0.0,
        "matched_hold_f1": 0.80 if ok else 0.0,
        "matched_jump_f1": 0.82 if ok else 0.0,
        "density_ratio": 1.0 if ok else 0.0,
    }


def _real_e2e_eval(
    songs: cabc.Sequence[types.E2eSongGroup],
    spec: AudioTransformSpec | None,
    audio_by_song: AudioMap,
    *,
    onset_model: Any,
    arrow_model: Any,
    mode: str,
    device: Any,
    seed: int,
    decoding: types.E2eDecodingConfig | None = None,
    clip_sec: float = 0.0,
    allow_baseline_mert_cache: bool = False,
) -> dict[str, Any]:
    """Evaluate full unclipped audio; both baseline and perturbed disable MERT cache by default."""
    if not math.isfinite(float(clip_sec)) or float(clip_sec) != 0.0:
        raise ValueError(
            f"Real E2E adversarial eval requires clip_sec=0.0 (full audio), got {clip_sec!r}; "
            "clipped WAVs would misalign with full ground-truth charts."
        )
    if spec is None:
        base_cache = bool(
            allow_baseline_mert_cache
            and (True if decoding is None else decoding.use_mert_cache)
        )
        cfg = (
            types.E2eDecodingConfig(seed=int(seed), use_mert_cache=base_cache)
            if decoding is None
            else dataclasses.replace(
                decoding, seed=int(seed), use_mert_cache=base_cache
            )
        )
        return runner.evaluate_e2e_pipeline(
            songs, onset_model, arrow_model, modes=(mode,), decoding=cfg, device=device
        )
    cfg = (
        types.E2eDecodingConfig(seed=int(seed), use_mert_cache=False)
        if decoding is None
        else dataclasses.replace(decoding, seed=int(seed), use_mert_cache=False)
    )
    with tempfile.TemporaryDirectory(prefix="stepcovnet_adv_") as tmp:
        tmp_songs = []
        for idx, s in enumerate(songs):
            w, sr = audio_by_song[s.song_key]
            p = pathlib.Path(tmp) / f"adv_{idx:03d}.wav"
            sf.write(str(p), w.T if w.ndim == 2 else w, int(sr))
            tmp_songs.append(dataclasses.replace(s, audio_path=str(p)))
        return runner.evaluate_e2e_pipeline(
            tmp_songs,
            onset_model,
            arrow_model,
            modes=(mode,),
            decoding=cfg,
            device=device,
        )


def _load_disk_audio(
    canary: cabc.Sequence[types.E2eSongGroup], clip_sec: float
) -> dict[str, tuple[np.ndarray, int]]:
    """Load waveforms for selected canary songs into memory."""
    out: dict[str, tuple[np.ndarray, int]] = {}
    for s in canary:
        w, sr = sf.read(s.audio_path, dtype="float32", always_2d=False)
        if clip_sec > 0.0:
            cap = max(1, int(round(clip_sec * float(sr))))
            w = w[:cap] if w.ndim == 1 else w[:cap, :]
        out[s.song_key] = (
            np.asarray(w.T if w.ndim == 2 else w, np.float32),
            int(sr),
        )
    return out


def run_adversarial_invariance_gate(
    song_groups: cabc.Sequence[types.E2eSongGroup],
    *,
    suite_name: str = "allpad_mg_id_canary",
    training_index_paths: cabc.Sequence[str | pathlib.Path] = (),
    audio_by_song: AudioMap | None = None,
    transform_specs: cabc.Sequence[AudioTransformSpec] | None = None,
    transform_filter: cabc.Collection[str] | None = None,
    thresholds: InvarianceThresholds = InvarianceThresholds(),
    max_songs: int = DEFAULT_CANARY_SONGS,
    seed: int = 42,
    mode: str = types.MODE_E2E,
    evaluator_fn: EvalCallback | None = None,
    onset_model: Any = None,
    arrow_model: Any = None,
    device: Any = "cpu",
    dry_run: bool = False,
    clip_sec: float = 0.0,
    decoding: types.E2eDecodingConfig | None = None,
    allow_baseline_mert_cache: bool = False,
) -> dict[str, Any]:
    """Run eval-time adversarial audio invariance gate on an ID canary subset."""
    t0 = time.perf_counter()
    validate_id_only_suite(
        suite_name, song_groups=song_groups, training_index_paths=training_index_paths
    )
    specs = (
        DEFAULT_TRANSFORM_SPECS if transform_specs is None else tuple(transform_specs)
    )
    if transform_filter:
        want = {x.strip().lower() for x in transform_filter if x.strip()}
        specs = tuple(
            s for s in specs if s.name.lower() in want or s.family.lower() in want
        )
    if not specs:
        raise ValueError("No adversarial audio transforms selected")
    if not math.isfinite(float(clip_sec)) or float(clip_sec) < 0.0:
        raise ValueError(f"clip_sec must be finite and >= 0.0, got {clip_sec!r}.")
    if (
        evaluator_fn is None
        and not dry_run
        and onset_model is not None
        and arrow_model is not None
        and float(clip_sec) != 0.0
    ):
        raise ValueError(
            f"Real E2E adversarial eval requires clip_sec=0.0 (full audio), got {clip_sec!r}; "
            "clipped WAVs would misalign with full ground-truth charts."
        )
    canary = select_stratified_canary_songs(song_groups, max_songs=max_songs, seed=seed)
    base_audio = (
        _load_disk_audio(canary, clip_sec)
        if audio_by_song is None
        else {s.song_key: audio_by_song[s.song_key] for s in canary}
    )
    if evaluator_fn is not None:
        cb: EvalCallback = evaluator_fn
    elif dry_run:
        cb = _dry_run_eval
    elif onset_model is not None and arrow_model is not None:

        def _model_eval(
            sgs: cabc.Sequence[types.E2eSongGroup],
            sp: AudioTransformSpec | None,
            amap: AudioMap,
        ) -> cabc.Mapping[str, Any]:
            return _real_e2e_eval(
                sgs,
                sp,
                amap,
                onset_model=onset_model,
                arrow_model=arrow_model,
                mode=mode,
                device=device,
                seed=seed,
                decoding=decoding,
                clip_sec=clip_sec,
                allow_baseline_mert_cache=allow_baseline_mert_cache,
            )

        cb = _model_eval

    else:
        raise ValueError(
            "Provide evaluator_fn, onset_model+arrow_model, or dry_run=True."
        )
    tb = time.perf_counter()
    base_metrics = extract_core_metrics(cb(canary, None, base_audio), mode=mode)
    base_ms = (time.perf_counter() - tb) * 1000.0
    variants: list[dict[str, Any]] = []
    fam_ms: dict[str, float] = collections.defaultdict(float)
    for spec in specs:
        ttx = time.perf_counter()
        pert_audio: dict[str, tuple[np.ndarray, int]] = {}
        pert_songs: list[types.E2eSongGroup] = []
        last = {"time_scale": 1.0, "time_shift_sec": 0.0}
        for idx, s in enumerate(canary):
            w, sr = base_audio[s.song_key]
            tw, last = apply_audio_transform(w, sr, spec, seed=int(seed) + idx)
            pert_audio[s.song_key] = (tw, sr)
            pert_songs.append(
                transform_song_group(
                    s,
                    time_scale=last["time_scale"],
                    time_shift_sec=last["time_shift_sec"],
                )
            )
        tx_ms = (time.perf_counter() - ttx) * 1000.0
        fam_ms[spec.family] += tx_ms
        tev = time.perf_counter()
        pm = extract_core_metrics(cb(pert_songs, spec, pert_audio), mode=mode)
        ev_ms = (time.perf_counter() - tev) * 1000.0
        variants.append(
            {
                "name": spec.name,
                "family": spec.family,
                "params": dict(spec.params),
                "gt_time_mode": spec.gt_time_mode,
                "time_scale": float(last["time_scale"]),
                "time_shift_sec": float(last["time_shift_sec"]),
                "transform_ms": round(tx_ms, 2),
                "eval_ms": round(ev_ms, 2),
                "elapsed_ms": round(tx_ms + ev_ms, 2),
                "metrics": pm,
                **score_transform_invariance(base_metrics, pm, thresholds),
            }
        )
    agg = float(np.mean([v["invariance_score"] for v in variants]))
    worst = min(variants, key=lambda v: float(v["invariance_score"]))
    breaches = [f"{v['name']}: {b}" for v in variants for b in v["breaches"]]
    if agg < thresholds.min_invariance_score:
        breaches.append(
            f"aggregate invariance_score={agg:.4f} < "
            f"{thresholds.min_invariance_score:.4f}"
        )
    total_s = time.perf_counter() - t0
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "suite_name": suite_name,
        "mode": mode,
        "dry_run": bool(dry_run),
        "firewall_checked": True,
        "synthetic_data_saved": False,
        "seed": int(seed),
        "n_songs": len(canary),
        "song_keys": [s.song_key for s in canary],
        "baseline_metrics": base_metrics,
        "thresholds": dataclasses.asdict(thresholds),
        "transforms": variants,
        "invariance_score": agg,
        "min_variant_score": float(worst["invariance_score"]),
        "worst_variant": str(worst["name"]),
        "verdict": VERDICT_PASS if not breaches else VERDICT_WARN,
        "breaches": breaches,
        "total_elapsed_s": round(total_s, 4),
        "timings": {
            "baseline_eval_ms": round(base_ms, 2),
            "transform_ms_by_family": {
                k: round(v, 2) for k, v in sorted(fam_ms.items())
            },
            "total_elapsed_s": round(total_s, 4),
        },
    }


def render_invariance_markdown(report: cabc.Mapping[str, Any]) -> str:
    """Return a concise Markdown summary table for an invariance gate report."""
    lines = [
        f"# Adversarial Audio Invariance Gate — `{report['suite_name']}`",
        "",
        f"- **Schema:** `v{report['schema_version']}` · **Verdict:** `{report['verdict']}`"
        f" · **Score:** `{report['invariance_score']:.4f}`"
        f" · **Min:** `{report['min_variant_score']:.4f}` (`{report['worst_variant']}`)",
        f"- **Songs:** `{report['n_songs']}` ID canary · **Dry run:** `{report['dry_run']}`"
        f" · **Time:** `{report['total_elapsed_s']:.2f}s`"
        " · **Synthetic data saved:** `False`",
        "",
        "| Transform | Family | ΔEV20 | ΔHold F1 | ΔJump F1 | ΔDensity | Score | ms | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        *(
            f"| `{i['name']}` | `{i['family']}` | {i['delta_ev20']:+.4f} | "
            f"{i['delta_hold_f1']:+.4f} | {i['delta_jump_f1']:+.4f} | "
            f"{i['delta_density']:+.4f} | {i['invariance_score']:.4f} | "
            f"{i['elapsed_ms']:.1f} | `{i['verdict']}` |"
            for i in report["transforms"]
        ),
    ]
    if report["breaches"]:
        lines.extend(["", "## Breaches", *(f"- {b}" for b in report["breaches"])])
    return "\n".join(lines) + "\n"


__all__ = [
    "AudioMap",
    "AudioTransformSpec",
    "BLIND_OOD_BUNDLE_NAMES",
    "BLIND_OOD_SUITE_TOKENS",
    "DEFAULT_CANARY_SONGS",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_TRANSFORM_SPECS",
    "EvalCallback",
    "InvarianceThresholds",
    "SCHEMA_VERSION",
    "VERDICT_PASS",
    "VERDICT_WARN",
    "apply_audio_transform",
    "apply_bitrate_bandlimit",
    "apply_pitch_shift",
    "apply_stem_balance",
    "apply_sync_jitter",
    "apply_tempo_stretch",
    "build_synthetic_canary_songs",
    "extract_core_metrics",
    "render_invariance_markdown",
    "run_adversarial_invariance_gate",
    "score_transform_invariance",
    "select_stratified_canary_songs",
    "transform_song_group",
    "validate_id_only_suite",
]
