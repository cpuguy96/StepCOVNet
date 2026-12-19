#!/usr/bin/env python3
"""CLI runner for eval-time adversarial audio invariance gating on ID canaries."""

from __future__ import annotations

import argparse
import collections.abc as cabc
import dataclasses
import json
import math
import pathlib
import sys
import warnings

_SRC_ROOT = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from stepcovnet.e2e_eval import adversarial_audio, dataset, types  # noqa: E402
from stepcovnet.generator import preset_loading, presets  # noqa: E402

_KNOWN_NON_E2E_DEFAULTS: dict[str, object] = {
    "intro_holds": False,
    "intro_notes": False,
    "s1_riff_boost": 0.0,
    "s1_vocal_boost": 0.0,
    "selection_fast_jack_penalty": 0.0,
    "selection_fast_jump_overlap_penalty": 0.0,
    "selection_roll_threshold": 0.5,
}


def _build_parser() -> argparse.ArgumentParser:
    """Return argument parser for adversarial audio invariance gating."""
    p = argparse.ArgumentParser(
        description="ID-only adversarial audio invariance gate."
    )
    p.add_argument("--suite-name", default="allpad_mg_id_canary")
    p.add_argument(
        "--training-index", dest="training_indices", action="append", default=[]
    )
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument(
        "--max-songs", type=int, default=adversarial_audio.DEFAULT_CANARY_SONGS
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preset", default=None)
    p.add_argument("--mode", default=types.MODE_E2E)
    p.add_argument("--device", default="cpu")
    p.add_argument("--transforms", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--clip-sec", type=float, default=None)
    p.add_argument("--allow-baseline-mert-cache", action="store_true")
    p.add_argument(
        "--sample-rate", type=int, default=adversarial_audio.DEFAULT_SAMPLE_RATE
    )
    p.add_argument("--max-ev20-drop", type=float, default=0.05)
    p.add_argument("--max-hold-f1-drop", type=float, default=0.08)
    p.add_argument("--max-jump-f1-drop", type=float, default=0.08)
    p.add_argument("--max-abs-density-delta", type=float, default=0.08)
    p.add_argument("--min-invariance-score", type=float, default=0.85)
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    p.add_argument("--fail-on-warn", action="store_true")
    return p


def _build_preset_decoding_config(
    gen_preset: presets.GenerationPreset, *, seed: int
) -> types.E2eDecodingConfig:
    """Build an ``E2eDecodingConfig`` from ``gen_preset`` Stage-1/Stage-2 settings.

    Warns on any supported non-E2E preset key whose value differs from its
    default and raises ``ValueError`` on unrecognized keys.
    """
    valid_fields = {f.name for f in dataclasses.fields(types.E2eDecodingConfig)}
    known_preset_keys = (
        presets.VALID_DECODING_KEYS
        | presets.VALID_STAGE1_EXTRA_KEYS
        | {"threshold", "s1_quiet_rel_db", "s1_quiet_window_sec"}
    )
    raw = dict(preset_loading.preset_generate_kwargs(gen_preset))
    for k, v in gen_preset.stage1.extra_kwargs.items():
        if k in presets.E2E_ONLY_STAGE1_EXTRA_KEYS:
            raw[k] = v
    dropped_unknown = sorted(set(raw) - valid_fields - known_preset_keys)
    if dropped_unknown:
        raise ValueError(
            f"Preset {gen_preset.name!r} contains unrecognized decoding key(s): "
            f"{', '.join(dropped_unknown)}"
        )
    dropped_non_default: dict[str, object] = {}
    for k in sorted(set(raw) - valid_fields):
        val = raw[k]
        default_val = _KNOWN_NON_E2E_DEFAULTS.get(k)
        if val != default_val:
            dropped_non_default[k] = val
    if dropped_non_default:
        details = ", ".join(f"{k}={v!r}" for k, v in dropped_non_default.items())
        warnings.warn(
            f"Preset {gen_preset.name!r} specifies non-default key(s) unsupported by "
            f"E2eDecodingConfig that will be ignored: {details}",
            UserWarning,
            stacklevel=2,
        )
    kwargs = {k: v for k, v in raw.items() if k in valid_fields}
    kwargs["seed"] = int(seed)
    return types.E2eDecodingConfig(**kwargs)


def main(argv: cabc.Sequence[str] | None = None) -> int:
    """Run adversarial audio invariance CLI and emit Markdown / JSON reports."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    adversarial_audio.validate_id_only_suite(
        args.suite_name, training_index_paths=args.training_indices
    )
    thresholds = adversarial_audio.InvarianceThresholds(
        max_ev20_drop=float(args.max_ev20_drop),
        max_hold_f1_drop=float(args.max_hold_f1_drop),
        max_jump_f1_drop=float(args.max_jump_f1_drop),
        max_abs_density_delta=float(args.max_abs_density_delta),
        min_invariance_score=float(args.min_invariance_score),
    )
    tx_filter = [
        x.strip() for x in str(args.transforms).split(",") if x.strip()
    ] or None
    if args.dry_run:
        clip_sec = 8.0 if args.clip_sec is None else float(args.clip_sec)
        if not math.isfinite(clip_sec) or clip_sec < 0.0:
            raise ValueError(f"--clip-sec must be finite and >= 0.0, got {clip_sec!r}.")
    else:
        clip_sec = 0.0 if args.clip_sec is None else float(args.clip_sec)
        if not math.isfinite(clip_sec) or clip_sec != 0.0:
            raise ValueError(
                f"Real E2E adversarial eval requires --clip-sec 0.0 (full audio), got {clip_sec!r}; "
                "clipped WAVs would misalign with full ground-truth charts."
            )
    audio_map = None
    if args.training_indices:
        songs = dataset.load_e2e_song_groups(args.training_indices, split=args.split)
    elif args.dry_run:
        songs, audio_map = adversarial_audio.build_synthetic_canary_songs(
            args.max_songs,
            clip_sec=clip_sec,
            sample_rate=int(args.sample_rate),
        )
    else:
        raise ValueError("Provide --training-index or pass --dry-run.")
    onset_model = arrow_model = None
    decoding: types.E2eDecodingConfig | None = None
    if not args.dry_run:
        if not args.preset:
            raise ValueError("Provide --preset for real evaluation or pass --dry-run.")
        gen_preset = presets.load_preset(args.preset)
        onset_model = preset_loading.load_preset_stage1_model(
            gen_preset, device=args.device
        )
        arrow_model = preset_loading.load_preset_stage2_model(
            gen_preset, device=args.device
        )
        decoding = _build_preset_decoding_config(gen_preset, seed=int(args.seed))
    report = adversarial_audio.run_adversarial_invariance_gate(
        songs,
        suite_name=args.suite_name,
        training_index_paths=args.training_indices,
        audio_by_song=audio_map,
        transform_filter=tx_filter,
        thresholds=thresholds,
        max_songs=int(args.max_songs),
        seed=int(args.seed),
        mode=args.mode,
        onset_model=onset_model,
        arrow_model=arrow_model,
        device=args.device,
        dry_run=bool(args.dry_run),
        clip_sec=clip_sec,
        decoding=decoding,
        allow_baseline_mert_cache=bool(args.allow_baseline_mert_cache),
    )
    md = adversarial_audio.render_invariance_markdown(report)
    if args.out_json:
        out_j = pathlib.Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        out_m = pathlib.Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    print(md, end="")
    if args.fail_on_warn and report["verdict"] != adversarial_audio.VERDICT_PASS:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
