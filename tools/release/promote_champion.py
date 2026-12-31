"""Stamp or update a versioned generation preset manifest under configs/generation/."""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
from typing import Any

from stepcovnet.core import preset_validators
from stepcovnet.generator import presets
from tools.release import (
    preset_staging,
    publish_weights_release,
    sync_generation_models,
)

DEFAULT_RELEASE_DIR = preset_staging.DEFAULT_RELEASE_DIR
audit_fast_preset_parity = preset_staging.audit_fast_preset_parity
stage_release_checkpoint = preset_staging.stage_release_checkpoint

_E2E_STAGE1_EXTRA_KEYS: tuple[str, ...] = (
    "beat_tracker",
    "snap_beats",
    "s1_bar_phase_tta",
    "s1_beat_vocab_blend_weight",
    "s1_beat_hmm_alpha",
    "s1_beat_card_weight",
    "s1_density_clamp_band",
    "s1_density_clamp_max_shift",
    "s1_gap4_nms_prob_cap",
    "s1_intro_preroll_beats",
    "s1_intro_threshold",
)


def _stage_and_hash_optional_checkpoint(
    raw_path: Any,
    *,
    stage_subdir: str,
    root: pathlib.Path,
    compute_hashes: bool,
    stage_release: bool,
    release_dir: str,
) -> tuple[str | None, str]:
    """Optionally stage and SHA-256 hash a single auxiliary checkpoint path."""
    if not raw_path:
        return None, ""
    rel = (
        stage_release_checkpoint(
            str(raw_path),
            root=root,
            stage_subdir=stage_subdir,
            release_dir=release_dir,
        )
        if stage_release
        else preset_staging.to_repo_relative(str(raw_path), root=root)
    )
    sha = preset_staging.hash_if_requested(
        rel, root=root, compute_hashes=compute_hashes
    )
    return rel, sha


def build_preset_from_e2e_json(
    e2e_json_path: str | pathlib.Path,
    *,
    name: str,
    version: str = "",
    description: str = "",
    roll_threshold: float = 0.5,
    root: pathlib.Path | None = None,
    compute_hashes: bool = True,
    stage_release: bool = True,
    release_dir: str = DEFAULT_RELEASE_DIR,
) -> presets.GenerationPreset:
    """Build a ``GenerationPreset`` directly from a verified ``eval_e2e.json`` report.

    Args:
        e2e_json_path: Path to an ``eval_e2e.json`` report produced by
            ``scripts/eval_e2e_charts.py``.
        name: Preset stem name (e.g., ``"champion"``).
        version: Optional version tag (defaults to ``YYYY.MM.DD-<run_name>``).
        description: Optional human-readable summary.
        roll_threshold: Roll promotion probability threshold in ``[0, 1]``
            (or ``> 1`` to disable rolls).
        root: Repository root directory (defaults to ``presets.repo_root()``).
        compute_hashes: Whether to compute SHA-256 digests for each checkpoint.
        stage_release: Stage promoted checkpoints under ``release_dir`` when True.
        release_dir: Repo-relative release directory (default ``models/release``).

    Returns:
        Populated ``GenerationPreset`` ready to persist with ``save_preset``.

    Raises:
        ValueError: If the report lacks Stage-1 or Stage-2 checkpoint metadata.
    """
    base_root = pathlib.Path(root) if root is not None else presets.repo_root()
    report = json.loads(pathlib.Path(e2e_json_path).read_text(encoding="utf-8"))
    meta: dict[str, Any] = report.get("metadata") or {}
    dec: dict[str, Any] = report.get("decoding") or {}

    s1_paths = list(meta.get("onset_model_paths") or [])
    if not s1_paths and meta.get("onset_model_path"):
        s1_paths = [str(meta["onset_model_path"])]
    s2_paths = list(meta.get("arrow_model_paths") or [])
    if not s2_paths and meta.get("arrow_model_path"):
        s2_paths = [str(meta["arrow_model_path"])]
    if not s1_paths or not s2_paths:
        raise ValueError(
            f"Report {e2e_json_path} is missing onset_model_paths or arrow_model_paths."
        )

    s1_models = preset_staging.build_model_specs(
        s1_paths,
        weights=meta.get("onset_weights"),
        hold_weights=meta.get("onset_hold_weights"),
        jump_weights=meta.get("onset_jump_weights"),
        root=base_root,
        compute_hashes=compute_hashes,
        stage_subdir="stage1",
        stage_release=stage_release,
        release_dir=release_dir,
    )
    s2_models = preset_staging.build_model_specs(
        s2_paths,
        weights=meta.get("arrow_weights"),
        hold_weights=None,
        root=base_root,
        compute_hashes=compute_hashes,
        stage_subdir="stage2",
        stage_release=stage_release,
        release_dir=release_dir,
    )

    s1_extra = {
        k: dec[k]
        for k in _E2E_STAGE1_EXTRA_KEYS
        if k in dec and k in presets.VALID_STAGE1_EXTRA_KEYS
    }
    raw_quiet = dec.get("s1_quiet_rel_db")
    raw_s1_comb = meta.get("onset_combiner_path")
    if raw_s1_comb and len(s1_models) < 2:
        raise ValueError(
            "onset_combiner_path requires at least 2 Stage-1 onset models."
        )
    s1_comb_rel, s1_comb_sha = _stage_and_hash_optional_checkpoint(
        raw_s1_comb,
        stage_subdir="stage1_combiner",
        root=base_root,
        compute_hashes=compute_hashes,
        stage_release=stage_release,
        release_dir=release_dir,
    )
    stage1 = presets.Stage1Spec(
        models=s1_models,
        threshold=float(dec.get("threshold", 0.5)),
        s1_quiet_rel_db=float(raw_quiet) if raw_quiet is not None else None,
        s1_quiet_window_sec=float(dec.get("s1_quiet_window_sec", 0.25)),
        combiner_path=s1_comb_rel,
        combiner_sha256=s1_comb_sha,
        extra_kwargs=s1_extra,
    )

    s2_decoding = {k: dec[k] for k in sorted(presets.VALID_DECODING_KEYS) if k in dec}
    s2_decoding.setdefault("selection_roll_threshold", float(roll_threshold))
    resolved_kp_paths, _ = preset_validators.resolve_kind_planner_spec(
        s2_decoding.get("selection_kind_planner_path"),
        s2_decoding.get("selection_kind_planner_paths"),
        s2_decoding.get("selection_kind_planner_weights"),
    )
    kp_sha = ""
    kp_shas: list[str] | None = None
    if len(resolved_kp_paths) == 1:
        kp_rel, kp_sha = _stage_and_hash_optional_checkpoint(
            resolved_kp_paths[0],
            stage_subdir="stage2a",
            root=base_root,
            compute_hashes=compute_hashes,
            stage_release=stage_release,
            release_dir=release_dir,
        )
        s2_decoding["selection_kind_planner_path"] = kp_rel
        s2_decoding.pop("selection_kind_planner_paths", None)
        s2_decoding.pop("selection_kind_planner_weights", None)
    elif len(resolved_kp_paths) >= 2:
        staged_kps: list[str] = []
        staged_kp_shas: list[str] = []
        for raw_kp_item in resolved_kp_paths:
            kp_rel, item_sha = _stage_and_hash_optional_checkpoint(
                raw_kp_item,
                stage_subdir="stage2a",
                root=base_root,
                compute_hashes=compute_hashes,
                stage_release=stage_release,
                release_dir=release_dir,
            )
            staged_kps.append(str(kp_rel))
            staged_kp_shas.append(item_sha)
        s2_decoding["selection_kind_planner_paths"] = staged_kps
        s2_decoding.pop("selection_kind_planner_path", None)
        kp_shas = staged_kp_shas
    ms_rel, ms_sha = _stage_and_hash_optional_checkpoint(
        meta.get("arrow_meta_stacker_path"),
        stage_subdir="meta",
        root=base_root,
        compute_hashes=compute_hashes,
        stage_release=stage_release,
        release_dir=release_dir,
    )
    lv_rel, lv_sha = _stage_and_hash_optional_checkpoint(
        s2_decoding.get("selection_learned_verifier_path"),
        stage_subdir="musicality",
        root=base_root,
        compute_hashes=compute_hashes,
        stage_release=stage_release,
        release_dir=release_dir,
    )
    if lv_rel is not None:
        s2_decoding["selection_learned_verifier_path"] = lv_rel
    stage2 = presets.Stage2Spec(
        models=s2_models,
        blend_mode=str(meta.get("arrow_blend_mode", "probs")),
        meta_stacker_path=ms_rel,
        meta_stacker_sha256=ms_sha,
        kind_planner_sha256=kp_sha,
        kind_planner_sha256s=kp_shas,
        learned_verifier_sha256=lv_sha,
        decoding=s2_decoding,
    )

    run_name = str(report.get("run_name", name)).strip() or name
    today = datetime.date.today().strftime("%Y.%m.%d")
    resolved_version = version.strip() or f"{today}-{run_name}"
    resolved_desc = description.strip() or f"Promoted from {run_name}"
    return presets.GenerationPreset(
        schema_version=presets.SCHEMA_VERSION,
        name=name.strip(),
        version=resolved_version,
        description=resolved_desc,
        stage1=stage1,
        stage2=stage2,
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser for ``promote_champion``."""
    parser = argparse.ArgumentParser(
        description=(
            "Create or update a versioned generation preset manifest under "
            "configs/generation/."
        )
    )
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Preset stem name (e.g. 'champion' or 'fast').",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="",
        help="Optional version string (e.g. '2026.12.12-top8-kdv13').",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="",
        help="Optional human-readable preset summary.",
    )
    parser.add_argument(
        "--from_e2e_json",
        type=str,
        default=None,
        help="Optional eval_e2e.json report to extract models, weights, and decoding from.",
    )
    parser.add_argument(
        "--onset_model_paths",
        nargs="+",
        type=str,
        default=None,
        help="One or more Stage-1 onset checkpoints (when not using --from_e2e_json).",
    )
    parser.add_argument(
        "--onset_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional Stage-1 onset weights matching --onset_model_paths.",
    )
    parser.add_argument(
        "--onset_hold_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional Stage-1 hold weights matching --onset_model_paths.",
    )
    parser.add_argument(
        "--onset_combiner_path",
        type=str,
        default=None,
        help="Optional Stage-1 Stage1EnsembleCombiner checkpoint path.",
    )
    parser.add_argument(
        "--arrow_model_paths",
        nargs="+",
        type=str,
        default=None,
        help="One or more Stage-2 selection checkpoints (when not using --from_e2e_json).",
    )
    parser.add_argument(
        "--arrow_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional Stage-2 weights matching --arrow_model_paths.",
    )
    parser.add_argument(
        "--arrow_blend_mode",
        type=str,
        default="probs",
        help="Stage-2 blend mode ('probs' or 'logits').",
    )
    parser.add_argument(
        "--arrow_meta_stacker_path",
        type=str,
        default=None,
        help="Optional Stage-2 CausalEnsembleMetaStacker checkpoint path.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--s1_quiet_rel_db", type=float, default=-18.0)
    parser.add_argument("--s1_quiet_window_sec", type=float, default=0.25)
    parser.add_argument("--selection_note_kind_temperature", type=float, default=0.3)
    parser.add_argument(
        "--selection_rate_control_bands", type=str, default="cp0_hihold2"
    )
    parser.add_argument("--selection_crossover_penalty", type=float, default=0.25)
    parser.add_argument("--selection_crossover_deadband", type=float, default=0.0)
    parser.add_argument("--selection_doublestep_penalty", type=float, default=3.0)
    parser.add_argument("--selection_s1_hold_prior_alpha", type=float, default=1.0)
    parser.add_argument("--selection_s1_hold_prior_center", type=float, default=0.25)
    parser.add_argument(
        "--selection_s1_hold_prior_per_diff",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--selection_roll_threshold", type=float, default=0.5)
    parser.add_argument(
        "--presets_dir",
        type=str,
        default=None,
        help="Optional output directory (defaults to configs/generation).",
    )
    parser.add_argument(
        "--set_default",
        action="store_true",
        help="Point configs/generation/default.json to this preset.",
    )
    parser.add_argument(
        "--no_sha256",
        action="store_true",
        help="Skip SHA-256 hashing of checkpoint files.",
    )
    parser.add_argument(
        "--stage_release",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Stage promoted checkpoints into a clean repo-relative release directory "
            f"(default: {DEFAULT_RELEASE_DIR}/{{stage1,stage2,stage2a,meta}}/...) so pulls "
            "never recreate training folders like models_wsl/ or experiments/colab/."
        ),
    )
    parser.add_argument(
        "--release_dir",
        type=str,
        default=DEFAULT_RELEASE_DIR,
        help=f"Repo-relative release staging directory (default: {DEFAULT_RELEASE_DIR}).",
    )
    parser.add_argument(
        "--sync_models",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Push promoted checkpoints to the private rclone remote automatically "
            "(default: enabled for repo configs/generation promotions; pass "
            "--no-sync_models to skip)."
        ),
    )
    parser.add_argument(
        "--sync_remote",
        type=str,
        default=None,
        help=(
            "Optional rclone remote override for automatic checkpoint sync "
            f"(default: ${sync_generation_models.REMOTE_ENV_VAR} or "
            f"{sync_generation_models.DEFAULT_REMOTE})."
        ),
    )
    parser.add_argument(
        "--publish_weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Publish verified checkpoints and preset manifests to the public "
            "GitHub weights release automatically (default: enabled for repo "
            "configs/generation promotions; pass --no-publish_weights to skip)."
        ),
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    repo_root: pathlib.Path | None = None,
) -> int:
    """CLI entrypoint for promoting a generation preset manifest.

    Args:
        argv: Optional CLI argument list.
        repo_root: Optional repository root override for testing.

    Returns:
        Process exit code (``0`` on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    base_root = (
        pathlib.Path(repo_root) if repo_root is not None else presets.repo_root()
    )
    presets_dir = (
        pathlib.Path(args.presets_dir)
        if args.presets_dir
        else presets.get_default_presets_dir(base_root)
    )
    compute_hashes = not bool(args.no_sha256)
    stage_release = bool(args.stage_release)
    release_dir = str(args.release_dir).strip() or DEFAULT_RELEASE_DIR

    if args.from_e2e_json:
        preset = build_preset_from_e2e_json(
            args.from_e2e_json,
            name=args.name,
            version=args.version,
            description=args.description,
            roll_threshold=args.selection_roll_threshold,
            root=base_root,
            compute_hashes=compute_hashes,
            stage_release=stage_release,
            release_dir=release_dir,
        )
    else:
        if not args.onset_model_paths or not args.arrow_model_paths:
            parser.error(
                "Pass --from_e2e_json OR both --onset_model_paths and --arrow_model_paths."
            )
        if args.onset_combiner_path and len(args.onset_model_paths) < 2:
            parser.error(
                "--onset_combiner_path requires at least 2 --onset_model_paths."
            )
        s1_models = preset_staging.build_model_specs(
            args.onset_model_paths,
            weights=args.onset_weights,
            hold_weights=args.onset_hold_weights,
            root=base_root,
            compute_hashes=compute_hashes,
            stage_subdir="stage1",
            stage_release=stage_release,
            release_dir=release_dir,
        )
        s2_models = preset_staging.build_model_specs(
            args.arrow_model_paths,
            weights=args.arrow_weights,
            hold_weights=None,
            root=base_root,
            compute_hashes=compute_hashes,
            stage_subdir="stage2",
            stage_release=stage_release,
            release_dir=release_dir,
        )
        ms_rel, ms_sha = _stage_and_hash_optional_checkpoint(
            args.arrow_meta_stacker_path,
            stage_subdir="meta",
            root=base_root,
            compute_hashes=compute_hashes,
            stage_release=stage_release,
            release_dir=release_dir,
        )
        s1_comb_rel, s1_comb_sha = _stage_and_hash_optional_checkpoint(
            args.onset_combiner_path,
            stage_subdir="stage1_combiner",
            root=base_root,
            compute_hashes=compute_hashes,
            stage_release=stage_release,
            release_dir=release_dir,
        )
        today = datetime.date.today().strftime("%Y.%m.%d")
        preset = presets.GenerationPreset(
            schema_version=presets.SCHEMA_VERSION,
            name=args.name.strip(),
            version=args.version.strip() or f"{today}-{args.name.strip()}",
            description=args.description.strip()
            or f"Generation preset '{args.name.strip()}'",
            stage1=presets.Stage1Spec(
                models=s1_models,
                threshold=float(args.threshold),
                s1_quiet_rel_db=args.s1_quiet_rel_db,
                s1_quiet_window_sec=float(args.s1_quiet_window_sec),
                combiner_path=s1_comb_rel,
                combiner_sha256=s1_comb_sha,
                extra_kwargs={"beat_tracker": "auto", "snap_beats": True},
            ),
            stage2=presets.Stage2Spec(
                models=s2_models,
                blend_mode=args.arrow_blend_mode,
                meta_stacker_path=ms_rel,
                meta_stacker_sha256=ms_sha,
                decoding={
                    "selection_note_kind_temperature": float(
                        args.selection_note_kind_temperature
                    ),
                    "selection_top_p": 0.95,
                    "selection_kind_preserving_top_p": True,
                    "selection_hold_bias": 0.0,
                    "selection_rep_penalty": 1.07,
                    "selection_rate_control": True,
                    "selection_rate_control_bands": args.selection_rate_control_bands,
                    "selection_crossover_penalty": float(
                        args.selection_crossover_penalty
                    ),
                    "selection_crossover_deadband": float(
                        args.selection_crossover_deadband
                    ),
                    "selection_doublestep_penalty": float(
                        args.selection_doublestep_penalty
                    ),
                    "selection_s1_hold_prior_alpha": float(
                        args.selection_s1_hold_prior_alpha
                    ),
                    "selection_s1_hold_prior_center": float(
                        args.selection_s1_hold_prior_center
                    ),
                    "selection_s1_hold_prior_per_diff": bool(
                        args.selection_s1_hold_prior_per_diff
                    ),
                    "selection_s1_hold_prior_jump_guard": "none",
                    "selection_roll_threshold": float(args.selection_roll_threshold),
                },
            ),
        )

    out_path = presets.save_preset(preset, presets_dir / f"{preset.name}.json")
    # Re-load immediately to validate round-trip schema compliance.
    presets.load_preset(out_path)
    print(
        f"Promoted preset '{preset.name}' (version={preset.version}, "
        f"s1={len(preset.stage1.models)}m, s2={len(preset.stage2.models)}m) -> {out_path}"
    )
    if preset.name == "champion":
        fast_path = presets_dir / "fast.json"
        if fast_path.is_file():
            fast_preset = presets.load_preset(fast_path)
            drifts = audit_fast_preset_parity(preset, fast_preset)
            if drifts:
                print(
                    "[FAST-PARITY] Sibling fast.json lags champion on "
                    f"{len(drifts)} item(s) — evaluate eligible 1m+1m N=1 upgrades "
                    "on 2-seed general ID (candidate_gate.py --strict) + Blind OOD "
                    "in this same promotion wave:\n  - " + "\n  - ".join(drifts)
                )
    if args.set_default:
        ptr = presets.set_default_preset(preset.name, presets_dir=presets_dir)
        print(f"Updated default preset pointer -> {ptr} (preset={preset.name!r})")
    should_sync = (
        bool(args.sync_models)
        if args.sync_models is not None
        else (repo_root is None and not args.presets_dir)
    )
    if should_sync:
        sync_argv = [
            "--push",
            "--preset",
            preset.name,
            "--repo-root",
            str(base_root),
        ]
        if args.sync_remote:
            sync_argv.extend(["--remote", str(args.sync_remote)])
        if args.no_sha256:
            sync_argv.append("--skip-sha256")
        sync_rc = sync_generation_models.main(sync_argv)
        if sync_rc != 0:
            return sync_rc
    should_publish = (
        bool(args.publish_weights)
        if args.publish_weights is not None
        else (repo_root is None and not args.presets_dir and not args.no_sha256)
    )
    if should_publish:
        pub_rc = publish_weights_release.main(["--repo-root", str(base_root)])
        if pub_rc != 0:
            return pub_rc
    return 0


__all__ = [
    "DEFAULT_RELEASE_DIR",
    "audit_fast_preset_parity",
    "build_parser",
    "build_preset_from_e2e_json",
    "main",
    "stage_release_checkpoint",
]
