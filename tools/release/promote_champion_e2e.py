"""Build generation presets from verified ``eval_e2e.json`` reports."""

from __future__ import annotations

import datetime
import json
import pathlib
from typing import Any

from stepcovnet.core import preset_validators
from stepcovnet.generator import presets
from tools.release import preset_staging

DEFAULT_RELEASE_DIR = preset_staging.DEFAULT_RELEASE_DIR

E2E_STAGE1_EXTRA_KEYS: tuple[str, ...] = (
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


def stage_and_hash_optional_checkpoint(
    raw_path: Any,
    *,
    stage_subdir: str,
    root: pathlib.Path,
    compute_hashes: bool,
    stage_release: bool,
    release_dir: str,
) -> tuple[str | None, str]:
    """Optionally stage and SHA-256 hash a single auxiliary checkpoint path.

    Args:
        raw_path: Optional source checkpoint path (falsy values return ``(None, "")``).
        stage_subdir: Release bucket subdirectory (e.g. ``"meta"``, ``"stage2a"``).
        root: Repository root directory.
        compute_hashes: Whether to compute SHA-256 digests.
        stage_release: Stage checkpoint under ``release_dir`` when ``True``.
        release_dir: Repo-relative release staging directory.

    Returns:
        Tuple ``(repo_relative_path_or_none, sha256_hex_or_empty)``.
    """
    if not raw_path:
        return None, ""
    rel = (
        preset_staging.stage_release_checkpoint(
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
        ValueError: If the report lacks Stage-1 or Stage-2 checkpoint metadata
            or specifies an onset combiner with fewer than 2 Stage-1 models.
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
        for k in E2E_STAGE1_EXTRA_KEYS
        if k in dec and k in presets.VALID_STAGE1_EXTRA_KEYS
    }
    raw_quiet = dec.get("s1_quiet_rel_db")
    raw_s1_comb = meta.get("onset_combiner_path")
    if raw_s1_comb and len(s1_models) < 2:
        raise ValueError(
            "onset_combiner_path requires at least 2 Stage-1 onset models."
        )
    s1_comb_rel, s1_comb_sha = stage_and_hash_optional_checkpoint(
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
        kp_rel, kp_sha = stage_and_hash_optional_checkpoint(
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
            kp_rel, item_sha = stage_and_hash_optional_checkpoint(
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
    ms_rel, ms_sha = stage_and_hash_optional_checkpoint(
        meta.get("arrow_meta_stacker_path"),
        stage_subdir="meta",
        root=base_root,
        compute_hashes=compute_hashes,
        stage_release=stage_release,
        release_dir=release_dir,
    )
    lv_rel, lv_sha = stage_and_hash_optional_checkpoint(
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


__all__ = [
    "DEFAULT_RELEASE_DIR",
    "E2E_STAGE1_EXTRA_KEYS",
    "build_preset_from_e2e_json",
    "stage_and_hash_optional_checkpoint",
]
