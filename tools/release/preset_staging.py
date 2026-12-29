"""Release checkpoint staging, model-spec hashing, and fast-preset parity audit."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
from typing import Any

from stepcovnet.generator import preset_loading, presets

DEFAULT_RELEASE_DIR = "models/release"
_GENERIC_PARENT_NAMES: frozenset[str] = frozenset(
    {
        "models",
        "models_wsl",
        "ddc",
        "colab",
        "experiments",
        "selection",
        "release",
        "stage1",
        "stage2",
        "stage2a",
        "meta",
        "musicality",
        "stage1_combiner",
    }
)

_FAST_PARITY_STAGE1_EXTRA_KEYS: tuple[str, ...] = (
    "s1_intro_preroll_beats",
    "s1_intro_threshold",
    "s1_gap4_nms_prob_cap",
)
_ENSEMBLE_ONLY_DECODING_KEYS: frozenset[str] = frozenset(
    {
        "selection_best_of_n",
        "selection_kind_planner_logodds_beta",
        "selection_learned_verifier_path",
        "selection_learned_verifier_mode",
        "selection_learned_verifier_blend",
    }
)
_DECODING_PARENT_GATES: dict[str, str] = {
    "selection_drum_repeat_jack_bonus": "selection_drum_repeat_guard",
    "selection_hold_lookahead_diverse_hold_states": "selection_hold_lookahead",
    "selection_hold_lookahead_margin": "selection_hold_lookahead",
    "selection_learned_verifier_blend": "selection_learned_verifier_path",
    "selection_learned_verifier_mode": "selection_learned_verifier_path",
    "selection_s1_hold_rc_gate": "selection_s1_hold_rate_control",
    "selection_s1_jump_prior_center": "selection_s1_jump_prior_alpha",
    "selection_s1_slot_prob_gate_width": "selection_s1_slot_prob_gate",
}
_VERSION_DATE_RE = re.compile(r"^(\d{4}\.\d{2}\.\d{2})\b")


def _is_unset_default(value: Any) -> bool:
    """Return True when ``value`` represents a disabled/zero default value."""
    return value in (None, False, 0, 0.0, "")


def _version_lags(fast_version: str, champion_version: str) -> bool:
    """Return True when ``fast_version`` lags ``champion_version``.

    When both versions begin with ``YYYY.MM.DD``, same-day companion tags
    (e.g., ``2026.12.27-fast-drumsim`` vs ``2026.12.27-s2-drumsim4m``) count as
    aligned; otherwise exact inequality is flagged.
    """
    m_fast = _VERSION_DATE_RE.match(fast_version.strip())
    m_champ = _VERSION_DATE_RE.match(champion_version.strip())
    if m_fast and m_champ:
        return m_fast.group(1) < m_champ.group(1)
    return fast_version != champion_version


def audit_fast_preset_parity(
    champion: presets.GenerationPreset,
    fast: presets.GenerationPreset,
) -> list[str]:
    """Return unported ``champion`` items that diverge from ``fast`` (preserving 1m+1m N=1).

    Intentionally ignores ensemble-only settings (``stage1.combiner_path``,
    ``meta_stacker_path``, multi-model counts, ``selection_best_of_n > 1``, and
    ``selection_kind_planner_logodds_beta``) as well as disabled/zero defaults
    serialized on ``champion`` that are omitted on ``fast``.

    Args:
        champion: Newly promoted ``champion`` manifest.
        fast: Sibling ``fast`` manifest loaded from the same presets directory.

    Returns:
        List of human-readable drift items (empty when ``fast`` is aligned).
    """
    drifts: list[str] = []
    if _version_lags(fast.version, champion.version):
        drifts.append(
            f"version: fast={fast.version!r} vs champion={champion.version!r}"
        )
    champ_s1_paths = {m.path for m in champion.stage1.models}
    for m in fast.stage1.models:
        if m.path not in champ_s1_paths:
            drifts.append(f"stage1.models: fast solo {m.path!r} not in champion")
    champ_s2_paths = {m.path for m in champion.stage2.models}
    for m in fast.stage2.models:
        if m.path not in champ_s2_paths:
            drifts.append(f"stage2.models: fast solo {m.path!r} not in champion")
    if fast.stage1.threshold != champion.stage1.threshold:
        drifts.append(
            f"stage1.threshold: fast={fast.stage1.threshold} vs "
            f"champion={champion.stage1.threshold}"
        )
    for key in _FAST_PARITY_STAGE1_EXTRA_KEYS:
        c_val = champion.stage1.extra_kwargs.get(key)
        f_val = fast.stage1.extra_kwargs.get(key)
        if c_val is None or (f_val is None and _is_unset_default(c_val)):
            continue
        if f_val != c_val:
            drifts.append(f"stage1.{key}: fast={f_val!r} vs champion={c_val!r}")
    for key in sorted(presets.VALID_DECODING_KEYS - _ENSEMBLE_ONLY_DECODING_KEYS):
        parent_key = _DECODING_PARENT_GATES.get(key)
        if (
            parent_key is not None
            and _is_unset_default(champion.stage2.decoding.get(parent_key))
            and _is_unset_default(fast.stage2.decoding.get(parent_key))
        ):
            continue
        c_val = champion.stage2.decoding.get(key)
        f_val = fast.stage2.decoding.get(key)
        if c_val is None or (f_val is None and _is_unset_default(c_val)):
            continue
        if f_val != c_val:
            drifts.append(
                f"stage2.decoding.{key}: fast={f_val!r} vs champion={c_val!r}"
            )
    return drifts


def to_repo_relative(path_str: str, *, root: pathlib.Path) -> str:
    """Normalize ``path_str`` to a POSIX repo-relative path when inside ``root``.

    Args:
        path_str: Raw checkpoint path string.
        root: Repository root directory.

    Returns:
        Portable POSIX relative path if inside ``root``, else original string.
    """
    raw = pathlib.Path(path_str)
    candidate = raw if raw.is_absolute() else (root / raw)
    try:
        return candidate.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return raw.as_posix()


def hash_if_requested(
    raw_path: str,
    *,
    root: pathlib.Path,
    compute_hashes: bool,
) -> str:
    """Compute SHA-256 for ``raw_path`` when ``compute_hashes`` is enabled.

    Args:
        raw_path: Repo-relative or absolute checkpoint path.
        root: Repository root directory.
        compute_hashes: Whether to hash the file.

    Returns:
        Lowercase hex SHA-256 digest, or empty string when hashing is disabled.
    """
    if not compute_hashes:
        return ""
    resolved = presets.resolve_checkpoint_path(raw_path, base_dir=root)
    return preset_loading.compute_file_sha256(resolved)


def _release_target_rel_path(
    src: pathlib.Path,
    *,
    root: pathlib.Path,
    stage_subdir: str,
    release_dir: str = DEFAULT_RELEASE_DIR,
) -> str:
    """Compute canonical repo-relative release path under ``models/release/``.

    Args:
        src: Resolved absolute source checkpoint path.
        root: Repository root directory.
        stage_subdir: Release bucket (``"stage1"``, ``"stage2"``, ``"stage2a"``, or ``"meta"``).
        release_dir: Repo-relative release directory.

    Returns:
        Canonical POSIX repo-relative target path.
    """
    base = pathlib.PurePosixPath(release_dir.strip().replace("\\", "/").strip("/"))
    sub = stage_subdir.strip().strip("/")
    parent = src.parent
    root_res = root.resolve()
    use_parent_dir = (
        sub not in ("meta", "stage1_combiner")
        and parent.resolve() != root_res
        and parent.name
        and parent.name.lower() not in _GENERIC_PARENT_NAMES
    )
    if use_parent_dir:
        return (base / sub / parent.name / src.name).as_posix()
    return (base / sub / src.name).as_posix()


def stage_release_checkpoint(
    raw_path: str,
    *,
    root: pathlib.Path,
    stage_subdir: str,
    release_dir: str = DEFAULT_RELEASE_DIR,
) -> str:
    """Stage ``raw_path`` into ``<root>/<release_dir>/<stage_subdir>/...``.

    Uses a hardlink when possible (zero extra disk space) and falls back to
    ``shutil.copy2`` across filesystems. Idempotent when the file is already
    staged inside ``release_dir``.

    Args:
        raw_path: Source checkpoint path (repo-relative or absolute).
        root: Repository root directory.
        stage_subdir: Logical bucket (``"stage1"``, ``"stage2"``, ``"stage2a"``, or ``"meta"``).
        release_dir: Repo-relative release directory (default ``models/release``).

    Returns:
        Canonical POSIX repo-relative path under ``release_dir``.
    """
    src = presets.resolve_checkpoint_path(raw_path, base_dir=root).resolve()
    root_res = root.resolve()
    release_root = (root_res / release_dir).resolve()
    try:
        src.relative_to(release_root)
        return src.relative_to(root_res).as_posix()
    except ValueError:
        pass

    target_rel = _release_target_rel_path(
        src, root=root_res, stage_subdir=stage_subdir, release_dir=release_dir
    )
    dst = root_res / target_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if src.samefile(dst):
                return target_rel
        except OSError:
            pass
        if (
            dst.is_file()
            and dst.stat().st_size == src.stat().st_size
            and preset_loading.compute_file_sha256(dst)
            == preset_loading.compute_file_sha256(src)
        ):
            return target_rel
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return target_rel


def build_model_specs(
    paths: list[str],
    *,
    weights: list[float] | None,
    hold_weights: list[float] | None,
    jump_weights: list[float] | None = None,
    root: pathlib.Path,
    compute_hashes: bool,
    stage_subdir: str | None = None,
    stage_release: bool = True,
    release_dir: str = DEFAULT_RELEASE_DIR,
) -> tuple[presets.ModelSpec, ...]:
    """Build validated ``ModelSpec`` entries from parallel lists.

    Args:
        paths: Checkpoint paths.
        weights: Optional per-model weights (defaults to uniform ``1.0 / len(paths)``).
        hold_weights: Optional Stage-1 hold-head weights matching ``paths``.
        jump_weights: Optional Stage-1 jump-head weights matching ``paths``.
        root: Repository root directory.
        compute_hashes: Whether to compute SHA-256 digests.
        stage_subdir: Optional release bucket (``"stage1"`` or ``"stage2"``).
        stage_release: Stage checkpoints into ``release_dir`` when True.
        release_dir: Repo-relative release directory (default ``models/release``).

    Returns:
        Tuple of ``ModelSpec`` instances.

    Raises:
        ValueError: If lengths of ``weights``, ``hold_weights``, or
            ``jump_weights`` mismatch ``paths``, or if ``paths`` is empty.
    """
    if not paths:
        raise ValueError("At least one checkpoint path is required.")
    resolved_weights = (
        list(weights) if weights is not None else [1.0 / len(paths)] * len(paths)
    )
    if len(resolved_weights) != len(paths):
        raise ValueError(
            f"weights length ({len(resolved_weights)}) must match paths ({len(paths)})."
        )
    if hold_weights is not None and len(hold_weights) != len(paths):
        raise ValueError(
            f"hold_weights length ({len(hold_weights)}) must match paths ({len(paths)})."
        )
    if jump_weights is not None and len(jump_weights) != len(paths):
        raise ValueError(
            f"jump_weights length ({len(jump_weights)}) must match paths ({len(paths)})."
        )
    specs: list[presets.ModelSpec] = []
    for idx, raw_p in enumerate(paths):
        rel = (
            stage_release_checkpoint(
                raw_p,
                root=root,
                stage_subdir=stage_subdir,
                release_dir=release_dir,
            )
            if (stage_release and stage_subdir)
            else to_repo_relative(raw_p, root=root)
        )
        sha = hash_if_requested(rel, root=root, compute_hashes=compute_hashes)
        specs.append(
            presets.ModelSpec(
                path=rel,
                weight=float(resolved_weights[idx]),
                hold_weight=float(hold_weights[idx])
                if hold_weights is not None
                else None,
                jump_weight=float(jump_weights[idx])
                if jump_weights is not None
                else None,
                sha256=sha,
            )
        )
    return tuple(specs)


__all__ = [
    "DEFAULT_RELEASE_DIR",
    "audit_fast_preset_parity",
    "build_model_specs",
    "hash_if_requested",
    "stage_release_checkpoint",
    "to_repo_relative",
]
