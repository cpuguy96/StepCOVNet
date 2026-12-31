"""Versioned generation model bundle manifest schema and JSON I/O."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
from typing import Any

from stepcovnet.core import preset_validators

VALID_S2A_POOL_MODES: tuple[str, ...] = ("geo", "linear")
DEFAULT_S2A_POOL_MODE: str = "geo"
DEFAULT_EXTREME_TWIST_PENALTY: float = 0.0
S2A_ADAPTIVE_BAND_NAME: str = "s2a_adaptive"


def validate_s2a_pool_mode(mode: str) -> str:
    """Validate Stage-2A note-kind pooling mode (``"geo"`` or ``"linear"``)."""
    norm = str(mode).strip().lower()
    if norm not in VALID_S2A_POOL_MODES:
        raise ValueError(
            f"selection_kind_planner_pool_mode must be one of "
            f"{VALID_S2A_POOL_MODES}, got {mode!r}"
        )
    return norm


def validate_extreme_twist_penalty(penalty: float) -> float:
    """Validate non-negative finite per-step extreme-twist logit penalty."""
    val = float(penalty)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"selection_extreme_twist_penalty must be finite and >= 0.0, got {penalty!r}"
        )
    return val


def validate_selection_best_of_n(value: Any) -> int:
    """Validate positive integer ``selection_best_of_n >= 1`` (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or int(value) < 1:
        raise ValueError(f"selection_best_of_n must be an integer >= 1, got {value!r}")
    return int(value)


SCHEMA_VERSION: int = 1
DEFAULT_PRESET_ALIAS: str = "default"
DEFAULT_PRESET_NAME: str = "champion"
CUSTOM_PRESET_NAME: str = "custom"
PRESETS_ENV_VAR: str = "STEPCOVNET_PRESETS_DIR"
PRESET_OVERLAY_DIR_ENV_VAR: str = "STEPCOVNET_PRESET_OVERLAY_DIR"
APP_ROOT_ENV_VAR: str = "STEPCOVNET_APP_ROOT"
MODELS_BASE_DIR_ENV_VAR: str = "STEPCOVNET_MODELS_BASE_DIR"
_DEFAULT_MANIFEST_FILENAME: str = "default.json"
_VERSION_DATE_PREFIX_LEN: int = 10

RUNTIME_PRESET_CAPABILITIES: frozenset[str] = frozenset(
    {
        "stage1_48f",
        "stage1_combiner",
        "stems48_44k",
        "accomp_hpss48",
        "superflux48",
        "drum_local_sim",
        "chroma_contour_sim",
        "stage2a",
        "best_of_n",
    }
)

E2E_ONLY_STAGE1_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "joint_rerank_lambda",
        "joint_rerank_top_m",
        "joint_rerank_low",
        "joint_rerank_high",
        "joint_rerank_max_candidates",
    }
)

VALID_STAGE1_EXTRA_KEYS: frozenset[str] = (
    frozenset(
        {
            "beat_tracker",
            "snap_beats",
            "s1_bar_phase_tta",
            "s1_intro_preroll_beats",
            "s1_intro_threshold",
            "subslot_offset_scale",
            "s1_beat_vocab_blend_weight",
            "s1_beat_hmm_alpha",
            "s1_beat_card_weight",
            "s1_density_clamp_band",
            "s1_density_clamp_max_shift",
            "s1_gap4_nms_prob_cap",
            "s1_riff_boost",
            "s1_vocal_boost",
        }
    )
    | E2E_ONLY_STAGE1_EXTRA_KEYS
)

VALID_DECODING_KEYS: frozenset[str] = frozenset(
    {
        "selection_greedy",
        "selection_temperature",
        "selection_note_kind_temperature",
        "selection_top_p",
        "selection_kind_preserving_top_p",
        "selection_hold_bias",
        "selection_rep_penalty",
        "selection_motif_alpha",
        "selection_rate_control",
        "selection_rate_control_bands",
        "selection_crossover_penalty",
        "selection_crossover_deadband",
        "selection_doublestep_penalty",
        "selection_fast_jack_penalty",
        "selection_fast_jump_overlap_penalty",
        "selection_fast_jack_max_ms",
        "selection_fourgram_rep_penalty",
        "selection_stream_jump_damping",
        "selection_trill_penalty",
        "selection_cycle_penalty",
        "selection_drum_repeat_guard",
        "selection_drum_repeat_jack_bonus",
        "selection_s1_hold_prior_alpha",
        "selection_s1_hold_prior_center",
        "selection_s1_hold_prior_per_diff",
        "selection_s1_hold_prior_jump_guard",
        "s1_hold_end_alpha",
        "s1_hold_end_center",
        "selection_s1_jump_prior_alpha",
        "selection_s1_jump_prior_center",
        "selection_kind_planner_path",
        "selection_kind_planner_paths",
        "selection_kind_planner_weights",
        "selection_kind_planner_logodds_beta",
        "selection_kind_planner_jump_logodds_beta",
        "selection_kind_planner_pool_weight",
        "selection_kind_planner_pool_mode",
        "selection_kind_planner_keep_s1_priors",
        "selection_extreme_twist_penalty",
        "selection_s1_slot_prob_gate",
        "selection_s1_slot_prob_gate_width",
        "selection_s1_hold_rate_control",
        "selection_s1_hold_rc_gate",
        "selection_hold_lookahead",
        "selection_mbr_beam",
        "selection_mbr_mode",
        "selection_hold_lookahead_margin",
        "selection_hold_lookahead_top_m",
        "selection_hold_lookahead_diverse_hold_states",
        "selection_hold_lookahead_beam_t_nk",
        "selection_hold_lookahead_trigger_kinds",
        "selection_hold_lookahead_diverse_kinds",
        "selection_hold_lookahead_biomech_w",
        "selection_hold_lookahead_motif_alpha",
        "selection_best_of_n",
        "selection_learned_verifier_path",
        "selection_learned_verifier_mode",
        "selection_learned_verifier_blend",
        "selection_roll_threshold",
        "intro_holds",
        "intro_notes",
    }
)


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """Single checkpoint entry inside a generation preset manifest.

    Attributes:
        path: Repo-relative or absolute path to the ``.pt`` checkpoint file.
        weight: Non-negative ensemble weight for this checkpoint.
        hold_weight: Optional Stage-1 hold-head weight matching ``path``.
        sha256: Optional lowercase hex SHA-256 digest of the checkpoint file.
    """

    path: str
    weight: float = 1.0
    hold_weight: float | None = None
    jump_weight: float | None = None
    intro_weight: float | None = None
    sha256: str = ""


@dataclasses.dataclass(frozen=True)
class Stage1Spec:
    """Stage-1 onset placement bundle specification.

    Attributes:
        models: One or more Stage-1 onset checkpoint entries.
        threshold: Onset probability threshold.
        s1_quiet_rel_db: Optional acoustic quiet-gap gate threshold in dB.
        s1_quiet_window_sec: Local RMS half-window in seconds for quiet gating.
        combiner_path: Optional :class:`Stage1EnsembleCombiner` checkpoint path.
        combiner_sha256: Optional lowercase hex SHA-256 of ``combiner_path``.
        extra_kwargs: Additional validated Stage-1 ``generate_output_data`` kwargs.
    """

    models: tuple[ModelSpec, ...]
    threshold: float = 0.5
    s1_quiet_rel_db: float | None = None
    s1_quiet_window_sec: float = 0.25
    combiner_path: str | None = None
    combiner_sha256: str = ""
    extra_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Stage2Spec:
    """Stage-2 arrow selection bundle specification.

    Attributes:
        models: One or more Stage-2 selection checkpoint entries.
        blend_mode: Ensemble blend mode (``"probs"`` or ``"logits"``).
        meta_stacker_path: Optional ``CausalEnsembleMetaStacker`` checkpoint path.
        meta_stacker_sha256: Optional lowercase hex SHA-256 of the meta-stacker.
        kind_planner_sha256: Optional lowercase hex SHA-256 of ``selection_kind_planner_path``.
        learned_verifier_sha256: Optional lowercase hex SHA-256 of ``selection_learned_verifier_path``.
        decoding: Validated Stage-2 decoding kwargs for ``generate_output_data``.
    """

    models: tuple[ModelSpec, ...]
    blend_mode: str = "probs"
    meta_stacker_path: str | None = None
    meta_stacker_sha256: str = ""
    kind_planner_sha256: str = ""
    kind_planner_sha256s: list[str] | None = None
    learned_verifier_sha256: str = ""
    decoding: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class GenerationPreset:
    """Complete versioned Stage-1 + Stage-2 generation bundle manifest.

    Attributes:
        schema_version: Manifest schema version (currently ``1``).
        name: Preset short name (e.g., ``"champion"`` or ``"fast"``).
        version: Human-readable version tag (e.g., ``"2026.12.12-top8-kdv13"``).
        description: One-line summary of the bundle.
        stage1: Stage-1 onset placement model and threshold settings.
        stage2: Stage-2 arrow selection models, meta-stacker, and decode settings.
        source_path: Resolved filesystem path the manifest was loaded from.
    """

    schema_version: int
    name: str
    version: str
    description: str
    stage1: Stage1Spec
    stage2: Stage2Spec
    source_path: pathlib.Path | None = None


def repo_root() -> pathlib.Path:
    """Return the StepCOVNet repository root directory."""
    return pathlib.Path(__file__).resolve().parents[3]


def get_default_presets_dir(base_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Return the directory holding generation preset JSON manifests.

    Args:
        base_dir: Optional repository root override.

    Returns:
        Path to ``configs/generation`` or the ``STEPCOVNET_PRESETS_DIR`` /
        ``STEPCOVNET_APP_ROOT`` override.
    """
    if base_dir is not None:
        return pathlib.Path(base_dir) / "configs" / "generation"
    env_dir = os.environ.get(PRESETS_ENV_VAR, "").strip()
    if env_dir:
        return pathlib.Path(env_dir)
    app_root = os.environ.get(APP_ROOT_ENV_VAR, "").strip()
    if app_root:
        root_p = pathlib.Path(app_root)
        portable_dir = root_p / "app" / "configs" / "generation"
        if portable_dir.is_dir():
            return portable_dir
        return root_p / "configs" / "generation"
    repo_dir = repo_root() / "configs" / "generation"
    if repo_dir.is_dir():
        return repo_dir
    cwd_dir = pathlib.Path.cwd() / "configs" / "generation"
    if cwd_dir.is_dir():
        return cwd_dir
    return repo_dir


def get_default_preset_name(presets_dir: pathlib.Path | None = None) -> str:
    """Return the preset name pointed to by ``default.json`` or ``"champion"``.

    Args:
        presets_dir: Optional directory containing preset JSON files.

    Returns:
        Active default preset name.
    """
    root_dir = (
        pathlib.Path(presets_dir)
        if presets_dir is not None
        else get_default_presets_dir()
    )
    pointer_path = root_dir / _DEFAULT_MANIFEST_FILENAME
    if pointer_path.is_file():
        data = json.loads(pointer_path.read_text(encoding="utf-8"))
        name = str(data.get("preset", "")).strip()
        if name:
            return name
    return DEFAULT_PRESET_NAME


def get_preset_overlay_dir(
    app_root: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Return the writable user/portable preset overlay directory, if configured.

    Checks ``STEPCOVNET_PRESET_OVERLAY_DIR`` first, then ``<app_root>/presets``
    when ``app_root`` or ``STEPCOVNET_APP_ROOT`` is set and is NOT a git repo
    checkout. Returns ``None`` in git checkouts so remote preset sync never
    creates untracked files or shadows tracked ``configs/generation/*.json``.

    Args:
        app_root: Optional portable/installed app root directory.

    Returns:
        Overlay directory path, or ``None`` when not configured or inside a git repo.
    """
    env_overlay = os.environ.get(PRESET_OVERLAY_DIR_ENV_VAR, "").strip()
    if env_overlay:
        return pathlib.Path(env_overlay)
    cand_root: pathlib.Path | None = None
    if app_root is not None:
        cand_root = pathlib.Path(app_root)
    else:
        env_root = os.environ.get(APP_ROOT_ENV_VAR, "").strip()
        if env_root:
            cand_root = pathlib.Path(env_root)
    if cand_root is None or (cand_root / ".git").exists():
        return None
    return cand_root / "presets"


def version_date_prefix(version: str) -> str:
    """Return ``YYYY.MM.DD`` prefix from ``version`` when present, else ``""``."""
    v = version.strip()
    if (
        len(v) >= _VERSION_DATE_PREFIX_LEN
        and v[4] == "."
        and v[7] == "."
        and v[:4].isdigit()
        and v[5:7].isdigit()
        and v[8:10].isdigit()
    ):
        return v[:_VERSION_DATE_PREFIX_LEN]
    return ""


def _read_preset_version(path: pathlib.Path) -> str | None:
    """Read the ``version`` field from a compatible preset JSON file, or ``None``."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        return None
    return str(raw.get("version", "")).strip()


def _is_mtime_newer_or_equal(
    overlay_path: pathlib.Path,
    bundled_path: pathlib.Path,
) -> bool:
    try:
        return overlay_path.stat().st_mtime >= bundled_path.stat().st_mtime
    except OSError:
        return False


def is_overlay_preset_preferred(
    overlay_path: pathlib.Path,
    bundled_path: pathlib.Path | None,
) -> bool:
    """Return ``True`` if ``overlay_path`` is valid and strictly newer than ``bundled_path``.

    Ensures an older cached remote preset never shadows a freshly upgraded app
    bundle whose bundled manifest has a newer date prefix, equal version, or
    newer revision string.

    Args:
        overlay_path: Candidate preset JSON file in the writable overlay dir.
        bundled_path: Corresponding bundled preset JSON file, or ``None``.

    Returns:
        ``True`` when ``overlay_path`` should be loaded instead of ``bundled_path``.
    """
    if not overlay_path.is_file():
        return False
    overlay_ver = _read_preset_version(overlay_path)
    if overlay_ver is None:
        return False
    if bundled_path is None or not bundled_path.is_file():
        return True
    bundled_ver = _read_preset_version(bundled_path)
    if bundled_ver is None:
        return True
    if overlay_ver == bundled_ver:
        return False
    ov_date = version_date_prefix(overlay_ver)
    bu_date = version_date_prefix(bundled_ver)
    if ov_date and bu_date:
        if ov_date > bu_date:
            return True
        if ov_date < bu_date:
            return False
        # Same-day revision: prefer whichever file was installed/synced more recently.
        return _is_mtime_newer_or_equal(overlay_path, bundled_path)
    if ov_date and not bu_date:
        return True
    if bu_date and not ov_date:
        return False
    if overlay_ver <= bundled_ver:
        return False
    return _is_mtime_newer_or_equal(overlay_path, bundled_path)


def infer_preset_capabilities(preset: GenerationPreset) -> tuple[str, ...]:
    """Infer sorted runtime capability tags required to execute ``preset``.

    Args:
        preset: Loaded :class:`GenerationPreset` manifest.

    Returns:
        Sorted tuple of capability identifiers required by this preset.
    """
    caps: set[str] = set()
    s1_paths = [m.path.lower() for m in preset.stage1.models]
    s2_paths = [m.path.lower() for m in preset.stage2.models]
    kp_paths, _ = preset_validators.resolve_kind_planner_spec(
        preset.stage2.decoding.get("selection_kind_planner_path"),
        preset.stage2.decoding.get("selection_kind_planner_paths"),
        preset.stage2.decoding.get("selection_kind_planner_weights"),
    )
    kp_paths_lower = tuple(p.lower() for p in kp_paths)
    if any("48f" in p or "44k" in p for p in s1_paths):
        caps.add("stage1_48f")
    if preset.stage1.combiner_path:
        caps.add("stage1_combiner")
    if any("44k" in p or "stems48" in p for p in (*s1_paths, *kp_paths_lower)):
        caps.add("stems48_44k")
    if any(
        "hpss88" in p or "accomp_hpss" in p or "sf92" in p
        for p in (*s1_paths, *kp_paths_lower)
    ):
        caps.add("accomp_hpss48")
    if any("sf92" in p or "superflux" in p for p in s1_paths):
        caps.add("superflux48")
    if any("drum_local_sim" in p for p in s2_paths) or bool(
        preset.stage2.decoding.get("selection_drum_repeat_guard")
    ):
        caps.add("drum_local_sim")
    if any("chroma_sim" in p or "chroma_contour_sim" in p for p in s2_paths):
        caps.add("chroma_contour_sim")
    if kp_paths_lower:
        caps.add("stage2a")
    if int(preset.stage2.decoding.get("selection_best_of_n", 1)) > 1:
        caps.add("best_of_n")
    return tuple(sorted(caps))


def resolve_bundled_presets_dir(
    presets_dir: pathlib.Path | None,
    app_root: pathlib.Path | None,
) -> pathlib.Path:
    """Resolve the bundled presets directory for ``presets_dir`` or ``app_root``."""
    if presets_dir is not None:
        return pathlib.Path(presets_dir)
    if app_root is not None:
        root_p = pathlib.Path(app_root)
        portable_dir = root_p / "app" / "configs" / "generation"
        if portable_dir.is_dir():
            return portable_dir
        direct_dir = root_p / "configs" / "generation"
        if direct_dir.is_dir():
            return direct_dir
    return get_default_presets_dir()


def list_presets(
    presets_dir: pathlib.Path | None = None,
    *,
    app_root: pathlib.Path | None = None,
    overlay_dir: pathlib.Path | None = None,
) -> list[str]:
    """Return sorted available preset names under ``presets_dir``.

    Args:
        presets_dir: Optional directory containing preset JSON files.
        app_root: Optional app root for resolving the writable overlay dir.
        overlay_dir: Optional explicit overlay directory override.

    Returns:
        Sorted preset stem names excluding ``default.json``.
    """
    root_dir = resolve_bundled_presets_dir(presets_dir, app_root)
    names: set[str] = set()
    if root_dir.is_dir():
        names.update(
            p.stem
            for p in root_dir.glob("*.json")
            if p.is_file() and p.name != _DEFAULT_MANIFEST_FILENAME
        )
    if presets_dir is None:
        resolved_overlay = (
            pathlib.Path(overlay_dir)
            if overlay_dir is not None
            else get_preset_overlay_dir(app_root)
        )
        if resolved_overlay is not None and resolved_overlay.is_dir():
            names.update(
                p.stem
                for p in resolved_overlay.glob("*.json")
                if p.is_file() and p.name != _DEFAULT_MANIFEST_FILENAME
            )
    return sorted(names)


def resolve_preset_path(
    preset: str | pathlib.Path,
    *,
    presets_dir: pathlib.Path | None = None,
    app_root: pathlib.Path | None = None,
    overlay_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve a preset name, ``"default"`` alias, or explicit JSON file path.

    Args:
        preset: Preset name (e.g., ``"champion"``), ``"default"``, or JSON path.
        presets_dir: Optional directory containing preset JSON files.
        app_root: Optional app root for resolving the writable overlay dir.
        overlay_dir: Optional explicit overlay directory override.

    Returns:
        Resolved path to the preset JSON file.

    Raises:
        FileNotFoundError: If the preset file does not exist.
    """
    raw = str(preset).strip()
    if not raw:
        raise FileNotFoundError("Empty preset name or path.")

    direct = pathlib.Path(raw)
    if direct.is_file():
        return direct.resolve()

    root_dir = resolve_bundled_presets_dir(presets_dir, app_root)
    target_name = (
        get_default_preset_name(root_dir)
        if raw == DEFAULT_PRESET_ALIAS
        else raw.removesuffix(".json")
    )
    candidate = root_dir / f"{target_name}.json"
    if presets_dir is None:
        resolved_overlay = (
            pathlib.Path(overlay_dir)
            if overlay_dir is not None
            else get_preset_overlay_dir(app_root)
        )
        if resolved_overlay is not None and resolved_overlay != root_dir:
            overlay_cand = resolved_overlay / f"{target_name}.json"
            if is_overlay_preset_preferred(overlay_cand, candidate):
                return overlay_cand.resolve()
    if candidate.is_file():
        return candidate.resolve()

    available = (
        ", ".join(list_presets(presets_dir, app_root=app_root, overlay_dir=overlay_dir))
        or "(none)"
    )
    raise FileNotFoundError(
        f"Generation preset {raw!r} not found under {root_dir} "
        f"(available: {available})."
    )


def resolve_checkpoint_path(
    raw_path: str,
    *,
    base_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve a checkpoint path from a manifest against ``base_dir`` or repo root.

    Args:
        raw_path: Absolute or repo-relative checkpoint path.
        base_dir: Optional base directory for resolving relative paths.

    Returns:
        Resolved absolute path to the checkpoint file.

    Raises:
        FileNotFoundError: If the checkpoint file cannot be found.
    """
    p = pathlib.Path(raw_path)
    if p.is_absolute():
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Preset checkpoint does not exist: {p}")

    raw_roots: list[pathlib.Path] = []
    if base_dir is not None:
        raw_roots.append(pathlib.Path(base_dir))
    models_base = os.environ.get(MODELS_BASE_DIR_ENV_VAR, "").strip()
    if models_base:
        raw_roots.append(pathlib.Path(models_base))
    app_root = os.environ.get(APP_ROOT_ENV_VAR, "").strip()
    if app_root:
        raw_roots.append(pathlib.Path(app_root))
    raw_roots.append(repo_root())
    raw_roots.append(pathlib.Path.cwd())

    search_roots: list[pathlib.Path] = []
    seen_roots: set[pathlib.Path] = set()
    for root in raw_roots:
        if root not in seen_roots:
            seen_roots.add(root)
            search_roots.append(root)
    for root in search_roots:
        cand = root / p
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        f"Preset checkpoint {raw_path!r} not found (searched: "
        f"{', '.join(str(r) for r in search_roots)}). "
        "Ensure online access so StepCOVNet can auto-download verified preset "
        "weights from GitHub Releases (or run "
        "`python scripts/sync_generation_models.py --pull` for private remote sync)."
    )


def _parse_model_specs(raw_models: Any, *, section: str) -> tuple[ModelSpec, ...]:
    """Parse and validate a non-empty list of ``ModelSpec`` dicts.

    Args:
        raw_models: Raw JSON value for ``models``.
        section: Section name for error context (``"stage1"`` or ``"stage2"``).

    Returns:
        Tuple of parsed ``ModelSpec`` instances.

    Raises:
        ValueError: If ``raw_models`` is missing, empty, or malformed.
    """
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError(f"Preset '{section}.models' must be a non-empty list.")
    specs: list[ModelSpec] = []
    for idx, entry in enumerate(raw_models):
        if not isinstance(entry, dict) or not str(entry.get("path", "")).strip():
            raise ValueError(
                f"Preset '{section}.models[{idx}]' must be an object with 'path'."
            )
        weight = float(entry.get("weight", 1.0))
        if weight < 0.0:
            raise ValueError(
                f"Preset '{section}.models[{idx}].weight' must be >= 0 (got {weight})."
            )
        raw_hw = entry.get("hold_weight")
        hold_weight = float(raw_hw) if raw_hw is not None else None
        if hold_weight is not None and hold_weight < 0.0:
            raise ValueError(
                f"Preset '{section}.models[{idx}].hold_weight' must be >= 0."
            )
        raw_jw = entry.get("jump_weight")
        jump_weight = float(raw_jw) if raw_jw is not None else None
        if jump_weight is not None and jump_weight < 0.0:
            raise ValueError(
                f"Preset '{section}.models[{idx}].jump_weight' must be >= 0."
            )
        raw_iw = entry.get("intro_weight")
        intro_weight = float(raw_iw) if raw_iw is not None else None
        if intro_weight is not None and (
            not math.isfinite(intro_weight) or intro_weight < 0.0
        ):
            raise ValueError(
                f"Preset '{section}.models[{idx}].intro_weight' must be finite and >= 0."
            )
        specs.append(
            ModelSpec(
                path=str(entry["path"]).strip(),
                weight=weight,
                hold_weight=hold_weight,
                jump_weight=jump_weight,
                intro_weight=intro_weight,
                sha256=str(entry.get("sha256", "")).strip().lower(),
            )
        )
    return tuple(specs)


def _validate_extra_dict(
    raw: Any,
    *,
    allowed: frozenset[str],
    section: str,
) -> dict[str, Any]:
    """Validate an optional dictionary of generation kwargs.

    Args:
        raw: Raw JSON value (or ``None``).
        allowed: Set of permitted key names.
        section: Section label for error messages.

    Returns:
        Shallow copy of validated kwargs.

    Raises:
        ValueError: If ``raw`` is not a dict or contains unknown keys.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Preset '{section}' must be a JSON object.")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in preset '{section}': {', '.join(unknown)}.")
    return dict(raw)


def load_preset(
    preset: str | pathlib.Path,
    *,
    presets_dir: pathlib.Path | None = None,
    app_root: pathlib.Path | None = None,
    overlay_dir: pathlib.Path | None = None,
) -> GenerationPreset:
    """Load and validate a ``GenerationPreset`` manifest from JSON.

    Args:
        preset: Preset name (e.g., ``"champion"``), ``"default"``, or JSON path.
        presets_dir: Optional directory containing preset JSON files.
        app_root: Optional app root for resolving the writable overlay dir.
        overlay_dir: Optional explicit overlay directory override.

    Returns:
        Validated ``GenerationPreset`` dataclass instance.

    Raises:
        FileNotFoundError: If the preset manifest file cannot be found.
        ValueError: If the manifest schema or fields are invalid.
    """
    path = resolve_preset_path(
        preset,
        presets_dir=presets_dir,
        app_root=app_root,
        overlay_dir=overlay_dir,
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Preset manifest must be a JSON object: {path}")

    schema_version = int(data.get("schema_version", 0))
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported preset schema_version={schema_version} in {path} "
            f"(expected {SCHEMA_VERSION})."
        )

    raw_s1 = data.get("stage1")
    raw_s2 = data.get("stage2")
    if not isinstance(raw_s1, dict) or not isinstance(raw_s2, dict):
        raise ValueError(f"Preset {path} must define 'stage1' and 'stage2' objects.")

    s1_models = _parse_model_specs(raw_s1.get("models"), section="stage1")
    s1_extra = _validate_extra_dict(
        raw_s1.get("extra_kwargs"),
        allowed=VALID_STAGE1_EXTRA_KEYS,
        section="stage1.extra_kwargs",
    )
    if (
        "s1_intro_preroll_beats" in s1_extra
        and s1_extra["s1_intro_preroll_beats"] is not None
    ):
        s1_extra["s1_intro_preroll_beats"] = (
            preset_validators.validate_s1_intro_preroll_beats(
                s1_extra["s1_intro_preroll_beats"]
            )
        )
    if "s1_intro_threshold" in s1_extra and s1_extra["s1_intro_threshold"] is not None:
        s1_extra["s1_intro_threshold"] = preset_validators.validate_s1_intro_threshold(
            s1_extra["s1_intro_threshold"]
        )
    if (
        "subslot_offset_scale" in s1_extra
        and s1_extra["subslot_offset_scale"] is not None
    ):
        s1_extra["subslot_offset_scale"] = (
            preset_validators.validate_subslot_offset_scale(
                s1_extra["subslot_offset_scale"]
            )
        )
    raw_quiet = raw_s1.get("s1_quiet_rel_db")
    raw_s1_comb = raw_s1.get("combiner_path")
    s1_combiner_path = (str(raw_s1_comb).strip() or None) if raw_s1_comb else None
    s1_combiner_sha256 = str(raw_s1.get("combiner_sha256", "")).strip().lower()
    if s1_combiner_path and len(s1_models) < 2:
        raise ValueError(
            f"Preset {path} sets stage1.combiner_path with fewer than 2 models."
        )
    if s1_combiner_sha256 and not s1_combiner_path:
        raise ValueError(
            f"Preset {path} sets stage1.combiner_sha256 without stage1.combiner_path."
        )
    stage1 = Stage1Spec(
        models=s1_models,
        threshold=float(raw_s1.get("threshold", 0.5)),
        s1_quiet_rel_db=float(raw_quiet) if raw_quiet is not None else None,
        s1_quiet_window_sec=float(raw_s1.get("s1_quiet_window_sec", 0.25)),
        combiner_path=s1_combiner_path,
        combiner_sha256=s1_combiner_sha256,
        extra_kwargs=s1_extra,
    )

    s2_models = _parse_model_specs(raw_s2.get("models"), section="stage2")
    blend_mode = str(raw_s2.get("blend_mode", "probs")).strip()
    if blend_mode not in preset_validators.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"Invalid stage2.blend_mode={blend_mode!r} in {path} "
            f"(valid: {preset_validators.VALID_ENSEMBLE_BLEND_MODES})."
        )
    raw_ms = raw_s2.get("meta_stacker_path")
    meta_stacker_path = str(raw_ms).strip() if raw_ms else None
    if meta_stacker_path and len(s2_models) < 2:
        raise ValueError(
            f"Preset {path} sets stage2.meta_stacker_path with fewer than 2 models."
        )
    s2_decoding = _validate_extra_dict(
        raw_s2.get("decoding"),
        allowed=VALID_DECODING_KEYS,
        section="stage2.decoding",
    )
    if "selection_kind_planner_path" in s2_decoding:
        raw_kp = s2_decoding["selection_kind_planner_path"]
        s2_decoding["selection_kind_planner_path"] = (
            str(raw_kp).strip() if raw_kp else None
        )
    if (
        "selection_kind_planner_paths" in s2_decoding
        and s2_decoding["selection_kind_planner_paths"] is not None
    ):
        raw_kp_paths = s2_decoding["selection_kind_planner_paths"]
        if not isinstance(raw_kp_paths, list):
            raise ValueError(
                f"Preset {path} field stage2.decoding.selection_kind_planner_paths "
                f"must be a list or null, got {raw_kp_paths!r}."
            )
        cleaned_kp_paths: list[str] = []
        for idx, item in enumerate(raw_kp_paths):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"Preset {path} field stage2.decoding.selection_kind_planner_paths[{idx}] "
                    f"must be a non-empty string, got {item!r}."
                )
            cleaned_kp_paths.append(item.strip())
        s2_decoding["selection_kind_planner_paths"] = cleaned_kp_paths or None
    if (
        "selection_kind_planner_weights" in s2_decoding
        and s2_decoding["selection_kind_planner_weights"] is not None
    ):
        raw_kp_weights = s2_decoding["selection_kind_planner_weights"]
        if not isinstance(raw_kp_weights, list):
            raise ValueError(
                f"Preset {path} field stage2.decoding.selection_kind_planner_weights "
                f"must be a list or null, got {raw_kp_weights!r}."
            )
    resolved_kp_paths, _ = preset_validators.resolve_kind_planner_spec(
        s2_decoding.get("selection_kind_planner_path"),
        s2_decoding.get("selection_kind_planner_paths"),
        s2_decoding.get("selection_kind_planner_weights"),
    )
    raw_kp_shas = raw_s2.get("kind_planner_sha256s")
    if raw_kp_shas is None:
        kind_planner_sha256s: list[str] | None = None
    elif isinstance(raw_kp_shas, list) and all(isinstance(s, str) for s in raw_kp_shas):
        kp_multi = s2_decoding.get("selection_kind_planner_paths")
        if not kp_multi:
            raise ValueError(
                f"Preset {path} sets stage2.kind_planner_sha256s without "
                "stage2.decoding.selection_kind_planner_paths."
            )
        if len(raw_kp_shas) != len(resolved_kp_paths):
            raise ValueError(
                f"Preset {path} stage2.kind_planner_sha256s length ({len(raw_kp_shas)}) "
                f"must match selection_kind_planner_paths ({len(resolved_kp_paths)})."
            )
        kind_planner_sha256s = [s.strip().lower() for s in raw_kp_shas]
    else:
        raise ValueError(
            f"Preset {path} field stage2.kind_planner_sha256s must be a list of strings "
            f"or null, got {raw_kp_shas!r}."
        )
    if (
        "selection_kind_planner_pool_mode" in s2_decoding
        and s2_decoding["selection_kind_planner_pool_mode"] is not None
    ):
        s2_decoding["selection_kind_planner_pool_mode"] = validate_s2a_pool_mode(
            s2_decoding["selection_kind_planner_pool_mode"]
        )
    if (
        "selection_kind_planner_pool_weight" in s2_decoding
        and s2_decoding["selection_kind_planner_pool_weight"] is not None
    ):
        s2_decoding["selection_kind_planner_pool_weight"] = (
            preset_validators.validate_s2a_pool_weight(
                s2_decoding["selection_kind_planner_pool_weight"]
            )
        )
    if (
        "selection_kind_planner_logodds_beta" in s2_decoding
        and s2_decoding["selection_kind_planner_logodds_beta"] is not None
    ):
        s2_decoding["selection_kind_planner_logodds_beta"] = (
            preset_validators.validate_s2a_logodds_beta(
                s2_decoding["selection_kind_planner_logodds_beta"]
            )
        )
    if (
        "selection_kind_planner_jump_logodds_beta" in s2_decoding
        and s2_decoding["selection_kind_planner_jump_logodds_beta"] is not None
    ):
        s2_decoding["selection_kind_planner_jump_logodds_beta"] = (
            preset_validators.validate_s2a_jump_logodds_beta(
                s2_decoding["selection_kind_planner_jump_logodds_beta"]
            )
        )
    if (
        "selection_drum_repeat_guard" in s2_decoding
        and s2_decoding["selection_drum_repeat_guard"] is not None
    ):
        raw_dr_guard = s2_decoding["selection_drum_repeat_guard"]
        if not isinstance(raw_dr_guard, bool):
            raise ValueError(
                f"selection_drum_repeat_guard must be a bool, got {raw_dr_guard!r}."
            )
    if (
        "selection_drum_repeat_jack_bonus" in s2_decoding
        and s2_decoding["selection_drum_repeat_jack_bonus"] is not None
    ):
        s2_decoding["selection_drum_repeat_jack_bonus"] = (
            preset_validators.validate_drum_repeat_jack_bonus(
                s2_decoding["selection_drum_repeat_jack_bonus"]
            )
        )
    if (
        "selection_extreme_twist_penalty" in s2_decoding
        and s2_decoding["selection_extreme_twist_penalty"] is not None
    ):
        s2_decoding["selection_extreme_twist_penalty"] = validate_extreme_twist_penalty(
            s2_decoding["selection_extreme_twist_penalty"]
        )
    if (
        "selection_trill_penalty" in s2_decoding
        and s2_decoding["selection_trill_penalty"] is not None
    ):
        s2_decoding["selection_trill_penalty"] = (
            preset_validators.validate_trill_penalty(
                s2_decoding["selection_trill_penalty"]
            )
        )
    if (
        "selection_cycle_penalty" in s2_decoding
        and s2_decoding["selection_cycle_penalty"] is not None
    ):
        s2_decoding["selection_cycle_penalty"] = (
            preset_validators.validate_cycle_penalty(
                s2_decoding["selection_cycle_penalty"]
            )
        )
    for _ft_key in (
        "selection_fast_jack_penalty",
        "selection_fast_jump_overlap_penalty",
    ):
        if _ft_key in s2_decoding and s2_decoding[_ft_key] is not None:
            s2_decoding[_ft_key] = preset_validators.validate_fast_transition_penalty(
                s2_decoding[_ft_key], name=_ft_key
            )
    if (
        "selection_fast_jack_max_ms" in s2_decoding
        and s2_decoding["selection_fast_jack_max_ms"] is not None
    ):
        s2_decoding["selection_fast_jack_max_ms"] = (
            preset_validators.validate_fast_jack_max_ms(
                s2_decoding["selection_fast_jack_max_ms"]
            )
        )
    if (
        "selection_fourgram_rep_penalty" in s2_decoding
        and s2_decoding["selection_fourgram_rep_penalty"] is not None
    ):
        s2_decoding["selection_fourgram_rep_penalty"] = (
            preset_validators.validate_fourgram_rep_penalty(
                s2_decoding["selection_fourgram_rep_penalty"]
            )
        )
    if "selection_best_of_n" in s2_decoding:
        s2_decoding["selection_best_of_n"] = validate_selection_best_of_n(
            s2_decoding["selection_best_of_n"]
        )
    if "selection_learned_verifier_path" in s2_decoding:
        s2_decoding["selection_learned_verifier_path"] = (
            preset_validators.validate_learned_verifier_path(
                s2_decoding["selection_learned_verifier_path"]
            )
        )
    if "selection_learned_verifier_mode" in s2_decoding:
        raw_lv_mode = s2_decoding["selection_learned_verifier_mode"]
        s2_decoding["selection_learned_verifier_mode"] = (
            preset_validators.DEFAULT_LEARNED_VERIFIER_MODE
            if raw_lv_mode is None
            else preset_validators.validate_learned_verifier_mode(raw_lv_mode)
        )
    if "selection_learned_verifier_blend" in s2_decoding:
        raw_lv_blend = s2_decoding["selection_learned_verifier_blend"]
        s2_decoding["selection_learned_verifier_blend"] = (
            preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND
            if raw_lv_blend is None
            else preset_validators.validate_learned_verifier_blend(raw_lv_blend)
        )
    raw_lv_sha = raw_s2.get("learned_verifier_sha256")
    if raw_lv_sha is None:
        learned_verifier_sha256 = ""
    elif isinstance(raw_lv_sha, str):
        learned_verifier_sha256 = raw_lv_sha.strip().lower()
    else:
        raise ValueError(
            f"Preset {path} field stage2.learned_verifier_sha256 must be a string "
            f"or null, got {raw_lv_sha!r}."
        )
    if learned_verifier_sha256 and not s2_decoding.get(
        "selection_learned_verifier_path"
    ):
        raise ValueError(
            f"Preset {path} sets stage2.learned_verifier_sha256 without "
            "stage2.decoding.selection_learned_verifier_path."
        )
    stage2 = Stage2Spec(
        models=s2_models,
        blend_mode=blend_mode,
        meta_stacker_path=meta_stacker_path,
        meta_stacker_sha256=str(raw_s2.get("meta_stacker_sha256", "")).strip().lower(),
        kind_planner_sha256=str(raw_s2.get("kind_planner_sha256", "")).strip().lower(),
        kind_planner_sha256s=kind_planner_sha256s,
        learned_verifier_sha256=learned_verifier_sha256,
        decoding=s2_decoding,
    )

    return GenerationPreset(
        schema_version=schema_version,
        name=str(data.get("name", path.stem)).strip() or path.stem,
        version=str(data.get("version", "")).strip(),
        description=str(data.get("description", "")).strip(),
        stage1=stage1,
        stage2=stage2,
        source_path=path,
    )


def preset_to_dict(preset: GenerationPreset) -> dict[str, Any]:
    """Serialize a ``GenerationPreset`` into a JSON-ready dictionary.

    Args:
        preset: ``GenerationPreset`` instance to serialize.

    Returns:
        Dictionary matching ``schema_version = 1``.
    """

    def _ser_model(spec: ModelSpec, *, include_hold_weight: bool) -> dict[str, Any]:
        out: dict[str, Any] = {"path": spec.path, "weight": spec.weight}
        if include_hold_weight and spec.hold_weight is not None:
            out["hold_weight"] = spec.hold_weight
        if include_hold_weight and spec.jump_weight is not None:
            out["jump_weight"] = spec.jump_weight
        if include_hold_weight and spec.intro_weight is not None:
            out["intro_weight"] = spec.intro_weight
        if spec.sha256:
            out["sha256"] = spec.sha256
        return out

    stage1_dict: dict[str, Any] = {
        "models": [
            _ser_model(m, include_hold_weight=True) for m in preset.stage1.models
        ],
        "threshold": preset.stage1.threshold,
        "s1_quiet_rel_db": preset.stage1.s1_quiet_rel_db,
        "s1_quiet_window_sec": preset.stage1.s1_quiet_window_sec,
    }
    if preset.stage1.combiner_path:
        stage1_dict["combiner_path"] = preset.stage1.combiner_path
    if preset.stage1.combiner_sha256:
        stage1_dict["combiner_sha256"] = preset.stage1.combiner_sha256
    if preset.stage1.extra_kwargs:
        stage1_dict["extra_kwargs"] = dict(preset.stage1.extra_kwargs)

    stage2_dict: dict[str, Any] = {
        "models": [
            _ser_model(m, include_hold_weight=False) for m in preset.stage2.models
        ],
        "blend_mode": preset.stage2.blend_mode,
        "meta_stacker_path": preset.stage2.meta_stacker_path,
        "decoding": dict(preset.stage2.decoding),
    }
    if preset.stage2.meta_stacker_sha256:
        stage2_dict["meta_stacker_sha256"] = preset.stage2.meta_stacker_sha256
    if preset.stage2.kind_planner_sha256:
        stage2_dict["kind_planner_sha256"] = preset.stage2.kind_planner_sha256
    if preset.stage2.kind_planner_sha256s is not None:
        stage2_dict["kind_planner_sha256s"] = list(preset.stage2.kind_planner_sha256s)
    if preset.stage2.learned_verifier_sha256:
        stage2_dict["learned_verifier_sha256"] = preset.stage2.learned_verifier_sha256

    return {
        "schema_version": preset.schema_version,
        "name": preset.name,
        "version": preset.version,
        "description": preset.description,
        "stage1": stage1_dict,
        "stage2": stage2_dict,
    }


def save_preset(
    preset: GenerationPreset,
    output_path: str | pathlib.Path,
) -> pathlib.Path:
    """Write ``preset`` as formatted JSON to ``output_path``.

    Args:
        preset: ``GenerationPreset`` instance to persist.
        output_path: Destination JSON file path.

    Returns:
        Resolved path to the written JSON file.
    """
    dest = pathlib.Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(preset_to_dict(preset), indent=2) + "\n",
        encoding="utf-8",
    )
    return dest.resolve()


def set_default_preset(
    preset_name: str,
    *,
    presets_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Update ``default.json`` to point to ``preset_name``.

    Args:
        preset_name: Target preset stem name (must exist in ``presets_dir``).
        presets_dir: Optional directory containing preset JSON files.

    Returns:
        Path to the updated ``default.json`` pointer file.

    Raises:
        FileNotFoundError: If ``preset_name`` does not exist in ``presets_dir``.
    """
    root_dir = (
        pathlib.Path(presets_dir)
        if presets_dir is not None
        else get_default_presets_dir()
    )
    resolve_preset_path(preset_name, presets_dir=root_dir)
    pointer = root_dir / _DEFAULT_MANIFEST_FILENAME
    pointer.write_text(
        json.dumps(
            {"schema_version": SCHEMA_VERSION, "preset": preset_name},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return pointer.resolve()


__all__ = [
    "APP_ROOT_ENV_VAR",
    "CUSTOM_PRESET_NAME",
    "DEFAULT_EXTREME_TWIST_PENALTY",
    "DEFAULT_PRESET_ALIAS",
    "DEFAULT_PRESET_NAME",
    "DEFAULT_S2A_POOL_MODE",
    "E2E_ONLY_STAGE1_EXTRA_KEYS",
    "GenerationPreset",
    "MODELS_BASE_DIR_ENV_VAR",
    "ModelSpec",
    "PRESETS_ENV_VAR",
    "PRESET_OVERLAY_DIR_ENV_VAR",
    "RUNTIME_PRESET_CAPABILITIES",
    "S2A_ADAPTIVE_BAND_NAME",
    "SCHEMA_VERSION",
    "Stage1Spec",
    "Stage2Spec",
    "VALID_DECODING_KEYS",
    "VALID_S2A_POOL_MODES",
    "VALID_STAGE1_EXTRA_KEYS",
    "get_default_preset_name",
    "get_default_presets_dir",
    "get_preset_overlay_dir",
    "infer_preset_capabilities",
    "is_overlay_preset_preferred",
    "list_presets",
    "load_preset",
    "preset_to_dict",
    "repo_root",
    "resolve_checkpoint_path",
    "resolve_preset_path",
    "save_preset",
    "set_default_preset",
    "validate_extreme_twist_penalty",
    "validate_s2a_pool_mode",
    "validate_selection_best_of_n",
    "version_date_prefix",
]
