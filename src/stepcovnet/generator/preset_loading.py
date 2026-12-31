"""Runtime checkpoint loading, hashing, and CLI/UI adapters for generation presets."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import pathlib
from typing import Any

from stepcovnet.core import preset_validators
from stepcovnet.generator import presets

_HASH_CHUNK_BYTES: int = 1024 * 1024


def compute_file_sha256(path: pathlib.Path) -> str:
    """Return lowercase hex SHA-256 digest for ``path``.

    Args:
        path: File path to hash.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_sha256(path: pathlib.Path, expected_sha256: str) -> None:
    """Verify ``path`` matches ``expected_sha256`` when non-empty.

    Args:
        path: Resolved checkpoint file path.
        expected_sha256: Expected hex SHA-256 string (skipped if empty).

    Raises:
        ValueError: If the computed digest differs from ``expected_sha256``.
    """
    expected = expected_sha256.strip().lower()
    if not expected:
        return
    actual = compute_file_sha256(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected[:16]}…, "
            f"got {actual[:16]}…."
        )


def preset_checkpoints_available(
    preset: str | pathlib.Path,
    *,
    presets_dir: pathlib.Path | None = None,
    base_dir: pathlib.Path | None = None,
    app_root: pathlib.Path | None = None,
    overlay_dir: pathlib.Path | None = None,
) -> bool:
    """Return ``True`` if ``preset`` loads and all referenced checkpoints exist.

    Args:
        preset: Preset name, ``"default"``, or JSON path.
        presets_dir: Optional directory containing preset JSON files.
        base_dir: Optional base directory for resolving relative checkpoint paths.
        app_root: Optional app root for resolving bundled + overlay presets.
        overlay_dir: Optional explicit preset overlay directory.

    Returns:
        ``True`` when the manifest and all Stage-1/Stage-2 files exist on disk.
    """
    try:
        loaded = presets.load_preset(
            preset,
            presets_dir=presets_dir,
            app_root=app_root,
            overlay_dir=overlay_dir,
        )
        for spec in (*loaded.stage1.models, *loaded.stage2.models):
            presets.resolve_checkpoint_path(spec.path, base_dir=base_dir)
        if loaded.stage1.combiner_path:
            presets.resolve_checkpoint_path(
                loaded.stage1.combiner_path, base_dir=base_dir
            )
        if loaded.stage2.meta_stacker_path:
            presets.resolve_checkpoint_path(
                loaded.stage2.meta_stacker_path, base_dir=base_dir
            )
        kp_paths, _ = preset_validators.resolve_kind_planner_spec(
            loaded.stage2.decoding.get("selection_kind_planner_path"),
            loaded.stage2.decoding.get("selection_kind_planner_paths"),
            loaded.stage2.decoding.get("selection_kind_planner_weights"),
        )
        for kp_path in kp_paths:
            presets.resolve_checkpoint_path(kp_path, base_dir=base_dir)
        lv_path = loaded.stage2.decoding.get("selection_learned_verifier_path")
        if lv_path:
            presets.resolve_checkpoint_path(str(lv_path), base_dir=base_dir)
    except (FileNotFoundError, ValueError, OSError):
        return False
    return True


def preset_generate_kwargs(preset: presets.GenerationPreset) -> dict[str, Any]:
    """Return ``generate_output_data`` keyword overrides defined by ``preset``.

    Args:
        preset: Loaded ``GenerationPreset`` instance.

    Returns:
        Dictionary of Stage-1 and Stage-2 decoding kwargs.
    """
    kwargs: dict[str, Any] = {
        "threshold": preset.stage1.threshold,
        "s1_quiet_rel_db": preset.stage1.s1_quiet_rel_db,
        "s1_quiet_window_sec": preset.stage1.s1_quiet_window_sec,
    }
    for k, v in preset.stage1.extra_kwargs.items():
        if k not in presets.E2E_ONLY_STAGE1_EXTRA_KEYS:
            kwargs[k] = v
    kwargs.update(preset.stage2.decoding)
    return kwargs


def preset_cli_defaults(
    preset: presets.GenerationPreset,
    *,
    base_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Convert ``preset`` into ``cli.PARSER`` default attribute values.

    Args:
        preset: Loaded ``GenerationPreset`` instance.
        base_dir: Optional base directory for resolving relative checkpoint paths.

    Returns:
        Mapping of ``cli.PARSER`` argument names to resolved values.
    """
    s1_paths = [
        str(presets.resolve_checkpoint_path(m.path, base_dir=base_dir))
        for m in preset.stage1.models
    ]
    s2_paths = [
        str(presets.resolve_checkpoint_path(m.path, base_dir=base_dir))
        for m in preset.stage2.models
    ]
    defaults: dict[str, Any] = preset_generate_kwargs(preset)
    raw_kp_path = defaults.get("selection_kind_planner_path")
    if raw_kp_path:
        defaults["selection_kind_planner_path"] = str(
            presets.resolve_checkpoint_path(str(raw_kp_path), base_dir=base_dir)
        )
    elif "selection_kind_planner_path" in defaults:
        defaults["selection_kind_planner_path"] = None
    raw_kp_paths = defaults.get("selection_kind_planner_paths")
    if raw_kp_paths:
        defaults["selection_kind_planner_paths"] = [
            str(presets.resolve_checkpoint_path(str(p), base_dir=base_dir))
            for p in raw_kp_paths
        ]
    elif "selection_kind_planner_paths" in defaults:
        defaults["selection_kind_planner_paths"] = None
    raw_lv_path = defaults.get("selection_learned_verifier_path")
    if raw_lv_path:
        defaults["selection_learned_verifier_path"] = str(
            presets.resolve_checkpoint_path(str(raw_lv_path), base_dir=base_dir)
        )
    elif "selection_learned_verifier_path" in defaults:
        defaults["selection_learned_verifier_path"] = None
    if len(s1_paths) == 1:
        if preset.stage1.combiner_path:
            raise ValueError(
                f"Preset {preset.name!r} sets stage1.combiner_path with fewer than 2 models."
            )
        defaults["onset_model_path"] = s1_paths[0]
        defaults["onset_model_paths"] = None
        defaults["onset_weights"] = None
        defaults["onset_hold_weights"] = None
        defaults["onset_jump_weights"] = None
        defaults["onset_intro_weights"] = None
        defaults["onset_combiner_path"] = None
    else:
        defaults["onset_model_path"] = None
        defaults["onset_model_paths"] = s1_paths
        defaults["onset_weights"] = [m.weight for m in preset.stage1.models]
        if any(m.hold_weight is not None for m in preset.stage1.models):
            defaults["onset_hold_weights"] = [
                m.hold_weight if m.hold_weight is not None else m.weight
                for m in preset.stage1.models
            ]
        else:
            defaults["onset_hold_weights"] = None
        if any(m.jump_weight is not None for m in preset.stage1.models):
            defaults["onset_jump_weights"] = [
                m.jump_weight if m.jump_weight is not None else 0.0
                for m in preset.stage1.models
            ]
        else:
            defaults["onset_jump_weights"] = None
        if any(m.intro_weight is not None for m in preset.stage1.models):
            defaults["onset_intro_weights"] = [
                m.intro_weight if m.intro_weight is not None else m.weight
                for m in preset.stage1.models
            ]
        else:
            defaults["onset_intro_weights"] = None
        defaults["onset_combiner_path"] = (
            str(
                presets.resolve_checkpoint_path(
                    preset.stage1.combiner_path, base_dir=base_dir
                )
            )
            if preset.stage1.combiner_path
            else None
        )

    if len(s2_paths) == 1:
        defaults["arrow_model_path"] = s2_paths[0]
        defaults["arrow_model_paths"] = None
        defaults["arrow_weights"] = None
        defaults["arrow_blend_mode"] = preset.stage2.blend_mode
        defaults["arrow_meta_stacker_path"] = None
    else:
        defaults["arrow_model_path"] = None
        defaults["arrow_model_paths"] = s2_paths
        defaults["arrow_weights"] = [m.weight for m in preset.stage2.models]
        defaults["arrow_blend_mode"] = preset.stage2.blend_mode
        defaults["arrow_meta_stacker_path"] = (
            str(
                presets.resolve_checkpoint_path(
                    preset.stage2.meta_stacker_path, base_dir=base_dir
                )
            )
            if preset.stage2.meta_stacker_path
            else None
        )
    return defaults


def verify_preset_hashes(
    preset: presets.GenerationPreset,
    *,
    base_dir: pathlib.Path | None = None,
) -> None:
    """Verify SHA-256 checksums for every hashed checkpoint in ``preset``.

    Args:
        preset: Loaded ``GenerationPreset`` instance.
        base_dir: Optional base directory for resolving relative checkpoint paths.

    Raises:
        FileNotFoundError: If any checkpoint file is missing.
        ValueError: If any file's SHA-256 digest does not match the manifest.
    """
    for spec in (*preset.stage1.models, *preset.stage2.models):
        resolved = presets.resolve_checkpoint_path(spec.path, base_dir=base_dir)
        verify_file_sha256(resolved, spec.sha256)
    if preset.stage1.combiner_path:
        comb_path = presets.resolve_checkpoint_path(
            preset.stage1.combiner_path, base_dir=base_dir
        )
        verify_file_sha256(comb_path, preset.stage1.combiner_sha256)
    if preset.stage2.meta_stacker_path:
        ms_path = presets.resolve_checkpoint_path(
            preset.stage2.meta_stacker_path, base_dir=base_dir
        )
        verify_file_sha256(ms_path, preset.stage2.meta_stacker_sha256)
    kp_multi = preset.stage2.decoding.get("selection_kind_planner_paths")
    if kp_multi:
        shas = preset.stage2.kind_planner_sha256s
        for idx, kp_path in enumerate(kp_multi):
            resolved_kp = presets.resolve_checkpoint_path(
                str(kp_path), base_dir=base_dir
            )
            verify_file_sha256(resolved_kp, shas[idx] if shas is not None else "")
    elif kp_path := preset.stage2.decoding.get("selection_kind_planner_path"):
        resolved_kp = presets.resolve_checkpoint_path(str(kp_path), base_dir=base_dir)
        verify_file_sha256(resolved_kp, preset.stage2.kind_planner_sha256)
    lv_path = preset.stage2.decoding.get("selection_learned_verifier_path")
    if lv_path:
        resolved_lv = presets.resolve_checkpoint_path(str(lv_path), base_dir=base_dir)
        verify_file_sha256(resolved_lv, preset.stage2.learned_verifier_sha256)


def load_preset_stage1_model(
    preset: presets.GenerationPreset,
    *,
    device: object,
    beat_tracking_mod: Any = None,
    base_dir: pathlib.Path | None = None,
    verify_sha256: bool = False,
) -> Any:
    """Load the Stage-1 onset model or ensemble specified by ``preset``.

    Args:
        preset: Loaded ``GenerationPreset`` instance.
        device: Target compute device.
        beat_tracking_mod: Optional Stage-1 inference module (defaults lazily
            to ``stepcovnet.stage1.inference``; injectable for tests).
        base_dir: Optional base directory for resolving relative paths.
        verify_sha256: Whether to verify SHA-256 checksums before loading.

    Returns:
        Loaded single onset model or onset ensemble wrapper.
    """
    if beat_tracking_mod is None:
        beat_tracking_mod = importlib.import_module("stepcovnet.stage1.inference")
    paths: list[str] = []
    for spec in preset.stage1.models:
        resolved = presets.resolve_checkpoint_path(spec.path, base_dir=base_dir)
        if verify_sha256:
            verify_file_sha256(resolved, spec.sha256)
        paths.append(str(resolved))
    if len(paths) == 1:
        if preset.stage1.combiner_path:
            raise ValueError(
                f"Preset {preset.name!r} sets stage1.combiner_path with fewer than 2 models."
            )
        return beat_tracking_mod.load_onset_model_auto(paths[0], device=device)
    weights = [m.weight for m in preset.stage1.models]
    hold_weights = (
        [
            m.hold_weight if m.hold_weight is not None else m.weight
            for m in preset.stage1.models
        ]
        if any(m.hold_weight is not None for m in preset.stage1.models)
        else None
    )
    jump_weights = (
        [
            m.jump_weight if m.jump_weight is not None else 0.0
            for m in preset.stage1.models
        ]
        if any(m.jump_weight is not None for m in preset.stage1.models)
        else None
    )
    intro_weights = (
        [
            m.intro_weight if m.intro_weight is not None else m.weight
            for m in preset.stage1.models
        ]
        if any(m.intro_weight is not None for m in preset.stage1.models)
        else None
    )
    load_kw: dict[str, Any] = {
        "weights": weights,
        "hold_weights": hold_weights,
        "jump_weights": jump_weights,
        "device": device,
    }
    if intro_weights is not None:
        load_kw["intro_weights"] = intro_weights
    if preset.stage1.combiner_path:
        resolved_comb = presets.resolve_checkpoint_path(
            preset.stage1.combiner_path, base_dir=base_dir
        )
        if verify_sha256:
            verify_file_sha256(resolved_comb, preset.stage1.combiner_sha256)
        load_kw["combiner_path"] = str(resolved_comb)
    return beat_tracking_mod.load_onset_models_auto(
        paths,
        **load_kw,
    )


def load_preset_stage2_model(
    preset: presets.GenerationPreset,
    *,
    device: object,
    generator_mod: Any = None,
    base_dir: pathlib.Path | None = None,
    verify_sha256: bool = False,
) -> Any:
    """Load the Stage-2 arrow model or ensemble specified by ``preset``.

    Args:
        preset: Loaded ``GenerationPreset`` instance.
        device: Target compute device.
        generator_mod: Optional module exposing ``load_arrow_model_auto`` and
            ``load_arrow_models_auto`` (defaults lazily to
            ``stepcovnet.generator.arrow_models``; injectable for tests).
        base_dir: Optional base directory for resolving relative paths.
        verify_sha256: Whether to verify SHA-256 checksums before loading.

    Returns:
        Loaded single arrow model or arrow ensemble wrapper.
    """
    if generator_mod is None:
        generator_mod = importlib.import_module("stepcovnet.generator.arrow_models")
    paths: list[str] = []
    for spec in preset.stage2.models:
        resolved = presets.resolve_checkpoint_path(spec.path, base_dir=base_dir)
        if verify_sha256:
            verify_file_sha256(resolved, spec.sha256)
        paths.append(str(resolved))
    if verify_sha256:
        kp_multi = preset.stage2.decoding.get("selection_kind_planner_paths")
        if kp_multi:
            shas = preset.stage2.kind_planner_sha256s
            for idx, kp_path in enumerate(kp_multi):
                resolved_kp = presets.resolve_checkpoint_path(
                    str(kp_path), base_dir=base_dir
                )
                verify_file_sha256(resolved_kp, shas[idx] if shas is not None else "")
        elif kp_path := preset.stage2.decoding.get("selection_kind_planner_path"):
            resolved_kp = presets.resolve_checkpoint_path(
                str(kp_path), base_dir=base_dir
            )
            verify_file_sha256(resolved_kp, preset.stage2.kind_planner_sha256)
    if verify_sha256 and (
        lv_path := preset.stage2.decoding.get("selection_learned_verifier_path")
    ):
        resolved_lv = presets.resolve_checkpoint_path(str(lv_path), base_dir=base_dir)
        verify_file_sha256(resolved_lv, preset.stage2.learned_verifier_sha256)
    if len(paths) == 1:
        return generator_mod.load_arrow_model_auto(paths[0], device=device)
    ms_path: str | None = None
    if preset.stage2.meta_stacker_path:
        resolved_ms = presets.resolve_checkpoint_path(
            preset.stage2.meta_stacker_path, base_dir=base_dir
        )
        if verify_sha256:
            verify_file_sha256(resolved_ms, preset.stage2.meta_stacker_sha256)
        ms_path = str(resolved_ms)
    return generator_mod.load_arrow_models_auto(
        paths,
        weights=[m.weight for m in preset.stage2.models],
        blend_mode=preset.stage2.blend_mode,
        meta_stacker_path=ms_path,
        device=device,
    )


def _explicit_cli_dests(
    parser: argparse.ArgumentParser,
    argv: list[str] | None,
) -> set[str]:
    """Return parser attribute destinations explicitly supplied in ``argv``.

    Args:
        parser: Argument parser whose actions are inspected.
        argv: CLI token list (or ``None`` when none provided).

    Returns:
        Set of ``action.dest`` names whose option flags appeared in ``argv``.
    """
    if not argv:
        return set()
    option_to_dest: dict[str, str] = {}
    for action in parser._actions:  # noqa: SLF001
        for opt in action.option_strings:
            option_to_dest[opt] = action.dest
    explicit: set[str] = set()
    for token in argv:
        if not token.startswith("-"):
            continue
        flag = token.split("=", 1)[0]
        if flag in option_to_dest:
            explicit.add(option_to_dest[flag])
    return explicit


def apply_preset_to_cli_args(
    args: argparse.Namespace,
    preset: presets.GenerationPreset,
    *,
    parser: argparse.ArgumentParser,
    argv: list[str] | None,
    base_dir: pathlib.Path | None = None,
) -> argparse.Namespace:
    """Apply ``preset`` values onto parsed CLI ``args`` without overriding explicit flags.

    Args:
        args: Parsed ``argparse.Namespace`` from ``cli.PARSER``.
        preset: Loaded ``GenerationPreset`` instance.
        parser: The parser used to parse ``args`` (not mutated).
        argv: Original CLI argument list used to detect explicit overrides.
        base_dir: Optional base directory for resolving relative checkpoint paths.

    Returns:
        The updated ``args`` namespace.
    """
    explicit = _explicit_cli_dests(parser, argv)
    defaults = preset_cli_defaults(preset, base_dir=base_dir)
    known_dests = {action.dest for action in parser._actions}  # noqa: SLF001
    for k, v in preset.stage1.extra_kwargs.items():
        if k in presets.E2E_ONLY_STAGE1_EXTRA_KEYS and k in known_dests:
            defaults[k] = v
    s1_overridden = bool(explicit & {"onset_model_path", "onset_model_paths"})
    s2_overridden = bool(explicit & {"arrow_model_path", "arrow_model_paths"})
    kp_overridden = bool(
        explicit & {"selection_kind_planner_path", "selection_kind_planner_paths"}
    )
    s1_model_keys = {
        "onset_model_path",
        "onset_model_paths",
        "onset_weights",
        "onset_hold_weights",
        "onset_jump_weights",
        "onset_intro_weights",
        "onset_combiner_path",
    }
    s2_model_keys = {
        "arrow_model_path",
        "arrow_model_paths",
        "arrow_weights",
        "arrow_blend_mode",
        "arrow_meta_stacker_path",
    }
    kp_model_keys = {
        "selection_kind_planner_path",
        "selection_kind_planner_paths",
        "selection_kind_planner_weights",
    }
    for key, val in defaults.items():
        if key in explicit:
            continue
        if s1_overridden and key in s1_model_keys:
            continue
        if s2_overridden and key in s2_model_keys:
            continue
        if kp_overridden and key in kp_model_keys:
            continue
        setattr(args, key, val)
    return args


def format_preset_summary(preset: presets.GenerationPreset) -> str:
    """Return a concise single-line summary string for ``preset``.

    Args:
        preset: Loaded ``GenerationPreset`` instance.

    Returns:
        Formatted summary string with version and Stage-1/Stage-2 counts.
    """
    s1_comb_tag = "+comb" if preset.stage1.combiner_path else ""
    ms_tag = "+meta" if preset.stage2.meta_stacker_path else ""
    ver = preset.version or "unversioned"
    return (
        f"{ver} ({len(preset.stage1.models)}m{s1_comb_tag} S1 + "
        f"{len(preset.stage2.models)}m{ms_tag} S2)"
    )


__all__ = [
    "apply_preset_to_cli_args",
    "compute_file_sha256",
    "format_preset_summary",
    "load_preset_stage1_model",
    "load_preset_stage2_model",
    "preset_checkpoints_available",
    "preset_cli_defaults",
    "preset_generate_kwargs",
    "verify_file_sha256",
    "verify_preset_hashes",
]
