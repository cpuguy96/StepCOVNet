"""Audit Stage-1 / Stage-2 / Stage-2A training configs against Frozen Champion."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DEFAULT_CHAMPION = _REPO_ROOT / "configs/generation/champion.json"

_IGNORE_DIFF_KEYS = frozenset(
    {
        "extra_sources",
        "exclude_normalized_ids",
        "model_name",
        "model_output_dir",
        "seed",
        "kd_teacher_logits_path",
        "kd_teacher_probs_path",
    }
)

_STAGE2A_IGNORE_DIFF_KEYS = frozenset(
    {
        "device",
        "model_output_dir",
        "output_dir",
        "pool_dir",
        "seed",
    }
)

# Defaults mirror src/stepcovnet/stage2/kind_planner/train_cli.py
_STAGE2A_JUMP_WEIGHT_DEFAULTS: tuple[tuple[str, float], ...] = (
    ("jump_weight", 0.2),
    ("stream_entry_jump_weight", 0.0),
    ("downbeat_jump_weight", 0.0),
)
_FLOAT_BOUNDARY_EPS = 1e-9


def _load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _detect_stage(cfg: dict[str, Any]) -> str | None:
    model = cfg.get("model")
    if isinstance(model, dict):
        if "model_arch" in model:
            return "stage1"
        if "model_type" in model:
            return "stage2"
        return None
    if isinstance(cfg.get("base_config"), str) and cfg["base_config"].strip():
        return "stage2a"
    return None


def _parse_stage2a_weight(
    cfg: dict[str, Any],
    key: str,
    default: float,
) -> tuple[float | None, str | None]:
    if key not in cfg:
        return default, None
    raw = cfg[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"non-numeric {key}={raw!r}"
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        return None, f"invalid {key}={raw!r} (must be finite and >= 0)"
    return val, None


def _find_champion_ref(
    cfg: dict[str, Any],
    stage: str,
    *,
    champion_path: pathlib.Path = _DEFAULT_CHAMPION,
    configs_root: pathlib.Path | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Find the closest matching-architecture config referenced by ``champion.json``."""
    if not champion_path.is_file():
        return None
    champ = _load_json(champion_path)
    search_root = configs_root or (champion_path.parents[2] / "configs")
    if stage == "stage2a":
        s2_sec = champ.get("stage2")
        dec_sec = s2_sec.get("decoding") if isinstance(s2_sec, dict) else None
        raw_kp_candidates: list[str] = []
        if isinstance(dec_sec, dict):
            raw_kp_paths = dec_sec.get("selection_kind_planner_paths")
            if isinstance(raw_kp_paths, list):
                raw_kp_candidates.extend(str(p or "").strip() for p in raw_kp_paths)
            raw_kp_single = str(
                dec_sec.get("selection_kind_planner_path", "") or ""
            ).strip()
            if raw_kp_single:
                raw_kp_candidates.append(raw_kp_single)
        for raw_kp in raw_kp_candidates:
            run_name = pathlib.Path(raw_kp).parent.name if raw_kp else ""
            if not run_name:
                continue
            found = sorted(search_root.rglob(f"{run_name}.json"))
            if found:
                return run_name, _load_json(found[0])
        return None
    models = champ.get(stage, {}).get("models", [])
    arch_key = "model_arch" if stage == "stage1" else "model_type"
    target_arch = str(cfg.get("model", {}).get(arch_key, ""))
    target_kd = (
        float(cfg.get("run", {}).get("kd_loss_weight", 0.0) or 0.0) > 0.0
        if stage == "stage1"
        else float(cfg.get("run", {}).get("kd_kl_weight", 0.0) or 0.0) > 0.0
    )
    target_holdact = bool(cfg.get("model", {}).get("hold_active_head", False))

    matches: list[tuple[int, str, dict[str, Any]]] = []
    for item in models:
        run_name = pathlib.Path(str(item.get("path", ""))).parent.name
        if not run_name:
            continue
        found = sorted(search_root.rglob(f"{run_name}.json"))
        if not found:
            continue
        ref_cfg = _load_json(found[0])
        if str(ref_cfg.get("model", {}).get(arch_key, "")) != target_arch:
            continue
        ref_kd = (
            float(ref_cfg.get("run", {}).get("kd_loss_weight", 0.0) or 0.0) > 0.0
            if stage == "stage1"
            else float(ref_cfg.get("run", {}).get("kd_kl_weight", 0.0) or 0.0) > 0.0
        )
        ref_holdact = bool(ref_cfg.get("model", {}).get("hold_active_head", False))
        score = 0
        if ref_kd == target_kd:
            score += 2
        if stage == "stage1" and ref_holdact == target_holdact:
            score += 2
        matches.append((score, run_name, ref_cfg))
    if not matches:
        return None
    matches.sort(key=lambda t: (-t[0], t[1]))
    return matches[0][1], matches[0][2]


def diff_config_vs_ref(
    cfg: dict[str, Any],
    ref_cfg: dict[str, Any],
    *,
    stage: str | None = None,
) -> list[str]:
    """Return human-readable key diffs across Stage-1/2 sections or Stage-2A keys."""
    lines: list[str] = []
    eff_stage = stage or _detect_stage(cfg)
    if eff_stage == "stage2a":
        for key in sorted(set(ref_cfg) | set(cfg)):
            if key in _STAGE2A_IGNORE_DIFF_KEYS:
                continue
            ref_v = ref_cfg.get(key)
            cand_v = cfg.get(key)
            if type(ref_v) is not type(cand_v) or ref_v != cand_v:
                lines.append(
                    f"  [stage2a] {key:36s}: champion={ref_v!r} -> candidate={cand_v!r}"
                )
        return lines
    for sec in ("dataset", "model", "run"):
        d_ref = ref_cfg.get(sec, {}) or {}
        d_new = cfg.get(sec, {}) or {}
        for key in sorted(set(d_ref) | set(d_new)):
            if key in _IGNORE_DIFF_KEYS:
                continue
            if d_ref.get(key) != d_new.get(key):
                lines.append(
                    f"  [{sec:7s}] {key:36s}: champion={d_ref.get(key)!r} -> candidate={d_new.get(key)!r}"
                )
    return lines


def audit_config_dict(
    cfg: dict[str, Any],
    *,
    config_name: str,
    champion_path: pathlib.Path = _DEFAULT_CHAMPION,
    configs_root: pathlib.Path | None = None,
) -> tuple[list[str], list[str], str | None]:
    """Audit a training config dict against Champion invariants.

    Returns:
        Tuple ``(errors, diff_lines, ref_name)``. Non-empty ``errors`` blocks
        Colab VM provisioning unless explicitly overridden.
    """
    stage = _detect_stage(cfg)
    if stage is None:
        return [], [], None

    ref = _find_champion_ref(
        cfg, stage, champion_path=champion_path, configs_root=configs_root
    )
    ref_name = ref[0] if ref is not None else None
    ref_cfg = ref[1] if ref is not None else None
    diff_lines = (
        diff_config_vs_ref(cfg, ref_cfg, stage=stage) if ref_cfg is not None else []
    )

    errors: list[str] = []
    ds = cfg.get("dataset", {}) or {}
    md = cfg.get("model", {}) or {}
    rn = cfg.get("run", {}) or {}
    name_l = config_name.lower()

    if stage == "stage1":
        jit = int(md.get("beat_grid_jitter_max_frames", 0) or 0)
        if jit > 0:
            errors.append(
                f"FALSIFIED_KNOB: beat_grid_jitter_max_frames={jit} > 0 "
                "(EXP-20261214-01 proved jit=2 regresses Blind OOD Cute -3.9 / Sweet3 -29.3 bps; "
                "all 8/8 Champion S1 models use 0)."
            )
        arch = str(md.get("model_arch", ""))
        sc_prob = float(md.get("self_cond_prob", 0.0) or 0.0)
        ref_sc = (
            float(ref_cfg.get("model", {}).get("self_cond_prob", 0.0) or 0.0)
            if ref_cfg is not None
            else (0.5 if arch in ("unet_deltanet", "stage1_axial_2d") else 0.0)
        )
        if ref_sc > 0.0 and sc_prob <= 0.0:
            errors.append(
                f"SELF_COND_DROPPED: {arch} has self_cond_prob={sc_prob} "
                f"(Champion {ref_name or arch} uses {ref_sc})."
            )
        hold_act = bool(md.get("hold_active_head", False))
        hold_act_w = float(rn.get("hold_active_loss_weight", 0.0) or 0.0)
        hold_end_pw = float(rn.get("hold_end_slot_pos_weight", 2.5) or 2.5)
        is_holdact_named = "holdact" in name_l or "_ha_" in name_l
        if hold_act and not is_holdact_named:
            errors.append(
                "HOLDACT_ON_ONSET_SPECIALIST: hold_active_head=true on non-holdact config "
                f"'{config_name}' (NOTE-20261214-01 / EXP-20261214-01: keep hold_active_head=false "
                "on onset specialists and reserve hold_active_head=true for dedicated *_holdact_* models)."
            )
        if hold_act and (hold_act_w <= 0.0 or hold_end_pw < 3.0):
            errors.append(
                f"HOLDACT_MISCONFIGURED: hold_active_head=true requires "
                f"hold_active_loss_weight>0 (got {hold_act_w}) and "
                f"hold_end_slot_pos_weight>=3.0 (got {hold_end_pw})."
            )
    elif stage == "stage2a":
        for key, default_w in _STAGE2A_JUMP_WEIGHT_DEFAULTS:
            cand_w, cand_err = _parse_stage2a_weight(cfg, key, default_w)
            if cand_err is not None:
                errors.append(f"STAGE2A_INVALID_WEIGHT: {cand_err}.")
                continue
            assert cand_w is not None
            if ref_cfg is not None:
                ref_w, _ = _parse_stage2a_weight(ref_cfg, key, default_w)
                if (
                    ref_w is not None
                    and ref_w > 0.0
                    and cand_w + _FLOAT_BOUNDARY_EPS < 0.80 * ref_w
                ):
                    errors.append(
                        f"STAGE2A_JUMP_WEIGHT_REGRESSION: {key}={cand_w} is >20% below "
                        f"Champion {ref_name} ({ref_w}); EXP-20261229-01 proved cutting "
                        "jump weights regresses id_mg Jump F1 and note-kind accuracy."
                    )
    else:
        kd_w = float(rn.get("kd_kl_weight", 0.0) or 0.0)
        oct_p = float(ds.get("tempo_octave_aug_prob", 0.0) or 0.0)
        if kd_w > 0.0 and oct_p > 0.0:
            errors.append(
                f"STAGE2_KD_OCTAVE_MISMATCH: kd_kl_weight={kd_w} > 0 with "
                f"tempo_octave_aug_prob={oct_p} > 0 (offline teacher logits are 1.0x; "
                "set tempo_octave_aug_prob=0.0 on KD configs)."
            )
        model_type = str(md.get("model_type", "")).lower()
        ss_prob = float(rn.get("train_ss_prob", 0.0) or 0.0)
        if "itgpt" in model_type and ss_prob > 0.12:
            errors.append(
                f"STAGE2_FALSIFIED_ITGPT_SS: train_ss_prob={ss_prob} > 0.12 on "
                f"{model_type} (EXP-20261208-01 proved 0.18 trails 0.12 by "
                "107 bps val NLL; keep train_ss_prob <= 0.12 on itgpt)."
            )
        if ref_cfg is not None:
            ref_steps = int(ref_cfg.get("run", {}).get("steps_per_epoch", 0) or 0)
            cand_steps = int(rn.get("steps_per_epoch", 0) or 0)
            if ref_steps > 0 and cand_steps > 0 and cand_steps < int(0.75 * ref_steps):
                errors.append(
                    f"STAGE2_UNDER_STEPPED: steps_per_epoch={cand_steps} is >25% below "
                    f"Champion {ref_name} ({ref_steps} steps/ep), shrinking optimizer updates before warmup/EMA."
                )

    return errors, diff_lines, ref_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", help="Path to Stage-1, Stage-2, or Stage-2A config JSON."
    )
    parser.add_argument(
        "--champion",
        default=str(_DEFAULT_CHAMPION),
        help="Path to champion.json (default: configs/generation/champion.json).",
    )
    parser.add_argument(
        "--allow-config-drift",
        default="",
        help="Explicit justification string to downgrade drift errors to warnings.",
    )
    args = parser.parse_args(argv)

    cfg_path = pathlib.Path(args.config)
    if not cfg_path.is_file():
        print(f"[config-audit] ERROR: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = _load_json(cfg_path)
    errors, diff_lines, ref_name = audit_config_dict(
        cfg,
        config_name=cfg_path.stem,
        champion_path=pathlib.Path(args.champion),
    )
    stage = _detect_stage(cfg)
    if stage is None:
        print(f"[config-audit] Non-training config ({cfg_path.name}); skipped.")
        return 0

    print(
        f"[config-audit] {cfg_path.name} ({stage}) vs Champion {ref_name or 'N/A'} "
        f"({len(diff_lines)} diff keys):"
    )
    for line in diff_lines:
        print(line)
    if errors:
        if args.allow_config_drift.strip():
            print(
                f"[config-audit] WARNING: {len(errors)} drift error(s) overridden "
                f"(--allow-config-drift={args.allow_config_drift!r}):",
                file=sys.stderr,
            )
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 0
        print(
            f"[config-audit] FAIL: {len(errors)} blocking drift/falsified-knob error(s):",
            file=sys.stderr,
        )
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[config-audit] PASS: {cfg_path.name} cleared all Champion drift checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
