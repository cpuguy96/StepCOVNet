"""Zero-GPU cached logit sandbox facade and schema-v1 report builder."""

from __future__ import annotations

import collections.abc
import json
import pathlib
from typing import Any

import numpy as np

from tools.research import logit_sandbox_io, logit_sandbox_opt

DEFAULT_OOD_TOKENS = logit_sandbox_io.DEFAULT_OOD_TOKENS
OodFirewallError = logit_sandbox_io.OodFirewallError
SCHEMA_VERSION = logit_sandbox_io.SCHEMA_VERSION
Stage1Cache = logit_sandbox_io.Stage1Cache
Stage2Cache = logit_sandbox_io.Stage2Cache
assert_not_ood_path = logit_sandbox_io.assert_not_ood_path
load_stage1_member_caches = logit_sandbox_io.load_stage1_member_caches
load_stage2_bundle_npz = logit_sandbox_io.load_stage2_bundle_npz
load_stage2_cache_dir = logit_sandbox_io.load_stage2_cache_dir
load_stage2_manifest_charts = logit_sandbox_io.load_stage2_manifest_charts
to_canonical_log_probs = logit_sandbox_io.to_canonical_log_probs
evaluate_stage2_predictions = logit_sandbox_opt.evaluate_stage2_predictions
fit_simplex_weights_bce = logit_sandbox_opt.fit_simplex_weights_bce
fit_simplex_weights_nll = logit_sandbox_opt.fit_simplex_weights_nll
make_song_cv_folds = logit_sandbox_opt.make_song_cv_folds
optimize_stage1_blend_cv = logit_sandbox_opt.optimize_stage1_blend_cv
optimize_stage2_blend_cv = logit_sandbox_opt.optimize_stage2_blend_cv
prune_ensemble_pareto = logit_sandbox_opt.prune_ensemble_pareto
sweep_low_density_calibration_cv = logit_sandbox_opt.sweep_low_density_calibration_cv


def inspect_stage1_dir(
    cache_dir: str | pathlib.Path, *, allow_outer_promotion_gate: bool = False
) -> dict[str, Any]:
    """Summarize a Stage-1 cache directory (e.g. ``experiments/e2e/_s1_cache``).

    Args:
        cache_dir: Stage-1 cache directory path.
        allow_outer_promotion_gate: Bypass OOD firewall only for outer gating.

    Returns:
        Summary dictionary with existence flag, subdir counts, and NPZ status.
    """
    cdir = pathlib.Path(cache_dir)
    assert_not_ood_path(
        cdir,
        allow_outer_promotion_gate=allow_outer_promotion_gate,
        context="stage1_cache_dir",
    )
    if not cdir.is_dir():
        return {"path": str(cdir), "exists": False}
    subdirs = {
        s.name: sum(1 for _ in s.iterdir())
        for s in sorted(cdir.iterdir())
        if s.is_dir()
    }
    n_npz = sum(1 for _ in cdir.glob("*.npz"))
    return {
        "path": str(cdir),
        "exists": True,
        "subdirs": subdirs,
        "member_npz_count": n_npz,
        "has_per_model_logits": n_npz > 0,
    }


def load_champion_stage2_weights(
    champion_path: str | pathlib.Path, model_names: collections.abc.Sequence[str]
) -> tuple[np.ndarray, dict[str, float]]:
    """Map champion Stage-2 weights from ``champion.json`` onto ``model_names``.

    Args:
        champion_path: Path to ``configs/generation/champion.json``.
        model_names: Cached Stage-2 model display names.

    Returns:
        Tuple of normalized weight vector and matched ``{name: weight}`` map.

    Raises:
        ValueError: If duplicate champion model folder names exist.
    """
    data = json.loads(pathlib.Path(champion_path).read_text(encoding="utf-8"))
    cmap: dict[str, float] = {}
    for entry in data.get("stage2", {}).get("models", []):
        folder = pathlib.Path(entry["path"]).parent.name
        if folder in cmap:
            raise ValueError(f"Duplicate champion stage2 model folder: {folder!r}")
        cmap[folder] = float(entry["weight"])
    ordered_folders = sorted(cmap.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    raw = np.zeros(len(model_names), dtype=np.float64)
    matched: dict[str, float] = {}
    for i, name in enumerate(model_names):
        for folder, weight in ordered_folders:
            if name == folder or name.startswith(f"{folder}_"):
                raw[i], matched[name] = weight, weight
                break
    return logit_sandbox_opt.normalize_simplex(raw), matched


def build_sandbox_report(
    cache: Stage2Cache,
    *,
    n_folds: int = 5,
    method: str = "slsqp",
    champion_path: str | pathlib.Path | None = None,
    stage1_cache: Stage1Cache | None = None,
    stage1_dir_summary: dict[str, Any] | None = None,
    allow_outer_promotion_gate: bool = False,
) -> dict[str, Any]:
    """Assemble schema-versioned Stage-2 (+ optional Stage-1) sandbox report.

    Args:
        cache: Stage-2 cache instance.
        n_folds: Number of Song-CV folds.
        method: Simplex optimizer name.
        champion_path: Optional ``champion.json`` path for parity comparison.
        stage1_cache: Optional Stage-1 member cache for onset/hold blending.
        stage1_dir_summary: Optional summary of blended Stage-1 cache directory.
        allow_outer_promotion_gate: Recorded firewall flag in report metadata.

    Returns:
        Schema-version-1 JSON-serializable report dictionary.
    """
    singles = sorted(
        [
            {
                "model_name": n,
                **evaluate_stage2_predictions(cache, np.ones(1), subset=[i]),
            }
            for i, n in enumerate(cache.model_names)
        ],
        key=lambda r: r["nll"],
    )
    full_cv = optimize_stage2_blend_cv(cache, n_folds=n_folds, method=method)
    mean_w = np.array([full_cv["mean_oof_weights"][n] for n in cache.model_names])
    parity = None
    if champion_path is not None and pathlib.Path(champion_path).is_file():
        champ_cfg = json.loads(pathlib.Path(champion_path).read_text(encoding="utf-8"))
        champ_total = len(champ_cfg.get("stage2", {}).get("models", []))
        cw, matched = load_champion_stage2_weights(champion_path, cache.model_names)
        if matched:
            cm = evaluate_stage2_predictions(cache, cw)
            parity = {
                "champion_path": str(champion_path),
                "matched_models": len(matched),
                "champion_model_count": champ_total,
                "partial_match": len(matched) < champ_total,
                "matched_weights": matched,
                "champion_metrics": cm,
                "delta_nll_optimized_vs_champion": float(
                    full_cv["oof_nll"] - cm["nll"]
                ),
            }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "outer_promotion_gate": bool(allow_outer_promotion_gate),
        "dataset": {
            "n_models": cache.n_models,
            "n_charts": cache.n_charts,
            "n_songs": cache.n_songs,
            "n_steps": cache.n_steps,
            "n_classes": cache.n_classes,
            "n_folds": full_cv["n_folds"],
        },
        "single_models": singles,
        "champion_parity": parity,
        "full_blend_cv": full_cv,
        "pruning_pareto": prune_ensemble_pareto(cache, n_folds=n_folds, method=method),
        "low_eff_td_calibration": sweep_low_density_calibration_cv(
            cache, mean_w, n_folds=n_folds
        ),
    }
    if stage1_cache is not None:
        report["stage1_blend_cv"] = optimize_stage1_blend_cv(
            stage1_cache, n_folds=n_folds, method=method
        )
    if stage1_dir_summary is not None:
        report["stage1_dir_summary"] = stage1_dir_summary
    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown summary of a schema-v1 logit sandbox report.

    Args:
        report: Report dictionary produced by ``build_sandbox_report``.

    Returns:
        Formatted Markdown report text.
    """
    ds, full, pr = report["dataset"], report["full_blend_cv"], report["pruning_pareto"]
    lines = [
        "# Logit Sandbox Report",
        "",
        f"- **schema_version:** {report['schema_version']} | "
        f"**outer_promotion_gate:** {report['outer_promotion_gate']}",
        f"- **Dataset:** {ds['n_models']} models | {ds['n_charts']} charts | "
        f"{ds['n_songs']} songs | {ds['n_steps']} steps | {ds['n_folds']}-fold Song-CV",
        f"- **Full Blend OOF NLL:** {full['oof_nll']:.6f} "
        f"(Top-1: {full['metrics_at_mean_weights']['top1']:.5f})",
        "",
    ]
    if (parity := report.get("champion_parity")) is not None:
        cm = parity["champion_metrics"]
        lines += [
            "## Champion Weight Parity",
            f"- Matched: {parity['matched_models']} | NLL: {cm['nll']:.6f} | "
            f"Top-1: {cm['top1']:.5f} | Jump NLL: {cm['jump_nll']:.5f} | "
            f"HoldS NLL: {cm['hold_start_nll']:.5f} | "
            f"Δ(opt-champ): {parity['delta_nll_optimized_vs_champion']:+.6f}",
            "",
        ]
    lines += [
        "## Ensemble Slot Pruning Pareto Front",
        f"Recommended `k={pr['recommended_k']}` (≤ +{pr['tolerance_nll']:.4f} NLL "
        f"vs best `{pr['best_oof_nll']:.6f}`).",
        "",
        "| k | Speedup | OOF NLL | Δ vs Best | Top-1@MeanW | Jump NLL | HoldS NLL | Pareto |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in pr["frontier"]:
        mk = "yes" if r["is_pareto_optimal"] else ""
        lines.append(
            f"| {r['k']} | {r['speedup_vs_full']:.2f}x | {r['oof_nll']:.6f} | "
            f"{r['delta_vs_best_nll']:+.6f} | {r['top1_at_mean_weights']:.5f} | "
            f"{r['jump_nll']:.5f} | {r['hold_start_nll']:.5f} | {mk} |"
        )
    cal = report["low_eff_td_calibration"]
    lines += ["", f"## Low-`eff_td < {cal['max_eff_td']:.2f}` Calibration"]
    if cal["status"] == "ok":
        lines.append(
            f"- Steps={cal['n_steps']} ({cal['n_songs']} songs) | T=1.0 "
            f"NLL={cal['baseline_temp1_nll']:.5f} (ECE={cal['baseline_temp1_ece']:.5f}) "
            f"-> T={cal['selected_temperature']:.2f} NLL={cal['selected_temp_nll']:.5f} "
            f"(ECE={cal['selected_temp_ece']:.5f}, Δ={cal['delta_nll_vs_temp1']:+.5f})"
        )
        lines.append(
            f"- Best hold-start threshold: {cal['best_hold_start_threshold']:.2f} "
            f"(F1={cal['best_hold_start_f1']:.4f})"
        )
    else:
        lines.append(f"- Status: {cal['status']}")
    return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_OOD_TOKENS",
    "OodFirewallError",
    "SCHEMA_VERSION",
    "Stage1Cache",
    "Stage2Cache",
    "assert_not_ood_path",
    "build_sandbox_report",
    "evaluate_stage2_predictions",
    "fit_simplex_weights_bce",
    "fit_simplex_weights_nll",
    "inspect_stage1_dir",
    "load_champion_stage2_weights",
    "load_stage1_member_caches",
    "load_stage2_bundle_npz",
    "load_stage2_cache_dir",
    "load_stage2_manifest_charts",
    "make_song_cv_folds",
    "optimize_stage1_blend_cv",
    "optimize_stage2_blend_cv",
    "prune_ensemble_pareto",
    "render_markdown_report",
    "sweep_low_density_calibration_cv",
    "to_canonical_log_probs",
]
