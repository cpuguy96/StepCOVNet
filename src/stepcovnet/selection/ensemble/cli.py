"""Argument parser and CLI entry point for selection ensemble evaluation."""

from __future__ import annotations

import argparse
import json
import pathlib

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]

from stepcovnet.selection.ensemble import common, runner
from stepcovnet.selection.evaluation import roll_predict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a weighted ensemble of Stage-2 selection checkpoints on "
            "teacher-forced accuracy, constrained free-run validity, and playability."
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Two or more Stage-2 selection .pt checkpoints.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional positive ensemble weights matching --checkpoints.",
    )
    parser.add_argument(
        "--blend_mode",
        default="probs",
        choices=common.VALID_BLEND_MODES,
        help="Combine per-model probabilities ('probs') or raw logits ('logits').",
    )
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help=(
            "Maximum chart/view sequences batched per forward pass for DDC and "
            "ITGPT teacher-forced / logit-caching inference (1 disables batching)."
        ),
    )
    parser.add_argument(
        "--ddcl_batch_size",
        type=int,
        default=512,
        help="Step-row batch size for flattened DDCL inference (default 512).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_charts",
        type=int,
        default=None,
        help="Optional cap on evaluated charts for quick smoke checks.",
    )
    parser.add_argument(
        "--skip_freerun",
        action="store_true",
        default=False,
        help="Skip constrained free-run and playability evaluation.",
    )
    parser.add_argument(
        "--freerun_greedy",
        action="store_true",
        default=False,
        help="Use greedy argmax in constrained free-run instead of nucleus p=0.9.",
    )
    parser.add_argument(
        "--freerun_rep_penalty",
        type=float,
        default=1.07,
        help="ITGPT n-gram repetition penalty base for free-run (1.0 disables).",
    )
    parser.add_argument(
        "--k4_tta",
        action="store_true",
        default=False,
        help="Also evaluate 4-way Klein-4 equivariant TTA averaging across ensemble members.",
    )
    parser.add_argument(
        "--k4_tta_keep_step0",
        action="store_true",
        default=False,
        help="Preserve canonical m=0 identity logits at step t=0 when --k4_tta is set.",
    )
    parser.add_argument(
        "--k4_tta_only",
        action="store_true",
        default=False,
        help=(
            "When --k4_tta is set, skip single-view eval and single-view "
            "OOF meta-router solves."
        ),
    )
    parser.add_argument(
        "--logits_cache_dir",
        default="",
        help=(
            "Optional directory for caching per-model chart logits (.npz) across "
            "runs (keyed by ckpt path/mtime/size, split, charts, and TTA settings)."
        ),
    )
    parser.add_argument(
        "--cache_logits_only",
        action="store_true",
        default=False,
        help=(
            "Requires --logits_cache_dir: populate missing per-model .npz logit "
            "caches across --checkpoints one-by-one and exit without running OOF "
            "meta-router or ensemble blending."
        ),
    )
    parser.add_argument(
        "--oof_meta_router",
        action="store_true",
        default=False,
        help=(
            "Also evaluate a song-grouped OOF linear soft meta-router over "
            "per-step rhythm/uncertainty features (requires >= 2 unique songs)."
        ),
    )
    parser.add_argument(
        "--meta_router_folds",
        type=int,
        default=5,
        help="Number of song-grouped cross-validation folds for --oof_meta_router.",
    )
    parser.add_argument(
        "--meta_router_l2",
        type=float,
        default=0.01,
        help="L2 weight penalty on linear meta-router weights.",
    )
    parser.add_argument(
        "--meta_router_rich_features",
        action="store_true",
        default=False,
        help=(
            "Use causal Klein-4 invariant rich features (agreement, pairwise "
            "cos/KL, note-kind marginals, accent, motif v2/v3, sustain-to-next, "
            "foot stance, step progress) in --oof_meta_router."
        ),
    )
    parser.add_argument(
        "--meta_router_temp_scale",
        action="store_true",
        default=False,
        help=(
            "Fit per-model scalar temperatures 1/T_m strictly inside each train "
            "fold before blending in --oof_meta_router."
        ),
    )
    parser.add_argument(
        "--meta_router_hybrid",
        action="store_true",
        default=False,
        help=(
            "Blend uncalibrated prob + calibrated logp scalar meta-routers via "
            "inner song-grouped CV (alpha_logp, T_ens) inside each outer fold."
        ),
    )
    parser.add_argument(
        "--meta_router_mlp",
        action="store_true",
        default=False,
        help=(
            "Extend the linear meta-router head with a regularized zero-init "
            "residual 2-layer GELU+Dropout MLP and inner song-grouped CV scaling."
        ),
    )
    parser.add_argument(
        "--meta_router_mlp_hidden",
        type=int,
        default=32,
        help="Hidden width of the residual MLP meta-router branch.",
    )
    parser.add_argument(
        "--meta_router_mlp_dropout",
        type=float,
        default=0.25,
        help="Dropout probability inside the residual MLP meta-router branch.",
    )
    parser.add_argument(
        "--meta_router_note_kind",
        action="store_true",
        default=False,
        help=(
            "Fit a 5-way Note-Kind-Factored gate (single_tap, jump_or_hand, "
            "hold_start, hold_end, empty) in --oof_meta_router."
        ),
    )
    parser.add_argument(
        "--meta_router_cal_prob",
        action="store_true",
        default=False,
        help=(
            "Fit strictly fold-isolated per-model temperatures T_m^* before "
            "arithmetic probability routing in --oof_meta_router / "
            "--meta_router_hybrid."
        ),
    )
    parser.add_argument(
        "--meta_router_prob_temp_alpha",
        type=float,
        default=0.0,
        help=(
            "Fractional damping alpha in [0, 1] on per-model temperatures before "
            "arithmetic prob routing: T_eff = 1 + alpha * (T_m^* - 1). "
            "Default 0.0 leaves probs uncalibrated unless --meta_router_cal_prob "
            "is set (which defaults alpha=1.0)."
        ),
    )
    parser.add_argument(
        "--meta_router_slsqp_prior",
        action="store_true",
        default=False,
        help=(
            "Initialize each OOF meta-router fold bias from a fold-local simplex "
            "SLSQP NLL fit over tr_idx instead of uniform 1/M weights."
        ),
    )
    parser.add_argument(
        "--meta_router_bias_l2",
        type=float,
        default=0.0,
        help=(
            "L2 penalty anchoring OOF meta-router gate bias b toward prior_bias "
            "(default: 0.0)."
        ),
    )
    parser.add_argument(
        "--meta_router_hierarchical_families",
        action="store_true",
        default=False,
        help=(
            "Route OOF meta-router over fold-local SLSQP-collapsed model family "
            "mixtures instead of all M raw models (avoids O(M^2) rich features)."
        ),
    )
    parser.add_argument(
        "--meta_router_hier_blend",
        type=float,
        default=1.0,
        help=(
            "Mixture weight in [0, 1] on the hierarchical family router when "
            "--meta_router_hierarchical_families is enabled (1.0 = pure family router)."
        ),
    )
    parser.add_argument(
        "--apply_valid_action_mask",
        action="store_true",
        default=False,
        help=(
            "Mask StepMania hold-illegal arrow classes to zero mass via causal "
            "hold_state.valid_action_mask on ensemble outputs."
        ),
    )
    parser.add_argument(
        "--knn_cache_lam",
        type=float,
        default=0.0,
        help=(
            "Causal within-song continuous kNN-LM interpolation weight in [0, 1] "
            "over earlier steps j < t (0.0 disables)."
        ),
    )
    parser.add_argument(
        "--knn_k",
        type=int,
        default=16,
        help="Number of top causal neighbors retrieved when --knn_cache_lam > 0.",
    )
    parser.add_argument(
        "--knn_temp",
        type=float,
        default=0.05,
        help="Cosine similarity softmax temperature for causal kNN retrieval.",
    )
    parser.add_argument(
        "--oof_temperature",
        action="store_true",
        default=False,
        help=(
            "Apply song-grouped OOF scalar logit temperature scaling (fitted "
            "strictly on OOF training folds) to ensemble predictions."
        ),
    )
    parser.add_argument(
        "--oof_causal_song_cal",
        action="store_true",
        default=False,
        help=(
            "Also report strictly causal online 2nd-order Newton per-song "
            "calibration (over 0..t-1 steps only; teacher-forced/OOF eval only, "
            "never free-run) alongside the base OOF report."
        ),
    )
    parser.add_argument(
        "--top16_cand_stacker",
        default="none",
        choices=("none", "lin", "mlp", "blend", "hgb", "blend_hgb"),
        help=(
            "Optional Stage-2 OOF Top-16 candidate-space residual stacker "
            "('none', 'lin', 'mlp', 'blend' = 0.35*lin + 0.65*3-seed mlp, "
            "'hgb' = 2nd-order Softmax Newton HistGradientBoostingRegressor, "
            "or 'blend_hgb' = 0.80*blend + 0.20*hgb) "
            "trained strictly within song folds."
        ),
    )
    parser.add_argument(
        "--top16_cand_v3",
        action="store_true",
        default=False,
        help=(
            "Extend --top16_cand_stacker with causal CandV3 features "
            "(note_kind x family logp stats, causal chart-so-far hold/jump rates, "
            "and K4-orbit sibling logp margins)."
        ),
    )
    parser.add_argument(
        "--top16_cand_mlp_hidden",
        type=int,
        default=32,
        help=(
            "Hidden width for the MLP branch of --top16_cand_stacker "
            "(default: 32; 48 or 64 recommended with --top16_cand_mlp_cosine)."
        ),
    )
    parser.add_argument(
        "--cand_weighted_family_feats",
        "--top16_cand_weighted_family_feats",
        dest="cand_weighted_family_feats",
        action="store_true",
        default=False,
        help=(
            "When --top16_cand_v3 is enabled, compute per-family candidate logp "
            "summaries inside each outer fold using fold-local SLSQP weights "
            "fitted strictly on training-fold ground truth."
        ),
    )
    parser.add_argument(
        "--top16_cand_mlp_epochs",
        type=int,
        default=12,
        help=(
            "Training epochs per fold/seed for --top16_cand_stacker neural branches "
            "(default: 12; 16 recommended with --top16_cand_mlp_cosine)."
        ),
    )
    parser.add_argument(
        "--top16_cand_mlp_cosine",
        action="store_true",
        default=False,
        help=(
            "Enable CosineAnnealingLR (eta_min=3e-4) and weight_decay=0.02 in "
            "--top16_cand_stacker neural branches."
        ),
    )
    parser.add_argument(
        "--top16_cand_hgb_mode",
        default="newton_raw",
        choices=("newton_raw", "sqrth_cal", "grad_cal", "dual_cal"),
        help=(
            "HGB stacker mode for --top16_cand_stacker='hgb'/'blend_hgb': "
            "'newton_raw' (legacy weighted 2nd-order Newton), 'sqrth_cal' (fast "
            "unweighted sqrt-Hessian target + 2-fold inner (alpha, beta) cal), "
            "'grad_cal' (fast unweighted gradient target + inner cal), or "
            "'dual_cal' (0.43*sqrth_cal + 0.57*grad_cal log-prob pool)."
        ),
    )
    parser.add_argument(
        "--top16_cand_hgb_weight",
        type=float,
        default=0.20,
        help=(
            "HGB mixture weight in [0, 1] when --top16_cand_stacker='blend_hgb' "
            "(default: 0.20)."
        ),
    )
    parser.add_argument(
        "--top16_cand_hgb_geo",
        action="store_true",
        default=False,
        help=(
            "Use geometric log-prob pooling instead of arithmetic prob pooling "
            "when mixing blend and HGB in --top16_cand_stacker='blend_hgb'."
        ),
    )
    parser.add_argument(
        "--top16_cand_regime_feats",
        action="store_true",
        default=False,
        help=(
            "Append 3 causal step-regime scalars (chart_progress, normalized "
            "base_entropy, and top1_top2_margin) to --top16_cand_stacker features."
        ),
    )
    parser.add_argument(
        "--top16_cand_slsqp_heads",
        action="store_true",
        default=False,
        help=(
            "Blend multi-head --top16_cand_stacker OOF predictions (lin, mlp, "
            "and HGB sub-heads) using strictly fold-local outer training-fold "
            "SLSQP weights instead of fixed mixture constants."
        ),
    )
    parser.add_argument(
        "--top16_cand_seq_neural",
        action="store_true",
        default=False,
        help=(
            "Fit a strictly causal 2-layer chart-sequence GRU Top-16 residual "
            "meta-stacker inside song-grouped OOF folds and blend it fold-locally "
            "with Stage-1 (and active cand stacker) predictions via SLSQP."
        ),
    )
    parser.add_argument(
        "--top16_cand_seq_epochs",
        type=int,
        default=30,
        help="Training epochs per fold for --top16_cand_seq_neural.",
    )
    parser.add_argument(
        "--top16_cand_seq_dim",
        type=int,
        default=64,
        help="Hidden sequence dimension for --top16_cand_seq_neural.",
    )
    parser.add_argument(
        "--top16_cand_seq_device",
        default="auto",
        help="Device ('auto', 'cpu', or 'cuda') for --top16_cand_seq_neural.",
    )
    parser.add_argument(
        "--roll_head_only",
        action="store_true",
        default=False,
        help=(
            "Evaluate and calibrate the weighted roll-head ensemble across "
            "roll-capable --checkpoints and exit."
        ),
    )
    parser.add_argument(
        "--output_json",
        default="",
        help="Optional path to write the ensemble report JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage-2 selection ensemble evaluation.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    if args.roll_head_only:
        roll_predict.run_roll_head_ensemble_cli(
            args.checkpoints,
            weights=args.weights,
            split=args.split,
            device=args.device,
            max_charts=args.max_charts,
            output_json=args.output_json,
        )
        return 0
    report = runner.evaluate_selection_ensemble(
        args.checkpoints,
        weights=args.weights,
        blend_mode=args.blend_mode,
        split=args.split,
        device=args.device,
        seed=args.seed,
        max_charts=args.max_charts,
        include_freerun=not args.skip_freerun,
        freerun_greedy=args.freerun_greedy,
        freerun_rep_penalty=args.freerun_rep_penalty,
        k4_tta=bool(args.k4_tta),
        k4_tta_keep_step0=bool(args.k4_tta_keep_step0),
        k4_tta_only=bool(args.k4_tta_only),
        logits_cache_dir=args.logits_cache_dir,
        cache_logits_only=bool(args.cache_logits_only),
        oof_meta_router=bool(args.oof_meta_router),
        meta_router_folds=args.meta_router_folds,
        meta_router_l2=args.meta_router_l2,
        meta_router_rich_features=bool(args.meta_router_rich_features),
        meta_router_temp_scale=bool(args.meta_router_temp_scale),
        meta_router_hybrid=bool(args.meta_router_hybrid),
        meta_router_mlp=bool(args.meta_router_mlp),
        meta_router_mlp_hidden=args.meta_router_mlp_hidden,
        meta_router_mlp_dropout=args.meta_router_mlp_dropout,
        meta_router_note_kind=bool(args.meta_router_note_kind),
        meta_router_cal_prob=bool(args.meta_router_cal_prob),
        meta_router_prob_temp_alpha=args.meta_router_prob_temp_alpha,
        meta_router_slsqp_prior=bool(args.meta_router_slsqp_prior),
        meta_router_bias_l2=args.meta_router_bias_l2,
        meta_router_hierarchical_families=bool(args.meta_router_hierarchical_families),
        meta_router_hier_blend=args.meta_router_hier_blend,
        apply_valid_action_mask=bool(args.apply_valid_action_mask),
        knn_cache_lam=args.knn_cache_lam,
        knn_k=args.knn_k,
        knn_temp=args.knn_temp,
        oof_temperature=bool(args.oof_temperature),
        oof_causal_song_cal=bool(args.oof_causal_song_cal),
        top16_cand_stacker=args.top16_cand_stacker,
        top16_cand_v3=bool(args.top16_cand_v3),
        cand_weighted_family_feats=bool(args.cand_weighted_family_feats),
        top16_cand_mlp_hidden=args.top16_cand_mlp_hidden,
        top16_cand_mlp_epochs=args.top16_cand_mlp_epochs,
        top16_cand_mlp_cosine=bool(args.top16_cand_mlp_cosine),
        top16_cand_hgb_mode=args.top16_cand_hgb_mode,
        top16_cand_hgb_weight=args.top16_cand_hgb_weight,
        top16_cand_hgb_geo=bool(args.top16_cand_hgb_geo),
        top16_cand_regime_feats=bool(args.top16_cand_regime_feats),
        top16_cand_slsqp_heads=bool(args.top16_cand_slsqp_heads),
        top16_cand_seq_neural=bool(args.top16_cand_seq_neural),
        top16_cand_seq_epochs=args.top16_cand_seq_epochs,
        top16_cand_seq_dim=args.top16_cand_seq_dim,
        top16_cand_seq_device=args.top16_cand_seq_device,
        eval_chart_batch_size=args.batch_size,
        ddcl_batch_size=args.ddcl_batch_size,
    )
    if report.get("cache_logits_only"):
        print(
            f"[selection ensemble] cache_logits_only dir={report['logits_cache_dir']} "
            f"split={report['split']} charts={report['n_charts']} "
            f"written={report['n_cached_written']} hits={report['n_cached_hits']}",
            flush=True,
        )
        if args.output_json:
            out_path = pathlib.Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write("\n")
        return 0
    summary_src = report.get("eval", report.get("k4_tta", {}))
    summary_micro = summary_src.get("micro", {"n_charts": 0, "n_steps": 0})
    print(
        f"[selection ensemble] models={report['model_types']} "
        f"blend={report['blend_mode']} weights={[round(w, 3) for w in report['weights']]} "
        f"split={report['split']} charts={summary_micro['n_charts']} "
        f"steps={summary_micro['n_steps']}",
        flush=True,
    )
    if "eval" in report:
        micro = report["eval"]["micro"]
        macro = report["eval"]["macro"]
        print(
            f"  MICRO: loss={micro['loss']:.4f} ppl={micro['ppl']:.3f} "
            f"top1={micro['top1_acc']:.4f} top2={micro['top2_acc']:.4f} "
            f"hold={micro['hold_acc']:.4f} jump={micro['jump_acc']:.4f} "
            f"dist={micro['arrow_dist_match']:.4f}\n"
            f"  MACRO: loss={macro['loss']:.4f} top1={macro['top1_acc']:.4f} "
            f"hold={macro['hold_acc']:.4f}",
            flush=True,
        )
        runner.print_corpus_breakdown("    ", report["eval"])
        if "causal_song_cal" in report["eval"]:
            cm = report["eval"]["causal_song_cal"]["micro"]
            print(
                f"    +CAUSAL_SONG_CAL: loss={cm['loss']:.4f} "
                f"({cm['loss'] - micro['loss']:+.4f}) "
                f"top1={cm['top1_acc']:.4f} ({cm['top1_acc'] - micro['top1_acc']:+.4f}) "
                f"hold={cm['hold_acc']:.4f}",
                flush=True,
            )
            runner.print_corpus_breakdown("      ", report["eval"]["causal_song_cal"])
    if "k4_tta" in report:
        km = report["k4_tta"]["micro"]
        k_macro = report["k4_tta"]["macro"]
        if "eval" in report:
            base_k = report["eval"]["micro"]
            loss_delta = f" ({km['loss'] - base_k['loss']:+.4f})"
            t1_delta = f" ({km['top1_acc'] - base_k['top1_acc']:+.4f})"
        else:
            loss_delta = ""
            t1_delta = ""
        print(
            f"  K4-TTA MICRO: loss={km['loss']:.4f}{loss_delta} "
            f"ppl={km['ppl']:.3f} top1={km['top1_acc']:.4f}{t1_delta} "
            f"top2={km['top2_acc']:.4f} hold={km['hold_acc']:.4f} "
            f"jump={km['jump_acc']:.4f} dist={km['arrow_dist_match']:.4f}\n"
            f"  K4-TTA MACRO: loss={k_macro['loss']:.4f} top1={k_macro['top1_acc']:.4f} "
            f"hold={k_macro['hold_acc']:.4f}",
            flush=True,
        )
        runner.print_corpus_breakdown("    ", report["k4_tta"])
        if "causal_song_cal" in report["k4_tta"]:
            cm = report["k4_tta"]["causal_song_cal"]["micro"]
            print(
                f"    +CAUSAL_SONG_CAL: loss={cm['loss']:.4f} "
                f"({cm['loss'] - km['loss']:+.4f}) "
                f"top1={cm['top1_acc']:.4f} ({cm['top1_acc'] - km['top1_acc']:+.4f}) "
                f"hold={cm['hold_acc']:.4f}",
                flush=True,
            )
            runner.print_corpus_breakdown("      ", report["k4_tta"]["causal_song_cal"])
    fallback_m = report.get("eval", report.get("k4_tta", {})).get(
        "micro", summary_micro
    )
    for label, key, base_m in (
        ("OOF META-ROUTER", "oof_meta_router", fallback_m),
        (
            "K4-TTA OOF META-ROUTER",
            "k4_tta_oof_meta_router",
            report.get("k4_tta", {}).get("micro", fallback_m),
        ),
    ):
        if key in report:
            rm = report[key]["micro"]
            rM = report[key]["macro"]
            tags = []
            if report[key].get("rich_features"):
                tags.append("rich")
            if report[key].get("hybrid"):
                tags.append("hybrid")
            elif report[key].get("temp_scale"):
                tags.append("T")
            if report[key].get("cal_prob"):
                tags.append("cal_prob")
            if report[key].get("mlp"):
                tags.append("mlp")
            if report[key].get("top16_cand_stacker", "none") != "none":
                tags.append(str(report[key]["top16_cand_stacker"]))
            if report[key].get("top16_cand_seq_neural"):
                tags.append("seq_neural")
            tag_str = f" [{'+'.join(tags)}]" if tags else ""
            print(
                f"  {label}{tag_str} ({report[key]['n_folds']}f/"
                f"{report[key]['n_songs']}songs): "
                f"loss={rm['loss']:.4f} ({rm['loss'] - base_m['loss']:+.4f}) "
                f"top1={rm['top1_acc']:.4f} ({rm['top1_acc'] - base_m['top1_acc']:+.4f}) "
                f"hold={rm['hold_acc']:.4f} | MACRO loss={rM['loss']:.4f} "
                f"top1={rM['top1_acc']:.4f}",
                flush=True,
            )
            runner.print_corpus_breakdown("    ", report[key])
            if "causal_song_cal" in report[key]:
                cm = report[key]["causal_song_cal"]["micro"]
                print(
                    f"    +CAUSAL_SONG_CAL: loss={cm['loss']:.4f} "
                    f"({cm['loss'] - rm['loss']:+.4f}) "
                    f"top1={cm['top1_acc']:.4f} "
                    f"({cm['top1_acc'] - rm['top1_acc']:+.4f}) "
                    f"hold={cm['hold_acc']:.4f}",
                    flush=True,
                )
                runner.print_corpus_breakdown("      ", report[key]["causal_song_cal"])
    if "freerun_constrained" in report:
        fc = report["freerun_constrained"]
        pl = fc["playability"]
        print(
            f"  FREERUN constrained: val={fc['hard_validity']:.4f} "
            f"({int(fc['n_violations'])} viol) dist={fc['arrow_dist_match']:.4f} "
            f"kind={fc['note_kind_dist_match']:.4f} "
            f"doublestep={pl['pred_doublestep_rate']:.4f} "
            f"footswitch={pl['pred_footswitch_rate']:.4f} "
            f"crossover={pl['pred_crossover_rate']:.4f}",
            flush=True,
        )
    if args.output_json:
        out_path = pathlib.Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return 0


__all__ = [
    "build_parser",
    "main",
]
