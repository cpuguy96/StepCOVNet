"""Train and export a standalone Stage-2 Causal GRU Meta-Stacker (.pt)."""

from __future__ import annotations

import argparse
import copy
import pathlib
from typing import Any

import numpy as np

from stepcovnet import runtime
from stepcovnet.stacking import meta_stacker, meta_stacker_resume, meta_stacker_training
from stepcovnet.stacking.ensemble import cache as ensemble_cache
from stepcovnet.stage2 import datasets

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

DEFAULT_CHECKPOINTS: tuple[str, ...] = (
    "experiments/colab/ddcl_mert_allpad_xxl_1024u_ctx512_s12_t8_k4eq_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv7_s42_cos64/best.pt",
    "experiments/colab/k4_ddcl_mert_allpad_3072u_ctx512_s16_t8_causalmem_motifv3plus_futrhythm_biaudio_rdrop05_mtp2_ema_kdv7_w65_s123_cos56/best.pt",
    "experiments/colab/k4_ddcl_attn2_mert_allpad_2048u_ctx384_s12_t8_causalmem_motifv3plus_futrhythm_biaudio_rdrop05_mtp2_ema_kdv7_s777_cos60/best.pt",
    "experiments/colab/k4_itgpt_mert_allpad_384d_12l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_w60_s777_bs24_s180_cos34/best_acc.pt",
    "experiments/colab/k4_itgpt_mert_allpad_384d_10l_ctx512_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_s123_bs12_s160_cos36/soup_best_acc.pt",
    "experiments/colab/k4_gla_cross3_mert_allpad_320d_12l_ctx768_c32_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_s123_bs8_s160_cos38/best.pt",
)
DEFAULT_WEIGHTS: tuple[float, ...] = (0.303, 0.226, 0.204, 0.150, 0.095, 0.022)

HYBRID_10M_CHECKPOINTS: tuple[str, ...] = (
    "experiments/colab/ddcl_mert_allpad_xxl_1024u_ctx512_s12_t8_k4eq_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv7_s42_cos64/best.pt",
    "experiments/colab/k4_ddcl_mert_allpad_3072u_ctx512_s16_t8_causalmem_motifv3plus_futrhythm_biaudio_rdrop05_mtp2_ema_kdv7_w65_s123_cos56/best.pt",
    "experiments/colab/k4_ddcl_attn2_mert_allpad_2048u_ctx384_s12_t8_causalmem_motifv3plus_futrhythm_biaudio_rdrop05_mtp2_ema_kdv7_s777_cos60/best.pt",
    "experiments/colab/k4_itgpt_mert_allpad_384d_12l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_w60_s777_bs24_s180_cos34/best_acc.pt",
    "models/selection/ddc_muq_allpad_1024u_3l_ctx256_mertbn64_k4eq_biaudio_causalmem_motifv3plus_futrhythm_k4rdrop_mtp2_ema_kdv7_s42_cos36/best.pt",
    "models/selection/k4_ddcl_muq_allpad_3072u_ctx512_s16_t8_causalmem_motifv3plus_futrhythm_biaudio_rdrop05_mtp2_ema_kdv7_w65_s123_cos56/soup_best_acc.pt",
    "models/selection/ddcl_muq_allpad_xxl_1024u_ctx512_s12_t8_k4eq_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv7_s42_cos64/best.pt",
    "models/selection/k4_itgpt_muq_allpad_384d_12l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_w60_s777_bs24_s180_cos34/soup_best_acc.pt",
    "models/selection/k4_itgpt_muq_allpad_384d_10l_ctx512_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_s123_bs12_s160_cos36/soup_best_acc.pt",
    "models/selection/k4_gla_cross3_muq_allpad_320d_12l_ctx768_c32_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_s123_bs8_s160_cos38/soup_best_acc.pt",
)
HYBRID_10M_WEIGHTS: tuple[float, ...] = (
    0.1460,
    0.1185,
    0.0905,
    0.0194,
    0.0329,
    0.0478,
    0.0501,
    0.1980,
    0.1736,
    0.1232,
)


def _resolve_repo_path(raw: str) -> pathlib.Path:
    p = pathlib.Path(raw)
    return p if p.is_absolute() else _REPO_ROOT / p


def _find_cached_k4_logits(
    ckpt_path: pathlib.Path,
    cache_dir: pathlib.Path,
    ref_charts: list[datasets.SelectionChart],
    chart_sig: str,
) -> tuple[pathlib.Path, list[np.ndarray]]:
    exact_path = ensemble_cache.model_logits_cache_path(
        cache_dir,
        ckpt_path,
        split="val",
        chart_keys_sig=chart_sig,
        k4_tta=True,
        k4_tta_keep_step0=False,
        blend_mode="probs",
    )
    loaded = ensemble_cache.try_load_cached_model_logits(exact_path, ref_charts)
    if loaded is not None:
        return exact_path, loaded

    pattern = f"{ckpt_path.resolve().parent.name}_{ckpt_path.stem}_k4_probs_*.npz"
    for cand in sorted(cache_dir.glob(pattern)):
        loaded = ensemble_cache.try_load_cached_model_logits(cand, ref_charts)
        if loaded is not None:
            return cand, loaded

    raise FileNotFoundError(
        f"Could not find valid 94v K4 logits cache for {ckpt_path} under {cache_dir}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``train_selection_meta_stacker``."""
    parser = argparse.ArgumentParser(
        description="Train Stage-2 Causal GRU Meta-Stacker."
    )
    parser.add_argument(
        "--preset_hybrid_10m",
        action="store_true",
        help="Use the 10-model MERT+MuQ hybrid ensemble checkpoints and weights.",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="Stage-2 checkpoints whose cached 94v logits are stacked.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative base ensemble weights.",
    )
    parser.add_argument(
        "--model_backbones",
        nargs="+",
        default=None,
        help="Optional per-model backbone tags (e.g. mert/muq); auto-inferred if omitted.",
    )
    parser.add_argument(
        "--use_kind_calibration_features",
        action="store_true",
        help="Enable cross-backbone and 5-way note-kind calibration features.",
    )
    parser.add_argument(
        "--stage1_aux_mode",
        type=str,
        choices=meta_stacker.STAGE1_AUX_MODES,
        default="none",
        help="Optional Stage-1 auxiliary prior mode ('none', 'jump', 'jump_hold').",
    )
    parser.add_argument(
        "--stage1_jump_probs_npz",
        nargs="+",
        default=None,
        help="One or more Stage-1 val_probs*.npz files providing jump_probs.",
    )
    parser.add_argument(
        "--stage1_jump_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional blend weights matching --stage1_jump_probs_npz.",
    )
    parser.add_argument(
        "--stage1_hold_probs_npz",
        nargs="+",
        default=None,
        help="One or more Stage-1 val_probs*.npz files providing hold_start/end probs.",
    )
    parser.add_argument(
        "--stage1_hold_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional blend weights matching --stage1_hold_probs_npz.",
    )
    parser.add_argument(
        "--stage2a_planner_checkpoint",
        type=str,
        default=None,
        help="Stage-2A BidirectionalNoteKindPlanner checkpoint (.pt) for --stage1_aux_mode stage2a.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="_tmp/logits_cache_94v",
        help="Directory holding cached 94v K4 probability/logit NPZ files.",
    )
    parser.add_argument(
        "--output_checkpoint",
        type=str,
        default="models/selection/meta_stacker_6m_kdv7.pt",
        help="Destination path for saved meta-stacker checkpoint.",
    )
    parser.add_argument(
        "--output_report",
        type=str,
        default="_tmp/meta_stacker_6m_kdv7_oof.json",
        help="Optional JSON report path with 5-fold OOF metrics.",
    )
    parser.add_argument("--top_k", type=int, default=meta_stacker.DEFAULT_META_TOP_K)
    parser.add_argument(
        "--seq_dim", type=int, default=meta_stacker.DEFAULT_META_SEQ_DIM
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=2e-2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--batch_charts", type=int, default=8)
    parser.add_argument("--hs_target_weight", type=float, default=1.0)
    parser.add_argument("--jmp_target_weight", type=float, default=1.0)
    parser.add_argument("--hold_span_bonus", type=float, default=0.0)
    parser.add_argument("--kind_ce_weight", type=float, default=0.0)
    parser.add_argument("--dpo_weight", type=float, default=0.0)
    parser.add_argument("--dpo_beta", type=float, default=1.0)
    parser.add_argument("--hs_dpo_weight", type=float, default=1.5)
    parser.add_argument("--jmp_dpo_weight", type=float, default=1.2)
    parser.add_argument("--other_dpo_weight", type=float, default=0.0)
    parser.add_argument("--tap_confusion_penalty", type=float, default=0.0)
    parser.add_argument("--rollout_ss_prob", type=float, default=0.0)
    parser.add_argument("--rollout_chart_frac", type=float, default=0.25)
    parser.add_argument("--rollout_stochastic", action="store_true")
    parser.add_argument(
        "--stage1_dt_jitter_sec",
        type=float,
        default=0.0,
        help="Opt-in Stage-1 timing jitter std in seconds (default 0.0).",
    )
    parser.add_argument(
        "--stage1_onset_drop_prob",
        type=float,
        default=0.0,
        help="Opt-in Stage-1 onset dropout probability (default 0.0).",
    )
    parser.add_argument(
        "--stage1_onset_insert_prob",
        type=float,
        default=0.0,
        help="Opt-in Stage-1 spurious onset insertion probability (default 0.0).",
    )
    parser.add_argument(
        "--select_metric",
        type=str,
        choices=("nll", "composite"),
        default="nll",
        help="OOF epoch selection objective.",
    )
    parser.add_argument(
        "--early_stopping_patience",
        "--early_stop_patience",
        dest="early_stopping_patience",
        type=int,
        default=0,
        help="Stop CV fold training after N epochs without val NLL improvement (0 disables).",
    )
    parser.add_argument(
        "--early_stopping_min_delta",
        "--early_stop_min_delta",
        dest="early_stopping_min_delta",
        type=float,
        default=5e-4,
        help="Minimum val NLL drop required to reset early-stopping patience.",
    )
    parser.add_argument(
        "--early_stopping_min_epochs",
        "--early_stop_min_epochs",
        dest="early_stopping_min_epochs",
        type=int,
        default=0,
        help="Minimum completed epochs before CV fold early stopping may trigger (0 disables).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--resume_folds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Resume completed CV folds from sibling .{stem}_fold_{k}.pt files "
            "when fingerprint matches (default: enabled)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Train a Stage-2 Causal GRU Meta-Stacker and write checkpoint + OOF report."""
    args = build_parser().parse_args(argv)

    if args.checkpoints is not None:
        raw_ckpts = list(args.checkpoints)
    elif args.preset_hybrid_10m:
        raw_ckpts = list(HYBRID_10M_CHECKPOINTS)
    else:
        raw_ckpts = list(DEFAULT_CHECKPOINTS)

    ckpt_paths = [_resolve_repo_path(p) for p in raw_ckpts]
    n_models = len(ckpt_paths)
    if args.weights is not None:
        raw_w = [float(w) for w in args.weights]
    elif tuple(raw_ckpts) == HYBRID_10M_CHECKPOINTS:
        raw_w = list(HYBRID_10M_WEIGHTS)
    elif tuple(raw_ckpts) == DEFAULT_CHECKPOINTS:
        raw_w = list(DEFAULT_WEIGHTS)
    else:
        raw_w = [1.0 / float(n_models)] * n_models
    w_sum = sum(raw_w)
    weights = tuple(w / w_sum for w in raw_w)

    cache_dir = _resolve_repo_path(args.cache_dir)
    device = runtime.resolve_device(args.device)

    exps = [ensemble_cache.peek_checkpoint_experiment(p) for p in ckpt_paths]
    model_families = tuple(exp.model.model_type for exp in exps)
    if args.model_backbones is not None:
        model_backbones = tuple(str(b) for b in args.model_backbones)
    elif args.use_kind_calibration_features:
        model_backbones = tuple(
            meta_stacker.infer_model_backbone(p, exp)
            for p, exp in zip(ckpt_paths, exps, strict=True)
        )
    else:
        model_backbones = ()

    loss_cfg = meta_stacker_training.MetaStackerLossConfig(
        hs_target_weight=float(args.hs_target_weight),
        jmp_target_weight=float(args.jmp_target_weight),
        hold_span_bonus=float(args.hold_span_bonus),
        kind_ce_weight=float(args.kind_ce_weight),
        dpo_weight=float(args.dpo_weight),
        dpo_beta=float(args.dpo_beta),
        hs_dpo_weight=float(args.hs_dpo_weight),
        jmp_dpo_weight=float(args.jmp_dpo_weight),
        other_dpo_weight=float(args.other_dpo_weight),
        tap_confusion_penalty=float(args.tap_confusion_penalty),
    )
    stage1_jitter_cfg = meta_stacker_training.Stage1JitterConfig(
        dt_jitter_sec=float(args.stage1_dt_jitter_sec),
        onset_drop_prob=float(args.stage1_onset_drop_prob),
        onset_insert_prob=float(args.stage1_onset_insert_prob),
    )

    ref_exp = copy.deepcopy(exps[0])
    ref_exp.dataset.lazy_audio_cache_size = 1
    ref_charts = datasets.load_selection_split(ref_exp.dataset, split="val")
    chart_sig = ensemble_cache.chart_keys_signature(ref_charts)

    per_model_charts: list[list[np.ndarray]] = []
    logits_cache_paths: list[pathlib.Path] = []
    for ckpt_p in ckpt_paths:
        c_path, arrs = _find_cached_k4_logits(ckpt_p, cache_dir, ref_charts, chart_sig)
        print(f"Loaded cache: {c_path.name} ({len(arrs)} charts)")
        logits_cache_paths.append(c_path)
        per_model_charts.append(arrs)

    stage1_aux_mode = meta_stacker.normalize_stage1_aux_mode(args.stage1_aux_mode)
    s1_aux_per_chart: list[np.ndarray] | None = None
    resolved_planner_ckpt: pathlib.Path | None = None
    resolved_jump_npzs: list[pathlib.Path] = []
    resolved_hold_npzs: list[pathlib.Path] = []
    if stage1_aux_mode == "stage2a":
        if not args.stage2a_planner_checkpoint:
            raise ValueError(
                "--stage1_aux_mode='stage2a' requires --stage2a_planner_checkpoint"
            )
        resolved_planner_ckpt = _resolve_repo_path(args.stage2a_planner_checkpoint)
        print(
            f"Extracting Stage-2A posteriors over {len(ref_charts)} charts from "
            f"{resolved_planner_ckpt} (device={device})..."
        )
        s1_aux_per_chart = meta_stacker.extract_stage2a_posteriors_for_charts(
            ref_charts,
            planner_ckpt_path=resolved_planner_ckpt,
            device=device,
        )
    elif stage1_aux_mode != "none":
        resolved_jump_npzs = [
            _resolve_repo_path(p) for p in (args.stage1_jump_probs_npz or [])
        ]
        resolved_hold_npzs = [
            _resolve_repo_path(p) for p in (args.stage1_hold_probs_npz or [])
        ]
        if not resolved_jump_npzs:
            raise ValueError(
                f"--stage1_aux_mode={stage1_aux_mode!r} requires --stage1_jump_probs_npz"
            )
        if stage1_aux_mode == "jump_hold" and not resolved_hold_npzs:
            resolved_hold_npzs = list(resolved_jump_npzs)
        s1_aux_per_chart = meta_stacker.align_stage1_npz_aux_probs(
            ref_charts,
            jump_npz_paths=resolved_jump_npzs,
            hold_npz_paths=resolved_hold_npzs if stage1_aux_mode == "jump_hold" else (),
            jump_weights=args.stage1_jump_weights,
            hold_weights=args.stage1_hold_weights
            if args.stage1_hold_probs_npz
            else args.stage1_jump_weights,
        )

    print(
        f"Building causal Top-{args.top_k} meta features over {len(ref_charts)} charts "
        f"(models={n_models}, kind_cal={bool(args.use_kind_calibration_features)}, "
        f"stage1_aux={stage1_aux_mode}, backbones={model_backbones}, device={device})..."
    )
    items: list[dict[str, Any]] = []
    for c_idx, ch in enumerate(ref_charts):
        m_list = [per_model_charts[m_i][c_idx] for m_i in range(n_models)]
        s1_aux_ch = s1_aux_per_chart[c_idx] if s1_aux_per_chart is not None else None
        top_idx, base_lp_k, cand_xf, step_xf, cand_valid, base_lp_full = (
            meta_stacker.build_chart_cand_features(
                m_list,
                ch,
                weights=weights,
                model_families=model_families,
                model_backbones=model_backbones,
                use_kind_calibration_features=bool(args.use_kind_calibration_features),
                stage1_aux_mode=stage1_aux_mode,
                stage1_aux_probs=s1_aux_ch,
                top_k=args.top_k,
                scores_are_logits=True,
            )
        )
        targets_arr = np.asarray(ch.arrow_codes, dtype=np.int64)
        item_dict: dict[str, Any] = {
            "chart_idx": c_idx,
            "song_key": ch.song_key,
            "chart": ch,
            "per_model_logits": m_list,
            "top_idx": top_idx,
            "base_lp_topk": base_lp_k,
            "cand_xf": cand_xf,
            "step_xf": step_xf,
            "cand_valid": cand_valid,
            "base_lp_full": base_lp_full,
            "targets": targets_arr,
            "traj_weights": meta_stacker_training.compute_trajectory_step_weights(
                targets_arr, hold_span_bonus=float(args.hold_span_bonus)
            ),
        }
        if s1_aux_ch is not None:
            item_dict["stage1_aux_probs"] = s1_aux_ch
        items.append(item_dict)

    base_logits_all = np.concatenate([it["base_lp_full"] for it in items], axis=0)
    targets_all = np.concatenate([it["targets"] for it in items], axis=0)
    base_metrics = meta_stacker_training.compute_logits_metrics(
        base_logits_all, targets_all
    )
    print(
        f"[Static {n_models}-Model Weighted Base] NLL={base_metrics['nll']:.6f} "
        f"PPL={base_metrics['ppl']:.3f} Top1={base_metrics['top1_acc']:.6f} "
        f"KindAcc={base_metrics['kind_acc']:.6f} Hold={base_metrics['hold_acc']:.6f} "
        f"Jump={base_metrics['jump_acc']:.6f} hs->tap={base_metrics['hs_to_tap']} "
        f"jmp->tap={base_metrics['jmp_to_tap']} ECE={base_metrics['ece']:.6f}"
    )

    unique_songs = sorted({str(it["song_key"]) for it in items})
    song_to_fold = {sk: idx % int(args.folds) for idx, sk in enumerate(unique_songs)}
    for it in items:
        it["fold"] = song_to_fold[str(it["song_key"])]

    out_ckpt = _resolve_repo_path(args.output_checkpoint)
    fold_fp = meta_stacker_resume.compute_fold_resume_fingerprint(
        checkpoint_paths=ckpt_paths,
        logits_cache_paths=logits_cache_paths,
        weights=weights,
        model_families=model_families,
        model_backbones=model_backbones,
        chart_keys_sig=chart_sig,
        stage1_aux_mode=stage1_aux_mode,
        stage2a_planner_checkpoint=resolved_planner_ckpt,
        stage1_jump_probs_npz=resolved_jump_npzs,
        stage1_hold_probs_npz=resolved_hold_npzs,
        stage1_jump_weights=args.stage1_jump_weights,
        stage1_hold_weights=args.stage1_hold_weights,
        flags={
            "top_k": int(args.top_k),
            "seq_dim": int(args.seq_dim),
            "epochs": int(args.epochs),
            "folds": int(args.folds),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "dropout": float(args.dropout),
            "batch_charts": int(args.batch_charts),
            "hs_target_weight": float(args.hs_target_weight),
            "jmp_target_weight": float(args.jmp_target_weight),
            "hold_span_bonus": float(args.hold_span_bonus),
            "kind_ce_weight": float(args.kind_ce_weight),
            "dpo_weight": float(args.dpo_weight),
            "dpo_beta": float(args.dpo_beta),
            "hs_dpo_weight": float(args.hs_dpo_weight),
            "jmp_dpo_weight": float(args.jmp_dpo_weight),
            "other_dpo_weight": float(args.other_dpo_weight),
            "tap_confusion_penalty": float(args.tap_confusion_penalty),
            "rollout_ss_prob": float(args.rollout_ss_prob),
            "rollout_chart_frac": float(args.rollout_chart_frac),
            "rollout_stochastic": bool(args.rollout_stochastic),
            "stage1_dt_jitter_sec": float(args.stage1_dt_jitter_sec),
            "stage1_onset_drop_prob": float(args.stage1_onset_drop_prob),
            "stage1_onset_insert_prob": float(args.stage1_onset_insert_prob),
            "use_kind_calibration_features": bool(args.use_kind_calibration_features),
            "select_metric": str(args.select_metric),
            "early_stopping_patience": int(args.early_stopping_patience),
            "early_stopping_min_delta": float(args.early_stopping_min_delta),
            "early_stopping_min_epochs": int(args.early_stopping_min_epochs),
            "seed": int(args.seed),
        },
    )

    oof_by_epoch: list[list[np.ndarray | None]] = [
        [None] * len(items) for _ in range(int(args.epochs))
    ]
    for fold_idx in range(int(args.folds)):
        tr_items = [it for it in items if it["fold"] != fold_idx]
        va_items = [it for it in items if it["fold"] == fold_idx]
        va_indices = [int(it["chart_idx"]) for it in va_items]
        fold_path = meta_stacker_resume.fold_checkpoint_path(out_ckpt, fold_idx)
        ep_va_list: list[list[np.ndarray]] | None = None
        if bool(args.resume_folds):
            ep_va_list = meta_stacker_resume.load_fold_checkpoint(
                fold_path,
                fingerprint=fold_fp,
                fold_idx=fold_idx,
                n_folds=int(args.folds),
                max_epochs=int(args.epochs),
                va_chart_indices=va_indices,
            )
            if ep_va_list is not None:
                print(
                    f"  [fold-resume] Restored fold {fold_idx + 1}/{args.folds} "
                    f"from {fold_path.name} ({len(ep_va_list)} epochs)"
                )
        if ep_va_list is None:
            _, ep_va_list, _ = meta_stacker_training.train_meta_stacker_fold(
                tr_items,
                va_items,
                n_models=n_models,
                top_k=args.top_k,
                seq_dim=args.seq_dim,
                model_families=model_families,
                model_backbones=model_backbones,
                use_kind_calibration_features=bool(args.use_kind_calibration_features),
                stage1_aux_mode=stage1_aux_mode,
                weights=weights,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                dropout=args.dropout,
                batch_charts=args.batch_charts,
                seed=int(args.seed) + fold_idx * 50,
                device=device,
                loss_cfg=loss_cfg,
                rollout_ss_prob=float(args.rollout_ss_prob),
                rollout_chart_frac=float(args.rollout_chart_frac),
                rollout_stochastic=bool(args.rollout_stochastic),
                stage1_jitter_cfg=stage1_jitter_cfg,
                early_stopping_patience=int(args.early_stopping_patience),
                early_stopping_min_delta=float(args.early_stopping_min_delta),
                early_stopping_min_epochs=int(args.early_stopping_min_epochs),
            )
            meta_stacker_resume.save_fold_checkpoint(
                fold_path,
                fingerprint=fold_fp,
                fold_idx=fold_idx,
                n_folds=int(args.folds),
                max_epochs=int(args.epochs),
                va_chart_indices=va_indices,
                ep_va_list=ep_va_list,
            )
        for ep_i, ep_va in enumerate(ep_va_list):
            for local_i, it in enumerate(va_items):
                oof_by_epoch[ep_i][it["chart_idx"]] = ep_va[local_i]

    complete_epochs = 0
    for ep_i in range(int(args.epochs)):
        if any(arr is None for arr in oof_by_epoch[ep_i]):
            break
        complete_epochs = ep_i + 1
    best_ep = 1
    best_score = float("inf")
    best_metrics: dict[str, float] = {}
    for ep_i in range(complete_epochs):
        ep_arr = np.concatenate(
            [arr for arr in oof_by_epoch[ep_i] if arr is not None], axis=0
        )
        m = meta_stacker_training.compute_logits_metrics(ep_arr, targets_all)
        if args.select_metric == "composite":
            score = (
                m["nll"]
                - 0.25 * (m["kind_acc"] - base_metrics["kind_acc"])
                - 0.10 * (m["top1_acc"] - base_metrics["top1_acc"])
            )
        else:
            score = m["nll"]
        if score < best_score:
            best_score = score
            best_ep = ep_i + 1
            best_metrics = m
        if (ep_i + 1) in (1, 5, 10, 15, 20, complete_epochs) or (ep_i + 1) == best_ep:
            print(
                f"  epoch {ep_i + 1:2d}/{args.epochs}: OOF NLL={m['nll']:.6f} "
                f"Top1={m['top1_acc']:.6f} KindAcc={m['kind_acc']:.6f} "
                f"Hold={m['hold_acc']:.6f} Jump={m['jump_acc']:.6f} "
                f"hs->tap={m['hs_to_tap']} jmp->tap={m['jmp_to_tap']} ECE={m['ece']:.6f}"
            )

    delta_nll = best_metrics["nll"] - base_metrics["nll"]
    print(
        f"[5-Fold Song-CV Best @ ep={best_ep}] NLL={best_metrics['nll']:.6f} "
        f"({delta_nll:+.6f} vs base), PPL={best_metrics['ppl']:.3f}, "
        f"Top1={best_metrics['top1_acc']:.6f} ({best_metrics['top1_acc'] - base_metrics['top1_acc']:+.6f}), "
        f"KindAcc={best_metrics['kind_acc']:.6f} ({best_metrics['kind_acc'] - base_metrics['kind_acc']:+.6f}), "
        f"Hold={best_metrics['hold_acc']:.6f}, Jump={best_metrics['jump_acc']:.6f}, "
        f"hs->tap={best_metrics['hs_to_tap']} ({best_metrics['hs_to_tap'] - base_metrics['hs_to_tap']:+d}), "
        f"jmp->tap={best_metrics['jmp_to_tap']} ({best_metrics['jmp_to_tap'] - base_metrics['jmp_to_tap']:+d}), "
        f"ECE={best_metrics['ece']:.6f}"
    )

    _, _, final_mdl = meta_stacker_training.train_meta_stacker_fold(
        items,
        [],
        n_models=n_models,
        top_k=args.top_k,
        seq_dim=args.seq_dim,
        model_families=model_families,
        model_backbones=model_backbones,
        use_kind_calibration_features=bool(args.use_kind_calibration_features),
        stage1_aux_mode=stage1_aux_mode,
        weights=weights,
        epochs=best_ep,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        batch_charts=args.batch_charts,
        seed=int(args.seed),
        device=device,
        loss_cfg=loss_cfg,
        rollout_ss_prob=float(args.rollout_ss_prob),
        rollout_chart_frac=float(args.rollout_chart_frac),
        rollout_stochastic=bool(args.rollout_stochastic),
        stage1_jitter_cfg=stage1_jitter_cfg,
    )
    saved_path = meta_stacker.save_meta_stacker_checkpoint(
        out_ckpt,
        final_mdl,
        extra={
            "checkpoints": raw_ckpts,
            "best_epoch": int(best_ep),
            "base_metrics": base_metrics,
            "oof_metrics": best_metrics,
            "use_kind_calibration_features": bool(args.use_kind_calibration_features),
            "stage1_aux_mode": stage1_aux_mode,
            "stage2a_planner_checkpoint": args.stage2a_planner_checkpoint,
            "model_backbones": list(model_backbones),
            "rollout_ss_prob": float(args.rollout_ss_prob),
            "stage1_dt_jitter_sec": float(args.stage1_dt_jitter_sec),
            "stage1_onset_drop_prob": float(args.stage1_onset_drop_prob),
            "stage1_onset_insert_prob": float(args.stage1_onset_insert_prob),
        },
    )
    report_path = _resolve_repo_path(args.output_report)
    meta_stacker_resume.atomic_write_json(
        report_path,
        {
            "best_epoch": best_ep,
            "base_metrics": base_metrics,
            "oof_metrics": best_metrics,
            "delta_nll": delta_nll,
            "delta_top1_acc": best_metrics["top1_acc"] - base_metrics["top1_acc"],
            "delta_kind_acc": best_metrics["kind_acc"] - base_metrics["kind_acc"],
            "delta_hold_acc": best_metrics["hold_acc"] - base_metrics["hold_acc"],
            "delta_jump_acc": best_metrics["jump_acc"] - base_metrics["jump_acc"],
            "alpha": float(final_mdl.alpha.item()),
            "use_kind_calibration_features": bool(args.use_kind_calibration_features),
            "stage1_aux_mode": stage1_aux_mode,
            "stage2a_planner_checkpoint": args.stage2a_planner_checkpoint,
            "model_backbones": list(model_backbones),
            "rollout_ss_prob": float(args.rollout_ss_prob),
            "stage1_dt_jitter_sec": float(args.stage1_dt_jitter_sec),
            "stage1_onset_drop_prob": float(args.stage1_onset_drop_prob),
            "stage1_onset_insert_prob": float(args.stage1_onset_insert_prob),
            "early_stopping_patience": int(args.early_stopping_patience),
            "early_stopping_min_delta": float(args.early_stopping_min_delta),
            "early_stopping_min_epochs": int(args.early_stopping_min_epochs),
            "checkpoint": str(saved_path),
        },
    )
    meta_stacker_resume.cleanup_fold_checkpoints(out_ckpt, int(args.folds))
    print(
        f"Saved meta-stacker checkpoint to {saved_path} "
        f"(alpha={float(final_mdl.alpha.item()):.4f}) and report to {report_path}"
    )
    return 0


__all__ = [
    "DEFAULT_CHECKPOINTS",
    "DEFAULT_WEIGHTS",
    "HYBRID_10M_CHECKPOINTS",
    "HYBRID_10M_WEIGHTS",
    "build_parser",
    "main",
]
