"""Train and export a standalone 6-model Stage-2 Causal GRU Meta-Stacker (.pt).

Usage:
    STEPCOVNET_WSL_GPU_ENV=1 STEPCOVNET_IN_WSL=1 "$HOME/stepcovnet-venv-wsl/bin/python" \
        scripts/train_selection_meta_stacker.py --device cuda
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import sys
from typing import Any

from stepcovnet import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/train_selection_meta_stacker.py")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as nn_func  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stepcovnet import runtime  # noqa: E402
from stepcovnet.selection import constants, datasets, meta_stacker  # noqa: E402
from stepcovnet.selection.ensemble import cache as ensemble_cache  # noqa: E402

DEFAULT_CHECKPOINTS: tuple[str, ...] = (
    "experiments/colab/ddcl_mert_allpad_xxl_1024u_ctx512_s12_t8_k4eq_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv7_s42_cos64/best.pt",
    "experiments/colab/k4_ddcl_mert_allpad_3072u_ctx512_s16_t8_causalmem_motifv3plus_futrhythm_biaudio_rdrop05_mtp2_ema_kdv7_w65_s123_cos56/best.pt",
    "experiments/colab/k4_ddcl_attn2_mert_allpad_2048u_ctx384_s12_t8_causalmem_motifv3plus_futrhythm_biaudio_rdrop05_mtp2_ema_kdv7_s777_cos60/best.pt",
    "experiments/colab/k4_itgpt_mert_allpad_384d_12l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_w60_s777_bs24_s180_cos34/best_acc.pt",
    "experiments/colab/k4_itgpt_mert_allpad_384d_10l_ctx512_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_s123_bs12_s160_cos36/soup_best_acc.pt",
    "experiments/colab/k4_gla_cross3_mert_allpad_320d_12l_ctx768_c32_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv7_s123_bs8_s160_cos38/best.pt",
)
DEFAULT_WEIGHTS: tuple[float, ...] = (0.303, 0.226, 0.204, 0.150, 0.095, 0.022)


def _find_cached_k4_logits(
    ckpt_path: pathlib.Path,
    cache_dir: pathlib.Path,
    ref_charts: list[datasets.SelectionChart],
    chart_sig: str,
) -> tuple[pathlib.Path, list[np.ndarray]]:
    """Locate and load matching K4-TTA cached logits for ``ckpt_path``."""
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


def _compute_metrics_from_logits(
    logits_all: np.ndarray,
    targets_all: np.ndarray,
) -> dict[str, float]:
    """Compute exact 256-way NLL, PPL, Top-1, Macro, Hold, Jump, and ECE."""
    t_logits = torch.from_numpy(logits_all.astype(np.float32))
    t_tgt = torch.from_numpy(targets_all.astype(np.int64))
    log_p = torch.log_softmax(t_logits, dim=-1)
    nll = float(nn_func.nll_loss(log_p, t_tgt).item())
    probs = torch.exp(log_p).numpy()
    preds = np.argmax(probs, axis=-1)
    top1 = float(np.mean(preds == targets_all))

    macro_vals = []
    for cls in range(constants.N_ARROW_CLASSES):
        m = targets_all == cls
        if np.any(m):
            macro_vals.append(float(np.mean(preds[m] == targets_all[m])))
    macro_acc = float(np.mean(macro_vals)) if macro_vals else 0.0

    hold_m = constants.IS_HOLD_CLASS[targets_all]
    jump_m = constants.IS_JUMP_CLASS[targets_all]
    hold_acc = (
        float(np.mean(preds[hold_m] == targets_all[hold_m])) if np.any(hold_m) else 0.0
    )
    jump_acc = (
        float(np.mean(preds[jump_m] == targets_all[jump_m])) if np.any(jump_m) else 0.0
    )

    max_conf = probs.max(axis=-1)
    correct = (preds == targets_all).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    ece_sum = 0.0
    n_tot = float(len(targets_all))
    for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
        bm = (
            (max_conf > b0) & (max_conf <= b1)
            if b0 > 0
            else (max_conf >= 0.0) & (max_conf <= b1)
        )
        if np.any(bm):
            ece_sum += (float(np.sum(bm)) / n_tot) * abs(
                float(np.mean(correct[bm])) - float(np.mean(max_conf[bm]))
            )
    ece = float(ece_sum)

    return {
        "nll": nll,
        "ppl": float(math.exp(nll)),
        "top1_acc": top1,
        "macro_acc": macro_acc,
        "hold_acc": hold_acc,
        "jump_acc": jump_acc,
        "ece": ece,
    }


def _train_and_eval_fold(
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    *,
    n_models: int,
    top_k: int,
    seq_dim: int,
    model_families: tuple[str, ...],
    weights: tuple[float, ...],
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_charts: int,
    seed: int,
    device: torch.device,
) -> tuple[
    list[np.ndarray], list[list[np.ndarray]], meta_stacker.CausalEnsembleMetaStacker
]:
    """Train one meta-stacker instance and optionally record per-epoch val logits."""
    cand_tr = np.concatenate([it["cand_xf"] for it in train_items], axis=0)
    step_tr = np.concatenate([it["step_xf"] for it in train_items], axis=0)
    mu_xf = cand_tr.mean(axis=(0, 1)).astype(np.float32)
    sd_xf = np.maximum(cand_tr.std(axis=(0, 1)), 1e-5).astype(np.float32)
    mu_sc = step_tr.mean(axis=0).astype(np.float32)
    sd_sc = np.maximum(step_tr.std(axis=0), 1e-5).astype(np.float32)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=n_models,
            top_k=top_k,
            seq_dim=seq_dim,
            model_families=model_families,
            weights=weights,
            dropout=dropout,
        ).to(device)
        mdl.set_normalization(mu_xf, sd_xf, mu_sc, sd_sc)

        opt = torch.optim.AdamW(
            mdl.parameters(), lr=float(lr), weight_decay=float(weight_decay)
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.1
        )

        tr_sorted = sorted(train_items, key=lambda it: int(it["targets"].shape[0]))
        eff_bs = max(1, min(int(batch_charts), max(1, len(tr_sorted) // 4)))
        batches = [tr_sorted[i : i + eff_bs] for i in range(0, len(tr_sorted), eff_bs)]

        prebuilt: list[tuple[torch.Tensor, ...]] = []
        for grp in batches:
            bsz = len(grp)
            t_max = max(int(it["targets"].shape[0]) for it in grp)
            f_cand = int(cand_tr.shape[-1])
            f_step = int(step_tr.shape[-1])
            b_base_k = np.zeros((bsz, t_max, top_k), dtype=np.float32)
            b_cand = np.zeros((bsz, t_max, top_k, f_cand), dtype=np.float32)
            b_step = np.zeros((bsz, t_max, f_step), dtype=np.float32)
            b_valid = np.ones((bsz, t_max, top_k), dtype=bool)
            b_base_full = np.zeros(
                (bsz, t_max, constants.N_ARROW_CLASSES), dtype=np.float32
            )
            b_top_idx = np.zeros((bsz, t_max, top_k), dtype=np.int64)
            b_tgt = np.full((bsz, t_max), -100, dtype=np.int64)
            for r_i, it in enumerate(grp):
                ln = int(it["targets"].shape[0])
                b_base_k[r_i, :ln] = it["base_lp_topk"]
                b_cand[r_i, :ln] = it["cand_xf"]
                b_step[r_i, :ln] = it["step_xf"]
                b_valid[r_i, :ln] = it["cand_valid"]
                b_base_full[r_i, :ln] = it["base_lp_full"]
                b_top_idx[r_i, :ln] = it["top_idx"]
                b_tgt[r_i, :ln] = it["targets"]
            prebuilt.append(
                (
                    torch.from_numpy(b_base_k).to(device),
                    torch.from_numpy(b_cand).to(device),
                    torch.from_numpy(b_step).to(device),
                    torch.from_numpy(b_valid).to(device),
                    torch.from_numpy(b_base_full).to(device),
                    torch.from_numpy(b_top_idx).to(device),
                    torch.from_numpy(b_tgt).to(device),
                )
            )

        val_logits_by_epoch: list[list[np.ndarray]] = []
        rng = np.random.default_rng(int(seed))
        for _ep in range(int(epochs)):
            mdl.train()
            for b_idx in rng.permutation(len(prebuilt)):
                t_bk, t_c, t_s, t_v, t_bf, t_ti, t_y = prebuilt[int(b_idx)]
                opt.zero_grad()
                delta_z = mdl(t_bk, t_c, t_s, cand_valid_mask=t_v)
                full_logits = mdl.apply_full_logits(t_bf, t_ti, delta_z)
                loss = nn_func.cross_entropy(
                    full_logits.reshape(-1, constants.N_ARROW_CLASSES),
                    t_y.reshape(-1),
                    ignore_index=-100,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            sched.step()

            if val_items:
                mdl.eval()
                ep_val: list[np.ndarray] = []
                with torch.no_grad():
                    for it in val_items:
                        t_bk = torch.from_numpy(it["base_lp_topk"][None]).to(device)
                        t_c = torch.from_numpy(it["cand_xf"][None]).to(device)
                        t_s = torch.from_numpy(it["step_xf"][None]).to(device)
                        t_v = torch.from_numpy(it["cand_valid"][None]).to(device)
                        t_bf = torch.from_numpy(it["base_lp_full"][None]).to(device)
                        t_ti = torch.from_numpy(it["top_idx"][None]).to(device)
                        delta_z = mdl(t_bk, t_c, t_s, cand_valid_mask=t_v)
                        full_l = mdl.apply_full_logits(t_bf, t_ti, delta_z)[0]
                        ep_val.append(full_l.detach().cpu().numpy().astype(np.float32))
                val_logits_by_epoch.append(ep_val)

    final_val = val_logits_by_epoch[-1] if val_logits_by_epoch else []
    mdl.eval()
    return final_val, val_logits_by_epoch, mdl


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train Stage-2 Causal GRU Meta-Stacker."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=list(DEFAULT_CHECKPOINTS),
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    ckpt_paths = [
        ROOT / p if not pathlib.Path(p).is_absolute() else pathlib.Path(p)
        for p in args.checkpoints
    ]
    n_models = len(ckpt_paths)
    if args.weights is not None:
        raw_w = [float(w) for w in args.weights]
    elif tuple(args.checkpoints) == DEFAULT_CHECKPOINTS:
        raw_w = list(DEFAULT_WEIGHTS)
    else:
        raw_w = [1.0 / float(n_models)] * n_models
    w_sum = sum(raw_w)
    weights = tuple(w / w_sum for w in raw_w)

    cache_dir = (
        ROOT / args.cache_dir
        if not pathlib.Path(args.cache_dir).is_absolute()
        else pathlib.Path(args.cache_dir)
    )
    device = runtime.resolve_device(args.device)

    exps = [ensemble_cache.peek_checkpoint_experiment(p) for p in ckpt_paths]
    model_families = tuple(exp.model.model_type for exp in exps)
    ref_exp = copy.deepcopy(exps[0])
    ref_exp.dataset.lazy_audio_cache_size = 1
    ref_charts = datasets.load_selection_split(ref_exp.dataset, split="val")
    chart_sig = ensemble_cache.chart_keys_signature(ref_charts)

    per_model_charts: list[list[np.ndarray]] = []
    for ckpt_p in ckpt_paths:
        c_path, arrs = _find_cached_k4_logits(ckpt_p, cache_dir, ref_charts, chart_sig)
        print(f"Loaded cache: {c_path.name} ({len(arrs)} charts)")
        per_model_charts.append(arrs)

    print(
        f"Building causal Top-{args.top_k} meta features over {len(ref_charts)} charts "
        f"(models={n_models}, device={device})..."
    )
    items: list[dict[str, Any]] = []
    for c_idx, ch in enumerate(ref_charts):
        m_list = [per_model_charts[m_i][c_idx] for m_i in range(n_models)]
        top_idx, base_lp_k, cand_xf, step_xf, cand_valid, base_lp_full = (
            meta_stacker.build_chart_cand_features(
                m_list,
                ch,
                weights=weights,
                model_families=model_families,
                top_k=args.top_k,
                scores_are_logits=True,
            )
        )
        items.append(
            {
                "chart_idx": c_idx,
                "song_key": ch.song_key,
                "top_idx": top_idx,
                "base_lp_topk": base_lp_k,
                "cand_xf": cand_xf,
                "step_xf": step_xf,
                "cand_valid": cand_valid,
                "base_lp_full": base_lp_full,
                "targets": np.asarray(ch.arrow_codes, dtype=np.int64),
            }
        )

    base_logits_all = np.concatenate([it["base_lp_full"] for it in items], axis=0)
    targets_all = np.concatenate([it["targets"] for it in items], axis=0)
    base_metrics = _compute_metrics_from_logits(base_logits_all, targets_all)
    print(
        f"[Static 6-Model Weighted Base] NLL={base_metrics['nll']:.6f} "
        f"PPL={base_metrics['ppl']:.3f} Top1={base_metrics['top1_acc']:.6f} "
        f"Macro={base_metrics['macro_acc']:.6f} Hold={base_metrics['hold_acc']:.6f} "
        f"Jump={base_metrics['jump_acc']:.6f} ECE={base_metrics['ece']:.6f}"
    )

    unique_songs = sorted({str(it["song_key"]) for it in items})
    song_to_fold = {sk: idx % int(args.folds) for idx, sk in enumerate(unique_songs)}
    for it in items:
        it["fold"] = song_to_fold[str(it["song_key"])]

    oof_by_epoch: list[list[np.ndarray | None]] = [
        [None] * len(items) for _ in range(int(args.epochs))
    ]
    for fold_idx in range(int(args.folds)):
        tr_items = [it for it in items if it["fold"] != fold_idx]
        va_items = [it for it in items if it["fold"] == fold_idx]
        _, ep_va_list, _ = _train_and_eval_fold(
            tr_items,
            va_items,
            n_models=n_models,
            top_k=args.top_k,
            seq_dim=args.seq_dim,
            model_families=model_families,
            weights=weights,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            batch_charts=args.batch_charts,
            seed=int(args.seed) + fold_idx * 50,
            device=device,
        )
        for ep_i, ep_va in enumerate(ep_va_list):
            for local_i, it in enumerate(va_items):
                oof_by_epoch[ep_i][it["chart_idx"]] = ep_va[local_i]

    best_ep = 1
    best_nll = float("inf")
    best_metrics: dict[str, float] = {}
    for ep_i in range(int(args.epochs)):
        ep_arr = np.concatenate(
            [arr for arr in oof_by_epoch[ep_i] if arr is not None], axis=0
        )
        m = _compute_metrics_from_logits(ep_arr, targets_all)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_ep = ep_i + 1
            best_metrics = m
        if (ep_i + 1) in (1, 5, 10, 15, 20, args.epochs) or (ep_i + 1) == best_ep:
            print(
                f"  epoch {ep_i + 1:2d}/{args.epochs}: OOF NLL={m['nll']:.6f} "
                f"Top1={m['top1_acc']:.6f} Macro={m['macro_acc']:.6f} "
                f"Hold={m['hold_acc']:.6f} Jump={m['jump_acc']:.6f} ECE={m['ece']:.6f}"
            )

    delta_nll = best_metrics["nll"] - base_metrics["nll"]
    print(
        f"[5-Fold Song-CV Best @ ep={best_ep}] NLL={best_metrics['nll']:.6f} "
        f"({delta_nll:+.6f} vs base), PPL={best_metrics['ppl']:.3f}, "
        f"Top1={best_metrics['top1_acc']:.6f}, Macro={best_metrics['macro_acc']:.6f}, "
        f"Hold={best_metrics['hold_acc']:.6f}, Jump={best_metrics['jump_acc']:.6f}, "
        f"ECE={best_metrics['ece']:.6f}"
    )

    # Fit final inference model over all 94 charts for OOF-selected best_ep epochs.
    _, _, final_mdl = _train_and_eval_fold(
        items,
        [],
        n_models=n_models,
        top_k=args.top_k,
        seq_dim=args.seq_dim,
        model_families=model_families,
        weights=weights,
        epochs=best_ep,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        batch_charts=args.batch_charts,
        seed=int(args.seed),
        device=device,
    )
    out_ckpt = (
        ROOT / args.output_checkpoint
        if not pathlib.Path(args.output_checkpoint).is_absolute()
        else pathlib.Path(args.output_checkpoint)
    )
    saved_path = meta_stacker.save_meta_stacker_checkpoint(
        out_ckpt,
        final_mdl,
        extra={
            "checkpoints": list(args.checkpoints),
            "best_epoch": int(best_ep),
            "base_metrics": base_metrics,
            "oof_metrics": best_metrics,
        },
    )
    report_path = (
        ROOT / args.output_report
        if not pathlib.Path(args.output_report).is_absolute()
        else pathlib.Path(args.output_report)
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "best_epoch": best_ep,
                "base_metrics": base_metrics,
                "oof_metrics": best_metrics,
                "delta_nll": delta_nll,
                "alpha": float(final_mdl.alpha.item()),
                "checkpoint": str(saved_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Saved meta-stacker checkpoint to {saved_path} "
        f"(alpha={float(final_mdl.alpha.item()):.4f}) and report to {report_path}"
    )


if __name__ == "__main__":
    main()
