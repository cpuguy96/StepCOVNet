"""Checkpoint fingerprinting, model evaluation runner, and report printing."""

from __future__ import annotations

import copy
import hashlib
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, datasets, eval_scoring, evaluation
from stepcovnet.stage2.models.families import gla as gla_model


def state_dict_fingerprint(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute SHA-256 fingerprint over sorted state_dict keys, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().contiguous()
        h.update(f"{key}|{tuple(t.shape)}|{t.dtype}\n".encode())
        # Flatten before uint8 view so 0-D scalar tensors/buffers hash cleanly.
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def maybe_compile_eval_model(
    model: torch.nn.Module,
    device: torch.device,
    *,
    enable: bool,
) -> torch.nn.Module:
    """Compile ``model`` for CUDA evaluation via ``dynamic=True`` with eager fallback."""
    if not enable or device.type != "cuda":
        return model
    if isinstance(
        model, (gla_model.GlaHybridSelectionModel, gla_model.K4StreamGlaSelectionModel)
    ):
        kind = "DeltaNet" if getattr(model, "use_deltanet", False) else "GLA"
        print(
            f"[selection eval] Skipping dynamic torch.compile for {kind} model on CUDA "
            "(avoids n_chunks unroll recompiles; using eager).",
            flush=True,
        )
        return model
    try:
        return runtime.compile_for_device(model, device, enable=True, dynamic=True)
    except (RuntimeError, TypeError) as exc:
        print(
            f"[WARN] eval torch.compile failed on {device}; "
            f"falling back to eager ({exc})",
            flush=True,
        )
        return model


def evaluate_loaded_model(
    model: torch.nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    checkpoint_label: str,
    checkpoint_extra: dict[str, Any],
    split: str,
    device: torch.device,
    seed: int,
    precision: str | None,
    diagnose_grounding: bool,
    diagnose_freerun: bool,
    freerun_batch_size: int,
    freerun_greedy: bool,
    freerun_rep_penalty: float,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    corpus_breakdown: bool,
    corpora: Sequence[str] | None = None,
    freerun_model: torch.nn.Module | None = None,
    freerun_hold_chain_penalty: float = 3.0,
    freerun_streak_penalty: float = 1.5,
    freerun_hold_dur_decode_weight: float = 0.0,
    full_left_context: bool = False,
) -> dict[str, Any]:
    """Run requested eval passes once on ``model`` + ``charts``."""
    report: dict[str, Any] = {
        "checkpoint": checkpoint_label,
        "model_type": experiment.model.model_type,
        "audio_feature_type": experiment.dataset.audio_feature_type,
        "split": split,
        "checkpoint_extra": checkpoint_extra,
    }

    eval_logits: list[np.ndarray] | None = None
    grounding_logits: dict[str, list[np.ndarray]] | None = None
    k4_logits: list[np.ndarray] | None = None
    fr_unc_codes: list[np.ndarray] | None = None
    fr_con_codes: list[np.ndarray] | None = None

    is_exact_k4 = experiment.model.model_type in constants.EXACT_K4_MODEL_TYPES
    eff_ddcl_target_steps = evaluation.resolve_effective_ddcl_target_steps(
        0, experiment, device
    )

    def _run_grounding(
        precomputed_none: dict[str, Any] | None = None,
        precomputed_none_logits: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        nonlocal grounding_logits
        if not corpus_breakdown:
            return evaluation.diagnose_selection_grounding(
                model,
                charts,
                experiment,
                device=device,
                seed=seed,
                precision=precision,
                precomputed_none=precomputed_none,
                ddcl_target_steps=eff_ddcl_target_steps,
                full_left_context=full_left_context,
            )
        grounding_logits = {}
        if precomputed_none_logits is not None:
            grounding_logits[constants.GROUNDING_NONE] = precomputed_none_logits
        orig_eval_charts = evaluation.evaluate_selection_charts

        def _capturing_eval_charts(*args: Any, **kwargs: Any) -> dict[str, Any]:
            mode = str(kwargs.get("audio_corruption", constants.GROUNDING_NONE))
            res, aligned = eval_scoring.run_and_capture_teacher_logits(
                charts, lambda: orig_eval_charts(*args, **kwargs)
            )
            assert grounding_logits is not None
            grounding_logits[mode] = aligned
            return res

        evaluation.evaluate_selection_charts = _capturing_eval_charts
        try:
            return evaluation.diagnose_selection_grounding(
                model,
                charts,
                experiment,
                device=device,
                seed=seed,
                precision=precision,
                precomputed_none=precomputed_none,
                ddcl_target_steps=eff_ddcl_target_steps,
                full_left_context=full_left_context,
            )
        finally:
            evaluation.evaluate_selection_charts = orig_eval_charts

    if k4_tta and not is_exact_k4:
        k4_rep, m0_rep, cap_k4, cap_m0 = evaluation.evaluate_selection_charts_k4_and_m0(
            model,
            charts,
            experiment,
            device=device,
            seed=seed,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=bool(k4_tta_keep_step0),
            precision=precision,
            capture_logits=corpus_breakdown,
            ddcl_target_steps=eff_ddcl_target_steps,
            full_left_context=full_left_context,
        )
        report["eval"] = m0_rep
        report["k4_tta"] = k4_rep
        eval_logits = cap_m0
        k4_logits = cap_k4
        if diagnose_grounding:
            report["grounding"] = _run_grounding(
                precomputed_none=m0_rep,
                precomputed_none_logits=cap_m0,
            )
    else:
        if diagnose_grounding:
            grounding = _run_grounding()
            report["eval"] = grounding["modes"][constants.GROUNDING_NONE]
            report["grounding"] = grounding
        elif corpus_breakdown:
            report["eval"], eval_logits = eval_scoring.run_and_capture_teacher_logits(
                charts,
                lambda: evaluation.evaluate_selection_charts(
                    model,
                    charts,
                    experiment,
                    device=device,
                    seed=seed,
                    precision=precision,
                    ddcl_target_steps=eff_ddcl_target_steps,
                    full_left_context=full_left_context,
                ),
            )
        else:
            report["eval"] = evaluation.evaluate_selection_charts(
                model,
                charts,
                experiment,
                device=device,
                seed=seed,
                precision=precision,
                ddcl_target_steps=eff_ddcl_target_steps,
                full_left_context=full_left_context,
            )

        if k4_tta:
            # Exact K4-equivariant families produce identical outputs across all 4 mirrors.
            report["k4_tta"] = copy.deepcopy(report["eval"])
            if corpus_breakdown:
                k4_logits = (
                    grounding_logits[constants.GROUNDING_NONE]
                    if grounding_logits is not None
                    else eval_logits
                )

    fr_model = freerun_model if freerun_model is not None else model
    if diagnose_freerun:
        if corpus_breakdown:
            report["freerun_unconstrained"], fr_unc_codes = (
                eval_scoring.run_and_capture_freerun_codes(
                    lambda: evaluation.evaluate_freerun_charts(
                        fr_model,
                        charts,
                        experiment,
                        device=device,
                        batch_size=freerun_batch_size,
                        greedy=freerun_greedy,
                        enforce_validity=False,
                        repetition_penalty_base=freerun_rep_penalty,
                        hold_chain_penalty=freerun_hold_chain_penalty,
                        streak_penalty=freerun_streak_penalty,
                        hold_dur_decode_weight=freerun_hold_dur_decode_weight,
                        seed=seed,
                        precision=precision,
                    )
                )
            )
            report["freerun_constrained"], fr_con_codes = (
                eval_scoring.run_and_capture_freerun_codes(
                    lambda: evaluation.evaluate_freerun_charts(
                        fr_model,
                        charts,
                        experiment,
                        device=device,
                        batch_size=freerun_batch_size,
                        greedy=freerun_greedy,
                        enforce_validity=True,
                        repetition_penalty_base=freerun_rep_penalty,
                        hold_chain_penalty=freerun_hold_chain_penalty,
                        streak_penalty=freerun_streak_penalty,
                        hold_dur_decode_weight=freerun_hold_dur_decode_weight,
                        seed=seed,
                        precision=precision,
                    )
                )
            )
        else:
            report["freerun_unconstrained"] = evaluation.evaluate_freerun_charts(
                fr_model,
                charts,
                experiment,
                device=device,
                batch_size=freerun_batch_size,
                greedy=freerun_greedy,
                enforce_validity=False,
                repetition_penalty_base=freerun_rep_penalty,
                hold_chain_penalty=freerun_hold_chain_penalty,
                streak_penalty=freerun_streak_penalty,
                hold_dur_decode_weight=freerun_hold_dur_decode_weight,
                seed=seed,
                precision=precision,
            )
            report["freerun_constrained"] = evaluation.evaluate_freerun_charts(
                fr_model,
                charts,
                experiment,
                device=device,
                batch_size=freerun_batch_size,
                greedy=freerun_greedy,
                enforce_validity=True,
                repetition_penalty_base=freerun_rep_penalty,
                hold_chain_penalty=freerun_hold_chain_penalty,
                streak_penalty=freerun_streak_penalty,
                hold_dur_decode_weight=freerun_hold_dur_decode_weight,
                seed=seed,
                precision=precision,
            )

    if corpus_breakdown:
        resolved_corpora = (
            list(corpora)
            if corpora is not None
            else eval_scoring.resolve_chart_corpora(charts, experiment.dataset)
        )
        report["corpus_breakdown"] = eval_scoring.build_corpus_breakdown(
            charts,
            resolved_corpora,
            grounding_logits=grounding_logits,
            eval_logits=eval_logits,
            k4_logits=k4_logits,
            freerun_unconstrained_codes=fr_unc_codes,
            freerun_constrained_codes=fr_con_codes,
        )

    if evaluation.model_has_roll_head(model):
        roll_rep = evaluation.evaluate_roll_head(
            model,
            charts,
            experiment,
            device=device,
            precision=precision,
            full_left_context=full_left_context,
        )
        if roll_rep is not None:
            report["roll_eval"] = roll_rep

    return report


def print_eval_report(
    report: dict[str, Any],
    *,
    k4_tta_blend_mode: str,
) -> None:
    """Print concise teacher-forced, K4-TTA, grounding, free-run, and corpus lines."""
    micro = report["eval"]["micro"]
    macro = report["eval"]["macro"]
    prefix = (
        f"[selection eval:{pathlib.Path(report['checkpoint']).name}] "
        if "aliased_from" in report or report.get("_multi")
        else "[selection eval] "
    )
    print(
        f"{prefix}{report['model_type']} ({report['audio_feature_type']}) "
        f"split={report['split']} charts={micro['n_charts']} steps={micro['n_steps']}\n"
        f"  MICRO: loss={micro['loss']:.4f} ppl={micro['ppl']:.3f} "
        f"top1={micro['top1_acc']:.4f} top2={micro['top2_acc']:.4f} "
        f"top3={micro['top3_acc']:.4f} top5={micro['top5_acc']:.4f} "
        f"step={micro['step_acc']:.4f} hold={micro['hold_acc']:.4f} "
        f"(start={micro['hold_start_acc']:.4f} end={micro['hold_end_acc']:.4f}) "
        f"single={micro['single_acc']:.4f} jump={micro['jump_acc']:.4f} "
        f"tf_val={micro['tf_hard_validity']:.4f} ({micro['tf_violations']} viol)\n"
        f"  MACRO: loss={macro['loss']:.4f} ppl={macro['ppl']:.3f} "
        f"top1={macro['top1_acc']:.4f} top2={macro['top2_acc']:.4f} "
        f"top3={macro['top3_acc']:.4f} step={macro['step_acc']:.4f} "
        f"hold={macro['hold_acc']:.4f}",
        flush=True,
    )
    if "roll_eval" in report:
        rr = report["roll_eval"]
        at50 = rr["at_0_5"]
        print(
            f"  ROLL: sustains={rr['n_sustain_panels']} rolls={rr['n_roll_panels']} "
            f"({100.0 * rr['roll_rate']:.2f}%) PR-AUC={rr['pr_auc']:.4f} "
            f"ROC-AUC={rr['roc_auc']:.4f} bce={rr['bce']:.4f} | "
            f"best_thr={rr['best_threshold']:.2f} F1={rr['best_f1']:.4f} "
            f"(P={rr['best_precision']:.4f} R={rr['best_recall']:.4f}) | "
            f"@0.50 F1={at50['f1']:.4f} (P={at50['precision']:.4f} R={at50['recall']:.4f})",
            flush=True,
        )
    if "k4_tta" in report:
        km = report["k4_tta"]["micro"]
        kM = report["k4_tta"]["macro"]
        print(
            f"[selection eval K4-TTA] blend={k4_tta_blend_mode} "
            f"MICRO: loss={km['loss']:.4f} ({km['loss'] - micro['loss']:+.4f}) "
            f"ppl={km['ppl']:.3f} top1={km['top1_acc']:.4f} "
            f"({km['top1_acc'] - micro['top1_acc']:+.4f}) "
            f"hold={km['hold_acc']:.4f} jump={km['jump_acc']:.4f} | "
            f"MACRO: loss={kM['loss']:.4f} top1={kM['top1_acc']:.4f} hold={kM['hold_acc']:.4f}",
            flush=True,
        )
    if "grounding" in report:
        d = report["grounding"]["deltas"]
        print(
            f"  GROUNDING: shuffle top1={d['top1_drop_shuffle']:+.4f} "
            f"hold={d['hold_acc_drop_shuffle']:+.4f} loss={d['loss_delta_shuffle']:+.4f} | "
            f"zeros top1={d['top1_drop_zeros']:+.4f} "
            f"hold={d['hold_acc_drop_zeros']:+.4f} loss={d['loss_delta_zeros']:+.4f}",
            flush=True,
        )
    if "freerun_unconstrained" in report:
        fu = report["freerun_unconstrained"]
        fc = report["freerun_constrained"]
        print(
            f"  FREERUN unconstrained: val={fu['hard_validity']:.4f} "
            f"({int(fu['n_violations'])} viol) dist={fu['arrow_dist_match']:.4f} "
            f"kind={fu['note_kind_dist_match']:.4f} "
            f"jack={fu['pred_fast_jack_rate']:.4f} (gt {fu['gt_fast_jack_rate']:.4f})\n"
            f"  FREERUN constrained:   val={fc['hard_validity']:.4f} "
            f"({int(fc['n_violations'])} viol) dist={fc['arrow_dist_match']:.4f} "
            f"kind={fc['note_kind_dist_match']:.4f} "
            f"jack={fc['pred_fast_jack_rate']:.4f} (gt {fc['gt_fast_jack_rate']:.4f})",
            flush=True,
        )
    if "corpus_breakdown" in report:
        for corpus_name, c_rep in report["corpus_breakdown"].items():
            cm = c_rep["eval"]["micro"]
            cM = c_rep["eval"]["macro"]
            parts = [
                f"  CORPUS[{corpus_name}] charts={cm['n_charts']} steps={cm['n_steps']} "
                f"loss={cm['loss']:.4f} top1={cm['top1_acc']:.4f} "
                f"macro={cM['top1_acc']:.4f} hold={cm['hold_acc']:.4f}"
            ]
            if "k4_tta" in c_rep:
                ck = c_rep["k4_tta"]["micro"]
                parts.append(f"K4={ck['loss']:.4f}/{ck['top1_acc']:.4f}")
            if "grounding" in c_rep:
                cd = c_rep["grounding"]["deltas"]
                parts.append(
                    f"shuf={cd['top1_drop_shuffle']:+.4f}/{cd['hold_acc_drop_shuffle']:+.4f}"
                )
            if "freerun_constrained" in c_rep:
                cf = c_rep["freerun_constrained"]
                parts.append(
                    f"FRc={cf['hard_validity']:.4f}({int(cf['n_violations'])}v)"
                )
            print(" | ".join(parts), flush=True)


def output_json_paths_for_checkpoints(
    ckpt_list: Sequence[str], output_dir: pathlib.Path
) -> list[pathlib.Path]:
    """Build unique ``.json`` filenames inside ``output_dir`` for ``ckpt_list``."""
    stems = [pathlib.Path(p).stem for p in ckpt_list]
    if len(set(stems)) == len(stems):
        return [output_dir / f"{s}.json" for s in stems]
    return [output_dir / f"{idx}_{s}.json" for idx, s in enumerate(stems)]


__all__ = [
    "evaluate_loaded_model",
    "maybe_compile_eval_model",
    "output_json_paths_for_checkpoints",
    "print_eval_report",
    "state_dict_fingerprint",
]
