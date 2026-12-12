"""Console report formatting and JSON persistence for selection ensemble eval."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from stepcovnet.selection.ensemble import runner


def write_report_json(report: dict[str, Any], output_json: str) -> None:
    """Write ``report`` as formatted JSON when ``output_json`` is non-empty."""
    if not output_json:
        return
    out_path = pathlib.Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


def print_ensemble_report(report: dict[str, Any]) -> None:
    """Print structured selection ensemble evaluation summaries to stdout."""
    if report.get("cache_logits_only"):
        print(
            f"[selection ensemble] cache_logits_only dir={report['logits_cache_dir']} "
            f"split={report['split']} charts={report['n_charts']} "
            f"written={report['n_cached_written']} hits={report['n_cached_hits']}",
            flush=True,
        )
        return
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


__all__ = [
    "print_ensemble_report",
    "write_report_json",
]
