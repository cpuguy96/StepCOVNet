#!/usr/bin/env python3
"""Print or export a ranked scoreboard of Stage-2 step selection runs.

Usage:
    python scripts/selection_scoreboard.py --filter fraxtil
    python scripts/selection_scoreboard.py --sort hold_acc --format json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import sys
import typing

REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_ROOTS: tuple[str, ...] = ("experiments/colab",)
VALID_SORT_KEYS: tuple[str, ...] = (
    "micro_top1",
    "macro_top1",
    "loss",
    "ppl",
    "hold_acc",
    "jump_acc",
    "fr_viol",
    "started_utc",
    "run_name",
)


@dataclasses.dataclass(frozen=True)
class SelectionScoreboardRow:
    """Normalized summary of one Stage-2 selection evaluation JSON file.

    Attributes:
        run_name: Run directory basename.
        run_dir: POSIX path to the run directory.
        eval_file: Evaluation JSON filename inside ``run_dir``.
        ckpt: Checkpoint label (for example ``"best"``, ``"best_acc"``, ``"last"``).
        model_type: Model architecture identifier (for example ``"itgpt_transformer"``).
        audio_feature_type: Audio representation (``"none"``, ``"mel"``, ``"mert"``).
        epoch: Checkpoint epoch when recorded in ``checkpoint_extra``.
        micro_top1: Step-pooled micro Top-1 accuracy.
        macro_top1: Chart-averaged macro Top-1 accuracy.
        loss: Micro cross-entropy validation loss.
        ppl: Micro perplexity.
        hold_acc: Micro hold-step Top-1 accuracy when available.
        jump_acc: Micro jump-step Top-1 accuracy when available.
        shuf_top1_drop: Shuffle grounding delta on micro Top-1 accuracy.
        shuf_hold_drop: Shuffle grounding delta on micro hold accuracy.
        fr_viol: Free-run chart validity violation count when evaluated.
        dist_match: Arrow distribution match ``1 - JSD``.
        kind_match: Note-kind distribution match ``1 - JSD``.
        started_utc: ISO-8601 start timestamp from ``run_meta.json`` when present.
        n_charts: Evaluated validation chart count.
        n_steps: Evaluated validation step count.
    """

    run_name: str
    run_dir: str
    eval_file: str
    ckpt: str
    model_type: str
    audio_feature_type: str
    epoch: int | None
    micro_top1: float
    macro_top1: float
    loss: float
    ppl: float
    hold_acc: float | None = None
    jump_acc: float | None = None
    shuf_top1_drop: float | None = None
    shuf_hold_drop: float | None = None
    fr_viol: int | None = None
    dist_match: float | None = None
    kind_match: float | None = None
    started_utc: str = ""
    n_charts: int = 0
    n_steps: int = 0

    def as_dict(self) -> dict[str, object]:
        """Serialize scoreboard row to a JSON-compatible dictionary.

        Returns:
            Dictionary of all row fields.
        """
        return dataclasses.asdict(self)


def _read_json(path: pathlib.Path) -> dict[str, typing.Any] | None:
    """Load a JSON object from ``path``, returning ``None`` on bad or missing files.

    Args:
        path: Candidate JSON file path.

    Returns:
        Parsed dictionary or ``None``.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _as_float(value: object) -> float | None:
    """Convert a finite numeric JSON value to ``float`` or return ``None``.

    Args:
        value: Raw JSON value.

    Returns:
        Finite float or ``None``.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return None


def _as_int_like(value: object) -> int | None:
    """Convert an integer or finite numeric count to ``int`` or return ``None``.

    Args:
        value: Raw JSON value.

    Returns:
        Integer value or ``None``.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(round(value))
    return None


def _infer_ckpt_label(data: dict[str, typing.Any], eval_path: pathlib.Path) -> str:
    """Derive checkpoint label from ``checkpoint`` path or eval filename.

    Args:
        data: Parsed evaluation JSON dictionary.
        eval_path: Evaluation JSON file path.

    Returns:
        Short checkpoint label such as ``"best"`` or ``"best_acc"``.
    """
    ckpt_raw = str(data.get("checkpoint", "")).strip()
    if ckpt_raw:
        stem = pathlib.PurePosixPath(ckpt_raw.replace("\\", "/")).stem
        if stem:
            return stem
    stem = eval_path.stem
    if stem.startswith("eval_val_"):
        suffix = stem[len("eval_val_") :]
        if suffix:
            return suffix
    return stem


def _parse_eval_row(
    eval_path: pathlib.Path,
    *,
    started_utc: str,
) -> SelectionScoreboardRow | None:
    """Parse one Stage-2 ``eval_val_*.json`` file into a scoreboard row.

    Args:
        eval_path: Candidate ``eval_val_*.json`` file path.
        started_utc: Timestamp string from ``run_meta.json``.

    Returns:
        Parsed :class:`SelectionScoreboardRow`, or ``None`` if not a selection eval.
    """
    data = _read_json(eval_path)
    if data is None:
        return None
    eval_block = data.get("eval")
    if not isinstance(eval_block, dict):
        return None
    micro = eval_block.get("micro")
    macro = eval_block.get("macro")
    if not isinstance(micro, dict):
        return None

    micro_top1 = _as_float(micro.get("top1_acc"))
    loss = _as_float(micro.get("loss"))
    if micro_top1 is None or loss is None:
        return None

    macro_top1 = _as_float(macro.get("top1_acc")) if isinstance(macro, dict) else None
    if macro_top1 is None:
        macro_top1 = 0.0
    ppl = _as_float(micro.get("ppl"))
    if ppl is None:
        ppl = float(math.exp(min(loss, 20.0)))

    shuf_top1_drop: float | None = None
    shuf_hold_drop: float | None = None
    grounding = data.get("grounding")
    if isinstance(grounding, dict):
        deltas = grounding.get("deltas")
        if isinstance(deltas, dict):
            shuf_top1_drop = _as_float(deltas.get("top1_drop_shuffle"))
            shuf_hold_drop = _as_float(deltas.get("hold_acc_drop_shuffle"))

    freerun = data.get("freerun_unconstrained")
    if not isinstance(freerun, dict):
        freerun = data.get("freerun_constrained")
    fr_viol: int | None = None
    dist_match: float | None = None
    kind_match: float | None = None
    if isinstance(freerun, dict):
        fr_viol = _as_int_like(freerun.get("n_violations"))
        dist_match = _as_float(freerun.get("arrow_dist_match"))
        kind_match = _as_float(freerun.get("note_kind_dist_match"))
    if dist_match is None:
        dist_match = _as_float(micro.get("arrow_dist_match"))
    if kind_match is None:
        kind_match = _as_float(micro.get("note_kind_dist_match"))

    extra = data.get("checkpoint_extra")
    epoch = _as_int_like(extra.get("epoch")) if isinstance(extra, dict) else None
    run_dir = eval_path.parent
    return SelectionScoreboardRow(
        run_name=run_dir.name,
        run_dir=run_dir.as_posix(),
        eval_file=eval_path.name,
        ckpt=_infer_ckpt_label(data, eval_path),
        model_type=str(data.get("model_type", "")),
        audio_feature_type=str(data.get("audio_feature_type", "")),
        epoch=epoch,
        micro_top1=micro_top1,
        macro_top1=macro_top1,
        loss=loss,
        ppl=ppl,
        hold_acc=_as_float(micro.get("hold_acc")),
        jump_acc=_as_float(micro.get("jump_acc")),
        shuf_top1_drop=shuf_top1_drop,
        shuf_hold_drop=shuf_hold_drop,
        fr_viol=fr_viol,
        dist_match=dist_match,
        kind_match=kind_match,
        started_utc=started_utc,
        n_charts=_as_int_like(micro.get("n_charts")) or 0,
        n_steps=_as_int_like(micro.get("n_steps")) or 0,
    )


def _read_run_timestamp(run_dir: pathlib.Path) -> str:
    """Extract an ISO timestamp from ``run_meta.json`` when present.

    Args:
        run_dir: Run artifact directory.

    Returns:
        Timestamp string, or ``""`` if unavailable.
    """
    meta = _read_json(run_dir / "run_meta.json")
    if meta is None:
        return ""
    for key in ("started_utc", "finished_utc", "timestamp"):
        val = str(meta.get(key, "")).strip()
        if val:
            return val
    return ""


def scan_runs(
    roots: typing.Sequence[str | pathlib.Path],
    *,
    name_filter: str = "",
    ckpt_filter: str = "",
) -> list[SelectionScoreboardRow]:
    """Scan ``roots/*/eval_val_*.json`` for Stage-2 selection evaluations.

    Args:
        roots: Parent directories containing per-run subdirectories.
        name_filter: Optional case-insensitive substring filter on ``run_name``.
        ckpt_filter: Optional case-insensitive exact checkpoint label filter.

    Returns:
        List of discovered :class:`SelectionScoreboardRow` records.
    """
    needle = name_filter.lower().strip()
    ckpt_needle = ckpt_filter.lower().strip()
    rows: list[SelectionScoreboardRow] = []
    ts_cache: dict[pathlib.Path, str] = {}

    for raw_root in roots:
        root = pathlib.Path(raw_root)
        if not root.is_dir():
            continue
        for eval_path in sorted(root.glob("*/eval_val_*.json")):
            run_dir = eval_path.parent
            if needle and needle not in run_dir.name.lower():
                continue
            if run_dir not in ts_cache:
                ts_cache[run_dir] = _read_run_timestamp(run_dir)
            row = _parse_eval_row(eval_path, started_utc=ts_cache[run_dir])
            if row is None:
                continue
            if ckpt_needle and row.ckpt.lower() != ckpt_needle:
                continue
            rows.append(row)
    return rows


def rank_rows(
    rows: typing.Sequence[SelectionScoreboardRow],
    *,
    sort_by: str = "micro_top1",
) -> list[SelectionScoreboardRow]:
    """Return scoreboard rows sorted according to ``sort_by``.

    Args:
        rows: Unordered selection scoreboard rows.
        sort_by: Sort key from :data:`VALID_SORT_KEYS`.

    Returns:
        Sorted list of :class:`SelectionScoreboardRow`.

    Raises:
        ValueError: If ``sort_by`` is not in :data:`VALID_SORT_KEYS`.
    """
    if sort_by not in VALID_SORT_KEYS:
        raise ValueError(
            f"unsupported sort_by {sort_by!r}; expected one of {VALID_SORT_KEYS}"
        )
    if sort_by == "run_name":
        return sorted(rows, key=lambda r: (r.run_name.lower(), r.ckpt, -r.micro_top1))
    if sort_by == "loss":
        return sorted(rows, key=lambda r: (r.loss, -r.micro_top1))
    if sort_by == "ppl":
        return sorted(rows, key=lambda r: (r.ppl, -r.micro_top1))
    if sort_by == "fr_viol":
        return sorted(
            rows,
            key=lambda r: (
                r.fr_viol is None,
                r.fr_viol if r.fr_viol is not None else 10**12,
                -r.micro_top1,
            ),
        )
    if sort_by == "started_utc":
        return sorted(
            rows,
            key=lambda r: (r.started_utc != "", r.started_utc, r.micro_top1),
            reverse=True,
        )
    if sort_by == "macro_top1":
        return sorted(rows, key=lambda r: (r.macro_top1, r.micro_top1), reverse=True)
    if sort_by == "hold_acc":
        return sorted(
            rows,
            key=lambda r: (
                r.hold_acc is not None,
                r.hold_acc if r.hold_acc is not None else -1.0,
                r.micro_top1,
            ),
            reverse=True,
        )
    if sort_by == "jump_acc":
        return sorted(
            rows,
            key=lambda r: (
                r.jump_acc is not None,
                r.jump_acc if r.jump_acc is not None else -1.0,
                r.micro_top1,
            ),
            reverse=True,
        )
    return sorted(rows, key=lambda r: (r.micro_top1, -r.loss), reverse=True)


def plateau_summary(
    rows: typing.Sequence[SelectionScoreboardRow],
    *,
    window: int = 5,
    tolerance: float = 1e-6,
) -> dict[str, object]:
    """Compute chronological plateau diagnostics across timestamped runs.

    Groups rows by ``run_dir`` so multiple checkpoints of the same run count as
    one chronological run. Triggers ``plateau=True`` when more than ``window``
    timestamped runs exist and the last ``window`` runs fail to exceed the prior
    peak on both ``micro_top1`` and ``hold_acc``.

    Args:
        rows: Candidate selection scoreboard rows.
        window: Trailing chronological run window size.
        tolerance: Minimum gain above prior peak required to reset the plateau.

    Returns:
        Dictionary summarizing plateau state and prior vs. recent peak scores.
    """
    by_run: dict[str, dict[str, typing.Any]] = {}
    for row in rows:
        if not row.started_utc:
            continue
        entry = by_run.get(row.run_dir)
        if entry is None:
            by_run[row.run_dir] = {
                "started_utc": row.started_utc,
                "run_name": row.run_name,
                "micro_top1": row.micro_top1,
                "hold_acc": row.hold_acc,
            }
        else:
            entry["micro_top1"] = max(float(entry["micro_top1"]), row.micro_top1)
            if row.hold_acc is not None:
                prev_hold = entry["hold_acc"]
                entry["hold_acc"] = (
                    row.hold_acc
                    if prev_hold is None
                    else max(float(prev_hold), row.hold_acc)
                )

    timed = sorted(
        by_run.values(), key=lambda item: (item["started_utc"], item["run_name"])
    )
    n_timed = len(timed)
    if window <= 0 or n_timed <= window:
        return {
            "plateau": False,
            "window": window,
            "n_timed_runs": n_timed,
            "prior_peak_micro_top1": None,
            "recent_peak_micro_top1": None,
            "prior_peak_hold_acc": None,
            "recent_peak_hold_acc": None,
        }

    prior = timed[:-window]
    recent = timed[-window:]
    prior_top1 = max(float(r["micro_top1"]) for r in prior)
    recent_top1 = max(float(r["micro_top1"]) for r in recent)
    beats_top1 = (recent_top1 - prior_top1) > tolerance

    prior_holds = [float(r["hold_acc"]) for r in prior if r["hold_acc"] is not None]
    recent_holds = [float(r["hold_acc"]) for r in recent if r["hold_acc"] is not None]
    prior_hold = max(prior_holds) if prior_holds else None
    recent_hold = max(recent_holds) if recent_holds else None
    beats_hold = (
        prior_hold is not None
        and recent_hold is not None
        and (recent_hold - prior_hold) > tolerance
    )

    return {
        "plateau": not (beats_top1 or beats_hold),
        "window": window,
        "n_timed_runs": n_timed,
        "prior_peak_micro_top1": prior_top1,
        "recent_peak_micro_top1": recent_top1,
        "prior_peak_hold_acc": prior_hold,
        "recent_peak_hold_acc": recent_hold,
    }


def detect_plateau(
    rows: typing.Sequence[SelectionScoreboardRow],
    *,
    window: int = 5,
    tolerance: float = 1e-6,
) -> bool:
    """Return True if the last ``window`` timestamped runs failed to beat peak.

    Args:
        rows: Candidate selection scoreboard rows.
        window: Trailing chronological run window size.
        tolerance: Minimum gain above prior peak required to reset the plateau.

    Returns:
        True when neither ``micro_top1`` nor ``hold_acc`` beat its prior peak.
    """
    return bool(plateau_summary(rows, window=window, tolerance=tolerance)["plateau"])


def _fmt_opt(value: float | None, *, digits: int = 4) -> str:
    """Format an optional float or return ``"—"``.

    Args:
        value: Optional numeric score.
        digits: Decimal places to print.

    Returns:
        Formatted string.
    """
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _fmt_pair(
    first: float | None,
    second: float | None,
    *,
    digits: int = 3,
    signed: bool = False,
) -> str:
    """Format a ``first/second`` metric pair or return ``"—"`` when both absent.

    Args:
        first: First optional float.
        second: Second optional float.
        digits: Decimal places per value.
        signed: Whether to prefix positive values with ``+``.

    Returns:
        Formatted pair string.
    """
    if first is None and second is None:
        return "—"
    fmt = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    a = fmt.format(first) if first is not None else "—"
    b = fmt.format(second) if second is not None else "—"
    return f"{a}/{b}"


def format_markdown_table(
    rows: typing.Sequence[SelectionScoreboardRow],
    *,
    top_k: int = 0,
    plateau_window: int = 5,
) -> str:
    """Render ranked selection scoreboard rows as a GitHub-flavored markdown table.

    Args:
        rows: Pre-ranked selection scoreboard rows.
        top_k: Maximum rows to include (0 = all).
        plateau_window: Trailing run window for plateau alerting.

    Returns:
        Markdown table string (with plateau alert if triggered).
    """
    if not rows:
        return "_No matching Stage-2 selection evaluation runs found._"

    visible = list(rows[:top_k]) if top_k > 0 else list(rows)
    header = (
        "| Run | Ckpt | Micro Top-1 | Macro Top-1 | Loss/PPL | HoldAcc "
        "| JumpAcc | Δshuf Top-1/Hold | FR viol | dist/kind |"
    )
    sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for row in visible:
        loss_ppl = f"{row.loss:.4f}/{row.ppl:.2f}"
        shuf = _fmt_pair(row.shuf_top1_drop, row.shuf_hold_drop, digits=3, signed=True)
        fr_viol = str(row.fr_viol) if row.fr_viol is not None else "—"
        dist_kind = _fmt_pair(row.dist_match, row.kind_match, digits=3, signed=False)
        lines.append(
            f"| `{row.run_name}` | {row.ckpt} | {row.micro_top1:.4f} "
            f"| {row.macro_top1:.4f} | {loss_ppl} | {_fmt_opt(row.hold_acc)} "
            f"| {_fmt_opt(row.jump_acc)} | {shuf} | {fr_viol} | {dist_kind} |"
        )

    summary = plateau_summary(rows, window=plateau_window)
    if summary["plateau"]:
        prior_t1 = summary["prior_peak_micro_top1"]
        recent_t1 = summary["recent_peak_micro_top1"]
        prior_h = summary["prior_peak_hold_acc"]
        recent_h = summary["recent_peak_hold_acc"]
        hold_note = (
            f", HoldAcc recent {recent_h:.4f} <= peak {prior_h:.4f}"
            if isinstance(prior_h, float) and isinstance(recent_h, float)
            else ""
        )
        lines.append("")
        lines.append(
            f"> **Plateau alert:** Last {plateau_window} timestamped runs failed to "
            f"beat peak Micro Top-1 (recent {recent_t1:.4f} <= peak {prior_t1:.4f}"
            f"{hold_note}) — pivot architecture or loss hypothesis."
        )
    return "\n".join(lines)


def _resolve_roots(raw_roots: typing.Sequence[str]) -> list[pathlib.Path]:
    """Resolve relative search root paths against the repository root.

    Args:
        raw_roots: CLI root directory strings.

    Returns:
        List of resolved :class:`pathlib.Path` directories.
    """
    resolved: list[pathlib.Path] = []
    for raw in raw_roots:
        path = pathlib.Path(raw)
        if not path.is_absolute():
            path = REPO / path
        resolved.append(path)
    return resolved


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Stage-2 selection scoreboard.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Rank Stage-2 step selection runs from experiments/colab/*/eval_val_*.json.",
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        default=list(DEFAULT_SEARCH_ROOTS),
        help="Run parent directories to scan (default: experiments/colab).",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Case-insensitive substring filter on run directory name.",
    )
    parser.add_argument(
        "--ckpt",
        default="",
        help="Optional exact checkpoint label filter (e.g. best, best_acc, last).",
    )
    parser.add_argument(
        "--sort",
        choices=VALID_SORT_KEYS,
        default="micro_top1",
        help="Ranking column (default: micro_top1).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=0,
        help="Maximum rows to output (0 = all).",
    )
    parser.add_argument(
        "--plateau-window",
        type=int,
        default=5,
        help="Trailing timestamped runs checked for plateau alert (default: 5).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "jsonl"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional file path to write output in addition to printing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Scan selection evaluation directories and print a ranked scoreboard.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    roots = _resolve_roots(args.roots)
    rows = scan_runs(roots, name_filter=args.filter, ckpt_filter=args.ckpt)
    ranked = rank_rows(rows, sort_by=args.sort)
    visible = ranked[: args.top] if args.top > 0 else ranked

    if args.format == "json":
        text = json.dumps(
            {
                "plateau": plateau_summary(ranked, window=args.plateau_window),
                "runs": [row.as_dict() for row in visible],
            },
            indent=2,
        )
    elif args.format == "jsonl":
        text = "\n".join(json.dumps(row.as_dict()) for row in visible)
    else:
        text = format_markdown_table(
            ranked,
            top_k=args.top,
            plateau_window=args.plateau_window,
        )

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")
    print(text)
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
