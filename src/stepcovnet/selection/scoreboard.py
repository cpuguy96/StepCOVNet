"""Scan, rank, and plateau-check Stage-2 step selection evaluation runs."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import typing

from stepcovnet.stage1 import scoreboard as itgpt_scoreboard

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
    """Normalized summary of one Stage-2 selection evaluation JSON file."""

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
        """Serialize scoreboard row to a JSON-compatible dictionary."""
        return dataclasses.asdict(self)


def _as_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return None


def _as_int_like(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(round(value))
    return None


def _infer_ckpt_label(data: dict[str, typing.Any], eval_path: pathlib.Path) -> str:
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
    data = itgpt_scoreboard._read_json(eval_path)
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
    meta = itgpt_scoreboard._read_json(run_dir / "run_meta.json")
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
    """Scan ``roots/*/eval_val_*.json`` for Stage-2 selection evaluations."""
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
    """Return scoreboard rows sorted according to ``sort_by``."""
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
    """Compute chronological plateau diagnostics across timestamped runs."""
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
    """Return True if the last ``window`` timestamped runs failed to beat peak."""
    return bool(plateau_summary(rows, window=window, tolerance=tolerance)["plateau"])


def _fmt_opt(value: float | None, *, digits: int = 4) -> str:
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
    """Render ranked selection scoreboard rows as a GitHub-flavored markdown table."""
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


__all__ = [
    "DEFAULT_SEARCH_ROOTS",
    "SelectionScoreboardRow",
    "VALID_SORT_KEYS",
    "detect_plateau",
    "format_markdown_table",
    "plateau_summary",
    "rank_rows",
    "scan_runs",
]
