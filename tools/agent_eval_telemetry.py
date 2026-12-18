"""Telemetry normalization, transcript extraction, and efficiency diffing for agent evals."""

from __future__ import annotations

import collections
import datetime
import json
import os
import pathlib
import re
from typing import Any

EFFICIENCY_METRICS: tuple[str, ...] = (
    "turns",
    "tool_calls",
    "input_tokens",
    "output_tokens",
    "duration_ms",
)
INT_METRICS: frozenset[str] = frozenset(
    {"turns", "tool_calls", "input_tokens", "output_tokens", "cached_tokens"}
)
DEFAULT_TOKEN_TOLERANCE_PCT = 5.0
DEFAULT_DURATION_TOLERANCE_PCT = 10.0
DEFAULT_DURATION_TOLERANCE_MS = 100.0
DEFAULT_COUNT_TOLERANCE_PCT = 3.0
DEFAULT_EVAL_CONFIG_PATH = (
    pathlib.Path(__file__).resolve().parent.parent / "configs" / "agent_eval.json"
)
DEFAULT_GRADER_POLICY: dict[str, Any] = {
    "tier": "pro",
    "effort": "medium",
    "required_model_substrings": ["pro", "neon"],
    "forbidden_model_substrings": ["flash", "helium", "hydrogen", "lite", "mini"],
    "required_effort_substrings": [],
    "backend_defaults": {
        "gemini": "gemini-2.5-pro",
        "openai": "gpt-4o",
        "anthropic": "claude-3-5-sonnet-latest",
    },
}


def load_eval_config(
    config_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Load generic agent-eval model tier policy from ``configs/agent_eval.json``.

    Args:
        config_path: Optional override path to the JSON config file.

    Returns:
        Config dict merged with safe defaults when file or keys are absent.
    """
    path = config_path or DEFAULT_EVAL_CONFIG_PATH
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "candidate": {"tier": "flash", "effort": "high"},
        "grader": dict(DEFAULT_GRADER_POLICY),
    }
    if not path.is_file():
        return cfg
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return cfg
    if isinstance(loaded, dict):
        if isinstance(loaded.get("candidate"), dict):
            cfg["candidate"] = {**cfg["candidate"], **loaded["candidate"]}
        if isinstance(loaded.get("grader"), dict):
            cfg["grader"] = {**cfg["grader"], **loaded["grader"]}
    return cfg


def _has_token(text: str, token: str) -> bool:
    """Return True when ``token`` appears as a delimited segment inside ``text``."""
    return bool(
        re.search(
            rf"(?:^|[^a-z0-9]){re.escape(token.lower())}(?:$|[^a-z0-9])",
            text.lower(),
        )
    )


def resolve_pro_medium_model(
    available_models: list[str],
    *,
    config_path: pathlib.Path | None = None,
) -> str | None:
    """Select a Pro-tier medium-effort model dynamically from a live model list.

    Args:
        available_models: Live model IDs reported by a harness or API.
        config_path: Optional override path to ``configs/agent_eval.json``.

    Returns:
        First matching model ID satisfying the grader policy, or ``None``.
    """
    policy = load_eval_config(config_path)["grader"]
    req_family = [s.lower() for s in policy.get("required_model_substrings", [])]
    forb = [s.lower() for s in policy.get("forbidden_model_substrings", [])]
    req_effort = [s.lower() for s in policy.get("required_effort_substrings", [])]

    for model_id in available_models:
        low = model_id.strip().lower()
        if not low:
            continue
        if any(_has_token(low, bad) for bad in forb):
            continue
        if req_family and not any(_has_token(low, good) for good in req_family):
            continue
        if req_effort and not any(_has_token(low, eff) for eff in req_effort):
            continue
        return model_id.strip()
    return None


def validate_grader_model(
    model_id: str,
    *,
    effort: str = "",
    config_path: pathlib.Path | None = None,
) -> list[str]:
    """Validate an actual resolved grader model string against ``configs/agent_eval.json``.

    Args:
        model_id: Actual resolved model ID recorded from grader execution/transcript.
        effort: Optional explicit effort string (e.g. ``"medium"``) when the API
            passes effort separately from the model ID.
        config_path: Optional override path to ``configs/agent_eval.json``.

    Returns:
        List of policy violation messages (empty when valid).
    """
    policy = load_eval_config(config_path)["grader"]
    clean = model_id.strip()
    if not clean:
        return ["missing resolved grader model ID"]
    low = clean.lower()
    combined = f"{low} {effort.strip().lower()}".strip()
    req_family = [s.lower() for s in policy.get("required_model_substrings", [])]
    forb = [s.lower() for s in policy.get("forbidden_model_substrings", [])]
    req_effort = [s.lower() for s in policy.get("required_effort_substrings", [])]

    errors: list[str] = []
    hit_forb = [bad for bad in forb if _has_token(low, bad)]
    if hit_forb:
        errors.append(
            f"grader model {clean!r} matches forbidden tier token(s) {hit_forb}"
        )
    if req_family and not any(_has_token(low, good) for good in req_family):
        errors.append(
            f"grader model {clean!r} does not match required Pro family tokens {req_family}"
        )
    if req_effort and not any(_has_token(combined, eff) for eff in req_effort):
        errors.append(
            f"grader model {clean!r} (effort={effort!r}) does not match required effort tokens {req_effort}"
        )
    return errors


def _parse_iso(ts: Any) -> datetime.datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware ``datetime``."""
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        dt = datetime.datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.UTC)
    return dt


def normalize_telemetry(raw: Any) -> dict[str, Any] | None:
    """Normalize a per-case telemetry mapping into canonical numeric fields.

    Args:
        raw: Optional raw telemetry mapping from a prediction or backend call.

    Returns:
        Canonicalized telemetry dict with present metrics, or ``None`` if empty.
    """
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in INT_METRICS:
        val = raw.get(key)
        if val is not None and not isinstance(val, bool):
            out[key] = max(0, int(round(float(val))))

    dur = raw.get("duration_ms")
    if dur is not None and not isinstance(dur, bool):
        out["duration_ms"] = round(max(0.0, float(dur)), 1)

    raw_by_name = raw.get("tool_calls_by_name")
    if isinstance(raw_by_name, dict):
        by_name: dict[str, int] = {}
        for name, count in raw_by_name.items():
            if isinstance(name, str) and name.strip() and not isinstance(count, bool):
                by_name[name.strip()] = max(0, int(round(float(count))))
        if by_name:
            out["tool_calls_by_name"] = dict(sorted(by_name.items()))
            if "tool_calls" not in out:
                out["tool_calls"] = sum(by_name.values())

    resolved_model = raw.get("model")
    if isinstance(resolved_model, str) and resolved_model.strip():
        out["model"] = resolved_model.strip()

    return out or None


def resolve_transcript_path(
    ref: str,
    *,
    brain_root: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve a transcript JSONL path from a file path or 36-char conversation ID.

    Args:
        ref: Path to a ``transcript.jsonl`` file, its containing conversation dir,
            or a 36-character conversation UUID under ``brain_root``.
        brain_root: Optional root directory holding conversation subdirs.

    Returns:
        Resolved path to the ``transcript.jsonl`` file.

    Raises:
        FileNotFoundError: If no matching transcript file exists on disk.
    """
    direct = pathlib.Path(ref)
    if direct.is_file():
        return direct
    nested = direct / ".system_generated" / "logs" / "transcript.jsonl"
    if nested.is_file():
        return nested

    root = brain_root or pathlib.Path(
        os.environ.get("AGENT_TRANSCRIPT_ROOT")
        or os.environ.get("ANTIGRAVITY_BRAIN_ROOT")
        or (pathlib.Path.home() / ".gemini" / "antigravity" / "brain")
    )
    candidate = root / ref / ".system_generated" / "logs" / "transcript.jsonl"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Transcript not found for {ref!r} (checked {direct} and {candidate})"
    )


def extract_transcript_telemetry(transcript_path: pathlib.Path) -> dict[str, Any]:
    """Extract turns, tokens, tool calls, and duration from a JSONL transcript.

    Args:
        transcript_path: Path to a JSONL conversation transcript file.

    Returns:
        Normalized telemetry dict with ``turns``, ``tool_calls``,
        ``input_tokens`` (fresh + cache read), ``cached_tokens``,
        ``output_tokens``, ``duration_ms``, and ``tool_calls_by_name``.
    """
    turns = 0
    fresh_in = 0
    cache_read = 0
    out_tokens = 0
    tool_counts: collections.Counter[str] = collections.Counter()
    models_seen: collections.Counter[str] = collections.Counter()
    timestamps: list[datetime.datetime] = []

    for line in transcript_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        ts = _parse_iso(obj.get("created_at"))
        if ts is not None:
            timestamps.append(ts)

        has_tokens = "input_tokens" in obj or "output_tokens" in obj
        is_planner = obj.get("type") == "PLANNER_RESPONSE"
        if has_tokens or is_planner:
            turns += 1
            fresh_in += int(obj.get("input_tokens") or 0)
            cache_read += int(obj.get("cache_read_tokens") or 0)
            out_tokens += int(obj.get("output_tokens") or 0)
            model_name = obj.get("model")
            if isinstance(model_name, str) and model_name.strip():
                models_seen[model_name.strip()] += 1

        for tc in obj.get("tool_calls") or []:
            if isinstance(tc, dict):
                name = str(tc.get("name") or "unknown").strip() or "unknown"
                tool_counts[name] += 1

    duration_ms = 0.0
    if len(timestamps) >= 2:
        duration_ms = round(
            (max(timestamps) - min(timestamps)).total_seconds() * 1000.0, 1
        )

    raw: dict[str, Any] = {
        "turns": turns,
        "tool_calls": sum(tool_counts.values()),
        "input_tokens": fresh_in + cache_read,
        "cached_tokens": cache_read,
        "output_tokens": out_tokens,
        "duration_ms": duration_ms,
    }
    if tool_counts:
        raw["tool_calls_by_name"] = dict(sorted(tool_counts.items()))
    if models_seen:
        raw["model"] = models_seen.most_common(1)[0][0]
    return normalize_telemetry(raw) or {}


def attach_transcript_telemetry(
    predictions: dict[str, Any],
    case_transcripts: dict[str, str],
    *,
    brain_root: pathlib.Path | None = None,
    field: str = "telemetry",
) -> int:
    """Attach transcript-derived telemetry onto matching cases in ``predictions``.

    Args:
        predictions: Predictions payload dict (modified in-place).
        case_transcripts: Mapping from case ID (or ``"triggers:<id>"`` /
            ``"behavior:<id>"``) to transcript file path or conversation ID.
        brain_root: Optional root directory for conversation ID resolution.
        field: Destination key on each case dict (``"telemetry"`` or
            ``"grader_telemetry"``).

    Returns:
        Number of cases updated with telemetry.

    Raises:
        KeyError: If a mapped case ID is not present in ``predictions``.
    """
    trig_preds = predictions.setdefault("trigger_predictions", {})
    beh_preds = predictions.setdefault("behavior_predictions", {})
    updated = 0
    for key, ref in case_transcripts.items():
        path = resolve_transcript_path(ref, brain_root=brain_root)
        tele = extract_transcript_telemetry(path)
        if key.startswith("triggers:"):
            cid = key.split(":", 1)[1]
            if cid not in trig_preds:
                raise KeyError(f"Trigger case {cid!r} not found in predictions")
            trig_preds[cid][field] = tele
            updated += 1
        elif key.startswith("behavior:"):
            cid = key.split(":", 1)[1]
            if cid not in beh_preds:
                raise KeyError(f"Behavior case {cid!r} not found in predictions")
            beh_preds[cid][field] = tele
            updated += 1
        elif key in trig_preds:
            trig_preds[key][field] = tele
            updated += 1
        elif key in beh_preds:
            beh_preds[key][field] = tele
            updated += 1
        else:
            raise KeyError(f"Case {key!r} not found in predictions")
    return updated


def summarize_telemetry(
    case_telemetry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-case telemetry into summary totals, means, and maxes.

    Args:
        case_telemetry: Mapping ``"<layer>:<case_id>" -> normalized telemetry``.

    Returns:
        Structured telemetry summary dict included in scored eval reports.
    """
    normalized_cases: dict[str, dict[str, Any]] = {}
    tool_totals: collections.Counter[str] = collections.Counter()
    for cid, raw in sorted(case_telemetry.items()):
        norm = normalize_telemetry(raw)
        if norm is None:
            continue
        normalized_cases[cid] = norm
        for name, count in norm.get("tool_calls_by_name", {}).items():
            tool_totals[name] += count

    metric_stats: dict[str, dict[str, Any]] = {}
    for metric in (*EFFICIENCY_METRICS, "cached_tokens", "total_tokens"):
        values: list[float] = []
        for tele in normalized_cases.values():
            if metric == "total_tokens":
                if "input_tokens" in tele and "output_tokens" in tele:
                    values.append(float(tele["input_tokens"] + tele["output_tokens"]))
            elif metric in tele:
                values.append(float(tele[metric]))
        if not values:
            continue
        total = sum(values)
        mean = total / len(values)
        peak = max(values)
        is_int = metric != "duration_ms"
        metric_stats[metric] = {
            "count": len(values),
            "total": int(round(total)) if is_int else round(total, 1),
            "mean": round(mean, 2),
            "max": int(round(peak)) if is_int else round(peak, 1),
        }

    return {
        "cases_with_telemetry": len(normalized_cases),
        "metrics": metric_stats,
        "tool_calls_by_name": dict(sorted(tool_totals.items())),
        "by_case": normalized_cases,
    }


def _classify_metric_delta(
    metric: str,
    base_mean: float,
    cand_mean: float,
    *,
    compared_cases: int = 1,
    token_tolerance_pct: float,
    duration_tolerance_pct: float,
    duration_tolerance_ms: float,
) -> str:
    """Classify a lower-is-better metric delta as ``better``, ``same``, or ``worse``."""
    delta = cand_mean - base_mean
    if metric in ("turns", "tool_calls"):
        tol = (
            abs(base_mean) * (DEFAULT_COUNT_TOLERANCE_PCT / 100.0)
            if compared_cases >= 5
            else 0.0
        )
        if abs(delta) <= tol:
            return "same"
        return "worse" if delta > 0 else "better"
    if metric in ("input_tokens", "output_tokens"):
        tol = abs(base_mean) * (max(0.0, token_tolerance_pct) / 100.0)
        if abs(delta) <= tol:
            return "same"
        return "worse" if delta > 0 else "better"
    tol = max(
        max(0.0, duration_tolerance_ms),
        abs(base_mean) * (max(0.0, duration_tolerance_pct) / 100.0),
    )
    if abs(delta) <= tol:
        return "same"
    return "worse" if delta > 0 else "better"


def diff_telemetry(
    baseline_telemetry: dict[str, Any] | None,
    candidate_telemetry: dict[str, Any] | None,
    *,
    token_tolerance_pct: float = DEFAULT_TOKEN_TOLERANCE_PCT,
    duration_tolerance_pct: float = DEFAULT_DURATION_TOLERANCE_PCT,
    duration_tolerance_ms: float = DEFAULT_DURATION_TOLERANCE_MS,
) -> dict[str, Any]:
    """Compare efficiency telemetry on matched cases and evaluate non-regression.

    Efficiency is considered regressed (``regressed=True``) when at least one
    measured efficiency metric got worse beyond tolerance and **no** efficiency
    metric improved (Pareto-dominated / all-worse), violating the "same or
    better" invariant.

    Args:
        baseline_telemetry: ``report["telemetry"]`` from baseline report.
        candidate_telemetry: ``report["telemetry"]`` from candidate report.
        token_tolerance_pct: Relative tolerance (%) for token deltas.
        duration_tolerance_pct: Relative tolerance (%) for duration deltas.
        duration_tolerance_ms: Absolute floor tolerance (ms) for duration deltas.

    Returns:
        Structured efficiency diff with per-metric deltas and ``regressed`` flag.
    """
    base_cases = (baseline_telemetry or {}).get("by_case", {})
    cand_cases = (candidate_telemetry or {}).get("by_case", {})
    matched_ids = sorted(set(base_cases) & set(cand_cases))

    metrics_diff: dict[str, dict[str, Any]] = {}
    better: list[str] = []
    same: list[str] = []
    worse: list[str] = []

    for metric in EFFICIENCY_METRICS:
        pairs = [
            (float(base_cases[cid][metric]), float(cand_cases[cid][metric]))
            for cid in matched_ids
            if metric in base_cases[cid] and metric in cand_cases[cid]
        ]
        if not pairs:
            continue
        base_total = sum(b for b, _ in pairs)
        cand_total = sum(c for _, c in pairs)
        base_mean = base_total / len(pairs)
        cand_mean = cand_total / len(pairs)
        delta_mean = cand_mean - base_mean
        delta_pct = (
            round((delta_mean / base_mean) * 100.0, 2) if base_mean > 0 else None
        )
        status = _classify_metric_delta(
            metric,
            base_mean,
            cand_mean,
            compared_cases=len(pairs),
            token_tolerance_pct=token_tolerance_pct,
            duration_tolerance_pct=duration_tolerance_pct,
            duration_tolerance_ms=duration_tolerance_ms,
        )
        if status == "better":
            better.append(metric)
        elif status == "worse":
            worse.append(metric)
        else:
            same.append(metric)

        metrics_diff[metric] = {
            "compared_cases": len(pairs),
            "baseline_mean": round(base_mean, 2),
            "candidate_mean": round(cand_mean, 2),
            "delta_mean": round(delta_mean, 2),
            "delta_pct": delta_pct,
            "status": status,
        }

    compared_metrics = list(metrics_diff)
    all_worse = bool(compared_metrics) and len(worse) == len(compared_metrics)
    pareto_worse = bool(compared_metrics) and bool(worse) and not better
    return {
        "compared_cases": len(matched_ids),
        "compared_metrics": compared_metrics,
        "metrics": metrics_diff,
        "better": better,
        "same": same,
        "worse": worse,
        "all_worse": all_worse,
        "pareto_worse": pareto_worse,
        "regressed": pareto_worse,
    }


def format_telemetry_markdown(
    telemetry: dict[str, Any] | None,
    diff_efficiency: dict[str, Any] | None = None,
) -> list[str]:
    """Render telemetry summary and optional efficiency diff tables in Markdown.

    Args:
        telemetry: Candidate ``report["telemetry"]`` dict.
        diff_efficiency: Optional ``diff["efficiency"]`` dict.

    Returns:
        List of Markdown lines (empty if no telemetry was recorded).
    """
    lines: list[str] = []
    metrics = (telemetry or {}).get("metrics", {})
    if metrics:
        n_cases = int((telemetry or {}).get("cases_with_telemetry", 0))
        lines.extend(
            [
                f"## Efficiency telemetry ({n_cases} case(s))",
                "",
                "| Metric | Cases | Mean | Total | Max |",
                "| ------ | ----- | ---- | ----- | --- |",
            ]
        )
        for name in (*EFFICIENCY_METRICS, "cached_tokens", "total_tokens"):
            row = metrics.get(name)
            if not row:
                continue
            lines.append(
                f"| `{name}` | {row['count']} | {row['mean']} | {row['total']} | {row['max']} |"
            )
        by_name = (telemetry or {}).get("tool_calls_by_name", {})
        if by_name:
            summary = ", ".join(f"`{k}`={v}" for k, v in by_name.items())
            lines.append(f"\n- Tool calls by name: {summary}")
        lines.append("")

    eff_metrics = (diff_efficiency or {}).get("metrics", {})
    if eff_metrics:
        matched = int((diff_efficiency or {}).get("compared_cases", 0))
        regressed = bool((diff_efficiency or {}).get("regressed", False))
        verdict = (
            "FAIL (efficiency regressed — no metric improved while metric(s) degraded)"
            if regressed
            else "PASS (same or better / non-dominated)"
        )
        lines.extend(
            [
                f"### Efficiency diff ({matched} matched case(s)) — {verdict}",
                "",
                "| Metric | Baseline mean | Candidate mean | Delta | Delta % | Status |",
                "| ------ | ------------- | -------------- | ----- | ------- | ------ |",
            ]
        )
        for name in EFFICIENCY_METRICS:
            row = eff_metrics.get(name)
            if not row:
                continue
            pct = f"{row['delta_pct']:+.2f}%" if row["delta_pct"] is not None else "—"
            lines.append(
                f"| `{name}` | {row['baseline_mean']} | {row['candidate_mean']} | "
                f"{row['delta_mean']:+.2f} | {pct} | {row['status']} |"
            )
        lines.append("")

    return lines
