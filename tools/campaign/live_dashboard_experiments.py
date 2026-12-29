"""Dynamic EXPERIMENT_LOG.md parsing, pipeline stage derivation, and explorer."""

from __future__ import annotations

import pathlib
import re
from typing import Any

from tools.campaign import live_dashboard_runs


def _strip_md(text: str) -> str:
    """Remove lightweight Markdown bold/link formatting for clean UI display."""
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
    out = out.replace("`", "")
    return re.sub(r"\s+", " ", out).strip()


def infer_stage_from_text(text: str) -> str:
    """Infer pipeline stage bucket from free-form experiment log text.

    Args:
        text: Experiment bullet or index row text.

    Returns:
        Normalized stage slug (`stage1`, `stage2a`, `stage2b`, `meta`,
        `verifier`, or `pipeline`).
    """
    low = text.lower()
    if "stage-2a" in low or "stage2a" in low or "s2a" in low:
        return "stage2a"
    if "stage-1" in low or "stage1" in low or "onset" in low or "beat-hmm" in low:
        return "stage1"
    if "metastacker" in low or "meta stacker" in low or "oof nll" in low:
        return "meta"
    if "verifier" in low or "best-of-8" in low or "dpo" in low:
        return "verifier"
    if "stage-2" in low or "stage2" in low or "k4_" in low or "ddcl" in low:
        return "stage2b"
    return "pipeline"


def parse_experiment_log(repo_root: pathlib.Path) -> dict[str, Any]:
    """Parse ``docs/research/EXPERIMENT_LOG.md`` into structured sections.

    Args:
        repo_root: Repository root directory.

    Returns:
        Dict with `current_phase`, `verified_laws`, `falsified`, and `index_rows`.
    """
    log_path = repo_root / "docs" / "research" / "EXPERIMENT_LOG.md"
    if not log_path.is_file():
        return {
            "current_phase": {},
            "verified_laws": [],
            "falsified": [],
            "index_rows": [],
        }
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    section = ""
    phase: dict[str, str] = {}
    verified: list[dict[str, str]] = []
    falsified: list[dict[str, str]] = []
    index_rows: list[dict[str, str]] = []

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("## Current phase"):
            section = "phase"
            continue
        if line.startswith("### Verified ML laws"):
            section = "verified"
            continue
        if line.startswith("### Falsified hypotheses"):
            section = "falsified"
            continue
        if line.startswith("## Experiment index"):
            section = "index"
            continue
        if line.startswith("## ") and section in ("phase", "verified", "falsified"):
            section = ""
            continue

        if section == "phase" and line.startswith("**"):
            m_kv = re.match(r"^\*\*([^:*]+):\*\*\s*(.+)$", line)
            if m_kv:
                phase[m_kv.group(1).strip().lower().replace(" ", "_")] = _strip_md(
                    m_kv.group(2)
                )
        elif section in ("verified", "falsified") and line.startswith("- "):
            body = line[2:].strip()
            m_title = re.match(r"^\*\*([^*]+)\*\*:?\s*(.*)$", body)
            title = _strip_md(m_title.group(1)) if m_title else _strip_md(body[:90])
            detail = _strip_md(m_title.group(2)) if m_title else _strip_md(body)
            entry = {
                "title": title.rstrip(":"),
                "detail": detail,
                "stage": infer_stage_from_text(body),
                "status": "verified" if section == "verified" else "falsified",
            }
            if section == "verified":
                verified.append(entry)
            else:
                falsified.append(entry)
        elif (
            section == "index" and line.startswith("|") and not line.startswith("| --")
        ):
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 5 and cols[0].lower() != "id":
                status_txt = _strip_md(cols[3])
                low_st = status_txt.lower()
                norm_st = (
                    "falsified"
                    if "falsified" in low_st
                    else (
                        "verified"
                        if "promoted" in low_st or "win" in low_st
                        else "logged"
                    )
                )
                index_rows.append(
                    {
                        "id": _strip_md(cols[0]),
                        "stage": infer_stage_from_text(f"{cols[1]} {cols[2]}"),
                        "stage_tag": _strip_md(cols[1]),
                        "question": _strip_md(cols[2]),
                        "status_text": status_txt,
                        "status": norm_st,
                        "outcome": _strip_md(cols[4]),
                    }
                )

    return {
        "current_phase": phase,
        "verified_laws": verified,
        "falsified": falsified,
        "index_rows": index_rows,
    }


def _compact_run_label(run_name: str, max_len: int = 20) -> str:
    """Shorten verbose run names so stage cards always show their key metric."""
    s = re.sub(
        r"^(?:task_[a-z0-9]+_|stage2a_|s2a_|s1_|stage1_|k4_)+", "", run_name, flags=re.I
    )
    s = re.sub(r"_(?:autocap|s\d+|l4|t4|tpu)$", "", s, flags=re.I)
    s = re.sub(r"bi_conformer", "BiConformer", s, flags=re.I)
    s = re.sub(r"[_-]+", " ", s).strip() or run_name
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def derive_pipeline_stages(
    *,
    training_runs: list[dict[str, Any]],
    e2e_reports: list[dict[str, Any]],
    meta_reports: list[dict[str, Any]],
    exp_log: dict[str, Any],
    swarm: dict[str, Any],
    recent_commits: list[str],
) -> list[dict[str, Any]]:
    """Derive dynamic pipeline stage cards strictly from live disk/swarm/Colab state.

    Args:
        training_runs: Combined local + Colab training runs.
        e2e_reports: General-ID E2E reports.
        meta_reports: MetaStacker OOF reports.
        exp_log: Parsed `EXPERIMENT_LOG.md` dict.
        swarm: Enriched swarm state dict.
        recent_commits: Recent `git log --oneline` entries.

    Returns:
        Ordered list of dynamic pipeline stage dicts for Overview & Drill-Down Drawer.
    """
    specs: tuple[tuple[str, str, str], ...] = (
        ("stage1", "Stage-1 Onset", "Placement & HoldAct"),
        ("stage2a", "Stage-2A Note-Kind", "Bidirectional Planning"),
        ("stage2b", "Stage-2B Selection", "Klein-4 Choreography"),
        ("meta", "MetaStacker & E2E", "Calibration & Gate"),
        ("verifier", "Verifier & Infra", "Reranking & Guards"),
    )
    verified = exp_log.get("verified_laws", [])
    falsified = exp_log.get("falsified", [])
    plan_threads = (swarm.get("plan") or {}).get("threads") or []

    stages: list[dict[str, Any]] = []
    for slug, title, subtitle in specs:
        stage_runs = [r for r in training_runs if r.get("stage") == slug]
        active_runs = [r for r in stage_runs if r.get("status") == "RUNNING"]
        stage_wins = [w for w in verified if w.get("stage") == slug]
        stage_falsified = [f for f in falsified if f.get("stage") == slug]
        matching_threads = [
            t
            for t in plan_threads
            if isinstance(t, dict)
            and slug
            in infer_stage_from_text(f"{t.get('title', '')} {t.get('goal', '')}")
        ]
        matching_commits = [
            c for c in recent_commits if slug in infer_stage_from_text(c)
        ][:5]

        headline = subtitle
        latest_run = (
            active_runs[0] if active_runs else (stage_runs[0] if stage_runs else None)
        )
        ot_info = (latest_run.get("overtrain") or {}) if latest_run else {}
        overtrain_flag = bool(ot_info.get("flag"))
        overtrain_label = str(ot_info.get("label") or "")
        if active_runs:
            top = active_runs[0]
            eps = top.get("epochs") or []
            ep_str = f"Ep {eps[-1]['ep']}/{eps[-1]['total']}" if eps else "Running"
            headline = f"{_compact_run_label(top['run_name'], 22)} · {ep_str}"
            status = "ACTIVE"
        elif slug == "meta" and e2e_reports:
            best = max(e2e_reports, key=lambda r: float(r.get("e2e_score", 0.0)))
            headline = (
                f"Top ID E2E {best['e2e_score']:.4f} ({len(e2e_reports)} reports)"
            )
            status = "VERIFIED" if best.get("guardrails_pass") else "READY"
        elif slug == "meta" and meta_reports:
            nll = meta_reports[0].get("oof_nll")
            headline = (
                f"OOF NLL {float(nll):.5f}"
                if isinstance(nll, (int, float))
                else subtitle
            )
            status = "VERIFIED"
        elif stage_runs:
            latest = stage_runs[0]
            bv = latest.get("best_val_loss")
            short_n = _compact_run_label(latest["run_name"], 18)
            headline = (
                f"{short_n} · best {bv:.4f}"
                if isinstance(bv, (int, float))
                else short_n
            )
            status = "READY"
        elif matching_threads:
            headline = str(matching_threads[0].get("goal") or subtitle)[:70]
            status = "READY"
        else:
            status = "IDLE"

        stages.append(
            {
                "id": slug,
                "title": title,
                "subtitle": subtitle,
                "status": status,
                "headline": headline,
                "overtrain_flag": overtrain_flag,
                "overtrain_label": overtrain_label,
                "active_count": len(active_runs),
                "run_count": len(stage_runs),
                "win_count": len(stage_wins),
                "falsified_count": len(stage_falsified),
                "runs": [
                    {
                        "id": r.get("id", ""),
                        "run_name": r.get("run_name", ""),
                        "source": r.get("source", ""),
                        "status": r.get("status", ""),
                        "best_val_loss": r.get("best_val_loss"),
                        "overtrain": r.get("overtrain"),
                    }
                    for r in stage_runs[:6]
                ],
                "wins": stage_wins[:8],
                "falsified": stage_falsified[:8],
                "threads": matching_threads[:3],
                "commits": matching_commits,
            }
        )
    return stages


def build_experiment_explorer(
    *,
    training_runs: list[dict[str, Any]],
    e2e_bundle: dict[str, Any],
    exp_log: dict[str, Any],
    swarm: dict[str, Any],
) -> list[dict[str, Any]]:
    """Combine live runs, queued plan tasks, E2E wins, and EXPERIMENT_LOG items.

    Args:
        training_runs: All remote and local training runs.
        e2e_bundle: Output of `live_dashboard_e2e.load_e2e_reports`.
        exp_log: Parsed `EXPERIMENT_LOG.md`.
        swarm: Enriched swarm state dict.

    Returns:
        Unified searchable list of experiment & hypothesis items.
    """
    items: list[dict[str, Any]] = []
    for run in training_runs[:14]:
        st = "running" if run.get("status") == "RUNNING" else "logged"
        eps = run.get("epochs") or []
        ep_txt = f"Ep {eps[-1]['ep']}/{eps[-1]['total']}" if eps else ""
        bv = run.get("best_val_loss")
        detail_bits = [b for b in (run.get("source"), ep_txt) if b]
        if isinstance(bv, (int, float)):
            detail_bits.append(f"best val {bv:.4f}")
        if (run.get("overtrain") or {}).get("flag"):
            detail_bits.append(run["overtrain"]["label"])
        items.append(
            {
                "id": f"run:{run['id']}",
                "title": run["run_name"],
                "stage": run.get("stage", "other"),
                "status": st,
                "source": "Training Run",
                "detail": " · ".join(detail_bits),
            }
        )

    for r in e2e_bundle.get("id_reports", [])[:12]:
        delta = r.get("delta_bps")
        d_txt = f"{delta:+.1f} bps" if isinstance(delta, (int, float)) else ""
        st = (
            "verified"
            if isinstance(delta, (int, float))
            and delta > 0.5
            and r.get("guardrails_pass")
            else "logged"
        )
        items.append(
            {
                "id": f"e2e:{r['id']}",
                "title": r["label"],
                "stage": "meta",
                "status": st,
                "source": f"E2E ({r['suite']})",
                "detail": f"E2E {r['e2e_score']:.4f} {d_txt} · {r['n_songs']} songs".strip(),
            }
        )

    for law in exp_log.get("verified_laws", []):
        items.append(
            {
                "id": f"law:{law['title'][:32]}",
                "title": law["title"],
                "stage": law["stage"],
                "status": "verified",
                "source": "Verified ML Law",
                "detail": law["detail"],
            }
        )

    for fal in exp_log.get("falsified", []):
        items.append(
            {
                "id": f"fal:{fal['title'][:32]}",
                "title": fal["title"],
                "stage": fal["stage"],
                "status": "falsified",
                "source": "Falsified / Banned",
                "detail": fal["detail"],
            }
        )

    tasks = (swarm.get("plan") or {}).get("tasks") or {}
    if isinstance(tasks, dict):
        for owner, task_txt in tasks.items():
            items.append(
                {
                    "id": f"task:{owner}",
                    "title": f"{owner}: {str(task_txt)[:72]}",
                    "stage": live_dashboard_runs.infer_stage_from_name(str(task_txt)),
                    "status": "queued",
                    "source": "Swarm Plan",
                    "detail": str(task_txt),
                }
            )
    return items
