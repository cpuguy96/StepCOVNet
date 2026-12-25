#!/usr/bin/env python3
"""Isolated git-worktree 3-stage fail-fast cascade runner with Blind OOD firewall."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import datetime
import hashlib
import json
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Any

from stepcovnet.core import ood_firewall
from tools.campaign import campaign_ratchet_archive, worktree_evolve_helpers

REPORT_SCHEMA_VERSION = 1
DEFAULT_STAGE0_TIMEOUT_S = 15.0
DEFAULT_STAGE1_TIMEOUT_S = 30.0
DEFAULT_STAGE2_TIMEOUT_S = 600.0
DEFAULT_PRIMARY_METRIC = "id_allpad"
_LOWER_IS_BETTER = frozenset({"sec_per_chart_decode"})

CommandInput = worktree_evolve_helpers.CommandInput
MutateFn = collections.abc.Callable[[pathlib.Path], None]
format_markdown_summary = worktree_evolve_helpers.format_markdown_summary
load_cascade_spec = worktree_evolve_helpers.load_cascade_spec
validate_command_allowed = worktree_evolve_helpers.validate_command_allowed

__all__ = [
    "CascadeConfig",
    "CascadeResult",
    "DEFAULT_PRIMARY_METRIC",
    "DEFAULT_STAGE0_TIMEOUT_S",
    "DEFAULT_STAGE1_TIMEOUT_S",
    "DEFAULT_STAGE2_TIMEOUT_S",
    "REPORT_SCHEMA_VERSION",
    "StageResult",
    "format_markdown_summary",
    "load_cascade_spec",
    "main",
    "run_cascade",
    "validate_command_allowed",
]


@dataclasses.dataclass
class StageResult:
    """Outcome of a single cascade stage."""

    stage: str
    status: str
    returncode: int = 0
    duration_s: float = 0.0
    timed_out: bool = False
    commands: list[list[str]] = dataclasses.field(default_factory=list)
    metrics: dict[str, float] = dataclasses.field(default_factory=dict)
    failure_reason: str = ""
    stdout_tail: str = ""
    stderr_tail: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return dataclasses.asdict(self)


@dataclasses.dataclass
class CascadeConfig:
    """Configuration for a single isolated worktree cascade evaluation."""

    repo_root: str | pathlib.Path = "."
    base_ref: str = "HEAD"
    hypothesis: str = ""
    run_id: str | None = None
    parent_id: str | None = None
    target_axis: str = "composite"
    exploration_c: float = 1.0
    axis_family: str = "general"
    phase: str = "worktree_evolve"
    archive_path: str | pathlib.Path | None = (
        campaign_ratchet_archive.DEFAULT_ARCHIVE_PATH
    )
    patch_path: str | pathlib.Path | None = None
    patch_text: str | None = None
    mutate_cmd: CommandInput = None
    allow_noop: bool = False
    stage0_cmd: CommandInput = None
    stage0_timeout_s: float = DEFAULT_STAGE0_TIMEOUT_S
    stage1_cmd: CommandInput = None
    stage1_timeout_s: float = DEFAULT_STAGE1_TIMEOUT_S
    stage2_cmd: CommandInput = None
    adversarial_cmd: CommandInput = None
    stage2_timeout_s: float = DEFAULT_STAGE2_TIMEOUT_S
    eval_args: tuple[str, ...] = ()
    primary_metric: str = DEFAULT_PRIMARY_METRIC
    min_primary_delta: float = 0.0
    promote_on_pass: bool = False
    keep_winner: bool = False
    allow_external_parent: bool = False


@dataclasses.dataclass
class CascadeResult:
    """Structured ``schema_version: 1`` outcome of a cascade run."""

    schema_version: int
    run_id: str
    parent_id: str | None
    parent_selection: dict[str, Any] | None
    hypothesis: str
    axis_family: str
    phase: str
    status: str
    stage_reached: str
    failure_reason: str
    metrics: dict[str, float]
    primary_metric: str
    delta_vs_parent: float | None
    changed_files: list[str]
    base_commit_sha: str
    worktree_kept: bool
    worktree_path: str | None
    archive_path: str | None
    total_duration_s: float
    stages: list[StageResult]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary matching ``schema_version: 1``."""
        data = dataclasses.asdict(self)
        data["stages"] = [s.as_dict() for s in self.stages]
        return data


def _validate_config_firewall(cfg: CascadeConfig) -> None:
    for label, val in (
        ("target_axis", cfg.target_axis),
        ("primary_metric", cfg.primary_metric),
    ):
        ood_firewall.assert_inner_search_allowed(
            val, allow_outer_promotion_gate=False, context=label
        )
    if campaign_ratchet_archive.is_blind_ood_metric(cfg.primary_metric):
        raise ood_firewall.BlindOODFirewallError(
            f"[primary_metric] Blind OOD metric {cfg.primary_metric!r} is forbidden."
        )
    if cfg.patch_path is not None:
        ood_firewall.assert_inner_search_allowed(
            cfg.patch_path, allow_outer_promotion_gate=False, context="patch_path"
        )
    for idx, arg in enumerate(cfg.eval_args):
        ood_firewall.assert_inner_search_allowed(
            arg, allow_outer_promotion_gate=False, context=f"eval_args[{idx}]"
        )
    for key in worktree_evolve_helpers.CMD_KEYS:
        tokens = worktree_evolve_helpers.normalize_cmd(getattr(cfg, key))
        if tokens is not None:
            validate_command_allowed(tokens, context=key)


def _generate_run_id(cfg: CascadeConfig) -> str:
    ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    raw = f"{cfg.hypothesis}|{cfg.base_ref}|{time.time_ns()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:6]
    return f"evolve-{ts}-{digest}"


def _resolve_parent(
    archive: dict[str, Any] | None, cfg: CascadeConfig
) -> tuple[str | None, dict[str, Any] | None, dict[str, float]]:
    selection: dict[str, Any] | None = None
    pid = str(cfg.parent_id).strip() if cfg.parent_id else None
    if pid is None and archive is not None and archive.get("nodes"):
        try:
            selection = campaign_ratchet_archive.pick_parent(
                archive, target_axis=cfg.target_axis, exploration_c=cfg.exploration_c
            )
            pid = str(selection["run_id"])
        except ValueError:
            selection = None
    raw_m: collections.abc.Mapping[str, Any] = {}
    if selection is not None and isinstance(selection.get("metrics"), dict):
        raw_m = selection["metrics"]
    elif pid and archive is not None:
        raw_m = next(
            (
                n.get("metrics") or {}
                for n in archive.get("nodes", [])
                if str(n.get("run_id")) == pid
            ),
            {},
        )
    pm = {str(k): float(v) for k, v in raw_m.items() if isinstance(v, (int, float))}
    return pid, selection, pm


def _apply_mutation(
    wt: pathlib.Path, cfg: CascadeConfig, mutate_fn: MutateFn | None
) -> StageResult:
    t0 = time.monotonic()
    h = worktree_evolve_helpers
    mutate_tokens = h.normalize_cmd(cfg.mutate_cmd)
    if not any(
        (
            cfg.patch_path is not None,
            cfg.patch_text is not None,
            mutate_fn,
            mutate_tokens,
        )
    ):
        if cfg.allow_noop:
            return StageResult(
                stage="patch", status="skipped", failure_reason="noop_allowed"
            )
        return StageResult(
            stage="patch",
            status="failed",
            returncode=-1,
            failure_reason="No patch_path, patch_text, mutate_fn, or mutate_cmd provided.",
        )
    if cfg.patch_path is not None:
        pf = pathlib.Path(cfg.patch_path).resolve()
        if not pf.is_file():
            return StageResult(
                stage="patch",
                status="failed",
                returncode=-1,
                failure_reason=f"Patch file not found: {pf}",
            )
        proc = h.run_git(["apply", "--whitespace=nowarn", str(pf)], cwd=wt)
        if proc.returncode != 0:
            err = h.tail_output(proc.stderr)
            return StageResult(
                stage="patch",
                status="failed",
                returncode=proc.returncode,
                duration_s=round(time.monotonic() - t0, 4),
                failure_reason=f"git apply failed: {err.strip()}",
                stderr_tail=err,
            )
    if cfg.patch_text is not None:
        proc = h.run_git(
            ["apply", "--whitespace=nowarn", "-"], cwd=wt, input_text=cfg.patch_text
        )
        if proc.returncode != 0:
            err = h.tail_output(proc.stderr)
            return StageResult(
                stage="patch",
                status="failed",
                returncode=proc.returncode,
                duration_s=round(time.monotonic() - t0, 4),
                failure_reason=f"git apply (inline) failed: {err.strip()}",
                stderr_tail=err,
            )
    if mutate_fn is not None:
        try:
            mutate_fn(wt)
        except Exception as exc:  # noqa: BLE001
            return StageResult(
                stage="patch",
                status="failed",
                returncode=-1,
                duration_s=round(time.monotonic() - t0, 4),
                failure_reason=f"mutate_fn raised {type(exc).__name__}: {exc}",
            )
    if mutate_tokens is not None:
        res_d = h.execute_stage_commands(
            "patch",
            [mutate_tokens],
            wt=wt,
            changed=h.detect_changed_files(wt),
            timeout_s=cfg.stage0_timeout_s,
        )
        res = StageResult(**res_d)
        if res.status != "passed":
            return res
    return StageResult(
        stage="patch", status="passed", duration_s=round(time.monotonic() - t0, 4)
    )


def _signed_delta(metric: str, cand: float, parent: float) -> float:
    return (parent - cand) if metric in _LOWER_IS_BETTER else (cand - parent)


def _classify_outcome(
    stages: collections.abc.Sequence[StageResult],
    metrics: collections.abc.Mapping[str, float],
    parent_metrics: collections.abc.Mapping[str, float],
    cfg: CascadeConfig,
) -> tuple[str, str, float | None]:
    for st in stages:
        if st.status == "failed":
            return "falsified", f"[stage={st.stage}] {st.failure_reason}", None
    pm = cfg.primary_metric
    delta = (
        round(_signed_delta(pm, metrics[pm], parent_metrics[pm]), 6)
        if pm in metrics and pm in parent_metrics
        else None
    )
    s2 = next((s for s in stages if s.stage == "stage2"), None)
    if s2 is None or s2.status != "passed":
        return "stepping_stone", "", delta
    if delta is None or delta > cfg.min_primary_delta:
        return ("promoted" if cfg.promote_on_pass else "kept"), "", delta
    improved_sec = any(
        k != pm and k in parent_metrics and _signed_delta(k, v, parent_metrics[k]) > 0
        for k, v in metrics.items()
    )
    if improved_sec:
        return "stepping_stone", "", delta
    msg = (
        f"[stage=stage2] Primary metric {pm!r} delta={delta:+.6f} "
        f"<= {cfg.min_primary_delta:+.6f}"
    )
    return "falsified", msg, delta


def run_cascade(
    config: CascadeConfig, *, mutate_fn: MutateFn | None = None
) -> CascadeResult:
    """Run an isolated git-worktree 3-stage cascade and record to the archive.

    Args:
        config: Cascade configuration and stage commands.
        mutate_fn: Optional Python callable receiving the temporary worktree path.

    Returns:
        Structured :class:`CascadeResult` with per-stage logs and archive outcome.

    Raises:
        ood_firewall.BlindOODFirewallError: If any input/payload touches Blind OOD.
        ValueError: If ``repo_root`` or ``base_ref`` is invalid.
    """
    t0 = time.monotonic()
    h = worktree_evolve_helpers
    _validate_config_firewall(config)
    repo = pathlib.Path(config.repo_root).resolve()
    rev = h.run_git(
        ["rev-parse", "--verify", f"{config.base_ref}^{{commit}}"], cwd=repo
    )
    if rev.returncode != 0:
        raise ValueError(
            f"Cannot resolve base_ref {config.base_ref!r} in {repo}: "
            f"{rev.stderr.strip()}"
        )
    base_sha = rev.stdout.strip()
    run_id = str(config.run_id).strip() if config.run_id else _generate_run_id(config)
    arch_path = pathlib.Path(config.archive_path) if config.archive_path else None
    archive = campaign_ratchet_archive.load_archive(arch_path) if arch_path else None
    parent_id, parent_sel, parent_metrics = _resolve_parent(archive, config)

    tmp_parent = pathlib.Path(tempfile.mkdtemp(prefix="stepcovnet_evolve_"))
    wt = tmp_parent / "wt"
    created = keep_wt = False
    stages: list[StageResult] = []
    metrics: dict[str, float] = {}
    changed: list[str] = []
    reached = "none"

    try:
        add_proc = h.run_git(
            ["worktree", "add", "--detach", str(wt), base_sha], cwd=repo
        )
        if add_proc.returncode != 0:
            err = add_proc.stderr.strip() or add_proc.stdout.strip()
            raise ValueError(f"git worktree add failed: {err}")
        created = True
        reached = "patch"
        patch_res = _apply_mutation(wt, config, mutate_fn)
        stages.append(patch_res)
        changed = h.detect_changed_files(wt)
        s0_override = h.normalize_cmd(config.stage0_cmd)
        s1_cmd = h.normalize_cmd(config.stage1_cmd)
        s2_cmds = [
            c
            for raw in (config.stage2_cmd, config.adversarial_cmd)
            if (c := h.normalize_cmd(raw))
        ]
        plan = (
            (
                "stage0",
                [s0_override] if s0_override else h.default_stage0_cmds(wt, changed),
                config.stage0_timeout_s,
            ),
            ("stage1", [s1_cmd] if s1_cmd else [], config.stage1_timeout_s),
            ("stage2", s2_cmds, config.stage2_timeout_s),
        )
        if patch_res.status != "failed":
            for st_name, cmds, timeout_s in plan:
                reached = st_name
                res = StageResult(
                    **h.execute_stage_commands(
                        st_name, cmds, wt=wt, changed=changed, timeout_s=timeout_s
                    )
                )
                stages.append(res)
                metrics.update(res.metrics)
                if res.status == "failed":
                    break
        status, reason, delta = _classify_outcome(
            stages, metrics, parent_metrics, config
        )
        keep_wt = bool(config.keep_winner and status in ("kept", "promoted"))
    finally:
        if not keep_wt:
            if created:
                h.cleanup_worktree(repo, tmp_parent, wt)
            else:
                shutil.rmtree(tmp_parent, ignore_errors=True)

    if archive is not None and arch_path is not None:
        campaign_ratchet_archive.add_node(
            archive,
            run_id=run_id,
            parent_id=parent_id,
            hypothesis=config.hypothesis,
            axis_family=config.axis_family,
            phase=config.phase,
            status=status,
            metrics=metrics,
            failure_reason=reason,
            commit_sha=base_sha,
            outer_promotion_gate=False,
            allow_external_parent=config.allow_external_parent,
        )
        campaign_ratchet_archive.save_archive(archive, arch_path)

    return CascadeResult(
        schema_version=REPORT_SCHEMA_VERSION,
        run_id=run_id,
        parent_id=parent_id,
        parent_selection=parent_sel,
        hypothesis=config.hypothesis,
        axis_family=config.axis_family,
        phase=config.phase,
        status=status,
        stage_reached=reached,
        failure_reason=reason,
        metrics=metrics,
        primary_metric=config.primary_metric,
        delta_vs_parent=delta,
        changed_files=changed,
        base_commit_sha=base_sha,
        worktree_kept=keep_wt,
        worktree_path=str(wt) if keep_wt else None,
        archive_path=str(arch_path) if arch_path else None,
        total_duration_s=round(time.monotonic() - t0, 4),
        stages=stages,
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Isolated git-worktree 3-stage fail-fast cascade runner."
    )
    for opt in (
        "spec",
        "repo-root",
        "base-ref",
        "archive",
        "run-id",
        "parent-id",
        "target-axis",
        "hypothesis",
        "axis-family",
        "phase",
        "patch",
        "mutate-cmd",
        "stage0-cmd",
        "stage1-cmd",
        "stage2-cmd",
        "adversarial-cmd",
        "primary-metric",
        "output-json",
        "output-md",
    ):
        p.add_argument(f"--{opt}", default=None)
    for opt in (
        "exploration-c",
        "stage0-timeout",
        "stage1-timeout",
        "stage2-timeout",
        "min-primary-delta",
    ):
        p.add_argument(f"--{opt}", type=float, default=None)
    for flag in (
        "no-archive",
        "allow-noop",
        "promote-on-pass",
        "keep-winner",
        "allow-external-parent",
    ):
        p.add_argument(f"--{flag}", action="store_true")
    p.add_argument("--eval-arg", action="append", default=[])
    p.add_argument("--format", choices=("json", "markdown"), default="json")
    return p


def _config_from_args(args: argparse.Namespace) -> CascadeConfig:
    spec: dict[str, Any] = load_cascade_spec(args.spec) if args.spec else {}
    eval_args: list[str] = []
    for key in worktree_evolve_helpers.SPEC_LIST_KEYS:
        vals = spec.get(key)
        if isinstance(vals, list):
            eval_args.extend(str(v) for v in vals)
    eval_args.extend(str(v) for v in (args.eval_arg or ()))

    def _pick(cli_val: Any, key: str, default: Any) -> Any:
        return cli_val if cli_val is not None else spec.get(key, default)

    default_arch = campaign_ratchet_archive.DEFAULT_ARCHIVE_PATH
    return CascadeConfig(
        repo_root=_pick(args.repo_root, "repo_root", "."),
        base_ref=_pick(args.base_ref, "base_ref", "HEAD"),
        hypothesis=_pick(args.hypothesis, "hypothesis", ""),
        run_id=_pick(args.run_id, "run_id", None),
        parent_id=_pick(args.parent_id, "parent_id", None),
        target_axis=_pick(args.target_axis, "target_axis", "composite"),
        exploration_c=float(_pick(args.exploration_c, "exploration_c", 1.0)),
        axis_family=_pick(args.axis_family, "axis_family", "general"),
        phase=_pick(args.phase, "phase", "worktree_evolve"),
        archive_path=(
            None
            if args.no_archive
            else _pick(args.archive, "archive_path", default_arch)
        ),
        patch_path=_pick(args.patch, "patch_path", None),
        patch_text=spec.get("patch_text"),
        mutate_cmd=_pick(args.mutate_cmd, "mutate_cmd", None),
        allow_noop=bool(args.allow_noop or spec.get("allow_noop", False)),
        stage0_cmd=_pick(args.stage0_cmd, "stage0_cmd", None),
        stage0_timeout_s=float(
            _pick(args.stage0_timeout, "stage0_timeout_s", DEFAULT_STAGE0_TIMEOUT_S)
        ),
        stage1_cmd=_pick(args.stage1_cmd, "stage1_cmd", None),
        stage1_timeout_s=float(
            _pick(args.stage1_timeout, "stage1_timeout_s", DEFAULT_STAGE1_TIMEOUT_S)
        ),
        stage2_cmd=_pick(args.stage2_cmd, "stage2_cmd", None),
        adversarial_cmd=_pick(args.adversarial_cmd, "adversarial_cmd", None),
        stage2_timeout_s=float(
            _pick(args.stage2_timeout, "stage2_timeout_s", DEFAULT_STAGE2_TIMEOUT_S)
        ),
        eval_args=tuple(eval_args),
        primary_metric=_pick(
            args.primary_metric, "primary_metric", DEFAULT_PRIMARY_METRIC
        ),
        min_primary_delta=float(
            _pick(args.min_primary_delta, "min_primary_delta", 0.0)
        ),
        promote_on_pass=bool(
            args.promote_on_pass or spec.get("promote_on_pass", False)
        ),
        keep_winner=bool(args.keep_winner or spec.get("keep_winner", False)),
        allow_external_parent=bool(
            args.allow_external_parent or spec.get("allow_external_parent", False)
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for :mod:`tools.campaign.worktree_evolve`."""
    args = _build_parser().parse_args(argv)
    try:
        result = run_cascade(_config_from_args(args))
    except ood_firewall.BlindOODFirewallError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    json_text = json.dumps(result.as_dict(), indent=2) + "\n"
    md_text = format_markdown_summary(result)
    for out_path, content in ((args.output_json, json_text), (args.output_md, md_text)):
        if out_path:
            target = pathlib.Path(out_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    print(json_text if args.format == "json" else md_text, end="")
    return 1 if result.status == "falsified" else 0


if __name__ == "__main__":
    raise SystemExit(main())
