#!/usr/bin/env python3
"""Git-worktree, command-expansion, metrics, and Blind OOD firewall helpers."""

from __future__ import annotations

import collections.abc
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from stepcovnet.core import ood_firewall
from tools.campaign import campaign_ratchet_archive

MAX_TAIL = 2000
METRICS_PREFIX = "METRICS_JSON:"
SPEC_LIST_KEYS = ("eval_args", "dataset_args", "manifest_args")
SPEC_SCALAR_KEYS = ("eval_suite", "suite", "dataset", "manifest")
CMD_KEYS = ("mutate_cmd", "stage0_cmd", "stage1_cmd", "stage2_cmd", "adversarial_cmd")

CommandInput = str | collections.abc.Sequence[str] | None

__all__ = [
    "CMD_KEYS",
    "CommandInput",
    "MAX_TAIL",
    "METRICS_PREFIX",
    "SPEC_LIST_KEYS",
    "SPEC_SCALAR_KEYS",
    "cleanup_worktree",
    "default_stage0_cmds",
    "detect_changed_files",
    "expand_command",
    "find_matching_tests",
    "format_markdown_summary",
    "load_cascade_spec",
    "normalize_cmd",
    "parse_metrics",
    "run_git",
    "tail_output",
    "validate_command_allowed",
    "validate_metrics",
]


def normalize_cmd(cmd: CommandInput) -> list[str] | None:
    """Parse a command string or sequence into an argv token list.

    Args:
        cmd: Shell-style command string, token sequence, or ``None``.

    Returns:
        Non-empty list of string tokens, or ``None`` if unset/empty.
    """
    if cmd is None:
        return None
    tokens = shlex.split(cmd) if isinstance(cmd, str) else [str(p) for p in cmd]
    return tokens or None


def tail_output(text: str, *, limit: int = MAX_TAIL) -> str:
    """Return the trailing slice of captured subprocess output."""
    return text[-limit:] if len(text) > limit else text


def run_git(
    args: collections.abc.Sequence[str],
    *,
    cwd: pathlib.Path,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a ``git`` subcommand with captured UTF-8 text output.

    Args:
        args: Arguments passed after ``git``.
        cwd: Working directory for the subprocess.
        input_text: Optional stdin payload (e.g., inline unified diff).

    Returns:
        Completed subprocess result (``check=False``).
    """
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def cleanup_worktree(
    repo: pathlib.Path, tmp_parent: pathlib.Path, wt: pathlib.Path
) -> None:
    """Force-remove a temporary git worktree and prune stale git metadata.

    Args:
        repo: Owning git repository root.
        tmp_parent: Temporary parent directory containing ``wt``.
        wt: Detached git worktree path to remove.
    """
    run_git(["worktree", "remove", "--force", str(wt)], cwd=repo)
    shutil.rmtree(tmp_parent, ignore_errors=True)
    run_git(["worktree", "prune"], cwd=repo)


def validate_command_allowed(
    tokens: collections.abc.Sequence[str], *, context: str
) -> None:
    """Block any command token or ``--flag=value`` referencing a Blind OOD target.

    Args:
        tokens: Command argument tokens to inspect.
        context: Label included in firewall errors.

    Raises:
        ood_firewall.BlindOODFirewallError: If any token matches Blind OOD rules.
    """
    for idx, tok in enumerate(tokens):
        ood_firewall.assert_inner_search_allowed(
            tok, allow_outer_promotion_gate=False, context=f"{context}[{idx}]"
        )
        if "=" in tok and (rhs := tok.split("=", 1)[1]):
            ood_firewall.assert_inner_search_allowed(
                rhs,
                allow_outer_promotion_gate=False,
                context=f"{context}[{idx}].value",
            )


def load_cascade_spec(spec_path: str | pathlib.Path) -> dict[str, Any]:
    """Load and Blind-OOD-validate a JSON cascade spec dictionary.

    Args:
        spec_path: Path to a JSON spec file.

    Returns:
        Validated dictionary of cascade config fields.

    Raises:
        ValueError: If the spec file is not a JSON object.
        ood_firewall.BlindOODFirewallError: If any field references a Blind OOD target.
    """
    path = pathlib.Path(spec_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Cascade spec at {path} must be a JSON object.")
    for key in SPEC_SCALAR_KEYS:
        if (val := raw.get(key)) is not None:
            ood_firewall.assert_inner_search_allowed(
                str(val),
                allow_outer_promotion_gate=False,
                context=f"spec.{key}",
            )
    for key in SPEC_LIST_KEYS:
        if isinstance(vals := raw.get(key), list):
            for idx, item in enumerate(vals):
                ood_firewall.assert_inner_search_allowed(
                    str(item),
                    allow_outer_promotion_gate=False,
                    context=f"spec.{key}[{idx}]",
                )
    for key in CMD_KEYS:
        if (tokens := normalize_cmd(raw.get(key))) is not None:
            validate_command_allowed(tokens, context=f"spec.{key}")
    return raw


def detect_changed_files(wt: pathlib.Path) -> list[str]:
    """Return sorted repo-relative modified, staged, and untracked file paths."""
    tracked = run_git(["diff", "--name-only", "HEAD"], cwd=wt)
    untracked = run_git(["ls-files", "--others", "--exclude-standard"], cwd=wt)
    return sorted(
        {
            ln.strip().replace("\\", "/")
            for out in (tracked.stdout, untracked.stdout)
            for ln in out.splitlines()
            if ln.strip()
        }
    )


def find_matching_tests(
    wt: pathlib.Path, changed: collections.abc.Sequence[str]
) -> list[str]:
    """Return existing test paths matching changed Python source or test files."""
    out: set[str] = set()
    for rel in changed:
        if not rel.endswith(".py"):
            continue
        name = pathlib.PurePosixPath(rel).name
        if name.endswith("_test.py") or name.startswith("test_"):
            cand = rel
        elif rel.startswith("src/stepcovnet/"):
            inner = rel.removeprefix("src/stepcovnet/").removesuffix(".py")
            cand = f"tests/{inner}_test.py"
        elif rel.startswith("tools/"):
            inner = rel.removeprefix("tools/").removesuffix(".py")
            cand = f"tests/tools/{inner}_test.py"
        else:
            continue
        if (wt / cand).is_file():
            out.add(cand)
    return sorted(out)


def default_stage0_cmds(
    wt: pathlib.Path, changed: collections.abc.Sequence[str]
) -> list[list[str]]:
    """Build default Stage 0 commands (``ruff check`` + targeted ``pytest``)."""
    cmds: list[list[str]] = []
    py_files = [f for f in changed if f.endswith(".py") and (wt / f).is_file()]
    sib_ruff = pathlib.Path(sys.executable).resolve().parent / "ruff"
    ruff = str(sib_ruff) if sib_ruff.is_file() else shutil.which("ruff")
    if py_files and ruff:
        cmds.append([ruff, "check", *py_files])
    if tests := find_matching_tests(wt, changed):
        cmds.append([sys.executable, "-m", "pytest", "--no-cov", "-q", *tests])
    return cmds


def expand_command(
    tokens: collections.abc.Sequence[str],
    *,
    wt: pathlib.Path,
    changed: collections.abc.Sequence[str],
    metrics_out: pathlib.Path,
) -> list[str]:
    """Expand cascade placeholders in command tokens without breaking JSON braces.

    Args:
        tokens: Raw command argv tokens.
        wt: Temporary worktree directory.
        changed: Repo-relative changed file list.
        metrics_out: Temp JSON output path exposed as ``{metrics_out}``.

    Returns:
        Expanded command argv token list.
    """
    changed_py = [f for f in changed if f.endswith(".py")]
    mapping = {
        "worktree": str(wt),
        "python": sys.executable,
        "metrics_out": str(metrics_out),
        "changed_files": " ".join(changed),
        "changed_py": " ".join(changed_py),
    }
    list_map = {"{changed_files}": list(changed), "{changed_py}": changed_py}
    out: list[str] = []
    for tok in tokens:
        if tok in list_map:
            out.extend(list_map[tok])
        else:
            cur = tok
            for k, v in mapping.items():
                cur = cur.replace("{" + k + "}", v)
            out.append(cur)
    return out


def validate_metrics(payload: Any, *, source: str) -> dict[str, float]:
    """Validate a stage JSON payload against Blind OOD firewall and archive rules.

    Args:
        payload: Parsed JSON object emitted by a stage command.
        source: Caller label attached to error messages.

    Returns:
        Validated inner-search metric mapping.

    Raises:
        ValueError: If ``payload`` is not a JSON object.
        ood_firewall.BlindOODFirewallError: If any key/metadata references Blind OOD.
    """
    if not isinstance(payload, dict):
        raise ValueError(f"Metrics payload from {source} must be a JSON object.")
    ood_firewall.assert_inner_search_allowed_payload(
        payload, source=source, allow_outer_promotion_gate=False
    )
    raw = payload["metrics"] if isinstance(payload.get("metrics"), dict) else payload
    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if not (sk := str(k).strip()):
            continue
        ood_firewall.assert_inner_search_allowed(
            sk, allow_outer_promotion_gate=False, context=f"{source}.metrics.{sk}"
        )
        if campaign_ratchet_archive.is_blind_ood_metric(sk):
            raise ood_firewall.BlindOODFirewallError(
                f"[{source}] Blind OOD metric {sk!r} is forbidden in inner metrics."
            )
        if not isinstance(v, bool) and isinstance(v, (int, float)):
            cleaned[sk] = v
    inner, _ = campaign_ratchet_archive.validate_inner_metrics(
        cleaned, outer_promotion_gate=False
    )
    return inner


def parse_metrics(
    metrics_out: pathlib.Path, stdout: str, *, stage: str
) -> dict[str, float]:
    """Load validated inner metrics from ``metrics_out`` or ``METRICS_JSON:`` lines.

    Args:
        metrics_out: Path to optional JSON file written by a stage command.
        stdout: Captured stdout text from the stage command.
        stage: Stage label attached to firewall errors.

    Returns:
        Validated inner-search metric dictionary (empty when none emitted).
    """
    if metrics_out.is_file() and metrics_out.stat().st_size > 0:
        return validate_metrics(
            json.loads(metrics_out.read_text(encoding="utf-8")),
            source=f"{stage}:metrics_out",
        )
    for line in reversed(stdout.splitlines()):
        if (s := line.strip()).startswith(METRICS_PREFIX):
            return validate_metrics(
                json.loads(s.removeprefix(METRICS_PREFIX).strip()),
                source=f"{stage}:stdout",
            )
    return {}


def execute_stage_commands(
    stage: str,
    commands: collections.abc.Sequence[collections.abc.Sequence[str]],
    *,
    wt: pathlib.Path,
    changed: collections.abc.Sequence[str],
    timeout_s: float,
) -> dict[str, Any]:
    """Run one or more commands sequentially inside ``wt`` with fail-fast timeout.

    Args:
        stage: Stage name (``patch``, ``stage0``, ``stage1``, ``stage2``).
        commands: Sequence of argv token lists to run.
        wt: Isolated worktree working directory.
        changed: Repo-relative changed file list.
        timeout_s: Wall-clock timeout budget for the whole stage.

    Returns:
        Dictionary matching ``StageResult`` fields.
    """
    if not commands:
        return {
            "stage": stage,
            "status": "skipped",
            "failure_reason": "not_configured",
        }
    t0 = time.monotonic()
    deadline = t0 + max(0.01, float(timeout_s))
    executed: list[list[str]] = []
    outs: list[str] = []
    errs: list[str] = []
    metrics: dict[str, float] = {}
    wt_paths = [str(p) for p in (wt / "src", wt) if p.is_dir()]
    env = {
        **os.environ,
        "WORKTREE_EVOLVE_STAGE": stage,
        "PYTHONPATH": os.pathsep.join(wt_paths),
    }

    def _fail(rc: int, reason: str, *, timed_out: bool = False) -> dict[str, Any]:
        return {
            "stage": stage,
            "status": "failed",
            "returncode": rc,
            "duration_s": round(time.monotonic() - t0, 4),
            "timed_out": timed_out,
            "commands": executed,
            "metrics": metrics,
            "failure_reason": reason,
            "stdout_tail": tail_output("\n".join(outs)),
            "stderr_tail": tail_output("\n".join(errs)),
        }

    with tempfile.TemporaryDirectory(prefix=f"evolve_{stage}_") as tmp:
        for idx, raw_cmd in enumerate(commands):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return _fail(
                    -1, f"{stage} timed out after {timeout_s}s", timed_out=True
                )
            m_out = pathlib.Path(tmp) / f"metrics_{idx}.json"
            env["WORKTREE_EVOLVE_METRICS_OUT"] = str(m_out)
            expanded = expand_command(
                raw_cmd, wt=wt, changed=changed, metrics_out=m_out
            )
            validate_command_allowed(expanded, context=f"{stage}[{idx}]")
            executed.append(expanded)
            try:
                proc = subprocess.run(
                    expanded,
                    cwd=str(wt),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=remaining,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                outs.extend([str(exc.stdout)] if exc.stdout else [])
                errs.extend([str(exc.stderr)] if exc.stderr else [])
                return _fail(
                    -1, f"{stage} timed out after {timeout_s}s", timed_out=True
                )
            except OSError as exc:
                return _fail(-1, f"{stage} failed to launch: {exc}")
            outs.extend([proc.stdout] if proc.stdout else [])
            errs.extend([proc.stderr] if proc.stderr else [])
            if proc.returncode != 0:
                lines = tail_output(proc.stderr or proc.stdout).strip().splitlines()
                hint = f": {lines[-1]}" if lines else ""
                return _fail(
                    proc.returncode, f"{stage} failed (exit {proc.returncode}){hint}"
                )
            metrics.update(parse_metrics(m_out, proc.stdout or "", stage=stage))

    return {
        "stage": stage,
        "status": "passed",
        "returncode": 0,
        "duration_s": round(time.monotonic() - t0, 4),
        "timed_out": False,
        "commands": executed,
        "metrics": metrics,
        "failure_reason": "",
        "stdout_tail": tail_output("\n".join(outs)),
        "stderr_tail": tail_output("\n".join(errs)),
    }


def format_markdown_summary(result: Any) -> str:
    """Render a compact Markdown summary for a ``CascadeResult``.

    Args:
        result: Completed cascade result object.

    Returns:
        Multi-line Markdown report string.
    """
    changed_s = ", ".join(f"`{f}`" for f in result.changed_files) or "(none)"
    lines = [
        f"# Worktree Evolve: `{result.run_id}`",
        "",
        f"- **Status:** `{result.status}` (stage reached: `{result.stage_reached}`)",
        f"- **Parent:** `{result.parent_id or 'root'}`",
        f"- **Hypothesis:** {result.hypothesis or '(none)'}",
        f"- **Base commit:** `{result.base_commit_sha[:12]}`",
        f"- **Changed files:** {changed_s}",
        f"- **Duration:** `{result.total_duration_s:.2f}s`",
    ]
    if result.delta_vs_parent is not None:
        lines.append(
            f"- **Delta (`{result.primary_metric}`):** `{result.delta_vs_parent:+.6f}`"
        )
    if result.worktree_kept and result.worktree_path:
        lines.append(f"- **Kept worktree:** `{result.worktree_path}`")
    if result.failure_reason:
        lines.append(f"- **Failure reason:** {result.failure_reason}")
    if result.metrics:
        lines.extend(["", "## Metrics", ""])
        lines.extend(f"- `{k}`: `{v}`" for k, v in sorted(result.metrics.items()))
    lines.extend(
        [
            "",
            "## Stages",
            "",
            "| Stage | Status | RC | Duration (s) | Note |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for st in result.stages:
        note = st.failure_reason.replace("|", "\\|")
        lines.append(
            f"| `{st.stage}` | `{st.status}` | {st.returncode} "
            f"| {st.duration_s:.2f} | {note} |"
        )
    return "\n".join(lines) + "\n"
