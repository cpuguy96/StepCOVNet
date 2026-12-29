#!/usr/bin/env python3
"""Lightweight structural security ratchet for ``.github/workflows/*.yml``.

Runs in ``pre_submit.py --fast`` and GitHub ``Pre-Submit Checks`` without
hand-rolling a multi-shell parser (deep taint analysis stays in CodeQL):
least-privilege ``permissions:``, pinned Node 24+ ``uses:`` refs, untrusted
checkout / ``workflow_run`` guards, direct ``${{ ... }}`` script-injection
blocks, and a strict single-command ``npm audit`` allowlist.
"""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import pathlib
import re
import shlex
import sys
from typing import Any

import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
WORKFLOWS_REL_DIR = pathlib.Path(".github") / "workflows"

_PRIVILEGED_TRIGGERS = frozenset(
    {
        "pull_request_target",
        "workflow_run",
        "issue_comment",
        "discussion",
        "discussion_comment",
        "issues",
        "workflow_dispatch",
    }
)
_MUTABLE_REFS = frozenset({"main", "master", "head", "latest"})
_MIN_MAJORS: dict[str, int] = {
    "actions/checkout": 5,
    "actions/setup-java": 5,
    "actions/setup-node": 5,
    "actions/setup-python": 6,
    "actions/upload-artifact": 5,
    "actions/download-artifact": 5,
    "actions/cache": 5,
}
_MAJOR_REF_RE = re.compile(r"^(?:refs/tags/)?v(\d+)(?:[.\-+].*)?$", re.I)
_SINGLE_QUOTE_RE = re.compile(r"'(?:''|[^'])*'")
_BRACKET_PROP_RE = re.compile(r"""\[\s*['"]([A-Za-z_][A-Za-z0-9_-]*)['"]\s*\]""")
_ENV_REF_RE = re.compile(r"\benv\.([A-Za-z_][A-Za-z0-9_-]*)", re.I)
_TOJSON_ENV_RE = re.compile(r"\btoJSON\s*\(\s*env\s*\)", re.I)
_REPO_GUARD_RE = re.compile(
    r"^(?:github\.event\.workflow_run\.head_repository\.full_name\s*==\s*github\.repository"
    r"|github\.repository\s*==\s*github\.event\.workflow_run\.head_repository\.full_name)$",
    re.I,
)
_UNARY_NOT_RE = re.compile(r"!(?!=)")
_UNSAFE_INHERIT_RE = re.compile(r"\b(?:always|failure|cancelled)\s*\(", re.I)
_SAFE_WR_REF_RE = re.compile(
    r"^\$\{\{\s*github\.event\.workflow_run\.head_(?:sha|branch)\s*\}\}$", re.I
)
_UNTRUSTED_CHECKOUT_RE = re.compile(
    r"(?:refs/pull/|head_sha|head_ref|head_branch|target_sha|pr_number|"
    r"pull_request|workflow_run|github\.event\.comment\.|"
    r"github\.event\.(?:issue|discussion)\.(?:title|body)|"
    r"github\.event\.(?:issue\.)?number|github\.event\.inputs(?:\.|\[)|"
    r"(?<![\w.])(?:inputs|needs|steps|env)(?:\.|\[))",
    re.I,
)
_SHELL_CHECKOUT_RE = re.compile(
    r"\b(?:git(?:\.exe)?(?:\s+-\S+(?:\s+[^\s-]\S*)?)*\s+"
    r"(?:fetch|pull|checkout|switch|clone|worktree\s+add)"
    r"|gh(?:\.exe)?\s+(?:pr\s+checkout|repo\s+clone))\b",
    re.I,
)
_SHELL_UNTRUSTED_RE = re.compile(
    r"(?:github\.event\.pull_request\.(?:head|number|merge_commit_sha)"
    r"|github\.event\.workflow_run\.(?:head_(?:sha|branch|repository|commit)|display_title)"
    r"|github\.event\.(?:issue\.)?number|github\.event\.(?:issue|discussion)\.(?:title|body)"
    r"|github\.event\.(?:comment|review(?:_comment)?)\.body|github\.head_ref"
    r"|github\.event\.inputs(?:\.|\[)|(?<![\w.])(?:inputs|needs|steps)(?:\.|\[))",
    re.I,
)
_SCRIPT_INJECTION_RE = re.compile(
    r"(?:github\.event\.issue\.(?:title|body)|github\.event\.comment\.body"
    r"|github\.event\.discussion\.(?:title|body)|github\.event\.review(?:_comment)?\.body"
    r"|github\.event\.release\.(?:title|name|body)"
    r"|github\.event\.pull_request\.(?:title|body|head\.ref|head\.label)"
    r"|github\.event\.workflow_run\.(?:head_branch|display_title|head_commit\.)"
    r"|github\.event\.(?:head_commit\.|commits(?:\[[^\]]*\]|\.\*)?\.)"
    r"|github\.head_ref|github\.event\.inputs(?:\.|\[)|(?<![\w.])inputs(?:\.|\[)"
    r"|toJSON\s*\(\s*(?:github(?:\.event(?:\.[A-Za-z0-9_.\[\]]+)?)?|"
    r"inputs(?:\.[A-Za-z0-9_.\[\]]+)?)\s*\))",
    re.I,
)
_NPM_INSTALL_RE = re.compile(
    r"\bnpm(?:\.(?:cmd|exe))?(?:\s+(?:--(?:prefix|workspace|omit)(?:=\S+|\s+[^\s-]\S*)|"
    r"-[Cw]\s+[^\s-]\S*|-ws|--workspaces))*\s+(?:ci|clean-install|ic|install|i|add)\b",
    re.I,
)
_ECHO_PREFIX_RE = re.compile(r"^(?:echo|printf)\b", re.I)
_SHELL_META = frozenset(";&|<>()`$\\^#\r")
_NPM_VAL_FLAGS = frozenset({"--prefix", "-c", "-w", "--workspace", "--omit"})
_NPM_BOOL_FLAGS = frozenset({"-ws", "--workspaces", "--json", "--production", "--prod"})
_AUDIT_LEVELS = frozenset({"low", "moderate", "high", "critical"})
_SAFE_IF_VALUES = frozenset({"true", "success()"})


@dataclasses.dataclass(frozen=True)
class WorkflowFinding:
    """Single security or hygiene violation inside a GitHub Actions workflow."""

    rel_posix: str
    rule: str
    scope: str
    message: str


@dataclasses.dataclass(frozen=True)
class WorkflowAuditResult:
    """Aggregated outcome of scanning all repository GitHub Actions workflows."""

    total_files: int
    findings: list[WorkflowFinding]


def _iter_exprs(text: str) -> list[str]:
    """Extract ``${{ ... }}`` expressions in $O(N)$, respecting single quotes."""
    exprs: list[str] = []
    pos, n = 0, len(text)
    while (start := text.find("${{", pos)) != -1:
        i, end = start + 3, -1
        while i < n:
            if text[i] == "'":
                m = _SINGLE_QUOTE_RE.match(text, i)
                i = m.end() if m else n
                continue
            if text[i : i + 2] == "}}":
                end = i
                break
            i += 1
        if end == -1:
            break
        exprs.append(text[start + 3 : end].strip())
        pos = end + 2
    return exprs


def _norm_expr(expr: str) -> str:
    """Normalize bracket property notation to dot notation and erase string literals."""
    return _SINGLE_QUOTE_RE.sub("''", _BRACKET_PROP_RE.sub(r".\1", expr))


def _unwrap_expr(text: str) -> str:
    """Strip an optional outer ``${{ ... }}`` wrapper from a condition string."""
    s = text.strip()
    return s[3:-2].strip() if s.startswith("${{") and s.endswith("}}") else s


def _expr_tainted(expr: str, pattern: re.Pattern[str], tainted_env: set[str]) -> bool:
    """Return True if ``expr`` matches ``pattern`` or reads a tainted ``env`` key."""
    norm = _norm_expr(expr)
    if pattern.search(norm):
        return True
    if not tainted_env:
        return False
    return bool(_TOJSON_ENV_RE.search(norm)) or any(
        m.group(1).lower() in tainted_env for m in _ENV_REF_RE.finditer(norm)
    )


def _tainted_env(
    scopes: list[dict[str, str]], pattern: re.Pattern[str], *, raw_substr: str = ""
) -> set[str]:
    """Return lowercased ``env:`` keys tainted across workflow/job/step scopes."""
    tainted: set[str] = set()
    for scope in scopes:
        nxt = {
            k
            for k, v in scope.items()
            if (raw_substr and raw_substr in v.lower())
            or any(_expr_tainted(e, pattern, tainted) for e in _iter_exprs(v))
        }
        for k in scope:
            tainted.add(k) if k in nxt else tainted.discard(k)
    return tainted


def _job_has_repo_guard(
    job_id: str, jobs: dict[str, Any], visited: set[str] | None = None
) -> bool:
    """Return True if ``job_id`` or a ``needs:`` ancestor enforces same-repo guard."""
    seen = set() if visited is None else visited
    if job_id in seen or not isinstance((cfg := jobs.get(job_id)), dict):
        return False
    seen.add(job_id)
    norm = _norm_expr(_unwrap_expr(str(cfg.get("if") or "")))
    if (
        norm
        and "||" not in norm
        and not _UNARY_NOT_RE.search(norm)
        and any(_REPO_GUARD_RE.match(c.strip("() \t\r\n")) for c in norm.split("&&"))
    ):
        return True
    if (
        norm
        and norm.lower() != "success()"
        and (
            "||" in norm
            or _UNARY_NOT_RE.search(norm)
            or _UNSAFE_INHERIT_RE.search(norm)
        )
    ):
        return False
    raw = cfg.get("needs")
    parents = (
        [raw]
        if isinstance(raw, str)
        else [str(x) for x in raw]
        if isinstance(raw, list)
        else []
    )
    return any(_job_has_repo_guard(p, jobs, seen) for p in parents)


def _has_restricted_branches(wr_cfg: Any) -> bool:
    """Return True if ``on.workflow_run.branches`` lists concrete non-wildcard names."""
    raw = wr_cfg.get("branches") if isinstance(wr_cfg, dict) else None
    entries = [raw] if isinstance(raw, str) else raw
    if not isinstance(entries, list) or not entries:
        return False
    return all(
        isinstance(e, str)
        and bool(e.strip())
        and not (set(e.strip()) <= {"*", "?", "/"})
        for e in entries
    )


def _is_truthy(val: Any) -> bool:
    """Return True if a YAML boolean or expression flag is enabled/dynamic."""
    return val is True or (
        isinstance(val, str) and val.strip().lower() not in {"", "false"}
    )


def _consume_npm_opt(tokens: list[str], idx: int, *, audit_phase: bool) -> int | None:
    """Consume one allowlisted npm flag at ``idx`` and return next index, or ``None``."""
    low = tokens[idx].lower()
    nxt = tokens[idx + 1] if idx + 1 < len(tokens) else ""
    if low in _NPM_VAL_FLAGS:
        return idx + 2 if nxt and not nxt.startswith("-") else None
    if "=" in low:
        flag, val = low.split("=", 1)
        ok = (flag in _NPM_VAL_FLAGS and bool(val)) or (
            audit_phase and flag == "--audit-level" and val in _AUDIT_LEVELS
        )
        return idx + 1 if ok else None
    if audit_phase and low == "--audit-level":
        return idx + 2 if nxt.lower() in _AUDIT_LEVELS else None
    if low in _NPM_BOOL_FLAGS and (audit_phase or low in {"-ws", "--workspaces"}):
        return idx + 1
    return None


def _is_blocking_npm_audit(
    step: dict[str, Any], run_cmd: str, job_coe: Any, scopes: list[dict[str, str]]
) -> bool:
    """Enforce a strict single-command allowlist for blocking ``npm audit`` steps."""
    if _is_truthy(job_coe) or _is_truthy(step.get("continue-on-error")):
        return False
    raw_if = step.get("if")
    if raw_if is not None and _unwrap_expr(str(raw_if)).lower() not in _SAFE_IF_VALUES:
        return False
    merged = {k: v for s in scopes for k, v in s.items()}
    env_lvl = merged.get("npm_config_audit_level", "").strip().lower()
    if env_lvl and env_lvl not in _AUDIT_LEVELS:
        return False
    active = [
        s for ln in run_cmd.splitlines() if (s := ln.strip()) and not s.startswith("#")
    ]
    if (
        len(active) != 1
        or "${{" in active[0]
        or any(c in _SHELL_META for c in active[0])
    ):
        return False
    try:
        tokens = shlex.split(active[0])
    except ValueError:
        return False
    if not tokens or tokens[0].lower() not in {"npm", "npm.cmd", "npm.exe"}:
        return False
    idx = 1
    while idx < len(tokens) and tokens[idx].startswith("-"):
        if (next_i := _consume_npm_opt(tokens, idx, audit_phase=False)) is None:
            return False
        idx = next_i
    if idx >= len(tokens):
        return False
    sub = tokens[idx].lower()
    if sub == "run":
        return len(tokens) == idx + 2 and tokens[idx + 1].lower() == "audit"
    if sub != "audit":
        return False
    idx += 1
    while idx < len(tokens):
        if (next_i := _consume_npm_opt(tokens, idx, audit_phase=True)) is None:
            return False
        idx = next_i
    return True


def _base_action(ref: str) -> str:
    """Return lowercase ``owner/repo`` prefix for a GitHub action reference."""
    parts = [p for p in ref.strip().lower().split("/") if p]
    return f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else ref.strip().lower()


class _WorkflowScanner:
    """Per-file scanner holding workflow context and collected findings."""

    def __init__(self, rel: str, triggers: dict[str, Any], wf_env: Any) -> None:
        self.rel = rel
        self.triggers = set(triggers)
        self.privileged = bool(self.triggers & _PRIVILEGED_TRIGGERS)
        self.wr_branches = _has_restricted_branches(triggers.get("workflow_run"))
        self.wf_env = wf_env
        self.out: list[WorkflowFinding] = []

    def add(self, rule: str, scope: str, msg: str) -> None:
        """Append a finding scoped to the current workflow file."""
        self.out.append(WorkflowFinding(self.rel, rule, scope, msg))

    def check_permissions(self, data: dict[str, Any], jobs: dict[str, Any]) -> None:
        """Require explicit least-privilege ``permissions`` mappings."""
        top = data.get("permissions")
        if "permissions" in data and not isinstance(top, dict):
            self.add(
                "missing-permissions", "workflow", f"Non-mapping permissions: {top}."
            )
        elif not isinstance(top, dict) and (
            not jobs
            or any(
                not isinstance(c, dict) or not isinstance(c.get("permissions"), dict)
                for c in jobs.values()
            )
        ):
            self.add(
                "missing-permissions",
                "workflow",
                "Missing explicit permissions mapping.",
            )
        for jid, cfg in jobs.items():
            if (
                isinstance(cfg, dict)
                and "permissions" in cfg
                and not isinstance(cfg["permissions"], dict)
            ):
                msg = f"Non-mapping permissions: {cfg['permissions']}."
                self.add("missing-permissions", f"jobs.{jid}", msg)

    def check_uses(self, scope: str, uses: str) -> None:
        """Audit ``uses:`` references for pinning and Node 24+ official floors."""
        cleaned = uses.strip()
        if cleaned.startswith(("./", "docker://")):
            return
        if "@" not in cleaned:
            self.add(
                "unpinned-action", scope, f"Action `{cleaned}` lacks `@<tag|sha>`."
            )
            return
        action_ref, pin = cleaned.rsplit("@", 1)
        pin_clean = pin.strip()
        pin_low = pin_clean.lower()
        if (
            not pin_clean
            or pin_low in _MUTABLE_REFS
            or pin_low.startswith("refs/heads/")
        ):
            msg = f"Action `{cleaned}` uses mutable ref `@{pin_clean}`."
            self.add("unpinned-action", scope, msg)
            return
        slug = _base_action(action_ref)
        min_major = _MIN_MAJORS.get(slug)
        match = _MAJOR_REF_RE.match(pin_clean) if min_major is not None else None
        if min_major is not None and match and int(match.group(1)) < min_major:
            msg = f"Action `{cleaned}` is below `{slug}@v{min_major}+`."
            self.add("deprecated-node20-action", scope, msg)

    def check_checkout(
        self, scope: str, step: dict[str, Any], repo_guard: bool
    ) -> None:
        """Block untrusted ``actions/checkout`` ``ref``/``repository`` arguments."""
        with_cfg = step.get("with")
        if not self.privileged or not isinstance(with_cfg, dict):
            return
        for raw_k, raw_v in with_cfg.items():
            arg = str(raw_k).strip().lower()
            if arg not in {"ref", "repository"} or raw_v is None:
                continue
            val = str(raw_v)
            untrusted = bool(_UNTRUSTED_CHECKOUT_RE.search(val)) or any(
                _UNTRUSTED_CHECKOUT_RE.search(_norm_expr(e)) for e in _iter_exprs(val)
            )
            safe_wr = (
                self.triggers == {"workflow_run"}
                and self.wr_branches
                and repo_guard
                and arg == "ref"
                and bool(_SAFE_WR_REF_RE.match(val.strip()))
            )
            if untrusted and not safe_wr:
                msg = f"Unsafe `actions/checkout` `{raw_k}: {val}`."
                self.add("untrusted-checkout", scope, msg)

    def check_injection(
        self, scope: str, script: str, scopes: list[dict[str, str]]
    ) -> None:
        """Flag untrusted ``${{ ... }}`` expressions interpolated directly in scripts."""
        tainted = _tainted_env(scopes, _SCRIPT_INJECTION_RE)
        for expr in _iter_exprs(script):
            if _expr_tainted(expr, _SCRIPT_INJECTION_RE, tainted):
                msg = f"Direct `${{{{ {expr} }}}}` interpolation; pass via `env:`."
                self.add("script-injection", scope, msg)

    def check_shell_checkout(
        self, scope: str, run_cmd: str, scopes: list[dict[str, str]]
    ) -> None:
        """Flag shell ``git``/``gh`` checkouts referencing untrusted PR/workflow refs."""
        if not self.privileged:
            return
        checkout_lines = [
            ln
            for ln in run_cmd.splitlines()
            if not ln.lstrip().startswith("#") and _SHELL_CHECKOUT_RE.search(ln)
        ]
        if not checkout_lines:
            return
        body = "\n".join(checkout_lines)
        tainted = _tainted_env(scopes, _SHELL_UNTRUSTED_RE, raw_substr="refs/pull/")
        tainted_hit = (
            "refs/pull/" in body.lower()
            or any(
                _expr_tainted(e, _SHELL_UNTRUSTED_RE, tainted)
                for e in _iter_exprs(body)
            )
            or any(
                re.search(
                    rf"(?:\$\{{?(?:env:)?{re.escape(k)}\b|%{re.escape(k)}%)", body, re.I
                )
                for k in tainted
            )
        )
        if tainted_hit:
            msg = "Shell `git`/`gh` checkout references an untrusted ref."
            self.add("untrusted-checkout", scope, msg)

    def scan_steps(self, job_id: str, cfg: dict[str, Any], repo_guard: bool) -> None:
        """Audit all steps inside a single workflow job."""
        steps = cfg.get("steps")
        if not isinstance(steps, list):
            return
        has_install = has_audit = False
        job_env, job_coe = cfg.get("env"), cfg.get("continue-on-error")
        for idx, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                continue
            label = step.get("name") or step.get("id") or f"step#{idx}"
            scope = f"jobs.{job_id}.{label}"
            scopes = [
                {str(k).lower(): "" if v is None else str(v) for k, v in m.items()}
                for m in (self.wf_env, job_env, step.get("env"))
                if isinstance(m, dict)
            ]
            if isinstance((uses := step.get("uses")), str):
                self.check_uses(scope, uses)
                action = _base_action(uses.strip().rsplit("@", 1)[0])
                if action == "actions/checkout":
                    self.check_checkout(scope, step, repo_guard)
                elif action == "actions/github-script" and isinstance(
                    step.get("with"), dict
                ):
                    for k, v in step["with"].items():
                        if str(k).strip().lower() == "script" and isinstance(v, str):
                            self.check_injection(scope, v, scopes)
            if isinstance((run_cmd := step.get("run")), str):
                self.check_injection(scope, run_cmd, scopes)
                self.check_shell_checkout(scope, run_cmd, scopes)
                has_install = has_install or any(
                    (ln := r.strip())
                    and not ln.startswith("#")
                    and not _ECHO_PREFIX_RE.match(ln)
                    and bool(_NPM_INSTALL_RE.search(ln))
                    for r in run_cmd.splitlines()
                )
                has_audit = has_audit or _is_blocking_npm_audit(
                    step, run_cmd, job_coe, scopes
                )
        if has_install and not has_audit:
            msg = "Missing dedicated single-command blocking `npm audit` step."
            self.add("missing-npm-audit", f"jobs.{job_id}", msg)


def scan_workflow_file(path: pathlib.Path, rel_posix: str) -> list[WorkflowFinding]:
    """Scan a single GitHub Actions workflow YAML file for security violations."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        msg = f"Failed to parse YAML: {exc}"
        return [WorkflowFinding(rel_posix, "invalid-yaml", "workflow", msg)]
    if not isinstance(data, dict):
        msg = "Workflow root must be a YAML mapping."
        return [WorkflowFinding(rel_posix, "invalid-yaml", "workflow", msg)]
    # PyYAML 1.1 loads bare `on:` as boolean True.
    raw_on = data.get("on", data.get(True))
    triggers: dict[str, Any] = (
        {raw_on: None}
        if isinstance(raw_on, str)
        else {str(x): None for x in raw_on}
        if isinstance(raw_on, list)
        else {str(k): v for k, v in raw_on.items()}
        if isinstance(raw_on, dict)
        else {}
    )
    raw_jobs = data.get("jobs")
    jobs: dict[str, Any] = (
        {str(k): v for k, v in raw_jobs.items()} if isinstance(raw_jobs, dict) else {}
    )
    sc = _WorkflowScanner(rel_posix, triggers, data.get("env"))
    sc.check_permissions(data, jobs)
    if "workflow_run" in triggers and not sc.wr_branches:
        sc.add(
            "untrusted-checkout",
            "on.workflow_run",
            "`on.workflow_run` must restrict `branches:`.",
        )
    for jid, cfg in jobs.items():
        if not isinstance(cfg, dict):
            continue
        repo_guard = _job_has_repo_guard(str(jid), jobs)
        if "workflow_run" in triggers and not repo_guard:
            msg = "`workflow_run` job must guard `head_repository.full_name == github.repository`."
            sc.add("untrusted-checkout", f"jobs.{jid}", msg)
        if isinstance(cfg.get("uses"), str):
            sc.check_uses(f"jobs.{jid}", cfg["uses"])
        sc.scan_steps(str(jid), cfg, repo_guard)
    return sc.out


def audit_repo(repo_root: pathlib.Path = REPO) -> WorkflowAuditResult:
    """Scan all ``.github/workflows/*.y*ml`` files under ``repo_root``."""
    wf_dir = repo_root / WORKFLOWS_REL_DIR
    if not wf_dir.is_dir():
        return WorkflowAuditResult(total_files=0, findings=[])
    paths = sorted(
        p for p in wf_dir.iterdir() if p.is_file() and p.suffix in {".yml", ".yaml"}
    )
    findings = [
        f
        for p in paths
        for f in scan_workflow_file(p, p.relative_to(repo_root).as_posix())
    ]
    return WorkflowAuditResult(total_files=len(paths), findings=findings)


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint returning ``0`` when all workflows pass or ``1`` on findings."""
    parser = argparse.ArgumentParser(
        description="Static security audit for GitHub Actions workflows."
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO),
        help="Repository root containing .github/workflows.",
    )
    res = audit_repo(pathlib.Path(parser.parse_args(argv).repo_root))
    if res.findings:
        for f in res.findings:
            print(
                f"[WORKFLOW-SECURITY VIOLATION] {f.rel_posix} ({f.scope}) [{f.rule}]: {f.message}",
                file=sys.stderr,
            )
        print(
            f"[WORKFLOW-SECURITY] Failed: {len(res.findings)} violation(s) across {res.total_files} file(s).",
            file=sys.stderr,
        )
        return 1
    print(
        f"[WORKFLOW-SECURITY] OK: 0 violations across {res.total_files} workflow file(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
