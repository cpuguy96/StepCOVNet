#!/usr/bin/env python3
"""Emit GitHub Actions failure annotations from pytest JUnit XML or pyright JSON.

GitHub Actions surfaces ``::error`` workflow commands as Check Run annotations,
which are readable via the public REST API without browser sign-in or downloaded
raw logs. Keeping annotations concise and capped at ``--max-annotations`` ensures
every CI failure immediately shows exact failing test names, file/line, and a
copy-pasteable local ``pre_submit.py`` reproduction command.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from typing import Any


def escape_workflow_value(text: str) -> str:
    """Escape message body for GitHub Actions workflow commands."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_workflow_property(text: str) -> str:
    """Escape a property value (``file``, ``title``, etc.) in workflow commands."""
    return escape_workflow_value(text).replace(":", "%3A").replace(",", "%2C")


def _workflow_error(
    message: str,
    *,
    title: str,
    file_path: str | None = None,
    line: int | None = None,
    col: int | None = None,
) -> str:
    props: list[str] = []
    if file_path:
        props.append(f"file={escape_workflow_property(file_path)}")
    if line is not None and line > 0:
        props.append(f"line={int(line)}")
    if col is not None and col > 0:
        props.append(f"col={int(col)}")
    props.append(f"title={escape_workflow_property(title)}")
    return f"::error {','.join(props)}::{escape_workflow_value(message)}"


def _to_repo_relative(raw_path: str, repo_root: pathlib.Path) -> str:
    cleaned = raw_path.strip()
    if not cleaned:
        return ""
    p = pathlib.Path(cleaned)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    return cleaned.replace("\\", "/").lstrip("./")


def resolve_junit_test_file(
    file_attr: str, classname: str, *, repo_root: pathlib.Path
) -> str | None:
    """Resolve a repo-relative test file path from JUnit ``file`` or ``classname``."""
    if file_attr:
        rel = _to_repo_relative(file_attr, repo_root)
        if rel:
            return rel
    parts = [part for part in classname.split(".") if part]
    for end in range(len(parts), 0, -1):
        candidate = f"{'/'.join(parts[:end])}.py"
        if (repo_root / candidate).is_file():
            return candidate
    if parts and parts[0] == "tests" and len(parts) >= 2:
        return f"{'/'.join(parts[:-1])}.py"
    return None


def _short_failure_summary(text: str, *, limit: int = 240) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "Assertion or runtime failure"
    err_lines = [ln for ln in lines if ln.startswith("E   ")]
    if err_lines:
        picked = err_lines[-1][4:].strip()
    else:
        # Prefer the final assertion/error line if present, else the first line.
        picked = lines[-1] if len(lines[-1]) <= limit else lines[0]
    if len(picked) > limit:
        return picked[: limit - 3] + "..."
    return picked


def parse_junit_failures(
    xml_path: pathlib.Path, *, repo_root: pathlib.Path
) -> list[dict[str, str]]:
    """Extract failing and error testcases from pytest JUnit XML output."""
    if not xml_path.is_file():
        return []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    failures: list[dict[str, str]] = []
    for tc in root.iter("testcase"):
        issue_el = tc.find("failure")
        kind = "failure"
        if issue_el is None:
            issue_el = tc.find("error")
            kind = "error"
        if issue_el is None:
            continue
        name = str(tc.attrib.get("name") or "").strip()
        classname = str(tc.attrib.get("classname") or "").strip()
        file_attr = str(tc.attrib.get("file") or "").strip()
        resolved_file = resolve_junit_test_file(
            file_attr, classname, repo_root=repo_root
        )
        raw_msg = str(issue_el.attrib.get("message") or "").strip()
        raw_body = (issue_el.text or "").strip()
        use_body = bool(
            raw_body and (not raw_msg or "full report in element text" in raw_msg)
        )
        summary = _short_failure_summary(raw_body if use_body else raw_msg)
        failures.append(
            {
                "kind": kind,
                "name": name,
                "classname": classname,
                "file": resolved_file or "",
                "summary": summary,
            }
        )
    return failures


def _build_repro_hint(file_path: str, test_name: str) -> str:
    base_name = test_name.split("[", 1)[0].strip()
    if file_path and base_name:
        return (
            "repro: python pre_submit.py --skip-install --skip-nbmake "
            f"--skip-test-diff-check --no-cov --tests {file_path} -k {base_name}"
        )
    if base_name:
        return (
            "repro: python pre_submit.py --skip-install --skip-nbmake "
            f"--skip-test-diff-check --no-cov -k {base_name}"
        )
    return "repro: python pre_submit.py --skip-install --skip-nbmake --no-cov"


def emit_junit_annotations(
    xml_path: pathlib.Path, *, max_annotations: int = 10, repo_root: pathlib.Path
) -> list[str]:
    """Build workflow annotation lines for failing JUnit testcases."""
    if not xml_path.is_file():
        return [
            _workflow_error(
                f"JUnit XML report not found at {xml_path}",
                title="pytest: missing JUnit XML",
            )
        ]
    try:
        failures = parse_junit_failures(xml_path, repo_root=repo_root)
    except ET.ParseError as exc:
        return [
            _workflow_error(
                f"Failed to parse JUnit XML {xml_path}: {exc}",
                title="pytest: unreadable JUnit XML",
            )
        ]
    if not failures:
        return []

    cap = max(1, int(max_annotations))
    lines: list[str] = []
    overflow = len(failures) - cap
    emit_count = cap - 1 if overflow > 0 and cap > 1 else min(len(failures), cap)

    for item in failures[:emit_count]:
        test_label = (
            f"{item['file']}::{item['name']}"
            if item["file"]
            else f"{item['classname']}::{item['name']}".strip(":")
        )
        repro = _build_repro_hint(item["file"], item["name"])
        lines.append(
            _workflow_error(
                f"{item['summary']} | {repro}",
                title=f"pytest ({item['kind']}): {test_label}",
                file_path=item["file"] or None,
            )
        )

    if overflow > 0:
        remaining_names = ", ".join(
            f.get("name") or f.get("classname") or "?" for f in failures[emit_count:]
        )
        if len(remaining_names) > 300:
            remaining_names = remaining_names[:297] + "..."
        lines.append(
            _workflow_error(
                f"{len(failures) - emit_count} additional test failures: {remaining_names}",
                title="pytest: additional failing tests",
            )
        )
    return lines


def emit_pyright_annotations(
    json_path: pathlib.Path, *, max_annotations: int = 10, repo_root: pathlib.Path
) -> tuple[list[str], int]:
    """Format pyright JSON diagnostics and return ``(lines, exit_code)``."""
    if not json_path.is_file():
        return [
            _workflow_error(
                f"Pyright JSON report not found at {json_path}",
                title="pyright: missing output JSON",
            )
        ], 1

    try:
        payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [
            _workflow_error(
                f"Failed to parse pyright JSON {json_path}: {exc}",
                title="pyright: invalid output JSON",
            )
        ], 1

    diagnostics = [
        d
        for d in payload.get("generalDiagnostics", [])
        if str(d.get("severity") or "").lower() == "error"
    ]
    summary = payload.get("summary") or {}
    error_count = int(summary.get("errorCount") or len(diagnostics))
    out_lines: list[str] = []

    for diag in diagnostics:
        rel_file = _to_repo_relative(str(diag.get("file") or ""), repo_root)
        rng = diag.get("range") or {}
        start = rng.get("start") or {}
        line_num = int(start.get("line", 0)) + 1
        col_num = int(start.get("character", 0)) + 1
        rule = str(diag.get("rule") or "typeError")
        msg = " ".join(str(diag.get("message") or "").split())
        out_lines.append(f"{rel_file}:{line_num}:{col_num} - error ({rule}): {msg}")

    cap = max(1, int(max_annotations))
    for diag in diagnostics[:cap]:
        rel_file = _to_repo_relative(str(diag.get("file") or ""), repo_root)
        rng = diag.get("range") or {}
        start = rng.get("start") or {}
        line_num = int(start.get("line", 0)) + 1
        col_num = int(start.get("character", 0)) + 1
        rule = str(diag.get("rule") or "typeError")
        msg = " ".join(str(diag.get("message") or "").split())
        out_lines.append(
            _workflow_error(
                msg,
                title=f"pyright ({rule})",
                file_path=rel_file or None,
                line=line_num,
                col=col_num,
            )
        )

    out_lines.append(
        f"pyright summary: {error_count} error(s), "
        f"{int(summary.get('warningCount') or 0)} warning(s)"
    )
    return out_lines, (1 if error_count > 0 or diagnostics else 0)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``junit`` and ``pyright`` annotation emitters."""
    parser = argparse.ArgumentParser(
        description="Emit GitHub Actions annotations from CI reports."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_junit = sub.add_parser("junit", help="Emit ::error lines from pytest JUnit XML.")
    p_junit.add_argument("xml_path", help="Path to pytest --junitxml output.")
    p_junit.add_argument("--max-annotations", type=int, default=10)
    p_junit.add_argument("--repo-root", default=".")

    p_pyright = sub.add_parser(
        "pyright", help="Print pyright errors, emit ::error lines, and set exit code."
    )
    p_pyright.add_argument("json_path", help="Path to pyright --outputjson file.")
    p_pyright.add_argument("--max-annotations", type=int, default=10)
    p_pyright.add_argument("--repo-root", default=".")

    args = parser.parse_args(argv)
    repo_root = pathlib.Path(args.repo_root).resolve()
    if args.command == "junit":
        for line in emit_junit_annotations(
            pathlib.Path(args.xml_path),
            max_annotations=int(args.max_annotations),
            repo_root=repo_root,
        ):
            print(line, flush=True)
        return 0

    lines, exit_code = emit_pyright_annotations(
        pathlib.Path(args.json_path),
        max_annotations=int(args.max_annotations),
        repo_root=repo_root,
    )
    for line in lines:
        print(line, flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
