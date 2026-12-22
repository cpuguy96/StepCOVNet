#!/usr/bin/env python3
"""AST hygiene gate blocking hardcoded math constants and inline magic floats.

Enforces two structural rules across ``src/``, ``scripts/``, and ``tools/`` with
**no inline comment opt-out** (if a high-precision number is legitimately
empirical, bind it to a named module-level ``UPPER_CASE`` constant; if it is a
mathematical constant, compute it symbolically with ``math.*``):

1. **Unconditional math-constant ban (`>= 5` decimal digits):** High-precision
   approximations of closed-form mathematical constants (e.g. ``1.38629436...``,
   ``3.14159``, ``0.69315``, ``2.71828``, ``1.41421``) are forbidden everywhere,
   including inside module constants — write ``math.log(4)``, ``math.pi``, etc.
2. **Named-constant requirement (`>= 6` decimal/sig digits):** Any other
   high-precision float literal (e.g. ``3.17805383``, ``0.831654``) is forbidden
   inline inside functions, classes, or expressions and must be defined in a
   top-level ``UPPER_CASE`` constant assignment.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import math
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
SCAN_DIRS: tuple[str, ...] = ("src", "scripts", "tools")
MIN_CATALOG_DECIMALS = 5
MIN_INLINE_CONST_DECIMALS = 6
_UPPER_CONST_RE = re.compile(r"^_?[A-Z][A-Z0-9_]*$")


def _build_known_math_constants() -> tuple[tuple[str, float], ...]:
    """Build catalog of common mathematical constants for 5+ digit checks.

    Returns:
        Tuple of ``(symbolic_expression, exact_value)`` pairs.
    """
    entries: list[tuple[str, float]] = [
        ("math.pi", math.pi),
        ("2 * math.pi", 2.0 * math.pi),
        ("math.pi / 2", math.pi / 2.0),
        ("math.pi / 4", math.pi / 4.0),
        ("math.pi / 180", math.pi / 180.0),
        ("180 / math.pi", 180.0 / math.pi),
        ("math.e", math.e),
        ("1 / math.e", 1.0 / math.e),
        ("0.5 * math.log(2 * math.pi)", 0.5 * math.log(2.0 * math.pi)),
        ("math.sqrt(2 * math.pi)", math.sqrt(2.0 * math.pi)),
        ("math.sqrt(2 / math.pi)", math.sqrt(2.0 / math.pi)),
        ("1 / math.sqrt(2 * math.pi)", 1.0 / math.sqrt(2.0 * math.pi)),
        ("math.log10(2)", math.log10(2.0)),
        ("math.log10(math.e)", math.log10(math.e)),
        ("math.log2(math.e)", math.log2(math.e)),
        ("math.log2(10)", math.log2(10.0)),
        ("20 / math.log(10)", 20.0 / math.log(10.0)),
        ("10 / math.log(10)", 10.0 / math.log(10.0)),
    ]
    for k in (2, 3, 4, 5, 6, 8, 10, 16, 17, 48, 256, 258):
        val = math.log(float(k))
        entries.append((f"math.log({k})", val))
        entries.append((f"1 / math.log({k})", 1.0 / val))
    for k in (2, 3, 5, 6, 8, 10):
        val = math.sqrt(float(k))
        entries.append((f"math.sqrt({k})", val))
        entries.append((f"1 / math.sqrt({k})", 1.0 / val))
    return tuple(entries)


KNOWN_MATH_CONSTANTS: tuple[tuple[str, float], ...] = _build_known_math_constants()


@dataclasses.dataclass(frozen=True)
class MagicMathFinding:
    """Single disallowed hardcoded float literal found in Python source.

    Attributes:
        rel_posix: Repo-relative POSIX path to the source file.
        lineno: 1-based line number of the float literal.
        literal: Raw literal text as written in source.
        reason: Matched symbolic expression or named-constant rule explanation.
        line_text: Stripped source line for diagnostic output.
    """

    rel_posix: str
    lineno: int
    literal: str
    reason: str
    line_text: str


@dataclasses.dataclass(frozen=True)
class MagicMathAuditResult:
    """Aggregated result of scanning repository source files.

    Attributes:
        total_files: Number of ``.py`` files scanned.
        findings: All disallowed hardcoded float literals.
    """

    total_files: int
    findings: list[MagicMathFinding]


def _module_constant_node_ids(tree: ast.Module) -> set[int]:
    """Return AST node ids inside top-level ``UPPER_CASE`` constant assignments.

    Args:
        tree: Parsed module AST.

    Returns:
        Set of ``id(node)`` values nested under module-level ``UPPER_CASE``
        constant definitions (both plain and annotated assignments).
    """
    allowed: set[int] = set()
    for stmt in tree.body:
        target_names: list[str] = []
        value: ast.AST | None = None
        if isinstance(stmt, ast.Assign):
            if all(isinstance(t, ast.Name) for t in stmt.targets):
                target_names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_names = [stmt.target.id]
            value = stmt.value
        if (
            value is not None
            and target_names
            and all(_UPPER_CONST_RE.match(name) for name in target_names)
        ):
            for sub in ast.walk(value):
                allowed.add(id(sub))
    return allowed


def _classify_float_literal(
    literal_text: str,
    value: float,
    *,
    in_module_constant: bool,
) -> str | None:
    """Check whether a float literal violates math-constant or named-constant rules.

    Args:
        literal_text: Raw numeric literal source segment.
        value: Parsed Python ``float`` value of the literal.
        in_module_constant: True when the literal is defined inside a top-level
            ``UPPER_CASE`` constant assignment.

    Returns:
        Human-readable violation reason, or ``None`` when allowed.
    """
    cleaned = literal_text.strip().replace("_", "").lower()
    if "e" in cleaned:
        mantissa, exp_str = cleaned.split("e", 1)
        _, _, frac_part = mantissa.partition(".")
        sig_digits = len(mantissa.replace(".", "").lstrip("0"))
        exp_val = int(exp_str)
        tol = (
            min(1e-5, 1.0 * (10.0 ** (exp_val - len(frac_part))))
            if sig_digits >= MIN_CATALOG_DECIMALS + 1
            else None
        )
        needs_named_const = sig_digits >= MIN_INLINE_CONST_DECIMALS
    else:
        _, _, dec_part = cleaned.partition(".")
        n_dec = len(dec_part)
        tol = (
            min(1e-5, 1.0 * (10.0 ** (-n_dec)))
            if n_dec >= MIN_CATALOG_DECIMALS
            else None
        )
        needs_named_const = n_dec >= MIN_INLINE_CONST_DECIMALS

    if tol is not None:
        abs_val = abs(value)
        best_expr: str | None = None
        best_err = tol
        for expr, target in KNOWN_MATH_CONSTANTS:
            err = abs(abs_val - target)
            if err <= best_err:
                best_err = err
                best_expr = expr
        if best_expr is not None:
            return f"approximates `{best_expr}` — use `{best_expr}` instead"

    if needs_named_const and not in_module_constant:
        return (
            f"unnamed inline high-precision float (>={MIN_INLINE_CONST_DECIMALS} digits); "
            "hoist to a named module-level UPPER_CASE constant or symbolic expression"
        )
    return None


def scan_file(path: pathlib.Path, rel_posix: str) -> list[MagicMathFinding]:
    """Scan a single Python source file for disallowed magic float literals.

    Args:
        path: Path to the Python file to inspect.
        rel_posix: Repo-relative POSIX path recorded in returned findings.

    Returns:
        List of :class:`MagicMathFinding` entries in source order.
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    lines = source.splitlines()
    const_node_ids = _module_constant_node_ids(tree)
    findings: list[MagicMathFinding] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, float)):
            continue
        seg = ast.get_source_segment(source, node) or ""
        reason = _classify_float_literal(
            seg,
            float(node.value),
            in_module_constant=id(node) in const_node_ids,
        )
        if reason is None:
            continue
        lineno = getattr(node, "lineno", 0)
        line_text = lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""
        findings.append(
            MagicMathFinding(
                rel_posix=rel_posix,
                lineno=lineno,
                literal=seg,
                reason=reason,
                line_text=line_text,
            )
        )
    findings.sort(key=lambda item: (item.lineno, item.literal))
    return findings


def audit_repo(repo_root: pathlib.Path) -> MagicMathAuditResult:
    """Audit ``src/``, ``scripts/``, and ``tools/`` for disallowed magic floats.

    Args:
        repo_root: Repository root directory.

    Returns:
        Populated :class:`MagicMathAuditResult`.
    """
    total_files = 0
    findings: list[MagicMathFinding] = []
    for base_name in SCAN_DIRS:
        base_dir = repo_root / base_name
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob("*.py")):
            total_files += 1
            rel = path.relative_to(repo_root).as_posix()
            findings.extend(scan_file(path, rel))
    return MagicMathAuditResult(total_files=total_files, findings=findings)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the magic-math audit tool.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Block hardcoded math constants and unnamed inline high-precision floats "
            "(e.g. 1.38629436...) across src/, scripts/, and tools/."
        )
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO),
        help="Repository root directory (default: current repo).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the hardcoded magic-float audit CLI.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code ``0`` when clean, ``1`` when violations are found.
    """
    args = _parse_args(argv)
    repo_root = pathlib.Path(args.repo_root).resolve()
    result = audit_repo(repo_root)
    print(
        f"Checked {result.total_files} Python files across src/, scripts/, and tools/: "
        f"{len(result.findings)} disallowed magic float literal(s)."
    )
    if not result.findings:
        return 0
    print("\n[MAGIC-MATH VIOLATION]", file=sys.stderr)
    for item in result.findings:
        print(
            f"  {item.rel_posix}:{item.lineno}: literal {item.literal} "
            f"({item.reason}) | {item.line_text}",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
