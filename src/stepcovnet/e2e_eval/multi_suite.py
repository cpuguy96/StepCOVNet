"""Single-process multi-suite E2E evaluation orchestration, signatures, and I/O."""

from __future__ import annotations

import collections.abc
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import tempfile
from typing import Any

from stepcovnet.e2e_eval import multi_suite_summary, types

__all__ = [
    "CANONICAL_4_SUITES",
    "CANONICAL_5_SUITES",
    "SuiteSpec",
    "atomic_write_json",
    "build_multi_suite_summary",
    "build_multi_suite_sweep_summary",
    "compute_suite_run_signature",
    "format_multi_suite_sweep_table",
    "format_multi_suite_table",
    "load_existing_suite_report",
    "load_existing_sweep_reports",
    "parse_suite_specs",
    "run_multi_suite_eval",
    "suite_report_path",
]

CANONICAL_4_SUITES = multi_suite_summary.CANONICAL_4_SUITES
CANONICAL_5_SUITES = multi_suite_summary.CANONICAL_5_SUITES
build_multi_suite_summary = multi_suite_summary.build_multi_suite_summary
build_multi_suite_sweep_summary = multi_suite_summary.build_multi_suite_sweep_summary
format_multi_suite_table = multi_suite_summary.format_multi_suite_table
format_multi_suite_sweep_table = multi_suite_summary.format_multi_suite_sweep_table

_SUITE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_RESERVED_SUITE_NAMES: frozenset[str] = frozenset({"multi_suite_summary"})


@dataclasses.dataclass(frozen=True)
class SuiteSpec:
    """Named evaluation suite mapped to one or more training index manifests.

    Attributes:
        name: Safe suite identifier used for output filenames and summary rows.
        training_index_paths: Non-empty tuple of manifest paths for this suite.
    """

    name: str
    training_index_paths: tuple[str, ...]


def atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    """Atomically write JSON ``payload`` to ``path`` via sibling temp file replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp.json",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            tmp_file.write(json.dumps(payload, indent=2) + "\n")
            tmp_file.flush()
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _path_stat_tag(raw_path: str | None) -> str:
    """Return normalized path plus ``mtime_ns:size`` stat tag when file exists."""
    if not raw_path:
        return ""
    path = pathlib.Path(raw_path)
    if path.is_file():
        st = path.stat()
        return f"{path.resolve(strict=False).as_posix()}@{st.st_mtime_ns}:{st.st_size}"
    return path.as_posix()


def compute_suite_run_signature(
    *,
    suite: SuiteSpec,
    split: str,
    exclude_normalized_ids: collections.abc.Collection[str],
    exclude_bundles: collections.abc.Collection[str],
    exclude_difficulties: collections.abc.Collection[str],
    max_songs: int,
    difficulties: collections.abc.Sequence[str] | None,
    modes: collections.abc.Sequence[str],
    seeds: collections.abc.Sequence[int] | None,
    check_silence_fp: bool,
    onset_paths: collections.abc.Sequence[str],
    onset_weights: collections.abc.Sequence[float] | None,
    onset_hold_weights: collections.abc.Sequence[float] | None,
    onset_jump_weights: collections.abc.Sequence[float] | None,
    onset_intro_weights: collections.abc.Sequence[float] | None,
    onset_combiner_path: str | None = None,
    arrow_paths: collections.abc.Sequence[str],
    arrow_weights: collections.abc.Sequence[float] | None,
    arrow_blend_mode: str,
    arrow_meta_stacker_path: str | None,
    selection_weight_int8: bool,
    decoding: types.E2eDecodingConfig,
    sweep_cfgs: collections.abc.Sequence[types.E2eDecodingConfig] | None,
    run_name: str,
) -> str:
    """Build a deterministic SHA-256 signature validating ``--skip_existing_outputs`` reuse.

    Args:
        suite: Target :class:`SuiteSpec`.
        split: Manifest split name.
        exclude_normalized_ids: Excluded normalized song IDs.
        exclude_bundles: Excluded bundle names.
        exclude_difficulties: Excluded difficulty names.
        max_songs: Deterministic song cap (0 = all).
        difficulties: Optional selected difficulties filter.
        modes: Requested evaluation modes.
        seeds: Optional explicit seed list.
        check_silence_fp: Whether Stage-1 silence grounding check is enabled.
        onset_paths: Resolved Stage-1 checkpoint paths.
        onset_weights: Optional Stage-1 ensemble weights.
        onset_hold_weights: Optional Stage-1 hold-head weights.
        onset_jump_weights: Optional Stage-1 jump-head weights.
        onset_intro_weights: Optional Stage-1 intro-region weights.
        arrow_paths: Resolved Stage-2 checkpoint paths.
        arrow_weights: Optional Stage-2 ensemble weights.
        arrow_blend_mode: Stage-2 ensemble blend mode.
        arrow_meta_stacker_path: Optional Stage-2 meta-stacker checkpoint path.
        selection_weight_int8: Whether Stage-2 INT8 weight packing is enabled.
        decoding: Base Stage-1/Stage-2 decoding config.
        sweep_cfgs: Optional ordered sweep configs when ``--sweep_config`` is active.
        run_name: Effective per-suite run name or sweep prefix.

    Returns:
        32-character hexadecimal SHA-256 run signature.
    """
    payload = {
        "schema_version": types.SCHEMA_VERSION,
        "suite_name": suite.name,
        "training_index_paths": [_path_stat_tag(p) for p in suite.training_index_paths],
        "split": str(split),
        "exclude_normalized_ids": sorted(str(x) for x in exclude_normalized_ids),
        "exclude_bundles": sorted(str(x) for x in exclude_bundles),
        "exclude_difficulties": sorted(str(x) for x in exclude_difficulties),
        "max_songs": int(max_songs),
        "difficulties": (
            [str(d) for d in difficulties] if difficulties is not None else None
        ),
        "modes": [str(m) for m in modes],
        "seeds": ([int(s) for s in seeds] if seeds else [int(decoding.seed)]),
        "check_silence_fp": bool(check_silence_fp),
        "onset_paths": [_path_stat_tag(p) for p in onset_paths],
        "onset_weights": [float(w) for w in onset_weights] if onset_weights else None,
        "onset_hold_weights": (
            [float(w) for w in onset_hold_weights] if onset_hold_weights else None
        ),
        "onset_jump_weights": (
            [float(w) for w in onset_jump_weights] if onset_jump_weights else None
        ),
        "onset_intro_weights": (
            [float(w) for w in onset_intro_weights] if onset_intro_weights else None
        ),
        **(
            {"onset_combiner_path": _path_stat_tag(onset_combiner_path)}
            if onset_combiner_path
            else {}
        ),
        "arrow_paths": [_path_stat_tag(p) for p in arrow_paths],
        "arrow_weights": [float(w) for w in arrow_weights] if arrow_weights else None,
        "arrow_blend_mode": str(arrow_blend_mode),
        "arrow_meta_stacker_path": _path_stat_tag(arrow_meta_stacker_path),
        "selection_weight_int8": bool(selection_weight_int8),
        "decoding": (
            [
                {
                    **dataclasses.asdict(c),
                    "selection_kind_planner_path": _path_stat_tag(
                        c.selection_kind_planner_path
                    ),
                    "selection_kind_planner_paths": (
                        [_path_stat_tag(p) for p in c.selection_kind_planner_paths]
                        if c.selection_kind_planner_paths
                        else None
                    ),
                    "selection_kind_planner_weights": (
                        [float(w) for w in c.selection_kind_planner_weights]
                        if c.selection_kind_planner_weights is not None
                        else None
                    ),
                    "selection_learned_verifier_path": _path_stat_tag(
                        c.selection_learned_verifier_path
                    ),
                }
                for c in sweep_cfgs
            ]
            if sweep_cfgs is not None
            else {
                **dataclasses.asdict(decoding),
                "selection_kind_planner_path": _path_stat_tag(
                    decoding.selection_kind_planner_path
                ),
                "selection_kind_planner_paths": (
                    [_path_stat_tag(p) for p in decoding.selection_kind_planner_paths]
                    if decoding.selection_kind_planner_paths
                    else None
                ),
                "selection_kind_planner_weights": (
                    [float(w) for w in decoding.selection_kind_planner_weights]
                    if decoding.selection_kind_planner_weights is not None
                    else None
                ),
                "selection_learned_verifier_path": _path_stat_tag(
                    decoding.selection_learned_verifier_path
                ),
            }
        ),
        "run_name": str(run_name),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def parse_suite_specs(raw_specs: collections.abc.Sequence[str]) -> list[SuiteSpec]:
    """Parse ``NAME=PATH[,PATH2...]`` tokens into validated :class:`SuiteSpec` items.

    Args:
        raw_specs: Sequence of ``NAME=PATH[,PATH2...]`` CLI tokens.

    Returns:
        Ordered list of validated :class:`SuiteSpec` entries.

    Raises:
        ValueError: If ``raw_specs`` is empty, malformed, contains invalid/reserved/
            duplicate suite names, or omits manifest paths.
    """
    if not raw_specs:
        raise ValueError("--suite_specs requires at least one NAME=PATH entry.")
    specs: list[SuiteSpec] = []
    seen_lower: set[str] = set()
    for raw in raw_specs:
        token = str(raw).strip()
        if "=" not in token:
            raise ValueError(
                f"Invalid --suite_specs entry {raw!r}; expected NAME=PATH[,PATH2...]."
            )
        name_raw, paths_raw = token.split("=", 1)
        name = name_raw.strip()
        if not _SUITE_NAME_RE.match(name):
            raise ValueError(
                f"Invalid suite name {name!r}; must match {_SUITE_NAME_RE.pattern}."
            )
        lowered = name.lower()
        if lowered in _RESERVED_SUITE_NAMES:
            raise ValueError(f"Reserved suite name in --suite_specs: {name!r}.")
        if lowered in seen_lower:
            raise ValueError(f"Duplicate suite name in --suite_specs: {name!r}.")
        paths = tuple(p.strip() for p in paths_raw.split(",") if p.strip())
        if not paths:
            raise ValueError(
                f"Suite {name!r} in --suite_specs has no manifest paths after '='."
            )
        seen_lower.add(lowered)
        specs.append(SuiteSpec(name=name, training_index_paths=paths))
    return specs


def suite_report_path(
    output_dir: pathlib.Path,
    suite_name: str,
    *,
    is_sweep: bool,
) -> pathlib.Path:
    """Return canonical per-suite JSON report path inside ``output_dir``."""
    if is_sweep:
        return output_dir / suite_name / "sweep_ranked.json"
    return output_dir / f"{suite_name}.json"


def _has_valid_modes(
    payload: Any,
    modes: collections.abc.Sequence[str],
) -> bool:
    """Return True iff ``payload`` is a report dict with finite numeric ``e2e_score``."""
    if not isinstance(payload, dict):
        return False
    mode_map = payload.get("modes")
    if not isinstance(mode_map, dict):
        return False
    for mode in modes:
        entry = mode_map.get(mode)
        if not isinstance(entry, dict):
            return False
        score = entry.get("e2e_score")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            return False
    return True


def load_existing_suite_report(
    path: pathlib.Path,
    *,
    modes: collections.abc.Sequence[str],
    expected_signature: str = "",
) -> dict[str, Any] | None:
    """Load an existing single-eval suite JSON report if valid and matching signature.

    Args:
        path: Expected per-suite JSON file path.
        modes: Required evaluation mode names.
        expected_signature: Optional run signature required to match
            ``payload["metadata"]["multi_suite_signature"]``.

    Returns:
        Parsed report dict if valid and matching, otherwise ``None``.
    """
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not _has_valid_modes(payload, modes):
        return None
    if expected_signature:
        meta = payload.get("metadata")
        stored_sig = (
            str(meta.get("multi_suite_signature", "")) if isinstance(meta, dict) else ""
        )
        if stored_sig != expected_signature:
            return None
    return payload


def load_existing_sweep_reports(
    path: pathlib.Path,
    *,
    modes: collections.abc.Sequence[str],
    expected_count: int,
    expected_signature: str = "",
) -> list[dict[str, Any]] | None:
    """Load an existing ranked sweep JSON report if complete and matching signature.

    Args:
        path: Expected per-suite ``sweep_ranked.json`` path.
        modes: Required evaluation mode names.
        expected_count: Expected number of sweep candidate reports.
        expected_signature: Optional run signature required to match
            ``payload["multi_suite_signature"]``.

    Returns:
        List of candidate report dicts if complete and matching, otherwise ``None``.
    """
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if (
        expected_signature
        and str(payload.get("multi_suite_signature", "")) != expected_signature
    ):
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != int(expected_count):
        return None
    if not all(_has_valid_modes(rep, modes) for rep in candidates):
        return None
    return candidates


def run_multi_suite_eval(
    suite_specs: collections.abc.Sequence[SuiteSpec],
    *,
    output_dir: pathlib.Path,
    modes: collections.abc.Sequence[str],
    skip_existing_outputs: bool,
    is_sweep: bool,
    expected_sweep_count: int = 0,
    expected_signature_fn: collections.abc.Callable[[SuiteSpec], str] | None = None,
    eval_suite_fn: collections.abc.Callable[[SuiteSpec, pathlib.Path, str], Any],
) -> dict[str, Any]:
    """Run or reuse all ``suite_specs`` in one process and write ``multi_suite_summary.json``.

    Args:
        suite_specs: Validated suites to evaluate sequentially.
        output_dir: Directory storing per-suite reports and ``multi_suite_summary.json``.
        modes: Requested evaluation mode names.
        skip_existing_outputs: Reuse valid signature-matched per-suite reports when True.
        is_sweep: Whether ``eval_suite_fn`` runs a decoding sweep per suite.
        expected_sweep_count: Expected sweep candidate count when ``is_sweep`` is True.
        expected_signature_fn: Optional callable ``(suite_spec) -> signature`` used to
            validate existing reports before reusing them.
        eval_suite_fn: Callback ``(suite_spec, report_path, run_signature)`` returning
            either a single report dict or a ranked list of sweep candidate reports.

    Returns:
        Cross-suite summary dict persisted to ``output_dir / "multi_suite_summary.json"``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    reused_suites: set[str] = set()
    output_paths: dict[str, str] = {}
    results_by_suite: dict[str, Any] = {}
    kind_label = "sweep suite" if is_sweep else "suite"
    for suite in suite_specs:
        rep_path = suite_report_path(output_dir, suite.name, is_sweep=is_sweep)
        output_paths[suite.name] = str(rep_path)
        sig = expected_signature_fn(suite) if expected_signature_fn is not None else ""
        existing: Any = None
        if skip_existing_outputs:
            existing = (
                load_existing_sweep_reports(
                    rep_path,
                    modes=modes,
                    expected_count=expected_sweep_count,
                    expected_signature=sig,
                )
                if is_sweep
                else load_existing_suite_report(
                    rep_path,
                    modes=modes,
                    expected_signature=sig,
                )
            )
        if existing is not None:
            print(
                f"[multi-suite] Skipping {suite.name!r} (reusing existing {rep_path})",
                flush=True,
            )
            reused_suites.add(suite.name)
            results_by_suite[suite.name] = existing
            continue
        if skip_existing_outputs and rep_path.is_file():
            print(
                f"[multi-suite] Existing {rep_path} is stale/mismatched; "
                f"re-evaluating {kind_label} {suite.name!r}",
                flush=True,
            )
        else:
            print(
                f"[multi-suite] Evaluating {kind_label} {suite.name!r} -> {rep_path}",
                flush=True,
            )
        results_by_suite[suite.name] = eval_suite_fn(suite, rep_path, sig)

    if is_sweep:
        summary = build_multi_suite_sweep_summary(
            results_by_suite,
            modes=modes,
            reused_suites=reused_suites,
            output_paths=output_paths,
        )
        print(format_multi_suite_sweep_table(summary), flush=True)
    else:
        summary = build_multi_suite_summary(
            results_by_suite,
            modes=modes,
            reused_suites=reused_suites,
            output_paths=output_paths,
        )
        print(format_multi_suite_table(summary), flush=True)

    atomic_write_json(output_dir / "multi_suite_summary.json", summary)
    return summary
