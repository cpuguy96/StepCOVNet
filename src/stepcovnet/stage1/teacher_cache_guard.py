"""Blind OOD firewall checks and atomic writes for Stage-1 teacher caching."""

from __future__ import annotations

import json
import pathlib
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.core import ood_firewall
from stepcovnet.stage1 import teacher_cache_io


def _collect_config_targets(cfg_obj: Any) -> list[str]:
    """Extract dataset/manifest/bundle targets from a Stage-1 JSON config object."""
    ds = cfg_obj.get("dataset", cfg_obj) if isinstance(cfg_obj, dict) else None
    if not isinstance(ds, dict):
        return []
    found = [
        ds[k]
        for k in ("training_index_path", "val_index_path", "data_root", "manifest")
        if isinstance(ds.get(k), str) and ds[k].strip()
    ]
    seqs = [
        val
        for k in (
            "include_bundles",
            "manifest_paths",
            "training_index_paths",
            "eval_suites",
        )
        if isinstance(val := ds.get(k), (list, tuple))
    ] + [
        p if isinstance(p, (list, tuple)) else (p,)
        for p in (ds.get("extra_sources") or ())
    ]
    found.extend(
        str(x) for seq in seqs for x in seq if isinstance(x, str) and x.strip()
    )
    return found


def _validate_config_path(cfg_path: str | pathlib.Path, *, context: str) -> None:
    text = str(cfg_path).strip()
    if not text:
        return
    ood_firewall.assert_inner_search_allowed(
        text, allow_outer_promotion_gate=False, context=context
    )
    p = pathlib.Path(text)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for target in _collect_config_targets(raw):
            ood_firewall.assert_inner_search_allowed(
                target, allow_outer_promotion_gate=False, context=context
            )


def _validate_bundle_path(bundle_path: str | pathlib.Path, *, context: str) -> None:
    text = str(bundle_path).strip()
    if not text:
        return
    ood_firewall.assert_inner_search_allowed(
        text, allow_outer_promotion_gate=False, context=context
    )
    p = pathlib.Path(text)
    if p.is_file() and p.suffix.lower() == ".npz":
        song_keys: list[str] = []
        try:
            with np.load(p, allow_pickle=False) as arc:
                if "song_keys" in arc:
                    song_keys = sorted({str(x) for x in arc["song_keys"].tolist()})
        except (OSError, ValueError, EOFError, KeyError):
            return
        for sk in song_keys:
            ood_firewall.assert_inner_search_allowed_song_key(
                sk,
                allow_outer_promotion_gate=False,
                context=f"{context}.song_keys",
            )


def validate_stage1_teacher_inputs(
    *,
    config_path: str | pathlib.Path = "",
    checkpoints: Sequence[str | pathlib.Path] | None = None,
    groups: Sequence[teacher_cache_io.TeacherGroupSpec | str] | None = None,
    groups_json: str | pathlib.Path = "",
    input_bundles: Sequence[str | pathlib.Path] | None = None,
    val_verify_npz: str | pathlib.Path = "",
) -> None:
    """Enforce Blind OOD firewall on all Stage-1 teacher-cache CLI inputs."""
    _validate_config_path(config_path, context="stage1_teacher_cache.config")
    for ckpt in checkpoints or ():
        ood_firewall.assert_inner_search_allowed(
            str(ckpt),
            allow_outer_promotion_gate=False,
            context="stage1_teacher_cache.checkpoint",
        )
    for bundle in input_bundles or ():
        _validate_bundle_path(bundle, context="stage1_teacher_cache.input_bundles")
    if str(val_verify_npz).strip():
        _validate_bundle_path(
            val_verify_npz, context="stage1_teacher_cache.val_verify_npz"
        )
    if str(groups_json).strip():
        ood_firewall.assert_inner_search_allowed(
            str(groups_json),
            allow_outer_promotion_gate=False,
            context="stage1_teacher_cache.groups_json",
        )
    if groups or str(groups_json).strip():
        resolved = teacher_cache_io.resolve_group_specs(
            groups=groups, groups_json=groups_json
        )
        for idx, spec in enumerate(resolved):
            _validate_config_path(
                spec.config_path,
                context=f"stage1_teacher_cache.group[{idx}].config",
            )
            for ckpt in spec.checkpoints:
                ood_firewall.assert_inner_search_allowed(
                    str(ckpt),
                    allow_outer_promotion_gate=False,
                    context=f"stage1_teacher_cache.group[{idx}].checkpoint",
                )


def write_json_atomic(path: str | pathlib.Path, payload: dict[str, object]) -> None:
    """Write ``payload`` as UTF-8 JSON via same-directory temp file + ``os.replace``."""
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out_path.parent,
        prefix=f".{out_path.stem}.",
        suffix=".tmp.json",
        delete=False,
    ) as handle:
        tmp_path = pathlib.Path(handle.name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


_STAGE1_OPTIONAL_ARRAYS: tuple[str, ...] = (
    "stream",
    "beat_activations",
    "transient_features",
    "hold_start_slots",
    "hold_end_slots",
    "active_hold_slots",
    "jump_slots",
    "hold_dur_slots",
    "struct_bar",
)


def _stage1_charts_are_identical(prev: Any, cur: Any) -> bool:
    """Return True when two same-key Stage-1 charts match without reading lazy audio."""
    if int(cur.n_beats) != int(prev.n_beats):
        return False
    if int(getattr(prev, "memlen", 0)) != int(getattr(cur, "memlen", 0)):
        return False
    if not np.isclose(
        float(getattr(cur, "offset_sec", 0.0)),
        float(getattr(prev, "offset_sec", 0.0)),
        atol=1e-6,
        rtol=0.0,
    ):
        return False
    if getattr(prev, "bpm_segments", ()) != getattr(cur, "bpm_segments", ()):
        return False
    if getattr(prev, "timing_segments", ()) != getattr(cur, "timing_segments", ()):
        return False
    for name in ("slots", "gt_times_sec", *_STAGE1_OPTIONAL_ARRAYS):
        a = getattr(prev, name, None)
        b = getattr(cur, name, None)
        if (a is None) != (b is None):
            return False
        if a is not None:
            arr_a = np.asarray(a)
            arr_b = np.asarray(b)
            if arr_a.shape != arr_b.shape or not np.allclose(
                arr_b, arr_a, atol=1e-6, rtol=0.0
            ):
                return False
    return True


def deduplicate_identical_stage1_charts(
    charts: Sequence[Any],
    *,
    label: str = "charts",
) -> list[Any]:
    """Keep the first chart per ``(song_key, difficulty, meter)``, skipping exact duplicates.

    Args:
        charts: Sequence of Stage-1 ``DdclChart`` instances.
        label: Source label included in logs and conflict errors.

    Returns:
        Deduplicated list preserving first-seen chart order.

    Raises:
        ValueError: If a duplicate key carries conflicting beat count, metadata,
            timing segments, slot targets, onset timestamps, or optional arrays.
    """
    deduped: list[Any] = []
    seen: dict[tuple[str, str, int], tuple[int, Any]] = {}
    n_deduped = 0
    for idx, ch in enumerate(charts):
        key = (
            str(ch.song_key),
            str(ch.difficulty).strip().lower(),
            int(ch.meter),
        )
        prev_entry = seen.get(key)
        if prev_entry is None:
            seen[key] = (idx, ch)
            deduped.append(ch)
        elif _stage1_charts_are_identical(prev_entry[1], ch):
            n_deduped += 1
        else:
            raise ValueError(
                f"Duplicate chart key {key} in {label} at indices "
                f"{prev_entry[0]} and {idx} with conflicting chart data"
            )
    if n_deduped > 0:
        print(
            f"[teacher_cache] deduplicated {n_deduped} identical duplicate chart(s) "
            f"in {label}",
            flush=True,
        )
    return deduped


def validate_chart_song_keys(charts: Sequence[Any], *, context: str) -> None:
    """Enforce Blind OOD firewall on loaded chart ``song_key`` values."""
    for sk in sorted({str(getattr(ch, "song_key", "")) for ch in charts}):
        ood_firewall.assert_inner_search_allowed_song_key(
            sk, allow_outer_promotion_gate=False, context=context
        )


__all__ = [
    "deduplicate_identical_stage1_charts",
    "validate_chart_song_keys",
    "validate_stage1_teacher_inputs",
    "write_json_atomic",
]
