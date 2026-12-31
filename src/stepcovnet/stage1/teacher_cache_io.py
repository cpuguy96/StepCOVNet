"""Group manifest parsing, chart parity alignment, and bundle I/O for Stage-1 KD."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants, datasets, teacher_cache_blend

__all__ = [
    "TeacherGroupSpec",
    "align_charts_and_predictions",
    "build_reference_chart_index",
    "chart_alignment_key",
    "charts_from_teacher_bundle",
    "load_bundle_with_parity",
    "load_groups_manifest",
    "parse_group_spec",
    "resolve_group_specs",
    "run_input_bundles_blend",
    "strip_chart_audio_payload",
]


@dataclasses.dataclass(frozen=True)
class TeacherGroupSpec:
    """Specification for one homogeneous Stage-1 teacher checkpoint group.

    Attributes:
        config_path: Path to the ITGPT JSON experiment config for this group.
        checkpoints: Non-empty tuple of Stage-1 checkpoint ``.pt`` paths.
        weight: Non-negative group-level blend weight (default ``1.0``).
        checkpoint_weights: Optional per-checkpoint weights within the group.
        name: Optional human-readable label for reporting.
    """

    config_path: str
    checkpoints: tuple[str, ...]
    weight: float = 1.0
    checkpoint_weights: tuple[float, ...] | None = None
    name: str = ""


def chart_alignment_key(chart: ddcl_datasets.DdclChart) -> tuple[str, str, int]:
    """Return canonical ``(song_key, difficulty.lower(), meter)`` alignment key."""
    return (
        str(chart.song_key),
        str(chart.difficulty).strip().lower(),
        int(chart.meter),
    )


def build_reference_chart_index(
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    label: str = "reference",
) -> dict[tuple[str, str, int], tuple[int, int]]:
    """Build unique ``key -> (index, n_beats)`` map for parity assertions.

    Args:
        charts: Chart sequence to index.
        label: Source label used in error messages.

    Returns:
        Mapping from canonical chart key to ``(index, n_beats)``.

    Raises:
        ValueError: If ``charts`` is empty or contains duplicate chart keys.
    """
    if not charts:
        raise ValueError(f"{label} charts must be non-empty")
    index: dict[tuple[str, str, int], tuple[int, int]] = {}
    for idx, chart in enumerate(charts):
        key = chart_alignment_key(chart)
        if key in index:
            raise ValueError(
                f"Duplicate chart key {key} in {label} at indices "
                f"{index[key][0]} and {idx}"
            )
        index[key] = (idx, int(chart.n_beats))
    return index


def align_charts_and_predictions(
    ref_charts: Sequence[ddcl_datasets.DdclChart],
    group_charts: Sequence[ddcl_datasets.DdclChart],
    per_model_preds: Sequence[Sequence[np.ndarray]],
    *,
    group_label: str,
) -> list[list[np.ndarray]]:
    """Verify ``(song_key, difficulty, meter, n_beats)`` parity and align order.

    Args:
        ref_charts: Reference chart order (from group 0).
        group_charts: Charts loaded for the current group.
        per_model_preds: Predictions aligned with ``group_charts``.
        group_label: Label identifying this group in error messages.

    Returns:
        Predictions reordered to match ``ref_charts``.

    Raises:
        ValueError: If chart keys, counts, or ``n_beats`` diverge from
            ``ref_charts``.
    """
    ref_index = build_reference_chart_index(ref_charts, label="group[0]")
    grp_index = build_reference_chart_index(group_charts, label=group_label)
    if len(grp_index) != len(ref_index) or set(grp_index) != set(ref_index):
        missing = sorted(set(ref_index) - set(grp_index))
        extra = sorted(set(grp_index) - set(ref_index))
        raise ValueError(
            f"Chart key parity mismatch between group[0] ({len(ref_index)}) and "
            f"{group_label} ({len(grp_index)}): "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    src_order: list[int] = []
    for ref_chart in ref_charts:
        key = chart_alignment_key(ref_chart)
        g_idx, g_beats = grp_index[key]
        r_beats = int(ref_chart.n_beats)
        if g_beats != r_beats:
            raise ValueError(
                f"n_beats mismatch for {key} between group[0] ({r_beats}) and "
                f"{group_label} ({g_beats})"
            )
        src_order.append(g_idx)

    aligned_models: list[list[np.ndarray]] = []
    for m_idx, preds in enumerate(per_model_preds):
        if len(preds) != len(group_charts):
            raise ValueError(
                f"{group_label} model[{m_idx}] returned {len(preds)} predictions "
                f"for {len(group_charts)} charts"
            )
        aligned_models.append([preds[g_idx] for g_idx in src_order])
    return aligned_models


def strip_chart_audio_payload(
    charts: Sequence[ddcl_datasets.DdclChart],
) -> list[ddcl_datasets.DdclChart]:
    """Return lightweight chart copies with heavy audio and aux target arrays cleared.

    Args:
        charts: Loaded charts whose ``beat_audio``, sidecars, and auxiliary
            hold/jump/hold-duration targets are no longer needed after inference.

    Returns:
        Shallow copies retaining metadata and ground-truth ``slots`` only.
    """
    empty_audio = np.empty((0,), dtype=np.float16)
    empty_times = np.zeros(0, dtype=np.float64)
    return [
        dataclasses.replace(
            chart,
            beat_audio=empty_audio,
            transient_features=None,
            beat_activations=None,
            hold_start_slots=None,
            hold_end_slots=None,
            active_hold_slots=None,
            jump_slots=None,
            hold_dur_slots=None,
            gt_times_sec=empty_times,
            _beat_audio_loader=None,
            _transient_loader=None,
        )
        for chart in charts
    ]


def _group_spec_from_mapping(
    raw: Mapping[str, object], *, source: str
) -> TeacherGroupSpec:
    cfg = raw.get("config", raw.get("config_path", ""))
    cfg_str = str(cfg).strip() if cfg is not None else ""
    if not cfg_str:
        raise ValueError(f"Group in {source} is missing non-empty 'config'")

    raw_ckpts = raw.get("checkpoints")
    if not isinstance(raw_ckpts, Sequence) or isinstance(raw_ckpts, str | bytes):
        raise ValueError(f"Group in {source} must provide a list of 'checkpoints'")
    ckpts = tuple(str(c).strip() for c in raw_ckpts if str(c).strip())
    if not ckpts:
        raise ValueError(f"Group in {source} has empty 'checkpoints'")

    raw_weight = raw.get("weight", 1.0)
    weight = float(raw_weight) if raw_weight is not None else 1.0  # type: ignore[arg-type]
    if weight < 0.0 or not np.isfinite(weight):
        raise ValueError(f"Group in {source} has invalid weight: {weight}")

    raw_ckpt_w = raw.get("checkpoint_weights", raw.get("weights"))
    ckpt_weights: tuple[float, ...] | None = None
    if raw_ckpt_w is not None:
        if not isinstance(raw_ckpt_w, Sequence) or isinstance(raw_ckpt_w, str | bytes):
            raise ValueError(
                f"Group in {source} 'checkpoint_weights' must be a list of floats"
            )
        ckpt_weights = tuple(float(w) for w in raw_ckpt_w)
        teacher_cache_blend.resolve_blend_weights(
            len(ckpts), ckpt_weights, label=f"{source} group checkpoints"
        )

    name = str(raw.get("name", "") or "").strip()
    return TeacherGroupSpec(
        config_path=cfg_str,
        checkpoints=ckpts,
        weight=weight,
        checkpoint_weights=ckpt_weights,
        name=name,
    )


def parse_group_spec(raw: str) -> TeacherGroupSpec:
    """Parse one ``--group`` CLI specification into a :class:`TeacherGroupSpec`.

    Supports either a JSON object string (``{"config": ..., "checkpoints": [...]}``)
    or ``<config>::<ckpt1>,<ckpt2>[::<weight>]``.

    Args:
        raw: Raw ``--group`` CLI string.

    Returns:
        Validated :class:`TeacherGroupSpec`.

    Raises:
        ValueError: If syntax, checkpoint list, or weight is invalid.
    """
    text = raw.strip()
    if not text:
        raise ValueError("--group specification must be non-empty")
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in --group: {exc}") from exc
        assert isinstance(obj, Mapping)
        return _group_spec_from_mapping(obj, source="--group")

    parts = text.split("::")
    if len(parts) not in (2, 3):
        raise ValueError(
            "Expected --group '<config>::<ckpt1>,<ckpt2>[::<weight>]' or JSON object, "
            f"got {raw!r}"
        )
    cfg_path = parts[0].strip()
    if not cfg_path:
        raise ValueError(f"--group missing config path in {raw!r}")
    ckpts = tuple(c.strip() for c in parts[1].split(",") if c.strip())
    if not ckpts:
        raise ValueError(f"--group must list at least one checkpoint in {raw!r}")
    weight = 1.0
    if len(parts) == 3:
        w_str = parts[2].strip()
        if not w_str:
            raise ValueError(f"--group trailing '::' missing numeric weight in {raw!r}")
        try:
            weight = float(w_str)
        except ValueError as exc:
            raise ValueError(f"Invalid --group weight {w_str!r} in {raw!r}") from exc
        if weight < 0.0 or not np.isfinite(weight):
            raise ValueError(f"--group weight must be finite and >= 0, got {weight}")
    return TeacherGroupSpec(config_path=cfg_path, checkpoints=ckpts, weight=weight)


def load_groups_manifest(
    path: str | pathlib.Path,
) -> tuple[list[TeacherGroupSpec], dict[str, object]]:
    """Load heterogeneous teacher groups from a ``--groups_json`` manifest.

    Args:
        path: Path to JSON list of group objects or ``{"groups": [...]}`` dict.

    Returns:
        Tuple ``(groups, metadata)`` where ``metadata`` holds top-level keys
        other than ``groups`` when the file is a JSON object.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If manifest JSON structure or group entries are invalid.
    """
    manifest_path = pathlib.Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"--groups_json file not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta: dict[str, object] = {}
    if isinstance(payload, list):
        raw_groups = payload
    elif isinstance(payload, dict) and isinstance(payload.get("groups"), list):
        raw_groups = payload["groups"]
        meta = {k: v for k, v in payload.items() if k != "groups"}
    else:
        raise ValueError(
            f"--groups_json {manifest_path} must be a JSON list or contain 'groups'"
        )
    if not raw_groups:
        raise ValueError(f"--groups_json {manifest_path} contains no groups")
    groups = [
        _group_spec_from_mapping(entry, source=f"{manifest_path}[{idx}]")
        if isinstance(entry, Mapping)
        else (_ for _ in ()).throw(
            ValueError(f"Group index {idx} in {manifest_path} must be a JSON object")
        )
        for idx, entry in enumerate(raw_groups)
    ]
    return groups, meta


def resolve_group_specs(
    *,
    groups: Sequence[TeacherGroupSpec | str] | None = None,
    groups_json: str | pathlib.Path = "",
) -> list[TeacherGroupSpec]:
    """Combine ``--groups_json`` and ``--group`` specs into validated groups.

    Args:
        groups: Optional sequence of :class:`TeacherGroupSpec` or raw CLI specs.
        groups_json: Optional path to a JSON group manifest.

    Returns:
        Non-empty list of :class:`TeacherGroupSpec` instances.

    Raises:
        ValueError: If no groups are provided or any specification is invalid.
    """
    resolved: list[TeacherGroupSpec] = []
    if str(groups_json).strip():
        manifest_groups, _ = load_groups_manifest(groups_json)
        resolved.extend(manifest_groups)
    if groups:
        for item in groups:
            resolved.append(
                item
                if isinstance(item, TeacherGroupSpec)
                else parse_group_spec(str(item))
            )
    if not resolved:
        raise ValueError(
            "At least one group must be provided via --group or --groups_json"
        )
    return resolved


def load_bundle_with_parity(
    bundle_path: str | pathlib.Path,
    ref_charts: Sequence[ddcl_datasets.DdclChart],
) -> list[np.ndarray]:
    """Load one ``.npz`` teacher bundle and assert exact parity with ``ref_charts``.

    Args:
        bundle_path: Path to pre-cached ``.npz`` teacher bundle.
        ref_charts: Reference charts defining target order and ``n_beats``.

    Returns:
        List of ``float32`` per-chart probability arrays aligned to ``ref_charts``.

    Raises:
        FileNotFoundError: If ``bundle_path`` does not exist.
        ValueError: If keys, duplicate entries, ``n_beats``, or slot widths
            fail parity checks.
    """
    npz_path = pathlib.Path(bundle_path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Input teacher bundle not found: {npz_path}")

    ref_index = build_reference_chart_index(ref_charts, label="reference")
    bundle_map: dict[tuple[str, str, int], np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as data:
        probs_key = (
            "onset_probs"
            if "onset_probs" in data
            else ("probs" if "probs" in data else "")
        )
        if not probs_key:
            raise ValueError(
                f"Teacher bundle {npz_path} must contain 'onset_probs' or 'probs'"
            )
        for req_key in ("song_keys", "difficulties", "meters", "n_beats"):
            if req_key not in data:
                raise ValueError(
                    f"Teacher bundle {npz_path} is missing required key {req_key!r}"
                )
        probs_raw = data[probs_key]
        song_keys = data["song_keys"]
        difficulties = data["difficulties"]
        meters = data["meters"]
        n_beats_arr = np.asarray(data["n_beats"], dtype=np.int64)
        n_charts = int(n_beats_arr.shape[0])
        if probs_raw.ndim == 2:
            if "chart_offsets" in data:
                offsets = np.asarray(data["chart_offsets"], dtype=np.int64)
            else:
                offsets = np.zeros(n_charts + 1, dtype=np.int64)
                np.cumsum(n_beats_arr, out=offsets[1:])
            for idx in range(n_charts):
                start = int(offsets[idx])
                end = int(offsets[idx + 1])
                key = (
                    str(song_keys[idx]),
                    str(difficulties[idx]).strip().lower(),
                    int(meters[idx]),
                )
                if key in bundle_map:
                    raise ValueError(f"Duplicate chart key {key} in bundle {npz_path}")
                bundle_map[key] = np.asarray(probs_raw[start:end], dtype=np.float32)
        elif probs_raw.ndim == 3:
            for idx in range(n_charts):
                n_b = int(n_beats_arr[idx])
                key = (
                    str(song_keys[idx]),
                    str(difficulties[idx]).strip().lower(),
                    int(meters[idx]),
                )
                if key in bundle_map:
                    raise ValueError(f"Duplicate chart key {key} in bundle {npz_path}")
                bundle_map[key] = np.asarray(probs_raw[idx, :n_b], dtype=np.float32)
        else:
            raise ValueError(
                f"Expected 2D or 3D probabilities in {npz_path}, got {probs_raw.shape}"
            )

    if len(bundle_map) != len(ref_index) or set(bundle_map) != set(ref_index):
        missing = sorted(set(ref_index) - set(bundle_map))
        extra = sorted(set(bundle_map) - set(ref_index))
        raise ValueError(
            f"Bundle {npz_path} matched {len(set(bundle_map) & set(ref_index))}/"
            f"{len(ref_index)} reference charts (missing={missing[:5]}, "
            f"extra={extra[:5]})"
        )

    aligned: list[np.ndarray] = []
    for ref_chart in ref_charts:
        key = chart_alignment_key(ref_chart)
        arr = bundle_map[key]
        expected_shape = (int(ref_chart.n_beats), constants.N_SLOTS)
        if arr.shape != expected_shape:
            raise ValueError(
                f"Shape mismatch for {key} in {npz_path}: "
                f"{arr.shape} != expected {expected_shape}"
            )
        aligned.append(arr)
    return aligned


def charts_from_teacher_bundle(
    bundle_path: str | pathlib.Path,
) -> list[ddcl_datasets.DdclChart]:
    """Reconstruct minimal :class:`DdclChart` shells from a saved ``.npz`` bundle.

    Args:
        bundle_path: Path to an ``.npz`` bundle containing ``targets`` and
            chart metadata.

    Returns:
        List of minimal ``DdclChart`` objects carrying ``song_key``,
        ``difficulty``, ``meter``, and ground-truth ``slots``.

    Raises:
        FileNotFoundError: If ``bundle_path`` does not exist.
        ValueError: If ``targets`` or required metadata keys are missing.
    """
    npz_path = pathlib.Path(bundle_path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Input teacher bundle not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        for req_key in ("targets", "song_keys", "difficulties", "meters", "n_beats"):
            if req_key not in data:
                raise ValueError(
                    f"Bundle {npz_path} is missing {req_key!r}; pass --config to "
                    "load ground-truth slots from the dataset."
                )
        targets_raw = data["targets"]
        song_keys = data["song_keys"]
        difficulties = data["difficulties"]
        meters = data["meters"]
        n_beats_arr = np.asarray(data["n_beats"], dtype=np.int64)
        n_charts = int(n_beats_arr.shape[0])
        if n_charts < 1:
            raise ValueError(f"Bundle {npz_path} contains 0 charts")
        if "chart_offsets" in data:
            offsets = np.asarray(data["chart_offsets"], dtype=np.int64)
        else:
            offsets = np.zeros(n_charts + 1, dtype=np.int64)
            np.cumsum(n_beats_arr, out=offsets[1:])

        empty_audio = np.empty((0,), dtype=np.float16)
        charts: list[ddcl_datasets.DdclChart] = []
        for idx in range(n_charts):
            n_b = int(n_beats_arr[idx])
            if targets_raw.ndim == 2:
                start = int(offsets[idx])
                end = int(offsets[idx + 1])
                slots = np.asarray(targets_raw[start:end], dtype=np.float32)
            elif targets_raw.ndim == 3:
                slots = np.asarray(targets_raw[idx, :n_b], dtype=np.float32)
            else:
                raise ValueError(
                    f"Expected 2D or 3D 'targets' in {npz_path}, got {targets_raw.shape}"
                )
            stream = np.zeros(
                (slots.shape[0], ddcl_constants.STREAM_DIM), dtype=np.float32
            )
            stream[:, 0] = float(int(meters[idx]))
            charts.append(
                ddcl_datasets.DdclChart(
                    song_key=str(song_keys[idx]),
                    difficulty=str(difficulties[idx]),
                    meter=int(meters[idx]),
                    beat_audio=empty_audio,
                    stream=stream,
                    slots=slots,
                    memlen=0,
                )
            )
    return charts


def run_input_bundles_blend(
    *,
    input_bundles: Sequence[str | pathlib.Path],
    config_path: str | pathlib.Path,
    split: str,
    weights: Sequence[float] | None,
    blend_mode: str,
    chart_deduplicator: Callable[
        [Sequence[ddcl_datasets.DdclChart]], list[ddcl_datasets.DdclChart]
    ]
    | None = None,
) -> tuple[list[ddcl_datasets.DdclChart], list[np.ndarray], dict[str, object]]:
    """Align and blend pre-cached ``.npz`` teacher bundles on CPU with zero forward passes.

    Args:
        input_bundles: Non-empty sequence of pre-cached ``.npz`` bundles.
        config_path: Optional ITGPT JSON config to load split ``slots``.
        split: Dataset split when ``config_path`` is provided.
        weights: Optional non-negative bundle blend weights.
        blend_mode: ``"probs"`` or ``"logits"``.
        chart_deduplicator: Optional callable deduplicating loaded charts
            before parity checks when ``config_path`` is provided.

    Returns:
        Tuple ``(charts, blended_probs, metadata)``.

    Raises:
        ValueError: If ``config_path`` yields no charts or any bundle fails
            parity checks.
    """
    norm_weights = teacher_cache_blend.resolve_blend_weights(
        len(input_bundles), weights, label="--input_bundles"
    )
    if str(config_path).strip():
        experiment = config.ItgptExperimentConfig.from_json(config_path)
        meta_ds = dataclasses.replace(
            experiment.dataset,
            secondary_mert_cache_suffix="",
            tertiary_mert_cache_suffix="",
            transient_cache_suffix="",
            use_beat_this_activations=False,
            lazy_mert_cache_size=(
                max(1, int(experiment.dataset.lazy_mert_cache_size))
                if experiment.dataset.audio_feature_type
                == ddcl_constants.AUDIO_FEATURE_MERT
                else int(experiment.dataset.lazy_mert_cache_size)
            ),
        )
        loaded_charts = datasets.load_split_charts(
            meta_ds, split, load_aux_targets=False
        )
        if chart_deduplicator is not None:
            loaded_charts = chart_deduplicator(loaded_charts)
        if not loaded_charts:
            raise ValueError(f"No charts loaded for split={split!r} from {config_path}")
        charts = strip_chart_audio_payload(loaded_charts)
    else:
        charts = charts_from_teacher_bundle(input_bundles[0])

    accum: list[np.ndarray] | None = None
    for bundle_path, weight in zip(input_bundles, norm_weights, strict=True):
        aligned_probs = load_bundle_with_parity(bundle_path, charts)
        accum = teacher_cache_blend.accumulate_weighted_probs(
            accum, aligned_probs, weight, blend_mode=blend_mode
        )
    assert accum is not None
    blended_probs = teacher_cache_blend.finalize_blended_probs(
        accum, blend_mode=blend_mode
    )
    meta: dict[str, object] = {
        "mode": "input_bundles",
        "input_bundles": [str(p) for p in input_bundles],
        "weights": norm_weights,
        "n_forward_passes": 0,
        "device": "cpu",
        "precision": "fp16",
    }
    return charts, blended_probs, meta
