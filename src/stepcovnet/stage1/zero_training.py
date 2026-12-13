"""Zero-training checkpoint soup, ensembling, LOSO group calibration, and TTA helpers."""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Sequence

import numpy as np
import torch

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import evaluation, trainers
from stepcovnet.stage1.models.baselines import itgpt as models

DEFAULT_LOSO_GRID: tuple[float, ...] = tuple(
    round(0.30 + 0.05 * idx, 2) for idx in range(9)
)


def average_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Return the element-wise uniform mean of compatible checkpoint state dicts.

    Floating-point tensors are summed in float32 and cast back to the first
    state dict's dtype. Non-floating buffers are copied from the first dict.

    Args:
        state_dicts: Non-empty sequence of checkpoint state dictionaries.

    Returns:
        Averaged state dictionary with keys matching ``state_dicts[0]``.

    Raises:
        ValueError: If ``state_dicts`` is empty or keys/shapes differ.
    """
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    first = state_dicts[0]
    expected_keys = set(first.keys())
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if set(sd.keys()) != expected_keys:
            missing = sorted(expected_keys - set(sd.keys()))
            extra = sorted(set(sd.keys()) - expected_keys)
            raise ValueError(
                f"state_dicts[{idx}] keys differ from index 0: "
                f"missing={missing}, extra={extra}"
            )
        for key, ref_tensor in first.items():
            if sd[key].shape != ref_tensor.shape:
                raise ValueError(
                    f"Shape mismatch at key {key!r} in state_dicts[{idx}]: "
                    f"expected {tuple(ref_tensor.shape)}, got {tuple(sd[key].shape)}"
                )

    count = float(len(state_dicts))
    averaged: dict[str, torch.Tensor] = {}
    for key, ref_tensor in first.items():
        if ref_tensor.is_floating_point():
            acc = torch.zeros_like(ref_tensor, dtype=torch.float32)
            for sd in state_dicts:
                acc.add_(sd[key].detach().to(dtype=torch.float32))
            acc.div_(count)
            averaged[key] = acc.to(dtype=ref_tensor.dtype)
        else:
            averaged[key] = ref_tensor.detach().clone()
    return averaged


def _extract_state_dict(path: str | pathlib.Path) -> dict[str, torch.Tensor]:
    """Load the parameter state dictionary from a PyTorch checkpoint file.

    Args:
        path: Path to a PyTorch ``.pt`` checkpoint file.

    Returns:
        State dictionary mapping parameter names to tensors.

    Raises:
        ValueError: If the loaded object is not a checkpoint dictionary.
    """
    payload = torch.load(pathlib.Path(path), map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        return dict(payload["state_dict"])
    if isinstance(payload, dict):
        return dict(payload)
    raise ValueError(
        f"Unsupported checkpoint payload type at {path!r}: {type(payload)}"
    )


def soup_model(
    paths: Sequence[str | pathlib.Path],
    *,
    device: str | torch.device | None = None,
) -> models.ItgptPlacementModel:
    """Load multiple compatible checkpoints and average their weights uniformly.

    Args:
        paths: Non-empty sequence of compatible ``.pt`` checkpoint paths.
        device: Optional target device for the resulting eval model.

    Returns:
        :class:`ItgptPlacementModel` loaded with averaged weights in eval mode.

    Raises:
        ValueError: If ``paths`` is empty or checkpoint state dicts are incompatible.
    """
    if not paths:
        raise ValueError("paths must be non-empty")
    model = trainers.load_placement_model(paths[0], device="cpu")
    if len(paths) > 1:
        state_dicts = [_extract_state_dict(path) for path in paths]
        avg_state = average_state_dicts(state_dicts)
        model.load_state_dict(avg_state)
    target_device = trainers.runtime.resolve_device(device)
    model.to(target_device)
    model.eval()
    return model


def ensemble_probs(
    prob_lists: Sequence[Sequence[np.ndarray]],
    mode: str = "prob",
) -> list[np.ndarray]:
    """Combine per-chart probability arrays across models in probability or logit space.

    Args:
        prob_lists: Outer sequence over ensemble members; each member is a
            per-chart list/sequence of ``(n_beats, 48)`` probability arrays.
        mode: ``"prob"`` for arithmetic mean of probabilities, or ``"logit"``
            for arithmetic mean in log-odds space followed by sigmoid.

    Returns:
        Combined per-chart ``float32`` probability arrays ``(n_beats, 48)``.

    Raises:
        ValueError: If ``prob_lists`` is empty, member lengths differ, or
            ``mode`` is not ``"prob"`` or ``"logit"``.
    """
    if not prob_lists:
        raise ValueError("prob_lists must be non-empty")
    if mode not in {"prob", "logit"}:
        raise ValueError(f"mode must be 'prob' or 'logit', got {mode!r}")

    n_charts = len(prob_lists[0])
    for idx, member in enumerate(prob_lists[1:], start=1):
        if len(member) != n_charts:
            raise ValueError(f"prob_lists[{idx}] length {len(member)} != {n_charts}")

    combined: list[np.ndarray] = []
    for chart_idx in range(n_charts):
        arrays = [
            np.asarray(member[chart_idx], dtype=np.float64) for member in prob_lists
        ]
        if mode == "prob":
            mean_probs = np.mean(np.stack(arrays, axis=0), axis=0)
            combined.append(mean_probs.astype(np.float32))
        else:
            logits = np.stack([evaluation.safe_logit(arr) for arr in arrays], axis=0)
            mean_logits = np.clip(np.mean(logits, axis=0), -60.0, 60.0)
            probs = 1.0 / (1.0 + np.exp(-mean_logits))
            combined.append(probs.astype(np.float32))
    return combined


def section_index(n_beats: int) -> np.ndarray:
    """Return beat-level section IDs matching ``itgpt.diagnostics`` boundaries.

    Boundaries mirror ``diagnostics.error_breakdown_from_predictions``:
    ``0`` (intro) for ``[0, i1)``, ``1`` (body) for ``[i1, i2)``, and
    ``2`` (outro) for ``[i2, n_beats)``, where
    ``i1 = min(n_beats, max(1, int(0.1 * n_beats)))`` and
    ``i2 = min(n_beats, max(i1, int(0.9 * n_beats)))``.

    Args:
        n_beats: Number of beats in the chart.

    Returns:
        1D ``int64`` array of length ``n_beats`` with values in ``{0, 1, 2}``.
    """
    if n_beats <= 0:
        return np.zeros((0,), dtype=np.int64)
    i1 = min(n_beats, max(1, int(0.1 * n_beats)))
    i2 = min(n_beats, max(i1, int(0.9 * n_beats)))
    idx = np.ones((n_beats,), dtype=np.int64)
    idx[:i1] = 0
    idx[i2:] = 2
    return idx


def group_section(chart: ddcl_datasets.DdclChart) -> list[str]:
    """Return per-beat section names (``intro``, ``body``, ``outro``) for a chart.

    Args:
        chart: Loaded chart on the 48-slot beat grid.

    Returns:
        List of per-beat section labels.
    """
    names = ("intro", "body", "outro")
    return [names[int(idx)] for idx in section_index(chart.n_beats)]


def group_meter_bucket(chart: ddcl_datasets.DdclChart) -> str:
    """Return the canonical meter bucket label for all beats of ``chart``.

    Args:
        chart: Loaded chart on the 48-slot beat grid.

    Returns:
        Meter bucket label (``<=8``, ``9-10``, ``11-12``, or ``13+``).
    """
    return evaluation.meter_bucket(int(chart.meter))


def group_section_by_meter(chart: ddcl_datasets.DdclChart) -> list[str]:
    """Return per-beat combined ``<section>|<meter_bucket>`` group labels.

    Args:
        chart: Loaded chart on the 48-slot beat grid.

    Returns:
        List of per-beat combined section-and-meter labels.
    """
    bucket = group_meter_bucket(chart)
    return [f"{sec}|{bucket}" for sec in group_section(chart)]


def _normalize_chart_groups(
    chart: ddcl_datasets.DdclChart,
    group_fn: Callable[[ddcl_datasets.DdclChart], np.ndarray | Sequence[str] | str],
) -> np.ndarray:
    """Normalize chart-level or beat-level group labels to a 1D string array.

    Args:
        chart: Loaded chart instance.
        group_fn: Callable returning one label per chart or per beat.

    Returns:
        1D object array of string group labels with length ``chart.n_beats``.

    Raises:
        ValueError: If ``group_fn`` returns a sequence with wrong length.
    """
    raw = group_fn(chart)
    if isinstance(raw, (str, int)):
        return np.full((chart.n_beats,), str(raw), dtype=object)
    arr = np.asarray([str(item) for item in raw], dtype=object)
    if arr.shape != (chart.n_beats,):
        raise ValueError(
            f"group_fn returned shape {arr.shape} != ({chart.n_beats},) "
            f"for {chart.song_key!r}"
        )
    return arr


def fit_loso_group_thresholds(
    charts: Sequence[ddcl_datasets.DdclChart],
    probs: Sequence[np.ndarray],
    group_fn: Callable[[ddcl_datasets.DdclChart], np.ndarray | Sequence[str] | str],
    grid: Sequence[float] | np.ndarray = DEFAULT_LOSO_GRID,
) -> list[np.ndarray]:
    """Fit per-group thresholds using leave-one-song-out cross-validation.

    For each held-out song, thresholds are chosen on the remaining songs to
    maximize pooled ``M-slot48`` F1 independently within each group returned by
    ``group_fn``, and then applied to binarize the held-out song's charts.

    Args:
        charts: Sequence of charts with ground-truth ``slots``.
        probs: Sequence of predicted ``(n_beats, 48)`` probability arrays.
        group_fn: Callable returning either one group label per chart or one per beat.
        grid: Candidate threshold grid evaluated during each fold.

    Returns:
        List of binarized ``float32`` ``(n_beats, 48)`` prediction arrays.

    Raises:
        ValueError: If ``charts`` and ``probs`` lengths or shapes differ.
    """
    if len(charts) != len(probs):
        raise ValueError(
            f"charts length ({len(charts)}) != probs length ({len(probs)})"
        )
    if not charts:
        return []

    grid_vals = sorted(
        {round(float(t), 6) for t in grid}, key=lambda t: (abs(t - 0.5), t)
    )
    if not grid_vals:
        grid_vals = [0.5]

    per_chart_groups = [_normalize_chart_groups(c, group_fn) for c in charts]
    chart_group_counts: list[dict[str, list[tuple[int, int, int]]]] = []
    all_groups: set[str] = set()

    for chart, prob, grp_arr in zip(charts, probs, per_chart_groups, strict=True):
        p_arr = np.asarray(prob, dtype=np.float32)
        t_arr = np.asarray(chart.slots, dtype=np.float32)
        if p_arr.shape != t_arr.shape:
            raise ValueError(
                f"Probability shape {p_arr.shape} != target shape {t_arr.shape} "
                f"for {chart.song_key!r}"
            )
        counts_by_group: dict[str, list[tuple[int, int, int]]] = {}
        unique_groups = sorted(set(grp_arr.tolist()))
        all_groups.update(unique_groups)
        for grp in unique_groups:
            mask = grp_arr == grp
            p_sub = p_arr[mask]
            t_sub = t_arr[mask]
            counts_by_group[grp] = [
                (c.true_positives, c.false_positives, c.false_negatives)
                for c in (
                    evaluation.counts_at_threshold(p_sub, t_sub, thr)
                    for thr in grid_vals
                )
            ]
        chart_group_counts.append(counts_by_group)

    song_keys = [chart.song_key for chart in charts]
    unique_songs = sorted(set(song_keys))
    bin_preds: list[np.ndarray] = [
        np.zeros_like(np.asarray(p), dtype=np.float32) for p in probs
    ]

    for held_song in unique_songs:
        train_idx = [i for i, key in enumerate(song_keys) if key != held_song]
        eval_idx = [i for i, key in enumerate(song_keys) if key == held_song]
        chosen_thr: dict[str, float] = {}
        for grp in sorted(all_groups):
            tp_sum = [0] * len(grid_vals)
            fp_sum = [0] * len(grid_vals)
            fn_sum = [0] * len(grid_vals)
            for idx in train_idx:
                tuples = chart_group_counts[idx].get(grp)
                if tuples is None:
                    continue
                for g_i, (tp, fp, fn) in enumerate(tuples):
                    tp_sum[g_i] += tp
                    fp_sum[g_i] += fp
                    fn_sum[g_i] += fn
            best_t = 0.5 if 0.5 in grid_vals else grid_vals[0]
            best_f1 = -1.0
            total_gt = tp_sum[0] + fn_sum[0]
            if total_gt > 0:
                for g_i, thr in enumerate(grid_vals):
                    denom = 2 * tp_sum[g_i] + fp_sum[g_i] + fn_sum[g_i]
                    f1 = float(2 * tp_sum[g_i]) / float(denom) if denom > 0 else 0.0
                    if f1 > best_f1:
                        best_f1 = f1
                        best_t = thr
            chosen_thr[grp] = float(best_t)

        for idx in eval_idx:
            p_arr = np.asarray(probs[idx], dtype=np.float32)
            grp_arr = per_chart_groups[idx]
            thr_vec = np.array(
                [chosen_thr.get(str(grp), 0.5) for grp in grp_arr],
                dtype=np.float32,
            )
            bin_preds[idx] = (p_arr >= thr_vec[:, None]).astype(np.float32)

    return bin_preds


def shift_mert_frames(
    chart: ddcl_datasets.DdclChart,
    k: int,
) -> ddcl_datasets.DdclChart:
    """Shift a chart's beat-aligned MERT features by ``k`` sub-beat frames with edge padding.

    Flattens ``(n_beats, n_frames, feature_dim)`` to ``(n_beats * n_frames, feature_dim)``,
    shifts by ``k`` frames using edge replication at the boundaries (positive
    ``k`` shifts features later in time and pads the start with frame ``0``;
    negative ``k`` shifts earlier and pads the end with the last frame), and
    reshapes back to ``(n_beats, n_frames, feature_dim)``.

    Args:
        chart: Loaded :class:`DdclChart` whose ``beat_audio`` is a 3D MERT tensor.
        k: Integer frame shift along the flattened sub-beat time axis.

    Returns:
        Shallow copy of ``chart`` with shifted ``beat_audio`` and cleared lazy loader.

    Raises:
        ValueError: If ``beat_audio`` is non-empty and not 3-dimensional.
    """
    audio = np.asarray(chart.beat_audio)
    if audio.size == 0 or int(k) == 0:
        return dataclasses.replace(
            chart,
            beat_audio=np.array(audio, copy=True),
            _beat_audio_loader=None,
        )
    if audio.ndim != 3:
        raise ValueError(
            f"Expected 3D beat_audio (n_beats, n_frames, dim), got shape {audio.shape}"
        )
    n_beats, n_frames, feat_dim = audio.shape
    flat = audio.reshape(n_beats * n_frames, feat_dim)
    total = flat.shape[0]
    shift = int(k)
    if shift > 0:
        pad_n = min(shift, total)
        pad = np.repeat(flat[:1], pad_n, axis=0)
        shifted = (
            pad
            if shift >= total
            else np.concatenate([pad, flat[: total - shift]], axis=0)
        )
    else:
        abs_shift = -shift
        pad_n = min(abs_shift, total)
        pad = np.repeat(flat[-1:], pad_n, axis=0)
        shifted = (
            pad
            if abs_shift >= total
            else np.concatenate([flat[abs_shift:], pad], axis=0)
        )
    reshaped = np.ascontiguousarray(shifted.reshape(n_beats, n_frames, feat_dim))
    return dataclasses.replace(
        chart,
        beat_audio=reshaped,
        _beat_audio_loader=None,
    )
