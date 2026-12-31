"""General-ID Bradley-Terry UWO verifier pair-mining orchestration and CLI.

Decodes multi-candidate Stage-2 placements strictly on in-distribution General-ID
manifests with serve-time guard scopes active, pre-scans raw manifests before
loading any chart JSON, resolves duplicate-difficulty Stage-2A posteriors in
collision-free waves, and delegates GT-grounded labeling and strict JSON export
to :mod:`stepcovnet.e2e_eval.bt_verifier_mining_scoring`.
"""

from __future__ import annotations

import argparse
import collections
import collections.abc
import contextlib
import dataclasses
import inspect
import math
import pathlib
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, runtime
from stepcovnet.core import disk_cache, ood_firewall
from stepcovnet.e2e_eval import bt_verifier_mining_guards as mining_guards
from stepcovnet.e2e_eval import bt_verifier_mining_scoring as mining_scoring
from stepcovnet.e2e_eval import dataset as e2e_dataset
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.generator import (
    arrow_models,
    kind_planner_runtime,
    pack_decode,
    preset_loading,
    presets,
    selection_audio,
)
from stepcovnet.musicality import audio as musicality_audio
from stepcovnet.musicality import bt_verifier
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2.evaluation import sampling

GtAlignmentScore = mining_scoring.GtAlignmentScore
DEFAULT_EXCLUDED_BUNDLES = mining_scoring.DEFAULT_EXCLUDED_BUNDLES
MIN_DISTINCT_PACKS = mining_scoring.MIN_DISTINCT_PACKS
DEFAULT_MIN_MARGIN = mining_scoring.DEFAULT_MIN_MARGIN
DEFAULT_MAX_CAND_PAIRS_PER_CHART = mining_scoring.DEFAULT_MAX_CAND_PAIRS_PER_CHART
DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART = mining_scoring.DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART
build_chart_preference_pairs = mining_scoring.build_chart_preference_pairs
compute_gt_alignment_score = mining_scoring.compute_gt_alignment_score
compute_hold_span_f1 = mining_scoring.compute_hold_span_f1
prescan_manifest_firewall = mining_guards.prescan_manifest_firewall
select_charts_round_robin = mining_guards.select_charts_round_robin
validate_and_write_pairs_json = mining_scoring.validate_and_write_pairs_json

__all__ = [
    "DEFAULT_CANDIDATES_N",
    "DEFAULT_EXCLUDED_BUNDLES",
    "DEFAULT_GENERAL_ID_INDEX_PATHS",
    "DEFAULT_MAX_CAND_PAIRS_PER_CHART",
    "DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART",
    "DEFAULT_MIN_MARGIN",
    "DEFAULT_OUT_PATH",
    "DEFAULT_SEED",
    "DEFAULT_SEED_STRIDE",
    "MIN_DISTINCT_PACKS",
    "GtAlignmentScore",
    "MiningConfig",
    "build_chart_preference_pairs",
    "build_parser",
    "compute_gt_alignment_score",
    "compute_hold_span_f1",
    "main",
    "mine_bt_verifier_pairs",
    "mine_song_group_pairs",
    "prescan_manifest_firewall",
    "select_charts_round_robin",
    "validate_and_write_pairs_json",
]

DEFAULT_GENERAL_ID_INDEX_PATHS: tuple[str, ...] = (
    "data/final_data/training_index.json",
    "data/literature_fraxtil_orig/training_index_standard.json",
    "data/multigenre/training_index_clean.json",
)
DEFAULT_OUT_PATH: str = "experiments/musicality/bt_pairs_general_id.json"
DEFAULT_CANDIDATES_N: int = 12
DEFAULT_SEED: int = 42
DEFAULT_SEED_STRIDE: int = 10007


@dataclasses.dataclass(frozen=True)
class MiningConfig:
    """Validated parameters governing General-ID BT pair mining.

    Attributes:
        preset: Generation preset name or JSON path.
        index_paths: General-ID ``training_index*.json`` paths.
        split: Dataset split to mine (``"val"`` or ``"train"``).
        packs: Optional allowlist of pack bundle names.
        exclude_bundles: Lowercase bundle names excluded (always includes
            ``mizuki_s_simfiles``).
        max_charts: Optional cap on total charts mined (``0`` means all).
        candidates_n: Number of sampled candidates decoded per chart.
        min_margin: Minimum GT-alignment quality gap for non-validity pairs.
        max_cand_pairs_per_chart: Max candidate-vs-candidate pairs per chart.
        max_gt_neg_pairs_per_chart: Max ``(human_GT, hard_neg)`` pairs per chart.
        min_packs: Minimum distinct General-ID packs required before saving.
        seed: Base deterministic RNG seed.
        seed_stride: Seed stride across candidate decodes per chart.
        device: Target compute device string (``"auto"``, ``"cpu"``, ``"cuda"``).
    """

    preset: str = "fast"
    index_paths: tuple[str, ...] = DEFAULT_GENERAL_ID_INDEX_PATHS
    split: str = "val"
    packs: tuple[str, ...] | None = None
    exclude_bundles: tuple[str, ...] = DEFAULT_EXCLUDED_BUNDLES
    max_charts: int = 0
    candidates_n: int = DEFAULT_CANDIDATES_N
    min_margin: float = DEFAULT_MIN_MARGIN
    max_cand_pairs_per_chart: int = DEFAULT_MAX_CAND_PAIRS_PER_CHART
    max_gt_neg_pairs_per_chart: int = DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART
    min_packs: int = MIN_DISTINCT_PACKS
    seed: int = DEFAULT_SEED
    seed_stride: int = DEFAULT_SEED_STRIDE
    device: str = "auto"

    def validated(self) -> MiningConfig:
        """Validate types, numeric bounds, and Blind OOD firewall rules."""
        mining_scoring.assert_path_allowed(self.preset, context="preset")
        if not self.index_paths:
            raise ValueError("index_paths must contain at least one manifest path")
        for idx, raw in enumerate(self.index_paths):
            mining_scoring.assert_path_allowed(raw, context=f"index_paths[{idx}]")
        if self.split not in ("val", "train"):
            raise ValueError(f"split must be 'val' or 'train', got {self.split!r}")
        if self.packs is not None:
            for idx, pack in enumerate(self.packs):
                mining_scoring.assert_pack_allowed(pack, context=f"packs[{idx}]")
        _require_int_ge("max_charts", self.max_charts, 0)
        _require_int_ge("candidates_n", self.candidates_n, 2)
        _require_int_ge("max_cand_pairs_per_chart", self.max_cand_pairs_per_chart, 0)
        _require_int_ge(
            "max_gt_neg_pairs_per_chart", self.max_gt_neg_pairs_per_chart, 0
        )
        _require_int_ge("min_packs", self.min_packs, 1)
        _require_int_ge("seed_stride", self.seed_stride, 1)
        if isinstance(self.min_margin, bool) or not math.isfinite(
            float(self.min_margin)
        ):
            raise ValueError(
                f"min_margin must be a finite float > 0, got {self.min_margin!r}"
            )
        if float(self.min_margin) <= 0.0:
            raise ValueError(f"min_margin must be > 0, got {self.min_margin!r}")
        return self


def _require_int_ge(name: str, value: Any, minimum: int) -> int:
    """Validate that ``value`` is a non-boolean integer ``>= minimum``."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _beats_for_times(
    times_sec: np.ndarray,
    grid: beat_tracking.BeatGrid,
) -> np.ndarray:
    """Map note timestamps in seconds onto beat coordinates."""
    if times_sec.size == 0:
        return np.zeros((0,), dtype=np.float64)
    return np.asarray(grid.times_to_beats(times_sec), dtype=np.float64)


def _filter_pack_decode_kwargs(raw_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only decoding kwargs accepted by ``pack_decode.decode_pack_arrows_for_onsets``."""
    params = inspect.signature(pack_decode.decode_pack_arrows_for_onsets).parameters
    return {k: v for k, v in raw_kwargs.items() if k in params}


def _resolve_song_stage2a_posteriors(
    kp_path: str | collections.abc.Sequence[str] | None,
    song: e2e_types.E2eSongGroup,
    chart_indices: collections.abc.Sequence[int],
    preloaded: selection_audio.PreloadedSelectionAudio,
    device: Any,
    *,
    kp_weights: collections.abc.Sequence[float] | None = None,
) -> list[np.ndarray | None] | None:
    """Predict Stage-2A posteriors in collision-free waves per difficulty label."""
    if not kp_path:
        return None
    waves: list[list[tuple[int, int]]] = []
    seen_counts: dict[str, int] = collections.defaultdict(int)
    for pos, chart_idx in enumerate(chart_indices):
        diff = song.charts[chart_idx].difficulty
        wave_idx = seen_counts[diff]
        seen_counts[diff] += 1
        if wave_idx == len(waves):
            waves.append([])
        waves[wave_idx].append((pos, chart_idx))

    results: list[np.ndarray | None] = [None] * len(chart_indices)
    weight_kw: dict[str, Any] = (
        {"weights": kp_weights} if kp_weights is not None else {}
    )
    for wave in waves:
        specs = [
            (
                song.charts[c_idx].difficulty,
                song.charts[c_idx].gt_times_sec,
                int(song.charts[c_idx].meter),
                float(song.charts[c_idx].target_density),
            )
            for _pos, c_idx in wave
        ]
        out = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
            kp_path,
            chart_specs=specs,
            beat_grid=song.oracle_grid,
            audio_path=song.audio_path,
            preloaded=preloaded,
            device=device,
            **weight_kw,
        )
        for pos, c_idx in wave:
            results[pos] = out.posteriors_by_diff.get(song.charts[c_idx].difficulty)
    return results


def mine_song_group_pairs(
    song: e2e_types.E2eSongGroup,
    chart_indices: collections.abc.Sequence[int],
    *,
    arrow_model: Any,
    decode_kwargs: dict[str, Any],
    guard_kwargs: collections.abc.Mapping[str, Any] | None = None,
    kind_planner_path: str | collections.abc.Sequence[str] | None = None,
    kind_planner_weights: collections.abc.Sequence[float] | None = None,
    candidates_n: int = DEFAULT_CANDIDATES_N,
    min_margin: float = DEFAULT_MIN_MARGIN,
    max_cand_pairs: int = DEFAULT_MAX_CAND_PAIRS_PER_CHART,
    max_gt_neg_pairs: int = DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART,
    seed: int = DEFAULT_SEED,
    seed_stride: int = DEFAULT_SEED_STRIDE,
    device: Any = "cpu",
) -> tuple[list[dict[str, Any]], int, int]:
    """Decode ``N`` candidates per chart for one song and mine preference pairs.

    Args:
        song: General-ID song group with oracle beat grid and GT charts.
        chart_indices: Indices of charts inside ``song.charts`` to mine.
        arrow_model: Loaded Stage-2 model or ensemble wrapper.
        decode_kwargs: Preset-derived kwargs for ``decode_pack_arrows_for_onsets``.
        guard_kwargs: Optional full preset decoding dict for context guard scopes.
        kind_planner_path: Optional resolved Stage-2A checkpoint path.
        candidates_n: Number of sampled candidates per chart.
        min_margin: Minimum GT-alignment gap for non-validity preference pairs.
        max_cand_pairs: Cap on candidate-vs-candidate pairs per chart.
        max_gt_neg_pairs: Cap on ``(human_GT, hard_neg)`` pairs per chart.
        seed: Base RNG seed for this song.
        seed_stride: Seed stride between candidates of the same chart.
        device: Torch device used for Stage-2A inference.

    Returns:
        Tuple ``(pairs, n_cand_vs_cand, n_gt_vs_neg)``.
    """
    pack = mining_scoring.assert_pack_allowed(
        song.song_key.split("/", 1)[0], context="song_pack"
    )
    if not mining_guards.check_resolved_bundle_allowed(
        song.audio_path,
        excludes=set(mining_guards.normalized_excludes(())),
        context="song_audio",
    ):
        return [], 0, 0
    if not chart_indices:
        return [], 0, 0

    preloaded = selection_audio.preload_selection_audio_for_song(
        song.audio_path, arrow_model, use_mert_cache=True
    )
    s2a_by_pos = _resolve_song_stage2a_posteriors(
        kind_planner_path,
        song,
        chart_indices,
        preloaded,
        device,
        kp_weights=kind_planner_weights,
    )
    audio_feats = musicality_verifier.resolve_cached_musicality_audio(song.audio_path)

    exp_specs: list[tuple[np.ndarray, str, int, float]] = []
    exp_seeds: list[int] = []
    exp_s2a: list[np.ndarray | None] | None = [] if s2a_by_pos is not None else None
    for pos, chart_idx in enumerate(chart_indices):
        chart = song.charts[chart_idx]
        spec = (
            chart.gt_times_sec,
            chart.difficulty,
            int(chart.meter),
            float(chart.target_density),
        )
        base = seed + chart_idx * seed_stride
        for cand_k in range(candidates_n):
            exp_specs.append(spec)
            exp_seeds.append(base + cand_k)
            if exp_s2a is not None and s2a_by_pos is not None:
                exp_s2a.append(s2a_by_pos[pos])

    call_kwargs = dict(decode_kwargs)
    call_kwargs["selection_greedy"] = False
    call_kwargs["seeds"] = exp_seeds
    if exp_s2a is not None:
        call_kwargs["stage2a_posteriors"] = exp_s2a

    with contextlib.ExitStack() as stack:
        mining_guards.enter_preset_guard_scopes(stack, guard_kwargs or decode_kwargs)
        exp_logps = stack.enter_context(sampling.pack_logp_collector_scope())
        exp_decoded = pack_decode.decode_pack_arrows_for_onsets(
            exp_specs,
            arrow_model=arrow_model,
            audio_path=song.audio_path,
            bpm=max(1, round(song.gt_bpm)),
            beat_grid=song.oracle_grid,
            preloaded_audio=preloaded,
            **call_kwargs,
        )

    all_pairs: list[dict[str, Any]] = []
    total_cand = 0
    total_gt = 0
    for pos, chart_idx in enumerate(chart_indices):
        chart = song.charts[chart_idx]
        lo = pos * candidates_n
        hi = lo + candidates_n
        cands = exp_decoded[lo:hi]
        cand_logps = exp_logps[lo:hi] if len(exp_logps) == len(exp_decoded) else None
        s2a_post = s2a_by_pos[pos] if s2a_by_pos is not None else None
        gt_beats = _beats_for_times(chart.gt_times_sec, song.oracle_grid)
        gt_score = musicality_verifier.score_candidate_musicality(
            chart.gt_arrow_codes,
            chart.gt_times_sec,
            beats=gt_beats,
            audio_features=audio_feats,
            mean_step_logp=None,
            orig_onsets=chart.gt_times_sec,
            stage2a_posteriors=s2a_post,
        )
        cand_scores: list[musicality_verifier.CandidateMusicalityScore] = []
        cand_alignments: list[GtAlignmentScore] = []
        for cand_k, (c_times, c_codes) in enumerate(cands):
            c_beats = _beats_for_times(c_times, song.oracle_grid)
            c_lp = cand_logps[cand_k] if cand_logps is not None else None
            c_sc = musicality_verifier.score_candidate_musicality(
                c_codes,
                c_times,
                beats=c_beats,
                audio_features=audio_feats,
                mean_step_logp=c_lp,
                orig_onsets=chart.gt_times_sec,
                stage2a_posteriors=s2a_post,
            )
            cand_scores.append(c_sc)
            cand_alignments.append(
                compute_gt_alignment_score(
                    c_times,
                    c_codes,
                    chart.gt_times_sec,
                    chart.gt_arrow_codes,
                    c_sc,
                    gt_score,
                )
            )
        pairs, n_cc, n_gn = build_chart_preference_pairs(
            pack=pack,
            gt_score=gt_score,
            cand_scores=cand_scores,
            cand_alignments=cand_alignments,
            min_margin=min_margin,
            max_cand_pairs=max_cand_pairs,
            max_gt_neg_pairs=max_gt_neg_pairs,
        )
        all_pairs.extend(pairs)
        total_cand += n_cc
        total_gt += n_gn
    return all_pairs, total_cand, total_gt


def _load_general_id_songs(cfg: MiningConfig) -> list[e2e_types.E2eSongGroup]:
    """Pre-scan manifests and load General-ID songs clear of OOD/exclusions."""
    eff_excludes = mining_guards.normalized_excludes(cfg.exclude_bundles)
    exclude_set = set(eff_excludes)
    prescan_manifest_firewall(cfg.index_paths, exclude_bundles=eff_excludes)
    raw_songs = e2e_dataset.load_e2e_song_groups(
        cfg.index_paths,
        split=cfg.split,  # type: ignore[arg-type]
        exclude_bundles=eff_excludes,
    )
    allowed_packs = (
        {p.strip().lower() for p in cfg.packs} if cfg.packs is not None else None
    )
    songs: list[e2e_types.E2eSongGroup] = []
    for song in raw_songs:
        pack = song.song_key.split("/", 1)[0].strip()
        ood_firewall.assert_inner_search_allowed_song_key(
            song.song_key, context="song_pack"
        )
        if pack.lower() in exclude_set:
            continue
        if not mining_guards.check_resolved_bundle_allowed(
            song.audio_path, excludes=exclude_set, context="song_audio"
        ):
            continue
        if allowed_packs is not None and pack.lower() not in allowed_packs:
            continue
        songs.append(song)
    return songs


def mine_bt_verifier_pairs(
    cfg: MiningConfig,
    out_path: str | pathlib.Path,
) -> dict[str, Any]:
    """Run full General-ID candidate decoding, GT ranking, and JSON export.

    Args:
        cfg: Validated :class:`MiningConfig`.
        out_path: Destination JSON path consumable by ``scripts/train_bt_verifier.py``.

    Returns:
        Summary metadata dictionary describing mined pairs and packs.
    """
    valid_cfg = cfg.validated()
    mining_scoring.validate_pairs_out_path(out_path)
    songs = _load_general_id_songs(valid_cfg)
    selected = select_charts_round_robin(songs, max_charts=valid_cfg.max_charts)
    n_charts = sum(len(v) for v in selected.values())

    preset = presets.load_preset(valid_cfg.preset)
    cli_defaults = preset_loading.preset_cli_defaults(preset)
    raw_gen_kwargs = preset_loading.preset_generate_kwargs(preset)
    decode_kwargs = _filter_pack_decode_kwargs(raw_gen_kwargs)
    raw_kp_paths = cli_defaults.get("selection_kind_planner_paths")
    if raw_kp_paths:
        kp_paths, kp_weights = kind_planner_runtime.resolve_kind_planner_spec_paths(
            None,
            raw_kp_paths,
            cli_defaults.get("selection_kind_planner_weights"),
        )
        kp_target: str | tuple[str, ...] | None = (
            kp_paths[0] if len(kp_paths) == 1 else kp_paths
        )
        kp_w_arg: tuple[float, ...] | None = kp_weights if len(kp_paths) > 1 else None
    else:
        kp_target = kind_planner_runtime.resolve_kind_planner_path(
            cli_defaults.get("selection_kind_planner_path")
        )
        kp_w_arg = None
    device = runtime.resolve_device(valid_cfg.device)
    s2_paths = cli_defaults.get("arrow_model_paths") or [
        cli_defaults["arrow_model_path"]
    ]
    arrow_model = arrow_models.load_arrow_models_auto(
        s2_paths,
        weights=cli_defaults.get("arrow_weights"),
        blend_mode=str(cli_defaults.get("arrow_blend_mode", "probs")),
        meta_stacker_path=cli_defaults.get("arrow_meta_stacker_path"),
        device=device,
    )

    all_pairs: list[dict[str, Any]] = []
    n_cand_pairs = 0
    n_gt_pairs = 0
    audio_cache_dir = disk_cache.resolve_xdg_cache_dir("stepcovnet")
    with musicality_audio.musicality_audio_cache_scope(cache_dir=audio_cache_dir):
        for song_idx, song in enumerate(songs):
            chart_indices = selected.get(song.song_key)
            if not chart_indices:
                continue
            pairs, n_cc, n_gn = mine_song_group_pairs(
                song,
                chart_indices,
                arrow_model=arrow_model,
                decode_kwargs=decode_kwargs,
                guard_kwargs=raw_gen_kwargs,
                kind_planner_path=kp_target,
                kind_planner_weights=kp_w_arg,
                candidates_n=valid_cfg.candidates_n,
                min_margin=valid_cfg.min_margin,
                max_cand_pairs=valid_cfg.max_cand_pairs_per_chart,
                max_gt_neg_pairs=valid_cfg.max_gt_neg_pairs_per_chart,
                seed=valid_cfg.seed + song_idx * valid_cfg.seed_stride,
                seed_stride=valid_cfg.seed_stride,
                device=device,
            )
            all_pairs.extend(pairs)
            n_cand_pairs += n_cc
            n_gt_pairs += n_gn

    distinct_packs = sorted({str(p["pack"]) for p in all_pairs})
    metadata: dict[str, Any] = {
        "schema_version": bt_verifier.BT_VERIFIER_SCHEMA_VERSION,
        "preset": str(valid_cfg.preset),
        "split": valid_cfg.split,
        "candidates_n": valid_cfg.candidates_n,
        "min_margin": valid_cfg.min_margin,
        "seed": valid_cfg.seed,
        "n_charts": n_charts,
        "n_packs": len(distinct_packs),
        "n_pairs": len(all_pairs),
        "n_cand_vs_cand_pairs": n_cand_pairs,
        "n_gt_vs_neg_pairs": n_gt_pairs,
        "packs": distinct_packs,
        "training_index_paths": list(valid_cfg.index_paths),
        "excluded_bundles": list(
            mining_guards.normalized_excludes(valid_cfg.exclude_bundles)
        ),
    }
    saved = validate_and_write_pairs_json(
        all_pairs, out_path, metadata=metadata, min_packs=valid_cfg.min_packs
    )
    metadata["out_path"] = str(saved)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for General-ID BT verifier pair mining."""
    parser = argparse.ArgumentParser(
        description=(
            "Mine non-circular GT-grounded General-ID preference pairs for "
            "scripts/train_bt_verifier.py."
        )
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_PATH,
        help=(
            "Destination .json dataset path consumable by "
            "scripts/train_bt_verifier.py (default: %(default)s)."
        ),
    )
    parser.add_argument("--preset", default="fast")
    parser.add_argument(
        "--index-paths", nargs="+", default=list(DEFAULT_GENERAL_ID_INDEX_PATHS)
    )
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--packs", nargs="+", default=None)
    parser.add_argument(
        "--exclude-bundles", nargs="*", default=list(DEFAULT_EXCLUDED_BUNDLES)
    )
    parser.add_argument("--max-charts", type=int, default=0)
    parser.add_argument("--candidates-n", type=int, default=DEFAULT_CANDIDATES_N)
    parser.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN)
    parser.add_argument(
        "--max-cand-pairs-per-chart",
        type=int,
        default=DEFAULT_MAX_CAND_PAIRS_PER_CHART,
    )
    parser.add_argument(
        "--max-gt-neg-pairs-per-chart",
        type=int,
        default=DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART,
    )
    parser.add_argument("--min-packs", type=int, default=MIN_DISTINCT_PACKS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed-stride", type=int, default=DEFAULT_SEED_STRIDE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """Run General-ID BT verifier pair mining CLI."""
    args = build_parser().parse_args(argv)
    cfg = MiningConfig(
        preset=str(args.preset),
        index_paths=tuple(str(p) for p in args.index_paths),
        split=str(args.split),
        packs=tuple(str(p) for p in args.packs) if args.packs else None,
        exclude_bundles=tuple(str(b) for b in args.exclude_bundles),
        max_charts=int(args.max_charts),
        candidates_n=int(args.candidates_n),
        min_margin=float(args.min_margin),
        max_cand_pairs_per_chart=int(args.max_cand_pairs_per_chart),
        max_gt_neg_pairs_per_chart=int(args.max_gt_neg_pairs_per_chart),
        min_packs=int(args.min_packs),
        seed=int(args.seed),
        seed_stride=int(args.seed_stride),
        device=str(args.device),
    ).validated()
    mining_scoring.validate_pairs_out_path(args.out)

    if args.dry_run:
        prescan_manifest_firewall(cfg.index_paths, exclude_bundles=cfg.exclude_bundles)
        print(
            f"[bt_pair_mine] DRY RUN preset={cfg.preset} split={cfg.split} "
            f"N={cfg.candidates_n} min_margin={cfg.min_margin} "
            f"max_charts={cfg.max_charts} min_packs={cfg.min_packs} "
            f"indexes={list(cfg.index_paths)} "
            f"excludes={list(mining_guards.normalized_excludes(cfg.exclude_bundles))} "
            f"out={args.out}",
            flush=True,
        )
        return 0

    summary = mine_bt_verifier_pairs(cfg, args.out)
    print(
        f"[bt_pair_mine] charts={summary['n_charts']} packs={summary['n_packs']} "
        f"pairs={summary['n_pairs']} (cand={summary['n_cand_vs_cand_pairs']}, "
        f"gt_neg={summary['n_gt_vs_neg_pairs']}) out={summary['out_path']}",
        flush=True,
    )
    return 0
