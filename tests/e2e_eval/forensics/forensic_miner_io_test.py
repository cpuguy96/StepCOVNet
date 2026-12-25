from __future__ import annotations

import contextlib
import pathlib

import torch

from stepcovnet.e2e_eval import eval_cli_helpers, stage1_cache
from stepcovnet.e2e_eval.forensics import forensic_miner_io


def test_compute_onset_fingerprint_at_root_matches_cli_helper_without_chdir(
    tmp_path: pathlib.Path,
) -> None:
    rel_ckpt = pathlib.Path("models/release/stage1/demo/best.pt")
    ckpt = tmp_path / rel_ckpt
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"checkpoint-bytes")
    meta = {
        "onset_model_paths": [rel_ckpt.as_posix(), "models/missing/foo.pt"],
        "onset_weights": [0.6, 0.4],
        "onset_hold_weights": [0.5, 0.5],
        "onset_jump_weights": [0.7, 0.3],
    }
    dec = {
        "beat_tracker": "auto",
        "snap_beats": True,
        "threshold": 0.5,
        "subslot_offset_scale": 0.1,
        "s1_bar_phase_tta": True,
        "s1_density_clamp_band": 0.15,
        "s1_density_clamp_max_shift": 0.5,
        "s1_phrase_consistency_alpha": 0.25,
        "s1_phrase_consistency_sim_threshold": 0.9,
        "s1_phrase_consistency_lags": [4, 8, 16],
        "s1_quiet_rel_db": -18.0,
        "s1_quiet_window_sec": 0.25,
    }
    before_cwd = pathlib.Path.cwd()
    fp_thread_safe = forensic_miner_io.compute_onset_fingerprint_at_root(
        meta=meta, dec=dec, data_root=tmp_path
    )
    assert pathlib.Path.cwd() == before_cwd
    with contextlib.chdir(tmp_path):
        fp_ref = eval_cli_helpers.compute_onset_fingerprint(
            onset_paths=meta["onset_model_paths"],
            onset_weights=meta["onset_weights"],
            onset_hold_weights=meta["onset_hold_weights"],
            onset_jump_weights=meta["onset_jump_weights"],
            beat_tracker="auto",
            snap_beats=True,
            threshold=0.5,
            subslot_offset_scale=0.1,
            s1_bar_phase_tta=True,
            s1_density_clamp_band=0.15,
            s1_density_clamp_max_shift=0.5,
            s1_phrase_consistency_alpha=0.25,
            s1_phrase_consistency_sim_threshold=0.9,
            s1_phrase_consistency_lags=(4, 8, 16),
            s1_quiet_rel_db=-18.0,
            s1_quiet_window_sec=0.25,
        )
    assert fp_thread_safe == fp_ref
    fp_other_lags = forensic_miner_io.compute_onset_fingerprint_at_root(
        meta=meta,
        dec={**dec, "s1_phrase_consistency_lags": [16, 32, 64]},
        data_root=tmp_path,
    )
    assert fp_other_lags != fp_thread_safe


def test_infer_data_root_and_empty_mode_records(tmp_path: pathlib.Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    eval_path = tmp_path / "experiments" / "e2e" / "eval_e2e_allpad.json"
    eval_path.parent.mkdir(parents=True)
    assert forensic_miner_io.infer_data_root(eval_path) == tmp_path
    assert (
        forensic_miner_io.load_song_groups(
            {}, data_root=tmp_path, allow_outer_promotion_gate=False
        )
        == {}
    )
    cache, enabled = forensic_miner_io.maybe_build_s1_cache(
        None, {}, data_root=tmp_path
    )
    assert cache is None and enabled is False
    try:
        forensic_miner_io.extract_mode_records(
            {"modes": {}},
            eval_path=eval_path,
            mode="e2e",
            song_groups={},
            cache=None,
            cache_stats={"grid_hits": 0, "onset_hits": 0, "onset_misses": 0},
        )
    except ValueError as exc:
        assert "No modes" in str(exc)
    else:
        raise AssertionError("Expected ValueError on empty modes")


def test_maybe_build_s1_cache_matches_runner_fingerprint_for_struct_bar(
    tmp_path: pathlib.Path,
) -> None:
    rel_ckpt = pathlib.Path("models/release/stage1/sb/best.pt")
    ckpt = tmp_path / rel_ckpt
    ckpt.parent.mkdir(parents=True)
    torch.save({"model_config": {"use_struct_bar": True}}, ckpt)
    cache_dir = tmp_path / "s1_cache"
    cache_dir.mkdir()
    dec = {
        "beat_tracker": "beat_this",
        "snap_beats": False,
        "threshold": 0.5,
        "subslot_offset_scale": 0.0,
        "s1_bar_phase_tta": False,
        "s1_quiet_rel_db": None,
        "s1_quiet_window_sec": 0.25,
    }
    meta = {"onset_model_paths": [rel_ckpt.as_posix()], "onset_weights": [1.0]}
    cache, enabled = forensic_miner_io.maybe_build_s1_cache(
        cache_dir, {"decoding": dec, "metadata": meta}, data_root=tmp_path
    )
    assert enabled is True and cache is not None
    with contextlib.chdir(tmp_path):
        base_fp = eval_cli_helpers.compute_onset_fingerprint(
            onset_paths=meta["onset_model_paths"],
            onset_weights=meta["onset_weights"],
            threshold=0.5,
            beat_tracker="beat_this",
            snap_beats=False,
        )
    ref_cache = stage1_cache.E2eStage1Cache(
        cache_dir, onset_fingerprint=base_fp, use_struct_bar=True
    )
    no_sb_cache = stage1_cache.E2eStage1Cache(
        cache_dir, onset_fingerprint=base_fp, use_struct_bar=False
    )
    assert cache.onset_fingerprint == ref_cache.onset_fingerprint
    assert cache.onset_fingerprint != no_sb_cache.onset_fingerprint


def test_e2e_decoding_config_cli_parity() -> None:
    import ast
    import dataclasses

    from stepcovnet.e2e_eval import eval_cli, types

    allowlist = {"use_mert_cache"}  # wired from --mert_cache
    fields = {f.name for f in dataclasses.fields(types.E2eDecodingConfig)}
    parser_dests = {a.dest for a in eval_cli.build_parser()._actions}
    assert (fields - allowlist) <= parser_dests
    assert "mert_cache" in parser_dests

    cli_path = (
        pathlib.Path(__file__).resolve().parents[3]
        / "src"
        / "stepcovnet"
        / "e2e_eval"
        / "cli.py"
    )
    tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
    wired_kwargs: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "E2eDecodingConfig"
        ):
            wired_kwargs.update(kw.arg for kw in node.keywords if kw.arg is not None)
    assert wired_kwargs == fields


def test_stage1_cache_fingerprints_cover_all_s1_decoding_fields() -> None:
    import dataclasses
    import inspect

    from stepcovnet.e2e_eval import types

    s1_fields = {
        f.name
        for f in dataclasses.fields(types.E2eDecodingConfig)
        if f.name.startswith("s1_")
        and f.name not in {"s1_hold_end_alpha", "s1_hold_end_center"}
    } | {"threshold", "subslot_offset_scale"}
    extend_params = set(
        inspect.signature(stage1_cache.extend_onset_fingerprint).parameters
    )
    cache_params = set(
        inspect.signature(stage1_cache.E2eStage1Cache.__init__).parameters
    )
    cli_fp_params = set(
        inspect.signature(eval_cli_helpers.compute_onset_fingerprint).parameters
    )
    miner_keys = set(forensic_miner_io._s1_decode_kwargs({}).keys())
    assert s1_fields <= extend_params
    assert s1_fields <= cache_params
    assert s1_fields <= cli_fp_params
    assert s1_fields <= miner_keys
    for params in (extend_params, cache_params, cli_fp_params, miner_keys):
        assert "s1_phrase_consistency_lags" in params


def test_compute_onset_fp_reuses_struct_bar_flags(tmp_path: pathlib.Path) -> None:
    from unittest import mock

    import torch

    from stepcovnet.e2e_eval import eval_cli_helpers

    ckpt = tmp_path / "m_on.pt"
    torch.save({"model_config": {"use_struct_bar": True}}, ckpt)
    with mock.patch.object(
        eval_cli_helpers,
        "compute_onset_fingerprint",
        wraps=eval_cli_helpers.compute_onset_fingerprint,
        autospec=True,
    ) as spy_fp:
        fp, has_sb = forensic_miner_io._compute_onset_fp_and_struct_bar(
            meta={"onset_model_paths": [str(ckpt)], "onset_weights": [1.0]},
            dec={"threshold": 0.5, "beat_tracker": "beat_this", "snap_beats": False},
            data_root=None,
        )
    assert has_sb is True
    assert isinstance(fp, str) and len(fp) == 16
    assert spy_fp.call_count == 1
    assert spy_fp.call_args.kwargs.get("struct_bar_flags") == [True]


def test_forensic_miner_io_fallbacks_and_per_chart_items(
    tmp_path: pathlib.Path,
) -> None:
    import numpy as np

    from stepcovnet import beat_tracking
    from stepcovnet.e2e_eval import types

    # infer_data_root falls back to cwd when no parent contains data/.
    isolated = tmp_path / "no_data" / "eval_e2e.json"
    isolated.parent.mkdir(parents=True)
    inferred = forensic_miner_io.infer_data_root(isolated)
    assert inferred is None or (inferred / "data").is_dir()

    # Nonexistent index path returns {}.
    assert (
        forensic_miner_io.load_song_groups(
            {"training_index_paths": ["missing_index.json"]},
            data_root=tmp_path,
            allow_outer_promotion_gate=False,
        )
        == {}
    )

    # Nonexistent s1_cache_dir returns (None, False).
    assert forensic_miner_io.maybe_build_s1_cache(
        tmp_path / "missing_cache", {}, data_root=tmp_path
    ) == (None, False)

    # Existing s1_cache_dir with no onset paths or fingerprint uses empty fp.
    cache_dir = tmp_path / "empty_s1_cache"
    cache_dir.mkdir()
    cache, enabled = forensic_miner_io.maybe_build_s1_cache(
        cache_dir, {}, data_root=tmp_path
    )
    assert enabled is True and cache is not None and cache.onset_fingerprint == ""

    # Song group with empty gt_arrow_codes + grid hit + onset miss + empty onset hit.
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="auto",
    )
    cache.save_grid(
        song_key="pack/s0",
        beat_mode="e2e",
        beat_tracker="auto",
        snap_beats=True,
        grid=grid,
    )
    ch_empty = types.E2eChartGroundTruth(
        song_key="pack/s0",
        normalized_id="s0",
        difficulty="easy",
        meter=4,
        gt_times_sec=np.zeros((0,), dtype=np.float64),
        gt_arrow_codes=np.zeros((0,), dtype=np.int64),
        n_gt_beats=3,
        target_density=0.0,
        gt_beats=np.zeros((0,), dtype=np.float64),
    )
    ch_hit = types.E2eChartGroundTruth(
        song_key="pack/s0",
        normalized_id="s0",
        difficulty="hard",
        meter=8,
        gt_times_sec=np.array([0.5], dtype=np.float64),
        gt_arrow_codes=np.array([1], dtype=np.int64),
        n_gt_beats=3,
        target_density=1.0,
        gt_beats=np.array([1.0], dtype=np.float64),
    )
    cache.save_onsets(
        np.zeros((0,), dtype=np.float64),
        song_key="pack/s0",
        difficulty="hard",
        meter=8,
        target_density=1.0,
        beat_mode="e2e",
        beat_times=grid.beat_times,
    )
    group = types.E2eSongGroup(
        song_key="pack/s0",
        normalized_id="s0",
        audio_path="s0.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(ch_empty, ch_hit),
    )
    stats: dict[str, object] = {"grid_hits": 0, "onset_hits": 0, "onset_misses": 0}
    chosen, recs, _ = forensic_miner_io.extract_mode_records(
        {
            "modes": {
                "e2e": {
                    "per_chart": [
                        {
                            "song_key": "pack/s0",
                            "difficulty": "hard",
                            "bpm": -5.0,
                            "e2e_score": 0.5,
                        },
                        {
                            "song_key": "pack/s0",
                            "difficulty": "hard",
                            "bpm": "bad",
                            "e2e_score": 0.5,
                        },
                    ]
                }
            }
        },
        eval_path=isolated,
        mode="e2e",
        song_groups={"pack/s0": group},
        cache=cache,
        cache_stats=stats,
    )
    assert chosen == "e2e" and len(recs) == 2
    assert stats["grid_hits"] == 2
    assert stats["onset_hits"] == 2
    assert stats["onset_misses"] == 2

    # Also cover cache=None path.
    _, recs_nocache, _ = forensic_miner_io.extract_mode_records(
        {"modes": {"e2e": {"per_song": {"pack/s0": {"e2e_score": 0.8}}}}},
        eval_path=isolated,
        mode="e2e",
        song_groups={"pack/s0": group},
        cache=None,
        cache_stats=stats,
    )
    assert len(recs_nocache) == 1
