from __future__ import annotations

import contextlib
import pathlib

from stepcovnet.e2e_eval import eval_cli_helpers, forensic_miner_io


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
            s1_quiet_rel_db=-18.0,
            s1_quiet_window_sec=0.25,
        )
    assert fp_thread_safe == fp_ref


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
