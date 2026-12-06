"""Shared synthetic chart and OOF checkpoint fixtures for ensemble postproc tests."""

from __future__ import annotations

import json
import pathlib
import tempfile

import numpy as np

from scripts import eval_selection_ensemble
from stepcovnet.selection import constants, datasets, hold_state
from tests.selection.meta_router_mlp_test import (
    _write_two_dummy_ddcl_checkpoints,
)


def _make_valid_hold_chart(
    song_key: str,
    n_steps: int,
    seed: int,
) -> datasets.SelectionChart:
    """Create a synthetic chart with valid hold lifecycles (2 -> 0 -> 3) and taps."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0.5, 0.5 * n_steps, n_steps, dtype=np.float64)
    beats = times * 2.0
    codes = np.zeros((n_steps,), dtype=np.int64)
    holding = np.zeros((constants.N_PANELS,), dtype=bool)
    taps = np.array([1, 4, 16, 64, 5], dtype=np.int64)
    for t in range(n_steps):
        if t == n_steps - 1:
            # Release all active holds cleanly on final step.
            digits = np.where(holding, 3, 1 if not np.any(holding) else 0)
            if not np.any(digits):
                digits[0] = 1
            code = int(64 * digits[0] + 16 * digits[1] + 4 * digits[2] + digits[3])
        elif np.any(holding):
            digits = np.where(holding, 3, 0)
            code = int(64 * digits[0] + 16 * digits[1] + 4 * digits[2] + digits[3])
        elif t % 5 == 1 and t + 1 < n_steps:
            code = 2  # Panel 3 hold start
        else:
            code = int(rng.choice(taps))
        codes[t] = code
        code_digits = constants.ARROW_TO_DIGITS[code]
        holding = (holding & (code_digits == 0)) | (code_digits == 2)

    dp = np.full((n_steps,), 1.0, dtype=np.float32)
    dp[0] = 0.0
    dn = np.full((n_steps,), 1.0, dtype=np.float32)
    dn[-1] = 0.0
    bp = np.mod(beats, 1.0).astype(np.float32)
    hs = hold_state.compute_causal_hold_states(codes)
    pr = hold_state.compute_causal_panel_recency(codes, beats)
    fs = hold_state.compute_causal_foot_stance(codes, beats, times)
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=dp,
        delta_beat_next=dn,
        beat_phase=bp,
        hold_states=hs,
        audio_path="",
        panel_recency=pr,
        foot_stance=fs,
    )


def setup_oof_ensemble_env() -> tuple[
    tempfile.TemporaryDirectory[str],
    pathlib.Path,
    list[pathlib.Path],
    pathlib.Path,
]:
    """Build one shared 2-chart/2-checkpoint fixture for OOF ensemble tests."""
    shared_tmp = tempfile.TemporaryDirectory()
    root, ckpt_paths = _write_two_dummy_ddcl_checkpoints(pathlib.Path(shared_tmp.name))
    idx_path = root / "training_index_standard.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    for ent in idx_data["entries"]:
        ent["split"] = "val"
        ent["num_steps"] = 10
        ch_path = root / ent["chart_relpath"]
        pack = json.loads(ch_path.read_text(encoding="utf-8"))
        ch = pack["charts"][0]
        ch["times_sec"] = ch["times_sec"][:10]
        ch["arrow_rows"] = ch["arrow_rows"][:10]
        ch["column_codes"] = ch["column_codes"][:10]
        ch["summary"]["num_steps"] = 10
        ch_path.write_text(json.dumps(pack), encoding="utf-8")
    idx_path.write_text(json.dumps(idx_data), encoding="utf-8")
    logits_cache_dir = root / "logits_cache"
    eval_selection_ensemble.evaluate_selection_ensemble(
        ckpt_paths,
        split="val",
        device="cpu",
        include_freerun=False,
        logits_cache_dir=logits_cache_dir,
        cache_logits_only=True,
    )
    return shared_tmp, root, ckpt_paths, logits_cache_dir
