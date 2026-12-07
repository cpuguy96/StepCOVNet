from __future__ import annotations

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import (
    ensemble_prepare,
    ensemble_runners,
    member_prefill,
)


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    """Create a tiny synthetic chart for runner initialization verification."""
    return datasets.SelectionChart(
        song_key="pack/ens_runner_song",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_public_all_exports_only() -> None:
    """``ensemble_runners.__all__`` exports public symbols only."""
    assert ensemble_runners.__all__
    assert all(not s.startswith("_") for s in ensemble_runners.__all__)
    for sym in ensemble_runners.__all__:
        assert hasattr(ensemble_runners, sym), sym


def test_setup_ensemble_runners_cpu_fallback() -> None:
    """CPU execution initializes eager per-member ``dyn_cache`` without CUDA Graphs."""
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )
    m1 = models.build_selection_model(exp).eval()
    m2 = models.build_selection_model(exp).eval()
    dev = torch.device("cpu")
    ch = _toy_chart(4)

    prep = ensemble_prepare.prepare_ensemble_batch(
        [(m1, exp), (m2, exp)],
        [[ch, ch]],
        [0.6, 0.4],
        blend_mode="probs",
        device=dev,
        seeds=None,
        seed=42,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep is not None
    fused_runner, used_hit = ensemble_runners.setup_ensemble_runners(
        prep,
        loaded_models=[(m1, exp), (m2, exp)],
        weights=[0.6, 0.4],
        blend_mode="probs",
        meta_stacker=None,
        device=dev,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert fused_runner is None
    assert not used_hit
    assert all(mp["dyn_cache"] is not None for mp in prep.member_prepared)


def test_prefill_member_gpu_inputs_dedup_allocation_flags() -> None:
    """``expand_to_batch=False`` and ``include_unique=False`` skip redundant allocations."""
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )
    m1 = models.build_selection_model(exp).eval()
    dev = torch.device("cpu")
    ch = _toy_chart(4)
    prep = ensemble_prepare.prepare_ensemble_batch(
        [(m1, exp)],
        [[ch], [ch]],
        [1.0],
        blend_mode="probs",
        device=dev,
        seeds=[42, 43],
        seed=42,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep is not None
    mp = prep.member_prepared[0]

    hit_ms = member_prefill.prefill_member_gpu_inputs(
        mp,
        b_cnt=2,
        max_n=4,
        bucket_len=1024,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        expand_to_batch=False,
        include_unique=True,
    )
    assert hit_ms["unique_count"] == 1
    assert hit_ms["valid_pad_t"] is None
    assert hit_ms["unique_valid_pad_t"] is not None

    cap_ms = member_prefill.prefill_member_gpu_inputs(
        mp,
        b_cnt=2,
        max_n=4,
        bucket_len=1024,
        device=dev,
        amp_dtype=None,
        act_dtype=torch.float32,
        expand_to_batch=True,
        include_unique=False,
    )
    assert cap_ms["valid_pad_t"] is not None
    assert cap_ms["unique_valid_pad_t"] is None
