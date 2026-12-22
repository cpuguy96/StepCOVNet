from __future__ import annotations

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import (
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


def test_setup_ensemble_runners_simulated_cuda_fused_and_fallback() -> None:
    """Simulate CUDA fused-runner hit/miss/eviction/fallback branches via specced mocks."""
    import types
    from unittest import mock

    from stepcovnet.stage2.evaluation import (
        fused_runner as fused_runner_mod,
    )
    from stepcovnet.stage2.evaluation import (
        member_prefill_inplace,
        static_runners,
    )

    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC, lstm_units=8, lstm_layers=1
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
        [0.5, 0.5],
        blend_mode="probs",
        device=dev,
        seeds=[0],
        seed=0,
        precision="fp32",
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep is not None
    fake_cuda = types.SimpleNamespace(type="cuda", index=0)
    fake_ms = {
        "model": m1,
        "ds": exp.dataset,
        "mc": exp.model,
        "valid_pad_t": torch.ones(prep.b_cnt, prep.bucket_len, dtype=torch.bool),
        "aux_pad_t": torch.zeros(prep.b_cnt, prep.bucket_len, exp.dataset.aux_dim),
        "pre_audio_ctx": None,
        "pre_biaudio_ctx": None,
        "ddc_pre_step_mert": None,
        "ddcl_pre_audio_feats": None,
        "include_motif_v3": False,
        "cand_slots": 0,
        "cand_dim": 0,
        "unique_count": 1,
        "unique_inv_idx": None,
    }
    fake_fused = types.SimpleNamespace(
        member_caches=[{}, {}],
        meta_hidden_buf=torch.ones(1, 2),
    )
    fused_key = (
        prep.b_cnt,
        prep.bucket_len,
        (id(m1), id(m2)),
        0,
        (0.5, 0.5),
        "probs",
        prep.amp_dtype,
        prep.aux_dims_by_grp,
        prep.v3_specs_by_grp,
        tuple(prep.member_aux_gidx),
        tuple(prep.member_v3_gidx),
        False,
        False,
        int(prep.cpu_tail_np.shape[1]),
    )
    with (
        mock.patch.object(
            fused_runner_mod,
            "prefill_member_gpu_inputs",
            return_value=fake_ms,
            autospec=True,
        ) as mock_prefill,
        mock.patch.object(
            fused_runner_mod, "trim_cuda_prefill_pool_if_high", autospec=True
        ),
        mock.patch.object(fused_runner_mod, "guard_cuda_vram_headroom", autospec=True),
        mock.patch.object(
            fused_runner_mod,
            "init_member_cache_padded",
            return_value={},
            autospec=True,
        ),
        mock.patch.object(
            member_prefill_inplace,
            "copy_ms_into_static_cache",
            return_value=True,
            autospec=True,
        ) as mock_copy,
        mock.patch.object(torch.cuda, "empty_cache", autospec=True),
    ):
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[fused_key] = fake_fused
        try:
            got, hit = ensemble_runners.setup_ensemble_runners(
                prep,
                loaded_models=[(m1, exp), (m2, exp)],
                weights=[0.5, 0.5],
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                compile_step=True,
                compile_step_inductor=False,
            )
            assert got is fake_fused and hit is True
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(fused_key, None)

        # Simulated cache copy failure -> falls back to per-member StaticMemberStepRunner failure -> eager dyn_cache.
        mock_copy.return_value = False
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[fused_key] = fake_fused
        with (
            mock.patch.object(
                fused_runner_mod,
                "FusedEnsembleStepRunner",
                side_effect=RuntimeError("no cuda graph"),
                autospec=True,
            ),
            mock.patch.object(
                static_runners,
                "StaticMemberStepRunner",
                side_effect=RuntimeError("no member graph"),
                autospec=True,
            ),
            mock.patch.object(
                static_runners, "evict_stale_fused_runners", autospec=True
            ),
            mock.patch.object(
                static_runners, "evict_stale_static_runners", autospec=True
            ),
        ):
            import pytest

            with pytest.warns(RuntimeWarning):
                got_fb, hit_fb = ensemble_runners.setup_ensemble_runners(
                    prep,
                    loaded_models=[(m1, exp), (m2, exp)],
                    weights=[0.5, 0.5],
                    blend_mode="probs",
                    meta_stacker=None,
                    device=fake_cuda,  # type: ignore[arg-type]
                    compile_step=True,
                    compile_step_inductor=False,
                )
            assert got_fb is None and hit_fb is False
            assert all(mp["dyn_cache"] is not None for mp in prep.member_prepared)

        # Hit with meta_hidden_buf=None
        fake_fused_no_meta = types.SimpleNamespace(
            member_caches=[{}, {}], meta_hidden_buf=None
        )
        mock_copy.return_value = True
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[fused_key] = fake_fused_no_meta
        try:
            got_nm, hit_nm = ensemble_runners.setup_ensemble_runners(
                prep,
                loaded_models=[(m1, exp), (m2, exp)],
                weights=[0.5, 0.5],
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                compile_step=True,
                compile_step_inductor=False,
            )
            assert got_nm is fake_fused_no_meta and hit_nm is True
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(fused_key, None)

        # Fused miss -> successful capture
        with (
            mock.patch.object(
                fused_runner_mod,
                "FusedEnsembleStepRunner",
                return_value=fake_fused_no_meta,
                autospec=True,
            ),
            mock.patch.object(
                static_runners, "evict_stale_fused_runners", autospec=True
            ),
        ):
            got_cap, hit_cap = ensemble_runners.setup_ensemble_runners(
                prep,
                loaded_models=[(m1, exp), (m2, exp)],
                weights=[0.5, 0.5],
                blend_mode="probs",
                meta_stacker=None,
                device=fake_cuda,  # type: ignore[arg-type]
                compile_step=True,
                compile_step_inductor=False,
            )
            assert got_cap is fake_fused_no_meta and hit_cap is False
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(fused_key, None)

        # Single-member CUDA compile_step=True + per-member runner miss (with stale key) + hit w/ unique_inv_idx
        prep_1 = ensemble_prepare.prepare_ensemble_batch(
            [(m1, exp)],
            [[ch]],
            [1.0],
            blend_mode="probs",
            device=dev,
            seeds=[0],
            seed=0,
            precision="fp32",
            cache_mode="auto",
            meta_stacker=None,
            compile_step=False,
            compile_step_inductor=False,
        )
        assert prep_1 is not None
        fake_ms_u = {
            **fake_ms,
            "unique_inv_idx": torch.tensor([0]),
            "unique_valid_pad_t": fake_ms["valid_pad_t"],
            "unique_aux_pad_t": fake_ms["aux_pad_t"],
            "unique_pre_audio_ctx": None,
            "unique_pre_biaudio_ctx": None,
            "unique_ddc_pre_step_mert": None,
            "unique_ddcl_pre_audio_feats": None,
        }
        fake_member_r = types.SimpleNamespace(reset_for_song=lambda *_a, **_kw: True)
        stale_key = (999, 999)
        static_runners.STATIC_STEP_RUNNER_CACHE[m1] = {stale_key: fake_member_r}  # type: ignore[dict-item]
        mock_prefill.return_value = fake_ms_u
        try:
            with (
                mock.patch.object(
                    static_runners,
                    "StaticMemberStepRunner",
                    return_value=fake_member_r,
                    autospec=True,
                ),
                mock.patch.object(
                    static_runners, "evict_stale_fused_runners", autospec=True
                ),
                mock.patch.object(
                    static_runners, "evict_stale_static_runners", autospec=True
                ),
            ):
                got_1, hit_1 = ensemble_runners.setup_ensemble_runners(
                    prep_1,
                    loaded_models=[(m1, exp)],
                    weights=[1.0],
                    blend_mode="probs",
                    meta_stacker=None,
                    device=fake_cuda,  # type: ignore[arg-type]
                    compile_step=True,
                    compile_step_inductor=False,
                )
                assert got_1 is None and hit_1 is False
                assert prep_1.member_prepared[0]["runner"] is fake_member_r
                assert stale_key not in static_runners.STATIC_STEP_RUNNER_CACHE[m1]

                # Second call hits cached per-member runner via unique rows
                got_2, hit_2 = ensemble_runners.setup_ensemble_runners(
                    prep_1,
                    loaded_models=[(m1, exp)],
                    weights=[1.0],
                    blend_mode="probs",
                    meta_stacker=None,
                    device=fake_cuda,  # type: ignore[arg-type]
                    compile_step=True,
                    compile_step_inductor=False,
                )
                assert got_2 is None and hit_2 is False
                assert prep_1.member_prepared[0]["runner"] is fake_member_r

                # Third call with reset_for_song returning False falls back to recapture (316->321)
                fake_member_fail = types.SimpleNamespace(
                    reset_for_song=lambda *_a, **_kw: False
                )
                for k in list(static_runners.STATIC_STEP_RUNNER_CACHE[m1]):
                    static_runners.STATIC_STEP_RUNNER_CACHE[m1][k] = fake_member_fail  # type: ignore[assignment]
                got_3, hit_3 = ensemble_runners.setup_ensemble_runners(
                    prep_1,
                    loaded_models=[(m1, exp)],
                    weights=[1.0],
                    blend_mode="probs",
                    meta_stacker=None,
                    device=fake_cuda,  # type: ignore[arg-type]
                    compile_step=True,
                    compile_step_inductor=False,
                )
                assert got_3 is None and hit_3 is False
        finally:
            static_runners.STATIC_STEP_RUNNER_CACHE.pop(m1, None)
