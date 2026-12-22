from __future__ import annotations

from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import (
    ensemble_generate,
    ensemble_prepare,
    hold_lookahead,
    hold_lookahead_cache_copy,
    hold_lookahead_runner,
    hold_lookahead_runner_pool,
    hold_lookahead_state,
)


def _tiny_exp(
    model_type: str,
    *,
    context_len: int = 4,
    use_causal_song_memory: bool = False,
) -> config.SelectionExperimentConfig:
    is_ddcl = model_type in constants.DDCL_MODEL_TYPES
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=context_len,
            ddcl_audio_steps=2 if is_ddcl else 1,
        ),
        model=config.SelectionModelConfig(
            model_type=model_type,
            lstm_units=16 if is_ddcl else 8,
            lstm_layers=1,
            d_model=16,
            n_heads=2,
            n_layers=1,
            use_causal_song_memory=use_causal_song_memory,
        ),
        run=config.SelectionRunConfig(),
    )


def _init_pair(
    mdl: torch.nn.Module,
    mtype: str,
    aux_b: torch.Tensor,
    *,
    batch_size: int,
    n_steps: int,
    static_cache: bool,
) -> dict[str, Any]:
    cache_arg: Any = (
        batch_size
        if mtype
        in (
            constants.MODEL_TYPE_DDC,
            constants.MODEL_TYPE_DDCL,
            constants.MODEL_TYPE_K4_DDCL,
            constants.MODEL_TYPE_ITGPT,
        )
        else aux_b
    )
    c_kw: dict[str, Any] = {"max_steps": n_steps, "static_cache": static_cache}
    if mtype != constants.MODEL_TYPE_DDC:
        c_kw["max_cache_len"] = 4
    return mdl.init_freerun_cache(cache_arg, **c_kw)  # type: ignore[operator]


def _k4_idx(rows: list[int]) -> torch.Tensor:
    arr = np.asarray(rows, dtype=np.int64)
    return torch.from_numpy((arr[:, None] * 4 + np.arange(4)[None, :]).reshape(-1))


def test_resolve_lookahead_beam_bucket() -> None:
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(1) == 4
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(4) == 4
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(5) == 8
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(16) == 16
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(17) == 32
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(33) == 64
    assert hold_lookahead_runner.resolve_lookahead_beam_bucket(65) == 80


def test_copy_cache_into_static_all_families_dyn_and_static_parity() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(2027)
    b_src, n_steps, beam_cap = 2, 8, 8
    row_sel = [0, 1, 0, 1]
    idx_b = torch.tensor(row_sel, dtype=torch.long)
    idx_stream = _k4_idx(row_sel)
    specs = [(mt, False) for mt in constants.VALID_MODEL_TYPES] + [
        (constants.MODEL_TYPE_K4_ITGPT, True),
        (constants.MODEL_TYPE_K4_DDCL, True),
    ]
    for mtype, use_mem in specs:
        exp = _tiny_exp(mtype, context_len=4, use_causal_song_memory=use_mem)
        mdl = models.build_selection_model(exp).eval()
        is_k4 = mtype in constants.EXACT_K4_MODEL_TYPES
        aux_src = torch.randn((b_src, n_steps, exp.dataset.aux_dim))
        aux_cap = torch.zeros((beam_cap, n_steps, exp.dataset.aux_dim))
        dyn_c = _init_pair(
            mdl, mtype, aux_src, batch_size=b_src, n_steps=n_steps, static_cache=False
        )
        stat_src = _init_pair(
            mdl, mtype, aux_src, batch_size=b_src, n_steps=n_steps, static_cache=True
        )
        # Advance both past ring-buffer wraparound (steps 0..4).
        for t in range(5):
            tok_t = torch.full((b_src, 1), 1 + t, dtype=torch.long)
            aux_t = aux_src[:, t : t + 1, :]
            _, dyn_c = mdl.forward_step(tok_t, aux_t, dyn_c, step_idx=t)  # type: ignore[operator]
            _, stat_src = mdl.forward_step(tok_t, aux_t, stat_src, step_idx=t)  # type: ignore[operator]

        ref_dyn = hold_lookahead.gather_freerun_cache(
            mdl, exp, dyn_c, row_sel, device=dev, step_idx=4
        )
        dst_from_dyn = _init_pair(
            mdl, mtype, aux_cap, batch_size=beam_cap, n_steps=n_steps, static_cache=True
        )
        ok_dyn = hold_lookahead_cache_copy.copy_cache_into_static(
            dst_from_dyn,
            ref_dyn,
            batch_cap=beam_cap,
            n_beams=len(row_sel),
            step_idx=5,
        )
        assert ok_dyn, f"dyn->static copy failed for {mtype} (mem={use_mem})"

        dst_from_stat = _init_pair(
            mdl, mtype, aux_cap, batch_size=beam_cap, n_steps=n_steps, static_cache=True
        )
        ok_stat = hold_lookahead_cache_copy.copy_cache_into_static(
            dst_from_stat,
            stat_src,
            batch_cap=beam_cap,
            n_beams=len(row_sel),
            step_idx=5,
            row_indices_b=idx_b,
            row_indices_stream=idx_stream if is_k4 else None,
        )
        assert ok_stat, f"static->static copy failed for {mtype} (mem={use_mem})"

        # Rollout steps tau=5, 6 with padded trailing rows must match dynamic ref.
        for tau in (5, 6):
            beam_tok = torch.tensor([[1], [16], [64], [255]], dtype=torch.long)
            pad_tok = torch.full(
                (beam_cap, 1), constants.BLANK_TOKEN_ID, dtype=torch.long
            )
            pad_tok[: len(row_sel)] = beam_tok
            beam_aux = aux_src[row_sel, tau : tau + 1, :]
            pad_aux = torch.zeros((beam_cap, 1, exp.dataset.aux_dim))
            pad_aux[: len(row_sel)] = beam_aux
            ro_ref, ref_dyn = mdl.forward_step(
                beam_tok, beam_aux, ref_dyn, step_idx=tau
            )  # type: ignore[operator]
            ro_d, dst_from_dyn = mdl.forward_step(
                pad_tok, pad_aux, dst_from_dyn, step_idx=tau
            )  # type: ignore[operator]
            ro_s, dst_from_stat = mdl.forward_step(
                pad_tok, pad_aux, dst_from_stat, step_idx=tau
            )  # type: ignore[operator]
            torch.testing.assert_close(
                ro_d["logits"][: len(row_sel)],
                ro_ref["logits"],
                atol=1e-5,
                rtol=1e-5,
                msg=f"dyn->static mismatch for {mtype} (mem={use_mem}) tau={tau}",
            )
            torch.testing.assert_close(
                ro_s["logits"][: len(row_sel)],
                ro_ref["logits"],
                atol=1e-5,
                rtol=1e-5,
                msg=f"static->static mismatch for {mtype} (mem={use_mem}) tau={tau}",
            )

        # Main static source cache at step 5 must remain unpolluted.
        tok_5 = torch.full((b_src, 1), 6, dtype=torch.long)
        aux_5 = aux_src[:, 5:6, :]
        main_d, _ = mdl.forward_step(tok_5, aux_5, dyn_c, step_idx=5)  # type: ignore[operator]
        main_s, _ = mdl.forward_step(tok_5, aux_5, stat_src, step_idx=5)  # type: ignore[operator]
        torch.testing.assert_close(
            main_s["logits"], main_d["logits"], atol=1e-5, rtol=1e-5
        )


def test_gather_static_cache_rows_in_place_dup_shrink_identity() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(11)
    n_steps, beam_cap = 8, 8
    specs = [
        (constants.MODEL_TYPE_K4_ITGPT, True),
        (constants.MODEL_TYPE_K4_DDCL, True),
        (constants.MODEL_TYPE_ITGPT, True),
        (constants.MODEL_TYPE_K4_GLA, False),
    ]
    for mtype, use_mem in specs:
        exp = _tiny_exp(mtype, context_len=4, use_causal_song_memory=use_mem)
        mdl = models.build_selection_model(exp).eval()
        aux = torch.randn((beam_cap, n_steps, exp.dataset.aux_dim))
        sc = _init_pair(
            mdl, mtype, aux, batch_size=beam_cap, n_steps=n_steps, static_cache=True
        )
        dc = _init_pair(
            mdl, mtype, aux, batch_size=beam_cap, n_steps=n_steps, static_cache=False
        )
        for t in range(5):
            tok_t = torch.arange(beam_cap, dtype=torch.long).view(beam_cap, 1) + t
            aux_t = aux[:, t : t + 1, :]
            _, sc = mdl.forward_step(tok_t, aux_t, sc, step_idx=t)  # type: ignore[operator]
            _, dc = mdl.forward_step(tok_t, aux_t, dc, step_idx=t)  # type: ignore[operator]

        # Identity no-op.
        assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
            sc, list(range(4)), batch_cap=beam_cap, n_prev=4, device=dev
        )
        # Duplicate + reorder + shrink: [2, 2, 0, 3].
        perm = [2, 2, 0, 3]
        assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
            sc, perm, batch_cap=beam_cap, n_prev=4, device=dev
        )
        dc_g = hold_lookahead_state.gather_freerun_cache(
            mdl, exp, dc, perm, device=dev, step_idx=5
        )
        tok_5 = torch.tensor([[10], [20], [30], [40]], dtype=torch.long)
        pad_tok = torch.full((beam_cap, 1), constants.BLANK_TOKEN_ID, dtype=torch.long)
        pad_tok[:4] = tok_5
        aux_5 = aux[perm, 5:6, :]
        pad_aux = torch.zeros((beam_cap, 1, exp.dataset.aux_dim))
        pad_aux[:4] = aux_5
        out_s, _ = mdl.forward_step(pad_tok, pad_aux, sc, step_idx=5)  # type: ignore[operator]
        out_d, _ = mdl.forward_step(tok_5, aux_5, dc_g, step_idx=5)  # type: ignore[operator]
        torch.testing.assert_close(
            out_s["logits"][:4], out_d["logits"], atol=1e-5, rtol=1e-5
        )


def test_copy_cache_graceful_fallback_on_mismatch_and_cpu_runner() -> None:
    # Mismatched pos_offset or max_cache_len or n_beams > batch_cap returns False cleanly.
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4},
        {"pos_offset": 1, "max_cache_len": 4},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4},
        {"pos_offset": 0, "max_cache_len": 8},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4},
        {"pos_offset": 0, "max_cache_len": 4},
        batch_cap=4,
        n_beams=5,
        step_idx=2,
    )
    # CPU runner lookup always returns None (graceful fallback).
    assert (
        hold_lookahead_runner_pool.get_or_create_lookahead_runner(
            {},
            {},
            n_beams=4,
            bucket_len=16,
            device=torch.device("cpu"),
            amp_dtype=None,
            act_dtype=torch.float32,
        )
        is None
    )
    # Stub module missing init_freerun_cache returns None even when CUDA is mocked on.
    with mock.patch.object(
        torch.cuda, "is_available", return_value=True, autospec=True
    ):
        assert (
            hold_lookahead_runner_pool.get_or_create_lookahead_runner(
                {"model": torch.nn.Linear(2, 2)},
                {},
                n_beams=4,
                bucket_len=16,
                device=torch.device("cuda", 0),
                amp_dtype=None,
                act_dtype=torch.float32,
            )
            is None
        )


def test_seen_sos_ptrs_empty_layer_does_not_wipe_shared_kv_history() -> None:
    shared_sos = torch.full((4,), -1, dtype=torch.long)
    dst_cache: dict[str, Any] = {
        "pos_offset": 0,
        "max_cache_len": 4,
        "pre_states": [
            {
                "k": torch.zeros((4, 1, 4, 2)),
                "v": torch.zeros((4, 1, 4, 2)),
                "step_of_slot": shared_sos,
            },
            {
                "k": torch.zeros((4, 1, 4, 2)),
                "v": torch.zeros((4, 1, 4, 2)),
                "step_of_slot": shared_sos,
            },
        ],
    }
    src_kv = (torch.randn((2, 1, 2, 2)), torch.randn((2, 1, 2, 2)))
    src_cache: dict[str, Any] = {
        "pos_offset": 0,
        "max_cache_len": 4,
        "pre_states": [None, src_kv],
    }
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        dst_cache, src_cache, batch_cap=4, n_beams=2, step_idx=2
    )
    assert shared_sos.tolist() == [0, 1, -1, -1]
    # Also verify dynamic l_dyn == 0 does not poison shared_sos.
    src_empty_dyn: dict[str, Any] = {
        "pos_offset": 0,
        "max_cache_len": 4,
        "pre_states": [(torch.zeros((2, 1, 0, 2)), torch.zeros((2, 1, 0, 2))), src_kv],
    }
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        dst_cache, src_empty_dyn, batch_cap=4, n_beams=2, step_idx=2
    )
    assert shared_sos.tolist() == [0, 1, -1, -1]
    # Guard None entry in cross_kv and mem_s batch mismatch.
    dst_cache["cross_kv"] = [None]
    assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        dst_cache, [1, 0], batch_cap=4, n_prev=2, device=torch.device("cpu")
    )
    dst_cache["mem_state"] = {"static": True, "prev_h": torch.zeros((2, 4))}
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        dst_cache, [1, 0], batch_cap=4, n_prev=2, device=torch.device("cpu")
    )


def test_duplicate_model_slots_never_share_runner_and_owned_error_evicts() -> None:
    from stepcovnet.stage2.evaluation import hold_lookahead_beam_step

    exp = _tiny_exp(constants.MODEL_TYPE_K4_ITGPT, context_len=4)
    mdl = models.build_selection_model(exp).eval()
    fake_runner = mock.create_autospec(
        hold_lookahead_runner.StaticLookaheadStepRunner, instance=True
    )
    fake_runner.model = mdl
    fake_runner.cache = {"static_cache": True, "id": "owned"}
    fake_runner.load_from_cache.return_value = True
    fake_runner.run_step.side_effect = RuntimeError("boom")
    mp = {
        "model": mdl,
        "exp": exp,
        "ds": exp.dataset,
        "mc": exp.model,
        "include_motif_v3": False,
        "cand_slots": 0,
        "cand_dim": 0,
    }
    hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE[mdl] = {
        (4, ("sig",)): fake_runner
    }
    try:
        orig_to = torch.Tensor.to
        fake_cuda_dev: Any = type("_FakeCuda", (), {"type": "cuda"})()
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(torch.cuda, "synchronize", autospec=True),
            mock.patch.object(torch.cuda, "empty_cache", autospec=True),
            mock.patch.object(
                hold_lookahead_runner_pool,
                "get_or_create_lookahead_runner",
                return_value=fake_runner,
                autospec=True,
            ),
            mock.patch.object(
                hold_lookahead_state,
                "gather_freerun_cache",
                return_value={"static_cache": False, "id": "dyn"},
                autospec=True,
            ),
            mock.patch.object(
                torch.Tensor,
                "to",
                lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
            ),
            mock.patch.object(
                torch,
                "empty",
                lambda shape, *a, **kw: torch.zeros(
                    shape, dtype=kw.get("dtype", torch.float32)
                ),
            ),
        ):
            caches, _meta, runners = (
                hold_lookahead_runner_pool.init_lookahead_beam_caches_and_runners(
                    [mp, mp],
                    [{"static_cache": False}, {"static_cache": False}],
                    None,
                    [0, 0],
                    bucket_len=8,
                    device=fake_cuda_dev,
                    amp_dtype=None,
                    act_dtype=torch.float32,
                    step_idx=0,
                    member_indices=(0, 1),
                    enable_runners=True,
                )
            )
            assert runners[0] is fake_runner and runners[1] is None
            assert caches[0] is fake_runner.cache and caches[1]["id"] == "dyn"

            # Verify run_step error when runner_owns_cache=True evicts & re-raises
            # without feeding runner.cache into eager model.forward_step.
            ch = datasets.SelectionChart(
                song_key="err_t",
                difficulty="Challenge",
                meter=10,
                bpm=140.0,
                density=4.0,
                times_sec=np.linspace(0.0, 1.0, 4, dtype=np.float64),
                beats=np.linspace(0.0, 2.0, 4, dtype=np.float64),
                arrow_codes=np.zeros((4,), dtype=np.int64),
                delta_beat_prev=np.full((4,), 0.5, dtype=np.float32),
                delta_beat_next=np.full((4,), 0.5, dtype=np.float32),
                beat_phase=np.zeros((4,), dtype=np.float32),
                hold_states=np.zeros((4, 4), dtype=np.float32),
                audio_path="",
            )
            fake_prep: Any = mock.create_autospec(
                ensemble_prepare.EnsembleBatchPrep, instance=True
            )
            fake_prep.member_prepared = [mp]
            fake_prep.member_aux_gidx = [0]
            fake_prep.member_v3_gidx = [None]
            fake_prep.aux_groups = [
                {
                    "aux_step_np": np.zeros(
                        (1, 1, exp.dataset.aux_dim), dtype=np.float32
                    ),
                    "aux_bases_b": [
                        np.zeros((4, exp.dataset.aux_dim), dtype=np.float32)
                    ],
                    "hold_sl": None,
                    "rec_sl": None,
                    "mot_sl": None,
                    "foot_sl": None,
                    "motif_idxs": [None],
                    "motif_min_sim": 0.0,
                    "motif_version": 1,
                }
            ]
            fake_prep.v3_groups = []
            fake_prep.ref_charts = [ch]
            fake_prep.bucket_len = 8
            fake_prep.amp_dtype = None
            fake_prep.act_dtype = torch.float32
            fake_prep.n_steps_arr = np.array([4], dtype=np.int64)
            fake_prep.beats_pad = np.zeros((1, 4), dtype=np.float64)
            fake_prep.times_pad = np.zeros((1, 4), dtype=np.float64)
            fake_prep.real_b_cnt = 1
            fake_prep.b_cnt = 1
            fake_prep.compile_step = True
            with mock.patch.object(mdl, "forward_step", autospec=True) as spy_fwd:
                active_r: list[Any] = [fake_runner]
                try:
                    hold_lookahead_beam_step.step_batched_beam_ensemble_logits(
                        fake_prep,
                        1,
                        beam_orig_b=[0],
                        beam_prev_tok=[1],
                        beam_gen=[[1]],
                        beam_consec_du=[[0]],
                        beam_holding=[np.zeros((4,), dtype=np.float32)],
                        beam_last_active=[np.zeros((4,), dtype=np.float64)],
                        beam_has_active=[np.zeros((4,), dtype=bool)],
                        beam_foot=[],
                        beam_caches=[fake_runner.cache],
                        beam_meta_hidden=None,
                        weights=[1.0],
                        weights_t=torch.ones((1, 1, 1)),
                        blend_mode="logits",
                        meta_stacker=None,
                        device=fake_cuda_dev,
                        need_crossed_mask=False,
                        active_runners=active_r,
                    )
                    raise AssertionError("Expected RuntimeError from owned runner")
                except RuntimeError as exc:
                    assert "boom" in str(exc)
                spy_fwd.assert_not_called()
                assert active_r[0] is None
                assert not hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.get(mdl)
    finally:
        hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.pop(mdl, None)


def test_batched_lookahead_end_to_end_cpu_and_optional_cuda_graph() -> None:
    ch = datasets.SelectionChart(
        song_key="lr_e2e",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 2.0, 10, dtype=np.float64),
        beats=np.linspace(0.0, 4.5, 10, dtype=np.float64),
        arrow_codes=np.full((10,), 1, dtype=np.int64),
        delta_beat_prev=np.full((10,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((10,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((10,), dtype=np.float32),
        hold_states=np.zeros((10, 4), dtype=np.float32),
        audio_path="",
    )
    torch.manual_seed(314)
    fams = (constants.MODEL_TYPE_K4_ITGPT, constants.MODEL_TYPE_K4_DDCL)
    exps = [_tiny_exp(mt, context_len=4, use_causal_song_memory=True) for mt in fams]
    mdls = [models.build_selection_model(e).eval() for e in exps]
    members = list(zip(mdls, exps, strict=True))
    kw: dict[str, Any] = {
        "greedy": True,
        "precision": "fp32",
        "hold_lookahead": 3,
        "mbr_beam": 4,
        "hold_lookahead_margin": 5.0,
        "hold_lookahead_top_m": 2,
    }
    cpu_out = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
        members,
        [[ch, ch]],
        [0.6, 0.4],
        device=torch.device("cpu"),
        compile_step=False,
        **kw,
    )
    assert len(cpu_out) == 1 and cpu_out[0].shape == (10,)

    if torch.cuda.is_available():
        cuda = torch.device("cuda")
        c_members = [(m.to(cuda).eval(), e) for m, e in members]
        hold_lookahead_runner_pool.evict_lookahead_runners(device=cuda)
        try:
            # Direct wraparound (t=5 > context_len=4) + gather_rows + mem=True parity.
            for mdl, exp in c_members:
                aux = torch.randn((4, 16, exp.dataset.aux_dim), device=cuda)
                arg: Any = (
                    4 if exp.model.model_type in constants.DDCL_MODEL_TYPES else aux
                )
                sc = mdl.init_freerun_cache(
                    arg, max_cache_len=4, max_steps=16, static_cache=True
                )
                dc = mdl.init_freerun_cache(
                    arg, max_cache_len=4, max_steps=16, static_cache=False
                )
                for t in range(5):
                    tok_t = torch.full((4, 1), 1 + t, device=cuda, dtype=torch.long)
                    _, sc = mdl.forward_step(tok_t, aux[:, t : t + 1], sc, step_idx=t)
                    _, dc = mdl.forward_step(tok_t, aux[:, t : t + 1], dc, step_idx=t)
                mp = {
                    "model": mdl,
                    "exp": exp,
                    "ds": exp.dataset,
                    "mc": exp.model,
                    "include_motif_v3": False,
                    "cand_slots": 0,
                    "cand_dim": 0,
                }
                runner = hold_lookahead_runner_pool.get_or_create_lookahead_runner(
                    mp,
                    sc,
                    n_beams=8,
                    bucket_len=16,
                    device=cuda,
                    amp_dtype=None,
                    act_dtype=torch.float32,
                )
                assert runner is not None
                assert runner.load_from_cache(sc, n_beams=4, step_idx=5)
                tok5 = torch.tensor([[1], [2], [3], [4]], device=cuda)
                cg5 = runner.run_step(5, tok5, aux[:, 5:6], n_beams=4)
                out5, dc = mdl.forward_step(tok5, aux[:, 5:6], dc, step_idx=5)
                ref5 = (
                    out5["logits"][:, -1]
                    if out5["logits"].ndim == 3
                    else out5["logits"]
                )
                torch.testing.assert_close(cg5, ref5, atol=1e-5, rtol=1e-5)
                perm = [0, 0, 1, 2, 2, 3]
                assert runner.gather_rows(perm, n_prev=4)
                dc = hold_lookahead_state.gather_freerun_cache(
                    mdl, exp, dc, perm, device=cuda, step_idx=6
                )
                tok6 = torch.tensor([[5], [6], [7], [8], [9], [10]], device=cuda)
                cg6 = runner.run_step(6, tok6, aux[perm, 6:7], n_beams=6)
                out6, _ = mdl.forward_step(tok6, aux[perm, 6:7], dc, step_idx=6)
                ref6 = (
                    out6["logits"][:, -1]
                    if out6["logits"].ndim == 3
                    else out6["logits"]
                )
                torch.testing.assert_close(cg6, ref6, atol=1e-5, rtol=1e-5)

            hold_lookahead_runner_pool.evict_lookahead_runners(device=cuda)
            stats_before = hold_lookahead_runner.get_lookahead_step_runner_stats()
            cg_cuda = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                c_members, [[ch, ch]], [0.6, 0.4], device=cuda, compile_step=True, **kw
            )
            stats_after = hold_lookahead_runner.get_lookahead_step_runner_stats()
            assert stats_after["captures"] > stats_before["captures"]
            assert stats_after["replays"] > stats_before["replays"]
            assert stats_after["fallbacks"] == stats_before["fallbacks"]
            assert len(cg_cuda) == 1 and cg_cuda[0].shape == (10,)
        finally:
            hold_lookahead_runner_pool.evict_lookahead_runners(device=cuda)


def test_runner_pool_reuses_larger_cap_and_syncs_on_promotion() -> None:
    exp = _tiny_exp(constants.MODEL_TYPE_K4_ITGPT, context_len=4)
    mdl = models.build_selection_model(exp).eval()
    mp: dict[str, Any] = {
        "model": mdl,
        "exp": exp,
        "ds": exp.dataset,
        "mc": exp.model,
        "include_motif_v3": False,
        "cand_slots": 0,
        "cand_dim": 0,
    }
    src_cache: dict[str, Any] = {"pos_offset": 0, "max_cache_len": 4}
    fake_cuda_dev: Any = torch.device("cuda", 0)
    created: list[Any] = []
    runner_cls = hold_lookahead_runner.StaticLookaheadStepRunner

    def _fake_runner(*_a: Any, batch_cap: int, **_kw: Any) -> Any:
        r = mock.create_autospec(runner_cls, instance=True)
        r.model = mdl
        r.batch_cap = batch_cap
        created.append(batch_cap)
        return r

    hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.pop(mdl, None)
    stats_before = hold_lookahead_runner.get_lookahead_step_runner_stats()
    try:
        with (
            mock.patch.object(torch.version, "cuda", "12.4"),
            mock.patch.object(
                torch.cuda, "is_available", autospec=True, return_value=True
            ),
            mock.patch.object(
                torch.cuda, "synchronize", autospec=True, return_value=None
            ) as spy_sync,
            mock.patch.object(
                torch.cuda, "empty_cache", autospec=True, return_value=None
            ) as spy_empty,
            mock.patch.object(
                hold_lookahead_runner_pool,
                "_allocate_static_cache_from_src",
                return_value={"pos_offset": 0, "max_cache_len": 4},
                autospec=True,
            ),
            mock.patch.object(
                hold_lookahead_runner,
                "StaticLookaheadStepRunner",
                side_effect=_fake_runner,
                autospec=True,
            ),
            mock.patch.object(
                hold_lookahead_runner_pool.static_runners,
                "cuda_vram_snapshot",
                return_value=(1.0, 1.5, 6.0, 8.0),
                autospec=True,
            ),
        ):
            r4 = hold_lookahead_runner_pool.get_or_create_lookahead_runner(
                mp,
                src_cache,
                n_beams=4,
                bucket_len=16,
                device=fake_cuda_dev,
                amp_dtype=None,
                act_dtype=torch.float32,
            )
            assert r4 is not None and r4.batch_cap == 4
            r32 = hold_lookahead_runner_pool.get_or_create_lookahead_runner(
                mp,
                src_cache,
                n_beams=32,
                bucket_len=16,
                device=fake_cuda_dev,
                amp_dtype=None,
                act_dtype=torch.float32,
            )
            assert r32 is not None and r32.batch_cap == 32
            assert spy_sync.call_count >= 1 and spy_empty.call_count >= 1
            for req in (4, 8, 12, 20, 24, 32):
                hit = hold_lookahead_runner_pool.get_or_create_lookahead_runner(
                    mp,
                    src_cache,
                    n_beams=req,
                    bucket_len=16,
                    device=fake_cuda_dev,
                    amp_dtype=None,
                    act_dtype=torch.float32,
                )
                assert hit is r32
        stats_after = hold_lookahead_runner.get_lookahead_step_runner_stats()
        assert created == [4, 32]
        assert stats_after["captures"] - stats_before["captures"] == 2
        assert stats_after["evictions"] - stats_before["evictions"] == 1
        assert stats_after["hits"] - stats_before["hits"] == 6
    finally:
        hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.pop(mdl, None)


def test_gather_static_cache_skip_song_tensors_exact_parity() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(77)
    n_steps, beam_cap = 8, 4
    for mtype in (constants.MODEL_TYPE_K4_ITGPT, constants.MODEL_TYPE_K4_DELTANET):
        exp = _tiny_exp(mtype, context_len=4, use_causal_song_memory=True)
        mdl = models.build_selection_model(exp).eval()
        song_aux = torch.randn((2, n_steps, exp.dataset.aux_dim))
        aux = song_aux[[0, 0, 1, 1]]
        sc = _init_pair(
            mdl, mtype, aux, batch_size=beam_cap, n_steps=n_steps, static_cache=True
        )
        dc = _init_pair(
            mdl, mtype, aux, batch_size=beam_cap, n_steps=n_steps, static_cache=False
        )
        for t in range(5):
            tok_t = torch.tensor([[1], [2], [3], [4]], dtype=torch.long) + t
            _, sc = mdl.forward_step(tok_t, aux[:, t : t + 1], sc, step_idx=t)  # type: ignore[operator]
            _, dc = mdl.forward_step(tok_t, aux[:, t : t + 1], dc, step_idx=t)  # type: ignore[operator]
        perm = [1, 1, 2, 3]
        assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
            sc,
            perm,
            batch_cap=beam_cap,
            n_prev=beam_cap,
            device=dev,
            skip_song_tensors=True,
        )
        dc_g = hold_lookahead_state.gather_freerun_cache(
            mdl, exp, dc, perm, device=dev, step_idx=5
        )
        tok_5 = torch.tensor([[11], [12], [13], [14]], dtype=torch.long)
        aux_5 = aux[perm, 5:6]
        out_s, _ = mdl.forward_step(tok_5, aux_5, sc, step_idx=5)  # type: ignore[operator]
        out_d, _ = mdl.forward_step(tok_5, aux_5, dc_g, step_idx=5)  # type: ignore[operator]
        torch.testing.assert_close(
            out_s["logits"], out_d["logits"], atol=1e-5, rtol=1e-5
        )


def test_two_superbatch_cuda_runner_reuse_and_shape_change_parity() -> None:
    import gc

    if not torch.cuda.is_available():
        return
    cuda = torch.device("cuda")
    torch.manual_seed(909)
    specs = [
        (constants.MODEL_TYPE_K4_ITGPT, False),
        (constants.MODEL_TYPE_K4_DELTANET, False),
        (constants.MODEL_TYPE_K4_ITGPT, True),
    ]
    for mtype, use_compile in specs:
        exp = _tiny_exp(mtype, context_len=4, use_causal_song_memory=True)
        mdl = models.build_selection_model(exp).to(cuda).eval()
        mp: dict[str, Any] = {
            "model": mdl,
            "exp": exp,
            "ds": exp.dataset,
            "mc": exp.model,
            "include_motif_v3": False,
            "cand_slots": 0,
            "cand_dim": 0,
        }
        hold_lookahead_runner_pool.evict_lookahead_runners(device=cuda)
        try:
            for b_src, n_steps, bl, n_beams, steps_pre in (
                (4, 12, 16, 4, 5),
                (6, 14, 16, 8, 6),
                (2, 20, 32, 4, 5),
            ):
                aux = torch.randn((b_src, bl, exp.dataset.aux_dim), device=cuda)
                valid = torch.zeros((b_src, bl), device=cuda, dtype=torch.bool)
                valid[:, :n_steps] = True
                with torch.no_grad():
                    sc = mdl.init_freerun_cache(
                        aux,
                        valid_mask=valid,
                        max_cache_len=4,
                        max_steps=bl,
                        static_cache=True,
                    )
                    dc = mdl.init_freerun_cache(
                        aux,
                        valid_mask=valid,
                        max_cache_len=4,
                        max_steps=bl,
                        static_cache=False,
                    )
                    for t in range(steps_pre):
                        tok_t = torch.full((b_src, 1), 1 + t, device=cuda)
                        _, sc = mdl.forward_step(
                            tok_t, aux[:, t : t + 1], sc, step_idx=t
                        )
                        _, dc = mdl.forward_step(
                            tok_t, aux[:, t : t + 1], dc, step_idx=t
                        )
                runner = hold_lookahead_runner_pool.get_or_create_lookahead_runner(
                    mp,
                    sc,
                    n_beams=n_beams,
                    bucket_len=bl,
                    device=cuda,
                    amp_dtype=None,
                    act_dtype=torch.float32,
                    use_compile=use_compile,
                )
                assert runner is not None
                row_sel = [i % b_src for i in range(n_beams)]
                idx_b = torch.tensor(row_sel, device=cuda, dtype=torch.long)
                idx_4 = _k4_idx(row_sel).to(cuda)
                assert runner.load_from_cache(
                    sc,
                    n_beams=n_beams,
                    step_idx=steps_pre,
                    row_indices_b=idx_b,
                    row_indices_stream=idx_4,
                )
                tok_n = torch.arange(1, n_beams + 1, device=cuda).view(n_beams, 1)
                with torch.no_grad():
                    cg = runner.run_step(
                        steps_pre,
                        tok_n,
                        aux[row_sel, steps_pre : steps_pre + 1],
                        n_beams=n_beams,
                    )
                    dc_g = hold_lookahead_state.gather_freerun_cache(
                        mdl, exp, dc, row_sel, device=cuda, step_idx=steps_pre
                    )
                    ref_o, _ = mdl.forward_step(
                        tok_n,
                        aux[row_sel, steps_pre : steps_pre + 1],
                        dc_g,
                        step_idx=steps_pre,
                    )
                ref = (
                    ref_o["logits"][:, -1]
                    if ref_o["logits"].ndim == 3
                    else ref_o["logits"]
                )
                torch.testing.assert_close(cg, ref, atol=1e-4, rtol=1e-4)
                torch.cuda.synchronize(cuda)
                del aux, valid, sc, dc, dc_g, tok_n, cg, ref_o, ref
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            hold_lookahead_runner_pool.evict_lookahead_runners(device=cuda)


def test_evict_single_runner_cuda_cleanup_contract() -> None:
    mdl = torch.nn.Linear(4, 4)
    fake_runner = mock.create_autospec(
        hold_lookahead_runner.StaticLookaheadStepRunner, instance=True
    )
    fake_runner.model = mdl
    hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE[mdl] = {
        (4, ("sig",)): fake_runner
    }
    try:
        with (
            mock.patch.object(torch.version, "cuda", None),
            mock.patch.object(
                torch.cuda, "is_available", autospec=True, return_value=True
            ),
            mock.patch.object(
                torch.cuda,
                "synchronize",
                autospec=True,
                side_effect=RuntimeError("No CUDA GPUs are available"),
            ) as mock_sync,
            mock.patch.object(
                torch.cuda,
                "empty_cache",
                autospec=True,
                side_effect=RuntimeError("No CUDA GPUs are available"),
            ) as mock_empty,
        ):
            assert hold_lookahead_runner_pool.evict_single_lookahead_runner(
                fake_runner, device=torch.device("cuda:0")
            )
            mock_sync.assert_not_called()
            mock_empty.assert_not_called()
        assert not hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.get(mdl)
    finally:
        hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.pop(mdl, None)

    for fail_fn, msg in (
        ("synchronize", "cuda sync failure"),
        ("empty_cache", "cuda empty_cache failure"),
    ):
        mdl = torch.nn.Linear(4, 4)
        fake_runner = mock.create_autospec(
            hold_lookahead_runner.StaticLookaheadStepRunner, instance=True
        )
        fake_runner.model = mdl
        hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE[mdl] = {
            (4, ("sig",)): fake_runner
        }
        try:
            with (
                mock.patch.object(torch.version, "cuda", "12.4"),
                mock.patch.object(
                    torch.cuda, "is_available", autospec=True, return_value=True
                ),
                mock.patch.object(
                    torch.cuda,
                    "synchronize",
                    autospec=True,
                    side_effect=RuntimeError(msg) if fail_fn == "synchronize" else None,
                ),
                mock.patch.object(
                    torch.cuda,
                    "empty_cache",
                    autospec=True,
                    side_effect=RuntimeError(msg) if fail_fn == "empty_cache" else None,
                ),
                pytest.raises(RuntimeError, match=msg),
            ):
                hold_lookahead_runner_pool.evict_single_lookahead_runner(
                    fake_runner, device=torch.device("cuda:0")
                )
            assert not hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.get(mdl)
        finally:
            hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.pop(mdl, None)


def test_lookahead_cache_copy_and_runner_edge_branches() -> None:
    import contextlib

    dev = torch.device("cpu")
    # _pick_row_index None + _copy_rows_into_dst guards
    dst = torch.zeros((4, 4, 2))
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((3, 4, 2))},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((3, 4, 2))},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": dst},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((4, 4, 3))},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": dst},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((1, 4, 2))},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": dst},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((4, 4, 2))},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
        row_indices_b=torch.tensor([0], dtype=torch.long),
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": dst},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((4, 5, 2))},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": dst},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((4, 0, 2))},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": dst},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.ones((4, 2, 2))},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    # KV ring error paths + static mem mismatch + stream state errors
    kv_dst = {
        "k": torch.zeros((4, 1, 4, 2)),
        "v": torch.zeros((4, 1, 4, 2)),
        "step_of_slot": torch.full((4,), -1, dtype=torch.long),
    }
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_dst]},
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [
                {
                    "k": torch.zeros((4, 1, 3, 2)),
                    "v": torch.zeros((4, 1, 3, 2)),
                    "step_of_slot": torch.zeros((3,), dtype=torch.long),
                }
            ],
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_dst]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [("bad", "pair")]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_dst]},
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [(torch.zeros((4, 1, 5, 2)), torch.zeros((4, 1, 5, 2)))],
        },
        batch_cap=4,
        n_beams=2,
        step_idx=5,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_dst]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": ["bad"]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [None]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [None]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": ["not_dict"]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": ["not_dict"]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [{}]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [{}]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [{"state": torch.zeros((3, 2))}],
        },
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [{"state": torch.zeros((3, 2))}],
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [{"state": torch.zeros((4, 2))}],
        },
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [{"state": torch.zeros((4, 3))}],
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_dst, kv_dst]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_dst]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [{**kv_dst, "k": torch.zeros((3, 1, 4, 2))}],
        },
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [None]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    # Mem state None, mismatch, dynamic 5-tuple bad len
    mem_dst = {
        "static": True,
        "has_null_slot0": True,
        "prev_h": torch.zeros((4, 2)),
        "prev_aud": torch.zeros((4, 2)),
        "k_buf": torch.zeros((4, 1, 4, 2)),
        "v_buf": torch.zeros((4, 1, 4, 2)),
        "arrow_buf": torch.zeros((4, 4), dtype=torch.long),
    }
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": mem_dst},
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": None},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": mem_dst},
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "memory_state": {"static": True, "has_null_slot0": False},
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": mem_dst},
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "memory_state": (
                torch.zeros((4, 2)),
                torch.zeros((4, 2)),
                torch.zeros((4, 1, 5, 2)),
                torch.zeros((4, 1, 5, 2)),
                torch.zeros((4, 5), dtype=torch.long),
            ),
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": mem_dst},
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": "bad"},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": {"static": False}},
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": None},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    # paf, cross_kv, lstm_hidden, list_key mismatch branches
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": "bad"},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": dst},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "precomputed_audio_feats": {"a": dst}},
        {"pos_offset": 0, "max_cache_len": 4},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "precomputed_audio_feats": {"a": dst}},
        {"pos_offset": 0, "max_cache_len": 4, "precomputed_audio_feats": {"b": dst}},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "precomputed_audio_feats": {"a": dst}},
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "precomputed_audio_feats": {"a": torch.zeros((4, 4, 3))},
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "cross_kv": [(dst, dst)]},
        {"pos_offset": 0, "max_cache_len": 4},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "cross_kv": [(dst, dst)]},
        {"pos_offset": 0, "max_cache_len": 4, "cross_kv": [(dst, dst), (dst, dst)]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "cross_kv": [(dst, dst)]},
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "cross_kv": [(torch.zeros((4, 4, 3)), dst)],
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "lstm_hidden": (torch.zeros((1, 4, 2)), torch.zeros((1, 4, 2))),
        },
        {"pos_offset": 0, "max_cache_len": 4},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "lstm_hidden": (torch.zeros((1, 4, 2)), torch.zeros((1, 4, 2))),
        },
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "lstm_hidden": (torch.zeros((2, 4, 2)), torch.zeros((2, 4, 2))),
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": "bad"},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": []},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    # gather_static_cache_rows_in_place error branches
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {}, [], batch_cap=4, n_prev=0, device=dev
    )
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"audio_ctx": torch.zeros((3, 4, 2))}, [1, 0], batch_cap=4, n_prev=2, device=dev
    )
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"precomputed_audio_feats": {"a": torch.zeros((3, 4, 2))}},
        [1, 0],
        batch_cap=4,
        n_prev=2,
        device=dev,
    )
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"cross_kv": [(torch.zeros((3, 4, 2)), torch.zeros((3, 4, 2)))]},
        [1, 0],
        batch_cap=4,
        n_prev=2,
        device=dev,
    )
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"lstm_hidden": (torch.zeros((1, 3, 2)), torch.zeros((1, 3, 2)))},
        [1, 0],
        batch_cap=4,
        n_prev=2,
        device=dev,
    )
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"pre_states": ["bad"]}, [1, 0], batch_cap=4, n_prev=2, device=dev
    )
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"pre_states": [{}]}, [1, 0], batch_cap=4, n_prev=2, device=dev
    )
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"pre_states": [{"state": torch.zeros((3, 2))}]},
        [1, 0],
        batch_cap=4,
        n_prev=2,
        device=dev,
    )
    assert not hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"pre_states": [{**kv_dst, "k": torch.zeros((3, 1, 4, 2))}]},
        [1, 0],
        batch_cap=4,
        n_prev=2,
        device=dev,
    )
    assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"pre_states": [None]}, [1, 0], batch_cap=4, n_prev=2, device=dev
    )

    # StaticLookaheadStepRunner simulated CUDA capture + compile failure + run_step
    class _FakeModel(torch.nn.Module):
        def forward_step(
            self,
            tok: torch.Tensor,
            _aux: torch.Tensor,
            cache: dict[str, Any],
            **_kw: Any,
        ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
            return (
                {"logits": torch.zeros((tok.shape[0], 1, constants.N_ARROW_CLASSES))},
                cache,
            )

    class _FakeStream:
        def __init__(self, device: object = None) -> None:
            self.device = device

        def wait_stream(self, _other: object) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _FakeGraph:
        def replay(self) -> None:
            pass

    mdl = _FakeModel()
    orig_to = torch.Tensor.to
    orig_full = torch.full
    orig_zeros = torch.zeros
    fake_cuda_dev: Any = type("_FakeCuda", (), {"type": "cuda"})()
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "Stream", _FakeStream),
        mock.patch.object(
            torch.cuda, "current_stream", return_value=_FakeStream(), autospec=True
        ),
        mock.patch.object(torch.cuda, "stream", lambda _s: contextlib.nullcontext()),
        mock.patch.object(torch.cuda, "CUDAGraph", _FakeGraph),
        mock.patch.object(
            torch.cuda, "graph", lambda _g, stream=None: contextlib.nullcontext()
        ),
        mock.patch.object(
            torch, "compile", side_effect=RuntimeError("no compile"), autospec=True
        ),
        mock.patch.object(
            torch, "full", lambda shape, fill, **_kw: orig_full(shape, fill)
        ),
        mock.patch.object(
            torch,
            "zeros",
            lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
        ),
        mock.patch.object(
            torch,
            "empty",
            lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
        ),
        mock.patch.object(
            torch.Tensor,
            "to",
            lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
        ),
    ):
        r = hold_lookahead_runner.StaticLookaheadStepRunner(
            mdl,
            batch_cap=4,
            bucket_len=4,
            device=fake_cuda_dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            aux_dim=2,
            include_motif_v3=True,
            cand_slots=2,
            cand_dim=3,
            init_cache={},
            use_compile=True,
        )
    out = r.run_step(
        0,
        torch.zeros((2, 1), dtype=torch.long),
        torch.zeros((2, 1, 2), dtype=torch.float64),
        n_beams=2,
        cf_t=torch.zeros((2, 1, 2, 3), dtype=torch.float64),
        ct_t=torch.zeros((2, 1, 2, 4), dtype=torch.long),
        cv_t=torch.zeros((2, 1, 2), dtype=torch.bool),
    )
    assert out.shape == (2, constants.N_ARROW_CLASSES)
    r._graph = None
    assert r.run_step(
        1,
        torch.zeros((4, 1), dtype=torch.long),
        torch.zeros((4, 1, 2)),
        n_beams=4,
        cf_t=torch.zeros((4, 1, 2, 3), dtype=torch.float32),
    ).shape == (4, constants.N_ARROW_CLASSES)
    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            torch, "full", lambda shape, fill, **_kw: orig_full(shape, fill)
        ),
        mock.patch.object(
            torch,
            "zeros",
            lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
        ),
        mock.patch.object(
            torch,
            "empty",
            lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
        ),
        mock.patch.object(
            torch.Tensor,
            "to",
            lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
        ),
    ):
        r_no_cuda = hold_lookahead_runner.StaticLookaheadStepRunner(
            mdl,
            batch_cap=2,
            bucket_len=4,
            device=fake_cuda_dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            aux_dim=2,
            include_motif_v3=False,
            cand_slots=0,
            cand_dim=0,
            init_cache={},
            use_compile=False,
        )
        assert r_no_cuda._graph is None
    # Cover CPU-CI runner methods: no-motif _raw_step (130->134), use_compile=False capture (148->153),
    # load_from_cache (186), and gather_rows (206)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "Stream", _FakeStream),
        mock.patch.object(
            torch.cuda, "current_stream", return_value=_FakeStream(), autospec=True
        ),
        mock.patch.object(torch.cuda, "stream", lambda _s: contextlib.nullcontext()),
        mock.patch.object(torch.cuda, "CUDAGraph", _FakeGraph),
        mock.patch.object(
            torch.cuda, "graph", lambda _g, stream=None: contextlib.nullcontext()
        ),
        mock.patch.object(
            torch, "full", lambda shape, fill, **_kw: orig_full(shape, fill)
        ),
        mock.patch.object(
            torch,
            "zeros",
            lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
        ),
        mock.patch.object(
            torch,
            "empty",
            lambda shape, **kw: orig_zeros(shape, dtype=kw.get("dtype")),
        ),
        mock.patch.object(
            torch.Tensor,
            "to",
            lambda self, *a, **kw: orig_to(self, torch.device("cpu")),
        ),
    ):
        r_plain_cg = hold_lookahead_runner.StaticLookaheadStepRunner(
            mdl,
            batch_cap=2,
            bucket_len=4,
            device=fake_cuda_dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            aux_dim=2,
            include_motif_v3=False,
            cand_slots=0,
            cand_dim=0,
            init_cache={"pos_offset": 0, "max_cache_len": 4},
            use_compile=False,
        )
        assert r_plain_cg.load_from_cache(
            {"pos_offset": 0, "max_cache_len": 4}, n_beams=1, step_idx=0
        )
        assert r_plain_cg.gather_rows([0], n_prev=1)
    # Close remaining hold_lookahead_cache_copy.py branches (83, 95, 126->128, 142->145, 180->191,
    # 215, 263->282, 282->284, 321, 406->419, 414->406, 425->435, 429->425, 539, 542->546, 545, 552-553, 590->588)
    assert not hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((1, 4, 2))},
        {"pos_offset": 0, "max_cache_len": 4, "audio_ctx": torch.zeros((2, 4, 2))},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "audio_ctx": torch.zeros((4, 4, 2)),
            "precomputed_audio_feats": {},
        },
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "audio_ctx": torch.ones((4, 4, 2)),
            "precomputed_audio_feats": {},
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    # Shared step_of_slot pointer across 2 KV layers: static->static, dyn->static, and None second layer
    sos_s = torch.tensor([0, 1, -1, -1], dtype=torch.long)
    kv_s1 = {
        "k": torch.zeros((4, 1, 4, 2)),
        "v": torch.zeros((4, 1, 4, 2)),
        "step_of_slot": sos_s,
    }
    kv_s2 = {
        "k": torch.zeros((4, 1, 4, 2)),
        "v": torch.zeros((4, 1, 4, 2)),
        "step_of_slot": sos_s,
    }
    kv_src = {
        "k": torch.ones((4, 1, 4, 2)),
        "v": torch.ones((4, 1, 4, 2)),
        "step_of_slot": sos_s.clone(),
    }
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_s1, kv_s2]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_src, kv_src]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_s1, kv_s2]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_src, None]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    dyn_kv = (torch.ones((2, 1, 2, 2)), torch.ones((2, 1, 2, 2)))
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [kv_s1, kv_s2]},
        {"pos_offset": 0, "max_cache_len": 4, "pre_states": [dyn_kv, dyn_kv]},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    # _copy_mem_state: src=None w/ has_null_slot0=False (215), dynamic n_past=0 (263->282), full n_past (282->284)
    mem_no_null = {
        "static": True,
        "has_null_slot0": False,
        "prev_h": torch.zeros((4, 2)),
        "prev_aud": torch.zeros((4, 2)),
        "k_buf": torch.zeros((4, 1, 4, 2)),
        "v_buf": torch.zeros((4, 1, 4, 2)),
        "arrow_buf": torch.zeros((4, 4), dtype=torch.long),
    }
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": mem_no_null},
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": None},
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": mem_dst},
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "memory_state": (
                torch.zeros((4, 2)),
                torch.zeros((4, 2)),
                torch.zeros((4, 1, 0, 2)),
                torch.zeros((4, 1, 0, 2)),
                torch.zeros((4, 0), dtype=torch.long),
            ),
        },
        batch_cap=4,
        n_beams=2,
        step_idx=0,
    )
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {"pos_offset": 0, "max_cache_len": 4, "memory_state": mem_no_null},
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "memory_state": (
                torch.zeros((4, 2)),
                torch.zeros((4, 2)),
                torch.zeros((4, 1, 4, 2)),
                torch.zeros((4, 1, 4, 2)),
                torch.zeros((4, 4), dtype=torch.long),
            ),
        },
        batch_cap=4,
        n_beams=2,
        step_idx=4,
    )
    # _copy_stream_state_list with src_s=None (321) + copy_cache_into_static paf & cross_kv multi-item success
    assert hold_lookahead_cache_copy.copy_cache_into_static(
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [{"state": torch.ones((4, 2))}],
            "precomputed_audio_feats": {"a": torch.zeros((4, 4, 2))},
            "cross_kv": [(torch.zeros((4, 4, 2)), torch.zeros((4, 4, 2)))],
        },
        {
            "pos_offset": 0,
            "max_cache_len": 4,
            "pre_states": [None],
            "precomputed_audio_feats": {"a": torch.ones((4, 4, 2))},
            "cross_kv": [(torch.ones((4, 4, 2)), torch.ones((4, 4, 2)))],
        },
        batch_cap=4,
        n_beams=2,
        step_idx=2,
    )
    # gather_static_cache_rows_in_place valid song tensors (539, 545, 552-553) & empty paf (542->546) & non-tensor mem_s (590->588)
    assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {
            "audio_ctx": torch.zeros((4, 4, 2)),
            "precomputed_audio_feats": {"a": torch.zeros((4, 4, 2))},
            "cross_kv": [(torch.zeros((4, 4, 2)), torch.zeros((4, 4, 2)))],
            "mem_state": {"static": True, "prev_h": "not_tensor"},
        },
        [1, 0],
        batch_cap=4,
        n_prev=2,
        device=dev,
    )
    assert hold_lookahead_cache_copy.gather_static_cache_rows_in_place(
        {"precomputed_audio_feats": {}},
        [1, 0],
        batch_cap=4,
        n_prev=2,
        device=dev,
    )
